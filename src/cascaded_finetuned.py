"""
cascaded_finetuned.py
=====================
LoRA fine-tuning + inference for the Cascaded Modular S2S pipeline.

  Pipeline 1: English → Dravidian
      Whisper-large-v3 (ASR) → IndicTrans2-en-indic-1B [LoRA] (MT) → Indic Parler-TTS (TTS)

  Pipeline 2: Dravidian → Dravidian
      IndicConformer-600M (ASR) → IndicTrans2-indic-indic-1B [LoRA] (MT) → Indic Parler-TTS (TTS)

Fine-tuning notes (Reviewer JJSM, Reviewer e8uB, Reviewer demw):
  - LoRA is applied to the MT component (IndicTrans2) only.
    * Adapted modules : attention projection layers (q_proj, v_proj, k_proj, out_proj)
    * LoRA rank (r)   : 16
    * LoRA alpha (α)  : 32   (effective scale = α/r = 2.0)
    * Dropout         : 0.1
    * Learning rate   : 1e-4 (constant schedule with warm-up = 400 steps)
    * Max steps       : 4000
    * Batch size      : 8    (effective; grad_accum=8 × micro_batch=1)
    * Best ckpt metric: eval_BLEU (higher is better)
  - ASR (Whisper / IndicConformer) and TTS (Indic Parler-TTS) are NOT
    fine-tuned due to GPU memory constraints (see paper §5 Limitations).
    TTS domain adaptation is left as future work.
  - SeamlessM4T fine-tuning: see e2e_finetuned.py (separate script).

Datasets:
  - FLEURS  : predefined train / validation / test splits, aligned by sample ID.
  - MKB     : Mann-ki-Baat subset of BhasaAnuvaad, shuffled 80/10/10 split.
               DL→DL pairs constructed via LaBSE + Hungarian alignment
               (threshold = 0.6; see cascaded_zeroshot.py for details).

Usage examples
--------------
  # Prepare data + fine-tune + evaluate: EN → Telugu on MKB
  python src/cascaded_finetuned.py \\
      --src eng_Latn --tgt tel_Telu --dataset mkb \\
      --indictrans2_dir /path/to/IndicTrans2

  # Tamil → Kannada on FLEURS
  python src/cascaded_finetuned.py \\
      --src tam_Taml --tgt kan_Knda --dataset fleurs \\
      --indictrans2_dir /path/to/IndicTrans2

  # Run all language pairs
  python scripts/run_all_finetuned.py --indictrans2_dir /path/to/IndicTrans2
"""

import argparse
import io
import json
import os
import random
import subprocess
import warnings

import numpy as np
import sacrebleu
import soundfile as sf
import torch
import torchaudio
import evaluate as hf_evaluate
from comet import download_model, load_from_checkpoint
from datasets import Audio, load_dataset
from IndicTransToolkit.processor import IndicProcessor
from parler_tts import ParlerTTSForConditionalGeneration
from peft import PeftModel
from sacrebleu.metrics import CHRF
from sentence_transformers import SentenceTransformer, util
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

FLEURS_MAP = {
    "eng_Latn": "en_us",
    "tel_Telu": "te_in",
    "tam_Taml": "ta_in",
    "kan_Knda": "kn_in",
}

ASR_LANG_MAP = {
    "eng_Latn": "en",
    "tel_Telu": "te",
    "tam_Taml": "ta",
    "kan_Knda": "kn",
}

TTS_SETTINGS = {
    "tel_Telu": {"speaker": "Lalitha", "language_name": "Telugu"},
    "tam_Taml": {"speaker": "Jaya",    "language_name": "Tamil"},
    "kan_Knda": {"speaker": "Anu",     "language_name": "Kannada"},
}

MKB_LANG_COL = {
    "tel_Telu": "te_text",
    "tam_Taml": "ta_text",
    "kan_Knda": "kn_text",
}

MT_MODEL_NAME = {
    "en_indic":    "ai4bharat/indictrans2-en-indic-1B",
    "indic_indic": "ai4bharat/indictrans2-indic-indic-1B",
}

# LoRA hyperparameters (paper §3, Reviewer JJSM comment on completeness)
LORA_DEFAULTS = {
    "r":            16,
    "lora_alpha":   32,
    "lora_dropout": 0.1,
    "target_modules": ["q_proj", "v_proj", "k_proj", "out_proj"],
    "lr":           1e-4,
    "warmup_steps": 400,
    "max_steps":    4000,
    "batch_size":   1,
    "grad_accum":   8,
}

# Sentence embedding model + threshold for DL→DL alignment
LABSE_MODEL        = "sentence-transformers/LaBSE"
DL2DL_SIM_THRESHOLD = 0.6


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_whisper():
    """Load Whisper-large-v3 for English ASR (unchanged from zero-shot)."""
    print("[MODEL] Loading Whisper-large-v3 ...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
    model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3", attn_implementation="eager"
    ).to(DEVICE)
    model.eval()
    return processor, model


def load_indic_conformer():
    """Load IndicConformer-600M for Dravidian ASR and back-ASR evaluation."""
    print("[MODEL] Loading IndicConformer-600M ...")
    model = AutoModel.from_pretrained(
        "ai4bharat/indic-conformer-600m-multilingual",
        trust_remote_code=True,
    ).to(DEVICE)
    model.eval()
    return model


def load_finetuned_mt(direction: str, lora_path: str):
    """
    Load IndicTrans2 base model, attach LoRA adapters, merge weights,
    and return a single merged model ready for inference.

    LoRA adapted modules: q_proj, v_proj, k_proj, out_proj
    (all attention projection layers in the encoder–decoder).
    Merging via PeftModel.merge_and_unload() eliminates inference overhead.

    Parameters
    ----------
    direction : 'en_indic' | 'indic_indic'
    lora_path : path to saved LoRA adapter checkpoint
    """
    base_name = MT_MODEL_NAME[direction]
    print(f"[MODEL] Loading fine-tuned MT ({base_name}) from LoRA at {lora_path}")

    tokenizer = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        base_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)

    peft_model   = PeftModel.from_pretrained(base_model, lora_path)
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    ip = IndicProcessor(inference=True)
    return tokenizer, merged_model, ip


def load_tts():
    """Load Indic Parler-TTS (zero-shot; not fine-tuned due to memory constraints)."""
    print("[MODEL] Loading Indic Parler-TTS ...")
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        "ai4bharat/indic-parler-tts"
    ).to(DEVICE)
    tts_tokenizer  = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
    desc_tokenizer = AutoTokenizer.from_pretrained(
        model.config.text_encoder._name_or_path
    )
    model.eval()
    return model, tts_tokenizer, desc_tokenizer


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def _load_audio_bytes(sample) -> tuple:
    audio_bytes = sample["audio"]["bytes"]
    speech, sr = sf.read(io.BytesIO(audio_bytes))
    if speech.ndim > 1:
        speech = speech.mean(axis=1)
    speech = speech.astype("float32")
    if sr != 16000:
        speech_t = torch.from_numpy(speech).unsqueeze(0)
        speech_t = torchaudio.functional.resample(speech_t, sr, 16000)
        speech = speech_t.squeeze(0).numpy()
    return speech, 16000


def transcribe_whisper(sample, processor, model) -> str:
    speech, sr = _load_audio_bytes(sample)
    if len(speech) < 400:
        return ""
    inputs = processor(speech, sampling_rate=sr, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        ids = model.generate(inputs.input_features, language="en")
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def transcribe_conformer(sample_or_path, model, lang_code: str) -> str:
    """
    Transcribe with IndicConformer-600M.
    Accepts dataset sample dict or WAV file path (for back-ASR).
    WER > 1.0 is a valid raw ratio when insertions dominate (paper §4, footnote).
    """
    if isinstance(sample_or_path, str):
        speech, sr = sf.read(sample_or_path)
        if speech.ndim > 1:
            speech = speech.mean(axis=1)
        speech = speech.astype("float32")
        if sr != 16000:
            speech_t = torch.from_numpy(speech).unsqueeze(0)
            speech_t = torchaudio.functional.resample(speech_t, sr, 16000)
            speech = speech_t.squeeze(0).numpy()
    else:
        speech, _ = _load_audio_bytes(sample_or_path)

    if len(speech) < 400:
        return ""

    speech_t = torch.from_numpy(speech).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        result = model(speech_t, lang_code, "ctc")
    text = result[0] if isinstance(result, (list, tuple)) else result
    return str(text).strip()


# ---------------------------------------------------------------------------
# MT helper
# ---------------------------------------------------------------------------

def translate(text: str, tokenizer, model, ip,
              src_lang: str, tgt_lang: str) -> str:
    if not text.strip():
        return ""
    batch = ip.preprocess_batch([text], src_lang=src_lang, tgt_lang=tgt_lang)
    inputs = tokenizer(
        batch,
        truncation=True,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True,
    ).to(DEVICE)
    with torch.no_grad():
        generated = model.generate(
            **inputs, max_length=256, num_beams=5, use_cache=True)
    decoded = tokenizer.batch_decode(
        generated, skip_special_tokens=True,
        clean_up_tokenization_spaces=True)
    return ip.postprocess_batch(decoded, lang=tgt_lang)[0].strip()


# ---------------------------------------------------------------------------
# TTS helper
# ---------------------------------------------------------------------------

def synthesize_speech(text: str, tgt_lang: str, model,
                       tts_tokenizer, desc_tokenizer,
                       save_path: str) -> bool:
    if not text or len(text.strip()) < 3:
        return False

    settings = TTS_SETTINGS[tgt_lang]
    description = (
        f"{settings['speaker']} speaks {settings['language_name']} clearly "
        "with a natural tone. Very clear studio quality recording."
    )

    try:
        desc_inputs = desc_tokenizer(description, return_tensors="pt").to(DEVICE)
        text_inputs = tts_tokenizer(text, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            output = model.generate(
                input_ids=desc_inputs.input_ids,
                attention_mask=desc_inputs.attention_mask,
                prompt_input_ids=text_inputs.input_ids,
                prompt_attention_mask=text_inputs.attention_mask,
            )

        audio = output.detach().cpu().numpy().squeeze()
        if audio.ndim > 1:
            audio = audio.flatten()
        if not np.isfinite(audio).all() or audio.size < 800:
            return False

        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        sf.write(save_path, audio.astype("float32"),
                 int(model.config.sampling_rate), subtype="PCM_16")
        return True

    except Exception as e:
        print(f"  [TTS ERROR] {e}")
        return False


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------

def prepare_data_fleurs(src_lang: str, tgt_lang: str, data_dir: str):
    """
    Fetch FLEURS train / validation / test splits and write parallel text files
    in the directory layout expected by IndicTrans2's train_lora.py:

      data_dir/
        train/{src_lang}-{tgt_lang}/train.{src_lang}
        train/{src_lang}-{tgt_lang}/train.{tgt_lang}
        dev/ ...
        test/ ...
    """
    pair = f"{src_lang}-{tgt_lang}"
    for split_name, hf_split in [
        ("train", "train"), ("dev", "validation"), ("test", "test")
    ]:
        src_ds = load_dataset("google/fleurs", FLEURS_MAP[src_lang],
                              split=hf_split, trust_remote_code=True)
        tgt_ds = load_dataset("google/fleurs", FLEURS_MAP[tgt_lang],
                              split=hf_split, trust_remote_code=True)

        tgt_dict   = {s["id"]: s["transcription"] for s in tgt_ds}
        split_dir  = os.path.join(data_dir, split_name, pair)
        os.makedirs(split_dir, exist_ok=True)

        src_file = os.path.join(split_dir, f"{split_name}.{src_lang}")
        tgt_file = os.path.join(split_dir, f"{split_name}.{tgt_lang}")

        count = 0
        with open(src_file, "w", encoding="utf-8") as fs, \
             open(tgt_file, "w", encoding="utf-8") as ft:
            for s in src_ds:
                if s["id"] in tgt_dict:
                    fs.write(s["transcription"].strip() + "\n")
                    ft.write(tgt_dict[s["id"]].strip() + "\n")
                    count += 1

        print(f"[DATA] FLEURS {split_name}: wrote {count} pairs → {split_dir}")


def prepare_data_mkb_en2indic(tgt_lang: str, data_dir: str):
    """Write MKB EN→DL text files for LoRA training (80/10/10 split).
    MKB (BhasaAnuvaad) includes source audio; text transcripts are extracted
    here for MT fine-tuning. Audio is used at inference time for ASR+back-ASR.
    """
    src_lang = "eng_Latn"
    pair     = f"{src_lang}-{tgt_lang}"
    tgt_col  = MKB_LANG_COL[tgt_lang]

    ds  = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
    ds  = ds.cast_column("audio", Audio(decode=False))

    def _has_content(row):
        audio_ok = (row["audio"] is not None and
                    row["audio"].get("bytes") is not None and
                    len(row["audio"]["bytes"]) > 0)
        return audio_ok and bool(row.get("text", "").strip()) and bool(row.get(tgt_col, "").strip())

    ds  = ds.filter(_has_content)

    import random as _random
    indices = list(range(len(ds)))
    _random.seed(42)
    _random.shuffle(indices)
    n = len(indices)

    splits_data = {
        "train": ds.select(indices[:int(0.8 * n)]),
        "dev":   ds.select(indices[int(0.8 * n): int(0.9 * n)]),
        "test":  ds.select(indices[int(0.9 * n):]),
    }

    for split_name, split_ds in splits_data.items():
        split_dir = os.path.join(data_dir, split_name, pair)
        os.makedirs(split_dir, exist_ok=True)
        with open(os.path.join(split_dir, f"{split_name}.{src_lang}"), "w") as fs, \
             open(os.path.join(split_dir, f"{split_name}.{tgt_lang}"), "w") as ft:
            for row in split_ds:
                fs.write(row["text"].strip() + "\n")
                ft.write(row[tgt_col].strip() + "\n")
        print(f"[DATA] MKB EN→{tgt_lang} {split_name}: "
              f"{len(split_ds)} pairs → {split_dir}")


def prepare_data_mkb_dl2dl(src_lang: str, tgt_lang: str, data_dir: str,
                             similarity_threshold: float = DL2DL_SIM_THRESHOLD):
    """
    Build and write MKB DL→DL aligned text files for LoRA training.

    Alignment method (Reviewer e8uB Q3 / Reviewer demw Q3):
      Model     : LaBSE  (sentence-transformers/LaBSE)
      Similarity: cosine
      Algorithm : Hungarian (linear_sum_assignment on negated similarity)
      Threshold : {threshold}  (pairs below discarded)
      Split     : 80/10/10 (random_state=42)
    Pair counts are printed for reproducibility.
    """.format(threshold=similarity_threshold)

    src_col = MKB_LANG_COL[src_lang]
    tgt_col = MKB_LANG_COL[tgt_lang]
    pair    = f"{src_lang}-{tgt_lang}"

    ds  = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
    df  = ds.to_pandas()[[src_col, tgt_col]].dropna()
    df  = df[(df[src_col].str.strip() != "") & (df[tgt_col].str.strip() != "")]

    src_texts = df[src_col].str.strip().tolist()
    tgt_texts = df[tgt_col].str.strip().tolist()

    print(f"[DATA] MKB DL→DL {src_lang}→{tgt_lang}: "
          f"{len(src_texts)} src / {len(tgt_texts)} tgt candidates")
    print(f"[DATA] Embedding model    : {LABSE_MODEL}")
    print(f"[DATA] Similarity threshold: {similarity_threshold}")

    embedder = SentenceTransformer(LABSE_MODEL)
    src_emb  = embedder.encode(src_texts, batch_size=64,
                                show_progress_bar=True, convert_to_numpy=True)
    tgt_emb  = embedder.encode(tgt_texts, batch_size=64,
                                show_progress_bar=True, convert_to_numpy=True)

    sim_matrix = util.cos_sim(src_emb, tgt_emb).numpy()
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)

    aligned_src, aligned_tgt = [], []
    for r, c in zip(row_ind, col_ind):
        if sim_matrix[r, c] >= similarity_threshold:
            aligned_src.append(src_texts[r])
            aligned_tgt.append(tgt_texts[c])

    print(f"[DATA] Pairs retained: {len(aligned_src)} / {len(row_ind)}")

    combined = list(zip(aligned_src, aligned_tgt))
    random.seed(42)
    random.shuffle(combined)
    aligned_src, aligned_tgt = zip(*combined) if combined else ([], [])

    n = len(aligned_src)
    splits_data = {
        "train": (aligned_src[: int(0.8 * n)],
                  aligned_tgt[: int(0.8 * n)]),
        "dev":   (aligned_src[int(0.8 * n): int(0.9 * n)],
                  aligned_tgt[int(0.8 * n): int(0.9 * n)]),
        "test":  (aligned_src[int(0.9 * n):],
                  aligned_tgt[int(0.9 * n):]),
    }

    for split_name, (s_list, t_list) in splits_data.items():
        split_dir = os.path.join(data_dir, split_name, pair)
        os.makedirs(split_dir, exist_ok=True)
        with open(os.path.join(split_dir, f"{split_name}.{src_lang}"), "w") as fs, \
             open(os.path.join(split_dir, f"{split_name}.{tgt_lang}"), "w") as ft:
            for s, t in zip(s_list, t_list):
                fs.write(s.strip() + "\n")
                ft.write(t.strip() + "\n")
        print(f"[DATA] MKB DL→DL {split_name}: {len(s_list)} pairs → {split_dir}")


# ---------------------------------------------------------------------------
# LoRA training (delegates to IndicTrans2's train_lora.py)
# ---------------------------------------------------------------------------

def train_lora(src_lang: str, tgt_lang: str, direction: str,
               data_dir: str, output_dir: str, indictrans2_dir: str,
               batch_size: int = LORA_DEFAULTS["batch_size"],
               grad_accum: int = LORA_DEFAULTS["grad_accum"],
               max_steps: int  = LORA_DEFAULTS["max_steps"],
               lora_r: int     = LORA_DEFAULTS["r"],
               lora_alpha: int = LORA_DEFAULTS["lora_alpha"],
               lora_dropout: float = LORA_DEFAULTS["lora_dropout"],
               lr: float           = LORA_DEFAULTS["lr"],
               warmup_steps: int   = LORA_DEFAULTS["warmup_steps"]):
    """
    Launch IndicTrans2's train_lora.py via subprocess with fully specified
    hyperparameters.

    Adapted components : attention projection layers (q_proj, v_proj,
                         k_proj, out_proj) of IndicTrans2 encoder–decoder.
    Task / loss        : seq2seq cross-entropy (same as IndicTrans2 training).
    Per-direction data sizes are printed by prepare_data_* functions above.

    Reviewer e8uB Q2: the LoRA details are now explicit and complete.
    """
    train_script = os.path.join(
        indictrans2_dir, "huggingface_interface", "train_lora.py")

    if not os.path.isfile(train_script):
        raise FileNotFoundError(
            f"train_lora.py not found at {train_script}. "
            "Clone https://github.com/AI4Bharat/IndicTrans2 and pass --indictrans2_dir.")

    base_model = MT_MODEL_NAME[direction]
    target_mods = ",".join(LORA_DEFAULTS["target_modules"])

    cmd = [
        "python", train_script,
        "--model",              base_model,
        "--src_lang_list",      src_lang,
        "--tgt_lang_list",      tgt_lang,
        "--data_dir",           data_dir,
        "--output_dir",         output_dir,
        "--batch_size",         str(batch_size),
        "--grad_accum_steps",   str(grad_accum),
        "--max_steps",          str(max_steps),
        "--lora_r",             str(lora_r),
        "--lora_alpha",         str(lora_alpha),
        "--lora_dropout",       str(lora_dropout),
        "--lora_target_modules",target_mods,
        "--learning_rate",      str(lr),
        "--lr_scheduler",       "constant_with_warmup",
        "--warmup_steps",       str(warmup_steps),
        "--weight_decay",       "0.01",
        "--label_smoothing",    "0.1",
        "--num_workers",        "2",
        "--metric_for_best_model", "eval_BLEU",
        "--greater_is_better",
        "--patience",           "10",
        "--print_samples",
    ]

    print(f"\n[TRAIN] LoRA fine-tuning:")
    print(f"  Base model     : {base_model}")
    print(f"  Target modules : {target_mods}")
    print(f"  LoRA r / alpha : {lora_r} / {lora_alpha}")
    print(f"  Dropout        : {lora_dropout}")
    print(f"  LR / schedule  : {lr} / constant_with_warmup ({warmup_steps} steps)")
    print(f"  Max steps      : {max_steps}")
    print(f"  Effective batch: {batch_size * grad_accum}")
    print(f"  Output dir     : {output_dir}")

    result = subprocess.run(cmd, check=True)
    print("[TRAIN] LoRA training finished.")
    return result


# ---------------------------------------------------------------------------
# Load test texts written by prepare_data_* functions
# ---------------------------------------------------------------------------

def load_test_texts(data_dir: str, src_lang: str, tgt_lang: str):
    pair      = f"{src_lang}-{tgt_lang}"
    split_dir = os.path.join(data_dir, "test", pair)
    with open(os.path.join(split_dir, f"test.{src_lang}"), encoding="utf-8") as f:
        src_texts = [l.strip() for l in f if l.strip()]
    with open(os.path.join(split_dir, f"test.{tgt_lang}"), encoding="utf-8") as f:
        tgt_texts = [l.strip() for l in f if l.strip()]
    return src_texts, tgt_texts


# ---------------------------------------------------------------------------
# Per-component ASR diagnostic
# ---------------------------------------------------------------------------

def compute_asr_wer(asr_texts, ref_transcripts, label="ASR"):
    if not asr_texts or not ref_transcripts:
        return None
    wer_val = hf_evaluate.load("wer").compute(
        predictions=asr_texts, references=ref_transcripts)
    print(f"[COMPONENT DIAG] {label} WER (raw ratio; >1.0 possible): {wer_val:.4f}")
    return round(wer_val, 4)


# ---------------------------------------------------------------------------
# Evaluation (5 metrics for ALL systems)
# ---------------------------------------------------------------------------

def evaluate_pipeline(predictions, references, audio_paths, tgt_lang,
                       backasr_model, src_texts=None, has_audio_eval=True,
                       system_label="Cascaded-FineTuned"):
    """
    Compute BLEU, chrF++, COMET, WER, CER.

    All five metrics are computed for every system.
    chrF++ and COMET require only text (predictions + references + src),
    so they are available for both cascaded and E2E systems.
    WER/CER require generated audio; for MKB text-only mode they are N/A.

    WER interpretation (Reviewer JJSM Q1, Reviewer e8uB Q5):
      Raw ratio = (S + D + I) / N where S=substitutions, D=deletions,
      I=insertions, N=reference tokens. Values > 1.0 arise when the
      back-ASR model produces many spurious tokens (insertions).
      This is the standard HuggingFace `evaluate` WER definition.
    """
    print(f"\n{'='*55}")
    print(f"EVALUATION  [{system_label}]  |  {len(predictions)} samples")
    print(f"{'='*55}")

    if not predictions:
        print("[WARN] No predictions to evaluate.")
        return {}

    if src_texts is None:
        src_texts = [""] * len(predictions)

    # BLEU
    bleu_score = sacrebleu.corpus_bleu(predictions, [references]).score
    print(f"BLEU   : {bleu_score:.2f}")

    # chrF++
    chrf_score = CHRF().corpus_score(predictions, [references]).score
    print(f"chrF++ : {chrf_score:.2f}")

    # COMET (wmt22-comet-da)
    comet_path  = download_model("Unbabel/wmt22-comet-da")
    comet_model = load_from_checkpoint(comet_path)
    comet_data  = [
        {"src": s, "mt": p, "ref": r}
        for s, p, r in zip(src_texts, predictions, references)
    ]
    comet_out   = comet_model.predict(
        comet_data, batch_size=8,
        gpus=1 if DEVICE == "cuda" else 0)
    comet_score = comet_out["system_score"]
    print(f"COMET  : {comet_score:.4f}")

    results = {
        "system":  system_label,
        "BLEU":    round(bleu_score, 2),
        "chrF++":  round(chrf_score, 2),
        "COMET":   round(comet_score, 4),
        "WER":     "N/A",
        "CER":     "N/A",
    }

    # Back-ASR WER / CER
    if has_audio_eval and audio_paths:
        print("\n[EVAL] Back-ASR evaluation (IndicConformer) ...")
        tgt_code = ASR_LANG_MAP[tgt_lang]
        recovered, valid_refs = [], []

        for wav_path, ref in zip(audio_paths, references):
            text = transcribe_conformer(wav_path, backasr_model, tgt_code)
            if text:
                recovered.append(text)
                valid_refs.append(ref)

        if recovered:
            wer_val = hf_evaluate.load("wer").compute(
                predictions=recovered, references=valid_refs)
            cer_val = hf_evaluate.load("cer").compute(
                predictions=recovered, references=valid_refs)
            print(f"WER    : {wer_val:.4f}  "
                  f"(raw ratio; >1.0 possible when insertions dominate)")
            print(f"CER    : {cer_val:.4f}")
            results["WER"] = round(wer_val, 4)
            results["CER"] = round(cer_val, 4)
    else:
        print("[EVAL] No audio (MKB text-only). WER/CER = N/A.")

    print(f"\n[RESULT] {results}")
    return results


# ---------------------------------------------------------------------------
# Inference with fine-tuned MT
# ---------------------------------------------------------------------------

def _load_fleurs_parallel_for_inference(src_lang, tgt_lang, split="test"):
    """Load FLEURS test split with audio aligned by ID."""
    src_ds = load_dataset("google/fleurs", FLEURS_MAP[src_lang],
                          split=split, trust_remote_code=True)
    tgt_ds = load_dataset("google/fleurs", FLEURS_MAP[tgt_lang],
                          split=split, trust_remote_code=True)
    src_ds = src_ds.cast_column("audio", Audio(decode=False))

    tgt_dict = {s["id"]: s for s in tgt_ds}
    aligned_src, aligned_tgt = [], []
    for s in src_ds:
        if s["id"] in tgt_dict:
            aligned_src.append(s)
            aligned_tgt.append(tgt_dict[s["id"]])
    print(f"[DATA] FLEURS test: aligned {len(aligned_src)} samples "
          f"({src_lang}→{tgt_lang})")
    return aligned_src, aligned_tgt


def run_finetuned_pipeline(src_lang: str, tgt_lang: str,
                            lora_path: str, data_dir: str,
                            dataset: str = "fleurs",
                            output_dir: str = None,
                            save_results: bool = True):
    """
    Load the LoRA-merged MT, run the full cascaded S2S pipeline, and evaluate.

    For FLEURS: audio → ASR → MT(fine-tuned) → TTS → back-ASR evaluation
    For MKB   : text  →       MT(fine-tuned) → TTS  (no audio; WER/CER=N/A)
    """
    is_en_src = (src_lang == "eng_Latn")
    direction = "en_indic" if is_en_src else "indic_indic"

    label = f"Cascaded-FineTuned | {src_lang}→{tgt_lang} | {dataset}"
    print(f"\n{'='*60}\n{label}\n{'='*60}")

    # --- Load models ---
    if is_en_src:
        whisper_proc, whisper_model = load_whisper()
        conformer_model = None
    else:
        whisper_proc = whisper_model = None
        conformer_model = load_indic_conformer()

    backasr_conformer = (
        conformer_model if conformer_model is not None else load_indic_conformer()
    )

    mt_tokenizer, mt_model, ip = load_finetuned_mt(direction, lora_path)
    tts_model, tts_tokenizer, desc_tokenizer = load_tts()

    if output_dir is None:
        output_dir = f"outputs/finetuned/{src_lang}_to_{tgt_lang}_{dataset}"
    os.makedirs(output_dir, exist_ok=True)

    # --- Load data ---
    if dataset == "fleurs":
        src_samples, tgt_samples = _load_fleurs_parallel_for_inference(
            src_lang, tgt_lang)
        has_audio = True
    else:
        if is_en_src:
            # MKB EN->DL: load audio samples directly (BhasaAnuvaad has audio)
            mkb_ds = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
            mkb_ds = mkb_ds.cast_column("audio", Audio(decode=False))
            tgt_col = MKB_LANG_COL[tgt_lang]

            def _has_content(row):
                audio_ok = (row["audio"] is not None and
                            row["audio"].get("bytes") is not None and
                            len(row["audio"]["bytes"]) > 0)
                return audio_ok and bool(row.get("text", "").strip()) and bool(row.get(tgt_col, "").strip())

            import random as _random
            mkb_ds = mkb_ds.filter(_has_content)
            indices = list(range(len(mkb_ds)))
            _random.seed(42); _random.shuffle(indices)
            n_all = len(indices)
            test_idx = indices[int(0.9 * n_all):]
            test_ds  = mkb_ds.select(test_idx)
            src_samples = list(test_ds)
            tgt_samples = [{"transcription": row[tgt_col].strip()} for row in test_ds]
            has_audio   = True
        else:
            # DL->DL MKB: text-only (no source Dravidian audio column)
            src_texts_raw, tgt_texts_raw = load_test_texts(data_dir, src_lang, tgt_lang)
            src_samples = [{"_text": t} for t in src_texts_raw]
            tgt_samples = [{"transcription": t} for t in tgt_texts_raw]
            has_audio   = False

    predictions, references, audio_paths = [], [], []
    src_texts_for_comet = []       # kept in sync with predictions
    asr_outputs_all, ref_transcripts_all = [], []   # for diagnostic ASR WER
    n = len(src_samples)

    for i in tqdm(range(n), desc="Processing"):

        # Stage 1: ASR
        if has_audio:
            s    = src_samples[i]
            ref  = tgt_samples[i].get("transcription", tgt_samples[i].get("_text", ""))
            ref_src = s.get("transcription", s.get("text", ""))

            if is_en_src:
                asr_text = transcribe_whisper(s, whisper_proc, whisper_model)
            else:
                asr_text = transcribe_conformer(
                    s, conformer_model, ASR_LANG_MAP[src_lang])

            if asr_text and ref_src:
                asr_outputs_all.append(asr_text)
                ref_transcripts_all.append(ref_src)
        else:
            asr_text = src_samples[i].get("_text", "")
            ref      = tgt_samples[i].get("transcription", "")

        if not asr_text.strip():
            continue

        # Stage 2: MT (fine-tuned)
        translated = translate(asr_text, mt_tokenizer, mt_model, ip,
                               src_lang, tgt_lang)
        if not translated.strip():
            continue

        # Stage 3: TTS
        save_path = os.path.join(output_dir, f"{i:05d}.wav")
        ok = synthesize_speech(translated, tgt_lang, tts_model,
                               tts_tokenizer, desc_tokenizer, save_path)
        if not ok:
            continue

        predictions.append(translated)
        references.append(ref)
        audio_paths.append(save_path)
        src_texts_for_comet.append(asr_text)   # in sync with predictions

    print(f"\n[INFO] Processed {len(predictions)} / {n} samples")

    # Per-component ASR WER (Reviewer e8uB Q4)
    if asr_outputs_all and ref_transcripts_all and has_audio:
        compute_asr_wer(
            asr_outputs_all,
            ref_transcripts_all,
            label=f"SRC-ASR ({src_lang})")

    results = evaluate_pipeline(
        predictions, references, audio_paths,
        tgt_lang, backasr_conformer,
        src_texts=src_texts_for_comet if src_texts_for_comet else None,
        has_audio_eval=has_audio,
        system_label=label,
    )

    if save_results and results:
        out_json = os.path.join(
            output_dir, f"results_{src_lang}_{tgt_lang}_{dataset}.json")
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[INFO] Results saved to {out_json}")

    return predictions, references, audio_paths, results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tuned cascaded S2S for Dravidian languages")
    parser.add_argument("--src", default="eng_Latn",
                        choices=list(FLEURS_MAP.keys()))
    parser.add_argument("--tgt", default="tel_Telu",
                        choices=list(TTS_SETTINGS.keys()))
    parser.add_argument("--dataset", default="fleurs", choices=["fleurs", "mkb"])
    parser.add_argument("--indictrans2_dir", required=True,
                        help="Path to cloned IndicTrans2 repo "
                             "(https://github.com/AI4Bharat/IndicTrans2)")
    parser.add_argument("--data_dir", default="./lora_data",
                        help="Where to write train/dev/test text files")
    parser.add_argument("--lora_output_dir", default="./lora_output",
                        help="Where to save LoRA checkpoints")
    parser.add_argument("--output_dir", default=None,
                        help="Where to save generated WAVs")
    # LoRA hyperparameters (match paper §3)
    parser.add_argument("--max_steps",    type=int,   default=LORA_DEFAULTS["max_steps"])
    parser.add_argument("--lora_r",       type=int,   default=LORA_DEFAULTS["r"])
    parser.add_argument("--lora_alpha",   type=int,   default=LORA_DEFAULTS["lora_alpha"])
    parser.add_argument("--lora_dropout", type=float, default=LORA_DEFAULTS["lora_dropout"])
    parser.add_argument("--lr",           type=float, default=LORA_DEFAULTS["lr"])
    parser.add_argument("--warmup_steps", type=int,   default=LORA_DEFAULTS["warmup_steps"])
    parser.add_argument("--batch_size",   type=int,   default=LORA_DEFAULTS["batch_size"])
    parser.add_argument("--grad_accum",   type=int,   default=LORA_DEFAULTS["grad_accum"])
    parser.add_argument("--no_save", action="store_true")
    args = parser.parse_args()

    is_en    = (args.src == "eng_Latn")
    direction = "en_indic" if is_en else "indic_indic"

    # Step 1: Prepare data
    print("\n[STEP 1] Preparing data ...")
    if args.dataset == "fleurs":
        prepare_data_fleurs(args.src, args.tgt, args.data_dir)
    elif is_en:
        prepare_data_mkb_en2indic(args.tgt, args.data_dir)
    else:
        prepare_data_mkb_dl2dl(args.src, args.tgt, args.data_dir)

    # Step 2: LoRA training
    print("\n[STEP 2] LoRA fine-tuning ...")
    train_lora(
        src_lang=args.src, tgt_lang=args.tgt, direction=direction,
        data_dir=args.data_dir, output_dir=args.lora_output_dir,
        indictrans2_dir=args.indictrans2_dir,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        max_steps=args.max_steps, lora_r=args.lora_r,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        lr=args.lr, warmup_steps=args.warmup_steps,
    )

    # Step 3: Inference + evaluation
    print("\n[STEP 3] Fine-tuned inference + evaluation ...")
    _, _, _, results = run_finetuned_pipeline(
        src_lang=args.src, tgt_lang=args.tgt,
        lora_path=args.lora_output_dir,
        data_dir=args.data_dir,
        dataset=args.dataset,
        output_dir=args.output_dir,
        save_results=not args.no_save,
    )
    print("\n[DONE]", results)
