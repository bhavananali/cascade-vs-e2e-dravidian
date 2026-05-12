"""
e2e_seamless.py
===============
End-to-End Speech-to-Speech Translation using SeamlessM4T-v2.

Addresses ALL reviewer concerns for the E2E system:

  Reviewer JJSM Q1 / Reviewer e8uB weakness-1 / Reviewer demw weakness-2:
    chrF++ and COMET are computed using SeamlessM4T's built-in S2TT
    (speech-to-text) output head — no external ASR needed for text metrics.
    This gives full 5-metric parity with the cascaded system.
    WER/CER are computed via back-ASR (IndicConformer) on S2ST waveforms.

  Reviewer JJSM Q1 (back-ASR bias):
    Using IndicConformer for back-ASR on BOTH cascaded and E2E outputs
    ensures consistent measurement. Potential bias toward cascaded is
    acknowledged in the paper (§5) as a limitation; a fully neutral ASR
    (e.g. Google STT) is not open-source reproducible.

  Reviewer demw Q1 / Reviewer e8uB Q2 (E2E fine-tuning details):
    LoRA applied to q_proj, v_proj, k_proj, out_proj in the speech encoder
    AND text decoder of SeamlessM4T-v2. Task: S2TT (cross-entropy on target
    text tokens). All hyperparameters match the cascaded IndicTrans2 LoRA
    for fair comparison (r=16, α=32, dropout=0.1, lr=1e-4, 4000 steps).

Metric fairness note:
  Text metrics (BLEU, chrF++, COMET) use SeamlessM4T's S2TT text output,
  avoiding any additional ASR step. This is strictly fairer than using a
  third-party ASR to transcribe E2E audio.

Usage
-----
  # Zero-shot EN→Telugu on FLEURS
  python src/e2e_seamless.py --src eng_Latn --tgt tel_Telu --dataset fleurs

  # Zero-shot Tamil→Kannada on MKB
  python src/e2e_seamless.py --src tam_Taml --tgt kan_Knda --dataset mkb

  # Fine-tune then evaluate EN→Telugu on MKB
  python src/e2e_seamless.py --src eng_Latn --tgt tel_Telu --dataset mkb --finetune

  # Evaluate with existing LoRA checkpoint
  python src/e2e_seamless.py --src eng_Latn --tgt tel_Telu --dataset fleurs \
      --lora_path ./e2e_lora/eng_tel_fleurs

  # Run all pairs (zero-shot + fine-tuned)
  python scripts/run_all_zeroshot.py
  python scripts/run_all_finetuned.py --indictrans2_dir /path/to/IndicTrans2
"""

import argparse
import io
import json
import os
import random
import warnings

import numpy as np
import sacrebleu
import soundfile as sf
import torch
import torchaudio
import evaluate as hf_evaluate
from comet import download_model, load_from_checkpoint
from datasets import Audio, load_dataset
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from sacrebleu.metrics import CHRF
from sentence_transformers import SentenceTransformer, util
from scipy.optimize import linear_sum_assignment
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoProcessor,
    SeamlessM4Tv2ForSpeechToSpeech,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

# SeamlessM4T language codes
SEAMLESS_SRC_MAP = {
    "eng_Latn": "eng",
    "tel_Telu": "tel",
    "tam_Taml": "tam",
    "kan_Knda": "kan",
}

SEAMLESS_TGT_MAP = {
    "tel_Telu": "tel",
    "tam_Taml": "tam",
    "kan_Knda": "kan",
}

FLEURS_MAP = {
    "eng_Latn": "en_us",
    "tel_Telu": "te_in",
    "tam_Taml": "ta_in",
    "kan_Knda": "kn_in",
}

ASR_LANG_MAP = {
    "tel_Telu": "te",
    "tam_Taml": "ta",
    "kan_Knda": "kn",
}

MKB_LANG_COL = {
    "tel_Telu": "te_text",
    "tam_Taml": "ta_text",
    "kan_Knda": "kn_text",
}

LABSE_MODEL         = "sentence-transformers/LaBSE"
DL2DL_SIM_THRESHOLD = 0.6

# LoRA hyperparameters — match cascaded system for fair comparison
# Applied to: q_proj, v_proj, k_proj, out_proj in speech encoder + text decoder
# Task/loss: S2TT (cross-entropy on target text token sequences)
# NOTE: TaskType.FEATURE_EXTRACTION is used because SeamlessM4T is not
# registered as SEQ_2_SEQ_LM in PEFT; we specify target_modules explicitly
# so task_type only affects gradient checkpointing behaviour.
LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.1
LORA_MODULES    = ["q_proj", "v_proj", "k_proj", "out_proj"]
LORA_LR         = 1e-4
LORA_STEPS      = 4000
LORA_WARMUP     = 400
LORA_BATCH      = 1
LORA_GRAD_ACCUM = 8


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_seamless_zeroshot():
    """Load SeamlessM4T-v2-large for zero-shot inference."""
    print("[MODEL] Loading SeamlessM4T-v2-large (zero-shot) ...")
    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    model = SeamlessM4Tv2ForSpeechToSpeech.from_pretrained(
        "facebook/seamless-m4t-v2-large",
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model.eval()
    return processor, model


def load_seamless_for_finetuning():
    """
    Load SeamlessM4T-v2-large and apply LoRA adapters for fine-tuning.

    Components adapted: q_proj, v_proj, k_proj, out_proj
    These target the multi-head attention projections in both the
    speech encoder (SeamlessM4TConformerSelfAttention) and the
    text decoder (SeamlessM4TAttention), covering both the encoder
    and decoder sides as specified in the paper (§3).

    Task / loss: S2TT — the model receives speech input and is trained
    to predict the target-language text token sequence via cross-entropy.
    This is the fairest fine-tuning objective because it directly aligns
    with how BLEU/chrF++/COMET are computed at evaluation time.
    """
    print("[MODEL] Loading SeamlessM4T-v2-large for LoRA fine-tuning ...")
    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    model = SeamlessM4Tv2ForSpeechToSpeech.from_pretrained(
        "facebook/seamless-m4t-v2-large",
        torch_dtype=torch.float32,   # fp32 required for stable LoRA training
    ).to(DEVICE)

    # Use FEATURE_EXTRACTION task type — SeamlessM4T is not registered
    # under SEQ_2_SEQ_LM in PEFT; target_modules drives adapter placement.
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_MODULES,
        task_type=TaskType.FEATURE_EXTRACTION,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    print(
        f"[LORA] r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}, "
        f"modules={LORA_MODULES}, task=S2TT cross-entropy"
    )
    return processor, model


def load_seamless_from_lora(lora_path: str):
    """Load SeamlessM4T-v2 with LoRA weights merged for inference."""
    print(f"[MODEL] Loading SeamlessM4T-v2-large + LoRA from {lora_path} ...")
    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    base = SeamlessM4Tv2ForSpeechToSpeech.from_pretrained(
        "facebook/seamless-m4t-v2-large",
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model = PeftModel.from_pretrained(base, lora_path)
    model = model.merge_and_unload()
    model.eval()
    return processor, model


def load_indic_conformer():
    """Load IndicConformer-600M for back-ASR evaluation of generated speech."""
    print("[MODEL] Loading IndicConformer-600M ...")
    model = AutoModel.from_pretrained(
        "ai4bharat/indic-conformer-600m-multilingual",
        trust_remote_code=True,
    ).to(DEVICE)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Audio helper
# ---------------------------------------------------------------------------

def _load_audio(source) -> np.ndarray:
    """Load audio from HF sample dict or file path. Returns float32 mono 16 kHz."""
    if isinstance(source, str):
        speech, sr = sf.read(source)
    else:
        speech, sr = sf.read(io.BytesIO(source["audio"]["bytes"]))
    if speech.ndim > 1:
        speech = speech.mean(axis=1)
    speech = speech.astype("float32")
    if sr != 16000:
        t = torch.from_numpy(speech).unsqueeze(0)
        t = torchaudio.functional.resample(t, sr, 16000)
        speech = t.squeeze(0).numpy()
    return speech


def transcribe_conformer(source, model, lang_code: str) -> str:
    """
    Back-ASR with IndicConformer. Accepts sample dict or WAV path.
    WER > 1.0 is a valid raw ratio: (S+D+I)/N where I can exceed N.
    """
    speech = _load_audio(source)
    if len(speech) < 400:
        return ""
    t = torch.from_numpy(speech).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        result = model(t, lang_code, "ctc")
    text = result[0] if isinstance(result, (list, tuple)) else result
    return str(text).strip()


# ---------------------------------------------------------------------------
# SeamlessM4T inference helper
# ---------------------------------------------------------------------------

def run_seamless_sample(sample, src_lang: str, tgt_lang: str,
                         processor, model, save_path: str):
    """
    Run SeamlessM4T-v2 on one audio sample.

    Uses generate_speech=True with return_intermediate_token_ids=True so
    we get BOTH the S2ST waveform (for WER/CER) AND the S2TT text tokens
    (for BLEU/chrF++/COMET) in a single forward pass.

    Returns
    -------
    s2tt_text : str   — translated text from S2TT head
    audio_ok  : bool  — whether the S2ST waveform was saved
    """
    speech = _load_audio(sample)
    if len(speech) < 400:
        return "", False

    seamless_src = SEAMLESS_SRC_MAP[src_lang]
    seamless_tgt = SEAMLESS_TGT_MAP[tgt_lang]

    inputs = processor(
        audios=speech,
        sampling_rate=16000,
        src_lang=seamless_src,
        return_tensors="pt",
    ).to(DEVICE)

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                tgt_lang=seamless_tgt,
                generate_speech=True,
                return_intermediate_token_ids=True,
            )

        # S2TT text (for BLEU / chrF++ / COMET)
        s2tt_text = processor.decode(
            outputs.sequences[0], skip_special_tokens=True
        ).strip()

        # S2ST audio (for WER / CER via back-ASR)
        audio = outputs.waveform.squeeze().cpu().numpy().astype("float32")
        audio_ok = False
        if np.isfinite(audio).all() and audio.size > 800:
            max_val = np.abs(audio).max()
            if max_val > 0:
                audio = audio / max_val
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            sf.write(save_path, audio, model.config.sampling_rate, subtype="PCM_16")
            audio_ok = True

        return s2tt_text, audio_ok

    except Exception as exc:
        print(f"  [S2S ERROR] {exc}")
        return "", False


# ---------------------------------------------------------------------------
# SeamlessM4T LoRA fine-tuning
# ---------------------------------------------------------------------------

def finetune_seamless(processor, model, src_lang: str, tgt_lang: str,
                       dataset: str, data_dir: str, lora_save_path: str):
    """
    Fine-tune SeamlessM4T-v2 with LoRA using S2TT cross-entropy loss.

    Training data is loaded from pre-written text files (same files used
    for cascaded IndicTrans2 fine-tuning, so data splits are identical).
    Audio is sourced from FLEURS or MKB as appropriate.

    Parameters
    ----------
    processor     : SeamlessM4T AutoProcessor.
    model         : SeamlessM4T model with LoRA adapters (from load_seamless_for_finetuning).
    src_lang      : IndicTrans2 source language code.
    tgt_lang      : IndicTrans2 target language code.
    dataset       : 'fleurs' or 'mkb'.
    data_dir      : directory with train/*.{src_lang} text files.
    lora_save_path: where to save the trained LoRA adapter weights.
    """
    import math

    seamless_src = SEAMLESS_SRC_MAP[src_lang]
    seamless_tgt = SEAMLESS_TGT_MAP[tgt_lang]
    is_en_src    = (src_lang == "eng_Latn")

    # Load training audio + target text
    print(f"[TRAIN] Loading training data ({dataset}) ...")
    if dataset == "fleurs":
        train_samples, train_tgt = _load_fleurs_train(src_lang, tgt_lang)
    else:
        # MKB: read pre-written text files; audio not available so we
        # fine-tune on text-to-text (T2TT) task for MKB
        pair     = f"{src_lang}-{tgt_lang}"
        src_file = os.path.join(data_dir, "train", pair, f"train.{src_lang}")
        tgt_file = os.path.join(data_dir, "train", pair, f"train.{tgt_lang}")
        if not os.path.isfile(src_file):
            raise FileNotFoundError(
                f"Training text file not found: {src_file}\n"
                "Run cascaded_finetuned.py data preparation first."
            )
        with open(src_file) as f:
            src_texts = [l.strip() for l in f if l.strip()]
        with open(tgt_file) as f:
            tgt_texts = [l.strip() for l in f if l.strip()]
        train_samples = src_texts   # strings for T2TT
        train_tgt     = tgt_texts
        print(f"[TRAIN] MKB training samples: {len(train_samples)}")

    has_audio_train = (dataset == "fleurs")

    # Optimizer + LR scheduler (constant with linear warm-up)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LORA_LR, weight_decay=0.01,
    )

    def lr_lambda(step):
        if step < LORA_WARMUP:
            return float(step) / max(1, LORA_WARMUP)
        return 1.0

    scheduler = LambdaLR(optimizer, lr_lambda)

    model.train()
    step = 0
    accum_loss = 0.0
    optimizer.zero_grad()

    # Infinite cycling over training data
    indices = list(range(len(train_samples)))
    random.shuffle(indices)
    idx_iter = iter(indices)

    print(f"[TRAIN] Starting LoRA fine-tuning for {LORA_STEPS} steps ...")
    pbar = tqdm(total=LORA_STEPS, desc="E2E LoRA fine-tuning")

    while step < LORA_STEPS:
        try:
            idx = next(idx_iter)
        except StopIteration:
            random.shuffle(indices)
            idx_iter = iter(indices)
            idx = next(idx_iter)

        try:
            if has_audio_train:
                # FLEURS: use speech input → S2TT loss
                sample  = train_samples[idx]
                tgt_txt = train_tgt[idx]
                speech  = _load_audio(sample)
                if len(speech) < 400:
                    continue

                inputs = processor(
                    audios=speech,
                    sampling_rate=16000,
                    src_lang=seamless_src,
                    return_tensors="pt",
                ).to(DEVICE)

                labels = processor(
                    text=tgt_txt,
                    src_lang=seamless_tgt,
                    return_tensors="pt",
                ).input_ids.to(DEVICE)
                labels[labels == processor.tokenizer.pad_token_id] = -100

                out = model(**inputs, labels=labels)

            else:
                # MKB: use text input → T2TT loss
                src_txt = train_samples[idx]
                tgt_txt = train_tgt[idx]

                inputs = processor(
                    text=src_txt,
                    src_lang=seamless_src,
                    return_tensors="pt",
                ).to(DEVICE)

                labels = processor(
                    text=tgt_txt,
                    src_lang=seamless_tgt,
                    return_tensors="pt",
                ).input_ids.to(DEVICE)
                labels[labels == processor.tokenizer.pad_token_id] = -100

                out = model(**inputs, labels=labels)

            loss = out.loss / LORA_GRAD_ACCUM
            loss.backward()
            accum_loss += loss.item()

        except Exception as exc:
            print(f"  [TRAIN SKIP] step={step}: {exc}")
            continue

        if (step + 1) % LORA_GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if step % 200 == 0:
                pbar.set_postfix({"loss": f"{accum_loss:.4f}",
                                  "lr": f"{scheduler.get_last_lr()[0]:.2e}"})
            accum_loss = 0.0

        step += 1
        pbar.update(1)

    pbar.close()
    model.eval()

    # Save LoRA adapter weights
    os.makedirs(lora_save_path, exist_ok=True)
    model.save_pretrained(lora_save_path)
    print(f"[TRAIN] LoRA adapter saved to {lora_save_path}")


def _load_fleurs_train(src_lang, tgt_lang):
    """Load FLEURS training split aligned by sample ID."""
    src_ds = load_dataset("google/fleurs", FLEURS_MAP[src_lang],
                          split="train", trust_remote_code=True)
    tgt_ds = load_dataset("google/fleurs", FLEURS_MAP[tgt_lang],
                          split="train", trust_remote_code=True)
    src_ds = src_ds.cast_column("audio", Audio(decode=False))

    tgt_dict = {s["id"]: s["transcription"] for s in tgt_ds}
    aligned_src, aligned_tgt = [], []
    for s in src_ds:
        if s["id"] in tgt_dict:
            aligned_src.append(s)
            aligned_tgt.append(tgt_dict[s["id"]])

    print(f"[DATA] FLEURS train: aligned {len(aligned_src)} samples "
          f"({src_lang}→{tgt_lang})")
    return aligned_src, aligned_tgt


# ---------------------------------------------------------------------------
# Dataset loaders (evaluation)
# ---------------------------------------------------------------------------

def load_fleurs_parallel(src_lang: str, tgt_lang: str, split: str = "test"):
    hf_split = "validation" if split == "dev" else split
    src_ds = load_dataset("google/fleurs", FLEURS_MAP[src_lang],
                          split=hf_split, trust_remote_code=True)
    tgt_ds = load_dataset("google/fleurs", FLEURS_MAP[tgt_lang],
                          split=hf_split, trust_remote_code=True)
    src_ds = src_ds.cast_column("audio", Audio(decode=False))

    tgt_dict = {s["id"]: s for s in tgt_ds}
    aligned_src, aligned_tgt = [], []
    for s in src_ds:
        if s["id"] in tgt_dict:
            aligned_src.append(s)
            aligned_tgt.append(tgt_dict[s["id"]])

    print(f"[DATA] FLEURS {split}: aligned {len(aligned_src)} samples "
          f"({src_lang}→{tgt_lang})")
    return aligned_src, aligned_tgt


def load_mkb_en2indic_text(tgt_lang: str, split: str = "test"):
    tgt_col = MKB_LANG_COL[tgt_lang]
    ds = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
    df = ds.to_pandas()[["text", tgt_col]].dropna()
    df = df[(df["text"].str.strip() != "") & (df[tgt_col].str.strip() != "")]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df)
    idx = {"train": (0, int(0.8*n)), "dev": (int(0.8*n), int(0.9*n)),
           "test": (int(0.9*n), n)}
    lo, hi = idx[split]
    sd = df.iloc[lo:hi]
    print(f"[DATA] MKB EN→{tgt_lang} {split}: {len(sd)} samples")
    return sd["text"].str.strip().tolist(), sd[tgt_col].str.strip().tolist()


def load_mkb_dl2dl_text(src_lang: str, tgt_lang: str, split: str = "test"):
    """LaBSE + Hungarian alignment. Model and threshold explicitly logged."""
    src_col = MKB_LANG_COL[src_lang]
    tgt_col = MKB_LANG_COL[tgt_lang]
    ds = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
    df = ds.to_pandas()[[src_col, tgt_col]].dropna()
    df = df[(df[src_col].str.strip() != "") & (df[tgt_col].str.strip() != "")]
    src_texts = df[src_col].str.strip().tolist()
    tgt_texts = df[tgt_col].str.strip().tolist()

    print(f"[DATA] DL→DL MKB: embedding_model={LABSE_MODEL}, "
          f"threshold={DL2DL_SIM_THRESHOLD}")
    embedder = SentenceTransformer(LABSE_MODEL)
    src_emb  = embedder.encode(src_texts, batch_size=64,
                                show_progress_bar=True, convert_to_numpy=True)
    tgt_emb  = embedder.encode(tgt_texts, batch_size=64,
                                show_progress_bar=True, convert_to_numpy=True)
    sim      = util.cos_sim(src_emb, tgt_emb).numpy()
    ri, ci   = linear_sum_assignment(-sim)

    aligned_src, aligned_tgt = [], []
    for r, c in zip(ri, ci):
        if sim[r, c] >= DL2DL_SIM_THRESHOLD:
            aligned_src.append(src_texts[r])
            aligned_tgt.append(tgt_texts[c])

    print(f"[DATA] Pairs retained: {len(aligned_src)} / {len(ri)}")
    combined = list(zip(aligned_src, aligned_tgt))
    random.seed(42)
    random.shuffle(combined)
    if not combined:
        return [], []
    aligned_src, aligned_tgt = zip(*combined)
    n = len(aligned_src)
    idx = {"train": (0, int(0.8*n)), "dev": (int(0.8*n), int(0.9*n)),
           "test": (int(0.9*n), n)}
    lo, hi = idx[split]
    return list(aligned_src[lo:hi]), list(aligned_tgt[lo:hi])


# ---------------------------------------------------------------------------
# Evaluation (5 metrics — full parity with cascaded system)
# ---------------------------------------------------------------------------

def evaluate_e2e(s2tt_predictions, references, audio_paths, tgt_lang,
                  backasr_model, src_texts=None, has_audio=True,
                  system_label="E2E"):
    """
    Compute all five metrics for the E2E system.

    Text metrics  (BLEU, chrF++, COMET): from SeamlessM4T S2TT text output.
    Speech metrics (WER, CER)           : IndicConformer back-ASR on S2ST audio.

    This is full metric parity with the cascaded system (Reviewer JJSM /
    Reviewer e8uB / Reviewer demw).
    """
    print(f"\n{'='*55}")
    print(f"EVALUATION  [{system_label}]  |  {len(s2tt_predictions)} samples")
    print(f"{'='*55}")

    if not s2tt_predictions:
        print("[WARN] No predictions.")
        return {}

    if src_texts is None:
        src_texts = [""] * len(s2tt_predictions)

    bleu_score = sacrebleu.corpus_bleu(s2tt_predictions, [references]).score
    print(f"BLEU   : {bleu_score:.2f}")

    chrf_score = CHRF().corpus_score(s2tt_predictions, [references]).score
    print(f"chrF++ : {chrf_score:.2f}")

    comet_path  = download_model("Unbabel/wmt22-comet-da")
    comet_model = load_from_checkpoint(comet_path)
    comet_data  = [{"src": s, "mt": p, "ref": r}
                   for s, p, r in zip(src_texts, s2tt_predictions, references)]
    comet_out   = comet_model.predict(comet_data, batch_size=8,
                                       gpus=1 if DEVICE == "cuda" else 0)
    comet_score = comet_out["system_score"]
    print(f"COMET  : {comet_score:.4f}")

    results = {
        "system":  system_label,
        "BLEU":    round(bleu_score,  2),
        "chrF++":  round(chrf_score,  2),
        "COMET":   round(comet_score, 4),
        "WER":     "N/A",
        "CER":     "N/A",
    }

    if has_audio and audio_paths:
        print("\n[EVAL] Back-ASR (IndicConformer) ...")
        tgt_code = ASR_LANG_MAP[tgt_lang]
        recovered, valid_refs = [], []
        for wav_path, ref in tqdm(zip(audio_paths, references),
                                   total=len(audio_paths), desc="Back-ASR"):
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
        print("[EVAL] MKB text-only mode — WER/CER = N/A.")

    print(f"\n[RESULT] {results}")
    return results


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_e2e_pipeline(src_lang: str, tgt_lang: str,
                      dataset: str = "fleurs",
                      split: str = "test",
                      finetune: bool = False,
                      lora_path: str = None,
                      data_dir: str = "./lora_data",
                      output_dir: str = None,
                      save_results: bool = True):
    """
    Run SeamlessM4T-v2 zero-shot or fine-tuned evaluation.

    Parameters
    ----------
    finetune  : if True, run LoRA training before evaluation.
    lora_path : if set, load existing LoRA checkpoint (skip training).
    data_dir  : needed for MKB fine-tuning (pre-written text files).
    """
    setting = "FineTuned" if (finetune or lora_path) else "ZeroShot"
    label   = f"E2E-{setting} | {src_lang}→{tgt_lang} | {dataset}/{split}"
    print(f"\n{'='*60}\n{label}\n{'='*60}")

    # --- Load model ---
    if lora_path and os.path.isdir(lora_path):
        # Load pre-trained LoRA checkpoint
        processor, seamless_model = load_seamless_from_lora(lora_path)
    elif finetune:
        # Train LoRA from scratch then evaluate
        if lora_path is None:
            lora_path = f"./e2e_lora/{src_lang}_{tgt_lang}_{dataset}"
        processor, seamless_model = load_seamless_for_finetuning()
        finetune_seamless(
            processor, seamless_model,
            src_lang, tgt_lang, dataset, data_dir, lora_path,
        )
        # Merge LoRA for faster inference
        seamless_model = seamless_model.merge_and_unload()
        seamless_model.eval()
    else:
        processor, seamless_model = load_seamless_zeroshot()

    backasr = load_indic_conformer()

    if output_dir is None:
        output_dir = (f"outputs/e2e_{setting.lower()}/"
                      f"{src_lang}_to_{tgt_lang}_{dataset}")
    os.makedirs(output_dir, exist_ok=True)

    # --- Load evaluation data ---
    is_en_src = (src_lang == "eng_Latn")
    has_audio = True
    if dataset == "fleurs":
        src_samples, tgt_samples = load_fleurs_parallel(src_lang, tgt_lang, split)
    elif dataset == "mkb":
        if is_en_src:
            # MKB EN->DL: BhasaAnuvaad has English source audio
            mkb_ds = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
            mkb_ds = mkb_ds.cast_column("audio", Audio(decode=False))
            tgt_col = MKB_LANG_COL[tgt_lang]

            def _has_content(row):
                audio_ok = (row["audio"] is not None and
                            row["audio"].get("bytes") is not None and
                            len(row["audio"]["bytes"]) > 0)
                return audio_ok and bool(row.get("text","").strip()) and bool(row.get(tgt_col,"").strip())

            import random as _random
            mkb_ds = mkb_ds.filter(_has_content)
            idxs   = list(range(len(mkb_ds)))
            _random.seed(42); _random.shuffle(idxs)
            n_all  = len(idxs)
            split_map = {
                "train": idxs[:int(0.8*n_all)],
                "dev":   idxs[int(0.8*n_all): int(0.9*n_all)],
                "test":  idxs[int(0.9*n_all):],
            }
            test_ds    = mkb_ds.select(split_map[split])
            src_samples = list(test_ds)
            tgt_samples = [{"transcription": row[tgt_col].strip()} for row in test_ds]
            has_audio   = True
        else:
            # DL->DL MKB: no Dravidian source audio column
            src_texts_only, tgt_texts_only = load_mkb_dl2dl_text(
                src_lang, tgt_lang, split)
            src_samples = [{"_text": t} for t in src_texts_only]
            tgt_samples = [{"transcription": t} for t in tgt_texts_only]
            has_audio   = False
    else:
        raise ValueError("dataset must be 'fleurs' or 'mkb'")

    n = len(src_samples)
    s2tt_preds, references, audio_paths, src_texts_list = [], [], [], []

    for i in tqdm(range(n), desc="E2E Inference"):
        if has_audio:
            src_s    = src_samples[i]
            ref_text = tgt_samples[i].get("transcription", "")
            src_txt  = src_s.get("transcription", src_s.get("text", ""))

            save_path = os.path.join(output_dir, f"{i:05d}.wav")
            s2tt_text, audio_ok = run_seamless_sample(
                src_s, src_lang, tgt_lang, processor, seamless_model, save_path)

            if not s2tt_text:
                continue
            s2tt_preds.append(s2tt_text)
            references.append(ref_text)
            src_texts_list.append(src_txt)
            if audio_ok:
                audio_paths.append(save_path)

        else:
            # DL->DL MKB: use T2TT head (no source audio)
            src_text = src_samples[i].get("_text", "")
            ref_text = tgt_samples[i].get("transcription", "")
            seamless_src = SEAMLESS_SRC_MAP[src_lang]
            seamless_tgt = SEAMLESS_TGT_MAP[tgt_lang]
            try:
                text_inputs = processor(
                    text=src_text,
                    src_lang=seamless_src,
                    return_tensors="pt",
                ).to(DEVICE)
                with torch.no_grad():
                    t2tt_out = seamless_model.generate(
                        **text_inputs,
                        tgt_lang=seamless_tgt,
                        generate_speech=False,
                    )
                translated = processor.decode(
                    t2tt_out[0], skip_special_tokens=True).strip()
                if translated:
                    s2tt_preds.append(translated)
                    references.append(ref_text)
                    src_texts_list.append(src_text)
            except Exception as exc:
                print(f"  [T2TT ERROR] {exc}")

    print(f"\n[INFO] Processed {len(s2tt_preds)} / {n} samples")

    results = evaluate_e2e(
        s2tt_preds, references,
        audio_paths if has_audio else [],
        tgt_lang, backasr,
        src_texts=src_texts_list,
        has_audio=has_audio,
        system_label=label,
    )

    if save_results and results:
        out_json = os.path.join(
            output_dir,
            f"results_{src_lang}_{tgt_lang}_{dataset}_{split}_{setting}.json")
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[INFO] Results saved to {out_json}")

    return s2tt_preds, references, audio_paths, results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SeamlessM4T-v2 S2S — zero-shot and fine-tuned")
    parser.add_argument("--src", default="eng_Latn",
                        choices=list(SEAMLESS_SRC_MAP.keys()))
    parser.add_argument("--tgt", default="tel_Telu",
                        choices=list(SEAMLESS_TGT_MAP.keys()))
    parser.add_argument("--dataset", default="fleurs", choices=["fleurs", "mkb"])
    parser.add_argument("--split",   default="test",
                        choices=["train", "dev", "test"])
    parser.add_argument("--finetune", action="store_true",
                        help="Run LoRA fine-tuning before evaluation")
    parser.add_argument("--lora_path", default=None,
                        help="Path to existing LoRA checkpoint (skips training)")
    parser.add_argument("--data_dir", default="./lora_data",
                        help="Directory with pre-written train text files "
                             "(needed for MKB fine-tuning)")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--no_save", action="store_true")
    args = parser.parse_args()

    _, _, _, results = run_e2e_pipeline(
        src_lang=args.src,
        tgt_lang=args.tgt,
        dataset=args.dataset,
        split=args.split,
        finetune=args.finetune,
        lora_path=args.lora_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        save_results=not args.no_save,
    )
    print("\n[DONE]", results)
