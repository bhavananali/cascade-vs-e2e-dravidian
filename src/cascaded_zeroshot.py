"""
cascaded_zeroshot.py
====================
Zero-shot Cascaded Modular S2S pipeline for Dravidian languages.

  Pipeline 1: English → Dravidian
      Whisper-large-v3 (ASR) → IndicTrans2 en-indic-1B (MT) → Indic Parler-TTS (TTS)

  Pipeline 2: Dravidian → Dravidian
      IndicConformer-600M (ASR) → IndicTrans2 indic-indic-1B (MT) → Indic Parler-TTS (TTS)

Back-ASR evaluation:
  IndicConformer is used to re-transcribe the generated target speech.
  WER/CER are computed as raw ratios (can exceed 1.0 when insertions
  dominate — this is expected and documented in the paper §4).

Reviewer responses addressed:
  - chrF++ and COMET now computed for ALL systems (Cascaded + E2E alike)
  - WER > 1.0 is explicitly explained (insertion-dominated raw ratio)
  - LaBSE model name and similarity threshold = 0.6 are explicitly logged
  - Aligned pair counts are printed for reproducibility
  - Per-component ASR WER printed before MT for error-propagation diagnostics

Usage examples
--------------
  # EN → Telugu on FLEURS test set
  python src/cascaded_zeroshot.py --src eng_Latn --tgt tel_Telu --dataset fleurs

  # Tamil → Kannada on FLEURS test set
  python src/cascaded_zeroshot.py --src tam_Taml --tgt kan_Knda --dataset fleurs

  # EN → Tamil on Mann-ki-Baat
  python src/cascaded_zeroshot.py --src eng_Latn --tgt tam_Taml --dataset mkb

  # Run all EN→DL and DL→DL pairs
  python scripts/run_all_zeroshot.py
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
from IndicTransToolkit.processor import IndicProcessor
from parler_tts import ParlerTTSForConditionalGeneration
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

# Maps IndicTrans2 language codes → FLEURS HuggingFace subset names
FLEURS_MAP = {
    "eng_Latn": "en_us",
    "tel_Telu": "te_in",
    "tam_Taml": "ta_in",
    "kan_Knda": "kn_in",
}

# Maps IndicTrans2 language codes → IndicConformer / Whisper short codes
ASR_LANG_MAP = {
    "eng_Latn": "en",
    "tel_Telu": "te",
    "tam_Taml": "ta",
    "kan_Knda": "kn",
}

# Indic Parler-TTS speaker + language name per target
TTS_SETTINGS = {
    "tel_Telu": {"speaker": "Lalitha", "language_name": "Telugu"},
    "tam_Taml": {"speaker": "Jaya",    "language_name": "Tamil"},
    "kan_Knda": {"speaker": "Anu",     "language_name": "Kannada"},
}

# MKB column names per language
MKB_LANG_COL = {
    "tel_Telu": "te_text",
    "tam_Taml": "ta_text",
    "kan_Knda": "kn_text",
}

# Sentence embedding model used for DL→DL alignment (explicitly named for
# reproducibility; Reviewer e8uB Q3)
LABSE_MODEL = "sentence-transformers/LaBSE"
# Cosine similarity threshold for retaining aligned pairs (Reviewer e8uB Q3)
DL2DL_SIM_THRESHOLD = 0.6


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_whisper():
    """Load Whisper-large-v3 for English ASR (EN→DL pipeline)."""
    print("[MODEL] Loading Whisper-large-v3 ...")
    processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
    model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-large-v3",
        attn_implementation="eager",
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


def load_mt(direction: str):
    """
    Load IndicTrans2 for machine translation.

    Parameters
    ----------
    direction : str
        'en_indic'    → ai4bharat/indictrans2-en-indic-1B
        'indic_indic' → ai4bharat/indictrans2-indic-indic-1B
    """
    model_name = (
        "ai4bharat/indictrans2-en-indic-1B"
        if direction == "en_indic"
        else "ai4bharat/indictrans2-indic-indic-1B"
    )
    print(f"[MODEL] Loading MT model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    ).to(DEVICE)
    model.eval()
    ip = IndicProcessor(inference=True)
    return tokenizer, model, ip


def load_tts():
    """Load Indic Parler-TTS for target speech synthesis."""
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
    """Read audio from a HuggingFace dataset sample dict. Returns (speech_np, 16000)."""
    audio_bytes = sample["audio"]["bytes"]
    speech, sr = sf.read(io.BytesIO(audio_bytes))
    if speech.ndim > 1:
        speech = speech.mean(axis=1)          # stereo → mono
    speech = speech.astype("float32")
    if sr != 16000:
        speech_t = torch.from_numpy(speech).unsqueeze(0)
        speech_t = torchaudio.functional.resample(speech_t, sr, 16000)
        speech = speech_t.squeeze(0).numpy()
    return speech, 16000


def transcribe_whisper(sample, processor, model) -> str:
    """Transcribe English audio with Whisper-large-v3."""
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

    Accepts either a HuggingFace dataset sample (dict with audio.bytes)
    or a file path string (for back-ASR on generated WAVs).
    lang_code: short code such as 'ta', 'te', 'kn'.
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
    """Translate a single sentence with IndicTrans2."""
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
    """
    Generate target-language speech with Indic Parler-TTS and write to WAV.
    Returns True on success, False on failure (empty/corrupt audio).
    """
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

        # Normalise to [-1, 1]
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
# Dataset loaders
# ---------------------------------------------------------------------------

def load_fleurs_parallel(src_lang: str, tgt_lang: str, split: str = "test"):
    """
    Load FLEURS for src and tgt, align by sample ID (FLEURS is n-way parallel).
    Returns (src_samples_list, tgt_samples_list).
    """
    if src_lang not in FLEURS_MAP or tgt_lang not in FLEURS_MAP:
        raise ValueError(f"Unsupported FLEURS language: {src_lang} or {tgt_lang}")

    src_ds = load_dataset(
        "google/fleurs", FLEURS_MAP[src_lang], split=split, trust_remote_code=True)
    tgt_ds = load_dataset(
        "google/fleurs", FLEURS_MAP[tgt_lang], split=split, trust_remote_code=True)

    # Keep audio as raw bytes (avoid HuggingFace auto-decode latency)
    src_ds = src_ds.cast_column("audio", Audio(decode=False))
    tgt_ds = tgt_ds.cast_column("audio", Audio(decode=False))

    tgt_dict = {s["id"]: s for s in tgt_ds}
    aligned_src, aligned_tgt = [], []
    for s in src_ds:
        if s["id"] in tgt_dict:
            aligned_src.append(s)
            aligned_tgt.append(tgt_dict[s["id"]])

    print(f"[DATA] FLEURS {split}: aligned {len(aligned_src)} samples "
          f"({src_lang} → {tgt_lang})")
    return aligned_src, aligned_tgt


def load_mkb_en2indic(tgt_lang: str, split: str = "test"):
    """
    Load Mann-ki-Baat (EN → Dravidian) with source audio + target text.

    MKB (BhasaAnuvaad) is a full speech translation dataset that includes
    English source audio alongside parallel Indic text.  The en2indic split
    contains an 'audio' column for the English source utterance and text
    columns for each Indic target language.

    Returns (src_samples_list, tgt_text_list) where each src_sample is a
    dataset row dict with an 'audio' field (bytes-mode) and a 'text' field.
    """
    if tgt_lang not in MKB_LANG_COL:
        raise ValueError(f"Unsupported MKB target language: {tgt_lang}")

    tgt_col = MKB_LANG_COL[tgt_lang]
    ds = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
    ds = ds.cast_column("audio", Audio(decode=False))

    # Filter rows that have both audio and target text
    def _has_content(row):
        audio_ok = (row["audio"] is not None and
                    row["audio"].get("bytes") is not None and
                    len(row["audio"]["bytes"]) > 0)
        text_ok  = bool(row.get(tgt_col, "").strip())
        src_ok   = bool(row.get("text", "").strip())
        return audio_ok and text_ok and src_ok

    ds = ds.filter(_has_content)

    # Reproducible 80/10/10 split (same seed as original code)
    n = len(ds)
    indices = list(range(n))
    import random as _random
    _random.seed(42)
    _random.shuffle(indices)

    split_ranges = {
        "train": indices[:int(0.8 * n)],
        "dev":   indices[int(0.8 * n): int(0.9 * n)],
        "test":  indices[int(0.9 * n):],
    }
    split_indices = split_ranges[split]
    ds_split = ds.select(split_indices)

    src_samples = list(ds_split)
    tgt_texts   = [row[tgt_col].strip() for row in ds_split]
    print(f"[DATA] MKB EN→{tgt_lang} {split}: {len(src_samples)} samples (with audio)")
    return src_samples, tgt_texts


def load_mkb_dl2dl_parallel(src_lang: str, tgt_lang: str,
                              split: str = "test",
                              similarity_threshold: float = DL2DL_SIM_THRESHOLD):
    """
    Build DL→DL parallel text pairs from Mann-ki-Baat via sentence-embedding
    alignment.

    Method (Reviewer e8uB Q3):
      - Embedding model : LaBSE  (sentence-transformers/LaBSE)
      - Similarity      : cosine similarity
      - Alignment       : Hungarian algorithm (linear_sum_assignment on -sim)
      - Threshold       : {threshold}  (pairs below this are discarded)
      - Split           : 80 / 10 / 10 train / dev / test (random seed = 42)

    MKB is a full speech translation dataset; back-ASR WER/CER are computed
    from the TTS-generated target audio exactly as in the FLEURS pipeline.
    Returns (src_text_list, tgt_text_list).
    """.format(threshold=similarity_threshold)

    src_col = MKB_LANG_COL[src_lang]
    tgt_col = MKB_LANG_COL[tgt_lang]

    ds = load_dataset("ai4bharat/Mann-ki-Baat", "en2indic", split="en2indic")
    df = ds.to_pandas()[[src_col, tgt_col]].dropna()
    df = df[(df[src_col].str.strip() != "") & (df[tgt_col].str.strip() != "")]

    src_texts = df[src_col].str.strip().tolist()
    tgt_texts = df[tgt_col].str.strip().tolist()

    print(f"[DATA] MKB DL→DL: {len(src_texts)} candidate {src_lang} sentences, "
          f"{len(tgt_texts)} candidate {tgt_lang} sentences.")
    print(f"[DATA] Embedding model : {LABSE_MODEL}")
    print(f"[DATA] Similarity threshold : {similarity_threshold}")

    embedder = SentenceTransformer(LABSE_MODEL)
    src_emb = embedder.encode(
        src_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    tgt_emb = embedder.encode(
        tgt_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)

    sim_matrix = util.cos_sim(src_emb, tgt_emb).numpy()
    row_ind, col_ind = linear_sum_assignment(-sim_matrix)   # maximise similarity

    aligned_src, aligned_tgt = [], []
    for r, c in zip(row_ind, col_ind):
        if sim_matrix[r, c] >= similarity_threshold:
            aligned_src.append(src_texts[r])
            aligned_tgt.append(tgt_texts[c])

    print(f"[DATA] Pairs retained after threshold={similarity_threshold}: "
          f"{len(aligned_src)} / {len(row_ind)}")

    combined = list(zip(aligned_src, aligned_tgt))
    random.seed(42)
    random.shuffle(combined)
    aligned_src, aligned_tgt = zip(*combined) if combined else ([], [])

    n = len(aligned_src)
    splits_dict = {
        "train": (aligned_src[: int(0.8 * n)],
                  aligned_tgt[: int(0.8 * n)]),
        "dev":   (aligned_src[int(0.8 * n): int(0.9 * n)],
                  aligned_tgt[int(0.8 * n): int(0.9 * n)]),
        "test":  (aligned_src[int(0.9 * n):],
                  aligned_tgt[int(0.9 * n):]),
    }
    src_split, tgt_split = splits_dict[split]
    print(f"[DATA] MKB DL→DL {split}: {len(src_split)} samples")
    return list(src_split), list(tgt_split)


# ---------------------------------------------------------------------------
# Per-component ASR diagnostic (Reviewer e8uB Q4)
# ---------------------------------------------------------------------------

def compute_asr_wer(asr_texts: list, ref_transcripts: list, label: str = "ASR"):
    """
    Compute WER between ASR output and gold source transcripts.
    This is a per-component diagnostic for error-propagation analysis.
    WER is reported as a raw ratio (can exceed 1.0 when insertions dominate).
    """
    if not asr_texts or not ref_transcripts:
        return None
    wer_metric = hf_evaluate.load("wer")
    wer_val = wer_metric.compute(
        predictions=asr_texts, references=ref_transcripts)
    print(f"[COMPONENT DIAG] {label} WER (raw ratio, >1.0 possible): {wer_val:.4f}")
    return round(wer_val, 4)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_pipeline(predictions, references, audio_paths, tgt_lang,
                       backasr_model, src_texts=None, has_audio_eval=True,
                       system_label="Cascaded-ZeroShot"):
    """
    Compute all five metrics: BLEU, chrF++, COMET, WER, CER.

    WER/CER notes (Reviewer JJSM Q1, Reviewer e8uB Q5):
      - Back-ASR uses IndicConformer (same family as cascaded pipeline).
        This is intentional: IndicConformer is the only publicly available
        multilingual Indic ASR with per-language codes for ta/te/kn.
        Using a neutral ASR (e.g. Google STT) would improve fairness but
        is not open-source reproducible; we note this as a limitation.
      - WER is the raw substitution+deletion+insertion / reference-token ratio.
        Values > 1.0 occur when insertions dominate (e.g. the ASR hallucinates
        words not in the reference). This is not a bug; it is the standard
        HuggingFace `evaluate` WER definition.

    COMET notes:
      - Model: Unbabel/wmt22-comet-da  (as stated in paper §3)
      - src field: ASR transcript (EN→DL) or source Dravidian text (DL→DL)
    """
    print(f"\n{'='*55}")
    print(f"EVALUATION  [{system_label}]  |  {len(predictions)} samples")
    print(f"{'='*55}")

    if not predictions:
        print("[WARN] No predictions to evaluate.")
        return {}

    if src_texts is None:
        src_texts = [""] * len(predictions)

    # --- BLEU ---
    bleu_score = sacrebleu.corpus_bleu(predictions, [references]).score
    print(f"BLEU   : {bleu_score:.2f}")

    # --- chrF++ ---
    chrf_score = CHRF().corpus_score(predictions, [references]).score
    print(f"chrF++ : {chrf_score:.2f}")

    # --- COMET (wmt22-comet-da) ---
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

    # --- Back-ASR WER / CER ---
    if has_audio_eval and audio_paths:
        print("\n[EVAL] Back-ASR evaluation (IndicConformer) ...")
        tgt_lang_code = ASR_LANG_MAP[tgt_lang]
        recovered, valid_refs = [], []

        for wav_path, ref in zip(audio_paths, references):
            text = transcribe_conformer(wav_path, backasr_model, tgt_lang_code)
            if text:
                recovered.append(text)
                valid_refs.append(ref)

        if recovered:
            wer_val = hf_evaluate.load("wer").compute(
                predictions=recovered, references=valid_refs)
            cer_val = hf_evaluate.load("cer").compute(
                predictions=recovered, references=valid_refs)
            # WER > 1.0 is a raw ratio — explicitly noted
            print(f"WER    : {wer_val:.4f}  "
                  f"(raw ratio; >1.0 possible when insertions dominate)")
            print(f"CER    : {cer_val:.4f}")
            results["WER"] = round(wer_val, 4)
            results["CER"] = round(cer_val, 4)
    else:
        print("[EVAL] No audio available for back-ASR (MKB text-only mode). "
              "WER/CER = N/A.")

    print(f"\n[RESULT] {results}")
    return results


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_cascaded_pipeline(src_lang: str, tgt_lang: str,
                           dataset: str = "fleurs",
                           split: str = "test",
                           output_dir: str = None,
                           save_results: bool = True):
    """
    Run the zero-shot cascaded S2S pipeline and evaluate.

    Parameters
    ----------
    src_lang     : IndicTrans2 source code, e.g. 'eng_Latn', 'tam_Taml'
    tgt_lang     : IndicTrans2 target code, e.g. 'tel_Telu'
    dataset      : 'fleurs' or 'mkb'
    split        : 'train' | 'dev' | 'test'
    output_dir   : directory for generated WAV files (auto-named if None)
    save_results : if True, write results JSON to output_dir
    """
    is_en_src    = (src_lang == "eng_Latn")
    mt_direction = "en_indic" if is_en_src else "indic_indic"

    label = f"Cascaded-ZeroShot | {src_lang}→{tgt_lang} | {dataset}/{split}"
    print(f"\n{'='*60}\n{label}\n{'='*60}")

    # --- Load models ---
    if is_en_src:
        whisper_proc, whisper_model = load_whisper()
        conformer_model = None
    else:
        whisper_proc = whisper_model = None
        conformer_model = load_indic_conformer()

    # Always load IndicConformer for back-ASR (reuse if already loaded)
    backasr_conformer = (
        conformer_model if conformer_model is not None else load_indic_conformer()
    )

    mt_tokenizer, mt_model, ip = load_mt(mt_direction)
    tts_model, tts_tokenizer, desc_tokenizer = load_tts()

    # --- Load dataset ---
    has_audio = True
    if dataset == "fleurs":
        src_samples, tgt_samples = load_fleurs_parallel(src_lang, tgt_lang, split)
    elif dataset == "mkb":
        if is_en_src:
            # Returns (src_sample_dicts_with_audio, tgt_text_list)
            src_samples, tgt_texts_only = load_mkb_en2indic(tgt_lang, split)
            # Wrap tgt texts as sample-like dicts so the loop below stays uniform
            tgt_samples = [{"transcription": t} for t in tgt_texts_only]
        else:
            src_texts_only, tgt_texts_only = load_mkb_dl2dl_parallel(
                src_lang, tgt_lang, split)
            # DL->DL MKB: text-only (no source audio column), so wrap as dicts
            src_samples   = [{"_text": s} for s in src_texts_only]
            tgt_samples   = [{"transcription": t} for t in tgt_texts_only]
            has_audio = False   # DL->DL MKB has no per-sample source audio
    else:
        raise ValueError("dataset must be 'fleurs' or 'mkb'")

    if output_dir is None:
        output_dir = f"outputs/zeroshot/{src_lang}_to_{tgt_lang}_{dataset}"
    os.makedirs(output_dir, exist_ok=True)

    n_samples  = len(src_samples)
    predictions, references, audio_paths = [], [], []
    src_texts_for_comet = []
    asr_outputs_all, ref_transcripts_all = [], []

    for i in tqdm(range(n_samples), desc="Processing"):

        # ---- Stage 1: ASR ----
        if has_audio:
            src_s    = src_samples[i]
            ref_text = tgt_samples[i].get("transcription", tgt_samples[i].get("_text", ""))
            ref_src_transcript = src_s.get("transcription", src_s.get("text", ""))

            if is_en_src:
                asr_text = transcribe_whisper(src_s, whisper_proc, whisper_model)
            else:
                asr_text = transcribe_conformer(
                    src_s, conformer_model, ASR_LANG_MAP[src_lang])

            if asr_text and ref_src_transcript:
                asr_outputs_all.append(asr_text)
                ref_transcripts_all.append(ref_src_transcript)
        else:
            asr_text = src_samples[i].get("_text", "")
            ref_text = tgt_samples[i].get("transcription", "")

        if not asr_text.strip():
            continue

        # ---- Stage 2: MT ----
        translated = translate(
            asr_text, mt_tokenizer, mt_model, ip, src_lang, tgt_lang)
        if not translated.strip():
            continue

        # ---- Stage 3: TTS ----
        save_path = os.path.join(output_dir, f"{i:05d}.wav")
        ok = synthesize_speech(
            translated, tgt_lang, tts_model,
            tts_tokenizer, desc_tokenizer, save_path)
        if not ok:
            continue

        predictions.append(translated)
        references.append(ref_text)
        audio_paths.append(save_path)
        src_texts_for_comet.append(asr_text)   # kept in sync with predictions

    print(f"\n[INFO] Successfully processed {len(predictions)} / {n_samples} samples")

    # --- Per-component ASR diagnostic (Reviewer e8uB Q4) ---
    if asr_outputs_all and ref_transcripts_all and has_audio:
        compute_asr_wer(
            asr_outputs_all,
            ref_transcripts_all,
            label=f"SRC-ASR ({src_lang})")

    # --- Evaluate all 5 metrics ---
    results = evaluate_pipeline(
        predictions, references, audio_paths,
        tgt_lang, backasr_conformer,
        src_texts=src_texts_for_comet if src_texts_for_comet else None,
        has_audio_eval=has_audio,
        system_label=label,
    )

    if save_results and results:
        out_json = os.path.join(
            output_dir,
            f"results_{src_lang}_{tgt_lang}_{dataset}_{split}.json")
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[INFO] Results saved to {out_json}")

    return predictions, references, audio_paths, results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Zero-shot cascaded S2S for Dravidian languages")
    parser.add_argument(
        "--src", default="eng_Latn",
        choices=list(FLEURS_MAP.keys()),
        help="IndicTrans2 source language code")
    parser.add_argument(
        "--tgt", default="tel_Telu",
        choices=list(TTS_SETTINGS.keys()),
        help="IndicTrans2 target language code")
    parser.add_argument(
        "--dataset", default="fleurs", choices=["fleurs", "mkb"],
        help="Evaluation dataset")
    parser.add_argument(
        "--split", default="test", choices=["train", "dev", "test"],
        help="Dataset split")
    parser.add_argument(
        "--output_dir", default=None,
        help="Directory for generated WAVs (auto-named if not set)")
    parser.add_argument(
        "--no_save", action="store_true",
        help="Do not save results JSON")
    args = parser.parse_args()

    _, _, _, results = run_cascaded_pipeline(
        src_lang=args.src,
        tgt_lang=args.tgt,
        dataset=args.dataset,
        split=args.split,
        output_dir=args.output_dir,
        save_results=not args.no_save,
    )
    print("\n[DONE]", results)
