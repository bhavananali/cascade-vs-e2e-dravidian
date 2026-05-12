# Cascaded Modular or End-to-End? An Investigation on Speech-to-Speech Translation for Dravidian Languages

[![ACL 2026 DravidianLangTech](https://img.shields.io/badge/ACL%202026-DravidianLangTech%20Oral-blue)](https://openreview.net)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-brightgreen)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for the paper:

> **Cascaded Modular or End-to-End? An Investigation on Speech-to-Speech Translation Task for Dravidian Languages**
> Bhavana Nali, Abhik Jana
> *ACL 2026 Workshop on DravidianLangTech (Oral)*

---

## Overview

We compare two architectures for speech-to-speech (S2S) translation of **Tamil, Telugu, and Kannada** — both from English and between Dravidian languages:

| System | ASR | MT | TTS |
|--------|-----|----|-----|
| **Cascaded (EN→DL)** | Whisper-large-v3 | IndicTrans2-en-indic-1B | Indic Parler-TTS |
| **Cascaded (DL→DL)** | IndicConformer-600M | IndicTrans2-indic-indic-1B | Indic Parler-TTS |
| **End-to-End** | — | SeamlessM4T-v2-large | — |

Parameter-efficient **LoRA fine-tuning** (r=16, α=32) is applied to the MT component for the cascaded system and to the speech encoder + decoder for the E2E system.

---

## Results Summary

### English → Dravidian (FLEURS / Mann-ki-Baat)

| System | Setting | Tamil BLEU | Telugu BLEU | Kannada BLEU |
|--------|---------|-----------|------------|-------------|
| Cascaded | Zero-shot | 13.75 / 3.17 | 18.96 / 7.39 | 14.32 / 8.70 |
| Cascaded | Fine-tuned | 14.43 / 5.08 | 19.18 / 8.02 | 14.33 / 7.03 |
| E2E | Zero-shot | 12.10 / 3.02 | 15.72 / 6.01 | 12.88 / 6.24 |
| E2E | Fine-tuned | 13.54 / 4.11 | 16.84 / 7.14 | 13.67 / 7.01 |

Full results including chrF++, COMET, WER, and CER for all systems and all Dravidian-to-Dravidian pairs are in the paper.

---

## Repository Structure

```
dravidian-s2st/
├── src/
│   ├── cascaded_zeroshot.py    # Zero-shot cascaded pipeline (EN→DL and DL→DL)
│   ├── cascaded_finetuned.py   # LoRA fine-tuning + cascaded inference
│   └── e2e_seamless.py         # SeamlessM4T-v2 zero-shot and fine-tuned
├── scripts/
│   ├── run_all_zeroshot.py     # Evaluate all pairs zero-shot
│   └── run_all_finetuned.py    # Prepare data, fine-tune, evaluate all pairs
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/<your-username>/dravidian-s2st.git
cd dravidian-s2st

pip install -r requirements.txt

# IndicTransToolkit (required for IndicTrans2 pre/post-processing)
pip install git+https://github.com/VarunGumma/IndicTransToolkit.git

# Indic Parler-TTS
pip install git+https://github.com/huggingface/parler-tts.git

# IndicTrans2 training script (required for fine-tuning only)
git clone https://github.com/AI4Bharat/IndicTrans2.git
```

---

## Datasets

| Dataset | Source | Used for |
|---------|--------|----------|
| **FLEURS** | `google/fleurs` on HuggingFace | EN→DL and DL→DL, zero-shot + fine-tuning |
| **Mann-ki-Baat** | `ai4bharat/Mann-ki-Baat` (subset of BhasaAnuvaad) | EN→DL and DL→DL, zero-shot + fine-tuning |

FLEURS is n-way parallel and aligned by sample ID. Mann-ki-Baat has no explicit DL→DL pairs; these are constructed via **LaBSE sentence embedding alignment** (Hungarian algorithm, cosine similarity threshold = 0.6), then split 80/10/10.

---

## Usage

### Zero-shot evaluation

```bash
# Cascaded: English → Telugu on FLEURS
python src/cascaded_zeroshot.py --src eng_Latn --tgt tel_Telu --dataset fleurs

# Cascaded: Tamil → Kannada on Mann-ki-Baat
python src/cascaded_zeroshot.py --src tam_Taml --tgt kan_Knda --dataset mkb

# E2E: English → Tamil on FLEURS
python src/e2e_seamless.py --src eng_Latn --tgt tam_Taml --dataset fleurs

# Run ALL pairs (cascaded + E2E, both datasets)
python scripts/run_all_zeroshot.py
```

### Fine-tuned evaluation

```bash
# Cascaded fine-tuned: English → Telugu on MKB
python src/cascaded_finetuned.py \
    --src eng_Latn --tgt tel_Telu --dataset mkb \
    --indictrans2_dir /path/to/IndicTrans2

# E2E fine-tuned: Tamil → Kannada on FLEURS
python src/e2e_seamless.py \
    --src tam_Taml --tgt kan_Knda --dataset fleurs \
    --finetune

# Run ALL pairs
python scripts/run_all_finetuned.py --indictrans2_dir /path/to/IndicTrans2
```

---

## LoRA Hyperparameters

| Parameter | Value |
|-----------|-------|
| Rank (r) | 16 |
| Alpha (α) | 32 |
| Dropout | 0.1 |
| Learning rate | 1e-4 |
| LR schedule | constant with warm-up (400 steps) |
| Max steps | 4000 |
| Effective batch size | 8 (micro=1 × grad_accum=8) |
| Target modules | q_proj, v_proj, k_proj, out_proj |
| Best checkpoint | eval_BLEU |

---

## Evaluation Metrics

All five metrics are computed for **both** cascaded and E2E systems:

| Metric | Tool | Notes |
|--------|------|-------|
| **BLEU** | sacrebleu | n-gram precision |
| **chrF++** | sacrebleu | character-level F-score |
| **COMET** | Unbabel/wmt22-comet-da | neural semantic quality |
| **WER** | HuggingFace evaluate | raw ratio — **can exceed 1.0** when insertions dominate |
| **CER** | HuggingFace evaluate | character-level raw ratio |

**Why WER/CER can exceed 1.0:** The metric is computed as (S+D+I)/N where S=substitutions, D=deletions, I=insertions, N=reference tokens. When the back-ASR model produces many spurious tokens (hallucinations), insertions can push the ratio above 1.0. This is the standard HuggingFace `evaluate` definition and is consistent across both systems.

**Text metrics for E2E:** SeamlessM4T's built-in S2TT (speech-to-text) output head provides translated text directly, which is used for BLEU, chrF++, and COMET — no external ASR transcription is needed.

**Back-ASR system:** IndicConformer-600M is used for back-ASR evaluation. We acknowledge this may introduce a slight bias toward the cascaded system (which uses Indic-family components); using a neutral open-source Indic ASR is left as future work.

---

## DL→DL Data Alignment Details

For Mann-ki-Baat Dravidian-to-Dravidian pairs (no explicit parallel annotations):

- **Embedding model:** `sentence-transformers/LaBSE`
- **Similarity:** cosine similarity
- **Alignment:** Hungarian algorithm (`scipy.optimize.linear_sum_assignment`)
- **Threshold:** 0.6 (pairs with similarity < 0.6 are discarded)
- **Split:** 80 / 10 / 10 (train / dev / test, `random_state=42`)

Pair counts per language direction are printed during data preparation.

---

## Fine-tuned Components

| Component | Cascaded | E2E (SeamlessM4T) |
|-----------|----------|-------------------|
| ASR | Not fine-tuned* | — |
| MT / Decoder | LoRA on IndicTrans2 | LoRA on text decoder |
| Speech encoder | — | LoRA on speech encoder |
| TTS | Not fine-tuned* | — |

*Not fine-tuned due to GPU memory constraints (see Limitations §5).

---

## Citation

```bibtex
@inproceedings{nali2026cascaded,
  title     = {Cascaded Modular or End-to-End? An Investigation on Speech-to-Speech Translation Task for Dravidian Languages},
  author    = {Nali, Bhavana and Jana, Abhik},
  booktitle = {Proceedings of the ACL 2026 Workshop on DravidianLangTech},
  year      = {2026},
}
```

---

## Acknowledgements

We thank the teams behind [Whisper](https://github.com/openai/whisper), [IndicConformer](https://github.com/AI4Bharat/IndicConformer), [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2), [Indic Parler-TTS](https://github.com/huggingface/parler-tts), and [SeamlessM4T](https://github.com/facebookresearch/seamless_communication) for releasing their models. Datasets: [FLEURS](https://huggingface.co/datasets/google/fleurs) and [BhasaAnuvaad/Mann-ki-Baat](https://huggingface.co/datasets/ai4bharat/Mann-ki-Baat).
