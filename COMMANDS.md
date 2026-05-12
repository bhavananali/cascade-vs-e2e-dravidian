# Commands Reference

Complete guide to uploading this project to GitHub and running all experiments.

---

## 1. Upload to GitHub

### Step 1 — Create the remote repo

Go to https://github.com/new and create an empty repo called `dravidian-s2st`.  
**Do not** tick "Add a README" or "Add .gitignore" — the repo must be truly empty.

### Step 2 — Initialize and push

```bash
cd dravidian-s2st          # your local project folder

git init
git add .
git commit -m "Initial commit: Dravidian S2ST — ACL 2026 DravidianLangTech"

# Replace <your-username> with your GitHub username
git remote add origin https://github.com/<your-username>/dravidian-s2st.git
git branch -M main
git push -u origin main
```

### Step 3 — (Optional) add repo topics on GitHub

After pushing, go to your repo page → ⚙ Settings → Topics and add:  
`speech-translation`, `dravidian-languages`, `lora`, `seamlessm4t`, `indictrans2`, `nlp`, `acl-2026`

---

## 2. Installation

### Option A — pip (recommended for quick start)

```bash
git clone https://github.com/<your-username>/dravidian-s2st.git
cd dravidian-s2st

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install all pinned dependencies
pip install -r requirements.txt

# Install the two packages that must come from GitHub
pip install git+https://github.com/VarunGumma/IndicTransToolkit.git
pip install git+https://github.com/huggingface/parler-tts.git

# For fine-tuning only — clone IndicTrans2 training scripts
git clone https://github.com/AI4Bharat/IndicTrans2.git
```

### Option B — conda

```bash
conda env create -f environment.yml
conda activate dravidian-s2st

pip install git+https://github.com/VarunGumma/IndicTransToolkit.git
pip install git+https://github.com/huggingface/parler-tts.git

# Fine-tuning only
git clone https://github.com/AI4Bharat/IndicTrans2.git
```

### Option C — editable install (for development)

```bash
pip install -e .
pip install git+https://github.com/VarunGumma/IndicTransToolkit.git
pip install git+https://github.com/huggingface/parler-tts.git
```

### Verify the installation

```bash
python -c "
import torch, transformers, peft, sacrebleu, evaluate
from IndicTransToolkit.processor import IndicProcessor
from parler_tts import ParlerTTSForConditionalGeneration
print('All imports OK')
print('CUDA available:', torch.cuda.is_available())
"
```

---

## 3. Language Pair Codes

| Language | IndicTrans2 code | FLEURS subset |
|----------|-----------------|---------------|
| English  | `eng_Latn`      | `en_us`       |
| Tamil    | `tam_Taml`      | `ta_in`       |
| Telugu   | `tel_Telu`      | `te_in`       |
| Kannada  | `kan_Knda`      | `kn_in`       |

---

## 4. Zero-shot Evaluation

### Cascaded pipeline

```bash
# English → Telugu on FLEURS
python src/cascaded_zeroshot.py --src eng_Latn --tgt tel_Telu --dataset fleurs

# English → Tamil on FLEURS
python src/cascaded_zeroshot.py --src eng_Latn --tgt tam_Taml --dataset fleurs

# English → Kannada on FLEURS
python src/cascaded_zeroshot.py --src eng_Latn --tgt kan_Knda --dataset fleurs

# Tamil → Kannada on FLEURS (Dravidian → Dravidian)
python src/cascaded_zeroshot.py --src tam_Taml --tgt kan_Knda --dataset fleurs

# Telugu → Tamil on Mann-ki-Baat
python src/cascaded_zeroshot.py --src tel_Telu --tgt tam_Taml --dataset mkb

# Kannada → Telugu on Mann-ki-Baat
python src/cascaded_zeroshot.py --src kan_Knda --tgt tel_Telu --dataset mkb
```

### End-to-end (SeamlessM4T-v2)

```bash
# English → Telugu on FLEURS
python src/e2e_seamless.py --src eng_Latn --tgt tel_Telu --dataset fleurs

# Tamil → Kannada on FLEURS
python src/e2e_seamless.py --src tam_Taml --tgt kan_Knda --dataset fleurs

# English → Kannada on Mann-ki-Baat
python src/e2e_seamless.py --src eng_Latn --tgt kan_Knda --dataset mkb
```

### Run ALL zero-shot pairs at once

```bash
python scripts/run_all_zeroshot.py
```

---

## 5. Fine-tuned Evaluation

### Cascaded fine-tuned (LoRA on IndicTrans2)

```bash
# English → Telugu on Mann-ki-Baat
python src/cascaded_finetuned.py \
    --src eng_Latn --tgt tel_Telu --dataset mkb \
    --indictrans2_dir ./IndicTrans2

# English → Tamil on FLEURS
python src/cascaded_finetuned.py \
    --src eng_Latn --tgt tam_Taml --dataset fleurs \
    --indictrans2_dir ./IndicTrans2

# Tamil → Telugu on FLEURS (DL → DL)
python src/cascaded_finetuned.py \
    --src tam_Taml --tgt tel_Telu --dataset fleurs \
    --indictrans2_dir ./IndicTrans2
```

### E2E fine-tuned (LoRA on SeamlessM4T-v2)

```bash
# Fine-tune then evaluate — English → Telugu on MKB
python src/e2e_seamless.py \
    --src eng_Latn --tgt tel_Telu --dataset mkb \
    --finetune

# Fine-tune — Tamil → Kannada on FLEURS
python src/e2e_seamless.py \
    --src tam_Taml --tgt kan_Knda --dataset fleurs \
    --finetune

# Evaluate with an existing LoRA checkpoint (skip fine-tuning)
python src/e2e_seamless.py \
    --src eng_Latn --tgt tel_Telu --dataset fleurs \
    --lora_path ./e2e_lora/eng_tel_fleurs
```

### Run ALL fine-tuned pairs at once

```bash
python scripts/run_all_finetuned.py --indictrans2_dir ./IndicTrans2
```

---

## 6. Common CLI Flags

| Flag | Scripts | Default | Description |
|------|---------|---------|-------------|
| `--src` | all | `eng_Latn` | Source language code |
| `--tgt` | all | `tel_Telu` | Target language code |
| `--dataset` | all | `fleurs` | `fleurs` or `mkb` |
| `--output_dir` | all | `outputs/` | Where to save results |
| `--finetune` | `e2e_seamless.py` | off | Run LoRA fine-tuning |
| `--lora_path` | `e2e_seamless.py` | — | Path to saved LoRA checkpoint |
| `--indictrans2_dir` | `cascaded_finetuned.py`, `run_all_finetuned.py` | — | Path to cloned IndicTrans2 repo |
| `--batch_size` | all | `8` | Inference batch size |
| `--seed` | all | `42` | Random seed |

---

## 7. Hardware Requirements

| Task | Minimum GPU VRAM | Recommended |
|------|-----------------|-------------|
| Zero-shot cascaded (EN→DL) | 16 GB | 24 GB (A10G / 3090) |
| Zero-shot cascaded (DL→DL) | 20 GB | 40 GB (A100) |
| Zero-shot E2E (SeamlessM4T-v2-large) | 20 GB | 40 GB |
| Fine-tuning (cascaded LoRA) | 24 GB | 40 GB |
| Fine-tuning (E2E LoRA) | 24 GB | 40 GB |

CPU inference is supported but very slow (minutes per sample).

---

## 8. Expected Outputs

Results are saved to `outputs/` as JSON files. Example:

```
outputs/
├── zeroshot/
│   ├── cascaded_eng_tel_fleurs.json
│   └── e2e_eng_tel_fleurs.json
└── finetuned/
    └── cascaded_eng_tel_mkb.json
```

See `evaluation/README.md` for the full JSON schema and metric definitions.

---

## 9. Reproducing Table Results from the Paper

To reproduce the exact numbers in Table 2 (EN→DL) and Table 3 (DL→DL):

```bash
# All zero-shot baselines (cascaded + E2E, FLEURS + MKB)
python scripts/run_all_zeroshot.py

# All fine-tuned results (requires IndicTrans2 clone)
python scripts/run_all_finetuned.py --indictrans2_dir ./IndicTrans2
```

Both scripts iterate over all language pairs and datasets and dump one JSON per combination into `outputs/`.
