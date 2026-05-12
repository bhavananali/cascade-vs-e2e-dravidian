# Evaluation Outputs

After running any pipeline, results are saved as JSON files in `outputs/`.

## Output Structure

```
outputs/
├── zeroshot/
│   ├── cascaded_eng_tel_fleurs.json
│   ├── cascaded_tam_kan_fleurs.json
│   └── e2e_eng_tel_fleurs.json
└── finetuned/
    ├── cascaded_eng_tel_mkb.json
    └── e2e_tam_kan_fleurs.json
```

## JSON Schema

Each result file has the following structure:

```json
{
  "system": "cascaded_zeroshot",
  "src": "eng_Latn",
  "tgt": "tel_Telu",
  "dataset": "fleurs",
  "num_samples": 1145,
  "metrics": {
    "BLEU": 18.96,
    "chrF++": 42.31,
    "COMET": 0.7812,
    "WER": 0.83,
    "CER": 0.61
  },
  "per_component_asr_wer": 0.12,
  "timestamp": "2026-05-10T03:15:00Z"
}
```

## Metrics Reference

| Metric | Range | Higher is better? |
|--------|-------|-------------------|
| BLEU | 0–100 | ✅ Yes |
| chrF++ | 0–100 | ✅ Yes |
| COMET | −1 to 1 (typically 0–1) | ✅ Yes |
| WER | 0–∞ (raw ratio, can exceed 1.0) | ❌ Lower is better |
| CER | 0–∞ (raw ratio, can exceed 1.0) | ❌ Lower is better |

**Note on WER/CER > 1.0:** Computed as (S+D+I)/N. High insertion counts from back-ASR hallucinations can push this above 1.0. This is expected — see §4 of the paper.
