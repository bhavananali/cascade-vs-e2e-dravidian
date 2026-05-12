#!/usr/bin/env python3
"""
run_all_finetuned.py
====================
Prepare data, fine-tune, and evaluate all language pairs on both datasets.

Usage
-----
  python scripts/run_all_finetuned.py --indictrans2_dir /path/to/IndicTrans2
  python scripts/run_all_finetuned.py --indictrans2_dir /path/to/IndicTrans2 --dataset fleurs
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cascaded_finetuned import (
    prepare_data_fleurs, prepare_data_mkb_en2indic, prepare_data_mkb_dl2dl,
    train_lora, run_finetuned_pipeline,
)
from e2e_seamless import run_e2e_pipeline

EN_DL_PAIRS = [
    ("eng_Latn", "tam_Taml"),
    ("eng_Latn", "tel_Telu"),
    ("eng_Latn", "kan_Knda"),
]

DL_DL_PAIRS = [
    ("tam_Taml", "tel_Telu"),
    ("tam_Taml", "kan_Knda"),
    ("tel_Telu", "tam_Taml"),
    ("tel_Telu", "kan_Knda"),
    ("kan_Knda", "tam_Taml"),
    ("kan_Knda", "tel_Telu"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indictrans2_dir", required=True)
    parser.add_argument("--data_dir",    default="./lora_data")
    parser.add_argument("--lora_dir",    default="./lora_output")
    parser.add_argument("--dataset", default="both",
                        choices=["fleurs", "mkb", "both"])
    args = parser.parse_args()

    datasets   = (["fleurs", "mkb"] if args.dataset == "both"
                  else [args.dataset])
    all_pairs  = EN_DL_PAIRS + DL_DL_PAIRS

    for dataset in datasets:
        print(f"\n{'#'*65}")
        print(f"  FINE-TUNED EVALUATION  |  Dataset: {dataset.upper()}")
        print(f"{'#'*65}")

        for src, tgt in all_pairs:
            direction = "en_indic" if src == "eng_Latn" else "indic_indic"
            lora_path = os.path.join(args.lora_dir, f"{src}_{tgt}_{dataset}")

            # Prepare data
            print(f"\n>>> Prepare: {src}→{tgt} [{dataset}]")
            try:
                if dataset == "fleurs":
                    prepare_data_fleurs(src, tgt, args.data_dir)
                elif src == "eng_Latn":
                    prepare_data_mkb_en2indic(tgt, args.data_dir)
                else:
                    prepare_data_mkb_dl2dl(src, tgt, args.data_dir)
            except Exception as e:
                print(f"  [DATA ERROR] {e}")
                continue

            # Fine-tune
            print(f">>> Fine-tune IndicTrans2: {src}→{tgt}")
            try:
                train_lora(
                    src_lang=src, tgt_lang=tgt, direction=direction,
                    data_dir=args.data_dir, output_dir=lora_path,
                    indictrans2_dir=args.indictrans2_dir)
            except Exception as e:
                print(f"  [TRAIN ERROR] {e}")
                continue

            # Evaluate cascaded fine-tuned
            print(f">>> Cascaded fine-tuned: {src}→{tgt} [{dataset}]")
            try:
                run_finetuned_pipeline(
                    src, tgt, lora_path=lora_path,
                    data_dir=args.data_dir, dataset=dataset)
            except Exception as e:
                print(f"  [EVAL ERROR] {e}")

            # Evaluate E2E fine-tuned
            print(f">>> E2E fine-tuned: {src}→{tgt} [{dataset}]")
            try:
                e2e_lora_path = os.path.join(
                    args.lora_dir, f"e2e_{src}_{tgt}_{dataset}")
                run_e2e_pipeline(
                    src, tgt, dataset=dataset, split="test",
                    finetune=True,
                    lora_path=e2e_lora_path,
                    data_dir=args.data_dir,     # needed for MKB text files
                    output_dir=f"outputs/e2e_finetuned/{src}_to_{tgt}_{dataset}")
            except Exception as e:
                print(f"  [E2E ERROR] {e}")


if __name__ == "__main__":
    main()
