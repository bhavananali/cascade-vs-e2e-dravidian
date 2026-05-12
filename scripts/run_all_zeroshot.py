#!/usr/bin/env python3
"""
run_all_zeroshot.py
===================
Run zero-shot evaluation for ALL language pairs on both FLEURS and MKB.
Results are written to outputs/zeroshot/ as JSON files.

Usage
-----
  python scripts/run_all_zeroshot.py
  python scripts/run_all_zeroshot.py --dataset fleurs
"""

import argparse
import sys
import os

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cascaded_zeroshot import run_cascaded_pipeline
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
    parser.add_argument("--dataset", default="both",
                        choices=["fleurs", "mkb", "both"])
    args = parser.parse_args()

    datasets = (["fleurs", "mkb"] if args.dataset == "both"
                else [args.dataset])

    all_pairs = EN_DL_PAIRS + DL_DL_PAIRS

    for dataset in datasets:
        print(f"\n{'#'*65}")
        print(f"  ZERO-SHOT EVALUATION  |  Dataset: {dataset.upper()}")
        print(f"{'#'*65}")

        for src, tgt in all_pairs:
            print(f"\n>>> Cascaded zero-shot: {src} → {tgt} [{dataset}]")
            try:
                run_cascaded_pipeline(src, tgt, dataset=dataset, split="test")
            except Exception as e:
                print(f"  [ERROR] {e}")

            print(f"\n>>> E2E zero-shot: {src} → {tgt} [{dataset}]")
            try:
                run_e2e_pipeline(src, tgt, dataset=dataset, split="test")
            except Exception as e:
                print(f"  [ERROR] {e}")


if __name__ == "__main__":
    main()
