# Contributing

Thank you for your interest in this project! Contributions are welcome — bug reports, documentation improvements, new language pairs, and performance fixes alike.

## Issues

Before opening a new issue, please search existing ones to avoid duplicates. When reporting a bug include:

- Python and PyTorch versions (`python --version`, `python -c "import torch; print(torch.__version__)"`)
- GPU / CUDA version if applicable
- The full command you ran and the full traceback

## Pull Requests

1. **Fork** the repo and create a branch from `main`:
   ```bash
   git checkout -b fix/your-descriptive-name
   ```

2. **Install** the dev dependencies (same as the standard install):
   ```bash
   pip install -r requirements.txt
   pip install git+https://github.com/VarunGumma/IndicTransToolkit.git
   pip install git+https://github.com/huggingface/parler-tts.git
   ```

3. **Make your changes.** Keep PRs focused — one logical change per PR.

4. **Test** that the pipeline still runs end-to-end on at least one language pair before submitting.

5. **Open a PR** against `main` with a clear description of what changed and why.

## Code Style

- Follow PEP 8 (line length ≤ 100).
- Add docstrings to new functions.
- Use `argparse` for any new CLI scripts; match the existing flag naming conventions (`--src`, `--tgt`, `--dataset`).

## Adding a New Language

If you add support for a language not currently covered (e.g., Malayalam):

1. Add the language code mapping in both `FLEURS_MAP` / `MKB_LANG_MAP` dicts in all three `src/` scripts.
2. Update the `LANG_PAIRS` lists in `scripts/run_all_*.py`.
3. Note in your PR which TTS voice description you used for Indic Parler-TTS.

## Citation

If you use this code in published work, please cite the paper (see `README.md`).
