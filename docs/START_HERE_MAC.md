# Run the MSIS822 project on macOS

## 1. Install Python 3.11

Run `python3.11 --version`. If it is missing, install Python 3.11 from https://www.python.org/downloads/.

## 2. Extract the ZIP

Open Terminal, move into the extracted project folder using `cd` (you can drag the project folder into Terminal after typing `cd `), and check that `src/`, `requirements.txt`, and `setup_mac.sh` appear under `ls`.

## 3. Install requirements

```bash
bash setup_mac.sh --reset
```

This creates `.venv`, installs `requirements.txt`, checks the bundled data and runs tests. Do not install packages into a different Python kernel.

## 4. Run both phases

```bash
bash run_phases.sh
```

Or:

```bash
source .venv/bin/activate
python -m src.verify
python -m src.phase1
python -m src.phase2
python -m pytest -q
```

The data is saved in `data/processed/` and results in `reports/tables/` and `reports/figures/`. The process can take several minutes.

## 5. Notebooks (optional)

Open VS Code, choose the kernel **MSIS822 SRC (.venv)**, run Phase 1 notebook and then Phase 2 notebook. The notebooks use the source code in `src/`.

## 6. GitHub

See `docs/github_upload.md` for the commands to update the existing repository without losing its history.

## 7. Five features

The assigned indices are F4, F26, F48, F70, F92. F4/F26 are checked in Phase 2. All five are implemented in `src/feature_engineering.py`, but F48/F70 need Stanza and F92 needs a sourced valence lexicon before full extraction.
