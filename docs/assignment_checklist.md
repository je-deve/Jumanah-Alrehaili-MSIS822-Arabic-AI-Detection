# Requirements checklist — MSIS822

## Phase 1 (tasks 1.1–1.3)

- GitHub repository: `docs/github_upload.md`
- Hugging Face dataset `from_title_and_content`: `src/data_preparation.py`
- Check column names and dtypes: `schema_table()`
- Human vs AI labels: `build_labeled_dataframe()`
- Missing values, empty text, duplicates: `data_quality_tables()`
- Source-group split at the start: `attach_heldout_split()`
- Save results: `src/phase1.py`

## Phase 2 (tasks 2.1–2.2)

- Normalization, hamza/alif maqsura, removal of tashkeel: `src/arabic_preprocessing.py`
- Arabic stop words and ISRI stemmer: `src/arabic_preprocessing.py`
- Word/sentence length, TTR, function words, punctuation: `src/visualization.py`
- Bigrams and trigrams, summary tables, plots: `src/phase2.py` and `src/visualization.py`
- Word clouds: optional when Arabic font available

## Assigned features (Phase 3)

Female student position 4 of 22: F4, F26, F48, F70, F92.

All five extraction functions: `src/feature_engineering.py`. F4/F26 are calculated in Phase 2. F48/F70 need Stanza; F92 needs a sourced Arabic valence lexicon. Full Phase 3 extraction has not been run.

## Output folders

`data/raw/`, `data/processed/`, `data/external/`, `src/`, `notebooks/`, `models/`, `reports/figures/`, `reports/presentations/`, `docs/`, `requirements.txt`, `environment.yml`, `.gitignore`.
