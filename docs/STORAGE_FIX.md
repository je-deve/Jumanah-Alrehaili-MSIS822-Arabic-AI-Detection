# Storage fix

Phase 1 and Phase 2 save processed data as compressed CSV files.

Each save uses a unique temporary file, so two saves to the same destination do not share `.tmp`.

The original text stays unchanged. The assigned features are F4, F26, F48, F70, and F92.

Run on Mac after installing requirements:

```bash
source .venv/bin/activate
python -m src.phase1
python -m src.phase2
python -m pytest -q
```

The NLTK stemmed text is saved in a separate column. F48, F70, and F92 require additional Phase 3 resources.
