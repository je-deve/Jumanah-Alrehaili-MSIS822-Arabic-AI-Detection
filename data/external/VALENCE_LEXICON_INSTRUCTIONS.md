# F92: Arabic emotional valence lexicon

F92 requires a cited Arabic word-level lexicon with columns `word,valence`, where each numeric score is between 0 and 1. Only use real, properly sourced scores. Store it locally at `data/external/arabic_valence_lexicon.csv`.

Extract all five features after installing Stanza Arabic models and obtaining the lexicon:

```bash
source .venv/bin/activate
python -m pip install -r requirements-phase3.txt
python -c "import stanza; stanza.download('ar', processors='tokenize,pos,lemma')"
python -m src.feature_engineering --valence-lexicon data/external/arabic_valence_lexicon.csv
```

Record the lexicon's source, license, coverage, and score scale in the report. Until then, F92 extraction is not complete.
