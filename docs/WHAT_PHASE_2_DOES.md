# Phase 2 — What I did

1. **Arabic normalization:** harmonized Alif/Hamza variants and Alif Maqsura,
   and created an Arabic-only view for word analysis.
2. **Diacritics removal:** removed tashkeel and tatweel in a separate `morph_text` view.
   The original text is not changed.
3. **Arabic stop words:** used the stored Arabic stop-word list and saved the
   words kept in `stopword_removed_text`.
4. **ISRI stemming:** used NLTK ISRIStemmer on stopword-filtered words and
   saved the result in `stemmed_text`.
5. **Exploratory data analysis:** compared Human and AI word/sentence lengths,
   TTR, function words, punctuation, top words, bigrams, trigrams and plots.
   Charts and summary statistics use only the training split.
6. **Feature checks:** computed F4 and F26 on original raw texts and verified
   they do not change during preprocessing.

**My features:** F4 whitespace ratio, F26 comma count, F48 verb count,
F70 first-person grammatical features, F92 emotional valence.
F48/F70 require an Arabic POS and morphology model. F92 requires a sourced
Arabic valence lexicon. Their extraction functions are already in
`src/feature_engineering.py`; full results belong to Phase 3.

**Run:** `python -m src.phase1` then `python -m src.phase2`, or
`bash run_phases.sh`. Open the notebooks for the step-by-step explanations.
