# Methodology

## Dataset scope

I use only the `from_title_and_content` subset of [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts): 2,574 source papers and 12,870 texts. The subset name describes how the AI abstracts were generated. The dataset has no separate title or content columns. Each paper has five text fields: the human abstract and four AI abstracts (ALLaM, Jais, Llama, OpenAI).

## Phase 1: data acquisition and splitting

- I check the schema, data types, missing, empty and whitespace-only values, duplicate papers, repeated texts and Human/AI label conflicts.
- `is_valid_text` marks whether a text is a non-empty string with at least one letter or digit. Records are never deleted silently. The four punctuation-only texts are kept in the Phase 1/2 files and excluded from the Phase 3 feature table.
- The split is made before any preprocessing. The five texts of a paper are closely related, so all five go to the same subset. Papers with identical text (after NFKC and whitespace normalization) are also kept together, using a union-find grouping. Because of this grouping, the final sizes (train 8,995 / validation 1,945 / test 1,930) are close to 70/15/15 but not exact.

## Phase 2: preprocessing and EDA

Each text is kept in several forms, because each task needs a different one:

| Column | Content | Used for |
|---|---|---|
| `text` | original text, unchanged | F4, F26 |
| `morph_text` | diacritics and tatweel removed; words and punctuation kept | Stanza (F48, F70, F92), AraBERT |
| `normalized_text` | normalized Arabic letters, Arabic words only | EDA |
| `stopword_removed_text` | normalized words without stop words | n-grams, word clouds |
| `stemmed_text` | ISRI stems | TF-IDF |

The same fixed transformations are applied to every subset. All EDA statistics and plots use the training set only. They cover word and sentence length, type-token ratio, function words, punctuation, n-grams and word clouds. Function-word statistics are computed before stop words are removed.

## Phase 3: feature engineering

### Assigned features

I am number 4 on the female roster of 22 students: `f(k) = 22k + 4`, for `k = 0..4`, giving F4, F26, F48, F70 and F92.

| No. | Feature | Definition |
|:--:|---|---|
| F4 | Whitespace ratio | `sum(c.isspace() for c in text) / len(text)`, on the original text (newlines and tabs included) |
| F26 | Comma count | `text.count('،') + text.count(',')`, on the original text |
| F48 | Verb count | words tagged `UPOS=VERB` by Stanza Arabic (`tokenize,mwt,pos,lemma`); `AUX` is not counted |
| F70 | First-person features | words tagged `Person=1`. Stanza's MWT step splits clitics, so attached pronouns (e.g. ـنا in وجدنا) are counted. Explicit `أنا`/`نحن` are counted when the tag is missing, with no double counting |
| F92 | Emotional valence | mean NRC VAD v1 valence (0–1) of the words found in the Arabic lexicon; `NaN` when no word matches |

None of the five features uses the ISRI stems. For F92, the lemma is looked up first, then the word form.

The NRC VAD v1 Arabic file (`OneFilePerLanguage/Arabic-NRC-VAD-Lexicon.txt`) is converted to 10,832 single-word entries. Multiword and untranslated entries are dropped, and duplicate translations are averaged. Coverage is the number of matched words divided by the number of Arabic words. F92 is left as `NaN` instead of 0, so a missing score is not treated as neutral. Any imputation in Phase 4 must be fit on the training set only.

### Text representations

The rubric also asks for TF-IDF and BERT representations. They are kept separate from the five assigned features:

1. **TF-IDF**: unigrams and bigrams on the ISRI stems, 10,000 terms, fit on the training set only, then applied to validation and test.
2. **AraBERT**: `aubmindlab/bert-base-arabertv02` on `morph_text`, attention-mask mean pooling, max 256 tokens, 768 dimensions. The model is pretrained and not fine-tuned here, and no labels are used.

### Data split

Phase 3 reuses the Phase 1 split without changes. Features are computed for every valid text. Comparisons, plots and correlations use the training set only. Validation is kept for model selection and test for the final evaluation in Phase 4.

### Limitations

- Stanza can mis-tag ambiguous unvowelled Arabic, which affects F48 and F70.
- F70 is a word-level count, so subjects that are dropped and implied only by the verb may be missed.
- The Arabic NRC words are machine translations of English words that were rated by people. The Arabic words were not rated themselves, and some translations are wrong.
- AraBERT truncates texts longer than 256 subword tokens.

## Reproducibility

- `python -m src.main` runs Phases 1–3. The raw dataset is stored in `data/raw/`. The Stanza models, the NRC lexicon and the AraBERT weights are downloaded automatically on the first run.
- The NRC lexicon is not stored in Git because its license does not allow redistribution.
- Phase 3 saves a checkpoint every 100 texts and continues from it after an interruption. The checkpoint is reused only if the Phase 2 data, the lexicon and the feature definitions are unchanged. AraBERT is skipped when its embeddings are already complete.
- Stanza is pinned to 1.9.2 and torch to 2.2.2. Torch 2.2.2 is the last release for Intel Macs, and newer Stanza models do not load with it.

## Sources

- Dataset: https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts
- spaCy Arabic stop-word list (MIT License): https://github.com/explosion/spaCy
- ISRI stemmer: https://www.nltk.org/api/nltk.stem.isri.html
- Stanza: https://stanfordnlp.github.io/stanza/
- Universal Dependencies, Person feature: https://universaldependencies.org/u/feat/Person.html
- Mohammad, S. M. (2018). [Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words](https://aclanthology.org/P18-1017/). ACL. [NRC VAD lexicon](https://saifmohammad.com/WebPages/nrc-vad.html)
- AraBERT: https://huggingface.co/aubmindlab/bert-base-arabertv02
