# MSIS-822 — Methodology and Reproducibility

## Grounding in the assignment

- **Phase 1**, tasks 1.1–1.3: HF dataset, repo, inspect schema, target distribution, quality checks.
- **Phase 2**, task 2.1: Arabic normalization, tashkeel removal, standard Arabic stop list,
  ISRI stemming. Task 2.2: average word/sentence lengths, TTR, n-grams, function
  words, punctuation, and optional genuinely Arabic-rendered word clouds.
- **Phase 3**, task 3.1: custom stylometric features assigned by roster/formula.
  Code has been prepared, but NOT presented as a completed Phase 3 without the
  Arabic NLP model and a properly sourced emotional valence lexicon.
- Phase 4 and 5 are pending.

## Dataset scope (important)

Use **only** the `from_title_and_content` generation method, NOT all three
methods. **The dataset DOES NOT expose title/content as separate columns.** The
method's name describes what information was supplied to generators. Five
fields contain the human original and four AI outputs. This is 2,574 source
papers and nominally 12,870 text records before any quality adjustments.

## Leakage-prevention design

Since each paper has 1 original and 4 corresponding generations, the five
texts MUST NOT be randomly split as independent rows. Phase 1 creates the
train/validation/test partition **before preprocessing**; all versions of a
source paper share a partition. A disjoint-set union also links papers with
identical NFKC/whitespace-equivalent full text, preventing exact duplicate
content from crossing partitions. This may produce ratios slightly different
from 70/15/15. These are *group-aware* approximate targets.

Phase 2 applies deterministic, stateless transformations to all partitions,
but draws comparison plots and frequency/linguistic EDA from **train only**.
No trained vocabularies, scalers, embedding fitting, classifiers or text-derived
feature-selection thresholds are fit using validation/test.

## Preserve TWO kinds of views

- `text`: immutable ORIGINAL for F4 (raw whitespace / raw character count) and
  F26 (number of Arabic `،` plus Western `,` commas).
- `morph_text`: original with only diacritics + tatweel removed, punctuation
  and stop words retained. Morphology for F48/F70 is NEVER derived from stems.
- `normalized_text`: normalized Arabic-only word view for EDA.
- `stopword_removed_text`: common/function words removed for content-centric
  n-grams and word clouds. Function-word EDA is computed before removal.
- `stemmed_text`: ISRI-stemmed view kept separate for future models.

## Assigned feature set (female roster: i=4, n=22)

Five feature positions: [4, 26, 48, 70, 92] (`f_{k+1}=22*k+4`).

- **F4**: `sum(ch.isspace() for ch in text) / len(text)`; missing -> NaN.
- **F26**: occurrences of `،` and `,` in original text.
- **F48**: number of words tagged `UPOS=VERB` by Arabic Stanza UD POS;
  AUX excluded by convention.
- **F70**: count of Arabic morphologically analyzed tokens with `Person=1`
  in Stanza morphological features. Captures overt first-person pronouns and
  verb inflection as tagged; subject elision means some person reference can
  be missed. Precisely this *operationalization* must be declared in report.
- **F92**: mean word-level emotional valence over tokens found in a properly
  cited, verified Arabic valence lexicon, 0–1 score scale. Lexicon coverage is
  reported. No-match -> NaN; **never impute unobserved valence as 0 / neutral**.

The exact treatment of verb POS, grammatical person and word-level valence
must be validated against annotated Arabic examples once model+lexicon are
available. Phase 3 outputs ONLY the five custom stylometric features (with
`label`, `split`, `source_row_id` metadata), and separate coverage diagnostics.
Other future textual representations such as TF-IDF/BERT are required by the
FINAL PROJECT RUBRIC for feature engineering, but are NOT substitutes for
these five assigned stylometric features.

## Wordclouds

A readable Arabic cloud requires a suitable font, glyph reshaping and bidi.
Therefore it is **optional** and skipped explicitly when no font is supplied.
The two n-gram analyses and all other plots still run automatically.

## Source, models, stopwords

- Dataset: https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts
- spaCy Arabic stop list (MIT License): https://github.com/explosion/spaCy
- ISRI stemmer: https://www.nltk.org/api/nltk.stem.isri.html
- Stanza: https://stanfordnlp.github.io/stanza/
- Universal Dependencies morphological attributes: https://universaldependencies.org/u/feat/Person.html
- Published valence lexicon (obtain legally, then document citation, version,
  token coverage, and exact source): https://saifmohammad.com/WebPages/nrc-vad.html
  **Check license and Arabic coverage before using; English-only data is not
  directly an Arabic lexicon. Do not translate scores without methodology.**

## Data-quality policy

Phase 1 never silently deletes examples: `is_valid_text` records whether each
sample is a non-empty string with at least one alphanumeric symbol. Every source
paper's five texts retain one shared `split`. Phase 2 descriptive EDA uses only
valid `train` texts. Invalid records remain in the auditable saved compressed CSV;
model training must filter `is_valid_text == True` and should resolve any
cross-label exact-text inconsistencies before fitting a classifier.

F4/F26 are calculated on `text` during Phase 2 and compared again in optional
Phase 3, so Arabic normalization cannot alter the counted whitespace/commas.
