# Data dictionary — selected method `from_title_and_content`

## Dataset source (original, unchanged)
`KFUPM-JRCAI/arabic-generated-abstracts` is stored with its original Arrow
representation in `data/raw/arabic-generated-abstracts/from_title_and_content`.
Each source record has these five fields:

| Field | Label | Generator |
|---|---|---|
| `original_abstract` | Human | human |
| `allam_generated_abstract` | AI | allam |
| `jais_generated_abstract` | AI | jais |
| `llama_generated_abstract` | AI | llama |
| `openai_generated_abstract` | AI | openai |

There are no separate `title` or `content` fields. The subset name describes
how the AI abstracts were generated.

## Phase 1 saved long-form dataset
`generation_method`, `source_row_id`, `source_column`, `generator`, `text`
(unaltered), `label`, `is_valid_text`, `split` (train / validation / test).
Each source paper has five related text rows, kept in a single split.

## Phase 2 additional columns
- `morph_text`: lightly normalized, punctuation-preserving form (not stemmed).
- `normalized_text`: Arabic-only normalized content analysis view.
- `stopword_removed_text`: normalized words with common stop words removed.
- `stemmed_text`: stopword-filtered tokens after ISRI stemming.
- `f4_whitespace_ratio`: whitespace chars / all raw chars.
- `f26_comma_count`: occurrences of Arabic+Western comma in raw text.

## Phase 3 feature table (`data/processed/phase3_five_features.csv.gz`)
One row per valid text (12,866 rows; the 4 punctuation-only texts are excluded).
Metadata: `source_row_id`, `source_column`, `generator`, `split`, `label`.

| Column | Feature | Type |
|---|---|---|
| `f4_whitespace_ratio` | F4: whitespace characters / all characters (original text) | float 0–1 |
| `f26_comma_count` | F26: Arabic `،` + Western `,` commas (original text) | integer |
| `f48_verb_count` | F48: Stanza tokens with `UPOS=VERB` | integer |
| `f70_first_person_count` | F70: Stanza tokens with `Person=1` (incl. clitics) | integer |
| `f92_emotional_valence` | F92: mean NRC valence of matched words | float 0–1, `NaN` if no match |

## Phase 3 text representations (`data/processed/representations/`, not in Git)
- `tfidf_{train,validation,test}.npz`: sparse TF-IDF (unigram+bigram, ISRI stems, 10,000 terms, fit on train).
- `arabert_{train,validation,test}.npy`: 768-d mean-pooled AraBERT v0.2 embeddings.
- `row_ids_{split}.csv`: row order (`record_id`, `source_row_id`, `label`, `generator`) for both.
