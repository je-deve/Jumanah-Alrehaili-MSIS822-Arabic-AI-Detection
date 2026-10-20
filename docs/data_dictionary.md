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

No standalone `title` or `content` fields are present. The split name describes
how abstracts were GENERATED. Do not join fields that are not in the dataset.

## Phase 1 saved long-form dataset
`generation_method`, `source_row_id`, `source_column`, `generator`, `text`
(unaltered), `label`, `is_valid_text`, `split` (train / validation / test).
Each source paper has five related text rows, kept in a single split.

## Phase 2 additional columns
- `morph_text`: lightly normalized, punctuation-preserving form, **NOT stems**.
- `normalized_text`: Arabic-only normalized content analysis view.
- `stopword_removed_text`: normalized words with common stop words removed.
- `stemmed_text`: stopword-filtered tokens after ISRI stemming.
- `f4_whitespace_ratio`: whitespace chars / all raw chars.
- `f26_comma_count`: occurrences of Arabic+Western comma in raw text.

## Optional future Phase 3 features
Exactly five floating-point columns: `f4_whitespace_ratio`,
`f26_comma_count`, `f48_verb_count`, `f70_first_person_count`,
`f92_emotional_valence`. Numeric values for F92 are undefined (`NaN`) where
no lexical match was observed; coverage is recorded separately.
