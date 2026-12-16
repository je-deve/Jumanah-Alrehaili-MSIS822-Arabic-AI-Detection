# Data dictionary: selected method `from_title_and_content`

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

## Phase 3 feature table (`data/processed/phase3_five_features.csv`)
One row per valid text (12,866 rows; the 4 punctuation-only texts are excluded).
Metadata: `source_row_id`, `source_column`, `generator`, `split`, `label`.

| Column | Feature | Type |
|---|---|---|
| `f4_whitespace_ratio` | F4: whitespace characters / all characters (original text) | float 0–1 |
| `f26_comma_count` | F26: Arabic `،` + Western `,` commas (original text) | integer |
| `f48_verb_count` | F48: CAMeL BERT words tagged `pos=verb` | integer |
| `f70_first_person_count` | F70: CAMeL BERT verbs or pronouns with `per=1`, or words with a first-person attached pronoun, counted once per word | integer |
| `f92_emotional_valence` | F92: mean NRC valence of matched words | float 0–1, `NaN` if no match |

`camel_counts.csv` stores these F48 and F70 counts by record ID. The examples column shows up to five first-person words for inspection.

## Phase 3 text representations (`data/processed/representations/`; TF-IDF files and row IDs are in Git, BERT `.npy` vectors are not)
- `tfidf_{train,validation,test}.npz`: sparse TF-IDF (words + 2-word n-grams, `normalized_text`, 10,000 terms, fit on train); `tfidf_vectorizer.joblib`.
- `{arabert,camelbert,arbert,arabicbert,xlmr}_{train,validation,test}.npy`: 768-d mean-pooled embeddings of each BERT model.
- `arabert_cls_{train,validation,test}.npy`: 768-d AraBERT [CLS] vectors.
- `{name}_complete.json`: written when all splits of a BERT model are done.
- `row_ids_{split}.csv`: row order (`record_id`, `source_row_id`, `label`, `generator`), shared by all representations.

## Models (`models/`, not in Git)
`phase4_<feature set>_<model>.joblib`: the preprocessing and the fitted model of every Phase 4 model (43 files).

## Tables (`reports/tables/`)

### Phase 1
| File | What it has |
|---|---|
| `phase1_schema.csv` | columns of the original dataset and their types |
| `phase1_split_counts.csv` | Human and AI texts in train, validation and test |
| `phase1_split_comparison.csv` | random rows, stratified rows and grouped by paper: texts per split, AI share, papers in more than one split (leakage) |
| `phase1_data_quality_snapshot.csv` | missing, empty and whitespace-only texts, duplicate papers, repeated texts, texts with both labels, punctuation-only texts |
| `phase1_punctuation_only.csv` | the 4 texts that have only punctuation (excluded later) |

### Phase 2 (training split)
| File | What it has |
|---|---|
| `phase2_preprocessing_examples_train.csv` | example texts through every step: original, morph, normalized, without stop words, stemmed |
| `phase2_preprocessing_audit_train.csv` | characters and words of each training text after each step |
| `phase2_preprocessing_summary_train.csv` | the same, averaged per class |
| `phase2_training_statistics.csv` | statistics of each training text: words, word length, sentence length, TTR, function-word ratio, punctuation |
| `phase2_linguistic_summary_train.csv` | mean, median and standard deviation of these statistics per class |
| `phase2_by_generator_train.csv` | the same per generator |
| `phase2_raw_features_train.csv` | F4 and F26 per class (mean, median, standard deviation) |
| `phase2_top_words.csv` | most frequent words per class |
| `phase2_function_words.csv` | most frequent function words per class |
| `phase2_punctuation.csv` | punctuation marks per class |
| `phase2_2gram_top.csv`, `phase2_3gram_top.csv` | most frequent 2-grams and 3-grams per class |

### Phase 3
| File | What it has |
|---|---|
| `phase3_feature_dictionary.csv` | my five features, their number and where each comes from |
| `phase3_quality_check.json` | texts processed, texts excluded, missing values per feature |
| `phase3_split_label_counts.csv`, `phase3_training_label_counts.csv` | texts per split and label in the feature table |
| `phase3_first_20_training_features.csv` | the first 20 training rows of the feature table |
| `phase3_feature_summary_train.csv` | count, mean, median and standard deviation of each feature per class |
| `phase3_generator_summary_train.csv` | the same per generator |
| `phase3_feature_correlation_train.csv` | correlation between the five features |
| `phase3_valence_coverage_train.csv` | how many words of each text are in the NRC lexicon (F92 coverage) |
| `phase3_term_document_matrix.csv` | training counts of four words in each source |
| `phase3_tfidf_idf_examples.csv` | IDF of a common, a medium and a rare word |
| `phase3_tfidf_calculation_one_text.csv`, `phase3_tfidf_calculation_summary.json` | TF-IDF of one training text step by step (count, tf, df, idf, L2 norm, final weight) |
| `phase3_tfidf_matrix_example.csv` | TF-IDF weights of the five abstracts of one paper |
| `phase3_tfidf_info.json` | TF-IDF settings and vocabulary size |
| `phase3_tfidf_vocabulary.csv` | the 10,000 TF-IDF terms |
| `phase3_bert_tokenization_example.csv` | one sentence through the five tokenizers (tokens and ids) |
| `phase3_bert_token_lengths.csv` | median and 90th percentile of tokens per text, share over 256 tokens |
| `phase3_{arabert,camelbert,arbert,arabicbert,xlmr,arabert_cls}_info.json` | model name, pooling, maximum length and rows of each BERT representation |

### Phase 4
| File | What it has |
|---|---|
| `phase4_learning_curves.csv` | Training and validation loss, fraction misclassified and validation macro F1. One row per epoch, boosting round or sampled GD iteration (first, every tenth, last). Selected marks the restored network epoch or final fitted step. |
| `phase4_error_counts.csv` | Number misclassified out of 8,995 training, 1,941 validation and 1,930 test texts per model. |
| `phase4_imbalance_comparison.csv` | six ways to handle the 1 : 4 imbalance, on validation |
| `phase4_optimizer_comparison.csv` | plain gradient descent, Nesterov and L-BFGS: loss, iterations, time, macro F1 |
| `phase4_tfidf_settings_validation.csv` | ten TF-IDF versions with the same logistic regression |
| `phase4_validation_results.csv` | every model and grid point with its validation metrics |
| `phase4_model_comparison_validation.csv` | best setting of each model on each feature set |
| `phase4_bert_comparison_validation.csv` | macro F1 of each classifier on each of the five BERTs |
| `phase4_pooling_comparison_validation.csv` | mean pooling against the [CLS] vector |
| `phase4_network_settings_validation.csv` | feedforward network: optimizer, layers and units |
| `phase4_combined_vs_bert_validation.csv` | BERT alone against BERT + my five features |
| `phase4_feature_ablation_validation.csv` | each feature alone and all five without it |
| `phase4_decisions.csv` | every choice: what I compared, the rule, what I chose, the validation scores |
| `phase4_test_results.csv` | final test metrics of every model |
| `phase4_confusion_matrices.csv` | test confusion counts of every model |
| `phase4_test_predictions.csv` | test score and predicted label of every model for every text |
| `phase4_accuracy_by_generator_test.csv` | share of correct test texts per generator |
| `phase4_best_model_errors_test.csv` | the test texts the best validation model gets wrong |
| `phase4_best_model_error_rate_by_generator.csv` | its errors per generator |
| `phase4_best_model_error_profile.csv` | mean features of its right and wrong texts |
| `phase4_stylometric_feature_importance.csv` | importance of my five features: standardized logistic regression coefficient and permutation importance (ROC-AUC drop) |
| `phase4_top_tfidf_terms.csv` | the 15 words with the largest weights of my gradient descent logistic regression, for each class |
| `phase4_leave_one_generator_out.csv` | results when one AI generator is left out of training |
| `phase4_grouped_vs_random_split.csv` | grouped split against a random row split |

### Phase 5

The table `phase5_random_forest_importance.csv` reports Gini importance and changes in validation macro F1 after 20 permutations per feature.
| File | What it has |
|---|---|
| `phase5_all_models_test_intervals.csv` | every model with its family, test macro F1, 95% bootstrap interval and errors |
| `phase5_family_comparison.csv` | one model per feature family (chosen on validation), with test macro F1 and interval |
| `phase5_mcnemar_tests.csv` | McNemar test between two models: texts only A gets right, only B gets right, p-value |
| `phase5_error_overlap.csv` | test errors shared by each pair of models (diagonal = errors of the model) |
| `phase5_error_rate_by_generator.csv` | share of test texts each model gets wrong, per generator |
| `phase5_errors_shared_by_strong_models.csv` | the test texts both the TF-IDF SVM and the AraBERT network get wrong, with the text |
| `phase5_decision_tree_importance.csv` | Gini importance and permutation importance of the five features |
| `phase5_arabert_svm_blocks.csv` | Average absolute change in the SVM decision score for each 48-dimensional block on validation data |
| `phase5_tfidf_svm_terms.csv` | the 15 words that push the SVM most towards AI and towards Human |
| `phase5_tfidf_svm_terms_all.csv` | all 100 words checked |
| `phase5_tfidf_svm_terms_info.json` | words checked and agreement with logistic regression |
| `phase5_standalone_waw_by_generator.csv` | share of training texts with a standalone و, per generator |

## Figures (`reports/figures/`)

| File | What it shows |
|---|---|
| `pipeline.png` | the whole project, Phases 1–5 |
| `phase1_class_balance.png` | Human and AI texts |
| `phase1_split_balance.png` | Human and AI texts in each split |
| `phase2_mean_sentence_length_words.png`, `phase2_avg_word_length.png`, `phase2_type_token_ratio.png`, `phase2_function_word_ratio.png`, `phase2_punctuation_per_100_chars.png` | each statistic, Human against AI (train) |
| `phase2_wordcloud_human.png`, `phase2_wordcloud_ai.png` | word clouds of each class |
| `phase2_2gram_frequency.png`, `phase2_3gram_frequency.png` | most frequent 2-grams and 3-grams |
| `phase3_f4_whitespace_ratio_boxplot_train.png` … `phase3_f92_emotional_valence_boxplot_train.png` | box plot of each of my five features by class |
| `phase3_valence_coverage_train.png` | share of words found in the NRC lexicon |
| `phase3_term_document_matrix.png` | term-document matrix and each source as a vector of two word counts |
| `phase4_imbalance_comparison.png` | the six imbalance methods |
| `phase4_gradient_descent_loss.png` | loss of my gradient descent and Nesterov per iteration |
| `phase4_tfidf_settings.png` | the ten TF-IDF versions |
| `phase4_bert_comparison.png` | the five BERTs |
| `phase4_feature_ablation.png` | each feature alone and all without it |
| `phase4_model_comparison.png` | test macro F1 of every model |
| `phase4_confusion_matrices.png`, `phase4_roc_curves.png` | test confusion matrices and ROC curves |
| `phase4_accuracy_by_generator.png` | test accuracy per generator |
| `phase4_stylometric_feature_importance.png`, `phase4_top_tfidf_terms.png` | importance of my features and the top TF-IDF words |
| `phase4_leave_one_generator_out.png` | results with one generator left out of training |
| `phase5_all_models_test_intervals.png` | every model with its bootstrap interval |
| `phase5_confusion_matrices_families.png` | confusion matrices of one model per family |
| `phase5_error_overlap.png` | errors shared by the strong models |
| `phase5_decision_tree.png` | first three levels of the Decision Tree |
| `phase5_decision_tree_importance.png` | Gini and permutation importance |
| `phase5_tfidf_svm_terms.png` | words that push the TF-IDF SVM towards AI or Human |
