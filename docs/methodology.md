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
| `morph_text` | diacritics and tatweel removed; words and punctuation kept | CAMeL BERT (F48, F70), Stanza (F92), the five BERT models |
| `normalized_text` | normalized Arabic letters, Arabic words only | EDA, TF-IDF |
| `stopword_removed_text` | normalized words without stop words | n-grams, word clouds |
| `stemmed_text` | ISRI stems | EDA, TF-IDF variants in Phase 4 |

The same fixed transformations are applied to every subset. All EDA statistics and plots use the training set only. They cover word and sentence length, type-token ratio, function words, punctuation, n-grams and word clouds. Function-word statistics are computed before stop words are removed.

## Phase 3: feature engineering

### Assigned features

I am number 4 on the female roster of 22 students: `f(k) = 22k + 4`, for `k = 0..4`, giving F4, F26, F48, F70 and F92.

| No. | Feature | Definition |
|:--:|---|---|
| F4 | Whitespace ratio | `sum(c.isspace() for c in text) / len(text)`, on the original text (newlines and tabs included) |
| F26 | Comma count | `text.count('،') + text.count(',')`, on the original text |
| F48 | Verb count | CAMeL BERT words tagged `pos=verb` |
| F70 | First-person features | CAMeL BERT verbs or pronouns with `per=1`, or words with a first-person attached pronoun, counted once per word, except «ي» as “my” on a noun, which I counted only when the noun ends in ة (تجربة → تجربتي) |
| F92 | Emotional valence | mean NRC VAD v1 valence (0–1) of the words found in the Arabic lexicon; `NaN` when no word matches |

I checked verb and first-person counts on 20 selected training excerpts. Stanza matched 14/20 counts for each feature. CAMeL MLE matched 18/20 for verbs and 20/20 for first person. CAMeL BERT matched 20/20 for both, so I used it for F48 and F70. This small diagnostic checks counts, not word-level accuracy. Stanza supplies lemmas for F92.

None of the five features uses the ISRI stems. For F92, the lemma is looked up first, then the word form.

The NRC VAD v1 Arabic file (`OneFilePerLanguage/Arabic-NRC-VAD-Lexicon.txt`) is converted to 10,832 single-word entries. Multiword and untranslated entries are dropped, and duplicate translations are averaged. Coverage is the number of matched words divided by the number of Arabic words. F92 is left as `NaN` instead of 0, so a missing score is not treated as neutral. Any imputation in Phase 4 must be fit on the training set only.

### Text representations

The rubric also asks for TF-IDF and BERT representations. They are kept separate from the five assigned features:

1. **TF-IDF**: words and 2-word n-grams on `normalized_text`, 10,000 terms (min_df 2), sublinear tf, smooth idf and L2-normalized rows. It is fit on the training set only, then applied to validation and test. The notebook shows the term-document matrix of my data and the full calculation for one text, checked against the saved matrix.
2. **Five BERT models** on `morph_text`, max 256 tokens, attention-mask mean pooling of the last layer, 768 numbers per text:

| Name | Hugging Face model | Why |
|---|---|---|
| AraBERT | `aubmindlab/bert-base-arabertv02` | Arabic BERT, the most used one |
| CAMeLBERT-MSA | `CAMeL-Lab/bert-base-arabic-camelbert-msa` | trained on Modern Standard Arabic only, like the abstracts |
| ARBERT | `UBC-NLP/ARBERT` | trained on a large MSA corpus |
| ArabicBERT | `asafaya/bert-base-arabic` | trained on Arabic Wikipedia and OSCAR |
| XLM-RoBERTa | `FacebookAI/xlm-roberta-base` | multilingual, to compare with the Arabic-only models |

AraBERT is also saved with the [CLS] vector instead of the mean, to compare the two in Phase 4. In Phase 3 the BERT models are frozen (feature-based) and no labels are used.

### Data split

Phase 3 reuses the Phase 1 split without changes. Features are computed for every valid text. Comparisons, plots and correlations use the training set only. Validation is kept for model selection and test for the final evaluation in Phase 4.

### Limitations

- In the diagnostic passage, Stanza 1.9.2 missed قمنا and نحاول and treated the end of وبوركينا as a pronoun. CAMeL BERT handled these examples but missed معنا. See Notebook 03 for the passage and exact token flags. These examples cannot estimate corpus-wide accuracy.
- F70 is a word-level count, so subjects that are dropped and implied only by the verb may be missed.
- The Arabic NRC words are machine translations of English words that were rated by people. The Arabic words were not rated themselves, and some translations are wrong.
- The BERT models cut texts longer than 256 tokens: 1.2–2.9% of the texts for the Arabic models and 8.7% for XLM-RoBERTa (`phase3_bert_token_lengths.csv`).

## Phase 4: models and evaluation

### Setup

- Feature sets: the five stylometric features, TF-IDF, the five BERT embeddings, and the five features combined with each BERT.
- `AI` is the positive class. Because the data is 80% AI, I compared imbalance strategies and used class weighting in models that support it, and I report macro F1 next to accuracy, precision, recall, F1 and ROC-AUC.
- Each grid point is trained on the training set only. The best setting is chosen by validation macro F1 (ties broken by ROC-AUC). The test set is used once, for the final models.
- Scaling and median imputation are fit on the training set only. TF-IDF is used as it is.

### Models

| Task | Models |
|---|---|
| 4.1 Baseline | Logistic regression with gradient descent and Decision Tree (five features), Multinomial Naive Bayes (TF-IDF) |
| 4.2 Traditional ML | KNN, SVM (RBF), Random Forest, HistGradientBoostingClassifier (five features); logistic regression with gradient descent, Linear SVM, SVM (RBF), KNN, Random Forest (TF-IDF); logistic regression with gradient descent, SVM (RBF), KNN (each BERT) |
| 4.3 Deep learning | Feedforward networks on TF-IDF and frozen BERT embeddings. I selected the AraBERT network with two hidden layers (256 and 128 units), ReLU, dropout, SGD and early stopping on validation macro F1. |
| Extra | Logistic regression and feedforward network on the five features + each BERT |

I used a custom logistic regression implementation (`GradientDescentLogisticRegression`). It minimizes the class-weighted cross-entropy with L2 regularization by full-batch gradient descent. The step size is 1/L, where L is the Lipschitz constant of the gradient, estimated by power iteration, and Nesterov momentum speeds up convergence. With the same regularization, it gives the same validation ROC-AUC as scikit-learn's `LogisticRegression`.

For Task 4.3 I use both ways of using BERT from my course:

- **Feature-based**: BERT is frozen, and a feedforward network is trained on its vectors.

Every choice in Phase 4 (imbalance method, optimizer, TF-IDF settings, model, BERT model, pooling, network settings) is made on validation with a fixed rule, and listed in `phase4_decisions.csv`.

### Evaluation and analysis

- Test metrics, confusion matrices and ROC curves for every model.
- Accuracy for each generator, to see which sources are hardest.
- Error analysis of the best validation model: its wrong test predictions, error rate per generator, and the average features of correct and wrong predictions.
- Feature importance for the five features: standardized logistic regression coefficients and gradient boosting permutation importance (validation ROC-AUC drop). For TF-IDF, the normalized words and word pairs with the largest logistic regression weights.
- Leave-one-generator-out: for each AI generator, a model is trained without it and tested on Human texts plus that generator only. The TF-IDF vocabulary comes from the full training set, which uses no labels.
- Grouped vs random split: the same models trained on a random row-level 70/30 split, to check whether the grouped split changes the results.

### Results

I selected the classifier on validation macro F1. The test scores are below.

## Phase 5: analysis and interpretation

Phase 5 reads the 43 trained models and their test predictions.

- **5.1 Comparison of all models.** Test macro F1 of every model with a 95% bootstrap interval: the 1,930 test texts are resampled 1,000 times with replacement, the same resamples for every model (Efron & Tibshirani, 1993). For each feature family I take the model with the best validation macro F1, so the test split does not choose it. Two models are compared with the exact McNemar test on the texts where only one of them is right (McNemar, 1947; Dietterich, 1998). I also count the errors two models share and the error rate per generator.
- **5.2 Feature importance.** I examine Random Forest and a single decision tree on my five features and the SVM (RBF) on TF-IDF. For the tree: Gini importance and permutation importance (drop in validation macro F1, 20 repeats). The RBF SVM has no weight per word, so for each of the 100 most frequent validation words I set its TF-IDF value to 0 in the texts that contain it, normalize the row again, and measure the mean change of the SVM decision value (occlusion; Zeiler & Fergus, 2014). The logistic regression weight of the same word is shown for comparison.
- **5.3** The [project presentation](../reports/presentations/MSIS822_FinalProject_4840148_JumanahAlrehaili.pptx) summarizes the methods and results.

### Phase 5 results

| Family | Selected model | Test macro F1 | 95% interval | Errors |
|---|---|---:|---:|---:|
| 5 stylometric features | Random Forest | 0.722 | 0.696–0.746 | 353 |
| TF-IDF | SVM (RBF) | 0.963 | 0.952–0.973 | 46 |
| BERT frozen | Feedforward NN | 0.981 | 0.973–0.988 | 24 |
| BERT frozen + 5 features | Feedforward NN | 0.979 | 0.971–0.987 | 26 |

I chose the feedforward network on frozen AraBERT embeddings using validation macro F1. It mislabeled 7 of 386 human texts and 17 of 1,544 generated texts. Adding the five features reduced both validation and test macro F1. The paired 95% interval for the macro F1 gain from TF-IDF SVM to the network was 0.0081 to 0.0273, based on 2,000 resamples of whole papers.

### Limitations of Phase 5

- With 386 human test texts, differences below about 0.01 macro F1 are inside the bootstrap intervals.
- Word removal measures one word at a time; words that work together are not captured.
- Some strong signals (the standalone و, keyword lists) come from how this dataset was written and may not hold for other texts.

## Reproducibility

Phase 3 reads `data/processed/camel_counts.csv` by record ID. To reproduce those counts from scratch, run Phases 1 and 2 first and move the old counts aside. In a separate environment with [CAMeL Tools](https://camel-tools.readthedocs.io/) 1.6.0 and the MSA morphology database and BERT disambiguator installed, run `python -m src.camel_counts`. It resumes an interrupted run on the same data. Return to the project environment for Phases 3–5.


- `python -m src.pipeline` runs Phases 1–5. The raw dataset is stored in `data/raw/`. The Stanza models, the NRC lexicon and the BERT weights are downloaded automatically on the first run.
- The NRC lexicon is not stored in Git because its license does not allow redistribution.
- Phase 3 saves a checkpoint every 100 texts and continues from it after an interruption. The checkpoint is reused only if the Phase 2 data, the lexicon and the feature definitions are unchanged. Each BERT model is skipped when its embeddings are already complete.
- Phase 4 uses fixed random seeds (42), so a rerun gives the same results. The trained models are saved in `models/` and are not stored in Git.
- Stanza is pinned to 1.9.2 and torch to 2.2.2. Torch 2.2.2 is the last release for Intel Macs, and newer Stanza models do not load with it.

## Sources

- [CAMeL Tools, Obeid et al. (2020)](https://aclanthology.org/2020.lrec-1.868/)

- Dataset: https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts
- spaCy Arabic stop-word list (MIT License): https://github.com/explosion/spaCy
- ISRI stemmer: https://www.nltk.org/api/nltk.stem.isri.html
- Stanza: https://stanfordnlp.github.io/stanza/
- Universal Dependencies, Person feature: https://universaldependencies.org/u/feat/Person.html
- Mohammad, S. M. (2018). [Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words](https://aclanthology.org/P18-1017/). ACL. [NRC VAD lexicon](https://saifmohammad.com/WebPages/nrc-vad.html)
- BERT models: [AraBERT](https://huggingface.co/aubmindlab/bert-base-arabertv02), [CAMeLBERT-MSA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa), [ARBERT](https://huggingface.co/UBC-NLP/ARBERT), [ArabicBERT](https://huggingface.co/asafaya/bert-base-arabic), [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base)
- Bootstrap: Efron & Tibshirani (1993); McNemar (1947); Dietterich (1998); occlusion: Zeiler & Fergus (2014)
- [Course illustrations, paper extracts and API references](references/README.md)
- Full list: README, References

## Task 5.2 · SVM input sensitivity

The RBF SVM on frozen AraBERT led Task 4.2 on validation (macro F1 0.9802). I replaced 48 of its 768 inputs at a time with their training means. The largest average absolute change in the decision score was 0.120 for dimensions 1–48. These groups have no fixed linguistic meaning. [Figure](../reports/figures/phase5_arabert_svm_blocks.png)

## Model names and weighting

I used scikit-learn’s [HistGradientBoostingClassifier](https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) for the Gradient Boosting rows. I tested four combinations of learning rate and maximum leaves. XGBoost appears in the task description as an example only.

I compared imbalance methods with logistic regression. Among the six five-feature classifiers, five used balanced class weights. KNN used equal votes from the five nearest neighbors.
