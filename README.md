# Detection of AI-Generated Arabic Text (MSIS822)

Student: Jumanah Alrehaili

![Pipeline](reports/figures/pipeline.png)

**AI assistance.** I used Claude and ChatGPT (Codex) for coding, debugging, notebook edits and checks against the saved data and predictions.

## Review from Python

Run `python -m src.review` from the project root with NumPy and pandas. [review.py](src/review.py) reads the saved full experiment in `data/` and `reports/tables/`. It compares the three taggers on 20 training excerpts, summarizes the five features and embeddings, reproduces logistic probabilities and the paired confidence interval, and checks model errors and selected training steps. It runs offline without Jupyter, trained model files or a GPU.

For the complete training workflow, start with [pipeline.py](src/pipeline.py). The setup and separate commands for morphology and loss curves are below.

### Sample input and output

[20 Arabic excerpts](data/external/morphology_examples.csv) include the manually marked verbs and first-person words. Compare each row by `source_row_id` and `generator` with [Stanza](reports/tables/counts_stanza.csv), [CAMeL MLE](reports/tables/counts_mle.csv) and [CAMeL BERT](reports/tables/counts_bert.csv).

For example, the human excerpt from paper 26 contains one marked verb (تتناول) and no first-person words. The corresponding CAMeL BERT row gives `F48 = 1` and `F70 = 0`. For classification results, see the [test predictions](reports/tables/phase4_test_predictions.csv) and [confusion matrices](reports/tables/phase4_confusion_matrices.csv).

## Project scope

The dataset is [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts). I use only the `from_title_and_content` subset. It has 2,574 source papers, each with one human abstract and four AI abstracts (ALLaM, Jais, Llama, OpenAI), for 12,870 labeled texts: 2,574 Human and 10,296 AI.

## Phases

- **Phase 1: Data acquisition**
  - column and dtype checks, Human/AI labels
  - missing and duplicate checks, repeated texts, label conflicts, punctuation-only records
  - a 70/15/15 split grouped by source paper: train 8,995 / validation 1,945 / test 1,930 texts
- **Phase 2: Preprocessing and EDA**
  - Arabic normalization, diacritics removal, stop-word removal, ISRI stemming
  - word and sentence length, TTR, function words, punctuation, top words, n-grams and word clouds, on the training set only
- **Phase 3: Feature engineering**
  - my five assigned stylometric features
  - TF-IDF (with the term-document matrix and the full calculation for one text) and five BERT models as text representations
  - the Phase 1 split is reused unchanged, and every statistic, chart and fitted vectorizer uses training data only
- **Phase 4: Models and evaluation**
  - baselines, traditional classifiers and feedforward networks on TF-IDF and fixed BERT embeddings
  - every choice compared on validation with a fixed rule (imbalance, optimizer, TF-IDF settings, BERT model, pooling, network)
  - my own logistic regression trained with gradient descent
  - tuning on validation, one final evaluation on test, confusion matrices and error analysis
- **Phase 5: Analysis and reporting**
  - all models compared on test with 95% bootstrap intervals and McNemar tests
  - shared errors between models and error rate per generator
  - feature importance for Random Forest and a single decision tree on the five features, plus the TF-IDF SVM
  - comparison tables, error analysis and presentation

## My assigned features

I am number 4 on the female roster, which has 22 students. The formula is `f(k) = 22k + 4`, for `k = 0..4`.

| No. | Feature | Calculation |
|---|---|---|
| **F4** | Whitespace ratio | whitespace characters / all characters of the original text |
| **F26** | Number of commas | Arabic `،` and English `,` commas in the original text |
| **F48** | Number of verbs | CAMeL BERT words tagged `pos=verb` |
| **F70** | First-person grammatical features | CAMeL BERT verbs or pronouns with `per=1`, or words with a first-person attached pronoun, counted once per word, except «ي» as “my” on a noun, which I counted only when the noun ends in ة (تجربة → تجربتي) |
| **F92** | Emotional valence score | mean NRC VAD (v1, Arabic) valence of matched words, 0–1; `NaN` if no word matches |

I checked verb and first-person counts on 20 selected training excerpts. Stanza matched 14/20 counts for each feature. CAMeL MLE matched 18/20 for verbs and 20/20 for first person. CAMeL BERT matched 20/20 for both, so I used it for F48 and F70. This small diagnostic checks counts, not word-level accuracy. Stanza supplies lemmas for F92.

Training-set means

| Feature | Human | AI |
|---|---:|---:|
| F4 | 0.160 | 0.155 |
| F26 | 6.890 | 4.910 |
| F48 | 10.576 | 9.444 |
| F70 | 1.011 | 0.096 |
| F92 | 0.589 | 0.598 |

The text representations are:

- **TF-IDF**: words and 2-word n-grams on the normalized text, 10,000 terms, fit on the training set only.
- **Five BERT models**, frozen, 768-number mean-pooled vectors: [AraBERT v0.2](https://huggingface.co/aubmindlab/bert-base-arabertv02), [CAMeLBERT-MSA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa), [ARBERT](https://huggingface.co/UBC-NLP/ARBERT), [ArabicBERT](https://huggingface.co/asafaya/bert-base-arabic) and [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base) (multilingual, to compare with the Arabic models).

For Task 4.3 I trained a feedforward classifier on frozen BERT embeddings. Only the classifier weights change.

## Phase 4 results

[Reference images](docs/references/README.md)

[All 43 test results](reports/tables/phase4_test_results.csv) · [Validation decisions](reports/tables/phase4_decisions.csv)

### Loss and error review

[All 43 model pages](reports/Model_review.pdf) · [Selected network](reports/figures/phase4_arabert_learning.png) · [All error rates](reports/figures/phase4_errors_all.png)

After Phase 4, run `python -m src.learning_curves` and then `python -m src.plot_diagnostics` to regenerate the diagnostics. The first command replays the 11 selected networks and 12 logistic regressions, verifies the fitted weights and reads all 300 stages of the gradient boosting model. It keeps the original models and settings. The other 19 classifiers are compared by split. Error rates are evaluated on the original unresampled splits.

The diagnostic curves show unweighted binary cross-entropy and classification error. Both are evaluated after an update, with dropout disabled. The separate optimizer comparison shows the regularized training objective. The test split is excluded from the curves.

## Phase 5 analysis

| Family | Selected model | Test macro F1 | 95% interval | Errors |
|---|---|---:|---:|---:|
| 5 stylometric features | Random Forest | 0.722 | 0.696–0.746 | 353 |
| TF-IDF | SVM (RBF) | 0.963 | 0.952–0.973 | 46 |
| BERT frozen | Feedforward NN | 0.981 | 0.973–0.988 | 24 |
| BERT frozen + 5 features | Feedforward NN | 0.979 | 0.971–0.987 | 26 |

I chose the feedforward network on frozen AraBERT embeddings using validation macro F1. It mislabeled 7 of 386 human texts and 17 of 1,544 generated texts. Adding the five features reduced both validation and test macro F1. The paired 95% interval for the macro F1 gain from TF-IDF SVM to the network was 0.0081 to 0.0273, based on 2,000 resamples of whole papers.

[Project presentation with speaker notes](reports/presentations/MSIS822_FinalProject_4840148_JumanahAlrehaili.pptx) · [Source code guide](src/README.md) · [Sources by project step](docs/references/README.md)

Method, definitions and limitations: [docs/methodology.md](docs/methodology.md). Column descriptions: [docs/data_dictionary.md](docs/data_dictionary.md).

## Running the project (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
```

With Conda instead: `conda env create -f environment.yml`, then `conda activate msis822-arabic-ai`.

`python -m src.pipeline` runs Phases 1–5 and saves the processed data in `data/processed/`, and the tables and figures in `reports/`, and the trained models in `models/`. The raw dataset is stored in `data/raw/`. The Stanza Arabic models, the NRC lexicon and the BERT weights are downloaded automatically on the first run.

Phase 3 reads `data/processed/camel_counts.csv` by record ID. To reproduce those counts from scratch, run Phases 1 and 2 first and move the old counts aside. In a separate environment with [CAMeL Tools](https://camel-tools.readthedocs.io/) 1.6.0 and the MSA morphology database and BERT disambiguator installed, run `python -m src.camel_counts`. It resumes an interrupted run on the same data. Return to the project environment for Phases 3–5.


Options:

- `python -m src.pipeline --phase 4` runs a single phase.
- `python -m src.pipeline --skip-bert` skips the BERT embeddings.
- `python -m src.pipeline --phase 5` runs only the Phase 5 analysis (about 3 minutes); it reads the saved Phase 4 models and predictions.

Open notebooks 01–05 in order with the project kernel. For a fresh checkout, run the pipeline first to restore the ignored matrices and local model files. For a review of an existing run, keep `REBUILD` and `RUN` false. After changing inputs, regenerate the dependent stages before comparing results.

Run `python -m src.verify_results` from the repository root to compare the saved run with the raw data, refit TF-IDF on training rows, check the feature checkpoint and embedding dimensions, and recalculate test metrics for all 43 models. This checks the saved predictions without retraining the networks.

For the 20 excerpts, run `python -m src.compare_tags stanza` in the project environment. Use `python -m src.compare_tags mle` and `python -m src.compare_tags bert` in the CAMeL environment with both disambiguators installed. See [Notebook 03](notebooks/03_phase3_feature_engineering.ipynb) and the [CAMeL Tools paper](https://aclanthology.org/2020.lrec-1.868/).

## Project structure

```text
Jumanah-Alrehaili-MSIS822-Arabic-AI-Detection/
├── README.md                  this file
├── requirements.txt           Python packages (pip)
├── environment.yml            the same environment for Conda
├── .gitignore                 files kept out of Git (generated data, models, NRC lexicon)
├── data/
│   ├── raw/                   original dataset from Hugging Face (not changed)
│   ├── external/              Arabic stop words and the NRC valence lexicon
│   └── processed/             data made by the pipeline, one file per phase
│       └── representations/   TF-IDF matrices and BERT vectors (Phase 3)
├── src/                       all the project code
├── notebooks/                 one notebook per phase (01 to 05)
├── models/                    Phase 4 models generated locally
├── reports/
│   ├── tables/                result tables (CSV / JSON), named phaseN_*
│   ├── figures/               figures (PNG), named phaseN_*
│   ├── presentations/         project slides with speaker notes
│   ├── Model_review.pdf       individual model diagnostics
│   └── Decision_boundaries.pdf   decision plots
└── docs/
    ├── references/            sources linked to the code and notebooks
    ├── methodology.md         method of every phase, decisions and limitations
    ├── data_dictionary.md     every column, table and figure the project makes
    └── flowcharts/            flow_project.png, the five-phase overview (copied to reports/figures/pipeline.png)
```

### `src/` (code)

| File | What it has |
|---|---|
| `__init__.py` | makes `src` a package, so I can run `python -m src.pipeline` |
| `pipeline.py` | Runs all five phases. Use `--phase` to select a phase or `--skip-bert` to omit embeddings. |
| `data_preparation.py` | **Phase 1**: load the dataset, one row per abstract, quality checks, grouped split (union-find), the three split methods. **Phase 2**: tashkeel and tatweel removal, letter normalization, stop words, ISRI stemming. **Phase 3**: the five features (F4, F26 from the text; F48 and F70 replaced by CAMeL counts in the pipeline; F92 from the NRC lexicon), TF-IDF, the term-document matrix and TF-IDF tables, the tokenizer example, the BERT embeddings (mean and [CLS]) |
| `modeling.py` | **Phase 4**: load the feature sets, my `GradientDescentLogisticRegression`, the `FeedForwardClassifier` (PyTorch), the model list and grids, training and validation, test evaluation, imbalance, optimizer, TF-IDF settings, BERT, pooling, network and ablation comparisons, the decision table, leave-one-generator-out, random vs grouped split. **Phase 5**: bootstrap intervals, McNemar test, error overlap, errors by generator, Decision Tree importance, TF-IDF SVM word occlusion |
| `compare_tags.py`, `camel_counts.py` | Run the tagger comparison and compute F48 and F70 on the corpus |
| `morphology_check.py` | Optional exploration of Arabic taggers |
| `learning_curves.py`, `plot_diagnostics.py` | Reproduce loss histories and generate the model review PDF and error charts |
| `decision_plots.py` | PCA of the five features and the decision-boundary plots of the 43 saved classifiers (`reports/Decision_boundaries.pdf`) |
| `review.py`, `verify_results.py` | Review the saved tables or check the full local run against the data |
| `visualization.py` | Main figures (Phases 1–5) and the Phase 2 EDA statistics (word length, sentence length, TTR, function words, punctuation, n-grams, word clouds) |
| `utils.py` | project root, file names of `data/processed/`, saving and loading CSV.gz, file hash |

### `notebooks/`

| Notebook | Phase |
|---|---|
| `01_phase1_data_acquisition.ipynb` | load the data, labels, the three ways to split, data quality |
| `02_phase2_arabic_preprocessing_eda.ipynb` | preprocessing steps on one text, statistics by class, word clouds and n-grams (train only) |
| `03_phase3_feature_engineering.ipynb` | the five features, TF-IDF (term-document matrix, IDF, one text step by step), the five BERT models and their tokenizers |
| `04_phase4_modeling.ipynb` | logistic regression example, every validation comparison, the decision table, test results, error analysis, extra checks |
| `05_phase5_analysis.ipynb` | all models with bootstrap intervals, one model per family, McNemar tests, errors by generator, Decision Tree and TF-IDF SVM importance |

Each notebook calls the functions in `src/` and shows the saved tables and figures. Notebook 4 runs training if `RUN = True` or its required outputs are missing. Notebook 5 uses saved models and predictions to repeat the analysis without retraining.

### `data/`

| Path | What it has | In Git |
|---|---|---|
| `raw/arabic-generated-abstracts/from_title_and_content/` | the dataset as saved by Hugging Face `datasets`: `data-00000-of-00001.arrow` (the texts), `dataset_info.json`, `state.json` | yes |
| `external/arabic_stopwords_spacy.txt` | Arabic stop-word list from spaCy | yes |
| `external/STOPWORDS_ATTRIBUTION.md` | source and MIT license of the stop-word list | yes |
| `external/NRC-VAD-Lexicon.zip`, `arabic_valence_lexicon.csv`, `valence_source_metadata.json` | NRC VAD lexicon (downloaded on the first run), its Arabic word list, and where it came from | no (license) |
| `processed/phase1_labeled_dataset.csv.gz` | Phase 1: 12,870 texts, one row per abstract, with label, generator and split | no |
| `processed/phase2_preprocessed_dataset.csv.gz` | Phase 2: the same rows with the cleaned text columns | no |
| `processed/phase3_five_features.csv.gz` | Phase 3: the five features of the 12,866 valid texts | yes |
| `processed/camel_counts.csv` | CAMeL BERT counts and examples | yes |
| `processed/phase3_progress.csv.gz`, `phase3_progress_manifest.json` | Stanza checkpoint, so Phase 3 continues if it stops | no |
| `processed/representations/tfidf_{train,validation,test}.npz`, `tfidf_vectorizer.joblib` | TF-IDF matrices (10,000 terms) and the fitted vectorizer | no |
| `processed/representations/{arabert,camelbert,arbert,arabicbert,xlmr}_{split}.npy` | 768-number BERT vector of every text (mean pooling) | no |
| `processed/representations/arabert_cls_{split}.npy` | AraBERT [CLS] vectors (for the pooling comparison) | no |
| `processed/representations/{name}_complete.json` | written when a BERT model has finished all splits | no |
| `processed/representations/row_ids_{split}.csv` | the row order shared by all representations | no |

### `models/`

43 trained models, one file each: `phase4_<feature set>_<model>.joblib` (the preprocessing and the fitted model together). Feature sets: `stylometric` (my five features), `tfidf`, the five BERTs (`arabert`, `camelbert`, `arbert`, `arabicbert`, `xlmr`) and `stylometric_<bert>` (BERT + my five features). Models: `logistic_regression__gd` (my gradient descent), `svm__rbf`, `linear_svm`, `random_forest`, `gradient_boosting`, `decision_tree`, `knn`, `naive_bayes`, `feedforward_nn`. The trained files stay local. After generating the Phase 3 representations, run `python -m src.pipeline --phase 4` to rebuild them.

### `reports/`

| Path | What it has |
|---|---|
| `tables/` | 85 CSV and JSON files covering the five phases, including the tagger comparisons. See [`docs/data_dictionary.md`](docs/data_dictionary.md) |
| `figures/` | 42 phase figures, the project overview and 43 model plots in `boundaries/`. See [`docs/data_dictionary.md`](docs/data_dictionary.md) |
| `presentations/MSIS822_FinalProject_4840148_JumanahAlrehaili.pptx` | final presentation, with speaker notes |
| `Model_review.pdf`, `Decision_boundaries.pdf` | Model diagnostics and decision plots |

### `docs/`

| Path | What it has |
|---|---|
| `methodology.md` | how each phase works, every decision and its rule, results and limitations |
| `data_dictionary.md` | the dataset fields, the columns of every processed file, and every table and figure in `reports/` |
| `flowcharts/flow_project.png` | the five-phase overview that `plot_pipeline()` copies to `reports/figures/pipeline.png` |


## Dependencies and data sources

- [Python dependencies and versions](requirements.txt) and [Conda environment](environment.yml). CAMeL Tools runs in a separate environment as described above.
- [Dataset](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts) and [method references](docs/references/README.md).
- [Arabic stop words and MIT license](data/external/STOPWORDS_ATTRIBUTION.md). The NRC VAD lexicon and its extracted scores file stay outside Git.

## Sources of the code and methods

I did not copy code from another person's GitHub repository. The one file taken from GitHub is
the Arabic stop-word list from spaCy (MIT license, see `data/external/STOPWORDS_ATTRIBUTION.md`).
For each method, the source I followed is below; the same source is written as a comment in the code.

| Where | What | Source |
|---|---|---|
| `data_preparation.py` | grouped split with union-find | Tarjan & van Leeuwen (1984); scikit-learn `GroupShuffleSplit` |
| `data_preparation.py` | Arabic normalization | Larkey, Ballesteros & Connell (2002) |
| `data_preparation.py` | ISRI stemmer | Taghva, Elkhoury & Coombs (2005), NLTK |
| `data_preparation.py` | Lemmas (F92) and baseline counts | [Stanza, Qi et al. (2020)](https://aclanthology.org/2020.acl-demos.14/) |
| `camel_counts.py` | Verb and first-person counts (F48, F70) | [CAMeL Tools, Obeid et al. (2020)](https://aclanthology.org/2020.lrec-1.868/) |
| `data_preparation.py` | valence (F92) | NRC VAD lexicon, Mohammad (2018) |
| `data_preparation.py` | TF-IDF | term-document matrix and TF-IDF: Tuwaiq Academy NLP course and Jurafsky & Martin (SLP3); scikit-learn `TfidfVectorizer`; sublinear tf: Salton & Buckley (1988) |
| `data_preparation.py` | three ways to split (random, stratified, grouped) | scikit-learn `train_test_split`, `GroupShuffleSplit` |
| `data_preparation.py`, notebooks | term-document matrix, TF-IDF tables, tokenizer table | Tuwaiq Academy NLP course; the code is my own |
| `data_preparation.py` | BERT embeddings, mean pooling | Hugging Face Transformers (Wolf et al., 2020); mean pooling as in the Sentence-Transformers model cards (Reimers & Gurevych, 2019); [CLS]: Devlin et al. (2019) |
| `modeling.py` | my gradient descent logistic regression | sigmoid and cross-entropy: Tuwaiq Academy NLP course and Jurafsky & Martin (SLP3); Böhning (1992) for the step size; Golub & Van Loan (2013) power iteration; Nesterov (1983); Beck & Teboulle (2009) |
| `modeling.py` | check of my solver | scikit-learn `LogisticRegression` (L-BFGS, Liu & Nocedal, 1989) |
| `modeling.py` | feedforward network | PyTorch documentation (Paszke et al., 2019); Adam (Kingma & Ba, 2015); dropout (Srivastava et al., 2014); early stopping (Prechelt, 1998) |
| `modeling.py` | SVM, Linear SVM, Random Forest, Gradient Boosting, KNN, Decision Tree, Naive Bayes | scikit-learn (Pedregosa et al., 2011); Cortes & Vapnik (1995); Breiman (2001); [HistGradientBoostingClassifier](https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html); Cover & Hart (1967); Breiman et al. (1984); McCallum & Nigam (1998) |
| `modeling.py` | class weights, oversampling, undersampling, SMOTE | scikit-learn `class_weight="balanced"`; Chawla et al. (2002); imbalanced-learn (Lemaître et al., 2017) |
| `modeling.py` | threshold tuning for F1 | Lipton, Elkan & Naryanaswamy (2014) |
| `modeling.py` | permutation importance | Breiman (2001); scikit-learn |
| `modeling.py` | unseen generator test | M4, Wang et al. (2024) |
| `modeling.py` | bootstrap intervals of macro F1 | Efron & Tibshirani (1993); the code is my own |
| `modeling.py` | McNemar test between two models | McNemar (1947); Dietterich (1998); SciPy `binomtest` (Virtanen et al., 2020) |
| `modeling.py` | Decision Tree importance | Gini: Breiman et al. (1984); permutation: Breiman (2001); scikit-learn |
| `modeling.py` | word removal for the TF-IDF SVM | occlusion, Zeiler & Fergus (2014); the code is my own |
| `visualization.py` | Decision Tree drawing | scikit-learn `plot_tree` |
| `visualization.py` | Arabic text in charts | python-arabic-reshaper README (MIT); python-bidi; wordcloud |

## References

Course material: Tuwaiq Academy NLP and Generative AI course (Eng. Omer Nacar).

Data and tools
- [Course project dataset](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts) (Hugging Face)
- Lhoest, Q. et al. (2021). Datasets: A Community Library for Natural Language Processing. EMNLP (demos).
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.
- Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS.
- Wolf, T. et al. (2020). Transformers: State-of-the-Art Natural Language Processing. EMNLP (demos).
- Qi, P. et al. (2020). [Stanza](https://stanfordnlp.github.io/stanza/): A Python Natural Language Processing Toolkit for Many Human Languages. ACL (demos).
- [NLTK ISRI stemmer](https://www.nltk.org/api/nltk.stem.isri.html); Taghva, K., Elkhoury, R., Coombs, J. (2005). Arabic Stemming Without a Root Dictionary. ITCC.
- Mohammad, S. M. (2018). [Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words](https://aclanthology.org/P18-1017/). ACL. ([NRC VAD lexicon](https://saifmohammad.com/WebPages/nrc-vad.html))

Arabic text processing and TF-IDF
- Larkey, L. S., Ballesteros, L., Connell, M. E. (2002). Improving Stemming for Arabic Information Retrieval: Light Stemming and Co-occurrence Analysis. SIGIR.
- Salton, G., Buckley, C. (1988). Term-weighting Approaches in Automatic Text Retrieval. Information Processing & Management 24(5).
- Tarjan, R. E., van Leeuwen, J. (1984). Worst-case Analysis of Set Union Algorithms. Journal of the ACM 31(2).

BERT models
- Jurafsky, D., Martin, J. H. (2026). [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), 3rd ed. draft (August 2026 release).
- Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). [Leakage in data mining](https://doi.org/10.1145/2382577.2382579): formulation, detection, and avoidance. ACM TKDD 6(4).
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL.
- Antoun, W., Baly, F., Hajj, H. (2020). [AraBERT](https://huggingface.co/aubmindlab/bert-base-arabertv02): Transformer-based Model for Arabic Language Understanding. OSACT4.
- Inoue, G. et al. (2021). [CAMeLBERT](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa): The Interplay of Variant, Size, and Task Type in Arabic Pre-trained Language Models. WANLP.
- Abdul-Mageed, M., Elmadany, A., Nagoudi, E. M. B. (2021). [ARBERT](https://huggingface.co/UBC-NLP/ARBERT) & MARBERT: Deep Bidirectional Transformers for Arabic. ACL-IJCNLP.
- Safaya, A., Abdullatif, M., Yuret, D. (2020). [ArabicBERT](https://huggingface.co/asafaya/bert-base-arabic): KUISAIL at SemEval-2020 Task 12: BERT-CNN for Offensive Speech Identification in Social Media. SemEval.
- Conneau, A. et al. (2020). [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base): Unsupervised Cross-lingual Representation Learning at Scale. ACL.
- Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP.

Models and training
- Böhning, D. (1992). Multinomial Logistic Regression Algorithm. Annals of the Institute of Statistical Mathematics 44.
- Golub, G. H., Van Loan, C. F. (2013). Matrix Computations (4th ed.). Johns Hopkins University Press.
- Nesterov, Y. (1983). A Method for Solving the Convex Programming Problem with Convergence Rate O(1/k²). Soviet Mathematics Doklady 27.
- Beck, A., Teboulle, M. (2009). A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems. SIAM Journal on Imaging Sciences 2(1).
- Liu, D. C., Nocedal, J. (1989). On the Limited Memory BFGS Method for Large Scale Optimization. Mathematical Programming 45.
- Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.
- Loshchilov, I., Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR.
- Srivastava, N. et al. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 15.
- Prechelt, L. (1998). Early Stopping - But When? In Neural Networks: Tricks of the Trade. Springer.
- Cortes, C., Vapnik, V. (1995). Support-Vector Networks. Machine Learning 20.
- Breiman, L. (2001). Random Forests. Machine Learning 45.
- Breiman, L., Friedman, J., Olshen, R., Stone, C. (1984). Classification and Regression Trees. Wadsworth.
- Chen, T. & Guestrin, C. (2016). [XGBoost](https://arxiv.org/abs/1603.02754). Background for the example in Task 4.2 only.
- Cover, T., Hart, P. (1967). Nearest Neighbor Pattern Classification. IEEE Transactions on Information Theory 13(1).
- McCallum, A., Nigam, K. (1998). A Comparison of Event Models for Naive Bayes Text Classification. AAAI Workshop on Learning for Text Categorization.

Class imbalance and evaluation
- Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR 16.
- Lemaître, G., Nogueira, F., Aridas, C. K. (2017). Imbalanced-learn. JMLR 18.
- Lipton, Z. C., Elkan, C., Naryanaswamy, B. (2014). Optimal Thresholding of Classifiers to Maximize F1 Measure. ECML PKDD.
- Wang, Y. et al. (2024). M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection. EACL.
- Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
- McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika 12(2).
- Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. Neural Computation 10(7).
- Virtanen, P. et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nature Methods 17.
- Zeiler, M. D., Fergus, R. (2014). Visualizing and Understanding Convolutional Networks. ECCV.

Related work (final report)
- Gehrmann, S., Strobelt, H., Rush, A. M. (2019). GLTR: Statistical Detection and Visualization of Generated Text. ACL (demos).
- Solaiman, I. et al. (2019). Release Strategies and the Social Impacts of Language Models. arXiv:1908.09203.
- Ippolito, D., Duckworth, D., Callison-Burch, C., Eck, D. (2020). Automatic Detection of Generated Text is Easiest when Humans are Fooled. ACL.
- Jawahar, G., Abdul-Mageed, M., Lakshmanan, L. V. S. (2020). Automatic Detection of Machine Generated Text: A Critical Survey. COLING.
- Mitchell, E. et al. (2023). DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature. ICML.
- Kirchenbauer, J. et al. (2023). A Watermark for Large Language Models. ICML.
- Stamatatos, E. (2009). A Survey of Modern Authorship Attribution Methods. JASIST 60(3).
- Nagoudi, E. M. B., Elmadany, A., Abdul-Mageed, M., Alhindi, T., Cavusoglu, H. (2020). Machine Generation and Detection of Arabic Manipulated and Fake News. WANLP.
- Joachims, T. (1998). Text Categorization with Support Vector Machines: Learning with Many Relevant Features. ECML.
