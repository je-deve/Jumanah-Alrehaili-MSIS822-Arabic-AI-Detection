# Detection of AI-Generated Arabic Text — MSIS822

Student: Jumanah Alrehaili

## Project scope

The dataset is [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts). I use only the `from_title_and_content` subset. It has 2,574 source papers, each with one human abstract and four AI abstracts (ALLaM, Jais, Llama, OpenAI), for 12,870 labeled texts: 2,574 Human and 10,296 AI.

## Phases

- **Phase 1 — Data acquisition**:
  - column and dtype checks, Human/AI labels
  - missing and duplicate checks, repeated texts, label conflicts, punctuation-only records
  - a 70/15/15 split grouped by source paper: train 8,995 / validation 1,945 / test 1,930 texts
- **Phase 2 — Preprocessing and EDA**:
  - Arabic normalization, diacritics removal, stop-word removal, ISRI stemming
  - word and sentence length, TTR, function words, punctuation, top words, n-grams and word clouds, on the training set only
- **Phase 3 — Feature engineering**:
  - my five assigned stylometric features
  - TF-IDF and AraBERT text representations
  - the Phase 1 split is reused unchanged, and every statistic, chart and fitted vectorizer uses training data only

## My assigned features

I am number 4 on the female roster, which has 22 students. The formula is `f(k) = 22k + 4`, for `k = 0..4`.

| No. | Feature | Calculation |
|---|---|---|
| **F4** | Whitespace ratio | whitespace characters / all characters of the original text |
| **F26** | Number of commas | Arabic `،` and English `,` commas in the original text |
| **F48** | Number of verbs | Stanza Arabic words tagged `VERB` |
| **F70** | First-person grammatical features | Stanza words with `Person=1` (attached pronouns such as ـنا included) |
| **F92** | Emotional valence score | mean NRC VAD (v1, Arabic) valence of matched words, 0–1; `NaN` if no word matches |

Training-set means (Human vs AI):

| Feature | Human | AI |
|---|---|---|
| F4 | 0.160 | 0.155 |
| F26 | 6.89 | 4.91 |
| F48 | 10.06 | 9.24 |
| F70 | 0.58 | 0.06 |
| F92 | 0.589 | 0.598 |

The two text representations are:

- **TF-IDF**: unigrams and bigrams on ISRI stems, 10,000 terms, fit on the training set only.
- **AraBERT**: 768-dimensional mean-pooled [AraBERT v0.2](https://huggingface.co/aubmindlab/bert-base-arabertv02) embeddings.

Method, definitions and limitations: [docs/methodology.md](docs/methodology.md). Column descriptions: [docs/data_dictionary.md](docs/data_dictionary.md).

## Running the project (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.main
```

With Conda instead: `conda env create -f environment.yml`, then `conda activate msis822-arabic-ai`.

`python -m src.main` runs Phases 1–3 and saves the processed data in `data/processed/`, and the tables and figures in `reports/`. The raw dataset is stored in `data/raw/`. The Stanza Arabic models, the NRC lexicon and the AraBERT weights are downloaded automatically on the first run.

On a CPU-only Mac the first run takes about 1–2 hours, mostly Stanza and AraBERT. After that, Phase 3 continues from its checkpoint and AraBERT is skipped once its embeddings exist.

Options:

- `python -m src.main --phase 2` runs a single phase.
- `python -m src.main --skip-bert` skips AraBERT.

The notebooks in `notebooks/` show each phase step by step. They use the `.venv` kernel.

## Folder structure

```text
data/
  raw/                     original dataset (Arrow, from Hugging Face)
  processed/               generated datasets (only the Phase 3 feature table is in Git)
  external/                Arabic stop-word list (+ NRC lexicon, downloaded, not in Git)
notebooks/
  01_phase1_data_acquisition.ipynb
  02_phase2_arabic_preprocessing_eda.ipynb
  03_phase3_feature_engineering.ipynb
src/
  data_preparation.py      Phase 1 loading, labeling, quality checks, split; Phase 2 preprocessing
  feature_engineering.py   Phase 3 features F4–F92, NRC lexicon, TF-IDF, AraBERT
  visualization.py         EDA statistics, tables and figures
  modeling.py              Phase 4 models
  utils.py                 paths, file names, CSV.gz save/load
  main.py                  runs the pipeline
models/                    trained models (Phase 4)
reports/
  figures/                 plots
  tables/                  result tables
  presentations/           slides (Phase 5)
docs/                      methodology and data dictionary
requirements.txt
environment.yml
```

## References

- [Course project dataset](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)
- [NLTK ISRI stemmer](https://www.nltk.org/api/nltk.stem.isri.html)
- [Stanza](https://stanfordnlp.github.io/stanza/)
- Mohammad, S. M. (2018). [Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words](https://aclanthology.org/P18-1017/). ACL. ([NRC VAD lexicon](https://saifmohammad.com/WebPages/nrc-vad.html))
- [AraBERT](https://huggingface.co/aubmindlab/bert-base-arabertv02)
