# Detection of AI-Generated Arabic Text

MSIS-822 Advanced Data Analytic Techniques · Final Project · Jumanah Alrehaili

Classifying Arabic research abstracts as human-written or AI-generated (ALLaM, Jais, Llama, OpenAI), using five stylometric features, TF-IDF and BERT embeddings.

![Pipeline](reports/figures/pipeline.png)

## Dataset

[KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts), subset `from_title_and_content`: 2,574 papers, each with one human abstract and four AI abstracts (12,870 texts). Split 70/15/15 by paper, so all versions of a paper stay in the same split.

## Results (test set, 1,930 texts)

| Features | Selected model | Macro F1 | Errors |
|---|---|---:|---:|
| 5 stylometric features | Random Forest | 0.722 | 353 |
| TF-IDF | SVM (RBF) | 0.963 | 46 |
| AraBERT embeddings | Feedforward NN | **0.981** | **24** |
| AraBERT + 5 features | Feedforward NN | 0.979 | 26 |

![Model comparison](reports/figures/phase4_model_comparison.png)

## My five features

| No. | Feature |
|---|---|
| F4 | Whitespace ratio |
| F26 | Number of commas |
| F48 | Number of verbs (CAMeL Tools) |
| F70 | First-person words (CAMeL Tools) |
| F92 | Emotional valence (NRC VAD) |

## Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline          # all five phases
python -m src.verify_results    # check the saved results
```

Or with Conda: `conda env create -f environment.yml`.

## Structure

```text
├── data/
│   ├── raw/              original dataset
│   ├── external/         Arabic stop words
│   └── processed/        labeled data, preprocessed text, five features, TF-IDF
├── notebooks/            01–05, one per phase
├── src/                  project code
├── models/               trained models (created locally)
├── reports/
│   ├── figures/          plots
│   ├── tables/           result tables
│   └── presentations/    final presentation (PDF)
├── docs/                 methodology and data dictionary
├── requirements.txt
└── environment.yml
```

BERT embeddings, trained models and the NRC lexicon (license) are not in the repository; `python -m src.pipeline` recreates them.

## Documentation

- [Methodology](docs/methodology.md)
- [Data dictionary](docs/data_dictionary.md)
- [Presentation](reports/presentations/MSIS822_FinalProject_4840148_JumanahAlrehaili.pdf)

**AI assistance.** I used Claude and ChatGPT (Codex) for coding, debugging, notebook edits and checks against the saved data and predictions.
