# Detection of AI-Generated Arabic Text — MSIS822

Student: Jumanah Alrehaili

## Project scope

The dataset is [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts). I use only the `from_title_and_content` subset. It includes 2,574 source papers, with one human abstract and four AI abstracts per paper.

## Completed phases

- **Phase 1**: data acquisition, column/dtype checks, binary labels, missing/duplicate checks, repeated text patterns, conflicting labels, punctuation-only anomalies, full figures and group-aware 70/15/15 splitting.
- **Phase 2**: Arabic text normalization, diacritics removal, stopword removal, ISRI stemming, linguistic EDA, n-gram counts, function words, punctuation, before/after examples, training statistics and charts.

All processing functions are in `src/`. The notebooks keep the full step-by-step tables, checks, examples and charts.

## My assigned features

I am number 4 on the female roster, which has 22 students. The formula is `f(k) = 22*k + 4`, for `k=0,1,2,3,4`.

| No. | Feature | Calculation |
|---|---|---|
| **F4** | Whitespace ratio | Whitespace characters / all characters in the original text |
| **F26** | Number of commas | Arabic (،) and English (,) commas in the original text |
| **F48** | Number of verbs | Arabic Stanza words tagged VERB |
| **F70** | First-person grammatical features | Stanza words with `Person=1` |
| **F92** | Emotional valence score | Mean of matched Arabic lexicon valence scores |

F4 and F26 are already used as Phase 2 checks. F48 and F70 require Stanza Arabic model files. F92 requires a sourced Arabic valence lexicon; these three features are implemented in code but not claimed as extracted on the entire dataset.

I retain `text` (original), `morph_text` (for linguistic analysis), `normalized_text`, `stopword_removed_text`, and `stemmed_text` separately.

## Folder structure

```text
src/
  data_preparation.py       dataset loading, labeling, and quality checks
  phase1.py                 Phase 1 runner
  arabic_preprocessing.py   Arabic text preprocessing
  phase2.py                 Phase 2 runner
  visualization.py          EDA and plots
  feature_engineering.py    my five assigned features
  storage.py                CSV.gz save/load
  utils.py                  project paths
  verify.py                 environment and dataset checks
  modeling.py               reserved for Phase 4
notebooks/                  Phase 1 (51 cells) and detailed Phase 2 (50 cells)
data/raw/                   original selected split
data/processed/             generated datasets
reports/tables/            generated EDA and quality tables
reports/figures/           generated plots
models/                    later phase
requirements.txt
environment.yml
setup_mac.sh
run_phases.sh
```

## Run on Mac (Python 3.11)

1. Open Terminal in the extracted project folder.
2. `bash setup_mac.sh --reset` (one-time installation).
3. `bash run_phases.sh` (executes both phases and tests).
4. Open notebooks if needed and choose `MSIS822 SRC (.venv)` as the kernel.

Or run directly:

```bash
source .venv/bin/activate
python -m src.verify
python -m src.phase1
python -m src.phase2
python -m pytest -q
```

Detailed macOS instructions: [docs/START_HERE_MAC.md](docs/START_HERE_MAC.md). GitHub update: [docs/github_upload.md](docs/github_upload.md).

## References

- [Course project dataset](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)
- [NLTK ISRI stemmer](https://www.nltk.org/api/nltk.stem.isri.html)
- [Stanza](https://stanfordnlp.github.io/stanza/)
- [GitHub repository](https://github.com/je-deve/Jumanah-Alrehaili-MSIS822-Arabic-AI-Detection)
