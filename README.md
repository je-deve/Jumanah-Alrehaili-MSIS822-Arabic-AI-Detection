# Detection of AI-Generated Arabic Text: A Data Mining Approach

**Course:** MSIS-822 Advanced Data Analytic Techniques  
**Student:** Jumanah Alrehaili

## Project Overview

This project focuses on detecting AI-generated Arabic text using data mining and machine learning techniques. The dataset used in this project is the **KFUPM-JRCAI Arabic Generated Abstracts** dataset from Hugging Face.

The project is organized into phases covering data acquisition, preprocessing, feature engineering, modeling, evaluation, and final analysis.

## Dataset

**Source:** [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)

The dataset contains three generation methods:

| Generation Method | Source Rows |
|---|---:|
| `by_polishing` | 2,851 |
| `from_title` | 2,963 |
| `from_title_and_content` | 2,574 |
| **Total** | **8,388** |

Each source row contains five text fields:

- `original_abstract`
- `allam_generated_abstract`
- `jais_generated_abstract`
- `llama_generated_abstract`
- `openai_generated_abstract`

The dataset does not contain a separate Human/AI target column. I derived the target label from the source column:

- `original_abstract` → `Human`
- the four generated abstract columns → `AI`

I then reshaped the data so that each text becomes one record with its own label.

This produces:

- **8,388 Human records**
- **33,552 AI records**
- **41,940 labeled text records in total**

## Repository Structure

```text
.
├── data/
│   ├── raw/          # Original dataset
│   ├── processed/    # Transformed and processed datasets
│   └── external/     # External resources if needed
├── notebooks/        # Jupyter notebooks
├── src/              # Reusable Python code
├── models/           # Saved models
├── reports/
│   ├── figures/      # Generated figures
│   └── presentations/
├── docs/
├── requirements.txt
├── environment.yml
└── .gitignore
```

## Phase 1 — Project Setup and Data Acquisition

Phase 1 covers dataset loading, structure inspection, Human/AI target preparation, class distribution, and basic data-quality checks.

Main notebook:

```text
notebooks/01_phase1_data_acquisition.ipynb
```

Supporting code:

```text
src/data_preparation.py
```

### Saved Data

The original Hugging Face dataset is kept unchanged under:

```text
data/raw/arabic-generated-abstracts/
```

After reshaping the data and adding the Human/AI target label, the transformed dataset is saved under:

```text
data/processed/phase1_labeled_dataset.parquet
```

The processed file contains one text per row together with its source information and target label.

## Phase 1 Results

| Check | Result |
|---|---:|
| Source rows | 8,388 |
| Labeled text records | 41,940 |
| Human records | 8,388 |
| AI records | 33,552 |
| Null values | 0 |
| Empty strings | 0 |
| Whitespace-only strings | 0 |
| Exact duplicate source rows | 0 |
| Rows in repeated-text groups | 8,373 |
| Distinct repeated text values | 2,958 |
| Human/AI label conflicts | 16 |
| Punctuation-only records | 4 |

### Target Distribution

The labeled dataset is imbalanced:

- **Human:** 8,388 records (20%)
- **AI:** 33,552 records (80%)

This follows directly from the dataset structure because each source row contains one human abstract and four AI-generated abstracts.

### Duplicate and Repeated-Text Check

I checked duplication in two ways.

First, I checked whether the same complete source row appears more than once inside each generation method. No exact duplicate source rows were found.

Then, I checked whether the same full text appears more than once in the labeled dataset.

The repeated-text results are:

- **2,941** distinct repeated texts appear only as Human
- **1** distinct repeated text appears only as AI
- **16** distinct repeated texts appear under both Human and AI labels

The **8,373 rows in repeated-text groups** count every row containing a repeated text. The **2,958 distinct repeated text values** count each repeated text only once.

### Data Quality Notes

The dataset has no missing, empty, or whitespace-only text fields.

I also found:

- **16 exact texts** with conflicting Human/AI labels
- **4 punctuation-only records**

These records were identified and documented in Phase 1 but were not removed from the raw dataset.

## Running the Project

### 1. Create and activate the virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 2. Install the required packages

```bash
pip install -r requirements.txt
```

### 3. Open Jupyter

```bash
jupyter notebook
```

Then run:

```text
notebooks/01_phase1_data_acquisition.ipynb
```

## Current Project Status

- [x] Phase 1 — Project Setup and Data Acquisition
- [ ] Phase 2 — Arabic Text Preprocessing and Exploratory Data Analysis
- [ ] Phase 3 — Feature Engineering and Data Splitting
- [ ] Phase 4 — Model Building, Training, and Evaluation
- [ ] Phase 5 — Analysis, Interpretation, and Final Reporting

## Next Phase

Phase 2 will focus on Arabic text preprocessing and exploratory data analysis.

The raw dataset will remain unchanged. Any additional transformed or cleaned datasets will be stored under `data/processed/`.

## References

- [Hugging Face Dataset — KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)
- [Hugging Face Datasets Documentation](https://huggingface.co/docs/datasets/)
