# Detection of AI-Generated Arabic Text: A Data Mining Approach

**Course:** MSIS-822 Advanced Data Analytic Techniques  
**Student:** Jumanah Alrehaili
**Student Id:** 4840148

## Project Overview

This project focuses on detecting AI-generated Arabic text using data mining and machine learning techniques.

The project uses the **KFUPM-JRCAI Arabic Generated Abstracts** dataset from Hugging Face and follows the project phases defined for the course.

## Dataset

**Source:** [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)

The dataset contains three generation methods:

- `by_polishing`
- `from_title`
- `from_title_and_content`

Each source row contains:

- `original_abstract`
- `allam_generated_abstract`
- `jais_generated_abstract`
- `llama_generated_abstract`
- `openai_generated_abstract`

For the binary classification task, the target label is derived from the source column:

- `original_abstract` → `Human`
- generated abstract columns → `AI`

## Repository Structure

```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
├── src/
├── models/
├── reports/
│   ├── figures/
│   └── presentations/
├── docs/
├── requirements.txt
├── environment.yml
└── .gitignore
```


## Running the Project

Create and activate the virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Open Jupyter:

```bash
jupyter notebook
```

Then run:

```text
notebooks/01_phase1_data_acquisition.ipynb
```

## Project Status

- [x] Phase 1 — Project Setup and Data Acquisition
- [ ] Phase 2 — Arabic Text Preprocessing and Exploratory Data Analysis
- [ ] Phase 3 — Feature Engineering and Data Splitting
- [ ] Phase 4 — Model Building, Training, and Evaluation
- [ ] Phase 5 — Analysis, Interpretation, and Final Reporting

## Reference

- [Hugging Face Dataset — KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts)
