"""Run the project pipeline.

    python -m src.main              # Phases 1-3
    python -m src.main --phase 3    # one phase only
    python -m src.main --skip-bert  # Phases 1-3 without AraBERT
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data_preparation import (
    SELECTED_METHOD, STOPWORDS_FILE, attach_heldout_split, build_labeled_dataframe,
    data_quality_tables, detailed_phase1_tables, load_raw_dataset, process_dataframe,
    schema_table,
)
from .feature_engineering import (
    ASSIGNED_FEATURES, FEATURE_NAMES, arabert_is_complete, ensure_valence_lexicon,
    extract_arabert, extract_five_features, extract_tfidf, lexical_features,
    load_stanza_pipeline, load_valence_lexicon,
)
from .utils import (
    PHASE1_FILE, PHASE2_FILE, PHASE3_FILE, file_hash, find_project_root,
    load_table, save_table,
)
from .visualization import (
    find_arabic_font, linguistic_stats, make_frequency_tables, make_ngrams,
    plot_class_balance, plot_eda, plot_ngram_frequencies, plot_phase1_detailed,
    plot_phase3_features, plot_split_balance, plot_wordclouds,
)

# Phase 3 checkpoint, so an interrupted run continues where it stopped.
PROGRESS_FILE = "phase3_progress.csv.gz"
PROGRESS_META = "phase3_progress_manifest.json"
FEATURE_VERSION = "F4-F26-F48-F70-F92-v3-mwt"



# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------

def run_phase1(root: str | Path):
    """Save the Phase 1 dataset, tables, and charts."""
    root = Path(root)
    dataset = load_raw_dataset(root / "data/raw")
    labeled = build_labeled_dataframe(dataset)
    column_quality, quality_summary = data_quality_tables(dataset, labeled)
    split_data = attach_heldout_split(labeled, seed=42)
    detailed = detailed_phase1_tables(dataset, labeled)

    processed = root / "data/processed"
    tables = root / "reports/tables"
    figures = root / "reports/figures"
    for folder in (processed, tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    save_table(split_data, processed / PHASE1_FILE)
    schema_table(dataset).to_csv(tables / "phase1_schema.csv", index=False)
    for name, frame in detailed.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    column_quality.to_csv(tables / "phase1_column_quality.csv", index=False)
    quality_summary.to_csv(tables / "phase1_quality_summary.csv", index=False)
    split_data["label"].value_counts().rename_axis("label").to_csv(
        tables / "phase1_class_counts.csv", header=["count"]
    )
    pd.crosstab(split_data["split"], split_data["label"]).to_csv(
        tables / "phase1_split_counts.csv"
    )
    plot_class_balance(split_data, figures / "phase1_class_balance.png")
    plot_phase1_detailed(detailed, len(dataset), figures)
    plot_split_balance(split_data, figures / "phase1_split_balance.png")

    print(f"Method: {SELECTED_METHOD}")
    print(f"Source papers: {len(dataset)} | Text records: {len(split_data)}")
    print("Labels:", split_data["label"].value_counts().to_dict())
    print("Splits:", split_data["split"].value_counts().to_dict())
    print("Phase 1 completed.")
    return split_data


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------

def run_phase2(root: str | Path, arabic_font: str | None = None):
    """Preprocess every text (original text kept unchanged) and save the EDA."""
    root = Path(root)
    phase1_path = root / "data/processed" / PHASE1_FILE
    if not phase1_path.exists():
        raise FileNotFoundError("Phase 1 output is missing. Run: python -m src.main --phase 1")

    phase1 = load_table(phase1_path)
    stopwords_file = root / STOPWORDS_FILE
    processed = process_dataframe(phase1, stopwords_file)

    # F4 and F26 are calculated from the original text.
    raw_features = pd.DataFrame(
        [lexical_features(text) for text in processed["text"]],
        index=processed.index,
    )
    processed = pd.concat([processed, raw_features], axis=1)
    if not processed["text"].equals(phase1["text"]):
        raise AssertionError("Original texts changed during preprocessing.")
    if not processed["split"].equals(phase1["split"]):
        raise AssertionError("Train/validation/test split changed.")

    output = root / "data/processed" / PHASE2_FILE
    save_table(processed, output)
    tables = root / "reports/tables"
    figures = root / "reports/figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # EDA uses valid training texts only.
    train = processed.loc[
        processed["split"].eq("train") & processed["is_valid_text"]
    ].copy()
    if train.empty or not {"Human", "AI"}.issubset(set(train["label"])):
        raise ValueError("Both Human and AI training texts are needed for EDA.")

    # A small audit makes each preprocessing step easy to check.
    audit = pd.DataFrame({
        "original_character_count": train["text"].map(lambda x: len(x) if isinstance(x, str) else 0),
        "morph_character_count": train["morph_text"].str.len(),
        "normalized_character_count": train["normalized_text"].str.len(),
        "normalized_word_count": train["normalized_text"].str.split().str.len(),
        "after_stopwords_word_count": train["stopword_removed_text"].str.split().str.len(),
        "stemmed_word_count": train["stemmed_text"].str.split().str.len(),
    })
    audit.insert(0, "label", train["label"].to_numpy())
    audit.to_csv(tables / "phase2_preprocessing_audit_train.csv", index=False)
    audit.groupby("label").mean(numeric_only=True).to_csv(
        tables / "phase2_preprocessing_summary_train.csv")
    sample_columns = ["source_row_id", "label", "text", "morph_text",
                      "normalized_text", "stopword_removed_text", "stemmed_text"]
    train[sample_columns].head(12).to_csv(
        tables / "phase2_preprocessing_examples_train.csv", index=False)

    stats = linguistic_stats(train, stopwords_file)
    stats.to_csv(tables / "phase2_training_statistics.csv", index=False)
    metrics = [
        "words", "avg_word_length", "mean_sentence_length_words",
        "type_token_ratio", "function_word_ratio", "punctuation_per_100_chars",
    ]
    stats.groupby("label")[metrics].agg(["mean", "median", "std"]).to_csv(
        tables / "phase2_linguistic_summary_train.csv"
    )
    stats.groupby("generator")[metrics].agg(["mean", "median", "std"]).to_csv(
        tables / "phase2_by_generator_train.csv"
    )
    train.groupby("label")[["f4_whitespace_ratio", "f26_comma_count"]].agg(
        ["mean", "median", "std"]
    ).to_csv(tables / "phase2_raw_features_train.csv")

    plot_eda(stats, figures, stopwords_file)
    for n in (2, 3):
        ngrams = make_ngrams(train, tables, n=n)
        plot_ngram_frequencies(ngrams, figures / f"phase2_{n}gram_frequency.png", n=n)
    make_frequency_tables(train, tables, stopwords_file)
    plot_wordclouds(train, figures, arabic_font or find_arabic_font())

    print("Saved:", output)
    print("EDA uses training texts only. Phase 2 completed.")
    return processed, stats


# ---------------------------------------------------------------------------
# Phase 3
# ---------------------------------------------------------------------------

def _keyed_data(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the five generated versions of a paper as separate records."""
    required = {"source_row_id", "source_column", "split", "label", "generator", "text", "is_valid_text"}
    if not required.issubset(data.columns):
        raise ValueError(f"Phase 2 missing fields: {sorted(required - set(data.columns))}")
    if set(data["split"]) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation, and test from Phase 1.")
    if data.groupby("source_row_id")["split"].nunique().gt(1).any():
        raise AssertionError("One source paper was split across different subsets.")
    if not data["source_row_id"].notna().all():
        raise AssertionError("Missing source_row_id")
    data = data.copy()
    data["record_id"] = data["source_row_id"].astype(str) + "::" + data["source_column"]
    if data["record_id"].duplicated().any():
        raise AssertionError("Duplicate record identifiers.")
    return data


def _summary_tables(data: pd.DataFrame, quality: pd.DataFrame, tables: Path) -> None:
    """Save training-only statistics, plus split counts without test metrics."""
    tables.mkdir(parents=True, exist_ok=True)
    table = data.loc[data["split"] == "train"].copy()
    numeric = list(FEATURE_NAMES)
    summary = table.groupby("label")[numeric].agg(["count", "mean", "median", "std"])
    summary.to_csv(tables / "phase3_feature_summary_train.csv")
    table.groupby("generator")[numeric].agg(["count", "mean", "median"]).to_csv(
        tables / "phase3_generator_summary_train.csv"
    )
    table[numeric].corr().to_csv(tables / "phase3_feature_correlation_train.csv")
    train_quality = quality.loc[quality["split"] == "train"].copy()
    train_quality.groupby("label")[["valence_matched_tokens", "arabic_word_count",
                                    "valence_coverage"]].agg(["mean", "median", "min", "max"]).to_csv(
        tables / "phase3_valence_coverage_train.csv"
    )
    table.groupby(["split", "label"]).size().to_csv(tables / "phase3_training_label_counts.csv")
    data.groupby(["split", "label"]).size().rename("count").to_csv(
        tables / "phase3_split_label_counts.csv")
    # Training sample only, never preview held-out text/labels for decisions.
    review = table[["source_row_id", "generator", "label", *numeric]].head(20)
    review.to_csv(tables / "phase3_first_20_training_features.csv", index=False)
    pd.DataFrame([
        {"feature": name, "index": number, "source": (
            "original text" if number in (4, 26) else
            "Stanza POS" if number == 48 else
            "Stanza Person=1" if number == 70 else
            "NRC VAD v1 Arabic translation"
        )} for name, number in ASSIGNED_FEATURES.items()
    ]).to_csv(tables / "phase3_feature_dictionary.csv", index=False)


def run_phase3(root: str | Path, lexicon_path: str | Path | None = None,
               batch_size: int = 100, nlp=None, resume: bool = True):
    """Calculate the five features, checkpointing progress every batch."""
    root = Path(root).resolve()
    processed_folder = root / "data/processed"
    source = processed_folder / PHASE2_FILE
    if not source.is_file():
        raise FileNotFoundError("Run Phase 2 first: python -m src.main --phase 2")
    if lexicon_path is None:
        lexicon_path = ensure_valence_lexicon(root)
    lexicon_path = Path(lexicon_path)
    if not lexicon_path.is_absolute():
        lexicon_path = root / lexicon_path
    lexicon = load_valence_lexicon(lexicon_path)
    dataset = _keyed_data(load_table(source))
    valid_mask = dataset["is_valid_text"].fillna(False).astype(bool)
    valid = dataset.loc[valid_mask].copy()
    if valid.empty:
        raise ValueError("No valid input texts.")
    manifest = {"phase2_sha256": file_hash(source), "lexicon_sha256": file_hash(lexicon_path),
                "feature_version": FEATURE_VERSION, "num_valid": len(valid)}
    progress = processed_folder / PROGRESS_FILE
    progress_meta = processed_folder / PROGRESS_META
    previous = pd.DataFrame()
    if resume and progress.is_file() and progress_meta.is_file():
        saved_manifest = json.loads(progress_meta.read_text(encoding="utf-8"))
        if saved_manifest == manifest:
            previous = load_table(progress)
            if previous["record_id"].duplicated().any():
                raise AssertionError("Duplicate entries in Phase 3 checkpoint.")
            print("Resuming Phase 3:", len(previous), "records already calculated")
        else:
            print("Input changed; previous Phase 3 checkpoint will not be reused.")
    completed = set(previous.get("record_id", pd.Series(dtype=str)).astype(str))
    remaining = valid.loc[~valid["record_id"].isin(completed)]
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not remaining.empty and nlp is None:
        nlp = load_stanza_pipeline()
    for start in range(0, len(remaining), batch_size):
        batch = remaining.iloc[start: start + batch_size].copy()
        features, coverage = extract_five_features(batch, nlp, lexicon)
        rows = pd.concat([batch[["record_id"]].reset_index(drop=True),
                          features.reset_index(drop=True), coverage.reset_index(drop=True)], axis=1)
        previous = pd.concat([previous, rows], ignore_index=True)
        save_table(previous, progress)
        progress_meta.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Phase 3 progress: {len(previous)}/{len(valid)}", flush=True)
    if not progress.is_file() and not previous.empty:
        save_table(previous, progress)
    if previous["record_id"].duplicated().any() or len(previous) != len(valid):
        raise AssertionError("Phase 3 output must have one row per valid text.")
    result = valid[["record_id", "source_row_id", "source_column", "generator", "split", "label"]].merge(
        previous, on="record_id", how="left", validate="one_to_one"
    )
    if len(result) != len(valid):
        raise AssertionError("Feature rows are missing or duplicated.")
    if not np.allclose(result["f4_whitespace_ratio"], valid["f4_whitespace_ratio"],
                       equal_nan=True, atol=1e-12, rtol=1e-12):
        raise AssertionError("F4 differs from Phase 2 original-text computation.")
    if not np.allclose(result["f26_comma_count"], valid["f26_comma_count"], equal_nan=True):
        raise AssertionError("F26 differs from Phase 2 original-text computation.")
    for col in FEATURE_NAMES:
        result[col] = pd.to_numeric(result[col], errors="raise")
    counts = result["arabic_word_count"].replace(0, np.nan)
    result["valence_coverage"] = result["valence_matched_tokens"] / counts
    result["valence_coverage"] = result["valence_coverage"].fillna(0.0)
    if result["valence_matched_tokens"].sum() == 0:
        raise ValueError("No Arabic valence words matched. Check NRC lexicon conversion.")
    if result["f92_emotional_valence"].isna().any():
        warnings.warn("Some texts have no NRC valence matches; F92 is NaN for those rows (not zero).")
    if not result["f4_whitespace_ratio"].between(0, 1).all():
        raise AssertionError("Whitespace ratio out of range.")
    if not result["f92_emotional_valence"].dropna().between(0, 1).all():
        raise AssertionError("Valence out of range.")
    if (result[["f26_comma_count", "f48_verb_count", "f70_first_person_count"]] < 0).any().any():
        raise AssertionError("Counts cannot be negative.")

    matrix = result[["source_row_id", "source_column", "generator", "split", "label", *FEATURE_NAMES]]
    output = processed_folder / PHASE3_FILE
    save_table(matrix, output)
    tables = root / "reports/tables"
    figures = root / "reports/figures"
    quality = result[["split", "label", "valence_matched_tokens", "arabic_word_count",
                      "stanza_word_count", "valence_coverage", "first_person_examples"]].copy()
    _summary_tables(result, quality, tables)
    plot_phase3_features(result.loc[result.split == "train"], figures)
    qc = {
        "total_records_phase2": len(dataset),
        "invalid_records_excluded": len(dataset) - len(result),
        "extracted_valid_texts": len(result),
        "features": ASSIGNED_FEATURES,
        "valence_missing_rows": int(result["f92_emotional_valence"].isna().sum()),
        "mean_valence_token_coverage_train": float(result.loc[result.split.eq("train"), "valence_coverage"].mean()),
        "split_counts": result["split"].value_counts().to_dict(),
        "data_hash": manifest["phase2_sha256"],
        "lexicon_hash": manifest["lexicon_sha256"],
        "test_not_used_for_feature_selection": True,
        "note": "F92 based on translated Arabic NRC lexicon; NaN when no words match",
    }
    (tables / "phase3_quality_check.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print("Saved:", output)
    print("Extracted features:", list(ASSIGNED_FEATURES.items()))
    print("Phase 3 completed.")
    return matrix, qc


def run_text_representations(root: str | Path, bert: bool = True, bert_batch_size: int = 8):
    """TF-IDF (fit on train only) and AraBERT embeddings (skipped if already complete)."""
    extract_tfidf(root)
    if not bert:
        return
    if arabert_is_complete(root):
        print("AraBERT embeddings already complete; skipping.")
    else:
        extract_arabert(root, batch_size=bert_batch_size)


def main():
    parser = argparse.ArgumentParser(description="MSIS822 Arabic AI-text detection pipeline")
    parser.add_argument("--phase", type=int, choices=(1, 2, 3), help="run one phase only")
    parser.add_argument("--skip-bert", action="store_true", help="do not compute AraBERT embeddings")
    args = parser.parse_args()

    root = find_project_root()
    phases = [args.phase] if args.phase else [1, 2, 3]
    if 1 in phases:
        print("== Phase 1: data acquisition, quality checks, grouped 70/15/15 split")
        run_phase1(root)
    if 2 in phases:
        print("== Phase 2: Arabic preprocessing and EDA")
        run_phase2(root)
    if 3 in phases:
        print("== Phase 3: assigned features F4, F26, F48, F70, F92")
        run_phase3(root)
        print("== Phase 3: TF-IDF and AraBERT representations")
        run_text_representations(root, bert=not args.skip_bert)
    print("Done.")


if __name__ == "__main__":
    main()
