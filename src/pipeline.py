"""Project pipeline: runs Phases 1-5 in order.

    python -m src.pipeline              # Phases 1-5
    python -m src.pipeline --phase 4    # one phase only
    python -m src.pipeline --skip-bert  # without the BERT embeddings
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .data_preparation import (
    ASSIGNED_FEATURES, BERT_MODELS, BERT_NAMES, FEATURE_NAMES, STOPWORDS_FILE,
    attach_heldout_split, bert_is_complete, build_labeled_dataframe, quality_checks,
    ensure_valence_lexicon, extract_bert, extract_five_features,
    extract_tfidf, lexical_features, load_raw_dataset, load_stanza_pipeline,
    load_valence_lexicon, process_dataframe, schema_table, split_comparison, term_document_matrix, tfidf_calculation_tables, tfidf_matrix_example,
    bert_tokenization_example,
)
from .modeling import (
    arabert_importance, bootstrap_macro_f1, confusion_from_predictions, decision_tree_importance, error_overlap,
    error_rate_by_generator, errors_of_all, feature_family, pairwise_mcnemar, tfidf_term_occlusion,
    best_validation, bert_comparison, combined_comparison, confusion_table, decision_table,
    error_analysis, evaluate_on_test, feature_ablation, ffn_design_comparison, imbalance_comparison,
    leave_one_generator_out, load_feature_sets, model_comparison, optimizer_comparison,
    pooling_comparison, random_split_comparison, recall_by_generator, showcase_models,
    stylometric_importance, tfidf_comparison, top_tfidf_terms, train_and_tune, truncation_table,
)
from .utils import (
    PHASE1_FILE, PHASE2_FILE, PHASE3_FILE, file_hash, find_project_root,
    load_table, save_table,
)
from .visualization import (
    plot_arabert_importance, plot_decision_tree, plot_error_overlap, plot_models_with_intervals, plot_term_occlusion,
    plot_tree_importance,
    find_arabic_font, linguistic_stats, make_frequency_tables, make_ngrams,
    plot_bert_comparison, plot_class_balance, plot_confusion_matrices, plot_eda,
    plot_feature_ablation, plot_feature_importance, plot_ranked_bars, plot_generator_accuracy, plot_imbalance_comparison,
    plot_leave_one_generator_out, plot_model_comparison, plot_ngram_frequencies,
    plot_optimizer_comparison, plot_phase3_features, plot_pipeline,
    plot_roc_curves, plot_split_balance, plot_term_document_matrix, plot_top_terms, plot_wordclouds,
)

# Phase 3 checkpoint, so an interrupted run continues where it stopped.
PROGRESS_FILE = "phase3_progress.csv.gz"
PROGRESS_META = "phase3_progress_manifest.json"
FEATURE_VERSION = "F4-F26-F48-F70-F92-v3-mwt"


# ---------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------

def run_phase1(root):
    """Phase 1: load the data, one row per abstract, quality checks, split by paper."""
    root = Path(root)
    tables, figures = root / "reports/tables", root / "reports/figures"
    for folder in (root / "data/processed", tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    dataset = load_raw_dataset(root / "data/raw")
    data = attach_heldout_split(build_labeled_dataframe(dataset), seed=42)
    save_table(data, root / "data/processed" / PHASE1_FILE)

    checks, punctuation_only = quality_checks(dataset, data)
    schema_table(dataset).to_csv(tables / "phase1_schema.csv", index=False)
    checks.to_csv(tables / "phase1_data_quality_snapshot.csv", index=False)
    punctuation_only.to_csv(tables / "phase1_punctuation_only.csv", index=False)
    pd.crosstab(data["split"], data["label"]).to_csv(tables / "phase1_split_counts.csv")
    split_comparison(data).to_csv(tables / "phase1_split_comparison.csv", index=False)

    plot_pipeline(figures / "pipeline.png")
    plot_class_balance(data, figures / "phase1_class_balance.png")
    plot_split_balance(data, figures / "phase1_split_balance.png")

    print(f"Papers: {len(dataset)} | Texts: {len(data)}")
    print("Labels:", data["label"].value_counts().to_dict())
    print("Splits:", data["split"].value_counts().to_dict())
    return data


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------

def run_phase2(root: str | Path, arabic_font: str | None = None):
    """Preprocess every text, keep the original text, and save the EDA."""
    root = Path(root)
    phase1_path = root / "data/processed" / PHASE1_FILE
    if not phase1_path.exists():
        raise FileNotFoundError("Phase 1 output is missing. Run: python -m src.pipeline --phase 1")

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

    # Character and word counts after each preprocessing step.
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
    """Check the Phase 2 table and add a unique record_id per text."""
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
    """Save the Phase 3 summary tables (statistics on training data only)."""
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
    review = table[["source_row_id", "generator", "label", *numeric]].head(20)
    review.to_csv(tables / "phase3_first_20_training_features.csv", index=False)
    pd.DataFrame([
        {"feature": name, "index": number, "source": (
            "original text" if number in (4, 26) else
            "CAMeL BERT (MSA) verb" if number == 48 else
            "CAMeL BERT (MSA) first person" if number == 70 else
            "NRC VAD v1 Arabic translation"
        )} for name, number in ASSIGNED_FEATURES.items()
    ]).to_csv(tables / "phase3_feature_dictionary.csv", index=False)


def run_phase3(root: str | Path, lexicon_path: str | Path | None = None,
               batch_size: int = 100, nlp=None, resume: bool = True):
    """Extract the five features, saving a checkpoint after each batch."""
    root = Path(root).resolve()
    processed_folder = root / "data/processed"
    source = processed_folder / PHASE2_FILE
    if not source.is_file():
        raise FileNotFoundError("Run Phase 2 first: python -m src.pipeline --phase 2")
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
    # Keep Stanza for F92. The training comparison selected CAMeL BERT for F48 and F70.
    camel = pd.read_csv(processed_folder / "camel_counts.csv", keep_default_na=False)
    replace = ["f48_verb_count", "f70_first_person_count", "first_person_examples"]
    if set(camel.record_id) != set(result.record_id):
        raise ValueError("Finish python -m src.camel_counts before building the feature table.")
    result = result.drop(columns=replace).merge(camel, on="record_id", how="left", validate="one_to_one")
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
        "F48_F70": "CAMeL BERT (MSA)",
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


def run_text_representations(root: str | Path, bert: bool = True, bert_batch_size: int = 4):
    """TF-IDF (fit on train only) and the BERT embeddings (skipped if already complete)."""
    extract_tfidf(root)
    idf_examples, calculation, summary = tfidf_calculation_tables(root)
    tables = Path(root) / "reports/tables"
    tfidf_matrix_example(root).to_csv(tables / "phase3_tfidf_matrix_example.csv")
    matrix = term_document_matrix(root)
    matrix.to_csv(tables / "phase3_term_document_matrix.csv")
    plot_term_document_matrix(matrix, Path(root) / "reports/figures/phase3_term_document_matrix.png")
    idf_examples.to_csv(tables / "phase3_tfidf_idf_examples.csv", index=False)
    calculation.to_csv(tables / "phase3_tfidf_calculation_one_text.csv", index=False)
    (tables / "phase3_tfidf_calculation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not bert:
        return
    for name in BERT_MODELS:
        if bert_is_complete(root, name):
            print(f"{BERT_NAMES[name]} embeddings already complete; skipping.")
        else:
            extract_bert(root, name, batch_size=bert_batch_size)
    # Second pooling of AraBERT ([CLS] vector), only for the pooling comparison in Phase 4.
    if bert_is_complete(root, "arabert", pooling="cls"):
        print("AraBERT [CLS] embeddings already complete; skipping.")
    else:
        extract_bert(root, "arabert", batch_size=bert_batch_size, pooling="cls")
    truncation_table(root).to_csv(tables / "phase3_bert_token_lengths.csv", index=False)
    sentence, tokens = bert_tokenization_example(root)
    tokens.insert(0, "text", sentence)
    tokens.to_csv(tables / "phase3_bert_tokenization_example.csv", index=False)


# ---------------------------------------------------------------------------
# Phase 4
# ---------------------------------------------------------------------------

def save_logistic_parameters(entry, tables):
    """Keep the five-feature calculation reproducible without the model file."""
    steps = entry["preprocessor"].named_steps
    scaler = steps["standardscaler"]
    lr = entry["model"]
    pd.DataFrame({
        "feature": FEATURE_NAMES,
        "median": steps["simpleimputer"].statistics_,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "weight": lr.coef_,
        "intercept": lr.intercept_,
    }).to_csv(tables / "phase4_logistic_parameters.csv", index=False)


def run_phase4(root: str | Path, bert: bool = True):
    """Train, tune (validation) and evaluate (test) the classifiers, then analyse errors."""
    import joblib

    root = Path(root)
    tables = root / "reports/tables"
    figures = root / "reports/figures"
    models = root / "models"
    for folder in (tables, figures, models):
        folder.mkdir(parents=True, exist_ok=True)
    berts = [name for name in BERT_MODELS if bert and bert_is_complete(root, name)]
    for name in BERT_MODELS:
        if bert and name not in berts:
            print(f"{BERT_NAMES[name]} embeddings not found; Phase 4 runs without them.")

    sets, y, meta = load_feature_sets(root, berts=berts)
    fitted, validation = train_and_tune(sets, y)
    save_logistic_parameters(fitted[("stylometric", "Logistic Regression (GD)")], tables)
    validation.to_csv(tables / "phase4_validation_results.csv", index=False)
    for (feature_set, name), entry in fitted.items():
        filename = f"phase4_{feature_set}_{name}".lower()
        filename = "".join(c if c.isalnum() else "_" for c in filename).strip("_")
        joblib.dump(entry, models / f"{filename}.joblib")

    # Experiments: compare the options on validation, then choose with a fixed rule.
    imbalance = imbalance_comparison(fitted, sets, y)
    imbalance.to_csv(tables / "phase4_imbalance_comparison.csv", index=False)
    plot_imbalance_comparison(imbalance, figures / "phase4_imbalance_comparison.png")
    optimizers, histories = optimizer_comparison(fitted, sets, y)
    optimizers.to_csv(tables / "phase4_optimizer_comparison.csv", index=False)
    plot_optimizer_comparison(histories, figures / "phase4_gradient_descent_loss.png")
    by_model = model_comparison(validation)
    by_model.to_csv(tables / "phase4_model_comparison_validation.csv", index=False)
    by_bert = bert_comparison(validation, berts)
    by_bert.to_csv(tables / "phase4_bert_comparison_validation.csv")
    plot_bert_comparison(by_bert, figures / "phase4_bert_comparison.png")
    ffn = ffn_design_comparison(validation, berts)
    ffn.to_csv(tables / "phase4_network_settings_validation.csv", index=False)
    combined = combined_comparison(validation, berts)
    combined.to_csv(tables / "phase4_combined_vs_bert_validation.csv", index=False)
    tfidf = tfidf_comparison(root, y)
    tfidf.to_csv(tables / "phase4_tfidf_settings_validation.csv", index=False)
    plot_ranked_bars(tfidf, "variant", "TF-IDF settings, Logistic Regression (GD) (validation)",
                     figures / "phase4_tfidf_settings.png")
    ablation = feature_ablation(sets, y)
    ablation.to_csv(tables / "phase4_feature_ablation_validation.csv", index=False)
    plot_feature_ablation(ablation, figures / "phase4_feature_ablation.png")
    pooling = pooling_comparison(root, y) if bert else None
    if pooling is not None:
        pooling.to_csv(tables / "phase4_pooling_comparison_validation.csv", index=False)
    decisions = decision_table(imbalance, optimizers, by_model, by_bert, ffn, combined, validation,
                               tfidf=tfidf, ablation=ablation, pooling=pooling)
    decisions.to_csv(tables / "phase4_decisions.csv", index=False)
    print(decisions[["experiment", "chosen"]].to_string(index=False))

    # Test set: used once, after every choice above was made on validation.
    results, confusion, curves, predictions = evaluate_on_test(fitted, sets, y, meta)
    results.to_csv(tables / "phase4_test_results.csv", index=False)
    confusion_table(confusion).to_csv(tables / "phase4_confusion_matrices.csv", index=False)
    predictions.to_csv(tables / "phase4_test_predictions.csv", index=False)
    by_generator = recall_by_generator(predictions)
    by_generator.to_csv(tables / "phase4_accuracy_by_generator_test.csv")
    shown = showcase_models(validation)
    plot_confusion_matrices({label: confusion[label] for label in shown},
                            figures / "phase4_confusion_matrices.png")
    plot_roc_curves({label: curves[label] for label in shown}, figures / "phase4_roc_curves.png")
    plot_model_comparison(results, figures / "phase4_model_comparison.png")
    plot_generator_accuracy(by_generator.loc[shown], figures / "phase4_accuracy_by_generator.png")

    # The best model is chosen on validation, then its test errors are analysed.
    best = best_validation(validation).iloc[0]
    best_label = f"{best['model']} | {best['feature_set']}"
    errors, error_rates, profile = error_analysis(root, predictions, best_label, meta)
    errors.to_csv(tables / "phase4_best_model_errors_test.csv", index=False)
    error_rates.to_csv(tables / "phase4_best_model_error_rate_by_generator.csv")
    profile.to_csv(tables / "phase4_best_model_error_profile.csv")

    importance = stylometric_importance(fitted, sets, y)
    importance.to_csv(tables / "phase4_stylometric_feature_importance.csv", index=False)
    plot_feature_importance(importance, figures / "phase4_stylometric_feature_importance.png")
    terms = top_tfidf_terms(root, fitted)
    terms.to_csv(tables / "phase4_top_tfidf_terms.csv", index=False)
    plot_top_terms(terms, figures / "phase4_top_tfidf_terms.png")
    logo = leave_one_generator_out(fitted, sets, y, meta)
    logo.to_csv(tables / "phase4_leave_one_generator_out.csv", index=False)
    plot_leave_one_generator_out(logo, figures / "phase4_leave_one_generator_out.png")
    random_split_comparison(fitted, sets, y).to_csv(
        tables / "phase4_grouped_vs_random_split.csv", index=False)

    print(results[["feature_set", "model", "accuracy", "f1", "macro_f1", "roc_auc"]]
          .round(3).to_string(index=False))
    print("Best local model on validation:", best_label)
    print("Phase 4 completed.")
    return results



def run_phase5(root: str | Path):
    """Compare all models (5.1) and explain the best traditional models (5.2).

    Uses the saved Phase 4 models and test predictions; nothing is trained again.
    """
    root = Path(root)
    tables, figures = root / "reports/tables", root / "reports/figures"
    validation = pd.read_csv(tables / "phase4_validation_results.csv")
    predictions = pd.read_csv(tables / "phase4_test_predictions.csv")

    # 5.1 Every model on test, with a 95% bootstrap interval of macro F1.
    intervals = bootstrap_macro_f1(predictions)
    intervals.to_csv(tables / "phase5_all_models_test_intervals.csv", index=False)
    plot_models_with_intervals(intervals, figures / "phase5_all_models_test_intervals.png")

    # One model per family, chosen on validation (not on test).
    chosen = best_validation(validation)
    chosen["family"] = chosen["feature_set"].map(feature_family)
    chosen = chosen.drop_duplicates("family")[["family", "feature_set", "model", "macro_f1"]]
    chosen = chosen.rename(columns={"macro_f1": "validation_macro_f1"})
    chosen["label"] = chosen["model"] + " | " + chosen["feature_set"]
    family_table = chosen.merge(intervals, on=["model", "feature_set", "family"])
    family_table = family_table.sort_values("validation_macro_f1").reset_index(drop=True)
    family_table.to_csv(tables / "phase5_family_comparison.csv", index=False)
    print(family_table[["family", "label", "validation_macro_f1", "macro_f1", "ci_low", "ci_high",
                        "errors"]].round(3).to_string(index=False))

    # Is the next family really better? McNemar test on the same test texts.
    labels = family_table["label"].tolist()
    by_family = dict(zip(family_table["family"], family_table["label"]))
    pairs = [("TF-IDF", "5 stylometric features"), ("BERT frozen", "TF-IDF"),
             ("BERT frozen + 5 features", "BERT frozen")]
    tests = pairwise_mcnemar(predictions, [(by_family[a], by_family[b]) for a, b in pairs
                                           if a in by_family and b in by_family])
    tests.to_csv(tables / "phase5_mcnemar_tests.csv", index=False)
    print(tests.round(4).to_string(index=False))

    # Do the models fail on the same texts?
    main = [label for label in labels if not label.split(" | ")[1].startswith("stylometric+")]
    plot_confusion_matrices(confusion_from_predictions(predictions, labels),
                            figures / "phase5_confusion_matrices_families.png", columns=2)
    overlap = error_overlap(predictions, main)
    overlap.to_csv(tables / "phase5_error_overlap.csv")
    plot_error_overlap(overlap, figures / "phase5_error_overlap.png")
    strong = [label for label in main if label.split(" | ")[1] != "stylometric"]
    shared = errors_of_all(predictions, strong)
    texts = load_table(root / "data/processed" / PHASE2_FILE)
    texts["record_id"] = texts["source_row_id"].astype(str) + "::" + texts["source_column"]
    shared = shared.merge(texts[["record_id", "text"]], on="record_id", how="left")
    shared.to_csv(tables / "phase5_errors_shared_by_strong_models.csv", index=False)
    by_generator = error_rate_by_generator(predictions, main)
    by_generator.to_csv(tables / "phase5_error_rate_by_generator.csv")
    print((100 * by_generator).round(1).to_string())

    # The strongest Human term of the SVM is a standalone "و" (a space after the waw).
    # How often does it appear in each generator's training texts?
    train = texts.loc[texts["split"].eq("train") & texts["is_valid_text"]]
    waw = train["text"].fillna("").str.contains(r"(?:^|\s)و\s")
    waw = waw.groupby(train["generator"]).mean().rename("share_of_texts_with_standalone_waw")
    waw.to_csv(tables / "phase5_standalone_waw_by_generator.csv")

    # 5.2 Feature importance of the best traditional models.
    sets, y, _ = load_feature_sets(root, berts=("arabert",))
    blocks = arabert_importance(root, sets)
    blocks.to_csv(tables / "phase5_arabert_svm_blocks.csv", index=False)
    plot_arabert_importance(blocks, figures / "phase5_arabert_svm_blocks.png")
    forest, _ = decision_tree_importance(root, sets, y, "random_forest")
    forest.to_csv(tables / "phase5_random_forest_importance.csv", index=False)
    importance, tree = decision_tree_importance(root, sets, y)
    importance.to_csv(tables / "phase5_decision_tree_importance.csv", index=False)
    plot_tree_importance(importance, figures / "phase5_decision_tree_importance.png")
    plot_decision_tree(tree, figures / "phase5_decision_tree.png")
    strongest, all_terms, agreement = tfidf_term_occlusion(root, sets, y)
    strongest.to_csv(tables / "phase5_tfidf_svm_terms.csv", index=False)
    all_terms.to_csv(tables / "phase5_tfidf_svm_terms_all.csv", index=False)
    (tables / "phase5_tfidf_svm_terms_info.json").write_text(json.dumps({
        "candidates": len(all_terms), "sign_agreement_with_logistic_regression": round(agreement, 3)},
        indent=2), encoding="utf-8")
    plot_term_occlusion(strongest, figures / "phase5_tfidf_svm_terms.png")
    print(importance.round(3).to_string(index=False))
    print(f"SVM and logistic regression agree on the direction of {agreement:.0%} of the terms.")

def main():
    parser = argparse.ArgumentParser(description="MSIS822 Arabic AI-text detection pipeline")
    parser.add_argument("--phase", type=int, choices=(1, 2, 3, 4, 5), help="run one phase only")
    parser.add_argument("--skip-bert", action="store_true", help="do not use the BERT embeddings")
    args = parser.parse_args()

    root = find_project_root()
    (root / "reports/figures").mkdir(parents=True, exist_ok=True)
    plot_pipeline(root / "reports/figures/pipeline.png")
    phases = [args.phase] if args.phase else [1, 2, 3, 4, 5]
    if 1 in phases:
        print("== Phase 1: data acquisition, quality checks, grouped 70/15/15 split")
        run_phase1(root)
    if 2 in phases:
        print("== Phase 2: Arabic preprocessing and EDA")
        run_phase2(root)
    if 3 in phases:
        print("== Phase 3: assigned features F4, F26, F48, F70, F92")
        run_phase3(root)
        print("== Phase 3: TF-IDF and BERT representations")
        run_text_representations(root, bert=not args.skip_bert)
    if 4 in phases:
        print("== Phase 4: model training, tuning and evaluation")
        run_phase4(root, bert=not args.skip_bert)
    if 5 in phases:
        print("== Phase 5: comparison of all models and feature importance")
        run_phase5(root)
    print("Done.")


if __name__ == "__main__":
    main()
