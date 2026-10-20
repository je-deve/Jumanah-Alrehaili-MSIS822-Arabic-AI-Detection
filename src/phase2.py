"""Phase 2: Arabic preprocessing and exploratory data analysis."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from .arabic_preprocessing import process_dataframe
from .feature_engineering import lexical_features
from .storage import load_table, save_table, PHASE1_FILE, PHASE2_FILE
from .utils import find_project_root
from .visualization import (
    linguistic_stats,
    make_frequency_tables,
    make_ngrams,
    optional_wordcloud,
    plot_eda,
    plot_ngram_frequencies,
)


def run_phase2(root: str | Path, arabic_font: str | None = None):
    """Process each text while keeping the original text unchanged."""
    root = Path(root)
    phase1_path = root / "data/processed" / PHASE1_FILE
    if not phase1_path.exists():
        raise FileNotFoundError("Phase 1 output is missing. Run: python -m src.phase1")

    phase1 = load_table(phase1_path)
    stopwords_file = root / "data/external/arabic_stopwords_spacy.txt"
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
    optional_wordcloud(train, figures, arabic_font)

    print("Saved:", output)
    print("EDA uses training texts only. Phase 2 completed.")
    return processed, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 2")
    parser.add_argument("--arabic-font", default=None)
    args = parser.parse_args()
    run_phase2(find_project_root(), arabic_font=args.arabic_font)
