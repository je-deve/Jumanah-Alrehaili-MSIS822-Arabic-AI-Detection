"""Tables and figures for Phase 1 and Phase 2."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .arabic_preprocessing import (
    SENTENCE_BREAK_RE,
    arabic_tokens,
    load_stopwords,
    normalize_arabic,
)

PUNCTUATION_CHARS = "،,؛;:.!?؟"


def linguistic_stats(data: pd.DataFrame, stopwords_file):
    """Calculate word length, sentence length, TTR, and lexical statistics."""
    stopwords = load_stopwords(str(stopwords_file))
    rows = []
    for row in data.itertuples(index=False):
        original = row.text if isinstance(row.text, str) else ""
        tokens = arabic_tokens(row.normalized_text)
        sentence_parts = [
            sentence.strip() for sentence in SENTENCE_BREAK_RE.split(original)
            if sentence.strip()
        ]
        sentence_lengths = [
            len(arabic_tokens(normalize_arabic(sentence))) for sentence in sentence_parts
        ]
        count = len(tokens)
        rows.append({
            "label": row.label,
            "generator": row.generator,
            "words": count,
            "avg_word_length": float(np.mean([len(token) for token in tokens])) if count else np.nan,
            "mean_sentence_length_words": float(np.mean(sentence_lengths)) if sentence_lengths else np.nan,
            "type_token_ratio": len(set(tokens)) / count if count else np.nan,
            "function_word_ratio": sum(token in stopwords for token in tokens) / count if count else np.nan,
            "punctuation_per_100_chars": (
                100 * sum(char in PUNCTUATION_CHARS for char in original) / len(original)
                if original else np.nan
            ),
        })
    return pd.DataFrame(rows)


def plot_class_balance(data, destination):
    """Compare Human and AI text counts."""
    counts = data["label"].value_counts()
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(counts.index, counts.values)
    axis.set_title("Human and AI texts")
    axis.set_ylabel("Text count")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_split_balance(data, destination):
    """Show Human and AI samples in train, validation, and test."""
    counts = pd.crosstab(data["split"], data["label"])
    fig, axis = plt.subplots(figsize=(8, 5))
    counts.plot.bar(ax=axis)
    axis.set_title("Label counts by split")
    axis.set_ylabel("Text count")
    axis.set_xlabel("Split")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_eda(stats, figures_dir, stopword_file=None):
    """Compare Human and AI linguistic statistics on training data."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics = (
        "avg_word_length", "mean_sentence_length_words", "type_token_ratio",
        "function_word_ratio", "punctuation_per_100_chars",
    )
    for metric in metrics:
        human = stats.loc[stats["label"].eq("Human"), metric].dropna()
        ai = stats.loc[stats["label"].eq("AI"), metric].dropna()
        if human.empty or ai.empty:
            continue
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.boxplot([human, ai], tick_labels=["Human", "AI"], showfliers=False)
        axis.set_title(f"{metric} (training set)")
        axis.set_ylabel(metric.replace("_", " "))
        fig.tight_layout()
        fig.savefig(figures_dir / f"phase2_{metric}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def make_ngrams(data, tables_dir, n=2, top=15):
    """Count frequent bigrams or trigrams after stopword removal."""
    rows = []
    for label in ("Human", "AI"):
        counts = Counter()
        selected = data.loc[data["label"].eq(label), "stopword_removed_text"]
        for text in selected:
            words = arabic_tokens(text)
            counts.update(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
        rows.extend({
            "label": label, "ngram": " ".join(gram), "count": count, "n": n,
        } for gram, count in counts.most_common(top))

    result = pd.DataFrame(rows, columns=["label", "ngram", "count", "n"])
    result.to_csv(Path(tables_dir) / f"phase2_{n}gram_top.csv", index=False)
    return result


def make_frequency_tables(data, tables_dir, stopwords_file):
    """Compare common words, function words, and punctuation by class."""
    tables_dir = Path(tables_dir)
    stopwords = load_stopwords(str(stopwords_file))
    word_rows, function_rows, punctuation_rows = [], [], []

    for label in ("Human", "AI"):
        selected = data.loc[data["label"].eq(label)]
        words = Counter()
        functions = Counter()
        punctuation = Counter()
        for original, normalized in zip(selected["text"], selected["normalized_text"]):
            tokens = arabic_tokens(normalized)
            words.update(tokens)
            functions.update(token for token in tokens if token in stopwords)
            if isinstance(original, str):
                punctuation.update(char for char in original if char in PUNCTUATION_CHARS)

        word_rows.extend({"label": label, "word": word, "count": count}
                         for word, count in words.most_common(30))
        function_rows.extend({"label": label, "function_word": word, "count": count}
                             for word, count in functions.most_common(30))
        punctuation_rows.extend({"label": label, "punctuation": char, "count": count}
                                for char, count in punctuation.most_common())

    for filename, values, columns in (
        ("phase2_top_words.csv", word_rows, ["label", "word", "count"]),
        ("phase2_function_words.csv", function_rows, ["label", "function_word", "count"]),
        ("phase2_punctuation.csv", punctuation_rows, ["label", "punctuation", "count"]),
    ):
        pd.DataFrame(values, columns=columns).to_csv(tables_dir / filename, index=False)


def _arabic_label(value):
    """Display Arabic text in charts when reshaping is available."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(value))
    except ImportError:
        return value


def plot_ngram_frequencies(ngrams, destination, n=2):
    """Plot the most frequent Human and AI n-grams."""
    if ngrams.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for axis, label in zip(axes, ("Human", "AI")):
        selected = ngrams.loc[ngrams["label"].eq(label)].head(10)
        axis.barh(range(len(selected)), selected["count"].to_numpy())
        axis.set_yticks(range(len(selected)), [_arabic_label(w) for w in selected["ngram"]])
        axis.invert_yaxis()
        axis.set_title(f"{label}: top {n}-grams")
        axis.set_xlabel("Frequency")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def optional_wordcloud(data, figures_dir, font_path=None):
    """Save Arabic word clouds when an Arabic font path is provided."""
    if not font_path or not Path(font_path).is_file():
        print("Word clouds skipped. Optional: --arabic-font /path/to/font.ttf")
        return
    from wordcloud import WordCloud

    for label in ("Human", "AI"):
        counter = Counter()
        texts = data.loc[data["label"].eq(label), "stopword_removed_text"]
        for text in texts:
            counter.update(arabic_tokens(text))
        if not counter:
            continue
        cloud = WordCloud(
            font_path=font_path, width=1000, height=600,
            background_color="white", collocations=False,
        )
        shaped_words = {_arabic_label(word): count for word, count in counter.items()}
        cloud.generate_from_frequencies(shaped_words)
        cloud.to_file(str(Path(figures_dir) / f"phase2_wordcloud_{label.lower()}.png"))


def plot_phase1_detailed(tables, source_count, figures_dir):
    """Save the detailed charts from the original Phase 1 analysis."""
    figures_dir = Path(figures_dir)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(["from_title_and_content"], [source_count])
    ax.set_xlim(0, source_count * 1.2)
    ax.set_title("Source Rows by Generation Method")
    ax.set_xlabel("Source rows")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase1_source_rows_by_generation_method.png", dpi=150)
    plt.close(fig)

    distribution = tables["phase1_class_distribution"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.pie(distribution["count"], labels=distribution["label"],
           autopct="%1.1f%%", startangle=90)
    ax.set_title("Human vs AI Class Distribution")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase1_human_ai_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(distribution["label"], distribution["count"])
    ax.set_title("Target Distribution: from_title_and_content")
    ax.set_ylabel("Text count")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase1_target_distribution_by_method.png", dpi=150)
    plt.close(fig)

    repeat = tables["phase1_repeated_text_types"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(repeat["repeat_type"], repeat["distinct_texts"])
    ax.set_title("Distinct Repeated Texts by Type")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase1_distinct_repeated_texts_by_type.png", dpi=150)
    plt.close(fig)

    quality = tables["phase1_data_quality_snapshot"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(quality["check"], quality["count"])
    ax.set_title("Phase 1 Data Quality Snapshot")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase1_data_quality_snapshot.png", dpi=150)
    plt.close(fig)
