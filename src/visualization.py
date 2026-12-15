"""Figures of the project (pipeline, Phases 1-5) and the EDA statistics behind them."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_preparation import (
    FEATURE_NAMES, SENTENCE_BREAK_RE, arabic_tokens, load_stopwords, normalize_arabic,
)

PUNCTUATION_CHARS = "،,؛;:.!?؟"


# ---------------------------------------------------------------------------
# Project pipeline
# ---------------------------------------------------------------------------

def plot_pipeline(destination):
    """Use the five-phase overview shared by the notebooks and the README."""
    from shutil import copyfile

    overview = Path(__file__).resolve().parents[1] / "docs/flowcharts/flow_project.png"
    copyfile(overview, destination)


# ---------------------------------------------------------------------------
# Phase 1: class balance, split balance, data quality
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Phase 2: linguistic statistics, n-grams, word clouds
# ---------------------------------------------------------------------------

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
    """Display Arabic text in charts when reshaping is available.

    Usage from the python-arabic-reshaper README (github.com/mpcabd/python-arabic-reshaper, MIT).
    """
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


ARABIC_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def find_arabic_font():
    """Return the first installed font that can draw Arabic letters, or None."""
    return next((path for path in ARABIC_FONT_CANDIDATES if Path(path).is_file()), None)


def plot_wordclouds(data, figures_dir, font_path=None):
    """Save one Arabic word cloud per class (needs an Arabic font)."""
    if not font_path or not Path(font_path).is_file():
        print("Word clouds skipped: no Arabic font found.")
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
            background_color="white", collocations=False, random_state=42,
        )
        # Pillow with raqm already shapes Arabic; reshape manually only without it.
        from PIL import features
        if features.check("raqm"):
            shaped_words = dict(counter)
        else:
            shaped_words = {_arabic_label(word): count for word, count in counter.items()}
        cloud.generate_from_frequencies(shaped_words)
        cloud.to_file(str(Path(figures_dir) / f"phase2_wordcloud_{label.lower()}.png"))


# ---------------------------------------------------------------------------
# Phase 3: assigned feature distributions (training set)
# ---------------------------------------------------------------------------

def plot_phase3_features(train, figure_dir):
    """Box plots of the five features and the F92 coverage chart (training set)."""
    folder = Path(figure_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for feature in FEATURE_NAMES:
        groups = [train.loc[train.label.eq(label), feature].dropna().to_numpy(dtype=float)
                  for label in ("Human", "AI")]
        fig, ax = plt.subplots(figsize=(7, 4.2))
        nonempty = [(label, values) for label, values in zip(("Human", "AI"), groups) if len(values)]
        if nonempty:
            ax.boxplot([values for _, values in nonempty], tick_labels=[label for label, _ in nonempty],
                       showfliers=False)
        ax.set_title(feature)
        ax.set_ylabel("Feature value")
        fig.tight_layout()
        fig.savefig(folder / f"phase3_{feature}_boxplot_train.png", dpi=155)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    coverage = train.assign(coverage=train.valence_coverage).groupby("label")["coverage"].mean()
    coverage.reindex(["Human", "AI"], fill_value=0).plot.bar(ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Matched Arabic words / analyzed Arabic words")
    ax.set_title("NRC valence word coverage (training only)")
    ax.tick_params(axis="x", labelrotation=0)
    fig.tight_layout()
    fig.savefig(folder / "phase3_valence_coverage_train.png", dpi=155)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 4: model evaluation
# ---------------------------------------------------------------------------

def plot_confusion_matrices(confusion, destination, columns=4):
    """One confusion matrix per model (test set)."""
    count = len(confusion)
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, (label, matrix) in zip(axes, confusion.items()):
        axis.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, f"{value:,}", ha="center", va="center",
                      color="white" if value > matrix.max() / 2 else "black")
        axis.set_xticks([0, 1], ["Human", "AI"])
        axis.set_yticks([0, 1], ["Human", "AI"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        axis.set_title(label.replace(" | ", "\n"), fontsize=9)
    for axis in axes[count:]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(curves, destination):
    """ROC curves of all models on the test set."""
    fig, axis = plt.subplots(figsize=(8, 7))
    for label, (fpr, tpr, auc) in curves.items():
        axis.plot(fpr, tpr, label=f"{label} (AUC {auc:.3f})", linewidth=1.2)
    axis.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
    axis.set_xlabel("False positive rate (Human predicted as AI)")
    axis.set_ylabel("True positive rate (AI detected)")
    axis.set_title("ROC curves (test set)")
    axis.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results, destination, metric="macro_f1"):
    """Heatmap of the test macro F1: feature sets (rows) x models (columns)."""
    table = results.pivot(index="feature_set", columns="model", values=metric)
    sets = list(dict.fromkeys(results["feature_set"]))
    sets = [n for n in sets if "+" not in n] + [n for n in sets if "+" in n]
    table = table.loc[sets, list(dict.fromkeys(results["model"]))]
    fig, axis = plt.subplots(figsize=(1.35 * table.shape[1] + 3, 0.5 * table.shape[0] + 1.8))
    image = axis.imshow(table.to_numpy(dtype=float), cmap="viridis", vmin=0.6, vmax=1.0, aspect="auto")
    for (i, j), value in np.ndenumerate(table.to_numpy(dtype=float)):
        if not np.isnan(value):
            axis.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                      color="black" if value > 0.85 else "white")
    axis.set_xticks(range(table.shape[1]), table.columns, rotation=25, ha="right", fontsize=9)
    axis.set_yticks(range(table.shape[0]), table.index, fontsize=9)
    fig.colorbar(image, ax=axis, label="Macro F1")
    axis.set_title("Model comparison, macro F1 on the test set (blank = not run)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_optimizer_comparison(histories, destination):
    """Training loss of my gradient descent: plain vs Nesterov momentum, per feature set."""
    feature_sets = list(dict.fromkeys(key[0] for key in histories))
    fig, axes = plt.subplots(1, len(feature_sets), figsize=(5 * len(feature_sets), 4))
    for axis, feature_set in zip(np.atleast_1d(axes), feature_sets):
        for (name, optimizer), losses in histories.items():
            if name == feature_set:
                axis.plot(np.arange(1, len(losses) + 1), losses, label=optimizer)
        axis.set_xscale("log")
        axis.set_title(f"Logistic Regression (GD) | {feature_set}", fontsize=10)
        axis.set_xlabel("Iteration")
        axis.legend(fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("Weighted cross-entropy + L2")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bert_comparison(table, destination):
    """Validation macro F1 of every BERT model with every classifier."""
    models = [c for c in table.columns if c != "mean"]
    positions = np.arange(len(table))
    width = 0.8 / len(models)
    fig, axis = plt.subplots(figsize=(11, 4.5))
    for index, model in enumerate(models):
        axis.bar(positions + (index - (len(models) - 1) / 2) * width, table[model], width, label=model)
    axis.plot(positions, table["mean"], "k_", markersize=40, markeredgewidth=2, label="mean")
    axis.set_xticks(positions, table.index)
    lowest = float(np.nanmin(table[models].to_numpy()))
    axis.set_ylim(max(0.5, lowest - 0.05), 1.0)
    axis.set_ylabel("Macro F1 (validation)")
    axis.set_title(f"{len(table)} BERT models, same classifiers (validation)", pad=28)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(importance, destination):
    """Importance of the five assigned features, one panel per method."""
    methods = importance["method"].unique()
    fig, axes = plt.subplots(1, len(methods), figsize=(6.5 * len(methods), 3.8))
    for axis, method in zip(np.atleast_1d(axes), methods):
        part = importance.loc[importance["method"].eq(method)]
        axis.barh(part["feature"], part["value"])
        axis.axvline(0, color="grey", linewidth=0.8)
        axis.invert_yaxis()
        axis.set_title(method, fontsize=9)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_terms(terms, destination):
    """TF-IDF terms with the largest logistic regression weights per class."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for axis, label in zip(axes, ("Human", "AI")):
        part = terms.loc[terms["class"].eq(label)]
        axis.barh(range(len(part)), part["weight"].abs())
        axis.set_yticks(range(len(part)), [_arabic_label(t) for t in part["term"]])
        axis.invert_yaxis()
        axis.set_title(f"Strongest {label} terms (TF-IDF)")
        axis.set_xlabel("|weight|")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_generator_accuracy(by_generator, destination):
    """Share of correctly classified test texts per generator and model."""
    fig, axis = plt.subplots(figsize=(8, 0.45 * len(by_generator) + 1.5))
    image = axis.imshow(by_generator.to_numpy(), cmap="RdYlGn", vmin=0.5, vmax=1)
    axis.set_xticks(range(by_generator.shape[1]), by_generator.columns)
    axis.set_yticks(range(len(by_generator)), by_generator.index, fontsize=8)
    for (i, j), value in np.ndenumerate(by_generator.to_numpy()):
        axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("Correctly classified test texts by generator")
    fig.colorbar(image, ax=axis, fraction=0.03)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_leave_one_generator_out(results, destination):
    """AI detection rate when the generator was seen or unseen during training."""
    models = results["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True)
    for axis, model in zip(np.atleast_1d(axes), models):
        table = results.loc[results["model"].eq(model)].pivot(
            index="held_out_generator", columns="setting", values="ai_detection_rate")
        table[["seen", "unseen"]].plot.bar(ax=axis)
        axis.legend(title="generator in training", loc="lower left", fontsize=8)
        axis.set_title(model, fontsize=9)
        axis.set_xlabel("Generator")
        axis.set_ylim(0, 1.05)
        axis.tick_params(axis="x", labelrotation=0)
    np.atleast_1d(axes)[0].set_ylabel("AI detection rate (recall)")
    fig.suptitle("Detecting a generator that was not in the training data (test set)")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_imbalance_comparison(results, destination):
    """Validation macro F1 and Human recall of each imbalance method."""
    data = results.loc[results["split"].eq("validation")]
    methods = list(dict.fromkeys(data["method"]))
    models = list(dict.fromkeys(data["model"]))
    positions = np.arange(len(methods))
    width = 0.8 / len(models)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for axis, metric, title in ((axes[0], "macro_f1", "Macro F1 (validation)"),
                                (axes[1], "human_recall", "Human recall (validation)")):
        for index, model in enumerate(models):
            values = data.loc[data["model"].eq(model)].set_index("method").loc[methods, metric]
            axis.bar(positions + (index - (len(models) - 1) / 2) * width, values, width,
                     label=model.split(" | ")[1])
        axis.set_xticks(positions, methods, rotation=20, ha="right", fontsize=9)
        axis.set_ylim(0.2 if metric == "human_recall" else 0.6, 1.0)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Logistic Regression (GD) on", loc="upper center",
               ncol=len(models), bbox_to_anchor=(0.5, 1.1), fontsize=9)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ranked_bars(table, label, title, destination, metric="macro_f1"):
    """Horizontal bars of one validation score, best on top; the setting in use is darker."""
    table = table.sort_values(metric)
    colors = ["tab:blue" if used else "lightsteelblue"
              for used in table.get("used_in_project", pd.Series(True, index=table.index))]
    fig, axis = plt.subplots(figsize=(9, 0.42 * len(table) + 1.3))
    axis.barh(table[label], table[metric], color=colors)
    for position, value in enumerate(table[metric]):
        axis.text(value + 0.002, position, f"{value:.3f}", va="center", fontsize=8)
    axis.set_xlim(max(0.0, table[metric].min() - 0.05), 1.0)
    axis.set_xlabel("Macro F1 (validation)")
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_ablation(ablation, destination):
    """My five features: all, each alone, all but one (validation macro F1)."""
    table = ablation.pivot(index="features", columns="model", values="macro_f1")
    order = list(dict.fromkeys(ablation["features"]))
    table = table.loc[order[::-1]]
    fig, axis = plt.subplots(figsize=(9, 5.5))
    table.plot.barh(ax=axis, width=0.8)
    axis.axvline(table.loc["all five"].mean(), color="grey", linestyle="--", linewidth=0.8)
    axis.set_xlim(0.4, 0.75)
    axis.set_xlabel("Macro F1 (validation)")
    axis.set_ylabel("")
    axis.set_title("Each of my features alone, and all without one")
    axis.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_term_document_matrix(table, path, x_word="وقد", y_word="الضوء"):
    """Counts table and each source drawn as a vector of two word counts."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    left.imshow(table.to_numpy(), cmap="Purples", aspect="auto")
    names = {"human": "Human", "allam": "ALLaM", "jais": "Jais", "llama": "LLaMA", "openai": "OpenAI"}
    left.set_xticks(range(table.shape[1]), [names.get(c, c) for c in table.columns])
    left.set_yticks(range(table.shape[0]), [_arabic_label(w) for w in table.index])
    high = table.to_numpy().max()
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            left.text(j, i, f"{value:,}", ha="center", va="center",
                      color="white" if value > high * 0.55 else "black", fontsize=11)
    left.set_title("Term-document matrix (training texts, one column per source)")
    colors = {"human": "#2b7a3d", "allam": "#c0392b", "jais": "#d35400", "llama": "#8e44ad", "openai": "#2c3e50"}
    for source in table.columns:
        x, y = table.loc[x_word, source], table.loc[y_word, source]
        right.annotate("", xy=(x, y), xytext=(0, 0),
                       arrowprops=dict(arrowstyle="->", color=colors.get(source, "gray"), lw=2))
        right.text(x, y, " " + names.get(source, source),
                   color=colors.get(source, "gray"), fontsize=11, va="bottom")
    right.set_xlim(0, table.loc[x_word].max() * 1.3)
    right.set_ylim(0, table.loc[y_word].max() * 1.2)
    right.set_xlabel(f"count of {_arabic_label(x_word)}")
    right.set_ylabel(f"count of {_arabic_label(y_word)}")
    right.set_title("Each source as a vector of two word counts")
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 5
# ---------------------------------------------------------------------------

FAMILY_COLORS = {"5 stylometric features": "tab:orange", "TF-IDF": "tab:green",
                 "BERT frozen": "tab:blue", "BERT frozen + 5 features": "lightsteelblue"}


def plot_models_with_intervals(intervals, destination):
    """Test macro F1 of every model with its 95% bootstrap interval, coloured by feature family."""
    table = intervals.sort_values("macro_f1")
    labels = [f"{m} | {f}" for m, f in zip(table["model"], table["feature_set"])]
    fig, axis = plt.subplots(figsize=(9, 0.24 * len(table) + 1.4))
    for position, (_, row) in enumerate(table.iterrows()):
        color = FAMILY_COLORS.get(row["family"], "grey")
        axis.plot([row["ci_low"], row["ci_high"]], [position, position], color=color, linewidth=2)
        axis.plot(row["macro_f1"], position, "o", color=color, markersize=4)
    axis.set_yticks(range(len(table)), labels, fontsize=7)
    axis.set_xlabel("Macro F1 on the test set (95% bootstrap interval)")
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2, label=f) for f, c in FAMILY_COLORS.items()
               if f in set(table["family"])]
    axis.legend(handles=handles, loc="lower right", fontsize=8)
    axis.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_overlap(overlap, destination):
    """Shared test errors between models (diagonal = the model's own errors)."""
    fig, axis = plt.subplots(figsize=(1.3 * len(overlap) + 2.5, 1.1 * len(overlap) + 1.5))
    axis.imshow(np.log1p(overlap.to_numpy()), cmap="Blues")
    for i in range(len(overlap)):
        for j in range(len(overlap)):
            value = overlap.iat[i, j]
            axis.text(j, i, value, ha="center", va="center", fontsize=9,
                      color="white" if value > overlap.to_numpy().max() / 4 else "black")
    names = [label.replace(" | ", "\n") for label in overlap.index]
    axis.set_xticks(range(len(names)), names, fontsize=7, rotation=30, ha="right")
    axis.set_yticks(range(len(names)), names, fontsize=7)
    axis.set_title("Test errors shared by two models")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_decision_tree(model, destination, depth=3):
    """The top levels of the Decision Tree on my five features (scikit-learn plot_tree)."""
    from sklearn.tree import plot_tree

    fig, axis = plt.subplots(figsize=(16, 7))
    plot_tree(model, feature_names=FEATURE_NAMES, class_names=["Human", "AI"], max_depth=depth,
              filled=True, impurity=False, proportion=True, rounded=True, fontsize=8, ax=axis)
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_tree_importance(importance, destination):
    """Gini and permutation importance of the five features in the Decision Tree."""
    table = importance.sort_values("gini_importance")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].barh(table["feature"], table["gini_importance"], color="tab:orange")
    axes[0].set_title("Gini importance (training)")
    axes[1].barh(table["feature"], table["permutation_macro_f1_drop"],
                 xerr=table["permutation_std"], color="tab:orange", alpha=0.7)
    axes[1].set_title("Permutation importance (macro F1 drop, validation)")
    axes[1].set_yticks([])
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_term_occlusion(strongest, destination):
    """Terms whose removal changes the TF-IDF SVM score the most, per direction."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for axis, label, color in zip(axes, ("Human", "AI"), ("tab:orange", "tab:blue")):
        part = strongest.loc[strongest["direction"].eq(label)]
        part = part.reindex(part["effect_on_svm"].abs().sort_values(ascending=False).index)
        axis.barh(range(len(part)), part["effect_on_svm"].abs(), color=color)
        axis.set_yticks(range(len(part)), [_arabic_label(t) for t in part["term"]])
        axis.invert_yaxis()
        axis.set_title(f"Terms that push the SVM towards {label}")
        axis.set_xlabel("mean change of the SVM score when the term is removed")
    fig.tight_layout()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_arabert_importance(table, destination):
    """Show all 16 blocks in their original order."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    values = table["mean_absolute_change"]
    colors = ["#AB512A" if v == values.max() else "#246879" for v in values]
    ax.bar(table["dimensions"], values, color=colors, width=.75)
    ax.set_title("AraBERT + RBF SVM  |  Effect of masking 48 dimensions at a time", loc="left", pad=14)
    ax.set_ylabel("Mean absolute score change")
    ax.tick_params(axis="x", labelrotation=42, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
