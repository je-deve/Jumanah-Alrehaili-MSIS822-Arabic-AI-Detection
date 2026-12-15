"""PCA plots and decision-boundary plots for my saved Phase 4 classifiers (no refitting).

Run from the project root:  .venv/bin/python -m src.decision_plots
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

from src.data_preparation import FEATURE_NAMES
from src.modeling import _transform

ROOT = Path(__file__).resolve().parents[1]
REPRESENTATIONS = ROOT / "data/processed/representations"
FIGURES = ROOT / "reports/figures"
INK = "#17393c"
HUMAN, AI = "#ad440b", "#046f61"
BACKGROUND = ["#ffdcaf", "#a1e4d3"]  # predicted Human, predicted AI

# Three fixed training abstracts used as the corners of the triangle plots
CORNERS = ["0::original_abstract", "1::openai_generated_abstract", "1::llama_generated_abstract"]
CORNER_NAMES = ["A   Human", "B   OpenAI", "C   Llama"]


def training_features():
    """The five features of the training abstracts, in the same row order as the saved matrices."""
    features = pd.read_csv(ROOT / "data/processed/phase3_five_features.csv.gz")
    features.index = features.source_row_id.astype(str) + "::" + features.source_column
    ids = pd.read_csv(REPRESENTATIONS / "row_ids_train.csv").record_id
    train = features.loc[ids]
    assert train.split.eq("train").all()
    return train, features


def load_model(row):
    name = f"phase4_{row.feature_set}_{row.model}".lower()
    name = "".join(c if c.isalnum() else "_" for c in name).strip("_")
    entry = joblib.load(ROOT / "models" / f"{name}.joblib")
    if hasattr(entry["model"], "n_jobs"):
        entry["model"].n_jobs = 1
    return entry


def score(entry, X):
    """Positive means AI, negative means Human (the sign is what matters for the boundary)."""
    model, X = entry["model"], _transform(entry, X)
    if hasattr(model, "decision_function"):
        return model.decision_function(X).ravel()
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1] - 0.5
    return model.predict(X).astype(float) - 0.5


# ---------------------------------------------------------------------------
# PCA of the five features
# ---------------------------------------------------------------------------

def pca_plot(rows, ratio, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.76, bottom=0.17, wspace=0.22)
    fig.text(0.05, 0.91, "PCA   /   " + title, color=INK, fontsize=20, weight="bold")
    fig.text(0.05, 0.843, f"The first two components explain {ratio.sum():.2%} of training variance. "
             "Each point is one abstract.", color=INK, fontsize=12)
    for ax, zoom in zip(axes, [False, True]):
        if zoom:
            shown = rows[rows.pc1.between(-3, 5) & rows.pc2.between(-3, 3)]
            ax.set(xlim=(-3, 5), ylim=(-3, 3))
        else:
            shown = rows
            ax.add_patch(plt.Rectangle((-3, -3), 8, 6, fill=False, ls="--", ec=INK, lw=1.2))
            ax.set(xlim=(-4, 24), ylim=(-6, 18))
        for label, color, marker, size, alpha in [("AI", AI, "o", 10, 0.24), ("Human", HUMAN, "^", 17, 0.45)]:
            group = shown[shown.label == label]
            ax.scatter(group.pc1, group.pc2, s=size, c=color, alpha=alpha, marker=marker, edgecolors="none", label=label)
        ax.set_title(("Close-up" if zoom else "Full range") + f"   ·   {len(shown):,} points", loc="left", color=INK, weight="bold")
        ax.set_xlabel(f"PC1 ({ratio[0]:.2%})")
        ax.set_ylabel(f"PC2 ({ratio[1]:.2%})")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(color="#dfe9e9", lw=0.6)
        ax.set_axisbelow(True)
    legend = fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, markerscale=2)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    fig.savefig(FIGURES / filename, dpi=155)
    plt.close(fig)


def pca_plots(features):
    """Scaler and PCA fitted on training abstracts only, then applied to all abstracts."""
    is_train = features.split.eq("train")
    X = features[FEATURE_NAMES]
    assert X.notna().all().all()
    scaler = StandardScaler().fit(X[is_train])
    pca = PCA(n_components=2, svd_solver="full").fit(scaler.transform(X[is_train]))
    rows = features.copy()
    rows[["pc1", "pc2"]] = pca.transform(scaler.transform(X))
    pca_plot(rows[is_train], pca.explained_variance_ratio_, "Training abstracts", "phase4_pca_train.png")
    pca_plot(rows, pca.explained_variance_ratio_, "All valid abstracts", "phase4_pca_all.png")
    print("PCA variance explained:", pca.explained_variance_ratio_.round(4))


# ---------------------------------------------------------------------------
# Decision boundaries
# ---------------------------------------------------------------------------

def style_grid(medians):
    """Vary F4 and F92; fix F26, F48 and F70 at the training medians."""
    x, y = np.meshgrid(np.linspace(0.128, 0.188, 151), np.linspace(0.40, 0.72, 121))
    X = np.tile(medians, (x.size, 1))
    X[:, 0] = x.ravel()
    X[:, 4] = y.ravel()
    return x, y, X


def corner_vectors(feature_set, style, corner_rows):
    if feature_set == "tfidf":
        return sparse.load_npz(REPRESENTATIONS / "tfidf_train.npz")[corner_rows]
    if feature_set == "stylometric":
        return style[corner_rows]
    bert = np.load(REPRESENTATIONS / (feature_set.split("+")[-1] + "_train.npy"), mmap_mode="r")[corner_rows]
    return np.hstack([style[corner_rows], bert]) if "+" in feature_set else bert


def triangle_grid(feature_set, style, corner_rows, n=60):
    """Mix the three corner vectors with nonnegative weights that sum to one."""
    a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    inside = a + b <= n
    weights = np.column_stack([n - a[inside] - b[inside], a[inside], b[inside]]) / n
    corners = corner_vectors(feature_set, style, corner_rows)
    if feature_set == "tfidf":
        X = normalize(sparse.csr_matrix(weights) @ corners)
    else:
        X = weights @ corners
    x = (a[inside] + b[inside] / 2) / n
    y = b[inside] * np.sqrt(3) / (2 * n)
    return x, y, X


def draw_style(ax, x, y, z, style, labels, medians):
    ax.contourf(x, y, z, levels=[-1e12, 0, 1e12], colors=BACKGROUND)
    if z.min() < 0 <= z.max():
        ax.contour(x, y, z, levels=[0], colors=INK, linewidths=1.6)
    # Only training abstracts with exactly the fixed F26, F48 and F70 values
    same = (style[:, 1:4] == medians[1:4]).all(axis=1)
    for label, color, marker, size in [("AI", AI, "o", 32), ("Human", HUMAN, "^", 62)]:
        chosen = same & (labels == label)
        ax.scatter(style[chosen, 0], style[chosen, 4], color=color, marker=marker, s=size, edgecolor="white", lw=0.6, alpha=0.88, zorder=5)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set(xlim=(0.128, 0.188), ylim=(0.40, 0.72), xlabel="F4  ·  Whitespace ratio", ylabel="F92  ·  Valence")
    ax.grid(alpha=0.55, color="white")
    return int(same.sum())


def draw_triangle(ax, x, y, z):
    mesh = tri.Triangulation(x, y)
    ax.tricontourf(mesh, z, levels=[-1e12, 0, 1e12], colors=BACKGROUND)
    if z.min() < 0 <= z.max():
        ax.tricontour(mesh, z, levels=[0], colors=INK, linewidths=2)
    ax.set(xlim=(-0.21, 1.21), ylim=(-0.105, 0.99), aspect="equal")
    ax.axis("off")
    for (cx, cy, offset), name in zip([(0, 0, -0.072), (1, 0, -0.072), (0.5, np.sqrt(3) / 2, 0.056)], CORNER_NAMES):
        ax.scatter(cx, cy, color=INK, s=50, zorder=4)
        ax.text(cx, cy + offset, name, ha="center", weight="bold")


def decision_plots(train):
    style = train[FEATURE_NAMES].to_numpy(float)
    labels = train.label.to_numpy()
    medians = np.nanmedian(style, axis=0)
    corner_rows = [train.index.get_loc(record) for record in CORNERS]
    results = pd.read_csv(ROOT / "reports/tables/phase4_test_results.csv")
    legend = [Patch(color=BACKGROUND[0], label="Predicted Human"), Patch(color=BACKGROUND[1], label="Predicted AI"),
              Line2D([], [], color=INK, lw=2, label="Decision boundary")]
    points = [Line2D([], [], marker="^", ls="", color=HUMAN, label="True Human"),
              Line2D([], [], marker="o", ls="", color=AI, label="True AI")]
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "font.size": 12, "pdf.fonttype": 42, "axes.edgecolor": "#a7bbb9"})
    folder = FIGURES / "boundaries"
    folder.mkdir(exist_ok=True)

    # One panel with the six classifiers on the five features
    panel, panel_axes = plt.subplots(3, 2, figsize=(12, 12))
    panel.subplots_adjust(left=0.09, right=0.98, bottom=0.095, top=0.89, hspace=0.5, wspace=0.28)
    panel.suptitle("Decision boundaries  /  Five writing-style features", fontsize=21, weight="bold", y=0.98)
    panel.text(0.5, 0.932, f"I fixed F26 at {medians[1]:g} commas, F48 at {medians[2]:g} verbs and "
               f"F70 at {medians[3]:g} first-person words (training medians).", ha="center")
    panel.legend(handles=legend + points, loc="lower center", ncol=5, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.018))
    style_models = iter(panel_axes.flat)

    with PdfPages(ROOT / "reports/Decision_boundaries.pdf") as pdf:
        for i, row in results.iterrows():
            entry = load_model(row)
            is_style = row.feature_set == "stylometric"
            if is_style:
                x, y, X = style_grid(medians)
                z = score(entry, X).reshape(x.shape)
            else:
                x, y, X = triangle_grid(row.feature_set, style, corner_rows)
                z = np.concatenate([score(entry, X[j:j + 512]) for j in range(0, X.shape[0], 512)])
            # Check: the sign of the score gives the same class as predict()
            sample = np.arange(0, X.shape[0], 173)
            assert np.array_equal(z.ravel()[sample] >= 0, entry["model"].predict(_transform(entry, X[sample])).astype(bool))

            fig = plt.figure(figsize=(10, 6.5))
            fig.text(0.06, 0.93, f"{i + 1:02d}   /   {row.model}", fontsize=21, weight="bold")
            fig.text(0.06, 0.879, f"{row.feature_set}   •   Test accuracy {row.accuracy:.2%}   •   Test macro F1 {row.macro_f1:.4f}")
            if is_style:
                ax = fig.add_axes([0.14, 0.255, 0.79, 0.565])
                shown = draw_style(ax, x, y, z, style, labels, medians)
                draw_style(next(style_models), x, y, z, style, labels, medians)
                caption = f"F26 = {medians[1]:g}, F48 = {medians[2]:g} and F70 = {medians[3]:g}. I varied only F4 and F92."
                detail = f"Only the {shown} training abstracts with these three values are shown."
            else:
                ax = fig.add_axes([0.08, 0.197, 0.84, 0.63])
                draw_triangle(ax, x, y, z)
                caption = "I mixed three training vectors. Only the corners are observed abstracts."
                detail = ("I normalized the mixed TF-IDF rows to unit length." if row.feature_set == "tfidf"
                          else "Weights are nonnegative and sum to one. The interior represents synthetic inputs.")
            fig.legend(handles=legend + points if is_style else legend, fontsize=10, loc="lower center",
                       bbox_to_anchor=(0.5, 0.102), ncol=5, frameon=False)
            fig.text(0.5, 0.072, caption, ha="center", fontsize=11)
            fig.text(0.5, 0.033, detail, ha="center", fontsize=10)
            pdf.savefig(fig)
            fig.savefig(folder / f"{i:02}.png", dpi=125)
            plt.close(fig)
            print(i, row.model, row.feature_set, "AI share", round(float(np.mean(z >= 0)), 3), flush=True)

    for ax, name in zip(panel_axes.flat, results[results.feature_set == "stylometric"].model):
        ax.set_title(name, weight="bold", pad=9)
    panel.savefig(FIGURES / "phase4_decision_boundaries.png", dpi=145)
    plt.close(panel)


if __name__ == "__main__":
    train, features = training_features()
    pca_plots(features)
    decision_plots(train)
