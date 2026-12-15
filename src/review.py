"""Review the saved full experiment with pandas and NumPy. Run python -m src.review."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports/tables"


def compare_counts(train):
    sample = pd.read_csv(ROOT / "data/external/morphology_examples.csv", keep_default_na=False)
    keys = ["source_row_id", "generator"]
    assert len(sample.merge(train[keys], on=keys, validate="one_to_one")) == len(sample)
    verbs = sample.verbs.str.split().str.len()
    first = sample.first_person.str.split().str.len()
    print(f"Exact count matches on {len(sample)} training excerpts (F48, F70)")
    for tool in ["stanza", "mle", "bert"]:
        counts = pd.read_csv(TABLES / f"counts_{tool}.csv")
        assert counts[keys].equals(sample[keys])
        print(tool, (counts.F48 == verbs).sum(), (counts.F70 == first).sum())


def embedding_summary(features):
    print("Encoder, pooling, max length, train / validation / test rows")
    for name in ["arabert", "camelbert", "arbert", "arabicbert", "xlmr", "arabert_cls"]:
        info = json.loads((TABLES / f"phase3_{name}_info.json").read_text())
        sizes = []
        for split in ["train", "validation", "test"]:
            rows = info["splits"][split]["rows"]
            assert rows == (features.split == split).sum()
            sizes.append(rows)
        print(info["model"], info["pooling"], info["max_length"], sizes)


def logistic_example(features, predictions):
    params = pd.read_csv(TABLES / "phase4_logistic_parameters.csv").set_index("feature")
    test = features[features.split == "test"].copy()
    test.index = test.source_row_id.astype(str) + "::" + test.source_column
    x = test.loc[predictions.record_id, params.index].fillna(params["median"])
    standardized = (x - params["mean"]) / params.scale
    contributions = standardized * params.weight
    z = contributions.sum(axis=1) + params.intercept.iloc[0]
    probability = 1 / (1 + np.exp(-z))
    np.testing.assert_allclose(probability, predictions["Logistic Regression (GD) | stylometric :: score"], atol=1e-8)
    for record in ["109::original_abstract", "135::openai_generated_abstract"]:
        p = probability[record]
        loss = -np.log(p if test.loc[record, "label"] == "AI" else 1 - p)
        print(f"{record}  z = {z[record]:.2f}, P(AI) = {p:.3f}, loss = {loss:.3f}")
        print(pd.DataFrame({"x": x.loc[record], "standardized": standardized.loc[record],
                            "weight": params.weight, "contribution": contributions.loc[record]}).round(3))
    print("Intercept", round(params.intercept.iloc[0], 3))


def paired_interval(predictions):
    # Draw whole papers so the five related abstracts stay together for both models.
    paper = predictions.record_id.str.split("::").str[0]
    assert paper.value_counts().eq(5).all()
    rng = np.random.default_rng(42)
    draws = rng.integers(0, paper.nunique(), size=(2000, paper.nunique()))

    def macro_f1(model):
        ai = predictions.label.eq("AI")
        guess = predictions[model + " :: predicted"].eq("AI")
        counts = pd.DataFrame({"tp": ai & guess, "tn": ~ai & ~guess, "errors": ai != guess})
        by_paper = counts.groupby(paper).sum().to_numpy()
        tp, tn, errors = by_paper[draws].sum(axis=1).T
        return tp / (2 * tp + errors) + tn / (2 * tn + errors)

    gain = macro_f1("Feedforward NN | arabert") - macro_f1("SVM (RBF) | tfidf")
    print("95% paired bootstrap interval for macro F1 gain", np.quantile(gain, [0.025, 0.975]).round(4))


def check_diagnostics(predictions, sizes):
    errors = pd.read_csv(TABLES / "phase4_error_counts.csv").set_index("model")
    cm = pd.read_csv(TABLES / "phase4_confusion_matrices.csv").set_index("model")
    curves = pd.read_csv(TABLES / "phase4_learning_curves.csv")
    assert len(errors) == len(cm) == 43 and curves.model.nunique() == 24
    for model, row in errors.iterrows():
        wrong = predictions[model + " :: predicted"] != predictions.label
        assert wrong.sum() == row.test_errors == cm.loc[model, "true_human_pred_ai"] + cm.loc[model, "true_ai_pred_human"]
    for model, history in curves.groupby("model"):
        assert history.selected.sum() == 1 and history.step.is_monotonic_increasing
        chosen = history[history.selected].iloc[0]
        for split in ["train", "validation"]:
            assert np.isclose(chosen[split + "_error"] * sizes[split], errors.loc[model, split + "_errors"])
    print("Checked test errors for", len(errors), "models and selected steps for", curves.model.nunique(), "loss curves.")


def main():
    features = pd.read_csv(ROOT / "data/processed/phase3_five_features.csv.gz")
    predictions = pd.read_csv(TABLES / "phase4_test_predictions.csv")
    train = features[features.split == "train"]
    compare_counts(train)
    print(train.groupby("label").mean(numeric_only=True).filter(regex="^f[0-9]").round(3).to_string())
    print(pd.crosstab(train.f70_first_person_count.gt(0), train.label, normalize="index").round(3))
    embedding_summary(features)
    logistic_example(features, predictions)
    paired_interval(predictions)
    check_diagnostics(predictions, features.split.value_counts())


if __name__ == "__main__":
    main()
