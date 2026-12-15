"""Reproduce the chosen fits for diagnostics without replacing the saved models."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from .modeling import load_feature_sets, _transform

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports/tables"


def metrics(y, logits):
    # The same unweighted binary cross-entropy on both splits, without regularization.
    loss = np.mean(np.logaddexp(0, logits) - y * logits)
    error = np.mean((logits >= 0) != y)
    return float(loss), float(error)


def trace(model, X, y, name):
    records = []

    def log(step, train, val):
        train_loss, train_error = metrics(y["train"], train)
        val_loss, val_error = metrics(y["validation"], val)
        records.append([step, train_loss, val_loss, train_error, val_error,
                        f1_score(y["validation"], val >= 0, average="macro")])

    train, val = X["train"], X["validation"]
    if name == "Feedforward NN":
        import torch
        from .modeling import _dense32
        a = torch.from_numpy(_dense32(train))
        b = torch.from_numpy(_dense32(val))

        def after_epoch(step, net):
            net.network_.eval()  # turn off dropout for both curves
            with torch.inference_mode():
                log(step, net.network_(a).flatten().double().numpy(),
                    net.network_(b).flatten().double().numpy())

        fitted = clone(model).fit(train, y["train"], eval_set=(val, y["validation"]), monitor=after_epoch)
        selected = np.argmax([r[-1] for r in records]) + 1
        assert len(records) == len(model.history_)
        np.testing.assert_allclose([r[-1] for r in records], [h["validation_macro_f1"] for h in model.history_])
        for saved, replay in zip(model.network_.parameters(), fitted.network_.parameters()):
            torch.testing.assert_close(saved, replay, atol=0, rtol=0)
        unit = "Epoch"
    elif name == "Logistic Regression (GD)":
        def after_update(step, coef, intercept):
            if step == 1 or step % 10 == 0 or step == model.n_iter_:
                log(step, train @ coef + intercept, val @ coef + intercept)
        fitted = clone(model).fit(train, y["train"], monitor=after_update)
        np.testing.assert_allclose(fitted.coef_, model.coef_, atol=1e-9)
        np.testing.assert_allclose(fitted.intercept_, model.intercept_, atol=1e-9)
        selected, unit = model.n_iter_, "Iteration"
    elif name == "Gradient Boosting":
        stages = zip(model.staged_decision_function(train), model.staged_decision_function(val))
        for step, (a, b) in enumerate(stages, 1):
            log(step, a.ravel(), b.ravel())
        selected, unit = model.n_iter_, "Boosting round"
    else:
        return None
    df = pd.DataFrame(records, columns=["step", "train_loss", "validation_loss", "train_error",
                                        "validation_error", "validation_macro_f1"])
    df["selected"] = df.step == selected
    df["unit"] = unit
    return df


def run():
    sets, y, _ = load_feature_sets(ROOT)
    results = pd.read_csv(TABLES / "phase4_test_results.csv")
    rows, curves = [], []
    for row in results.sort_values("model").itertuples():
        label = f"{row.model} | {row.feature_set}"
        print(label, flush=True)
        key = f"phase4_{row.feature_set}_{row.model}".lower()
        filename = "".join(c if c.isalnum() else "_" for c in key).strip("_")
        entry = joblib.load(ROOT / "models" / (filename + ".joblib"))
        model = entry["model"]
        X = {s: _transform(entry, sets[row.feature_set][s]) for s in ("train", "validation")}
        history = trace(model, X, y, row.model)
        if history is not None:
            history.insert(0, "model", label)
            curves.append(history)
        errors = [int(np.sum(model.predict(X[s]) != y[s])) for s in ("train", "validation")]
        rows.append([label, *errors, round((1 - row.accuracy) * len(y["test"]))])
    pd.concat(curves).to_csv(TABLES / "phase4_learning_curves.csv", index=False)
    pd.DataFrame(rows, columns=["model", "train_errors", "validation_errors", "test_errors"]).to_csv(
        TABLES / "phase4_error_counts.csv", index=False)


if __name__ == "__main__":
    run()
