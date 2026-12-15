"""Model training and evaluation (Phase 4)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .data_preparation import BERT_MODELS, BERT_NAMES, FEATURE_NAMES, SPLITS, TFIDF_SETTINGS
from .utils import PHASE2_FILE, PHASE3_FILE, load_table

POSITIVE_LABEL = "AI"
REPRESENTATIONS = "data/processed/representations"
SEED = 42
GENERATORS = ("allam", "jais", "llama", "openai")


# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

def load_feature_sets(root, berts=tuple(BERT_MODELS)):
    """Load the Phase 3 feature sets, aligned by record_id, for each split.

    Returns (sets, y, meta): sets[name][split] is a feature matrix, y[split] is 1 for AI
    and 0 for Human, and meta[split] holds the record ids, generator and label.
    """
    root = Path(root)
    folder = root / REPRESENTATIONS
    features = load_table(root / "data/processed" / PHASE3_FILE)
    features.index = features["source_row_id"].astype(str) + "::" + features["source_column"]
    sets = {"stylometric": {}, "tfidf": {}}
    for name in berts:
        sets[name] = {}
        sets[f"stylometric+{name}"] = {}
    y, meta = {}, {}
    for split in SPLITS:
        ids = pd.read_csv(folder / f"row_ids_{split}.csv")["record_id"]
        frame = features.loc[ids]
        if not frame["split"].eq(split).all():
            raise AssertionError(f"Feature rows do not match the {split} split.")
        meta[split] = frame[["source_row_id", "source_column", "generator", "label"]].rename_axis(
            "record_id").reset_index()
        y[split] = frame["label"].eq(POSITIVE_LABEL).astype(int).to_numpy()
        sets["stylometric"][split] = frame[FEATURE_NAMES].to_numpy(dtype=float)
        sets["tfidf"][split] = sparse.load_npz(folder / f"tfidf_{split}.npz").tocsr()
        for name in berts:
            embeddings = np.load(folder / f"{name}_{split}.npy")
            if len(embeddings) != len(frame):
                raise AssertionError(f"{BERT_NAMES[name]} rows do not match the {split} split.")
            sets[name][split] = embeddings
            sets[f"stylometric+{name}"][split] = np.hstack([sets["stylometric"][split], embeddings])
    return sets, y, meta


# ---------------------------------------------------------------------------
# Logistic regression with gradient descent (implemented from scratch)
# ---------------------------------------------------------------------------

def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _dense32(X):
    """Dense float32 array (the TF-IDF matrix is sparse)."""
    return X.astype(np.float32).toarray() if sparse.issparse(X) else np.asarray(X, dtype=np.float32)


def _as_float64(X):
    return X.astype(np.float64) if sparse.issparse(X) else np.ascontiguousarray(X, dtype=np.float64)


class GradientDescentLogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary logistic regression trained with full-batch gradient descent.

    Loss: class-weighted mean cross-entropy + (l2 / 2) * ||w||^2.
    Step size 1 / L, where L is the Lipschitz constant of the gradient (estimated by
    power iteration), with Nesterov momentum. Works with dense and sparse inputs.

    Sources: the bound L <= 0.25 * largest eigenvalue of X^T W X + l2 for the logistic loss
    (Böhning, 1992); power iteration (Golub & Van Loan, 2013); Nesterov's accelerated
    gradient (Nesterov, 1983) with the momentum (k - 1) / (k + 2) of FISTA (Beck & Teboulle,
    2009). "balanced" class weights use the scikit-learn formula n / (2 * n_class).
    """

    def __init__(self, l2=1e-3, max_iter=3000, tol=1e-5, momentum=True, class_weight="balanced"):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.momentum = momentum
        self.class_weight = class_weight

    def _sample_weights(self, y):
        n = len(y)
        if self.class_weight == "balanced":
            positives = y.sum()
            weights = np.where(y == 1, n / (2 * positives), n / (2 * (n - positives)))
        else:
            weights = np.ones(n)
        return weights / weights.sum()

    @staticmethod
    def _largest_eigenvalue(X, weights, iterations=50):
        """Largest eigenvalue of [X 1]^T diag(weights) [X 1], by power iteration."""
        vector = np.random.default_rng(SEED).normal(size=X.shape[1] + 1)
        value = 0.0
        for _ in range(iterations):
            vector /= np.linalg.norm(vector)
            projected = weights * (X @ vector[:-1] + vector[-1])
            product = np.append(X.T @ projected, projected.sum())
            value = float(vector @ product)
            vector = product
        return value

    def _loss_and_gradient(self, X, y, weights, coef, intercept):
        z = X @ coef + intercept
        p = _sigmoid(z)
        loss = float(weights @ (np.logaddexp(0, z) - y * z)) + 0.5 * self.l2 * float(coef @ coef)
        residual = weights * (p - y)
        return loss, np.asarray(X.T @ residual).ravel() + self.l2 * coef, float(residual.sum())

    def fit(self, X, y, monitor=None):
        X = _as_float64(X)
        y = np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        weights = self._sample_weights(y)
        lipschitz = 0.25 * self._largest_eigenvalue(X, weights) + self.l2
        self.step_size_ = 1.0 / lipschitz
        coef = np.zeros(X.shape[1])
        intercept = 0.0
        previous_coef, previous_intercept = coef.copy(), intercept
        self.loss_history_ = []
        for iteration in range(1, self.max_iter + 1):
            beta = (iteration - 1) / (iteration + 2) if self.momentum else 0.0
            look_coef = coef + beta * (coef - previous_coef)
            look_intercept = intercept + beta * (intercept - previous_intercept)
            loss, gradient, gradient_intercept = self._loss_and_gradient(
                X, y, weights, look_coef, look_intercept)
            previous_coef, previous_intercept = coef, intercept
            coef = look_coef - self.step_size_ * gradient
            intercept = look_intercept - self.step_size_ * gradient_intercept
            self.loss_history_.append(loss)
            if monitor is not None:
                monitor(iteration, coef, intercept)
            gradient_norm = np.sqrt(gradient @ gradient + gradient_intercept ** 2)
            if gradient_norm < self.tol:
                break
        self.coef_ = coef
        self.intercept_ = intercept
        self.n_iter_ = iteration
        return self

    def decision_function(self, X):
        return np.asarray(_as_float64(X) @ self.coef_ + self.intercept_).ravel()

    def predict_proba(self, X):
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


# ---------------------------------------------------------------------------
# Feedforward neural network on the BERT embeddings (PyTorch)
# ---------------------------------------------------------------------------

class FeedForwardClassifier(ClassifierMixin, BaseEstimator):
    """Feedforward network (1 or 2 hidden layers) with early stopping on validation.

    optimizer is "adam" (learning rate 1e-3) or "sgd" (SGD with momentum 0.9, learning rate 1e-2).
    Written with the PyTorch documentation (nn.Sequential, BCEWithLogitsLoss with pos_weight);
    Adam: Kingma & Ba (2015); dropout: Srivastava et al. (2014); early stopping: Prechelt (1998).
    """

    def __init__(self, hidden=256, layers=1, optimizer="adam", dropout=0.3, learning_rate=None,
                 weight_decay=1e-4, batch_size=64, max_epochs=60, patience=6, seed=SEED):
        self.hidden = hidden
        self.layers = layers
        self.optimizer = optimizer
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    def fit(self, X, y, eval_set=None, monitor=None):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        generator = torch.Generator().manual_seed(self.seed)
        self.classes_ = np.array([0, 1])
        features = torch.tensor(_dense32(X))
        labels = torch.tensor(np.asarray(y), dtype=torch.float32)
        blocks, size = [], features.shape[1]
        for layer in range(self.layers):
            width = self.hidden if layer == 0 else self.hidden // 2
            blocks += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(self.dropout)]
            size = width
        self.network_ = nn.Sequential(*blocks, nn.Linear(size, 1))
        positives = float(labels.sum())
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor((len(labels) - positives) / positives))
        if self.optimizer == "adam":
            optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate or 1e-3,
                                         weight_decay=self.weight_decay)
        elif self.optimizer == "sgd":
            optimizer = torch.optim.SGD(self.network_.parameters(), lr=self.learning_rate or 1e-2,
                                        momentum=0.9, weight_decay=self.weight_decay)
        else:
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        best_score, best_state, waited = -np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.network_.train()
            order = torch.randperm(len(labels), generator=generator)
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = criterion(self.network_(features[batch]).squeeze(1), labels[batch])
                loss.backward()
                optimizer.step()
                total += float(loss) * len(batch)
            record = {"epoch": epoch + 1, "train_loss": total / len(labels)}
            if eval_set is not None:
                X_eval, y_eval = eval_set
                score = f1_score(y_eval, self.predict(X_eval), average="macro")
                record["validation_macro_f1"] = score
                if score > best_score:
                    best_score, waited = score, 0
                    best_state = {k: v.clone() for k, v in self.network_.state_dict().items()}
                else:
                    waited += 1
            if monitor is not None:
                monitor(epoch + 1, self)
            self.history_.append(record)
            if eval_set is not None and waited >= self.patience:
                break
        if best_state is not None:
            self.network_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        import torch

        self.network_.eval()
        with torch.inference_mode():
            logits = self.network_(torch.tensor(_dense32(X))).squeeze(1)
        p = torch.sigmoid(logits).numpy().astype(float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Models, tuning and evaluation
# ---------------------------------------------------------------------------

def _preprocessor(kind):
    if kind == "scale":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    if kind == "impute":
        return SimpleImputer(strategy="median")
    return None


def _bert_specs(name):
    """The same four classifiers for every BERT model, plus the BERT + stylometric set."""
    return [
        (name, "Logistic Regression (GD)", "4.2 traditional", "scale",
         GradientDescentLogisticRegression(), {"l2": [1e-3, 1e-2, 1e-1]}),
        (name, "SVM (RBF)", "4.2 traditional", "scale",
         SVC(kernel="rbf", class_weight="balanced"), {"C": [1, 4]}),
        (name, "KNN", "4.2 traditional", "scale",
         KNeighborsClassifier(), {"n_neighbors": [5, 15]}),
        (name, "Feedforward NN", "4.3 deep learning", "scale",
         FeedForwardClassifier(), {"hidden": [128, 256], "layers": [1, 2], "optimizer": ["adam", "sgd"]}),
        (f"stylometric+{name}", "Logistic Regression (GD)", "extra: combined", "scale",
         GradientDescentLogisticRegression(), {"l2": [1e-3, 1e-2, 1e-1]}),
        (f"stylometric+{name}", "Feedforward NN", "extra: combined", "scale",
         FeedForwardClassifier(), {"hidden": [128, 256]}),
    ]


MODEL_SPECS = [
    # (feature set, model, task, preprocessing, estimator, validation grid)
    ("stylometric", "Logistic Regression (GD)", "4.1 baseline", "scale",
     GradientDescentLogisticRegression(), {"l2": [1e-4, 1e-3, 1e-2]}),
    ("stylometric", "Decision Tree", "4.1 baseline", "impute",
     DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
     {"max_depth": [4, 8, None], "min_samples_leaf": [1, 20]}),
    # KNN uses equal neighbor votes. I tuned the number of neighbors.
    ("stylometric", "KNN", "4.2 traditional", "scale",
     KNeighborsClassifier(), {"n_neighbors": [5, 15, 45]}),
    ("stylometric", "SVM (RBF)", "4.2 traditional", "scale",
     SVC(kernel="rbf", class_weight="balanced"), {"C": [0.5, 2, 8]}),
    ("stylometric", "Random Forest", "4.2 traditional", "impute",
     RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
     {"max_depth": [None, 12], "min_samples_leaf": [1, 5]}),
    # Task 4.2. I used scikit-learn histogram boosting and tuned the learning rate and leaf limit.
    ("stylometric", "Gradient Boosting", "4.2 traditional", None,
     HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", early_stopping=False,
                                    random_state=SEED),
     {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]}),
    ("tfidf", "Naive Bayes", "4.1 baseline", None,
     MultinomialNB(), {"alpha": [0.1, 0.3, 1.0]}),
    ("tfidf", "Logistic Regression (GD)", "4.2 traditional", None,
     GradientDescentLogisticRegression(), {"l2": [1e-5, 1e-4, 1e-3]}),
    ("tfidf", "Linear SVM", "4.2 traditional", None,
     LinearSVC(class_weight="balanced", random_state=SEED), {"C": [0.1, 0.5, 2]}),
    ("tfidf", "SVM (RBF)", "4.2 traditional", None,
     SVC(kernel="rbf", class_weight="balanced"), {"C": [1, 4]}),
    ("tfidf", "KNN", "4.2 traditional", None,
     KNeighborsClassifier(metric="cosine"), {"n_neighbors": [5, 15]}),
    ("tfidf", "Random Forest", "4.2 traditional", None,
     RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
     {"min_samples_leaf": [1, 5]}),
    ("tfidf", "Feedforward NN", "4.3 deep learning", None,
     FeedForwardClassifier(), {"hidden": [128, 256]}),
    *[spec for name in BERT_MODELS for spec in _bert_specs(name)],
]


def model_scores(model, X):
    """Probability (or decision value) that a text is AI-generated."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classification_metrics(y_true, y_pred, scores):
    """Accuracy, precision, recall, F1 (AI = positive), Human recall, balanced accuracy,
    macro F1 and ROC-AUC."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "human_recall": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
    }


def _fit(estimator, X, y, eval_set=None):
    if isinstance(estimator, FeedForwardClassifier):
        return estimator.fit(X, y, eval_set=eval_set)
    return estimator.fit(X, y)


def train_and_tune(sets, y, specs=MODEL_SPECS):
    """Fit every grid point on train, keep the best by validation macro F1.

    The test split is not used here. Returns the fitted models and all validation results.
    """
    fitted, rows = {}, []
    for feature_set, name, task, kind, estimator, grid in specs:
        if feature_set not in sets:
            continue
        data = sets[feature_set]
        preprocessor = _preprocessor(kind)
        X_train, X_val = data["train"], data["validation"]
        if preprocessor is not None:
            X_train = preprocessor.fit_transform(X_train)
            X_val = preprocessor.transform(X_val)
        best = None
        for params in ParameterGrid(grid):
            start = time.time()
            model = _fit(clone(estimator).set_params(**params), X_train, y["train"],
                         eval_set=(X_val, y["validation"]))
            scores = model_scores(model, X_val)
            metrics = classification_metrics(y["validation"], model.predict(X_val), scores)
            rows.append({"feature_set": feature_set, "model": name, "task": task,
                         "params": str(params), **metrics, "seconds": round(time.time() - start, 1)})
            key = (metrics["macro_f1"], metrics["roc_auc"])
            if best is None or key > best[0]:
                best = (key, model, params)
        fitted[(feature_set, name)] = {"task": task, "preprocessor": preprocessor,
                                       "model": best[1], "params": best[2]}
        print(f"{feature_set:20s} {name:26s} best {best[2]}  validation macro F1 {best[0][0]:.3f}")
    return fitted, pd.DataFrame(rows)


def _transform(entry, X):
    return X if entry["preprocessor"] is None else entry["preprocessor"].transform(X)


def evaluate_on_test(fitted, sets, y, meta):
    """Evaluate the selected models once on the held-out test set."""
    rows, confusion, curves = [], {}, {}
    predictions = meta["test"][["record_id", "generator", "label"]].copy()
    for (feature_set, name), entry in fitted.items():
        X_test = _transform(entry, sets[feature_set]["test"])
        model = entry["model"]
        scores = model_scores(model, X_test)
        predicted = model.predict(X_test)
        label = f"{name} | {feature_set}"
        rows.append({"feature_set": feature_set, "model": name, "task": entry["task"],
                     "params": str(entry["params"]),
                     **classification_metrics(y["test"], predicted, scores)})
        confusion[label] = confusion_matrix(y["test"], predicted, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y["test"], scores)
        curves[label] = (fpr, tpr, rows[-1]["roc_auc"])
        predictions[f"{label} :: score"] = scores
        predictions[f"{label} :: predicted"] = np.where(predicted == 1, "AI", "Human")
    return pd.DataFrame(rows), confusion, curves, predictions


def confusion_table(confusion):
    """Confusion matrices as a table (rows: true label, columns: predicted label)."""
    return pd.DataFrame([
        {"model": label, "true_human_pred_human": m[0, 0], "true_human_pred_ai": m[0, 1],
         "true_ai_pred_human": m[1, 0], "true_ai_pred_ai": m[1, 1]}
        for label, m in confusion.items()
    ])


def recall_by_generator(predictions):
    """Share of test texts classified correctly, for each generator and model."""
    rows = []
    for column in [c for c in predictions.columns if c.endswith(":: predicted")]:
        correct = predictions[column].eq(predictions["label"])
        rows.append(correct.groupby(predictions["generator"]).mean().rename(
            column.replace(" :: predicted", "")))
    return pd.DataFrame(rows).rename_axis("model")


# ---------------------------------------------------------------------------
# Error analysis of the best model
# ---------------------------------------------------------------------------

def error_analysis(root, predictions, best_label, meta):
    """Test texts that the best model gets wrong, with their features and error rates."""
    root = Path(root)
    texts = load_table(root / "data/processed" / PHASE2_FILE)
    texts.index = texts["source_row_id"].astype(str) + "::" + texts["source_column"]
    features = load_table(root / "data/processed" / PHASE3_FILE)
    features.index = features["source_row_id"].astype(str) + "::" + features["source_column"]
    frame = predictions[["record_id", "generator", "label"]].copy()
    frame["predicted"] = predictions[f"{best_label} :: predicted"].to_numpy()
    frame["score_ai"] = predictions[f"{best_label} :: score"].to_numpy()
    frame["text"] = texts.loc[frame["record_id"], "text"].to_numpy()
    frame["characters"] = frame["text"].str.len()
    for name in FEATURE_NAMES:
        frame[name] = features.loc[frame["record_id"], name].to_numpy()
    frame["outcome"] = np.select(
        [frame.label.eq("AI") & frame.predicted.eq("AI"),
         frame.label.eq("Human") & frame.predicted.eq("Human"),
         frame.label.eq("Human") & frame.predicted.eq("AI")],
        ["correct AI", "correct Human", "Human predicted as AI"],
        default="AI predicted as Human")
    errors = frame.loc[frame.label.ne(frame.predicted)].copy()
    errors["text_preview"] = errors["text"].str.replace("\n", " ", regex=False).str[:300]
    by_generator = frame.assign(error=frame.label.ne(frame.predicted)).groupby("generator").agg(
        texts=("error", "size"), errors=("error", "sum"), error_rate=("error", "mean"))
    profile = frame.groupby("outcome")[["characters", *FEATURE_NAMES]].mean()
    profile.insert(0, "texts", frame.groupby("outcome").size())
    columns = ["record_id", "generator", "label", "predicted", "score_ai", "characters",
               *FEATURE_NAMES, "text_preview"]
    return errors.sort_values("score_ai")[columns], by_generator, profile


# ---------------------------------------------------------------------------
# Extra analyses: feature importance, unseen generators, random vs grouped split
# ---------------------------------------------------------------------------

def stylometric_importance(fitted, sets, y):
    """GD logistic regression coefficients and gradient boosting permutation importance."""
    rows = []
    entry = fitted.get(("stylometric", "Logistic Regression (GD)"))
    if entry:
        for name, value in zip(FEATURE_NAMES, entry["model"].coef_):
            rows.append({"feature": name, "method": "standardized LR coefficient (+ = AI)",
                         "value": value})
    entry = fitted.get(("stylometric", "Gradient Boosting"))
    if entry:
        result = permutation_importance(
            entry["model"], _transform(entry, sets["stylometric"]["validation"]), y["validation"],
            scoring="roc_auc", n_repeats=10, random_state=SEED)
        for name, value in zip(FEATURE_NAMES, result.importances_mean):
            rows.append({"feature": name, "method": "permutation importance (ROC-AUC drop, validation)",
                         "value": value})
    return pd.DataFrame(rows)


def top_tfidf_terms(root, fitted, top=15):
    """TF-IDF terms with the largest GD logistic regression weights for each class."""
    import joblib

    entry = fitted.get(("tfidf", "Logistic Regression (GD)"))
    if entry is None:
        return pd.DataFrame()
    vectorizer = joblib.load(Path(root) / REPRESENTATIONS / "tfidf_vectorizer.joblib")
    terms = vectorizer.get_feature_names_out()
    coef = entry["model"].coef_
    order = np.argsort(coef)
    rows = [{"class": "Human", "term": terms[i], "weight": coef[i]} for i in order[:top]]
    rows += [{"class": "AI", "term": terms[i], "weight": coef[i]} for i in order[::-1][:top]]
    return pd.DataFrame(rows)


LOGO_SETUPS = [("stylometric", "Gradient Boosting"), ("tfidf", "Logistic Regression (GD)"),
               ("arabert", "Logistic Regression (GD)"), ("camelbert", "Logistic Regression (GD)")]


def leave_one_generator_out(fitted, sets, y, meta, setups=LOGO_SETUPS):
    """Train without one AI generator, then test on Human texts and that generator only.

    Idea: the unseen-generator setting of M4 (Wang et al., 2024).

    'seen' uses the model trained on all generators, on the same test texts.
    """
    rows = []
    for feature_set, name in setups:
        entry = fitted.get((feature_set, name))
        if entry is None:
            continue
        data = sets[feature_set]
        for generator in GENERATORS:
            train_mask = ~(meta["train"]["generator"].eq(generator) & (y["train"] == 1)).to_numpy()
            test_mask = (meta["test"]["generator"].isin(["human", generator])).to_numpy()
            preprocessor = None if entry["preprocessor"] is None else clone(entry["preprocessor"])
            X_train = data["train"][train_mask]
            if preprocessor is not None:
                X_train = preprocessor.fit_transform(X_train)
            unseen = _fit(clone(entry["model"]), X_train, y["train"][train_mask])
            X_test = data["test"][test_mask]
            for setting, model, prep in (("unseen", unseen, preprocessor),
                                         ("seen", entry["model"], entry["preprocessor"])):
                X = X_test if prep is None else prep.transform(X_test)
                predicted = model.predict(X)
                metrics = classification_metrics(y["test"][test_mask], predicted,
                                                 model_scores(model, X))
                rows.append({"model": f"{name} | {feature_set}", "held_out_generator": generator,
                             "setting": setting, "ai_detection_rate": metrics["recall"],
                             "macro_f1": metrics["macro_f1"], "roc_auc": metrics["roc_auc"]})
    return pd.DataFrame(rows)


LEAKAGE_SETUPS = [("stylometric", "Gradient Boosting"), ("arabert", "Logistic Regression (GD)")]


def random_split_comparison(fitted, sets, y, setups=LEAKAGE_SETUPS):
    """Compare the grouped split with a random row-level 70/30 split (same data and model).

    In the random split, texts of the same paper can be in both train and test.
    """
    rows = []
    for feature_set, name in setups:
        entry = fitted.get((feature_set, name))
        if entry is None:
            continue
        X_all = np.vstack([sets[feature_set][s] for s in SPLITS])
        y_all = np.concatenate([y[s] for s in SPLITS])
        order = np.random.default_rng(SEED).permutation(len(y_all))
        cut = int(0.7 * len(order))
        train_idx, test_idx = order[:cut], order[cut:]
        preprocessor = None if entry["preprocessor"] is None else clone(entry["preprocessor"])
        X_train = X_all[train_idx] if preprocessor is None else preprocessor.fit_transform(X_all[train_idx])
        X_test = X_all[test_idx] if preprocessor is None else preprocessor.transform(X_all[test_idx])
        model = _fit(clone(entry["model"]), X_train, y_all[train_idx])
        random_metrics = classification_metrics(y_all[test_idx], model.predict(X_test),
                                                model_scores(model, X_test))
        X_grouped = _transform(entry, sets[feature_set]["test"])
        grouped_metrics = classification_metrics(y["test"], entry["model"].predict(X_grouped),
                                                 model_scores(entry["model"], X_grouped))
        for split_name, metrics in (("grouped by paper", grouped_metrics),
                                    ("random rows", random_metrics)):
            rows.append({"model": f"{name} | {feature_set}", "split": split_name,
                         "macro_f1": metrics["macro_f1"], "roc_auc": metrics["roc_auc"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparison of class-imbalance methods (80% AI, 20% Human)
# ---------------------------------------------------------------------------

IMBALANCE_SETUPS = [("stylometric", "Logistic Regression (GD)"), ("tfidf", "Logistic Regression (GD)"),
                    ("arabert", "Logistic Regression (GD)")]
IMBALANCE_METHODS = ("no handling", "class weights", "undersampling", "oversampling", "SMOTE",
                     "class weights + threshold")


def _smote(X, y, rng, k=5):
    """SMOTE: new Human (minority) points on the line between a Human point and one of its
    k nearest Human neighbours, until both classes have the same size.

    Written from the algorithm in Chawla et al. (2002); the imbalanced-learn library
    (Lemaître et al., 2017) has the reference implementation.
    """
    from sklearn.neighbors import NearestNeighbors

    minority = X[y == 0]
    count = int((y == 1).sum() - (y == 0).sum())
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(minority).kneighbors(
        minority, return_distance=False)[:, 1:]
    base = rng.integers(0, minority.shape[0], count)
    partner = neighbours[base, rng.integers(0, k, count)]
    gap = rng.random(count)
    if sparse.issparse(X):
        start = minority[base]
        synthetic = start + sparse.diags(gap) @ (minority[partner] - start)
        X_new = sparse.vstack([X, synthetic]).tocsr()
    else:
        synthetic = minority[base] + gap[:, None] * (minority[partner] - minority[base])
        X_new = np.vstack([X, synthetic])
    return X_new, np.concatenate([y, np.zeros(count, dtype=y.dtype)])


def _resample(X, y, method, rng):
    """Change the training set for the resampling methods; the other methods keep it."""
    human, ai = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if method == "undersampling":
        keep = np.sort(np.concatenate([human, rng.choice(ai, len(human), replace=False)]))
        return X[keep], y[keep]
    if method == "oversampling":
        keep = np.concatenate([np.arange(len(y)), rng.choice(human, len(ai) - len(human))])
        return X[keep], y[keep]
    if method == "SMOTE":
        return _smote(X, y, rng)
    return X, y


def _best_threshold(y_true, scores):
    """Decision threshold with the highest macro F1 (chosen on validation only).

    Tuning the threshold for F1: Lipton, Elkan & Naryanaswamy (2014).
    """
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    f1s = [f1_score(y_true, (scores >= t).astype(int), average="macro") for t in candidates]
    return float(candidates[int(np.argmax(f1s))])


def imbalance_comparison(fitted, sets, y, setups=IMBALANCE_SETUPS, methods=IMBALANCE_METHODS):
    """Train the same model with each imbalance method; only the method changes.

    Resampling is applied to the training set only (after scaling). The method is chosen
    on validation macro F1; test scores are reported for information.
    """
    rows = []
    for feature_set, name in setups:
        entry = fitted.get((feature_set, name))
        if entry is None:
            continue
        data = sets[feature_set]
        preprocessor = None if entry["preprocessor"] is None else clone(entry["preprocessor"])
        X_train = data["train"] if preprocessor is None else preprocessor.fit_transform(data["train"])
        X_eval = {split: data[split] if preprocessor is None else preprocessor.transform(data[split])
                  for split in ("validation", "test")}
        for method in methods:
            rng = np.random.default_rng(SEED)
            X_fit, y_fit = _resample(X_train, y["train"], method, rng)
            weighted = method.startswith("class weights")
            model = clone(entry["model"]).set_params(class_weight="balanced" if weighted else None)
            model.fit(X_fit, y_fit)
            scores = {split: model_scores(model, X) for split, X in X_eval.items()}
            threshold = _best_threshold(y["validation"], scores["validation"]) \
                if method.endswith("threshold") else 0.5
            for split in ("validation", "test"):
                predicted = (scores[split] >= threshold).astype(int)
                rows.append({"model": f"{name} | {feature_set}", "method": method, "split": split,
                             "training_texts": len(y_fit), "threshold": threshold,
                             **classification_metrics(y[split], predicted, scores[split])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiments: compare the options, then choose with a fixed rule on validation
# ---------------------------------------------------------------------------

TIE = 0.005  # validation differences smaller than this are treated as a tie
IMBALANCE_SIMPLICITY = ("no handling", "class weights", "class weights + threshold",
                        "oversampling", "undersampling", "SMOTE")


def choose_imbalance_method(results):
    """Highest mean validation balanced accuracy; within TIE, the simplest method."""
    score = results.loc[results["split"].eq("validation")].groupby("method")["balanced_accuracy"].mean()
    close = score.index[score >= score.max() - TIE]
    chosen = next(method for method in IMBALANCE_SIMPLICITY if method in close)
    return chosen, score.sort_values(ascending=False)


def optimizer_comparison(fitted, sets, y, setups=IMBALANCE_SETUPS):
    """My gradient descent logistic regression with and without Nesterov momentum."""
    rows, histories = [], {}
    for feature_set, name in setups:
        entry = fitted.get((feature_set, name))
        if entry is None:
            continue
        preprocessor = None if entry["preprocessor"] is None else clone(entry["preprocessor"])
        data = sets[feature_set]
        X_train = data["train"] if preprocessor is None else preprocessor.fit_transform(data["train"])
        X_val = data["validation"] if preprocessor is None else preprocessor.transform(data["validation"])
        for optimizer, momentum in (("plain gradient descent", False), ("Nesterov momentum", True)):
            start = time.time()
            model = clone(entry["model"]).set_params(momentum=momentum).fit(X_train, y["train"])
            metrics = classification_metrics(y["validation"], model.predict(X_val), model_scores(model, X_val))
            rows.append({"feature_set": feature_set, "optimizer": optimizer, "l2": model.l2,
                         "iterations": model.n_iter_, "converged": model.n_iter_ < model.max_iter,
                         "final_loss": model.loss_history_[-1], "seconds": round(time.time() - start, 1),
                         "macro_f1": metrics["macro_f1"], "roc_auc": metrics["roc_auc"]})
            histories[(feature_set, optimizer)] = model.loss_history_
        # Reference: scikit-learn's L-BFGS solver on the same objective. With sample weights
        # that sum to 1 and C = 1 / l2, it has the same minimum as my loss.
        from sklearn.linear_model import LogisticRegression

        start = time.time()
        weights = model._sample_weights(y["train"].astype(float))
        reference = LogisticRegression(C=1 / model.l2, solver="lbfgs", max_iter=10000, tol=1e-8)
        reference.fit(X_train, y["train"], sample_weight=weights)
        coef, intercept = reference.coef_.ravel(), float(reference.intercept_[0])
        loss, _, _ = model._loss_and_gradient(_as_float64(X_train), y["train"].astype(float),
                                              weights, coef, intercept)
        metrics = classification_metrics(y["validation"], reference.predict(X_val),
                                         reference.predict_proba(X_val)[:, 1])
        rows.append({"feature_set": feature_set, "optimizer": "scikit-learn L-BFGS (reference)",
                     "l2": model.l2, "iterations": int(reference.n_iter_[0]), "converged": True,
                     "final_loss": loss, "seconds": round(time.time() - start, 1),
                     "macro_f1": metrics["macro_f1"], "roc_auc": metrics["roc_auc"]})
    return pd.DataFrame(rows), histories


def choose_optimizer(table):
    """Highest mean validation macro F1; within TIE, the smaller gap to the L-BFGS loss
    (the closer to the true minimum after the same number of iterations)."""
    reference = table.loc[table["optimizer"].str.contains("reference")].set_index("feature_set")["final_loss"]
    mine = table.loc[~table["optimizer"].str.contains("reference")].copy()
    mine["loss_gap"] = mine["final_loss"] - mine["feature_set"].map(reference)
    summary = mine.groupby("optimizer")[["macro_f1", "loss_gap", "iterations", "seconds"]].mean()
    close = summary.loc[summary["macro_f1"] >= summary["macro_f1"].max() - TIE]
    return close["loss_gap"].idxmin(), summary


def _params(value):
    import ast
    return ast.literal_eval(value) if isinstance(value, str) else value


def best_validation(validation):
    """Best grid point of each (feature set, model) on validation."""
    ordered = validation.sort_values(["macro_f1", "roc_auc"], ascending=False)
    return ordered.drop_duplicates(["feature_set", "model"]).reset_index(drop=True)


def model_comparison(validation, feature_sets=("stylometric", "tfidf")):
    """Best validation macro F1 of each model, for each feature set; the chosen model per set."""
    best = best_validation(validation)
    best = best.loc[best["feature_set"].isin(feature_sets)]
    return best[["feature_set", "model", "params", "macro_f1", "balanced_accuracy", "roc_auc"]]


def bert_comparison(validation, berts=tuple(BERT_MODELS)):
    """Validation macro F1 of each BERT model with each classifier (BERT x classifier)."""
    best = best_validation(validation)
    best = best.loc[best["feature_set"].isin(berts)]
    table = best.pivot(index="feature_set", columns="model", values="macro_f1")
    table["mean"] = table.mean(axis=1)
    table.index = [BERT_NAMES[name] for name in table.index]
    return table.sort_values("mean", ascending=False).rename_axis("bert")


def ffn_design_comparison(validation, berts=tuple(BERT_MODELS)):
    """Mean validation macro F1 of the network settings (optimizer, layers, hidden size)."""
    rows = validation.loc[validation["model"].eq("Feedforward NN") & validation["feature_set"].isin(berts)]
    params = pd.DataFrame([_params(value) for value in rows["params"]], index=rows.index)
    rows = rows.join(params)
    tables = []
    for setting in ("optimizer", "layers", "hidden"):
        table = rows.groupby(setting)["macro_f1"].agg(["mean", "max", "size"]).reset_index()
        table.insert(0, "setting", setting)
        tables.append(table.rename(columns={setting: "value", "mean": "mean_macro_f1",
                                            "max": "best_macro_f1", "size": "runs"}))
    out = pd.concat(tables, ignore_index=True)
    out["value"] = out["value"].astype(str)
    return out


def combined_comparison(validation, berts=tuple(BERT_MODELS)):
    """Does adding my five features to a BERT model help? (same two classifiers)"""
    best = best_validation(validation)
    best = best.loc[best["model"].isin(["Logistic Regression (GD)", "Feedforward NN"])]
    score = best.groupby("feature_set")["macro_f1"].max()
    rows = [{"bert": BERT_NAMES[name], "bert_alone": score.get(name, np.nan),
             "bert_plus_stylometric": score.get(f"stylometric+{name}", np.nan)} for name in berts
            if name in score.index]
    table = pd.DataFrame(rows)
    table["difference"] = table["bert_plus_stylometric"] - table["bert_alone"]
    return table


def showcase_models(validation):
    """Labels of the models drawn in the test figures: the best model of each representation
    (stylometric, TF-IDF, every BERT) and the best combined model, all chosen on validation."""
    best = best_validation(validation)
    labels = []
    for feature_set in ["stylometric", "tfidf", *[n for n in BERT_MODELS if n in set(best.feature_set)]]:
        row = best.loc[best["feature_set"].eq(feature_set)].iloc[0]
        labels.append(f"{row['model']} | {feature_set}")
    combined = best.loc[best["feature_set"].str.startswith("stylometric+")]
    if not combined.empty:
        labels.append(f"{combined.iloc[0]['model']} | {combined.iloc[0]['feature_set']}")
    return labels


def _scores_text(series, digits=3):
    return ", ".join(f"{name} {value:.{digits}f}" for name, value in series.items())


def decision_table(imbalance, optimizers, models, berts, ffn, combined, validation,
                   tfidf=None, ablation=None, pooling=None):
    """One row per experiment: what I compared, the rule, what I chose and the numbers."""
    rows = []
    if tfidf is not None:
        table = tfidf.sort_values(["macro_f1", "roc_auc"], ascending=False)
        used = table.loc[table["used_in_project"]].iloc[0]
        best = table.iloc[0]
        chosen = used["variant"] if used["macro_f1"] >= best["macro_f1"] - TIE else best["variant"]
        if chosen != used["variant"]:
            print(f"Note: TF-IDF '{best['variant']}' beats the setting in TFIDF_SETTINGS; update it.")
        rows.append(("TF-IDF settings", f"{len(table)} settings, Logistic Regression (GD)",
                     f"highest macro F1; within {TIE} keep the current one", chosen,
                     _scores_text(table.set_index("variant")["macro_f1"])))
    if ablation is not None:
        alone = ablation.loc[ablation["features"].str.startswith("only")].groupby("features")["macro_f1"].mean()
        alone = alone.sort_values(ascending=False)
        rows.append(("Strongest single feature", "each of my 5 features alone (LR and Gradient Boosting)",
                     "highest mean macro F1", alone.index[0].replace("only ", ""), _scores_text(alone)))
    if pooling is not None and pooling["pooling"].nunique() > 1:
        score = pooling.groupby("pooling")["macro_f1"].mean().sort_values(ascending=False)
        chosen = "mean" if score["mean"] >= score.max() - TIE else score.index[0]
        rows.append(("BERT pooling", "mean vs [CLS], AraBERT, LR and SVM",
                     f"highest mean macro F1; within {TIE} keep mean", chosen, _scores_text(score)))
    method, scores = choose_imbalance_method(imbalance)
    rows.append(("Class imbalance", "6 methods, Logistic Regression (GD) on 3 feature sets",
                 f"highest mean balanced accuracy; within {TIE} the simplest", method, _scores_text(scores)))
    optimizer, summary = choose_optimizer(optimizers)
    rows.append(("Gradient descent", "plain vs Nesterov momentum, same loss and data",
                 f"highest mean macro F1; within {TIE} closer to the L-BFGS minimum", optimizer,
                 "; ".join(f"{name}: macro F1 {row.macro_f1:.3f}, loss gap to L-BFGS {row.loss_gap:.4f}"
                           for name, row in summary.iterrows())))
    for feature_set in models["feature_set"].unique():
        table = models.loc[models["feature_set"].eq(feature_set)].set_index("model")["macro_f1"]
        rows.append((f"Model on {feature_set}", f"{len(table)} models", "highest macro F1 (then ROC-AUC)",
                     table.index[0], _scores_text(table)))
    rows.append(("BERT model", f"{len(berts)} BERT models x {berts.shape[1] - 1} classifiers",
                 "highest mean macro F1 over the classifiers", berts.index[0], _scores_text(berts["mean"])))
    for setting in ("optimizer", "layers"):
        table = ffn.loc[ffn["setting"].eq(setting)].set_index("value")["mean_macro_f1"].sort_values(ascending=False)
        rows.append((f"Network {setting}", f"{', '.join(table.index)} on every BERT",
                     "highest mean macro F1", table.index[0], _scores_text(table)))
    mean_gain = combined["difference"].mean()
    rows.append(("Add my 5 features to BERT", "BERT alone vs BERT + stylometric",
                 f"keep if the mean gain is more than {TIE}", "yes" if mean_gain > TIE else "no",
                 f"mean change {mean_gain:+.4f}; " + _scores_text(combined.set_index("bert")["difference"], 4)))
    best = best_validation(validation).iloc[0]
    rows.append(("Final model", f"{len(best_validation(validation))} tuned models",
                 "highest macro F1 (then ROC-AUC)", f"{best['model']} | {best['feature_set']}",
                 f"macro F1 {best['macro_f1']:.3f}, ROC-AUC {best['roc_auc']:.4f}"))
    return pd.DataFrame(rows, columns=["experiment", "compared", "rule (validation)", "chosen", "validation scores"])


TFIDF_VARIANTS = [
    # (name, Phase 2 column, analyzer, n-gram range, max features)
    ("words, 1 gram", "normalized_text", "word", (1, 1), 10000),
    ("words, 1-2 grams", "normalized_text", "word", (1, 2), 10000),
    ("words, 1-3 grams", "normalized_text", "word", (1, 3), 10000),
    ("words, 1-2 grams, 20k terms", "normalized_text", "word", (1, 2), 20000),
    ("words without stopwords, 1-2 grams", "stopword_removed_text", "word", (1, 2), 10000),
    ("ISRI stems, 1 gram", "stemmed_text", "word", (1, 1), 10000),
    ("ISRI stems, 1-2 grams", "stemmed_text", "word", (1, 2), 10000),
    ("ISRI stems, 1-3 grams", "stemmed_text", "word", (1, 3), 10000),
    ("ISRI stems, 1-2 grams, 20k terms", "stemmed_text", "word", (1, 2), 20000),
    ("characters, 2-5 grams", "normalized_text", "char_wb", (2, 5), 10000),
]


def tfidf_comparison(root, y, variants=TFIDF_VARIANTS, grid=(1e-5, 1e-4, 1e-3)):
    """Different TF-IDF settings with the same classifier (my GD logistic regression).

    Every vectorizer is fit on the training texts only; l2 is tuned on validation.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    from .data_preparation import _valid_phase2_texts

    root = Path(root)
    data = _valid_phase2_texts(root).set_index("record_id")
    texts = {split: data.loc[pd.read_csv(root / REPRESENTATIONS / f"row_ids_{split}.csv")["record_id"]]
             for split in ("train", "validation")}
    rows = []
    for name, column, analyzer, ngrams, size in variants:
        vectorizer = TfidfVectorizer(max_features=size, min_df=2, ngram_range=ngrams, analyzer=analyzer,
                                     sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", lowercase=False)
        X_train = vectorizer.fit_transform(texts["train"][column].fillna("").astype(str))
        X_val = vectorizer.transform(texts["validation"][column].fillna("").astype(str))
        best = None
        for l2 in grid:
            model = GradientDescentLogisticRegression(l2=l2).fit(X_train, y["train"])
            metrics = classification_metrics(y["validation"], model.predict(X_val), model_scores(model, X_val))
            if best is None or (metrics["macro_f1"], metrics["roc_auc"]) > (best["macro_f1"], best["roc_auc"]):
                used = (column, analyzer, ngrams, size) == (TFIDF_SETTINGS["column"], TFIDF_SETTINGS["analyzer"],
                                                           TFIDF_SETTINGS["ngram_range"], TFIDF_SETTINGS["max_features"])
                best = {"variant": name, "used_in_project": used, "text": column, "analyzer": analyzer,
                        "ngrams": f"{ngrams[0]}-{ngrams[1]}",
                        "terms": X_train.shape[1], "best_l2": l2, **metrics}
        rows.append(best)
        print(f"TF-IDF {name:38s} validation macro F1 {best['macro_f1']:.3f}")
    return pd.DataFrame(rows)


def _small_grid_fit(estimator, grid, X_train, y_train, X_val, y_val):
    best = None
    for params in ParameterGrid(grid):
        model = clone(estimator).set_params(**params).fit(X_train, y_train)
        metrics = classification_metrics(y_val, model.predict(X_val), model_scores(model, X_val))
        if best is None or (metrics["macro_f1"], metrics["roc_auc"]) > (best["macro_f1"], best["roc_auc"]):
            best = metrics
    return best


def feature_ablation(sets, y):
    """My five features: all, each one alone, and all but one (validation)."""
    setups = [
        ("Logistic Regression (GD)", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                   GradientDescentLogisticRegression()),
         {"gradientdescentlogisticregression__l2": [1e-4, 1e-3, 1e-2]}),
        ("Gradient Boosting", HistGradientBoostingClassifier(max_iter=300, class_weight="balanced",
                                                             early_stopping=False, random_state=SEED),
         {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]}),
    ]
    X_train, X_val = sets["stylometric"]["train"], sets["stylometric"]["validation"]
    subsets = [("all five", list(range(5)))]
    subsets += [(f"only {name}", [i]) for i, name in enumerate(FEATURE_NAMES)]
    subsets += [(f"all without {name}", [j for j in range(5) if j != i]) for i, name in enumerate(FEATURE_NAMES)]
    rows = []
    for model_name, estimator, grid in setups:
        for subset, columns in subsets:
            metrics = _small_grid_fit(estimator, grid, X_train[:, columns], y["train"],
                                      X_val[:, columns], y["validation"])
            rows.append({"model": model_name, "features": subset, "count": len(columns), **metrics})
    return pd.DataFrame(rows)


def pooling_comparison(root, y, name="arabert"):
    """Mean pooling vs the [CLS] vector of the same BERT model (validation)."""
    from .data_preparation import bert_output_name

    folder = Path(root) / REPRESENTATIONS
    rows = []
    for pooling in ("mean", "cls"):
        output = bert_output_name(name, pooling)
        if not (folder / f"{output}_complete.json").is_file():
            continue
        X = {split: np.load(folder / f"{output}_{split}.npy") for split in ("train", "validation")}
        scaler = StandardScaler().fit(X["train"])
        X = {split: scaler.transform(matrix) for split, matrix in X.items()}
        for model_name, estimator, grid in (
                ("Logistic Regression (GD)", GradientDescentLogisticRegression(), {"l2": [1e-3, 1e-2, 1e-1]}),
                ("SVM (RBF)", SVC(kernel="rbf", class_weight="balanced"), {"C": [1, 4]})):
            metrics = _small_grid_fit(estimator, grid, X["train"], y["train"], X["validation"], y["validation"])
            rows.append({"bert": BERT_NAMES[name], "pooling": pooling, "model": model_name, **metrics})
    return pd.DataFrame(rows)


def truncation_table(root, max_length=256):
    """How many texts are longer than max_length tokens for each BERT tokenizer."""
    from transformers import AutoTokenizer
    from transformers.utils import logging

    from .data_preparation import _valid_phase2_texts

    logging.set_verbosity_error()  # lengths are measured without cutting, so the length warning is expected

    texts = _valid_phase2_texts(root)["morph_text"].fillna("").astype(str).tolist()
    rows = []
    for name, model_id in BERT_MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        lengths = np.array([len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]])
        rows.append({"bert": BERT_NAMES[name], "median_tokens": float(np.median(lengths)),
                     "p90_tokens": float(np.percentile(lengths, 90)),
                     f"share_over_{max_length}": float((lengths > max_length).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phase 5: comparison of all models and feature importance
# ---------------------------------------------------------------------------

def feature_family(feature_set):
    """Group a feature set into the kind of representation it uses."""
    if feature_set == "stylometric":
        return "5 stylometric features"
    if feature_set == "tfidf":
        return "TF-IDF"
    if feature_set.startswith("stylometric+"):
        return "BERT frozen + 5 features"
    return "BERT frozen"


def _model_labels(predictions):
    return [c[:-len(" :: predicted")] for c in predictions.columns if c.endswith(" :: predicted")]


def _macro_f1_from_counts(tp, fp, fn, tn):
    """Macro F1 of the two classes from confusion counts (works on arrays)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_ai = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_human = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (f1_ai + f1_human) / 2


def bootstrap_macro_f1(predictions, resamples=1000, seed=SEED):
    """95% bootstrap interval of test macro F1 for every model (Efron & Tibshirani, 1993).

    I resampled individual abstracts and reused the same draws for all models.
    The paired comparison in review.py resamples whole papers instead.
    """
    truth = predictions["label"].eq(POSITIVE_LABEL).to_numpy()
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(truth), size=(resamples, len(truth)))
    sampled_truth = truth[index]
    rows = []
    for label in _model_labels(predictions):
        predicted = predictions[f"{label} :: predicted"].eq(POSITIVE_LABEL).to_numpy()
        sampled = predicted[index]
        counts = [(sampled & sampled_truth).sum(1), (sampled & ~sampled_truth).sum(1),
                  (~sampled & sampled_truth).sum(1), (~sampled & ~sampled_truth).sum(1)]
        values = _macro_f1_from_counts(*counts)
        point = _macro_f1_from_counts((predicted & truth).sum(), (predicted & ~truth).sum(),
                                      (~predicted & truth).sum(), (~predicted & ~truth).sum())
        model, feature_set = label.split(" | ")
        rows.append({"model": model, "feature_set": feature_set, "family": feature_family(feature_set),
                     "macro_f1": float(point), "ci_low": float(np.percentile(values, 2.5)),
                     "ci_high": float(np.percentile(values, 97.5)),
                     "errors": int((predicted != truth).sum())})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def mcnemar_test(truth, predicted_a, predicted_b):
    """Exact McNemar test on the texts where only one of two models is right.

    McNemar (1947); recommended for comparing two classifiers on one test set by
    Dietterich (1998). Two-sided binomial test on the discordant pairs.
    """
    from scipy.stats import binomtest

    right_a, right_b = predicted_a == truth, predicted_b == truth
    only_a, only_b = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    p_value = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p_value)


def pairwise_mcnemar(predictions, pairs):
    """McNemar test for each (model A, model B) pair of 'model | feature_set' labels."""
    truth = predictions["label"].to_numpy()
    rows = []
    for a, b in pairs:
        only_a, only_b, p_value = mcnemar_test(truth, predictions[f"{a} :: predicted"].to_numpy(),
                                               predictions[f"{b} :: predicted"].to_numpy())
        rows.append({"model A": a, "model B": b, "only A right": only_a, "only B right": only_b,
                     "p_value": p_value, "different at 0.05": p_value < 0.05})
    return pd.DataFrame(rows)


def error_overlap(predictions, labels):
    """How many test errors each pair of models shares (diagonal = errors of the model)."""
    truth = predictions["label"].to_numpy()
    wrong = {label: predictions[f"{label} :: predicted"].to_numpy() != truth for label in labels}
    return pd.DataFrame([[int((wrong[a] & wrong[b]).sum()) for b in labels] for a in labels],
                        index=labels, columns=labels)


def error_rate_by_generator(predictions, labels):
    """Share of test texts each model gets wrong, per generator (rows = models)."""
    truth = predictions["label"].to_numpy()
    return pd.DataFrame({label: pd.Series(predictions[f"{label} :: predicted"].to_numpy() != truth)
                         .groupby(predictions["generator"].to_numpy()).mean()
                         for label in labels}).T.rename_axis("model")


def confusion_from_predictions(predictions, labels):
    """Test confusion matrix (rows = true Human/AI, columns = predicted) for each model."""
    truth = predictions["label"].eq(POSITIVE_LABEL).astype(int)
    return {label: confusion_matrix(truth, predictions[f"{label} :: predicted"].eq(POSITIVE_LABEL).astype(int),
                                    labels=[0, 1]) for label in labels}


def errors_of_all(predictions, labels):
    """Test texts that every listed model gets wrong."""
    truth = predictions["label"].to_numpy()
    wrong = np.all([predictions[f"{label} :: predicted"].to_numpy() != truth for label in labels], axis=0)
    return predictions.loc[wrong, ["record_id", "generator", "label"]].reset_index(drop=True)


def decision_tree_importance(root, sets, y, model_name="decision_tree"):
    """Feature importance for a fitted decision tree or random forest.

    Impurity (Gini) importance (Breiman et al., 1984) and permutation importance on the
    validation split (Breiman, 2001), with scikit-learn.
    """
    import joblib

    entry = joblib.load(Path(root) / f"models/phase4_stylometric_{model_name}.joblib")
    if model_name == "random_forest":
        entry["model"].n_jobs = 1
    X_val = _transform(entry, sets["stylometric"]["validation"])
    permutation = permutation_importance(entry["model"], X_val, y["validation"], scoring="f1_macro",
                                         n_repeats=20, random_state=SEED)
    table = pd.DataFrame({"feature": FEATURE_NAMES,
                          "gini_importance": entry["model"].feature_importances_,
                          "permutation_macro_f1_drop": permutation.importances_mean,
                          "permutation_std": permutation.importances_std})
    return table.sort_values("gini_importance", ascending=False).reset_index(drop=True), entry["model"]


def tfidf_term_occlusion(root, sets, y, candidates=100, top=15):
    """Which TF-IDF terms push the best TF-IDF model (SVM with RBF kernel) towards AI or Human.

    An RBF SVM has no weight per term, so each term is removed from the validation texts that
    contain it (its column set to 0 and the row normalized again) and the change of the SVM
    decision value is measured: occlusion, as in Zeiler & Fergus (2014). A positive effect
    means the term pushes towards AI. The candidates are the most frequent validation terms.
    The logistic regression weight of the same term is added for comparison.
    """
    import joblib
    from sklearn.preprocessing import normalize

    root = Path(root)
    svm = joblib.load(root / "models/phase4_tfidf_svm__rbf.joblib")["model"]
    linear = joblib.load(root / "models/phase4_tfidf_logistic_regression__gd.joblib")["model"]
    terms = joblib.load(root / REPRESENTATIONS / "tfidf_vectorizer.joblib").get_feature_names_out()
    X = sets["tfidf"]["validation"].tocsc()
    document_frequency = np.diff(X.indptr)
    X = X.tocsr()
    before_all = svm.decision_function(X)
    rows = []
    for column in np.argsort(document_frequency)[::-1][:candidates]:
        texts = X[:, column].nonzero()[0]
        before = before_all[texts]
        removed = X[texts].tolil()
        removed[:, column] = 0
        after = svm.decision_function(normalize(removed.tocsr()))
        rows.append({"term": terms[column], "texts_with_term": len(texts),
                     "effect_on_svm": float(np.mean(before - after)),
                     "lr_weight": float(linear.coef_[column])})
    table = pd.DataFrame(rows)
    table["direction"] = np.where(table["effect_on_svm"] > 0, "AI", "Human")
    strongest = pd.concat([table.nlargest(top, "effect_on_svm"), table.nsmallest(top, "effect_on_svm")])
    agreement = float(np.mean(np.sign(table["effect_on_svm"]) == np.sign(table["lr_weight"])))
    return strongest.reset_index(drop=True), table, agreement


def arabert_importance(root, sets):
    """Measure how much the SVM score changes when I hide a block of inputs."""
    import joblib

    entry = joblib.load(root / "models/phase4_arabert_svm__rbf.joblib")
    x = _transform(entry, sets["arabert"]["validation"])
    svm = entry["model"]
    original = svm.decision_function(x)
    rows = []
    # Zero is the training mean after standardization. Keep all other inputs fixed.
    for start in range(0, 768, 48):
        masked = x.copy()
        masked[:, start:start + 48] = 0
        change = original - svm.decision_function(masked)
        rows.append((f"{start + 1}–{start + 48}", np.abs(change).mean()))
    return pd.DataFrame(rows, columns=["dimensions", "mean_absolute_change"])
