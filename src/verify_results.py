"""Run python -m src.verify_results from the project root. No training or downloads."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from src import data_preparation as dp


def verify(root):
    processed = root / "data/processed"
    tables = root / "reports/tables"
    reps = processed / "representations"
    raw = dp.load_raw_dataset(root / "data/raw")
    labeled = dp.attach_heldout_split(dp.build_labeled_dataframe(raw), seed=42)
    saved = pd.read_csv(processed / "phase1_labeled_dataset.csv.gz", keep_default_na=False)
    pd.testing.assert_frame_equal(labeled.reset_index(drop=True), saved, check_dtype=False)
    assert saved.groupby("source_row_id").split.nunique().max() == 1
    assert saved.groupby("text").split.nunique().max() == 1
    print("1. Raw labels and grouped split match:", len(saved))
    data = pd.read_csv(processed / "phase2_preprocessed_dataset.csv.gz", keep_default_na=False)
    expected = dp.process_dataframe(saved, root / "data/external/arabic_stopwords_spacy.txt")
    pd.testing.assert_frame_equal(expected, data[expected.columns], check_dtype=False)
    valid = data.loc[data.is_valid_text].reset_index(drop=True)
    print("2. All preprocessing columns match. Valid texts:", len(valid))
    features = pd.read_csv(processed / "phase3_five_features.csv.gz")
    keys = ["source_row_id", "source_column", "label", "split", "generator"]
    pd.testing.assert_frame_equal(features[keys], valid[keys])
    ids = valid.source_row_id.astype(str) + "::" + valid.source_column
    checkpoint = pd.read_csv(processed / "phase3_progress.csv.gz").set_index("record_id")
    camel = pd.read_csv(processed / "camel_counts.csv").set_index("record_id")
    assert camel.index.is_unique and set(camel.index) == set(ids)
    for name in dp.ASSIGNED_FEATURES:
        source = camel if name in ("f48_verb_count", "f70_first_person_count") else checkpoint
        np.testing.assert_allclose(features[name], source.loc[ids, name])
    np.testing.assert_allclose(features.f4_whitespace_ratio, valid.text.str.count(r"\s") / valid.text.str.len())
    np.testing.assert_array_equal(features.f26_comma_count, valid.text.str.count("[،,]"))
    assert features.f92_emotional_valence.between(0, 1).all()
    vec = clone(joblib.load(reps / "tfidf_vectorizer.joblib"))
    vec.fit(valid.loc[valid.split == "train", "normalized_text"])
    for split, rows in valid.groupby("split"):
        order = pd.read_csv(reps / f"row_ids_{split}.csv")
        assert order.record_id.tolist() == ids.loc[rows.index].tolist()
        diff = vec.transform(rows.normalized_text) - load_npz(reps / f"tfidf_{split}.npz")
        assert abs(diff).max() < 1e-7
        matrices = list(reps.glob(f"*_{split}.npy"))
        assert len(matrices) == 6
        for path in matrices:
            x = np.load(path, mmap_mode="r")
            assert x.shape == (len(rows), 768) and np.isfinite(x).all(), path
    print("3. Feature checkpoint, raw counts, TF-IDF refit and embedding shapes match.")
    valid.index = ids
    pred = pd.read_csv(tables / "phase4_test_predictions.csv")
    assert pred.record_id.is_unique and set(pred.record_id) == set(valid.index[valid.split == "test"])
    assert pred.label.tolist() == valid.loc[pred.record_id, "label"].tolist()
    results = pd.read_csv(tables / "phase4_test_results.csv")
    intervals = pd.read_csv(tables / "phase5_all_models_test_intervals.csv").set_index(["model", "feature_set"])
    assert len(intervals) == len(results)
    matrices = pd.read_csv(tables / "phase4_confusion_matrices.csv", index_col="model")
    assert matrices.index.is_unique and len(matrices) == len(results)
    y = pred.label.eq("AI")
    for row in results.itertuples():
        key = f"{row.model} | {row.feature_set}"
        answer = pred[key + " :: predicted"].eq("AI")
        tn, fp, fn, tp = confusion_matrix(y, answer).ravel()
        # Check the four saved counts against the actual predictions for each model.
        np.testing.assert_array_equal(matrices.loc[key].to_numpy(), [tn, fp, fn, tp])
        macro = f1_score(y, answer, average="macro")
        metrics = [(tp+tn)/len(y), tp/(tp+fp), tp/(tp+fn), f1_score(y, answer),
                   tn/(tn+fp), (tn/(tn+fp)+tp/(tp+fn))/2, macro, roc_auc_score(y, pred[key+" :: score"])]
        np.testing.assert_allclose(metrics, [row.accuracy, row.precision, row.recall, row.f1,
                                   row.human_recall, row.balanced_accuracy, row.macro_f1, row.roc_auc], atol=1e-8)
        rec = intervals.loc[(row.model, row.feature_set)]
        assert rec.errors == fp+fn and np.isclose(rec.macro_f1, macro)
    print("4–5. Eight test metrics, confusion matrices and error totals match for", len(results), "models.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1])
