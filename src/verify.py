"""Check the Python environment and required project files."""
from __future__ import annotations

import sys
from importlib import metadata
from pathlib import Path

from .data_preparation import ABSTRACT_COLUMNS, SELECTED_METHOD
from .feature_engineering import feature_indices, lexical_features
from .storage import load_table, save_table
from .utils import find_project_root


def verify(root: Path):
    print("Python:", sys.executable)
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use Python 3.11 for this project.")
    if Path(sys.prefix).resolve() != (root / ".venv").resolve():
        raise RuntimeError("Select the project .venv environment before running.")

    for package in ("datasets", "pyarrow", "pandas", "numpy", "nltk",
                    "scikit-learn", "matplotlib", "ipykernel"):
        print(f"{package}: {metadata.version(package)}")

    if feature_indices(4, 22) != [4, 26, 48, 70, 92]:
        raise AssertionError("Assigned feature indices do not match the roster.")
    if set(ABSTRACT_COLUMNS) != {
        "original_abstract", "allam_generated_abstract", "jais_generated_abstract",
        "llama_generated_abstract", "openai_generated_abstract",
    }:
        raise AssertionError("Dataset columns do not match the assignment.")
    if SELECTED_METHOD != "from_title_and_content":
        raise AssertionError("Wrong generation method.")

    import pandas as pd
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "sample.csv.gz"
        original = pd.DataFrame({
            "source_row_id": [0, 1],
            "text": ["إِنَّنَا،  نكتب!\n", "NA"],
            "is_valid_text": [True, True],
        })
        save_table(original, path)
        restored = load_table(path)
        if restored["text"].tolist() != original["text"].tolist():
            raise AssertionError("The storage round-trip changed the original text.")
    if lexical_features("أ، ب, ")["f26_comma_count"] != 2:
        raise AssertionError("F26 comma counting failed.")

    raw = root / "data/raw/arabic-generated-abstracts/from_title_and_content/state.json"
    if not raw.exists():
        print("Selected raw dataset not bundled. Phase 1 will download it.")
    else:
        from .data_preparation import load_raw_dataset
        dataset = load_raw_dataset(root / "data/raw")
        if not set(ABSTRACT_COLUMNS).issubset(dataset.column_names):
            raise AssertionError("Missing source abstract columns.")
        if len(dataset) != 2574:
            raise AssertionError(f"Expected 2574 source papers, got {len(dataset)}")
        print("Raw data checked:", len(dataset), "papers")
    print("VERIFICATION PASSED")


if __name__ == "__main__":
    verify(find_project_root())
