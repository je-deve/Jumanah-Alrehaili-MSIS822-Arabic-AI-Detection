"""Phase 1: load data, check quality, label samples, and split by paper."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from .data_preparation import (
    SELECTED_METHOD,
    attach_heldout_split,
    build_labeled_dataframe,
    data_quality_tables,
    load_raw_dataset,
    schema_table,
    detailed_phase1_tables,
)
from .storage import PHASE1_FILE, save_table
from .visualization import plot_class_balance, plot_split_balance
from .utils import find_project_root


def run_phase1(root: str | Path):
    """Save the Phase 1 dataset, tables, and charts."""
    root = Path(root)
    dataset = load_raw_dataset(root / "data/raw")
    labeled = build_labeled_dataframe(dataset)
    column_quality, quality_summary = data_quality_tables(dataset, labeled)
    split_data = attach_heldout_split(labeled, seed=42)
    detailed = detailed_phase1_tables(dataset, labeled)

    processed = root / "data/processed"
    tables = root / "reports/tables"
    figures = root / "reports/figures"
    for folder in (processed, tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    save_table(split_data, processed / PHASE1_FILE)
    schema_table(dataset).to_csv(tables / "phase1_schema.csv", index=False)
    for name, frame in detailed.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    column_quality.to_csv(tables / "phase1_column_quality.csv", index=False)
    quality_summary.to_csv(tables / "phase1_quality_summary.csv", index=False)
    split_data["label"].value_counts().rename_axis("label").to_csv(
        tables / "phase1_class_counts.csv", header=["count"]
    )
    pd.crosstab(split_data["split"], split_data["label"]).to_csv(
        tables / "phase1_split_counts.csv"
    )
    plot_class_balance(split_data, figures / "phase1_class_balance.png")
    from .visualization import plot_phase1_detailed
    plot_phase1_detailed(detailed, len(dataset), figures)
    plot_split_balance(split_data, figures / "phase1_split_balance.png")

    print(f"Method: {SELECTED_METHOD}")
    print(f"Source papers: {len(dataset)} | Text records: {len(split_data)}")
    print("Labels:", split_data["label"].value_counts().to_dict())
    print("Splits:", split_data["split"].value_counts().to_dict())
    print("Phase 1 completed.")
    return split_data


if __name__ == "__main__":
    run_phase1(find_project_root())
