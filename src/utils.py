"""Shared helpers: project paths, file names, and saving/loading tables."""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import tempfile
from pathlib import Path

import pandas as pd

# Files written to data/processed/
PHASE1_FILE = "phase1_labeled_dataset.csv.gz"
PHASE2_FILE = "phase2_preprocessed_dataset.csv.gz"
PHASE3_FILE = "phase3_five_features.csv.gz"

# Written instead of NaN so empty strings and missing texts stay different after a reload.
MISSING_VALUE = "__MSIS822_MISSING_CELL_7C0D4E2B__"


def find_project_root(start=None) -> Path:
    """Return the project folder (the one that contains src/ and notebooks/)."""
    path = Path(start or Path.cwd()).resolve()
    for candidate in [path, *path.parents]:
        if (candidate / "src").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Run inside the project directory")


def save_table(df: pd.DataFrame, path: str | Path) -> None:
    """Save a table as gzip CSV, writing to a temporary file first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for column in df.select_dtypes(include=["object", "string"]).columns:
        if df[column].eq(MISSING_VALUE).any():
            raise ValueError(f"Sentinel collision in {column}; choose another missing-value token")
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        # No file name and mtime=0 in the gzip header, so reruns give identical bytes.
        with open(temporary, "wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped, \
                io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            df.to_csv(text, index=False, na_rep=MISSING_VALUE)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a table saved by save_table."""
    return pd.read_csv(path, compression="gzip", encoding="utf-8",
                       keep_default_na=False, na_values=[MISSING_VALUE],
                       dtype={"source_row_id": "int64"})


def file_hash(path: str | Path) -> str:
    """SHA-256 of a file's content; .gz files are hashed after decompression."""
    path = Path(path)
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
