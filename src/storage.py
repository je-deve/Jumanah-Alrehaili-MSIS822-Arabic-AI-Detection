"""Save and load processed data as compressed CSV files."""
from __future__ import annotations
from pathlib import Path
import os
import tempfile
import pandas as pd

MISSING_VALUE = '__MSIS822_MISSING_CELL_7C0D4E2B__'
PHASE1_FILE = 'phase1_labeled_dataset.csv.gz'
PHASE2_FILE = 'phase2_preprocessed_dataset.csv.gz'
PHASE3_FILE = 'phase3_five_features.csv.gz'

def save_table(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid using a missing-value marker found in the text.
    for column in df.select_dtypes(include=['object', 'string']).columns:
        if df[column].eq(MISSING_VALUE).any():
            raise ValueError(f'Sentinel collision in {column}; choose another missing-value token')
    # Give each save its own temporary file.
    handle, temporary_name = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        df.to_csv(temporary, index=False, encoding='utf-8',
                  na_rep=MISSING_VALUE, compression='gzip')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def load_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, compression='gzip', encoding='utf-8',
                       keep_default_na=False, na_values=[MISSING_VALUE],
                       dtype={'source_row_id':'int64'})
