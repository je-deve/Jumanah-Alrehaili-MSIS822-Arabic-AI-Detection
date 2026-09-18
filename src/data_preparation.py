from pathlib import Path

import pandas as pd
from datasets import load_dataset, load_from_disk


DATASET_ID = "KFUPM-JRCAI/arabic-generated-abstracts"

EXPECTED_METHODS = [
    "by_polishing",
    "from_title",
    "from_title_and_content",
]

EXPECTED_COLUMNS = [
    "original_abstract",
    "allam_generated_abstract",
    "jais_generated_abstract",
    "llama_generated_abstract",
    "openai_generated_abstract",
]


def load_raw_dataset(raw_dir):
    """
    Download the assigned Hugging Face dataset and preserve an untouched
    local copy under data/raw. If the local copy already exists, reuse it.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    local_dataset_dir = raw_dir / "arabic-generated-abstracts"

    if local_dataset_dir.exists():
        return load_from_disk(str(local_dataset_dir))

    dataset = load_dataset(DATASET_ID)
    dataset.save_to_disk(str(local_dataset_dir))
    return dataset


def build_labeled_dataframe(dataset):
    """
    Convert the wide dataset into an in-memory long-format view for
    Human vs. AI target analysis. The raw Hugging Face dataset is not modified.
    """
    records = []

    column_metadata = {
        "original_abstract": ("Human", "human"),
        "allam_generated_abstract": ("AI", "allam"),
        "jais_generated_abstract": ("AI", "jais"),
        "llama_generated_abstract": ("AI", "llama"),
        "openai_generated_abstract": ("AI", "openai"),
    }

    for generation_method, split_data in dataset.items():
        split_df = split_data.to_pandas()

        for source_row_id, row in split_df.iterrows():
            for column_name, (label, generator) in column_metadata.items():
                records.append(
                    {
                        "generation_method": generation_method,
                        "source_row_id": source_row_id,
                        "source_column": column_name,
                        "generator": generator,
                        "text": row[column_name],
                        "label": label,
                    }
                )

    return pd.DataFrame(records)
