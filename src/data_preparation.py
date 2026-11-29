"""Data preparation: loading, labeling, quality checks, splitting (Phase 1)
and Arabic text preprocessing (Phase 2)."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd
from nltk.stem.isri import ISRIStemmer


# ---------------------------------------------------------------------------
# Phase 1: dataset, labels, quality checks, grouped split
# ---------------------------------------------------------------------------

DATASET_ID = "KFUPM-JRCAI/arabic-generated-abstracts"
SELECTED_METHOD = "from_title_and_content"
ABSTRACT_COLUMNS = {
    "original_abstract": ("Human", "human"),
    "allam_generated_abstract": ("AI", "allam"),
    "jais_generated_abstract": ("AI", "jais"),
    "llama_generated_abstract": ("AI", "llama"),
    "openai_generated_abstract": ("AI", "openai"),
}


def load_raw_dataset(raw_dir: str | Path):
    """Load the original Hugging Face split from disk or download it once."""
    from datasets import load_dataset, load_from_disk

    folder = Path(raw_dir) / "arabic-generated-abstracts" / SELECTED_METHOD
    if (folder / "state.json").is_file():
        return load_from_disk(str(folder))

    folder.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_ID, split=SELECTED_METHOD)
    dataset.save_to_disk(str(folder))
    return dataset


def schema_table(dataset) -> pd.DataFrame:
    """Report source column names and types."""
    return pd.DataFrame([
        {"column": name, "dtype": str(dtype)}
        for name, dtype in dataset.features.items()
    ])


def is_valid_text(value) -> bool:
    """Detect missing, empty, and non-text records without editing them."""
    return isinstance(value, str) and bool(value.strip()) and any(
        character.isalnum() for character in value
    )


def build_labeled_dataframe(dataset) -> pd.DataFrame:
    """Create one human and four AI records from each source paper."""
    missing = set(ABSTRACT_COLUMNS) - set(dataset.column_names)
    if missing:
        raise ValueError(f"Missing abstract columns: {sorted(missing)}")

    source = dataset.to_pandas()
    parts = []
    for column, (label, generator) in ABSTRACT_COLUMNS.items():
        parts.append(pd.DataFrame({
            "generation_method": SELECTED_METHOD,
            "source_row_id": range(len(source)),
            "source_column": column,
            "generator": generator,
            "text": source[column].to_numpy(),
            "label": label,
        }))

    result = pd.concat(parts, ignore_index=True)
    result["is_valid_text"] = result["text"].map(is_valid_text)
    return result


def data_quality_tables(dataset, labeled: pd.DataFrame):
    """Count missing values, source duplicates, and repeated text."""
    source = dataset.to_pandas()
    column_rows = []
    for column in ABSTRACT_COLUMNS:
        values = source[column]
        column_rows.append({
            "column": column,
            "missing": int(values.isna().sum()),
            "empty": int(values.map(lambda v: isinstance(v, str) and v == "").sum()),
            "spaces_only": int(values.map(
                lambda v: isinstance(v, str) and bool(v) and not v.strip()
            ).sum()),
        })

    valid = labeled.loc[labeled["is_valid_text"]].copy()
    valid["fingerprint"] = valid["text"].map(text_fingerprint)
    repeats = valid.groupby("fingerprint").agg(
        occurrences=("label", "size"),
        class_count=("label", "nunique"),
    )
    repeats = repeats.loc[repeats["occurrences"] > 1]

    summary = pd.DataFrame([
        {"check": "source_papers", "count": len(source)},
        {"check": "labeled_texts", "count": len(labeled)},
        {"check": "human_texts", "count": int(labeled["label"].eq("Human").sum())},
        {"check": "ai_texts", "count": int(labeled["label"].eq("AI").sum())},
        {"check": "missing_texts", "count": int(labeled["text"].isna().sum())},
        {"check": "invalid_texts", "count": int((~labeled["is_valid_text"]).sum())},
        {"check": "duplicate_source_papers", "count": int(source.duplicated().sum())},
        {"check": "repeated_text_values", "count": len(repeats)},
        {"check": "cross_label_duplicates", "count": int((repeats["class_count"] > 1).sum())},
    ])
    return pd.DataFrame(column_rows), summary


def text_fingerprint(text):
    """Use one form for detecting repeated text across papers."""
    if not isinstance(text, str) or not text.strip():
        return None
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


class _SourceGroups:
    """Combine papers that share the same text."""

    def __init__(self, count: int):
        self.parent = list(range(count))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first: int, second: int) -> None:
        self.parent[self.find(first)] = self.find(second)


def attach_heldout_split(labeled: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign approx. 70/15/15 by paper before any feature selection."""
    from sklearn.model_selection import GroupShuffleSplit

    result = labeled.copy()
    source_ids = list(result["source_row_id"].unique())
    if len(source_ids) < 4:
        raise ValueError("At least four independent source papers are needed to split.")

    id_to_position = {source_id: position for position, source_id in enumerate(source_ids)}
    linked = _SourceGroups(len(source_ids))
    first_seen = {}
    for source_id, text in zip(result["source_row_id"], result["text"]):
        fingerprint = text_fingerprint(text)
        if fingerprint is None:
            continue
        paper = id_to_position[source_id]
        if fingerprint in first_seen:
            linked.union(paper, first_seen[fingerprint])
        else:
            first_seen[fingerprint] = paper

    groups = result["source_row_id"].map(
        lambda paper: linked.find(id_to_position[paper])
    ).to_numpy()
    if len(set(groups)) < 4:
        raise ValueError("Not enough independent source groups for a three-way split.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_index, other_index = next(splitter.split(result, groups=groups))

    second_splitter = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    validation_index, test_index = next(
        second_splitter.split(result.iloc[other_index], groups=groups[other_index])
    )

    result["split"] = ""
    result.iloc[train_index, result.columns.get_loc("split")] = "train"
    result.iloc[other_index[validation_index], result.columns.get_loc("split")] = "validation"
    result.iloc[other_index[test_index], result.columns.get_loc("split")] = "test"

    if not result.groupby("source_row_id")["split"].nunique().eq(1).all():
        raise AssertionError("Texts from one paper are in different splits.")

    fingerprints = result["text"].map(text_fingerprint)
    repeated = result.assign(fingerprint=fingerprints).dropna(subset=["fingerprint"])
    if repeated.groupby("fingerprint")["split"].nunique().gt(1).any():
        raise AssertionError("Duplicate texts are in different splits.")

    if not set(result["split"]).issubset({"train", "validation", "test"}):
        raise AssertionError("A split is missing.")
    return result


def detailed_phase1_tables(dataset, labeled: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build the same detailed quality tables used in the Phase 1 notebook."""
    source = dataset.to_pandas()
    columns = []
    for column in ABSTRACT_COLUMNS:
        values = source[column]
        columns.append({
            "generation_method": SELECTED_METHOD,
            "column_name": column,
            "null_count": int(values.isna().sum()),
            "empty_string_count": int(values.map(
                lambda v: isinstance(v, str) and v == "").sum()),
            "whitespace_only_count": int(values.map(
                lambda v: isinstance(v, str) and bool(v) and v.isspace()).sum()),
        })

    valid = labeled.loc[labeled["text"].map(
        lambda v: isinstance(v, str) and bool(v.strip()))].copy()
    duplicate_mask = valid.duplicated(subset=["text"], keep=False)
    repeated = valid.loc[duplicate_mask].groupby("text").agg(
        occurrences=("text", "size"),
        label_count=("label", "nunique"),
        labels=("label", lambda values: ", ".join(sorted(set(values)))),
        generators=("generator", lambda values: ", ".join(sorted(set(values)))),
    ).reset_index()
    def repeat_type(value):
        if value == "Human": return "Human only"
        if value == "AI": return "AI only"
        return "Human and AI"
    repeated["repeat_type"] = repeated["labels"].map(repeat_type)
    repeated["text_preview"] = repeated["text"].str.replace("\n", " ", regex=False).str[:220]
    repeated["source_text_length"] = repeated["text"].str.len()
    repeated = repeated.sort_values("occurrences", ascending=False)
    type_count = (repeated["repeat_type"].value_counts()
                  .reindex(["Human only", "AI only", "Human and AI"], fill_value=0)
                  .rename_axis("repeat_type").reset_index(name="distinct_texts"))
    conflicting = repeated.loc[repeated["label_count"] > 1]
    punctuation_only = valid.loc[valid["text"].map(
        lambda v: not any(ch.isalnum() for ch in v))].copy()

    snapshot = pd.DataFrame([
        {"check": "Null values", "count": int(sum(c["null_count"] for c in columns))},
        {"check": "Empty strings", "count": int(sum(c["empty_string_count"] for c in columns))},
        {"check": "Whitespace-only", "count": int(sum(c["whitespace_only_count"] for c in columns))},
        {"check": "Duplicate source rows", "count": int(source.duplicated().sum())},
        {"check": "Human/AI label conflicts", "count": len(conflicting)},
        {"check": "Punctuation-only records", "count": len(punctuation_only)},
    ])
    class_distribution = (labeled["label"].value_counts().rename_axis("label")
                          .reset_index(name="count"))
    class_distribution["percentage"] = (100 * class_distribution["count"] / len(labeled)).round(2)
    return {
        "phase1_detailed_missing_values": pd.DataFrame(columns),
        "phase1_source_duplicates": pd.DataFrame([{
            "generation_method": SELECTED_METHOD,
            "exact_duplicate_source_rows": int(source.duplicated().sum()),
        }]),
        "phase1_class_distribution": class_distribution,
        "phase1_repeated_full_texts": repeated,
        "phase1_repeated_text_types": type_count,
        "phase1_label_conflicts": conflicting,
        "phase1_punctuation_only": punctuation_only,
        "phase1_data_quality_snapshot": snapshot,
    }


# ---------------------------------------------------------------------------
# Phase 2: Arabic preprocessing
# ---------------------------------------------------------------------------

TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
NON_ARABIC_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0660-\u0669\u06F0-\u06F9\s]")
ARABIC_WORD_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")
SENTENCE_BREAK_RE = re.compile(r"[.!?؟]+|\n+")
STEMMER = ISRIStemmer()
STOPWORDS_FILE = "data/external/arabic_stopwords_spacy.txt"


def morph_text(text):
    """Remove tashkeel and tatweel, but keep punctuation and words."""
    if not isinstance(text, str):
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    return TASHKEEL_RE.sub("", normalized).replace("ـ", "")


def normalize_arabic(text):
    """Normalize Arabic letters for word-level analysis."""
    value = morph_text(text)
    value = re.sub(r"[إأآٱ]", "ا", value)
    value = value.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    value = NON_ARABIC_RE.sub(" ", value)
    return " ".join(value.split())


@lru_cache(maxsize=4)
def load_stopwords(path):
    """Read the Arabic stopword list and normalize its entries."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return frozenset(
        normalize_arabic(line.strip())
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    )


def arabic_tokens(text):
    """Return the Arabic words of a text."""
    return ARABIC_WORD_RE.findall(text)


def preprocess_record(text, stopword_path):
    """Keep several text views because each is used for a different task."""
    original = text if isinstance(text, str) else ""
    normalized = normalize_arabic(original)
    words = arabic_tokens(normalized)
    stopwords = load_stopwords(str(stopword_path))
    kept_words = [word for word in words if word not in stopwords]
    stems = [STEMMER.stem(word) for word in kept_words]

    return {
        "morph_text": morph_text(original),
        "normalized_text": normalized,
        "stopword_removed_text": " ".join(kept_words),
        "stemmed_text": " ".join(stems),
    }


def process_dataframe(data: pd.DataFrame, stopword_path):
    """Add processed columns without changing the original text column."""
    processed_rows = [preprocess_record(text, stopword_path) for text in data["text"]]
    processed = pd.DataFrame(processed_rows, index=data.index)
    return pd.concat([data.copy(), processed], axis=1)
