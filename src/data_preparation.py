"""Data preparation: loading, labeling, quality checks and split (Phase 1),
Arabic preprocessing (Phase 2) and feature engineering (Phase 3)."""
from __future__ import annotations

import csv
import io
import json
import math
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from nltk.stem.isri import ISRIStemmer

from .utils import PHASE2_FILE, load_table


# ---------------------------------------------------------------------------
# Phase 1: load the data, one row per abstract, quality checks, split
# ---------------------------------------------------------------------------

DATASET_ID = "KFUPM-JRCAI/arabic-generated-abstracts"
SELECTED_METHOD = "from_title_and_content"

# Dataset column -> (label, writer)
ABSTRACT_COLUMNS = {
    "original_abstract": ("Human", "human"),
    "allam_generated_abstract": ("AI", "allam"),
    "jais_generated_abstract": ("AI", "jais"),
    "llama_generated_abstract": ("AI", "llama"),
    "openai_generated_abstract": ("AI", "openai"),
}


def load_raw_dataset(raw_dir):
    """Read the dataset from data/raw. The first time, download it from Hugging Face."""
    from datasets import load_dataset, load_from_disk

    folder = Path(raw_dir) / "arabic-generated-abstracts" / SELECTED_METHOD
    if (folder / "state.json").is_file():
        return load_from_disk(str(folder))
    dataset = load_dataset(DATASET_ID, split=SELECTED_METHOD)
    dataset.save_to_disk(str(folder))
    return dataset


def schema_table(dataset):
    """Column names and types of the original dataset."""
    return pd.DataFrame({"column": list(dataset.features),
                         "dtype": [str(kind) for kind in dataset.features.values()]})


def is_valid_text(text):
    """A text is valid if it has at least one letter or digit."""
    return isinstance(text, str) and any(character.isalnum() for character in text)


def build_labeled_dataframe(dataset):
    """Five rows per paper: one per abstract, with its label and its writer."""
    papers = dataset.to_pandas()
    parts = []
    for column, (label, generator) in ABSTRACT_COLUMNS.items():
        parts.append(pd.DataFrame({
            "generation_method": SELECTED_METHOD,
            "source_row_id": range(len(papers)),
            "source_column": column,
            "generator": generator,
            "text": papers[column].to_numpy(),
            "label": label,
        }))
    data = pd.concat(parts, ignore_index=True)
    data["is_valid_text"] = data["text"].map(is_valid_text)
    return data


def quality_checks(dataset, data):
    """Count missing, empty, repeated and punctuation-only texts, and texts with both labels."""
    papers = dataset.to_pandas()
    texts = data["text"]
    is_string = texts.map(lambda text: isinstance(text, str))
    blank = is_string & texts.map(lambda text: isinstance(text, str) and not text.strip())
    punctuation_only = data.loc[is_string & ~blank & ~data["is_valid_text"]]
    repeated = data.loc[is_string & ~blank & texts.duplicated(keep=False)]
    labels_per_text = repeated.groupby("text")["label"].nunique()

    checks = pd.DataFrame([
        ("Missing texts", int(texts.isna().sum())),
        ("Empty texts", int((texts == "").sum())),
        ("Whitespace-only texts", int((blank & (texts != "")).sum())),
        ("Duplicate papers", int(papers.duplicated().sum())),
        ("Texts repeated in more than one row", int(repeated["text"].nunique())),
        ("Texts with both labels (Human and AI)", int(labels_per_text.gt(1).sum())),
        ("Punctuation-only texts", len(punctuation_only)),
    ], columns=["check", "count"])
    return checks, punctuation_only


def text_fingerprint(text):
    """The text with Unicode forms and spaces made uniform, to find identical texts."""
    if not isinstance(text, str) or not text.strip():
        return None
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def paper_groups(data):
    """One group number per row. Papers that share an identical text get the same group.

    Union-find (disjoint sets); Tarjan & van Leeuwen (1984).
    """
    papers = list(data["source_row_id"].unique())
    position = {paper: i for i, paper in enumerate(papers)}
    parent = list(range(len(papers)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_paper_with_text = {}
    for paper, text in zip(data["source_row_id"], data["text"]):
        key = text_fingerprint(text)
        if key is None:
            continue
        if key in first_paper_with_text:
            parent[find(position[paper])] = find(first_paper_with_text[key])
        else:
            first_paper_with_text[key] = position[paper]

    return data["source_row_id"].map(lambda paper: find(position[paper])).to_numpy()


def attach_heldout_split(data, seed=42):
    """Split the papers 70/15/15. All five abstracts of a paper go to the same split."""
    from sklearn.model_selection import GroupShuffleSplit

    data = data.copy()
    groups = paper_groups(data)

    # 70% of the papers for training, then the other 30% half for validation, half for test
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, rest = next(first.split(data, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    validation, test = next(second.split(rest, groups=groups[rest]))

    split = np.empty(len(data), dtype=object)
    split[train] = "train"
    split[rest[validation]] = "validation"
    split[rest[test]] = "test"
    data["split"] = split

    # Check: every paper, and every repeated text, is in one split only
    assert data.groupby("source_row_id")["split"].nunique().eq(1).all()
    assert data.groupby(data["text"].map(text_fingerprint))["split"].nunique().eq(1).all()
    return data


def split_comparison(data, seed=42):
    """Random rows vs stratified rows vs grouped by paper: how many papers leak across splits."""
    from sklearn.model_selection import train_test_split

    valid = data.loc[data["is_valid_text"]].reset_index(drop=True)
    rows = np.arange(len(valid))
    ways = {}
    for name, stratify in [("random rows", False), ("stratified rows", True)]:
        labels = valid["label"] if stratify else None
        train, rest = train_test_split(rows, test_size=0.30, random_state=seed, stratify=labels)
        rest_labels = valid["label"].iloc[rest] if stratify else None
        validation, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=rest_labels)
        split = np.empty(len(valid), dtype=object)
        split[train], split[validation], split[test] = "train", "validation", "test"
        ways[name] = split
    ways["grouped by paper (used)"] = valid["split"].to_numpy()

    keys = valid["text"].map(text_fingerprint)
    results = []
    for name, split in ways.items():
        frame = valid.assign(split=split)
        result = {"method": name}
        for part in ["train", "validation", "test"]:
            chosen = frame.loc[frame["split"] == part]
            result[f"{part}_texts"] = len(chosen)
            result[f"{part}_ai_percent"] = round(100 * (chosen["label"] == "AI").mean(), 1)
        train_papers = set(frame.loc[frame["split"] == "train", "source_row_id"])
        test_papers = frame.loc[frame["split"] == "test", "source_row_id"]
        result["papers_in_more_than_one_split"] = int(frame.groupby("source_row_id")["split"].nunique().gt(1).sum())
        result["test_texts_whose_paper_is_in_train"] = int(test_papers.isin(train_papers).sum())
        result["identical_texts_in_more_than_one_split"] = int(frame.groupby(keys)["split"].nunique().gt(1).sum())
        results.append(result)
    return pd.DataFrame(results)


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
    """Normalize Arabic letters for word-level analysis.

    The rules (one form of alef, ى -> ي, hamza seats, no tashkeel or tatweel) are the usual
    Arabic IR normalization; Larkey, Ballesteros & Connell (2002).
    """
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


# ---------------------------------------------------------------------------
# Phase 3: the five assigned features; F4 and F26 come from the original text
# ---------------------------------------------------------------------------

STUDENT_POSITION = 4
CLASS_SIZE = 22
ASSIGNED_FEATURES = {
    "f4_whitespace_ratio": 4,
    "f26_comma_count": 26,
    "f48_verb_count": 48,
    "f70_first_person_count": 70,
    "f92_emotional_valence": 92,
}
FEATURE_NAMES = list(ASSIGNED_FEATURES)
STANZA_PROCESSORS = "tokenize,mwt,pos,lemma"


def feature_indices(position=STUDENT_POSITION, class_size=CLASS_SIZE, num_features=5):
    """Apply f(k) = 22*k + 4 for k = 0,1,2,3,4."""
    return [position + class_size * k for k in range(num_features)]


def lexical_features(original_text):
    """Calculate F4 and F26 directly from the original text."""
    if not isinstance(original_text, str):
        return {"f4_whitespace_ratio": float("nan"), "f26_comma_count": float("nan")}
    chars = len(original_text)
    spaces = sum(char.isspace() for char in original_text)
    return {
        "f4_whitespace_ratio": spaces / chars if chars else float("nan"),
        "f26_comma_count": original_text.count("،") + original_text.count(","),
    }


# ---------------------------------------------------------------------------
# F92 lexicon: NRC VAD v1, Arabic translation
# ---------------------------------------------------------------------------

NRC_SOURCE_URL = "https://saifmohammad.com/WebPages/nrc-vad.html"
NRC_DOWNLOAD_URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip"
NRC_ZIP_NAME = "NRC-VAD-Lexicon.zip"
LEXICON_FILE = "arabic_valence_lexicon.csv"
LEXICON_METADATA_FILE = "valence_source_metadata.json"
NRC_SOURCE_NAME = "NRC Valence, Arousal, and Dominance Lexicon, Arabic translation (v1)"
NRC_CITATION = "Mohammad, S. M. (2018). Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words. ACL."


def load_valence_lexicon(path):
    """Read the Arabic lexicon CSV (word, valence in [0, 1])."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Arabic valence lexicon: {path}")
    lexicon = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"word", "valence"}.issubset(reader.fieldnames or []):
            raise ValueError("Lexicon CSV must contain word,valence columns.")
        for row in reader:
            word = normalize_arabic(row["word"])
            if len(arabic_tokens(word)) != 1 or len(word.split()) != 1:
                continue
            score = float(row["valence"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Valence must be a finite number between 0 and 1.")
            if word in lexicon and not math.isclose(lexicon[word], score, abs_tol=1e-5):
                raise ValueError(f"Conflicting duplicate valence scores: {word}")
            lexicon[word] = score
    if not lexicon:
        raise ValueError("Arabic valence lexicon contains no valid words.")
    return lexicon


def download_nrc_zip(destination: str | Path, url: str = NRC_DOWNLOAD_URL) -> Path:
    """Download the NRC VAD v1 ZIP once."""
    from urllib.request import Request, urlopen

    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    print("Downloading NRC VAD v1 lexicon from", url)
    request = Request(url, headers={"User-Agent": "msis822-arabic-ai-detection", "Accept": "*/*"})
    with urlopen(request, timeout=120) as response, temporary.open("wb") as file:
        while chunk := response.read(1024 * 1024):
            file.write(chunk)
    temporary.replace(destination)
    return destination


def ensure_valence_lexicon(root: str | Path) -> Path:
    """Return the local Arabic lexicon CSV, downloading and converting it if needed."""
    external = Path(root) / "data/external"
    lexicon = external / LEXICON_FILE
    if lexicon.is_file():
        return lexicon
    archive = download_nrc_zip(external / NRC_ZIP_NAME)
    convert_nrc_arabic(archive, lexicon, external / LEXICON_METADATA_FILE)
    return lexicon


def _read_source(path: Path) -> tuple[str, str]:
    """Read the Arabic NRC table from the ZIP or an extracted text file."""
    if path.suffix.lower() != ".zip":
        return path.read_text(encoding="utf-8-sig"), path.name
    with ZipFile(path) as archive:
        matches = [name for name in archive.namelist()
                   if "__macosx" not in name.lower() and "/onefileperlanguage/" in name.lower()
                   and name.lower().rsplit("/", 1)[-1] in
                   {"arabic-nrc-vad-lexicon.txt", "arabic-ar-nrc-vad-lexicon.txt"}]
        if len(matches) != 1:
            raise ValueError(
                "The ZIP should contain OneFilePerLanguage/Arabic-NRC-VAD-Lexicon.txt. "
                "Use the official NRC VAD v1 download."
            )
        with archive.open(matches[0]) as file:
            return file.read().decode("utf-8-sig"), matches[0]


def _column_positions(header: list[str]) -> tuple[int, int] | None:
    """Find the (Arabic term, valence) columns from a header row, if it is one."""
    lower = [cell.lower() for cell in header]
    valence = next((i for i, cell in enumerate(lower) if "valence" in cell), None)
    term = next((i for i, cell in enumerate(lower) if "arabic" in cell or "translat" in cell), None)
    if valence is None or term is None:
        return None
    return term, valence


def convert_nrc_arabic(source: str | Path, output: str | Path, metadata: str | Path | None = None):
    """Convert the Arabic NRC VAD v1 table to a local word,valence CSV."""
    source = Path(source).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"NRC VAD download not found: {source}")
    content, member = _read_source(source)
    table = csv.reader(io.StringIO(content), delimiter="\t")
    entries: dict[str, list[float]] = defaultdict(list)
    total = 0
    untranslatable = 0
    invalid = 0
    header_skipped = 0
    positions = None
    for row in table:
        row = [field.strip() for field in row]
        if not row or not any(row) or row[0].startswith("#"):
            continue
        if positions is None and header_skipped == 0:
            found = _column_positions(row)
            if found is not None:
                positions = found
                header_skipped += 1
                continue
        if positions is not None:
            term_at, valence_at = positions
        elif len(row) == 4:
            term_at, valence_at = 0, 1
        else:
            invalid += 1
            continue
        if len(row) <= max(term_at, valence_at):
            invalid += 1
            continue
        term, valence_string = row[term_at], row[valence_at]
        try:
            score = float(valence_string)
        except ValueError:
            invalid += 1
            continue
        total += 1
        if not math.isfinite(score) or not 0 <= score <= 1:
            invalid += 1
            continue
        if "NO TRANSLATION" in term.upper():
            untranslatable += 1
            continue
        normalized = normalize_arabic(term)
        if len(arabic_tokens(normalized)) != 1 or len(normalized.split()) != 1:
            untranslatable += 1
            continue
        entries[normalized].append(score)
    if len(entries) < 100:
        raise ValueError(
            f"Only {len(entries)} unique Arabic words found; check that the source "
            "is the official NRC VAD Arabic v1 translation file."
        )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["word", "valence"])
        for word in sorted(entries):
            writer.writerow([word, f"{sum(entries[word]) / len(entries[word]):.6f}"])
    report = {
        "source": NRC_SOURCE_NAME,
        "source_url": NRC_SOURCE_URL,
        "citation": NRC_CITATION,
        "license": "Non-commercial research/education only; NO REDISTRIBUTION",
        "source_file_name": source.name,
        "source_archive_member": member,
        "english_entries_scanned": total,
        "valid_unique_arabic_words": len(entries),
        "duplicate_translation_groups": sum(len(scores) > 1 for scores in entries.values()),
        "unusable_translations": untranslatable,
        "invalid_rows": invalid,
        "header_rows_skipped": header_skipped,
        "processing": "Arabic normalization; exclude multiwords/untranslated; average duplicate translation scores",
        "scale": "0..1; 0=most negative, 1=most positive",
        "limitation": "Automatically translated word-level lexicon; Arabic valence is not independently human-rated",
    }
    if metadata:
        p = Path(metadata)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Prepared Arabic lexicon:", output)
    print("Unique Arabic words:", len(entries))
    return report


# ---------------------------------------------------------------------------
# F48, F70, F92: Stanza morphological analysis
# ---------------------------------------------------------------------------

def load_stanza_pipeline():
    """Load the Stanza Arabic pipeline (models are downloaded on first use)."""
    try:
        import stanza
        from stanza.pipeline.core import DownloadMethod
    except ImportError as exc:
        raise RuntimeError("Install the project requirements: pip install -r requirements.txt") from exc
    return stanza.Pipeline(
        lang="ar", processors=STANZA_PROCESSORS, use_gpu=False,
        download_method=DownloadMethod.REUSE_RESOURCES, verbose=False,
    )


def _morph_features(words, lexicon):
    """Count word tags, grammatical person, and matching valence scores."""
    verb_count = 0
    first_person_count = 0
    matched_scores = []
    matched_word_count = 0
    arabic_word_count = 0
    first_person_examples = []
    for word in words:
        original = getattr(word, "text", "") or ""
        normalized = normalize_arabic(original)
        if arabic_tokens(normalized):
            arabic_word_count += 1
        upos = getattr(word, "upos", "")
        feats = set((getattr(word, "feats", None) or "").split("|"))
        if upos == "VERB":
            verb_count += 1
        # أنا/نحن are counted even when the tagger misses Person=1.
        if "Person=1" in feats or normalized in {"انا", "نحن"}:
            first_person_count += 1
            if len(first_person_examples) < 5:
                first_person_examples.append(original)
        lemma = normalize_arabic(getattr(word, "lemma", None) or original)
        lookup = [lemma, normalized] if lemma != normalized else [normalized]
        score = next((lexicon[c] for c in lookup if c in lexicon), None)
        if score is not None:
            matched_word_count += 1
            matched_scores.append(float(score))
    return {
        "f48_verb_count": verb_count,
        "f70_first_person_count": first_person_count,
        "f92_emotional_valence": float(np.mean(matched_scores)) if matched_scores else float("nan"),
        "valence_matched_tokens": matched_word_count,
        "arabic_word_count": arabic_word_count,
        "stanza_word_count": len(words),
        "first_person_examples": ", ".join(first_person_examples),
    }


def morphological_and_valence_features(original_text, nlp, lexicon):
    """F48, F70 and F92 for one text, using Stanza on the diacritic-free text."""
    if not isinstance(original_text, str) or not original_text.strip():
        return _morph_features([], lexicon)
    document = nlp(morph_text(original_text))
    words = [word for sentence in document.sentences for word in sentence.words]
    return _morph_features(words, lexicon)


def _analyse_many(texts, nlp):
    """Run Stanza on many texts at once; fall back to one call per text."""
    prepared = [morph_text(t) if isinstance(t, str) and t.strip() else "" for t in texts]
    if hasattr(nlp, "bulk_process"):
        import stanza
        todo = [i for i, t in enumerate(prepared) if t]
        documents = nlp.bulk_process([stanza.Document([], text=prepared[i]) for i in todo])
        words = [[] for _ in prepared]
        for i, document in zip(todo, documents):
            words[i] = [w for sentence in document.sentences for w in sentence.words]
        return words
    return [[w for s in nlp(t).sentences for w in s.words] if t else [] for t in prepared]


def extract_five_features(data: pd.DataFrame, nlp, lexicon):
    """Return the five features and the F92 coverage fields."""
    rows = []
    texts = data["text"].tolist()
    for text, words in zip(texts, _analyse_many(texts, nlp)):
        result = lexical_features(text)
        result.update(_morph_features(words, lexicon))
        rows.append(result)
    frame = pd.DataFrame(rows, index=data.index)
    return frame[FEATURE_NAMES].copy(), frame[[
        "valence_matched_tokens", "arabic_word_count", "stanza_word_count",
        "first_person_examples",
    ]].copy()


# ---------------------------------------------------------------------------
# Text representations: TF-IDF and five BERT models
# ---------------------------------------------------------------------------

# Five pretrained BERT models (four Arabic, one multilingual); the key is used in file names.
BERT_MODELS = {
    "arabert": "aubmindlab/bert-base-arabertv02",
    "camelbert": "CAMeL-Lab/bert-base-arabic-camelbert-msa",
    "arbert": "UBC-NLP/ARBERT",
    "arabicbert": "asafaya/bert-base-arabic",
    "xlmr": "FacebookAI/xlm-roberta-base",
}
BERT_NAMES = {"arabert": "AraBERT", "camelbert": "CAMeLBERT-MSA", "arbert": "ARBERT",
              "arabicbert": "ArabicBERT", "xlmr": "XLM-RoBERTa"}
SPLITS = ("train", "validation", "test")


def _valid_phase2_texts(root):
    """Valid Phase 2 texts with the Phase 1 split (no new split is made)."""
    source = Path(root) / "data/processed" / PHASE2_FILE
    if not source.exists():
        raise FileNotFoundError("Phase 2 output not found. Run: python -m src.pipeline --phase 2")
    data = load_table(source)
    data = data.loc[data["is_valid_text"].fillna(False).astype(bool)].copy()
    if data.groupby("source_row_id")["split"].nunique().gt(1).any():
        raise AssertionError("Paper crosses train, validation or test.")
    if data["generation_method"].nunique() != 1 or data["generation_method"].iloc[0] != "from_title_and_content":
        raise ValueError("Only from_title_and_content is used.")
    data["record_id"] = data["source_row_id"].astype(str) + "::" + data["source_column"]
    if data["record_id"].duplicated().any():
        raise AssertionError("Duplicate ID in Phase 2.")
    return data


def _save_row_ids(data, target):
    """Save the row order of each split, shared by TF-IDF and the BERT models."""
    target.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        data.loc[data.split.eq(split), ["record_id", "source_row_id", "label", "generator"]].to_csv(
            target / f"row_ids_{split}.csv", index=False)


TFIDF_SETTINGS = {"column": "normalized_text", "analyzer": "word", "ngram_range": (1, 2),
                  "max_features": 10000}


def extract_tfidf(root, min_df=2, settings=None):
    """Fit TF-IDF on training texts only, then transform validation/test.

    TF-IDF as in scikit-learn TfidfVectorizer (Pedregosa et al., 2011): smooth idf,
    sublinear tf (Salton & Buckley, 1988) and L2-normalized rows.
    """
    from scipy.sparse import save_npz
    from sklearn.feature_extraction.text import TfidfVectorizer
    import joblib

    root = Path(root)
    data = _valid_phase2_texts(root)
    target = root / "data/processed/representations"
    _save_row_ids(data, target)
    settings = settings or TFIDF_SETTINGS
    column, max_features = settings["column"], settings["max_features"]
    vectorizer = TfidfVectorizer(
        max_features=max_features, min_df=min_df, analyzer=settings["analyzer"],
        ngram_range=settings["ngram_range"], sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b", lowercase=False,
    )
    train_text = data.loc[data.split.eq("train"), column].fillna("").astype(str)
    if train_text.empty:
        raise ValueError("Empty training split.")
    train_matrix = vectorizer.fit_transform(train_text)
    save_npz(target / "tfidf_train.npz", train_matrix)
    for split in ("validation", "test"):
        matrix = vectorizer.transform(data.loc[data.split.eq(split), column].fillna("").astype(str))
        save_npz(target / f"tfidf_{split}.npz", matrix)
    joblib.dump(vectorizer, target / "tfidf_vectorizer.joblib")
    pd.DataFrame({"feature": vectorizer.get_feature_names_out()}).to_csv(
        root / "reports/tables/phase3_tfidf_vocabulary.csv", index=False)
    meta = {"description": f"TF-IDF {settings['analyzer']} {settings['ngram_range']} n-grams on {column}",
            "fit": "train only",
            "max_features": max_features, "min_df": min_df,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_rows": int(train_matrix.shape[0]), "test_not_used_for_fit": True}
    (root / "reports/tables/phase3_tfidf_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("TF-IDF done:", {split: int(data.split.eq(split).sum()) for split in SPLITS})
    return meta


def term_document_matrix(root, words=("البحث", "الضوء", "وقد", "قمنا")):
    """Term-document matrix of the training texts (word counts per source).

    Each column joins all training texts of one source (human or one generator) into one
    document; each cell is how many times the word appears in it.
    """
    data = _valid_phase2_texts(root)
    data = data.loc[data.split.eq("train")]
    columns = {}
    for source in ("human", "allam", "jais", "llama", "openai"):
        tokens = pd.Series(" ".join(data.loc[data.generator.eq(source), "normalized_text"].fillna("")).split())
        counts = tokens.value_counts()
        columns[source] = [int(counts.get(word, 0)) for word in words]
    table = pd.DataFrame(columns, index=list(words))
    table.index.name = "word"
    return table


def tfidf_calculation_tables(root, record_id="1546::jais_generated_abstract", words=("في", "الدراسة", "قمنا")):
    """The TF-IDF calculation step by step on my data: count, tf, df, idf, tf x idf, L2 norm.

    scikit-learn (sublinear_tf, smooth_idf): tf = 1 + ln(count), idf = ln((1 + N) / (1 + df)) + 1,
    then each row is divided by its L2 norm.
    """
    import joblib
    from scipy.sparse import load_npz

    root = Path(root)
    target = root / "data/processed/representations"
    vectorizer = joblib.load(target / "tfidf_vectorizer.joblib")
    matrix = load_npz(target / "tfidf_train.npz")
    rows = pd.read_csv(target / "row_ids_train.csv")
    data = _valid_phase2_texts(root)
    texts = data.loc[data.split.eq("train"), TFIDF_SETTINGS["column"]].fillna("").astype(str).tolist()
    n_docs = len(texts)
    vocabulary = vectorizer.vocabulary_
    document_frequency = np.asarray((matrix > 0).sum(axis=0)).ravel()

    idf_rows = []
    for word in words:
        column = vocabulary[word]
        df = int(document_frequency[column])
        idf_rows.append({"word": word, "documents_with_word (df)": df, "N": n_docs,
                         "idf = ln((1+N)/(1+df)) + 1": round(math.log((1 + n_docs) / (1 + df)) + 1, 3)})

    position = int(rows.index[rows["record_id"].eq(record_id)][0])
    counts = vectorizer.build_analyzer()(texts[position])
    counts = pd.Series(counts).value_counts()
    counts = counts[counts.index.isin(vocabulary)]
    table = pd.DataFrame({"term": counts.index, "count": counts.to_numpy()})
    table["tf = 1 + ln(count)"] = 1 + np.log(table["count"])
    table["df"] = [int(document_frequency[vocabulary[t]]) for t in table["term"]]
    table["idf"] = [vectorizer.idf_[vocabulary[t]] for t in table["term"]]
    table["tf x idf"] = table["tf = 1 + ln(count)"] * table["idf"]
    norm = float(np.sqrt((table["tf x idf"] ** 2).sum()))
    table["final weight = tf x idf / norm"] = table["tf x idf"] / norm
    stored = matrix[position].toarray().ravel()
    table["value in tfidf_train.npz"] = [stored[vocabulary[t]] for t in table["term"]]
    if not np.allclose(table["final weight = tf x idf / norm"], table["value in tfidf_train.npz"]):
        raise AssertionError("Hand calculation does not match the TF-IDF matrix.")
    table = table.sort_values("final weight = tf x idf / norm", ascending=False).round(3)
    summary = {"record_id": record_id, "label": rows.loc[position, "label"],
               "terms_in_text": len(table), "L2_norm": round(norm, 3),
               "vector_length": len(vocabulary)}
    return pd.DataFrame(idf_rows), table.reset_index(drop=True), summary


def tfidf_matrix_example(root, source_row_id=1546, per_text=3,
                         extra=("في", "الدراسة", "وقد", "تسلط الضوء", "قمنا")):
    """Rows of the TF-IDF matrix for the five abstracts of one training paper.

    Columns: the highest-weighted terms of each abstract plus a few common words; the values
    are read from the saved training matrix.
    """
    import joblib
    from scipy.sparse import load_npz

    target = Path(root) / "data/processed/representations"
    vectorizer = joblib.load(target / "tfidf_vectorizer.joblib")
    matrix = load_npz(target / "tfidf_train.npz").tocsr()
    rows = pd.read_csv(target / "row_ids_train.csv")
    names = vectorizer.get_feature_names_out()
    chosen = rows.index[rows["source_row_id"].eq(source_row_id)]
    if chosen.empty:
        raise ValueError("This paper is not in the training split.")
    order = {"human": 0, "allam": 1, "jais": 2, "llama": 3, "openai": 4}
    chosen = sorted(chosen, key=lambda i: order.get(rows.loc[i, "generator"], 9))
    columns = []
    for i in chosen:
        row = matrix[i].toarray().ravel()
        for j in np.argsort(row)[::-1][:per_text]:
            if names[j] not in columns:
                columns.append(names[j])
    columns += [w for w in extra if w in vectorizer.vocabulary_ and w not in columns]
    index = [vectorizer.vocabulary_[c] for c in columns]
    table = pd.DataFrame(matrix[chosen][:, index].toarray(), columns=columns,
                         index=[f"{rows.loc[i, 'generator']} ({rows.loc[i, 'label']})" for i in chosen])
    table.index.name = f"paper {source_row_id}"
    return table.round(3)


def bert_tokenization_example(root, record_id="1546::original_abstract", words=8):
    """The first words of one of my texts through each BERT tokenizer: tokens, then ids.

    Steps: split into sub-words, add the special tokens ([CLS] and [SEP]), replace each
    token by its id in the model's vocabulary.
    """
    from transformers import AutoTokenizer

    data = _valid_phase2_texts(root)
    text = " ".join(data.loc[data["record_id"].eq(record_id), "morph_text"].iloc[0].split()[:words])
    rows = []
    for name, model_id in BERT_MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        ids = tokenizer(text)["input_ids"]
        rows.append({"model": BERT_NAMES[name], "tokenizer": type(tokenizer).__name__.replace("Fast", ""),
                     "tokens": " | ".join(tokenizer.convert_ids_to_tokens(ids)),
                     "ids": " ".join(map(str, ids)), "number_of_tokens": len(ids)})
    return text, pd.DataFrame(rows)


def bert_output_name(name, pooling="mean"):
    return name if pooling == "mean" else f"{name}_{pooling}"


def extract_bert(root, name="arabert", batch_size=4, max_length=256, pooling="mean"):
    """Save the embeddings of one pretrained BERT model for each split.

    pooling="mean": average of the token vectors, ignoring padding (as in Sentence-BERT,
    Reimers & Gurevych, 2019). pooling="cls": the vector of the first ([CLS]) token
    (Devlin et al., 2019). The mean pooling lines follow the usage example in the
    Sentence-Transformers model cards on Hugging Face (UKPLab, Apache-2.0).
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the requirements: pip install -r requirements.txt") from exc
    if batch_size <= 0 or max_length <= 8:
        raise ValueError("Invalid batch size or sequence length.")
    if pooling not in ("mean", "cls"):
        raise ValueError("pooling must be 'mean' or 'cls'")
    output_name = bert_output_name(name, pooling)
    root = Path(root)
    model_id = BERT_MODELS[name]
    data = _valid_phase2_texts(root)
    target = root / "data/processed/representations"
    _save_row_ids(data, target)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    dim = int(model.config.hidden_size)
    summary = {"model": model_id, "pooling": "attention-mask mean pooling" if pooling == "mean"
               else "[CLS] token", "max_length": max_length,
               "device": "cpu", "fitted_on_labels": False, "splits": {}}
    for split in SPLITS:
        rows = data.loc[data.split.eq(split)]
        output = target / f"{output_name}_{split}.npy"
        array = np.lib.format.open_memmap(output, mode="w+", dtype="float32", shape=(len(rows), dim))
        texts = rows["morph_text"].fillna("").astype(str).tolist()
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                inputs = tokenizer(texts[start:start + batch_size], padding=True,
                                   truncation=True, max_length=max_length, return_tensors="pt")
                hidden = model(**inputs).last_hidden_state
                if pooling == "cls":
                    embedding = hidden[:, 0]
                else:
                    mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    embedding = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                array[start:start + len(embedding)] = embedding.numpy().astype("float32")
                if start % (batch_size * 50) == 0:
                    print(f"{BERT_NAMES[name]} {split}: {min(start + batch_size, len(texts))}/{len(texts)}",
                          flush=True)
        array.flush()
        summary["splits"][split] = {"rows": len(rows), "hidden_size": dim}
        print("Saved:", output)
    (root / "reports/tables").mkdir(parents=True, exist_ok=True)
    (root / f"reports/tables/phase3_{output_name}_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Written last, so a rerun skips this model only when every split is complete.
    (target / f"{output_name}_complete.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def bert_is_complete(root, name="arabert", max_length=256, pooling="mean"):
    """True when the embeddings of all splits exist and match the current Phase 2 rows."""
    target = Path(root) / "data/processed/representations"
    output_name = bert_output_name(name, pooling)
    marker = target / f"{output_name}_complete.json"
    if not marker.is_file():
        return False
    summary = json.loads(marker.read_text(encoding="utf-8"))
    if summary.get("model") != BERT_MODELS[name] or summary.get("max_length") != max_length:
        return False
    data = _valid_phase2_texts(root)
    for split in SPLITS:
        path = target / f"{output_name}_{split}.npy"
        if not path.is_file() or np.load(path, mmap_mode="r").shape[0] != int(data.split.eq(split).sum()):
            return False
    return True
