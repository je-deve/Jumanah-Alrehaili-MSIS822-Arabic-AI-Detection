"""Feature engineering (Phase 3): the five assigned stylometric features,
the NRC valence lexicon, and the TF-IDF / AraBERT text representations."""
from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data_preparation import arabic_tokens, morph_text, normalize_arabic
from .utils import PHASE2_FILE, load_table


# ---------------------------------------------------------------------------
# Assigned features and F4, F26 (from the original text)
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
    """Read a sourced Arabic lexicon with word,valence values in [0,1]."""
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
    """Download the official NRC VAD v1 ZIP once (kept locally, not in Git)."""
    from urllib.request import Request, urlopen

    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    print("Downloading NRC VAD v1 lexicon from", url)
    # The NRC server answers 406 to Python's default User-Agent, so name the client.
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
    """Read the Arabic table from the official downloaded ZIP or extracted file."""
    if path.suffix.lower() != ".zip":
        return path.read_text(encoding="utf-8-sig"), path.name
    with ZipFile(path) as archive:
        # The official v1 ZIP names it OneFilePerLanguage/Arabic-NRC-VAD-Lexicon.txt
        # (older copies used Arabic-ar-NRC-VAD-Lexicon.txt). Skip macOS "__MACOSX" copies.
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
    """Convert the Arabic v1 NRC VAD table to word,valence (no re-distribution)."""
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
    positions = None  # (term column, valence column), taken from the header row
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
        elif len(row) == 4:  # Arabic-only file without header: term, V, A, D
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
    """Load the Arabic tokenizer, clitic splitter (mwt), POS/morphology and lemma models.

    The models are downloaded automatically on first use (to ~/stanza_resources).
    """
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
        # Count a token once. Person=1 also covers inflected verb forms.
        # Explicit أنا/نحن are kept if the tagger did not return Person=1.
        if "Person=1" in feats or normalized in {"انا", "نحن"}:
            first_person_count += 1
            if len(first_person_examples) < 5:
                first_person_examples.append(original)
        lemma = normalize_arabic(getattr(word, "lemma", None) or original)
        # Match the lemma first, then the original word, without using a stem.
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
    """Apply Stanza to text with diacritics removed, not ISRI stemming."""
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
    """Return the five numerical features and separate quality fields."""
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
# Text representations: TF-IDF and AraBERT
# ---------------------------------------------------------------------------

ARABERT_MODEL_ID = "aubmindlab/bert-base-arabertv02"
SPLITS = ("train", "validation", "test")
ARABERT_DONE = "arabert_complete.json"


def _valid_phase2_texts(root):
    """Valid Phase 2 texts with the Phase 1 split (no new split is made)."""
    source = Path(root) / "data/processed" / PHASE2_FILE
    if not source.exists():
        raise FileNotFoundError("Phase 2 output not found. Run: python -m src.main --phase 2")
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
    """Save the row order of each split, shared by TF-IDF and AraBERT."""
    target.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        data.loc[data.split.eq(split), ["record_id", "source_row_id", "label", "generator"]].to_csv(
            target / f"row_ids_{split}.csv", index=False)


def extract_tfidf(root, max_features=10000, min_df=2):
    """Fit TF-IDF on training texts only, then transform validation/test."""
    from scipy.sparse import save_npz
    from sklearn.feature_extraction.text import TfidfVectorizer
    import joblib

    root = Path(root)
    data = _valid_phase2_texts(root)
    target = root / "data/processed/representations"
    _save_row_ids(data, target)
    vectorizer = TfidfVectorizer(
        max_features=max_features, min_df=min_df,
        ngram_range=(1, 2), sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b", lowercase=False,
    )
    train_text = data.loc[data.split.eq("train"), "stemmed_text"].fillna("").astype(str)
    if train_text.empty:
        raise ValueError("Empty training split.")
    train_matrix = vectorizer.fit_transform(train_text)
    save_npz(target / "tfidf_train.npz", train_matrix)
    for split in ("validation", "test"):
        matrix = vectorizer.transform(data.loc[data.split.eq(split), "stemmed_text"].fillna("").astype(str))
        save_npz(target / f"tfidf_{split}.npz", matrix)
    joblib.dump(vectorizer, target / "tfidf_vectorizer.joblib")
    pd.DataFrame({"feature": vectorizer.get_feature_names_out()}).to_csv(
        root / "reports/tables/phase3_tfidf_vocabulary.csv", index=False)
    meta = {"description": "TF-IDF unigram/bigram on ISRI-stemmed text", "fit": "train only",
            "max_features": max_features, "min_df": min_df,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_rows": int(train_matrix.shape[0]), "test_not_used_for_fit": True}
    (root / "reports/tables/phase3_tfidf_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("TF-IDF done:", {split: int(data.split.eq(split).sum()) for split in SPLITS})
    return meta


def extract_arabert(root, model_id=ARABERT_MODEL_ID, batch_size=4, max_length=256):
    """Extract fixed mean-pooled AraBERT embeddings without label fitting."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
    except ImportError as exc:
        raise RuntimeError("Install the requirements: pip install -r requirements.txt") from exc
    root = Path(root)
    data = _valid_phase2_texts(root)
    target = root / "data/processed/representations"
    _save_row_ids(data, target)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval()
    # Runs on CPU (no CUDA or Metal needed).
    device = torch.device("cpu")
    model.to(device)
    dim = int(model.config.hidden_size)
    if batch_size <= 0 or max_length <= 8:
        raise ValueError("Invalid batch size or sequence length.")
    summary = {"model": model_id, "pooling": "attention-mask mean pooling", "max_length": max_length,
               "device": "cpu", "fitted_on_labels": False, "splits": {}}
    for split in SPLITS:
        rows = data.loc[data.split.eq(split)].copy()
        output = target / f"arabert_{split}.npy"
        array = np.lib.format.open_memmap(output, mode="w+", dtype="float32", shape=(len(rows), dim))
        texts = rows["morph_text"].fillna("").astype(str).tolist()
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                inputs = tokenizer(texts[start:start + batch_size], padding=True,
                                   truncation=True, max_length=max_length, return_tensors="pt")
                hidden = model(**{k: v.to(device) for k, v in inputs.items()}).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                array[start:start + len(emb)] = emb.cpu().numpy().astype("float32")
                if start % max(batch_size * 50, 1) == 0:
                    print(f"AraBERT {split}: {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
        array.flush()
        summary["splits"][split] = {"rows": len(rows), "hidden_size": dim}
        print("Saved:", output)
    (root / "reports/tables").mkdir(parents=True, exist_ok=True)
    (root / "reports/tables/phase3_arabert_info.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Marker written last: a rerun can skip AraBERT only when every split finished.
    (target / ARABERT_DONE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def arabert_is_complete(root, model_id=ARABERT_MODEL_ID, max_length=256):
    """True when embeddings for all splits exist and match the current Phase 2 rows."""
    target = Path(root) / "data/processed/representations"
    marker = target / ARABERT_DONE
    if not marker.is_file():
        return False
    summary = json.loads(marker.read_text(encoding="utf-8"))
    if summary.get("model") != model_id or summary.get("max_length") != max_length:
        return False
    data = _valid_phase2_texts(root)
    for split in SPLITS:
        path = target / f"arabert_{split}.npy"
        expected = int(data.split.eq(split).sum())
        if not path.is_file() or np.load(path, mmap_mode="r").shape[0] != expected:
            return False
    return True
