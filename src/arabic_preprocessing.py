"""Arabic text preprocessing for Phase 2."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd
from nltk.stem.isri import ISRIStemmer

TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
NON_ARABIC_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0660-\u0669\u06F0-\u06F9\s]")
ARABIC_WORD_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]+")
SENTENCE_BREAK_RE = re.compile(r"[.!?؟]+|\n+")
STEMMER = ISRIStemmer()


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
