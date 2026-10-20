"""Extract the assigned features: F4, F26, F48, F70, and F92."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .arabic_preprocessing import arabic_tokens, morph_text, normalize_arabic
from .storage import PHASE2_FILE, PHASE3_FILE, load_table, save_table
from .utils import find_project_root

STUDENT_POSITION = 4
CLASS_SIZE = 22
ASSIGNED_FEATURES = {
    "f4_whitespace_ratio": 4,
    "f26_comma_count": 26,
    "f48_verb_count": 48,
    "f70_first_person_count": 70,
    "f92_emotional_valence": 92,
}


def feature_indices(position=STUDENT_POSITION, class_size=CLASS_SIZE, num_features=5):
    """Use f(k) = class_size * k + position, for k = 0 ... 4."""
    return [position + class_size * k for k in range(num_features)]


def lexical_features(original_text):
    """F4 and F26 use the original text before preprocessing."""
    if not isinstance(original_text, str):
        return {"f4_whitespace_ratio": float("nan"), "f26_comma_count": float("nan")}

    length = len(original_text)
    whitespace = sum(character.isspace() for character in original_text)
    return {
        "f4_whitespace_ratio": whitespace / length if length else float("nan"),
        "f26_comma_count": original_text.count("،") + original_text.count(","),
    }


def load_valence_lexicon(path):
    """Read a sourced Arabic lexicon with word,valence columns in [0, 1]."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("F92 requires an Arabic valence lexicon: " + str(path))

    lexicon = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"word", "valence"}.issubset(reader.fieldnames or []):
            raise ValueError("The lexicon needs word,valence columns.")
        for row in reader:
            word = normalize_arabic(row["word"])
            if len(word.split()) != 1:
                continue
            score = float(row["valence"])
            if not math.isfinite(score) or not (0 <= score <= 1):
                raise ValueError("Valence scores must be finite values between 0 and 1.")
            if word:
                lexicon[word] = score

    if not lexicon:
        raise ValueError("The Arabic valence lexicon is empty.")
    return lexicon


def morphological_and_valence_features(original_text, nlp, lexicon):
    """Calculate verbs, first-person markers, and emotional valence."""
    # Morphology still needs function words and punctuation.
    document = nlp(morph_text(original_text))
    words = [word for sentence in document.sentences for word in sentence.words]

    verbs = sum(word.upos == "VERB" for word in words)
    first_person = sum(
        "Person=1" in (word.feats or "").split("|") for word in words
    )

    matched_scores = []
    for word in words:
        lemma = normalize_arabic(word.lemma or word.text)
        for token in arabic_tokens(lemma):
            if token in lexicon:
                matched_scores.append(lexicon[token])

    return {
        "f48_verb_count": verbs,
        "f70_first_person_count": first_person,
        "f92_emotional_valence": (
            float(np.mean(matched_scores)) if matched_scores else float("nan")
        ),
        "valence_matched_tokens": len(matched_scores),
        "stanza_word_count": len(words),
    }


def load_stanza_pipeline():
    """Load the Arabic POS, morphology, and lemmatization pipeline."""
    try:
        import stanza
    except ImportError as error:
        raise RuntimeError("Install: python -m pip install -r requirements-phase3.txt") from error

    try:
        return stanza.Pipeline(
            lang="ar", processors="tokenize,pos,lemma",
            use_gpu=False, download_method=None, verbose=False,
        )
    except Exception as error:
        raise RuntimeError(
            "Download the Arabic model first: "
            'python -c "import stanza; stanza.download(\'ar\', processors=\'tokenize,pos,lemma\')"'
        ) from error


def extract_five_features(data, nlp, lexicon):
    """Return exactly five feature columns and separate coverage statistics."""
    rows = []
    for original_text in data["text"]:
        features = lexical_features(original_text)
        features.update(morphological_and_valence_features(original_text, nlp, lexicon))
        rows.append(features)

    result = pd.DataFrame(rows, index=data.index)
    return (
        result[list(ASSIGNED_FEATURES)],
        result[["valence_matched_tokens", "stanza_word_count"]],
    )


def run_assigned_feature_extraction(root, lexicon_path=None):
    """Run the five features on valid texts once Phase 3 resources are ready."""
    root = Path(root)
    phase2_file = root / "data/processed" / PHASE2_FILE
    if not phase2_file.exists():
        raise FileNotFoundError("Run Phase 2 first: python -m src.phase2")

    lexicon_path = lexicon_path or root / "data/external/arabic_valence_lexicon.csv"
    lexicon = load_valence_lexicon(lexicon_path)
    nlp = load_stanza_pipeline()
    data = load_table(phase2_file)
    valid = data.loc[data["is_valid_text"]].copy()
    features, coverage = extract_five_features(valid, nlp, lexicon)

    # Check F4 and F26 again against the saved Phase 2 values.
    if not np.allclose(
        features["f4_whitespace_ratio"].to_numpy(),
        valid["f4_whitespace_ratio"].to_numpy(),
        equal_nan=True, rtol=1e-12, atol=1e-12,
    ):
        raise AssertionError("F4 changed between Phase 2 and Phase 3.")
    if not features["f26_comma_count"].equals(valid["f26_comma_count"]):
        raise AssertionError("F26 changed between Phase 2 and Phase 3.")

    features.insert(0, "source_row_id", valid["source_row_id"].to_numpy())
    features.insert(1, "split", valid["split"].to_numpy())
    features.insert(2, "label", valid["label"].to_numpy())
    output = root / "data/processed" / PHASE3_FILE
    save_table(features, output)

    table_folder = root / "reports/tables"
    table_folder.mkdir(parents=True, exist_ok=True)
    coverage.assign(split=valid["split"].to_numpy()).to_csv(
        table_folder / "phase3_valence_coverage.csv", index=False,
    )
    print("Saved:", output)
    print("Feature columns:", list(ASSIGNED_FEATURES))
    return features


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract the assigned features")
    parser.add_argument("--valence-lexicon", required=True)
    options = parser.parse_args()
    run_assigned_feature_extraction(find_project_root(), options.valence_lexicon)
