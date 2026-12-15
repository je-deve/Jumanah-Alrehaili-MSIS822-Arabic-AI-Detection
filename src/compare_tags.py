"""Count verbs and first-person words in the same training excerpts."""
import csv
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root / "data/external/morphology_examples.csv").open(encoding="utf8") as f:
    examples = list(csv.DictReader(f))


def stanza_counts(text):
    from src.data_preparation import _morph_features
    words = [w for s in nlp(text).sentences for w in s.words]
    counts = _morph_features(words, {})
    return counts["f48_verb_count"], counts["f70_first_person_count"]


def camel_counts(text):
    from src.camel_counts import count_words
    from camel_tools.tokenizers.word import simple_word_tokenize
    words = nlp.disambiguate(simple_word_tokenize(text))
    return count_words(words)[:2]


if __name__ == "__main__":
    tool = sys.argv[1]
    if tool == "stanza":
        from src.data_preparation import load_stanza_pipeline
        nlp = load_stanza_pipeline()
    elif tool == "mle":
        from camel_tools.disambig.mle import MLEDisambiguator
        nlp = MLEDisambiguator.pretrained("calima-msa-r13")
    elif tool == "bert":
        from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
        nlp = BERTUnfactoredDisambiguator.pretrained("msa", use_gpu=False)
    else:
        raise ValueError("Choose stanza, mle or bert")
    count = stanza_counts if tool == "stanza" else camel_counts
    with (root / f"reports/tables/counts_{tool}.csv").open("w", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source_row_id", "generator", "F48", "F70"])
        for row in examples:
            writer.writerow([row["source_row_id"], row["generator"], *count(row["text"])])
