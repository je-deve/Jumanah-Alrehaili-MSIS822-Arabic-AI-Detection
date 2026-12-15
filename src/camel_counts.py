"""F48 (verbs) and F70 (first person) with CAMeL Tools 1.6.0.

CAMeL Tools runs in its own environment:  <camel python> -m src.camel_counts
"""
import csv
import gzip
import re
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "data/processed"
COLUMNS = ["record_id", "f48_verb_count", "f70_first_person_count", "first_person_examples", "not_counted"]
VOWEL_MARKS = re.compile("[\u064B-\u0652]")  # Arabic vowel marks (tashkeel)


def is_first_person(analysis):
    """True if the word refers to the writer: a 1st-person verb or pronoun, or an attached 1st-person pronoun.

    The ending "ي" meaning "my" on a noun (1s_poss) looks the same as the adjective ending "ـيّ"
    (سردي، لساني) and as names (سيدي). I count it only when the noun ends in ة, because ة turns
    into ت before the pronoun (تجربة -> تجربتي) but is dropped before the adjective ending (ثقافة -> ثقافي).
    """
    if analysis.get("pos") in ("verb", "pron") and analysis.get("per") == "1":
        return True
    enclitic = str(analysis.get("enc0", ""))
    if enclitic == "1s_poss":
        return VOWEL_MARKS.sub("", str(analysis.get("lex", ""))).endswith("ة")
    return enclitic.startswith("1")


def count_words(words):
    """Verbs, first-person words, and the words ending in "my" that I did not count."""
    verbs, first, not_counted = 0, [], []
    for word in words:
        analysis = word.analyses[0].analysis if word.analyses else {}
        if analysis.get("pos") == "verb":
            verbs += 1
        if is_first_person(analysis):
            first.append(word.word)
        elif analysis.get("enc0") == "1s_poss":
            not_counted.append(word.word)
    return verbs, len(first), "، ".join(first), "، ".join(not_counted)


def read_texts():
    """(record_id, morph_text) for every valid abstract."""
    with gzip.open(FOLDER / "phase2_preprocessed_dataset.csv.gz", "rt", encoding="utf8") as file:
        return [(row["source_row_id"] + "::" + row["source_column"], row["morph_text"])
                for row in csv.DictReader(file) if row["is_valid_text"] == "True"]


def count_texts(texts, batch_size=4):
    """Run the CAMeL BERT disambiguator and yield one row of counts per text."""
    from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
    from camel_tools.tokenizers.word import simple_word_tokenize

    model = BERTUnfactoredDisambiguator.pretrained("msa", use_gpu=False, batch_size=32)
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        tokens = [simple_word_tokenize(text) for _, text in batch]
        for (record_id, _), words in zip(batch, model.disambiguate_sentences(tokens)):
            yield [record_id, *count_words(words)]
        print(start + len(batch), "/", len(texts), flush=True)


def main():
    path = FOLDER / "camel_counts.csv"
    done = set()
    if path.exists():
        with path.open(encoding="utf8") as file:
            done = {row["record_id"] for row in csv.DictReader(file)}

    # Continue where an earlier run stopped; similar lengths together for less padding
    todo = sorted([row for row in read_texts() if row[0] not in done], key=lambda row: len(row[1]))
    with path.open("a", encoding="utf8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if file.tell() == 0:
            writer.writerow(COLUMNS)
        for row in count_texts(todo):
            writer.writerow(row)
            file.flush()


if __name__ == "__main__":
    main()
