"""Diagnostic only. Run each backend in its own environment, e.g.
python -m src.morphology_check stanza
python -m src.morphology_check camel
python -m src.morphology_check combo
"""
import argparse
import csv
from importlib.metadata import version
from pathlib import Path

TEXT = "زار علي لبنان أحيانا، وكان الباحث هنا قد درس معنا. قمنا بدراسة شعر سنا ودينا ومنى. كتابي الثاني يعني الكثير لي. إننا نقدم في ورقتنا بيانا وإمكانا. درست الطالبة المنهج. أنا أرى أن عمان وأسوان مدن. توصلنا إلى نتائج. نحاول من خلال هذا المقال. منهج فني وفقهي ولساني في بني أمية وبوركينا فاسو. وجهتي نظر."
COMBO_ID = "clarin-pl/combo-nlp-xlm-roberta-base-arabic-padt-ud2.17"


def stanza_tags():
    from src.data_preparation import load_stanza_pipeline, morph_text, normalize_arabic
    doc = load_stanza_pipeline()(morph_text(TEXT))
    for sentence in doc.sentences:
        for token in sentence.tokens:
            tags = token.words
            first = any("Person=1" in (w.feats or "").split("|")
                        or normalize_arabic(w.text) in {"انا", "نحن"} for w in tags)
            yield token.text, "+".join(w.upos for w in tags), first


def camel_tags(bert):
    from camel_tools.tokenizers.word import simple_word_tokenize
    from camel_tools.disambig.mle import MLEDisambiguator
    from camel_tools.disambig.bert import BERTUnfactoredDisambiguator
    model = (BERTUnfactoredDisambiguator.pretrained("msa") if bert
             else MLEDisambiguator.pretrained("calima-msa-r13"))
    for token in model.disambiguate(simple_word_tokenize(TEXT)):
        a = token.analyses[0].analysis if token.analyses else {}
        first = a.get("pos") in {"pron", "verb"} and a.get("per") == "1"
        attached = any(str(a.get(k, "")).startswith("1") for k in ("enc0", "enc1", "enc2"))
        yield token.word, a.get("pos", "unknown"), first or attached


def combo_tags():
    from combo.api import COMBO
    model = COMBO.from_pretrained(COMBO_ID, device="cpu")
    for sentence in model(TEXT):
        for word in sentence:
            yield word.form, word.upos, word.feats.get("Person") == "1"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["stanza", "camel", "combo"])
    backend = parser.parse_args().backend
    package, runs = {
        "stanza": ("stanza", {"Stanza": stanza_tags}),
        "camel": ("camel-tools", {"MLE": lambda: camel_tags(False), "BERT": lambda: camel_tags(True)}),
        "combo": ("combo-nlp", {"COMBO": combo_tags}),
    }[backend]
    rows = [(name, version(package), i, token, pos, int(first))
            for name, tag in runs.items() for i, (token, pos, first) in enumerate(tag(), 1)]
    if not rows:
        raise ValueError("No tagger output")
    path = Path(__file__).resolve().parents[1] / f"reports/tables/morphology_{backend}.csv"
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["tagger", "version", "position", "token", "pos", "first_person"])
        writer.writerows(rows)
    print(path)
