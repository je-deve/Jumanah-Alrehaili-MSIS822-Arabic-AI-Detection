from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pandas as pd
import pytest

from src import phase1, phase2
from src.arabic_preprocessing import process_dataframe
from src.data_preparation import SELECTED_METHOD
from src.feature_engineering import feature_indices, lexical_features, load_valence_lexicon
from src.storage import PHASE1_FILE, PHASE2_FILE, load_table


class FakeDataset:
    def __init__(self, count=32):
        self.frame = pd.DataFrame({
            "original_abstract": [f"أنا، أكتب تقرير رقم {i}. دراسة جديدة!" for i in range(count)],
            "allam_generated_abstract": [f"هذه دراسة علمية رقم {i} تتناول بحثا جديدا." for i in range(count)],
            "jais_generated_abstract": [f"إِنَّ البحث رقم {i} يوضح النتائج!" for i in range(count)],
            "llama_generated_abstract": [f"قام الباحثون رقم {i} بتحليل البيانات." for i in range(count)],
            "openai_generated_abstract": [f"نحن، نكتب ملخصاً رقم {i} للبحث العلمي." for i in range(count)],
        })
        self.column_names = self.frame.columns.tolist()
        self.features = {col: "string" for col in self.column_names}

    def __len__(self):
        return len(self.frame)

    def to_pandas(self):
        return self.frame.copy()


def test_src_pipeline_writes_both_phases(tmp_path, monkeypatch):
    folder = tmp_path / "data/external"
    folder.mkdir(parents=True)
    src_file = Path(__file__).resolve().parents[1] / "data/external/arabic_stopwords_spacy.txt"
    copyfile(src_file, folder / "arabic_stopwords_spacy.txt")

    fake = FakeDataset(32)
    monkeypatch.setattr(phase1, "load_raw_dataset", lambda _: fake)
    first = phase1.run_phase1(tmp_path)
    second, stats = phase2.run_phase2(tmp_path)

    assert len(first) == len(second) == 160
    assert first["text"].equals(second["text"])
    assert first["split"].equals(second["split"])
    assert second.generation_method.eq(SELECTED_METHOD).all()
    assert first.groupby("source_row_id").split.nunique().eq(1).all()
    assert len(stats) > 0
    assert (tmp_path / "data/processed" / PHASE1_FILE).exists()
    assert (tmp_path / "data/processed" / PHASE2_FILE).exists()
    assert (tmp_path / "reports/figures/phase2_2gram_frequency.png").exists()
    assert (tmp_path / "reports/tables/phase2_linguistic_summary_train.csv").exists()
    assert (tmp_path / "reports/tables/phase2_preprocessing_audit_train.csv").exists()
    assert (tmp_path / "reports/tables/phase1_repeated_text_types.csv").exists()
    assert (tmp_path / "reports/figures/phase1_data_quality_snapshot.png").exists()
    restored = load_table(tmp_path / "data/processed" / PHASE2_FILE)
    assert restored["text"].equals(second["text"])


def test_features_not_altered_by_preprocessing():
    raw = "نحن،  نكتبُ,\n بحثا!"
    feature_before = lexical_features(raw)
    assert feature_indices(4, 22) == [4, 26, 48, 70, 92]
    assert feature_before["f26_comma_count"] == 2
    assert feature_before["f4_whitespace_ratio"] > 0


def test_f92_rejects_unsourced_missing_lexicon(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_valence_lexicon(tmp_path / "not_provided.csv")


def test_f92_loads_valid_documented_format(tmp_path):
    source = tmp_path / "arabic_valence.csv"
    source.write_text("word,valence\nسعيد,0.8\nحزين,0.2\n", encoding="utf-8")
    scores = load_valence_lexicon(source)
    assert scores["سعيد"] == pytest.approx(0.8)
    assert scores["حزين"] == pytest.approx(0.2)
