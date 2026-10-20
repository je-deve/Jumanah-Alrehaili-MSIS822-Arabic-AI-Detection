from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from src.storage import save_table, load_table
from src.feature_engineering import lexical_features

def test_round_trip_preserves_raw_text_whitespace_and_commas(tmp_path):
    texts=['إِنَّنَا،  نكتب!\n', 'NA', 'NULL', '،,  ', '', None, 'null', '1.2']
    df=pd.DataFrame({'source_row_id':list(range(len(texts))),
       'text':texts,'label':['Human']*len(texts),'is_valid_text':[True]*5+[False]*3})
    file=tmp_path/'phase1_labeled_dataset.csv.gz'
    save_table(df,file)
    reloaded=load_table(file)
    assert df['source_row_id'].equals(reloaded['source_row_id'])
    assert df['label'].equals(reloaded['label'])
    assert df['is_valid_text'].equals(reloaded['is_valid_text'])
    for a,b in zip(df.text,reloaded.text):
        if isinstance(a,str):
            assert a == b
            original,restored=lexical_features(a),lexical_features(b)
            for key in original:
                assert original[key] == restored[key] or (pd.isna(original[key]) and pd.isna(restored[key]))
        else:
            assert pd.isna(a) and pd.isna(b)

def test_save_compressed_gzip_magic(tmp_path):
    path=tmp_path/'data.csv.gz'
    save_table(pd.DataFrame({'source_row_id':[0], 'text':['أهلًا،'] }), path)
    assert path.read_bytes()[:2] == b'\x1f\x8b'


def test_two_saves_do_not_share_temporary_file(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from pandas import DataFrame

    barrier = Barrier(2)
    original_to_csv = DataFrame.to_csv

    def synchronized_to_csv(self, *args, **kwargs):
        result = original_to_csv(self, *args, **kwargs)
        barrier.wait(timeout=10)
        return result

    monkeypatch.setattr(DataFrame, 'to_csv', synchronized_to_csv)
    target = tmp_path / 'phase2_preprocessed_dataset.csv.gz'
    def worker(text):
        save_table(pd.DataFrame({'source_row_id':[1], 'text':[text]}), target)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, ['أكتب،', 'نكتب،']))

    assert load_table(target)['text'].iloc[0] in {'أكتب،', 'نكتب،'}
