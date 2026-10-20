import math
import pandas as pd
from src.arabic_preprocessing import normalize_arabic,morph_text,preprocess_record
from src.feature_engineering import lexical_features,feature_indices,extract_five_features
from src.data_preparation import attach_heldout_split,build_labeled_dataframe

def test_feature_formula():assert feature_indices(4,22)==[4,26,48,70,92]
def test_raw_whitespace_and_punctuation():
    raw='أنا، نكتب,\n  اليوم!'
    got=lexical_features(raw)
    assert got['f26_comma_count']==2
    assert got['f4_whitespace_ratio']==sum(c.isspace() for c in raw)/len(raw)

def test_normalization_does_not_change_original():
    raw='إِنَّنَا، نكتبُ   بحثًا!'
    p=preprocess_record(raw,'data/external/arabic_stopwords_spacy.txt')
    assert '،' in p['morph_text']
    assert '،' not in p['normalized_text']
    assert p['normalized_text'].startswith('اننا')
    assert lexical_features(raw)['f26_comma_count']==1
    assert isinstance(p['stemmed_text'],str)

def test_split_keeps_source_and_duplicate_texts_together():
    rows=[]
    for i in range(100):
        text='same abstract' if i in (2,80) else f'original text unique {i}'
        for l in range(5):
            rows.append({'source_row_id':i,'text':text if l==0 else f'ai text unique {i} model {l}',
                         'label':'Human' if l==0 else 'AI'})
    out=attach_heldout_split(pd.DataFrame(rows))
    assert out.groupby('source_row_id').split.nunique().max()==1
    assert out.loc[out.source_row_id==2,'split'].iloc[0]==out.loc[out.source_row_id==80,'split'].iloc[0]
    assert set(out.split)=={'train','validation','test'}

class StubWord:
    def __init__(self,text,upos,feats,lemma=None):
        self.text=text;self.upos=upos;self.feats=feats;self.lemma=lemma or text
class StubDoc:
    def __init__(self):
        self.sentences=[type('Sent',(),{'words':[
            StubWord('أكتب','VERB','Person=1','أكتب'),
            StubWord('جيد','ADJ',None,'جيد'),
            StubWord('أنا','PRON','Person=1','أنا'),
        ]})()]

def test_five_feature_schema_using_mocked_morphology():
    df=pd.DataFrame({'text':['أنا، أكتب جيد!']})
    features,diag=extract_five_features(df,lambda text:StubDoc(),{'جيد':.8})
    assert features.columns.tolist()==['f4_whitespace_ratio','f26_comma_count','f48_verb_count','f70_first_person_count','f92_emotional_valence']
    assert features['f26_comma_count'].iloc[0]==1
    assert features['f48_verb_count'].iloc[0]==1
    assert features['f70_first_person_count'].iloc[0]==2
    assert features['f92_emotional_valence'].iloc[0]==.8
    assert diag['valence_matched_tokens'].iloc[0]==1


def test_phase1_labeled_records_mark_invalid_without_deleting():
    class FakeDataset:
        column_names=['original_abstract','allam_generated_abstract','jais_generated_abstract',
                      'llama_generated_abstract','openai_generated_abstract']
        def to_pandas(self):
            return pd.DataFrame({name:[' نص عربي','  '] for name in self.column_names})
    out=build_labeled_dataframe(FakeDataset())
    assert len(out)==10
    assert out['is_valid_text'].sum()==5
    assert out.loc[out.source_row_id.eq(1),'is_valid_text'].sum()==0
