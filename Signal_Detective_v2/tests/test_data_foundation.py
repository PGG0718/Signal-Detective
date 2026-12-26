import numpy as np
from core.models import SignalData
from data_input.preprocessor import DataPreprocessor
from data_input.validator import DataValidator

def test_variable_length_and_uniform_sampling_rate():
 s=SignalData(np.arange(1000)*.01,np.zeros(1000)); assert s.sample_count==1000 and s.sampling_rate==100; assert DataValidator().validate(s).is_valid

def test_irregular_sampling_warning():
 s=SignalData([0,.1,.25],[1,2,3]); r=DataValidator().validate(s); assert r.is_valid and any(i.code=="irregular_sampling" for i in r.warnings)

def test_mismatched_lengths_reported():
 s=SignalData([0,1],[1]); r=DataValidator().validate(s); assert not r.is_valid and s.values.size==1

def test_preprocessing_non_destructive():
 s=SignalData([0,1,2],[1,np.nan,3]); out=DataPreprocessor().interpolate_missing_values(s); assert np.isnan(s.values[1]) and out.values[1]==2 and len(out.preprocessing_history)==1

def test_resample_uniform():
 s=SignalData([0,.2,.5],[0,2,5]); out=DataPreprocessor().resample_uniform(s,6); assert len(out.time)==6 and out.sampling_rate is not None
