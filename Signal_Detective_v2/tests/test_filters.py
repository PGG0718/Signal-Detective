import numpy as np
from filters.moving_average import moving_average
from filters.median import median_filter
from filters.low_pass import low_pass_filter
from filters.notch import notch_filter

def test_smoothing_filters_preserve_length():
 x=np.array([0.,1.,100.,1.,0.]); assert len(moving_average(x,3))==len(x); assert len(median_filter(x,3))==len(x)
def test_low_pass_reduces_high_frequency_component():
 fs=1000; t=np.arange(1000)/fs; x=np.sin(2*np.pi*5*t)+.5*np.sin(2*np.pi*200*t); y=low_pass_filter(x,fs,20); assert np.std(y)<np.std(x)
def test_notch_runs_and_preserves_length():
 x=np.sin(2*np.pi*50*np.arange(1000)/1000); y=notch_filter(x,1000,50); assert len(y)==len(x) and np.std(y)<np.std(x)
