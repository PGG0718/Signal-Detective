import numpy as np
from core.models import SignalData
from core.pipeline import AnalysisPipeline
from signal_generator.rc_circuit import rc_charging,rc_discharging

def test_rc_models():
 t=np.array([0.,1.]); assert rc_charging(t,1,1)[0]==0; assert rc_discharging(t,1,1)[0]==1

def test_pipeline_with_reference():
 t=np.linspace(0,2,201); ref=rc_charging(t,1000,.001); x=ref+.01*np.sin(2*np.pi*30*t); s=SignalData(t,x,ref,"rc_circuit","V","s")
 result=AnalysisPipeline().analyze(s,{"moving_average":{"window_size":5},"median":{"window_size":5},"low_pass":{"cutoff_frequency":5}})
 assert result["recommendation"]["recommended"] is not None
