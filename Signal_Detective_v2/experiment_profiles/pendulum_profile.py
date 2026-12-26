import numpy as np
from core.plugins import Param
from experiment_profiles.base_profile import BaseExperimentProfile
from signal_generator.pendulum import damped_pendulum
class PendulumProfile(BaseExperimentProfile):
    name="pendulum"; label="감쇠 진자 (작은 각)"; unit="rad"; order=3
    parameters=(Param("amplitude","진폭 (rad)",0.3),Param("frequency_hz","진동수 (Hz)",1.0,0.001,is_frequency=True),
                Param("damping","감쇠 계수 (1/s)",0.2,0.0),Param("phase","초기 위상 (rad)",0.0),Param("offset","중심값 (rad)",0.0))
    def reference(self,time,parameters): return damped_pendulum(time,**parameters)
    def metrics(self,time,values):
        t=np.asarray(time,float); y=np.asarray(values,float)
        if len(t)<3:return {"sample_count":len(y)}
        centered=y-np.mean(y); peaks=np.flatnonzero((centered[1:-1]>centered[:-2])&(centered[1:-1]>=centered[2:]))+1
        periods=np.diff(t[peaks]) if len(peaks)>1 else np.array([])
        return {"sample_count":len(y),"estimated_period":float(np.median(periods)) if len(periods) else None,"amplitude_range":float(np.ptp(y))}

    def fit_bounds(self,time,values):
        span=max(float(np.ptp(values)),1e-3); nyquist=0.5/float(np.median(np.diff(time)))
        return {"amplitude":(0.0,2*span),"frequency_hz":(1.0/float(time[-1]),min(10.0,0.9*nyquist)),
                "damping":(0.0,3.0),"phase":(-2*np.pi,2*np.pi),"offset":(float(values.min()),float(values.max())+1e-9)}
    def starts(self,time,values):
        y=values-np.mean(values); n=8*len(y)
        power=np.abs(np.fft.rfft(y,n)); f=np.fft.rfftfreq(n,float(np.median(np.diff(time))))
        band=(f>=1.0/time[-1])&(f<=10); peak=float(f[band][np.argmax(power[band])])
        return [{"amplitude":float(np.ptp(values))/2,"frequency_hz":peak,"damping":0.1,
                 "phase":phase,"offset":float(np.mean(values))} for phase in (0.0,np.pi/2,np.pi,-np.pi/2)]
    def plausible(self,params,time):
        return params["frequency_hz"]*time[-1]>=2 and params["amplitude"]>0
    def describe(self,params):
        return {"진동수 (Hz)":params["frequency_hz"],"감쇠 계수 (1/s)":params["damping"],"진폭":params["amplitude"]}
