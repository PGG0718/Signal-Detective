"""Explicit preprocessing; input objects are never mutated."""
import numpy as np
from core.models import SignalData,PreprocessingRecord
class DataPreprocessor:
    @staticmethod
    def _check(s):
        if s.time.ndim!=1 or s.values.ndim!=1 or s.time.size!=s.values.size: raise ValueError("Aligned one-dimensional time and values are required.")
        if s.reference is not None and (s.reference.ndim!=1 or s.reference.size!=s.values.size): raise ValueError("Reference must align with values.")
    def _result(self,s,t,v,r,op,params,desc):
        rec=PreprocessingRecord(op,params,desc)
        return SignalData(t,v,r,s.experiment_type,s.signal_unit,s.time_unit,s.metadata,s.preprocessing_history+(rec,))
    def remove_non_finite(self,s):
        self._check(s); t=s.time.astype(float); v=s.values.astype(float); mask=np.isfinite(t)&np.isfinite(v); r=None
        if s.reference is not None: r=s.reference.astype(float); mask &= np.isfinite(r)
        n=int(mask.size-mask.sum()); return self._result(s,t[mask],v[mask],None if r is None else r[mask],"remove_non_finite",{"removed_samples":n},f"Removed {n} invalid rows.")
    def interpolate_missing_values(self,s):
        self._check(s); t=s.time.astype(float)
        if not np.all(np.isfinite(t)) or np.any(np.diff(t)<=0): raise ValueError("Interpolation requires finite, strictly increasing time.")
        def interp(a,name):
            x=a.astype(float); good=np.isfinite(x)
            if not good.any(): raise ValueError(f"{name} has no finite values to interpolate.")
            return np.interp(t,t[good],x[good])
        v=interp(s.values,"values"); r=None if s.reference is None else interp(s.reference,"reference")
        n=int((~np.isfinite(s.values.astype(float))).sum())+(0 if s.reference is None else int((~np.isfinite(s.reference.astype(float))).sum()))
        return self._result(s,t,v,r,"interpolate_missing_values",{"interpolated_values":n,"method":"linear"},f"Interpolated {n} invalid values.")
    def resample_uniform(self,s, sample_count=None):
        self._check(s); t=s.time.astype(float); v=s.values.astype(float)
        if not np.all(np.isfinite(t)) or np.any(np.diff(t)<=0): raise ValueError("Resampling requires finite, strictly increasing time.")
        n=int(sample_count or len(t))
        if n<2: raise ValueError("sample_count must be at least 2.")
        new_t=np.linspace(t[0],t[-1],n); new_v=np.interp(new_t,t,v); new_r=None if s.reference is None else np.interp(new_t,t,s.reference.astype(float))
        return self._result(s,new_t,new_v,new_r,"resample_uniform",{"sample_count":n},"Resampled onto a uniform time grid.")
