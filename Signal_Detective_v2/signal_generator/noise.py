"""Reproducible noise generators."""
import numpy as np

def gaussian_noise(n,std=0.05,mean=0.0,rng=None):
    if n<0 or std<0: raise ValueError("n and std must be non-negative.")
    return (rng or np.random.default_rng()).normal(mean,std,n)
def impulse_noise(n,probability=0.01,amplitude=1.0,rng=None):
    if n<0 or not 0<=probability<=1 or amplitude<0: raise ValueError("Invalid impulse noise parameters.")
    g=rng or np.random.default_rng(); out=np.zeros(n); mask=g.random(n)<probability; out[mask]=g.choice([-amplitude,amplitude],mask.sum()); return out
def periodic_noise(n,frequency_hz,sampling_rate,amplitude=0.05,phase=0.0):
    if frequency_hz<0 or sampling_rate<=0: raise ValueError("Invalid frequency or sampling rate.")
    t=np.arange(n)/sampling_rate; return amplitude*np.sin(2*np.pi*frequency_hz*t+phase)
def add_noise(signal, gaussian_std=0.0, impulse_probability=0.0, impulse_amplitude=1.0, periodic_frequency=None, periodic_amplitude=0.0, sampling_rate=None, seed=None):
    x=np.asarray(signal,dtype=float); rng=np.random.default_rng(seed); y=x.copy()
    if gaussian_std: y+=gaussian_noise(len(x),gaussian_std,rng=rng)
    if impulse_probability: y+=impulse_noise(len(x),impulse_probability,impulse_amplitude,rng=rng)
    if periodic_frequency is not None and periodic_amplitude:
        if sampling_rate is None: raise ValueError("sampling_rate is required for periodic noise.")
        y+=periodic_noise(len(x),periodic_frequency,sampling_rate,periodic_amplitude)
    return y
