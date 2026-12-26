"""Small-angle damped pendulum reference model."""
import numpy as np

def damped_pendulum(time, amplitude=1.0, frequency_hz=1.0, damping=0.0, phase=0.0, offset=0.0):
    if frequency_hz<=0 or damping<0: raise ValueError("frequency_hz must be positive and damping non-negative.")
    t=np.asarray(time,dtype=float)
    return offset+amplitude*np.exp(-damping*np.maximum(t,0))*np.cos(2*np.pi*frequency_hz*t+phase)
