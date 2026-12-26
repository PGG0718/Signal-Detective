import numpy as np

from core.plugins import Param
from noise_models.base import NoiseSpec


def make(time, rng, frequency_hz, amplitude):
    return amplitude * np.sin(2 * np.pi * frequency_hz * time)


SPEC = NoiseSpec("periodic", "주기성 노이즈", make,
                 (Param("frequency_hz", "주파수 (Hz)", 20.0, 0.0, is_frequency=True),
                  Param("amplitude", "크기", 0.05, 0.0)), order=3)
