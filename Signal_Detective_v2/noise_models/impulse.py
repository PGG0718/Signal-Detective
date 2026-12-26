from core.plugins import Param
from noise_models.base import NoiseSpec
from signal_generator.noise import impulse_noise


def make(time, rng, probability, amplitude):
    return impulse_noise(len(time), probability, amplitude, rng=rng)


SPEC = NoiseSpec("impulse", "충격성 (튀는 값) 노이즈", make,
                 (Param("probability", "발생 확률 (0~1)", 0.01, 0.0, 1.0),
                  Param("amplitude", "크기", 0.3, 0.0)), order=2)
