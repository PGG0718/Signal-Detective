from core.plugins import Param
from noise_models.base import NoiseSpec


def make(time, rng, std):
    return rng.normal(0.0, std, len(time))


SPEC = NoiseSpec("gaussian", "가우시안 (무작위) 노이즈", make,
                 (Param("std", "표준편차", 0.03, 0.0),), order=1)
