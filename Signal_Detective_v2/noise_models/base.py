from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class NoiseSpec:
    name: str
    label: str
    function: Callable  # (time, rng, **params) -> 더할 노이즈 배열
    params: tuple = ()
    order: int = 100
