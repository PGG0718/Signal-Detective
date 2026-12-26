"""새 용의자: Clue를 담은 SPEC을 가진 파일을 detective/clues에 추가합니다."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Clue:
    name: str
    label: str
    detect: Callable  # (Case) -> 단서 문장 또는 None
    check: str  # 확인 실험
    hardware: str  # 회로 쪽 대책
    order: int = 100


@dataclass
class Case:
    time: np.ndarray
    values: np.ndarray
    residual: np.ndarray  # 측정값 - 추정한 신호
    sampling_rate: float
    tones: list  # [(주파수, 진폭)]
    impulses: np.ndarray  # 튀는 위치 (bool)


def find_impulses(residual):
    deviation = np.abs(residual - np.median(residual))
    scale = 1.4826 * np.median(deviation)
    return deviation > 6 * scale if scale > 1e-12 else np.zeros(len(residual), bool)


def find_tones(time, residual, sampling_rate, limit=3):
    """Peaks that stand far above the median of the residual spectrum."""
    x = residual - residual.mean()
    window = np.hanning(len(x))
    n = 4 * len(x)
    amplitude = np.abs(np.fft.rfft(x * window, n)) * 2 / window.sum()
    frequency = np.fft.rfftfreq(n, 1 / sampling_rate)
    usable = frequency >= max(0.5, 3 * sampling_rate / len(x))
    floor = np.median(amplitude[usable])
    tones = []
    while len(tones) < limit and np.any(usable):
        i = int(np.argmax(np.where(usable, amplitude, -1)))
        if amplitude[i] < 6 * floor or amplitude[i] < 1e-9:
            break
        tones.append((float(frequency[i]), float(amplitude[i])))
        usable &= np.abs(frequency - frequency[i]) > 4 * sampling_rate / len(x)
    return tones


def mains_frequencies(sampling_rate):
    """60 Hz harmonics as they appear after sampling (aliasing included)."""
    found = {}
    for true in (60.0, 120.0, 180.0):
        apparent = abs(true - sampling_rate * round(true / sampling_rate))
        # 배수(120, 180 Hz)는 접히지 않고 그대로 보일 때만 전원 간섭 후보로 봄
        if apparent >= 1 and (true == 60.0 or true < sampling_rate / 2):
            found.setdefault(apparent, true)
    return found


def is_mains(frequency, sampling_rate):
    for apparent, true in mains_frequencies(sampling_rate).items():
        if abs(frequency - apparent) <= 0.6:
            return true
    return None
