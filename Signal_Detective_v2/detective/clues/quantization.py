import numpy as np

from detective.clues.base import Clue


def detect(case):
    levels = np.unique(case.values)
    if not 2 < len(levels) < 0.25 * len(case.values):
        return None
    step = np.diff(levels).min()
    multiples = np.diff(levels) / step
    if not np.allclose(multiples, np.round(multiples), atol=1e-3):
        return None
    return f"값이 {step:.3g} 간격의 계단으로만 나타남 (서로 다른 값 {len(levels)}개)"


SPEC = Clue("quantization", "ADC 분해능 부족 또는 반올림 저장", detect,
            "ADC 입력 범위를 줄이거나 저장 자릿수를 늘려 다시 측정해 계단 간격이 줄어드는지 보세요.",
            "신호를 증폭해 ADC 입력 범위를 넓게 쓰거나 분해능이 높은 ADC를 사용하세요.", order=4)
