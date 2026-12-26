import numpy as np

from detective.clues.base import Clue


def detect(case):
    rest = case.residual[~case.impulses]
    t = case.time[~case.impulses]
    if case.tones:
        columns = [np.ones_like(t)]
        for f, _ in case.tones:
            columns += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
        basis = np.column_stack(columns)
        rest = rest - basis @ np.linalg.lstsq(basis, rest, rcond=None)[0]
    level = np.std(rest)
    if level <= 0.01 * np.std(case.values):
        return None
    return f"봉우리와 튀는 값을 빼고도 표준편차 {level:.3g}의 무작위 성분이 남음"


SPEC = Clue("broadband", "무작위 잡음 (열잡음, 센서 잡음 등)", detect,
            "신호원을 끄거나 입력을 단락한 상태로 녹화해 같은 크기의 잡음이 남는지 보세요.",
            "필요한 대역만 통과시키는 RC 저역통과 회로를 입력에 추가하거나 여러 번 측정해 평균하세요.", order=5)
