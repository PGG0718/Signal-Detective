"""Signal -> clues -> suspects -> attenuation."""

import numpy as np

from core.plugins import specs
from detective.clues.base import Case, find_impulses, find_tones
from detective.identify import identify, smooth
from filters.low_pass import low_pass_filter
from filters.median import median_filter


def _remove_tones(time, values, baseline, tones):
    columns = [np.ones_like(time)]
    for f, _ in tones:
        columns += [np.sin(2 * np.pi * f * time), np.cos(2 * np.pi * f * time)]
    basis = np.column_stack(columns)
    weights = np.linalg.lstsq(basis, values - baseline, rcond=None)[0]
    weights[0] = 0
    return values - basis @ weights


def investigate(time, values, only=None):
    t = np.asarray(time, float)
    y = np.asarray(values, float)
    if t.ndim != 1 or len(t) != len(y) or len(y) < 32 or not np.all(np.isfinite(t + y)):
        raise ValueError("수사하려면 결측치 없는 데이터가 32개 이상 필요합니다.")
    dt = np.diff(t)
    if np.any(dt <= 0) or not np.allclose(dt, dt.mean(), rtol=1e-3):
        raise ValueError("측정 간격이 일정해야 수사할 수 있습니다.")
    t = t - t[0]
    fs = 1.0 / float(dt.mean())

    best, candidates = identify(t, y, only)
    baseline = best["model"] if best else smooth(y, max(5, len(y) // 20))
    residual = y - baseline
    impulses = find_impulses(residual)
    cleaned = np.where(impulses, 0.0, residual)
    case = Case(t, y, residual, fs, find_tones(t, cleaned, fs), impulses)

    suspects = []
    for clue in specs("detective.clues"):
        evidence = clue.detect(case)
        if evidence:
            suspects.append({"name": clue.name, "label": clue.label, "evidence": evidence,
                             "check": clue.check, "hardware": clue.hardware})
    names = {s["name"] for s in suspects}

    out, steps = y, []
    # 신호를 모르면 신호의 일부를 지울 수 있어 자동 감쇠를 하지 않음
    if not best:
        names, case.tones = set(), []
    if "impulse" in names:
        out = median_filter(out, 5)
        steps.append("중앙값 필터 (window 5)")
    if case.tones:
        out = _remove_tones(t, out, baseline, case.tones)
        steps.append("주기 성분 빼기 (" + ", ".join(f"{f:.1f} Hz" for f, _ in case.tones) + ")")
    if "broadband" in names:
        cutoffs = np.geomspace(0.005 * fs, 0.4 * fs, 30)
        if best:  # 추정 신호에 가장 가까운 차단 주파수
            cutoff = min(cutoffs, key=lambda c: np.mean((low_pass_filter(out, fs, c) - baseline) ** 2))
        else:
            cutoff = 0.1 * fs
        out = low_pass_filter(out, fs, cutoff)
        steps.append(f"저역통과 필터 ({cutoff:.3g} Hz)")

    return {"best": best, "candidates": candidates, "suspects": suspects, "steps": steps,
            "output": out, "baseline": baseline, "sampling_rate": fs}
