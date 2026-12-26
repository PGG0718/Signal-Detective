"""Find which registered experiment model explains a signal, or say unknown."""

import numpy as np
from scipy.optimize import least_squares

from experiment_profiles.registry import experiments

MISFIT_LIMIT = 0.08  # 느린 잔차 / 느린 신호의 표준편차


def smooth(x, window):
    left = window // 2
    padded = np.pad(x, (left, window - 1 - left), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def fit_model(experiment, time, values):
    bounds = experiment.fit_bounds(time, values)
    if not bounds:
        return None
    names = list(bounds)
    low = np.array([bounds[n][0] for n in names], float)
    high = np.array([bounds[n][1] for n in names], float)
    fixed = {p.name: p.resolve() for p in experiment.parameters}
    best = None
    for start in experiment.starts(time, values):
        x0 = np.clip([start[n] for n in names], low, high)

        def residual(x):
            return experiment.reference(time, {**fixed, **dict(zip(names, x))}) - values

        scale = 1.4826 * np.median(np.abs(np.diff(values))) / np.sqrt(2) + 1e-6
        result = least_squares(residual, x0, bounds=(low, high), loss="soft_l1",
                               f_scale=scale, x_scale=np.maximum(np.abs(x0), 0.1), max_nfev=80)
        if best is None or result.cost < best.cost:
            best = result
    params = {**fixed, **{n: float(v) for n, v in zip(names, best.x)}}
    model = experiment.reference(time, params)

    window = max(5, len(values) // 25)
    slow = np.std(smooth(values, window))
    misfit = float(np.std(smooth(values - model, window)) / max(slow, 1e-12))
    valid = experiment.plausible(params, time)
    return {"experiment": experiment, "params": params, "model": model,
            "misfit": misfit, "accepted": valid and misfit <= MISFIT_LIMIT,
            "description": experiment.describe(params)}


def identify(time, values, only=None):
    """Return (best accepted candidate or None, all candidates sorted by misfit)."""
    t = np.asarray(time, float)
    t = t - t[0]
    y = np.asarray(values, float)
    found = []
    for experiment in experiments():
        if only and experiment.name != only:
            continue
        candidate = fit_model(experiment, t, y)
        if candidate:
            found.append(candidate)
    found.sort(key=lambda c: (not c["accepted"], c["misfit"]))
    best = found[0] if found and found[0]["accepted"] else None
    return best, found
