"""Grid search for filter settings against a reference signal."""

import numpy as np

from evaluation.metrics import reference_metrics


def tune_filters(manager, time, values, reference):
    """Return the lowest-RMSE setting and the full search curve per filter."""
    if reference is None:
        raise ValueError("최적 설정 탐색에는 기준 신호가 필요합니다.")

    t = np.asarray(time, dtype=float)
    x = np.asarray(values, dtype=float)
    if t.ndim != 1 or x.ndim != 1 or len(t) != len(x) or len(x) < 3:
        raise ValueError("시간과 신호 데이터가 올바르지 않습니다.")
    dt = np.diff(t)
    if not np.all(np.isfinite(t)) or np.any(dt <= 0):
        raise ValueError("시간은 유한하고 증가해야 합니다.")
    fs = (
        1.0 / float(np.mean(dt))
        if np.allclose(dt, np.mean(dt), rtol=1e-3, atol=1e-9)
        else None
    )

    results = {}
    for name, spec in manager.registry.all().items():
        grid = spec.tune(fs, len(x)) if spec.tune else None
        if not grid or not grid[1]:
            continue
        parameter, candidates = grid
        curve = []
        for value in candidates:
            y = manager.apply(name, x, fs, **{parameter: value})
            curve.append((value, reference_metrics(reference, x, y)["rmse_after"]))
        index = int(np.argmin([rmse for _, rmse in curve]))
        results[name] = {
            "parameter": parameter,
            "best_value": curve[index][0],
            "best_rmse": curve[index][1],
            "at_boundary": index in (0, len(curve) - 1),
            "curve": curve,
        }
    return results
