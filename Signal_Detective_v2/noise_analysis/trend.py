"""Shared trend estimation."""

import numpy as np


def estimate_trend(values):
    """Estimate the slowly varying signal trend using a moving average."""

    n = len(values)

    window = max(5, int(n * 0.05))

    if window % 2 == 0:
        window += 1

    window = min(window, n if n % 2 == 1 else n - 1)

    if window < 3:
        return np.full(n, np.mean(values))

    half = window // 2

    padded = np.pad(
        values,
        (half, half),
        mode="edge",
    )

    kernel = np.ones(window) / window

    return np.convolve(
        padded,
        kernel,
        mode="valid",
    )
