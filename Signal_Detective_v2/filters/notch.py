
"""Second-order IIR notch filter."""

import numpy as np

from core.plugins import Param
from filters.base import FilterSpec, window_grid


def notch_filter(
    values,
    sampling_rate,
    frequency_hz,
    quality_factor=20.0,
):
    x = np.asarray(values, dtype=float)

    if x.ndim != 1:
        raise ValueError("Input must be a one-dimensional array.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Input contains invalid values.")

    if (
        sampling_rate <= 0
        or not 0 < frequency_hz < sampling_rate / 2
        or quality_factor <= 0
    ):
        raise ValueError(
            "Invalid notch filter parameters or frequency outside Nyquist range."
        )

    w = 2 * np.pi * frequency_hz / sampling_rate
    alpha = np.sin(w) / (2 * quality_factor)
    c = np.cos(w)
    a0 = 1 + alpha

    b0 = 1 / a0
    b1 = -2 * c / a0
    b2 = 1 / a0
    a1 = -2 * c / a0
    a2 = (1 - alpha) / a0

    y = np.zeros_like(x)

    for n in range(len(x)):
        x1 = x[n - 1] if n >= 1 else x[0]
        x2 = x[n - 2] if n >= 2 else x[0]
        y1 = y[n - 1] if n >= 1 else x[0]
        y2 = y[n - 2] if n >= 2 else x[0]

        y[n] = (
            b0 * x[n]
            + b1 * x1
            + b2 * x2
            - a1 * y1
            - a2 * y2
        )

    return y


SPEC = FilterSpec(
    "notch", notch_filter, True, "특정 주파수 제거 필터", label="특정 주파수 제거(notch)",
    params=(Param("frequency_hz", "제거할 주파수 (Hz)", lambda fs: (fs or 10) * 0.2, 0.001),
            Param("quality_factor", "Q (클수록 좁게 제거)", 20.0, 0.1)),
    needs_sampling_rate=True, default_enabled=False, order=4,
)
