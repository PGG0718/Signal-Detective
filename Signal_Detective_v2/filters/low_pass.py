
"""Zero-phase (forward-backward) first-order low-pass filter."""

import numpy as np

from core.plugins import Param
from filters.base import FilterSpec, window_grid


def low_pass_filter(values, sampling_rate, cutoff_frequency):
    x = np.asarray(values, dtype=float)

    if x.ndim != 1:
        raise ValueError("Input must be a one-dimensional array.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Input contains invalid values.")

    if (
        sampling_rate <= 0
        or cutoff_frequency <= 0
        or cutoff_frequency >= sampling_rate / 2
    ):
        raise ValueError(
            "Require 0 < cutoff_frequency < Nyquist frequency."
        )

    if len(x) == 0:
        return x.copy()

    dt = 1.0 / sampling_rate
    rc = 1.0 / (2 * np.pi * cutoff_frequency)
    alpha = dt / (rc + dt)

    def one_pass(signal):
        out = np.empty_like(signal)
        out[0] = signal[0]
        for i in range(1, len(signal)):
            out[i] = out[i - 1] + alpha * (signal[i] - out[i - 1])
        return out

    # 앞→뒤, 뒤→앞으로 두 번 적용해 위상 지연을 상쇄
    return one_pass(one_pass(x)[::-1])[::-1]


def _grid(sampling_rate, sample_count):
    if sampling_rate is None:
        return None
    return "cutoff_frequency", [float(c) for c in np.geomspace(0.001 * sampling_rate, 0.45 * sampling_rate, 60)]


SPEC = FilterSpec(
    "low_pass", low_pass_filter, True, "저역통과 필터", label="저역통과",
    params=(Param("cutoff_frequency", "차단 주파수 (Hz)", lambda fs: (fs or 10) * 0.1, 0.001),),
    needs_sampling_rate=True, tune=_grid, order=3,
)
