
"""Moving average filter."""

import numpy as np

from core.plugins import Param
from filters.base import FilterSpec, window_grid


def _validate_window(window_size, sample_count):
    """Validate moving average window size."""

    if not isinstance(window_size, (int, np.integer)):
        raise ValueError(
            "window_size는 정수여야 합니다."
        )

    if isinstance(window_size, (bool, np.bool_)):
        raise ValueError(
            "window_size는 정수여야 합니다."
        )

    if window_size < 1 or window_size > sample_count:
        raise ValueError(
            "window_size는 1부터 데이터 개수까지의 범위여야 합니다."
        )


def moving_average(values, window_size=5):
    """Apply a centered moving average filter."""

    x = np.asarray(values, dtype=float)

    if x.ndim != 1 or len(x) == 0:
        raise ValueError(
            "입력 데이터는 비어 있지 않은 1차원 배열이어야 합니다."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "입력 데이터에 유효하지 않은 값이 있습니다."
        )

    _validate_window(
        window_size,
        len(x),
    )

    left = (window_size - 1) // 2
    right = window_size - 1 - left

    padded = np.pad(
        x,
        (left, right),
        mode="edge",
    )

    kernel = np.ones(window_size) / window_size

    return np.convolve(
        padded,
        kernel,
        mode="valid",
    )


SPEC = FilterSpec(
    "moving_average", moving_average, False, "이동평균 필터", label="이동평균",
    params=(Param("window_size", "window 크기", 5, 1, 51, "int"),),
    tune=window_grid, order=1,
)
