
"""Median filter."""

import numpy as np

from core.plugins import Param
from filters.base import FilterSpec, window_grid

from filters.moving_average import _validate_window


def median_filter(values, window_size=5):
    """Apply a centered median filter."""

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

    result = np.array([
        np.median(padded[i:i + window_size])
        for i in range(len(x))
    ])

    return result


SPEC = FilterSpec(
    "median", median_filter, False, "중앙값 필터", label="중앙값",
    params=(Param("window_size", "window 크기", 5, 1, 51, "int"),),
    tune=window_grid, order=2,
)
