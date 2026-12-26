
"""Shared immutable data models."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class PreprocessingRecord:
    operation: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class SignalData:
    time: np.ndarray
    values: np.ndarray
    reference: np.ndarray | None = None
    experiment_type: str = "custom"
    signal_unit: str = ""
    time_unit: str = "s"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    preprocessing_history: tuple[PreprocessingRecord, ...] = ()

    def __post_init__(self):
        # Copy arrays and prevent accidental modification.
        for name in ("time", "values", "reference"):
            value = getattr(self, name)

            if value is not None:
                array = np.array(value, copy=True)
                array.setflags(write=False)
                object.__setattr__(self, name, array)

        object.__setattr__(
            self,
            "metadata",
            deepcopy(dict(self.metadata)),
        )

        object.__setattr__(
            self,
            "preprocessing_history",
            tuple(self.preprocessing_history),
        )

    @property
    def sample_count(self):
        return int(self.values.size)

    @property
    def sampling_interval_mean(self):
        if self.time.ndim != 1 or self.time.size < 2:
            return None

        try:
            intervals = np.diff(self.time.astype(float))
        except (TypeError, ValueError):
            return None

        if not np.all(np.isfinite(intervals)):
            return None

        return float(np.mean(intervals))

    @property
    def sampling_interval_std(self):
        if self.time.ndim != 1 or self.time.size < 2:
            return None

        try:
            intervals = np.diff(self.time.astype(float))
        except (TypeError, ValueError):
            return None

        if not np.all(np.isfinite(intervals)):
            return None

        return float(np.std(intervals))

    @property
    def sampling_rate(self):
        if self.time.ndim != 1 or self.time.size < 2:
            return None

        try:
            intervals = np.diff(self.time.astype(float))
        except (TypeError, ValueError):
            return None

        if (
            not np.all(np.isfinite(intervals))
            or np.any(intervals <= 0)
        ):
            return None

        mean_interval = float(np.mean(intervals))

        uniform = np.allclose(
            intervals,
            mean_interval,
            rtol=1e-3,
            atol=max(1e-12, abs(mean_interval) * 1e-6),
        )

        if uniform and mean_interval > 0:
            return 1.0 / mean_interval

        return None
