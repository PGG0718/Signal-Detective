
"""Non-destructive data checks."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.models import SignalData


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    field: str | None = None
    positions: tuple[int, ...] = ()
    count: int = 0


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[ValidationIssue, ...] = ()
    statistics: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self):
        return not any(x.severity == "error" for x in self.issues)

    @property
    def errors(self):
        return tuple(x for x in self.issues if x.severity == "error")

    @property
    def warnings(self):
        return tuple(x for x in self.issues if x.severity == "warning")


class DataValidator:
    def validate(self, signal: SignalData) -> ValidationReport:
        issues = []

        time = np.asarray(signal.time)
        values = np.asarray(signal.values)
        reference = (
            None
            if signal.reference is None
            else np.asarray(signal.reference)
        )

        stats = {
            "sample_count": int(values.size),
            "time_count": int(time.size),
            "value_count": int(values.size),
            "has_reference": reference is not None,
        }

        for name, array in (
            ("time", time),
            ("values", values),
            ("reference", reference),
        ):
            if array is None:
                continue

            if array.ndim != 1:
                issues.append(ValidationIssue(
                    "error", "not_one_dimensional",
                    f"'{name}' must be one-dimensional.", name
                ))
                continue

            if array.size == 0:
                issues.append(ValidationIssue(
                    "error", "empty_data",
                    f"'{name}' contains no data.", name
                ))
                continue

            try:
                numeric = array.astype(float)
            except (TypeError, ValueError):
                issues.append(ValidationIssue(
                    "error", "non_numeric_data",
                    f"'{name}' must be numeric.", name
                ))
                continue

            bad = np.flatnonzero(~np.isfinite(numeric))

            if bad.size:
                issues.append(ValidationIssue(
                    "error", "non_finite_values",
                    f"'{name}' contains NaN or infinity.",
                    name, tuple(map(int, bad)), int(bad.size)
                ))

        if time.size != values.size:
            issues.append(ValidationIssue(
                "error", "length_mismatch",
                "time and values lengths differ.",
                "time/values"
            ))

        if reference is not None and reference.size != values.size:
            issues.append(ValidationIssue(
                "error", "reference_length_mismatch",
                "reference and values lengths differ.",
                "reference"
            ))

        # Continue time analysis only when the arrays are valid.
        if (
            time.ndim == 1
            and time.size >= 2
            and time.size == values.size
        ):
            try:
                t = time.astype(float)
            except (TypeError, ValueError):
                t = np.array([])

            if t.size and np.all(np.isfinite(t)):
                intervals = np.diff(t)

                if np.any(intervals <= 0):
                    positions = tuple(
                        map(int, np.flatnonzero(intervals <= 0) + 1)
                    )
                    issues.append(ValidationIssue(
                        "error", "time_not_strictly_increasing",
                        "Time must be strictly increasing.",
                        "time", positions, len(positions)
                    ))
                else:
                    mean_interval = float(np.mean(intervals))
                    std_interval = float(np.std(intervals))

                    uniform = np.allclose(
                        intervals,
                        mean_interval,
                        rtol=1e-3,
                        atol=max(1e-12, abs(mean_interval) * 1e-6),
                    )

                    stats.update(
                        sampling_interval_mean=mean_interval,
                        sampling_interval_std=std_interval,
                        sampling_rate=(
                            1.0 / mean_interval if uniform else None
                        ),
                    )

                    if not uniform:
                        issues.append(ValidationIssue(
                            "warning", "irregular_sampling",
                            "Irregular sampling detected; original time values are preserved.",
                            "time"
                        ))

        elif time.size < 2:
            issues.append(ValidationIssue(
                "warning", "insufficient_time_points",
                "At least two time points are needed for sampling analysis.",
                "time"
            ))

        return ValidationReport(tuple(issues), stats)
