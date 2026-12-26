
"""Evaluation metrics for reference-based and reference-independent analysis."""

import numpy as np


def _validate_arrays(*arrays):
    """Validate that input arrays are aligned, finite, and one-dimensional."""

    converted = [
        np.asarray(array, dtype=float)
        for array in arrays
    ]

    if any(array.ndim != 1 for array in converted):
        raise ValueError("모든 데이터는 1차원 배열이어야 합니다.")

    if any(array.size == 0 for array in converted):
        raise ValueError("평가할 데이터가 비어 있습니다.")

    if any(not np.all(np.isfinite(array)) for array in converted):
        raise ValueError("데이터에 유효하지 않은 값이 있습니다.")

    if any(array.shape != converted[0].shape for array in converted):
        raise ValueError("평가 데이터들의 길이가 서로 다릅니다.")

    return converted


def _rmse(a, b):
    """Calculate root mean squared error."""
    return float(np.sqrt(np.mean((a - b) ** 2)))


def reference_metrics(reference, measured, filtered):
    """Evaluate filtering performance against a reference signal."""

    r, m, f = _validate_arrays(
        reference,
        measured,
        filtered,
    )

    rmse_before = _rmse(r, m)
    rmse_after = _rmse(r, f)

    signal_power = float(
        np.mean((r - np.mean(r)) ** 2)
    )

    error_power = float(
        np.mean((f - r) ** 2)
    )

    if error_power <= 1e-24:
        snr = None
        snr_status = "perfect_match"
    elif signal_power <= 1e-24:
        snr = None
        snr_status = "constant_reference"
    else:
        snr = float(
            10 * np.log10(signal_power / error_power)
        )
        snr_status = "calculated"

    return {
        "rmse_before": rmse_before,
        "rmse_after": rmse_after,
        "mae_after": float(np.mean(np.abs(f - r))),
        "max_error_after": float(np.max(np.abs(f - r))),
        "rmse_improvement": float(
            rmse_before - rmse_after
        ),
        "reference_based_snr_db": snr,
        "snr_status": snr_status,
        "reference_signal_power": signal_power,
        "error_power_after": error_power,
    }


def reference_independent_metrics(measured, filtered):
    """Describe signal changes without claiming restoration accuracy."""

    m, f = _validate_arrays(
        measured,
        filtered,
    )

    std_before = float(np.std(m))
    std_after = float(np.std(f))

    range_before = float(np.ptp(m))
    range_after = float(np.ptp(f))

    difference_before = (
        float(np.mean(np.abs(np.diff(m))))
        if len(m) > 1
        else None
    )

    difference_after = (
        float(np.mean(np.abs(np.diff(f))))
        if len(f) > 1
        else None
    )

    return {
        "std_before": std_before,
        "std_after": std_after,
        "std_change": float(std_after - std_before),
        "first_difference_before": difference_before,
        "first_difference_after": difference_after,
        "mean_shift": float(
            np.mean(f) - np.mean(m)
        ),
        "range_before": range_before,
        "range_after": range_after,
        "range_change": float(
            range_after - range_before
        ),
        "interpretation": (
            "Reference-independent descriptors only; "
            "lower variation is not proof of better restoration."
        ),
    }
