
"""Heuristic noise classification based on detrended signal residuals."""

import numpy as np

from noise_analysis.trend import estimate_trend


def classify_noise(time, values):
    """Return heuristic noise hints without treating them as ground truth."""

    x = np.asarray(values, dtype=float)
    t = np.asarray(time, dtype=float)

    # Basic validation
    if x.ndim != 1 or t.ndim != 1:
        raise ValueError("Time and values must be one-dimensional.")

    if len(x) != len(t):
        raise ValueError("Time and values must have the same length.")

    if len(x) < 16:
        return {
            "hints": ["insufficient_data"],
            "note": "At least 16 samples are required for classification.",
        }

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(t)):
        raise ValueError("Time and values must contain only finite numbers.")

    dt = np.diff(t)

    if np.any(dt <= 0):
        raise ValueError("Time values must be strictly increasing.")

    if not np.allclose(
        dt,
        np.mean(dt),
        rtol=1e-3,
        atol=1e-9,
    ):
        return {
            "hints": ["non_uniform_sampling"],
            "note": "Frequency analysis requires uniformly sampled data.",
        }

    # 1. Estimate and remove the signal trend
    trend = estimate_trend(x)
    residual = x - trend

    # Robust noise scale estimation
    residual_median = np.median(residual)

    mad = np.median(
        np.abs(residual - residual_median)
    )

    robust_std = 1.4826 * mad

    hints = []
    evidence = {}

    # 2. Impulse-like component detection
    if robust_std > 1e-12:

        impulse_threshold = 6.0 * robust_std

        impulse_mask = (
            np.abs(residual - residual_median)
            > impulse_threshold
        )

        impulse_ratio = np.mean(impulse_mask)

        evidence["impulse_ratio"] = float(impulse_ratio)

        if impulse_ratio > 0.002:
            hints.append("impulse_like")

    else:
        evidence["impulse_ratio"] = 0.0

    # 3. Periodic or tonal component detection
    centered = residual - np.mean(residual)

    window = np.hanning(len(centered))

    spectrum = np.abs(
        np.fft.rfft(centered * window)
    ) ** 2

    frequencies = np.fft.rfftfreq(
        len(centered),
        d=np.mean(dt),
    )

    # Ignore DC and very-low-frequency components
    min_frequency = max(
        0.5,
        2.0 / (t[-1] - t[0]),
    )

    valid = frequencies >= min_frequency

    if np.any(valid):

        valid_power = spectrum[valid]
        valid_frequencies = frequencies[valid]

        total_power = np.sum(valid_power)

        if total_power > 1e-12:

            peak_index = np.argmax(valid_power)

            peak_fraction = (
                valid_power[peak_index] / total_power
            )

            dominant_frequency = valid_frequencies[peak_index]

            evidence["dominant_frequency_hz"] = float(
                dominant_frequency
            )

            evidence["spectral_peak_power_fraction"] = float(
                peak_fraction
            )

            if peak_fraction > 0.35:
                hints.append("periodic_or_tonal_component")

        else:
            evidence["dominant_frequency_hz"] = None
            evidence["spectral_peak_power_fraction"] = 0.0

    else:
        evidence["dominant_frequency_hz"] = None
        evidence["spectral_peak_power_fraction"] = 0.0

    # 4. Fallback classification
    if not hints:
        hints.append("broadband_or_unclassified")

    return {
        "hints": hints,
        "evidence": evidence,
        "note": (
            "Heuristic indicators based on detrended residuals. "
            "Signal dynamics and model mismatch may still affect "
            "classification. Results are not ground truth."
        ),
    }
