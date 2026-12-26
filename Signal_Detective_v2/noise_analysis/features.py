
"""Reference-independent signal and noise descriptors."""

import numpy as np

from noise_analysis.trend import estimate_trend


def extract_features(time, values):
    """Extract signal statistics and detrended noise descriptors."""

    t = np.asarray(time, dtype=float)
    x = np.asarray(values, dtype=float)

    # 1. Input validation
    if (
        x.ndim != 1
        or t.ndim != 1
        or len(x) != len(t)
        or len(x) < 3
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(t))
    ):
        raise ValueError(
            "Need aligned finite 1-D arrays with at least three samples."
        )

    dt = np.diff(t)

    if np.any(dt <= 0):
        raise ValueError("Time must be strictly increasing.")

    mean_dt = float(np.mean(dt))

    uniform = np.allclose(
        dt,
        mean_dt,
        rtol=1e-3,
        atol=max(1e-12, abs(mean_dt) * 1e-6),
    )

    # 2. Basic signal statistics
    result = {
        "sample_count": int(len(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "range": float(np.ptp(x)),
        "mean_abs_first_difference": float(
            np.mean(np.abs(np.diff(x)))
        ),
        "sampling_interval_mean": mean_dt,
        "sampling_interval_std": float(np.std(dt)),
        "uniform_sampling": bool(uniform),
    }

    # 3. Estimate signal trend
    trend = estimate_trend(x)

    residual = x - trend

    # 4. Residual statistics
    result.update({
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
        "residual_range": float(np.ptp(residual)),
        "residual_mean_abs_first_difference": float(
            np.mean(np.abs(np.diff(residual)))
        ),
    })

    # 5. Frequency analysis using detrended residual
    if uniform:

        centered = residual - np.mean(residual)

        window = np.hanning(len(centered))

        spectrum = np.abs(
            np.fft.rfft(centered * window)
        ) ** 2

        frequencies = np.fft.rfftfreq(
            len(centered),
            d=mean_dt,
        )

        # Exclude DC and very-low-frequency components
        min_frequency = max(
            0.5,
            2.0 / (t[-1] - t[0]),
        )

        valid = frequencies >= min_frequency

        if np.any(valid):

            valid_spectrum = spectrum[valid]
            valid_frequencies = frequencies[valid]

            total_power = float(np.sum(valid_spectrum))

            if total_power > 1e-12:

                peak_index = int(
                    np.argmax(valid_spectrum)
                )

                result["dominant_frequency_hz"] = float(
                    valid_frequencies[peak_index]
                )

                result["spectral_peak_power_fraction"] = float(
                    valid_spectrum[peak_index] / total_power
                )

            else:

                result["dominant_frequency_hz"] = None
                result["spectral_peak_power_fraction"] = 0.0

        else:

            result["dominant_frequency_hz"] = None
            result["spectral_peak_power_fraction"] = 0.0

    else:

        result["dominant_frequency_hz"] = None
        result["spectral_peak_power_fraction"] = None

    return result
