"""Frequency spectrum of signals, independent of the experiment type."""

import matplotlib.pyplot as plt
import numpy as np


def amplitude_spectrum(values, sampling_rate):
    """Single-sided amplitude spectrum (mean removed, Hann window)."""
    x = np.asarray(values, dtype=float)
    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft((x - np.mean(x)) * window)) * 2 / window.sum()
    return np.fft.rfftfreq(len(x), d=1 / sampling_rate), spectrum


def plot_spectrum(values, sampling_rate, filtered=None, reference=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    for data, label, style in (
        (values, "Measured", {"alpha": .55}),
        (reference, "Reference", {"linewidth": 1.8}),
        (filtered, "Filtered", {"linewidth": 1.3}),
    ):
        if data is None:
            continue
        frequency, amplitude = amplitude_spectrum(data, sampling_rate)
        # DC는 평균을 뺐으므로 제외
        ax.semilogy(frequency[1:], np.maximum(amplitude[1:], 1e-8), label=label, **style)
    ax.set(title="Frequency spectrum", xlabel="Frequency (Hz)", ylabel="Amplitude")
    ax.grid(True, alpha=.25)
    ax.legend()
    fig.tight_layout()
    return fig
