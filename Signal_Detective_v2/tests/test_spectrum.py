import numpy as np

from visualization.spectrum_plots import amplitude_spectrum


def test_peak_matches_tone_frequency_and_amplitude():
    t = np.arange(1000) / 100
    frequency, amplitude = amplitude_spectrum(3 + 0.5 * np.sin(2 * np.pi * 20 * t), 100)
    peak = int(np.argmax(amplitude))
    assert np.isclose(frequency[peak], 20)
    assert np.isclose(amplitude[peak], 0.5, rtol=0.02)
