
"""Noise analysis coordinator."""

from noise_analysis.features import extract_features
from noise_analysis.classification import classify_noise


class NoiseAnalyzer:
    """Coordinate signal feature extraction and noise classification."""

    def analyze(self, time, values):
        features = extract_features(time, values)
        classification = classify_noise(time, values)

        return {
            "features": features,
            "classification": classification,
        }
