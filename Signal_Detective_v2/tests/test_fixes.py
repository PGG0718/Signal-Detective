import io
import numpy as np
from core.models import SignalData
from core.pipeline import AnalysisPipeline
from filters.notch import notch_filter
from report.export import export_pdf

T = np.arange(500) * 0.01
Y = 1 - np.exp(-T) + np.random.default_rng(0).normal(0, 0.03, T.size)


def test_no_recommendation_without_reference():
    rec = AnalysisPipeline().analyze(SignalData(T, Y))["recommendation"]
    assert rec["recommended"] is None and rec["ranking"]


def test_no_recommendation_when_signal_already_matches():
    rec = AnalysisPipeline().analyze(SignalData(T, Y, Y))["recommendation"]
    assert rec["recommended"] is None


def test_notch_keeps_constant_signal():
    assert np.allclose(notch_filter(np.full(300, 5.0), 100, 20), 5.0)


def test_pdf_builds_with_and_without_reference():
    for reference in (None, 1 - np.exp(-T)):
        signal = SignalData(T, Y, reference)
        buffer = io.BytesIO()
        export_pdf(buffer, signal, AnalysisPipeline().analyze(signal))
        assert buffer.getvalue().startswith(b"%PDF")
