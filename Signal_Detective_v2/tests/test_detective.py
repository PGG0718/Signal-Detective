import io

import numpy as np

from core.models import SignalData
from detective.investigate import investigate
from report.case_report import export_case

T = np.arange(1000) / 200
RC = 1 - np.exp(-T / 0.8)
NOISE = np.random.default_rng(1).normal(0, 0.01, T.size)


def test_identifies_rc_and_mains_and_reduces_error():
    y = RC + NOISE + 0.05 * np.sin(2 * np.pi * 60 * T)
    result = investigate(T, y)
    assert result["best"]["experiment"].name == "rc_charging"
    assert "mains" in {s["name"] for s in result["suspects"]}
    assert np.std(result["output"] - RC) < 0.3 * np.std(y - RC)
    buffer = io.BytesIO()
    export_case(buffer, SignalData(T, y, RC), result)
    assert buffer.getvalue().startswith(b"%PDF")


def test_unknown_signal_is_not_modified():
    y = 0.5 * np.sign(np.sin(2 * np.pi * T)) + NOISE
    result = investigate(T, y)
    assert result["best"] is None and not result["steps"]
    assert np.array_equal(result["output"], y)


def test_20hz_tone_at_100hz_sampling_is_not_called_mains():
    t = np.arange(500) / 100
    y = 1 - np.exp(-t) + NOISE[:500] + 0.05 * np.sin(2 * np.pi * 20 * t)
    names = {s["name"] for s in investigate(t, y)["suspects"]}
    assert "periodic" in names and "mains" not in names
