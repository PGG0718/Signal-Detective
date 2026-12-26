import io

import numpy as np

from core.models import SignalData
from core.pipeline import AnalysisPipeline
from data_input.loader import load_csv
from evaluation.benchmark import run_benchmark
from evaluation.improvement import improvement_rows
from report.export import export_pdf

T = np.arange(500) * 0.01
REF = 1 - np.exp(-T)
Y = REF + 0.2 * np.sin(2 * np.pi * 20 * T)


def test_milliseconds_are_converted_to_seconds():
    s = load_csv(io.BytesIO(b"t,v\n0,1\n10,2\n20,3\n"), "t", "v", time_unit="ms")
    assert np.isclose(s.sampling_rate, 100) and s.time_unit == "s"


def test_chain_is_ranked_and_reported():
    s = SignalData(T, Y, REF, metadata={"noise": {"periodic": {"frequency_hz": 20.0, "amplitude": 0.2}}})
    result = AnalysisPipeline().analyze(s, {"chains": [("median", "low_pass")]})
    chain = next(r for r in result["recommendation"]["ranking"] if r["filter"] == "median+low_pass")
    rows = improvement_rows(s, chain["signal"])
    assert any("20 Hz" in r["항목"] for r in rows)
    buffer = io.BytesIO()
    export_pdf(buffer, s, result)
    assert buffer.getvalue().startswith(b"%PDF")


def test_unfiltered_signal_counts_as_unchanged():
    assert {r["판정"] for r in improvement_rows(SignalData(T, Y, REF), Y)} == {"비슷함"}


def test_benchmark_covers_every_case():
    rows = run_benchmark(seeds=2)
    assert len(rows) == 3 * 4
    assert all(r["changes"] for r in rows)
