import io

import numpy as np

from core.plugins import specs
from data_input.loader import load_csv
from experiment_profiles.registry import experiments
from filter_manager.registry import FilterRegistry
from filters.low_pass import low_pass_filter

T = np.arange(500) * 0.01


def test_every_experiment_runs_with_defaults():
    found = experiments()
    assert {e.name for e in found} >= {"rc_charging", "rc_discharging", "pendulum"}
    for e in found:
        y = e.reference(T, {p.name: p.resolve() for p in e.parameters})
        assert y.shape == T.shape and np.all(np.isfinite(y))


def test_every_noise_runs_with_defaults():
    for spec in specs("noise_models"):
        noise = spec.function(T, np.random.default_rng(0), **{p.name: p.resolve() for p in spec.params})
        assert noise.shape == T.shape


def test_filters_are_discovered():
    assert list(FilterRegistry().all()) == ["moving_average", "median", "low_pass", "notch"]


def test_low_pass_has_no_phase_lag():
    x = np.sin(2 * np.pi * T)
    y = low_pass_filter(x, 100, 3)
    assert abs(int(np.argmax(y[:100])) - int(np.argmax(x[:100]))) <= 1


def test_korean_excel_csv():
    data = "시간,전압\n0,1\n1,2\n".encode("cp949")
    assert load_csv(io.BytesIO(data), "시간", "전압").sample_count == 2
