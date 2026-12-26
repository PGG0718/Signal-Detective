import numpy as np
import pytest
from evaluation.tuner import tune_filters
from filter_manager.manager import FilterManager

T = np.arange(500) * 0.01
REF = 1 - np.exp(-T)
Y = REF + np.random.default_rng(42).normal(0, 0.03, T.size)


def test_best_setting_is_minimum_of_curve():
    results = tune_filters(FilterManager(), T, Y, REF)
    assert set(results) == {"moving_average", "median", "low_pass"}
    for r in results.values():
        assert r["best_rmse"] == min(rmse for _, rmse in r["curve"])


def test_tuning_requires_reference():
    with pytest.raises(ValueError):
        tune_filters(FilterManager(), T, Y, None)


def test_irregular_sampling_skips_low_pass():
    t = T.copy()
    t[1] += 0.005
    assert "low_pass" not in tune_filters(FilterManager(), t, Y, REF)
