"""Run every experiment x noise x filter combination and average over seeds."""

import numpy as np

from core.plugins import specs
from experiment_profiles.registry import experiments
from filter_manager.manager import FilterManager


def run_benchmark(duration=5.0, sampling_rate=100.0, seeds=5, chains=(("median", "low_pass"),)):
    """Return one row per experiment/noise: {name: RMSE change in percent}."""
    manager = FilterManager()
    filters = manager.registry.all()
    noises = specs("noise_models")
    t = np.arange(0, duration, 1 / sampling_rate)
    cases = [(n.label, [n]) for n in noises] + [("모두 섞음", noises)]
    rows = []

    for experiment in experiments():
        reference = experiment.reference(t, {p.name: p.resolve() for p in experiment.parameters})
        for noise_label, chosen in cases:
            settings = {name: {p.name: p.resolve(sampling_rate) for p in spec.params}
                        for name, spec in filters.items()}
            enabled = [n for n, spec in filters.items() if spec.default_enabled]
            # 주파수를 아는 주기 노이즈가 있으면 notch도 그 주파수로 비교
            for noise in chosen:
                for p in noise.params:
                    if p.name == "frequency_hz" and "notch" in filters and p.resolve() < sampling_rate / 2:
                        settings["notch"]["frequency_hz"] = p.resolve()
                        enabled.append("notch")
            plans = [(name,) for name in enabled]
            plans += [c for c in chains if all(n in enabled for n in c)]

            totals = {plan: [] for plan in plans}
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                y = np.array(reference, dtype=float)
                for noise in chosen:
                    y += noise.function(t, rng, **{p.name: p.resolve() for p in noise.params})
                before = np.sqrt(np.mean((y - reference) ** 2))
                for plan in plans:
                    out = y
                    for name in plan:
                        out = manager.apply(name, out, sampling_rate, **settings[name])
                    after = np.sqrt(np.mean((out - reference) ** 2))
                    totals[plan].append((after - before) / before * 100 if before > 1e-12 else 0.0)

            rows.append({"experiment": experiment.label, "noise": noise_label,
                         "changes": {"+".join(p): float(np.mean(v)) for p, v in totals.items()}})
    return rows
