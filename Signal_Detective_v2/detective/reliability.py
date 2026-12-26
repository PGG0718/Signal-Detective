"""Exam with known answers: how often is the detective right? (synthetic data only)"""

import numpy as np

from detective.investigate import investigate
from experiment_profiles.registry import experiments

FS, DURATION = 200.0, 5.0


def _signal(name, t, rng):
    if name == "rc_charging":
        return 1 - np.exp(-t / rng.uniform(0.3, 1.5))
    if name == "rc_discharging":
        return np.exp(-t / rng.uniform(0.3, 1.5))
    if name == "pendulum":
        return 0.3 * np.exp(-rng.uniform(0.05, 0.4) * t) * np.cos(2 * np.pi * rng.uniform(0.6, 2.0) * t)
    if name == "unknown_square":
        return 0.5 * np.sign(np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t))
    return np.abs((t * rng.uniform(0.5, 1.0)) % 2 - 1)  # 삼각파


def run_exam(trials=8, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, DURATION, 1 / FS)
    known = [e.name for e in experiments() if e.name in ("rc_charging", "rc_discharging", "pendulum")]
    causes = ["broadband", "impulse", "mains", "periodic", "quantization"]
    identified = total_known = rejected = total_unknown = 0
    def empty():
        return {c: {"present": 0, "hit": 0, "absent": 0, "false": 0} for c in causes}

    # 신호를 식별한 경우와 못 한 경우는 믿을 수 있는 정도가 달라 따로 셈
    tallies = {True: empty(), False: empty()}

    for signal_name in known + ["unknown_square", "unknown_triangle"]:
        for trial in range(trials):
            for extra in ("none", "impulse", "mains", "periodic", "quantization"):
                clean = _signal(signal_name, t, rng)
                y = clean + rng.normal(0, 0.01, len(t))
                truth = {"broadband"}
                if extra == "impulse":
                    index = rng.choice(len(t), 10, replace=False)
                    y[index] += rng.choice([-0.3, 0.3], 10)
                elif extra in ("mains", "periodic"):
                    f = 60.0 if extra == "mains" else rng.uniform(12, 45)
                    y += 0.05 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
                elif extra == "quantization":
                    y = np.round(y / 0.05) * 0.05
                    truth = set()  # 계단 오차가 무작위 잡음을 덮음
                if extra != "none":
                    truth.add(extra)

                result = investigate(t, y)
                found = {s["name"] for s in result["suspects"]}
                if signal_name.startswith("unknown"):
                    total_unknown += 1
                    rejected += result["best"] is None
                else:
                    total_known += 1
                    identified += bool(result["best"]) and result["best"]["experiment"].name == signal_name
                tally = tallies[bool(result["best"])]
                for cause in causes:
                    if extra == "quantization" and cause == "broadband":
                        continue
                    row = tally[cause]
                    if cause in truth:
                        row["present"] += 1
                        row["hit"] += cause in found
                    else:
                        row["absent"] += 1
                        row["false"] += cause in found

    return {"identified": identified, "total_known": total_known, "rejected": rejected,
            "total_unknown": total_unknown, "causes": tallies}


def reliability_rows(exam, labels):
    def rate(a, b):
        return f"{a / b * 100:.0f}% ({a}/{b})" if b else "-"
    rows = [{"시험 항목": "아는 신호 맞히기", "정답률": rate(exam["identified"], exam["total_known"]), "오경보": "-"},
            {"시험 항목": "모르는 신호를 모른다고 하기", "정답률": rate(exam["rejected"], exam["total_unknown"]), "오경보": "-"}]
    for identified, title in ((True, "신호 식별 시"), (False, "신호 모름")):
        for name, r in exam["causes"][identified].items():
            if r["present"] or r["absent"]:
                rows.append({"시험 항목": f"[{title}] {labels.get(name, name)}",
                             "정답률": rate(r["hit"], r["present"]),
                             "오경보": rate(r["false"], r["absent"])})
    return rows
