
"""Empirical filter comparison and transparent recommendation."""

import numpy as np
from evaluation.evaluator import Evaluator


class FilterRecommender:
    def __init__(self, manager, evaluator=None):
        self.manager = manager
        self.evaluator = evaluator or Evaluator()

    def recommend(self, time, values, reference=None, manual_parameters=None):
        t = np.asarray(time, dtype=float)
        x = np.asarray(values, dtype=float)
        params = manual_parameters or {}

        if (
            t.ndim != 1 or x.ndim != 1 or len(t) != len(x)
            or len(x) < 3 or not np.all(np.isfinite(t))
            or not np.all(np.isfinite(x)) or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("시간과 신호 데이터가 올바르지 않습니다.")

        if reference is not None:
            reference = np.asarray(reference, dtype=float)
            if (
                reference.ndim != 1 or len(reference) != len(x)
                or not np.all(np.isfinite(reference))
            ):
                raise ValueError("기준 신호가 올바르지 않습니다.")

        dt = np.diff(t)
        fs = (
            1.0 / float(np.mean(dt))
            if np.allclose(dt, np.mean(dt), rtol=1e-3, atol=1e-9)
            else None
        )

        results = []
        outputs, used = {}, {}

        for item in self.manager.candidates(fs):
            name = item["name"]

            if not item["applicable"]:
                results.append({
                    "filter": name,
                    "excluded_reason": item["reason"],
                })
                continue

            spec = self.manager.registry.get(name)

            try:
                if not spec.default_enabled and name not in params:
                    raise ValueError("선택하지 않은 필터입니다.")

                given = params.get(name, {})
                settings = {}
                for param in spec.params:
                    value = given.get(param.name, param.resolve(fs))
                    settings[param.name] = int(value) if param.kind == "int" else float(value)

                y = self.manager.apply(name, x, fs, **settings)
                used[name] = settings

                y = np.asarray(y, dtype=float)
                if y.shape != x.shape or not np.all(np.isfinite(y)):
                    raise ValueError("필터 출력 데이터가 올바르지 않습니다.")

                results.append(self._describe(name, x, y, reference))

            except (ValueError, TypeError, KeyError) as exc:
                results.append({
                    "filter": name,
                    "excluded_reason": str(exc),
                })

        # 조합 필터: 앞 필터의 출력에 다음 필터를 적용
        for chain in params.get("chains", ()):
            name = "+".join(chain)
            try:
                if not all(step in used for step in chain):
                    raise ValueError("조합에 쓰는 필터를 모두 적용할 수 있어야 합니다.")
                y = x
                for step in chain:
                    y = self.manager.apply(step, y, fs, **used[step])
                results.append(self._describe(name, x, y, reference))
            except (ValueError, TypeError, KeyError) as exc:
                results.append({"filter": name, "excluded_reason": str(exc)})

        valid = [r for r in results if "signal" in r]
        if reference is not None:
            valid.sort(key=lambda r: r["score"])

        recommended = None
        uncertain = False
        score_gap = None

        if not valid:
            reason = "평가 가능한 필터가 없습니다."
        elif reference is None:
            reason = (
                "기준 신호가 없어 특정 필터를 추천하지 않습니다. "
                "그래프와 지표를 비교해 선택하세요."
            )
        elif valid[0]["metrics"]["rmse_improvement"] <= 1e-12:
            reason = "어떤 필터도 원본보다 오차를 줄이지 못해 필터 미적용을 권합니다."
        else:
            recommended = valid[0]["filter"]
            reason = (
                f"{recommended} 필터가 기준 신호와의 RMSE가 "
                "가장 낮아 추천되었습니다."
            )
            if len(valid) >= 2:
                first = valid[0]["score"]
                score_gap = valid[1]["score"] - first
                uncertain = score_gap <= 0.05 * max(abs(first), 1e-12)
            if uncertain:
                reason += " 단, 상위 필터 간 점수 차이가 작아 추천에 불확실성이 있습니다."

        return {
            "ranking": valid,
            "all_candidates": results,
            "recommended": recommended,
            "recommendation_reason": reason,
            "score_gap": score_gap,
            "uncertain": uncertain,
            "confidence": (
                "reference_based" if reference is not None else "comparison_only"
            ),
            "caveat": (
                "이론 기준 신호와 실제 신호의 차이도 평가 오차에 포함될 수 있습니다."
                if reference is not None
                else "기준 신호가 없는 비교는 복원 정확도를 알려주지 않습니다."
            ),
        }

    def _describe(self, name, x, y, reference):
        metrics = self.evaluator.evaluate(x, y, reference)

        if reference is not None:
            score = metrics["rmse_after"]
            before = metrics["rmse_before"]
            improvement = before - score
            improvement_rate = (
                improvement / before * 100 if before > 1e-12 else 0.0
            )
            components = {
                "reference_rmse": score,
                "rmse_improvement": improvement,
                "rmse_improvement_rate_percent": improvement_rate,
            }
            rationale = (
                "기준 신호와의 RMSE가 감소했습니다."
                if improvement > 1e-12
                else "기준 신호와의 오차가 개선되지 않았습니다."
            )

        else:
            # 정답이 없으면 어느 필터가 더 잘 복원했는지 판단할 수 없음
            score = None
            improvement_rate = None
            components = {}
            rationale = "기준 신호가 없어 변화량만 비교합니다."

        return {
            "filter": name,
            "score": None if score is None else float(score),
            "metrics": metrics,
            "score_components": components,
            "improvement_rate_percent": improvement_rate,
            "rationale": rationale,
            "signal": y,
            "reference_available": reference is not None,
        }
