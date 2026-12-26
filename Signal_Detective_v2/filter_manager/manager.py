
"""Manage filter candidates and filter execution."""

import numpy as np

from filter_manager.registry import FilterRegistry


class FilterManager:
    """Provide a consistent interface for available filters."""

    def __init__(self, registry=None):
        self.registry = registry or FilterRegistry()

    def candidates(self, sampling_rate):
        """Return available filters and their applicability."""

        results = []

        for spec in self.registry.all().values():

            applicable = (
                not spec.requires_uniform_sampling
                or sampling_rate is not None
            )

            results.append({
                "name": spec.name,
                "description": spec.description,
                "applicable": applicable,
                "reason": (
                    None
                    if applicable
                    else "균일한 샘플링 데이터가 필요합니다."
                ),
            })

        return results

    def apply(
        self,
        name,
        values,
        sampling_rate=None,
        **params,
    ):
        """Apply a registered filter."""

        try:
            spec = self.registry.get(name)
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"등록되지 않은 필터입니다: {name}"
            ) from error

        x = np.asarray(values, dtype=float)

        if x.ndim != 1 or len(x) == 0:
            raise ValueError(
                "필터 입력은 비어 있지 않은 1차원 배열이어야 합니다."
            )

        if not np.all(np.isfinite(x)):
            raise ValueError(
                "필터 입력에 유효하지 않은 값이 있습니다."
            )

        if (
            spec.requires_uniform_sampling
            and sampling_rate is None
        ):
            raise ValueError(
                f"{name} 필터는 균일한 샘플링 데이터가 필요합니다."
            )

        if spec.needs_sampling_rate:
            params["sampling_rate"] = sampling_rate

        result = spec.function(x, **params)

        result = np.asarray(result, dtype=float)

        if (
            result.ndim != 1
            or len(result) != len(x)
            or not np.all(np.isfinite(result))
        ):
            raise ValueError(
                f"{name} 필터의 출력 데이터가 올바르지 않습니다."
            )

        return result
