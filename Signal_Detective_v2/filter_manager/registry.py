
"""Central registry for signal restoration filters."""

from core.plugins import specs
from filters.base import FilterSpec


class FilterRegistry:
    """Store and manage available filter definitions."""

    def __init__(self):
        self._items = {}

        for spec in specs("filters"):
            self.register(spec)

    def all(self):
        """Return a copy of all registered filters."""
        return dict(self._items)

    def get(self, name):
        """Retrieve a filter by name."""

        if name not in self._items:
            raise ValueError(
                f"등록되지 않은 필터입니다: {name}"
            )

        return self._items[name]

    def register(self, spec):
        """Register a new filter definition."""

        if not isinstance(spec, FilterSpec):
            raise TypeError(
                "등록 객체는 FilterSpec이어야 합니다."
            )

        if not isinstance(spec.name, str) or not spec.name.strip():
            raise ValueError(
                "필터 이름은 비어 있을 수 없습니다."
            )

        if not callable(spec.function):
            raise TypeError(
                "필터 함수는 호출 가능한 객체여야 합니다."
            )

        if not isinstance(spec.requires_uniform_sampling, bool):
            raise TypeError(
                "requires_uniform_sampling은 bool이어야 합니다."
            )

        if not isinstance(spec.description, str):
            raise TypeError(
                "필터 설명은 문자열이어야 합니다."
            )

        if spec.name in self._items:
            raise ValueError(
                f"이미 등록된 필터입니다: {spec.name}"
            )

        self._items[spec.name] = spec
