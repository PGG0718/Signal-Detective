"""Parameter declarations and automatic discovery of plug-in modules."""

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: Any  # 값 또는 sampling_rate를 받는 함수
    minimum: float | None = None
    maximum: float | None = None
    kind: str = "float"  # "float" 또는 "int"
    is_frequency: bool = False  # 에일리어싱 경고 대상

    def resolve(self, sampling_rate=None):
        return self.default(sampling_rate) if callable(self.default) else self.default


def modules(package_name):
    """Import every module in a package, in name order."""
    package = importlib.import_module(package_name)
    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda i: i.name):
        yield importlib.import_module(f"{package_name}.{info.name}")


def specs(package_name):
    """Collect the SPEC object of every module that declares one."""
    found = [m.SPEC for m in modules(package_name) if hasattr(m, "SPEC")]
    return sorted(found, key=lambda s: (getattr(s, "order", 100), s.name))
