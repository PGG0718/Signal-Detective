"""새 필터: 함수와 SPEC을 담은 파일을 filters에 추가합니다."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class FilterSpec:
    name: str
    function: Callable
    requires_uniform_sampling: bool
    description: str
    label: str = ""
    params: tuple = ()
    needs_sampling_rate: bool = False
    default_enabled: bool = True
    tune: Callable | None = None  # (fs, n) -> (파라미터 이름, 후보 목록)
    order: int = 100


def window_grid(sampling_rate, sample_count):
    return "window_size", list(range(3, min(51, sample_count) + 1, 2))
