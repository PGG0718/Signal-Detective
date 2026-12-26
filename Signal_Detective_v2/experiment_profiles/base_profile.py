from abc import ABC, abstractmethod


class BaseExperimentProfile(ABC):
    """새 실험: 이 클래스를 상속한 파일을 experiment_profiles에 추가합니다."""

    name = "base"
    label = None  # label이 있어야 화면에 나타남
    unit = ""
    parameters = ()
    order = 100

    @abstractmethod
    def reference(self, time, parameters):
        raise NotImplementedError

    def metrics(self, time, values):
        return {}

    # --- 신호 식별용: 정의하면 수사 대상에 자동으로 포함됨 ---
    def fit_bounds(self, time, values):
        """{파라미터 이름: (최소, 최대)}. 비어 있으면 식별하지 않음."""
        return {}

    def starts(self, time, values):
        return []

    def plausible(self, params, time):
        return True

    def describe(self, params):
        return {}
