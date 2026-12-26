import numpy as np

from core.plugins import Param
from experiment_profiles.base_profile import BaseExperimentProfile
from signal_generator.rc_circuit import rc_charging, rc_discharging

_RC = (Param("resistance", "저항 (Ω)", 1000.0, 1.0),
       Param("capacitance", "커패시턴스 (F)", 0.001, 1e-9))


class _RCFit:
    """R은 고정하고 C로 시정수를 맞춤 (신호만으로는 R과 C를 나눌 수 없음)."""

    levels = ()  # (시작 전압 이름, 끝 전압 이름)

    def fit_bounds(self, time, values):
        span = max(float(np.ptp(values)), 1e-3)
        low, high = float(values.min()) - span, float(values.max()) + span
        duration = float(time[-1])
        return {"capacitance": (duration * 1e-6, duration * 2e-3),
                self.levels[0]: (low, high), self.levels[1]: (low, high)}

    def starts(self, time, values):
        k = max(3, len(values) // 20)
        first, last = float(np.median(values[:k])), float(np.median(values[-k:]))
        return [{"capacitance": float(time[-1]) * f / 1000, self.levels[0]: first, self.levels[1]: last}
                for f in (0.05, 0.2, 0.6)]

    def plausible(self, params, time):
        tau = params["resistance"] * params["capacitance"]
        step = params[self.levels[1]] - params[self.levels[0]]
        return tau < 1.5 * time[-1] and step * self.direction > 0

    def describe(self, params):
        return {"시정수 τ (s)": params["resistance"] * params["capacitance"],
                "시작 전압 (V)": params[self.levels[0]], "끝 전압 (V)": params[self.levels[1]]}


class RCCharging(_RCFit, BaseExperimentProfile):
    name, label, unit, order = "rc_charging", "RC 회로 충전", "V", 1
    levels, direction = ("initial_voltage", "input_voltage"), 1
    parameters = _RC + (Param("input_voltage", "입력 전압 (V)", 1.0, 0.0),
                        Param("initial_voltage", "초기 전압 (V)", 0.0, 0.0))

    def reference(self, time, parameters):
        return rc_charging(time, **parameters)


class RCDischarging(_RCFit, BaseExperimentProfile):
    name, label, unit, order = "rc_discharging", "RC 회로 방전", "V", 2
    levels, direction = ("initial_voltage", "final_voltage"), -1
    parameters = _RC + (Param("initial_voltage", "초기 전압 (V)", 1.0, 0.0),
                        Param("final_voltage", "최종 전압 (V)", 0.0, 0.0))

    def reference(self, time, parameters):
        return rc_discharging(time, **parameters)
