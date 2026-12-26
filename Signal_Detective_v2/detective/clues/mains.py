from detective.clues.base import Clue, is_mains


def detect(case):
    found = []
    for frequency, amplitude in case.tones:
        true = is_mains(frequency, case.sampling_rate)
        if true:
            alias = "" if abs(true - frequency) < 1 else f" ({true:g} Hz가 낮게 접혀 보인 것일 수 있음)"
            found.append(f"{frequency:.1f} Hz에 진폭 {amplitude:.3g}의 봉우리{alias}")
    return ", ".join(found) or None


SPEC = Clue("mains", "전원선 간섭 (60 Hz 계열)", detect,
            "같은 실험을 배터리 전원으로 다시 측정하거나, 전원 어댑터에서 배선을 멀리해 보세요.",
            "배선을 짧게 꼬고 차폐선을 사용하고, 접지를 점검하세요.", order=1)
