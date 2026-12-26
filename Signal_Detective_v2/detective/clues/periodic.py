from detective.clues.base import Clue, is_mains


def detect(case):
    found = [f"{f:.1f} Hz (진폭 {a:.3g})" for f, a in case.tones if not is_mains(f, case.sampling_rate)]
    return ("특정 주파수의 봉우리: " + ", ".join(found)) if found else None


SPEC = Clue("periodic", "주변 장치의 주기 간섭", detect,
            "모터, 스위칭 전원 같은 주변 장치를 하나씩 끄고 다시 측정해 봉우리가 사라지는지 보세요.",
            "원인 장치와 거리를 두고, 전원에 디커플링 커패시터를 추가하세요.", order=2)
