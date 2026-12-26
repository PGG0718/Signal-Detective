from detective.clues.base import Clue


def detect(case):
    count = int(case.impulses.sum())
    if count / len(case.values) <= 0.002:
        return None
    return f"주변보다 크게 튄 값이 {count}개"


SPEC = Clue("impulse", "접촉 불량 또는 스위칭 잡음", detect,
            "배선을 고정하고 다시 측정하세요. 선을 살짝 흔들 때 튀는 값이 늘면 접촉 불량입니다.",
            "헐거운 점퍼선을 교체하고, 스위치 부근에 바이패스 커패시터를 다세요.", order=3)
