"""Readable Korean text shared by the screen and the PDF."""

from filter_manager.registry import FilterRegistry


def filter_label(name):
    if "+" in name:
        return " → ".join(filter_label(part) for part in name.split("+"))
    try:
        return FilterRegistry().get(name).label or name
    except ValueError:
        return name


def number(value):
    return "-" if value is None else f"{value:.3g}"


def reduction(metrics):
    before = metrics.get("rmse_before")
    if not before or before <= 1e-12:
        return "-"
    change = (before - metrics["rmse_after"]) / before * 100
    return f"{change:.0f}% 감소" if change >= 0 else f"{-change:.0f}% 증가"


def comparison_rows(ranking, unit=""):
    u = f" ({unit})" if unit else ""
    rows = []
    for index, item in enumerate(ranking, 1):
        m = item["metrics"]
        if "rmse_after" in m:
            rows.append({"순위": index, "필터": filter_label(item["filter"]),
                         "평균 오차 RMSE" + u: number(m["rmse_after"]),
                         "원본 대비": reduction(m),
                         "평균 절대 오차" + u: number(m["mae_after"]),
                         "최대 오차" + u: number(m["max_error_after"])})
        else:
            rows.append({"필터": filter_label(item["filter"]),
                         "변동(표준편차) 변화" + u: number(m["std_change"]),
                         "평균 이동" + u: number(m["mean_shift"]),
                         "범위 변화" + u: number(m["range_change"])})
    return rows


def noise_sentences(noise):
    hints = noise["classification"]["hints"]
    evidence = noise["classification"].get("evidence", {})
    text = []
    if "insufficient_data" in hints:
        text.append("데이터가 16개보다 적어 노이즈를 분류할 수 없어요.")
    if "non_uniform_sampling" in hints:
        text.append("측정 간격이 일정하지 않아 주파수 분석을 하지 않았어요.")
    if "impulse_like" in hints:
        text.append(f"갑자기 튀는 값이 있어요 (전체의 {evidence['impulse_ratio'] * 100:.1f}%). 중앙값 필터를 비교해 보세요.")
    if "periodic_or_tonal_component" in hints:
        text.append(f"약 {evidence['dominant_frequency_hz']:.3g} Hz의 주기 성분이 보여요. 신호 자체가 아닌지 확인한 뒤 notch를 써 보세요.")
    if "broadband_or_unclassified" in hints:
        text.append("뚜렷한 충격성이나 주기성 노이즈는 보이지 않아요.")
    return text


def feature_rows(features, unit=""):
    names = [("sample_count", "데이터 개수"), ("mean", "평균"), ("std", "표준편차"),
             ("range", "값의 범위"), ("residual_std", "노이즈 크기 추정(추세 제거 후 표준편차)"),
             ("sampling_interval_mean", "평균 측정 간격")]
    return [{"항목": label, "값": str(features[key]) if key == "sample_count" else number(features[key])}
            for key, label in names if key in features]
