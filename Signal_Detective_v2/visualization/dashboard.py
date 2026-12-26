"""Streamlit UI; analysis engine remains independent of Streamlit."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core.models import SignalData
from core.pipeline import AnalysisPipeline
from core.plugins import specs
from data_input.loader import load_csv, read_table
from data_input.preprocessor import DataPreprocessor
from evaluation.benchmark import run_benchmark
from evaluation.improvement import improvement_rows, summary_sentence
from evaluation.tuner import tune_filters
from experiment_profiles.registry import experiments
from filter_manager.registry import FilterRegistry
from report.export import export_csv, export_pdf, export_png
from report.labels import comparison_rows, feature_rows, filter_label, noise_sentences, reduction
from visualization.detective_page import detective_page
from visualization.comparison_plots import plot_filter_comparison
from visualization.signal_plots import plot_residual, plot_signal
from visualization.spectrum_plots import plot_spectrum


def show(figure):
    st.pyplot(figure)
    plt.close(figure)


def spectrum_section(s, ranking=()):
    st.subheader("주파수 스펙트럼")
    if not s.sampling_rate or s.sample_count < 16:
        st.caption("측정 간격이 일정하고 데이터가 16개 이상일 때 볼 수 있어요.")
        return
    filtered = None
    if ranking:
        signals = {r["filter"]: r["signal"] for r in ranking}
        chosen = st.selectbox("비교할 필터", list(signals), format_func=filter_label)
        filtered = signals[chosen]
    show(plot_spectrum(s.values, s.sampling_rate, filtered, s.reference))
    st.caption("솟은 곳이 강한 주파수 성분이에요. 필터 후 낮아진 구간이 줄어든 성분이에요. "
               "솟았다고 모두 노이즈는 아니에요.")


def inputs(params, prefix, sampling_rate=None):
    """Create one input widget per declared parameter."""
    values = {}
    for column, p in zip(st.columns(max(1, len(params))), params):
        key = f"{prefix}_{p.name}"
        cast = int if p.kind == "int" else float
        st.session_state.setdefault(key, cast(p.resolve(sampling_rate)))
        options = {}
        if p.minimum is not None:
            options["min_value"] = cast(p.minimum)
        if p.maximum is not None:
            options["max_value"] = cast(p.maximum)
        if p.kind == "float":
            options["format"] = "%.6g"
        values[p.name] = column.number_input(p.label, key=key, **options)
    return values


def store(signal):
    st.session_state.signal = signal
    for key in list(st.session_state):
        if key.startswith("f_") or key in ("analysis", "tuning", "params", "case"):
            del st.session_state[key]


def data_page():
    mode = st.radio("데이터 유형", ["CSV 업로드", "실험 시뮬레이션"], horizontal=True)
    if mode == "CSV 업로드":
        csv_input()
    else:
        simulation_input()

    s = st.session_state.get("signal")
    if s is None:
        return

    a, b, c = st.columns(3)
    a.metric("데이터 개수", s.sample_count)
    b.metric("샘플링 주파수", f"{s.sampling_rate:.4g} Hz" if s.sampling_rate else "불규칙")
    c.metric("기준 신호", "있음" if s.reference is not None else "없음")
    show(plot_signal(s.time, s.values, s.reference))

    for issue in AnalysisPipeline().validator.validate(s).issues:
        (st.error if issue.severity == "error" else st.warning)(issue.message)


def csv_input():
    up = st.file_uploader("CSV 파일", type=["csv"])
    if up is None:
        return
    try:
        columns = list(read_table(up).columns)
        c1, c2, c3 = st.columns(3)
        tc = c1.selectbox("시간 열", columns)
        vc = c2.selectbox("측정값 열", columns, index=min(1, len(columns) - 1))
        rc = c3.selectbox("기준 신호 열 (선택)", ["없음"] + columns)
        unit = st.text_input("측정값 단위 (선택)", placeholder="V, rad, m ...")
        time_unit = st.selectbox("시간 열의 단위", ["s", "ms", "us"], help="us는 마이크로초")
        missing = st.selectbox("결측치 처리", ["그대로", "해당 행 제거", "선형 보간"])
        if st.button("데이터 불러오기"):
            loaded = load_csv(up, tc, vc, None if rc == "없음" else rc,
                              signal_unit=unit, time_unit=time_unit)
            if missing == "해당 행 제거":
                loaded = DataPreprocessor().remove_non_finite(loaded)
            elif missing == "선형 보간":
                loaded = DataPreprocessor().interpolate_missing_values(loaded)
            store(loaded)
            st.success("데이터를 불러왔어요.")
    except Exception as error:
        st.error(f"CSV 파일을 읽을 수 없어요: {error}")


def simulation_input():
    available = {e.label: e for e in experiments()}
    experiment = available[st.selectbox("실험", list(available))]

    c1, c2 = st.columns(2)
    duration = c1.number_input("측정 시간 (s)", min_value=0.1, value=5.0)
    fs = c2.number_input("샘플링 주파수 (Hz)", min_value=2.0, value=100.0)
    settings = inputs(experiment.parameters, f"sim_{experiment.name}")

    st.markdown("**넣을 노이즈**")
    chosen = []
    for spec in specs("noise_models"):
        if st.checkbox(spec.label, value=spec.name == "gaussian", key=f"noise_{spec.name}"):
            chosen.append((spec, inputs(spec.params, f"noise_{spec.name}")))

    frequencies = [(p.label, settings[p.name]) for p in experiment.parameters if p.is_frequency]
    frequencies += [(f"{spec.label} {p.label}", values[p.name])
                    for spec, values in chosen for p in spec.params if p.is_frequency]
    for label, f in frequencies:
        if f >= fs / 2:
            apparent = abs(f - fs * round(f / fs))
            st.warning(f"에일리어싱 주의: {label} {f:g} Hz는 샘플링 주파수의 절반({fs / 2:g} Hz) 이상이라 "
                       f"{apparent:g} Hz로 보여요. 샘플링 주파수를 {2 * f:g} Hz보다 높게 하세요.")

    if st.button("시뮬레이션 생성"):
        try:
            t = np.arange(0, duration, 1 / fs)
            reference = experiment.reference(t, settings)
            rng = np.random.default_rng(42)
            measured = np.array(reference, dtype=float)
            for spec, values in chosen:
                measured += spec.function(t, rng, **values)
            store(SignalData(t, measured, reference, experiment.name, experiment.unit, "s",
                             {**settings, "noise": {spec.name: v for spec, v in chosen}}))
            st.success("시뮬레이션을 만들었어요.")
        except Exception as error:
            st.error(str(error))


def noise_page(s):
    try:
        noise = AnalysisPipeline().noise.analyze(s.time, s.values)
    except Exception as error:
        st.error(str(error))
        return
    st.subheader("분석 결과")
    for sentence in noise_sentences(noise):
        st.info(sentence)
    st.table(feature_rows(noise["features"]))
    spectrum_section(s)
    st.caption("자동 분석은 참고용이에요. 그래프도 함께 확인하세요.")
    with st.expander("전체 원본 수치 보기"):
        st.json(noise)


def apply_best(results):
    for name, result in results.items():
        st.session_state[f"f_{name}_{result['parameter']}"] = result["best_value"]
    st.session_state.analysis = None


def tuning_section(s):
    if s.reference is None:
        st.caption("최적 설정 찾기는 기준 신호가 있을 때만 쓸 수 있어요.")
        return
    if st.button("최적 설정 찾기"):
        try:
            st.session_state.tuning = tune_filters(AnalysisPipeline().filters, s.time, s.values, s.reference)
        except Exception as error:
            st.error(str(error))
    results = st.session_state.get("tuning")
    if not results:
        return
    st.table([{"필터": filter_label(n), "최적 설정": f"{r['best_value']:.4g}",
               "평균 오차 RMSE": f"{r['best_rmse']:.3g}"} for n, r in results.items()])
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3), squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        x, y = zip(*r["curve"])
        ax.plot(x, y)
        ax.plot(r["best_value"], r["best_rmse"], "o")
        ax.set(title=name, xlabel=r["parameter"], ylabel="RMSE")
    fig.tight_layout()
    show(fig)
    for name, r in results.items():
        if r["at_boundary"]:
            st.warning(f"{filter_label(name)}: 최적값이 탐색 범위 끝에 있어요.")
    st.caption("이 데이터에 맞춘 값이라 다른 데이터에서는 다를 수 있어요.")
    st.button("최적값 적용", on_click=apply_best, args=(results,))


def improvement_section(s, rec):
    st.subheader("노이즈가 있을 때보다 무엇이 달라졌나")
    if s.reference is None:
        st.caption("기준 신호가 없어 좋아졌는지는 판단할 수 없어요. 위 표의 변화량만 참고하세요.")
        return
    signals = {r["filter"]: r["signal"] for r in rec["ranking"]}
    if not signals:
        return
    name = st.selectbox("살펴볼 필터", list(signals), format_func=filter_label)
    rows = improvement_rows(s, signals[name])
    st.info(summary_sentence(rows))
    st.table(rows)


def benchmark_page():
    st.subheader("전체 비교표")
    st.caption("모든 실험 × 노이즈 × 필터를 기본 설정값으로 비교해요. 숫자는 노이즈 신호 대비 "
               "평균 오차(RMSE) 변화율이며, 음수일수록 좋아요. 5개 노이즈 시드의 평균이에요.")
    c1, c2 = st.columns(2)
    duration = c1.number_input("측정 시간 (s)", min_value=1.0, max_value=60.0, value=5.0)
    fs = c2.number_input("샘플링 주파수 (Hz)", min_value=20.0, max_value=2000.0, value=100.0)
    if st.button("비교표 만들기", type="primary"):
        try:
            st.session_state.benchmark = run_benchmark(duration, fs)
        except Exception as error:
            st.error(str(error))
    rows = st.session_state.get("benchmark")
    if not rows:
        return
    names = list(dict.fromkeys(n for r in rows for n in r["changes"]))
    table = []
    for r in rows:
        best = min(r["changes"], key=r["changes"].get)
        line = {"실험": r["experiment"], "노이즈": r["noise"],
                "가장 좋은 필터": filter_label(best) if r["changes"][best] < 0 else "필터 미적용"}
        line.update({filter_label(n): f"{r['changes'][n]:+.0f}%" if n in r["changes"] else "-" for n in names})
        table.append(line)
    frame = pd.DataFrame(table)
    st.dataframe(frame, hide_index=True)
    st.caption("notch는 주기 노이즈의 주파수를 안다고 가정할 때만 비교해요. 설정을 최적화하면 순위가 달라질 수 있어요.")
    st.download_button("비교표 CSV 다운로드", frame.to_csv(index=False).encode("utf-8-sig"),
                       "benchmark.csv", "text/csv")


def filter_page(s):
    params = {}
    with st.expander("필터 설정", expanded=True):
        for name, spec in FilterRegistry().all().items():
            st.markdown(f"**{spec.label or name}**")
            if not spec.default_enabled and not st.checkbox(f"{spec.label or name} 필터 사용", key=f"f_use_{name}"):
                continue
            params[name] = inputs(spec.params, f"f_{name}", s.sampling_rate)

    st.markdown("**필터 조합 (순서대로 적용)**")
    c1, c2 = st.columns(2)
    names = [None] + list(params)
    st.session_state.setdefault("f_chain_first", "median")
    st.session_state.setdefault("f_chain_second", "low_pass")
    for key in ("f_chain_first", "f_chain_second"):
        if st.session_state[key] not in names:
            st.session_state[key] = None
    label = lambda n: "사용 안 함" if n is None else filter_label(n)
    first = c1.selectbox("첫 번째", names, format_func=label, key="f_chain_first")
    second = c2.selectbox("두 번째", names, format_func=label, key="f_chain_second")
    if first and second:
        params["chains"] = [(first, second)]

    if st.session_state.get("params") != params:
        st.session_state.analysis = None

    tuning_section(s)

    if st.button("전체 필터 평가 및 추천", type="primary"):
        try:
            st.session_state.analysis = AnalysisPipeline().analyze(s, params)
            st.session_state.params = params
        except Exception as error:
            st.error(str(error))

    a = st.session_state.get("analysis")
    if not a:
        return
    rec = a["recommendation"]
    best = next((r for r in rec["ranking"] if r["filter"] == rec["recommended"]), None)

    st.subheader("결과")
    if best:
        st.success(f"추천 필터: {filter_label(best['filter'])} (원본 대비 오차 {reduction(best['metrics'])})")
    else:
        st.info(rec["recommendation_reason"])
    if best and rec["uncertain"]:
        st.warning("상위 필터의 차이가 작아 추천이 확실하지 않아요.")
    st.table(comparison_rows(rec["ranking"], s.signal_unit))
    improvement_section(s, rec)
    for item in rec["all_candidates"]:
        if "excluded_reason" in item and item["filter"] in params:
            st.warning(f"{filter_label(item['filter'])} 제외: {item['excluded_reason']}")
    st.caption(rec["caveat"])
    show(plot_filter_comparison(s.time, s.values, rec["ranking"], s.reference))
    if best and s.reference is not None:
        show(plot_residual(s.time, s.reference, best["signal"]))
    spectrum_section(s, rec["ranking"])


def export_page(s):
    a = st.session_state.get("analysis")
    if a is None:
        st.warning("필터 평가를 먼저 완료해 주세요.")
        return
    names = {"overview": "입력 데이터", "noise": "노이즈 분석", "ranking": "필터 비교", "limitations": "주의할 점"}
    sections = st.multiselect("PDF 포함 항목", list(names), default=list(names), format_func=names.get)
    signals = {r["filter"]: r["signal"] for r in a["recommendation"]["ranking"]}
    options = [None] + list(signals)
    chosen = st.selectbox("CSV/PNG에 담을 필터", options,
                          index=options.index(a["recommendation"]["recommended"]),
                          format_func=lambda n: "필터 미적용" if n is None else filter_label(n))
    best = signals.get(chosen)

    c1, c2, c3 = st.columns(3)
    b = io.BytesIO()
    export_csv(b, s, best)
    c1.download_button("CSV 다운로드", b.getvalue(), "signal_results.csv", "text/csv")
    b = io.BytesIO()
    export_pdf(b, s, a, sections)
    c2.download_button("PDF 다운로드", b.getvalue(), "analysis_report.pdf", "application/pdf")
    figure = plot_signal(s.time, s.values, s.reference, best)
    b = io.BytesIO()
    export_png(b, figure)
    plt.close(figure)
    c3.download_button("PNG 다운로드", b.getvalue(), "signal_plot.png", "image/png")


def run_dashboard():
    st.set_page_config(page_title="Signal Detective v2", page_icon="🔎", layout="wide")
    st.title("🔎 Signal Detective v2")
    st.caption("실험 신호 분석 · 복원 필터 비교 · 근거 기반 추천")

    # 페이지를 옮겨도 필터 설정이 유지되도록 다시 저장
    for key in list(st.session_state):
        if key.startswith("f_"):
            st.session_state[key] = st.session_state[key]

    pages = {"데이터 입력": None, "노이즈 수사": detective_page, "노이즈 분석": noise_page,
             "필터 비교 및 추천": filter_page, "결과 내보내기": export_page,
             "전체 비교표": None}
    page = st.sidebar.radio("메뉴", list(pages))
    if page == "데이터 입력":
        data_page()
    elif page == "전체 비교표":
        benchmark_page()
    elif st.session_state.get("signal") is None:
        st.warning("먼저 데이터를 입력해 주세요.")
    else:
        pages[page](st.session_state.signal)
