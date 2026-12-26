import io

import matplotlib.pyplot as plt
import streamlit as st

from core.plugins import specs
from detective.investigate import investigate
from detective.reliability import reliability_rows, run_exam
from evaluation.improvement import improvement_rows, summary_sentence
from experiment_profiles.registry import experiments
from report.case_report import export_case, signal_sentence
from visualization.signal_plots import plot_signal


@st.cache_data(show_spinner=False)
def _exam_rows():
    labels = {c.name: c.label for c in specs("detective.clues")}
    return reliability_rows(run_exam(), labels)


def detective_page(s):
    st.subheader("노이즈 수사")
    options = {e.name: e.label for e in experiments()}
    chosen = st.selectbox("신호의 종류", [None] + list(options),
                          format_func=lambda n: "자동으로 추리" if n is None else options[n])

    if st.button("수사 시작", type="primary"):
        try:
            st.session_state.case = (chosen, s, investigate(s.time, s.values, chosen))
        except Exception as error:
            st.error(str(error))

    st.markdown("**신뢰도 시험**")
    st.caption("정답을 아는 모의 문제 200개를 풀어요. 1분 정도 걸릴 수 있어요.")
    if st.button("신뢰도 시험 실행"):
        with st.spinner("시험 중..."):
            st.session_state.exam = _exam_rows()
    rows = st.session_state.get("exam")
    if rows:
        st.table(rows)
        st.caption("모의 데이터 결과이며 실제 측정에서의 정확도는 아니에요.")

    case = st.session_state.get("case")
    if not case or case[0] != chosen or case[1] is not s:
        return
    result = case[2]

    st.subheader("1. 신호의 정체")
    (st.success if result["best"] else st.warning)(signal_sentence(result))

    st.subheader("2. 용의자")
    if not result["best"]:
        st.caption("신호를 몰라서 아래 용의자는 참고용이고, 자동 감쇠는 하지 않아요. 종류를 알면 위에서 골라 주세요.")
    for suspect in result["suspects"]:
        with st.expander(f"{suspect['label']}: {suspect['evidence']}", expanded=True):
            st.write("확인 실험: " + suspect["check"])
            st.write("회로 대책: " + suspect["hardware"])
    if not result["suspects"]:
        st.write("뚜렷한 용의자가 없어요.")

    st.subheader("3. 감쇠 결과")
    output = result["output"] if result["steps"] else None
    if result["steps"]:
        st.write(" → ".join(result["steps"]))
    figure = plot_signal(s.time, s.values, s.reference, output)
    st.pyplot(figure)
    plt.close(figure)
    if output is not None and s.reference is not None:
        improved = improvement_rows(s, output)
        st.info(summary_sentence(improved))
        st.table(improved)

    buffer = io.BytesIO()
    export_case(buffer, s, result, rows)
    st.download_button("수사 보고서 PDF", buffer.getvalue(), "case_report.pdf", "application/pdf")
