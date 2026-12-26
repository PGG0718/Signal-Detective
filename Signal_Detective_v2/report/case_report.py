"""Investigation report: signal, clues, suspects, checks, action, reliability."""

from io import BytesIO
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from evaluation.improvement import improvement_rows, summary_sentence
from report.export import FONT
from visualization.signal_plots import plot_signal
from visualization.spectrum_plots import plot_spectrum


def signal_sentence(result):
    best = result["best"]
    if not best:
        return "알 수 없는 신호입니다. 등록된 실험 모델 중 충분히 맞는 것이 없습니다."
    values = ", ".join(f"{k} = {v:.3g}" for k, v in best["description"].items())
    return f"{best['experiment'].label} 신호로 보입니다. 추정값: {values}"


def export_case(path, signal, result, reliability=None):
    styles = getSampleStyleSheet()
    for name in ("Title", "Heading2", "BodyText"):
        styles[name].fontName = FONT

    def text(value, style="BodyText"):
        return Paragraph(escape(str(value)), styles[style])

    def table(rows):
        data = [[text(k) for k in rows[0]]] + [[text(v) for v in r.values()] for r in rows]
        t = Table(data, colWidths=[180 * mm / len(rows[0])] * len(rows[0]), repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                               ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    def picture(figure):
        image = BytesIO()
        figure.savefig(image, format="png", dpi=150)
        plt.close(figure)
        image.seek(0)
        return Image(image, width=180 * mm, height=72 * mm)

    known = bool(result["best"])
    story = [text("노이즈 수사 보고서", "Title"),
             text("1. 신호의 정체", "Heading2"), text(signal_sentence(result))]

    story.append(text("2. 단서와 용의자" + ("" if known else " (신호를 몰라 참고용)"), "Heading2"))
    if not result["suspects"]:
        story.append(text("뚜렷한 용의자가 없습니다."))
    for number, s in enumerate(result["suspects"], 1):
        story += [text(f"용의자 {number}: {s['label']}"), text(f"단서: {s['evidence']}"),
                  text(f"확인 실험: {s['check']}"), text(f"회로 대책: {s['hardware']}"), Spacer(1, 3 * mm)]
    story.append(text("위 용의자는 신호 모양만으로 추정한 것이며 확인 실험 전에는 확정할 수 없습니다."))

    story.append(text("3. 감쇠 조치", "Heading2"))
    if result["steps"]:
        story.append(text(" → ".join(result["steps"])))
        story.append(picture(plot_signal(signal.time, signal.values, signal.reference, result["output"])))
        if signal.reference is not None:
            rows = improvement_rows(signal, result["output"])
            story += [text(summary_sentence(rows)), table(rows)]
        else:
            before = (signal.values - result["baseline"]).std()
            after = (result["output"] - result["baseline"]).std()
            story.append(text(f"추정 신호 주변의 흔들림: {before:.3g} → {after:.3g} "
                              "(정답이 없어 추정 신호를 기준으로 한 값)"))
    else:
        story.append(text("자동 조치를 하지 않았습니다."))
        story.append(picture(plot_signal(signal.time, signal.values, signal.reference)))
    story.append(picture(plot_spectrum(signal.values, result["sampling_rate"],
                                       result["output"] if result["steps"] else None)))

    story.append(text("4. 이 수사를 얼마나 믿을 수 있나", "Heading2"))
    if reliability:
        story += [text("정답을 아는 모의 시험 결과입니다. 실제 측정 데이터에서의 정확도는 아닙니다."),
                  table(reliability)]
    else:
        story.append(text("신뢰도 시험을 실행하지 않았습니다."))

    SimpleDocTemplate(path, pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm,
                      topMargin=15 * mm, bottomMargin=15 * mm).build(story)
