"""User-triggered report and data exports."""
from xml.sax.saxutils import escape
from io import BytesIO
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from report.summary import build_summary
from evaluation.improvement import improvement_rows, summary_sentence
from experiment_profiles.registry import experiments
from report.labels import comparison_rows, feature_rows, filter_label, noise_sentences, reduction
from visualization.signal_plots import plot_signal
from visualization.spectrum_plots import plot_spectrum

FONT="HYSMyeongJo-Medium"
pdfmetrics.registerFont(UnicodeCIDFont(FONT))

def export_csv(path,signal,filtered=None):
    d={"time":signal.time,"measured":signal.values}
    if signal.reference is not None:d["reference"]=signal.reference
    if filtered is not None:d["filtered"]=filtered
    pd.DataFrame(d).to_csv(path,index=False)
def export_png(path,figure): figure.savefig(path,dpi=180,bbox_inches="tight")
def export_pdf(path,signal,analysis,sections=None):
    sections=set(["overview","noise","ranking","limitations"] if sections is None else sections)
    summary=build_summary(signal,analysis); styles=getSampleStyleSheet()
    for name in ("Title","Heading2","BodyText"): styles[name].fontName=FONT
    experiment={e.name:e.label for e in experiments()}.get(signal.experiment_type,signal.experiment_type)
    def text(value,style="BodyText"): return Paragraph(escape(str(value)),styles[style])
    def table(rows):
        data=[[text(k) for k in rows[0]]]+[[text(v) for v in r.values()] for r in rows]
        t=Table(data,colWidths=[180*mm/len(rows[0])]*len(rows[0]),repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.lightgrey),("GRID",(0,0),(-1,-1),.3,colors.grey),("VALIGN",(0,0),(-1,-1),"TOP")]))
        return t
    ranking=summary["ranking"]; best=summary["recommended_filter"]
    story=[text("Signal Detective v2 분석 보고서","Title"),Spacer(1,4*mm),text("결론","Heading2")]
    if best:
        top=next(r for r in ranking if r["filter"]==best)
        story.append(text(f"추천 필터: {filter_label(best)} (원본 대비 오차 {reduction(top['metrics'])})"))
    story.append(text(summary["recommendation_reason"] if not best else "기준 신호와의 RMSE가 가장 낮은 필터입니다."))
    if "overview" in sections:
        story += [text("입력 데이터","Heading2"),text(f"실험: {experiment} / 데이터 {signal.sample_count}개 / 단위: {signal.signal_unit or '미지정'}")]
    if "ranking" in sections and ranking:
        story += [text("필터 비교","Heading2"),table(comparison_rows(ranking,signal.signal_unit))]
        if signal.reference is not None:
            name=best or ranking[0]["filter"]
            output=next(r["signal"] for r in analysis["recommendation"]["ranking"] if r["filter"]==name)
            rows=improvement_rows(signal,output)
            story += [text(f"노이즈가 있을 때 대비 변화: {filter_label(name)}","Heading2"),text(summary_sentence(rows)),Spacer(1,2*mm),table(rows)]
        chosen=next((r for r in analysis["recommendation"]["ranking"] if r["filter"]==best),None)
        figure=plot_signal(signal.time,signal.values,signal.reference,None if chosen is None else chosen["signal"])
        image=BytesIO(); figure.savefig(image,format="png",dpi=150); plt.close(figure); image.seek(0)
        story += [Spacer(1,3*mm),Image(image,width=180*mm,height=72*mm)]
        if signal.sampling_rate and signal.sample_count>=16:
            figure=plot_spectrum(signal.values,signal.sampling_rate,None if chosen is None else chosen["signal"],signal.reference)
            image=BytesIO(); figure.savefig(image,format="png",dpi=150); plt.close(figure); image.seek(0)
            story += [Spacer(1,3*mm),Image(image,width=180*mm,height=72*mm)]
    if "noise" in sections:
        story += [text("노이즈 분석","Heading2")]+[text(x) for x in noise_sentences(summary["noise_analysis"])]
        story += [Spacer(1,2*mm),table(feature_rows(summary["noise_analysis"]["features"]))]
    if "limitations" in sections: story += [text("주의할 점","Heading2"),text(summary["caveat"])]
    SimpleDocTemplate(path,pagesize=A4,rightMargin=15*mm,leftMargin=15*mm,topMargin=15*mm,bottomMargin=15*mm).build(story)
