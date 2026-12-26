"""What changed between the noisy signal and the filtered one, versus the reference."""

import numpy as np


def _errors(reference, signal):
    error = signal - reference
    rmse = float(np.sqrt(np.mean(error ** 2)))
    power = float(np.mean((reference - reference.mean()) ** 2))
    snr = 10 * np.log10(power / rmse ** 2) if power > 1e-24 and rmse > 1e-12 else None
    jitter = float(np.std(np.diff(error))) if len(error) > 1 else 0.0
    return {"rmse": rmse, "mae": float(np.mean(np.abs(error))),
            "max": float(np.max(np.abs(error))), "jitter": jitter, "snr": snr}


def _tone(error, time, frequency):
    """Amplitude of one frequency in the error (least-squares sine fit)."""
    w = 2 * np.pi * frequency * time
    basis = np.column_stack([np.sin(w), np.cos(w), np.ones_like(w)])
    a, b, _ = np.linalg.lstsq(basis, error, rcond=None)[0]
    return float(np.hypot(a, b))


def improvement_rows(signal, filtered):
    """Rows of (item, before, after, verdict). Needs a reference signal."""
    r = np.asarray(signal.reference, float)
    m = np.asarray(signal.values, float)
    f = np.asarray(filtered, float)
    before, after = _errors(r, m), _errors(r, f)

    items = [("평균 오차 (RMSE)", "rmse"), ("평균 절대 오차", "mae"),
             ("가장 크게 벗어난 값", "max"), ("잔떨림 (오차의 순간 변화)", "jitter")]
    pairs = [(label, before[k], after[k], False) for label, k in items]
    if before["snr"] is not None and after["snr"] is not None:
        pairs.append(("신호 대 잡음비 SNR (dB)", before["snr"], after["snr"], True))

    tone = signal.metadata.get("noise", {}).get("periodic")
    if tone and tone.get("amplitude"):
        t = np.asarray(signal.time, float)
        fs = signal.sampling_rate
        if fs and 0 < tone["frequency_hz"] < fs / 2:
            pairs.append((f"{tone['frequency_hz']:g} Hz 주기 노이즈 크기",
                          _tone(m - r, t, tone["frequency_hz"]),
                          _tone(f - r, t, tone["frequency_hz"]), False))

    rows = []
    for label, old, new, higher_is_better in pairs:
        if higher_is_better:
            change = f"{new - old:+.1f} dB"
            better, same = new > old, abs(new - old) < 0.1
        else:
            percent = (new - old) / old * 100 if old > 1e-12 else 0.0
            change = f"{abs(percent):.0f}% {'감소' if percent <= 0 else '증가'}"
            better, same = new < old, abs(percent) < 1
        rows.append({"항목": label, "노이즈 있을 때": f"{old:.3g}", "필터 후": f"{new:.3g}",
                     "변화": change, "판정": "비슷함" if same else "좋아짐" if better else "나빠짐"})
    return rows


def summary_sentence(rows):
    better = [r["항목"] for r in rows if r["판정"] == "좋아짐"]
    worse = [r["항목"] for r in rows if r["판정"] == "나빠짐"]
    text = "좋아진 점: " + (", ".join(better) or "없음")
    return text + (" / 나빠진 점: " + ", ".join(worse) if worse else " / 나빠진 항목 없음")
