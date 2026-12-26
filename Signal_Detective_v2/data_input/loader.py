
"""CSV loading utilities."""

import pandas as pd
from core.models import SignalData


def read_table(path_or_buffer):
    """Read a CSV saved as UTF-8 or as Korean Excel (cp949)."""
    for encoding in ("utf-8-sig", "cp949"):
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
        try:
            return pd.read_csv(path_or_buffer, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV 인코딩을 읽을 수 없습니다. UTF-8로 저장해 주세요.")


def load_csv(
    path_or_buffer,
    time_column,
    value_column,
    reference_column=None,
    experiment_type="custom",
    signal_unit="",
    time_unit="s",
):
    # 파일 객체라면 읽기 위치를 처음으로 초기화
    if hasattr(path_or_buffer, "seek"):
        path_or_buffer.seek(0)

    try:
        df = read_table(path_or_buffer)

    except pd.errors.EmptyDataError:
        raise ValueError(
            "CSV 파일이 비어 있거나 읽을 수 있는 데이터가 없습니다."
        )

    except pd.errors.ParserError:
        raise ValueError(
            "CSV 형식이 올바르지 않습니다. 파일 내용을 확인해 주세요."
        )

    if df.empty:
        raise ValueError("CSV 파일에 데이터 행이 없습니다.")

    required = [time_column, value_column]

    if reference_column:
        required.append(reference_column)

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {missing}")

    time = pd.to_numeric(
        df[time_column], errors="coerce"
    ).to_numpy()

    values = pd.to_numeric(
        df[value_column], errors="coerce"
    ).to_numpy()

    reference = None

    if reference_column:
        reference = pd.to_numeric(
            df[reference_column], errors="coerce"
        ).to_numpy()

    scales = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
    if time_unit not in scales:
        raise ValueError(f"시간 단위는 {list(scales)} 중 하나여야 합니다.")
    time = time * scales[time_unit]  # 내부에서는 항상 초(s)

    metadata = {
        "source": "csv",
        "columns": list(df.columns),
        "original_filename": getattr(
            path_or_buffer, "name", None
        ),
    }

    # 다음 읽기를 위해 파일 위치 초기화
    if hasattr(path_or_buffer, "seek"):
        path_or_buffer.seek(0)

    return SignalData(
        time,
        values,
        reference,
        experiment_type,
        signal_unit,
        "s",
        metadata,
    )


def save_results_csv(
    path,
    time,
    measured,
    filtered=None,
    reference=None,
):
    data = {
        "time": time,
        "measured": measured,
    }

    if filtered is not None:
        data["filtered"] = filtered

    if reference is not None:
        data["reference"] = reference

    pd.DataFrame(data).to_csv(path, index=False)
