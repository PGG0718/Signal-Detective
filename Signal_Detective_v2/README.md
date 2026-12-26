# Signal Detective v2

**노이즈가 어디서 온 것인지 추리하고, 줄이고, 그 판단을 얼마나 믿을 수 있는지 보여주는** Python/Streamlit 미니프로젝트입니다.

신호 식별 → 단서와 용의자 → 감쇠 → 수사 보고서

## 실행

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

테스트: `pytest -q`

## 주요 기능
- **시뮬레이션과 CSV 입력:** RC 충전·방전, 감쇠 진자 / 가우시안·충격성·주기성 노이즈
- **노이즈 수사:** 신호를 식별하고 원인 후보, 확인 실험, 회로 대책을 제시
- **신뢰도 시험:** 정답을 아는 모의 문제로 탐정의 정답률과 오경보율을 측정
- **수사 보고서:** PDF 저장
- **필터 비교:** 이동평균, 중앙값, 저역통과, notch / 조합, 최적 설정, 전체 비교표, FFT 스펙트럼

## 직접 확장하기

파이썬 파일 하나를 추가하고 앱을 다시 실행하면 됩니다.

### 새 노이즈: `noise_models/drift.py`

```python
from core.plugins import Param
from noise_models.base import NoiseSpec


def make(time, rng, slope):
    return slope * time  # 원래 신호에 더할 값


SPEC = NoiseSpec("drift", "서서히 밀리는 노이즈", make,
                 (Param("slope", "초당 변화량", 0.02),), order=4)
```

### 새 실험: `experiment_profiles/linear_profile.py`

```python
from core.plugins import Param
from experiment_profiles.base_profile import BaseExperimentProfile


class LinearMotion(BaseExperimentProfile):
    name, label, unit, order = "linear", "등속 운동", "m", 10
    parameters = (Param("speed", "속력 (m/s)", 1.0),
                  Param("start", "처음 위치 (m)", 0.0))

    def reference(self, time, parameters):
        return parameters["start"] + parameters["speed"] * time
```

여기까지 작성하면 **시뮬레이션**에 나타납니다. **자동 식별**까지 하려면 `fit_bounds`(맞출 값의 범위)와 `starts`(시작값)를 정의하고, 필요하면 `plausible`, `describe`도 작성합니다. `rc_profile.py`를 참고하세요.

### 그 밖의 확장

| 추가할 것 | 폴더 | 작성할 것 | 예시 |
|---|---|---|---|
| 필터 | `filters/` | 함수와 `SPEC = FilterSpec(...)` | `moving_average.py` |
| 노이즈 원인(용의자) | `detective/clues/` | 탐지 함수와 `SPEC = Clue(...)` | `impulse.py` |

노이즈를 추가해도 수사 기능이 그 **원인을 자동으로 알아내지는 않습니다.** 원인을 추리하려면 용의자(`Clue`)도 추가해야 합니다.

## 프로젝트 구조
- `core`: 공통 데이터 모델, 파이프라인, 확장 파일 자동 탐색
- `experiment_profiles`: 실험 모델
- `noise_models`: 선택 가능한 노이즈
- `signal_generator`: 신호·노이즈 계산 함수
- `detective`: 신호 식별, 단서와 용의자, 신뢰도 시험
- `filters`, `filter_manager`: 필터와 등록
- `evaluation`: 성능 지표, 추천, 비교표
- `data_input`: CSV 읽기, 검증, 전처리
- `visualization`, `report`: 화면, 그래프, 보고서
- `tests`: 자동 테스트

## 결과를 해석할 때
- 검증은 **모의 데이터**로만 했습니다. 실제 측정에서의 정확도는 알 수 없습니다.
- 자동 식별은 `fit_bounds`를 정의한 모델만 대상으로 합니다. 맞는 것이 없으면 "알 수 없는 신호"로 답하고 자동 감쇠를 하지 않습니다.
- 용의자는 추정입니다. 확인 실험 전에는 원인으로 확정할 수 없습니다.
- 신뢰도 시험은 기존 실험과 원인에 대한 것이며, 새로 추가한 항목은 자동으로 시험하지 않습니다.
- 기준 신호가 없으면 필터를 추천하지 않습니다.

## 앞으로 할 일
- 가상 구심력 실험 (각속도, 구심력, 장력, 토크)
- 사용자 정의 수식 모델을 화면에 연결 (코드 없이 실험 추가)
- 실측 데이터 검증

## AI 사용
코드 개선과 수사 기능 구현에 AI(Claude)의 도움을 받았습니다.