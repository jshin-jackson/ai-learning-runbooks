# Runbook: Mac에서 AI 모델 학습·추론·저장·버전 관리·API 서빙

작성일: 2026-11-24 (KST)  
대상: 초급 학습자 / Apple Silicon Mac  
실습 위치: `/Users/jackson/Cloudera/Personal/ai-practice`  
범위: JupyterLab, Python, pandas, scikit-learn, joblib, FastAPI, Uvicorn, Nexus, MLflow

> 이 문서는 실제 대화에서 성공한 실습을 처음부터 다시 따라갈 수 있도록 정리한 Runbook이다. 같은 작업을 재실행하면 모델 파일·MLflow 기록·버전이 추가되거나 변경될 수 있다. 이미 완료한 환경은 먼저 **25. 재접속·재시작**을 읽고 필요한 단계만 수행한다.

**문서 검증 범위:** Python·셸·JSON 코드 블록의 문법을 점검했다. 모델 예측·업로드·서빙의 성공 여부는 대화에서 확인한 실행 결과를 기준으로 기록했으며, 문서 작성 과정에서 사용자의 Mac 서버를 다시 실행하거나 변경하지 않았다. 반복 작업을 합친 재현용 코드와 추가 백업 절차는 해당 절에서 구분한다.

## 목차

1. [목표와 완료 범위](#1-목표와-완료-범위)
2. [도구의 역할과 기본 개념](#2-도구의-역할과-기본-개념)
3. [환경·경로·포트](#3-환경경로포트)
4. [Mac Python 준비](#4-mac-python-준비)
5. [가상환경과 JupyterLab](#5-가상환경과-jupyterlab)
6. [첫 Notebook 작성](#6-첫-notebook-작성)
7. [은행 거래 데이터로 첫 모델 학습](#7-은행-거래-데이터로-첫-모델-학습)
8. [모델 저장·재사용](#8-모델-저장재사용)
9. [은행 모델 API 서빙](#9-은행-모델-api-서빙)
10. [합성 데이터로 평가 지표 실습](#10-합성-데이터로-평가-지표-실습)
11. [학습과 테스트를 과일 예제로 이해하기](#11-학습과-테스트를-과일-예제로-이해하기)
12. [Decision Tree의 질문 확인](#12-decision-tree의-질문-확인)
13. [Random Forest 학습·추론](#13-random-forest-학습추론)
14. [특징 추가와 다양한 학습 자료](#14-특징-추가와-다양한-학습-자료)
15. [Nexus 설치·저장소 생성](#15-nexus-설치저장소-생성)
16. [Nexus용 모델 v1·v2 준비](#16-nexus용-모델-v1v2-준비)
17. [Nexus 업로드·다운로드·추론](#17-nexus-업로드다운로드추론)
18. [MLflow 서버 설치·실행](#18-mlflow-서버-설치실행)
19. [Notebook 연결과 Run 생성](#19-notebook-연결과-run-생성)
20. [MLflow 모델 저장·버전 등록](#20-mlflow-모델-저장버전-등록)
21. [별칭으로 모델 선택](#21-별칭으로-모델-선택)
22. [평가 기록과 Run 비교](#22-평가-기록과-run-비교)
23. [Registry 모델의 API 서빙](#23-registry-모델의-api-서빙)
24. [파일 구조와 결과 요약](#24-파일-구조와-결과-요약)
25. [재접속·재시작](#25-재접속재시작)
26. [백업·복원·변경 관리](#26-백업복원변경-관리)
27. [트러블슈팅](#27-트러블슈팅)
28. [최종 체크리스트](#28-최종-체크리스트)
29. [공식 참고 자료](#29-공식-참고-자료)

## 1. 목표와 완료 범위

이 실습은 다음 흐름을 경험하는 것이 목적이다.

```text
데이터 준비 → 모델 학습 → 새 입력으로 추론 → 평가
                   ↓
                파일 저장
                   ↓
         Nexus 또는 MLflow에 보관
                   ↓
           모델 버전을 선택해 로드
                   ↓
           FastAPI로 예측 API 제공
```

실제 확인한 결과:

- Mac에 Python 3.12와 JupyterLab 설치 및 Notebook 실행
- 은행 합성 거래 데이터로 Decision Tree 학습·추론·joblib 저장
- FastAPI를 이용한 정상/이상 거래 예측 API 응답
- 1,000건의 합성 거래로 학습/평가 분리, confusion matrix, class weight, threshold 비교
- 과일 예제로 Decision Tree와 Random Forest의 판단 원리 관찰
- Nexus Raw 저장소에 과일 모델 v1·v2와 metadata 업로드·다운로드·추론
- MLflow Experiment·Run 생성, 모델 기록, Registry 버전 1·2 등록
- 모델 별칭 설정·변경과 모델 재로드
- 두 Run의 설정과 점수 비교
- MLflow Registry에서 가져온 버전 1·2를 각각 FastAPI로 서빙

**실습 결과의 한계:** 모든 데이터는 교육용 가상 자료다. 과일 시험 2건의 정확도 100%는 실제 성능을 입증하지 않는다. 인증·TLS·고가용성을 갖춘 운영 배포, 컨테이너화된 모델 API, 실데이터 검증은 이번 범위에 포함되지 않았다. 기존 Cloudera 환경의 변경도 수행하지 않는다.

## 2. 도구의 역할과 기본 개념

### 2.1 도구의 역할

| 도구 | 쉬운 설명 | 실제 역할 |
|---|---|---|
| Python | 코드를 실행하는 언어 | 데이터 처리·모델 호출 |
| 가상환경 `.venv` | 실습 전용 공구함 | 프로젝트의 라이브러리 분리 |
| JupyterLab | 코드와 결과를 함께 보는 작업실 | Notebook 편집·실행 |
| pandas | 표를 다루는 도구 | DataFrame 생성·가공 |
| scikit-learn | 모델을 만드는 도구 | 학습·예측·평가 |
| joblib | 모델을 파일로 보관하는 도구 | 모델 직렬화·로드 |
| Nexus | 파일 창고 | 모델·설명 파일의 버전별 보관 |
| MLflow | 실험 노트와 모델 관리대장 | 설정·점수·모델·버전·별칭 관리 |
| FastAPI | 모델에 요청을 접수하는 창구 | REST API 작성 |
| Uvicorn | 창구를 열어 두는 서버 | FastAPI 실행 |
| Docker | Nexus를 실행하는 별도 공간 | 이미지·컨테이너·Volume 관리 |

### 2.2 학습·추론·평가·배포·서빙

| 용어 | 뜻 | 이 실습의 예 |
|---|---|---|
| 특징 Feature | 판단할 때 보는 정보 | 무게·색깔·거래 금액 |
| 정답 Label | 맞혀야 하는 값 | 사과/수박, 정상/이상 |
| 학습 Training | 입력과 정답에서 기준을 배우기 | `model.fit(X, y)` |
| 추론 Inference | 배운 모델로 새 입력 예측 | `model.predict(new_data)` |
| 평가 Evaluation | 예측과 정답을 비교·채점 | 정확도·재현율 계산 |
| 배포 Deployment | 모델을 사용할 실행 환경에 준비 | API 서버 시작 |
| 서빙 Serving | 실제 요청을 받아 예측 제공 | `/predict` 응답 |

학습할 때는 문제와 정답을 함께 제공한다. 시험에서는 문제만 모델에 주고, 정답은 예측이 끝난 뒤 비교한다.

```python
# 학습: 문제 + 정답
model.fit(X_train, y_train)

# 추론: 문제만
predictions = model.predict(X_test)

# 평가: 예측 + 보관해 둔 정답
accuracy_score(y_test, predictions)
```

학습 데이터는 연습문제, 테스트 데이터는 처음 보는 시험문제다. 모델 선택에 반복 사용한 시험 자료는 검증 자료처럼 쓰이게 되므로, 최종 성능을 주장하려면 별도의 최종 테스트 자료가 필요하다. 본 실습에서는 이를 개념으로 설명했으며 독립 최종 테스트 체계를 구축한 것은 아니다.

## 3. 환경·경로·포트

### 3.1 확인된 버전

| 구성 요소 | 실습에서 확인한 값 |
|---|---|
| Mac 구조 | Apple Silicon / ARM64 |
| 기존 `python3` | 3.9.6 |
| 실습 Python | 3.12.16 |
| JupyterLab | 4.6.6 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| NumPy | 2.5.5 |
| joblib | 1.6.0 |
| FastAPI | 0.165.0 |
| Uvicorn | 0.54.0 |
| MLflow | 3.18.0(서버·Notebook 동일) |
| Docker Desktop | 4.100.1 |
| Docker Engine | 29.9.3 |
| Nexus 이미지 | `sonatype/nexus3:latest`, ARM64 |

위 버전은 당시 실행 로그의 기록이다. 영구적으로 보장되는 최신 버전 목록이 아니다. Nexus의 정확한 애플리케이션 버전은 기록하지 않았으므로 UI에서 추가 확인해야 한다. 다운로드 digest는 아래와 같았다.

```text
sha256:53ca1dc9580a3b616814694a28801bbf59c5e5423ad2d9b41e88cf93962c26b0
```

`latest`는 시간이 지나면 다른 이미지를 가리킨다. 다시 구축할 때는 버전 또는 검증한 digest를 고정하는 것이 좋다. 이 문서의 신규 설치 명령은 최초 실습과 같이 `latest`를 사용한다.

### 3.2 경로

```text
실습 루트:       /Users/jackson/Cloudera/Personal/ai-practice
Notebook 환경:   /Users/jackson/Cloudera/Personal/ai-practice/.venv
MLflow 서버 환경: /Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/.venv
```

다른 사용자 이름이나 경로를 사용하면 문서의 절대 경로를 함께 변경한다. Python 가상환경은 디렉터리를 통째로 옮기기보다 새 위치에서 재생성한다.

### 3.3 서버 포트

| 서비스 | 주소 | 용도 |
|---|---|---|
| JupyterLab | `http://127.0.0.1:8888/lab` | Notebook |
| Nexus | `http://127.0.0.1:8081` | 모델 파일 저장소 |
| MLflow | `http://127.0.0.1:5001` | 실험·Registry |
| 은행 예제 API | `http://127.0.0.1:8000/docs` | 초기 은행 모델 |
| 과일 v1 API | `http://127.0.0.1:8001/docs` | Registry 버전 1 |
| 과일 v2 API | `http://127.0.0.1:8002/docs` | Registry 버전 2 |

모두 Mac 로컬 접근용이다. `127.0.0.1`은 자기 컴퓨터를 뜻한다. 외부 공개용 운영 보안 구성이 아니다. 포트가 이미 사용 중이면 원인을 확인하고 기존 정상 서버를 임의 종료하지 않는다.

### 3.4 명령어 실행 위치 읽는 법

- **Mac Terminal:** 터미널 명령. Notebook의 Python 셀에 그대로 입력하지 않는다.
- **Notebook 코드 셀:** Python 코드. Shift+Enter로 실행한다.
- **`%pip`:** Notebook kernel의 Python 환경에 패키지를 설치한다.
- **`%%writefile`:** 반드시 셀 첫 줄에 둔다. 나머지 셀 내용을 파일로 저장한다. 같은 파일이 있으면 덮어쓴다.
- **브라우저:** 링크 접속 또는 Nexus/MLflow UI 작업.
- 별도 표기가 없으면 Mac 일반 사용자 권한이며 `sudo`가 필요하지 않다. Nexus 작업에는 해당 계정 권한이 별도로 필요하다.

## 4. Mac Python 준비

### 4.1 설치 확인 — Mac Terminal / 조회만

```bash
python3 --version
brew --version
```

최초 실습에서는 Python 3.9.6과 Homebrew 7.0.13을 확인했다.

### 4.2 Python 3.12 설치 — Mac Terminal / 패키지 설치

```bash
brew install python@3.12
```

이번 Apple Silicon Mac의 설치 경로는 `/opt/homebrew/bin/python3.12`였다. 기존 OS Python을 삭제하지 않는다. 이미 설치돼 있으면 재설치할 필요 없다.

### 4.3 기본 Python 명령을 3.12로 설정 — Mac Terminal / 셸 설정 변경

필수는 아니다. 이후 절대 경로를 사용하는 명령은 이 설정 없이도 실행할 수 있다. 기본 명령을 바꾸려면 먼저 `.zshrc`를 백업한다.

```bash
touch "$HOME/.zshrc"
cp -p "$HOME/.zshrc" "$HOME/.zshrc.backup-$(date +%Y%m%d-%H%M%S)"

if ! grep -qxF 'export PATH="/opt/homebrew/opt/python@3.12/libexec/bin:$PATH"' "$HOME/.zshrc"; then
  printf '\n%s\n' 'export PATH="/opt/homebrew/opt/python@3.12/libexec/bin:$PATH"' >> "$HOME/.zshrc"
fi

source "$HOME/.zshrc"
rehash
python3 --version
command -v python3
```

정상 실적:

```text
Python 3.12.16
/opt/homebrew/opt/python@3.12/libexec/bin/python3
```

- `PATH`: 프로그램을 찾는 디렉터리 순서
- `rehash`: zsh가 기억한 명령 위치 갱신
- `command -v python3`: 현재 선택되는 명령 확인

`.zshrc`에서 기존 theme·pyenv·`~/.local/bin/env` 오류가 발생했지만 Python 3.12 선택은 정상 확인됐다. 관련 설정을 이번 작업에서 자동 삭제하지 않는다. 되돌리려면 이번에 추가한 PATH 줄만 제거하고 새 Terminal을 연다. 작업 후 다른 수정이 없다면 백업 파일로 복원할 수도 있다.

## 5. 가상환경과 JupyterLab

### 5.1 Notebook용 환경 생성 — Mac Terminal / 로컬 파일 생성

```bash
/opt/homebrew/bin/python3.12 -m venv \
  "/Users/jackson/Cloudera/Personal/ai-practice/.venv"
```

이미 정상 환경이 있으면 생략한다. `.venv`는 라이브러리 보관용이며 코드나 모델을 이 안에 저장하지 않는다.

### 5.2 환경 활성화 — Mac Terminal / 현재 셸만 변경

```bash
source "/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/activate"
```

프롬프트에 `(.venv)`가 표시될 수 있다. 테마에 따라 괄호 모양은 달라질 수 있다. 새 Terminal에는 자동으로 활성화되지 않는다.

### 5.3 JupyterLab 설치 — Mac Terminal / 환경에 패키지 설치

```bash
python -m pip install "jupyterlab==4.6.6"
```

버전 확인:

```bash
python -m jupyterlab --version
```

정상 실적: `4.6.6`. pip 업데이트 알림은 설치 실패가 아니다. 필요한 경우 활성 환경에서 `python -m pip install --upgrade pip`로 갱신한다.

### 5.4 JupyterLab 실행 — Mac Terminal / 로컬 서버 시작

```bash
/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/python \
  -m jupyterlab \
  --ServerApp.root_dir="/Users/jackson/Cloudera/Personal/ai-practice" \
  --ServerApp.ip=127.0.0.1
```

터미널을 열어 둔다. 자동으로 열린 브라우저에서 Launcher를 확인한다. 8888이 점유돼 있으면 실제 로그의 포트를 확인한다. 접속 URL의 token은 공유하지 않는다. 종료는 서버 Terminal에서 Ctrl+C 후 안내에 따라 진행한다.

## 6. 첫 Notebook 작성

**실행 위치: 브라우저 JupyterLab**

1. Launcher의 Notebook → Python 3 (ipykernel) 선택
2. 첫 셀에서 아래 코드 실행
3. Shift+Enter로 실행
4. Notebook 이름을 `01_python_basics.ipynb`로 변경하고 ⌘S로 저장

```python
import sys

print("첫 번째 AI 실습을 시작합니다!")
print("Python 버전:", sys.version.split()[0])
print("실행 경로:", sys.executable)
```

예상 경로:

```text
/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/python
```

Notebook은 코드와 저장된 출력을 보관한다. kernel이 종료되면 메모리 변수는 사라진다. 화면에 이전 결과가 남아 있어도 변수가 존재한다는 뜻은 아니다.

### 필요한 라이브러리 설치 — Notebook 셀 / 환경 변경

실제 설치한 주요 버전을 기준으로 정리했다. 이미 설치돼 있으면 확인 후 필요한 항목만 설치한다.

```python
%pip install "pandas==3.1.1" "scikit-learn==1.9.1" "numpy==2.5.5" "joblib==1.6.0" "fastapi==0.165.0" "uvicorn==0.54.0"
```

패키지 갱신 후 import 충돌이 나면 kernel을 재시작한 뒤 필요한 셀을 위에서부터 다시 실행한다. `uvicorn`과 `unicorn`은 다른 패키지다. 서버에는 `uvicorn`이 필요하다.

## 7. 은행 거래 데이터로 첫 모델 학습

**실행 위치: 이 장의 모든 Python 코드는 Notebook 셀**

### 7.1 거래 5건 생성

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

transactions = [
    {"id": "T001", "amount": 50_000, "hour": 10, "new_recipient": False},
    {"id": "T002", "amount": 120_000, "hour": 14, "new_recipient": False},
    {"id": "T003", "amount": 9_000_000, "hour": 3, "new_recipient": True},
    {"id": "T004", "amount": 30_000, "hour": 18, "new_recipient": True},
    {"id": "T005", "amount": 7_000_000, "hour": 2, "new_recipient": True},
]

df = pd.DataFrame(transactions)
df["is_fraud"] = [0, 0, 1, 0, 1]
display(df)
```

`is_fraud`는 실습을 위해 지정한 가상 정답이다. 고액·새벽·신규 수취인이라는 이유만으로 실제 사기로 확정한다는 뜻이 아니다. 0은 정상, 1은 이상으로 사용한다.

### 7.2 입력과 정답 분리·학습

```python
X = df[["amount", "hour", "new_recipient"]].copy()
y = df["is_fraud"].copy()

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)

print("첫 번째 모델 학습이 완료됐습니다!")
```

- `id`는 거래 식별용이므로 학습에서 제외한다.
- `is_fraud`는 정답이므로 입력에 넣지 않는다.
- `max_depth=2`는 최대 질문 단계 제한이다.
- `random_state=42`는 재현을 위한 값이며 특별한 최적값이 아니다.

### 7.3 새 거래 추론

```python
new_transactions = pd.DataFrame([
    {"amount": 80_000, "hour": 11, "new_recipient": False},
    {"amount": 8_000_000, "hour": 2, "new_recipient": True},
])

result = new_transactions.copy()
result["prediction"] = model.predict(new_transactions)
result["판정"] = result["prediction"].map({
    0: "정상으로 예측", 1: "이상으로 예측"
})
display(result)
```

실적: 8만 원 거래는 정상, 800만 원 거래는 이상으로 예측했다. 5건으로 학습한 설명용 모델이므로 실거래에 적용하지 않는다.

## 8. 모델 저장·재사용

**실행 위치: Notebook / 영향: 로컬 모델 파일 생성**

기존 파일이 있으면 덮어쓰기 전에 별도 보관한다.

```python
from pathlib import Path
import joblib

model_dir = Path("/Users/jackson/Cloudera/Personal/ai-practice/models")
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "fraud_model.joblib"

joblib.dump(model, model_path)
print("모델 저장 완료:", model_path)
```

파일에서 다시 불러온다.

```python
loaded_model = joblib.load(model_path)

test_transaction = pd.DataFrame([
    {"amount": 8_000_000, "hour": 2, "new_recipient": True}
])
prediction = loaded_model.predict(test_transaction)[0]
print("불러온 모델의 예측:", "이상" if prediction == 1 else "정상")
```

정상 실적: `불러온 모델의 예측: 이상`.

joblib 파일은 학습된 모델을 보관한다. Notebook 전체나 API 서버가 포함되는 것은 아니다. 신뢰하는 출처의 파일만 로드한다. 학습/실행의 Python·scikit-learn 및 관련 라이브러리 버전을 맞추는 것이 중요하다.

## 9. 은행 모델 API 서빙

### 9.1 API 파일 작성 — Notebook / 파일 생성·같은 파일 덮어씀

`%%writefile`은 반드시 셀 첫 줄에 둔다. 기존 `app.py`를 편집한 적이 있다면 먼저 백업한다.

```python
%%writefile /Users/jackson/Cloudera/Personal/ai-practice/app.py
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="은행 거래 이상징후 탐지 실습")
model_path = Path(__file__).parent / "models" / "fraud_model.joblib"
model = joblib.load(model_path)


class Transaction(BaseModel):
    amount: int = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    new_recipient: bool


@app.post("/predict")
def predict(transaction: Transaction):
    data = pd.DataFrame(
        [transaction.model_dump()],
        columns=["amount", "hour", "new_recipient"],
    )
    prediction = int(model.predict(data)[0])
    return {
        "prediction": prediction,
        "label": "이상으로 예측" if prediction == 1 else "정상으로 예측",
    }
```

### 9.2 실행 — 새 Mac Terminal / 로컬 서버 시작

```bash
/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/python \
  -m uvicorn app:app \
  --app-dir "/Users/jackson/Cloudera/Personal/ai-practice" \
  --host 127.0.0.1 --port 8000
```

`app:app`은 `app.py` 안의 `app` 객체를 뜻한다. JupyterLab 서버 Terminal은 그대로 두고 별도 Terminal에서 실행한다.

정상 메시지: `Application startup complete`, `Uvicorn running on http://127.0.0.1:8000`.

### 9.3 API 호출 — 브라우저

1. `http://127.0.0.1:8000/docs` 접속
2. POST `/predict` → Try it out
3. 아래 JSON 입력 → Execute

```json
{"amount": 8000000, "hour": 2, "new_recipient": true}
```

정상 실적: HTTP 200.

```json
{"prediction": 1, "label": "이상으로 예측"}
```

다음 입력도 확인했다.

```json
{"amount": 80000, "hour": 11, "new_recipient": false}
```

```json
{"prediction": 0, "label": "정상으로 예측"}
```

기본 주소 `/`는 정의하지 않아 404 `{"detail":"Not Found"}`가 정상적으로 발생한다. 테스트는 `/docs`에서 POST 요청으로 수행한다. API는 시작 시 모델을 메모리에 로드한다. 파일을 바꿔도 현재 프로세스의 모델은 자동 교체되지 않는다.

## 10. 합성 데이터로 평가 지표 실습

**실행 위치: Notebook / 기존 API 모델 파일은 변경하지 않음**

### 10.1 합성 거래 1,000건

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
count = 1000

training_df = pd.DataFrame({
    "amount": rng.integers(10_000, 10_000_001, size=count),
    "hour": rng.integers(0, 24, size=count),
    "new_recipient": rng.choice([False, True], size=count),
})

probability = (
    0.02
    + 0.15 * (training_df["amount"] >= 5_000_000)
    + 0.20 * (training_df["hour"] <= 5)
    + 0.15 * training_df["new_recipient"]
)
training_df["is_fraud"] = (
    rng.random(count) < probability.to_numpy()
).astype(int)

print(training_df["is_fraud"].value_counts())
display(training_df.head())
```

실적: 정상 795건, 이상 205건. 위 발생 확률은 교육용으로 정한 가정이며 은행의 실제 이상거래 분포가 아니다.

### 10.2 학습 80%·평가 20% 분리

```python
from sklearn.model_selection import train_test_split

X_all = training_df[["amount", "hour", "new_recipient"]].copy()
y_all = training_df["is_fraud"].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all,
    test_size=0.2,
    random_state=42,
    stratify=y_all,
)
print("학습용:", len(X_train), "평가용:", len(X_test))
print(y_test.value_counts())
```

실적: 학습 800건, 평가 200건(정상 159, 이상 41). `stratify`는 정상/이상 비율을 양쪽에 유지하기 위한 설정이다.

### 10.3 첫 평가 모델

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, confusion_matrix
)

evaluation_model = DecisionTreeClassifier(max_depth=3, random_state=42)
evaluation_model.fit(X_train, y_train)
y_pred = evaluation_model.predict(X_test)

print(f"정확도: {accuracy_score(y_test, y_pred):.1%}")
print(f"정밀도: {precision_score(y_test, y_pred, zero_division=0):.1%}")
print(f"재현율: {recall_score(y_test, y_pred, zero_division=0):.1%}")
display(pd.DataFrame(
    confusion_matrix(y_test, y_pred, labels=[0, 1]),
    index=["실제 정상", "실제 이상"],
    columns=["정상으로 예측", "이상으로 예측"],
))
```

실적: 정확도 78.5%, 정밀도 0%, 재현율 0%.Confusion matrix는 아래와 같다.

| 실제 / 예측 | 정상 | 이상 |
|---|---:|---:|
| 정상 | 157 | 2 |
| 이상 | 41 | 0 |

전체를 정상으로 예측해도 79.5% 정확도다. 따라서 정확도만으로 이상탐지 성능을 판단하면 안 된다.

### 10.4 클래스 가중치 적용

```python
balanced_model = DecisionTreeClassifier(
    max_depth=3, class_weight="balanced", random_state=42
)
balanced_model.fit(X_train, y_train)
balanced_pred = balanced_model.predict(X_test)

print(f"정확도: {accuracy_score(y_test, balanced_pred):.1%}")
print(f"정밀도: {precision_score(y_test, balanced_pred, zero_division=0):.1%}")
print(f"재현율: {recall_score(y_test, balanced_pred, zero_division=0):.1%}")
display(pd.DataFrame(
    confusion_matrix(y_test, balanced_pred, labels=[0, 1]),
    index=["실제 정상", "실제 이상"],
    columns=["정상으로 예측", "이상으로 예측"],
))
```

실적: 정확도 57.0%, 정밀도 27.3%, 재현율 65.9%.정상 오탐 72건, 놓친 이상 14건, 탐지 성공 27건이었다.

| 용어 | 쉬운 뜻 |
|---|---|
| 정확도 Accuracy | 전체 중 맞힌 비율 |
| 정밀도 Precision | 이상이라고 표시한 것 중 실제 이상 비율 |
| 재현율 Recall | 실제 이상 중 찾아낸 비율 |
| 오탐 False Positive | 정상인데 이상으로 판단 |
| 미탐 False Negative | 이상인데 정상으로 판단 |

### 10.5 점수와 임계값 비교

```python
fraud_column = list(balanced_model.classes_).index(1)
fraud_scores = balanced_model.predict_proba(X_test)[:, fraud_column]

results = []
for threshold in [0.3, 0.5, 0.7]:
    predictions = (fraud_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()
    results.append({
        "임계값": threshold,
        "탐지 성공": tp,
        "놓친 이상 거래": fn,
        "정상 거래 오탐": fp,
        "검토 대상 합계": tp + fp,
        "정밀도(%)": round(precision_score(
            y_test, predictions, zero_division=0) * 100, 1),
        "재현율(%)": round(recall_score(
            y_test, predictions, zero_division=0) * 100, 1),
    })
display(pd.DataFrame(results))
```

실제 비교 결과:

| 임계값 | 탐지 | 미탐 | 오탐 | 검토 합계 | 정밀도 | 재현율 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 40 | 1 | 121 | 161 | 24.8% | 97.6% |
| 0.5 | 27 | 14 | 72 | 99 | 27.3% | 65.9% |
| 0.7 | 0 | 41 | 0 | 0 | 0% | 0% |

임계값을 낮추면 탐지와 오탐이 늘 수 있다. 높이면 둘 다 줄 수 있다. 이 모델의 점수는 보정된 실제 사기 확률이 아니다. 특히 클래스 가중치를 적용했으므로 확률 해석에 주의한다. 같은 200건을 반복하여 비교했으므로 최종 성능 확인에는 별도 자료가 필요하다. 이 평가 모델은 기존 은행 API의 저장 모델로 교체하지 않았다.

## 11. 학습과 테스트를 과일 예제로 이해하기

**실행 위치: Notebook**

은행 예제가 복잡하여, 학습과 채점을 이해할 수 있도록 과일 예제를 따로 만들었다. 모든 과일 무게/색은 가상의 교육 자료다.

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

practice_questions = pd.DataFrame({
    "weight": [100, 150, 200, 3000, 4000, 5000]
})
practice_answers = ["사과", "사과", "사과", "수박", "수박", "수박"]

fruit_robot = DecisionTreeClassifier(max_depth=1, random_state=42)
fruit_robot.fit(practice_questions, practice_answers)

exam_questions = pd.DataFrame({"weight": [170, 3500]})
exam_answers = ["사과", "수박"]
robot_answers = fruit_robot.predict(exam_questions)

for weight, prediction, answer in zip(
    exam_questions["weight"], robot_answers, exam_answers
):
    print(f"{weight}g | 예측: {prediction} | 정답: {answer} | "
          f"{'맞음' if prediction == answer else '틀림'}")
```

실적: 두 문제 모두 맞혔다. `predict()`에는 `exam_answers`를 넣지 않는다. 정답은 사람이 보관하다 채점에 사용한다.

## 12. Decision Tree의 질문 확인

Decision Tree는 질문을 순서대로 따라가 종류를 고른다. 학습은 질문 나무를 만드는 과정이고, 추론은 이미 만든 질문을 따라가는 과정이다.

**Notebook:**

```python
print(export_text(fruit_robot, feature_names=["weight"]))
```

실적:

```text
|--- weight <= 1600.00
|   |--- class: 사과
|--- weight >  1600.00
|   |--- class: 수박
```

1,600g은 모델이 선택한 경계다. 이 자료에서 사과의 최대 200g과 수박의 최소 3,000g 사이의 중간값이다. 모델은 과일의 의미를 이해한 것이 아니라 제공된 정보로 구분 기준을 배웠다.

### 일부러 틀리는 문제

```python
hard_question = pd.DataFrame({"weight": [1800]})
real_answer = "사과"  # 실습에서 정한 가상의 큰 사과
prediction = fruit_robot.predict(hard_question)[0]

print("실제 정답:", real_answer)
print("모델 예측:", prediction)
```

실적: 사과를 수박으로 예측했다. 쉬운 두 문제의 100%만으로 일반 성능을 판단할 수 없는 이유다.

## 13. Random Forest 학습·추론

**실행 위치: Notebook**

### 13.1 숲 만들기

```python
from sklearn.ensemble import RandomForestClassifier

fruit_forest = RandomForestClassifier(
    n_estimators=5, max_depth=1, random_state=42
)
fruit_forest.fit(practice_questions, practice_answers)

print("Decision Tree:", fruit_robot.predict(exam_questions))
print("Random Forest:", fruit_forest.predict(exam_questions))
print("나무 수:", len(fruit_forest.estimators_))
```

실적: 두 모델 모두 `['사과' '수박']`, 나무 수 5.

Random Forest는 기본적으로 원본 자료를 중복 허용 재표집하여 각 나무를 학습하고, 분할마다 일부 특징을 후보로 고려한다. 이번 무게 예제는 특징이 하나라 특징 선택의 다양성은 없다. 여러 나무의 종류별 확률을 평균하여 최종 종류를 고른다. 항상 단일 나무보다 좋은 것은 아니다.

### 13.2 개별 나무의 답과 질문

```python
for number, tree in enumerate(fruit_forest.estimators_, start=1):
    codes = tree.predict(exam_questions.to_numpy()).astype(int)
    print(f"나무 {number}:", fruit_forest.classes_[codes])
    print(export_text(tree, feature_names=["weight"]))

print("종류 번호:", dict(enumerate(fruit_forest.classes_)))
```

숲의 개별 나무는 종류를 내부 숫자로 반환하므로 이름으로 변환했다. 실습 버전에서 확인한 경계는 다음과 같다.

| 나무 | 사과로 판단하는 무게 상한 |
|---|---:|
| 1·2 | 1,600g |
| 3·4 | 2,100g |
| 5 | 1,575g |

### 13.3 의견이 갈리는 문제

```python
new_fruit = pd.DataFrame({"weight": [1800]})

for number, tree in enumerate(fruit_forest.estimators_, start=1):
    code = int(tree.predict(new_fruit.to_numpy())[0])
    print(f"나무 {number}:", fruit_forest.classes_[code])

scores = fruit_forest.predict_proba(new_fruit)[0]
for fruit, score in zip(fruit_forest.classes_, scores):
    print(f"{fruit} 점수: {score:.0%}")

print("최종 답:", fruit_forest.predict(new_fruit)[0])
```

실적: 사과 의견 2개, 수박 의견 3개. 사과 40%, 수박 60%, 최종 수박이었다. 이번 나무의 말단이 한 종류라 다수결처럼 보이며, 일반적으로는 확률 평균이다. 60%가 검증된 실제 수박 확률이라는 뜻은 아니다.

### 13.4 두 문제 채점

```python
forest_predictions = fruit_forest.predict(exam_questions)
correct_count = sum(
    prediction == answer
    for prediction, answer in zip(forest_predictions, exam_answers)
)
print(f"시험 결과: {len(exam_answers)}문제 중 {correct_count}문제 정답")
```

## 14. 특징 추가와 다양한 학습 자료

**실행 위치: Notebook**

### 14.1 색깔만 추가했을 때

```python
fruit_features = pd.DataFrame({
    "weight": [100, 150, 200, 3000, 4000, 5000],
    "color_code": [0, 0, 0, 1, 1, 1],
})
fruit_labels = ["사과", "사과", "사과", "수박", "수박", "수박"]

color_robot = DecisionTreeClassifier(max_depth=2, random_state=42)
color_robot.fit(fruit_features, fruit_labels)

big_red_apple = pd.DataFrame({"weight": [1800], "color_code": [0]})
print("모델 예측:", color_robot.predict(big_red_apple)[0])
print(export_text(color_robot, feature_names=["weight", "color_code"]))
```

색깔 코드 0은 빨강, 1은 초록이다. 실제 과일 전체를 표현하는 분류 체계는 아니다. 실적에서는 색깔을 추가해도 무게 기준을 선택하여 1,800g 빨간 과일을 수박으로 예측했다. 무게와 색깔 모두 학습 자료를 완벽하게 분리할 수 있어 무게가 선택된 경우다.

### 14.2 무게가 겹치는 자료로 다시 학습

```python
varied_features = pd.DataFrame({
    "weight": [100, 150, 200, 1800, 1000, 3000, 4000, 5000],
    "color_code": [0, 0, 0, 0, 1, 1, 1, 1],
})
varied_labels = [
    "사과", "사과", "사과", "사과",
    "수박", "수박", "수박", "수박",
]

color_robot.fit(varied_features, varied_labels)
print(export_text(color_robot, feature_names=["weight", "color_code"]))

new_red_fruit = pd.DataFrame({"weight": [1700], "color_code": [0]})
print("1,700g 빨간 과일:", color_robot.predict(new_red_fruit)[0])
```

실적: `color_code <= 0.5`이면 사과, 그 외 수박. 1,700g 빨간 과일은 사과였다. 0.5는 색깔이 아니라 0과 1을 나누는 숫자 경계다.

### 14.3 모델의 한계 관찰

```python
green_apple = pd.DataFrame({"weight": [180], "color_code": [1]})
print("실습 정답: 사과")
print("모델 예측:", color_robot.predict(green_apple)[0])
```

초록 사과는 수박으로 예측했다. 입력 특징을 늘리고 나무를 복잡하게 만드는 것만으로 모든 예외가 해결되지 않는다. 대표성 있는 다양한 학습 자료가 중요하다.

1,800g 사과는 앞서 시험으로 썼다가 14.2에서 학습 자료로 넣었다. 이후 같은 문제를 맞혀도 독립 시험으로 보지 않는다. 아래 Registry의 v2는 **14.2까지 다시 학습한 `color_robot`**다. 이후 임의로 재학습한 객체를 같은 v2로 덮어쓰지 않는다.

## 15. Nexus 설치·저장소 생성

### 15.1 Docker 확인 — Mac Terminal / 조회만

```bash
command -v docker
docker version
```

Client와 Server가 모두 나와야 한다. 이번 Server는 Docker Desktop의 `linux/arm64`였다.

### 15.2 이미지 다운로드 — Mac Terminal / 이미지 생성

```bash
docker pull --platform linux/arm64 sonatype/nexus3:latest
```

기존 정상 컨테이너가 있다면 실행 중인 이미지를 확인하기 전에 새 이미지를 적용하지 않는다.

### 15.3 저장 공간과 컨테이너 — Mac Terminal / 신규 설치

```bash
docker volume create nexus-ai-data

docker run -d \
  --name nexus-ai \
  -p 127.0.0.1:8081:8081 \
  -v nexus-ai-data:/nexus-data \
  sonatype/nexus3:latest
```

Volume은 현재 작업 폴더가 아니라 Docker 관리 저장 공간이다. 컨테이너 재생성 시에도 같은 Volume을 연결하여 데이터를 사용한다. **Volume을 삭제하면 저장 모델과 설정이 유실될 수 있다.**

### 15.4 시작 확인과 로그인 — Mac Terminal + 브라우저

```bash
docker logs --tail 100 nexus-ai
```

준비가 끝나면 `http://127.0.0.1:8081` 접속. 최초 관리자 암호는 아래에서 확인한다. 비밀번호는 채팅·스크린샷에 공유하지 않는다.

```bash
docker exec nexus-ai cat /nexus-data/admin.password
```

Username: `admin`. 초기 설정에서 암호를 변경했다면 이후 curl에는 변경한 암호를 사용한다. 초기 암호 파일은 초기 설정 후 없어질 수 있다. 계정·anonymous 접근 설정의 실제 선택값은 대화에서 확인하지 않았으며, 이 문서는 인증된 요청을 사용한다.

### 15.5 Raw hosted 저장소 생성 — Nexus UI / 관리자

설정 → Repository → Repositories → Create repository → `raw (hosted)`.

| 항목 | 최종 실습값 |
|---|---|
| Name | `ai-models` |
| Online | 체크 |
| Content Disposition | Attachment |
| Blob Store | default |
| Strict Content Type Validation | **체크 해제** |
| Deployment Policy | **Disable redeploy** |
| Cleanup Policies | 미선택 |

처음에는 Strict Content Type Validation을 유지했지만 `.joblib` 업로드가 HTTP 400으로 거절됐다. 공식 Raw 문서의 MIME 문제 안내에 따라 **이 저장소에서만 해제**한 뒤 성공했다. `Disable redeploy`는 유지하여 같은 버전 경로의 파일 덮어쓰기를 막는다.

Raw 저장소의 버전 폴더와 metadata는 우리가 정한 규칙이다. Nexus가 학습 지표나 모델별 입력 구조를 자동 이해하는 것은 아니다. Global Distribution 같은 Enterprise 기능은 이번 실습에 사용하지 않았다.

## 16. Nexus용 모델 v1·v2 준비

**실행 위치: Notebook / 영향: 로컬 모델·설명 파일 생성**

이 장은 두 버전 준비를 한 셀로 정리한 재현용 절차다. 실제 실습은 v1 저장·업로드 후 v2 저장·업로드 순서로 나누어 수행했다. 기존 버전 파일은 덮어쓰지 않으며, 다른 내용을 저장하려면 새 버전 경로를 사용한다.

```python
from pathlib import Path
import json
import platform
import joblib
import sklearn

base = Path("/Users/jackson/Cloudera/Personal/ai-practice/models/fruit-classifier")

versions = [
    ("1.0.0", fruit_robot, ["weight"],
     "무게로 사과와 수박을 구분하는 실습용 모델"),
    ("2.0.0", color_robot, ["weight", "color_code"],
     "무게와 색깔로 과일을 구분하는 실습용 모델"),
]

for version, estimator, features, description in versions:
    if list(estimator.feature_names_in_) != features:
        raise ValueError(f"{version}: 예상한 입력 항목이 아닙니다.")
    folder = base / version
    folder.mkdir(parents=True, exist_ok=True)
    model_file = folder / "model.joblib"
    metadata_file = folder / "metadata.json"

    # 기존 모델과 다른 설명이 섞이지 않도록 완성된 버전은 보존합니다.
    if model_file.exists() or metadata_file.exists():
        print("기존 버전 보존. 파일 구성을 확인하십시오:", folder)
        continue

    joblib.dump(estimator, model_file)
    metadata = {
        "model_name": "fruit-classifier",
        "version": version,
        "description": description,
        "algorithm": type(estimator).__name__,
        "input_features": features,
        "weight_unit": "gram",
        "output_labels": estimator.classes_.tolist(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
    }
    if version == "2.0.0":
        metadata["color_codes"] = {"0": "빨간색", "1": "초록색"}
    metadata_file.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("저장 완료:", folder)
```

이번 Nexus의 v1/v2는 모두 Decision Tree다. Random Forest 모델은 학습·추론은 했지만 Nexus나 MLflow Registry에 등록하지 않았다.

## 17. Nexus 업로드·다운로드·추론

### 17.1 v1 업로드 — Mac Terminal / Nexus 쓰기 권한

모델 파일:

```bash
curl --user admin \
  --fail-with-body \
  --header "Content-Type: application/octet-stream" \
  --upload-file "/Users/jackson/Cloudera/Personal/ai-practice/models/fruit-classifier/1.0.0/model.joblib" \
  --write-out "\nHTTP status: %{http_code}\n" \
  "http://127.0.0.1:8081/repository/ai-models/fruit-classifier/1.0.0/model.joblib"
```

설명 파일:

```bash
curl --user admin \
  --fail-with-body \
  --header "Content-Type: application/json" \
  --upload-file "/Users/jackson/Cloudera/Personal/ai-practice/models/fruit-classifier/1.0.0/metadata.json" \
  --write-out "\nHTTP status: %{http_code}\n" \
  "http://127.0.0.1:8081/repository/ai-models/fruit-classifier/1.0.0/metadata.json"
```

`--user admin`은 비밀번호를 대화형으로 묻는다. 명령줄에 비밀번호를 직접 작성하지 않는다. 최초 생성 성공은 HTTP 201이었다. 업로드는 기존 파일 덮어쓰기가 금지되므로 성공한 요청을 무작정 반복하지 않는다.

### 17.2 v2 업로드 — Mac Terminal / Nexus 쓰기 권한

```bash
curl --user admin \
  --fail-with-body \
  --header "Content-Type: application/octet-stream" \
  --upload-file "/Users/jackson/Cloudera/Personal/ai-practice/models/fruit-classifier/2.0.0/model.joblib" \
  --write-out "\nHTTP status: %{http_code}\n" \
  "http://127.0.0.1:8081/repository/ai-models/fruit-classifier/2.0.0/model.joblib"

curl --user admin \
  --fail-with-body \
  --header "Content-Type: application/json" \
  --upload-file "/Users/jackson/Cloudera/Personal/ai-practice/models/fruit-classifier/2.0.0/metadata.json" \
  --write-out "\nHTTP status: %{http_code}\n" \
  "http://127.0.0.1:8081/repository/ai-models/fruit-classifier/2.0.0/metadata.json"
```

실적: 모두 HTTP 201. UI의 Browse → ai-models → fruit-classifier에서 두 버전과 파일을 확인한다.

### 17.3 두 버전 다운로드 — Mac Terminal / Nexus 읽기 권한

아래 명령은 반복되는 두 다운로드를 한 블록으로 정리했다. 실제 실습에서는 버전별로 나누어 실행했다. 기존 다운로드 파일이 있으면 덮어쓴다.

```bash
for VERSION in 1.0.0 2.0.0; do
  DOWNLOAD_DIR="/Users/jackson/Cloudera/Personal/ai-practice/downloaded-models/fruit-classifier/$VERSION"
  mkdir -p "$DOWNLOAD_DIR"
  curl --user admin \
    --fail \
    --output "$DOWNLOAD_DIR/model.joblib" \
    --write-out "\nHTTP status: %{http_code}\n" \
    "http://127.0.0.1:8081/repository/ai-models/fruit-classifier/$VERSION/model.joblib"
done
```

실적: 각 HTTP 200. 모델별 입력과 버전 설명은 Nexus의 metadata를 함께 확인한다. 이번 실습에서는 metadata 업로드는 했지만 다운로드까지는 수행하지 않았다. 필요한 경우 같은 URL 구조의 `metadata.json`을 내려받는다.

### 17.4 다운로드한 파일로 비교 — Notebook

```python
from pathlib import Path
import joblib
import pandas as pd

base_dir = Path(
    "/Users/jackson/Cloudera/Personal/ai-practice/"
    "downloaded-models/fruit-classifier"
)
model_v1 = joblib.load(base_dir / "1.0.0" / "model.joblib")
model_v2 = joblib.load(base_dir / "2.0.0" / "model.joblib")

input_v1 = pd.DataFrame({"weight": [1700]})
input_v2 = pd.DataFrame({"weight": [1700], "color_code": [0]})

print("실습 정답: 사과")
print("v1 예측:", model_v1.predict(input_v1)[0])
print("v2 예측:", model_v2.predict(input_v2)[0])
```

실적: v1 수박, v2 사과. 새 버전이 자동으로 더 좋은 것은 아니다. 모델과 호출 측 입력 구조가 함께 맞아야 한다.

## 18. MLflow 서버 설치·실행

Nexus와 MLflow는 별도로 실습했다. MLflow artifact 저장소를 Nexus로 연결한 구성이 아니다.

### 18.1 서버 전용 환경 — Mac Terminal / 로컬 파일·패키지 생성

```bash
/opt/homebrew/bin/python3.12 -m venv \
  "/Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/.venv"

/Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/.venv/bin/python \
  -m pip install "mlflow==3.18.0"
```

이미 설치된 정상 환경에는 반복 설치하지 않는다. 서버와 Notebook은 별도 가상환경이며 같은 MLflow 버전을 사용했다.

### 18.2 서버 시작 — 별도 Mac Terminal / DB·artifact 생성 및 로컬 서버 시작

```bash
/Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/.venv/bin/mlflow server \
  --host 127.0.0.1 \
  --port 5001 \
  --backend-store-uri "sqlite:////Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/mlflow.db" \
  --serve-artifacts \
  --artifacts-destination "/Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/artifacts"
```

- SQLite DB: Run·설정·점수·Registry 정보
- artifacts 폴더: 모델 파일 등
- `sqlite:////Users/...`의 slash 4개는 절대 경로 표기다.
- SQLite 구성은 이번 로컬 학습용이다. 다중 사용자 운영 환경은 DB·인증·TLS·백업 등을 별도 설계한다.

정상: `Application startup complete`. 당시 `StarletteDeprecationWarning`이 있었지만 서버 시작은 성공했다. 이를 없애기 위해 라이브러리를 임의 변경하지 않았다.

브라우저에서 `http://127.0.0.1:5001` 접속. 초기 GenAI 화면이 표시됐으며 이후 Model training 화면으로 전환했다. 서버 Terminal은 열어 둔다.

## 19. Notebook 연결과 Run 생성

### 19.1 Notebook용 라이브러리 — Notebook 셀 / 환경 변경

```python
%pip install "mlflow==3.18.0"
```

### 19.2 서버 연결·Experiment 생성 — Notebook / MLflow 기록 생성

```python
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

mlflow.set_tracking_uri("http://127.0.0.1:5001")
experiment = mlflow.set_experiment("fruit-classifier-practice")

print("버전:", mlflow.__version__)
print("서버:", mlflow.get_tracking_uri())
print("Experiment:", experiment.name, experiment.experiment_id)
```

최초 실적 Experiment ID: `1`. 다른 설치에서는 자동 생성 값이 달라질 수 있다.

| 개념 | 비유 |
|---|---|
| Experiment | 실험 노트를 모으는 폴더 |
| Run | 한 번의 실험을 기록하는 노트 한 장 |
| Parameter | 모델 설정이나 실험 조건 |
| Metric | 정확도 같은 측정값 |
| Logged Model | Run과 연결하여 저장한 모델 |
| Registered Model | 이름과 버전으로 관리하는 Registry 항목 |
| Alias | 특정 버전을 가리키는 이동 가능한 이름표 |

### 19.3 v1 Run 생성 — Notebook

**한 번 실행할 때마다 새 Run이 생긴다. 이미 기록한 Run에 이어 작업하려면 25장의 복원 방법을 사용한다.**

```python
with mlflow.start_run(run_name="decision-tree-weight-only") as run:
    mlflow.log_param("algorithm", type(fruit_robot).__name__)
    mlflow.log_param("max_depth", fruit_robot.get_params()["max_depth"])
    mlflow.log_param("input_features", "weight")
    mlflow.log_param("purpose", "learning_example")
    run_id_v1 = run.info.run_id

print("v1 Run ID:", run_id_v1)
```

당시 실적: `38204aa4b5254469ad85ea9b8c2ac281`.

### 19.4 v2 Run 생성 — Notebook

```python
with mlflow.start_run(run_name="decision-tree-weight-and-color") as run:
    mlflow.log_param("algorithm", type(color_robot).__name__)
    mlflow.log_param("max_depth", color_robot.get_params()["max_depth"])
    mlflow.log_param("input_features", "weight,color_code")
    mlflow.log_param("purpose", "learning_example")
    run_id_v2 = run.info.run_id

print("v2 Run ID:", run_id_v2)
```

당시 실적: `30eceae0cffc4cbf97be4b7030c50cdd`.

## 20. MLflow 모델 저장·버전 등록

**실행 위치: Notebook / 영향: MLflow artifact·Registry 기록 생성**

### 20.1 v1 모델 저장

```python
input_example = practice_questions.head(2)
signature = infer_signature(
    input_example, fruit_robot.predict(input_example)
)

with mlflow.start_run(run_id=run_id_v1):
    model_info_v1 = mlflow.sklearn.log_model(
        sk_model=fruit_robot,
        name="fruit-model",
        input_example=input_example,
        signature=signature,
        serialization_format="skops",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

print("v1 모델 주소:", model_info_v1.model_uri)
```

`signature`는 입력과 출력 형식 설명이다. 예시는 정상 입력을 보여준다. 이 예시는 실제 고객 정보가 아니다.

**중요 — 이번에 해결한 저장 오류:** 최초 저장에서는 skops가 `sklearn.tree._tree.Tree`를 신뢰하지 않아 실패했다. 위 코드는 **이 Notebook에서 직접 학습한 모델**에 필요한 타입만 지정했다. 임의 외부 모델에서 모든 미신뢰 타입을 일괄 허용하면 안 된다.

정수 입력의 결측값 경고는 별도다. 이번 weight는 결측 없는 정수로 사용했다. 결측이 가능한 운영 입력이라면 전처리·입력 스키마·학습 설계를 함께 변경해야 하며 타입만 바꿔 경고를 숨기지 않는다.

당시 성공 URI: `models:/m-95f8861d98244500a76fd53689fd676f`. 최초 실패한 Logged Model은 Failed로 남고, 성공 재시도는 Ready로 확인됐다. 실패 이력을 삭제하지 않아도 성공한 모델 사용에는 문제가 없었다.

### 20.2 v1 Registry 등록 — 한 번만 실행

```python
registered_v1 = mlflow.register_model(
    model_uri=model_info_v1.model_uri,
    name="fruit-classifier",
)
print("모델:", registered_v1.name, "버전:", registered_v1.version)
```

최초 실적은 버전 `1`. 같은 이름으로 다시 등록하면 새 버전이 추가된다. 같은 버전을 덮어쓰는 명령이 아니다.

### 20.3 v2 저장·Registry 등록

```python
input_example_v2 = pd.DataFrame({
    "weight": [170, 3500], "color_code": [0, 1]
})
signature_v2 = infer_signature(
    input_example_v2, color_robot.predict(input_example_v2)
)

with mlflow.start_run(run_id=run_id_v2):
    model_info_v2 = mlflow.sklearn.log_model(
        sk_model=color_robot,
        name="fruit-model",
        input_example=input_example_v2,
        signature=signature_v2,
        serialization_format="skops",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )
print("v2 모델 주소:", model_info_v2.model_uri)
```

저장 성공 후 다음 셀을 **한 번만** 실행한다.

```python
registered_v2 = mlflow.register_model(
    model_uri=model_info_v2.model_uri,
    name="fruit-classifier",
)
print("모델:", registered_v2.name, "버전:", registered_v2.version)
```

당시 URI는 `models:/m-bafd0c6cb57944889d6ac923733eb889`, Registry 버전은 `2`였다.

### 20.4 등록 버전으로 추론

아래의 `/1`, `/2`는 최초 실습 값이다. 다시 등록했다면 출력된 실제 버전으로 바꾼다.

```python
registry_v1 = mlflow.sklearn.load_model("models:/fruit-classifier/1")
registry_v2 = mlflow.sklearn.load_model("models:/fruit-classifier/2")

question_v1 = pd.DataFrame({"weight": [1700]})
question_v2 = pd.DataFrame({"weight": [1700], "color_code": [0]})

print("실습 정답: 사과")
print("버전 1:", registry_v1.predict(question_v1)[0])
print("버전 2:", registry_v2.predict(question_v2)[0])
```

실적: v1 수박, v2 사과.

| 위치 주소 | 의미 |
|---|---|
| `models:/m-...` | 저장된 Logged Model 고유 ID |
| `models:/fruit-classifier/1` | Registry 이름과 버전 |
| Nexus의 `1.0.0/model.joblib` | 직접 정한 버전 경로의 파일 |

## 21. 별칭으로 모델 선택

**실행 위치: Notebook / 영향: Registry 별칭 대상 변경, 모델 파일은 변경하지 않음**

### 21.1 current → 버전 2

```python
client = MlflowClient()
client.set_registered_model_alias(
    name="fruit-classifier", alias="current", version="2"
)
selected = client.get_model_version_by_alias("fruit-classifier", "current")
print("current 버전:", selected.version)

current_model = mlflow.sklearn.load_model("models:/fruit-classifier@current")
question = pd.DataFrame({"weight": [1700], "color_code": [0]})
print("예측:", current_model.predict(question)[0])
```

실적: current 버전 2, 사과.

### 21.2 current → 버전 1로 이동

```python
client.set_registered_model_alias(
    name="fruit-classifier", alias="current", version="1"
)

# 이미 로드된 객체는 자동으로 바뀌지 않으므로 다시 로드합니다.
current_model = mlflow.sklearn.load_model("models:/fruit-classifier@current")
question_v1 = pd.DataFrame({"weight": [1700]})
print("예측:", current_model.predict(question_v1)[0])
```

실적: 수박. 최종 실습 상태의 `current`는 **버전 1**이었다. 되돌리려면 별칭을 2로 설정하고 다시 로드한다.

별칭은 운영 승인이나 성능 보증이 아니다. 또한 버전 간 입력/출력이 달라지면 별칭만 바꿔 안전하게 교체할 수 없다. 이번 v1은 weight, v2는 weight+color_code를 필요로 한다.

## 22. 평가 기록과 Run 비교

**실행 위치: Notebook / 영향: 기존 Run에 metric·parameter 추가**

### 22.1 v1 점수 기록

```python
from sklearn.metrics import accuracy_score

exam_questions = pd.DataFrame({"weight": [170, 3500]})
exam_answers = ["사과", "수박"]
predictions_v1 = registry_v1.predict(exam_questions)
accuracy_v1 = accuracy_score(exam_answers, predictions_v1)

with mlflow.start_run(run_id=run_id_v1):
    mlflow.log_metric("toy_test_accuracy", accuracy_v1)
    mlflow.log_param("toy_test_count", len(exam_answers))

print(f"버전 1 정확도: {accuracy_v1:.0%}")
```

### 22.2 v2 점수 기록

```python
test_v2 = pd.DataFrame({"weight": [170, 3500], "color_code": [0, 1]})
answers_v2 = ["사과", "수박"]
predictions_v2 = registry_v2.predict(test_v2)
accuracy_v2 = accuracy_score(answers_v2, predictions_v2)

with mlflow.start_run(run_id=run_id_v2):
    mlflow.log_metric("toy_test_accuracy", accuracy_v2)
    mlflow.log_param("toy_test_count", len(answers_v2))

print(f"버전 2 정확도: {accuracy_v2:.0%}")
```

실적: 양쪽 100%.같은 두 과일이지만 모델별 입력은 다르다. 이 두 문제를 반복 관찰했으므로 독립 최종 평가가 아니다. 이름에 `toy_`를 붙여 교육용 점수임을 구분했다.

### 22.3 UI 확인 — 브라우저

1. MLflow → Model training → Experiments
2. `fruit-classifier-practice` 선택
3. 두 Run 선택 → Compare
4. `input_features`, `max_depth`, `toy_test_accuracy` 비교

실적:

| 값 | weight-only | weight-and-color |
|---|---|---|
| algorithm | DecisionTreeClassifier | DecisionTreeClassifier |
| max_depth | 1 | 2 |
| input_features | weight | weight,color_code |
| toy_test_count | 2 | 2 |
| toy_test_accuracy | 1.0 | 1.0 |

그래프의 두 선은 accuracy 1.0에서 만났다. `max_depth=2`는 허용 최대 깊이이며 실제 트리가 반드시 2단계라는 뜻은 아니다.

Run을 여러 번 다시 열어 기록했으므로 당시 Duration 1.4h/2.1h는 모델 학습 소요시간이 아니다. Run 시작부터 마지막 종료까지의 기록 시간이다. 실질적인 학습 시간은 별도 측정해야 한다.

## 23. Registry 모델의 API 서빙

MLflow는 모델·기록을 관리하고, 이번에는 FastAPI가 예측 API를 제공한다. MLflow의 내장 서빙 CLI를 사용한 실습은 아니다.

### 23.1 v1 API 작성 — Notebook / 파일 생성·덮어씀

```python
%%writefile /Users/jackson/Cloudera/Personal/ai-practice/fruit_api.py
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="MLflow 과일 모델 API")
mlflow.set_tracking_uri("http://127.0.0.1:5001")
model = mlflow.sklearn.load_model("models:/fruit-classifier/1")


class FruitInput(BaseModel):
    weight: int = Field(gt=0)


@app.post("/predict")
def predict(fruit: FruitInput):
    data = pd.DataFrame({"weight": [fruit.weight]})
    answer = model.predict(data)[0]
    return {"model_version": "1", "prediction": str(answer)}
```

### 23.2 v1 실행 — 새 Mac Terminal / 로컬 서버 시작

MLflow가 먼저 실행 중이어야 한다.

```bash
/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/python \
  -m uvicorn fruit_api:app \
  --app-dir "/Users/jackson/Cloudera/Personal/ai-practice" \
  --host 127.0.0.1 --port 8001
```

브라우저 `http://127.0.0.1:8001/docs` → POST /predict → Try it out → Execute.

```json
{"weight": 1700}
```

실제 응답:

```json
{"model_version": "1", "prediction": "수박"}
```

### 23.3 v2 API 작성 — Notebook / 별도 파일 생성

```python
%%writefile /Users/jackson/Cloudera/Personal/ai-practice/fruit_api_v2.py
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="MLflow 과일 모델 API - 버전 2")
mlflow.set_tracking_uri("http://127.0.0.1:5001")
model = mlflow.sklearn.load_model("models:/fruit-classifier/2")


class FruitInput(BaseModel):
    weight: int = Field(gt=0)
    color_code: Literal[0, 1]


@app.post("/predict")
def predict(fruit: FruitInput):
    data = pd.DataFrame({
        "weight": [fruit.weight],
        "color_code": [fruit.color_code],
    })
    answer = model.predict(data)[0]
    return {"model_version": "2", "prediction": str(answer)}
```

`Literal[0, 1]`은 색깔 코드로 두 값만 허용하는 선언이다. API의 `model_version` 응답은 이 예제에서 고정한 버전 문자열이다. 실제 모델 URI도 같은 버전으로 고정했다. 향후 URI를 변경하면 응답과 입력 계약도 함께 검토한다.

### 23.4 v2 실행 — 또 다른 Mac Terminal / 로컬 서버 시작

```bash
/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/python \
  -m uvicorn fruit_api_v2:app \
  --app-dir "/Users/jackson/Cloudera/Personal/ai-practice" \
  --host 127.0.0.1 --port 8002
```

브라우저 `http://127.0.0.1:8002/docs`에서 테스트한다.

```json
{"weight": 1700, "color_code": 0}
```

실제 응답:

```json
{"model_version": "2", "prediction": "사과"}
```

요청마다 MLflow에서 다운로드하는 것이 아니라 API 시작 시 한 번 로드하고 메모리에서 추론한다. 이 API들은 별칭이 아니라 숫자 버전에 고정했으므로 `current` 변경의 영향을 받지 않는다.

## 24. 파일 구조와 결과 요약

```text
/Users/jackson/Cloudera/Personal/ai-practice/
├── .venv/                          # Notebook 및 API 환경
├── 01_python_basics.ipynb
├── app.py                          # 은행 예제 API
├── fruit_api.py                    # MLflow 과일 버전 1 API
├── fruit_api_v2.py                 # MLflow 과일 버전 2 API
├── models/
│   ├── fraud_model.joblib
│   └── fruit-classifier/
│       ├── 1.0.0/
│       │   ├── model.joblib
│       │   └── metadata.json
│       └── 2.0.0/
│           ├── model.joblib
│           └── metadata.json
├── downloaded-models/
│   └── fruit-classifier/
│       ├── 1.0.0/model.joblib
│       └── 2.0.0/model.joblib
└── mlflow-server/
    ├── .venv/                      # MLflow 서버 전용 환경
    ├── mlflow.db
    └── artifacts/

Docker 별도 저장 공간:
  컨테이너 nexus-ai → Volume nexus-ai-data → /nexus-data
```

Nexus `1.0.0/2.0.0`과 MLflow `1/2`는 서로 독립된 버전 체계다. 두 저장소가 동기화되어 있지는 않다.

## 25. 재접속·재시작

### 25.1 다음 날 실습 재개 순서

1. Docker Desktop 실행
2. Nexus 컨테이너가 중지 상태일 때 `docker start nexus-ai`
3. 18.2 명령으로 MLflow 서버 시작
4. 5.4 명령으로 JupyterLab 시작
5. Notebook 열기. 저장된 출력과 현재 변수 존재 여부를 구분
6. API가 필요하면 23.2/23.4를 별도 Terminal에서 시작

이미 실행 중인 서버가 있으면 같은 명령을 반복하지 않는다. `docker run`은 새 컨테이너 생성이고 `docker start`는 기존 컨테이너 재시작이다.

### 25.2 기존 Registry만 사용하고 싶을 때 — Notebook

다시 학습·재등록할 필요 없이 아래 연결/로드 셀만 실행하면 된다.

```python
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5001")
client = MlflowClient()
registry_v1 = mlflow.sklearn.load_model("models:/fruit-classifier/1")
registry_v2 = mlflow.sklearn.load_model("models:/fruit-classifier/2")

print("버전 1 입력:", list(registry_v1.feature_names_in_))
print("버전 2 입력:", list(registry_v2.feature_names_in_))
```

### 25.3 Run ID 변수 복원 — Notebook

아래 값은 실제 기존 서버의 기록이다. 새 서버에서 재현했다면 자기 Run ID로 바꾼다. 기존 서버가 복원되지 않았거나 기록이 없으면 해당 ID를 사용할 수 없다.

```python
run_id_v1 = "38204aa4b5254469ad85ea9b8c2ac281"
run_id_v2 = "30eceae0cffc4cbf97be4b7030c50cdd"
```

### 25.4 종료

- API/Uvicorn: 해당 Terminal에서 Ctrl+C
- MLflow: 해당 Terminal에서 Ctrl+C, 완전히 종료될 때까지 대기
- JupyterLab: Notebook 저장 후 서버 종료. 브라우저 탭을 닫는 것과 kernel 종료는 다름
- Nexus: 충분한 DB 종료 시간을 준다.

```bash
docker stop --time=120 nexus-ai
```

모델·DB·Volume은 종료만으로 삭제되지 않는다.

## 26. 백업·복원·변경 관리

이 장은 후속 운영을 위해 추가한 절차이며, 대화에서 백업/복원 실행까지 검증한 것은 아니다. 기존 학습 산출물을 보존한 상태로 수행한다.

### 26.1 라이브러리 버전 기록 — Mac Terminal / 파일 생성

```bash
/Users/jackson/Cloudera/Personal/ai-practice/.venv/bin/python \
  -m pip freeze \
  > /Users/jackson/Cloudera/Personal/ai-practice/requirements-notebook.txt

/Users/jackson/Cloudera/Personal/ai-practice/mlflow-server/.venv/bin/python \
  -m pip freeze \
  > /Users/jackson/Cloudera/Personal/ai-practice/requirements-mlflow-server.txt
```

환경을 다시 만들 때는 가상환경 생성 후 해당 requirements로 설치한다. 패키지 가용성과 OS/CPU 조건은 다시 확인한다. 환경에 사설 저장소 URL이 포함되면 공유 전에 비밀정보 여부를 검토한다. `pip freeze`가 모델 성능 재현에 필요한 데이터·코드까지 보관하는 것은 아니다.

### 26.2 코드·모델 백업

Notebook을 ⌘S로 저장하고 `.ipynb`, API `.py`, models, metadata, requirements를 사내 승인 저장소나 백업 위치에 보관한다. `.venv` 자체를 옮겨 복원하는 대신 환경을 재생성한다. API 파일 변경 전에는 기존 파일을 timestamp 이름으로 보관한다.

### 26.3 MLflow 백업

1. MLflow로 기록하는 Notebook 작업과 관련 API 시작 작업을 중단한다.
2. MLflow Terminal에서 Ctrl+C로 서버를 완전히 종료한다.
3. 서버 데이터 파일을 함께 복사한다. SQLite가 살아 있는 동안 DB 파일만 복사하지 않는다.

**Mac Terminal / 로컬 백업 생성:**

```bash
(
  set -eu
  umask 077
  SOURCE="/Users/jackson/Cloudera/Personal/ai-practice/mlflow-server"
  BACKUP_DIR="$(mktemp -d "$HOME/mlflow-backup-XXXXXXXX")"
  cp -p "$SOURCE/mlflow.db" "$BACKUP_DIR/mlflow.db"
  if [ -d "$SOURCE/artifacts" ]; then
    cp -Rp "$SOURCE/artifacts" "$BACKUP_DIR/artifacts"
  fi
  printf 'MLflow 백업: %s\n' "$BACKUP_DIR"
)
```

복원은 서버를 종료한 상태에서 현재 DB·artifacts를 먼저 별도 보관한 뒤 같은 백업 시점의 DB와 artifacts를 **원래 경로**로 함께 복원한다. DB에 artifact 위치가 들어 있으므로 임의로 경로를 바꾸지 않는다. 다른 MLflow 버전에서 DB를 열면 migration이 발생할 수 있으므로 먼저 복사본과 같은 버전으로 검증한다.

### 26.4 Nexus 백업

컨테이너를 정상 중지한 뒤 `/nexus-data`를 보관한다. 아래는 파일 복사 방식의 로컬 실습 백업 예시이며 관리자 권한이 있는 Docker 사용자로 수행한다.

```bash
docker stop --time=120 nexus-ai

BACKUP_DIR="$(mktemp -d "$HOME/nexus-backup-XXXXXXXX")"
docker cp nexus-ai:/nexus-data "$BACKUP_DIR/nexus-data"

printf 'Nexus 백업: %s\n' "$BACKUP_DIR"
docker start nexus-ai
```

복사 실패 시 백업이 있다고 판단하지 않는다. 백업에는 계정·내부 설정이 포함될 수 있다. 복원은 기존 Volume을 덮어쓰지 않고 별도 Volume과 같은 Nexus 이미지에서 먼저 검증해야 한다. 제품/버전별 정식 백업·복원은 Sonatype 문서로 확인한다.

### 26.5 모델과 API 롤백

- Nexus: 기존 버전을 보존한다. 잘못된 신규 버전은 사용 중단하고 새 버전 경로로 교정한다.
- MLflow: 기존 버전은 삭제하지 않는다. 별칭을 이전 대상 버전으로 되돌린 뒤 모델을 재로드한다.
- API: 이전 코드·입력 계약·고정 모델 URI를 복원한 뒤 해당 API 프로세스만 재시작한다. 다른 정상 서비스를 재시작하지 않는다.
- 이번 과일 API는 v1/v2가 별도 파일·포트여서 새 v2에 문제가 생겨도 v1은 유지된다.
- 버전 간 입력 구조가 달라 무조건적인 별칭 전환은 안전한 롤백이 아니다.

## 27. 트러블슈팅

### 27.1 Python이 여전히 3.9.6

- 증상: 기본 `python3` 버전이 기존 값
- 원인: PATH 우선순위 또는 기존 셸 상태
- 확인: `command -v python3`, `python3 --version`
- 조치: 4.3의 PATH 확인, `rehash`. 또는 실습 가상환경 Python 절대 경로 사용
- 재발 방지: 서버 실행 명령에 가상환경 절대 경로 사용. OS Python 삭제 금지

### 27.2 `.zshrc` theme·env·pyenv 오류

- 증상: theme not found, missing `.local/bin/env`, pyenv command not found
- 원인: 기존 셸 설정이 없는 프로그램/파일을 참조
- 확인: Python 경로·버전을 먼저 확인하고 관련 설정 줄을 따로 검토
- 조치: 본 실습에서는 Python 3.12 선택을 확인하고 진행했다. 오류 줄을 무조건 삭제하지 않음
- 재발 방지: 셸 설정 변경 전 백업, 변경 범위를 PATH 한 줄로 제한

### 27.3 `NameError` 또는 기존 출력만 남음

- 증상: `fruit_robot`, `practice_questions`, `run_id_v1` 등이 없음
- 원인: kernel 재시작으로 메모리 초기화
- 확인: 필요한 변수를 출력하거나 이름 확인
- 조치: 과일은 11장·14장 순서로 복원. Registry만 쓰면 25.2 사용
- 재발 방지: 필요한 초기화 셀을 위쪽에 모으고 Run ID/모델 URI를 기록. 등록 셀을 무작정 Run All하지 않음

### 27.4 `unicorn` 설치

- 증상: CPU emulator 설명의 `unicorn` 패키지가 표시
- 원인: `uvicorn`과 철자 혼동
- 확인: Notebook에서 `%pip show uvicorn`
- 조치: `%pip install uvicorn`
- 재발 방지: `u-v-i-c-o-r-n` 확인. 불필요한 패키지를 삭제하려면 다른 사용 여부부터 확인

### 27.5 API 기본 주소에서 404

- 증상: `/`에 `{"detail":"Not Found"}`
- 원인: `/` 경로를 정의하지 않음
- 확인: 해당 포트의 `/docs`에서 제목과 POST /predict 확인
- 조치: `/docs`에서 요청. 이 메시지만으로 모델 오류로 판단하지 않음
- 재발 방지: API 경로·HTTP method를 구분. GET으로 POST API를 테스트하지 않음

### 27.6 포트 사용 중 / 서버 연결 거절

- 증상: `Address already in use` 또는 connection refused
- 원인: 중복 서버, 다른 서비스 점유, 서버 미실행
- 확인 — Mac Terminal:

```bash
lsof -nP -iTCP:5001 -sTCP:LISTEN
lsof -nP -iTCP:8001 -sTCP:LISTEN
```

- 조치: 어떤 프로세스인지 확인하고 해당 Terminal에서 정상 종료하거나 기존 서버 재사용
- 재발 방지: 포트 표 사용. 무차별 `kill -9` 금지

### 27.7 Nexus HTTP 400: MIME 판별 실패

- 증상: `Content type could not be determined: .../model.joblib`
- 원인: Raw 저장소의 Strict Content Type Validation
- 확인: ai-models 설정 확인
- 조치: ai-models의 해당 체크만 해제·저장, 업로드 재시도
- 재발 방지: Disable redeploy는 유지. 바이너리 모델 파일 저장 정책을 명시

### 27.8 Nexus 401/403 또는 같은 경로 재업로드 실패

- 원인: 인증 실패/권한 부족 또는 Disable redeploy 정책
- 확인: HTTP 응답 본문과 상태, 파일이 이미 있는지 Browse 확인
- 조치: 현재 관리자 암호·최소 권한 확인. 새 모델이면 새 버전 경로 사용
- 재발 방지: 파일 업로드 성공 후 반복 실행하지 않음. 운영 연계는 admin 대신 별도 권한 계정 사용 검토

### 27.9 MLflow `UntrustedTypesFoundException`

- 증상: `sklearn.tree._tree.Tree` 미신뢰로 모델 저장 실패
- 원인: skops의 타입 신뢰 검증
- 확인: 예외에 표시된 구체적인 타입과 모델 출처
- 조치: 직접 만든 모델만 20장의 `serialization_format="skops"`, 특정 `skops_trusted_types` 사용
- 재발 방지: 외부 모델에 모든 타입을 일괄 허용하지 않음. Failed/Ready Logged Model을 구분

### 27.10 MLflow 정수 열과 결측값 경고

- 원인: 정수 스키마가 결측 입력 표현과 충돌할 수 있음
- 확인: 실제 운영 입력에 결측이 가능한지 검토
- 조치: 이번 weight는 결측 없는 양의 정수로 API에서 제한. 결측이 필요하면 학습 전처리·스키마를 함께 설계
- 재발 방지: 경고를 숨기려고 데이터 의미 없이 float로만 변환하지 않음

### 27.11 등록할 때마다 버전이 늘어남

- 원인: `register_model()`은 새 버전을 생성
- 확인: 실제 출력 버전 번호, Registry UI
- 조치: 사용 단계는 `load_model()`만 실행. 기존 버전에 추가 기록할 때는 기존 Run ID 사용
- 재발 방지: 생성·등록 셀과 재사용 셀 분리, 새 번호를 1/2라고 가정하지 않음

### 27.12 별칭을 바꿨는데 API 결과 그대로

- 원인: 이미 로드된 모델은 자동 갱신 안 됨. 이번 API는 숫자 버전으로 고정
- 확인: 모델 URI가 숫자 버전인지 alias인지, 프로세스가 언제 로드했는지
- 조치: 필요한 경우 명시적 재로드/재시작 및 입력 계약 검증
- 재발 방지: 모델 선택·로드·프로세스 교체 절차를 함께 관리

### 27.13 화면의 Duration이 수 시간

- 원인: 같은 Run을 여러 차례 열어 모델/점수를 추가
- 확인: Run 시작·마지막 종료 시각
- 조치: 이를 모델 학습 시간으로 보고하지 않음
- 재발 방지: 실제 학습 시간은 별도 측정하여 metric으로 기록하는 추가 설계

### 27.14 모델 입력 열 불일치 / HTTP 422

- 원인: v1/v2 입력 차이 또는 필수 항목·범위 오류
- 확인: metadata, `feature_names_in_`, signature, API schema
- 조치: v1 weight만, v2 weight+color_code. color_code 0/1 및 양의 무게 사용
- 재발 방지: 모델 버전뿐 아니라 입력/출력 계약도 버전 관리

## 28. 최종 체크리스트

### 환경

- [ ] Python 3.12 경로 확인
- [ ] Notebook과 서버 환경 분리
- [ ] Notebook의 `sys.executable` 확인
- [ ] 모델·코드를 `.venv` 밖에 보관
- [ ] 실제 패키지 버전 기록

### 학습·평가

- [ ] 입력과 정답 분리 이해
- [ ] `fit()`과 `predict()` 차이 이해
- [ ] 학습·평가 자료 분리
- [ ] 쉬운 문제의 100%를 일반 성능으로 해석하지 않음
- [ ] 정상 오탐·이상 미탐의 차이 이해
- [ ] 가중치/임계값 변경의 tradeoff 관찰
- [ ] Decision Tree 규칙과 Random Forest 의견 종합 확인
- [ ] 특징 추가와 학습 자료 다양성의 차이 확인

### Nexus

- [ ] 컨테이너·Volume 보관 위치 이해
- [ ] Raw hosted `ai-models` Online
- [ ] MIME 문제 해결 후 업로드 201
- [ ] Disable redeploy 유지
- [ ] v1/v2 모델·metadata 보관
- [ ] 다운로드 200 및 다운로드 파일로 추론

### MLflow

- [ ] 서버와 Notebook 연결
- [ ] Experiment·두 Run 생성
- [ ] 파라미터와 metric 기록
- [ ] skops 오류의 특정 타입 처리
- [ ] Registry v1/v2 등록 및 실제 번호 확인
- [ ] 숫자 버전으로 로드·추론
- [ ] 별칭 이동 후 재로드
- [ ] 비교 UI의 설정·점수 확인

### 서빙

- [ ] 모델 API 시작 시 로드 구조 이해
- [ ] 은행 API 8000 정상/이상 응답
- [ ] 과일 v1 API 8001: 1,700g → 수박
- [ ] 과일 v2 API 8002: 1,700g 빨강 → 사과
- [ ] API 테스트와 운영 품질 검증의 차이 이해
- [ ] 백업과 재시작 계획 확인

## 29. 공식 참고 자료

아래 문서는 명령/API를 확인하는 참고 자료다. 정확한 실습 결과·버전·경로·Run ID는 사용자가 제공한 실행 기록을 근거로 했다. 문서의 최신 페이지 내용은 시간이 지나며 달라질 수 있다.

- [Jupyter 설치](https://jupyter.org/install)
- [Python venv](https://docs.python.org/3/library/venv.html)
- [Homebrew Python 3.12](https://formulae.brew.sh/formula/python@3.12)
- [scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [scikit-learn Random Forests](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [scikit-learn 모델 저장](https://scikit-learn.org/stable/model_persistence.html)
- [FastAPI 요청 본문](https://fastapi.tiangolo.com/tutorial/body/)
- [FastAPI 배포 개념](https://fastapi.tiangolo.com/deployment/concepts/)
- [Uvicorn 설정](https://www.uvicorn.org/settings/)
- [Nexus 공식 Docker 이미지](https://github.com/sonatype/docker-nexus3)
- [Nexus Raw 저장소·PUT 업로드·MIME 검증](https://help.sonatype.com/en/raw-repositories.html)
- [MLflow Tracking Server](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)
- [MLflow scikit-learn API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.sklearn.html)
- [MLflow Registry 튜토리얼·별칭](https://mlflow.org/docs/latest/ml/model-registry/tutorial)

이 문서의 명령은 교육용 Mac 환경을 대상으로 한다. Cloudera on-premises 7.3.3 / DS 1.5.5 SP4에 패키지나 서버를 설치하도록 지시하는 문서가 아니다. 해당 플랫폼으로 이전할 때는 Runtime·배포·인증·스토리지·네트워크 지원 범위를 별도로 확인한다.
