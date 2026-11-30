# Cloudera AI End-to-End 실습 Runbook

> Workbench JupyterLab → Experiments → ONNX → AI Registry → AI Inference → HTTPS 추론

- 작성일: 2026-11-30
- 검증 환경: CDP Private Cloud Base Runtime 7.3.3 / Data Services 1.5.5 SP4 / ECS
- 대상 독자: Cloudera 플랫폼 관리자 및 머신러닝 입문자
- 검증 결과: 과일 분류 모델을 Registry에 등록하고 Triton Endpoint에서 HTTP 200과 `사과 / 수박 / 사과` 응답 확인
- 문서 구성: 본문은 성공한 최종 절차, 부록은 기반 환경·TLS 구성과 문제 발생 시 확인 방법

## 목차

1. [목표와 구성](#1-목표와-구성)
2. [사전 요구사항](#2-사전-요구사항)
3. [프로젝트와 Session 생성](#3-프로젝트와-session-생성)
4. [기본 환경과 패키지 준비](#4-기본-환경과-패키지-준비)
5. [Experiments 연결 검증](#5-experiments-연결-검증)
6. [모델 학습 및 Notebook 추론](#6-모델-학습-및-notebook-추론)
7. [학습 기록 저장](#7-학습-기록-저장)
8. [ONNX 변환 및 예측 비교](#8-onnx-변환-및-예측-비교)
9. [모델 저장 및 AI Registry 등록](#9-모델-저장-및-ai-registry-등록)
10. [Inference Endpoint 배포](#10-inference-endpoint-배포)
11. [인증 및 실제 추론](#11-인증-및-실제-추론)
12. [완료 기준과 운영 관리](#12-완료-기준과-운영-관리)
13. [트러블슈팅](#13-트러블슈팅)
14. [부록 A: Ozone 및 서비스 준비](#14-부록-a-ozone-및-서비스-준비)
15. [부록 B: Registry·Inference TLS 구성](#15-부록-b-registryinference-tls-구성)
16. [공식 참고 문서](#16-공식-참고-문서)

## 1. 목표와 구성

### 1.1 실습 흐름

```text
Workbench JupyterLab
  ├─ 데이터 준비 및 Decision Tree 학습
  ├─ Experiments에 조건·평가 기록
  ├─ ONNX 변환 및 로컬 실행 비교
  └─ MLflow 형식으로 모델 저장
             ↓
AI Registry: fruit-classifier / Version 1
             ↓ Ozone에서 모델 제공
AI Inference: fruit-classifier-v1 / Triton
             ↓ 인증된 HTTPS 요청
결과: 사과, 수박, 사과
```

- **Training(학습):** 입력과 정답의 관계를 모델이 배우는 단계이다.
- **Inference(추론):** 학습한 모델에 입력을 주고 예측을 받는 단계이다.
- **Experiments:** 학습 조건, 평가 결과, 모델 파일을 실행 기록별로 저장한다.
- **AI Registry:** 배포할 모델과 버전을 관리한다.
- **ONNX:** 학습한 모델을 다른 실행 엔진에서 사용할 수 있도록 표현하는 형식이다.
- **AI Inference:** 등록된 모델을 API Endpoint로 제공한다. Workbench의 Model Deployments와 별도 서비스이다.

### 1.2 실제 검증 구성

| 구분 | 검증값 |
|---|---|
| Runtime | `7.3.3-1.cdh7.3.3.p0.84928234` |
| ECS Parcel | `1.5.5-h40000-b255-ecs-1.5.5-h40000-b255.p0.83511773` |
| Workbench | `mlx-dev`, 앞선 설치 화면 기준 `2.1.1` |
| Registry | `ai-registry-dev`, `1.18.1-b9` |
| Inference Service | `ai-inference-dev`, `1.15.1-b29` |
| ML Runtime | JupyterLab / Python 3.12 / Standard / `2026.08.1-b5` |
| Session Python | `3.12.13` |
| 프로젝트 | `fruit-classifier-py312` |
| 모델 이름 / 버전 | `fruit-classifier` / `1` |
| Serving Runtime | `Triton (26.03)` — Endpoint 화면 관측값 |
| Endpoint | `fruit-classifier-v1` |
| 모델 입력 | `features`: FP32, `[N, 2]`, 열 순서 `weight`, `color_code` |

제품·서비스·ML Runtime의 버전 체계는 서로 다르다. 위 조합은 본 환경의 검증 기록이며, 모든 Runtime 조합이 DS 1.5.5 SP4에서 호환된다는 의미는 아니다. 재설치 후 실제 버전을 다시 기록한다.

### 1.3 주소 및 식별자

| 항목 | 검증 환경 값 |
|---|---|
| Environment | `ecs155-1` |
| Workbench | `https://caimlxdev.apps.ecs155-1.vpc.cloudera.com` |
| Registry | `https://cairegdev.apps.ecs155-1.vpc.cloudera.com` |
| Inference Service | `https://caiinfdev.apps.ecs155-1.vpc.cloudera.com` |
| Registry Namespace | `registry-9e33` |
| Endpoint Namespace | `serving-default` |
| Experiment ID | `6irj-bi9h-vazg-vkn0` |
| 학습 Run ID | `475x-njhg-p2g4-pt4a` |
| Model ID | `w7r8-ygne-999r-7whc` |

**이름과 ID를 구분한다.** 새로 실습하면 Experiment ID, Run ID, Model ID는 바뀐다. 아래 코드는 새 실행 결과에서 변수를 보관하도록 작성하였다. 기존 검증 Run ID를 새 환경에 그대로 입력하지 않는다.

## 2. 사전 요구사항

### 2.1 플랫폼 준비

- Workbench, AI Registry, AI Inference Service가 동일 Environment에서 정상 구성되어 있다.
- Registry와 Inference Service의 상태가 `Ready`이다.
- Workbench 프로젝트 생성·Session 실행·모델 등록·Endpoint 배포 권한을 보유한다.
- Ozone S3 버킷 `ai-models-dev`와 자격증명 및 Ranger 정책이 준비되어 있다.
- Workbench에서 Registry·Inference 및 필요한 패키지 저장소로 연결 가능하다.
- 클라이언트가 각 서비스 인증서의 CA를 신뢰한다.
- 모델 실행용 CPU·메모리와 사용자/Resource Pool Quota에 여유가 있다.

### 2.2 자원 계획

기존 환경은 각 16 CPU / 64GB였으며, Worker CPU Requests가 약 98~99%로 예약되어 Inference 설치가 실패하였다. 이후 ECS를 자원 확대 목적으로 재생성했고, Inference 서비스와 Endpoint 배포가 성공했다.

재구성 계획은 **5개 노드, 각 32 vCPU / 64GB**였다. 이 문서에서는 실제 최종 노드 사양을 별도 확인 명령으로 검증해야 한다. 계획값을 Kubernetes가 인식한 실제 값으로 대체해 기록한다.

**실행 위치:** kubectl 사용 가능한 ECS 노드. **권한:** Node 조회.

```bash
kubectl get nodes \
  -o custom-columns='NODE:.metadata.name,CPU:.status.capacity.cpu,ALLOCATABLE_CPU:.status.allocatable.cpu,MEMORY:.status.allocatable.memory'
kubectl describe nodes
```

`Allocated resources`의 Requests와 노드별 여유를 확인한다. `kubectl top`의 실사용률만으로 스케줄링 가능 여부를 판단하지 않는다.

이번 Endpoint 설정은 **2 vCPU / 2GiB, Replica 1개**이다. Sidecar와 플랫폼 구성요소는 별도 자원을 사용한다. 공식 Inference 서비스 추가 요구량은 4 CPU cores / 7GB이며, 모델 실행 자원은 추가로 필요하다.

## 3. 프로젝트와 Session 생성

**실행 위치:** Workbench UI. **권한:** 프로젝트 생성 및 Session 실행.

1. `mlx-dev` → Projects → New Project.
2. `fruit-classifier-py312`라는 빈 프로젝트를 생성한다.
3. 새 Session을 다음과 같이 시작한다.

| 항목 | 설정 |
|---|---|
| Session Name | `fruit-py312-check` |
| Editor | JupyterLab |
| Kernel | Python 3.12 |
| Edition | Standard |
| Version | `2026.08.1-b5` |

4. Notebook → Python 3 (ipykernel)을 선택한다.
5. Notebook을 `01_fruit_classifier.ipynb`로 저장한다.

![검증한 Python 3.12 Runtime](cloudera-ai-01-runtime-version.png)

이전 프로젝트의 `.local`을 복사하지 않는다. 사용자 패키지는 프로젝트에 남으므로 새 Session 생성만으로 프로젝트 패키지가 초기화되지는 않는다.

다른 Session이 Quota를 사용 중이면 Notebook을 저장하고 Workbench의 **Stop**으로 종료한다. 브라우저 탭을 닫는 것만으로 Session은 종료되지 않는다. Stop하면 메모리 변수는 사라지지만 저장한 프로젝트 파일은 보존된다.

## 4. 기본 환경과 패키지 준비

이하 Python 코드는 별도 표기가 없으면 **위 Notebook의 셀**에서 실행한다. 관리자 권한은 필요하지 않다.

### 4.1 기본 정보 확인

```python
import sys
from importlib.metadata import distribution, PackageNotFoundError

print("Python:", sys.version.split()[0])
print("실행 경로:", sys.executable)

for name in ["numpy", "pandas", "mlflow-skinny", "mlflow-cml-plugin",
             "protobuf", "raz-client", "wrapt"]:
    try:
        dist = distribution(name)
        print(name, dist.version, dist.locate_file(""))
        if name == "wrapt":
            print(dist.read_text("WHEEL"))
    except PackageNotFoundError:
        print(name, "미설치")
```

확인된 기본 구성은 Python 3.12.13, NumPy 1.26.4, pandas 2.2.3, MLflow 2.19.0이다. MLflow Add-on은 `/opt/cmladdons/python/site-packages`에 제공되었다.

### 4.2 기본 의존성 이슈 기록

```python
%pip check
```

**본 환경에는 아래 선언상 충돌이 기본 상태부터 존재했다.** 이를 해결 완료로 간주하지 않는다.

| 구성요소 | 요구 조건 | 기본 환경 |
|---|---|---|
| mlflow-skinny 2.19.0 | protobuf `<6` | protobuf 7.34.0 |
| mlflow-cml-plugin 0.0.1 | protobuf `==4.25.3` | protobuf 7.34.0 |
| mlflow-cml-plugin 0.0.1 | typing-extensions `==4.10.0` | typing-extensions 4.12.2 |
| cml 1.0.0 | requests `==2.32.3` | requests 2.32.5 |

`raz-client`는 protobuf 7.34.0을 요구하므로 protobuf만 낮추는 방법은 다른 충돌을 만든다. 본 실습은 기본 Add-on을 변경하지 않고 MLflow 로딩, Experiments 기록, 모델 저장·등록, 실제 추론을 기능 검증하였다. **운영 적용 전에는 이 기본 조합의 지원 여부와 의존성 정합성을 Cloudera Support로 확인해야 한다.** 기능 검증 성공은 전체 패키지 호환성 보장이 아니다.

### 4.3 최종 성공 패키지 조합 설치

아래는 실습 재현용 고정 조합이다. 공식 인증 패키지 조합을 의미하지 않는다. 먼저 설치 계획을 확인한다.

```python
%pip install --dry-run \
    "numpy==1.26.4" \
    "scipy==1.14.1" \
    "scikit-learn==1.5.2" \
    "onnx==1.17.0" \
    "onnxruntime==1.20.1" \
    "skl2onnx==1.20.0"
```

기본 MLflow·protobuf·typing-extensions·requests를 변경하는 계획이 없는지 확인하고 설치한다.

```python
%pip install \
    "numpy==1.26.4" \
    "scipy==1.14.1" \
    "scikit-learn==1.5.2" \
    "onnx==1.17.0" \
    "onnxruntime==1.20.1" \
    "skl2onnx==1.20.0"
```

처음부터 `skl2onnx 1.20.0`을 사용한다. 1.18.0에서 발생한 Boolean/Integer 변환 오류를 재현할 필요가 없다.

Notebook 저장 후 **Kernel → Restart Kernel**을 수행한다. 패키지 설치는 프로젝트 환경에 영향을 주며, Runtime 이미지를 직접 수정하지 않는다. 기존 운영 프로젝트에 적용하는 경우 변경 전 패키지 목록을 보관하고 검증된 별도 프로젝트를 사용한다.

### 4.4 재시작 후 로딩 확인

```python
import sys
import numpy as np
import pandas as pd
import sklearn
import onnx
import onnxruntime as ort
import skl2onnx
import mlflow
import wrapt

print("Python:", sys.version.split()[0])
for module in [np, pd, sklearn, onnx, ort, skl2onnx, mlflow]:
    print(module.__name__, module.__version__)
print("OK: 기본 모듈 로딩 성공")
```

정상 기준: 오류 없이 로딩, 위에서 지정한 버전 확인. 이후 절차에서는 Kernel을 불필요하게 재시작하지 않는다.

## 5. Experiments 연결 검증

**영향:** 새 Experiment 또는 테스트 Run을 생성한다. MacBook의 `127.0.0.1:5001`을 설정하지 않는다. Workbench 기본 MLflow 연동을 사용한다.

```python
EXPERIMENT_NAME = "fruit-classifier-practice"
experiment = mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name="connection-check") as run:
    mlflow.log_param("purpose", "connection_check")
    mlflow.log_param("python_version", sys.version.split()[0])
    mlflow.log_metric("test_value", 1.0)
    print("연결 확인 Run ID:", run.info.run_id)

print("Experiment ID:", experiment.experiment_id)
```

Workbench → Project → Experiments에서 `fruit-classifier-practice`와 성공한 `connection-check`, `test_value=1`을 확인한다. 처음의 Experiment not found 안내는 새 Experiment 생성 메시지일 수 있다.

**Kernel 재시작 후에는 기존 Run을 열기 전에도 `mlflow.set_experiment(EXPERIMENT_NAME)`을 다시 실행한다.** 본 환경의 Cloudera 플러그인은 Experiment 문맥 없이 기존 Run을 조회할 때 오류가 발생하였다.

## 6. 모델 학습 및 Notebook 추론

### 6.1 데이터와 모델 생성

본 데이터는 설명을 위한 합성 데이터다. `color_code`는 빨강 0, 초록 1이다. 1,800g 사과도 실제 과일 통계가 아닌 교육용 설정이다.

```python
from sklearn.tree import DecisionTreeClassifier

fruit_data = pd.DataFrame({
    "weight": [100, 150, 200, 1800, 3000, 4000, 5000],
    "color_code": [0, 0, 0, 0, 1, 1, 1],
    "fruit": ["사과", "사과", "사과", "사과", "수박", "수박", "수박"]
})

X = fruit_data[["weight", "color_code"]].copy()
y = fruit_data["fruit"].copy()

fruit_model = DecisionTreeClassifier(max_depth=2, random_state=42)
fruit_model.fit(X, y)

print("학습 완료:", len(X), "건")
print("입력 항목:", list(fruit_model.feature_names_in_))
print("정답 종류:", list(fruit_model.classes_))
```

`fit(X, y)`는 학습이다. 입력 열의 순서는 배포 후에도 `weight`, `color_code`로 유지한다. 모델이 실제로 어느 특징을 사용하는지는 학습 결과에 따라 결정되며, 두 열을 모두 사용하도록 강제한 것은 아니다.

### 6.2 새로운 입력 예측

```python
test_data = pd.DataFrame({
    "weight": [170, 3500, 2000],
    "color_code": [0, 1, 0]
})

test_answers = np.array(["사과", "수박", "사과"])
python_predictions = fruit_model.predict(test_data)

result = test_data.copy()
result["실제 정답"] = test_answers
result["모델 예측"] = python_predictions
result["맞았나요"] = test_answers == python_predictions
display(result)
print(f"시험 결과: {result['맞았나요'].sum()} / {len(result)} 정답")
```

정상 결과: `사과`, `수박`, `사과`, 3/3 정답. `predict()`는 Notebook 안의 추론이다. 이 3건은 교육용 기능 확인이며, 일반화 성능을 입증하는 독립적인 대규모 평가는 아니다.

## 7. 학습 기록 저장

```python
mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name="decision-tree-weight-and-color") as run:
    mlflow.log_params({
        "algorithm": "DecisionTreeClassifier",
        "max_depth": 2,
        "random_state": 42,
        "input_features": "weight,color_code",
        "training_count": len(X),
        "toy_test_count": len(test_data),
        "sklearn_version": sklearn.__version__,
        "purpose": "learning_example"
    })
    mlflow.log_metric("toy_test_accuracy", float(result["맞았나요"].mean()))
    fruit_run_id = run.info.run_id

print("학습 Run ID:", fruit_run_id)
```

출력된 ID를 작업 기록에 보관한다. 반복 실행하면 새 Run이 생긴다.

![Experiments 학습 Run 및 평가 기록](cloudera-ai-02-experiment-runs.png)

## 8. ONNX 변환 및 예측 비교

### 8.1 ONNX 변환

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

onnx_model = convert_sklearn(
    fruit_model,
    initial_types=[("features", FloatTensorType([None, 2]))],
    target_opset={"": 15, "ai.onnx.ml": 1},
    options={id(fruit_model): {"zipmap": False}}
)

onnx.checker.check_model(onnx_model)
print("OK: ONNX 변환 및 구조 검사 완료")
print("IR 버전:", onnx_model.ir_version)
print("Opset:", [(i.domain or "ai.onnx", i.version)
                 for i in onnx_model.opset_import])
```

- `features`: 숫자 입력 하나, `[N, 2]` 형태. N은 한 번에 입력하는 과일 수다.
- 입력 숫자는 FP32로 전달한다.
- `zipmap=False`: 확률 출력을 딕셔너리 대신 숫자 텐서로 만든다.
- 검증 시 IR 8, `ai.onnx.ml=1`, 기본 ONNX Opset 15가 출력되었다. 기본 도메인 항목이 중복 표시됐지만 구조 검사 및 서버 추론까지 성공하였다.
- ONNX 패키지 버전만으로 서버 호환성이 보장되지는 않는다. 실제로 사용한 연산자·Opset 및 서버 실행을 확인한다.

### 8.2 ONNX Runtime 결과 비교

```python
onnx_session = ort.InferenceSession(
    onnx_model.SerializeToString(),
    providers=["CPUExecutionProvider"]
)

test_array = test_data[["weight", "color_code"]].to_numpy(dtype=np.float32)
input_name = onnx_session.get_inputs()[0].name
onnx_outputs = onnx_session.run(None, {input_name: test_array})

# 출력 순서에 의존하지 않고 이름으로 연결
output_names = [item.name for item in onnx_session.get_outputs()]
onnx_output_map = dict(zip(output_names, onnx_outputs))
onnx_predictions = onnx_output_map["label"].reshape(-1)

comparison = test_data.copy()
comparison["Python 예측"] = fruit_model.predict(test_data)
comparison["ONNX 예측"] = onnx_predictions
comparison["일치"] = comparison["Python 예측"].to_numpy() == onnx_predictions
display(comparison)

assert np.array_equal(fruit_model.predict(test_data), onnx_predictions)
print("OK: Python·ONNX 예측 일치")
for item in onnx_session.get_outputs():
    print(item.name, item.type, item.shape)
```

정상 기준: 3건 모두 일치. 로컬 출력은 `label: tensor(string) [None]`, `probabilities: tensor(float) [None, 2]`였다. 서버 메타데이터에서는 label이 `[N, 1]`로 표현됐으므로 실제 호출은 서버 메타데이터를 따른다.

## 9. 모델 저장 및 AI Registry 등록

### 9.1 기존 학습 Run에 모델 저장

```python
import mlflow.onnx
from mlflow.models import infer_signature

mlflow.set_experiment(EXPERIMENT_NAME)

signature = infer_signature(
    {"features": test_array},
    {
        "label": onnx_output_map["label"],
        "probabilities": onnx_output_map["probabilities"]
    }
)

with mlflow.start_run(run_id=fruit_run_id):
    model_info = mlflow.onnx.log_model(
        onnx_model=onnx_model,
        artifact_path="model",
        signature=signature,
        pip_requirements=[
            "numpy==1.26.4",
            "onnx==1.17.0",
            "onnxruntime==1.20.1"
        ]
    )

model_uri = model_info.model_uri
print("ONNX 모델 저장 완료:", model_uri)
```

정상 결과: `runs:/<이번 Run ID>/model` 형식의 URI. `pip_requirements`는 모델에 요구 버전을 기록하는 옵션이며 현재 환경에 재설치하는 명령이 아니다. 여기에 기재한 환경 파일이 Triton 서버 버전 자체를 변경하는 것도 아니다.

Kernel을 재시작한 경우 `fruit_run_id`에 본인이 보관한 Run ID를 다시 설정하고, 6·8절의 메모리 변수를 재생성한다. 기존 Run에 기록만 다시 추가할 때 7절의 새 Run 생성 셀은 반복하지 않는다.

### 9.2 Registry 등록

**영향:** 새 모델 또는 새 모델 버전을 생성한다. 등록 코드 반복 실행은 버전을 추가할 수 있다.

```python
mlflow.set_experiment(EXPERIMENT_NAME)

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name="fruit-classifier"
)

print("등록된 모델 이름:", registered_model.name)
print("등록된 버전:", registered_model.version)
```

Control Plane → Registered Models → Registry 필터 `ai-registry-dev`에서 모델을 확인한다. 검증 결과는 Version 1, Status Ready, Source MLFlow, Visibility Private였다.

![AI Registry 등록 모델과 Version 1](cloudera-ai-03-registry-model.png)

모델 이름 `fruit-classifier`와 서버 Model ID는 다르다. 상세 화면의 Model ID를 이후 호출에 사용한다. 이 단계까지 성공하면 별도 Registry 연동도 기능 검증된 것이다.

## 10. Inference Endpoint 배포

**실행 위치:** Cloudera AI Control Plane. **권한:** 해당 모델 조회·Endpoint 생성.

1. Registered Models에서 `fruit-classifier` 버전을 선택한다.
2. Deploy Model → `ecs155-1 / ai-inference-dev` 선택 → Deploy.
3. 다음 5단계를 진행한다.

### 10.1 Endpoint Details

| 항목 | 값 |
|---|---|
| Environment & Inference Service | `ecs155-1 / ai-inference-dev` |
| Name | `fruit-classifier-v1` |
| Description | `Decision Tree fruit classifier using weight and color_code. ONNX version 1 for learning.` |

### 10.2 Model Builder

| 항목 | 값 |
|---|---|
| AI Registry | `ai-registry-dev` |
| Model Name | `fruit-classifier` |
| Version | `1` — 이번에 등록한 버전에 맞춤 |
| Traffic Allocation | 100% |

### 10.3 Resource Profile

| 항목 | 값 |
|---|---|
| GPU Model | 선택하지 않음 |
| GPU | 0 |
| CPU | 2 vCPU |
| Memory | 2 GiB |
| Autoscale Minimum / Maximum | 1 / 1 |
| Metric Type | Request Per Second |
| Target Metric Value | 200 |

최소·최대 Replica가 모두 1이므로 이번 실습에서 Replica 확장은 일어나지 않는다. 이 값은 작은 모델의 기능 검증 시작값이며 운영 부하에 대한 용량 보장은 아니다.

![Resource Profile 입력 화면](cloudera-ai-04-endpoint-resources.png)

위 스냅샷은 **입력 전 화면**으로 Maximum이 3으로 표시된다. 최종 설정은 다음 Review 화면의 **1–1**이다.

### 10.4 Advanced Options

- Environment Variables: 추가하지 않음.
- Persistent Volume Storage: 선택하지 않음.
- Tags: 비워둠.

### 10.5 Review and Create

모델·버전·자원·Replica를 확인하고 Create Endpoint를 실행한다.

![최종 Review 설정](cloudera-ai-05-endpoint-review.png)

**변경 영향:** 모델 다운로드 및 추론용 Pod가 생성되고 자원을 사용한다. Registry의 원본 모델은 보존된다. 롤백은 이번 Endpoint만 삭제하는 방식이며 Registry 모델과 Ozone 버킷을 함께 삭제하지 않는다.

### 10.6 배포 완료 확인

정상 기준: Status Running, Served Models의 Replica 1/1, Traffic 100%.

![Endpoint Running 및 Triton Runtime](cloudera-ai-06-endpoint-running.png)

검증 환경의 Endpoint Base URL:

```text
https://caiinfdev.apps.ecs155-1.vpc.cloudera.com/namespaces/serving-default/endpoints/fruit-classifier-v1
```

## 11. 인증 및 실제 추론

### 11.1 토큰 준비

Endpoint Details → Generate Key / Token에서 **Code Sample이 요구하는 CDP Token**을 준비한다. 이 문서는 Bearer CDP Token 방식으로 검증하였다. 다른 종류의 Key가 같은 인증 방식이라고 가정하지 않는다.

토큰은 코드·Git·스크린샷·Notebook 출력에 저장하지 않는다. `getpass` 입력란에만 입력한다. 토큰이 노출됐다면 새 토큰을 사용하고 지원되는 폐기 절차를 따른다. 토큰 입력 화면 스냅샷은 본 문서에서 제외했다.

### 11.2 모델 메타데이터 조회

**실행 위치:** 위 Notebook. **권한:** Endpoint 접근 가능한 토큰.

```python
import json
import getpass
import requests

BASE_URL = (
    "https://caiinfdev.apps.ecs155-1.vpc.cloudera.com"
    "/namespaces/serving-default/endpoints/fruit-classifier-v1"
)
MODEL_NAME = "w7r8-ygne-999r-7whc"  # 새 환경에서는 실제 Model ID로 변경

CDP_TOKEN = getpass.getpass("CDP Token 입력: ").strip()
headers = {
    "Authorization": f"Bearer {CDP_TOKEN}",
    "Content-Type": "application/json"
}

response = requests.get(
    f"{BASE_URL}/v2/models/{MODEL_NAME}",
    headers=headers,
    timeout=30
)
print("HTTP status:", response.status_code)
response.raise_for_status()
metadata = response.json()
print(json.dumps(metadata, ensure_ascii=False, indent=2))
```

본 환경에서는 requests의 기본 TLS 검증으로 HTTP 200을 확인했다. 다른 실행 호스트의 CA 신뢰까지 확인한 것은 아니다. TLS 오류가 있으면 올바른 CA bundle을 `verify="/실제/CA파일.pem"`으로 지정한다. `verify=False`는 사용하지 않는다.

실제 서버 메타데이터:

| 입출력 | 이름 | 타입 | Shape |
|---|---|---|---|
| Input | features | FP32 | `[-1, 2]` |
| Output | probabilities | FP32 | `[-1, 2]` |
| Output | label | BYTES | `[-1, 1]` |

`-1`은 가변 건수를 의미한다. 응답 순서가 아니라 출력 이름으로 결과를 식별한다.

### 11.3 실제 추론 요청

```python
payload = {
    "inputs": [{
        "name": "features",
        "shape": [3, 2],
        "datatype": "FP32",
        "data": [
            170.0, 0.0,
            3500.0, 1.0,
            2000.0, 0.0
        ]
    }],
    "outputs": [{"name": "label"}]
}

response = requests.post(
    f"{BASE_URL}/v2/models/{MODEL_NAME}/infer",
    headers=headers,
    json=payload,
    timeout=30
)
print("HTTP status:", response.status_code)
response.raise_for_status()
inference_result = response.json()
print(json.dumps(inference_result, ensure_ascii=False, indent=2))
```

`shape=[3, 2]`는 과일 3개 × 특징 2개다. `data`는 행 순서대로 펼친 숫자이며, 각 과일의 값은 반드시 `weight`, `color_code` 순서로 전달한다.

### 11.4 검증한 응답

HTTP status: `200`

```json
{
  "model_name": "w7r8-ygne-999r-7whc",
  "model_version": "1",
  "outputs": [{
    "name": "label",
    "datatype": "BYTES",
    "shape": [3, 1],
    "data": ["사과", "수박", "사과"]
  }]
}
```

코드로도 결과를 확인한다.

```python
labels = next(item["data"] for item in inference_result["outputs"]
              if item["name"] == "label")
assert labels == ["사과", "수박", "사과"]
assert str(inference_result["model_version"]) == "1"
print("OK: 실제 Endpoint의 추론 결과 3건이 일치합니다.")
```

## 12. 완료 기준과 운영 관리

### 12.1 완료 체크리스트

- [x] Workbench에서 Python 3.12 Session 실행
- [x] MLflow 및 Cloudera Experiments 연결 확인
- [x] 데이터 준비·학습·Notebook 추론
- [x] 학습 조건과 교육용 평가 결과 기록
- [x] ONNX 변환·구조 검사·Python 예측 비교
- [x] Registry Version 1의 Ready 확인
- [x] Endpoint Running 및 Replica 1/1 확인
- [x] 인증된 HTTPS 메타데이터 조회 HTTP 200
- [x] 실제 추론 HTTP 200 및 3건 예측 일치
- [ ] Runtime/Add-on 기본 의존성의 정식 지원 확인 — 미해결 사항
- [ ] 실제 업무 데이터의 정확도·성능·부하·권한 검증 — 본 실습 범위 밖

### 12.2 보관할 정보

- Notebook, 합성 데이터 정의, 입력 특징의 순서와 타입.
- Runtime Version 및 Image Identifier, Python·패키지 버전.
- Experiment/Run ID, 모델 URI, Registry 이름, Model ID/Version.
- Endpoint 이름·URL·Replica·자원 설정.
- TLS 인증서 Serial·만료일, 개인키의 안전한 보관 위치, Secret 백업.
- 아직 해결하지 않은 기본 의존성 경고.

토큰·비밀번호·개인키·S3 Secret은 Git에 저장하지 않는다. Notebook 출력도 제출 전에 확인한다.

### 12.3 재개 및 롤백

- Session 종료 전에 Notebook을 저장한다. 종료 후 메모리의 모델이 사라지는 것은 정상이다.
- Kernel 재시작 후 import, Experiment 선택, 필요한 학습·변환 셀을 재실행한다.
- 기존 Run을 사용할 때는 보관한 ID를 설정한다. 신규 Run 생성·Registry 등록 셀을 무조건 일괄 재실행하지 않는다.
- Endpoint를 정리할 때는 UI에서 삭제 대상을 확인한다. Registry의 원본 모델 버전은 유지한다.
- 모델 개선은 새 버전으로 등록하여 검증한다. Version 1을 보관하면 필요할 때 동일 버전을 다시 배포할 수 있다.

## 13. 트러블슈팅

### 13.1 Session이 Out of Quota

- **증상:** `The workload requires an additional 2 Core(s) CPU to be scheduled`.
- **가능한 원인:** 사용자/Resource Pool 등의 할당 한도. 노드의 물리 CPU 부족과 구분한다.
- **확인 방법:** 실행 중인 Sessions, 사용자 Quota, Resource Pool을 확인한다.
- **조치:** Notebook 저장 후 불필요한 기존 Session만 Stop한다. 본 환경에서는 기존 Session 종료 직후 새 Session이 실행됐다.
- **재발 방지:** 동시 Session 수와 자원 프로필을 관리한다. 브라우저 탭 종료를 Session 종료로 간주하지 않는다.

### 13.2 Inference 설치 Pending / Helm timeout

- **증상:** `kserve`, `cml-serving` unhealthy, `context deadline exceeded`.
- **가능한 원인:** CPU 요청량 부족, taint/affinity, 이미지·스토리지 문제 등을 Events로 구분한다.
- **확인 방법:** 다음 조회를 수행한다.

**실행 위치:** kubectl 실행 가능한 ECS 노드. **권한:** Pod/Node 조회. **영향:** 조회만 수행.

```bash
kubectl get pods -A -o wide
kubectl describe nodes
# 실제 namespace와 Pod 이름으로 변경
kubectl -n kserve describe pod REPLACE_WITH_POD_NAME
```

본 환경의 이전 Worker 3대는 CPU 예약 여유가 합계 426m였고, Pending Pod 10개의 유효 요청량은 약 2,635m였다. Init sidecar의 `restartPolicy: Always`와 후속 Init의 동시 실행 요구량까지 계산했다. 서로 다른 ReplicaSet의 KServe Pod를 모두 상시 필요한 Replica로 단정하지 않는다.

- **조치:** 불필요한 워크로드 정리 또는 Worker 용량 확보. control-plane taint를 제거하거나 관리 Pod requests를 임의로 낮추지 않는다.
- **백업/롤백:** ECS 재생성 전 프로젝트, 외부 NFS, Ozone, 설정, 인증서를 보관한다. 기존 환경 유지가 가능하면 새 환경 검증 후 전환한다. Secret YAML만으로 전체 환경을 복원할 수 있다고 간주하지 않는다.
- **재발 방지:** 모델 Endpoint, 업데이트 중 추가 Pod, 장애 시 재배치까지 포함해 용량을 계획한다.

### 13.3 Python/Add-on 불일치 및 의존성 경고

- **증상:** Python 3.11에 `cp312` wrapt Wheel이 연결되거나 protobuf 의존성이 충돌한다.
- **확인 방법:** 4.1~4.2절의 메타데이터 및 `pip check`.
- **조치:** 본 실습은 새 Python 3.12 프로젝트를 사용했다. 기본 Add-on을 삭제하지 않고 미해결 경고를 기록했으며, MLflow 기능을 개별 검증했다.
- **재발 방지:** 최신 패키지 일괄 설치를 피하고 Runtime/Add-on의 지원 조합을 확인한다. 의존성 검사와 실제 기능 검증을 별개로 수행한다.

### 13.4 ONNX 변환: Expected an int, got a boolean

- **증상:** `nodes_missing_value_tracks_true: [False, ...]`에서 TreeEnsembleClassifier 생성 실패.
- **원인:** 변환기가 정수 속성에 Boolean을 전달했다.
- **확인 방법:** 전체 traceback에서 해당 속성과 설치된 변환기 버전을 확인한다.
- **조치:** 본 환경은 `skl2onnx 1.18.0`을 `1.20.0`으로 변경하고 Kernel 재시작·재학습 후 성공했다. 본문은 처음부터 성공 버전을 사용한다.
- **재발 방지:** 변환기 버전 고정, ONNX 구조 검사, Python/ONNX/서버 예측 비교. protobuf를 임의로 낮춰 회피하지 않는다.

### 13.5 Missing the required parameter experiment_id

- **증상:** `start_run(run_id=...)`로 기존 Run을 여는 단계에서 실패.
- **가능한 원인:** 본 환경은 Kernel 재시작 후 Experiment 선택 정보가 초기화되어 있었다.
- **확인 방법:** Experiment를 재선택해 ID와 오류 재현 여부를 확인한다.
- **조치:** `mlflow.set_experiment("fruit-classifier-practice")` 실행 후 기존 Run을 연다.
- **재발 방지:** 모델 저장 셀에도 Experiment 선택을 포함한다. 실패 복구 중 불필요한 모델 버전을 만들지 않는다.

### 13.6 TLS 오류 또는 HTTP 404

- **증상:** `unable to get local issuer certificate`.
- **가능한 원인:** 제공 인증서의 CA와 클라이언트 신뢰 CA가 다르거나 체인이 누락됨.
- **확인 방법:** 서버의 Issuer/SAN, 제공 체인과 지정 CA를 확인한다. 본 환경의 초기 인증서는 RKE2 CA 발급이었다.
- **조치:** 본 환경은 CM Auto-TLS CA로 개별 FQDN 인증서를 발급해 적용했다. 기존 Secret을 먼저 백업한다.
- **404 구분:** `/`의 404만으로 API 장애를 판단하지 않는다. 본 환경은 TLS 확인 후 `/swagger-ui/` 및 실제 모델 API를 검증했다.
- **재발 방지:** CA 배포와 인증서 만료일 관리. `curl -k`, `verify=False`를 상시 해결책으로 사용하지 않는다.

### 13.7 추론 401 / 403 / 400

- **증상:** 인증 또는 요청 오류 응답.
- **확인 방법:** 401/403은 토큰 만료·종류·사용자 권한·모델 공개 범위를, 400은 메타데이터의 입력명·FP32·shape·요소 수를 확인한다.
- **조치:** 올바른 토큰을 발급하고 실제 서버 메타데이터에 맞춰 요청한다. 3×2 입력은 숫자 6개다.
- **재발 방지:** Code Sample과 메타데이터를 기준으로 호출한다. Endpoint 이름과 Model ID를 혼동하거나 토큰을 로그로 출력하지 않는다.

## 14. 부록 A: Ozone 및 서비스 준비

본 부록은 본문의 사전 요구사항이 아직 구성되지 않은 경우의 준비 요약이다. AWS CLI 설치와 S3 읽기·쓰기·삭제 검증의 상세 절차는 [Ozone 저장소 구성 가이드](Cloudera_AI_Registry_Ozone_Storage_Setup_Guide.md)를 참고한다. 해당 참고 문서는 2026-11-25 기준으로, 현재 서비스의 생성·TLS 완료 여부는 본 Runbook을 기준으로 한다.

### 14.1 Ozone

**실행 위치:** Base/CM 호스트 `ccycloud-1`. **권한:** keytab 조회 및 Ozone 권한. root 셸에서도 Kerberos 인증 주체를 확인한다.

```bash
kinit -kt /cdep/keytabs/systest.keytab systest@QE-INFRA-AD.CLOUDERA.COM
klist
ozone s3 getsecret
```

`awsAccessKey`와 `awsSecret`을 안전하게 보관한다. S3 Gateway 서비스 principal과 Registry의 저장소 접근 사용자를 혼동하지 않는다.

Ranger `cm_ozone`에 다음 범위로 정책을 구성한다. 같은 리소스 범위의 기존 정책이 있으면 통합하고, 중복 정책을 만들지 않는다. 변경 전 기존 정책은 다운로드해 보관한다.

| 리소스 | 사용자 | 허용 권한 |
|---|---|---|
| Volume `s3v` | systest | Read |
| Volume `s3v` / Bucket `ai-models-dev` / Key `*` | systest | Read, List, Create, Write, Delete |

이는 실습에서 검증한 통합 정책이다. 버킷 삭제 방지까지 분리 검증한 정책이 아니며, 운영 시 용도별 계정과 최소 권한을 설계한다.

기존 버킷은 재생성하거나 삭제하지 않는다. 버킷이 없는 경우에만 생성한다.

```bash
ozone sh volume info /s3v
ozone sh bucket create --layout OBJECT_STORE /s3v/ai-models-dev
ozone sh bucket info /s3v/ai-models-dev
```

AWS CLI는 선택적인 S3 검증 도구이며 Registry 자체의 필수 설치 구성요소가 아니다. 검증 프로필 `ai-registry-dev`는 위 자격증명, Region `us-east-1`, 출력 `json`을 사용했다.

**실행 위치:** 해당 프로필이 등록된 `ccycloud-1`, root. **영향:** 조회만 수행.

```bash
AWS_CA_BUNDLE=/var/lib/cloudera-scm-agent/agent-cert/cm-auto-in_cluster_ca_cert.pem \
AWS_PAGER="" \
/opt/aws-cli-ai-registry-bin/aws \
  --profile ai-registry-dev \
  --endpoint-url https://ccycloud-1.jshin-hanwha.root.comops.site:9879 \
  s3api list-objects-v2 --bucket ai-models-dev --max-keys 5
```

기존 작업에서 업로드 → 다운로드 → 원본 비교 → 테스트 객체 삭제까지 성공했다. AWS CLI가 다른 경로에 설치됐다면 실제 실행 경로를 사용한다.

### 14.2 AI Registry 생성

Control Plane → AI Registries → Create AI Registry.

| 항목 | 값 |
|---|---|
| Environment | ecs155-1 |
| Service Name | ai-registry-dev |
| Subdomain | cairegdev |
| S3 Access / Secret | 발급한 systest 자격증명 |
| Bucket | ai-models-dev |
| Endpoint | `https://ccycloud-1.jshin-hanwha.root.comops.site:9879` |
| Region | us-east-1 |

Ready 후 Details의 Domain과 Namespace를 기록한다. 재생성하면 Namespace와 CRN이 바뀐다.

![새 환경 Registry Details](cloudera-ai-08-registry-details.png)

### 14.3 AI Inference Service 생성

Control Plane → AI Inference Services → Create.

| 항목 | 값 |
|---|---|
| Name | ai-inference-dev |
| Static Subdomain | caiinfdev |
| Environment | ecs155-1 |
| Storage | Use AI Registry Storage Credentials |
| Advanced Configuration | 이번 실습에서는 비워둠 |

같은 Environment의 Registry가 감지되면 저장소 자격증명 재사용을 선택할 수 있다. 실습은 Registry의 자격증명을 재사용했다. 운영에서는 모델 다운로드용 읽기 전용 계정 분리를 검토한다.

**영향:** 신규 서비스가 클러스터 자원을 사용한다. 기존 데이터를 변경하지 않는다. **롤백:** 종속 Endpoint를 확인한 후 이번 신규 서비스만 삭제한다. Ozone 버킷과 Registry를 함께 삭제하지 않는다.

Pod Ready뿐 아니라 Control Plane의 Ready까지 확인한다.

**실행 위치:** kubectl 가능한 ECS 노드. **권한:** Pod 조회.

```bash
kubectl get pods -A -o wide \
  | awk 'NR == 1 || $1 == "cml-serving" || $1 == "kserve" || $1 == "knative-serving"'
```

![Inference Service Details](cloudera-ai-09-inference-details.png)

## 15. 부록 B: Registry·Inference TLS 구성

### 15.1 적용 범위

- 초기 서비스가 RKE2 CA 발급 인증서를 제공해 CM Auto-TLS CA 지정 curl이 실패했다.
- SAN `*.apps.ecs155-1.vpc.cloudera.com`은 대상 호스트명을 포함했다. 관찰된 원인은 발급 CA 차이였다.
- 본 절차는 Registry와 Inference에 **서로 다른 개인키 및 단일 FQDN 인증서**를 준비한다.
- Registry 문서의 dedicated certificate 절에는 SP2 CHF1 이하를 명시한 부분이 있다. 이를 SP4의 일반적인 wildcard 금지 조건으로 해석하지 않고, 본 환경에서 채택한 성공 구성으로 기록한다.
- `read_obfuscated_password`는 CM 내부 함수이며 공개 안정 API가 아니다. 아래 직접 서명은 본 환경의 수행 이력이지, 공식 CM CA 발급 API를 의미하지 않는다. 운영에서는 승인된 PKI 절차 및 지원 조건을 확인한다.
- 직접 서명은 CM CA 데이터베이스에 이력을 남기지 않으므로 Serial·만료일·배포 대상을 별도로 관리한다.

### 15.2 서비스별 값

| 항목 | Registry | Inference |
|---|---|---|
| 작업명 | ai-registry | ai-inference |
| FQDN | cairegdev.apps.ecs155-1.vpc.cloudera.com | caiinfdev.apps.ecs155-1.vpc.cloudera.com |
| 적용 명령 | upload-cert-cair | upload-cert-caii |
| Secret | ingress-default-cert-mr | ingress-default-cert-caii |
| Secret Namespace | istio-ingress | istio-ingress |

이하 작업은 **서비스 하나씩** 수행한다. Registry 인증서를 Inference에 재사용하지 않는다.

### 15.3 CSR 생성 — ECS

**실행 위치:** ecs155-1. **권한:** root. **영향:** 신규 파일 생성만 수행.

대상에 맞춰 SERVICE와 FQDN을 지정한다. 아래는 Inference 예시다.

```bash
umask 077
SERVICE='ai-inference'
FQDN='caiinfdev.apps.ecs155-1.vpc.cloudera.com'
TLS_DIR="$(mktemp -d /root/${SERVICE}-tls.XXXXXXXX)"

cat > "$TLS_DIR/server.cnf" <<EOF_CNF
[req]
prompt = no
distinguished_name = dn
req_extensions = server_ext
[dn]
CN = ${FQDN}
[server_ext]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = DNS:${FQDN}
EOF_CNF

openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 \
  -out "$TLS_DIR/server.key"
openssl req -new -key "$TLS_DIR/server.key" \
  -config "$TLS_DIR/server.cnf" -out "$TLS_DIR/server.csr"
openssl req -in "$TLS_DIR/server.csr" -noout -verify -subject
printf 'TLS_DIR=%s\n' "$TLS_DIR"
```

출력한 TLS_DIR을 기록한다. CM에는 CSR과 설정 파일만 전달한다.

```bash
# 같은 ECS 셸에서 실행
SIGN_DIR="/root/${SERVICE}-sign-$(basename "$TLS_DIR")"
ssh root@ccycloud-1.jshin-hanwha.root.comops.site \
  "umask 077; mkdir -p '$SIGN_DIR'"
scp "$TLS_DIR/server.csr" "$TLS_DIR/server.cnf" \
  "root@ccycloud-1.jshin-hanwha.root.comops.site:$SIGN_DIR/"
printf 'CM_SIGN_DIR=%s\n' "$SIGN_DIR"
```

### 15.4 CA 확인 및 서명 — CM

**실행 위치:** ccycloud-1. **권한:** root. **영향:** 신규 인증서 생성. 기존 CA 파일은 변경하지 않는다.

CA 인증서와 만료일을 확인한다. 발급 인증서 유효기간이 CA 만료일을 초과하지 않도록 한다.

```bash
openssl x509 \
  -in /opt/cloudera/CMCA/trust-store/cm-auto-in_cluster_ca_cert.pem \
  -noout -subject -issuer -dates -fingerprint -sha256
```

아래 `work`를 출력된 CM_SIGN_DIR로 변경한다. CA 공개키를 비교하고 CSR 검증 후 365일로 서명한다. 본 환경 CA 만료일은 2031년으로 발급 인증서 만료일보다 뒤였다.

```bash
python3 - <<'PY'
import sys
import secrets
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0, "/opt/cloudera/cm-agent/lib/python3.12/site-packages")
from cmf.tools.cert import read_obfuscated_password

work = Path("/root/REPLACE_WITH_CM_SIGN_DIR")
ca_cert = "/opt/cloudera/CMCA/trust-store/cm-auto-in_cluster_ca_cert.pem"
ca_key = "/opt/cloudera/CMCA/CMCA/private/ca_key.pem"
ca_pass = "/opt/cloudera/CMCA/CMCA/private/.ca_key_password"

if not (work / "server.csr").is_file() or not (work / "server.cnf").is_file():
    sys.exit("STOP: CSR 또는 설정 파일이 없습니다.")
password = read_obfuscated_password(ca_pass)
cert_public = subprocess.run(
    ["openssl", "x509", "-in", ca_cert, "-pubkey", "-noout"],
    check=True, stdout=subprocess.PIPE).stdout
key_public = subprocess.run(
    ["openssl", "pkey", "-in", ca_key, "-passin", "stdin", "-pubout"],
    input=password.encode() + b"\n", check=True, stdout=subprocess.PIPE).stdout
if cert_public != key_public:
    sys.exit("STOP: CA 인증서와 개인키가 일치하지 않습니다.")
subprocess.run(["openssl", "req", "-in", str(work / "server.csr"),
                "-noout", "-verify"], check=True)
issued_dir = Path(tempfile.mkdtemp(prefix="issued-", dir=str(work)))
cert = issued_dir / "server.crt"
subprocess.run([
    "openssl", "x509", "-req", "-in", str(work / "server.csr"),
    "-CA", ca_cert, "-CAkey", ca_key, "-passin", "stdin",
    "-set_serial", "0x" + secrets.token_hex(16), "-days", "365", "-sha256",
    "-extfile", str(work / "server.cnf"), "-extensions", "server_ext",
    "-out", str(cert)
], input=password.encode() + b"\n", check=True)
print("발급 인증서:", cert)
PY
```

대상 FQDN과 실제 발급 경로로 검증한다. 아래는 Inference 예시다.

```bash
openssl verify \
  -CAfile /opt/cloudera/CMCA/trust-store/cm-auto-in_cluster_ca_cert.pem \
  -purpose sslserver \
  -verify_hostname caiinfdev.apps.ecs155-1.vpc.cloudera.com \
  /root/REPLACE_WITH_ISSUED_CERT_PATH/server.crt
```

### 15.5 ECS로 인증서 복사 및 개인키 비교

**실행 위치:** ecs155-1, CSR을 생성한 같은 셸. 변수가 초기화됐다면 기록한 TLS_DIR을 다시 설정한다.

```bash
scp \
  root@ccycloud-1.jshin-hanwha.root.comops.site:/root/REPLACE_WITH_ISSUED_CERT_PATH/server.crt \
  "$TLS_DIR/server.crt"

openssl pkey -in "$TLS_DIR/server.key" -pubout > "$TLS_DIR/key-public.pem"
openssl x509 -in "$TLS_DIR/server.crt" -pubkey -noout > "$TLS_DIR/cert-public.pem"
cmp "$TLS_DIR/key-public.pem" "$TLS_DIR/cert-public.pem" \
  && echo 'OK: 인증서와 개인키가 일치합니다.'
```

### 15.6 적용 대상 확인 및 백업

**실행 위치:** ecs155-1. **권한:** root 및 Secret 조회·변경 권한.

```bash
grep -n -A 8 -E '^cair_cert_installation\(\)|^caii_cert_installation\(\)' \
  /opt/cloudera/parcels/ECS/bin/cml_utils.sh
```

스크립트의 Secret과 Namespace가 15.2절과 일치하는지 확인한다. 다음은 Inference 예시이며 Registry는 해당 Secret으로 변경한다.

```bash
(
  set -eu
  umask 077
  SECRET='ingress-default-cert-caii'
  BACKUP_DIR="$(mktemp -d /root/ai-tls-backup.XXXXXXXX)"
  kubectl -n istio-ingress get secret "$SECRET" -o yaml \
    > "$BACKUP_DIR/$SECRET.yaml"
  test -s "$BACKUP_DIR/$SECRET.yaml"
  printf 'SECRET=%s\nBACKUP_DIR=%s\n' "$SECRET" "$BACKUP_DIR"
)
```

백업에는 개인키가 포함된다. 공유 문서나 Git에 넣지 않는다. 출력한 경로를 기록한다.

### 15.7 인증서 적용

**영향:** 대상 TLS Secret 교체. 연결에 일시적 영향이 있을 수 있다. 수동 Pod 재시작을 먼저 수행하지 않는다.

Inference 작업인 경우:

```bash
/opt/cloudera/parcels/ECS/bin/cml_utils.sh upload-cert-caii \
  -c "$TLS_DIR/server.crt" -k "$TLS_DIR/server.key"
```

Registry 작업인 경우 **위 명령 대신** 다음을 사용한다.

```bash
/opt/cloudera/parcels/ECS/bin/cml_utils.sh upload-cert-cair \
  -c "$TLS_DIR/server.crt" -k "$TLS_DIR/server.key"
```

`secret/... configured`를 확인한다. 검증 당시 `--dry-run` 비권장 및 last-applied annotation 자동 추가 Warning은 실패가 아니었다.

### 15.8 HTTPS 확인 및 롤백

```bash
curl --noproxy '*' \
  --cacert /var/lib/cloudera-scm-agent/agent-cert/cm-auto-in_cluster_ca_cert.pem \
  --connect-timeout 10 --max-time 30 \
  -sS -D - -o /dev/null "https://${FQDN}/"
```

본 환경의 두 서비스는 인증서 오류가 해소되고 HTTP/2 404를 반환했다. 이후 Registry 목록 및 Inference Swagger/API를 별도로 확인했다.

![Inference Swagger UI 접속 확인](cloudera-ai-07-inference-swagger.png)

롤백은 백업한 Secret의 **기존 data만 복원**하는 방식이다. 오래된 resourceVersion 등을 포함한 YAML을 무조건 덮어쓰지 않는다. 다음은 Inference 복원 예시다. 기록한 실제 백업 경로로 변경하고 필요할 때만 실행한다.

**실행 위치:** ecs155-1. **권한:** Secret 변경. **영향:** 기존 인증서와 개인키로 되돌림.

```bash
(
  set -eu
  umask 077
  SECRET='ingress-default-cert-caii'
  BACKUP_YAML='/root/REPLACE_WITH_BACKUP_DIR/ingress-default-cert-caii.yaml'
  test -s "$BACKUP_YAML"
  PATCH_FILE="$(mktemp /root/tls-secret-restore.XXXXXXXX.json)"

  kubectl create --dry-run=client -f "$BACKUP_YAML" -o json > "$PATCH_FILE.source"
  python3 - "$PATCH_FILE.source" "$PATCH_FILE" <<'PY'
import json
import sys
from pathlib import Path

obj = json.loads(Path(sys.argv[1]).read_text())
assert obj["kind"] == "Secret"
assert obj["metadata"]["namespace"] == "istio-ingress"
assert obj["metadata"]["name"] == "ingress-default-cert-caii"
assert obj["data"]["tls.crt"] and obj["data"]["tls.key"]
Path(sys.argv[2]).write_text(json.dumps({"data": obj["data"]}))
PY

  kubectl -n istio-ingress patch secret "$SECRET" \
    --type=merge --patch-file "$PATCH_FILE"
)
```

Registry 롤백은 SECRET, BACKUP_YAML 및 Python의 이름 검증값을 Registry Secret으로 함께 변경한다. 복원 후 HTTPS를 다시 확인한다. 복원용 파일도 비밀정보를 포함하므로 접근을 제한하고 승인된 절차에 따라 정리한다.

### 15.9 실제 발급·백업 이력

| 대상 | 작업 이력 |
|---|---|
| Registry ECS 작업 경로 | `/root/ai-registry-tls.wNfDp2Z0` |
| Registry 인증서 | 위 경로의 `ai-registry-issued.crt` |
| Registry CM 발급 파일 | `/root/ai-registry-sign-wNfDp2Z0/issued-_ond4zp2/ai-registry.crt` |
| Registry Secret 백업 | `/root/ai-registry-before-tls.Cd945iLP/ingress-default-cert-mr.yaml` |
| Inference ECS 작업 경로 | `/root/ai-inference-tls.8jbNXzCW` |
| Inference 인증서 | 위 경로의 `ai-inference-issued.crt` |
| Inference CM 발급 파일 | `/root/ai-inference-sign-8jbNXzCW/issued-xqgcazw9/ai-inference.crt` |
| Inference Secret 백업 | `/root/ai-inference-before-tls.5miHpWmO/ingress-default-cert-caii.yaml` |

위 경로는 이력 참조용이며 재실행 시 고정 경로로 사용하지 않는다. 서버 재생성 후에는 반드시 실제 파일 존재를 확인한다.

## 16. 공식 참고 문서

- [Cloudera AI 1.5.5 — Experiments / MLflow API](https://docs.cloudera.com/machine-learning/1.5.5/experiments/topics/ml-exp-v2-tracking.html)
- [Cloudera AI 1.5.5 — Deploying Predictive Models](https://docs.cloudera.com/machine-learning/1.5.5/ai-inference/topics/ml-caii-deploy-predictive-models.html)
- [Cloudera AI 1.5.5 — Registry 사전 요구사항](https://docs.cloudera.com/machine-learning/1.5.5/setup-model-registry/topics/ml-creating-model-registry-ozone-configuration-pvc.html)
- [Cloudera AI 1.5.5 — Inference 사전 요구사항](https://docs.cloudera.com/machine-learning/1.5.5/setup-cloudera-ai-inference/topics/ml-caii-prerequisites-set-up.html)
- [Cloudera AI 1.5.5 — Inference TLS 인증서](https://docs.cloudera.com/machine-learning/1.5.5/setup-cloudera-ai-inference/topics/ml-caii-setting-up-certificates.html)
- [Cloudera AI 1.5.5 — Open Inference Protocol](https://docs.cloudera.com/machine-learning/1.5.5/ai-inference/topics/ml-caii-make-inference-call-model-endpoint-with-open-Inference-protocol.html)
- [DS 1.5.5 — Inference 자원 요구사항](https://docs.cloudera.com/cdp-private-cloud-data-services/1.5.5/installation-ecs/topics/cdppvc-installation-standalone-cloudera-ai-inference-requirements.html)
- [Runtime 7.3.3 — Ranger with Ozone](https://docs.cloudera.com/cdp-private-cloud-base/7.3.3/ozone-security/topics/ozone-using-with-ranger.html)
- [sklearn-onnx — ZipMap 출력 옵션](https://onnx.ai/sklearn-onnx/auto_examples/plot_convert_zipmap.html)
- [sklearn-onnx 1.20.0 — Decision Tree 변환기 소스](https://github.com/onnx/sklearn-onnx/blob/1.20.0/skl2onnx/operator_converters/decision_tree.py)

공식 문서는 갱신되므로 서비스팩 및 실제 Runtime 버전을 함께 확인한다. 검증하지 않은 내부 CDEP/Cloudcat 파라미터와 실제 인증정보는 본 Runbook에 포함하지 않았다.
