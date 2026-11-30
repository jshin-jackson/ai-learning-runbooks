# AI Learning Runbooks

JupyterLab과 Python으로 모델을 학습하고, Nexus 및 MLflow로 모델 버전을 관리하며 FastAPI로 서빙하는 실습 기록입니다.

## Runbook

- [JupyterLab · Python · Nexus · MLflow 상세 Runbook](JupyterLab_Python_Nexus_MLflow_Runbook.md)

환경: Apple Silicon Mac, Python 3.12, scikit-learn, Nexus Repository, MLflow.

모든 예제 데이터는 교육용 합성 데이터입니다. 실제 환경의 인증정보, 모델 바이너리, 가상환경 및 데이터베이스는 이 저장소에 포함하지 않습니다.


## Cloudera AI 실습

- [Workbench → AI Registry → AI Inference End-to-End Runbook](Cloudera_AI_End_to_End_Runbook.md)
- [Ozone 저장소 구성 상세 가이드](Cloudera_AI_Registry_Ozone_Storage_Setup_Guide.md)
- [스냅샷과 참고 문서를 포함한 ZIP](Cloudera_AI_End_to_End_Runbook.zip)

검증 환경: Runtime 7.3.3 / Data Services 1.5.5 SP4 / ECS. 실제 모델 학습부터 ONNX 변환, Registry 버전 등록, Triton Endpoint 배포 및 HTTPS 추론까지 포함합니다.
