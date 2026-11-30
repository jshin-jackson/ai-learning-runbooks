# Cloudera AI Registry용 Ozone S3 저장소 구성 가이드

- 작성일: 2026-11-25
- 대상: Cloudera Runtime 7.3.3 / Cloudera Data Services 1.5.5 SP4, ECS
- 목적: AI Registry에서 사용할 Ozone 전용 버킷과 접근 권한을 준비하고 S3 API 동작을 검증한다.
- 수행 범위: Ozone 저장소 준비 및 검증 완료. AI Registry 인스턴스 생성과 Registry TLS 적용은 본 작업에 포함하지 않는다.

## 1. 구성 정보 및 사전 요구사항

| 항목 | 적용값 |
|---|---|
| 작업 호스트 | `ccycloud-1` |
| S3 Gateway Endpoint | `https://ccycloud-1.jshin-hanwha.root.comops.site:9879` |
| S3 Gateway HTTPS API 포트 | `9879` |
| S3 Gateway HTTPS Web UI 포트 | `19879` — S3 Endpoint로 사용하지 않음 |
| Ozone Volume | `s3v` — 기존 볼륨 사용 |
| 전용 Bucket | `ai-models-dev` |
| Bucket Layout | `OBJECT_STORE` |
| 접근 사용자 | `systest` |
| Kerberos principal | `systest@QE-INFRA-AD.CLOUDERA.COM` |
| Keytab | `/cdep/keytabs/systest.keytab` |
| Ranger 서비스 | `cm_ozone` |
| AWS CLI Profile | `ai-registry-dev` |
| S3 서명용 Region | `us-east-1` — 본 환경에서 검증한 값 |
| CA 파일 | `/var/lib/cloudera-scm-agent/agent-cert/cm-auto-in_cluster_ca_cert.pem` |

사전 요구사항:

- Ozone, S3 Gateway, Kerberos 및 Ranger가 구성되어 있어야 한다.
- 작업 호스트에 Ozone 클라이언트 설정이 배포되어 있어야 한다.
- 작업자는 keytab 및 CA 파일 읽기 권한과 Ranger 정책 관리 권한을 보유해야 한다.
- S3 Gateway의 DNS 이름이 해석되고 TCP 9879에 연결되어야 한다.
- AWS CLI는 S3 API 검증용 도구이며, AI Registry 자체의 필수 설치 구성요소는 아니다.
- 본 가이드는 기존 AD 사용자 `systest`로 검증하였다. 운영 전용 계정으로 변경하면 해당 계정의 자격증명과 Ranger 정책을 함께 변경해야 한다.

## 2. AWS CLI 준비

**실행 위치 / 권한:** `ccycloud-1`, `root`.

본 환경은 RHEL 9.6 / x86_64이며 `curl`, `unzip`을 사용하였다. AWS CLI가 이미 있으면 기존 실행 파일을 사용하고 이 설치 단계는 생략한다.

아래 절차는 전용 경로에 신규 설치한다. 기존 경로가 있으면 중단하며 Cloudera 서비스 재시작은 필요하지 않다.

```bash
(
  set -eu
  umask 077
  INSTALL_DIR='/opt/aws-cli-ai-registry'
  BIN_DIR='/opt/aws-cli-ai-registry-bin'

  if [ -e "$INSTALL_DIR" ] || [ -e "$BIN_DIR" ]; then
    echo 'STOP: 설치 대상 경로가 이미 존재합니다.'
    exit 1
  fi

  WORK_DIR="$(mktemp -d /root/aws-cli-install.XXXXXXXX)"
  cd "$WORK_DIR"
  curl --fail --show-error --location \
    'https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip' \
    --output awscliv2.zip
  unzip -q awscliv2.zip
  ./aws/install --install-dir "$INSTALL_DIR" --bin-dir "$BIN_DIR"
  "$BIN_DIR/aws" --version
)
```

검증 결과: `aws-cli/2.42.3` 설치 완료. 본 가이드는 PATH 변경 없이 `/opt/aws-cli-ai-registry-bin/aws`를 사용한다. 다운로드 URL은 최신 배포본이므로 재실행 시 버전은 달라질 수 있다.

## 3. Kerberos 인증 및 S3 자격증명 준비

**실행 위치 / 권한:** `ccycloud-1`, keytab 읽기 권한이 있는 사용자. 본 작업은 `root` 셸에서 수행하였다.

```bash
kinit -kt /cdep/keytabs/systest.keytab \
  systest@QE-INFRA-AD.CLOUDERA.COM
klist
```

`Default principal`이 위 사용자이고 `krbtgt` 티켓이 표시되는지 확인한다. 기본 티켓 캐시를 사용하므로 동일 셸에서 기존에 사용하던 Kerberos 인증 주체가 있으면 별도 캐시를 사용한다.

S3 자격증명을 확인한다.

```bash
ozone s3 getsecret
```

출력되는 `awsAccessKey`, `awsSecret`을 안전하게 보관한다. 두 값은 AI Registry의 S3 Access Key와 S3 Secret Key에 각각 대응한다. 문서, 스크린샷 및 작업 로그에 Secret Key를 기록하지 않는다.

## 4. Ranger 권한 구성

**실행 위치 / 권한:** Ranger Admin Web UI → Resource Policies → `cm_ozone`, 정책 관리 권한.

기존 정책을 수정하는 경우 먼저 정책 목록의 다운로드 기능으로 원본을 보관한다. 신규 구성 시 다음 두 리소스 범위로 정책을 구성한다. 같은 리소스 범위에 새 정책을 반복 생성하지 않고 기존 정책이 있으면 해당 정책에 권한을 통합한다.

| 항목 | 볼륨 조회 정책 | 버킷 및 모델 객체 정책 |
|---|---|---|
| Policy Name | `ai-registry-systest-volume-read` | `ai-registry-systest-model-access` |
| Ozone Volume | `s3v` | `s3v` |
| Ozone Bucket | 볼륨 수준 정책으로 구성 | `ai-models-dev` |
| Ozone Key | 볼륨 수준 정책으로 구성 | `*` |
| Allow User | `systest` | `systest` |
| Permissions | `Read` | `Read`, `List`, `Create`, `Write`, `Delete` |
| Audit Logging | Enabled | Enabled |
| Delegate Admin | 미선택 | 미선택 |

볼륨 수준 정책은 이미 동작을 확인한 기존 정책을 유지한다. 버킷 및 객체 정책은 Resources에 `s3v` / `ai-models-dev` / `*`를 지정한다. `Key=*`는 대상 버킷 전체 객체에 적용되며, 공식 문서에 따라 부모 버킷의 Read 확인에도 사용된다. 볼륨 Read 정책은 별도로 필요하다.

**권한 범위:** 이 절차는 위 권한을 하나의 리소스 정책에 통합한 실습 구성이다. Key의 `Delete` 권한만 따로 분리하여 버킷 삭제 방지까지 검증한 구성은 아니므로, 이를 버킷 삭제 차단 정책으로 간주하지 않는다.

정책 반영 후 볼륨 조회를 확인한다.

```bash
ozone sh volume info /s3v
```

정상 기준: `name: s3v`가 포함된 JSON 출력.

## 5. 전용 버킷 생성 및 확인

**실행 위치 / 권한:** `ccycloud-1`, `systest` Kerberos 인증 및 앞 단계의 Ranger 권한.

신규 버킷만 생성한다. 동일 이름의 버킷이 존재하면 재생성하거나 삭제하지 않고 기존 소유자와 용도를 확인한다.

```bash
ozone sh bucket create --layout OBJECT_STORE /s3v/ai-models-dev
ozone sh bucket info /s3v/ai-models-dev
```

정상 확인값:

```text
volumeName: s3v
name: ai-models-dev
bucketLayout: OBJECT_STORE
owner: systest
```

본 작업에서는 버전 관리가 비활성화된 빈 버킷으로 생성되었다.

## 6. S3 검증 프로필 등록

**실행 위치 / 권한:** `ccycloud-1`, 이후 검증 명령을 실행할 동일 OS 사용자. 본 작업은 `root`를 사용하였다.

동일 이름의 기존 프로필이 있으면 설정 파일을 백업하거나 다른 프로필 이름을 사용한다.

```bash
(
  umask 077
  /opt/aws-cli-ai-registry-bin/aws configure --profile ai-registry-dev
)
```

| 입력 항목 | 값 |
|---|---|
| AWS Access Key ID | `ozone s3 getsecret`의 `awsAccessKey` |
| AWS Secret Access Key | 같은 출력의 `awsSecret` |
| Default region name | `us-east-1` |
| Default output format | `json` |

설정은 작업 사용자의 `.aws` 디렉터리에 저장된다. 자격증명이 로컬 파일에 저장되므로 해당 디렉터리의 접근 권한을 관리한다. 이 Region 값은 본 Ozone 환경에서 검증한 서명용 값이며 AWS 저장소를 사용한다는 의미가 아니다.

## 7. S3 API 기능 검증

**실행 위치 / 권한:** `ccycloud-1`, 프로필을 등록한 동일 사용자.

다음 변수는 현재 셸에 설정한다. 모든 S3 요청은 Ozone Endpoint와 신뢰 CA를 명시한다.

```bash
export AWS_CA_BUNDLE='/var/lib/cloudera-scm-agent/agent-cert/cm-auto-in_cluster_ca_cert.pem'
export AWS_PAGER=''
AWS_CLI='/opt/aws-cli-ai-registry-bin/aws'
S3_ENDPOINT='https://ccycloud-1.jshin-hanwha.root.comops.site:9879'
S3_PROFILE='ai-registry-dev'
S3_BUCKET='ai-models-dev'
```

### 7.1 객체 목록 조회

```bash
"$AWS_CLI" --profile "$S3_PROFILE" --endpoint-url "$S3_ENDPOINT" \
  s3api list-objects-v2 --bucket "$S3_BUCKET" --max-keys 5
```

정상 기준: API 오류 없이 결과 반환. 신규 빈 버킷에서는 `KeyCount: 0` 또는 객체 목록이 없는 응답이 반환될 수 있다.

### 7.2 테스트 파일 업로드

고유한 이름으로 테스트 객체를 생성하므로 기존 모델을 덮어쓰지 않는다. 이후 단계는 같은 셸에서 이어서 수행한다.

```bash
umask 077
TEST_FILE="$(mktemp /root/ai-registry-s3-test.XXXXXXXX)"
TEST_KEY="_connectivity-test/$(basename "$TEST_FILE").txt"
printf 'Cloudera AI Registry Ozone connectivity test\n' > "$TEST_FILE"

"$AWS_CLI" --profile "$S3_PROFILE" --endpoint-url "$S3_ENDPOINT" \
  s3api put-object --bucket "$S3_BUCKET" \
  --key "$TEST_KEY" --body "$TEST_FILE"
```

정상 기준: `ETag` 반환.

### 7.3 다운로드 및 원본 비교

```bash
DOWNLOADED="$(mktemp /root/ai-registry-s3-download.XXXXXXXX)"

"$AWS_CLI" --profile "$S3_PROFILE" --endpoint-url "$S3_ENDPOINT" \
  s3api get-object --bucket "$S3_BUCKET" \
  --key "$TEST_KEY" "$DOWNLOADED" \
  && cmp "$TEST_FILE" "$DOWNLOADED" \
  && echo 'OK: 원본과 다운로드 파일이 일치합니다.'
```

정상 기준: API 요청 성공 및 원본 일치 메시지 출력.

### 7.4 테스트 객체 삭제 및 확인

삭제 대상은 본 절차에서 생성한 테스트 객체 하나로 제한한다. 로컬 원본을 보유하므로 필요하면 7.2의 업로드 명령으로 복구할 수 있다.

```bash
"$AWS_CLI" --profile "$S3_PROFILE" --endpoint-url "$S3_ENDPOINT" \
  s3api delete-object --bucket "$S3_BUCKET" --key "$TEST_KEY" \
  && echo 'OK: 테스트 객체 삭제 요청 성공'

"$AWS_CLI" --profile "$S3_PROFILE" --endpoint-url "$S3_ENDPOINT" \
  s3api list-objects-v2 --bucket "$S3_BUCKET" --prefix "$TEST_KEY"
```

정상 기준: 삭제 요청 성공 및 조회 결과에 해당 객체가 없음. Ozone 응답에서 `KeyCount`가 생략될 수 있으며, 이 경우 반환된 `Contents`에 대상 객체가 없는지 확인한다.

로컬 테스트 파일은 보관 정책에 따라 정리한다. 당일 작업에서는 로컬 원본 및 다운로드 파일을 보존하였다.

## 8. 검증 결과

| 검증 항목 | 2026-11-25 수행 결과 |
|---|---|
| `systest` Kerberos 인증 | 성공 |
| Ozone S3 Access Key / Secret Key 확인 | 성공 |
| `s3v` 볼륨 조회 | 성공 |
| `ai-models-dev` 생성 및 OBJECT_STORE 확인 | 성공 |
| HTTPS CA 및 S3 서명 인증 — 작업 호스트 기준 | 성공 |
| S3 객체 목록 조회 | 성공 |
| 테스트 객체 업로드 | 성공 |
| 다운로드 및 원본 내용 비교 | 성공 |
| 테스트 객체 삭제 및 목록 확인 | 성공 |

## 9. AI Registry 생성 시 사용할 정보

다음은 후속 작업에 전달할 입력값이며, 본 문서 작성 시점에는 Registry 생성 전이다.

| 생성 화면 항목 | 입력값 |
|---|---|
| Environment Name | `ecs155-1` |
| Service Name | `ai-registry-dev` — 계획값 |
| Subdomain Name | `cairegdev` — 계획값 |
| S3 Access Key | 발급한 `awsAccessKey` |
| S3 Secret Key | 발급한 `awsSecret` |
| S3 Bucket | `ai-models-dev` |
| S3 Endpoint | `https://ccycloud-1.jshin-hanwha.root.comops.site:9879` |
| S3 Region | `us-east-1` |

후속 작업에서는 Registry 전용 TLS 요구사항을 준비하고, Registry Pod에서 S3 Endpoint에 접근 가능한지와 CA 신뢰를 확인한다. 작업 호스트에서의 성공이 Pod의 접근 및 신뢰 설정까지 검증한 것은 아니다.

## 10. 변경 관리 및 롤백

- **백업:** 기존 Ranger 정책 및 기존 AWS 설정을 변경하는 경우 변경 전 원본을 보관한다. 신규 빈 버킷 생성은 기존 데이터 변경이 없다.
- **Ranger:** 수정한 정책은 백업 내용으로 복원하고, 신규 정책은 비활성화한다. 이후 사용하는 애플리케이션이 있으면 영향 확인 후 진행한다.
- **버킷:** 본 작업으로 신규 생성한 버킷만 대상으로 한다. 비어 있고 미사용임을 확인한 경우에만 관리자 절차에 따라 삭제한다. 모델이 저장된 후에는 먼저 데이터와 관련 메타데이터를 백업한다.
- **S3 자격증명:** `systest`의 자격증명은 다른 사용처가 있을 수 있으므로 임의 폐기하거나 재발급하지 않는다.
- **AWS CLI:** 이번 전용 설치를 제거할 경우 `/opt/aws-cli-ai-registry` 및 `/opt/aws-cli-ai-registry-bin`의 사용 여부를 확인한 후 두 경로만 제거한다. 기존 공용 AWS 설정 파일은 통째로 삭제하지 않는다.

## 11. 완료 체크리스트

- [x] S3 Gateway HTTPS API 주소 확인
- [x] Kerberos 및 S3 자격증명 확보
- [x] 전용 버킷과 Ranger 정책 구성
- [x] S3 목록·쓰기·읽기·삭제 검증
- [x] 업로드 및 다운로드 파일 내용 일치 확인
- [x] 원격 테스트 객체 정리
- [ ] Registry 전용 TLS 준비 및 AI Registry 생성 — 후속 작업
- [ ] Registry Pod에서 Ozone 접근 확인 — 후속 작업

## 12. 참고 문서

- [Cloudera AI 1.5.5 — Registry 사전 요구사항](https://docs.cloudera.com/machine-learning/1.5.5/setup-model-registry/topics/ml-creating-model-registry-ozone-configuration-pvc.html)
- [Cloudera AI 1.5.5 — Registry 생성](https://docs.cloudera.com/machine-learning/1.5.5/setup-model-registry/topics/ml-creating-model-registry.html)
- [Runtime 7.3.3 — Using Ranger with Ozone](https://docs.cloudera.com/cdp-private-cloud-base/7.3.3/ozone-security/topics/ozone-using-with-ranger.html)
- [Runtime 7.3.3 — Object Store operations using AWS client](https://docs.cloudera.com/cdp-private-cloud-base/7.3.3/ozone-storing-data/topics/ozone-fso-obs-obs-operations.html)
- [AWS CLI 공식 설치 문서](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
