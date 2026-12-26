# OMX | 귤 크기와 표면 상태에 따른 로봇 선별

탑뷰 영상에서 귤을 고르고 크기와 표면의 어두운 반점을 기준으로 목적지를 정합니다. 오른팔로 한 개를 선별하는 흐름과 왼팔로 집는 동작을 연구한 코드입니다.

![작은 귤과 큰 귤을 차례로 집어 서로 다른 위치에 내려놓는 OMX](docs/media/sort-a.gif)

**크기별 이송 시연** · [첫 번째 영상 · 32초](docs/media/sort-a.mp4) · [두 번째 영상 · 39초](docs/media/sort-b.mp4)

작은 귤과 큰 귤이 함께 놓인 장면입니다. 로봇은 작은 귤을 먼저 옮기고, 다시 작업대로 돌아와 큰 귤을 다른 위치에 내려놓습니다. 두 번째 영상에서는 귤의 시작 위치가 달라집니다. GIF는 빠르게 재생되며 MP4는 원래 속도의 무음 영상입니다.

## 선별 목적지를 정하는 방법

크기는 집기에 사용할 정책을 결정하고, 표면의 어두운 반점은 목적지 결정에 영향을 줍니다. [선별 코드](run_right_sort.py)는 안정적으로 관측한 다섯 프레임 중 세 프레임 이상에서 반점이 검출되면 결함 의심 대상으로 분류합니다. 위 영상에서 확인할 수 있는 동작은 크기별 이송입니다.

~~~mermaid
flowchart LR
  A[팔별 관심 영역] --> B[귤 크기 판정]
  B --> C{5개 관측 중 3개 이상 반점 검출}
  C -->|예| D[결함 의심]
  C -->|아니요| E[소과 또는 대과]
  D --> F[크기별 ACT로 집기]
  E --> F
  F --> G[역기구학으로 목적지 이송]
~~~

## 작은 귤에 그리퍼 정렬하기

![작은 귤 위에서 그리퍼 위치를 조정한 뒤 내려가는 장면](docs/media/alignment.gif)

[자세 보정 영상 전체 보기 · 35초](docs/media/alignment.mp4)

귤이 작을수록 그리퍼가 중심에서 조금만 벗어나도 한쪽 손가락이 귤에 먼저 닿을 수 있습니다. [왼팔 집기 코드](run_left_pick.py)는 학습한 동작으로 접근한 뒤 실측 관절 자세를 바탕으로 수평 위치를 조정합니다. 이 영상은 정렬 동작을 보여 주며, 촬영 당시 사용한 코드 버전은 확인되지 않았습니다.

## 학습용 시연에서 본 대과 이송

| ① 접근 | ② 집기 | ③ 이송 | ④ 내려놓기 |
|---|---|---|---|
| ![접근](docs/media/approach.png) | ![집기](docs/media/grip.png) | ![이송](docs/media/move.png) | ![내려놓기](docs/media/release.png) |

[탑뷰로 한 동작 보기 · 13초](docs/media/top.mp4)

네 장면은 대과 데이터셋 `big_tangerine_pink`의 같은 녹화 구간에서 추출했습니다. 검은 매트 위에서 귤을 집어 노란 테이프 왼쪽에 내려놓는 과정을 보여 줍니다. 이 구간은 학습용 시연이므로 자율 선별 성공률을 보여 주는 자료로 해석할 수 없습니다.

## 프로젝트 구조

| 경로 | 역할 |
|---|---|
| [run_right_sort.py](run_right_sort.py) · [run_left_pick.py](run_left_pick.py) | 오른팔 선별과 왼팔 집기 실행 |
| [src/policy](src/policy/) | 크기별 ACT 체크포인트 선택과 정책 로딩 |
| [src/kinematics](src/kinematics/) | 관절 피드백 기반 순기구학과 역기구학 |
| [src/control](src/control/) | 이송 경로, 구간별 소요 시간, 모터 명령 제한 |
| [src/vision](src/vision/) · [integration/vision](integration/vision/) | 카메라 설정과 LeRobot용 관심 영역 처리 |
| [training](training/) | 시연 녹화, 손목 관측 기록과 왼팔 ACT 학습 |
| [experiments](experiments/) | 정책 전이, IK 조작, 빈 그리퍼 이송 실험 |
| [config](config/) | 높이와 목적지 설정 예시 |

저장소 최상위에서 `bash training/record_demo.sh --help`로 녹화 옵션을 확인할 수 있습니다. [Python 의존성](requirements.txt)은 기존 OMX용 LeRobot 환경에 맞춰 설치하세요. 일부 실행 파일이 experiments의 함수를 가져오므로 해당 폴더도 함께 유지해야 합니다.

## 코드에서 살펴볼 부분

- [오른팔 선별](run_right_sort.py)에서 안정적으로 관측된 다섯 프레임의 반점 판정을 집계합니다. 단일 프레임의 오검출 영향을 줄이기 위한 방식입니다. 판정 근거를 영상과 JSON으로 남깁니다.
- [왼팔 집기](run_left_pick.py)는 ACT로 목표에 접근한 뒤 감쇠 최소제곱법(DLS)으로 위치를 정렬합니다. [역기구학 구현](src/kinematics/ik_solvers.py)에서 위치 오차를 관절 변화량으로 바꾸는 과정을 볼 수 있습니다.
- [시연 녹화](training/record_demo.sh)와 [왼팔 학습](training/train_left_act.py)은 팔과 크기에 따라 데이터를 구분합니다. 로컬 small_tangerine_pink 데이터셋에는 시연 50회, 22,227프레임이 기록돼 있습니다. 이 수치는 선별 정확도나 성공률을 의미하지 않습니다.

## 재현 범위

이 저장소는 [복구한 소스](docs/recovery.md)를 포함한 코드 포트폴리오입니다. 실기 통합과 연속 양팔 선별은 검증하지 않았습니다.

| 구성 | 준비할 항목 |
|---|---|
| Python 환경 | PyTorch, NumPy, OpenCV, PyArrow, OMX용 LeRobot 환경 |
| 영상 처리 | [관심 영역과 관측 처리](integration/vision)는 기존 lerobot.vision 확장 코드입니다. 호환되는 inspect_top_view와 pick_target 구현이 추가로 필요합니다. |
| 장치 | models/omx/omx_f.urdf, 관절 보정 파일, roi_config.json, 실제 장비에 맞춘 목적지별 설정 |
| 정책 | [정책 경로](src/policy/act_policy.py)에 맞는 ACT 체크포인트와 전처리 설정 |

config에는 높이 설정과 오른팔 목적지 한 곳의 예시만 있습니다. 저장된 좌표를 다른 장비에 그대로 적용하지 마세요. 시연 발췌본 외의 전체 녹화 데이터, 가중치와 외부 라이브러리 전체 사본은 제외했습니다.
