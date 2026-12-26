# OMX | 귤 크기와 표면 상태에 따른 로봇 선별

탑뷰 영상에서 귤을 고르고 크기와 표면의 어두운 반점을 기준으로 목적지를 정합니다. 오른팔과 왼팔이 한 번에 한 개씩 번갈아 처리하고, 작업을 마친 팔이 제자리로 돌아온 뒤 다음 팔에 차례를 넘깁니다.

![작은 귤과 큰 귤을 차례로 집어 서로 다른 위치에 내려놓는 OMX](docs/media/sort-a.gif)

**크기별 이송 시연** · [첫 번째 영상 · 32초](docs/media/sort-a.mp4) · [두 번째 영상 · 39초](docs/media/sort-b.mp4)

작은 귤과 큰 귤이 함께 놓인 장면입니다. 로봇은 작은 귤을 먼저 옮기고, 다시 작업대로 돌아와 큰 귤을 다른 위치에 내려놓습니다. 두 번째 영상에서는 귤의 시작 위치가 달라집니다. GIF는 빠르게 재생되며 MP4는 원래 속도의 무음 영상입니다.

**시스템 아키텍처 설계 · 박태준**

두 팔이 탑뷰 카메라를 공유하고, 귤의 크기와 표면 상태에 따라 집기 정책과 목적지를 선택한 뒤 복귀를 확인하고 교대하는 구조를 설계했습니다.

## 양팔이 작업을 나누는 방법

[양팔 실행 코드](run_dual_sort.py)는 오른팔부터 시작합니다. 두 팔은 탑뷰 카메라 한 대를 공유하고, 집을 대상이 있는 팔만 손목 카메라를 연결합니다. 영상은 크기별 이송 예시이며 아래 교대 제어의 실기 검증 영상은 아닙니다.

| 순서 | 동작 | 다음 단계로 넘어가는 조건 |
|---|---|---|
| 1 | 양팔의 시작 자세를 측정합니다. | 두 팔이 시작 자세에서 정지해 있습니다. |
| 2 | 현재 팔의 관심 영역에서 귤을 찾습니다. | 귤을 찾으면 양팔 자세를 다시 확인합니다. 비어 있으면 다음 팔로 넘어갑니다. |
| 3 | ACT로 귤을 집고 역기구학으로 이송합니다. | 지정한 위치에 내려놓고 시작 자세로 돌아옵니다. |
| 4 | 복귀한 팔의 위치와 정지 상태를 확인합니다. | 확인에 성공하면 반대쪽 팔의 차례가 됩니다. |

두 팔이 **연속해서 한 번씩 빈 영역을 확인**하면 종료합니다. 도중에 귤을 처리하면 빈 차례 기록을 초기화합니다. 카메라 오류나 복귀 실패가 발생하면 교대를 중단합니다.

| 현재 팔 | 소과 | 대과 | 결함 의심 |
|---|---|---|---|
| 오른팔 | 왼팔 영역으로 이송 | 대과 바구니 | 별도 분리 |
| 왼팔 | 소과 바구니 | 오른팔 영역으로 이송 | 별도 분리 |

오른팔은 야코비안 전치법을 사용하고, 대과 바구니 경로 계획에 실패하면 DLS로 다시 시도합니다. 왼팔은 DLS를 사용합니다.

## 선별 목적지를 정하는 방법

크기는 집기에 사용할 정책을 결정하고, 표면의 어두운 반점은 목적지 결정에 영향을 줍니다. [선별 코드](src/control/arm_sorter.py)는 안정적으로 관측한 다섯 프레임 중 세 프레임 이상에서 반점이 검출되면 결함 의심 대상으로 분류합니다. 위 영상에서 확인할 수 있는 동작은 크기별 이송입니다.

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
| [run_dual_sort.py](run_dual_sort.py) | 양팔 연결, 교대 순서와 종료 조건 |
| [src/control/arm_sorter.py](src/control/arm_sorter.py) | 한 팔의 인식, 집기, 이송, 복귀 및 상태 확인 |
| [tests/](tests/) | 교대 조건과 이송 경로의 오프라인 테스트 |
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

- [양팔 공통 선별 모듈](src/control/arm_sorter.py)에서 안정적으로 관측된 다섯 프레임의 반점 판정을 집계합니다. 단일 프레임의 오검출 영향을 줄이기 위한 방식입니다. 판정 근거를 영상과 JSON으로 남깁니다.
- [왼팔 집기](run_left_pick.py)는 ACT로 목표에 접근한 뒤 감쇠 최소제곱법(DLS)으로 위치를 정렬합니다. [역기구학 구현](src/kinematics/ik_solvers.py)에서 위치 오차를 관절 변화량으로 바꾸는 과정을 볼 수 있습니다.
- [시연 녹화](training/record_demo.sh)와 [왼팔 학습](training/train_left_act.py)은 팔과 크기에 따라 데이터를 구분합니다. 로컬 small_tangerine_pink 데이터셋에는 시연 50회, 22,227프레임이 기록돼 있습니다. 이 수치는 선별 정확도나 성공률을 의미하지 않습니다.

## 로봇 없이 확인하기

저장소 최상위에서 실행합니다. 교대 테스트는 모의 팔을 사용하고 경로 테스트는 NumPy와 PyArrow가 필요합니다.

~~~bash
python run_dual_sort.py --help
python -m unittest discover -s tests -v
~~~

## 실제 장비에서 필요한 설정

양팔 제어 흐름은 모의 환경에서 확인했습니다. 실제 장비의 충돌 여유, 이송 경로와 연속 선별 성능은 검증하지 않았습니다.

양팔 실행 시 [목적지 폴더](config/destinations/)에서 다음 여섯 파일을 확인합니다. 하나라도 없으면 로봇에 연결하기 전에 중단합니다.

- 오른팔 폴더 right에는 small-to-left.json, large-basket.json, discard.json이 필요합니다.
- 왼팔 폴더 left에는 large-to-right.json, small-basket.json, discard.json이 필요합니다.

각 위치를 해당 장비에서 직접 교시하고 이동 경로와 비상 정지 수단을 확인한 뒤에만 양팔 실행 명령 `python run_dual_sort.py --device cuda`를 사용하세요. CPU 추론 옵션은 `--device cpu`입니다.

| 구성 | 준비할 항목 |
|---|---|
| Python 환경 | PyTorch, NumPy, OpenCV, PyArrow, OMX용 LeRobot 환경 |
| 영상 처리 | [관심 영역과 관측 처리](integration/vision)는 기존 lerobot.vision 확장 코드입니다. 호환되는 inspect_top_view와 pick_target 구현이 추가로 필요합니다. |
| 장치 | models/omx/omx_f.urdf, 관절 보정 파일, roi_config.json, 실제 장비에 맞춘 목적지별 설정 |
| 정책 | [정책 경로](src/policy/act_policy.py)에 맞는 ACT 체크포인트와 전처리 설정 |

config에는 높이 설정과 오른팔 목적지 한 곳의 예시만 있습니다. 저장된 좌표를 다른 장비에 그대로 적용하지 마세요. 시연 발췌본 외의 전체 녹화 데이터, 가중치와 외부 라이브러리 전체 사본은 제외했습니다.
