# 설계 결정

## Phase 0
- **MuJoCo 3.17.0 고정**: pip 기본은 4.2.0이지만 작업지시서가 3.x로 확정했으므로 3.x 최신판을 사용.
- **opencv-python 대신 opencv-python-headless**: lerobot 0.7.1이 headless를 요구하고, 둘을 함께 깔면 같은 cv2 폴더를 덮어써 충돌함.
- **렌더링 EGL**: 동작 확인. 단 GL_RENDERER가 llvmpipe(CPU)이며 단순 장면 320x240에서 179 fps(실측). osmesa는 컨텍스트 생성 오류로 실패.
- **시스템 ffmpeg 없음**(sudo 비밀번호 필요): imageio-ffmpeg 내장 바이너리와 PyAV를 사용. torchcodec 0.17.0은 import 성공.
- **URDF 직접 변환**: doosan-robot2에 A0912 MJCF(mujoco_models/a0912)도 있으나 URDF에서 변환하고, MJCF는 교차 검증용으로만 사용.

## Phase 1
- **메시**: DAE 14개를 trimesh로 STL 변환(원본 좌표 mm, URDF scale 0.001 유지). visual과 collision 메시의 경계 상자가 같음을 빌드 때 검사하고 STL 한 벌을 공유. 충돌은 조각별 convex hull, 불안정이 없어 캡슐 단순화는 쓰지 않음.
- **base_link**: 원본 xacro처럼 world 고정 조인트를 추가해 독립 body로 유지하고 base_link–link_1 충돌 쌍을 제외(MuJoCo는 부모가 정적이면 자동 제외하지 않음).
- **처짐 방지 = gravcomp=1 + actuatorgravcomp**: 실제 제어기도 중력보상을 하고, 보상 토크가 URDF effort 한계 안에 포함됨. kp만 올리는 방식은 정상상태 오차가 남음.
- **actuator**: kp 16000/16000/8000/2000x3, kv/kp=0.05 s로 통일해 모든 관절의 지연을 같게 함. kp, kv, armature(1.0/1.0/0.5/0.2x3)는 시뮬레이션 튜닝값이며 두산 사양이 아님.
- **관절 한계와 토크 한계**는 URDF 값 그대로 사용.
- **그리퍼**: menagerie 원본을 prefix `g_`로 attach. tendon 1, equality 3, actuator 1(ctrlrange 0~255)이 원본과 같은 값임을 비교 확인. cone=elliptic, impratio=10도 원본 설정.
- **tcp site**: 간격 20 mm(peg 지름)일 때 패드 중심. 플랜지에서 154.7 mm. 손가락은 열리면 올라가고 닫히면 내려온다.
- **좌표계**: z=0이 작업대 윗면이자 로봇 설치면. 손가락은 world x축 방향으로 닫힘(peg/hole이 y 방향으로 나뉘므로 옆 간섭이 적음).

## Phase 2
- **hole은 mocap body**: 물리적으로는 고정이지만 reset 때 위치를 바꿀 수 있음. 바닥판 10 mm + 벽 박스 4개, 상단 z=40 mm.
- **peg–hole 최소 거리 130 mm** (영역 A, B의 y 간격은 120 mm).
- **해제 판정**: 그리퍼 정규화 위치 < 0.5 이고 손가락–peg 접촉이 없음.
- **grip 값 정규화**: action/state의 7번째 값은 0=열림, 1=닫힘 (ctrl 0~255에 대응).
- **조건 (ii)**: 각 영역의 한 변을 1.2배(16→19.2 cm)로 넓혀 균일 샘플링. 일부 배치는 학습 영역 안에 들어간다.
- **렌더링**: WSL2에서 Mesa D3D12로 NVIDIA GPU 사용(37 vs CPU 12 step/s). 두 방식의 픽셀 차이는 평균 0.14/255. 데이터 수집과 평가는 같은 방식으로 한다.
- front 카메라는 작업 영역이 크게 보이도록 화각 37°, 조명은 로봇 그림자가 물체를 덮지 않는 방향으로 조정.

## Phase 3~4
- **TCP 파지 높이**: peg 바닥에서 50 mm. 삽입 후에도 손가락이 구멍 블록 위에 남는다. 깊이 25 mm에서 놓으면 나머지는 낙하.
- **영상 압축 crf 23**(기본 30보다 고화질): 작은 peg와 2 mm 여유가 흐려지지 않게. streaming_encoding은 프레임을 버릴 수 있어 사용하지 않음.
- **ACT chunk_size 50**(2.5 s, 기본 100): 20 Hz에서 에피소드가 약 154 step이라 100이면 5 s로 길다. 나머지 하이퍼파라미터는 lerobot 기본값(lr 1e-5, resnet18, kl 10).
- **업로드 차단**: lerobot 0.7.1은 trackio와 hub push가 기본으로 켜져 있어 `--trackio.enable=false`, `--trackio.push_to_hub=false`, `--policy.push_to_hub=false`를 지정.
- **seed 분리**: 학습 0~149, 체크포인트·추론 설정 선택(val) 50000~, 최종 평가(test) 100000~. test는 설정을 확정한 뒤에만 실행.
- **비디오 디코더**: FFmpeg 공유 라이브러리가 없어 torchcodec 대신 pyav로 자동 대체. 데이터 대기 시간이 step당 약 1 ms라 병목이 아님.

## 검증 후 결정
- **낙하 삽입도 성공으로 인정**: 과제의 성공 조건은 최종 상태로 정의돼 있다. 구멍 위에서 놓아 들어간 경우도 성공이며 리포트에 명시한다.
- **실패 유형에 not_released 추가**: 삽입했으나 시간 안에 놓지 않은 경우.
- **알려진 한계(수정 안 함)**: 파지할 때 닫히며 내려오는 손가락이 peg를 작업대로 누른다(seed 200~249에서 최대 51 N, 작업대 관통 최대 3.1 mm). 실제 로봇에서는 힘 제어나 컴플라이언스가 필요하므로 Sim-to-Real 항목에 적는다.
