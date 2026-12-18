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

## Gate 1 d 재검증 (2026-12-17)
- **왜 통과로 나왔나**: (1) 관절 sweep(a)은 ±360° 회전이 작업대를 지난다는 이유로 접촉 계산을 전역으로 꺼서, 영상의 관통이 판정에 잡히지 않았다. (2) d는 손가락 끝을 5 mm 아래로만 눌러 봤고 팔 링크는 시험하지 않았는데 "접촉 확인"으로 적었다. 모델의 충돌 설정 자체는 처음부터 켜져 있었다. 문제는 시험 범위가 주장보다 좁았던 것이다.
- **수정**: sweep을 접촉을 켠 물리 시뮬레이션으로 바꾸고, 작업대에 닿는 sweep과 링크별 누르기 시험을 추가. 합격선(관통 2 mm)은 그대로.
- **로봇–작업대 접촉 쌍(pair) 23개 추가**, solref 0.004: 50 mm 아래로 세게 누르면 그리퍼가 3.36 mm 파고들었다(기본 solref 0.02). 메시 충돌은 안정적이어서 원시 도형으로 바꾸지 않았다. pair는 peg 접촉과 손가락 패드(원래 단단함)를 건드리지 않는다.

## 평가 프로토콜 (2026-12-17 고정)
- 튜닝용 검증 seed 50000~50029(30개, 학습 분포 내). 모든 설정 비교는 이 seed로만 한다. 100000번대는 최종 모델 확정 뒤 한 번만 쓴다.
- 주 지표: 성공률과 Wilson 95% CI. 보조: 삽입 xy 오차(평균·중앙값), 실패 유형.
- 삽입 xy 오차의 정의: peg를 든 채 바닥이 구멍 윗면 6 mm 이내로 처음 내려온 순간의 peg–구멍 중심 거리. 단, 구멍 중심 30 mm 이내일 때만 측정하며 도달한 개수를 함께 적는다.

## 재학습 act_dart (2026-12-18)
- **처음부터 vs 130k에서 이어서**
  - 처음부터: 정규화 통계와 optimizer가 새 데이터에 맞고 이전 학습의 치우침이 없다. 단점은 14:00까지 약 34만 step뿐이라 기존 학습(40만 step에서도 loss가 줄던 중)보다 덜 수렴한다.
  - 130k에서: 파지·운반을 이미 배웠고(val 파지 실패 0/30) 합계 47만 step이 된다. 단점은 optimizer 상태와 step 수가 초기화되고 정규화 통계 불일치를 처리해야 한다.
  - **선택: 130k에서 이어서.** 기존 학습에서 성공률이 step 수에 따라 올랐으므로(33→47→63%) 제한 시간 안에 총 학습량이 많은 쪽이 유리하다고 판단.
- **정규화 통계 고정**: lerobot 0.7.1은 `--policy.path`로 시작하면 state/action의 mean/std를 새 데이터 값으로 바꾼다. 우리 데이터에서는 같은 가중치의 출력 TCP가 중앙값 9.8 mm, 최대 13.1 mm 밀린다(평균이 표준편차의 최대 0.067배 이동). 그래서 병합 데이터의 stats.json에 best_v1의 mean/std를 써 넣었다(원래 값은 stats_own.json). 저장된 체크포인트의 통계가 best_v1과 차이 0임을 확인. 시작 10 step의 l1 loss는 고정 0.056, 미고정 0.064.
- **노이즈를 정렬·삽입 위주로**: 접근·운반 6→3 mm, 하강 4→2 mm로 줄이고 정렬·구멍 위 5 mm는 유지(정책 오차 3~5 mm를 덮음). 삽입 구간은 여유가 한쪽 2 mm라 0.5 mm만 준다.
- **400k가 시작점 후보에서 빠진 이유**: 승인된 선택지가 '처음부터'와 '130k'였고, 400k의 val 63.3%는 그 뒤에 확인했다. 사용자에게 보고하고 판단을 맡긴다.

## 디스크 사고 (2026-12-18 05:25)
- **현상**: act_dart 재학습이 step 79,827(05:25 무렵)에서 멈췄다. 로그는 진행 막대 중간에서 끊겼고 Python 오류는 남지 않았다. 080000은 저장되기 전이었다. 체크포인트 손상은 없었다(070000까지 전 파일 로드 확인).
- **원인**
  1. WSL의 ext4 디스크는 C:의 `ext4.vhdx` 파일이다. WSL 안의 `df -h /`는 가상 크기(1 TB) 기준으로 870 GB 이상 남았다고 보여서, 실제 공간인 C:가 줄어드는 것을 알 수 없었다.
  2. 체크포인트를 1만 step마다 개당 591 MB(가중치 206 MB + optimizer 413 MB)로 저장하고 지우지 않았다. act_peg 40개(23.6 GB)와 act_dart를 합쳐 약 28 GB가 쌓였다.
  3. vhdx는 WSL 안에서 파일을 지워도 줄어들지 않는다. 압축(compact)을 해야 C:가 회복된다.
  4. 자동 재개(Restart=on-failure)는 프로세스가 죽었을 때를 위한 장치다. 디스크가 꽉 차서 WSL 자체가 멈춘 상황에서는 소용이 없었다.
- **조치(당일)**: act_peg는 130k/250k/400k의 가중치만, act_dart는 최신 070000만(optimizer 포함) 남기고 27.9 GB를 삭제했다. 400k는 best_v2(가중치만, SHA256)로 보존했다. 사용자가 vhdx를 압축해 C: 여유가 16.9 GB에서 92 GB가 됐다.
- **재발 방지**
  - `scripts/ckpt_guard.sh`(systemd user unit `ckpt-guard`): 체크포인트를 최근 2개만 유지한다(`last`가 가리키는 것은 절대 지우지 않음). 저장할 때마다, 그리고 30초마다 `/`와 `/mnt/c`의 여유 공간을 확인해 하나라도 15 GB 미만이면 학습 unit을 멈춘다.
  - 보존하는 체크포인트(best_*)는 가중치만 남긴다. 재개용 optimizer는 학습 중인 run의 최신 체크포인트에만 둔다.
  - 디스크 여유는 항상 `/mnt/c` 기준으로 본다. `outputs/logs/disk_watch.log`에 5분마다 C: 여유와 vhdx 크기를 기록한다.
  - 미해결: 10:57~11:15 사이 C: 여유가 92 GB에서 80 GB로 줄었다(이후 안정). 같은 시간 WSL 쪽 쓰기는 체크포인트 1개(0.6 GB)뿐이었다. 학습과 평가를 함께 돌려 메모리 사용이 늘었을 때 Windows 페이지 파일이 커진 것으로 추정하지만, WSL 권한으로는 pagefile.sys 크기를 읽을 수 없어 확인하지 못했다.

## 최종 모델 선택 (2026-12-18)
- 추론 설정은 best_v2로 val 30개에서 골랐다. 규칙(성공 수 → 삽입 xy 오차 평균 → n50)은 결과를 보기 전에 `scripts/final_select.sh`에 적어 두었다. act_dart 최종에는 따로 설정 비교를 하지 않고 같은 설정을 썼다. 지시가 best_v2 비교만 요구했고, 학습 설정이 같다.
- 후보 2개의 val 50개 결과가 32/50 대 31/50으로 사실상 같았다. 결과를 본 뒤 기준을 바꾸지 않으려고 성공 수 우선 규칙을 그대로 적용해 act_dart 160k를 골랐다. 단점으로 성공 시 평균 시간이 0.7 s 길다. 이 선택이 best_v2보다 낫다는 통계적 근거는 없다.
- act_dart 총 step은 학습 시간 제한(15:00) 때문에 원래 계획 34만에서 16만이 됐다. best_v1(130k)에서 이어서 학습했으므로 누적 29만 step이다.

## 선택 가점 VLA (2026-12-18)
- **범위와 시한**: 토요일 18:00에 종료한다. 필수 제출물(README, 재현 테스트, 리포트)과 충돌하면 즉시 중단한다.
- **별도 파일로 구현**: `env_lang.py`, `expert_lang.py`, `vla_*.py`. 기존 env/expert/평가 코드는 수정하지 않았다. LangPegEnv는 PegInHoleEnv를 상속하고, reset 때 `peg_*` 참조를 명령한 peg로 바꾼다. 그래서 기존 성공 판정과 전문가가 그대로 명령한 peg에 적용된다.
- **구멍을 회색으로**: 기존 구멍 벽이 파란색이라 "blue"가 두 물체를 가리킬 수 있다. 언어 env에서만 회색으로 바꿨다.
- **배치와 명령은 분리**: seed가 두 peg와 구멍의 배치를 정하고, 명령은 따로 준다. 평가는 같은 배치에서 두 명령을 각각 실행하는 짝 설계라서, 장면 차이 없이 명령에 따른 행동 차이를 볼 수 있다.
- **SmolVLA + LoRA** (첫 구성, 16:20에 아래 '학습 대상 변경'으로 대체)
  - 시작점: `lerobot/smolvla_base`(전체 4.5억 파라미터).
  - 고정: vision encoder(`freeze_vision_encoder=true`)와 VLM 전체(`train_expert_only=true`).
  - LoRA(r=16, alpha=16) 대상: lerobot 기본값인 action expert의 q/v projection, 그리고 state/action projection(`state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp_in/out`). 학습 파라미터 742,656개.
  - 이유: 8 GB GPU와 하룻밤 시간 제한, 데이터 100 에피소드라는 조건.
- **배치**: batch 4, gradient accumulation 4(실효 16). lerobot의 step은 micro-batch 단위라 총 300,000 step은 optimizer 업데이트 75,000회, 120만 샘플(데이터 15,261 프레임의 약 79 epoch)이다.
  - 학습률: 1e-4(smolvla 기본), warmup 1,000. cosine 감쇠 구간은 기본 30,000 대신 총 step으로 맞췄다. 그대로 두면 처음 1/10 뒤로는 최저 학습률(2.5e-6)에 머문다.
- **입력 매핑**: front → camera1, wrist → camera2(`rename_map`). camera3은 비운다(`empty_cameras=0`이라 이미지 2장만 씀). state 7차원(관절 6 + 그리퍼)은 데이터 통계로 정규화한 뒤 32로 패딩한다. action 출력은 7차원.
- **체크포인트**: 5,000 step마다, ckpt-guard로 최근 2개만 유지, 15 GB 미만이면 중지. 어댑터와 optimizer를 합쳐 개당 13 MB.
- **한계(현재까지 아는 것)**
  - 데이터가 명령당 50개뿐이다. 전문가 궤적은 노이즈 없이 수집했다(ACT 재학습의 DART 노이즈를 쓰지 않음).
  - 최근 2개만 남기므로 중간 체크포인트를 val로 고를 수 없다. 79 epoch에서 과적합 여부는 평가로만 확인된다.
  - 렌더링 비결정성(PROGRESS 참고) 때문에 평가 수치에는 실행마다의 흔들림이 섞인다.
  - VLM(언어·시각)을 고정하므로 색 구분은 사전학습된 표현에 의존한다.

### VLA 학습 대상 변경 (2026-12-18 16:20, 사용자 지적)
- **확인 결과**: 첫 구성(LoRA r=16)에서는 state/action projection의 원래 가중치가 고정돼 있었다. rank-16 LoRA만 학습됐다.
  - 학습 파라미터 742,656개: action expert q/v LoRA 645,120개, state_proj LoRA 15,872개, action_in_proj 12,032개, action_out_proj 12,032개, action_time_mlp_in 34,560개, action_time_mlp_out 23,040개.
  - smolvla_base는 6차원 데이터로 사전학습됐고, A0912는 7차원(관절 6 + 그리퍼)이다. 7번째 입출력 차원을 저랭크 보정만으로 배우게 하는 것은 부적절하다고 판단해 학습을 멈췄다(2,000 step, 모두 버림).
- **새 구성**: PEFT 없이 `train_expert_only=true`, `freeze_vision_encoder=true`.
  - 학습 대상: action expert 전체(98,245,840)와 projection 5개 전체(state_proj 31,680, action_in_proj 23,760, action_out_proj 23,072, action_time_mlp_in 1,037,520, action_time_mlp_out 519,120). 합계 99,880,992개.
  - 고정: VLM(vision encoder 포함) 350,165,184개.
  - 50 step 재측정: VRAM 최대 2,578 MiB(LoRA 1,906), 0.187~0.196 s/step(LoRA와 같음). 속도가 같으므로 이 구성으로 바꿨다.
  - 결과적으로 LoRA는 쓰지 않는다. 학습 대상 전체가 전체 학습이라 LoRA를 겹칠 이유가 없다. `PEFT=1`로 이전 구성을 재현할 수 있다.
  - 체크포인트가 개당 1.26 GB(가중치 869 MB + optimizer 394 MB)로 커진다. rolling 2개와 5만 step 보존본(가중치만, 최대 6개)을 합쳐 약 8 GB로 예상한다.
- **중간 체크포인트 보존**: ckpt-guard의 `KEEP_EVERY=50000`으로 5만 step마다 가중치를 `outputs/checkpoints/vla_keep/<step>/`(SHA256SUMS 포함)에 복사한다. rolling 삭제 대상이 아니다.
- **토요일 체크포인트 선택 절차**: 보존본(5만~30만)을 검증 seed 121000~121009(명령별 10회, 같은 배치에 두 명령)로 비교해 하나를 고른다. 그다음에만 테스트 seed 120000~120019(명령별 20회)로 한 번 평가한다.
