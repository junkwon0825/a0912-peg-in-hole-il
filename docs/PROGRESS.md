# 진행 기록

## Phase 0 — 환경 구축 (2026-12-17) : Gate 0 통과 (재부팅 후)
| 항목 | 결과 |
|---|---|
| mujoco / lerobot / torch | 3.17.0 / 0.7.1 / 2.15.0 (CUDA 13.2 빌드) |
| 오프스크린 렌더 PNG | 생성됨 (outputs/check_render.png, EGL) |
| torch.cuda.is_available() | 최초 False → 재부팅 후 13:12 재실행에서 **True** (RTX 4060 Laptop, VRAM 10/8188 MiB 사용) |

- 11:50 WSL nvidia-smi 정상(5321/8188 MiB 사용).
- 11:54:09 Windows 이벤트 로그에 WHEA-Logger id=17 (PCI Express Root Port, 0:1:0) 기록. 12-16 13:04:43에도 같은 이벤트가 있음.
- 이후 Windows `nvidia-smi.exe`: "GPU is lost. Reboot the system to recover this GPU". Windows와 WSL 양쪽에서 cuInit=1.
- torch 없이 libcuda/nvcuda를 직접 호출해도 실패하므로 파이썬 패키지 문제가 아님.
- 해결: 노트북 재부팅. 재발 가능성이 있으므로 학습은 체크포인트를 자주 저장하고 resume 가능하게 한다.

### 외부 저장소 (~/projects/_ext, shallow clone)
- doosan-robot2 (jazzy): 8a17c43590f30ed21b229fa9beb0047e66def641
- mujoco_menagerie: c78175e250ba36b0c131b8886bdce64eb77bb22a (robotiq_2f85만 sparse checkout)
- A0912 원본: dsr_description2/urdf/a0912.urdf, meshes/a0912_{white,collision}/*.dae

## Phase 1 — 로봇 모델 (2026-12-17) : Gate 1 통과
`python scripts/01_build_robot.py && python scripts/02_verify_robot.py` (수치: outputs/robot_verify.json, 영상: outputs/videos/robot_verify.mp4)

| 검사 | 기준 | 실측 |
|---|---|---|
| 작업반경 (J2축→플랜지, 팔을 편 자세) | 사양 1,200 mm | 1,200 mm |
| a1 정지 추종 오차(접촉 켬, mj_step+actuator) | < 0.02 rad, 접촉 없는 구간 | 0.00000 rad (1.5 rad/s 이동 중 지연 오차는 최대 0.072 rad) |
| a1 한계 밖 명령 | 초과 < 0.02 rad | 최대 0.0089 rad |
| a2 작업대로 향하는 sweep | 관통 < 2 mm | 16개 중 4개가 작업대에 닿아 멈춤, 최대 관통 1.36 mm |
| b 홈 5초 유지 | < 0.01 rad | 0.000000 rad |
| c 그리퍼 간격 | 80~90 mm | 열림 85.2 mm, 닫힘 0.9 mm |
| d 손가락 끝 누르기(5 mm 아래로 명령) | 관통 < 2 mm, 홈 접촉 없음 | 0.20 mm, 접촉 없음 |
| d 팔 링크별 누르기(약 50 mm 아래로 명령, 토크 포화) | 관통 < 2 mm | link_2~6, 그리퍼 각 5/5 접촉, 최대 관통 0.64 mm |
| e 40 mm 박스(100 g) 들기 | 3초 유지, 미끄럼 < 5 mm | 100.0 mm 들림, 미끄럼 0.03 mm |

- **재검증(2026-12-17 16:10~16:47, 사용자 지적)**: 처음 Gate 1의 관절 sweep은 actuator+mj_step이었지만 접촉 계산을 전역으로 끄고(mjDSBL_CONTACT) 돌려 영상에서 팔이 작업대를 통과했다. 지금 표는 접촉을 켠 재측정값이다(원인은 DECISIONS.md).

| 링크 | 충돌 geom | contype/conaffinity | 작업대와 충돌 | 최대 관통: 수정 전 → 후 |
|---|---|---|---|---|
| base_link | mesh 1 | 1/1 | 해당 없음(둘 다 고정) | - |
| link_1 | mesh 3 | 1/1 | 가능 | 작업대에 닿을 수 없음(연직축 회전) |
| link_2 | mesh 3 | 1/1 | 가능 | 미측정 → 0.22 mm |
| link_3 | mesh 2 | 1/1 | 가능 | 0.91 → 0.20 mm |
| link_4 | mesh 2 | 1/1 | 가능 | 0.96 → 0.18 mm |
| link_5 | mesh 2 | 1/1 | 가능 | 1.06 → 0.21 mm |
| link_6 | mesh 1 | 1/1 | 가능 | 미측정 → 0.21 mm (항상 이웃 링크가 먼저 닿아 다른 링크 충돌을 빼고 측정) |
| 그리퍼 | mesh 10, box 4 | 1/1 | 가능 | 3.36 → 0.64 mm |

- 작업대(table)도 1/1. 관통은 MuJoCo 접촉 거리와 메시 꼭짓점 계산 중 큰 값. `python scripts/check_arm_contact.py`
- 접촉 없이 움직일 수 있는 범위(찾은 자세 기준): J1, J4, J6 100%, J3 98%, J2 37%(-137~127°), J5 44%(±157°). 닿을 수 없는 관절 한계(J2±, J3+, J5±)의 정지 시험만 접촉을 끄고 마지막 0.1 rad에서 했다.
- a2에서 그리퍼가 먼저 닿는 2개는 손목 관절이 토크 한계에서 밀려 접히므로 명령 관절이 더 움직인다(관통은 없음). link_3, link_4가 닿는 2개는 접촉 뒤 0.00, 0.02 rad에서 멈췄다.
- **데이터셋 영향 없음**: `python scripts/check_dataset_contacts.py [--collected]`. 150 에피소드, 물리 step 585,350개에서 팔/그리퍼–작업대/구멍 접촉 0회. 수집 당시 모델 재생은 저장 상태와 차이 0.000000, 새 모델 재생도 150/150 성공(차이 최대 0.0106 rad). 재수집하지 않음.
- a, b의 오차 0은 이상적인 중력보상과 무마찰 모델 때문이며 실제 로봇 성능을 뜻하지 않는다.
- 첫 실행(접촉을 끈 sweep) 실패 이력: 관절 한계 초과 0.104 rad → solref/solimp 강화로 0.0209 → 손목 armature 0.1→0.2로 0.0116. d는 열린 손가락 끝이 TCP보다 높아 작업대에 닿지 않던 테스트 명령을 수정. 판정 기준은 바꾸지 않음.

## Phase 2 — 작업 환경 (2026-12-17) : Gate 2 통과
- `python -m pytest tests` 7개 통과: 구멍 안 텔레포트 True / 구멍 위·공중·작업대·구멍 옆·그리퍼 닫힘·시간 초과 False / reset 재현성.
- `python scripts/check_env_images.py`: seed 5개 이미지 outputs/reset_images/ (왼쪽 front, 오른쪽 wrist). 카메라 2대 렌더 포함 37.9 step/s.

## Phase 3 — 전문가와 데이터 (2026-12-17) : Gate 3a, 3b 통과
- **3a** `python scripts/03_scripted_demo.py`: seed 0~49에서 50/50(100%). 첫 성공 평균 125.4 step(6.3 s), 최대 140 step. 삽입 직전 xy 오차 평균 0.050 mm, 최대 0.118 mm. 영상 outputs/videos/expert_seed0.mp4.
  전문가는 시뮬레이터의 peg/hole 실제 위치(특권 정보)를 사용한다.
- **3b** `python scripts/04_collect_dataset.py --episodes 150 && python scripts/check_dataset.py`

| 수집 통계 | 값 |
|---|---|
| 시도 / 저장 / 버림 | 150 / 150 / 0 (seed 0~149) |
| 에피소드 길이 | 평균 154.1, 최소 135, 최대 170 step |
| 총 프레임 | 23,114 (재로드 시 동일) |
| 소요 시간 / 용량 | 1,346 s / 114 MB |
| action 재생 | 5/5 성공, 상태 오차 0 |
| 비디오 압축 오차 | 평균 1.6/255 |

- **3a 재측정(작업대 접촉 쌍 추가 후)**: 50/50(100%), 첫 성공 평균 125.4 step, 삽입 직전 xy 오차 평균 0.091 mm, 최대 0.189 mm. 단위 테스트 11개 통과.

## Phase 4 — ACT 학습 (2026-12-17 13:48:59 시작)
- 200 step 벤치마크: batch 8, 약 11 step/s, VRAM 최고 1,622 MiB. resume(200→300 step) 동작 확인.
- 본학습 400,000 step, 10,000 step마다 체크포인트(개당 약 591 MB). 실측 0.096 s/step 기준 예상 종료: 12-18 00:30 전후(추정).
- 실행: systemd user unit `act-train`, 로그 outputs/logs/act_peg.log, 결과 outputs/train/act_peg.
  - 상태: `systemctl --user status act-train` / 중단: `systemctl --user stop act-train`
  - 이어서 학습: `RESUME=1 bash scripts/05_train.sh`
- GPU 온도 86°C(13:53 측정). 같은 날 GPU lost가 있었으므로 주의.

### 위임 기록
- 12-17 verifier: Gate 1~3 수치의 독립 검증.

### 독립 검증 결과와 수정 (2026-12-17 14:05)
- verifier가 재계산한 Gate 1~3 수치는 기록과 일치(Gate 1의 a, b, d, e는 재계산하지 않음). 전문가는 다른 seed 200~249에서도 50/50.
- **발견한 결함**: peg–hole 접촉이 MuJoCo 기본 강성이라 4~8 mm 어긋난 peg가 벽을 뚫고 들어가 성공으로 집계됨. 4 mm, 6 mm 오프셋에서 각 8/8이 거짓 성공.
- **수정**: solref/solimp 강화(config.CONTACT_*). 어긋난 삽입 테스트 추가: 수정 전 3개 실패 → 수정 후 전체 11개 통과.
- **데이터 유효성**: 새 접촉에서 저장된 action 재생 150/150 성공, 팔 상태 차이 최대 0.0006 rad, 벽 관통 0.00 mm (`python scripts/check_replay.py`). 전문가 seed 0~49도 50/50. 재수집과 재학습은 하지 않음. 이미지 차이는 측정하지 않았다.
- 06_evaluate.py 수정: 조건별 seed 고정(id 100000~, ood 101000~), 실제 체크포인트 step 기록, test 재실행 차단, 실패 분류 보완, 최대 벽 관통을 CSV에 기록.

### Gate 4 통과 (2026-12-17 14:06)
- loss 6.570(step 200) → 0.114(step 10,000), l1 0.526 → 0.062. 체크포인트 010000 저장 확인.
- 진행 막대 기준 약 10 step/s, 남은 시간 약 10시간 48분 → 예상 종료 12-18 00:55(추정).
- 초기 점검(010000, val seed 50000~50009, 조건 i, n_action_steps 20): 0/10, 실패 {'grasp_fail': 8, 'misaligned': 2}. 표본 10개라 추론 경로 점검용이며 성능 수치가 아니다.
- 다음: 학습 종료 후 val seed로 체크포인트와 n_action_steps/temporal ensembling 선택 → 설정 확정 → test 100회(조건별 50회).

### 학습 중간 진단 (2026-12-17 15:20~16:10, `scripts/diagnose_policy.py`)
- val 10개(id, n_action_steps 20): 10k 0/10(파지 실패 8, 정렬 2), 50k 0/10(정렬 6, 파지 실패 3, 낙하 1).
- 전문가 궤적 위에서 chunk 첫 action의 TCP xy 오차 중앙값(mm):

| step | 구간 | 학습 데이터 프레임 | 학습 seed 실시간 | val seed 실시간 |
|---|---|---|---|---|
| 10k (n=6) | insert | 15.60 | 15.07 | 13.24 |
| 30k (n=6) | insert | 5.95 | 6.67 | 5.17 |
| 50k (n=12) | insert | 3.50 | 3.73 | 3.29 |
| 50k (n=12) | grasp | 7.17 | 7.03 | 8.05 |

- 해석: 세 조건의 오차가 비슷하므로 입력 불일치나 일반화 실패가 주원인이라는 근거는 없다. 학습 데이터에서도 구멍 여유(한쪽 2 mm)보다 큰 과소적합 상태이고 오차는 계속 줄고 있어 학습을 유지한다. 줄어들다 멈추면 learning rate(현재 1e-5)를 먼저 의심한다.
- 닫힌 루프 추론 설정 비교는 Windows 메모리 부족으로 중지돼 결과 없음. 학습은 영향 없음.
- 저장 데이터와 현재 환경의 전문가 action 차이는 seed 0~2에서 최대 0.0036 rad(수집 뒤 접촉 강성을 바꾼 영향으로 추정).

### 정렬 직전 카메라 이미지 (`python scripts/check_align_view.py`, outputs/align_images/)
- 전문가가 peg 바닥을 구멍 5 mm 위에 맞춘 순간, seed 50000~50002.
- wrist: 구멍 입구의 앞쪽 절반과 바닥(192~214 px)이 보이고 뒤쪽은 peg가 가린다. front: 구멍 바닥이 88~115 px만 보이고 배율이 0.44~0.48 px/mm라 여유 2 mm가 약 1 px이다.
- 즉 정밀 정렬 정보는 사실상 wrist 카메라에만 있다.

### 추론 설정 비교 (2026-12-17, val seed 50000~50029, 설정당 30회)
- `bash scripts/sweep_inference.sh 050000 070000`. 파지 실패 / 운반 중 낙하 / 정렬 오차 / 걸림 순서.
- 설치 버전(lerobot 0.7.1)의 설정 이름은 `temporal_ensemble_coeff`이며 켜면 n_action_steps=1이어야 한다.

| step | 추론 설정 | 성공률 | Wilson 95% CI | 삽입 xy 오차 평균 / 중앙값 (도달 수) | 실패 유형 |
|---|---|---|---|---|---|
| 50k | n_action_steps 50 (학습 설정값) | 5/30 (16.7%) | 7.3%~33.6% | 5.2 / 4.3 mm (28) | 2 / 0 / 19 / 4 |
| 50k | n_action_steps 20 | 1/30 (3.3%) | 0.6%~16.7% | 7.9 / 8.1 mm (22) | 7 / 1 / 20 / 1 |
| 50k | n_action_steps 10 | 0/30 (0.0%) | 0.0%~11.4% | 13.2 / 12.8 mm (10) | 19 / 1 / 10 / 0 |
| 50k | temporal ensembling 0.01 | 0/30 (0.0%) | 0.0%~11.4% | 8.3 / 7.9 mm (25) | 5 / 0 / 25 / 0 |
| 70k | n_action_steps 50 (학습 설정값) | 4/30 (13.3%) | 5.3%~29.7% | 6.2 / 5.2 mm (29) | 1 / 0 / 25 / 0 |
| 70k | n_action_steps 20 | 6/30 (20.0%) | 9.5%~37.3% | 7.6 / 5.9 mm (26) | 4 / 0 / 20 / 0 |
| 70k | n_action_steps 10 | 1/30 (3.3%) | 0.6%~16.7% | 8.3 / 6.3 mm (16) | 13 / 0 / 14 / 2 |
| 70k | temporal ensembling 0.01 | 5/30 (16.7%) | 7.3%~33.6% | 8.2 / 7.7 mm (29) | 1 / 0 / 24 / 0 |
| 130k | n_action_steps 50 (학습 설정값) | 10/30 (33.3%) | 19.2%~51.2% | 3.8 / 3.4 mm (30) | 0 / 0 / 19 / 1 |

- 5만 step은 재계획을 자주 할수록 나빠진다(50→20→10: 5→1→0 성공). 7만 step은 4→6→1이고 신뢰구간이 크게 겹쳐 설정 간 우열은 확정할 수 없다.
- 최고 성공률이 70%에 크게 못 미쳐 노이즈 주입 + 보정 동작 데이터로 재학습이 필요하다(계획 보고 후 시작).

### 기존 학습(act_peg) 완료와 후반 체크포인트 (2026-12-18, val seed 50000~50029, n_action_steps 50)
- 40만 step까지 2026-12-18 01:23에 정상 종료(11시간 35분, 마지막 l1 loss 0.013).

| step | 성공률 | Wilson 95% CI | 삽입 xy 오차 평균 / 중앙값 (도달 수) | 실패 유형 |
|---|---|---|---|---|
| 130k | 10/30 (33.3%) | 19.2%~51.2% | 3.8 / 3.4 mm (30) | 정렬 19, 걸림 1 |
| 250k | 14/30 (46.7%) | 30.2%~63.9% | 2.7 / 2.3 mm (30) | 정렬 16 |
| 400k | 19/30 (63.3%) | 45.5%~78.1% | 2.4 / 2.0 mm (30) | 정렬 11 |

- 현재 val 최고는 130k가 아니라 **400k**(`outputs/train/act_peg/checkpoints/400000`). 체크포인트를 val로 고르므로 이 값은 낙관적일 수 있다.

### 재학습 act_dart (2026-12-18 03:19 시작)
- 보존: 130k 체크포인트를 `outputs/checkpoints/best_v1/`에 복사(원본과 동일 확인, SHA256SUMS, 읽기 전용).
- 노이즈 데이터: `04_collect_dataset.py --noise --start-seed 150 --episodes 150 --root outputs/datasets/peg_in_hole_noise` → 150/150 저장, 26,900 프레임, 1,482 s. Gate 3b PASS. 전 에피소드 재현 시 저장값과 차이 0, 로봇–작업대/구멍 접촉 0회(680,000 물리 step).
- 노이즈 xy 표준편차: 정렬·구멍 위 5 mm, 접근·운반 3 mm, 하강 2 mm, 삽입 0.5 mm. 시험 60/60 성공(seed 1000~1059), 구멍 위 실제 흔들림 중앙값 5.6, p90 10.0, 최대 13.8 mm.
- 병합: `scripts/merge_datasets.py` → `outputs/datasets/peg_in_hole_dart` 300 에피소드, 50,014 프레임. 정규화 통계는 `scripts/pin_stats.py`로 best_v1 값에 고정.
- 시작: systemd user unit `act-dart`, best_v1에서 34만 step, batch 8, lr 1e-5, 1만 step마다 저장. 로그 `outputs/logs/act_dart.log`.
- step 200: l1 loss 0.054, grad norm 2.146, 10.82 step/s. step 1,400: l1 loss 0.042. VRAM 1,614 / 8,188 MiB, GPU 75°C.
- **예상 종료(추정)**: 10.75 step/s면 12:06, 기존 학습 전체 평균인 9.6 step/s면 13:10. 14:00 이전.
- 중단 대비: 프로세스가 죽으면 60초 뒤 마지막 체크포인트에서 자동 재개. 강제 종료 시험에서 step 300부터 이어져 900까지 완료함. PC나 WSL이 꺼졌다면 직접 실행:
  `RESUME=auto DATASET=outputs/datasets/peg_in_hole_dart INIT=outputs/checkpoints/best_v1/pretrained_model NAME=act_dart STEPS=340000 bash scripts/05_train.sh`
- test seed(100000번대)는 사용하지 않았다.

### C: 드라이브 부족으로 재학습 중단, 공간 정리 (2026-12-18)
- act_dart가 05:25 무렵 step 79,827에서 멈췄다(로그가 줄 중간에서 끊김, 080000 저장 전). C:가 가득 차서 WSL 가상 디스크가 커질 수 없었기 때문이다. WSL 재시작 10:07, 사용자가 C: 여유 16.9 GB 확보.
- **정리 전 확인**
  - 파일 시스템: 부팅 때 ext4 journal 복구 완료, `/sys/fs/ext4/sdd/errors_count` 0, rw 마운트.
  - act_dart 070000(최신), act_peg 130k/250k/400k: safetensors 전체 텐서 로드 성공, NaN/Inf 0, JSON 파싱 성공, step 값 일치. act_dart의 state/action mean/std는 best_v1과 차이 0.
  - best_v1: SHA256SUMS 일치.
- **best_v2** = act_peg 400000(val 63.3%). `outputs/checkpoints/best_v2/`, 가중치만(optimizer_state, optimizer_param_groups 제외), SHA256SUMS로 원본과 일치 확인, 읽기 전용. 206.5 MB.
- **삭제 대상과 용량(바이트, du -b)**
  | 대상 | 개수 | 용량 |
  |---|---|---|
  | act_peg 체크포인트 010000~390000 중 130000, 250000 제외 | 37 | 22,909,627,616 |
  | act_peg 130000/250000/400000의 optimizer_state.safetensors + optimizer_param_groups.json | 3×2 파일 | 1,237,897,521 |
  | act_dart 체크포인트 010000~060000 | 6 | 3,715,075,242 |
  | 합계 | | 27,862,600,379 (약 27.9 GB) |
- 남는 것: act_peg 130000/250000/400000(가중치, rng_state, training_step), act_dart 070000(optimizer 포함, `last` 링크 유지, 재개 가능), best_v1(손대지 않음, optimizer 포함 591 MB), best_v2.
- act_peg 37개 목록: 010000 020000 030000 040000 050000 060000 070000 080000 090000 100000 110000 120000 140000 150000 160000 170000 180000 190000 200000 210000 220000 230000 240000 260000 270000 280000 290000 300000 310000 320000 330000 340000 350000 360000 370000 380000 390000
- 50k, 70k 체크포인트(추론 설정 비교에 쓴 것)도 삭제 대상이다. 결과는 위 표에 남아 있다.

### act_dart 재개 (2026-12-18 10:57~)
- vhdx 압축 후 C: 여유 92 GB. 10:57에 070000에서 재개, `ckpt-guard`(최근 2개 유지, 15 GB 미만이면 중지)와 `disk-watch`(5분 간격 기록)를 함께 실행.
- **동시 평가 시험**: best_v2 추론 설정 비교를 함께 돌리자 200 step당 시간이 18.5 s에서 25 s로 늘었다(약 26% 감속, 기준 20% 초과). 평가를 중지하고 학습 종료 뒤로 미뤘다. VRAM은 2.1 / 8.2 GB로 여유가 있었고 병목은 CPU(렌더링, 비디오 디코딩)로 보인다.
- **총 step 조정**: 평가를 멈춘 뒤 측정 속도는 10.0 step/s(GPU 84°C, 처음 1,000 step은 10.7). 210,000이면 14:52~15:01(기존 평균 9.6 step/s 기준)에 끝나 여유가 없다. 그래서 080000 저장 직후(11:15) 총 **200,000**으로 다시 시작했다. 남은 120,000 step의 예상 종료는 10.0 step/s면 14:36, 9.6 step/s면 14:44(추정).
- 학습이 끝나면 `scripts/final_select.sh`(unit `final-select`, 로그 `outputs/logs/final_select.log`)가 이어서 실행된다. best_v2의 n20/n10/ensemble을 val 30개로 비교한다. n50은 기존 `val_400000_act_peg_n50`과 같은 가중치라 다시 돌리지 않는다. 최선 설정은 성공 수, 같으면 삽입 xy 오차 평균, 그래도 같으면 n50 순서로 미리 정했다. 이어서 15:00 이후 best_v2와 act_dart 최종을 그 설정으로 val 50개(50000~50049) 비교한다. test는 그 결과를 보고 손으로 한 번 실행한다.
- **OOM으로 중단(11:46)**: 같은 시간 다른 Claude 세션(`~/see2pick-start`)이 C++ 빌드(cmake/gmake, c++ 약 22개 동시)를 돌려 WSL 메모리 15.8 GB가 바닥났다. 커널 OOM killer가 메모리를 가장 많이 쓰던 lerobot-train을 종료했다(dmesg). 직전 속도는 2 step/s에서 1 s/step까지 떨어졌다. systemd user 버스도 한동안 응답하지 않아 자동 재개가 12:34에야 시작됐다. 090000 이후의 약 3,300 step을 잃었다. 다른 세션의 작업은 건드리지 않았다.
- **재개와 step 재조정**: 12:34에 090000에서 총 165,000으로 다시 시작했다. 처음 20분은 `updt_s` 0.13 s(7.5 step/s)로 느렸다. 그래서 100000 저장 직후(12:53) 총 150,000으로 바꿨다. 그 직전 속도가 10 step/s(`updt_s` 0.095)로 회복된 것을 보고 12:54에 다시 총 **160,000**으로 시작했다(잃은 step 약 200). 10.1 step/s 기준 예상 종료는 14:34(추정)이다.
- ckpt-guard: 090000 저장 때 070000, 100000 저장 때 080000을 삭제했다. C: 여유는 76 GB였다.
- **act_dart 종료**: 14:35:15에 step 160,000으로 정상 종료(이번 구간 평균 9.91 step/s, 마지막 l1 loss 0.018). 160000은 전체 로드, NaN 0, state/action 통계가 best_v1과 같음을 확인했다. 재개 이후 OOM은 다시 일어나지 않았고, C: 여유는 마지막 저장 때 75 GB였다.

### 최종 선택과 테스트 (2026-12-18)
- **best_v2 추론 설정**(val 50000~50029, `scripts/final_select.sh`). 순서: 파지 실패 / 운반 중 낙하 / 정렬 오차 / 걸림

| 설정 | 성공률 | Wilson 95% CI | 삽입 xy 오차 평균 / 중앙값 (도달 수) | 실패 유형 |
|---|---|---|---|---|
| n_action_steps 50 (기존 val_400000 결과) | 19/30 (63.3%) | 45.5%~78.1% | 2.4 / 2.0 mm (30) | 0 / 0 / 11 / 0 |
| n_action_steps 20 | 11/30 (36.7%) | 21.9%~54.5% | 2.9 / 2.6 mm (30) | 0 / 0 / 18 / 1 |
| n_action_steps 10 | 8/30 (26.7%) | 14.2%~44.4% | 3.6 / 3.5 mm (30) | 0 / 0 / 22 / 0 |
| temporal ensembling 0.01 | 14/30 (46.7%) | 30.2%~63.9% | 2.7 / 2.3 mm (30) | 0 / 0 / 14 / 2 |

  → 최선 설정 n_action_steps 50(학습 설정값). 기존 학습 초반(5만 step)과 같이, 재계획을 자주 할수록 나빠졌다.
- **후보 비교**(val 50000~50049, n_action_steps 50)

| 후보 | 성공률 | Wilson 95% CI | 삽입 xy 오차 평균 / 중앙값 | 성공 시 평균 시간 | 실패 |
|---|---|---|---|---|---|
| best_v2 (act_peg 400k) | 31/50 (62.0%) | 48.2%~74.1% | 2.34 / 2.02 mm | 6.26 s | 정렬 19 |
| act_dart 160k | 32/50 (64.0%) | 50.1%~75.9% | 2.38 / 1.81 mm | 6.99 s | 정렬 18 |

  - seed별: 둘 다 성공 23, 둘 다 실패 10, act_dart만 성공 9, best_v2만 성공 8. **차이는 잡음 수준이다.** best_v2를 다시 돌린 앞 30개는 기존 결과와 30/30 같아 평가가 결정적으로 재현된다.
  - 최종 모델: **act_dart 160k**. 성공 수 우선이라는 미리 정한 규칙을 그대로 적용했다(DECISIONS.md). 보존 위치는 `outputs/checkpoints/best_v3/`(가중치만, SHA256SUMS로 원본과 일치 확인, 읽기 전용).
- **test**(1회만 실행, `test_best_v3_n50`, n_action_steps 50, seed id 100000~100049, ood 101000~101049)

| 조건 | 성공률 | Wilson 95% CI | 삽입 xy 오차 평균 / 중앙값 (도달 수) | 성공 시 평균 시간 | 실패 유형 |
|---|---|---|---|---|---|
| (i) 학습 분포 | **38/50 (76.0%)** | 62.6%~85.7% | 1.98 / 1.63 mm (50) | 7.0 s | 정렬 12 |
| (ii) 영역 1.2배 | **21/50 (42.0%)** | 29.4%~55.8% | 4.49 / 3.11 mm (48) | 6.7 s | 정렬 25, 걸림 2, 운반 중 낙하 2 |

  - 최대 벽 관통 1.81 mm.
  - (i) 76%는 val의 64%보다 높지만 신뢰구간이 겹친다. 표본 50개의 seed 차이로 본다.
  - (ii)는 정렬 오차가 커져(중앙값 1.6에서 3.1 mm) 성공률이 크게 떨어진다. 학습 영역 밖 배치에 대한 일반화가 약하다.
