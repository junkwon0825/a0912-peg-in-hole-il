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
| a 정지 추종 오차 | < 0.02 rad | 0.00000 rad (1.5 rad/s 이동 중 지연 오차는 최대 0.072 rad) |
| a 한계 밖 명령 | 초과 < 0.02 rad | ctrl clamp 0.0000 / 관절 한계만으로 0.0116 rad |
| b 홈 5초 유지 | < 0.01 rad | 0.000000 rad |
| c 그리퍼 간격 | 80~90 mm | 열림 85.2 mm, 닫힘 0.9 mm |
| d 작업대 누르기(5 mm 아래로 명령) | 관통 < 2 mm, 홈 접촉 없음 | 0.20 mm, 접촉 없음 |
| e 40 mm 박스(100 g) 들기 | 3초 유지, 미끄럼 < 5 mm | 100.0 mm 들림, 미끄럼 0.03 mm |

- a는 충돌을 끈 상태에서 측정(±360° 단일 관절 sweep은 작업대를 지나가므로). 충돌은 d, e에서 확인.
- a, b의 오차 0은 이상적인 중력보상과 무마찰 모델 때문이며 실제 로봇 성능을 뜻하지 않는다.
- 첫 실행 실패 이력: 관절 한계 초과 0.104 rad → solref/solimp 강화로 0.0209 → 손목 armature 0.1→0.2로 0.0116. d는 열린 손가락 끝이 TCP보다 높아 작업대에 닿지 않던 테스트 명령을 수정. 판정 기준은 바꾸지 않음.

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
