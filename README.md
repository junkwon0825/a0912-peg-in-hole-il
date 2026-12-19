# A0912 peg-in-hole 모방학습 (MuJoCo + LeRobot ACT)

Doosan A0912 팔과 Robotiq 2F-85 그리퍼로 원기둥 peg(지름 20 mm)를 집어 사각 구멍(한 변 24 mm, 한쪽 여유 2 mm)에 넣는 작업을 시뮬레이션합니다. 스크립트 전문가가 시연 데이터를 만들고, LeRobot ACT 정책을 카메라 2대(front, wrist)와 관절 상태만으로 학습합니다.

- 시뮬레이터 MuJoCo 3.17.0, 학습 lerobot 0.7.1(ACT), torch 2.15.0
- 개발 환경: WSL2 Ubuntu 24.04, Python 3.12.3, RTX 4060 Laptop 8 GB
- **결과 리포트: [`docs/REPORT.md`](docs/REPORT.md)**
- **결과 영상:** [Google Drive 폴더](https://drive.google.com/drive/folders/15UHSpmkc4M1zs7mdOl-F137DC7aPNPnP?usp=drive_link) (요약 `test_summary.mp4` + 개별 7개). 로컬 생성 위치는 `outputs/videos/test_summary.mp4`, `outputs/videos/test/`(git 제외).
- 진행 기록과 모든 수치: [`docs/PROGRESS.md`](docs/PROGRESS.md) / 설계 결정과 이유: [`docs/DECISIONS.md`](docs/DECISIONS.md)

## 결과 (최종 모델 best_v3 = act_dart 160k, test 1회 실행)

| 조건 | 성공률 | Wilson 95% CI | 성공 시 평균 시간 | 실패 유형 |
|---|---|---|---|---|
| (i) 학습 분포 | **38/50 (76.0%)** | 62.6%~85.7% | 7.01 s | 정렬 오차 12 |
| (ii) 배치 영역 1.2배 | **21/50 (42.0%)** | 29.4%~55.8% | 6.75 s | 정렬 오차 25, 걸림 2, 운반 중 낙하 2 |

- 스크립트 전문가: seed 0~49에서 50/50.
- 실패는 대부분 정렬 오차입니다. 구멍 위에서 여유(2 mm)보다 크게 어긋난 채 peg를 내려놓습니다. 파지 실패는 두 조건 모두 0입니다.
- 결과 영상: `outputs/videos/test/01..07_*.mp4`, 요약 `outputs/videos/test_summary.mp4`(89.6 s).
- 선택 과정(val로만 설정과 체크포인트를 고르고 test는 한 번만 실행): PROGRESS.md "최종 선택과 테스트".

## 과제 정의 (`src/peginhole/config.py`)
- 제어 20 Hz, 한 에피소드 최대 300 step(15 s). 관측: front·wrist RGB 240×320, state 7차원(관절 6 + 그리퍼 0~1). action 7차원(목표 관절각 6 + 그리퍼 명령).
- 배치: peg는 로봇 왼쪽 영역, 구멍은 오른쪽 영역(각 16 cm 정사각형) 안에서 seed로 무작위. 조건 (ii)는 영역을 1.2배로 넓혀 학습 분포 밖 배치를 포함합니다.
- 성공: 같은 step에서 peg 중심–구멍 축 xy 3 mm 이내, 구멍 윗면보다 20 mm 이상 아래, 기울기 10° 이내, 그리퍼가 열려 peg에서 손을 뗌.
- seed 구분: 학습 0~9999(DART 노이즈 데이터 150~299), val 50000번대, test 100000~(조건 i) / 101000~(조건 ii). test는 `06_evaluate.py`가 재실행을 막습니다.

## 설치
```bash
git clone https://github.com/junkwon0825/a0912-peg-in-hole-il.git && cd a0912-peg-in-hole-il
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock.txt        # 전체 버전 고정 목록 (requirements.txt는 직접 의존성만)
python scripts/00_check_env.py               # 버전, CUDA, 오프스크린 렌더 확인
python -m pytest tests                       # 17개
```
- 렌더링은 EGL입니다. WSL2에서는 Mesa D3D12로 GPU 렌더링을 씁니다(`src/peginhole/gl.py`). 소프트웨어 렌더링을 강제하려면 `GALLIUM_DRIVER=llvmpipe`.
- 로봇 모델(`assets/`)은 변환된 결과가 저장소에 들어 있습니다. 원본(doosan-robot2, mujoco_menagerie)에서 다시 만들려면 두 저장소를 한 폴더(`<EXT>/doosan-robot2`, `<EXT>/mujoco_menagerie`)에 clone한 뒤 `python scripts/01_build_robot.py --ext <EXT>`.
- 아래 명령은 모두 저장소 루트에서 실행합니다.

## 전체 파이프라인
```bash
python scripts/02_verify_robot.py                     # Gate 1: 로봇 모델 수치 검사
python scripts/03_scripted_demo.py                    # 전문가 seed 0~49 성공률
python scripts/04_collect_dataset.py --episodes 150   # outputs/datasets/peg_in_hole (seed 0~149)
python scripts/check_dataset.py
bash scripts/05_train.sh                              # ACT act_peg 400k step (→ best_v1=130k, best_v2=400k)
mkdir -p outputs/checkpoints && cp -r outputs/train/act_peg/checkpoints/130000 outputs/checkpoints/best_v1
# DART 재학습: 노이즈 데이터 수집 → 병합 → 정규화 통계 고정 → best_v1에서 이어 학습
python scripts/04_collect_dataset.py --noise --start-seed 150 --episodes 150 --root outputs/datasets/peg_in_hole_noise
python scripts/merge_datasets.py outputs/datasets/peg_in_hole_dart outputs/datasets/peg_in_hole outputs/datasets/peg_in_hole_noise
python scripts/pin_stats.py outputs/datasets/peg_in_hole_dart outputs/checkpoints/best_v1/pretrained_model
DATASET=outputs/datasets/peg_in_hole_dart INIT=outputs/checkpoints/best_v1/pretrained_model NAME=act_dart \
  STEPS=160000 bash scripts/05_train.sh               # 최종 160k → best_v3
cp -r outputs/train/act_dart/checkpoints/160000 outputs/checkpoints/best_v3
python scripts/06_evaluate.py --ckpt outputs/checkpoints/best_v3/pretrained_model --split val --n 50 --n-action-steps 50
python scripts/06_evaluate.py --ckpt outputs/checkpoints/best_v3/pretrained_model --split test --n-action-steps 50 --tag n50   # 1회만 (test_best_v3_n50)
python scripts/07_make_videos.py                      # 결과 영상
python scripts/check_policy_align_view.py             # 정렬 직전 wrist 이미지, 구멍 입구 픽셀 크기
```
- 학습은 systemd user unit으로 돌렸습니다(자동 재개, `RESUME=auto`). 디스크 보호: `scripts/ckpt_guard.sh`(최근 체크포인트 2개만 유지, 여유 15 GB 미만이면 학습 중지).
- act_dart는 원래 340k로 시작했지만, C: 디스크 부족과 OOM 중단 뒤 160k로 줄였습니다(PROGRESS.md).

## 학습된 모델만으로 결과 확인
체크포인트는 `outputs/`(git 제외)에 있습니다. `outputs/checkpoints/best_v3/`(가중치만, `SHA256SUMS` 포함)를 같은 위치에 두고:
```bash
(cd outputs/checkpoints/best_v3 && sha256sum -c SHA256SUMS)
python scripts/06_evaluate.py --ckpt outputs/checkpoints/best_v3/pretrained_model --split val --n 10 --n-action-steps 50 --tag repro
```
- 결과는 `outputs/eval/val_best_v3_repro.{csv,json}`에 쓰이며, 기존 `val_160000_act_dart_n50_v50.csv`의 앞 10개 seed와 비교할 수 있습니다.
- **재현성 한계**: 물리는 결정적이지만 GPU 렌더(Mesa D3D12)는 실행마다 몇 픽셀 다를 수 있어, 경계선에 있는 에피소드는 성공/실패가 바뀔 수 있습니다(PROGRESS.md "결과 영상"). 같은 기계에서 best_v2 val 30개를 다시 돌렸을 때는 30/30 일치했습니다.

### 클린 재현 테스트 결과 (2026-12-19)
새 폴더에 `git clone` → 새 venv에 `requirements.lock.txt` 설치(6.6 GB) → best_v3 체크포인트만 복사해 실행했습니다.

| 항목 | 결과 |
|---|---|
| `00_check_env.py` | CUDA True(RTX 4060 Laptop), 오프스크린 렌더 성공 |
| `pytest tests` | 17 passed |
| `03_scripted_demo.py --n 10` | 전문가 10/10, 삽입 직전 xy 오차 평균 0.101 mm, GATE 3a PASS |
| best_v3 SHA256 | 전체 일치 |
| best_v3 val seed 50000~50009 | 6/10 성공, 기존 기록과 10/10 에피소드 결과(성공·실패 유형) 일치. 완료 시간은 1개(50006)가 0.05 s, 삽입 xy 오차는 최대 0.16 mm 차이 |

## 가중치·데이터셋 (Hugging Face Hub)
공개 저장소(로그인 없이 받을 수 있음). 올린 스크립트는 `scripts/08_upload_hub.py`이고, `--yes` 없이 실행하면 목록과 용량만 보여 줍니다. 폴더 구조를 그대로 올리므로 내려받은 뒤 `outputs/checkpoints/best_v3/` 등 같은 위치에 두면 위 명령이 그대로 동작합니다.

| 대상 | 링크 | 용량 |
|---|---|---|
| ACT 최종 모델 best_v3 (act_dart 160k) | https://huggingface.co/rnjswns0825/a0912-peg-in-hole-act | 197 MiB |
| SmolVLA 100k (VLA test에 쓴 체크포인트) | https://huggingface.co/rnjswns0825/a0912-peg-lang-smolvla-100k | 868 MiB |
| 데이터셋 peg_in_hole (전문가 150 에피소드, seed 0~149) | https://huggingface.co/datasets/rnjswns0825/a0912-peg-in-hole | 114 MiB |
| 데이터셋 peg_in_hole_dart (위 150 + DART 노이즈 150, best_v3 학습용) | https://huggingface.co/datasets/rnjswns0825/a0912-peg-in-hole-dart | 245 MiB |
| 데이터셋 peg_lang (언어 명령 100 에피소드) | https://huggingface.co/datasets/rnjswns0825/a0912-peg-lang | 77 MiB |

받는 예: `hf download rnjswns0825/a0912-peg-in-hole-act --local-dir outputs/checkpoints/best_v3` 후 `(cd outputs/checkpoints/best_v3 && sha256sum -c SHA256SUMS)`.

## 선택 과제: 언어 조건 VLA (SmolVLA) — 실패
빨강·파랑 peg 두 개와 구멍 하나를 두고 "insert the red/blue peg into the hole" 명령을 따르는 과제입니다. 기존 env/전문가는 바꾸지 않고 별도 파일(`src/peginhole/env_lang.py`, `expert_lang.py`, `scripts/vla_*.py`)로 만들었습니다. 추가 의존성: `pip install -r requirements-vla.txt`.

- 데이터 100 에피소드(명령별 50), `lerobot/smolvla_base`에서 VLM·vision 고정, action expert와 state/action projection 전체 학습(9,988만 파라미터), 300k step.
- test(seed 120000~120019, 100k 체크포인트, 명령별 20회): 명령한 peg 선택 red 7/20, blue 1/20, 삽입 성공 red 2/20, blue 0/20.
- 진단: 입력 파이프라인은 학습과 일치하고(오프라인 관절 오차 ≤0.002 rad), 학습 장면에서는 300k가 명령한 peg를 10/10 집습니다. 새 장면에서는 거의 집지 못하고, 같은 장면에 명령만 바꾸면 따르지 않습니다 → 장면→궤적 과적합. 상세: DECISIONS.md "VLA 진단 결론".

## 폴더 구조
```
assets/            로봇+그리퍼+작업대 MJCF와 메시 (01_build_robot.py 결과)
src/peginhole/     config(과제 정의), env, expert(스크립트 전문가), ik, gl(렌더 백엔드), env_lang/expert_lang(VLA)
scripts/           00~07 파이프라인, 08 Hub 업로드, check_*/diagnose_* 검증 도구, vla_* 선택 과제
tests/             env 성공 판정·재현성(test_env.py), 언어 env(test_env_lang.py)
docs/              PROGRESS.md(진행·수치), DECISIONS.md(결정·이유)
outputs/           데이터셋, 학습 결과, 체크포인트, 평가 CSV/JSON, 영상 (git 제외)
```

## 라이선스·출처
- 로봇: [doosan-robotics/doosan-robot2](https://github.com/doosan-robotics/doosan-robot2) `dsr_description2`의 A0912 URDF·메시. Apache License 2.0, Copyright 2025 Doosan Robotics Inc. 원문: `assets/doosan_a0912/LICENSE`. 변경: DAE 메시를 STL로 변환, `a0912.urdf`에 MuJoCo 변환용 태그·world 링크를 넣고 메시 경로를 STL로 교체, MJCF로 변환한 뒤 actuator·접촉 설정 추가(`scripts/01_build_robot.py`).
- 그리퍼: [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) `robotiq_2f85`. BSD-2-Clause(Copyright (c) 2013, ROS-Industrial). 원문: `assets/robotiq_2f85/LICENSE`, 출처 설명 `assets/robotiq_2f85/README.md`. `assets/robotiq_2f85/`의 파일은 원본과 동일하고, `assets/a0912_2f85.xml`에서 A0912 플랜지에 부착하고 wrist 카메라를 추가했습니다.
- 사용한 upstream commit은 `docs/REPORT.md` 1절에 있습니다.
