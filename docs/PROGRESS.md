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
