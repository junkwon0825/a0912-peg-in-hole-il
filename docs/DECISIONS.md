# 설계 결정

## Phase 0
- **MuJoCo 3.17.0 고정**: pip 기본은 4.2.0이지만 작업지시서가 3.x로 확정했으므로 3.x 최신판을 사용.
- **opencv-python 대신 opencv-python-headless**: lerobot 0.7.1이 headless를 요구하고, 둘을 함께 깔면 같은 cv2 폴더를 덮어써 충돌함.
- **렌더링 EGL**: 동작 확인. 단 GL_RENDERER가 llvmpipe(CPU)이며 단순 장면 320x240에서 179 fps(실측). osmesa는 컨텍스트 생성 오류로 실패.
- **시스템 ffmpeg 없음**(sudo 비밀번호 필요): imageio-ffmpeg 내장 바이너리와 PyAV를 사용. torchcodec 0.17.0은 import 성공.
- **URDF 직접 변환**: doosan-robot2에 A0912 MJCF(mujoco_models/a0912)도 있으나 URDF에서 변환하고, MJCF는 교차 검증용으로만 사용.
