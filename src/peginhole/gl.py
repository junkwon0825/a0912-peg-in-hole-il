"""Select the offscreen GL backend. Import before mujoco.

EGL everywhere. On WSL2 Mesa can render on the NVIDIA GPU through D3D12, about 3x faster than its
software rasteriser; set GALLIUM_DRIVER=llvmpipe to force software rendering.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
if os.path.exists("/dev/dxg"):
    os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
