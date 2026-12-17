"""Phase 0: print versions / CUDA state and render one offscreen frame."""
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

for p in ("mujoco", "lerobot", "torch", "torchvision", "numpy"):
    print(f"{p:12s} {version(p)}")
print("python      ", sys.version.split()[0])
print("CUDA        ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU         ", torch.cuda.get_device_name(0))
    x = torch.randn(512, 512, device="cuda")
    print("CUDA matmul  ok", float((x @ x).abs().mean()) > 0)

XML = """<mujoco><worldbody><light pos="0 0 3"/>
<geom type="plane" size="1 1 .1" rgba=".7 .7 .7 1"/>
<geom type="box" size=".1 .1 .1" pos="0 0 .1" rgba=".8 .2 .2 1"/>
</worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(XML)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
with mujoco.Renderer(m, 240, 320) as r:
    from OpenGL import GL
    print("MUJOCO_GL   ", os.environ["MUJOCO_GL"], "|", GL.glGetString(GL.GL_RENDERER).decode())
    r.update_scene(d)
    img = r.render()
    t = time.time()
    for _ in range(50):
        r.update_scene(d)
        r.render()
    print(f"render       {50 / (time.time() - t):.0f} fps (trivial scene, 320x240)")
out = ROOT / "outputs" / "check_render.png"
out.parent.mkdir(exist_ok=True)
imageio.imwrite(out, img)
print("saved", out, "pixel std", round(float(np.std(img)), 1))
sys.exit(0 if torch.cuda.is_available() and np.std(img) > 1 else 1)
