"""Gate 2: save reset images (front | wrist) for 5 random seeds."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import imageio.v2 as imageio
import numpy as np

from peginhole import config as C
from peginhole.env import PegInHoleEnv

env = PegInHoleEnv()
out = C.OUTPUTS / "reset_images"
out.mkdir(parents=True, exist_ok=True)
rows = []
for s in np.random.default_rng(0).integers(*C.TRAIN_SEEDS, 5):
    o = env.reset(int(s))
    img = np.hstack([o[f"observation.images.{c}"] for c in C.CAMERAS])
    imageio.imwrite(out / f"seed_{s:04d}.png", img)
    rows.append(img)
    print("seed", s, "peg", env.peg_pos[:2].round(3), "hole", env.hole_pos[:2].round(3))
imageio.imwrite(out / "all.png", np.vstack(rows))
t = time.time()
for _ in range(40):
    env.step(np.r_[C.HOME_Q, 0])
print(f"{40 / (time.time() - t):.1f} env steps/s with 2 cameras")
