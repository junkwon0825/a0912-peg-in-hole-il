"""Gate 3a: one expert demo video, then the expert success rate over N seeds."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from peginhole import config as C
from peginhole.env import PegInHoleEnv
from peginhole.expert import rollout


def video(seed, path):
    env = PegInHoleEnv()
    big = mujoco.Renderer(env.m, 480, 640)
    w = imageio.get_writer(path, fps=C.CONTROL_HZ, codec="libx264", quality=8, macro_block_size=8)

    def frame(obs, a, info, phase):
        big.update_scene(env.d, camera="overview")
        img = big.render().copy()
        cv2.putText(img, f"expert seed {seed}  t={info['t'] / C.CONTROL_HZ:.1f}s  {phase}  "
                         f"{'SUCCESS' if info['success'] else ''}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2, cv2.LINE_AA)
        side = np.vstack([obs["observation.images.front"], obs["observation.images.wrist"]])
        w.append_data(np.hstack([img, side]))
    info, _ = rollout(env, seed, frame)
    w.close(); big.close(); env.close()
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    (C.OUTPUTS / "videos").mkdir(parents=True, exist_ok=True)
    p = C.OUTPUTS / "videos" / f"expert_seed{a.seed}.mp4"
    print("demo", video(a.seed, p)["success"], p)

    env = PegInHoleEnv(render=False)
    ok, steps, fails = 0, [], []
    xy_pre, over = [], []
    for s in range(a.start, a.start + a.n):
        info, tr = rollout(env, s)
        first = next((i["t"] for _, i in tr if i["success"]), None)
        xy_pre.append([i["xy_dist"] for ph, i in tr if ph == "align"][-1] * 1000)
        if info["success"]:
            ok += 1; steps.append(first)
        else:
            fails.append(s); print("  FAIL seed", s, info["criteria"], f"depth {info['depth'] * 1000:.1f} mm")
        over.append(len(tr))
    print(f"expert success {ok}/{a.n} = {ok / a.n:.1%}; first-success step mean {np.mean(steps):.1f} "
          f"max {max(steps)}; episode length mean {np.mean(over):.1f} max {max(over)} (limit {C.MAX_STEPS})")
    print(f"xy error just before insertion: mean {np.mean(xy_pre):.3f} max {np.max(xy_pre):.3f} mm; fails {fails}")
    print("GATE 3a:", "PASS" if ok / a.n >= .9 else "FAIL")
