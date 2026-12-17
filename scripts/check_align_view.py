"""What do the policy cameras see just before insertion? Saves front/wrist images at the end of the align phase."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import cv2
import mujoco
import numpy as np

from peginhole import config as C
from peginhole.env import PegInHoleEnv
from peginhole.expert import rollout

out = C.OUTPUTS / "align_images"
out.mkdir(parents=True, exist_ok=True)
env = PegInHoleEnv()
seg = mujoco.Renderer(env.m, C.IMG_H, C.IMG_W)
seg.enable_segmentation_rendering()
hole_geoms, base = sorted(env.wall_gids), env.m.geom("hole_base").id
rows = []
for s in (50000, 50001, 50002):
    last = {}

    def keep(o, a, info, ph):
        if ph == "align":
            last.update(o)
            last["xy"], last["depth"] = info["xy_dist"], info["depth"]
            last["px"] = {}
            for c in C.CAMERAS:
                seg.update_scene(env.d, camera={"wrist": "g_wrist"}.get(c, c))
                ids = seg.render()[..., 0]
                last["px"][c] = (int(np.isin(ids, hole_geoms).sum()), int((ids == base).sum()), int((ids == env.peg_gid).sum()))
    rollout(env, s, keep)
    ims = []
    for c in C.CAMERAS:
        im = last[f"observation.images.{c}"]
        cv2.imwrite(str(out / f"{s}_{c}.png"), im[..., ::-1])
        ims.append(cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        print(s, c, "pixels: hole walls %d, hole bottom %d, peg %d" % last["px"][c], f"| peg {-last['depth'] * 1000:.1f} mm above the hole")
        # image scale at the hole: pixels per mm
        cam = env.m.camera({"wrist": "g_wrist"}.get(c, c)).id
        dist = np.linalg.norm(env.d.cam_xpos[cam] - env.hole_pos)
        if c == "front":
            print("   front scale %.2f px/mm" % (C.IMG_H / 2 / np.tan(np.deg2rad(env.m.cam_fovy[cam]) / 2) / dist / 1000))
    rows.append(np.hstack(ims))
cv2.imwrite(str(out / "sheet.png"), np.vstack(rows)[..., ::-1])
