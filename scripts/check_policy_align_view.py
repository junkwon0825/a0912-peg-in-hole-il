"""What the policy's wrist camera sees just before insertion, for test episodes of the final model.

Frame = the one used for the insertion xy error (06_evaluate.insertion_error): the held peg's bottom first comes
within 6 mm above the hole top. For that frame:
  - saves the 240x320 wrist (and front) images, plus a 2x sheet
  - projects the 24 mm square hole opening into the 240x320 image (pinhole, camera fovy) -> size in pixels
  - segmentation: how many pixels of the opening are actually visible (hole interior) vs hidden by peg/gripper
    python scripts/check_policy_align_view.py [--success 100000 100001 --fail 100003 100011]
"""
import argparse
import csv
import importlib.util
import json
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

spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/06_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
CAM = {"wrist": "g_wrist", "front": "front"}


def project(env, cam, pts):
    """World points -> (u, v) pixels in the IMG_H x IMG_W image of a MuJoCo camera (looks along its -z)."""
    c = env.m.camera(cam).id
    R, p = env.d.cam_xmat[c].reshape(3, 3), env.d.cam_xpos[c]
    f = C.IMG_H / 2 / np.tan(np.deg2rad(env.m.cam_fovy[c]) / 2)
    q = (pts - p) @ R  # camera frame
    return np.c_[C.IMG_W / 2 + f * q[:, 0] / -q[:, 2], C.IMG_H / 2 - f * q[:, 1] / -q[:, 2]], -q[:, 2]


def measure(env, seg, cam):
    h, s = env.hole_pos, C.HOLE_INNER / 2
    corners = np.array([[h[0] + dx, h[1] + dy, C.HOLE_TOP_Z] for dx, dy in ((-s, -s), (s, -s), (s, s), (-s, s))])
    uv, depth = project(env, CAM[cam], corners)
    mask = np.zeros((C.IMG_H, C.IMG_W), np.uint8)
    cv2.fillPoly(mask, [np.round(uv * 8).astype(np.int32)], 1, shift=3)
    seg.update_scene(env.d, camera=CAM[cam])
    ids = seg.render()[..., 0]
    inside = mask.astype(bool)
    hole_ids = sorted(env.hole_gids)
    side = np.linalg.norm(np.diff(np.vstack([uv, uv[:1]]), axis=0), axis=1)
    return {
        "opening_side_px": [round(float(x), 1) for x in side],  # 4 edges of the 24 mm square
        "opening_bbox_px": [round(float(np.ptp(uv[:, 0])), 1), round(float(np.ptp(uv[:, 1])), 1)],
        "opening_area_px": int(inside.sum()),
        "visible_hole_px": int(np.isin(ids[inside], hole_ids).sum()),  # interior (walls + bottom) seen through it
        "peg_px_in_opening": int((ids[inside] == env.peg_gid).sum()),
        "px_per_mm": round(float(np.mean(side)) / (C.HOLE_INNER * 1000), 2),
        "clearance_2mm_px": round(2 * float(np.mean(side)) / (C.HOLE_INNER * 1000), 2),
        "cam_dist_mm": round(float(np.mean(depth)) * 1000, 1),
        "uv": np.round(uv, 1).tolist(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=C.OUTPUTS / "eval/test_best_v3_n50.csv")
    ap.add_argument("--ckpt", type=Path, default=C.OUTPUTS / "checkpoints/best_v3/pretrained_model")
    ap.add_argument("--success", nargs="+", default=["100000", "100001"])
    ap.add_argument("--fail", nargs="+", default=["100003", "100011"])
    a = ap.parse_args()
    rows = {r["seed"]: r for r in csv.DictReader(open(a.csv)) if r["condition"] == "id"}
    out = C.OUTPUTS / "align_images_policy"
    out.mkdir(parents=True, exist_ok=True)
    policy = ev.Policy(a.ckpt, 50)
    env = PegInHoleEnv()
    seg = mujoco.Renderer(env.m, C.IMG_H, C.IMG_W)
    seg.enable_segmentation_rendering()
    result, sheet = {}, []
    for want, seeds in (("1", a.success), ("0", a.fail)):
        for s in seeds:
            for attempt in range(1, 4):  # replays are not bit-identical; keep the one with the csv outcome
                snap, lifted = {}, [False]

                def on_step(obs, info):
                    lifted[0] |= info["grasped"] and info["depth"] < -0.02
                    if not snap and lifted[0] and info["touch"] and info["depth"] > -0.006 and info["xy_dist"] < 0.03:
                        snap.update(obs=obs, xy=info["xy_dist"], depth=info["depth"], t=info["t"],
                                    m={c: measure(env, seg, c) for c in CAM})

                tr = ev.rollout(env, policy, int(s), on_step)
                if str(int(tr[-1]["success"])) == want and snap:
                    break
                print(f"  seed {s} attempt {attempt}: success={tr[-1]['success']}, frame found={bool(snap)}")
            else:
                sys.exit(f"seed {s} did not reproduce its test outcome")
            tag = f"{s}_{'success' if want == '1' else 'fail'}"
            ims = []
            for c in CAM:
                im = snap["obs"][f"observation.images.{c}"]
                cv2.imwrite(str(out / f"{tag}_{c}.png"), im[..., ::-1])
                big = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                if c == "wrist":  # outline of the projected opening
                    cv2.polylines(big, [np.round(np.array(snap["m"][c]["uv"]) * 2 * 8).astype(np.int32)], True,
                                  (255, 255, 0), 1, cv2.LINE_AA, shift=3)
                cv2.putText(big, f"{tag} {c}  xy {snap['xy'] * 1000:.1f} mm, {-snap['depth'] * 1000:.1f} mm above",
                            (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
                ims.append(big)
            sheet.append(np.hstack(ims))
            result[tag] = {"t": snap["t"], "xy_mm": round(snap["xy"] * 1000, 2), "above_mm": round(-snap["depth"] * 1000, 2),
                           "test_insert_xy_mm": round(float(rows[s]["insert_xy_mm"]), 2), **snap["m"]}
            w = snap["m"]["wrist"]
            print(f"{tag}: xy {result[tag]['xy_mm']} mm (test {result[tag]['test_insert_xy_mm']}), wrist opening sides "
                  f"{w['opening_side_px']} px, area {w['opening_area_px']} px, visible interior {w['visible_hole_px']} px, "
                  f"{w['px_per_mm']} px/mm, clearance 2 mm = {w['clearance_2mm_px']} px, cam {w['cam_dist_mm']} mm | "
                  f"front {snap['m']['front']['px_per_mm']} px/mm, opening area {snap['m']['front']['opening_area_px']} px", flush=True)
    cv2.imwrite(str(out / "sheet.png"), np.vstack(sheet)[..., ::-1])
    (out / "measure.json").write_text(json.dumps(result, indent=1))
