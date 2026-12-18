"""Result videos from the test run of the final model: front camera + caption, one file per episode and a summary.

Picks from outputs/eval/<test csv>: 3 successes of condition (i), one failure per failure type that occurred
((i) first, else (ii)), and one more (ii) failure. Each episode is replayed with the same seed. Replays are not
bit-identical (the renderer differs by a few pixels between runs), so a replay must reproduce the recorded
success / failure type; it is tried ATTEMPTS times, then the next episode of that kind is used.
    python scripts/07_make_videos.py [--csv outputs/eval/test_best_v3_n50.csv]
"""
import argparse
import csv
import importlib.util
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

spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/06_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

TYPES = ["grasp_fail", "dropped_in_transfer", "misaligned", "jammed", "timeout", "not_released"]
COND = {"id": "(i) in-distribution", "ood": "(ii) regions x1.2"}
H, W, BAR, HOLD = 480, 640, 56, C.CONTROL_HZ  # render size, caption bar, frames to hold the last image
ATTEMPTS = 3  # replays per episode before moving on to the next one of the same kind


def slots(rows):
    """[(slot, candidates in seed order, how many)]. A replay that does not reproduce the csv label moves on to the next candidate."""
    ok = [r for r in rows if r["condition"] == "id" and r["success"] == "1"]
    out, missing = [("(i) success", ok, 3)], []
    for t in TYPES:
        f = [r for c in ("id", "ood") for r in rows if r["condition"] == c and r["failure"] == t]
        (out.append((t, f, 1)) if f else missing.append(t))
    return out, missing


def caption(img, r, t):
    bar = np.full((BAR, W, 3), 25, np.uint8)
    res = "SUCCESS" if r["success"] == "1" else "FAIL: " + r["failure"].replace("_", " ")
    col = (90, 220, 90) if r["success"] == "1" else (240, 90, 80)
    cv2.putText(bar, f"{COND[r['condition']]}   seed {r['seed']}", (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .62,
                (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(bar, f"result: {res}", (12, 47), cv2.FONT_HERSHEY_SIMPLEX, .62, col, 2, cv2.LINE_AA)
    cv2.putText(bar, f"t = {t:4.1f} s", (W - 120, 23), cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(bar, "front camera", (W - 140, 47), cv2.FONT_HERSHEY_SIMPLEX, .5, (160, 160, 160), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def writer(path):
    return imageio.get_writer(path, fps=C.CONTROL_HZ, codec="libx264", quality=7, macro_block_size=8,
                              pixelformat="yuv420p")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=C.OUTPUTS / "eval/test_best_v3_n50.csv")
    ap.add_argument("--ckpt", type=Path, default=C.OUTPUTS / "checkpoints/best_v3/pretrained_model")
    ap.add_argument("--n-action-steps", type=int, default=50)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    plan, missing = slots(rows)
    print("not in the test results, no video:", missing or "-")
    out = C.OUTPUTS / "videos/test"
    out.mkdir(parents=True, exist_ok=True)
    policy = ev.Policy(a.ckpt, a.n_action_steps)
    envs = {c: PegInHoleEnv(region_scale=1.0 if c == "id" else C.OOD_SCALE) for c in COND}
    big = {c: mujoco.Renderer(e.m, H, W) for c, e in envs.items()}
    summary = writer(out.parent / "test_summary.mp4")
    used, k, total = set(), 0, 0.0
    # the extra (ii) failure: any (ii) failure not shown yet
    plan.append(("(ii) failure", [r for r in rows if r["condition"] == "ood" and r["success"] == "0"], 1))
    for slot, cands, n in plan:
        done = 0
        for r in cands:
            if done == n:
                break
            if (r["condition"], r["seed"]) in used:
                continue
            env, ren = envs[r["condition"]], big[r["condition"]]
            for attempt in range(1, ATTEMPTS + 1):
                frames = []

                def on_step(obs, info):
                    ren.update_scene(env.d, camera="front")
                    frames.append(caption(ren.render(), r, info["t"] / C.CONTROL_HZ))

                tr = ev.rollout(env, policy, int(r["seed"]), on_step)
                got = (str(int(tr[-1]["success"])), "" if tr[-1]["success"] else ev.classify(tr))
                t_end = tr[-1]["t"] / C.CONTROL_HZ
                if got == (r["success"], r["failure"]):
                    break
                print(f"  {r['condition']} {r['seed']} attempt {attempt}: replay gave {got}, test csv has {(r['success'], r['failure'])}")
            else:
                continue
            used.add((r["condition"], r["seed"])); done += 1; k += 1
            ren.update_scene(env.d, camera="front")
            frames += [caption(ren.render(), r, t_end)] * HOLD
            label = "success" if r["success"] == "1" else r["failure"]
            path = out / f"{k:02d}_{r['condition']}_{r['seed']}_{label}.mp4"
            w = writer(path)
            for f in frames:
                w.append_data(f); summary.append_data(f)
            w.close()
            total += len(frames) / C.CONTROL_HZ
            print(f"{slot:20s} {path.relative_to(ROOT)}  {len(frames) / C.CONTROL_HZ:.1f} s  {path.stat().st_size / 1e6:.2f} MB"
                  f"  (end t {t_end:.2f} s, test csv {float(r['time_s']):.2f} s)", flush=True)
        if done < n:
            print(f"{slot}: only {done}/{n} reproduced")
    summary.close()
    p = out.parent / "test_summary.mp4"
    print(f"{p.relative_to(ROOT)}  {total:.1f} s  {p.stat().st_size / 1e6:.2f} MB")
