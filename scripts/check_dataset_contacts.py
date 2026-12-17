"""Did the robot ever touch the table or the fixture in the stored episodes?

Replays the stored actions of every episode and looks at the contacts of every 2 ms physics step.
  python scripts/check_dataset_contacts.py             current model
  python scripts/check_dataset_contacts.py --collected model and peg contacts as they were at collection time
With --collected the replay must reproduce the stored joint states, which shows that it is the same motion.
For a --noise dataset the stored actions are not the executed ones, so the disturbed rollout of the same seed is
repeated instead and compared with the stored states and actions.
"""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import mujoco
import numpy as np
import pandas as pd

from check_arm_contact import group_of
from peginhole import config as C
from peginhole import env as E
from peginhole.expert import rollout

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=C.OUTPUTS / "datasets/peg_in_hole")
ap.add_argument("--collected", action="store_true")
ap.add_argument("--commit", default="4111981", help="commit whose robot model was used for the collection")
a = ap.parse_args()
if a.collected:
    xml = ROOT / "assets/_collected.xml"  # next to the meshes it refers to
    xml.write_text(subprocess.check_output(["git", "show", f"{a.commit}:assets/a0912_2f85.xml"], cwd=ROOT, text=True))
    C.ROBOT_XML = xml
    C.CONTACT_SOLREF, C.CONTACT_SOLIMP = [.02, 1.], [.9, .95, .001, .5, 2.]
df = pd.concat([pd.read_parquet(f) for f in sorted((a.root / "data").rglob("*.parquet"))])
info_c = json.loads((a.root / "collection_stats.json").read_text())
seeds, noise = info_c["episode_seeds"], info_c.get("noise", False)
env = E.PegInHoleEnv(render=False)
if a.collected:
    xml.unlink()
m, d = env.m, env.d
name = lambda g: m.body(m.geom_bodyid[g]).name
count, depth, eps, log = defaultdict(int), defaultdict(float), defaultdict(set), {"steps": 0}
real_step = mujoco.mj_step


def step(mm, dd):
    real_step(mm, dd)
    log["steps"] += 1
    for c in dd.contact[:dd.ncon]:
        g1, g2 = c.geom1, c.geom2
        k1, k2 = group_of(m, g1), group_of(m, g2)
        if k1 and not k2:
            g1, g2, k1, k2 = g2, g1, k2, k1
        if not k2:
            continue
        other = "self" if k1 else "table" if m.geom(g1).name == "table" else "hole" if name(g1) == "hole" else name(g1)
        if other == "peg" or (other == "self" and k1 == k2 == "gripper"):
            continue
        key = f"{'gripper' if k2 == 'gripper' else 'arm'}-{other}"
        count[key] += 1
        depth[key] = max(depth[key], -c.dist * 1000)
        eps[key].add(ep)


E.mujoco.mj_step = step
ok, err = 0, 0.0
for ep, s in enumerate(seeds):
    g = df[df.episode_index == ep].sort_values("frame_index")
    act, st = np.stack(g.action), np.stack(g["observation.state"])
    if noise:
        got = []
        info, _ = rollout(env, s, lambda obs, act_t, i, ph: got.append((obs["observation.state"], act_t)), True)
        err = max(err, np.abs(np.stack([x for x, _ in got]) - st).max(), np.abs(np.stack([y for _, y in got]) - act).max())
    else:
        env.reset(s)
        for t in range(len(act)):
            err = max(err, np.abs(env.state() - st[t]).max())
            _, info = env.step(act[t])
    ok += info["success"]
print(f"model: {'as collected' if a.collected else 'current'}; {len(seeds)} episodes, {log['steps']} physics steps, "
      f"success {ok}/{len(seeds)}, max |state - stored| {err:.6f}")
res = {}
for k in ("arm-table", "arm-hole", "gripper-table", "gripper-hole", "arm-self", *sorted(set(count) - {"arm-table", "arm-hole", "gripper-table", "gripper-hole", "arm-self"})):
    res[k] = {"contacts": count[k], "episodes": len(eps[k]), "max_depth_mm": round(depth[k], 3)}
    print(f"  {k:15s} {res[k]}")
(C.OUTPUTS / f"dataset_contacts_{'collected' if a.collected else 'current'}{'_noise' if noise else ''}.json").write_text(json.dumps(
    {"episodes": len(seeds), "success": int(ok), "max_state_diff": float(err), "contacts": res}, indent=1))
