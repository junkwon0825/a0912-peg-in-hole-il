"""Gate 1: numeric checks a-e of the assembled robot. Writes outputs/videos/robot_verify.mp4."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from peginhole.ik import ARM_JOINTS, DLSIK, down_rotation

XML = ROOT / "assets/a0912_2f85.xml"
VIDEO = ROOT / "outputs/videos/robot_verify.mp4"
YAW = np.pi
# Pass criteria, fixed before running.
LIM_TRACK = 0.02      # rad, static tracking error at each sweep pose
LIM_OVERSHOOT = 0.02  # rad, travel past the joint limit under an out-of-range command
LIM_DRIFT = 0.01      # rad, 5 s hold
LIM_STROKE = (80.0, 90.0)  # mm, nominal 85
LIM_PEN = 2.0         # mm, fingertip/table penetration
LIM_SLIP = 5.0        # mm, box motion relative to TCP during a 3 s hold

results = {}
FPS = 25


class Rec:
    def __init__(self, m):
        self.r = mujoco.Renderer(m, 480, 640)
        self.w = imageio.get_writer(VIDEO, fps=FPS, codec="libx264", quality=7, macro_block_size=8)

    def frame(self, m, d, text, cam="overview"):
        self.r.update_scene(d, camera=cam)
        img = self.r.render().copy()
        cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2, cv2.LINE_AA)
        self.w.append_data(img)


def load(extra=None):
    if extra is None:
        return mujoco.MjModel.from_xml_path(str(XML))
    s = mujoco.MjSpec.from_file(str(XML))
    extra(s)
    return s.compile()


def run(m, d, seconds, ctrl_fn=None, rec=None, text="", each=None, speed=1.0):
    n = int(round(seconds / m.opt.timestep))
    every = max(1, int(round(speed / FPS / m.opt.timestep)))
    for k in range(n):
        if ctrl_fn:
            ctrl_fn(k * m.opt.timestep)
        mujoco.mj_step(m, d)
        if each:
            each()
        if rec and k % every == 0:
            rec.frame(m, d, text)


def report(key, ok, text):
    results[key] = {"pass": bool(ok), "detail": text}
    print(f"[{'PASS' if ok else 'FAIL'}] {key}: {text}")


m = load()
ik = DLSIK(m)
HOME, ep, er = ik.solve(np.array([.45, 0, .28]), down_rotation(YAW), np.deg2rad([-5, 0, 115, 0, 65, 0]))
assert ep < 1e-4 and er < 1e-3, (ep, er)
VIDEO.parent.mkdir(parents=True, exist_ok=True)
rec = Rec(m)
qadr, vadr = ik.qadr, ik.vadr
lo, hi = m.actuator_ctrlrange[6]


def reset(m, q=HOME):
    d = mujoco.MjData(m)
    d.qpos[qadr] = q
    d.ctrl[:6] = q
    mujoco.mj_forward(m, d)
    return d


# ---- a. joint sweep (contacts off: a full +-360 deg single-joint sweep necessarily passes through
#         the table; this check is about actuators and limits, contact is checked in d/e) ----------
ma = load()
ma.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
static, moving, over = [], [], []
for j, name in enumerate(ARM_JOINTS):
    jl, jh = ma.jnt_range[ma.joint(name).id]
    q0 = HOME.copy(); q0[j] = jl
    d = reset(ma, q0)
    run(ma, d, .5)
    err_m, st = [0.0], 0.0
    stops = np.linspace(jl, jh, 5)
    for p0, p1 in zip(stops[:-1], stops[1:]):  # drive at 1.5 rad/s, then dwell 1 s and read the error
        T = (p1 - p0) / 1.5

        def ctrl(t):
            d.ctrl[j] = p0 + (p1 - p0) * t / T

        def each():
            err_m[0] = max(err_m[0], np.abs(d.qpos[qadr] - d.ctrl[:6]).max())
        run(ma, d, T, ctrl, rec, f"a. {name} sweep {np.rad2deg(jl):.0f}..{np.rad2deg(jh):.0f} deg (4x)", each, speed=4)
        d.ctrl[j] = p1
        run(ma, d, 1.0)
        st = max(st, np.abs(d.qpos[qadr] - d.ctrl[:6]).max())
    moving.append(err_m[0])
    static.append(st)
    # out-of-range command, actuator clamp on, then clamp off so only the joint limit can stop it
    ov = []
    for clamp in (1, 0):
        ma.actuator_ctrllimited[j] = clamp
        for lim, sgn in ((jl, -1), (jh, 1)):
            q0 = HOME.copy(); q0[j] = lim - sgn * .1
            d = reset(ma, q0)
            d.ctrl[j] = lim + sgn * .3
            mx = [-9.0]

            def each2():
                mx[0] = max(mx[0], sgn * (d.qpos[qadr[j]] - lim))
            run(ma, d, 1.5, each=each2)
            ov.append(mx[0])
    ma.actuator_ctrllimited[j] = 1
    over.append(ov)
    print(f"   {name}: moving err {moving[-1]:.4f}  static err {st:.5f}  past-limit clamp {max(ov[:2]):+.4f}"
          f"  no-clamp {max(ov[2:]):+.4f} rad")
report("a_sweep", max(static) < LIM_TRACK and max(map(max, over)) < LIM_OVERSHOOT,
       f"static err max {max(static):.5f} rad, moving err max {max(moving):.4f} rad @1.5 rad/s, "
       f"past limit max {max(max(o[:2]) for o in over):+.4f} (ctrl clamp) / {max(max(o[2:]) for o in over):+.4f} rad (joint limit only)")

# ---- b. home hold --------------------------------------------------------------------------------
d = reset(m)
drift = [0.0]
run(m, d, 5, rec=rec, text="b. home hold 5 s", speed=2,
    each=lambda: drift.__setitem__(0, max(drift[0], np.abs(d.qpos[qadr] - HOME).max())))
report("b_hold", drift[0] < LIM_DRIFT, f"max drift {drift[0]:.6f} rad in 5 s")


def arm_contacts(m, d):
    return [(m.geom(c.geom1).name or m.body(m.geom_bodyid[c.geom1]).name,
             m.geom(c.geom2).name or m.body(m.geom_bodyid[c.geom2]).name, round(c.dist * 1000, 2))
            for c in d.contact[:d.ncon]]


home_con = arm_contacts(m, d)

# ---- c. gripper stroke ----------------------------------------------------------------------------
PADS = [[m.geom(f"g_{s}_pad{i}").id for i in (1, 2)] for s in ("left", "right")]


def gap(m, d):
    l, r = (d.geom_xpos[p].mean(0) for p in PADS)
    ax = d.geom_xmat[PADS[0][0]].reshape(3, 3)[:, 1]
    return abs((l - r) @ ax) * 1000 - 2 * m.geom_size[PADS[0][0]][1] * 1000


d.ctrl[6] = lo
run(m, d, 1, rec=rec, text="c. gripper open")
g_open = gap(m, d)
d.ctrl[6] = hi
run(m, d, 1.5, rec=rec, text="c. gripper close")
g_close = gap(m, d)
d.ctrl[6] = lo
run(m, d, 1.0, rec=rec, text="c. gripper open")
g_re = gap(m, d)
report("c_gripper", LIM_STROKE[0] < g_open < LIM_STROKE[1] and g_close < 2 and abs(g_re - g_open) < 1,
       f"gap open {g_open:.1f} mm (nominal 85), closed {g_close:.1f} mm, reopened {g_re:.1f} mm, ctrlrange [{lo:g}, {hi:g}]")

# ---- d. press on the table ------------------------------------------------------------------------
d = reset(m)


def lowest_tip(m, d):
    """Lowest corner of the pad boxes [m]."""
    return min(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g] for p in PADS for g in p)


run(m, d, .5)
tip_off = d.site_xpos[m.site("g_tcp").id][2] - lowest_tip(m, d)  # open fingers, TCP height above the tips
pen = [0.0]
tab = m.geom("table").id
q = HOME.copy()
tz = [.28]


def press(t):
    z = max(-0.005 + tip_off, .28 - .1 * t)  # ends with the fingertips commanded 5 mm below the table
    if abs(z - tz[0]) > 1e-6 and int(round(t / m.opt.timestep)) % 25 == 0:
        d.ctrl[:6] = ik.solve(np.array([.5, 0, z]), down_rotation(YAW), d.ctrl[:6])[0]
        tz[0] = z


def each_d():
    for c in d.contact[:d.ncon]:
        if tab in (c.geom1, c.geom2):
            pen[0] = max(pen[0], -c.dist * 1000)


run(m, d, 3.5, press, rec, "d. press fingertips on table", each_d)
touched = any(tab in (c.geom1, c.geom2) for c in d.contact[:d.ncon])
report("d_contact", touched and pen[0] < LIM_PEN and not home_con,
       f"max penetration {pen[0]:.2f} mm (command 5 mm below table), home contacts {home_con}")


# ---- e. pick a 40 mm box ---------------------------------------------------------------------------
def add_box(s):
    b = s.worldbody.add_body(name="box", pos=[.5, .1, .02])
    b.add_freejoint()
    b.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.02] * 3, mass=.1, rgba=[.9, .35, .15, 1])


me = load(add_box)
rec.r.close(); rec.r = mujoco.Renderer(me, 480, 640)
d = reset(me)
bid, sid = me.body("box").id, me.site("g_tcp").id


def move(p0, p1, T, text):
    p0, p1 = np.array(p0), np.array(p1)
    for k in range(int(T * 20)):
        a = (k + 1) / (T * 20)
        d.ctrl[:6] = ik.solve(p0 + (p1 - p0) * a, down_rotation(YAW), d.ctrl[:6])[0]
        run(me, d, .05, rec=None)
        rec.frame(me, d, text)


move([.45, 0, .28], [.5, .1, .12], 1.5, "e. approach")
move([.5, .1, .12], [.5, .1, .022], 1, "e. descend")
d.ctrl[6] = hi
run(me, d, 1, rec=rec, text="e. grasp")
z0 = d.xpos[bid][2]
move([.5, .1, .022], [.5, .1, .122], 1, "e. lift 10 cm")
run(me, d, .3, rec=rec, text="e. settle")
rel0 = d.xpos[bid] - d.site_xpos[sid]
lift = (d.xpos[bid][2] - z0) * 1000
slip = [0.0]
run(me, d, 3, rec=rec, text="e. hold 3 s",
    each=lambda: slip.__setitem__(0, max(slip[0], np.linalg.norm(d.xpos[bid] - d.site_xpos[sid] - rel0) * 1000)))
held = d.xpos[bid][2] > .10
report("e_pick", held and slip[0] < LIM_SLIP and lift > 90,
       f"lifted {lift:.1f} mm, slip during 3 s hold {slip[0]:.2f} mm, final box height {d.xpos[bid][2] * 1000:.1f} mm")
rec.w.close()

print("home q", HOME.round(4).tolist())
(ROOT / "outputs/robot_verify.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
ok = all(r["pass"] for r in results.values())
print("GATE 1:", "PASS" if ok else "FAIL", "| video", VIDEO)
sys.exit(not ok)
