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

sys.path.insert(0, str(ROOT / "scripts"))
import check_arm_contact as AC  # noqa: E402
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


# ---- a. joint sweep, full physics: mj_step + position actuators, contacts ON -----------------------
# a1: every joint over its whole range from a pose in which the sweep touches nothing (tracking, limits).
RANGES = np.array([m.jnt_range[m.joint(n).id] for n in ARM_JOINTS])


def ncon_arm(d):
    return any(AC.group_of(m, g) for c in d.contact[:d.ncon] for g in (c.geom1, c.geom2))


def sweep_span(j, q, n=145):
    """Largest contact-free interval of joint j around q[j] (geometry only, used to choose the test pose)."""
    d, grid = mujoco.MjData(m), np.linspace(*RANGES[j], n)
    free = []
    for v in grid:
        d.qpos[qadr] = q; d.qpos[qadr[j]] = v
        mujoco.mj_forward(m, d)
        free.append(not ncon_arm(d))
    i = int(np.abs(grid - q[j]).argmin())
    if not free[i]:
        return 0, 0
    a = b = i
    while a > 0 and free[a - 1]: a -= 1
    while b < n - 1 and free[b + 1]: b += 1
    return grid[a], grid[b]


rng = np.random.default_rng(0)
touched = []
static, moving, over, spans, contact_off_limits = [], [], [], [], []
for j, name in enumerate(ARM_JOINTS):
    best = (-1, None, None)
    for k in range(400):
        q = np.zeros(6) if k == 0 else rng.uniform(np.maximum(RANGES[:, 0], -2.6), np.minimum(RANGES[:, 1], 2.6))
        s0, s1 = sweep_span(j, q, 49)
        if s1 - s0 > best[0]:
            s0, s1 = sweep_span(j, q)
            if s1 - s0 > best[0]:
                best = (s1 - s0, q, (s0, s1))
        if best[0] >= np.ptp(RANGES[j]) - 1e-6:
            break
    _, qt, (jl, jh) = best
    full = jh - jl >= np.ptp(RANGES[j]) - 1e-6
    if not full:  # stay clear of the obstacle that ends the free interval
        jl, jh = (jl if jl == RANGES[j, 0] else jl + .05), (jh if jh == RANGES[j, 1] else jh - .05)
    spans.append((jh - jl) / np.ptp(RANGES[j]))
    q0 = qt.copy(); q0[j] = jl
    d = reset(m, q0)
    run(m, d, .5)
    err_m, st, hit = [0.0], 0.0, [False]
    stops = np.linspace(jl, jh, 5)
    for p0, p1 in zip(stops[:-1], stops[1:]):  # drive at 1.5 rad/s, then dwell 1 s and read the error
        T = (p1 - p0) / 1.5

        def ctrl(t):
            d.ctrl[j] = p0 + (p1 - p0) * t / T

        def each():
            err_m[0] = max(err_m[0], np.abs(d.qpos[qadr] - d.ctrl[:6]).max())
            hit[0] |= ncon_arm(d)
        run(m, d, T, ctrl, rec, f"a1. {name} {np.rad2deg(jl):.0f}..{np.rad2deg(jh):.0f} deg, contacts on (6x)", each, speed=6)
        d.ctrl[j] = p1
        run(m, d, 1.0)
        st = max(st, np.abs(d.qpos[qadr] - d.ctrl[:6]).max())
    moving.append(err_m[0])
    touched.append(hit[0])
    static.append(st)
    # out-of-range command, actuator clamp on, then clamp off so only the joint limit can stop it
    ov = []
    for clamp in (1, 0):
        m.actuator_ctrllimited[j] = clamp
        for lim, sgn in ((RANGES[j, 0], -1), (RANGES[j, 1], 1)):
            if lim not in (jl, jh):
                continue  # this end of the range is blocked by the table in every sampled pose
            q0 = qt.copy(); q0[j] = lim - sgn * .1
            d = reset(m, q0)
            d.ctrl[j] = lim + sgn * .3
            mx = [-9.0]

            def each2():
                mx[0] = max(mx[0], sgn * (d.qpos[qadr[j]] - lim))
            run(m, d, 1.5, each=each2)
            ov.append(mx[0])
    m.actuator_ctrllimited[j] = 1
    untested = [(lim, sgn) for lim, sgn in ((RANGES[j, 0], -1), (RANGES[j, 1], 1)) if lim not in (jl, jh)]
    mc = load()  # limits the arm cannot physically reach (table / self collision): contacts off, last 0.1 rad only
    mc.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    mc.actuator_ctrllimited[j] = 0
    for lim, sgn in untested:
        q0 = qt.copy(); q0[j] = lim - sgn * .1
        d = reset(mc, q0)
        d.ctrl[j] = lim + sgn * .3
        mx = [-9.0]
        run(mc, d, 1.5, each=lambda: mx.__setitem__(0, max(mx[0], sgn * (d.qpos[qadr[j]] - lim))))
        ov.append(mx[0])
    over.append(max(ov))
    contact_off_limits += [f"{name}{'+' if sgn > 0 else '-'}" for _, sgn in untested]
    print(f"   {name}: {spans[-1]:.0%} of range  moving err {moving[-1]:.4f}  static err {st:.5f}  past-limit {over[-1]:+.4f} rad"
          f"  free {np.rad2deg(jl):.0f}..{np.rad2deg(jh):.0f} deg  touched {hit[0]}", flush=True)
report("a_sweep", max(static) < LIM_TRACK and max(over) < LIM_OVERSHOOT and not any(touched),
       f"contacts on, contact-free part of each range ({', '.join(f'J{i + 1} {x:.0%}' for i, x in enumerate(spans))}); static err max {max(static):.5f} rad, "
       f"moving err max {max(moving):.4f} rad @1.5 rad/s, past limit max {max(over):+.4f} rad "
       f"(limits blocked by table/self collision, checked with contacts off: {', '.join(contact_off_limits)})")

# a2: sweeps that run into the table. The table has to stop the arm.
probe, stops_log = AC.Probe(m), []
D = np.deg2rad
CASES = [("home", HOME, j, sg) for j in range(6) for sg in (-1, 1)] + [
    ("stretched", D([0, 45, 40, 0, 0, 0]), 1, 1), ("stretched", D([0, 45, 40, 0, 0, 0]), 2, 1),
    ("elbow low", D([0, 60, -40, 0, 0, 0]), 1, 1), ("wrist", D([0, 45, 70, 0, -20, 0]), 4, 1)]
for pose, qs, j, sgn in CASES:
    name = ARM_JOINTS[j]
    d = reset(m, qs)
    if ncon_arm(d):
        raise RuntimeError(f"start pose '{pose}' already in contact")
    tgt, held, worst, who = qs[j], 0.0, 0.0, set()
    end, step = np.clip(qs[j] + sgn * np.pi, *RANGES[j]), 1.0 * m.opt.timestep  # 1 rad/s
    first, k = 0, 0
    while k < int(6 / m.opt.timestep):
        if not first or held < .3:  # keep commanding 0.3 rad beyond the first table contact
            tgt = tgt + sgn * step if sgn * (end - tgt) > step else end
            held += step if first else 0
        elif k - first > int(1.5 / m.opt.timestep):
            break
        d.ctrl[j] = tgt
        mujoco.mj_step(m, d)
        con = probe.table_contacts(d)
        if con and not first:
            first, q_hit = k + 1, d.qpos[qadr[j]]
        for w, pen, _ in con:
            who.add(w); worst = max(worst, pen)
        if k % 5 == 0:  # every link, whether or not MuJoCo reports a contact
            worst = max([worst] + [probe.depth_in_table(d, w) for w in AC.ARM[1:] + ["gripper"]])
        if k % 40 == 0:
            rec.frame(m, d, f"a2. {pose}: {name} {'+' if sgn > 0 else '-'} (2x)"
                      + (f"  STOPPED BY TABLE: {', '.join(sorted(who))}" if first else ""))
        if not first and tgt == end and abs(d.qpos[qadr[j]] - end) < .01:
            break
        k += 1
    log = {"pose": pose, "joint": name, "dir": sgn, "links": sorted(who), "pen_mm": worst}
    if first:
        log.update(commanded_rad=float(abs(tgt - q_hit)), moved_rad=float(sgn * (d.qpos[qadr[j]] - q_hit)),
                   final_torque_frac=float((np.abs(d.qfrc_actuator[vadr]) / m.jnt_actfrcrange[[m.joint(n).id for n in ARM_JOINTS], 1]).max()))
        print(f"   {pose} {name} {sgn:+d}: table contact {sorted(who)}, max penetration {worst:.2f} mm, commanded "
              f"{log['commanded_rad']:.2f} rad past contact, moved {log['moved_rad']:+.3f} rad, torque/limit {log['final_torque_frac']:.2f}", flush=True)
    stops_log.append(log)
hits = [x for x in stops_log if x["links"]]
report("a_table_stop", len(hits) >= 3 and max(x["pen_mm"] for x in stops_log) < LIM_PEN,
       f"{len(hits)} of {len(CASES)} sweeps reach the table, max penetration over all sweeps "
       f"{max(x['pen_mm'] for x in stops_log):.2f} mm")
results["a_table_stop"]["sweeps"] = stops_log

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

arm = AC.run_all(m)
reach = [o for o in arm.values() if o["reachable"]]
report("d_arm_contact", AC.passed(arm), f"{len(reach)} links pushed into the table, max penetration "
       f"{max(max(o['pen_mm'], o['vertex_mm']) for o in reach):.2f} mm (command about 50 mm below)")
results["d_arm_contact"]["links"] = arm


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
