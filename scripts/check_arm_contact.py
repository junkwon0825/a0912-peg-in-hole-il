"""Can the table stop every arm link? (Gate 1 d, arm part)

1. prints contype/conaffinity of each link's collision geoms against the table
2. pushes each link into the table with the position actuators (mj_step, contacts on) and measures
   contact, force and penetration. Penetration is measured twice: MuJoCo contact distance, and
   independently from the collision mesh vertices that end up inside the table box.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from peginhole.ik import ARM_JOINTS

LIM_PEN = 2.0  # mm, same limit as the fingertip check of Gate 1 d
PUSH = 0.05  # m, commanded depth below the table top
ARM = ["base_link"] + [f"link_{i}" for i in range(1, 7)]


def group_of(m, g):
    n = m.body(m.geom_bodyid[g]).name
    return n if n in ARM else "gripper" if n.startswith("g_") else None


def collision_geoms(m):
    out = {k: [] for k in ARM + ["gripper"]}
    for g in range(m.ngeom):
        k = group_of(m, g)
        if k and (m.geom_contype[g] or m.geom_conaffinity[g]):
            out[k].append(g)
    return out


def local_points(m, g):
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        return v[ConvexHull(v).vertices]  # MuJoCo collides the convex hull of a mesh
    return np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * m.geom_size[g]


class Probe:
    def __init__(self, m):
        self.m, self.geoms = m, collision_geoms(m)
        self.pts = {g: local_points(m, g) for gs in self.geoms.values() for g in gs}
        self.tab = m.geom("table").id
        self.qadr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.vadr = np.array([m.joint(n).dofadr[0] for n in ARM_JOINTS])
        c, s = m.geom_pos[self.tab], m.geom_size[self.tab]
        self.lo, self.hi = c - s, c + s

    def world(self, d, g):
        return self.pts[g] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]

    def lowest(self, d, link):
        P = np.concatenate([self.world(d, g) for g in self.geoms[link]])
        return P[P[:, 2].argmin()]

    def depth_in_table(self, d, link):
        """Deepest vertex inside the table box [mm]."""
        P = np.concatenate([self.world(d, g) for g in self.geoms[link]])
        inside = np.minimum(P - self.lo, self.hi - P).min(1)
        return max(0.0, float(inside.max())) * 1000

    def table_contacts(self, d):
        """[(link, penetration mm, normal force N)]"""
        out, f = [], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self.tab in (c.geom1, c.geom2):
                k = group_of(self.m, c.geom2 if c.geom1 == self.tab else c.geom1)
                if k:
                    mujoco.mj_contactForce(self.m, d, i, f)
                    out.append((k, -c.dist * 1000, f[0]))
        return out


def print_table(m):
    t = m.geom("table").id
    ct, ca = int(m.geom_contype[t]), int(m.geom_conaffinity[t])
    print(f"table: contype {ct} conaffinity {ca}, contact disabled globally: "
          f"{bool(m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT)}")
    print("| link | collision geoms | contype/conaffinity | collides with table |\n|---|---|---|---|")
    rows = {}
    for k, gs in collision_geoms(m).items():
        pairs = sorted({(int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in gs})
        ok = bool(gs) and all((a & ca) or (ct & b) for a, b in pairs)
        static = k == "base_link"
        kinds = sorted({mujoco.mjtGeom(m.geom_type[g]).name[7:].lower() for g in gs})
        rows[k] = {"n": len(gs), "kinds": kinds, "masks": pairs, "enabled": ok and not static}
        print(f"| {k} | {len(gs)} ({', '.join(kinds)}) | {', '.join(f'{a}/{b}' for a, b in pairs)} | "
              f"{'no (both bodies are static)' if static else 'yes' if ok else 'NO'} |")
    return rows


def find_pose(p, link, rng, tries=60000, margin=.03):
    """Contact-free pose where `link` is the lowest part (by `margin`), 10-40 mm above the table."""
    m, d = p.m, mujoco.MjData(p.m)
    r = np.array([m.jnt_range[m.joint(n).id] for n in ARM_JOINTS])
    r[0] = [-.5, .5]  # towards the table
    r[[3, 5]] = np.clip(r[[3, 5]], -np.pi, np.pi)
    low = np.inf
    for _ in range(tries):
        d.qpos[p.qadr] = rng.uniform(r[:, 0], r[:, 1])
        mujoco.mj_kinematics(m, d)
        x = p.lowest(d, link)
        if not (p.lo[0] + .03 < x[0] < p.hi[0] - .03 and abs(x[1]) < p.hi[1] - .03):
            continue
        low = min(low, x[2])
        if not .010 < x[2] < .040:
            continue
        if any(p.lowest(d, k)[2] < x[2] + margin for k in ARM[2:] + ["gripper"] if k != link and p.geoms[k]):
            continue
        mujoco.mj_forward(m, d)
        if d.ncon == 0 or not any(group_of(m, g) for c in d.contact[:d.ncon] for g in (c.geom1, c.geom2)):
            return d.qpos[p.qadr].copy(), low
    return None, low


def push(p, link, q0, on_step=None):
    m, d = p.m, mujoco.MjData(p.m)
    d.qpos[p.qadr] = q0
    d.ctrl[:6] = q0
    mujoco.mj_forward(m, d)
    h0 = p.lowest(d, link)[2]
    kin = mujoco.MjData(m)
    kin.qpos[:] = d.qpos
    r = np.array([m.jnt_range[m.joint(n).id] for n in ARM_JOINTS])
    bid, J = m.body(link if link != "gripper" else "g_base").id, np.zeros((3, m.nv))
    res = {"contact": False, "pen_mm": 0.0, "vertex_mm": 0.0, "force_N": 0.0, "others": set()}
    n_ramp = int((h0 + PUSH) / .1 / m.opt.timestep)  # 0.1 m/s
    step = (h0 + PUSH) / n_ramp
    for k in range(n_ramp + int(1.0 / m.opt.timestep)):
        if k < n_ramp:  # command the link straight down, ignoring the table
            mujoco.mj_kinematics(m, kin); mujoco.mj_comPos(m, kin)
            mujoco.mj_jac(m, kin, J, None, p.lowest(kin, link), bid)
            Ja = J[2:3, p.vadr]
            dq = (Ja.T @ np.linalg.solve(Ja @ Ja.T + 1e-4, [[-step]])).ravel()
            kin.qpos[p.qadr] = np.clip(kin.qpos[p.qadr] + dq, r[:, 0], r[:, 1])
            d.ctrl[:6] = kin.qpos[p.qadr]
        mujoco.mj_step(m, d)
        tot = 0
        for who, pen, f in p.table_contacts(d):
            if who == link:
                res["contact"] = True
                res["pen_mm"] = max(res["pen_mm"], pen)
                tot += f
            else:
                res["others"].add(who)
        res["force_N"] = max(res["force_N"], tot)
        if k % 5 == 0:
            res["vertex_mm"] = max(res["vertex_mm"], p.depth_in_table(d, link))
        if on_step:
            on_step(d, k)
    mujoco.mj_kinematics(m, kin)
    res["command_mm"] = -p.lowest(kin, link)[2] * 1000
    res["others"] = sorted(res["others"])
    jid = [m.joint(n).id for n in ARM_JOINTS]  # qfrc_actuator is after the joint torque limit
    res["torque_frac"] = float((np.abs(d.qfrc_actuator[p.vadr]) / m.jnt_actfrcrange[jid, 1]).max())
    return res


def isolate(link):
    """Same model, but only `link` collides with the table (for links always shielded by a neighbour)."""
    s = mujoco.MjSpec.from_file(str(ROOT / "assets/a0912_2f85.xml"))
    for pr in list(s.pairs):
        if not pr.geomname2.startswith(link + "_"):
            s.delete(pr)
    for b in s.bodies:
        if b.name in ARM + ["g_base"] or b.name.startswith("g_"):
            for g in b.geoms:
                if b.name != link:
                    g.contype = g.conaffinity = 0
    return s.compile()


def run_all(m, n_poses=5, seed=0):
    p, rng, out = Probe(m), np.random.default_rng(seed), {}
    for link in ARM[1:] + ["gripper"]:
        R, low = [], np.inf
        for _ in range(n_poses):
            for margin in (.03, .01, .002):  # neighbouring links are nearly as low for some links
                q, l = find_pose(p, link, rng, 60000, margin)
                low = min(low, l)
                if q is not None:
                    break
            if q is None:
                break
            R.append(push(p, link, q))
        iso = not R and link == "link_6"
        if iso:
            mi = isolate(link)
            pi = Probe(mi)
            while len(R) < n_poses:
                R.append(push(pi, link, find_pose(pi, link, rng, 60000)[0]))
        if not R:
            out[link] = {"reachable": False, "lowest_mm": None if low == np.inf else low * 1000}
            print(f"{link:9s} no pose found with this link lowest; lowest point sampled above the table: "
                  f"{'never above the table' if low == np.inf else f'{low * 1000:.0f} mm'}", flush=True)
            continue
        out[link] = {"reachable": True, "isolated": iso, "poses": len(R), "contact": sum(r["contact"] for r in R),
                     **{k: max(r[k] for r in R) for k in ("pen_mm", "vertex_mm", "force_N", "torque_frac")},
                     "command_mm": min(r["command_mm"] for r in R), "others": sorted({x for r in R for x in r["others"]})}
        o = out[link]
        print(f"{link:9s} contact {o['contact']}/{o['poses']}  max penetration {o['pen_mm']:.2f} mm "
              f"(vertices {o['vertex_mm']:.2f})  commanded {o['command_mm']:.0f} mm below  max force {o['force_N']:.0f} N  "
              f"joint torque/limit {o['torque_frac']:.2f}  other links touching {o['others']}"
              + ("  [other links' collisions removed: a neighbour always touches first]" if iso else ""), flush=True)
    return out


def passed(out):
    r = [o for o in out.values() if o["reachable"]]
    return bool(r) and all(o["contact"] == o["poses"] and max(o["pen_mm"], o["vertex_mm"]) < LIM_PEN for o in r)


if __name__ == "__main__":
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/a0912_2f85.xml"))
    rows = print_table(m)
    out = run_all(m)
    print("ARM CONTACT:", "PASS" if passed(out) else "FAIL", f"(limit {LIM_PEN} mm)")
    f = ROOT / "outputs/arm_contact.json"
    f.write_text(json.dumps({"masks": rows, "push": out}, indent=1))
