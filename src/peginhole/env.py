"""Peg-in-hole environment. Action/state: 6 joint angles [rad] + gripper (0 = open, 1 = closed)."""
import atexit

from . import gl  # noqa: F401  (must precede mujoco)

import mujoco
import numpy as np

from . import config as C
from .ik import ARM_JOINTS


def build_model() -> mujoco.MjModel:
    s = mujoco.MjSpec.from_file(str(C.ROBOT_XML))
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER

    peg = s.worldbody.add_body(name="peg", pos=[*C.PEG_CENTER, C.PEG_HEIGHT / 2])
    peg.add_freejoint(name="peg")
    peg.add_geom(name="peg", type=cyl, size=[C.PEG_RADIUS, C.PEG_HEIGHT / 2, 0], mass=C.PEG_MASS,
                 friction=[0.6, 0.005, 0.0001], condim=4, rgba=[0.90, 0.25, 0.10, 1])

    # The fixture is a mocap body: immovable for physics, but placeable at reset.
    hole = s.worldbody.add_body(name="hole", pos=[*C.HOLE_CENTER, 0], mocap=True)
    i, w = C.HOLE_INNER / 2, C.HOLE_WALL / 2
    o = i + 2 * w
    hz, zc = C.HOLE_DEPTH / 2, C.HOLE_BASE + C.HOLE_DEPTH / 2
    blue, dark = [0.10, 0.30, 0.75, 1], [0.05, 0.05, 0.08, 1]
    fr = [0.3, 0.005, 0.0001]
    hole.add_geom(name="hole_base", type=box, size=[o, o, C.HOLE_BASE / 2], pos=[0, 0, C.HOLE_BASE / 2],
                  rgba=dark, friction=fr)
    hole.add_geom(name="hole_px", type=box, size=[w, o, hz], pos=[i + w, 0, zc], rgba=blue, friction=fr)
    hole.add_geom(name="hole_nx", type=box, size=[w, o, hz], pos=[-i - w, 0, zc], rgba=blue, friction=fr)
    hole.add_geom(name="hole_py", type=box, size=[i, w, hz], pos=[0, i + w, zc], rgba=blue, friction=fr)
    hole.add_geom(name="hole_ny", type=box, size=[i, w, hz], pos=[0, -i - w, zc], rgba=blue, friction=fr)
    for g in [*peg.geoms, *hole.geoms]:
        g.solref, g.solimp = C.CONTACT_SOLREF, C.CONTACT_SOLIMP
    return s.compile()


class PegInHoleEnv:
    def __init__(self, render=True, region_scale=1.0):
        self.m = build_model()
        assert abs(self.m.opt.timestep - C.SIM_DT) < 1e-12
        self.d = mujoco.MjData(self.m)
        self.region_scale = region_scale
        m = self.m
        self.qadr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.vadr = np.array([m.joint(n).dofadr[0] for n in ARM_JOINTS])
        self.grip_adr = [m.joint(f"g_{s}_driver_joint").qposadr[0] for s in ("left", "right")]
        self.grip_range = m.joint("g_left_driver_joint").range[1]
        self.peg_qadr = m.joint("peg").qposadr[0]
        self.peg_bid, self.hole_bid = m.body("peg").id, m.body("hole").id
        self.peg_gid = m.geom("peg").id
        self.hole_gids = {g for g in range(m.ngeom) if m.geom(g).name.startswith("hole_")}
        self.wall_gids = self.hole_gids - {m.geom("hole_base").id}
        self.hole_mocap = m.body("hole").mocapid[0]
        self.tcp_sid = m.site("g_tcp").id
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        grip = {b for b in range(m.nbody) if m.body(b).name.startswith("g_")}
        self.side = {}  # geom id -> finger side
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b in grip:
                n = m.body(b).name
                self.side[g] = "left" if "left" in n else "right" if "right" in n else "palm"
        self.renderer = mujoco.Renderer(m, C.IMG_H, C.IMG_W) if render else None
        atexit.register(self.close)
        self.t = 0

    # ---- reset / step ----------------------------------------------------------------------------
    def sample_layout(self, rng):
        half = C.REGION_SIZE / 2 * self.region_scale
        while True:
            peg = C.PEG_CENTER + rng.uniform(-half, half, 2)
            hole = C.HOLE_CENTER + rng.uniform(-half, half, 2)
            if np.linalg.norm(peg - hole) >= C.MIN_PEG_HOLE_DIST:
                return peg, hole

    def reset(self, seed: int):
        rng = np.random.default_rng(seed)
        peg, hole = self.sample_layout(rng)
        q = C.HOME_Q + rng.uniform(-C.HOME_NOISE, C.HOME_NOISE, 6)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = q
        self.d.ctrl[:6] = q
        self.d.ctrl[6] = self.ctrl_lo[6]
        self.d.mocap_pos[self.hole_mocap] = [*hole, 0]
        self.set_peg([*peg, C.PEG_HEIGHT / 2])
        self.t = 0
        for _ in range(50):  # let the peg and finger linkage settle (0.1 s, not counted as task time)
            mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        return self.obs()

    def set_peg(self, pos, quat=(1, 0, 0, 0)):
        a = self.peg_qadr
        self.d.qpos[a:a + 3], self.d.qpos[a + 3:a + 7] = pos, quat
        self.d.qvel[self.m.joint("peg").dofadr[0]:][:6] = 0

    def step(self, action):
        a = np.asarray(action, float)
        ctrl = np.r_[a[:6], np.clip(a[6], 0, 1) * self.ctrl_hi[6]]
        self.d.ctrl[:] = np.clip(ctrl, self.ctrl_lo, self.ctrl_hi)
        for _ in range(C.SUBSTEPS):
            mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        self.t += 1
        return self.obs(), self.info()

    # ---- observation -----------------------------------------------------------------------------
    def state(self):
        g = np.mean(self.d.qpos[self.grip_adr]) / self.grip_range
        return np.r_[self.d.qpos[self.qadr], np.clip(g, 0, 1)].astype(np.float32)

    def render(self, camera):
        camera = {"wrist": "g_wrist"}.get(camera, camera)  # attach() prefixed the gripper elements
        self.renderer.update_scene(self.d, camera=camera)
        return self.renderer.render().copy()

    def obs(self):
        o = {"observation.state": self.state()}
        if self.renderer:
            for c in C.CAMERAS:
                o[f"observation.images.{c}"] = self.render(c)
        return o

    # ---- task state ------------------------------------------------------------------------------
    @property
    def tcp(self):
        return self.d.site_xpos[self.tcp_sid].copy()

    @property
    def peg_pos(self):
        return self.d.xpos[self.peg_bid].copy()

    @property
    def peg_axis(self):
        return self.d.xmat[self.peg_bid].reshape(3, 3)[:, 2].copy()

    @property
    def hole_pos(self):
        """Centre of the hole opening."""
        return self.d.xpos[self.hole_bid] + [0, 0, C.HOLE_TOP_Z]

    def peg_contacts(self):
        out = set()
        for c in self.d.contact[:self.d.ncon]:
            if self.peg_gid in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.peg_gid else c.geom1
                if other in self.side:
                    out.add(self.side[other])
        return out

    def wall_penetration(self):
        """Deepest peg/hole-wall overlap right now [m]."""
        return max([-c.dist for c in self.d.contact[:self.d.ncon]
                    if self.peg_gid in (c.geom1, c.geom2) and self.wall_gids & {c.geom1, c.geom2}], default=0.0)

    def info(self):
        peg, ax, hole = self.peg_pos, self.peg_axis, self.hole_pos
        # lowest point of the (possibly tilted) cylinder
        tilt = np.arccos(np.clip(abs(ax[2]), 0, 1))
        bottom = peg[2] - abs(ax[2]) * C.PEG_HEIGHT / 2 - np.sin(tilt) * C.PEG_RADIUS
        xy = float(np.linalg.norm(peg[:2] - hole[:2]))
        touch = self.peg_contacts()
        grip = float(self.state()[6])
        crit = {
            "xy": xy <= C.SUCCESS_XY,
            "depth": hole[2] - bottom >= C.SUCCESS_DEPTH,
            "tilt": np.rad2deg(tilt) <= C.SUCCESS_TILT_DEG,
            "released": grip < C.SUCCESS_GRIPPER_OPEN and not touch,
            "time": self.t <= C.MAX_STEPS,
        }
        return {
            "success": all(crit.values()), "criteria": crit, "t": self.t,
            "peg_pos": peg, "peg_tilt_deg": float(np.rad2deg(tilt)), "hole_pos": hole,
            "xy_dist": xy, "depth": float(hole[2] - bottom), "peg_bottom_z": float(bottom),
            "grasped": {"left", "right"} <= touch, "touch": bool(touch), "wall_pen": float(self.wall_penetration()), "gripper": grip, "tcp": self.tcp,
        }

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None
