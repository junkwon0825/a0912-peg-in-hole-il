"""Language-conditioned variant (VLA bonus task): a red and a blue peg, one hole; the command names the peg.

Separate from env.py on purpose: PegInHoleEnv and its results stay exactly as they were. Reuses PegInHoleEnv and
the scripted Expert unchanged by pointing the env's `peg_*` handles at the commanded peg at every reset.
Differences from the base scene: a second peg ("peg_blue"), and the fixture is grey instead of blue so that
"blue" names only one object.
"""
import mujoco
import numpy as np

from . import config as C
from . import env as base

COLORS = {"red": [0.90, 0.25, 0.10, 1], "blue": [0.15, 0.35, 0.95, 1]}
BODY = {"red": "peg", "blue": "peg_blue"}  # the red peg keeps the base name so PegInHoleEnv.__init__ works as is
TASKS = {c: f"insert the {c} peg into the hole" for c in COLORS}
MIN_PEG_PEG_DIST = 0.08  # m between the two pegs (open fingers span 85 mm along world x)
LANG_TRAIN_SEEDS = (20000, 29999)
LANG_VAL_SEED_START = 120000  # evaluation of the language task only


def build_lang_model() -> mujoco.MjModel:
    s = mujoco.MjSpec.from_file(str(C.ROBOT_XML))
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    pegs = []
    for k, (c, name) in enumerate(BODY.items()):
        p = s.worldbody.add_body(name=name, pos=[C.PEG_CENTER[0], C.PEG_CENTER[1] + 0.05 * k, C.PEG_HEIGHT / 2])
        p.add_freejoint(name=name)
        p.add_geom(name=name, type=cyl, size=[C.PEG_RADIUS, C.PEG_HEIGHT / 2, 0], mass=C.PEG_MASS,
                   friction=[0.6, 0.005, 0.0001], condim=4, rgba=COLORS[c])
        pegs.append(p)
    hole = s.worldbody.add_body(name="hole", pos=[*C.HOLE_CENTER, 0], mocap=True)
    i, w = C.HOLE_INNER / 2, C.HOLE_WALL / 2
    o = i + 2 * w
    hz, zc = C.HOLE_DEPTH / 2, C.HOLE_BASE + C.HOLE_DEPTH / 2
    grey, dark = [0.55, 0.55, 0.55, 1], [0.05, 0.05, 0.08, 1]
    fr = [0.3, 0.005, 0.0001]
    hole.add_geom(name="hole_base", type=box, size=[o, o, C.HOLE_BASE / 2], pos=[0, 0, C.HOLE_BASE / 2],
                  rgba=dark, friction=fr)
    hole.add_geom(name="hole_px", type=box, size=[w, o, hz], pos=[i + w, 0, zc], rgba=grey, friction=fr)
    hole.add_geom(name="hole_nx", type=box, size=[w, o, hz], pos=[-i - w, 0, zc], rgba=grey, friction=fr)
    hole.add_geom(name="hole_py", type=box, size=[i, w, hz], pos=[0, i + w, zc], rgba=grey, friction=fr)
    hole.add_geom(name="hole_ny", type=box, size=[i, w, hz], pos=[0, -i - w, zc], rgba=grey, friction=fr)
    for g in [*(g for p in pegs for g in p.geoms), *hole.geoms]:
        g.solref, g.solimp = C.CONTACT_SOLREF, C.CONTACT_SOLIMP
    return s.compile()


class LangPegEnv(base.PegInHoleEnv):
    def __init__(self, render=True, region_scale=1.0):
        orig = base.build_model
        base.build_model = build_lang_model  # PegInHoleEnv.__init__ looks the builder up in its module
        try:
            super().__init__(render, region_scale)
        finally:
            base.build_model = orig
        m = self.m
        self.ids = {c: (m.body(b).id, m.geom(b).id, m.joint(b).qposadr[0]) for c, b in BODY.items()}
        self.target = "red"

    def _point(self, color):
        self.peg_bid, self.peg_gid, self.peg_qadr = self.ids[color]

    def sample_layout(self, rng):
        half = C.REGION_SIZE / 2 * self.region_scale
        while True:
            a, b = (C.PEG_CENTER + rng.uniform(-half, half, 2) for _ in range(2))
            hole = C.HOLE_CENTER + rng.uniform(-half, half, 2)
            if (np.linalg.norm(a - b) >= MIN_PEG_PEG_DIST and np.linalg.norm(a - hole) >= C.MIN_PEG_HOLE_DIST
                    and np.linalg.norm(b - hole) >= C.MIN_PEG_HOLE_DIST):
                return a, b, hole

    def reset(self, seed: int, target: str = "red"):
        """Layout from the seed (independent of target); the target peg becomes env.peg_* for info()/Expert."""
        rng = np.random.default_rng([seed, 7])
        red, blue, hole = self.sample_layout(rng)
        q = C.HOME_Q + rng.uniform(-C.HOME_NOISE, C.HOME_NOISE, 6)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = q
        self.d.ctrl[:6] = q
        self.d.ctrl[6] = self.ctrl_lo[6]
        self.d.mocap_pos[self.hole_mocap] = [*hole, 0]
        for c, xy in (("red", red), ("blue", blue)):
            self._point(c)
            self.set_peg([*xy, C.PEG_HEIGHT / 2])
        self.target = target
        self._point(target)
        self.t = 0
        self.first_lifted = None
        for _ in range(50):
            mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        return self.obs()

    def peg_report(self, color):
        """Base info() computed for one peg (temporarily pointing the handles at it)."""
        keep = (self.peg_bid, self.peg_gid, self.peg_qadr)
        self._point(color)
        try:
            return super().info()
        finally:
            self.peg_bid, self.peg_gid, self.peg_qadr = keep

    def info(self):
        other = "blue" if self.target == "red" else "red"
        i, o = super().info(), self.peg_report(other)
        for c, r in ((self.target, i), (other, o)):
            if self.first_lifted is None and r["grasped"] and r["peg_bottom_z"] > 0.01:
                self.first_lifted = c
        i.update(target=self.target, first_lifted=self.first_lifted,
                 picked_target=self.first_lifted == self.target if self.first_lifted else None,
                 other_inserted=bool(o["criteria"]["xy"] and o["criteria"]["depth"]))
        return i
