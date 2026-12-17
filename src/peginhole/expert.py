"""Scripted expert: TCP waypoints -> min-jerk interpolation -> DLS IK -> absolute joint targets at 20 Hz.

Uses privileged simulator state (peg/hole pose); the learned policy only sees images and joint state.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import config as C
from .ik import DLSIK, down_rotation

GRASP_H = 0.050       # TCP height above the peg bottom (pads cover the upper half, clear of the fixture)
CLEARANCE = 0.10      # approach / lift / transfer height
PRE_INSERT = 0.005    # peg bottom above the hole top
INSERT_DEPTH = 0.025  # peg bottom below the hole top when released
DT = 1.0 / C.CONTROL_HZ

# DART-style noise: std [m] of the xy offset added to the EXECUTED action in each phase; the stored action stays
# the clean one, so every disturbed state is labelled with the motion that corrects it.
NOISE_XY = {"approach": 0.003, "descend": 0.002, "transfer": 0.003, "align": 0.005, "hover": 0.005, "insert": 0.0005}
NOISE_HOVER = (0.6, 1.4)  # s of extra disturbed hovering above the hole, range


class Expert:
    def __init__(self, env, rng=None):
        """rng: if given, disturb the executed actions (see executed())."""
        self.env, self.rng = env, rng
        self.offset = np.zeros(3)
        self.goal, self.left = np.zeros(3), 0
        self.ik = DLSIK(env.m)
        self.phase = "init"

    def _move(self, target, v_peak, grip, t_min=0.4):
        """Min-jerk TCP move; peak speed of a min-jerk profile is 1.875 * distance / T."""
        p0, R0 = self.ik.fk(self.q)
        T = max(t_min, 1.875 * np.linalg.norm(target - p0) / v_peak)
        n = int(np.ceil(T / DT))
        rot = Slerp([0, 1], Rotation.from_matrix([R0, self.R]))
        for k in range(1, n + 1):
            s = k / n
            a = s**3 * (10 - 15 * s + 6 * s * s)
            yield self._cmd(p0 + a * (target - p0), rot(a).as_matrix(), grip)

    def _cmd(self, pos, R, grip):
        self.q, ep, er = self.ik.solve(pos, R, self.q)
        if ep > 1e-3 or er > 1e-2:
            raise RuntimeError(f"IK failed at {pos}: {ep:.4f} m, {er:.4f} rad")
        return np.r_[self.q, grip].astype(np.float32)

    def executed(self, action):
        """Action actually sent to the robot: the clean one plus a smooth random TCP offset."""
        if self.rng is None:
            return action
        sd = NOISE_XY.get(self.phase, 0.0)
        if sd == 0:
            self.goal, self.left = np.zeros(3), 0
        elif self.left <= 0 or self.phase != self.noise_phase:  # new target every 0.25-0.6 s
            xy = np.clip(self.rng.normal(0, sd, 2), -2 * sd, 2 * sd)
            self.goal = np.array([*xy, abs(self.rng.normal(0, sd / 2))])  # never pushes down
            self.left = int(self.rng.integers(5, 13))
        self.noise_phase = self.phase
        self.left -= 1
        d = self.goal - self.offset
        n = np.linalg.norm(d)
        self.offset = self.offset + d * min(1.0, 0.004 / max(n, 1e-9))  # at most 4 mm per step (80 mm/s)
        if np.linalg.norm(self.offset) < 1e-6:
            return action
        p, R = self.ik.fk(action[:6])
        q, _, _ = self.ik.solve(p + self.offset, R, action[:6])
        return np.r_[q, action[6]].astype(np.float32)

    def _hold(self, seconds, grip):
        for _ in range(int(round(seconds / DT))):
            yield np.r_[self.q, grip].astype(np.float32)

    def actions(self):
        """Generator of actions; call env.step(action) between next() calls (feedback is read lazily)."""
        env = self.env
        self.q = env.d.qpos[env.qadr].copy()
        self.R = down_rotation(C.TCP_YAW)
        up = np.array([0, 0, CLEARANCE])
        peg = env.peg_pos
        grasp = np.array([peg[0], peg[1], peg[2] - C.PEG_HEIGHT / 2 + GRASP_H])

        self.phase = "approach"
        yield from self._move(grasp + up, 0.45, 0.0)
        self.phase = "descend"
        yield from self._move(grasp, 0.25, 0.0)
        self.phase = "grasp"
        yield from self._hold(0.15, 0.0)
        yield from self._hold(0.5, 1.0)
        self.phase = "lift"
        yield from self._move(grasp + up, 0.30, 1.0)

        def tcp_for(bottom_z):
            """TCP target that puts the held peg's bottom centre on the hole axis at height bottom_z."""
            bottom = env.peg_pos - env.peg_axis * np.sign(env.peg_axis[2]) * C.PEG_HEIGHT / 2
            return np.array([*env.hole_pos[:2], bottom_z]) + (env.tcp - bottom)

        top = env.hole_pos[2]
        self.phase = "transfer"
        yield from self._move(tcp_for(top + CLEARANCE), 0.45, 1.0)
        self.phase = "align"
        yield from self._move(tcp_for(top + PRE_INSERT), 0.25, 1.0)
        if self.rng is not None:
            self.phase = "hover"
            yield from self._hold(self.rng.uniform(*NOISE_HOVER), 1.0)
            self.phase = "settle"
            yield from self._hold(0.25, 1.0)
        yield from self._hold(0.15, 1.0)
        yield from self._move(tcp_for(top + PRE_INSERT), 0.05, 1.0, t_min=0.2)  # fine correction
        self.phase = "insert"
        yield from self._move(tcp_for(top - INSERT_DEPTH), 0.08, 1.0)
        yield from self._hold(0.1, 1.0)
        self.phase = "release"
        yield from self._hold(0.4, 0.0)
        self.phase = "retreat"
        p, _ = self.ik.fk(self.q)
        yield from self._move(p + up, 0.30, 0.0)
        self.phase = "done"
        yield from self._hold(0.5, 0.0)


def rollout(env, seed, on_step=None, noise=False):
    """Run the expert once. on_step(obs, action, info_after, phase) with obs taken BEFORE the action.

    With noise=True the robot executes a disturbed action while on_step still gets the clean one."""
    obs = env.reset(seed)
    ex = Expert(env, np.random.default_rng([seed, 1]) if noise else None)
    trace, info = [], env.info()
    for a in ex.actions():
        phase = ex.phase
        nxt, info = env.step(ex.executed(a))
        if on_step:
            on_step(obs, a, info, phase)
        trace.append((phase, info))
        obs = nxt
        if env.t >= C.MAX_STEPS:
            break
    return info, trace
