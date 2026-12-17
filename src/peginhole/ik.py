"""Damped-least-squares IK for the A0912 TCP site."""
import mujoco
import numpy as np

ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]


def down_rotation(yaw: float = 0.0) -> np.ndarray:
    """TCP frame with z pointing straight down; finger closing axis (x) at `yaw` in world xy."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


class DLSIK:
    def __init__(self, model, site="g_tcp", damping=0.02, max_step=0.2):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        ids = [model.joint(n).id for n in ARM_JOINTS]
        self.qadr = model.jnt_qposadr[ids]
        self.vadr = model.jnt_dofadr[ids]
        self.lim = model.jnt_range[ids]
        self.damping, self.max_step = damping, max_step

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, rot, q0, iters=100, tol_pos=1e-5, tol_rot=1e-4):
        """Return (q, position error [m], rotation error [rad]), starting from q0."""
        q = np.clip(np.asarray(q0, float), self.lim[:, 0], self.lim[:, 1])
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for k in range(iters + 1):
            p, R = self.fk(q)
            ep = pos - p
            quat, er = np.zeros(4), np.zeros(3)
            mujoco.mju_mat2Quat(quat, (rot @ R.T).flatten())
            mujoco.mju_quat2Vel(er, quat, 1.0)
            if k == iters or (np.linalg.norm(ep) < tol_pos and np.linalg.norm(er) < tol_rot):
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp, jr])[:, self.vadr]
            e = np.r_[ep, er]
            # damping fades out near the solution so the final error is not biased
            lam = self.damping * min(1.0, np.linalg.norm(e) / 0.05)
            dq = J.T @ np.linalg.solve(J @ J.T + (lam**2 + 1e-8) * np.eye(6), e)
            dq *= min(1.0, self.max_step / (np.abs(dq).max() + 1e-12))
            q = np.clip(q + dq, self.lim[:, 0], self.lim[:, 1])
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))
