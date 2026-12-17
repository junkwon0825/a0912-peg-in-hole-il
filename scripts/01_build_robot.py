"""Phase 1: build assets/a0912_2f85.xml (A0912 + 2F-85 + workcell) from the original vendor files.

Converted assets are committed, so this only has to be re-run to regenerate them:
    python scripts/01_build_robot.py --ext ~/projects/_ext
"""
import argparse
import re
import shutil
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ARM = ASSETS / "doosan_a0912"
GRIP = ASSETS / "robotiq_2f85"
OUT = ASSETS / "a0912_2f85.xml"
JOINTS = [f"joint_{i}" for i in range(1, 7)]

# Simulation tuning values (NOT vendor data). kv/kp = 0.05 s on every joint so that all joints lag
# equally and a straight TCP command stays straight.
KP = [16000, 16000, 8000, 2000, 2000, 2000]
KV = [800, 800, 400, 100, 100, 100]
ARMATURE = [1.0, 1.0, 0.5, 0.2, 0.2, 0.2]
METAL_PARTS = {"A0912_0_0", "A0912_1_0", "A0912_1_2", "A0912_3_0", "A0912_5_0", "A0912_6_0"}


def convert_arm(ext: Path):
    """URDF + DAE -> URDF with relative STL paths -> raw MJCF."""
    desc = ext / "doosan-robot2" / "dsr_description2"
    (ARM / "meshes").mkdir(parents=True, exist_ok=True)
    shutil.copy(ext / "doosan-robot2" / "LICENSE", ARM / "LICENSE")
    for dae in sorted((desc / "meshes/a0912_white").glob("*.dae")):
        vis = trimesh.load(dae).to_geometry()
        col = trimesh.load(desc / "meshes/a0912_collision" / dae.name).to_geometry()
        if not np.allclose(vis.bounds, col.bounds, atol=0.5):  # mm
            raise RuntimeError(f"visual/collision mesh differ: {dae.name}")
        vis.export(ARM / "meshes" / f"{dae.stem}.stl")  # raw numbers are mm; URDF scale is 0.001

    urdf = (desc / "urdf/a0912.urdf").read_text()
    urdf = re.sub(r"package://dsr_description2/meshes/a0912_\w+/(\w+)\.dae", r"meshes/\1.stl", urdf)
    # Same world link/joint as the vendor xacro, so base_link stays a separate body.
    # strippath=false: keep the relative mesh paths. fusestatic=false: keep base_link.
    urdf = urdf.replace(
        '<link name="base_link">',
        '<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/></mujoco>\n'
        '<link name="world"/><joint name="world_fixed" type="fixed"><parent link="world"/>'
        '<child link="base_link"/></joint>\n<link name="base_link">', 1)
    (ARM / "a0912.urdf").write_text(urdf)
    m = mujoco.MjModel.from_xml_path(str(ARM / "a0912.urdf"))
    mujoco.mj_saveLastXML(str(ARM / "a0912_raw.xml"), m)
    return m


def copy_gripper(ext: Path):
    shutil.copytree(ext / "mujoco_menagerie/robotiq_2f85", GRIP, dirs_exist_ok=True)


def pad_mid_height(width: float) -> float:
    """z (gripper root frame) of the pad centre when the pads are `width` apart (gripper alone)."""
    m = mujoco.MjModel.from_xml_path(str(GRIP / "2f85.xml"))
    m.opt.gravity[:] = 0
    d = mujoco.MjData(m)
    pads = [[m.geom(f"{s}_pad{i}").id for i in (1, 2)] for s in ("left", "right")]
    lo, hi = m.actuator_ctrlrange[0]
    for c in np.linspace(lo, hi, 4000):
        d.ctrl[0] = c
        mujoco.mj_step(m, d)
        l, r = (d.geom_xpos[p].mean(0) for p in pads)
        if np.linalg.norm(l - r) - 2 * m.geom_size[pads[0][0]][1] <= width:
            return float((l + r)[2] / 2)
    raise RuntimeError("gripper never reached requested width")


def build_scene():
    S = mujoco.mjtGeom
    s = mujoco.MjSpec.from_file(str(ARM / "a0912_raw.xml"))
    s.modelname = "a0912_2f85"
    s.option.timestep = 0.002
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC  # as in menagerie 2f85.xml
    s.option.impratio = 10
    for mesh in s.meshes:
        mesh.file = "doosan_a0912/meshes/" + Path(mesh.file).name
    s.meshdir = ""

    s.add_material(name="arm_white", rgba=[0.92, 0.92, 0.94, 1])
    s.add_material(name="arm_metal", rgba=[0.45, 0.46, 0.48, 1])
    for g in s.geoms:
        if g.contype == 0:  # URDF visual
            g.group = 2
            g.material = "arm_metal" if g.meshname in METAL_PARTS else "arm_white"
            g.rgba = [0.5, 0.5, 0.5, 1]
        else:
            g.group = 3

    for i, name in enumerate(JOINTS):
        j = s.joint(name)
        j.armature = ARMATURE[i]
        # stiff limits: the default lets the motor push ~0.1 rad past
        j.solref_limit, j.solimp_limit = [0.004, 1], [0.95, 0.99, 0.001, 0.5, 2]
        j.actgravcomp = 1  # gravity compensation is delivered by the motors, inside their torque limit
        a = s.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=KP[i], kv=KV[i])
        a.ctrlrange = j.range
        a.ctrllimited = 1

    # ---- gripper -------------------------------------------------------------------------------
    z_tcp = pad_mid_height(0.020)
    g = mujoco.MjSpec.from_file(str(GRIP / "2f85.xml"))
    for mesh in g.meshes:
        mesh.file = "robotiq_2f85/assets/" + Path(mesh.file).name
    g.meshdir = ""
    mount = g.body("base_mount")
    mount.add_site(name="tcp", pos=[0, 0, z_tcp - mount.pos[2]], size=[0.004] * 3, rgba=[0, 1, 0, 1], group=5)
    # Wrist camera: beside the fingers (fingers close along mount x), looking at the TCP.
    cam = np.array([0.0, 0.085, 0.035])
    look = np.array([0, 0.0, z_tcp + 0.01]) - cam
    zax = -look / np.linalg.norm(look)
    xax = np.array([1.0, 0, 0])
    R = np.stack([xax, np.cross(zax, xax), zax], 1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    mount.add_camera(name="wrist", pos=cam, quat=q, fovy=70)
    mount.add_geom(name="wrist_cam_body", type=S.mjGEOM_BOX, size=[0.015, 0.008, 0.010],
                   pos=cam - 0.012 * look / np.linalg.norm(look), quat=q, contype=0, conaffinity=0,
                   mass=0, group=2, rgba=[0.1, 0.1, 0.1, 1])
    flange = s.body("link_6").add_frame(name="flange", pos=[0, 0, 0])
    s.attach(g, prefix="g_", frame=flange)

    for b in s.bodies:
        if b.name != "world":
            b.gravcomp = 1
    # MuJoCo does not parent-filter pairs whose parent is static, so exclude base/link_1 explicitly.
    s.add_exclude(bodyname1="base_link", bodyname2="link_1")

    # ---- workcell (z = 0 is the table top and the robot mounting plane) --------------------------
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                  builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.75, .82, .9], rgb2=[.35, .4, .5],
                  width=256, height=1536)
    w = s.worldbody
    w.add_geom(name="floor", type=S.mjGEOM_PLANE, size=[3, 3, .1], pos=[0, 0, -0.75], rgba=[.55, .57, .6, 1])
    w.add_geom(name="pedestal", type=S.mjGEOM_BOX, size=[.14, .14, .375], pos=[0, 0, -.375], rgba=[.3, .32, .35, 1])
    w.add_geom(name="table", type=S.mjGEOM_BOX, size=[.35, .5, .02], pos=[.55, 0, -.02], rgba=[.78, .72, .62, 1])
    for k, (x, y) in enumerate([(.25, -.45), (.25, .45), (.85, -.45), (.85, .45)]):
        w.add_geom(name=f"table_leg{k}", type=S.mjGEOM_BOX, size=[.025, .025, .355], pos=[x, y, -.395],
                   rgba=[.4, .4, .4, 1])
    # Robot-table contacts get their own stiff pairs. With the default (0.02 s) the fingers sank 3.4 mm into
    # the table when the arm pushed at full torque. Pairs leave every peg contact untouched.
    k = 0
    for b in s.bodies:
        if b.name.startswith(("link_", "g_")):
            for gm in b.geoms:
                if gm.contype and gm.priority == 0:  # the finger pads are already stiff
                    if not gm.name:
                        gm.name, k = f"{b.name}_col{k}", k + 1
                    s.add_pair(name=f"table_{gm.name}", geomname1="table", geomname2=gm.name, condim=3,
                               friction=[1, 1, .005, .0001, .0001], solref=[.004, 1], solimp=[.95, .99, .001, .5, 2])
    s.visual.headlight.ambient = [.35, .35, .35]
    s.visual.headlight.diffuse = [.25, .25, .25]
    s.visual.headlight.specular = [0, 0, 0]
    w.add_light(name="key", pos=[1.0, .15, 1.6], dir=[-.4, -.1, -1], diffuse=[.55, .55, .55],
                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    eye, at = np.array([1.02, 0.0, 0.58]), np.array([.47, 0, 0.05])
    zax = (eye - at) / np.linalg.norm(eye - at)
    xax = np.cross([0, 0, 1], zax)
    xax /= np.linalg.norm(xax)
    w.add_camera(name="front", pos=eye, xyaxes=np.r_[xax, np.cross(zax, xax)], fovy=37)
    w.add_camera(name="overview", pos=[1.7, -1.45, 1.1], xyaxes=[.72, .69, 0, -.28, .29, .9], fovy=45)
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960

    files = {str(p.relative_to(ASSETS)): p.read_bytes() for p in ASSETS.rglob("*.stl")}
    s.assets = files
    s.compile()
    OUT.write_text(s.to_xml())
    return mujoco.MjModel.from_xml_path(str(OUT)), z_tcp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", type=Path, default=Path.home() / "projects/_ext")
    ap.add_argument("--scene-only", action="store_true", help="reuse converted assets, rebuild the scene")
    a = ap.parse_args()
    if not a.scene_only:
        convert_arm(a.ext)
        copy_gripper(a.ext)
    m, z_tcp = build_scene()
    print("wrote", OUT)
    print(f"nq={m.nq} nv={m.nv} nu={m.nu} neq={m.neq} ntendon={m.ntendon} mass={m.body_mass.sum():.2f} kg")
    print(f"tcp: {z_tcp * 1000:.1f} mm from flange")
    for i in range(m.nu):
        print(f"  actuator {m.actuator(i).name:20s} ctrlrange {m.actuator_ctrlrange[i]}")
