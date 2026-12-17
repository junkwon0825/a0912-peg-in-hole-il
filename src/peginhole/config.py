"""Single source of truth for task geometry, randomisation, success criteria and timing."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOT_XML = ROOT / "assets" / "a0912_2f85.xml"
OUTPUTS = ROOT / "outputs"

# --- timing ---
SIM_DT = 0.002
CONTROL_HZ = 20
SUBSTEPS = 25
MAX_STEPS = 300  # 15 s

# --- objects [m, kg]; z = 0 is the table top ---
PEG_RADIUS = 0.010
PEG_HEIGHT = 0.060
PEG_MASS = 0.050
HOLE_INNER = 0.024  # square side, 2 mm clearance per side
HOLE_DEPTH = 0.030
HOLE_WALL = 0.018
HOLE_BASE = 0.010  # plate below the hole
HOLE_TOP_Z = HOLE_BASE + HOLE_DEPTH

# Stiff peg/fixture contact. With MuJoCo's defaults (0.02, 1 / 0.9, 0.95) a peg 4-8 mm off axis could be
# pushed through the wall and still be counted as inserted. 0.004 = 2 * SIM_DT is the stiffest stable value.
CONTACT_SOLREF = [0.004, 1.0]
CONTACT_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]

# --- randomisation ---
PEG_CENTER = np.array([0.50, 0.14])  # region A (robot's left)
HOLE_CENTER = np.array([0.50, -0.14])  # region B (robot's right)
REGION_SIZE = 0.16
MIN_PEG_HOLE_DIST = 0.13
HOME_NOISE = 0.02  # rad, uniform per joint
OOD_SCALE = 1.2  # evaluation condition (ii)

TRAIN_SEEDS = (0, 9999)
EVAL_SEED_START = 100000

# --- robot ---
TCP_YAW = np.pi
HOME_TCP = np.array([0.45, 0.0, 0.28])
HOME_Q = np.array([-0.0868, -0.0522, 2.0115, 0.0004, 1.1820, -0.0872])  # = IK(HOME_TCP, tool down)

# --- success: all must hold at the same step, within MAX_STEPS ---
SUCCESS_XY = 0.003  # peg centre to hole axis
SUCCESS_DEPTH = 0.020  # peg bottom below the hole top
SUCCESS_TILT_DEG = 10.0
SUCCESS_GRIPPER_OPEN = 0.5  # normalised gripper position below this AND no finger-peg contact

# --- observation ---
IMG_H, IMG_W = 240, 320
CAMERAS = ("front", "wrist")
TASK = "insert the peg into the hole"
