"""A real-contact workshop for the G1 + Revo2: no equality constraints, nothing carried by mocap.

Everything the robot moves, it moves by touching it:

* door    - an oak door leaf on a damped hinge (no latch) with a push bar on the approach side; opens away (+x).
* chest   - a hollow chest whose lid is a hinged body with a front lip to get the fingers under; the lid stays open
            once lifted past vertical (its weight rests it against the hinge's stop).
* craft   - a 3x3 crafting table with a painted grid and a supply shelf holding two free planks.
* furnace - a hollow stone furnace open to +x with two chambers: firebox (lower) and hearth (upper); coal and ore
            rest on a stand beside it.
* chop    - an oak log on a stump. The log is a kinematic (mocap) body with a touch sensor; real sword/hand contact
            accumulates impact impulse on it and when the env decides it has broken it TELEPORTS the log away and
            teleports the `log_drop` item to where it was. That swap is the one non-physical event in the scene and
            the env says so (`real_env.py`).
* build   - a painted build pad on the floor and a pedestal holding a free block.
* sword   - a real rigid-body iron sword (free body, 0.66 kg, blade/guard/pommel inertia) and a sparring dummy
            (kinematic, moved by the env) with a touch-sensored torso/head.

Items are free bodies sized for the Revo2's grip (5.6-7 cm). Collision bits follow revo2.py: static world 8|1,
items 16, hands 2. The model is meant for MuJoCo Warp with nconmax ~ 160 / njmax ~ 900 per world (real_env.py).
"""
from __future__ import annotations

import os

import mujoco
import numpy as np

from .revo2 import BIT_HAND, BIT_ITEM, BIT_ROBOT, BIT_WORLD, GRASP_SOLREF
from .spec import BLOCK_METRES
from .workstations import STATION_POS

B = BLOCK_METRES
WORLD_CT, WORLD_CA = BIT_ROBOT | BIT_WORLD, BIT_ROBOT | BIT_WORLD  # == spec.build's boxes (9, 9)
ITEM_CT, ITEM_CA = BIT_ITEM, BIT_ROBOT | BIT_HAND | BIT_WORLD | BIT_ITEM
WOOD = [0.62, 0.44, 0.24, 1.0]
DARK_WOOD = [0.42, 0.28, 0.15, 1.0]
STONE = [0.46, 0.47, 0.50, 1.0]

# --- door -----------------------------------------------------------------------------------------------------------
DOOR_W, DOOR_H, DOOR_T = 0.96, 1.96, 0.05
DOOR_HINGE = (STATION_POS["door"][0] + 0.06, STATION_POS["door"][1] + DOOR_W / 2 - 0.02, 0.02)
DOOR_MASS = 6.0          # hollow-core leaf
DOOR_BAR_Z = 0.85        # push bar height: the G1's hand height with the arm forward
# --- chest ----------------------------------------------------------------------------------------------------------
CHEST_W, CHEST_D, CHEST_H, CHEST_WALL = 0.62, 0.50, 0.52, 0.04  # width (y), depth (x), wall height, wall thickness
CHEST_LID_MASS = 1.2
# --- crafting table -------------------------------------------------------------------------------------------------
TABLE_H, GRID_SPAN = B, 0.54
CELL = GRID_SPAN / 3
# --- furnace (front faces +x) ---------------------------------------------------------------------------------------
FURN_W, FURN_WALL = B, 0.08
FIREBOX_Z, HEARTH_Z = (0.14, 0.36), (0.44, 0.66)
# --- chop -----------------------------------------------------------------------------------------------------------
STUMP_H, LOG_HALF = 0.45, 0.22  # the log is a 44 cm oak trunk section on a 45 cm stump
# --- sword ----------------------------------------------------------------------------------------------------------
# Phase 4 grip ("palm cradle", envfix D3A). The Revo2 hand closes a hammer grip around a 28 mm rubber-wrapped handle
# that lies across the palm, right in front of the palm face, inside the curl of the fingers (matched to the
# Revo2's curl arc: the fingers wrap it at a 0.65-0.75 command instead of being driven to their stall torque) and is
# closed by the opposed thumb. Axial and levering loads are carried by SHAPE against the rigid palm: a langet (seat
# block under the raised crossguard, on the palm side) rests on the palm's top edge and a heel block above the pommel
# sits just under the palm's bottom edge (0.5-1 mm play each), so the palm is cradled between them; the crossguard
# itself is lifted 8 mm clear of the index finger. Contact compliance of the handle wrap: solref (15 ms, 1.0)
# (elastomer), friction 1.6 (rubber on silicone pads). Mass unchanged: 0.66 kg.
# (Phase 2/3: 32 mm rigid capsule grip, no seats: the crossguard ended up wedged on the index finger.)
SWORD_GRIP_R, SWORD_GRIP_HALF = 0.014, 0.04175
SWORD_POMMEL_R = 0.024  # 48 mm: wider than the fist's pinky-side opening
SWORD_GRIP_FRICTION = 1.6  # rubber wrap (silicone finger pads)
SWORD_GRIP_SHAPE = "capsule"      # "capsule" | "box" (SWORD_GRIP_BOX half sizes) | "contoured" (SWORD_GRIP_PROFILE)
SWORD_GRIP_BOX = (0.016, 0.016)
SWORD_GRIP_PROFILE = ()           # "contoured": ((z_lo, z_hi, x, y, r), ...) in the sword frame, see contoured_profile()
SWORD_GRIP_SOLREF = (0.015, 1.0)  # elastomer wrap; None = GRASP_SOLREF
SWORD_GRIP_SOLIMP = None
SWORD_GUARD_SIZE = (0.014, 0.085, 0.010)   # half sizes: across the blade (palm normal), along the edges, along the blade
SWORD_GUARD_LIFT = 0.008          # gap between the grip end and the crossguard (m): the guard clears the index finger
# langet: (x, y, half x, half y) seat block hanging under the guard, sword frame (x = palm normal, y = -palm x):
# palm side of the handle, spanning the palm's top edge from 5 to 60 mm out from the wrist
SWORD_LANGET = (-0.02175, 0.0395, 0.00725, 0.0275)
# heel: (x, y, half x, half y, half z) seat block between the grip end and the pommel, same footprint side
SWORD_HEEL = (-0.02175, 0.0295, 0.00725, 0.0375, 0.003)
SWORD_SEAT_SOLREF = None          # contact solref of guard / langet / heel / pommel; None = GRASP_SOLREF
SWORD_SEAT_SOLIMP = None
SWORD_MASSES = dict(grip=0.08, pommel=0.11, guard=0.09, blade=0.36, langet=0.01, heel=0.01)  # 0.66 kg iron arming sword

# Grip version switch: "p4" (above, Phase 4 palm cradle) or "p3" (the Phase 2/3 32 mm rigid capsule grip, no seats).
# Until the sword teacher holds with real_env.SWORD_HOLD_CMD the default stays "p3"; GAMEBORN_SWORD_GRIP=p4 opts in.
SWORD_GRIP_VERSION = os.environ.get("GAMEBORN_SWORD_GRIP", "p3")
if SWORD_GRIP_VERSION == "p3":
    SWORD_GRIP_R, SWORD_GRIP_HALF = 0.016, 0.040
    SWORD_GRIP_FRICTION = 1.3
    SWORD_GRIP_SOLREF = None
    SWORD_GUARD_LIFT = 0.0
    SWORD_LANGET = None
    SWORD_HEEL = None
    SWORD_MASSES = dict(grip=0.08, pommel=0.12, guard=0.10, blade=0.36)


def contoured_profile(axis_palm, z0, half, zones, dr=0.0):
    """Finger-zone cylinders in the SWORD frame from a design in the right PALM frame (x along the fingers, y palm
    normal, z across the palm toward the index; the sword's +z = palm +z, sword x = palm y, sword y = -palm x).
    axis_palm (x, y): handle axis; z0: palm z of the grip centre; half: grip half length; zones: list of
    (palm z_lo or None, palm z_hi or None, palm x, palm y, radius) (None = the grip end). dr: radius offset."""
    out = []
    for zl, zh, px, py, r in zones:
        zl = -half if zl is None else zl - z0
        zh = half if zh is None else zh - z0
        out.append((zl, zh, py - axis_palm[1], -(px - axis_palm[0]), r + dr))
    return tuple(out)


SWORD_BLADE_LEN = 0.62
OPP_RADIUS = 1.0        # where the dummy circles around the sword station

# Free items: name -> (box half-size, mass kg, rgba, home position on its stand)
_tx, _ty, _ = STATION_POS["craft"]
_fx, _fy, _ = STATION_POS["furnace"]
_px, _py, _ = STATION_POS["build"]
_cx, _cy, _ = STATION_POS["chest"]
SHELF_TOP = TABLE_H - 0.06
FURN_STAND_TOP = 0.60
PEDESTAL_TOP = 0.64
# Sized for the Revo2's opposition grasp: thumb pad to curled finger pads spans ~3-7 cm, so every item is 5-6 cm
# across in at least one direction (tests/test_real_contact.py lifts each of them).
ITEMS = {
    "plank_a": ((0.028, 0.028, 0.020), 0.10, (0.86, 0.64, 0.30, 1.0), (_tx - 0.20, _ty - B / 2 - 0.12, SHELF_TOP + 0.020)),
    "plank_b": ((0.028, 0.028, 0.020), 0.10, (0.80, 0.52, 0.22, 1.0), (_tx - 0.04, _ty - B / 2 - 0.12, SHELF_TOP + 0.020)),
    "coal": ((0.025, 0.025, 0.025), 0.15, (0.12, 0.12, 0.14, 1.0), (_fx + 0.30, _fy + FURN_W / 2 + 0.10, FURN_STAND_TOP + 0.025)),
    "ore": ((0.026, 0.026, 0.026), 0.30, (0.78, 0.62, 0.52, 1.0), (_fx + 0.42, _fy + FURN_W / 2 + 0.10, FURN_STAND_TOP + 0.026)),
    "block": ((0.030, 0.030, 0.030), 0.20, (0.62, 0.45, 0.28, 1.0), (_px - 0.34, _py - 0.36, PEDESTAL_TOP + 0.030)),
    "log_drop": ((0.025, 0.025, 0.035), 0.15, (0.48, 0.31, 0.16, 1.0), (6.0, 6.0, 0.035)),  # parked until the log breaks
}
ITEM_NAMES = tuple(ITEMS)
SWORD_HOME = (STATION_POS["sword"][0] - 0.55, STATION_POS["sword"][1] - 0.25, 0.62)  # lying on its rack
SWORD_HOME_QUAT = (0.5, 0.5, 0.5, -0.5)  # blade (+z) along world -y, guard (+-y) along world x: flat


def craft_cell(row: int, col: int) -> np.ndarray:
    """Centre of crafting cell (row, col) on the table top. The robot stands at -x: row 0 far, col 0 left (+y)."""
    tx, ty, _ = STATION_POS["craft"]
    return np.array([tx + (1 - row) * CELL, ty + (1 - col) * CELL, TABLE_H], dtype=np.float32)


def chest_volume() -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) corners of the chest's inside."""
    cx, cy, _ = STATION_POS["chest"]
    lo = np.array([cx - CHEST_D / 2 + CHEST_WALL, cy - CHEST_W / 2 + CHEST_WALL, 0.04], np.float32)
    hi = np.array([cx + CHEST_D / 2 - CHEST_WALL, cy + CHEST_W / 2 - CHEST_WALL, CHEST_H], np.float32)
    return lo, hi


def furnace_volume(chamber: str) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) corners of the firebox ('fuel') or hearth ('ore')."""
    fx, fy, _ = STATION_POS["furnace"]
    z = FIREBOX_Z if chamber == "fuel" else HEARTH_Z
    lo = np.array([fx - FURN_W / 2 + FURN_WALL, fy - FURN_W / 2 + FURN_WALL, z[0]], np.float32)
    hi = np.array([fx + FURN_W / 2, fy + FURN_W / 2 - FURN_WALL, z[1]], np.float32)
    return lo, hi


def _box(parent, name, pos, half, rgba, ct=WORLD_CT, ca=WORLD_CA, mass=None, friction=1.0, quat=None):
    kw = dict(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), rgba=list(rgba), contype=ct,
              conaffinity=ca, friction=[friction, 0.005, 0.0001])
    if mass is not None:
        kw["mass"] = mass
    if quat is not None:
        kw["quat"] = list(quat)
    return parent.add_geom(**kw)


def _paint(parent, name, pos, half, rgba):
    return parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half), rgba=list(rgba),
                           contype=0, conaffinity=0, density=0)


def add_sword(parent, name="sword", pos=(0, 0, 0), quat=(1, 0, 0, 0), free=True):
    """A real iron arming sword along its body's +z: pommel, grip (z = 0 is the grip's centre), crossguard (spans
    +-y), blade. Masses from SWORD_MASSES; MuJoCo derives the inertia from the shapes."""
    b = parent.add_body(name=name, pos=list(pos), quat=list(quat))
    if free:
        b.add_freejoint(name=f"{name}_free")
    m = SWORD_MASSES
    leather, steel = [0.30, 0.18, 0.10, 1.0], [0.82, 0.85, 0.90, 1.0]
    kw = dict(contype=ITEM_CT, conaffinity=ITEM_CA, solref=GRASP_SOLREF)
    gkw = dict(kw)
    if SWORD_GRIP_SOLREF is not None:
        gkw["solref"] = list(SWORD_GRIP_SOLREF)
    if SWORD_GRIP_SOLIMP is not None:
        gkw["solimp"] = list(SWORD_GRIP_SOLIMP)
    if SWORD_GRIP_SHAPE == "capsule":
        b.add_geom(name=f"{name}_grip", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, -SWORD_GRIP_HALF, 0, 0, SWORD_GRIP_HALF],
                   size=[SWORD_GRIP_R, 0, 0], mass=m["grip"], rgba=leather, friction=[SWORD_GRIP_FRICTION, 0.005, 0.0001], condim=4, **gkw)
    elif SWORD_GRIP_SHAPE == "contoured":
        # finger-grooved handle: one cylinder per finger zone (sword frame z range, centre offset, radius), each matched
        # to that Revo2 finger's curl cavity (SWORD_GRIP_PROFILE); the zones overlap by 1 mm so the surface is closed
        prof = SWORD_GRIP_PROFILE
        for k, (z0, z1, sx, sy, r) in enumerate(prof):
            gname = f"{name}_grip" if k == 0 else f"{name}_grip{k}"
            b.add_geom(name=gname, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[sx, sy, 0.5 * (z0 + z1)],
                       size=[r, 0.5 * (z1 - z0) + 0.0005, 0], mass=m["grip"] / len(prof), rgba=leather,
                       friction=[SWORD_GRIP_FRICTION, 0.005, 0.0001], condim=4, **gkw)
    else:   # "box": a flat-sided (rectangular, rounded by the wrap) handle, half sizes (R_x, R_y) across, SWORD_GRIP_HALF long
        b.add_geom(name=f"{name}_grip", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0],
                   size=[SWORD_GRIP_BOX[0], SWORD_GRIP_BOX[1], SWORD_GRIP_HALF], mass=m["grip"], rgba=leather,
                   friction=[SWORD_GRIP_FRICTION, 0.005, 0.0001], condim=4, **gkw)
    skw = dict(kw)
    if SWORD_SEAT_SOLREF is not None:
        skw["solref"] = list(SWORD_SEAT_SOLREF)
    if SWORD_SEAT_SOLIMP is not None:
        skw["solimp"] = list(SWORD_SEAT_SOLIMP)
    if SWORD_HEEL is not None:     # heel seat: a block between the grip end and the pommel on one flat side
        hx2, hy2, hhx, hhy, hhz = SWORD_HEEL
        b.add_geom(name=f"{name}_heel", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hx2, hy2, -SWORD_GRIP_HALF - hhz + 0.0005],
                   size=[hhx, hhy, hhz], mass=m.get("heel", 0.01), rgba=steel, friction=[0.6, 0.005, 0.0001], **skw)
    b.add_geom(name=f"{name}_pommel", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, -SWORD_GRIP_HALF - SWORD_POMMEL_R + 0.004],
               size=[SWORD_POMMEL_R, 0, 0], mass=m["pommel"], rgba=steel, friction=[0.6, 0.005, 0.0001], **skw)
    gz = SWORD_GRIP_HALF + 0.010 + SWORD_GUARD_LIFT  # crossguard's underside sits right on top of the grip (+ lift)
    if SWORD_LANGET is not None:   # langet / seat block under the guard on one flat side (centre x, y, half sizes x, y)
        lx, ly, hx_, hy_ = SWORD_LANGET
        lz = SWORD_GUARD_LIFT + 0.004
        b.add_geom(name=f"{name}_langet", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[lx, ly, gz - 0.010 - lz / 2 + 0.0005],
                   size=[hx_, hy_, lz / 2], mass=m.get("langet", 0.01), rgba=steel, friction=[0.6, 0.005, 0.0001], **skw)
    b.add_geom(name=f"{name}_guard", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, gz], size=list(SWORD_GUARD_SIZE),
               mass=m["guard"], rgba=steel, friction=[0.6, 0.005, 0.0001], **skw)
    half = SWORD_BLADE_LEN / 2
    b.add_geom(name=f"{name}_blade", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, gz + 0.010 + half],
               size=[0.0035, 0.021, half], mass=m["blade"], rgba=steel, friction=[0.5, 0.005, 0.0001], **kw)
    b.add_site(name=f"{name}_tip", pos=[0, 0, gz + 0.010 + SWORD_BLADE_LEN], size=[0.006])
    b.add_site(name=f"{name}_grip_site", pos=[0, 0, 0], size=[0.006])
    return b


def workshop():
    """An `add` for spec.build / revo2.build_g1_revo2: the seven stations, six items and the sword."""

    def add(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.headlight.ambient = [0.42, 0.42, 0.45]
        spec.visual.headlight.diffuse = [0.7, 0.7, 0.68]
        wb.add_light(pos=[0.0, 0.0, 6.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.78], castshadow=False)

        # 1. door: frame on the world, leaf on a damped hinge, push bar on the approach (-x) face
        dx, dy, _ = STATION_POS["door"]
        post = 0.12
        for nm, sgn in (("door_post_l", 1), ("door_post_r", -1)):
            _box(wb, nm, (dx, dy + sgn * (DOOR_W / 2 + post / 2), DOOR_H / 2), (0.08, post / 2, DOOR_H / 2), DARK_WOOD)
        _box(wb, "door_lintel", (dx, dy, DOOR_H + 0.07), (0.09, DOOR_W / 2 + post, 0.07), DARK_WOOD)
        leaf = wb.add_body(name="door_leaf", pos=list(DOOR_HINGE))
        leaf.add_joint(name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[0.0, 1.85],
                       damping=1.5, frictionloss=0.4, armature=0.05)
        pw = DOOR_W / 2 - 0.055
        _box(leaf, "door_panel", (0.0, -pw - 0.065, DOOR_H / 2 - 0.02), (DOOR_T / 2, pw, DOOR_H / 2 - 0.03), WOOD,
             mass=DOOR_MASS)
        _paint(leaf, "door_inset", (0.0, -pw - 0.065, 1.35), (DOOR_T / 2 + 0.004, 0.26, 0.24), DARK_WOOD)
        # push bar: a 30 mm steel bar on two brackets, 6 cm proud of the approach face, across most of the leaf
        bar_x = -DOOR_T / 2 - 0.06
        y0, y1 = -0.25, -DOOR_W + 0.10
        leaf.add_geom(name="door_bar", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[bar_x, y0, DOOR_BAR_Z, bar_x, y1, DOOR_BAR_Z],
                      size=[0.015, 0, 0], mass=0.4, rgba=[0.75, 0.75, 0.78, 1], contype=WORLD_CT, conaffinity=WORLD_CA,
                      friction=[1.0, 0.005, 0.0001])
        for i, y in enumerate((y0 + 0.02, y1 - 0.02)):
            _box(leaf, f"door_bracket{i}", (-DOOR_T / 2 - 0.03, y, DOOR_BAR_Z), (0.03, 0.012, 0.012), (0.6, 0.6, 0.62, 1), mass=0.05)
        leaf.add_site(name="door_bar_site", pos=[bar_x, 0.5 * (y0 + y1), DOOR_BAR_Z], size=[0.02])

        # 2. chest: hollow box, lid hinged at the back (+x) top edge with a front lip, coal tray beside it
        cx, cy, _ = STATION_POS["chest"]
        w, dpt, h, t = CHEST_W, CHEST_D, CHEST_H, CHEST_WALL
        _box(wb, "chest_bottom", (cx, cy, 0.02), (dpt / 2, w / 2, 0.02), (0.55, 0.36, 0.16, 1))
        _box(wb, "chest_wall_front", (cx - dpt / 2 + t / 2, cy, h / 2), (t / 2, w / 2, h / 2), (0.6, 0.4, 0.18, 1))
        _box(wb, "chest_wall_back", (cx + dpt / 2 - t / 2, cy, h / 2), (t / 2, w / 2, h / 2), (0.6, 0.4, 0.18, 1))
        _box(wb, "chest_wall_left", (cx, cy + w / 2 - t / 2, h / 2), (dpt / 2 - t, t / 2, h / 2), (0.56, 0.37, 0.16, 1))
        _box(wb, "chest_wall_right", (cx, cy - w / 2 + t / 2, h / 2), (dpt / 2 - t, t / 2, h / 2), (0.56, 0.37, 0.16, 1))
        lid = wb.add_body(name="chest_lid", pos=[cx + dpt / 2, cy, h + 0.004])
        lid.add_joint(name="chest_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[0.0, 1.95],
                      damping=0.25, frictionloss=0.05, armature=0.01)
        _box(lid, "chest_lid_panel", (-dpt / 2, 0.0, 0.025), (dpt / 2, w / 2, 0.025), (0.66, 0.45, 0.21, 1), mass=CHEST_LID_MASS)
        # the lip: a 6 cm iron ledge under the lid's front edge; fingers go under it and lift
        _box(lid, "chest_lip", (-dpt - 0.03, 0.0, 0.012), (0.03, 0.08, 0.012), (0.82, 0.84, 0.88, 1), mass=0.08)
        lid.add_site(name="chest_lip_site", pos=[-dpt - 0.04, 0.0, 0.0], size=[0.02])
        _box(wb, "chest_tray", (cx - 0.15, cy - w / 2 - 0.20, 0.25), (0.12, 0.12, 0.25), DARK_WOOD)

        # 3. crafting table with painted 3x3 grid; supply shelf on its -y side
        tx, ty, _ = STATION_POS["craft"]
        _box(wb, "craft_table", (tx, ty, TABLE_H / 2), (B / 2, B / 2, TABLE_H / 2), (0.62, 0.43, 0.23, 1), friction=0.9)
        _paint(wb, "craft_top", (tx, ty, TABLE_H + 0.0005), (B / 2 - 0.04, B / 2 - 0.04, 0.0005), (0.78, 0.60, 0.38, 1))
        for i in range(4):
            off = -GRID_SPAN / 2 + i * CELL
            _paint(wb, f"craft_grid_x{i}", (tx + off, ty, TABLE_H + 0.0012), (0.006, GRID_SPAN / 2, 0.0008), (0.2, 0.12, 0.06, 1))
            _paint(wb, f"craft_grid_y{i}", (tx, ty + off, TABLE_H + 0.0012), (GRID_SPAN / 2, 0.006, 0.0008), (0.2, 0.12, 0.06, 1))
        _box(wb, "craft_shelf", (tx - 0.12, ty - B / 2 - 0.12, SHELF_TOP / 2), (0.20, 0.10, SHELF_TOP / 2), DARK_WOOD, friction=0.9)

        # 4. furnace: hollow stone shell open to +x, firebox below the shelf, hearth above; supply stand at +y
        fx, fy, _ = STATION_POS["furnace"]
        fw, st = FURN_W, FURN_WALL
        _box(wb, "furn_base", (fx, fy, FIREBOX_Z[0] / 2), (fw / 2, fw / 2, FIREBOX_Z[0] / 2), STONE)
        _box(wb, "furn_shelf", (fx, fy, 0.5 * (FIREBOX_Z[1] + HEARTH_Z[0])), (fw / 2, fw / 2 - st, 0.5 * (HEARTH_Z[0] - FIREBOX_Z[1])), STONE)
        _box(wb, "furn_top", (fx, fy, 0.5 * (HEARTH_Z[1] + fw)), (fw / 2, fw / 2, 0.5 * (fw - HEARTH_Z[1])), STONE)
        _box(wb, "furn_back", (fx - fw / 2 + st / 2, fy, fw / 2), (st / 2, fw / 2 - st, fw / 2), (0.22, 0.22, 0.25, 1))
        _box(wb, "furn_left", (fx, fy + fw / 2 - st / 2, fw / 2), (fw / 2, st / 2, fw / 2), STONE)
        _box(wb, "furn_right", (fx, fy - fw / 2 + st / 2, fw / 2), (fw / 2, st / 2, fw / 2), STONE)
        _paint(wb, "furn_embers", (fx, fy, FIREBOX_Z[0] + 0.002), (fw / 2 - st - 0.02, fw / 2 - st - 0.02, 0.002), (0.92, 0.34, 0.08, 1))
        _box(wb, "furn_stand", (fx + 0.36, fy + fw / 2 + 0.10, FURN_STAND_TOP / 2), (0.14, 0.09, FURN_STAND_TOP / 2), STONE)

        # 5. chop: stump + kinematic log with a touch sensor zone (impact accounting in real_env.py)
        bx, by, _ = STATION_POS["chop"]
        _box(wb, "chop_stump", (bx, by, STUMP_H / 2), (0.24, 0.24, STUMP_H / 2), (0.36, 0.24, 0.13, 1))
        log = wb.add_body(name="log", pos=[bx, by, STUMP_H + LOG_HALF + 0.002], mocap=True)
        log.add_geom(name="log_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[LOG_HALF, LOG_HALF, 0],
                     rgba=[0.45, 0.30, 0.15, 1], contype=WORLD_CT, conaffinity=WORLD_CA | BIT_ITEM, friction=[0.8, 0.005, 0.0001])
        log.add_geom(name="log_rings", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[LOG_HALF - 0.03, LOG_HALF + 0.002, 0],
                     rgba=[0.74, 0.56, 0.34, 1], contype=0, conaffinity=0, density=0)
        log.add_site(name="log_zone", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[LOG_HALF + 0.01, LOG_HALF + 0.01, 0],
                     rgba=[0, 0, 0, 0])

        # 6. build: painted pad on the floor, pedestal with the block
        px, py, _ = STATION_POS["build"]
        _paint(wb, "build_pad", (px, py, 0.001), (0.15, 0.15, 0.001), (0.22, 0.65, 0.35, 1))
        _box(wb, "build_pedestal", (px - 0.34, py - 0.36, PEDESTAL_TOP / 2), (0.10, 0.10, PEDESTAL_TOP / 2), (0.42, 0.42, 0.45, 1))

        # 7. sword station: rack, sparring dummy (kinematic) with a touch zone
        sx, sy, _ = STATION_POS["sword"]
        _box(wb, "sword_rack", (SWORD_HOME[0], SWORD_HOME[1] - 0.30, (SWORD_HOME[2] - 0.03) / 2),
             (0.12, 0.50, (SWORD_HOME[2] - 0.03) / 2), DARK_WOOD)
        dummy = wb.add_body(name="dummy", pos=[sx + OPP_RADIUS, sy, 0.0], mocap=True)
        dk = dict(contype=WORLD_CT, conaffinity=WORLD_CA | BIT_ITEM)
        dummy.add_geom(name="dummy_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.40], size=[0.05, 0.40, 0],
                       rgba=[0.35, 0.25, 0.15, 1], **dk)
        dummy.add_geom(name="dummy_torso", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.80, 0, 0, 1.15],
                       size=[0.17, 0, 0], rgba=[0.72, 0.20, 0.18, 1], **dk)
        dummy.add_geom(name="dummy_head", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 1.42], size=[0.11, 0, 0],
                       rgba=[0.30, 0.56, 0.26, 1], **dk)
        dummy.add_site(name="dummy_zone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 1.10], size=[0.30, 0.30, 0.45],
                       rgba=[0, 0, 0, 0])

        # loose items and the sword
        for nm, (half, mass, rgba, home) in ITEMS.items():
            ib = wb.add_body(name=nm, pos=list(home))
            ib.add_freejoint(name=f"{nm}_free")
            ib.add_geom(name=f"{nm}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), mass=mass, rgba=list(rgba),
                        contype=ITEM_CT, conaffinity=ITEM_CA, friction=[1.0, 0.005, 0.0001], condim=3,
                        solref=GRASP_SOLREF)
        add_sword(wb, "sword", pos=SWORD_HOME, quat=SWORD_HOME_QUAT)  # lying flat on its rack, blade toward -y

        for nm in ("log_zone", "dummy_zone"):
            spec.add_sensor(name=nm.replace("_zone", "_touch"), type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=nm)

    return add
