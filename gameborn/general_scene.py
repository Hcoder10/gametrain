"""The randomizable Phase-3 arena for GeneralSystem1Env: one MjSpec, every fixture a mocap body posed per world at reset.

Why mocap fixtures: MuJoCo Warp shares one model across worlds, so per-world fixture POSES go through per-world
`mocap_pos/quat` (data, not model). Fixture SHAPES are fixed; heights vary by sliding the whole fixture vertically
(every fixture is a block on a plinth that extends 1 m below the floor, so it is always grounded). Mocap bodies have
`body_weldid == 0`, so they never generate contacts with the floor or with each other (checked, mujoco 3.11 + mjwarp);
they collide with the robot, the hands, the items and the sword. Hinged parts (door leaves, chest lid) are real
hinge-joint children of their mocap fixture: they move only through contact. Item SIZES vary per world through the
batched `geom_size/geom_aabb/geom_rbound` model fields (general_env), masses through `body_mass/inertia`.

Local frame of every fixture: +x is its FRONT (the side that faces the arena centre / the robot): the furnace's
chamber openings, the chest's lip, the door's push-bar face, the stair's bottom tread, the gap's near ledge.

Fixtures (body names):
  furnace          hollow stone furnace, two chambers open to +x: firebox (bottom slot) and hearth (top slot)
  chest            hollow box; child `chest_lid` on hinge `chest_hinge` (back edge, axis -y, + lifts the lip)
  door_l, door_r   free-standing door frames; children `door_l_leaf`/`door_r_leaf` on hinges `door_l_hinge`/
                   `door_r_hinge` (hinge at +y / -y post), opening AWAY from the front (toward -x); one is active per
                   world (the other is parked far away)
  stair1..3        3 treads of a stair-ladder (each its own mocap so the rise can vary per world)
  gap              two ledges with a block-wide lava trench between them (slot `gap`)
  table, pedestal  item supports
  log              oak log on a stump (static breakable STRIKE target; touch sensor `log_touch`)
Movers (mocap, moved by the env every control step): `pig` (`pig_touch`), `opponent` (`opponent_touch`).
Items (free bodies): pork, coal, ore, plank, stone. The sword (free body) as in real_scene, plus the BLADE bit.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import real_scene as rs
from .revo2 import BIT_ROBOT

WORLD_CT, WORLD_CA = rs.WORLD_CT, rs.WORLD_CA
ITEM_CT, ITEM_CA = rs.ITEM_CT, rs.ITEM_CA
BIT_BLADE = 128                       # the sword's geoms carry it: only the blade (and the robot) collide with movers
MOVER_CT, MOVER_CA = 0, BIT_ROBOT | BIT_BLADE
STONE, DARK = [0.46, 0.47, 0.50, 1.0], [0.24, 0.24, 0.27, 1.0]
WOOD, DARK_WOOD = rs.WOOD, rs.DARK_WOOD
PLINTH = 1.0                          # every fixture block extends this far below its top / the floor

ITEM_NAMES = ("pork", "coal", "ore", "plank", "stone")
ITEM_RGBA = {"pork": (0.93, 0.47, 0.50, 1.0), "coal": (0.12, 0.12, 0.14, 1.0), "ore": (0.78, 0.62, 0.52, 1.0),
             "plank": (0.86, 0.64, 0.30, 1.0), "stone": (0.55, 0.55, 0.57, 1.0)}
ITEM_NOMINAL_HALF = 0.029             # model value; each world's size is set at reset

# --- furnace (local, at vertical offset dz = 0) ----------------------------------------------------------------------
FURN_HALF = 0.30                      # footprint +-0.30 x +-0.30
FURN_WALL = 0.08
FURN_BOTTOM = (0.10, 0.32)            # firebox z range (0.22 m tall: >= 0.20 m clear above the 1.5 cm sill)
FURN_TOP = (0.42, 0.64)               # hearth z range
FURN_HEIGHT = 0.84
FURN_SILL = 0.015
# slot boxes (local centre, half extents): the chamber interiors
SLOT_FURNACE_BOTTOM = ((0.5 * (-FURN_HALF + FURN_WALL + FURN_HALF), 0.0, 0.5 * sum(FURN_BOTTOM)),
                       (0.5 * (2 * FURN_HALF - FURN_WALL), FURN_HALF - FURN_WALL, 0.5 * (FURN_BOTTOM[1] - FURN_BOTTOM[0])))
SLOT_FURNACE_TOP = ((SLOT_FURNACE_BOTTOM[0][0], 0.0, 0.5 * sum(FURN_TOP)), SLOT_FURNACE_BOTTOM[1][:2] + (0.5 * (FURN_TOP[1] - FURN_TOP[0]),))
# --- chest ----------------------------------------------------------------------------------------------------------
CHEST_D, CHEST_W, CHEST_WALL = 0.50, 0.62, 0.04  # depth (x), width (y)
CHEST_FLOOR, CHEST_TOP = 0.04, 0.44             # interior floor / wall top above the fixture origin
CHEST_LID_MASS = 1.2
SLOT_CHEST = ((0.0, 0.0, 0.5 * (CHEST_FLOOR + CHEST_TOP)),
              (CHEST_D / 2 - CHEST_WALL, CHEST_W / 2 - CHEST_WALL, 0.5 * (CHEST_TOP - CHEST_FLOOR)))
LID_HINGE = (-CHEST_D / 2, 0.0, CHEST_TOP + 0.004)
LID_LIP_R = CHEST_D + 0.04                       # lip distance from the hinge line
# --- door -----------------------------------------------------------------------------------------------------------
DOOR_W, DOOR_H, DOOR_T = 0.90, 1.92, 0.05
DOOR_POST_Y = 0.49 + 0.06                        # post centre |y| (inner face at 0.49)
DOOR_HINGE_Y = 0.45
DOOR_BAR_Z = rs.DOOR_BAR_Z
DOOR_MASS = rs.DOOR_MASS
# --- stair-ladder ---------------------------------------------------------------------------------------------------
TREAD_X = ((0.15, 0.45), (-0.15, 0.15), (-0.75, -0.15))   # local x range of treads 1..3 (3 = landing)
TREAD_HALF_Y = 0.40
STAIR_FRONT = 0.45
# --- lava gap -------------------------------------------------------------------------------------------------------
GAP_HALF_W, GAP_HALF_L = 0.045, 0.30             # trench half width (x) / half length (y)
GAP_LEDGE_TOP, GAP_DEPTH = 0.19, 0.08            # ledge top above origin; trench floor this far below it
GAP_LEDGE_X = 0.40                               # ledge depth (x)
SLOT_GAP = ((0.0, 0.0, GAP_LEDGE_TOP - GAP_DEPTH / 2 + 0.01), (GAP_HALF_W, GAP_HALF_L, GAP_DEPTH / 2 + 0.01))
# --- supports / log -------------------------------------------------------------------------------------------------
TABLE_HALF = (0.225, 0.30)
PEDESTAL_HALF = (0.07, 0.07)        # Phase 4 (pick): 0.14 m top (was 0.20): hip capsules clear the plate edge
# items on the table / pedestal rest on a narrow riser cap (2.4 x 2.4 cm, 5.5 cm tall): the Revo2 side grasp reaches
# ~2 cm below the item's bottom face, so the item must stand proud of a wide top (interact request, GRASP_READY post)
RISER_HALF, RISER_H = 0.012, 0.055
TABLE_SLAB, TABLE_LEG = 0.06, 0.08                # table top thickness, central column side
# Phase 4 (pick): the table stands on ONE central column (a pedestal / cafe table) instead of 4 legs inset 3 cm from the
# corners: knees and thighs get open space under every edge (Phase 3: thigh~table_leg was the main PICK fall, and the
# leg clearance check rejected 16 of 20 table items that had no stand pose). Post centres in the table frame:
TABLE_POSTS = ((0.0, 0.0),)
PED_PLATE, PED_COLUMN = 0.035, 0.05               # pedestal plate thickness, column side
# Phase 4 (pick): the 4 item spots sit 8 cm in from the slab edges (were 12.5 / 15 cm): a robot reaching an item on
# the table keeps its hips 4-7 cm further from the slab edge (Phase-4 held-out falls were right_hip~table_slab)
TABLE_SPOTS = ((0.145, 0.22), (0.145, -0.22), (-0.145, 0.22), (-0.145, -0.22))
STUMP_H, LOG_HALF = rs.STUMP_H, rs.LOG_HALF
# --- movers ---------------------------------------------------------------------------------------------------------
PIG_BODY = (0.30, 0.14, 0.14)                    # half extents, centre z 0.36
PIG_Z = 0.36
OPP_HIT_Z = 1.0

# Parking spots (far from the arena) for the model's default poses and for inactive fixtures.
PARK = {nm: (40.0 + 4.0 * i, 40.0, 0.0) for i, nm in enumerate(
    ("furnace", "chest", "door_l", "door_r", "stair1", "stair2", "stair3", "gap", "table", "pedestal", "log", "pig",
     "opponent"))}
ITEM_PARK = {nm: (-40.0 - 1.0 * i, -40.0, ITEM_NOMINAL_HALF + 0.001) for i, nm in enumerate(ITEM_NAMES)}
SWORD_PARK = (-40.0, 40.0, 0.03)
MOCAP_BODIES = tuple(PARK)


def _box(parent, name, pos, half, rgba, ct=WORLD_CT, ca=WORLD_CA, mass=None, friction=1.0):
    return rs._box(parent, name, pos, half, rgba, ct=ct, ca=ca, mass=mass, friction=friction)


def _paint(parent, name, pos, half, rgba):
    return rs._paint(parent, name, pos, half, rgba)


def _furnace(wb):
    b = wb.add_body(name="furnace", pos=list(PARK["furnace"]), mocap=True)
    h, w = FURN_HALF, FURN_WALL
    zb, zt = FURN_BOTTOM, FURN_TOP
    _box(b, "furn_plinth", (0, 0, (zb[0] - PLINTH) / 2), (h, h, (zb[0] + PLINTH) / 2), STONE)
    _box(b, "furn_shelf", (0, 0, 0.5 * (zb[1] + zt[0])), (h, h - w, 0.5 * (zt[0] - zb[1])), STONE)
    _box(b, "furn_roof", (0, 0, 0.5 * (zt[1] + FURN_HEIGHT)), (h, h, 0.5 * (FURN_HEIGHT - zt[1])), STONE)
    _box(b, "furn_back", (-h + w / 2, 0, 0.5 * (zb[0] + zt[1])), (w / 2, h - w, 0.5 * (zt[1] - zb[0])), DARK)
    for nm, s in (("furn_left", 1), ("furn_right", -1)):
        _box(b, nm, (0, s * (h - w / 2), 0.5 * (zb[0] + zt[1])), (h, w / 2, 0.5 * (zt[1] - zb[0])), STONE)
    for nm, z0 in (("furn_sill_bottom", zb[0]), ("furn_sill_top", zt[0])):  # a low sill keeps items from rolling out
        _box(b, nm, (h - 0.01, 0, z0 + FURN_SILL / 2), (0.01, h - w, FURN_SILL / 2), DARK)
    _paint(b, "furn_embers", (0, 0, zb[0] + 0.002), (h - w - 0.02, h - w - 0.02, 0.002), (0.92, 0.34, 0.08, 1))
    _paint(b, "furn_glow", (-h + w + 0.002, 0, 0.5 * sum(zt)), (0.002, h - w - 0.03, 0.08), (0.95, 0.55, 0.15, 1))


def _chest(wb):
    b = wb.add_body(name="chest", pos=list(PARK["chest"]), mocap=True)
    d, w, t = CHEST_D, CHEST_W, CHEST_WALL
    wood, side = [0.6, 0.4, 0.18, 1], [0.56, 0.37, 0.16, 1]
    _box(b, "chest_plinth", (0, 0, (CHEST_FLOOR - PLINTH) / 2), (d / 2, w / 2, (CHEST_FLOOR + PLINTH) / 2), [0.55, 0.36, 0.16, 1])
    zc, hz = 0.5 * (CHEST_FLOOR + CHEST_TOP), 0.5 * (CHEST_TOP - CHEST_FLOOR)
    _box(b, "chest_wall_front", (d / 2 - t / 2, 0, zc), (t / 2, w / 2, hz), wood)
    _box(b, "chest_wall_back", (-d / 2 + t / 2, 0, zc), (t / 2, w / 2, hz), wood)
    _box(b, "chest_wall_left", (0, w / 2 - t / 2, zc), (d / 2 - t, t / 2, hz), side)
    _box(b, "chest_wall_right", (0, -w / 2 + t / 2, zc), (d / 2 - t, t / 2, hz), side)
    lid = b.add_body(name="chest_lid", pos=list(LID_HINGE))
    lid.add_joint(name="chest_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], range=[0.0, 1.95],
                  damping=0.25, frictionloss=0.05, armature=0.01)
    _box(lid, "chest_lid_panel", (d / 2, 0.0, 0.025), (d / 2, w / 2, 0.025), (0.66, 0.45, 0.21, 1), mass=CHEST_LID_MASS)
    _box(lid, "chest_lip", (d + 0.03, 0.0, 0.012), (0.03, 0.08, 0.012), (0.82, 0.84, 0.88, 1), mass=0.08)
    lid.add_site(name="chest_lip_site", pos=[LID_LIP_R, 0.0, 0.0], size=[0.02])


def _door(wb, nm, side):
    """side +1: hinge at the +y post (leaf spans toward -y); -1: hinge at -y. Opens toward -x (away from the front)."""
    b = wb.add_body(name=nm, pos=list(PARK[nm]), mocap=True)
    post = 0.12
    for pn, s in (("l", 1), ("r", -1)):
        _box(b, f"{nm}_post_{pn}", (0, s * DOOR_POST_Y, DOOR_H / 2 + 0.03), (0.08, post / 2, DOOR_H / 2 + 0.03), DARK_WOOD)
    _box(b, f"{nm}_lintel", (0, 0, DOOR_H + 0.13), (0.09, DOOR_POST_Y + post / 2, 0.07), DARK_WOOD)
    leaf = b.add_body(name=f"{nm}_leaf", pos=[0.0, side * DOOR_HINGE_Y, 0.02])
    leaf.add_joint(name=f"{nm}_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, -side], range=[0.0, 1.85],
                   damping=1.5, frictionloss=0.4, armature=0.05)
    pw = DOOR_W / 2
    yc = -side * (pw + 0.01)
    _box(leaf, f"{nm}_panel", (0.0, yc, DOOR_H / 2), (DOOR_T / 2, pw, DOOR_H / 2), WOOD, mass=DOOR_MASS)
    _paint(leaf, f"{nm}_inset", (0.0, yc, 1.35), (DOOR_T / 2 + 0.004, 0.26, 0.24), DARK_WOOD)
    bar_x = DOOR_T / 2 + 0.06                     # on the FRONT (+x) face
    y0, y1 = -side * 0.25, -side * (DOOR_W - 0.08)
    leaf.add_geom(name=f"{nm}_bar", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[bar_x, y0, DOOR_BAR_Z, bar_x, y1, DOOR_BAR_Z],
                  size=[0.015, 0, 0], mass=0.4, rgba=[0.75, 0.75, 0.78, 1], contype=WORLD_CT, conaffinity=WORLD_CA,
                  friction=[1.0, 0.005, 0.0001])
    for i, y in enumerate((y0 - side * 0.02, y1 + side * 0.02)):
        _box(leaf, f"{nm}_bracket{i}", (DOOR_T / 2 + 0.03, y, DOOR_BAR_Z), (0.03, 0.012, 0.012), (0.6, 0.6, 0.62, 1), mass=0.05)
    leaf.add_site(name=f"{nm}_bar_site", pos=[bar_x, 0.5 * (y0 + y1), DOOR_BAR_Z], size=[0.02])


def _stair(wb):
    cols = ([0.58, 0.47, 0.34, 1], [0.52, 0.42, 0.30, 1], [0.47, 0.38, 0.27, 1])
    for i, (x0, x1) in enumerate(TREAD_X):
        b = wb.add_body(name=f"stair{i + 1}", pos=list(PARK[f"stair{i + 1}"]), mocap=True)
        # the mocap origin is at the tread's TOP surface centre line (x = 0 of the stair frame)
        _box(b, f"stair{i + 1}_tread", (0.5 * (x0 + x1), 0, -PLINTH / 2), (0.5 * (x1 - x0), TREAD_HALF_Y, PLINTH / 2), cols[i])
        _paint(b, f"stair{i + 1}_nose", (x1 - 0.01, 0, 0.001), (0.01, TREAD_HALF_Y - 0.02, 0.001), (0.85, 0.75, 0.2, 1))


def _gap(wb):
    b = wb.add_body(name="gap", pos=list(PARK["gap"]), mocap=True)
    top, hw, hl, lx = GAP_LEDGE_TOP, GAP_HALF_W, GAP_HALF_L, GAP_LEDGE_X
    for nm, s in (("gap_ledge_near", 1), ("gap_ledge_far", -1)):
        _box(b, nm, (s * (hw + lx / 2), 0, (top - PLINTH) / 2), (lx / 2, hl, (top + PLINTH) / 2), STONE)
    fl = top - GAP_DEPTH
    _box(b, "gap_lava", (0, 0, (fl - PLINTH) / 2), (hw, hl, (fl + PLINTH) / 2), (1.0, 0.42, 0.05, 1))
    # trench end caps (so a block cannot slide out along y)
    for nm, s in (("gap_cap_a", 1), ("gap_cap_b", -1)):
        _box(b, nm, (0, s * (hl + 0.02), (top - PLINTH) / 2), (hw, 0.02, (top + PLINTH) / 2), DARK)


def _supports(wb):
    # table: a 6 cm slab on one central 8 cm column (Phase 4: open knee / thigh space under every edge; was 4 legs)
    t = wb.add_body(name="table", pos=list(PARK["table"]), mocap=True)
    hx, hy = TABLE_HALF
    _box(t, "table_slab", (0, 0, -TABLE_SLAB / 2), (hx, hy, TABLE_SLAB / 2), (0.62, 0.43, 0.23, 1), friction=0.9)
    for i, (x, y) in enumerate(TABLE_POSTS):
        _box(t, f"table_leg{i}", (x, y, -TABLE_SLAB - PLINTH * 0.65), (TABLE_LEG / 2, TABLE_LEG / 2, PLINTH * 0.65),
             (0.50, 0.34, 0.18, 1))
    rc = (0.30, 0.30, 0.33, 1)
    for i, (x, y) in enumerate(TABLE_SPOTS):
        _box(t, f"table_riser{i}", (x, y, RISER_H / 2), (RISER_HALF, RISER_HALF, RISER_H / 2), rc)
    p = wb.add_body(name="pedestal", pos=list(PARK["pedestal"]), mocap=True)
    # pedestal: a 3.5 cm plate (0.14 m square) on a 5 cm column, so hips / knees / shins can come close to the riser
    _box(p, "pedestal_plate", (0, 0, -PED_PLATE / 2), (PEDESTAL_HALF[0], PEDESTAL_HALF[1], PED_PLATE / 2), (0.42, 0.42, 0.45, 1))
    _box(p, "pedestal_column", (0, 0, -PED_PLATE - PLINTH * 0.65), (PED_COLUMN / 2, PED_COLUMN / 2, PLINTH * 0.65), (0.38, 0.38, 0.41, 1))
    _box(p, "pedestal_riser", (0, 0, RISER_H / 2), (RISER_HALF, RISER_HALF, RISER_H / 2), rc)


def _log(wb):
    b = wb.add_body(name="log", pos=list(PARK["log"]), mocap=True)
    _box(b, "log_stump", (0, 0, STUMP_H / 2), (0.24, 0.24, STUMP_H / 2), (0.36, 0.24, 0.13, 1))
    z = STUMP_H + LOG_HALF + 0.002
    b.add_geom(name="log_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, z], size=[LOG_HALF, LOG_HALF, 0],
               rgba=[0.45, 0.30, 0.15, 1], contype=WORLD_CT, conaffinity=WORLD_CA | rs.BIT_ITEM, friction=[0.8, 0.005, 0.0001])
    b.add_geom(name="log_rings", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, z], size=[LOG_HALF - 0.03, LOG_HALF + 0.002, 0],
               rgba=[0.74, 0.56, 0.34, 1], contype=0, conaffinity=0, density=0)
    b.add_site(name="log_zone", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, z], size=[LOG_HALF + 0.01, LOG_HALF + 0.01, 0],
               rgba=[0, 0, 0, 0])


def _movers(wb):
    k = dict(contype=MOVER_CT, conaffinity=MOVER_CA)
    pig = wb.add_body(name="pig", pos=list(PARK["pig"]), mocap=True)
    pink, dpink = [0.95, 0.62, 0.66, 1], [0.85, 0.48, 0.52, 1]
    hx, hy, hz = PIG_BODY
    pig.add_geom(name="pig_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, PIG_Z], size=[hx, hy, hz], rgba=pink, **k)
    pig.add_geom(name="pig_head", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hx + 0.08, 0, PIG_Z + 0.06], size=[0.09, 0.11, 0.10],
                 rgba=pink, **k)
    pig.add_geom(name="pig_snout", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hx + 0.18, 0, PIG_Z + 0.03], size=[0.015, 0.05, 0.035],
                 rgba=dpink, contype=0, conaffinity=0, density=0)
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        pig.add_geom(name=f"pig_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[sx * (hx - 0.06), sy * (hy - 0.04), (PIG_Z - hz) / 2],
                     size=[0.04, 0.04, (PIG_Z - hz) / 2], rgba=dpink, contype=0, conaffinity=0, density=0)
    pig.add_site(name="pig_zone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.06, 0, PIG_Z + 0.02], size=[hx + 0.20, hy + 0.04, hz + 0.08],
                 rgba=[0, 0, 0, 0])
    opp = wb.add_body(name="opponent", pos=list(PARK["opponent"]), mocap=True)
    opp.add_geom(name="opp_post", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.40], size=[0.05, 0.40, 0],
                 rgba=[0.35, 0.25, 0.15, 1], **k)
    opp.add_geom(name="opp_torso", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.80, 0, 0, 1.15], size=[0.17, 0, 0],
                 rgba=[0.25, 0.55, 0.30, 1], **k)
    opp.add_geom(name="opp_head", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 1.42], size=[0.11, 0, 0],
                 rgba=[0.35, 0.65, 0.35, 1], **k)
    opp.add_geom(name="opp_face", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.10, 0, 1.44], size=[0.02, 0.07, 0.03],
                 rgba=[0.1, 0.1, 0.1, 1], contype=0, conaffinity=0, density=0)
    opp.add_site(name="opponent_zone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 1.10], size=[0.30, 0.30, 0.45], rgba=[0, 0, 0, 0])


def general_arena(sword: bool = True):
    """An `add` for revo2.build_g1_revo2: all fixtures (mocap, parked), the two movers, five items and the sword."""

    def add(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.headlight.ambient = [0.42, 0.42, 0.45]
        spec.visual.headlight.diffuse = [0.7, 0.7, 0.68]
        wb.add_light(pos=[0.0, 0.0, 6.0], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.78], castshadow=False)
        _furnace(wb)
        _chest(wb)
        _door(wb, "door_l", +1)
        _door(wb, "door_r", -1)
        _stair(wb)
        _gap(wb)
        _supports(wb)
        _log(wb)
        _movers(wb)
        for nm in ITEM_NAMES:
            ib = wb.add_body(name=nm, pos=list(ITEM_PARK[nm]))
            ib.add_freejoint(name=f"{nm}_free")
            h = ITEM_NOMINAL_HALF
            ib.add_geom(name=f"{nm}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], mass=0.2, rgba=list(ITEM_RGBA[nm]),
                        contype=ITEM_CT, conaffinity=ITEM_CA, friction=[1.0, 0.005, 0.0001], condim=3, solref=rs.GRASP_SOLREF)
        if sword:
            sb = rs.add_sword(wb, "sword", pos=SWORD_PARK, quat=rs.SWORD_HOME_QUAT)
            for g in sb.geoms:
                if g.contype:
                    g.contype = int(g.contype) | BIT_BLADE
        for nm in ("log_zone", "pig_zone", "opponent_zone"):
            spec.add_sensor(name=nm.replace("_zone", "_touch"), type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=nm)

    return add


def rot_z(yaw: np.ndarray, v: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)
