"""Week 4 — Unified Real-PD, Real-Contact, Human-AMP Minecraft Tool & Manipulation Environment.

Strict sim-to-real physics (`real_g1_pd=True`, `model.neq == 0`, zero weld constraints, zero root assist):
  0. `axe_chop`     — REAL free-body iron_axe (0.68 kg, Phase-4 Revo2 palm-cradle grip) -> chops 3-block oak tree -> drops oak_log!
  1. `pickaxe_mine` — REAL free-body iron_pickaxe (0.70 kg, Phase-4 Revo2 palm-cradle grip) -> mines iron_ore -> drops iron_ore!
  2. `sword_fight`  — REAL free-body iron_sword (0.66 kg, Phase-4 Revo2 palm-cradle grip) -> fights moving sparring mob dummy!
  3. `pick_item`    — Bare Revo2 fingers -> squats/reaches -> grasps free-body cobblestone (0.12 kg) -> smooth lift!
  4. `place_block`  — Carries free-body oak_planks in Revo2 hand -> approaches crafting table -> opens fingers cleanly on grid!
  5. `furnace_load` — Carries free-body coal in Revo2 hand -> human squat -> loads into hollow Minecraft stone furnace chamber!

Every single task exposes full-body 58-D AMP features (`q[29], 0.1*qd[29]`) for task-conditioned Adversarial Motion Priors
over real 50 Hz human mocap clips (`axe_chop`, `chop_log`, `pickaxe_overhead`, 19 `sword_*` clips, `build_carry_place`,
`craft_place_a/b`, `furnace_squat_load`), while the frozen gold P28 real-PD lower-body walker handles bipedal stepping & balance.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from . import mc_textures as mct
from . import revo2
from . import runner as R
from . import safety as sf
from .env import actor_obs, body_state, command_obs, foot_scan_obs, height_scan, quat_rotate_inverse, scan_grid, yaw_of
from .gpu import GpuSim
from .spec import BLOCK_METRES, FOOT_SITES
from .wbc import NB, NH, UPPER

wp.config.quiet = True

B = BLOCK_METRES  # 0.7323 m authentic Minecraft block scale

T_AXE_CHOP = 0
T_PICKAXE_MINE = 1
T_SWORD_FIGHT = 2
T_PICK_ITEM = 3
T_PLACE_BLOCK = 4
T_FURNACE_LOAD = 5
N_TASKS = 6
TASK_NAMES = ("axe_chop", "pickaxe_mine", "sword_fight", "pick_item", "place_block", "furnace_load")
TOOL_TASKS = (T_AXE_CHOP, T_PICKAXE_MINE, T_SWORD_FIGHT)

# Upper-body controlled joints: waist_yaw (12) + left arm (15..21) + right arm (22..28) = 15 joints
WAIST_YAW_IDX = 12
WAIST_PITCH_IDX = 14
L_ARM_IDX = tuple(range(15, 22))
R_ARM_IDX = tuple(range(22, 29))
ARM_IDX = L_ARM_IDX + R_ARM_IDX
UPPER = (WAIST_YAW_IDX,) + ARM_IDX  # 15 joints

# Policy action (32-dim): [vx, vy, dyaw, squat, waist_pitch] (5) + upper_body (15) + hands (12)
POLICY_ACT_DIM = 32
# Obs dim: ang(3)+grav(3)+jq(29)+jv(29)+hq(22)+hv(22)+touch(12)+last_act(32)+task_oh(6)+tgt_b(3)+lpalm_b(3)+rpalm_b(3)+tool_tip_b(3)+tool_held(1)+yc(2)+prog(4)+ph(2) = 179
OBS_DIM = 179

WORLD_CT, WORLD_CA = revo2.BIT_ROBOT | revo2.BIT_WORLD, revo2.BIT_ROBOT | revo2.BIT_WORLD
ITEM_CT, ITEM_CA = revo2.BIT_ITEM, revo2.BIT_ROBOT | revo2.BIT_HAND | revo2.BIT_WORLD | revo2.BIT_ITEM | revo2.BIT_THUMB | revo2.BIT_FINGER

# Six spacious Minecraft stations arranged cleanly on flat terrain (z = 0.0)
STATIONS = {
    T_AXE_CHOP: (3.2, 3.2),
    T_PICKAXE_MINE: (3.2, -3.2),
    T_SWORD_FIGHT: (0.0, 4.8),
    T_PICK_ITEM: (-3.2, 3.2),
    T_PLACE_BLOCK: (-3.2, -3.2),
    T_FURNACE_LOAD: (0.0, -4.8),
}

ITEM_HALF = 0.029
ITEM_MASS = 0.12
PICK_TABLE_H = 0.62
RISER_H = 0.08
PLACE_TABLE_H = 0.72
FURN_W, FURN_WALL = B, 0.08
FURN_FIREBOX_Z = (0.14, 0.36)
FURN_HEARTH_Z = (0.44, 0.66)
PARK_Z = -4.5

SQUAT_HIP, SQUAT_ANKLE = -0.46, -0.54

# Phase-4 Revo2 palm-cradle handle constants (proven zero-weld real-contact grip in real_scene.py / test_real_contact.py!)
P4_GRIP_R = 0.014
P4_GRIP_HALF = 0.04175
P4_POMMEL_R = 0.024
P4_GRIP_FRICTION = 1.6
P4_GRIP_SOLREF = (0.015, 1.0)
P4_GUARD_LIFT = 0.008
P4_LANGET = (-0.02175, 0.0395, 0.00725, 0.0275)
P4_HEEL = (-0.02175, 0.0295, 0.00725, 0.0375, 0.003)

TOOL_HOLD_CMD = np.array([0.90, 1.00, 0.68, 0.76, 0.72, 0.72], dtype=np.float32)
TOOL_GRIP_IN_PALM = (0.072, 0.030, 0.00175)
TOOL_GRIP_CANDIDATES = (
    TOOL_GRIP_IN_PALM,
    (0.070, 0.030, 0.00175),
    (0.074, 0.030, 0.00175),
    (0.072, 0.030, 0.0025),
    (0.070, 0.030, 0.0025),
    (0.074, 0.030, 0.0025),
)
TOOL_ARM_INIT = (
    ("right_shoulder_pitch_joint", -0.45),
    ("right_elbow_joint", 0.45),
    ("right_wrist_roll_joint", 0.25),
)

# Verified real-contact Revo2 pick/place/furnace arm presets (neq==0, real_g1_pd=True)
Q_PICK_PRE_NP = np.array([-0.378, -0.322, -0.068, 0.954, -0.016, 0.059, -0.076], dtype=np.float32)
Q_PICK_SEAT_NP = np.array([-0.382, -0.104, 0.023, 0.943, -0.019, 0.062, -0.031], dtype=np.float32)
Q_PICK_LIFT_NP = np.array([-0.680, -0.104, 0.023, 0.360, -0.019, 0.062, -0.031], dtype=np.float32)
Q_PLACE_CARRY_NP = np.array([-0.550, -0.180, -0.050, 0.950, 0.000, 0.060, -0.040], dtype=np.float32)
Q_PLACE_SET_NP = np.array([-0.340, -0.080, 0.010, 0.620, 0.000, 0.060, -0.020], dtype=np.float32)
Q_FURN_CARRY_NP = np.array([-0.520, -0.160, -0.040, 0.920, 0.000, 0.050, -0.040], dtype=np.float32)


def _add_p4_handle(body, name: str, wood_rgba=(0.38, 0.24, 0.12, 1.0), steel_rgba=(0.82, 0.85, 0.90, 1.0)):
    """Add the proven Phase-4 Revo2 palm-cradle handle (`neq == 0`) along body's +z."""
    kw = dict(contype=ITEM_CT, conaffinity=ITEM_CA, solref=list(revo2.GRASP_SOLREF))
    gkw = dict(contype=ITEM_CT, conaffinity=ITEM_CA, solref=list(P4_GRIP_SOLREF))
    # Elastomer-wrapped handle grip inside Revo2 finger curl arc
    body.add_geom(
        name=f"{name}_grip", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, -P4_GRIP_HALF, 0.0, 0.0, P4_GRIP_HALF],
        size=[P4_GRIP_R, 0.0, 0.0], mass=0.08, rgba=list(wood_rgba),
        friction=[P4_GRIP_FRICTION, 0.005, 0.0001], condim=4, **gkw,
    )
    # Heel seat under palm bottom edge
    hx, hy, hhx, hhy, hhz = P4_HEEL
    body.add_geom(
        name=f"{name}_heel", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[hx, hy, -P4_GRIP_HALF - hhz + 0.0005], size=[hhx, hhy, hhz],
        mass=0.01, rgba=list(steel_rgba), friction=[0.6, 0.005, 0.0001], **kw,
    )
    # Pommel stop below grip
    body.add_geom(
        name=f"{name}_pommel", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, -P4_GRIP_HALF - P4_POMMEL_R + 0.004], size=[P4_POMMEL_R, 0.0, 0.0],
        mass=0.11, rgba=list(steel_rgba), friction=[0.6, 0.005, 0.0001], **kw,
    )
    gz = P4_GRIP_HALF + 0.010 + P4_GUARD_LIFT
    # Langet seat above palm top edge
    lx, ly, lhx, lhy = P4_LANGET
    lz = P4_GUARD_LIFT + 0.004
    body.add_geom(
        name=f"{name}_langet", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[lx, ly, gz - 0.010 - lz / 2 + 0.0005], size=[lhx, lhy, lz / 2],
        mass=0.01, rgba=list(steel_rgba), friction=[0.6, 0.005, 0.0001], **kw,
    )
    return gz, kw


def add_iron_axe(parent, name="iron_axe", pos=(0, 0, PARK_Z), quat=(1, 0, 0, 0)):
    """Real physical 0.65 kg Minecraft iron axe (`mjJNT_FREE`, `neq == 0`) with Phase-4 Revo2 palm-cradle grip."""
    b = parent.add_body(name=name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=f"{name}_free")
    wood = [0.46, 0.30, 0.16, 1.0]
    iron = [0.80, 0.83, 0.88, 1.0]
    edge = [0.92, 0.94, 0.98, 1.0]
    gz, kw = _add_p4_handle(b, name, wood_rgba=wood, steel_rgba=[0.55, 0.56, 0.60, 1.0])
    # Top collar guard (prevents axial slip up past index finger)
    b.add_geom(
        name=f"{name}_collar", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gz], size=[0.014, 0.036, 0.010],
        mass=0.05, rgba=[0.55, 0.56, 0.60, 1.0], friction=[0.6, 0.005, 0.0001], **kw,
    )
    # Oak axe handle shaft
    shaft_top = gz + 0.43
    b.add_geom(
        name=f"{name}_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, gz + 0.015, 0.0, 0.0, shaft_top], size=[0.014, 0.0, 0.0],
        mass=0.11, rgba=wood, friction=[0.6, 0.005, 0.0001], **kw,
    )
    # Chunky Minecraft iron axe head (forward cutting blade along +y, rear poll along -y)
    hz = shaft_top - 0.045
    b.add_geom(
        name=f"{name}_head", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.048, hz], size=[0.013, 0.072, 0.058],
        mass=0.22, rgba=iron, friction=[0.7, 0.005, 0.0001], **kw,
    )
    b.add_geom(
        name=f"{name}_edge", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.118, hz - 0.006], size=[0.007, 0.018, 0.068],
        mass=0.04, rgba=edge, friction=[0.6, 0.005, 0.0001], **kw,
    )
    b.add_geom(
        name=f"{name}_poll", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.028, hz], size=[0.015, 0.022, 0.036],
        mass=0.05, rgba=iron, friction=[0.6, 0.005, 0.0001], **kw,
    )
    b.add_site(name=f"{name}_tip", pos=[0.0, 0.125, hz], size=[0.010], rgba=[0.95, 0.4, 0.1, 0.0])
    b.add_site(name=f"{name}_grip_site", pos=[0.0, 0.0, 0.0], size=[0.006], rgba=[0, 0, 0, 0])
    return b


def add_iron_pickaxe(parent, name="iron_pickaxe", pos=(0, 0, PARK_Z), quat=(1, 0, 0, 0)):
    """Real physical 0.66 kg Minecraft iron pickaxe (`mjJNT_FREE`, `neq == 0`) with Phase-4 Revo2 palm-cradle grip."""
    b = parent.add_body(name=name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=f"{name}_free")
    wood = [0.46, 0.30, 0.16, 1.0]
    iron = [0.76, 0.80, 0.88, 1.0]
    tip_c = [0.90, 0.94, 0.98, 1.0]
    gz, kw = _add_p4_handle(b, name, wood_rgba=wood, steel_rgba=[0.55, 0.56, 0.60, 1.0])
    b.add_geom(
        name=f"{name}_collar", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gz], size=[0.014, 0.036, 0.010],
        mass=0.05, rgba=[0.55, 0.56, 0.60, 1.0], friction=[0.6, 0.005, 0.0001], **kw,
    )
    shaft_top = gz + 0.45
    b.add_geom(
        name=f"{name}_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, gz + 0.015, 0.0, 0.0, shaft_top], size=[0.014, 0.0, 0.0],
        mass=0.11, rgba=wood, friction=[0.6, 0.005, 0.0001], **kw,
    )
    # Center socket + curved forward & rear iron pick prongs
    hz = shaft_top - 0.015
    b.add_geom(
        name=f"{name}_socket", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, hz], size=[0.018, 0.042, 0.022],
        mass=0.08, rgba=iron, friction=[0.7, 0.005, 0.0001], **kw,
    )
    b.add_geom(
        name=f"{name}_prong_f", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.035, hz, 0.0, 0.175, hz - 0.055], size=[0.014, 0.0, 0.0],
        mass=0.11, rgba=tip_c, friction=[0.7, 0.005, 0.0001], **kw,
    )
    b.add_geom(
        name=f"{name}_prong_r", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, -0.035, hz, 0.0, -0.165, hz - 0.050], size=[0.014, 0.0, 0.0],
        mass=0.10, rgba=iron, friction=[0.7, 0.005, 0.0001], **kw,
    )
    b.add_site(name=f"{name}_tip", pos=[0.0, 0.175, hz - 0.055], size=[0.010], rgba=[0.2, 0.85, 0.95, 0.0])
    b.add_site(name=f"{name}_grip_site", pos=[0.0, 0.0, 0.0], size=[0.006], rgba=[0, 0, 0, 0])
    return b


def add_iron_sword(parent, name="iron_sword", pos=(0, 0, PARK_Z), quat=(1, 0, 0, 0)):
    """Real physical 0.66 kg iron arming sword (`mjJNT_FREE`, `neq == 0`) with Phase-4 Revo2 palm-cradle grip."""
    b = parent.add_body(name=name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=f"{name}_free")
    leather = [0.30, 0.18, 0.10, 1.0]
    steel = [0.84, 0.88, 0.94, 1.0]
    gz, kw = _add_p4_handle(b, name, wood_rgba=leather, steel_rgba=steel)
    b.add_geom(
        name=f"{name}_guard", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gz], size=[0.014, 0.085, 0.010],
        mass=0.09, rgba=steel, friction=[0.6, 0.005, 0.0001], **kw,
    )
    blade_len = 0.62
    b.add_geom(
        name=f"{name}_blade", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gz + 0.010 + 0.5 * blade_len], size=[0.004, 0.022, 0.5 * blade_len],
        mass=0.36, rgba=steel, friction=[0.5, 0.005, 0.0001], **kw,
    )
    b.add_site(name=f"{name}_tip", pos=[0.0, 0.0, gz + 0.010 + blade_len], size=[0.010], rgba=[0.95, 0.95, 0.2, 0.0])
    b.add_site(name=f"{name}_grip_site", pos=[0.0, 0.0, 0.0], size=[0.006], rgba=[0, 0, 0, 0])
    return b


def mc_amp_tools_scene(use_textures: bool = True, live_terrain: bool = False):
    """Build the 6-station real-contact Minecraft manipulation + combat arena (`model.neq == 0`).
    When `live_terrain=True`, adds 6 dynamic mocap solid Minecraft terrain cubes (`WORLD_CT`) to train
    manipulation directly under real-run uneven terraces, 1-wide mineshafts, L-corners, and recoil!"""

    def add(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.global_.offwidth = 960
        spec.visual.global_.offheight = 540
        spec.visual.headlight.ambient = [0.46, 0.48, 0.50]
        spec.visual.headlight.diffuse = [0.80, 0.78, 0.74]
        spec.visual.headlight.specular = [0.18, 0.18, 0.18]
        wb.add_light(pos=[0.0, 0.0, 9.0], dir=[0.0, 0.0, -1.0], diffuse=[0.85, 0.85, 0.80])
        wb.add_light(pos=[6.0, -5.0, 6.0], dir=[-0.5, 0.4, -0.7], diffuse=[0.45, 0.44, 0.42])

        mats = set()
        if use_textures:
            try:
                needed = (
                    "grass_block", "cobblestone", "oak_log", "oak_leaves", "oak_planks",
                    "stone", "iron_ore", "coal_ore", "crafting_table", "furnace", "dirt",
                )
                mats = set(mct.register_mc_materials(spec, needed))
            except Exception:
                mats = set()

        def _mat(key: str, fallback_rgba):
            if key in mats:
                return {"material": f"mcmat_{key}", "rgba": [1.0, 1.0, 1.0, 1.0]}
            return {"rgba": list(fallback_rgba)}

        # Authentic grass plane (solid MC grass green avoids radial cube-map stretch on infinite plane)
        wb.add_geom(
            name="mc_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[24.0, 24.0, 0.1],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[1.0, 0.005, 0.0001],
            rgba=[0.36, 0.58, 0.24, 1.0],
        )

        # ---- STATION 0: OAK TREE (AXE CHOP) ----
        cx, cy = STATIONS[T_AXE_CHOP]
        trunk = wb.add_body(name="chop_log", pos=[cx, cy, 0.5 * B], mocap=True)
        trunk.add_geom(
            name="chop_log_g", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[0.9, 0.005, 0.0001], **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        trunk.add_geom(
            name="chop_log_mid", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        trunk.add_geom(
            name="chop_log_top", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 2.0 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=0, conaffinity=0, **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        for lx, ly, lz in ((0, 0, 3.0 * B), (B, 0, 2.0 * B), (-B, 0, 2.0 * B), (0, B, 2.0 * B), (0, -B, 2.0 * B)):
            trunk.add_geom(
                name=f"leaf_{lx:.1f}_{ly:.1f}_{lz:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[lx, ly, lz], size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=0, conaffinity=0, **_mat("oak_leaves", [0.18, 0.48, 0.16, 1.0]),
            )
        trunk.add_site(
            name="tree_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0.55 * B], size=[0.5 * B + 0.03, 0.5 * B + 0.03, 1.1 * B], rgba=[0, 0, 0, 0],
        )
        spec.add_sensor(name="tree_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname="tree_touch_site")

        # ---- STATION 1: IRON ORE VEIN (PICKAXE MINE) ----
        mx, my = STATIONS[T_PICKAXE_MINE]
        ore = wb.add_body(name="mine_ore_blk", pos=[mx, my, 0.5 * B], mocap=True)
        ore.add_geom(
            name="mine_ore_g", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[0.9, 0.005, 0.0001], **_mat("iron_ore", [0.55, 0.53, 0.52, 1.0]),
        )
        ore.add_geom(
            name="mine_ore_upper", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[0.9, 0.005, 0.0001], **_mat("iron_ore", [0.55, 0.53, 0.52, 1.0]),
        )
        ore.add_site(
            name="ore_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.5 * B], size=[0.5 * B + 0.03, 0.5 * B + 0.03, 1.05 * B], rgba=[0, 0, 0, 0],
        )
        spec.add_sensor(name="ore_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ore_touch_site")
        wb.add_geom(
            name="mine_stone_back", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[mx + B, my, 0.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("stone", [0.46, 0.47, 0.50, 1.0]),
        )

        # ---- STATION 2: MOVING MINECRAFT COMBAT MOB / SPARRING TARGET (SWORD FIGHT) ----
        sx, sy = STATIONS[T_SWORD_FIGHT]
        mob = wb.add_body(name="combat_mob", pos=[sx + 1.05, sy, 0.0], mocap=True)
        dk = dict(contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND)
        # Minecraft-proportioned Zombie/Enderman sparring dummy (green head, teal tunic, dark legs)
        mob.add_geom(name="mob_legs", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.36], size=[0.13, 0.16, 0.36],
                     rgba=[0.18, 0.22, 0.48, 1.0], **dk)
        mob.add_geom(name="mob_torso", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.96], size=[0.14, 0.20, 0.28],
                     rgba=[0.12, 0.55, 0.58, 1.0], **dk)
        mob.add_geom(name="mob_head", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 1.40], size=[0.14, 0.14, 0.14],
                     rgba=[0.28, 0.58, 0.24, 1.0], **dk)
        mob.add_site(name="mob_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 1.02], size=[0.24, 0.28, 0.52],
                     rgba=[0, 0, 0, 0])
        spec.add_sensor(name="mob_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname="mob_touch_site")

        # ---- STATION 3: PICK ITEM TABLE ----
        px, py = STATIONS[T_PICK_ITEM]
        wb.add_geom(
            name="pick_col", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px, py, 0.5 * (PICK_TABLE_H - 0.06)], size=[0.07, 0.07, 0.5 * (PICK_TABLE_H - 0.06)],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        wb.add_geom(
            name="pick_slab", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px, py, PICK_TABLE_H - 0.03], size=[0.24, 0.28, 0.03],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[1.0, 0.005, 0.0001], **_mat("crafting_table", [0.68, 0.48, 0.26, 1.0]),
        )
        wb.add_geom(
            name="pick_riser", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[px + 0.14, py, PICK_TABLE_H + 0.5 * RISER_H], size=[0.030, 0.030, 0.5 * RISER_H],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM,
            friction=[1.5, 0.005, 0.0001], **_mat("oak_planks", [0.72, 0.54, 0.30, 1.0]),
        )

        # ---- STATION 4: CRAFTING TABLE PLACEMENT PAD ----
        qx, qy = STATIONS[T_PLACE_BLOCK]
        wb.add_geom(
            name="place_col", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[qx, qy, 0.5 * (PLACE_TABLE_H - 0.06)], size=[0.07, 0.07, 0.5 * (PLACE_TABLE_H - 0.06)],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("stone", [0.46, 0.47, 0.50, 1.0]),
        )
        wb.add_geom(
            name="place_slab", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[qx, qy, PLACE_TABLE_H - 0.03], size=[0.28, 0.30, 0.03],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[1.2, 0.005, 0.0001], **_mat("crafting_table", [0.68, 0.48, 0.26, 1.0]),
        )
        wb.add_geom(
            name="place_target_pad", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[qx + 0.12, qy, PLACE_TABLE_H + 0.003], size=[0.11, 0.11, 0.003],
            contype=0, conaffinity=0, rgba=[0.18, 0.92, 0.52, 0.65],
        )

        # ---- STATION 5: HOLLOW MINECRAFT STONE FURNACE (SQUAT LOAD) ----
        fx, fy = STATIONS[T_FURNACE_LOAD]
        fw, st = FURN_W, FURN_WALL
        fkw = dict(contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
                   friction=[1.1, 0.005, 0.0001])
        wb.add_geom(name="furn_base", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx, fy, FURN_FIREBOX_Z[0] / 2],
                    size=[fw / 2, fw / 2, FURN_FIREBOX_Z[0] / 2], **fkw, **_mat("stone", [0.46, 0.47, 0.50, 1.0]))
        wb.add_geom(name="furn_shelf", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx, fy, 0.5 * (FURN_FIREBOX_Z[1] + FURN_HEARTH_Z[0])],
                    size=[fw / 2, fw / 2 - st, 0.5 * (FURN_HEARTH_Z[0] - FURN_FIREBOX_Z[1])], **fkw, **_mat("stone", [0.44, 0.45, 0.48, 1.0]))
        wb.add_geom(name="furn_top", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx, fy, 0.5 * (FURN_HEARTH_Z[1] + fw)],
                    size=[fw / 2, fw / 2, 0.5 * (fw - FURN_HEARTH_Z[1])], **fkw, **_mat("furnace", [0.45, 0.45, 0.48, 1.0]))
        wb.add_geom(name="furn_back", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx - fw / 2 + st / 2, fy, fw / 2],
                    size=[st / 2, fw / 2 - st, fw / 2], **fkw, rgba=[0.22, 0.22, 0.25, 1.0])
        wb.add_geom(name="furn_left", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx, fy + fw / 2 - st / 2, fw / 2],
                    size=[fw / 2, st / 2, fw / 2], **fkw, **_mat("stone", [0.46, 0.47, 0.50, 1.0]))
        wb.add_geom(name="furn_right", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx, fy - fw / 2 + st / 2, fw / 2],
                    size=[fw / 2, st / 2, fw / 2], **fkw, **_mat("stone", [0.46, 0.47, 0.50, 1.0]))
        wb.add_geom(name="furn_embers", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[fx, fy, FURN_FIREBOX_Z[0] + 0.002],
                    size=[fw / 2 - st - 0.03, fw / 2 - st - 0.03, 0.002], contype=0, conaffinity=0, rgba=[0.95, 0.36, 0.08, 1.0])

        # ---- THREE REAL PHYSICAL FREE-BODY TOOLS (`mjJNT_FREE`, `neq == 0`) ----
        add_iron_axe(wb, "iron_axe", pos=(0.0, 0.0, PARK_Z))
        add_iron_pickaxe(wb, "iron_pickaxe", pos=(0.5, 0.0, PARK_Z))
        add_iron_sword(wb, "iron_sword", pos=(1.0, 0.0, PARK_Z))

        # ---- FIVE REAL PHYSICAL FREE-BODY ITEMS (`mjJNT_FREE`, `neq == 0`) ----
        item_specs = (
            ("drop_oak_log", "oak_log", [0.55, 0.36, 0.20, 1.0]),
            ("drop_iron_ore", "iron_ore", [0.68, 0.62, 0.56, 1.0]),
            ("drop_cobble", "cobblestone", [0.56, 0.56, 0.58, 1.0]),
            ("drop_plank", "oak_planks", [0.76, 0.58, 0.32, 1.0]),
            ("drop_coal", "stone", [0.14, 0.14, 0.16, 1.0]),
        )
        for idx, (iname, tkey, frgba) in enumerate(item_specs):
            ib = wb.add_body(name=iname, pos=[-1.0 - idx * 0.3, 0.0, PARK_Z - 0.5])
            ib.add_freejoint(name=f"{iname}_jnt")
            ib.add_geom(
                name=f"{iname}_g", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[ITEM_HALF, ITEM_HALF, ITEM_HALF], mass=ITEM_MASS,
                contype=ITEM_CT, conaffinity=ITEM_CA,
                friction=[1.5, 0.015, 0.002], condim=4,
                solref=list(revo2.GRASP_SOLREF), **_mat(tkey, frgba),
            )

        if live_terrain:
            # 6 dynamic solid Minecraft cubes (1-block grass terraces, 1-wide stone mineshaft walls, L-corners!)
            tkw = dict(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=WORLD_CT,
                conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
                friction=[1.0, 0.005, 0.0001],
            )
            for ti_b in range(6):
                tb = wb.add_body(name=f"live_terr_{ti_b}", pos=[0.0, 0.0, PARK_Z], mocap=True)
                tb.add_geom(name=f"live_terr_g_{ti_b}", **tkw, **_mat("cobblestone" if ti_b >= 3 else "grass_block", [0.46, 0.52, 0.36, 1.0]))

    return add


def settle_tool_grip(robot: revo2.Revo2Robot, tool_name: str, seconds: float = 0.6) -> dict:
    """Settle a real free-body Phase-4 tool (`iron_axe` / `iron_pickaxe` / `iron_sword`) inside the right Revo2 hand
    using pure contact friction (`model.neq == 0`) on CPU once at env startup (< 1.5 s per tool)."""
    m = robot.model
    palm = int(robot.palm_body[1])
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, tool_name)
    tq = int(m.jnt_qposadr[m.body_jntadr[tb]])
    tv = int(m.jnt_dofadr[m.body_jntadr[tb]])

    best = None
    for grip in TOOL_GRIP_CANDIDATES:
        d = mujoco.MjData(m)
        d.qpos[:] = robot.init_qpos
        q_arm = robot.default_q.copy()
        for jn, v in TOOL_ARM_INIT:
            q_arm[robot.joint_names.index(jn)] = v
        d.qpos[robot.qadr] = q_arm
        d.ctrl[:NB] = q_arm
        # Start thumb already rotated to opposed position so it wraps cleanly over the handle
        d.qpos[robot.hand_qadr[11 + revo2.JOINT_ORDER.index("thumb_rot")]] = revo2.JOINTS["thumb_rot"][1] * TOOL_HOLD_CMD[1]
        mujoco.mj_forward(m, d)

        R_palm = d.xmat[palm].reshape(3, 3)
        # Tool +z along palm +z, tool +y (blade/cutting edge) forward along palm -x (pointing out from knuckles!)
        R_tool = R_palm @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, R_tool.flatten())
        d.qpos[tq:tq + 3] = d.xpos[palm] + R_palm @ np.array(grip)
        d.qpos[tq + 3:tq + 7] = qt
        pin = d.qpos.copy()

        rq = np.r_[np.arange(7), robot.qadr]
        rv = np.r_[np.arange(6), robot.vadr]
        cmd = np.zeros(12)
        dt = m.opt.timestep
        close_steps = 180
        n_steps = close_steps + int(seconds / dt)
        p0, R0 = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()
        for i in range(n_steps):
            t = i * dt
            ff = min(1.0, max(0.0, (t - 0.08) / 0.35))
            tf = min(1.0, max(0.0, (t - 0.42) / 0.25))
            cmd[6:] = [TOOL_HOLD_CMD[0] * tf, TOOL_HOLD_CMD[1]] + [c * ff for c in TOOL_HOLD_CMD[2:]]
            d.ctrl[robot.hand_act] = revo2.command_targets(cmd)
            if i >= close_steps:
                mujoco.mj_kinematics(m, d)
                p1, R1 = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()
                dR = R0 @ R1.T
                vpalm = (p1 - p0) / dt
                d.qpos[tq:tq + 3] = p0 + dR @ (d.qpos[tq:tq + 3] - p1)
                qd, qn = np.zeros(4), np.zeros(4)
                mujoco.mju_mat2Quat(qd, dR.flatten())
                mujoco.mju_mulQuat(qn, qd, d.qpos[tq + 3:tq + 7].copy())
                d.qpos[tq + 3:tq + 7] = qn
                d.qvel[tv:tv + 3] = dR @ (d.qvel[tv:tv + 3] - vpalm)
            d.qpos[rq], d.qvel[rv] = pin[rq], 0.0
            if i < close_steps:
                d.qpos[tq:tq + 7], d.qvel[tv:tv + 6] = pin[tq:tq + 7], 0.0
            mujoco.mj_step(m, d)

        d.qpos[rq], d.qvel[rv] = pin[rq], 0.0
        mujoco.mj_forward(m, d)
        drift = float(np.linalg.norm(d.qpos[tq:tq + 3] - pin[tq:tq + 3]))
        root_p = d.qpos[:3].copy()
        root_q = d.qpos[3:7].copy()
        Rr = np.zeros(9)
        mujoco.mju_quat2Mat(Rr, root_q)
        Rr = Rr.reshape(3, 3)
        qinv, qrel = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(qinv, root_q)
        mujoco.mju_mulQuat(qrel, qinv, d.qpos[tq + 3:tq + 7])
        # Also store exact right-palm-frame tool pose so live equip seats with 0.01 mm precision under ANY waist twist/pitch!
        palm_p = d.xpos[palm].copy()
        palm_q = d.xquat[palm].copy()
        Rp = d.xmat[palm].reshape(3, 3).copy()
        qpinv, qprel = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(qpinv, palm_q)
        mujoco.mju_mulQuat(qprel, qpinv, d.qpos[tq + 3:tq + 7])
        st = dict(
            tool_name=tool_name,
            arm_q=q_arm,
            hand_q=d.qpos[robot.hand_qadr[11:]].copy(),
            pos_rel=Rr.T @ (d.qpos[tq:tq + 3] - root_p),
            quat_rel=qrel,
            pos_in_palm=Rp.T @ (d.qpos[tq:tq + 3] - palm_p),
            quat_in_palm=qprel,
            drift=drift,
            grip=np.array(grip, dtype=np.float32),
        )
        if best is None or drift < best["drift"]:
            best = st
        if best["drift"] < 0.010:
            break
    return best


def quat_mul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_rotate_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = q[..., :1], q[..., 1:]
    return v * (2.0 * w * w - 1.0) + 2.0 * w * torch.cross(u, v, dim=-1) + 2.0 * u * (u * v).sum(-1, keepdim=True)


class MCToolsAMPEnv:
    """Batched GPU MuJoCo-Warp environment for all 6 real-tool & dexterous human-AMP Minecraft skills."""

    def __init__(
        self,
        n: int = 1024,
        walker_ckpt: str = "checkpoints/gold_p28_astar_mountain_20261213/model_final.pt",
        device: str = "cuda:0",
        episode_s: float = 10.0,
        seed: int = 4101,
        use_textures: bool = False,
        tasks: tuple[int, ...] = (T_AXE_CHOP, T_PICKAXE_MINE, T_SWORD_FIGHT, T_PICK_ITEM, T_PLACE_BLOCK, T_FURNACE_LOAD),
        dr: bool = True,
        eval_hold_ticks: int = 0,
        live_terrain: bool = False,
    ):
        self.n = n
        self.dev = torch.device(device)
        self.tasks_allowed = tuple(tasks)
        self.dr = dr
        self.eval_hold_ticks = int(eval_hold_ticks)
        self.live_terrain = bool(live_terrain)
        self.history = 4
        self.obs_dim = OBS_DIM
        self.act_dim = POLICY_ACT_DIM
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

        self.robot = revo2.build_g1_revo2(
            add=(mc_amp_tools_scene(use_textures=use_textures, live_terrain=self.live_terrain),),
            physics=revo2.REAL_CONTACT_PHYSICS,
            floor=False,
            real_g1_pd=True,
        )
        m = self.robot.model
        assert m.neq == 0, "STRICT REAL-CONTACT: model.neq must be 0 (no welds!)"
        self.model = m
        self.dt = float(self.robot.physics.control_dt)
        self.decim = int(self.robot.physics.decimation)
        self.max_steps = int(round(episode_s / self.dt))

        # Settle real free-body Phase-4 Revo2 grasps on CPU once at startup (< 3 s total, neq == 0!)
        self.tool_names = ("iron_axe", "iron_pickaxe", "iron_sword")
        self.tool_settled = {}
        for tnm in self.tool_names:
            st = settle_tool_grip(self.robot, tnm, seconds=0.55)
            self.tool_settled[tnm] = st
            print(f"  [RealTool neq=0] Settled {tnm:13s}: drift={st['drift']*1000:.2f} mm, grip={np.round(st['grip'], 4)}", flush=True)

        # Frozen GOLD P28 real-PD lower-body walker
        self.walker_ac, self.walker_args = R.load_policy(walker_ckpt, NB)
        self.walker_ac = self.walker_ac.to(self.dev).eval()
        for p in self.walker_ac.parameters():
            p.requires_grad_(False)
        self.w_hist_len = int(self.walker_args.get("history", 8))
        self.w_foot_scan = bool(self.walker_args.get("foot_scan", True))
        self.w_grid = scan_grid(self.dev)
        self.w_flat = torch.zeros(40, 40, device=self.dev)
        self.stand = float(self.robot.robot.init_qpos[2])

        # GPU MuJoCo-Warp simulation (generous contact budget for 22-DoF Revo2 + free-body tool cradle + live terrain blocks!)
        self.sim = GpuSim(self.robot.robot, n, device, nconmax=320 if self.live_terrain else 220, njmax=1600 if self.live_terrain else 1100)
        sd = self.sim.d
        self.qpos = wp.to_torch(sd.qpos)
        self.qvel = wp.to_torch(sd.qvel)
        self.ctrl = wp.to_torch(sd.ctrl)
        self.xpos = wp.to_torch(sd.xpos)
        self.xquat = wp.to_torch(sd.xquat)
        self.site = wp.to_torch(sd.site_xpos)
        self.sdata = wp.to_torch(sd.sensordata)
        self.mpos = wp.to_torch(sd.mocap_pos)
        self.mquat = wp.to_torch(sd.mocap_quat)

        L = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=self.dev)
        F = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

        self.qadr = L(self.robot.qadr)
        self.vadr = L(self.robot.vadr)
        self.hand_act = L(self.robot.hand_act)
        self.hand_qadr = L(self.robot.hand_qadr)
        self.hand_vadr = L(self.robot.hand_vadr)
        self.default_q = F(self.robot.robot.default_q[:NB])
        self.scale = F(self.robot.robot.action_scale[:NB])
        self.lo = F(self.robot.robot.target_lo[:NB])
        self.hi = F(self.robot.robot.target_hi[:NB])
        self.Mh = F(revo2.command_matrix())
        self.hand_closed = self.Mh.sum(1)
        self.Mh_sel = (self.Mh > 0).float()
        self.hand_onset = F(revo2.command_onsets())
        self.init_qpos = F(self.robot.robot.init_qpos)

        self.up_idx = L(UPPER)
        self.arm_idx = L(ARM_IDX)
        self.r_arm_idx = L(R_ARM_IDX)
        jnames = list(self.robot.robot.joint_names[:NB])
        self.hip_idx = L([jnames.index("left_hip_pitch_joint"), jnames.index("right_hip_pitch_joint")])
        self.knee_idx = L([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")])
        self.ankle_idx = L([jnames.index("left_ankle_pitch_joint"), jnames.index("right_ankle_pitch_joint")])
        self.torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.foot_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES])
        self.grasp_sids = L(self.robot.grasp_site)
        self.r_palm_bid = int(self.robot.palm_body[1])
        self.touch_adr = L(self.robot.touch_adr)

        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.robot.robot.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.foot_sids[0].item()), 2])

        # Mocap stations & touch sensors
        self.mid_chop = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chop_log")])
        self.mid_ore = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mine_ore_blk")])
        self.mid_mob = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "combat_mob")])
        self.terr_mids = (
            L([int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"live_terr_{i}")]) for i in range(6)])
            if self.live_terrain else None
        )
        self.sadr_tree = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "tree_touch")])
        self.sadr_ore = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "ore_touch")])
        self.sadr_mob = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "mob_touch")])

        # Free-body tools (0: iron_axe, 1: iron_pickaxe, 2: iron_sword)
        self.tq = L([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")] for nm in self.tool_names])
        self.tv = L([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")] for nm in self.tool_names])
        self.tool_tip_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{nm}_tip") for nm in self.tool_names])
        self.tool_grip_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{nm}_grip_site") for nm in self.tool_names])

        # Settled relative poses & hand configs for tools on GPU
        self.tool_arm_q = torch.stack([F(self.tool_settled[nm]["arm_q"]) for nm in self.tool_names], dim=0)     # (3, 29)
        self.tool_hand_q = torch.stack([F(self.tool_settled[nm]["hand_q"]) for nm in self.tool_names], dim=0)   # (3, 11)
        self.tool_pos_rel = torch.stack([F(self.tool_settled[nm]["pos_rel"]) for nm in self.tool_names], dim=0) # (3, 3)
        self.tool_quat_rel = torch.stack([F(self.tool_settled[nm]["quat_rel"]) for nm in self.tool_names], dim=0)  # (3, 4)
        self.tool_hold_cmd = F(TOOL_HOLD_CMD)  # (6,)

        # Free-body items (0: oak_log, 1: iron_ore, 2: cobble, 3: plank, 4: coal)
        self.item_names = ("drop_oak_log", "drop_iron_ore", "drop_cobble", "drop_plank", "drop_coal")
        self.iq = L([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_jnt")] for nm in self.item_names])
        self.iv = L([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_jnt")] for nm in self.item_names])
        # Map task -> item index (task 2 sword_fight has no item -> map to 0 unused)
        self.task_to_item = L([0, 1, 0, 2, 3, 4])

        # Presets for pick/place/furnace
        self.q_pick_pre = F(Q_PICK_PRE_NP)
        self.q_pick_seat = F(Q_PICK_SEAT_NP)
        self.q_pick_lift = F(Q_PICK_LIFT_NP)
        self.q_place_carry = F(Q_PLACE_CARRY_NP)
        self.q_place_set = F(Q_PLACE_SET_NP)
        self.q_furn_carry = F(Q_FURN_CARRY_NP)
        self.pick_pre_act = (self.q_pick_pre - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.place_carry_act = (self.q_place_carry - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.furn_carry_act = (self.q_furn_carry - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.tool_r_arm_act = (self.tool_arm_q[:, self.r_arm_idx] - self.default_q[self.r_arm_idx][None, :]) / self.scale[self.r_arm_idx][None, :]

        # Hardware-safe action filter (real G1 PD smoothness + crisp Revo2 finger snap)
        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)
        self.scfg = sf.SafetyConfig(alpha=0.62, rms_rate=0.30, joint_rate=0.70, hand_rate=0.50)
        self.filt = sf.SafeActionFilter(self.scfg, n, NB, NH, self.dev, clip=clip_b)

        # Per-env buffers
        self.task = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.step_cnt = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.w_state = self.walker_ac.init_state(n, self.dev)
        self.w_last = torch.zeros(n, NB, device=self.dev)
        self.w_hist = torch.zeros(n, self.w_hist_len, 210 if self.w_foot_scan else 195, device=self.dev)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.last_pol_act = torch.zeros(n, self.act_dim, device=self.dev)
        self.squat_cur = torch.zeros(n, device=self.dev)
        self.pitch_cur = torch.zeros(n, device=self.dev)

        self.target_pos = torch.zeros(n, 3, device=self.dev)
        self.target_yaw = torch.zeros(n, device=self.dev)
        self.prev_tip = torch.zeros(n, 3, device=self.dev)
        # 11 expressive human upper-body AMP joints: waist(12,13,14) + L shoulder/elbow(15..18) + R shoulder/elbow(22..25)
        # (Excludes frozen P28 legs & Revo2 tool-wrist offsets so AMP discriminator never saturates on un-controlled DOFs!)
        self.amp_jidx = L((12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25))
        self.prev_amp_feat = torch.zeros(n, 22, device=self.dev)
        self.hits = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.armed = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.since_hit = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.peak_tip_z = torch.full((n,), 0.85, device=self.dev)
        self.hold_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.rest_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.item_base_z = torch.zeros(n, device=self.dev)
        self.success = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.succ_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.ever_grasped = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.max_lift_h = torch.zeros(n, device=self.dev)
        self.drop_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.tool_dropped = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.mob_angle = torch.zeros(n, device=self.dev)
        self.mob_omega = torch.zeros(n, device=self.dev)

    def _rand(self, k: int, lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(k, device=self.dev, generator=self.gen)

    def _hand_targets(self, cmd12: torch.Tensor) -> torch.Tensor:
        cmd12 = cmd12.clamp(0.0, 1.0)
        raw = cmd12 @ self.Mh.T
        c_sel = cmd12 @ self.Mh_sel.T
        lin = ((c_sel - self.hand_onset) / (1.0 - self.hand_onset).clamp(min=1e-4)).clamp(0.0, 1.0) * self.hand_closed
        return torch.where(self.hand_onset > 0, lin, raw)

    def amp_feat_now(self) -> torch.Tensor:
        """22-D expressive upper-body AMP feature [q(11), 0.1 * qd(11)] (waist + both shoulders & elbows)."""
        jq = self.qpos[:, self.qadr[self.amp_jidx]]
        jv = self.qvel[:, self.vadr[self.amp_jidx]]
        return torch.cat([jq, 0.1 * jv], dim=-1)

    def fmp_raw_frame(self) -> torch.Tensor:
        """Exact ETH Zurich FMP (arXiv:2611.38630 Table B-2) raw world-frame kinematics before window canonicalization:
        [p_root(3), q_root(4), jq(29), key_pos(5*3=15: lfoot,rfoot,torso,lwrist,rwrist), v_root(3), w_root(3)] -> 57 raw dims."""
        p_r = self.qpos[:, :3]
        q_r = self.qpos[:, 3:7]
        jq = self.qpos[:, self.qadr]
        fpos = self.site[:, self.foot_sids]                       # (N, 2, 3)
        tpos = self.xpos[:, self.torso_bid:self.torso_bid + 1]    # (N, 1, 3)
        wpos = self.site[:, self.grasp_sids]                      # (N, 2, 3)
        kpos = torch.cat([fpos, tpos, wpos], dim=1).reshape(self.n, 15)
        v_r = self.qvel[:, :3]
        w_r = self.qvel[:, 3:6]
        return torch.cat([p_r, q_r, jq, kpos, v_r, w_r], dim=1).nan_to_num(0.0, 20.0, -20.0)

    def fmp_cond_now(self) -> torch.Tensor:
        """ETH Zurich FMP Section IV-D continuous task context in current root heading frame:
        [task_oh(6), target_rel_heading(3), action_phase(1)] -> 10 dims."""
        q_r = self.qpos[:, 3:7]
        p_r = self.qpos[:, :3]
        w, x, y, z = q_r[:, 0], q_r[:, 1], q_r[:, 2], q_r[:, 3]
        cy = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        c, s = torch.cos(cy), torch.sin(cy)
        item_pos, _ = self._active_item_xyz()
        tgt_w = torch.where((self.task == T_PICK_ITEM)[:, None], item_pos, self.target_pos)
        d = tgt_w - p_r
        dx_h = c * d[:, 0] + s * d[:, 1]
        dy_h = -s * d[:, 0] + c * d[:, 1]
        dz_h = d[:, 2]
        tgt_h = torch.stack([dx_h, dy_h, dz_h], dim=1).clamp(-3.0, 3.0)
        is_tool = self.task < 3
        tool_ph = torch.where(
            self.since_hit < 10,
            torch.full((self.n,), 0.70, device=self.dev),
            torch.where(self.armed, torch.zeros(self.n, device=self.dev), torch.full((self.n,), -0.60, device=self.dev)),
        )
        dex_ph = torch.where(
            self.success,
            torch.full((self.n,), 0.80, device=self.dev),
            torch.where(self.ever_grasped | (self.hold_ticks > 0), torch.full((self.n,), 0.25, device=self.dev), torch.full((self.n,), -0.50, device=self.dev)),
        )
        ph = torch.where(is_tool, tool_ph, dex_ph)[:, None]
        t_oh = torch.nn.functional.one_hot(self.task, N_TASKS).float()
        return torch.cat([t_oh, tgt_h, ph], dim=1).nan_to_num(0.0, 5.0, -5.0)

    def reset_all(self, task_override: int | None = None) -> torch.Tensor:
        ids = torch.arange(self.n, device=self.dev)
        self._reset_ids(ids, task_override=task_override)
        obs = self._observe().nan_to_num(0.0, 10.0, -10.0)
        self.hist[:] = obs[:, None, :]
        self.prev_amp_feat[:] = self.amp_feat_now()
        return self.hist.clone()

    def _reset_ids(self, ids: torch.Tensor, task_override: int | None = None) -> None:
        k = int(ids.numel())
        if k == 0:
            return
        if task_override is not None:
            tk = torch.full((k,), int(task_override), dtype=torch.long, device=self.dev)
        else:
            allowed = torch.tensor(self.tasks_allowed, dtype=torch.long, device=self.dev)
            tk = allowed[torch.randint(0, len(allowed), (k,), device=self.dev, generator=self.gen)]
        self.task[ids] = tk

        q0 = self.init_qpos[None, :].expand(k, -1).clone()
        v0 = torch.zeros(k, self.model.nv, device=self.dev)
        mpos_k = self.mpos[ids].clone()
        mquat_k = self.mquat[ids].clone()
        mquat_k[:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)

        # Station mocap defaults
        mpos_k[:, self.mid_chop] = torch.tensor([STATIONS[T_AXE_CHOP][0], STATIONS[T_AXE_CHOP][1], 0.5 * B], device=self.dev)
        mpos_k[:, self.mid_ore] = torch.tensor([STATIONS[T_PICKAXE_MINE][0], STATIONS[T_PICKAXE_MINE][1], 0.5 * B], device=self.dev)
        if self.live_terrain and self.terr_mids is not None:
            for ti_b in range(6):
                mpos_k[:, self.terr_mids[ti_b]] = torch.tensor([0.0, 0.0, PARK_Z], device=self.dev)
        mob_ang = self._rand(k, -0.55, 0.55) if self.dr else torch.zeros(k, device=self.dev)
        mob_rad = self._rand(k, 0.92, 1.15) if self.dr else torch.full((k,), 1.02, device=self.dev)
        mob_om = self._rand(k, -0.45, 0.45) if self.dr else torch.full((k,), 0.28, device=self.dev)
        self.mob_angle[ids] = mob_ang
        self.mob_omega[ids] = mob_om
        sx2, sy2 = STATIONS[T_SWORD_FIGHT]
        mpos_k[:, self.mid_mob, 0] = sx2 + mob_rad * torch.cos(mob_ang)
        mpos_k[:, self.mid_mob, 1] = sy2 + mob_rad * torch.sin(mob_ang)
        mpos_k[:, self.mid_mob, 2] = 0.0

        # Park all 3 tools and 5 items underground first
        for ti in range(3):
            q0[:, self.tq[ti]:self.tq[ti] + 3] = torch.tensor([ti * 0.5, 0.0, PARK_Z], device=self.dev)
            q0[:, self.tq[ti] + 3:self.tq[ti] + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        for ii in range(5):
            q0[:, self.iq[ii]:self.iq[ii] + 3] = torch.tensor([-1.0 - ii * 0.3, 0.0, PARK_Z - 0.5], device=self.dev)
            q0[:, self.iq[ii] + 3:self.iq[ii] + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)

        sx = torch.zeros(k, device=self.dev)
        sy = torch.zeros(k, device=self.dev)
        syaw = torch.zeros(k, device=self.dev)
        tpos = torch.zeros(k, 3, device=self.dev)
        tyaw = torch.zeros(k, device=self.dev)
        base_z = torch.zeros(k, device=self.dev)

        ctrl0 = torch.zeros(k, self.model.nu, device=self.dev)
        ctrl0[:, :NB] = self.default_q

        for tid in range(N_TASKS):
            m_t = tk == tid
            kt = int(m_t.sum().item())
            if kt == 0:
                continue
            idx_m = m_t.nonzero(as_tuple=False).squeeze(-1)
            stx, sty = STATIONS[tid]

            if tid == T_AXE_CHOP:
                if self.live_terrain and self.dr:
                    dx = self._rand(kt, -1.48, -0.88)
                    dy = self._rand(kt, -0.42, 0.42)
                    yaw_j = self._rand(kt, -0.62, 0.62)
                else:
                    dx = self._rand(kt, -1.45, -1.00) if self.dr else torch.full((kt,), -1.18, device=self.dev)
                    dy = self._rand(kt, -0.35, 0.35) if self.dr else torch.zeros(kt, device=self.dev)
                    yaw_j = self._rand(kt, -0.28, 0.28) if self.dr else 0.0
                tz_c = torch.full((kt,), 0.72, device=self.dev)
                if self.live_terrain and self.terr_mids is not None:
                    lay = torch.randint(0, 5, (kt,), device=self.dev, generator=self.gen)
                    # Layout 1: behind-heels 1-block grass terrace (+0.73m)
                    l1 = lay == 1
                    if bool(l1.any()):
                        im1 = idx_m[l1]
                        for bj, oy in enumerate((-B, 0.0, B)):
                            mpos_k[im1, self.terr_mids[bj]] = torch.tensor([stx - 2.68 * B, sty + oy, 0.5 * B], device=self.dev)
                    # Layout 2: 1-wide stone mineshaft walls (+-1.08*B) -> keep dy inside shaft
                    l2 = lay == 2
                    if bool(l2.any()):
                        im2 = idx_m[l2]
                        dy = torch.where(l2, dy.clamp(-0.14, 0.14), dy)
                        coords2 = (
                            (stx - 1.0 * B, sty + 1.08 * B, 0.5 * B), (stx - 2.0 * B, sty + 1.08 * B, 0.5 * B),
                            (stx - 1.0 * B, sty + 1.08 * B, 1.5 * B),
                            (stx - 1.0 * B, sty - 1.08 * B, 0.5 * B), (stx - 2.0 * B, sty - 1.08 * B, 0.5 * B),
                            (stx - 1.0 * B, sty - 1.08 * B, 1.5 * B),
                        )
                        for bj, cxyz in enumerate(coords2):
                            mpos_k[im2, self.terr_mids[bj]] = torch.tensor(cxyz, device=self.dev)
                    # Layout 3: L-corner 1-block grass terrace (behind + one side!)
                    l3 = lay == 3
                    if bool(l3.any()):
                        im3 = idx_m[l3]
                        dy = torch.where(l3, dy.clamp(-0.28, 0.08), dy)
                        coords3 = (
                            (stx - 2.68 * B, sty, 0.5 * B), (stx - 2.68 * B, sty + 1.08 * B, 0.5 * B),
                            (stx - 1.0 * B, sty + 1.08 * B, 0.5 * B), (stx - 2.0 * B, sty + 1.08 * B, 0.5 * B),
                        )
                        for bj, cxyz in enumerate(coords3):
                            mpos_k[im3, self.terr_mids[bj]] = torch.tensor(cxyz, device=self.dev)
                    # Layout 4: raised +1 block target (y+1 trunk at z=1.02-1.18m!) + side terrace
                    l4 = lay == 4
                    if bool(l4.any()):
                        im4 = idx_m[l4]
                        tz_c = torch.where(l4, self._rand(kt, 0.98, 1.18), tz_c)
                        mpos_k[im4, self.terr_mids[0]] = torch.tensor([stx - 2.68 * B, sty, 0.5 * B], device=self.dev)
                        mpos_k[im4, self.terr_mids[1]] = torch.tensor([stx - 2.68 * B, sty - B, 0.5 * B], device=self.dev)
                sx[m_t] = stx + dx
                sy[m_t] = sty + dy
                syaw[m_t] = torch.atan2(-dy, -dx) + yaw_j
                tpos[m_t] = torch.stack([torch.full((kt,), stx - 0.5 * B, device=self.dev), torch.full((kt,), sty, device=self.dev), tz_c], dim=1)
                tyaw[m_t] = 0.0
            elif tid == T_PICKAXE_MINE:
                if self.live_terrain and self.dr:
                    dx = self._rand(kt, -1.48, -0.88)
                    dy = self._rand(kt, -0.42, 0.42)
                    yaw_j = self._rand(kt, -0.62, 0.62)
                else:
                    dx = self._rand(kt, -1.45, -1.00) if self.dr else torch.full((kt,), -1.16, device=self.dev)
                    dy = self._rand(kt, -0.35, 0.35) if self.dr else torch.zeros(kt, device=self.dev)
                    yaw_j = self._rand(kt, -0.28, 0.28) if self.dr else 0.0
                tz_m = torch.full((kt,), 0.85, device=self.dev)
                if self.live_terrain and self.terr_mids is not None:
                    lay = torch.randint(0, 5, (kt,), device=self.dev, generator=self.gen)
                    l1 = lay == 1
                    if bool(l1.any()):
                        im1 = idx_m[l1]
                        for bj, oy in enumerate((-B, 0.0, B)):
                            mpos_k[im1, self.terr_mids[bj]] = torch.tensor([stx - 2.68 * B, sty + oy, 0.5 * B], device=self.dev)
                    # Heavy weight on 1-wide underground stone staircase shaft (lay 2 & 3)!
                    l2 = (lay == 2) | (lay == 3)
                    if bool(l2.any()):
                        im2 = idx_m[l2]
                        dy = torch.where(l2, dy.clamp(-0.14, 0.14), dy)
                        coords2 = (
                            (stx - 1.0 * B, sty + 1.08 * B, 0.5 * B), (stx - 2.0 * B, sty + 1.08 * B, 0.5 * B),
                            (stx - 1.0 * B, sty + 1.08 * B, 1.5 * B),
                            (stx - 1.0 * B, sty - 1.08 * B, 0.5 * B), (stx - 2.0 * B, sty - 1.08 * B, 0.5 * B),
                            (stx - 1.0 * B, sty - 1.08 * B, 1.5 * B),
                        )
                        for bj, cxyz in enumerate(coords2):
                            mpos_k[im2, self.terr_mids[bj]] = torch.tensor(cxyz, device=self.dev)
                    l4 = lay == 4
                    if bool(l4.any()):
                        im4 = idx_m[l4]
                        tz_m = torch.where(l4, self._rand(kt, 0.65, 1.15), tz_m)
                        mpos_k[im4, self.terr_mids[0]] = torch.tensor([stx - 2.68 * B, sty, 0.5 * B], device=self.dev)
                        mpos_k[im4, self.terr_mids[1]] = torch.tensor([stx - 2.68 * B, sty + B, 0.5 * B], device=self.dev)
                sx[m_t] = stx + dx
                sy[m_t] = sty + dy
                syaw[m_t] = torch.atan2(-dy, -dx) + yaw_j
                tpos[m_t] = torch.stack([torch.full((kt,), stx - 0.5 * B, device=self.dev), torch.full((kt,), sty, device=self.dev), tz_m], dim=1)
                tyaw[m_t] = 0.0
            elif tid == T_SWORD_FIGHT:
                dx = self._rand(kt, -0.22, 0.22) if self.dr else torch.zeros(kt, device=self.dev)
                dy = self._rand(kt, -0.22, 0.22) if self.dr else torch.zeros(kt, device=self.dev)
                sx[m_t] = stx + dx
                sy[m_t] = sty + dy
                mx_k = mpos_k[m_t, self.mid_mob, 0]
                my_k = mpos_k[m_t, self.mid_mob, 1]
                syaw[m_t] = torch.atan2(my_k - sy[m_t], mx_k - sx[m_t]) + (self._rand(kt, -0.25, 0.25) if self.dr else 0.0)
                tpos[m_t] = torch.stack([mx_k, my_k, torch.full((kt,), 1.05, device=self.dev)], dim=1)
                tyaw[m_t] = torch.atan2(my_k - sy[m_t], mx_k - sx[m_t])
            elif tid == T_PICK_ITEM:
                dx = self._rand(kt, 0.43, 0.60) if self.dr else torch.full((kt,), 0.48, device=self.dev)
                dy = self._rand(kt, -0.165, -0.115) if self.dr else torch.full((kt,), -0.135, device=self.dev)
                sx[m_t] = stx + dx
                sy[m_t] = sty + dy
                syaw[m_t] = math.pi + (self._rand(kt, -0.14, 0.14) if self.dr else 0.0)
                iz = PICK_TABLE_H + RISER_H + ITEM_HALF + 0.002
                ix_p = stx + 0.14 + (self._rand(kt, -0.015, 0.015) if self.dr else torch.zeros(kt, device=self.dev))
                iy_p = sty + (self._rand(kt, -0.015, 0.015) if self.dr else torch.zeros(kt, device=self.dev))
                q0[idx_m[:, None], self.qadr[self.r_arm_idx]] = self.q_pick_pre[None, :]
                ctrl0[idx_m[:, None], self.r_arm_idx] = self.q_pick_pre[None, :]
                q0[idx_m, self.iq[2]] = ix_p
                q0[idx_m, self.iq[2] + 1] = iy_p
                q0[idx_m, self.iq[2] + 2] = iz
                tpos[m_t] = torch.stack([ix_p, iy_p, torch.full((kt,), iz, device=self.dev)], dim=1)
                tyaw[m_t] = math.pi
                base_z[m_t] = iz
            elif tid == T_PLACE_BLOCK:
                dx = self._rand(kt, 0.48, 0.84) if self.dr else torch.full((kt,), 0.64, device=self.dev)
                dy = self._rand(kt, -0.20, -0.04) if self.dr else torch.full((kt,), -0.12, device=self.dev)
                sx[m_t] = stx + dx
                sy[m_t] = sty + dy
                syaw[m_t] = math.pi + (self._rand(kt, -0.12, 0.12) if self.dr else 0.0)
                q0[idx_m[:, None], self.qadr[self.r_arm_idx]] = self.q_place_carry[None, :]
                ctrl0[idx_m[:, None], self.r_arm_idx] = self.q_place_carry[None, :]
                hc12 = torch.zeros(kt, 12, device=self.dev)
                hc12[:, 6:12] = torch.tensor([0.80, 1.00, 0.95, 0.95, 0.95, 0.95], device=self.dev)
                hq22 = self._hand_targets(hc12)
                q0[idx_m[:, None], self.hand_qadr] = hq22
                ctrl0[idx_m[:, None], self.hand_act] = hq22
                tpos[m_t] = torch.tensor([stx + 0.12, sty, PLACE_TABLE_H + ITEM_HALF], device=self.dev)
                tyaw[m_t] = math.pi
                base_z[m_t] = PLACE_TABLE_H + ITEM_HALF
            elif tid == T_FURNACE_LOAD:
                # Stand in front of open +x furnace face, carrying coal in closed Revo2 hand -> squat & place inside firebox/hearth!
                dx = self._rand(kt, 0.72, 1.02) if self.dr else torch.full((kt,), 0.84, device=self.dev)
                dy = self._rand(kt, -0.18, 0.04) if self.dr else torch.full((kt,), -0.08, device=self.dev)
                sx[m_t] = stx + dx
                sy[m_t] = sty + dy
                syaw[m_t] = math.pi + (self._rand(kt, -0.12, 0.12) if self.dr else 0.0)
                q0[idx_m[:, None], self.qadr[self.r_arm_idx]] = self.q_furn_carry[None, :]
                ctrl0[idx_m[:, None], self.r_arm_idx] = self.q_furn_carry[None, :]
                hc12 = torch.zeros(kt, 12, device=self.dev)
                hc12[:, 6:12] = torch.tensor([0.80, 1.00, 0.95, 0.95, 0.95, 0.95], device=self.dev)
                hq22 = self._hand_targets(hc12)
                q0[idx_m[:, None], self.hand_qadr] = hq22
                ctrl0[idx_m[:, None], self.hand_act] = hq22
                # Target: upper hearth shelf inside hollow stone furnace!
                tpos[m_t] = torch.tensor([stx + 0.08, sty, FURN_HEARTH_Z[0] + ITEM_HALF + 0.01], device=self.dev)
                tyaw[m_t] = math.pi
                base_z[m_t] = FURN_HEARTH_Z[0] + ITEM_HALF

        q0[:, 0] = sx
        q0[:, 1] = sy
        q0[:, 2] = self.stand + 0.015
        q0[:, 3] = torch.cos(0.5 * syaw)
        q0[:, 4] = 0.0
        q0[:, 5] = 0.0
        q0[:, 6] = torch.sin(0.5 * syaw)

        # In live_terrain mode, inject realistic post-jog arrival momentum on tool/place/furnace tasks!
        if self.live_terrain and self.dr:
            m_arr = (tk == T_AXE_CHOP) | (tk == T_PICKAXE_MINE) | (tk == T_SWORD_FIGHT) | (tk == T_PLACE_BLOCK) | (tk == T_FURNACE_LOAD)
            v0[:, 0] = torch.where(m_arr, self._rand(k, -0.32, 0.44), v0[:, 0])
            v0[:, 1] = torch.where(m_arr, self._rand(k, -0.28, 0.28), v0[:, 1])
            v0[:, 5] = torch.where(m_arr, self._rand(k, -0.45, 0.45), v0[:, 5])

        # Seat settled real free-body tools (iron_axe / iron_pickaxe / iron_sword) inside right Revo2 hand (`neq == 0`)!
        for ti in range(3):
            m_ti = tk == ti
            kt = int(m_ti.sum().item())
            if kt == 0:
                continue
            idx_m = m_ti.nonzero(as_tuple=False).squeeze(-1)
            q0[idx_m[:, None], self.qadr] = self.tool_arm_q[ti][None, :]
            ctrl0[idx_m[:, None], :NB] = self.tool_arm_q[ti][None, :]
            q0[idx_m[:, None], self.hand_qadr[11:]] = self.tool_hand_q[ti][None, :]
            hc12 = torch.zeros(kt, 12, device=self.dev)
            hc12[:, 6:12] = self.tool_hold_cmd[None, :]
            ctrl0[idx_m[:, None], self.hand_act] = self._hand_targets(hc12)
            # Rotate settled relative tool pose by robot's spawned root_pos & root_quat!
            rp = q0[idx_m, 0:3]
            rq = q0[idx_m, 3:7]
            p_world = rp + quat_rotate_t(rq, self.tool_pos_rel[ti][None, :].expand(kt, 3))
            q_world = quat_mul_t(rq, self.tool_quat_rel[ti][None, :].expand(kt, 4))
            q0[idx_m, self.tq[ti]:self.tq[ti] + 3] = p_world
            q0[idx_m, self.tq[ti] + 3:self.tq[ti] + 7] = q_world

        self.qpos[ids] = q0
        self.qvel[ids] = v0
        self.mpos[ids] = mpos_k
        self.mquat[ids] = mquat_k
        self.ctrl[ids] = ctrl0
        self.sim.kinematics()

        # Seat carried items for T_PLACE_BLOCK & T_FURNACE_LOAD right inside closed Revo2 grasp site (zero welds!)
        for tid, item_i in ((T_PLACE_BLOCK, 3), (T_FURNACE_LOAD, 4)):
            m_c = tk == tid
            if bool(m_c.any()):
                c_ids = ids[m_c]
                gp = self.site[c_ids, self.grasp_sids[1]]
                self.qpos[c_ids, self.iq[item_i]:self.iq[item_i] + 3] = gp
                self.qpos[c_ids, self.iq[item_i] + 3:self.iq[item_i] + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        self.sim.kinematics()

        self.target_pos[ids] = tpos
        self.target_yaw[ids] = tyaw
        self.item_base_z[ids] = base_z
        self.step_cnt[ids] = 0
        self.hits[ids] = 0
        self.armed[ids] = False  # Always require a genuine human wind-up even before hit #1!
        self.since_hit[ids] = 0
        self.peak_tip_z[ids] = 0.85
        self.hold_ticks[ids] = 0
        self.rest_ticks[ids] = 0
        self.success[ids] = False
        self.succ_ticks[ids] = 0
        self.ever_grasped[ids] = False
        self.max_lift_h[ids] = 0.0
        self.drop_ticks[ids] = 0
        self.tool_dropped[ids] = False
        self.squat_cur[ids] = 0.0
        self.pitch_cur[ids] = 0.0
        self.last_pol_act[ids] = 0.0
        self.w_state[ids] = 0.0
        self.w_last[ids] = 0.0

        # Active tip position init
        tip_all, _ = self._active_tip_and_held()
        self.prev_tip[ids] = tip_all[ids]

        # Reset filter to match spawned arm & hand pose cleanly
        f_body = torch.zeros(k, NB, device=self.dev)
        f_hand = torch.zeros(k, NH, device=self.dev)
        for ti in range(3):
            m_ti = tk == ti
            if bool(m_ti.any()):
                idx_m = m_ti.nonzero(as_tuple=False).squeeze(-1)
                f_body[idx_m[:, None], self.r_arm_idx] = self.tool_r_arm_act[ti][None, :]
                f_hand[idx_m, 6:12] = self.tool_hold_cmd[None, :]
        for tid, preset_act, close_h in (
            (T_PICK_ITEM, self.pick_pre_act, False),
            (T_PLACE_BLOCK, self.place_carry_act, True),
            (T_FURNACE_LOAD, self.furn_carry_act, True),
        ):
            m_x = tk == tid
            if bool(m_x.any()):
                idx_m = m_x.nonzero(as_tuple=False).squeeze(-1)
                f_body[idx_m[:, None], self.r_arm_idx] = preset_act[None, :]
                if close_h:
                    f_hand[idx_m, 6:12] = torch.tensor([0.80, 1.00, 0.95, 0.95, 0.95, 0.95], device=self.dev)
        self.filt.reset(ids, body=f_body, hand=f_hand)

        wo = self._walker_obs(torch.zeros(self.n, 2, device=self.dev), syaw_all=self._cur_yaw())
        self.w_hist[ids] = wo[ids, None, :]

    def _cur_yaw(self) -> torch.Tensor:
        return yaw_of(self.qpos[:, 3:7])

    def _leg_offset(self) -> torch.Tensor:
        off = torch.zeros(self.n, NB, device=self.dev)
        k = self.squat_cur[:, None]
        off[:, self.knee_idx] = k
        off[:, self.hip_idx] = SQUAT_HIP * k
        off[:, self.ankle_idx] = SQUAT_ANKLE * k
        off[:, WAIST_PITCH_IDX] = self.pitch_cur
        return off / self.scale

    def _live_ground_z(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.live_terrain or self.terr_mids is None:
            return torch.zeros_like(x)
        tc = self.mpos[:, self.terr_mids]  # (N, 6, 3)
        half = 0.5 * B
        in_x = (x[:, :, None] - tc[:, None, :, 0]).abs() <= half
        in_y = (y[:, :, None] - tc[:, None, :, 1]).abs() <= half
        active = tc[:, None, :, 2] > -1.0
        top_z = torch.where(in_x & in_y & active, tc[:, None, :, 2] + half, torch.zeros_like(x[:, :, None]))
        return top_z.amax(dim=-1)

    def _walker_obs(self, vel_w: torch.Tensor, syaw_all: torch.Tensor) -> torch.Tensor:
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        jq = s["jq"] - self._leg_offset() * self.scale
        jv = s["jv"].clone()
        jq[:, self.arm_idx] = self.w_last[:, self.arm_idx] * self.scale[self.arm_idx]
        jv[:, self.arm_idx] = 0.0
        s = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s, vel_w, syaw_all)
        if self.live_terrain:
            scan = height_scan(None, 0.0, s, self.w_grid, self.stand, ground=self._live_ground_z)
        else:
            scan = height_scan(self.w_flat, 0.5, s, self.w_grid, self.stand)
        ao = actor_obs(s, cmd, self.w_last, scan)
        if self.w_foot_scan:
            fpos = self.site[:, self.foot_sids]
            g_fn = self._live_ground_z if self.live_terrain else (lambda x, y: torch.zeros_like(x))
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], g_fn, self.site_z0)], dim=1)
        return ao

    def _active_item_xyz(self) -> tuple[torch.Tensor, torch.Tensor]:
        ar = torch.arange(self.n, device=self.dev)
        ii = self.task_to_item[self.task]
        iq_t = self.iq[ii]
        iv_t = self.iv[ii]
        offs = torch.arange(3, device=self.dev)
        pos = self.qpos[ar[:, None], iq_t[:, None] + offs]
        vel = self.qvel[ar[:, None], iv_t[:, None] + offs]
        return pos, vel

    def _active_tip_and_held(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (active_tip_xyz (n,3), tool_held_bool (n,)). For tool tasks uses real tool tip & grip-to-palm dist."""
        ar = torch.arange(self.n, device=self.dev)
        is_tool = self.task < 3
        ti = self.task.clamp(0, 2)
        t_tip = self.site[ar, self.tool_tip_sids[ti]]
        t_grip = self.site[ar, self.tool_grip_sids[ti]]
        rpalm = self.site[:, self.grasp_sids[1]]
        d_grip = (t_grip - rpalm).norm(dim=1)
        held = (~is_tool) | (d_grip < 0.14)
        tip = torch.where(is_tool[:, None], t_tip, rpalm)
        return tip, held

    def _observe(self) -> torch.Tensor:
        q_root = self.qpos[:, 3:7]
        p_root = self.qpos[:, :3]
        ang = quat_rotate_inverse(q_root, self.qvel[:, 3:6]) * 0.25
        grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev).expand(self.n, 3))
        jq = self.qpos[:, self.qadr] - self.default_q
        jv = self.qvel[:, self.vadr] * 0.05
        hq = self.qpos[:, self.hand_qadr] / self.hand_closed.clamp(min=1e-4)
        hv = self.qvel[:, self.hand_vadr] * 0.1
        touch = torch.log1p(self.sdata[:, self.touch_adr].clamp(min=0.0)) * 0.25
        t_oh = torch.nn.functional.one_hot(self.task, N_TASKS).float()

        item_pos, _ = self._active_item_xyz()
        tip_w, held_b = self._active_tip_and_held()
        tgt_w = torch.where((self.task == T_PICK_ITEM)[:, None], item_pos, self.target_pos)
        tgt_b = quat_rotate_inverse(q_root, tgt_w - p_root).clamp(-4.0, 4.0)
        lpalm_b = quat_rotate_inverse(q_root, tgt_w - self.site[:, self.grasp_sids[0]]).clamp(-2.5, 2.5)
        rpalm_b = quat_rotate_inverse(q_root, tgt_w - self.site[:, self.grasp_sids[1]]).clamp(-2.5, 2.5)
        tip_b = quat_rotate_inverse(q_root, tgt_w - tip_w).clamp(-2.5, 2.5)
        dy = self.target_yaw - self._cur_yaw()
        yc = torch.stack([torch.cos(dy), torch.sin(dy)], dim=1)

        r_thumb = self.sdata[:, self.touch_adr[6]]
        r_fings = self.sdata[:, self.touch_adr[7:11]].sum(dim=1)
        grasped_f = ((r_thumb > 0.5) & (r_fings > 0.7) & ((item_pos - self.site[:, self.grasp_sids[1]]).norm(dim=1) < 0.08)).float()
        lifted_f = (item_pos[:, 2] - self.item_base_z).clamp(-0.3, 0.5)
        prog = torch.stack([self.hits.float() / 3.0, self.armed.float(), grasped_f, lifted_f], dim=1)
        ph = (self.step_cnt.float() * self.dt) * (2.0 * math.pi / 1.04)
        ph_sc = torch.stack([torch.sin(ph), torch.cos(ph)], dim=1)

        obs = torch.cat([
            ang, grav, jq, jv, hq, hv, touch, self.last_pol_act, t_oh,
            tgt_b, lpalm_b, rpalm_b, tip_b, held_b.float()[:, None], yc, prog, ph_sc,
        ], dim=1)
        assert obs.shape[1] == self.obs_dim, f"obs dim mismatch: {obs.shape[1]} != {self.obs_dim}"
        return obs

    def step(self, pol_act: torch.Tensor):
        pol_act = pol_act.clamp(-2.5, 2.5)
        prev_act = self.last_pol_act.clone()
        self.last_pol_act = pol_act.clone()
        cur_yaw = self._cur_yaw()
        amp_prev = self.amp_feat_now()

        # Move combat sparring mob smoothly in a human-pace arc around the sword station!
        m_sw = self.task == T_SWORD_FIGHT
        if bool(m_sw.any()):
            self.mob_angle = torch.where(m_sw, self.mob_angle + self.mob_omega * self.dt, self.mob_angle)
            # Gentle bounce within [-1.1, +1.1] rad
            flip = m_sw & (self.mob_angle.abs() > 1.10)
            self.mob_omega = torch.where(flip, -self.mob_omega, self.mob_omega)
            sx2, sy2 = STATIONS[T_SWORD_FIGHT]
            mob_r = 1.02 + 0.14 * torch.sin(self.step_cnt.float() * self.dt * 1.1)
            mx = sx2 + mob_r * torch.cos(self.mob_angle)
            my = sy2 + mob_r * torch.sin(self.mob_angle)
            self.mpos[:, self.mid_mob, 0] = torch.where(m_sw, mx, self.mpos[:, self.mid_mob, 0])
            self.mpos[:, self.mid_mob, 1] = torch.where(m_sw, my, self.mpos[:, self.mid_mob, 1])
            p_r = self.qpos[:, :2]
            self.target_pos[:, 0] = torch.where(m_sw, mx, self.target_pos[:, 0])
            self.target_pos[:, 1] = torch.where(m_sw, my, self.target_pos[:, 1])
            self.target_pos[:, 2] = torch.where(m_sw, torch.full_like(mx, 1.05), self.target_pos[:, 2])
            self.target_yaw = torch.where(m_sw, torch.atan2(my - p_r[:, 1], mx - p_r[:, 0]), self.target_yaw)

        # 1. Decode locomotion & human squat/waist commands (allows smooth footwork + crisp back-step recoil recovery!)
        vx_lo = -0.55 if self.live_terrain else -0.35
        vx_hi = 0.72 if self.live_terrain else 0.85
        vx_b = (0.85 * torch.tanh(pol_act[:, 0])).clamp(vx_lo, vx_hi)
        vy_b = (0.45 * torch.tanh(pol_act[:, 1])).clamp(-0.45, 0.45)
        dyaw = (0.85 * torch.tanh(pol_act[:, 2])).clamp(-0.85, 0.85)
        speed_b = torch.hypot(vx_b, vy_b)
        move_m = speed_b > 0.14
        vx_b = torch.where(move_m, vx_b, torch.zeros_like(vx_b))
        vy_b = torch.where(move_m, vy_b, torch.zeros_like(vy_b))
        cy, sy = torch.cos(cur_yaw), torch.sin(cur_yaw)
        vel_w = torch.stack([cy * vx_b - sy * vy_b, sy * vx_b + cy * vy_b], dim=1)
        des_yaw = cur_yaw + dyaw

        # Natural human squat (neutral pol_act=0 stays rock-solid upright; >0 smoothly squats up to 0.72 rad for furnace/pick!)
        max_sq = torch.where(self.task == T_FURNACE_LOAD, 0.72, 0.45)
        sq_t = torch.where(move_m, torch.zeros_like(pol_act[:, 3]), max_sq * torch.tanh(pol_act[:, 3]).clamp(min=0.0))
        pt_t = torch.where(move_m, torch.zeros_like(pol_act[:, 4]), 0.24 * torch.tanh(pol_act[:, 4])).clamp(-0.10, 0.36)
        self.squat_cur = self.squat_cur + (sq_t - self.squat_cur).clamp(-0.018, 0.018)
        self.pitch_cur = self.pitch_cur + (pt_t - self.pitch_cur).clamp(-0.012, 0.012)

        with torch.no_grad():
            wo = self._walker_obs(vel_w, des_yaw)
            self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
            wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
            w_body = wd.mean.clamp(-10.0, 10.0)
            self.w_last = w_body.clone()

        body_act = w_body + self._leg_offset()
        up_cmd = pol_act[:, 5:20].clone()
        # Center tool right-arm around settled ready-guard pose & dexterous tasks around ready presets (zero tick-1 jerk!)
        for ti in range(3):
            mt = self.task == ti
            if bool(mt.any()):
                up_cmd[mt, 8:15] = up_cmd[mt, 8:15] + self.tool_r_arm_act[ti][None, :]
        for tid, preset_act in (
            (T_PICK_ITEM, self.pick_pre_act),
            (T_PLACE_BLOCK, self.place_carry_act),
            (T_FURNACE_LOAD, self.furn_carry_act),
        ):
            mt = self.task == tid
            if bool(mt.any()):
                up_cmd[mt, 8:15] = up_cmd[mt, 8:15] + preset_act[None, :]
        body_act[:, self.up_idx] = up_cmd

        # Revo2 hand commands in [-1, +1] (SafeActionFilter maps -1 open .. +1 closed -> [0, 1]!):
        # - On tool tasks (0,1,2): centered around proven Phase-4 palm-cradle hold + learned fine squeeze (strict neq==0!)
        # - On dexterous item tasks (3,4,5): eigengrasp power-grasp synergy for crisp open/close!
        is_tool = self.task < 3
        l_hand = (0.75 * pol_act[:, 20:21] + 0.25 * pol_act[:, 20:26]).clamp(-1.0, 1.0)
        r_tool_01 = (self.tool_hold_cmd[None, :] + 0.22 * torch.tanh(pol_act[:, 26:32])).clamp(0.0, 1.0)
        r_tool = (2.0 * r_tool_01 - 1.0).clamp(-1.0, 1.0)
        r_raw = 0.75 * pol_act[:, 26:27] + 0.25 * pol_act[:, 26:32]
        r_bias = torch.where(self.task == T_PICK_ITEM, -0.35, 1.15)[:, None]
        r_item = torch.tanh(2.0 * r_raw + r_bias).clamp(-1.0, 1.0)
        r_hand = torch.where(is_tool[:, None], r_tool, r_item)
        hand_cmd = torch.cat([l_hand, r_hand], dim=1)

        body_f, hand_f = self.filt(torch.cat([body_act, hand_cmd], dim=1))
        q_tgt = (self.default_q + body_f * self.scale).clamp(self.lo, self.hi)
        self.ctrl[:, :NB] = q_tgt
        self.ctrl[:, self.hand_act] = self._hand_targets(hand_f)

        # Physics substeps at exact 50 Hz control rate (decim=10 x 2ms = 20ms, matching P28 & Revo2!)
        tree_peak = torch.zeros(self.n, device=self.dev)
        ore_peak = torch.zeros(self.n, device=self.dev)
        mob_peak = torch.zeros(self.n, device=self.dev)
        with wp.ScopedDevice(self.sim.device):
            for _ in range(self.decim):
                mjw.step(self.sim.m, self.sim.d)
                tree_peak = torch.maximum(tree_peak, self.sdata[:, self.sadr_tree].nan_to_num(0.0, 1e4, 0.0))
                ore_peak = torch.maximum(ore_peak, self.sdata[:, self.sadr_ore].nan_to_num(0.0, 1e4, 0.0))
                mob_peak = torch.maximum(mob_peak, self.sdata[:, self.sadr_mob].nan_to_num(0.0, 1e4, 0.0))

        # Strict MuJoCo-Warp contact-explosion / NaN sanitizer (check root vel, never fast Revo2 finger contacts!)
        bad_sim = (
            (~torch.isfinite(self.qpos).all(dim=1))
            | (~torch.isfinite(self.qvel).all(dim=1))
            | (self.qpos[:, :3].abs().amax(dim=1) > 25.0)
            | (self.qvel[:, :6].abs().amax(dim=1) > 50.0)
        )
        if bool(bad_sim.any()):
            b_ids = bad_sim.nonzero(as_tuple=False).squeeze(-1)
            self.qpos[b_ids] = self.init_qpos[None, :]
            self.qvel[b_ids] = 0.0
            self.sim.kinematics()

        self.step_cnt += 1
        amp_next = self.amp_feat_now().nan_to_num(0.0, 10.0, -10.0)
        amp_trans = torch.cat([amp_prev.nan_to_num(0.0, 10.0, -10.0), amp_next], dim=-1)
        self.prev_amp_feat = amp_next

        # Kinematics & health checks
        p_root = self.qpos[:, :3]
        q_root = self.qpos[:, 3:7]
        grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev).expand(self.n, 3))
        upright = (-grav[:, 2]).clamp(-1.0, 1.0)
        q_torso = self.xquat[:, self.torso_bid]
        torso_up = (1.0 - 2.0 * (q_torso[:, 1].square() + q_torso[:, 2].square())).clamp(-1.0, 1.0)
        eff_up = torch.minimum(upright, torso_up)
        min_z = torch.where(self.task == T_FURNACE_LOAD, 0.36, 0.48)
        if self.live_terrain:
            # Tabletop pick_item intentionally leans chest over table; enforce strict torso_up<0.58 on all 5 live survival tasks!
            fell = (p_root[:, 2] < min_z) | (upright < 0.65) | ((self.task != T_PICK_ITEM) & (torso_up < 0.58))
        else:
            fell = (p_root[:, 2] < min_z) | (upright < 0.65)

        tip_pos, held_now = self._active_tip_and_held()
        tip_spd = (tip_pos - self.prev_tip).norm(dim=1) / self.dt
        self.prev_tip = tip_pos.clone()
        rpalm = self.site[:, self.grasp_sids[1]]
        item_pos, item_vel = self._active_item_xyz()
        root_vz = self.qvel[:, 2]

        # Hardware-safe sim2real smoothness + balance-first posture + tool retention reward
        act_rate = (pol_act - prev_act).square().mean(dim=1)
        rem_b = (0.08 * (self.max_steps - self.step_cnt).clamp(min=0).float()) if self.live_terrain else 0.0
        if self.live_terrain:
            d_face_xy_all = (p_root[:, :2] - self.target_pos[:, :2]).norm(dim=1)
            is_cm = (self.task == T_AXE_CHOP) | (self.task == T_PICKAXE_MINE)
            jam_pen = is_cm.float() * (0.54 - d_face_xy_all).clamp(min=0.0)
            lean_pen = (self.task != T_PICK_ITEM).float() * (0.82 - torso_up).clamp(min=0.0)
            rew = (
                0.45 * eff_up * self.dt
                - 2.60 * lean_pen * self.dt
                - 5.00 * jam_pen * self.dt
                + 0.60 * is_tool.float() * held_now.float() * (~fell).float() * self.dt
                - 0.30 * act_rate * self.dt
                - 0.04 * pol_act[:, 5:20].square().mean(dim=1) * self.dt
            )
        else:
            rew = (
                0.35 * upright * self.dt
                + 0.80 * is_tool.float() * held_now.float() * (~fell).float() * self.dt
                - 0.28 * act_rate * self.dt
                - 0.04 * pol_act[:, 5:20].square().mean(dim=1) * self.dt
            )
        # Tool retention penalty if robot drops its real physical axe / pickaxe / sword!
        dropped_now = is_tool & (~held_now)
        self.tool_dropped |= dropped_now
        rew = rew - (3.5 if self.live_terrain else 2.0) * dropped_now.float() * self.dt

        self.since_hit += 1
        jq_all = self.qpos[:, self.qadr]
        waist_yaw_q = jq_all[:, WAIST_YAW_IDX]
        r_sh_pitch_q = jq_all[:, R_ARM_IDX[0]]  # negative = arm raised overhead!

        # ---- TASK 0: AXE_CHOP (REAL FREE-BODY IRON AXE — FULL HUMAN WIND-UP -> CHOP ARC!) ----
        m0 = self.task == T_AXE_CHOP
        if bool(m0.any()):
            stx, sty = STATIONS[T_AXE_CHOP]
            d_stand = ((p_root[:, 0] - (stx - 1.12)) ** 2 + (p_root[:, 1] - sty) ** 2).sqrt()
            d_tip = (tip_pos - self.target_pos).norm(dim=1)
            # Mandatory >=0.36s cadence + reachable 1.30m-G1 backswing / raised wind-up + one-shot just_armed bonus!
            wound_0 = (self.since_hit >= 18) & (d_tip > 0.44) & ((r_sh_pitch_q < -0.75) | (waist_yaw_q < -0.20) | (tip_pos[:, 2] > 1.18))
            just_arm0 = m0 & (~self.armed) & wound_0 & held_now & (~fell) & (self.hits < 3)
            self.armed = torch.where(m0 & wound_0, torch.ones_like(self.armed), self.armed)
            hit_now = m0 & (~fell) & held_now & self.armed & (tree_peak > 40.0) & (tip_spd > 2.2) & (root_vz > -0.3) & (self.hits < 3)
            self.hits = torch.where(hit_now, self.hits + 1, self.hits)
            self.armed = torch.where(hit_now, torch.zeros_like(self.armed), self.armed)
            self.since_hit = torch.where(hit_now, torch.zeros_like(self.since_hit), self.since_hit)
            just_broke = hit_now & (self.hits == 3)
            if bool(just_broke.any()):
                jb = just_broke.nonzero(as_tuple=False).squeeze(-1)
                self.mpos[jb, self.mid_chop, 2] = PARK_Z
                self.qpos[jb, self.iq[0]] = stx - 0.15
                self.qpos[jb, self.iq[0] + 1] = sty
                self.qpos[jb, self.iq[0] + 2] = 0.45
                self.qvel[jb, self.iv[0]:self.iv[0] + 6] = 0.0
                self.success[jb] = True
            near = (d_stand < 0.48).float()
            wind_sh0 = (0.6 * d_tip.clamp(0.0, 0.55) + 0.7 * (tip_pos[:, 2] - 0.85).clamp(0.0, 0.45) + 0.6 * (-r_sh_pitch_q - 0.30).clamp(0.0, 0.7))
            r0 = (
                1.8 * torch.exp(-2.0 * d_stand) * self.dt
                + 0.7 * near * held_now.float() * (~self.armed).float() * wind_sh0 * self.dt
                + 2.5 * near * just_arm0.float()
                + 2.4 * near * held_now.float() * self.armed.float() * torch.exp(-2.6 * d_tip) * self.dt
                + 0.10 * near * held_now.float() * self.armed.float() * tree_peak.clamp(max=80.0) * (tip_spd > 1.5).float() * self.dt
                + 8.5 * hit_now.float()
                + (16.0 + rem_b) * just_broke.float()
            )
            rew = torch.where(m0, rew + r0, rew)

        # ---- TASK 1: PICKAXE_MINE (REAL FREE-BODY IRON PICKAXE — FULL OVERHEAD HUMAN SWING!) ----
        m1 = self.task == T_PICKAXE_MINE
        if bool(m1.any()):
            stx, sty = STATIONS[T_PICKAXE_MINE]
            d_stand = ((p_root[:, 0] - (stx - 1.12)) ** 2 + (p_root[:, 1] - sty) ** 2).sqrt()
            d_tip = (tip_pos - self.target_pos).norm(dim=1)
            self.peak_tip_z = torch.where(m1, torch.maximum(self.peak_tip_z, tip_pos[:, 2]), self.peak_tip_z)
            # Mandatory >=0.40s cadence + genuine overhead raise on 1.30m G1 (pick tip > 1.28 m AND shoulder < -0.82 rad!)
            wound_1 = (self.since_hit >= 20) & (self.peak_tip_z > 1.28) & (r_sh_pitch_q < -0.82) & (d_tip > 0.42)
            just_arm1 = m1 & (~self.armed) & wound_1 & held_now & (~fell) & (self.hits < 3)
            self.armed = torch.where(m1 & wound_1, torch.ones_like(self.armed), self.armed)
            hit_now = m1 & (~fell) & held_now & self.armed & (ore_peak > 40.0) & (tip_spd > 2.2) & (root_vz > -0.3) & (self.hits < 3)
            self.hits = torch.where(hit_now, self.hits + 1, self.hits)
            self.armed = torch.where(hit_now, torch.zeros_like(self.armed), self.armed)
            self.since_hit = torch.where(hit_now, torch.zeros_like(self.since_hit), self.since_hit)
            self.peak_tip_z = torch.where(hit_now, torch.full_like(self.peak_tip_z, 0.80), self.peak_tip_z)
            just_broke = hit_now & (self.hits == 3)
            if bool(just_broke.any()):
                jb = just_broke.nonzero(as_tuple=False).squeeze(-1)
                self.mpos[jb, self.mid_ore, 2] = PARK_Z
                self.qpos[jb, self.iq[1]] = stx - 0.12
                self.qpos[jb, self.iq[1] + 1] = sty
                self.qpos[jb, self.iq[1] + 2] = 0.42
                self.qvel[jb, self.iv[1]:self.iv[1] + 6] = 0.0
                self.success[jb] = True
            near = (d_stand < 0.48).float()
            wind_sh1 = (0.9 * (tip_pos[:, 2] - 0.85).clamp(0.0, 0.55) + 0.8 * (-r_sh_pitch_q - 0.35).clamp(0.0, 0.8) + 0.5 * d_tip.clamp(0.0, 0.50))
            r1 = (
                1.8 * torch.exp(-2.0 * d_stand) * self.dt
                + 0.7 * near * held_now.float() * (~self.armed).float() * wind_sh1 * self.dt
                + 2.5 * near * just_arm1.float()
                + 2.6 * near * held_now.float() * self.armed.float() * torch.exp(-2.6 * d_tip) * self.dt
                + 0.10 * near * held_now.float() * self.armed.float() * ore_peak.clamp(max=80.0) * (tip_spd > 1.5).float() * self.dt
                + 8.5 * hit_now.float()
                + (16.0 + rem_b) * just_broke.float()
            )
            rew = torch.where(m1, rew + r1, rew)

        # ---- TASK 2: SWORD_FIGHT (REAL FREE-BODY IRON SWORD — FULL HUMAN SLASH ARCS vs MOVING MOB!) ----
        m2 = self.task == T_SWORD_FIGHT
        if bool(m2.any()):
            mob_xy = self.mpos[:, self.mid_mob, :2]
            d_mob = (p_root[:, :2] - mob_xy).norm(dim=1)
            d_spacing = (d_mob - 1.02).abs()  # Ideal human sword range ~1.02 m!
            yaw_to_mob = torch.atan2(mob_xy[:, 1] - p_root[:, 1], mob_xy[:, 0] - p_root[:, 0])
            yaw_err = torch.atan2(torch.sin(cur_yaw - yaw_to_mob), torch.cos(cur_yaw - yaw_to_mob)).abs()
            d_tip = (tip_pos - self.target_pos).norm(dim=1)
            # Mandatory >=0.36s cadence + genuine wind-up clear of mob + one-shot just_armed bonus!
            wound_2 = (self.since_hit >= 18) & (d_tip > 0.46) & ((r_sh_pitch_q < -0.75) | (waist_yaw_q.abs() > 0.22) | (tip_pos[:, 2] > 1.24))
            just_arm2 = m2 & (~self.armed) & wound_2 & held_now & (~fell) & (self.hits < 3)
            self.armed = torch.where(m2 & wound_2, torch.ones_like(self.armed), self.armed)
            hit_now = m2 & (~fell) & held_now & self.armed & (mob_peak > 22.0) & (tip_spd > 2.4) & (root_vz > -0.3) & (self.hits < 3)
            self.hits = torch.where(hit_now, self.hits + 1, self.hits)
            self.armed = torch.where(hit_now, torch.zeros_like(self.armed), self.armed)
            self.since_hit = torch.where(hit_now, torch.zeros_like(self.since_hit), self.since_hit)
            just_won = hit_now & (self.hits == 3)
            if bool(just_won.any()):
                jw = just_won.nonzero(as_tuple=False).squeeze(-1)
                self.success[jw] = True
            in_range = (d_spacing < 0.38).float()
            wind_sh2 = (0.6 * d_tip.clamp(0.0, 0.55) + 0.6 * (tip_pos[:, 2] - 0.85).clamp(0.0, 0.50) + 0.6 * waist_yaw_q.abs().clamp(0.0, 0.55))
            r2 = (
                1.6 * torch.exp(-2.4 * d_spacing) * torch.exp(-2.0 * yaw_err) * self.dt
                + 0.7 * in_range * held_now.float() * (~self.armed).float() * wind_sh2 * self.dt
                + 2.5 * in_range * just_arm2.float()
                + 2.4 * in_range * held_now.float() * self.armed.float() * torch.exp(-2.5 * d_tip) * self.dt
                + 0.10 * in_range * held_now.float() * self.armed.float() * mob_peak.clamp(max=60.0) * (tip_spd > 1.6).float() * self.dt
                + 8.5 * hit_now.float()
                + (16.0 + rem_b) * just_won.float()
            )
            rew = torch.where(m2, rew + r2, rew)

        # ---- TASK 3: PICK_ITEM (BELLMAN-STRICT REAL-CONTACT REVO2 GRASP + SMOOTH LIFT, neq == 0) ----
        m3 = self.task == T_PICK_ITEM
        if bool(m3.any()):
            stx, sty = STATIONS[T_PICK_ITEM]
            d_stand = ((p_root[:, 0] - (stx + 0.46)) ** 2 + (p_root[:, 1] - (sty - 0.135)) ** 2).sqrt()
            yaw_err = torch.atan2(torch.sin(cur_yaw - math.pi), torch.cos(cur_yaw - math.pi)).abs()
            d_palm = (rpalm - item_pos).norm(dim=1)
            r_thumb = self.sdata[:, self.touch_adr[6]]
            r_fings = self.sdata[:, self.touch_adr[7:11]].sum(dim=1)
            r_palm_t = self.sdata[:, self.touch_adr[11]]
            any_touch = (r_thumb > 0.3) | (r_fings > 0.4) | (r_palm_t > 0.4)
            real_grasp = m3 & (r_thumb > 0.45) & (r_fings > 0.55) & (d_palm < 0.082)
            lift_h = (item_pos[:, 2] - self.item_base_z).clamp(min=0.0)
            knocked_off = m3 & (item_pos[:, 2] < PICK_TABLE_H - 0.10)
            lifted_now = m3 & (~fell) & real_grasp & (lift_h > 0.10)
            self.hold_ticks = torch.where(lifted_now, self.hold_ticks + 1, torch.where(m3, torch.zeros_like(self.hold_ticks), self.hold_ticks))
            just_won = m3 & (~self.success) & (self.hold_ticks >= 12)
            self.success |= just_won

            # One-shot grasp milestone + telescopic lift potential + 3-stage PRE -> SEAT -> LIFT + keep hand OPEN until in_pocket!
            first_grasp = m3 & (~fell) & real_grasp & (~self.ever_grasped)
            self.ever_grasped |= first_grasp
            eff_lift = torch.where(real_grasp | any_touch, lift_h.clamp(max=0.22), torch.zeros_like(lift_h))
            dlift = (eff_lift - self.max_lift_h).clamp(min=0.0)
            self.max_lift_h = torch.where(m3 & (~fell), torch.maximum(self.max_lift_h, eff_lift), self.max_lift_h)

            q_rarm = jq_all[:, self.r_arm_idx]
            r_close_mean = hand_f[:, 6:12].mean(dim=1)
            near_st = (d_stand < 0.24) & (yaw_err < 0.35)
            grasped_stage = real_grasp | (any_touch & (r_close_mean > 0.55) & (d_palm < 0.082))
            q_ref = torch.where(
                grasped_stage[:, None],
                self.q_pick_lift[None, :],
                torch.where(near_st[:, None], self.q_pick_seat[None, :], self.q_pick_pre[None, :]),
            )
            in_pocket = (d_palm < 0.056) | ((d_palm < 0.072) & ((r_palm_t > 0.20) | (r_fings > 0.45)))
            h_ref = torch.where(grasped_stage | (near_st & in_pocket), torch.full_like(r_close_mean, 0.98), torch.zeros_like(r_close_mean))
            q_ref_err = (q_rarm - q_ref).square().mean(dim=1) + 0.5 * waist_yaw_q.square()
            h_ref_err = (r_close_mean - h_ref).abs()
            r_arm_v2 = self.qvel[:, self.vadr[self.r_arm_idx]].square().mean(dim=1).clamp(max=25.0)
            gentle_pen = ((d_palm < 0.14) & (~real_grasp) & (~knocked_off)).float() * (tip_spd - 0.55).clamp(min=0.0, max=2.0)

            # BELLMAN-STRICT PICK: zero hold-on-table farming! Once grasped, holding at lift_h<0.08 costs -2.0/s; lifting earns +120*dlift + 95 win!
            not_yet_grasped = (~self.ever_grasped).float()
            r3 = (
                0.35 * torch.exp(-3.0 * d_stand) * self.dt
                + 0.20 * torch.exp(-3.5 * yaw_err) * self.dt
                + 0.85 * torch.exp(-3.5 * q_ref_err) * self.dt
                + 0.90 * torch.exp(-4.5 * h_ref_err) * self.dt
                + 0.80 * not_yet_grasped * near_st.float() * (torch.exp(-3.0 * d_palm) + torch.exp(-12.0 * d_palm)) * self.dt
                + 3.00 * not_yet_grasped * (near_st & in_pocket).float() * r_close_mean * self.dt
                + 1.50 * not_yet_grasped * (d_palm < 0.088).float() * (torch.log1p(r_thumb.clamp(0.0, 20.0)) + torch.log1p(r_fings.clamp(0.0, 20.0))) * self.dt
                - 2.00 * (self.ever_grasped & (lift_h < 0.08)).float() * self.dt
                + 18.0 * real_grasp.float() * (lift_h / 0.14).clamp(0.0, 1.2) * self.dt
                + 30.0 * lifted_now.float() * self.dt
                + 22.0 * first_grasp.float()
                + 130.0 * dlift
                - 0.35 * gentle_pen * self.dt
                - 0.08 * r_arm_v2 * self.dt
                - 3.0 * knocked_off.float() * self.dt
                + 95.0 * just_won.float()
            )
            rew = torch.where(m3, rew + r3, rew)
            self.drop_ticks = torch.where(m3 & knocked_off, self.drop_ticks + 1, torch.where(m3, torch.zeros_like(self.drop_ticks), self.drop_ticks))

        # ---- TASK 4: PLACE_BLOCK (REAL-CONTACT REVO2 CARRY -> CLEAN RELEASE ON CRAFTING PAD) ----
        m4 = self.task == T_PLACE_BLOCK
        if bool(m4.any()):
            stx, sty = STATIONS[T_PLACE_BLOCK]
            d_stand = ((p_root[:, 0] - (stx + 0.48)) ** 2 + (p_root[:, 1] - (sty - 0.08)) ** 2).sqrt()
            d_item_tgt = (item_pos[:, :2] - self.target_pos[:, :2]).norm(dim=1)
            item_spd = item_vel.norm(dim=1)
            r_open = (1.0 - hand_f[:, 8:12].mean(dim=1)).clamp(0.0, 1.0)
            d_palm_item = (rpalm - item_pos).norm(dim=1)
            on_pad = (
                m4 & (d_item_tgt < 0.16)
                & (item_pos[:, 2] > PLACE_TABLE_H - 0.01) & (item_pos[:, 2] < PLACE_TABLE_H + 0.09)
                & (item_spd < 0.12) & ((r_open > 0.45) | (d_palm_item > 0.065)) & (~fell)
            )
            self.rest_ticks = torch.where(on_pad, self.rest_ticks + 1, torch.where(m4, torch.zeros_like(self.rest_ticks), self.rest_ticks))
            just_won = m4 & (~self.success) & (self.rest_ticks >= 8)
            self.success |= just_won
            over_pad = (d_item_tgt < 0.18).float()
            dropped_floor = m4 & (item_pos[:, 2] < PLACE_TABLE_H - 0.22)
            r4 = (
                1.8 * torch.exp(-2.4 * d_stand) * self.dt
                + 4.0 * torch.exp(-4.5 * d_item_tgt) * self.dt
                + 3.5 * over_pad * r_open * self.dt
                + 5.5 * on_pad.float() * self.dt
                + (18.0 + rem_b) * just_won.float()
                - 3.5 * dropped_floor.float() * self.dt
            )
            rew = torch.where(m4, rew + r4, rew)

        # ---- TASK 5: FURNACE_LOAD (HUMAN SQUAT + REAL-CONTACT LOAD INTO HOLLOW STONE FURNACE) ----
        m5 = self.task == T_FURNACE_LOAD
        if bool(m5.any()):
            stx, sty = STATIONS[T_FURNACE_LOAD]
            d_stand = ((p_root[:, 0] - (stx + 0.62)) ** 2 + (p_root[:, 1] - (sty - 0.06)) ** 2).sqrt()
            d_item_tgt = (item_pos - self.target_pos).norm(dim=1)
            item_spd = item_vel.norm(dim=1)
            r_open = (1.0 - hand_f[:, 8:12].mean(dim=1)).clamp(0.0, 1.0)
            d_palm_item = (rpalm - item_pos).norm(dim=1)
            in_furn = (
                m5 & (~fell)
                & (item_pos[:, 0] > stx - 0.32) & (item_pos[:, 0] < stx + 0.34)
                & ((item_pos[:, 1] - sty).abs() < 0.26)
                & (item_pos[:, 2] > FURN_FIREBOX_Z[0] - 0.02) & (item_pos[:, 2] < FURN_HEARTH_Z[1] + 0.04)
                & (item_spd < 0.14) & ((r_open > 0.45) | (d_palm_item > 0.065))
            )
            self.rest_ticks = torch.where(in_furn, self.rest_ticks + 1, torch.where(m5, torch.zeros_like(self.rest_ticks), self.rest_ticks))
            just_won = m5 & (~self.success) & (self.rest_ticks >= 8)
            self.success |= just_won
            near_f = (d_item_tgt < 0.24).float()
            r5 = (
                1.8 * torch.exp(-2.4 * d_stand) * self.dt
                + 4.5 * torch.exp(-4.0 * d_item_tgt) * self.dt
                + 3.0 * near_f * r_open * self.dt
                + 5.5 * in_furn.float() * self.dt
                + (18.0 + rem_b) * just_won.float()
            )
            rew = torch.where(m5, rew + r5, rew)

        # Real live-run impact recoil & random footing disturbance injection (common-frame recoil so held tool moves with robot, zero phantom finger rip!)
        if self.live_terrain and self.dr:
            any_tool_hit = is_tool & (self.since_hit == 0) & (~fell) & (~self.success)
            if bool(any_tool_hit.any()):
                hi = any_tool_hit.nonzero(as_tuple=False).squeeze(-1)
                k_h = int(hi.numel())
                away = p_root[hi, :2] - self.target_pos[hi, :2]
                away_u = away / away.norm(dim=1, keepdim=True).clamp(min=1e-4)
                side_u = torch.stack([-away_u[:, 1], away_u[:, 0]], dim=1)
                dv_b = self._rand(k_h, 0.16, 0.30)[:, None] * away_u + self._rand(k_h, -0.16, 0.16)[:, None] * side_u
                self.qvel[hi, 0:2] = self.qvel[hi, 0:2] + dv_b
                self.qvel[hi, 5] = self.qvel[hi, 5] + self._rand(k_h, -0.45, 0.45)
                # Apply matching common-frame recoil dv_b to the held free-body tool so Newton's 1st law doesn't artificially rip it out of Revo2 fingers!
                ti_h = self.task[hi].clamp(0, 2)
                tv_h = self.tv[ti_h]
                self.qvel[hi, tv_h] = self.qvel[hi, tv_h] + dv_b[:, 0]
                self.qvel[hi, tv_h + 1] = self.qvel[hi, tv_h + 1] + dv_b[:, 1]
            push_m = (~fell) & (~self.success) & (self.task != T_PICK_ITEM) & (torch.rand(self.n, device=self.dev, generator=self.gen) < 0.010)
            if bool(push_m.any()):
                pi = push_m.nonzero(as_tuple=False).squeeze(-1)
                k_p = int(pi.numel())
                dp = torch.stack([self._rand(k_p, -0.14, 0.14), self._rand(k_p, -0.14, 0.14)], dim=1)
                self.qvel[pi, 0:2] = self.qvel[pi, 0:2] + dp
                m_pt = self.task[pi] < 3
                if bool(m_pt.any()):
                    pi_t = pi[m_pt]
                    tv_p = self.tv[self.task[pi_t].clamp(0, 2)]
                    self.qvel[pi_t, tv_p] = self.qvel[pi_t, tv_p] + dp[m_pt, 0]
                    self.qvel[pi_t, tv_p + 1] = self.qvel[pi_t, tv_p + 1] + dp[m_pt, 1]

        # Termination
        self.succ_ticks = torch.where(self.success, self.succ_ticks + 1, torch.zeros_like(self.succ_ticks))
        done_succ = self.success & (self.succ_ticks >= (self.eval_hold_ticks if self.eval_hold_ticks > 0 else 15))
        timeout = self.step_cnt >= self.max_steps
        # End early if tool dropped OR pick_item cobblestone knocked off table for 25 ticks (0.5 s)
        self.drop_ticks = torch.where(dropped_now, self.drop_ticks + 1, torch.where(is_tool, torch.zeros_like(self.drop_ticks), self.drop_ticks))
        done_drop = (is_tool | (self.task == T_PICK_ITEM)) & (self.drop_ticks >= 25)
        rew = torch.where(fell, rew - (15.0 if self.live_terrain else 6.0), rew)
        rew = torch.where(done_drop, rew - (9.0 if self.live_terrain else 4.0), rew)
        rew = torch.where(bad_sim, torch.full_like(rew, -2.0), rew).nan_to_num(0.0, 50.0, -50.0)
        done = fell | done_succ | timeout | done_drop | bad_sim

        jv_rms = self.qvel[:, self.vadr].square().mean(dim=1).sqrt().clamp(max=50.0)
        r_reg = torch.exp(-(pol_act - prev_act).square().sum(dim=1) / 9.0) * torch.exp(-(jv_rms / 10.0).square())

        info = {
            "task": self.task.clone(),
            "success": self.success.clone(),
            "fell": fell.clone(),
            "timeout": timeout.clone(),
            "hits": self.hits.clone(),
            "held": held_now.clone(),
            "amp_trans": amp_trans,
            "fmp_raw": self.fmp_raw_frame(),
            "fmp_cond": self.fmp_cond_now(),
            "r_reg": r_reg.nan_to_num(0.0, 1.0, 0.0),
            "tree_peak": tree_peak,
            "ore_peak": ore_peak,
            "mob_peak": mob_peak,
            "tip_spd": tip_spd,
        }

        if bool(done.any()):
            d_ids = done.nonzero(as_tuple=False).squeeze(-1)
            self._reset_ids(d_ids)

        obs = self._observe().nan_to_num(0.0, 10.0, -10.0)
        if bool(done.any()):
            self.hist[d_ids] = obs[d_ids, None, :]
            self.prev_amp_feat[d_ids] = self.amp_feat_now()[d_ids]
        not_d = ~done
        if bool(not_d.any()):
            self.hist[not_d] = torch.cat([self.hist[not_d, 1:], obs[not_d, None, :]], dim=1)

        return self.hist.clone(), rew, done.float(), timeout.float(), info
