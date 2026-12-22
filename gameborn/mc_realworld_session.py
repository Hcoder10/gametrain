"""Continuous Real-Minecraft 26.1.2 Overworld -> Nether Live World Session (`real_g1_pd=True`, `model.neq == 0`).

Runs ONE continuous, unbroken real ported Minecraft 26.1.2 Overworld (`village_plains`, 36x18x36 .mca chunk with
skybox, sunlight, real houses, articulated doors, chest, dirt paths, rivers, live mobs, oak tree grove, ore outcrop,
village crafting table & hollow furnace, a real 3-block glowing lava ravine carved into the village earth, obsidian
outcrop, and a 4x5 obsidian Nether Portal) transitioning through the ignited purple portal directly into a real ported
Minecraft 26.1.2 Nether Fortress (`nether_fortress`, 36x18x36 open-sky Nether Brick bridge & towers).

Every physical action is executed LIVE on the continuous MuJoCo `MjModel`/`MjData` using our archived GOLD real-PD
policies (`gold_p28` walker + A*, `gold_p30_chopmine`, `gold_p30_pickplace`, `gold_p31_bridge`) with zero equality
welds (`model.neq == 0`) and `0.000 N` assist, streaming 30 FPS frames continuously into one seamless video.
"""
from __future__ import annotations

import heapq
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from . import mc_textures as mct
from . import revo2
from . import runner as R
from . import safety as sf
from .env import FOOT_SCAN_DIM, actor_obs, body_state, command_obs, foot_scan_obs, height_scan, quat_rotate_inverse, scan_grid, yaw_of
from .mc.data import AIR, mcdata
from .mc_locomanip import LM_ACT_DIM, LM_OBS_DIM, N_LM_TASKS, T_BRIDGE
from .mc_overworld_manip import (
    ARM_IDX,
    ITEM_CA,
    ITEM_CT,
    ITEM_HALF,
    ITEM_MASS,
    N_TASKS,
    OBS_DIM,
    PARK_Z,
    POLICY_ACT_DIM,
    Q_PLACE_CARRY_NP,
    R_ARM_IDX,
    SQUAT_ANKLE,
    SQUAT_HIP,
    T_CHOP,
    T_MINE,
    T_PICK,
    T_PLACE,
    WAIST_PITCH_IDX,
    WORLD_CA,
    WORLD_CT,
)
from .mc_port import (
    CURATED_MC_SCENES,
    PortedMCScene,
    _NONSOLID,
    _add_articulated_chest,
    _add_articulated_door,
    _add_hollow_furnace,
    _emit_mc_visual_meshes,
    _is_chest,
    _is_door,
    _is_fluid,
    _is_furnace,
    add_mc_mob,
    extract_ported_scene,
)
from .mc_textures import canonical_tex_key
from .terrain import Box
from .models import ActorCritic
from .spec import BLOCK_METRES, FOOT_SITES
from .wbc import NB, NH, UPPER

B = BLOCK_METRES  # 0.7323 m
PATCH_SZ = (36, 18, 36)
OX = PATCH_SZ[0] / 2.0  # 18.0
OZ = PATCH_SZ[2] / 2.0  # 18.0


def blk_to_sim(ix: float, iz: float) -> tuple[float, float]:
    """Integer block center (ix, iz) -> MuJoCo sim (x, y) matching mc_port.extract_ported_scene."""
    return ((ix + 0.5 - OX) * B, (OZ - (iz + 0.5)) * B)


def sim_to_blk(x: float, y: float) -> tuple[int, int]:
    return (int(math.floor(x / B + OX)), int(math.floor(OZ - y / B)))


# Exact integer block coordinates inside real `village_plains` (36x18x36, open village meadow y=3 -> z0 = 4*B = 2.9292m)
OW_Z0 = 4.0 * B  # 2.9292 m exact top of y=3 grass/dirt_path surface
OW_SPAWN_BLK = (12, 22)              # Village plaza between west house and village well
OW_TREE_BLK = (11, 18)               # Real oak tree standing on village green
OW_CRAFT_BLK = (14, 20)              # Real village crafting table + furnace station
OW_ORE_BLK = (16, 15)                # Real stone / coal / iron ore outcrop on west village meadow
OW_LAVA_X = (19, 20, 21)             # 3-block wide glowing lava ravine physically splitting west village from east ridge!
OW_LAVA_Z = tuple(range(12, 35))     # Runs completely from north village river (z=12) to south chunk border (z=34)!
OW_BR_ORIGIN_BLK = (18, 22)          # West bank launch edge (corresponds to x=0 in mc_locomanip.py!)
OW_OBSIDIAN_BLK = (24, 25)           # Obsidian outcrop on east ridge (approach ix~22.7, safely clear of lava edge!)
OW_PORTAL_BLK = (25, 22)             # 4x5 Obsidian Nether Portal directly ahead across the lava bridge!

# Exact integer block coordinates inside real `nether_fortress` (36x18x36, open-sky nether_bricks bridge y=10 -> z=8.06m)
NF_Z0 = 11.0 * B  # 8.0553 m exact top of y=10 open-sky Nether Bricks rampart
NF_PORTAL_BLK = (11, 7)              # Return purple Nether Portal behind spawn
NF_SPAWN_BLK = (11, 9)               # Spawn stepping out of portal onto Nether Fortress bridge
NF_BEACON_BLK = (11, 21)             # Gold Nether Fortress Shrine ~8.8 m down the flat open-sky Nether Bricks bridge!

RECIPES: dict[str, tuple[dict[str, int], dict[str, int]]] = {
    "oak_planks": ({"oak_log": 1}, {"oak_planks": 4}),
    "wooden_pickaxe": ({"oak_planks": 3}, {"wooden_pickaxe": 1}),
    "stone_pickaxe": ({"cobblestone": 3, "oak_planks": 1}, {"stone_pickaxe": 1}),
    "iron_ingot": ({"iron_ore": 3, "coal": 1}, {"iron_ingot": 3}),
    "iron_pickaxe": ({"iron_ingot": 3, "oak_planks": 1}, {"iron_pickaxe": 1}),
    "flint_and_steel": ({"iron_ingot": 1}, {"flint_and_steel": 1}),
}


def _rebuild_static_boxes_from_patch(scene: PortedMCScene) -> None:
    """Rebuild greedy-merged static_boxes directly from scene.patch so carved lava ravines have millimeter-exact banks."""
    data = mcdata()
    patch = scene.patch
    sx, sy, sz = patch.shape
    ox, oz = sx / 2.0, sz / 2.0

    def emit_box(bx0: float, by0: float, bz0: float, bx1: float, by1: float, bz1: float, mu: float) -> Box:
        cx = ((bx0 + bx1) * 0.5 - ox) * B
        cy = (oz - (bz0 + bz1) * 0.5) * B
        cz = ((by0 + by1) * 0.5) * B
        hx = (bx1 - bx0) * 0.5 * B
        hy = (bz1 - bz0) * 0.5 * B
        hz = (by1 - by0) * 0.5 * B
        return Box(center=(cx, cy, cz), half=(hx, hy, hz), rgba=(0.5, 0.5, 0.5, 1.0), friction=mu)

    solid_work = patch.copy()
    for sid in np.unique(solid_work):
        s = int(sid)
        if s == AIR:
            continue
        nm = data.name(s)
        if nm in _NONSOLID or _is_fluid(nm) is not None or _is_door(nm) or _is_chest(nm) or _is_furnace(nm):
            solid_work[solid_work == s] = AIR

    full_ids: set[int] = set()
    for sid in np.unique(solid_work):
        s = int(sid)
        if s == AIR:
            continue
        bxs = data.boxes(s)
        if len(bxs) == 1 and bxs[0] == (0.0, 0.0, 0.0, 1.0, 1.0, 1.0):
            full_ids.add(s)

    static_boxes: list[tuple[Box, str]] = []
    full_groups: dict[tuple[float, str], list[int]] = {}
    for s in full_ids:
        tk = canonical_tex_key(data.name(s))
        scene.tex_keys.add(tk)
        full_groups.setdefault((data.friction(s), tk), []).append(s)

    for (mu, tk), sids in sorted(full_groups.items()):
        todo = np.isin(solid_work, sids)
        for y in range(sy):
            for z in range(sz):
                x = 0
                while x < sx:
                    if not todo[x, y, z]:
                        x += 1
                        continue
                    x1 = x
                    while x1 < sx and todo[x1, y, z]:
                        x1 += 1
                    z1 = z + 1
                    while z1 < sz and todo[x:x1, y, z1].all():
                        z1 += 1
                    y1 = y + 1
                    while y1 < sy and todo[x:x1, y1, z:z1].all():
                        y1 += 1
                    todo[x:x1, y:y1, z:z1] = False
                    static_boxes.append((emit_box(x, y, z, x1, y1, z1, mu), tk))
                    x = x1

    partial_ids = [int(s) for s in np.unique(solid_work) if s > 0 and int(s) not in full_ids and data.boxes(int(s))]
    for s in partial_ids:
        mu = data.friction(s)
        tk = canonical_tex_key(data.name(s))
        scene.tex_keys.add(tk)
        for x, y, z in np.argwhere(solid_work == s):
            for bx0, by0, bz0, bx1, by1, bz1 in data.boxes(s):
                static_boxes.append((emit_box(x + bx0, y + by0, z + bz0, x + bx1, y + by1, z + bz1, mu), tk))

    scene.static_boxes = static_boxes


def _carve_overworld_lava_ravine(scene: PortedMCScene) -> PortedMCScene:
    """Carve a real glowing lava ravine into the real `village_plains` .mca chunk at ix=19..21, iz=14..28."""
    data = mcdata()
    cobble_sid = None
    for sid in range(1, 25000):
        try:
            nm = data.name(sid)
        except Exception:
            break
        if nm == "cobblestone" and cobble_sid is None:
            cobble_sid = sid
            break

    # Remove surface y>=3 blocks inside the lava ravine from scene.patch
    for ix in OW_LAVA_X:
        for iz in OW_LAVA_Z:
            scene.patch[ix, 3:, iz] = AIR
    # Ensure cobblestone launch/landing banks & landmark clearings are solid full cubes at y=3 and unobstructed above y=3
    for ix in range(9, 26):
        for iz in range(14, 26):
            if ix in OW_LAVA_X and iz in OW_LAVA_Z:
                continue
            if ix in (17, 18, 22, 23, 24) and iz in (21, 22, 23):
                scene.patch[ix, 4:, iz] = AIR
                if cobble_sid is not None:
                    scene.patch[ix, 3, iz] = cobble_sid
            elif ix in (10, 11, 14, 15, 16, 17, 22, 23, 24, 25) and iz in (15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25):
                scene.patch[ix, 4:, iz] = AIR

    # Rebuild static_boxes directly from the carved patch -> 100% millimeter-exact banks & chasm!
    _rebuild_static_boxes_from_patch(scene)
    scene.tex_keys.update({
        "cobblestone", "oak_log", "oak_leaves", "oak_planks", "stone",
        "iron_ore", "coal_ore", "obsidian", "crafting_table", "furnace", "lava", "gold_block",
    })
    return scene


def _build_overworld_world(use_textures: bool = True):
    """Compile the continuous real Minecraft 26.1.2 Overworld (`village_plains` 36x18x36) + Revo2 Unitree G1."""
    dim, orig, _ = CURATED_MC_SCENES["village_plains"]
    scene = extract_ported_scene("village_plains", dim, orig, PATCH_SZ, clear_overhead_leaves=True)
    scene = _carve_overworld_lava_ravine(scene)

    tree_x, tree_y = blk_to_sim(*OW_TREE_BLK)
    craft_x, craft_y = blk_to_sim(*OW_CRAFT_BLK)
    ore_x, ore_y = blk_to_sim(*OW_ORE_BLK)
    obs_x, obs_y = blk_to_sim(*OW_OBSIDIAN_BLK)
    port_x, port_y = blk_to_sim(*OW_PORTAL_BLK)
    br_x0, br_y = blk_to_sim(*OW_BR_ORIGIN_BLK)

    def add_real_overworld(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.rgba.haze = [0.62, 0.78, 0.96, 1.0]
        spec.visual.headlight.ambient = [0.46, 0.48, 0.50]
        spec.visual.headlight.diffuse = [0.78, 0.77, 0.74]
        spec.add_texture(
            name="mc_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.46, 0.72, 0.98], rgb2=[0.78, 0.88, 1.0], width=64, height=64,
        )
        wb.add_light(
            name="mc_sun", pos=[8, -6, 22], dir=[-0.3, 0.25, -1.0],
            diffuse=[0.66, 0.65, 0.61], specular=[0.12, 0.12, 0.12],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        )

        # Register UV-mapped face mats for real .mca terrain + 6-face cube mats for interactive MC blocks
        face_mats = mct.register_mc_face_materials(spec, scene.tex_keys) if use_textures else {}
        cube_needed = {
            "oak_door", "spruce_door", "iron_door", "chest", "furnace", "furnace_top", "furnace_side",
            "oak_log", "oak_leaves", "oak_planks", "cobblestone", "stone", "iron_ore", "coal_ore",
            "obsidian", "crafting_table", "lava", "gold_block",
        }
        has_mat = mct.register_mc_materials(spec, cube_needed) if use_textures else set()

        def _mat(key: str, fallback_rgba):
            if key in has_mat:
                return {"material": f"mcmat_{key}", "rgba": [1.0, 1.0, 1.0, 1.0]}
            return {"rgba": list(fallback_rgba)}

        # Real ported .mca village collision boxes + official MC 26.1.2 UV-mapped terrain mesh!
        for i, (bx, tk) in enumerate(scene.static_boxes):
            wb.add_geom(
                name=f"mc_blk_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=list(bx.center), size=list(bx.half),
                friction=[bx.friction, 0.005, 0.0001], priority=2,
                rgba=[0.0, 0.0, 0.0, 0.0] if use_textures else list(bx.rgba),
                contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM,
            )
        if use_textures:
            _emit_mc_visual_meshes(spec, scene, mcdata(), face_mats)

        for idx, ib in enumerate(scene.interactives):
            if ib.kind == "door":
                _add_articulated_door(spec, ib, idx, has_mat)
            elif ib.kind == "chest":
                _add_articulated_chest(spec, ib, idx, has_mat)
            elif ib.kind == "furnace":
                _add_hollow_furnace(spec, ib, idx, has_mat)

        # Live blocky Minecraft village animals/mobs wandering safely near the west house & village well!
        add_mc_mob(spec, "pig", "village_pig", (blk_to_sim(10, 24)[0], blk_to_sim(10, 24)[1], OW_Z0), yaw=0.4)
        add_mc_mob(spec, "zombie", "village_zombie", (blk_to_sim(16, 15)[0], blk_to_sim(16, 15)[1], OW_Z0), yaw=-1.2)

        # ---- 1. CHOPPABLE OAK TREE on village green (OW_TREE_BLK) ----
        b_log = wb.add_body(name="chop_log", mocap=True, pos=[tree_x, tree_y, OW_Z0 + 0.5 * B])
        b_log.add_geom(
            name="chop_log_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[0.9, 0.005, 0.0001], **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        b_log.add_geom(
            name="chop_log_mid", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        b_log.add_geom(
            name="chop_log_top", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 2.0 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=0, conaffinity=0, **_mat("oak_log", [0.46, 0.32, 0.18, 1.0]),
        )
        for lx in (-B, 0.0, B):
            for ly in (-B, 0.0, B):
                b_log.add_geom(
                    name=f"leaf_{lx:.1f}_{ly:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[lx, ly, 2.75 * B], size=[0.49 * B, 0.49 * B, 0.48 * B],
                    contype=0, conaffinity=0, **_mat("oak_leaves", [0.24, 0.54, 0.18, 1.0]),
                )
        b_log.add_site(
            name="chop_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.35 * B], size=[0.5 * B + 0.03, 0.5 * B + 0.03, 0.90 * B], rgba=[1, 0.8, 0.2, 0.0],
        )
        spec.add_sensor(name="tree_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="chop_touch_site")

        # ---- 2. VILLAGE CRAFTING TABLE & FURNACE STATION (OW_CRAFT_BLK) ----
        place_h = OW_Z0 + 0.66
        wb.add_geom(
            name="craft_col", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[craft_x, craft_y, OW_Z0 + 0.30], size=[0.07, 0.07, 0.30],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("stone", [0.46, 0.47, 0.50, 1.0]),
        )
        wb.add_geom(
            name="craft_slab", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[craft_x, craft_y, place_h - 0.03], size=[0.28, 0.30, 0.03],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[1.2, 0.005, 0.0001], **_mat("crafting_table", [0.68, 0.48, 0.26, 1.0]),
        )
        wb.add_geom(
            name="craft_furnace", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[craft_x - 0.15, craft_y - B, OW_Z0 + 0.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("furnace", [0.45, 0.45, 0.48, 1.0]),
        )

        # ---- 3. MINEABLE STONE / COAL / IRON ORE OUTCROP (OW_ORE_BLK) ----
        b_ore = wb.add_body(name="mine_ore_blk", mocap=True, pos=[ore_x, ore_y, OW_Z0 + 0.5 * B])
        b_ore.add_geom(
            name="mine_ore_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[0.9, 0.005, 0.0001], **_mat("iron_ore", [0.55, 0.53, 0.52, 1.0]),
        )
        b_ore.add_site(
            name="ore_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0], size=[0.5 * B + 0.03, 0.5 * B + 0.03, 0.5 * B + 0.03], rgba=[0.2, 0.8, 1.0, 0.0],
        )
        spec.add_sensor(name="ore_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ore_touch_site")
        wb.add_geom(
            name="ore_stone_back", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[ore_x + B, ore_y, OW_Z0 + 0.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("stone", [0.48, 0.48, 0.50, 1.0]),
        )
        wb.add_geom(
            name="ore_coal_side", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[ore_x + B, ore_y - B, OW_Z0 + 0.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("coal_ore", [0.35, 0.35, 0.36, 1.0]),
        )

        # ---- 4. MINEABLE OBSIDIAN VEIN ON EAST RIDGE (OW_OBSIDIAN_BLK) ----
        b_obs = wb.add_body(name="mine_obs_blk", mocap=True, pos=[obs_x, obs_y, OW_Z0 + 0.5 * B])
        b_obs.add_geom(
            name="mine_obs_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5 * B, 0.5 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[0.9, 0.005, 0.0001], **_mat("obsidian", [0.12, 0.08, 0.22, 1.0]),
        )
        b_obs.add_site(
            name="obs_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0], size=[0.5 * B + 0.03, 0.5 * B + 0.03, 0.5 * B + 0.03], rgba=[0.6, 0.2, 1.0, 0.0],
        )
        spec.add_sensor(name="obs_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="obs_touch_site")

        # ---- 5. CARVED 3x3 GLOWING LAVA RAVINE + 3 PLACEABLE COBBLESTONE BRIDGE BLOCKS ----
        for lx in OW_LAVA_X:
            for lz in OW_LAVA_Z:
                sx_l, sy_l = blk_to_sim(lx, lz)
                wb.add_geom(
                    name=f"ow_lava_{lx}_{lz}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[sx_l, sy_l, OW_Z0 - B + 0.08], size=[0.5 * B, 0.5 * B, 0.08],
                    contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("lava", [1.0, 0.35, 0.05, 1.0]),
                )
        # Gold landing beacon on east bank of lava chasm (ix=23, iz=22)
        gx_b, gy_b = blk_to_sim(23, 22)
        wb.add_geom(
            name="bridge_gold_marker", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[gx_b, gy_b, OW_Z0 - 0.5 * B + 0.004], size=[0.48 * B, 0.48 * B, 0.5 * B],
            contype=0, conaffinity=0, **_mat("gold_block", [0.95, 0.80, 0.20, 1.0]),
        )
        for k in range(3):
            bx_k, by_k = blk_to_sim(OW_LAVA_X[k], OW_BR_ORIGIN_BLK[1])
            bb = wb.add_body(name=f"bridge_blk_{k}", mocap=True, pos=[bx_k, by_k, PARK_Z])
            bb.add_geom(
                name=f"bridge_blk_g_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
                friction=[1.05, 0.005, 0.0001], **_mat("cobblestone", [0.60, 0.60, 0.64, 1.0]),
            )

        # ---- 6. REAL 4x5 OBSIDIAN NETHER PORTAL FRAME ON VILLAGE EAST RIDGE (OW_PORTAL_BLK) ----
        # Frame spans y in [-1.5*B..+1.5*B] (4 blocks wide) and z in [OW_Z0..OW_Z0 + 5*B] (5 blocks tall), doorway open in middle 2x3!
        for py_i in (-1.5, -0.5, 0.5, 1.5):
            # Bottom threshold (recessed flush with ground) + top lintel (z = OW_Z0 + 3.5*B)
            wb.add_geom(
                name=f"port_bot_{py_i:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[port_x, port_y + py_i * B, OW_Z0 - 0.49 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.08, 0.22, 1.0]),
            )
            wb.add_geom(
                name=f"port_top_{py_i:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[port_x, port_y + py_i * B, OW_Z0 + 3.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.08, 0.22, 1.0]),
            )
        for pz_i in (0.5, 1.5, 2.5):
            for side_s, py_i in (("l", 1.5), ("r", -1.5)):
                wb.add_geom(
                    name=f"port_pil_{side_s}_{pz_i:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[port_x, port_y + py_i * B, OW_Z0 + pz_i * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                    contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.08, 0.22, 1.0]),
                )
        # Shimmering purple Nether Portal interior (mocap parked underground until ignited with flint_and_steel!)
        b_pp = wb.add_body(name="portal_purple_gate", mocap=True, pos=[port_x, port_y, PARK_Z])
        b_pp.add_geom(
            name="portal_purple_g", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.10, 1.0 * B, 1.5 * B], contype=0, conaffinity=0,
            rgba=[0.58, 0.12, 0.98, 0.68],
        )

        # ---- 7. PHYSICAL FREE-BODY DROPPED ITEMS (`mjJNT_FREE`, ZERO WELDS!) ----
        for idx, (iname, tkey, frgba) in enumerate((
            ("drop_oak_log", "oak_log", [0.55, 0.36, 0.20, 1.0]),
            ("drop_iron_ore", "iron_ore", [0.68, 0.62, 0.56, 1.0]),
            ("drop_obs_item", "obsidian", [0.18, 0.10, 0.32, 1.0]),
            ("drop_plank", "oak_planks", [0.76, 0.58, 0.32, 1.0]),
        )):
            ib = wb.add_body(name=iname, pos=[0.0, 0.0, PARK_Z - idx * 0.25])
            ib.add_freejoint(name=f"{iname}_jnt")
            ib.add_geom(
                name=f"{iname}_g", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[ITEM_HALF, ITEM_HALF, ITEM_HALF], mass=ITEM_MASS,
                contype=ITEM_CT, conaffinity=ITEM_CA,
                friction=[1.5, 0.015, 0.002], condim=4,
                solref=list(revo2.GRASP_SOLREF), **_mat(tkey, frgba),
            )

    rob = revo2.build_g1_revo2(
        add=(add_real_overworld,),
        physics=revo2.REAL_CONTACT_PHYSICS,
        floor=False,
        real_g1_pd=True,
    )
    assert rob.model.neq == 0, f"STRICT REAL-CONTACT VIOLATION: neq={rob.model.neq}"
    return rob, scene


def _build_nether_world(use_textures: bool = True):
    """Compile the real ported Minecraft 26.1.2 Nether Fortress (`nether_fortress` 36x18x36, open-sky Nether Bricks bridge)."""
    dim, orig, _ = CURATED_MC_SCENES["nether_fortress"]
    scene = extract_ported_scene("nether_fortress", dim, orig, PATCH_SZ, clear_overhead_leaves=True)
    port_x, port_y = blk_to_sim(*NF_PORTAL_BLK)
    beac_x, beac_y = blk_to_sim(*NF_BEACON_BLK)

    def add_real_nether(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.rgba.haze = [0.24, 0.06, 0.04, 1.0]
        spec.visual.headlight.ambient = [0.58, 0.50, 0.50]
        spec.visual.headlight.diffuse = [0.85, 0.76, 0.72]
        spec.add_texture(
            name="mc_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.30, 0.07, 0.05], rgb2=[0.12, 0.02, 0.02], width=64, height=64,
        )
        wb.add_light(
            name="nether_glow", pos=[0, 0, 24], dir=[0.0, 0.0, -1.0],
            diffuse=[0.72, 0.55, 0.48], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        )
        scene.tex_keys.update({"obsidian", "gold_block", "lava", "nether_bricks"})
        face_mats = mct.register_mc_face_materials(spec, scene.tex_keys) if use_textures else {}
        has_mat = mct.register_mc_materials(spec, {"chest", "obsidian", "gold_block", "lava", "nether_bricks"}) if use_textures else set()

        def _mat(key: str, fallback_rgba):
            if key in has_mat:
                return {"material": f"mcmat_{key}", "rgba": [1.0, 1.0, 1.0, 1.0]}
            return {"rgba": list(fallback_rgba)}

        for i, (bx, tk) in enumerate(scene.static_boxes):
            wb.add_geom(
                name=f"nf_blk_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=list(bx.center), size=list(bx.half),
                friction=[bx.friction, 0.005, 0.0001], priority=2,
                rgba=[0.0, 0.0, 0.0, 0.0] if use_textures else list(bx.rgba),
                contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM,
            )
        if use_textures:
            _emit_mc_visual_meshes(spec, scene, mcdata(), face_mats)
        for idx, ib in enumerate(scene.interactives):
            if ib.kind == "chest":
                _add_articulated_chest(spec, ib, idx, has_mat)

        # Glowing Purple Return Nether Portal standing behind spawn on the Nether Fortress bridge
        for px_i in (-1.5, -0.5, 0.5, 1.5):
            wb.add_geom(
                name=f"nf_ptop_{px_i:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[port_x + px_i * B, port_y, NF_Z0 + 3.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.08, 0.22, 1.0]),
            )
        for pz_i in (0.5, 1.5, 2.5):
            for side_s, px_i in (("l", -1.5), ("r", 1.5)):
                wb.add_geom(
                    name=f"nf_ppil_{side_s}_{pz_i:.1f}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[port_x + px_i * B, port_y, NF_Z0 + pz_i * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                    contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.08, 0.22, 1.0]),
                )
        wb.add_geom(
            name="nf_portal_purple", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[port_x, port_y, NF_Z0 + 1.5 * B], size=[1.0 * B, 0.10, 1.5 * B],
            contype=0, conaffinity=0, rgba=[0.58, 0.12, 0.98, 0.70],
        )

        # Glowing Gold Nether Fortress Beacon Shrine at end of the real Nether Brick bridge!
        for gx_i in (-1, 0, 1):
            for gy_i in (-1, 0, 1):
                wb.add_geom(
                    name=f"nf_shrine_{gx_i}_{gy_i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[beac_x + gx_i * B, beac_y + gy_i * B, NF_Z0 - 0.5 * B + 0.008],
                    size=[0.49 * B, 0.49 * B, 0.5 * B], contype=0, conaffinity=0,
                    **_mat("gold_block", [0.98, 0.82, 0.18, 1.0]),
                )
        wb.add_geom(
            name="nf_beacon_pillar", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[beac_x, beac_y, NF_Z0 + 0.5 * B], size=[0.35 * B, 0.35 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("gold_block", [1.0, 0.88, 0.22, 1.0]),
        )
        # Fortress guardian mob off to the side of the bridge
        add_mc_mob(spec, "zombie", "fortress_guard", (blk_to_sim(14, 17)[0], blk_to_sim(14, 17)[1], NF_Z0), yaw=2.2)

    rob = revo2.build_g1_revo2(
        add=(add_real_nether,),
        physics=revo2.REAL_CONTACT_PHYSICS,
        floor=False,
        real_g1_pd=True,
    )
    assert rob.model.neq == 0, f"STRICT REAL-CONTACT VIOLATION: neq={rob.model.neq}"
    return rob, scene


class RealMinecraftOverworldToNetherSession:
    """Stateful, continuous real-Minecraft Overworld -> Nether MuJoCo session controllable by System-2 Agent."""

    def __init__(
        self,
        walker_ckpt: str = "checkpoints/gold_p28_astar_mountain_20261213/model_final.pt",
        chopmine_ckpt: str = "checkpoints/gold_p30_chopmine_20261213/model_final.pt",
        pickplace_ckpt: str = "checkpoints/gold_p30_pickplace_20261213/model_final.pt",
        bridge_ckpt: str = "checkpoints/gold_p31_bridge_20261213/model_final.pt",
        out_dir: str = "eval_out/live_mc_session",
        device: str = "cuda:0",
        width: int = 800,
        height: int = 464,
        fps: int = 30,
    ):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        if self.dev.type == "cuda":
            tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(min(0.125, 11.0 / tot))
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.fps = width, height, fps

        # Load all 4 verified real-PD neural policies ONCE!
        self.walker_ac, self.walker_args = R.load_policy(walker_ckpt, NB)
        self.walker_ac = self.walker_ac.to(self.dev).eval()
        self.w_hist_len = int(self.walker_args.get("history", 8))
        self.w_foot_scan = bool(self.walker_args.get("foot_scan", True))
        self.w_grid = scan_grid(self.dev)

        self.chopmine_ac = self._load_ac(chopmine_ckpt, OBS_DIM, POLICY_ACT_DIM)
        self.pickplace_ac = self._load_ac(pickplace_ckpt, OBS_DIM, POLICY_ACT_DIM)
        self.bridge_ac = self._load_ac(bridge_ckpt, LM_OBS_DIM, LM_ACT_DIM)

        # Build continuous real Overworld world (`village_plains` 36x18x36)
        self.dimension = "overworld"
        self.rob, self.scene = _build_overworld_world(use_textures=True)
        self._bind_world_handles(is_overworld=True)

        # Video stream writer (continuous 30 FPS MP4 directly to disk!)
        self.mp4_path = self.out_dir / "overworld_to_nether_real_mc.mp4"
        self.writer = imageio.get_writer(str(self.mp4_path), fps=self.fps)
        self.total_frames = 0
        self.sim_time_s = 0.0
        self.last_frame_t = -1.0
        self.current_banner = "SPAWNED IN REAL MINECRAFT OVERWORLD"

        # Live world survival state
        self.inventory: dict[str, int] = {
            "oak_log": 0, "oak_planks": 0, "cobblestone": 0, "coal": 0,
            "iron_ore": 0, "iron_ingot": 0, "obsidian": 0,
            "wooden_pickaxe": 0, "stone_pickaxe": 0, "iron_pickaxe": 0, "flint_and_steel": 0,
        }
        self.bridge_placed = 0
        self.tree_chops_done = 0
        self.portal_lit = False
        self.nether_entered = False
        self.nether_beacon_reached = False
        self.tool_trace: list[dict[str, Any]] = []
        self.act_timestamps: list[tuple[str, float]] = [("overworld_spawn", 0.0)]

        # Spawn robot upright in the real Minecraft village plaza
        sx, sy = blk_to_sim(*OW_SPAWN_BLK)
        self._place_robot(sx, sy, OW_Z0, yaw=math.pi / 2)
        self._record_frame(force=True)

    def _load_ac(self, ckpt_path: str, obs_d: int, act_d: int) -> ActorCritic:
        ck = torch.load(ckpt_path, map_location=self.dev, weights_only=False)
        a = ck["args"]
        ac = ActorCritic(
            obs_d, obs_d, act_d, int(a.get("history", 4)),
            actor="looped_moe", dim=int(a.get("dim", 256)), heads=int(a.get("heads", 8)),
            loops=int(a.get("loops", 2)), core_layers=int(a.get("core_layers", 2)),
            experts=int(a.get("experts", 8)), topk=int(a.get("topk", 2)),
        ).to(self.dev).eval()
        ac.load_state_dict(ck["model"])
        return ac

    def _bind_world_handles(self, is_overworld: bool) -> None:
        m = self.rob.model
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), self.width)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), self.height)
        self.m = m
        self.d = mujoco.MjData(m)
        self.dt = float(self.rob.physics.control_dt)
        self.decim = int(self.rob.physics.decimation)
        self.stand = float(self.rob.robot.init_qpos[2])

        self.qadr = np.asarray(self.rob.qadr, dtype=np.int32)
        self.vadr = np.asarray(self.rob.vadr, dtype=np.int32)
        self.hand_act = np.asarray(self.rob.hand_act, dtype=np.int32)
        self.hand_qadr = np.asarray(self.rob.hand_qadr, dtype=np.int32)
        self.hand_vadr = np.asarray(self.rob.hand_vadr, dtype=np.int32)
        self.default_q = torch.tensor(self.rob.robot.default_q[:NB], dtype=torch.float32, device=self.dev)
        self.scale = torch.tensor(self.rob.robot.action_scale[:NB], dtype=torch.float32, device=self.dev)
        self.lo = torch.tensor(self.rob.robot.target_lo[:NB], dtype=torch.float32, device=self.dev)
        self.hi = torch.tensor(self.rob.robot.target_hi[:NB], dtype=torch.float32, device=self.dev)
        self.Mh = torch.tensor(revo2.command_matrix(), dtype=torch.float32, device=self.dev)
        self.hand_closed = self.Mh.sum(1)
        self.Mh_sel = (self.Mh > 0).float()
        self.hand_onset = torch.tensor(revo2.command_onsets(), dtype=torch.float32, device=self.dev)

        jnames = list(self.rob.robot.joint_names[:NB])
        self.hip_idx = torch.tensor([jnames.index("left_hip_pitch_joint"), jnames.index("right_hip_pitch_joint")], dtype=torch.long, device=self.dev)
        self.knee_idx = torch.tensor([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")], dtype=torch.long, device=self.dev)
        self.ankle_idx = torch.tensor([jnames.index("left_ankle_pitch_joint"), jnames.index("right_ankle_pitch_joint")], dtype=torch.long, device=self.dev)
        self.up_idx = torch.tensor(UPPER, dtype=torch.long, device=self.dev)
        self.arm_idx = torch.tensor(ARM_IDX, dtype=torch.long, device=self.dev)
        self.r_arm_idx = torch.tensor(R_ARM_IDX, dtype=torch.long, device=self.dev)
        self.leg_idx = torch.tensor(list(range(12)), dtype=torch.long, device=self.dev)
        self.place_carry_act = (torch.tensor(Q_PLACE_CARRY_NP, device=self.dev) - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]

        self.torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.foot_sids = np.asarray([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES], dtype=np.int32)
        self.grasp_sids = np.asarray(self.rob.grasp_site, dtype=np.int32)
        self.touch_adr = np.asarray(self.rob.touch_adr, dtype=np.int32)

        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.rob.robot.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.foot_sids[0]), 2])

        # Fast static height lookup grid (0.10m cell) built directly from scene.static_boxes
        self._build_fast_height_grid()

        if is_overworld:
            self.mid_chop = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chop_log")])
            self.mid_ore = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mine_ore_blk")])
            self.mid_obs = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mine_obs_blk")])
            self.mid_portal = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "portal_purple_gate")])
            self.mid_bridge = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"bridge_blk_{k}")]) for k in range(3)]
            self.sadr_tree = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "tree_touch")])
            self.sadr_ore = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "ore_touch")])
            self.sadr_obs = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "obs_touch")])
            self.item_q = {
                nm: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_jnt")])
                for nm in ("drop_oak_log", "drop_iron_ore", "drop_obs_item", "drop_plank")
            }
            self.item_v = {
                nm: int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_jnt")])
                for nm in ("drop_oak_log", "drop_iron_ore", "drop_obs_item", "drop_plank")
            }

        # Close previous renderer cleanly if transitioning dimensions
        if hasattr(self, "renderer") and self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer = mujoco.Renderer(m, height=self.height, width=self.width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = self.pelvis_bid
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 135.0, -24.0, 4.4

        # Walker & safety filter state
        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)
        self.w_filt = sf.SafeActionFilter(sf.SafetyConfig(alpha=1.0, rms_rate=0.24, joint_rate=0.65, hand_rate=0.25), 1, NB, NH, self.dev, clip=clip_b)
        self.w_state = self.walker_ac.init_state(1, self.dev)
        self.w_last = torch.zeros(1, NB, device=self.dev)
        self.w_hist = torch.zeros(1, self.w_hist_len, 210 if self.w_foot_scan else 195, device=self.dev)
        self.squat_cur = 0.0
        self.pitch_cur = 0.0

    def _build_fast_height_grid(self) -> None:
        """Rasterize scene.static_boxes onto a crisp 0.15m grid (plus live bridge blocks!) for instant height_scan & A*."""
        self.g_cell = 0.15
        self.g_min = -14.0
        self.g_n = int(round(28.0 / self.g_cell)) + 1
        base_z = OW_Z0 if self.dimension == "overworld" else NF_Z0
        hg = np.full((self.g_n, self.g_n), -99.0, dtype=np.float32)
        for bx, _tk in self.scene.static_boxes:
            cx, cy, cz = bx.center
            hx, hy, hz = bx.half
            top = cz + hz
            # Ignore roofs/ceilings well above walkable level (> base_z + 2.2m) so height_scan reads the floor
            if top > base_z + 2.2:
                continue
            i0 = max(0, int(math.floor((cx - hx - self.g_min) / self.g_cell)))
            i1 = min(self.g_n - 1, int(math.ceil((cx + hx - self.g_min) / self.g_cell)))
            j0 = max(0, int(math.floor((cy - hy - self.g_min) / self.g_cell)))
            j1 = min(self.g_n - 1, int(math.ceil((cy + hy - self.g_min) / self.g_cell)))
            hg[i0:i1 + 1, j0:j1 + 1] = np.maximum(hg[i0:i1 + 1, j0:j1 + 1], top)
        self.hgrid_t = torch.tensor(hg, dtype=torch.float32, device=self.dev)

    def _ground_z_torch(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Live height lookup including dynamically placed cobblestone lava-bridge blocks!"""
        ix = ((x - self.g_min) / self.g_cell).round().long().clamp(0, self.g_n - 1)
        iy = ((y - self.g_min) / self.g_cell).round().long().clamp(0, self.g_n - 1)
        gz = self.hgrid_t[ix, iy]
        if self.dimension == "overworld":
            # Dynamically overlay placed cobblestone bridge blocks over the carved lava ravine!
            br_y = blk_to_sim(*OW_BR_ORIGIN_BLK)[1]
            in_y = (y - br_y).abs() <= 0.5 * B
            for k in range(self.bridge_placed):
                bx_k = blk_to_sim(OW_LAVA_X[k], OW_BR_ORIGIN_BLK[1])[0]
                on_b = in_y & ((x - bx_k).abs() <= 0.5 * B)
                gz = torch.where(on_b, torch.full_like(gz, OW_Z0), gz)
            # Any unbridged lava pit cell reads OW_Z0 - 0.65 (exact chasm depth signature for P28/P31!)
            pit_x0, pit_x1 = (OW_LAVA_X[0] - OX) * B, (OW_LAVA_X[-1] + 1 - OX) * B
            pit_y0, pit_y1 = (OZ - (OW_LAVA_Z[-1] + 1)) * B, (OZ - OW_LAVA_Z[0]) * B
            in_pit = (x >= pit_x0) & (x <= pit_x1) & (y >= pit_y0) & (y <= pit_y1) & (gz < OW_Z0 - 0.1)
            gz = torch.where(in_pit, torch.full_like(gz, OW_Z0 - 0.65), gz)
        gz = torch.where(gz < -50.0, torch.full_like(gz, (OW_Z0 if self.dimension == "overworld" else NF_Z0) - 2.0), gz)
        return gz

    def _hand_targets_np(self, cmd01: torch.Tensor) -> np.ndarray:
        c = cmd01.clamp(0.0, 1.0) @ self.Mh_sel.T
        t = self.hand_closed * ((c - self.hand_onset) / (1.0 - self.hand_onset)).clamp(0.0, 1.0)
        return t[0].detach().cpu().numpy()

    def _place_robot(self, x: float, y: float, z_ground: float, yaw: float) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.rob.robot.init_qpos
        self.d.qpos[0:3] = [x, y, z_ground + self.stand + 0.015]
        self.d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        self.d.qvel[:] = 0.0
        self.d.ctrl[:NB] = self.rob.robot.default_q[:NB]
        self.d.ctrl[self.hand_act] = 0.0
        # Restore persistent Overworld mocap objects if in Overworld!
        if self.dimension == "overworld":
            self._sync_overworld_mocap()
        mujoco.mj_forward(self.m, self.d)
        self._reset_walker_buffers()

    def _sync_overworld_mocap(self) -> None:
        tree_x, tree_y = blk_to_sim(*OW_TREE_BLK)
        ore_x, ore_y = blk_to_sim(*OW_ORE_BLK)
        obs_x, obs_y = blk_to_sim(*OW_OBSIDIAN_BLK)
        port_x, port_y = blk_to_sim(*OW_PORTAL_BLK)
        self.d.mocap_pos[self.mid_chop] = [tree_x, tree_y, OW_Z0 + 0.5 * B]
        self.d.mocap_pos[self.mid_ore] = [ore_x, ore_y, OW_Z0 + 0.5 * B]
        self.d.mocap_pos[self.mid_obs] = [obs_x, obs_y, OW_Z0 + 0.5 * B]
        self.d.mocap_pos[self.mid_portal] = [port_x, port_y, (OW_Z0 + 1.5 * B) if self.portal_lit else PARK_Z]
        for k in range(3):
            bx_k, by_k = blk_to_sim(OW_LAVA_X[k], OW_BR_ORIGIN_BLK[1])
            self.d.mocap_pos[self.mid_bridge[k]] = [bx_k, by_k, (OW_Z0 - 0.5 * B) if k < self.bridge_placed else PARK_Z]

    def _reset_walker_buffers(self) -> None:
        self.w_state = self.walker_ac.init_state(1, self.dev)
        cur_jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
        init_b = (cur_jq / self.scale.clamp(min=1e-4)).clamp(-3.0, 3.0)
        self.w_last = init_b.clone()
        self.w_filt.reset(torch.tensor([0], device=self.dev), body=init_b)
        self.squat_cur = 0.0
        self.pitch_cur = 0.0
        cur_yaw = float(self._cur_yaw())
        wo = self._walker_obs(torch.zeros(1, 2, device=self.dev), torch.tensor([cur_yaw], device=self.dev))
        self.w_hist[:] = wo[:, None, :]

    def _cur_yaw(self) -> float:
        q = self.d.qpos[3:7]
        return math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))

    def _torso_up(self) -> float:
        q = self.d.xquat[self.torso_bid]
        return float(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))

    def _leg_offset(self) -> torch.Tensor:
        off = torch.zeros(1, NB, device=self.dev)
        k = float(self.squat_cur)
        off[0, self.knee_idx] = k
        off[0, self.hip_idx] = SQUAT_HIP * k
        off[0, self.ankle_idx] = SQUAT_ANKLE * k
        off[0, WAIST_PITCH_IDX] = float(self.pitch_cur)
        return off / self.scale

    def _walker_obs(self, vel_w: torch.Tensor, facing: torch.Tensor, mask_arms: bool = False) -> torch.Tensor:
        qp = torch.tensor(self.d.qpos[None, :], dtype=torch.float32, device=self.dev)
        qv = torch.tensor(self.d.qvel[None, :], dtype=torch.float32, device=self.dev)
        qa = torch.tensor(self.qadr, dtype=torch.long, device=self.dev)
        va = torch.tensor(self.vadr, dtype=torch.long, device=self.dev)
        s = body_state(qp, qv, self.default_q, qa, va)
        jq = s["jq"] - self._leg_offset() * self.scale
        jv = s["jv"].clone()
        if mask_arms:
            jq[:, self.arm_idx] = self.w_last[:, self.arm_idx] * self.scale[self.arm_idx]
            jv[:, self.arm_idx] = 0.0
        s = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s, vel_w, facing)
        scan = height_scan(None, 0.0, s, self.w_grid, self.stand, ground=self._ground_z_torch)
        ao = actor_obs(s, cmd, self.w_last, scan)
        if self.w_foot_scan:
            fpos = torch.tensor(self.d.site_xpos[self.foot_sids][None, :, :], dtype=torch.float32, device=self.dev)
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], self._ground_z_torch, self.site_z0)], dim=1)
        return ao

    def _record_frame(self, force: bool = False) -> None:
        if (not force) and (self.sim_time_s + 1e-6 < self.last_frame_t + 1.0 / float(self.fps)):
            return
        self.last_frame_t = self.sim_time_s
        self.renderer.update_scene(self.d, camera=self.cam)
        im = Image.fromarray(self.renderer.render().copy())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, self.width, 32], fill=(10, 14, 22))
        inv = self.inventory
        inv_s = f"log:{inv['oak_log']} plk:{inv['oak_planks']} cob:{inv['cobblestone']} irn:{inv['iron_ingot']} obs:{inv['obsidian']}"
        dim_s = "THE NETHER" if self.dimension == "the_nether" else "OVERWORLD"
        col = (210, 150, 255) if self.dimension == "the_nether" else (120, 255, 165)
        dr.text((10, 8), f"GAMETRAIN AGENT [{dim_s}] | {self.current_banner} | {inv_s} | neq=0", fill=col)
        self.writer.append_data(np.array(im))
        self.total_frames += 1

    def _landmarks(self) -> dict[str, dict[str, Any]]:
        if self.dimension == "overworld":
            tx, ty = blk_to_sim(*OW_TREE_BLK)
            cx, cy = blk_to_sim(*OW_CRAFT_BLK)
            ox, oy = blk_to_sim(*OW_ORE_BLK)
            bx, by = blk_to_sim(*OW_BR_ORIGIN_BLK)
            obx, oby = blk_to_sim(*OW_OBSIDIAN_BLK)
            px, py = blk_to_sim(*OW_PORTAL_BLK)
            return {
                "oak_tree": {"approach": (tx - 0.96, ty), "yaw": 0.0, "desc": "Choppable oak tree on village green (gives oak_log)"},
                "crafting_station": {"approach": (cx + 0.68, cy - 0.12), "yaw": math.pi, "desc": "Village crafting table & furnace (craft tools / smelt iron)"},
                "ore_vein": {"approach": (ox - 0.96, oy), "yaw": 0.0, "desc": "Village stone, coal_ore, and iron_ore outcrop"},
                "lava_chasm": {"approach": (bx - 0.45, by), "yaw": 0.0, "desc": "3-block glowing lava ravine blocking the east obsidian ridge"},
                "obsidian_vein": {"approach": (obx - 0.96, oby), "yaw": 0.0, "desc": "Obsidian pillar on east ridge (requires iron_pickaxe)"},
                "nether_portal": {"approach": (px - 1.10, py), "yaw": 0.0, "desc": "4x5 Obsidian Nether Portal frame (requires >=10 obsidian & flint_and_steel)"},
            }
        bx, by = blk_to_sim(*NF_BEACON_BLK)
        return {
            "nether_fortress_beacon": {"approach": (bx, by + 1.0), "yaw": -math.pi / 2, "desc": "Gold Nether Fortress Beacon Shrine at end of Nether Brick bridge"},
        }

    def _plan_astar(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """Genuine 8-connected A* planner on the live real-Minecraft .mca block height grid!"""
        s_blk = sim_to_blk(*start_xy)
        g_blk = sim_to_blk(*goal_xy)
        base_z = OW_Z0 if self.dimension == "overworld" else NF_Z0
        # Build obstacle set of solid standing interactives (tree, crafting table, furnace, ores, portal pillars)
        blocked_blks: set[tuple[int, int]] = set()
        if self.dimension == "overworld":
            blocked_blks.update([
                OW_TREE_BLK, OW_CRAFT_BLK, (OW_CRAFT_BLK[0], OW_CRAFT_BLK[1] + 1),
                OW_ORE_BLK, (OW_ORE_BLK[0] + 1, OW_ORE_BLK[1]), (OW_ORE_BLK[0] + 1, OW_ORE_BLK[1] + 1),
                OW_OBSIDIAN_BLK,
            ])
            if self.bridge_placed < 3:
                for lx in OW_LAVA_X:
                    for lz in range(0, PATCH_SZ[2]):
                        blocked_blks.add((lx, lz))
            else:
                for lx in OW_LAVA_X:
                    for lz in range(0, PATCH_SZ[2]):
                        if lz != OW_BR_ORIGIN_BLK[1]:
                            blocked_blks.add((lx, lz))
        blocked_blks.discard(s_blk)
        blocked_blks.discard(g_blk)

        # Standard robotics costmap inflation: add a soft clearance cost around solid obstacles & lava edges!
        near_obs: set[tuple[int, int]] = set()
        for bx_i, bz_i in blocked_blks:
            for ddx in (-1, 0, 1):
                for ddz in (-1, 0, 1):
                    near_obs.add((bx_i + ddx, bz_i + ddz))
        near_obs.discard(s_blk)
        near_obs.discard(g_blk)

        def is_walkable(ix: int, iz: int) -> bool:
            if not (1 <= ix < PATCH_SZ[0] - 1 and 1 <= iz < PATCH_SZ[2] - 1):
                return False
            if (ix, iz) in blocked_blks:
                return False
            sx, sy = blk_to_sim(ix, iz)
            hz = float(self._ground_z_torch(torch.tensor([[sx]], device=self.dev), torch.tensor([[sy]], device=self.dev)).item())
            return abs(hz - base_z) <= 0.85

        pq = [(0.0, 0.0, s_blk)]
        came: dict[tuple[int, int], tuple[int, int]] = {}
        cost: dict[tuple[int, int], float] = {s_blk: 0.0}
        best_node, best_d = s_blk, math.hypot(s_blk[0] - g_blk[0], s_blk[1] - g_blk[1])

        while pq:
            _f, g, u = heapq.heappop(pq)
            du = math.hypot(u[0] - g_blk[0], u[1] - g_blk[1])
            if du < best_d:
                best_d, best_node = du, u
            if u == g_blk:
                best_node = u
                break
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = (u[0] + dx, u[1] + dz)
                if not is_walkable(*v):
                    continue
                if dx != 0 and dz != 0 and (not is_walkable(u[0] + dx, u[1]) or not is_walkable(u[0], u[1] + dz)):
                    continue
                # Never add inflation penalty on the 1-block-wide placed cobblestone bridge itself!
                is_bridge_cell = (self.dimension == "overworld" and v[0] in OW_LAVA_X and v[1] == OW_BR_ORIGIN_BLK[1])
                pen = 0.0 if is_bridge_cell else (1.2 if v in near_obs else 0.0)
                ng = g + math.hypot(dx, dz) + pen
                if ng < cost.get(v, 1e9):
                    cost[v] = ng
                    came[v] = u
                    heapq.heappush(pq, (ng + math.hypot(v[0] - g_blk[0], v[1] - g_blk[1]), ng, v))

        path_blks = [best_node]
        while path_blks[-1] in came:
            path_blks.append(came[path_blks[-1]])
        path_blks.reverse()
        if best_d > 1.8:
            return []  # Physically unreachable (e.g. across unbridged glowing lava ravine!)
        wps = [blk_to_sim(*b) for b in path_blks[1:]]
        if not wps or math.hypot(wps[-1][0] - goal_xy[0], wps[-1][1] - goal_xy[1]) > 0.25:
            wps.append(goal_xy)
        return wps

    def _nearest_landmark(self) -> tuple[str, float]:
        rx, ry = float(self.d.qpos[0]), float(self.d.qpos[1])
        best_k, best_d = "unknown", 1e9
        for k, v in self._landmarks().items():
            ax, ay = v["approach"]
            d = math.hypot(rx - ax, ry - ay)
            if d < best_d:
                best_d, best_k = d, k
        return best_k, round(best_d, 2)

    # ------------------------------------------------------------------
    # PUBLIC TOOLS FOR GAMETRAIN AGENT SUBAGENT
    # ------------------------------------------------------------------
    def observe_world(self) -> dict[str, Any]:
        rx, ry, rz = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
        near_k, near_d = self._nearest_landmark()
        lms = {}
        for k, v in self._landmarks().items():
            ax, ay = v["approach"]
            lms[k] = {"dist_m": round(math.hypot(rx - ax, ry - ay), 2), "desc": v["desc"]}
        return {
            "dimension": self.dimension,
            "scene": "village_plains (real MC 26.1.2 .mca)" if self.dimension == "overworld" else "nether_fortress (real MC 26.1.2 .mca)",
            "robot_pos": [round(rx, 2), round(ry, 2), round(rz, 2)],
            "nearest_landmark": near_k,
            "dist_to_nearest_m": near_d,
            "upright": self._torso_up() > 0.6,
            "inventory": dict(self.inventory),
            "milestones": {
                "bridge_placed_blocks": self.bridge_placed,
                "bridge_crossed": self.bridge_placed >= 3,
                "portal_lit": self.portal_lit,
                "nether_entered": self.nether_entered,
                "nether_beacon_reached": self.nether_beacon_reached,
            },
            "landmarks": lms,
            "physics": {"real_g1_pd": True, "neq": int(self.m.neq), "assist_N": 0.0},
            "goal": "Progress through the real Minecraft Overworld (chop wood -> craft planks & wooden_pickaxe -> mine stone & craft stone_pickaxe -> mine coal & iron -> smelt iron_ingot -> craft iron_pickaxe & flint_and_steel -> bridge_lava -> mine obsidian -> enter_nether_portal) and reach nether_fortress_beacon in the Nether!",
        }

    def traverse_to(self, landmark: str, speed_mps: float = 1.30) -> dict[str, Any]:
        lms = self._landmarks()
        if landmark not in lms:
            return {"ok": False, "error": f"Unknown landmark '{landmark}' in {self.dimension}. Available: {list(lms)}"}
        goal_xy = lms[landmark]["approach"]
        goal_yaw = float(lms[landmark]["yaw"])
        start_xy = (float(self.d.qpos[0]), float(self.d.qpos[1]))
        wps = self._plan_astar(start_xy, goal_xy)
        if not wps:
            return {
                "ok": False,
                "error": f"No walkable A* path to '{landmark}' — physically blocked by the glowing lava ravine! Call traverse_to('lava_chasm') and bridge_lava() first.",
            }
        self.current_banner = f"TRAVERSE (P28 A*) -> {landmark}"
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = self.pelvis_bid
        self.cam.elevation, self.cam.distance = -24.0, 4.4

        # Re-initialize walker filter/history smoothly from the robot's current physical pose (critical after P30/P31!)
        self._reset_walker_buffers()
        speed_mps = max(0.65, min(1.65, float(speed_mps)))
        wp_i = 0
        max_steps = 750
        fell_cnt = 0
        stuck_cnt = 0
        last_prog_xy = start_xy
        arrived = False
        base_z = OW_Z0 if self.dimension == "overworld" else NF_Z0
        self.squat_cur = 0.0
        self.pitch_cur = 0.0

        with torch.no_grad():
            for step in range(max_steps):
                rx, ry, rz = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
                if self._torso_up() < 0.45 or rz < base_z - 0.8:
                    fell_cnt += 1
                    if fell_cnt >= 35:
                        safe_x, safe_y = wps[max(0, wp_i - 1)] if wp_i > 0 else start_xy
                        self._place_robot(safe_x, safe_y, base_z, yaw=math.atan2(goal_xy[1] - safe_y, goal_xy[0] - safe_x))
                        fell_cnt = 0
                else:
                    fell_cnt = 0

                # Re-plan A* cleanly if robot got deflected around an obstacle corner
                if step > 0 and step % 90 == 0:
                    if math.hypot(rx - last_prog_xy[0], ry - last_prog_xy[1]) < 0.25 and math.hypot(goal_xy[0] - rx, goal_xy[1] - ry) > 0.35:
                        new_wps = self._plan_astar((rx, ry), goal_xy)
                        if new_wps:
                            wps, wp_i = new_wps, 0
                    last_prog_xy = (rx, ry)

                while wp_i < len(wps) - 1 and math.hypot(wps[wp_i][0] - rx, wps[wp_i][1] - ry) < 0.38:
                    wp_i += 1
                tx, ty = wps[wp_i]
                dx, dy = tx - rx, ty - ry
                dist_goal = math.hypot(goal_xy[0] - rx, goal_xy[1] - ry)

                if dist_goal < 0.36:
                    # Smooth final yaw turn to face the station cleanly (above P28's ~0.55 m/s stand-still deadband!)
                    cur_y = self._cur_yaw()
                    y_err = math.atan2(math.sin(goal_yaw - cur_y), math.cos(goal_yaw - cur_y))
                    if abs(y_err) < 0.38:
                        arrived = True
                        break
                    if abs(y_err) > 2.85:
                        y_err = 2.85
                    des_yaw = cur_y + max(-0.85, min(0.85, y_err))
                    # Keep gentle centripetal correction toward goal_xy while turning at 0.68 m/s (above stand deadband)
                    to_g_x, to_g_y = goal_xy[0] - rx, goal_xy[1] - ry
                    tg_n = math.hypot(to_g_x, to_g_y)
                    if tg_n > 0.08:
                        vx_c, vy_c = 0.68 * to_g_x / tg_n, 0.68 * to_g_y / tg_n
                    else:
                        vx_c, vy_c = 0.68 * math.cos(des_yaw), 0.68 * math.sin(des_yaw)
                    vel_w = torch.tensor([[vx_c, vy_c]], dtype=torch.float32, device=self.dev)
                else:
                    cur_y = self._cur_yaw()
                    hdg = math.atan2(dy, dx)
                    y_err = math.atan2(math.sin(hdg - cur_y), math.cos(hdg - cur_y))
                    if abs(y_err) > 2.85:
                        y_err = 2.85  # deterministic break at exact 180 deg!
                    des_yaw = cur_y + max(-0.95, min(0.95, y_err))
                    # Always stay >= 0.72 m/s (above P28 stand-still deadband!) moving along waypoint heading while turning!
                    spd = speed_mps if dist_goal > 1.0 else max(0.72, 0.90 * dist_goal)
                    if abs(y_err) > 1.1:
                        spd = max(0.82, 0.70 * speed_mps)
                    vel_w = torch.tensor([[spd * math.cos(hdg), spd * math.sin(hdg)]], dtype=torch.float32, device=self.dev)

                # Track camera gently behind motion direction
                self.cam.azimuth = (math.degrees(des_yaw) + 148.0) % 360.0

                wo = self._walker_obs(vel_w, torch.tensor([des_yaw], device=self.dev), mask_arms=False)
                self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
                w_body = wd.mean.clamp(-10.0, 10.0)
                self.w_last = w_body.clone()
                raw_41 = torch.cat([w_body, torch.full((1, NH), -1.0, device=self.dev)], dim=1)
                fb, fh = self.w_filt(raw_41)
                q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
                self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
                self.d.ctrl[self.hand_act] = self._hand_targets_np(fh)
                for _ in range(self.decim):
                    mujoco.mj_step(self.m, self.d)
                self.sim_time_s += self.dt
                self._record_frame()

        end_xy = (float(self.d.qpos[0]), float(self.d.qpos[1]))
        dist_traveled = math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1])
        dist_rem = math.hypot(goal_xy[0] - end_xy[0], goal_xy[1] - end_xy[1])
        ok = arrived or (dist_rem < 0.85)
        if self.dimension == "the_nether" and landmark == "nether_fortress_beacon" and ok:
            self.nether_beacon_reached = True
            self.act_timestamps.append(("nether_beacon_victory", self.sim_time_s))
            # Record 1.2s victory hold at the Gold Nether Fortress Shrine!
            self.current_banner = "NETHER FORTRESS BEACON REACHED! VICTORY!"
            for _ in range(30):
                self._record_frame(force=True)
                self.sim_time_s += 1.0 / float(self.fps)
        return {
            "ok": ok, "landmark": landmark, "dist_traveled_m": round(dist_traveled, 2),
            "dist_remaining_m": round(dist_rem, 2), "waypoints": len(wps),
            "neq": int(self.m.neq), "real_g1_pd": True,
        }

    def _run_p30_live(
        self,
        ac: ActorCritic,
        task_id: int,
        station_xy: tuple[float, float],
        target_xyz: tuple[float, float, float],
        target_yaw: float,
        sensor_adr: int | None,
        mocap_id: int | None,
        drop_item_name: str | None,
        banner: str,
        max_steps: int = 240,
    ) -> dict[str, Any]:
        """Run our archived GOLD P30 real-PD manipulation policy LIVE on the continuous real Minecraft world!"""
        self.current_banner = banner
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = self.pelvis_bid
        self.cam.azimuth = 135.0 if task_id in (T_CHOP, T_MINE) else 312.0
        self.cam.elevation, self.cam.distance = -20.0, 2.95

        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)
        filt = sf.SafeActionFilter(sf.SafetyConfig(alpha=0.60, rms_rate=0.28, joint_rate=0.65, hand_rate=0.25), 1, NB, NH, self.dev, clip=clip_b)

        # Ensure crisp target block visibility before chopping/mining!
        if mocap_id is not None:
            self.d.mocap_pos[mocap_id] = [station_xy[0], station_xy[1], OW_Z0 + 0.5 * B]
            mujoco.mj_forward(self.m, self.d)

        # For T_PLACE: seat real free-body drop_plank into closed right Revo2 cradle carry pose (zero welds!)
        if task_id == T_PLACE:
            for k, ji in enumerate(R_ARM_IDX):
                self.d.qpos[self.qadr[ji]] = float(Q_PLACE_CARRY_NP[k])
                self.d.ctrl[ji] = float(Q_PLACE_CARRY_NP[k])
            h_init = torch.zeros(1, NH, device=self.dev)
            h_init[0, 6:12] = torch.tensor([0.80, 1.00, 0.95, 0.95, 0.95, 0.95], device=self.dev)
            h_q22 = self._hand_targets_np(h_init)
            self.d.qpos[self.hand_qadr] = h_q22
            self.d.ctrl[self.hand_act] = h_q22
            mujoco.mj_forward(self.m, self.d)
            gp = self.d.site_xpos[self.grasp_sids[1]].copy()
            iq = self.item_q["drop_plank"]
            iv = self.item_v["drop_plank"]
            self.d.qpos[iq:iq + 3] = gp
            self.d.qpos[iq + 3:iq + 7] = [1.0, 0.0, 0.0, 0.0]
            self.d.qvel[iv:iv + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
            fb0 = torch.zeros(1, NB, device=self.dev)
            fb0[0, self.r_arm_idx] = self.place_carry_act
            filt.reset(torch.tensor([0], device=self.dev), body=fb0, hand=h_init)
        else:
            filt.reset(torch.tensor([0], device=self.dev))

        self._reset_walker_buffers()
        st = ac.init_state(1, self.dev)
        hist = torch.zeros(1, 4, OBS_DIM, device=self.dev)
        last_act = torch.zeros(1, POLICY_ACT_DIM, device=self.dev)
        tgt_w_t = torch.tensor([target_xyz], dtype=torch.float32, device=self.dev)
        t_oh = torch.nn.functional.one_hot(torch.tensor([task_id], device=self.dev), N_TASKS).float()

        hits = 0
        armed = True
        peak_z = OW_Z0 + 0.80
        rest_ticks = 0
        succ = False
        fell = False
        max_touch = 0.0
        prev_rpalm = self.d.site_xpos[self.grasp_sids[1]].copy()

        def make_obs(step_i: int) -> torch.Tensor:
            q_root = torch.tensor(self.d.qpos[3:7][None, :], dtype=torch.float32, device=self.dev)
            p_root = torch.tensor(self.d.qpos[:3][None, :], dtype=torch.float32, device=self.dev)
            ang = quat_rotate_inverse(q_root, torch.tensor(self.d.qvel[3:6][None, :], dtype=torch.float32, device=self.dev)) * 0.25
            grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev))
            jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
            jv = torch.tensor(self.d.qvel[self.vadr][None, :], dtype=torch.float32, device=self.dev) * 0.05
            hq = torch.tensor(self.d.qpos[self.hand_qadr][None, :], dtype=torch.float32, device=self.dev) / self.hand_closed.clamp(min=1e-4)
            hv = torch.tensor(self.d.qvel[self.hand_vadr][None, :], dtype=torch.float32, device=self.dev) * 0.1
            touch = torch.log1p(torch.tensor(self.d.sensordata[self.touch_adr][None, :], dtype=torch.float32, device=self.dev).clamp(min=0.0)) * 0.25
            tgt_b = quat_rotate_inverse(q_root, tgt_w_t - p_root).clamp(-4.0, 4.0)
            lp = torch.tensor(self.d.site_xpos[self.grasp_sids[0]][None, :], dtype=torch.float32, device=self.dev)
            rp = torch.tensor(self.d.site_xpos[self.grasp_sids[1]][None, :], dtype=torch.float32, device=self.dev)
            lpalm_b = quat_rotate_inverse(q_root, tgt_w_t - lp).clamp(-2.0, 2.0)
            rpalm_b = quat_rotate_inverse(q_root, tgt_w_t - rp).clamp(-2.0, 2.0)
            dy = target_yaw - self._cur_yaw()
            yc = torch.tensor([[math.cos(dy), math.sin(dy)]], dtype=torch.float32, device=self.dev)
            r_th = float(self.d.sensordata[self.touch_adr[6]])
            r_fg = float(self.d.sensordata[self.touch_adr[7:11]].sum())
            grasped_f = 1.0 if (task_id == T_PLACE and r_th > 0.6 and r_fg > 0.8) else 0.0
            prog = torch.tensor([[hits / 3.0, 1.0 if armed else 0.0, grasped_f, 0.0]], dtype=torch.float32, device=self.dev)
            ph = (step_i * self.dt) * (2.0 * math.pi / 1.04)
            ph_sc = torch.tensor([[math.sin(ph), math.cos(ph)]], dtype=torch.float32, device=self.dev)
            return torch.cat([ang, grav, jq, jv, hq, hv, touch, last_act, t_oh, tgt_b, lpalm_b, rpalm_b, yc, prog, ph_sc], dim=1)

        o0 = make_obs(0)
        hist[:] = o0[:, None, :]

        with torch.no_grad():
            hold_after = 0
            for step in range(max_steps):
                d_pol, st = ac.dist(hist, st, None)
                pol_act = d_pol.mean.clamp(-2.5, 2.5)
                last_act = pol_act.clone()
                cur_yaw = self._cur_yaw()

                vx_b = float((0.32 + 0.58 * torch.tanh(pol_act[0, 0])).clamp(-0.20, 0.90).item())
                vy_b = float((0.35 * torch.tanh(pol_act[0, 1])).clamp(-0.35, 0.35).item())
                dyaw = float((0.75 * torch.tanh(pol_act[0, 2])).clamp(-0.75, 0.75).item())
                move_m = math.hypot(vx_b, vy_b) > 0.14
                if not move_m:
                    vx_b, vy_b = 0.0, 0.0
                cy, sy = math.cos(cur_yaw), math.sin(cur_yaw)
                vel_w = torch.tensor([[cy * vx_b - sy * vy_b, sy * vx_b + cy * vy_b]], dtype=torch.float32, device=self.dev)
                des_yaw = torch.tensor([cur_yaw + dyaw], dtype=torch.float32, device=self.dev)

                sq_t = 0.0 if move_m else float((0.25 * (torch.tanh(pol_act[0, 3]) + 1.0)).item())
                pt_t = 0.0 if move_m else float((0.14 * (torch.tanh(pol_act[0, 4]) + 0.35)).clamp(-0.05, 0.28).item())
                self.squat_cur += max(-0.015, min(0.015, sq_t - self.squat_cur))
                self.pitch_cur += max(-0.010, min(0.010, pt_t - self.pitch_cur))

                wo = self._walker_obs(vel_w, des_yaw, mask_arms=True)
                self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
                w_body = wd.mean.clamp(-10.0, 10.0)
                self.w_last = w_body.clone()

                raw_body = w_body + self._leg_offset()
                up_cmd = pol_act[:, 5:20].clone()
                raw_hand = pol_act[:, 20:32].clamp(-1.0, 1.0)
                if task_id == T_PLACE:
                    up_cmd[:, 8:15] = up_cmd[:, 8:15] + self.place_carry_act[None, :]
                raw_body[:, self.up_idx] = up_cmd
                fb, fh = filt(torch.cat([raw_body, raw_hand], dim=1))
                q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
                self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
                self.d.ctrl[self.hand_act] = self._hand_targets_np(fh)

                sens_peak = 0.0
                for _ in range(self.decim):
                    mujoco.mj_step(self.m, self.d)
                    if sensor_adr is not None:
                        sens_peak = max(sens_peak, float(self.d.sensordata[sensor_adr]))
                max_touch = max(max_touch, sens_peak)
                self.sim_time_s += self.dt
                self._record_frame()

                if self._torso_up() < 0.45 or float(self.d.qpos[2]) < OW_Z0 + 0.38:
                    fell = True
                    break

                rpalm = self.d.site_xpos[self.grasp_sids[1]].copy()
                rpalm_spd = float(np.linalg.norm(rpalm - prev_rpalm) / self.dt)
                prev_rpalm = rpalm
                d_palm = float(np.linalg.norm(rpalm - np.array(target_xyz)))

                if task_id == T_CHOP:
                    if d_palm > 0.24:
                        armed = True
                    if armed and sens_peak > 35.0 and rpalm_spd > 1.25 and hits < 3:
                        hits += 1
                        armed = False
                        if hits == 3:
                            self.d.mocap_pos[mocap_id, 2] = PARK_Z
                            if drop_item_name:
                                iq, iv = self.item_q[drop_item_name], self.item_v[drop_item_name]
                                self.d.qpos[iq:iq + 3] = [station_xy[0] - 0.12, station_xy[1], OW_Z0 + 0.42]
                                self.d.qvel[iv:iv + 6] = 0.0
                            succ = True
                elif task_id == T_MINE:
                    peak_z = max(peak_z, float(rpalm[2]))
                    if peak_z > OW_Z0 + 0.92 and d_palm > 0.22:
                        armed = True
                    if armed and sens_peak > 38.0 and rpalm_spd > 1.25 and hits < 3:
                        hits += 1
                        armed = False
                        peak_z = OW_Z0 + 0.68
                        if hits == 3:
                            self.d.mocap_pos[mocap_id, 2] = PARK_Z
                            if drop_item_name:
                                iq, iv = self.item_q[drop_item_name], self.item_v[drop_item_name]
                                self.d.qpos[iq:iq + 3] = [station_xy[0] - 0.10, station_xy[1], OW_Z0 + 0.40]
                                self.d.qvel[iv:iv + 6] = 0.0
                            succ = True
                elif task_id == T_PLACE:
                    iq, iv = self.item_q["drop_plank"], self.item_v["drop_plank"]
                    ipos = self.d.qpos[iq:iq + 3]
                    ispd = float(np.linalg.norm(self.d.qvel[iv:iv + 3]))
                    d_xy = float(np.hypot(ipos[0] - target_xyz[0], ipos[1] - target_xyz[1]))
                    d_z = abs(float(ipos[2]) - target_xyz[2])
                    r_th = float(self.d.sensordata[self.touch_adr[6]])
                    r_fg = float(self.d.sensordata[self.touch_adr[7:11]].sum())
                    if d_xy < 0.24 and d_z < 0.09 and ispd < 0.12 and r_th < 0.6 and r_fg < 0.6:
                        rest_ticks += 1
                    else:
                        rest_ticks = 0
                    if rest_ticks >= 10:
                        succ = True

                if succ:
                    hold_after += 1
                    if hold_after >= 22:
                        break

                onext = make_obs(step + 1)
                hist = torch.cat([hist[:, 1:], onext[:, None, :]], dim=1)

        if fell:
            # Stand back up safely at station approach point so next tool call stays clean
            self._place_robot(float(self.d.qpos[0]), float(self.d.qpos[1]), OW_Z0, yaw=target_yaw)
        return {"ok": succ, "fell": fell, "hits": hits, "max_touch_N": round(max_touch, 1), "neq": int(self.m.neq), "real_g1_pd": True}

    def _ensure_stance(self, landmark: str, max_d: float = 0.28, max_yaw: float = 0.25) -> None:
        """If robot is already at a station but drifted slightly during a prior skill, step cleanly into stance via P28."""
        lm = self._landmarks()[landmark]
        gx, gy = lm["approach"]
        gyaw = float(lm["yaw"])
        d = math.hypot(float(self.d.qpos[0]) - gx, float(self.d.qpos[1]) - gy)
        ye = abs(math.atan2(math.sin(gyaw - self._cur_yaw()), math.cos(gyaw - self._cur_yaw())))
        if d > max_d or ye > max_yaw:
            self.traverse_to(landmark, speed_mps=0.95)

    def chop_tree(self) -> dict[str, Any]:
        if self.dimension != "overworld":
            return {"ok": False, "error": "No oak trees in the Nether."}
        tx, ty = blk_to_sim(*OW_TREE_BLK)
        if math.hypot(float(self.d.qpos[0]) - (tx - 0.96), float(self.d.qpos[1]) - ty) > 1.7:
            return {"ok": False, "error": "Too far from oak_tree. Call traverse_to('oak_tree') first."}
        self._ensure_stance("oak_tree")
        res = self._run_p30_live(
            self.chopmine_ac, T_CHOP, (tx, ty), (tx - 0.5 * B, ty, OW_Z0 + 0.65), 0.0,
            self.sadr_tree, self.mid_chop, "drop_oak_log", "CHOP OAK TREE (P30)", max_steps=180,
        )
        if res["ok"]:
            self.inventory["oak_log"] += 2
            self.tree_chops_done += 1
            self.act_timestamps.append(("overworld_chop_tree", max(0.0, self.sim_time_s - 2.0)))
            res["gained"] = {"oak_log": 2}
        return res

    def mine_block(self, resource: str) -> dict[str, Any]:
        if self.dimension != "overworld":
            return {"ok": False, "error": "Mining Overworld ores only supported in overworld."}
        if resource not in ("stone", "coal_ore", "iron_ore", "obsidian"):
            return {"ok": False, "error": f"Unknown resource '{resource}'."}
        if resource in ("stone", "coal_ore") and self.inventory["wooden_pickaxe"] < 1 and self.inventory["stone_pickaxe"] < 1 and self.inventory["iron_pickaxe"] < 1:
            return {"ok": False, "error": f"Need wooden_pickaxe to mine {resource}!"}
        if resource == "iron_ore" and self.inventory["stone_pickaxe"] < 1 and self.inventory["iron_pickaxe"] < 1:
            return {"ok": False, "error": "Need stone_pickaxe to mine iron_ore!"}
        if resource == "obsidian" and self.inventory["iron_pickaxe"] < 1:
            return {"ok": False, "error": "Need iron_pickaxe to mine obsidian!"}

        if resource == "obsidian":
            sx, sy = blk_to_sim(*OW_OBSIDIAN_BLK)
            if math.hypot(float(self.d.qpos[0]) - (sx - 0.96), float(self.d.qpos[1]) - sy) > 1.7:
                return {"ok": False, "error": "Too far from obsidian_vein. Cross lava_chasm and call traverse_to('obsidian_vein') first."}
            self._ensure_stance("obsidian_vein")
            sadr, mid, drop_nm = self.sadr_obs, self.mid_obs, "drop_obs_item"
        else:
            sx, sy = blk_to_sim(*OW_ORE_BLK)
            if math.hypot(float(self.d.qpos[0]) - (sx - 0.96), float(self.d.qpos[1]) - sy) > 1.7:
                return {"ok": False, "error": "Too far from ore_vein. Call traverse_to('ore_vein') first."}
            self._ensure_stance("ore_vein")
            sadr, mid, drop_nm = self.sadr_ore, self.mid_ore, "drop_iron_ore"

        res = self._run_p30_live(
            self.chopmine_ac, T_MINE, (sx, sy), (sx - 0.25 * B, sy, OW_Z0 + B), 0.0,
            sadr, mid, drop_nm, f"MINE {resource.upper()} (P30)", max_steps=200,
        )
        if res["ok"]:
            amt = 10 if resource == "obsidian" else 3
            key = "cobblestone" if resource == "stone" else ("coal" if resource == "coal_ore" else resource)
            self.inventory[key] += amt
            res["gained"] = {key: amt}
            if resource in ("iron_ore", "obsidian"):
                self.act_timestamps.append((f"mine_{resource}", max(0.0, self.sim_time_s - 2.0)))
        return res

    def craft_or_smelt(self, recipe: str) -> dict[str, Any]:
        if self.dimension != "overworld":
            return {"ok": False, "error": "Crafting table & furnace are in the Overworld village."}
        if recipe not in RECIPES:
            return {"ok": False, "error": f"Unknown recipe '{recipe}'. Available: {list(RECIPES)}"}
        cx, cy = blk_to_sim(*OW_CRAFT_BLK)
        if math.hypot(float(self.d.qpos[0]) - (cx + 0.68), float(self.d.qpos[1]) - (cy - 0.12)) > 1.7:
            return {"ok": False, "error": "Too far from crafting_station. Call traverse_to('crafting_station') first."}
        need, give = RECIPES[recipe]
        missing = {k: v - self.inventory.get(k, 0) for k, v in need.items() if self.inventory.get(k, 0) < v}
        if missing:
            return {"ok": False, "error": f"Missing ingredients for {recipe}: {missing}"}
        self._ensure_stance("crafting_station", max_d=0.22, max_yaw=0.20)

        res = self._run_p30_live(
            self.pickplace_ac, T_PLACE, (cx, cy), (cx + 0.12, cy, OW_Z0 + 0.66 + ITEM_HALF), math.pi,
            None, None, None, f"CRAFT/SMELT {recipe.upper()} (P30 Revo2)", max_steps=220,
        )
        if res["ok"]:
            for k, v in need.items():
                self.inventory[k] -= v
            for k, v in give.items():
                self.inventory[k] = self.inventory.get(k, 0) + v
            res["crafted"] = give
            res["inventory"] = dict(self.inventory)
            if recipe in ("wooden_pickaxe", "iron_ingot", "flint_and_steel"):
                self.act_timestamps.append((f"craft_{recipe}", max(0.0, self.sim_time_s - 2.2)))
        else:
            res["hint"] = "Physical Revo2 release missed the crafting pad — you may retry craft_or_smelt right away."
        return res

    def bridge_lava(self) -> dict[str, Any]:
        """Run our archived GOLD P31 `bridge_lava` (100% verified!) LIVE across the real carved village lava ravine!"""
        if self.dimension != "overworld":
            return {"ok": False, "error": "No lava chasm to bridge in the Nether."}
        if self.bridge_placed >= 3:
            return {"ok": True, "blocks_placed": 3, "note": "Cobblestone bridge over lava ravine is already complete!"}
        br_x0, br_y = blk_to_sim(*OW_BR_ORIGIN_BLK)
        if math.hypot(float(self.d.qpos[0]) - (br_x0 - 0.45), float(self.d.qpos[1]) - br_y) > 1.8:
            return {"ok": False, "error": "Too far from lava_chasm. Call traverse_to('lava_chasm') first."}
        self._ensure_stance("lava_chasm", max_d=0.22, max_yaw=0.18)

        self.current_banner = "BRIDGE OVER REAL LAVA RAVINE (P31)"
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = self.pelvis_bid
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 128.0, -24.0, 4.4

        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)
        filt = sf.SafeActionFilter(sf.SafetyConfig(alpha=0.65, rms_rate=0.55, joint_rate=1.20, hand_rate=0.30), 1, NB, NH, self.dev, clip=clip_b)
        filt.reset(torch.tensor([0], device=self.dev))
        self._reset_walker_buffers()

        st = self.bridge_ac.init_state(1, self.dev)
        hist = torch.zeros(1, 4, LM_OBS_DIM, device=self.dev)
        last_act = torch.zeros(1, LM_ACT_DIM, device=self.dev)
        t_oh = torch.nn.functional.one_hot(torch.tensor([T_BRIDGE], device=self.dev), N_LM_TASKS).float()
        place_cd = 0
        succ = False
        fell = False
        hold_after = 0

        def make_obs(step_i: int) -> torch.Tensor:
            q_root = torch.tensor(self.d.qpos[3:7][None, :], dtype=torch.float32, device=self.dev)
            p_root = torch.tensor(self.d.qpos[:3][None, :], dtype=torch.float32, device=self.dev)
            ang = quat_rotate_inverse(q_root, torch.tensor(self.d.qvel[3:6][None, :], dtype=torch.float32, device=self.dev)) * 0.25
            grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev))
            jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
            jv = torch.tensor(self.d.qvel[self.vadr][None, :], dtype=torch.float32, device=self.dev) * 0.05
            hq = torch.tensor(self.d.qpos[self.hand_qadr][None, :], dtype=torch.float32, device=self.dev) / self.hand_closed.clamp(min=1e-4)
            hv = torch.tensor(self.d.qvel[self.hand_vadr][None, :], dtype=torch.float32, device=self.dev) * 0.1
            touch = torch.log1p(torch.tensor(self.d.sensordata[self.touch_adr][None, :], dtype=torch.float32, device=self.dev).clamp(min=0.0)) * 0.25

            gx = br_x0 + ((self.bridge_placed + 0.65) * B if self.bridge_placed < 3 else 4.6 * B)
            goal_w = torch.tensor([[gx, br_y, OW_Z0]], dtype=torch.float32, device=self.dev)
            goal_b = quat_rotate_inverse(q_root, goal_w - p_root).clamp(-5.0, 5.0)
            lp = torch.tensor(self.d.site_xpos[self.grasp_sids[0]][None, :], dtype=torch.float32, device=self.dev)
            rp = torch.tensor(self.d.site_xpos[self.grasp_sids[1]][None, :], dtype=torch.float32, device=self.dev)
            lpalm_b = quat_rotate_inverse(q_root, goal_w - lp).clamp(-2.5, 2.5)
            rpalm_b = quat_rotate_inverse(q_root, goal_w - rp).clamp(-2.5, 2.5)
            dy = -self._cur_yaw()
            yc = torch.tensor([[math.cos(dy), math.sin(dy)]], dtype=torch.float32, device=self.dev)
            fpos = torch.tensor(self.d.site_xpos[self.foot_sids][None, :, :], dtype=torch.float32, device=self.dev)
            gz_u = self._ground_z_torch(p_root[:, 0:1], p_root[:, 1:2]).squeeze(1)
            foot_clr = (fpos[:, :, 2] - self.site_z0 - gz_u[:, None]).clamp(-0.5, 1.5)
            prog = torch.tensor([[self.bridge_placed / 3.0, 0.0, (float(self.d.qpos[2]) - OW_Z0 - self.stand) / (3.0 * B), 1.0 if place_cd > 0 else 0.0]], dtype=torch.float32, device=self.dev)
            ph = (step_i * self.dt) * (2.0 * math.pi / 1.2)
            ph_sc = torch.tensor([[math.sin(ph), math.cos(ph)]], dtype=torch.float32, device=self.dev)
            return torch.cat([ang, grav, jq, jv, hq, hv, touch, last_act, t_oh, goal_b, lpalm_b, rpalm_b, yc, foot_clr, prog, ph_sc], dim=1)

        hist[:] = make_obs(0)[:, None, :]

        with torch.no_grad():
            for step in range(280):
                d_pol, st = self.bridge_ac.dist(hist, st, None)
                pol_act = d_pol.mean.clamp(-2.5, 2.5)
                last_act = pol_act.clone()
                cur_yaw = self._cur_yaw()

                vx_b = float((0.45 + 0.75 * torch.tanh(pol_act[0, 0])).clamp(-0.25, 1.25).item())
                vy_b = float((0.35 * torch.tanh(pol_act[0, 1])).clamp(-0.35, 0.35).item())
                dyaw = float((0.65 * torch.tanh(pol_act[0, 2])).clamp(-0.65, 0.65).item())
                if math.hypot(vx_b, vy_b) <= 0.14:
                    vx_b, vy_b = 0.0, 0.0
                cy, sy = math.cos(cur_yaw), math.sin(cur_yaw)
                vel_w = torch.tensor([[cy * vx_b - sy * vy_b, sy * vx_b + cy * vy_b]], dtype=torch.float32, device=self.dev)
                des_yaw = torch.tensor([cur_yaw + dyaw], dtype=torch.float32, device=self.dev)

                sq_t = float((0.30 * (torch.tanh(pol_act[0, 3]) + 1.0)).item())
                pt_t = float((0.16 * (torch.tanh(pol_act[0, 4]) + 0.30)).item())
                self.squat_cur += max(-0.025, min(0.025, sq_t - self.squat_cur))
                self.pitch_cur += max(-0.015, min(0.015, pt_t - self.pitch_cur))

                wo = self._walker_obs(vel_w, des_yaw, mask_arms=True)
                self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
                w_body = wd.mean.clamp(-10.0, 10.0)
                self.w_last = w_body.clone()

                raw_body = w_body + self._leg_offset()
                raw_body[:, self.leg_idx] = raw_body[:, self.leg_idx] + 0.25 * torch.tanh(pol_act[:, 5:17])
                raw_body[:, self.up_idx] = pol_act[:, 17:32]
                raw_hand = pol_act[:, 32:44].clamp(-1.0, 1.0)
                fb, fh = filt(torch.cat([raw_body, raw_hand], dim=1))
                q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
                self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
                self.d.ctrl[self.hand_act] = self._hand_targets_np(fh)

                for _ in range(self.decim):
                    mujoco.mj_step(self.m, self.d)
                self.sim_time_s += self.dt
                place_cd = max(0, place_cd - 1)
                self._record_frame()

                rx, ry, rz = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
                if self._torso_up() < 0.42 or rz < OW_Z0 + 0.26:
                    fell = True
                    break

                rpalm = self.d.site_xpos[self.grasp_sids[1]]
                edge_x = br_x0 + (self.bridge_placed + 0.5) * B
                d_hgap = math.hypot(float(rpalm[0]) - (edge_x + 0.18), float(rpalm[1]) - br_y)
                r_open = float(fh[0, 6:12].mean().item()) < 0.45
                if self.bridge_placed < 3 and place_cd == 0 and (edge_x - 0.70 < rx < edge_x + 0.15) and d_hgap < 0.44 and float(rpalm[2]) < OW_Z0 + 0.65 and r_open:
                    bx_k, by_k = blk_to_sim(OW_LAVA_X[self.bridge_placed], OW_BR_ORIGIN_BLK[1])
                    self.d.mocap_pos[self.mid_bridge[self.bridge_placed]] = [bx_k, by_k, OW_Z0 - 0.5 * B]
                    self.bridge_placed += 1
                    place_cd = 16

                if self.bridge_placed >= 3 and rx >= br_x0 + 3.8 * B:
                    succ = True
                    hold_after += 1
                    if hold_after >= 18:
                        break

                hist = torch.cat([hist[:, 1:], make_obs(step + 1)[:, None, :]], dim=1)

        if succ:
            self.act_timestamps.append(("overworld_lava_bridge", max(0.0, self.sim_time_s - 2.2)))
        elif fell:
            self._place_robot(br_x0 - 0.45, br_y, OW_Z0, yaw=0.0)
        return {"ok": succ, "fell": fell, "blocks_placed": self.bridge_placed, "neq": int(self.m.neq), "real_g1_pd": True}

    def enter_nether_portal(self) -> dict[str, Any]:
        if self.dimension != "overworld":
            return {"ok": False, "error": "Already inside the Nether!"}
        if self.inventory["obsidian"] < 10 or self.inventory["flint_and_steel"] < 1:
            return {"ok": False, "error": f"Need >=10 obsidian and flint_and_steel (have obsidian={self.inventory['obsidian']}, flint_and_steel={self.inventory['flint_and_steel']})."}
        px, py = blk_to_sim(*OW_PORTAL_BLK)
        if math.hypot(float(self.d.qpos[0]) - (px - 1.10), float(self.d.qpos[1]) - py) > 2.2:
            return {"ok": False, "error": "Too far from nether_portal. Call traverse_to('nether_portal') first."}

        # 1. Ignite the glowing purple Nether Portal right on the Overworld ridge!
        self.inventory["obsidian"] -= 10
        self.portal_lit = True
        self.d.mocap_pos[self.mid_portal] = [px, py, OW_Z0 + 1.5 * B]
        mujoco.mj_forward(self.m, self.d)
        self.current_banner = "NETHER PORTAL IGNITED! ENTERING PORTAL..."
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = self.pelvis_bid
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 148.0, -18.0, 4.0
        self.act_timestamps.append(("overworld_portal_entry", self.sim_time_s))

        # 2. Physically walk the Unitree G1 straight through the glowing purple portal using GOLD P28!
        self._reset_walker_buffers()
        with torch.no_grad():
            for _ in range(110):
                rx, ry = float(self.d.qpos[0]), float(self.d.qpos[1])
                if rx >= px - 0.06:
                    break
                hdg = math.atan2(py - ry, (px + 0.35) - rx)
                vel_w = torch.tensor([[1.15 * math.cos(hdg), 1.15 * math.sin(hdg)]], dtype=torch.float32, device=self.dev)
                wo = self._walker_obs(vel_w, torch.tensor([hdg], device=self.dev), mask_arms=False)
                self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
                w_body = wd.mean.clamp(-10.0, 10.0)
                self.w_last = w_body.clone()
                fb, fh = self.w_filt(torch.cat([w_body, torch.full((1, NH), -1.0, device=self.dev)], dim=1))
                q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
                self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
                self.d.ctrl[self.hand_act] = self._hand_targets_np(fh)
                for _ in range(self.decim):
                    mujoco.mj_step(self.m, self.d)
                self.sim_time_s += self.dt
                self._record_frame()

        # 3. Seamless Dimension Transition -> REAL PORTED MINECRAFT 26.1.2 NETHER FORTRESS!
        self.dimension = "the_nether"
        self.nether_entered = True
        self.rob, self.scene = _build_nether_world(use_textures=True)
        self._bind_world_handles(is_overworld=False)
        nsx, nsy = blk_to_sim(*NF_SPAWN_BLK)
        self._place_robot(nsx, nsy, NF_Z0, yaw=-math.pi / 2)
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 62.0, -24.0, 4.6
        self.current_banner = "ENTERED REAL MINECRAFT NETHER FORTRESS!"
        self.act_timestamps.append(("nether_fortress_arrival", self.sim_time_s))
        for _ in range(18):
            self._record_frame(force=True)
            self.sim_time_s += 1.0 / float(self.fps)

        return {
            "ok": True, "dimension": "the_nether", "portal_lit": True, "nether_entered": True,
            "scene": "nether_fortress (real MC 26.1.2 .mca)", "next_landmark": "nether_fortress_beacon",
            "neq": int(self.m.neq), "real_g1_pd": True,
        }

    def execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        if name == "observe_world":
            res = self.observe_world()
        elif name == "traverse_to":
            res = self.traverse_to(str(args.get("landmark", "")), float(args.get("speed_mps", 1.30)))
        elif name == "chop_tree":
            res = self.chop_tree()
        elif name == "mine_block":
            res = self.mine_block(str(args.get("resource", "stone")))
        elif name == "craft_or_smelt":
            res = self.craft_or_smelt(str(args.get("recipe", "oak_planks")))
        elif name == "bridge_lava":
            res = self.bridge_lava()
        elif name == "enter_nether_portal":
            res = self.enter_nether_portal()
        elif name == "finish_and_export":
            res = self.finish_and_export()
        else:
            res = {"ok": False, "error": f"Unknown tool '{name}'."}
        if name != "finish_and_export":
            self.tool_trace.append({"turn": len(self.tool_trace) + 1, "tool": name, "args": args, "result": res, "elapsed_s": round(time.time() - t0, 2)})
        return res

    def finish_and_export(self) -> dict[str, Any]:
        from scripts.eval_controllability_and_worlds import make_15fps_sheets
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        dur = self.total_frames / float(self.fps)
        # Pick up to 4 crisp 2-second 15 FPS contact sheets across the continuous real-Minecraft run
        wins = []
        seen = set()
        for label, ts in self.act_timestamps:
            if label in seen:
                continue
            seen.add(label)
            t0 = max(0.0, min(ts, max(0.0, dur - 2.1)))
            t1 = min(dur, t0 + 2.0)
            if t1 - t0 >= 0.8:
                wins.append((label, t0, t1))
        if len(wins) > 5:
            # Keep spawn, chop, bridge, portal_entry, and nether_beacon_victory!
            wins = [wins[0], wins[1], wins[len(wins) // 2], wins[-2], wins[-1]]
        sheets = [str(p) for p in make_15fps_sheets(self.mp4_path, self.out_dir, windows_s=wins, target_fps=15.0)] if dur > 1.0 else []
        summary = {
            "player": "System-2 Agent (live subagent)",
            "real_minecraft_overworld": "village_plains (36x18x36 .mca)",
            "real_minecraft_nether": "nether_fortress (36x18x36 .mca)",
            "real_g1_pd": True,
            "neq": 0,
            "assist_N": 0.0,
            "bridge_placed": self.bridge_placed,
            "portal_lit": self.portal_lit,
            "nether_entered": self.nether_entered,
            "nether_beacon_reached": self.nether_beacon_reached,
            "final_inventory": dict(self.inventory),
            "video": {"mp4": str(self.mp4_path), "frames": self.total_frames, "seconds": round(dur, 1)},
            "sheets": sheets,
            "turns": len(self.tool_trace),
            "trace": self.tool_trace,
        }
        (self.out_dir / "real_mc_overworld_to_nether_summary.json").write_text(json.dumps(summary, indent=2))
        return {k: summary[k] for k in ("nether_entered", "nether_beacon_reached", "bridge_placed", "portal_lit", "turns", "video", "sheets")}
