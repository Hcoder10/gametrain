"""Physically embodied Minecraft survival primitives for Unitree G1 EDU U8 + BrainCo Revo2 Touch hands.

Translates real-world Minecraft block coordinates (a tree log, cobblestone/ore block, door, chest, empty build cell,
3x3 crafting table, or furnace) into exact bipedal waypoints + System-2 motion-sketch contact tokens (`sketch.py`)
so the same Looped MoE body controller executes them stably in both MuJoCo and a live Minecraft server.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .routes import MOVES
from .sketch import K, L

# Exact 3x3 crafting grid recipes: list of (row, col) in {0, 1, 2}^2 (row 0 = far edge, row 2 = near edge; col 0 = left)
RECIPES: dict[str, list[tuple[int, int]]] = {
    "planks":         [(1, 1)],
    "sticks":         [(1, 1), (2, 1)],
    "torch":          [(1, 1), (2, 1)],
    "crafting_table": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "wooden_sword":   [(0, 1), (1, 1), (2, 1)],
    "stone_sword":    [(0, 1), (1, 1), (2, 1)],
    "iron_sword":     [(0, 1), (1, 1), (2, 1)],
    "wooden_pickaxe": [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)],
    "stone_pickaxe":  [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)],
    "iron_pickaxe":   [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)],
    "wooden_axe":     [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)],
    "stone_axe":      [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)],
    "iron_axe":       [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)],
    "furnace":        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)],
    "chest":          [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)],
    "bucket":         [(1, 0), (2, 1), (1, 2)],
    "flint_and_steel":[(1, 0), (2, 1)],
    "blaze_powder":   [(1, 1)],
    "eye_of_ender":   [(1, 0), (1, 1)],
    "bed":            [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)],
}


def _approach_frame(robot_pos, block_pos) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose a cardinal standing cell directly in front of `block_pos` (integer or float MC block coords),
    returning (stand_block_pos, forward_xz, right_xz) in Minecraft axes (+x east, +z south)."""
    bx, by, bz = math.floor(block_pos[0]), math.floor(block_pos[1]), math.floor(block_pos[2])
    dx = (bx + 0.5) - float(robot_pos[0])
    dz = (bz + 0.5) - float(robot_pos[2])
    if abs(dx) >= abs(dz):
        fwd = np.array([1.0 if dx >= 0 else -1.0, 0.0], dtype=np.float64)
    else:
        fwd = np.array([0.0, 1.0 if dz >= 0 else -1.0], dtype=np.float64)
    # In MC axes (+x east, +z south): rotating forward 90 deg clockwise (robot's right) is (-fwd_z, fwd_x)
    right = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    stand = np.array([bx + 0.5 - 0.78 * fwd[0], float(robot_pos[1]), bz + 0.5 - 0.78 * fwd[1]], dtype=np.float64)
    return stand, fwd, right


def craft_plan(robot_pos, table_block, recipe: str, to_sim: Callable) -> tuple[list, list[int], list]:
    """Walk to a 3x3 crafting table and physically place every ingredient slot with left/right hands + press output."""
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}; choose from {', '.join(sorted(RECIPES))}")
    bx, by, bz = math.floor(table_block[0]), math.floor(table_block[1]), math.floor(table_block[2])
    stand, fwd, right = _approach_frame(robot_pos, (bx, by, bz))
    wps = [to_sim(stand.tolist())]
    kinds = [MOVES["walk"]]
    hands = []
    for (row, col) in RECIPES[recipe]:
        du = -0.18 + (1 - row) * 0.16  # ergonomic G1 arm workspace on table top
        dv = (col - 1) * 0.22
        pt = [bx + 0.5 + du * fwd[0] + dv * right[0], by + 1.03, bz + 0.5 + du * fwd[1] + dv * right[1]]
        limb = L["left_hand"] if col == 0 else (L["right_hand"] if col == 2 else (L["right_hand"] if row % 2 == 0 else L["left_hand"]))
        hands.append((limb, K["place"], to_sim(pt), 0))
    # Collect crafted item from front-right corner of the crafting table
    out_pt = [bx + 0.5 - 0.34 * fwd[0] + 0.22 * right[0], by + 1.03, bz + 0.5 - 0.34 * fwd[1] + 0.22 * right[1]]
    hands.append((L["right_hand"], K["press"], to_sim(out_pt), 0))
    return wps, kinds, hands


def smelt_plan(robot_pos, furnace_block, to_sim: Callable, fuel_count: int = 1, ore_count: int = 1,
               collect: bool = True) -> tuple[list, list[int], list]:
    """Walk to a furnace, squat stably to place fuel in lower chamber, stand to load ore in upper chamber, collect."""
    bx, by, bz = math.floor(furnace_block[0]), math.floor(furnace_block[1]), math.floor(furnace_block[2])
    stand, fwd, right = _approach_frame(robot_pos, (bx, by, bz))
    wps = [to_sim(stand.tolist())]
    kinds = [MOVES["walk"]]
    hands = []
    face_x = bx + 0.5 - 0.42 * fwd[0]
    face_z = bz + 0.5 - 0.42 * fwd[1]
    fuel_pt = [face_x - 0.10 * right[0], by + 0.36, face_z - 0.10 * right[1]]
    ore_pt  = [face_x + 0.06 * right[0], by + 0.80, face_z + 0.06 * right[1]]
    out_pt  = [face_x + 0.24 * right[0], by + 0.72, face_z + 0.24 * right[1]]
    for i in range(max(1, int(fuel_count))):
        hands.append((L["left_hand"] if i % 2 == 0 else L["right_hand"], K["place"], to_sim(fuel_pt), 0))
    for i in range(max(1, int(ore_count))):
        hands.append((L["right_hand"] if i % 2 == 0 else L["left_hand"], K["place"], to_sim(ore_pt), 0))
    if collect:
        hands.append((L["right_hand"], K["press"], to_sim(out_pt), 0))
    return wps, kinds, hands


def mine_plan(robot_pos, target_block, to_sim: Callable, hits: int = 3) -> tuple[list, list[int], list]:
    """Walk up to a block (log, stone, ore) and physically swing strikes until it breaks."""
    bx, by, bz = math.floor(target_block[0]), math.floor(target_block[1]), math.floor(target_block[2])
    stand, fwd, _ = _approach_frame(robot_pos, (bx, by, bz))
    wps = [to_sim(stand.tolist())]
    kinds = [MOVES["walk"]]
    face = [bx + 0.5 - 0.46 * fwd[0], by + 0.72, bz + 0.5 - 0.46 * fwd[1]]
    hands = [(L["right_hand"] if i % 2 == 0 else L["left_hand"], K["strike"], to_sim(face), 0) for i in range(max(1, int(hits)))]
    return wps, kinds, hands


def interact_plan(robot_pos, target_block, to_sim: Callable, kind: str = "chest",
                  deposit: bool = False) -> tuple[list, list[int], list]:
    """Walk up to a door, chest, trapdoor, or lever and physically operate it (and walk through doors)."""
    bx, by, bz = math.floor(target_block[0]), math.floor(target_block[1]), math.floor(target_block[2])
    stand, fwd, right = _approach_frame(robot_pos, (bx, by, bz))
    wps = [to_sim(stand.tolist())]
    kinds = [MOVES["walk"]]
    hands = []
    if kind == "door":
        handle = [bx + 0.5 - 0.28 * fwd[0] + 0.35 * right[0], by + 1.30, bz + 0.5 - 0.28 * fwd[1] + 0.35 * right[1]]
        hands.append((L["right_hand"], K["press"], to_sim(handle), 0))
        through = [bx + 0.5 + fwd[0], float(robot_pos[1]), bz + 0.5 + fwd[1]]
        wps.append(to_sim(through))
        kinds.append(MOVES["walk"])
    elif kind == "chest":
        latch = [bx + 0.5 - 0.44 * fwd[0], by + 0.85, bz + 0.5 - 0.44 * fwd[1]]
        hands.append((L["right_hand"], K["press"], to_sim(latch), 0))
        if deposit:
            tray = [bx + 0.5, by + 0.96, bz + 0.5]
            hands.append((L["left_hand"], K["place"], to_sim(tray), 0))
    elif kind == "trapdoor":
        pt = [bx + 0.5 - 0.30 * fwd[0], by + 0.55, bz + 0.5 - 0.30 * fwd[1]]
        hands.append((L["right_hand"], K["press"], to_sim(pt), 0))
    else:  # lever / button
        pt = [bx + 0.5 - 0.35 * fwd[0], by + 1.15, bz + 0.5 - 0.35 * fwd[1]]
        hands.append((L["right_hand"], K["press"], to_sim(pt), 0))
    return wps, kinds, hands


def build_plan(robot_pos, target_cell, to_sim: Callable) -> tuple[list, list[int], list]:
    """Walk beside an empty target cell and physically open the Revo2 hand to place a block there."""
    bx, by, bz = math.floor(target_cell[0]), math.floor(target_cell[1]), math.floor(target_cell[2])
    stand, fwd, _ = _approach_frame(robot_pos, (bx, by, bz))
    wps = [to_sim(stand.tolist())]
    kinds = [MOVES["walk"]]
    place_pt = [bx + 0.5 - 0.35 * fwd[0], by + 1.0, bz + 0.5 - 0.35 * fwd[1]]
    hands = [(L["right_hand"], K["place"], to_sim(place_pt), 0)]
    return wps, kinds, hands
