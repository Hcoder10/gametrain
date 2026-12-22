"""Regression tests for SVM-v5 drop-off depth visibility and bridge fluid-seal / 1x1 pit guards."""
from __future__ import annotations

import numpy as np
import torch

from experiments.supervisualmimic.kinematics import DiffFK
from experiments.svm_moe_v4.camera_v4 import TorsoDepthCameraV4
from experiments.svm_moe_v4.mc_cmd_v4 import MAX_BOXES_V4, MC_BLOCK_M, select_nearest_pool_boxes
from experiments.svm_moe_v4.train_mc_ppo_v4 import extract_robot_names
from gameborn import spec as gspec
from gameborn.mc_bridge_survival import RealPDBridgeEngine


def _render_from_pool(cam, robot, ppos, phalf, floor_z: float, drop_depth: float):
    bx, z_used = select_nearest_pool_boxes(ppos, phalf, 0.0, 0.0, floor_z + 0.78, 0.0, floor_z, MAX_BOXES_V4, drop_depth=drop_depth)
    aux = torch.tensor([[0.0, 0.0, (floor_z + 0.78) - z_used, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    qj = torch.tensor(robot.default_q[: robot.nu], dtype=torch.float32)[None]
    _, zm, _, _, _ = cam.render(aux, qj, torch.from_numpy(bx)[None], noisy=False)
    return bx, z_used, zm[0].numpy()


def test_dropoff_depth_visibility_and_flat_equivalence():
    B = MC_BLOCK_M
    dd = 2.5 * B
    fz = 63.0
    robot = gspec.build("g1", real_g1_pd=True)
    body_names, joint_names, _ = extract_robot_names(robot.model, robot.nu)
    cam = TorsoDepthCameraV4(body_names, DiffFK(robot.model, body_names, joint_names))

    p_flat = np.array([[0.0, 0.0, fz - 0.5 * B]], dtype=np.float32)
    h_flat = np.array([[10.0, 10.0, 0.5 * B]], dtype=np.float32)
    _, zu0, zm0 = _render_from_pool(cam, robot, p_flat, h_flat, fz, 0.0)
    _, zu1, zm1 = _render_from_pool(cam, robot, p_flat, h_flat, fz, dd)
    assert abs(zu0 - fz) < 1e-5 and abs(zu1 - (fz - dd)) < 1e-5
    assert float(np.abs(zm0 - zm1).max()) < 2e-3

    p_cliff = np.array([[-2.225, 0.0, fz - 0.5 * B]], dtype=np.float32)
    h_cliff = np.array([[2.775, 5.0, 0.5 * B]], dtype=np.float32)
    _, _, zc0 = _render_from_pool(cam, robot, p_cliff, h_cliff, fz, 0.0)
    _, _, zc1 = _render_from_pool(cam, robot, p_cliff, h_cliff, fz, dd)
    assert float((zc0 - zm0).max()) < 0.05
    assert float((zc1 - zm1).max()) > 0.80

    # Empty pool safe fallback
    _, zu_e = select_nearest_pool_boxes(
        np.full((8, 3), -1000.0, np.float32), np.full((8, 3), 0.1, np.float32),
        0.0, 0.0, fz + 0.78, 0.0, fz, MAX_BOXES_V4, drop_depth=dd,
    )
    assert abs(zu_e - fz) < 1e-5


def test_standing_support_slab_kept_under_clutter():
    B = MC_BLOCK_M
    dd = 2.5 * B
    fz = 63.0
    rng = np.random.default_rng(7)
    clutter_p = np.column_stack([rng.uniform(0.2, 4.0, 99), rng.uniform(-3.0, 3.0, 99), rng.uniform(fz, fz + 2.0, 99)]).astype(np.float32)
    clutter_h = np.full((99, 3), 0.36, dtype=np.float32)
    sup_p = np.array([[0.0, 0.0, fz - 0.5 * B]], dtype=np.float32)
    sup_h = np.array([[0.366, 0.366, 0.5 * B]], dtype=np.float32)
    bx, _ = select_nearest_pool_boxes(np.vstack([clutter_p, sup_p]), np.vstack([clutter_h, sup_h]), 0.0, 0.0, fz + 0.78, 0.0, fz, 24, drop_depth=dd)
    assert any(abs(r[0]) < 1e-4 and abs(r[1]) < 1e-4 and abs((r[2] + 0.5 * r[9]) - dd) < 1e-3 for r in bx)


def test_fluid_seal_and_orphan_1x1_pit():
    class _Dummy:
        _find_orphan_1x1_pit = RealPDBridgeEngine._find_orphan_1x1_pit
        _adjacent_fluid_or_hazard = RealPDBridgeEngine._adjacent_fluid_or_hazard

        def __init__(self, world):
            self.world = world

        def _block_name_at(self, x, y, z):
            return self.world.get((x, y, z), "air")

        def _is_passable(self, x, y, z, allow_water=False):
            nm = self._block_name_at(x, y, z)
            return nm == "air" or (allow_water and nm == "water")

    db = _Dummy({
        (0, 0, 0): "stone", (1, 0, 0): "water",
        (3, 0, 0): "stone", (3, 1, 0): "flowing_water",
        (5, 0, 0): "stone", (5, -1, 0): "lava",
        (11, 0, 10): "stone", (9, 0, 10): "stone", (10, 0, 11): "stone", (10, 0, 9): "stone",
    })
    assert db._adjacent_fluid_or_hazard(0, 0, 0, allow_water=False) == ("water", (1, 0, 0))
    assert db._adjacent_fluid_or_hazard(0, 0, 0, allow_water=True) is None
    assert db._adjacent_fluid_or_hazard(3, 0, 0, allow_water=False) == ("flowing_water", (3, 1, 0))
    assert db._adjacent_fluid_or_hazard(5, 0, 0, allow_water=True) == ("lava", (5, -1, 0))
    assert db._find_orphan_1x1_pit([(10, 0, 10)]) == (10, 0, 10)
    assert db._find_orphan_1x1_pit([(0, 0, 0)]) is None


def test_would_enclose_1x1_and_stair_up_no_cy3():
    import inspect

    class _Dummy:
        _would_enclose_1x1 = RealPDBridgeEngine._would_enclose_1x1

        def __init__(self, world):
            self.world = world

        def _is_passable(self, x, y, z, allow_water=False):
            return self.world.get((x, y, z), "air") == "air"

    # 3 walls around (0, 20, 0) at y=20; placing 4th wall at (1, 20, 0) closes a 1x1 box
    w = {(-1, 20, 0): "stone", (0, 20, 1): "stone", (0, 21, -1): "cobblestone"}
    d = _Dummy(w)
    assert not d._would_enclose_1x1((0, 20, 0), set())
    assert d._would_enclose_1x1((0, 20, 0), {(1, 20, 0)})
    assert d._would_enclose_1x1((0, 20, 0), {(1, 21, 0)})
    assert not d._would_enclose_1x1((0, 20, 0), {(2, 20, 0)})

    # Ensure dig_staircase_up clears full 3-block headroom (cy+3) pre-climb with tighter align_mine
    src = open("gameborn/mc_bridge_survival.py", encoding="utf-8").read()
    assert 'align_thr = 1.02 if blk[1] >= cy_m + 3 else 1.32' in src
    assert 'self.sm.pop("sup_prev_stage", "climb")' in src
    idx = src.index('self.sm["sup_next_overhead"] = []')
    block = src[idx - 260 : idx]
    assert "(nx, cy + 3, nz)" in block and "(nx, cy + 2, nz)" in block and "(nx, cy + 1, nz)" in block
    _ = inspect.getsource(RealPDBridgeEngine._would_enclose_1x1)


def test_created_adjacent_1x1_pits_and_stair_up_fill_or_block():
    class _Dummy:
        _would_enclose_1x1 = RealPDBridgeEngine._would_enclose_1x1
        _created_adjacent_1x1_pits = RealPDBridgeEngine._created_adjacent_1x1_pits

        def __init__(self, world):
            self.world = world

        def _is_passable(self, x, y, z, allow_water=False):
            nm = self.world.get((x, y, z), "air")
            return nm == "air" or (allow_water and nm == "water")

    # Run 2 exact corner: (68, 45, -7) bounded by E/N granite and W stone; placing S cobble at (68, 45, -6) seals a 1x1 pit.
    w = {
        (69, 45, -7): "granite",
        (68, 45, -8): "granite",
        (67, 45, -7): "stone",
        (68, 44, -7): "stone",
    }
    d = _Dummy(w)
    assert d._created_adjacent_1x1_pits({(68, 45, -6)}) == [(68, 45, -7)]
    # Pre-existing sealed 1x1 pit is NOT flagged as newly created.
    w[(68, 45, -6)] = "cobblestone"
    assert d._created_adjacent_1x1_pits({(68, 45, -5)}) == []
    # Open 2-block corridor (missing north wall) is NOT flagged as a 1x1 pit.
    del w[(68, 45, -6)]
    del w[(68, 45, -8)]
    assert d._created_adjacent_1x1_pits({(68, 45, -6)}) == []
    # Roofed/closed-top 1x1 pocket (solid at y+1) cannot be dropped into from above -> ignored.
    w[(68, 45, -8)] = "granite"
    w[(68, 46, -7)] = "stone"
    assert d._created_adjacent_1x1_pits({(68, 45, -6)}) == []
    # Open-top pit placed on a 2-deep trench returns both y=44 and y=45 bottom-up without duplicate.
    w2 = {
        (1, 10, 0): "stone", (-1, 10, 0): "stone", (0, 10, -1): "stone",
        (1, 11, 0): "stone", (-1, 11, 0): "stone", (0, 11, -1): "stone",
        (0, 9, 0): "stone",
    }
    d2 = _Dummy(w2)
    assert d2._created_adjacent_1x1_pits({(0, 10, 1), (0, 11, 1)}) == [(0, 10, 0), (0, 11, 0)]

    src = open("gameborn/mc_bridge_survival.py", encoding="utf-8").read()
    assert "adj_pits = self._created_adjacent_1x1_pits(set(to_place))" in src
    assert 'would_create_1x1_pit_{list(pit_blocked)}' in src
    assert "to_place = pit_fill + to_place" in src


def test_pick_stair_up_side_dir_and_walled_climb_routing():
    class _Dummy:
        _pick_stair_up_side_dir = RealPDBridgeEngine._pick_stair_up_side_dir

        def __init__(self, solid):
            self.solid = set(solid)

        def _is_passable(self, x, y, z, allow_water=False):
            return (x, y, z) not in self.solid

    # Run 1 shaft: 2-wide x=1..2 going south (dx=0, dz=1), solid rock wall at x=0 and x=3.
    wall = {(0, y, z) for y in range(52, 60) for z in range(-4, 4)} | {(3, y, z) for y in range(52, 60) for z in range(-4, 4)}
    d = _Dummy(wall)
    # Standing in west lane x=1 -> picks east open lane (+1, 0).
    assert d._pick_stair_up_side_dir(1, 54, -2, 0, 1) == (1, 0)
    # Standing in east lane x=2 -> picks west open lane (-1, 0) instead of digging into x=3 wall!
    assert d._pick_stair_up_side_dir(2, 54, -2, 0, 1) == (-1, 0)
    # Tie (completely solid or completely open on both sides) -> preserves nominal (dz, -dx) = (1, 0).
    assert _Dummy(set())._pick_stair_up_side_dir(5, 54, 0, 0, 1) == (1, 0)

    src = open("gameborn/mc_bridge_survival.py", encoding="utf-8").read()
    assert "sx, sz = self._pick_stair_up_side_dir(cx, cy, cz, dx, dz)" in src
    assert 'self.sm["sup_side_dir"] = (sx, sz)' in src
    assert "nom_open = _lane_open(ssx_w, ssz_w)" in src and "opp_open = _lane_open(-ssx_w, -ssz_w)" in src
    assert "(n_pit_w >= 4 and self._is_passable(bx, by + 1, bz))" in src
    assert "and (n_hi_walls >= 2 or wall_behind_step or v_xy0 < 0.72)" in src




def test_place_block_1x1_pit_guard_present():
    from pathlib import Path
    src = Path("gameborn/mc_bridge_survival.py").read_text()
    idx = src.index('elif name == "place_block":')
    blk = src[idx : idx + 2800]
    assert "would_enclose_robot_1x1" in blk
    assert "_created_adjacent_1x1_pits(_ns_pb)" in blk
    assert "would_create_1x1_pit" in blk
    assert "FLUID_NAMES" in blk
