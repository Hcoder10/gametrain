"""Walled Underground Minecraft Staircase Scenario Suite (`SVM-LoopedMoE v6`).

Generates exact Minecraft-scale (`MC_BLOCK_M = 0.7323 m`) enclosed stone-walled mine staircases
with stepped overhead ceilings, returning `ConstrainedBankV5` (<= 24 boxes per env) so it plugs
directly into `SvmBoxSim24V3`, `evaluate_constrained_bank`, and `train_mc_walled_v6.py`.

Categories:
  0: w_stair_up_2w   - 2-wide (1.46m) walled 1x1x1 full-block stair UP (3-8 steps, 3-4 blk ceil, off-lane/angled starts)
  1: w_stair_up_1w   - 1-wide (0.73m) walled 1x1x1 full-block stair UP (2-6 steps, 3-4 blk ceil, tight corridor)
  2: w_stair_up_lowc - tight low-ceiling (2-3 blk = 1.47-2.20m) walled 1x1x1 stair UP, close/standstill & angled starts
  3: w_stair_dn_2w   - 1-to-2-wide walled 1x1x1 full-block stair DOWN (3-6 steps, 3-4 blk ceil)
"""
from __future__ import annotations

import numpy as np
import torch

from experiments.svm_moe_v4.mc_cmd_v4 import (
    BOX_DIM_V4,
    MAX_BOXES_V4,
    MC_BLOCK_M,
    _box,
    _quat_yaw,
)
from experiments.svm_moe_v4.mc_constrained_v5 import (
    MAX_WPS_V5,
    Z_BASE_V5,
    ConstrainedBankV5,
)

WALLED_CAT_NAMES_V6 = (
    "w_stair_up_2w",
    "w_stair_up_1w",
    "w_stair_up_lowc",
    "w_stair_dn_2w",
)
NUM_WALLED_CATS_V6 = len(WALLED_CAT_NAMES_V6)


def _even_waypoints(pts: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    if len(pts) <= MAX_WPS_V5:
        return pts
    idx = np.linspace(0, len(pts) - 1, MAX_WPS_V5).round().astype(int).tolist()
    return [pts[i] for i in idx]


def build_walled_bank_v6(
    init_qpos: np.ndarray,
    num_per_cat: int,
    seed: int,
    device: torch.device,
    width1_scale: float = 1.0,
    max_steps_cap: int = 8,
    min_steps_2w: int = 3,
    low_ceil_prob: float = 0.50,
    back_wall: bool = True,
) -> ConstrainedBankV5:
    """Build deterministic enclosed walled underground Minecraft staircase bank."""
    rng = np.random.default_rng(seed)
    B = MC_BLOCK_M
    ZB = Z_BASE_V5
    wt = 0.5 * B

    boxes_l, q0_l, sxy_l, sz_l, wp_l, nw_l = [], [], [], [], [], []
    mz_l, spd_l, ms_l, gr_l, hr_l, cat_l, gap_l = [], [], [], [], [], [], []

    def add_box(rows: list[list[float]], x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> None:
        h = max(0.08, z1 - z0)
        rows.append(_box(0.5 * (x0 + x1), 0.5 * (y0 + y1), z0 + 0.5 * h, max(0.05, x1 - x0), max(0.05, y1 - y0), h))

    def add(
        b_rows: list[list[float]],
        sx: float,
        sy: float,
        sz_floor: float,
        yaw: float,
        wps: list[tuple[float, float, float]],
        spd: float,
        max_st: int,
        cat: int,
        min_safe_z: float,
        goal_r: float = 0.44,
        hold_req: int = 10,
    ) -> None:
        assert 1 <= len(b_rows) <= MAX_BOXES_V4, f"Box count {len(b_rows)} > {MAX_BOXES_V4} (cat={cat})"
        assert 1 <= len(wps) <= MAX_WPS_V5
        arr = np.zeros((MAX_BOXES_V4, BOX_DIM_V4), dtype=np.float32)
        arr[:, 2] = -1.0e4
        arr[:, 3] = 1.0
        arr[:, 7:10] = 0.2
        arr[: len(b_rows)] = np.asarray(b_rows, dtype=np.float32)
        q0 = np.asarray(init_qpos, dtype=np.float32).copy()
        q0[0], q0[1], q0[2] = sx, sy, sz_floor + float(init_qpos[2]) + 0.015
        q0[3:7] = _quat_yaw(yaw)
        warr = np.zeros((MAX_WPS_V5, 3), dtype=np.float32)
        for k in range(MAX_WPS_V5):
            warr[k] = wps[min(k, len(wps) - 1)]
        boxes_l.append(arr)
        q0_l.append(q0)
        sxy_l.append([sx, sy])
        sz_l.append(sz_floor)
        wp_l.append(warr)
        nw_l.append(len(wps))
        mz_l.append(min_safe_z)
        spd_l.append(spd)
        ms_l.append(max_st)
        gr_l.append(goal_r)
        hr_l.append(hold_req)
        cat_l.append(cat)
        gap_l.append(False)

    def _make_up_stair(n_st: int, w_m: float, ceil_blk: int, start_d_b: float):
        hw = 0.5 * w_m
        rows: list[list[float]] = []
        x_start = -1.0 * B
        x_land_end = start_d_b * B
        add_box(rows, x_start, x_land_end, -hw, hw, 0.0, ZB)
        cur_x = x_land_end
        step_wps: list[tuple[float, float, float]] = []
        for s_i in range(1, n_st + 1):
            td = B if s_i < n_st else 2.2 * B
            hz = ZB + s_i * B
            add_box(rows, cur_x, cur_x + td, -hw, hw, 0.0, hz)
            if s_i < n_st and (s_i % 2 == 0):
                step_wps.append((cur_x + 0.5 * td, 0.0, hz))
            cur_x += td
        x_end = cur_x
        z_top = ZB + (n_st + ceil_blk + 1) * B
        # Left & right side walls
        add_box(rows, x_start - wt, x_end + wt, -hw - wt, -hw, 0.0, z_top)
        add_box(rows, x_start - wt, x_end + wt, hw, hw + wt, 0.0, z_top)
        # Back wall behind landing
        if back_wall:
            add_box(rows, x_start - wt, x_start, -hw, hw, 0.0, ZB + (ceil_blk + 1) * B)
        # Stepped Minecraft ceiling (ceil_blk air blocks above each step; exact for n_st<=8 -> <=21 boxes)
        add_box(rows, x_start, x_land_end - B, -hw, hw, ZB + ceil_blk * B, ZB + (ceil_blk + 1) * B)
        for s_i in range(n_st):
            x0 = x_land_end + (s_i - 1) * B
            x1 = x_land_end + s_i * B if s_i < n_st - 1 else x_end + wt
            cz0 = ZB + (s_i + ceil_blk + 1) * B
            add_box(rows, x0, x1, -hw, hw, cz0, cz0 + B)
        gx = x_end - 1.05 * B
        gz = ZB + n_st * B
        step_wps.append((gx, 0.0, gz))
        return rows, _even_waypoints(step_wps), gx, gz, x_land_end

    # Cat 0: 2-wide walled 1x1x1 stair UP (3..8 steps, off-lane & angled spawns)
    hi_2w = max(min_steps_2w + 1, min(8, max_steps_cap) + 1)
    for _ in range(num_per_cat):
        n_st = int(rng.integers(min_steps_2w, hi_2w))
        w_m = float(rng.choice([2.0, 2.0, 2.0, 2.2])) * B
        ceil_blk = int(rng.choice([3, 3, 4]))
        start_d_b = float(rng.uniform(1.4, 2.1))
        rows, wps, gx, gz, x_le = _make_up_stair(n_st, w_m, ceil_blk, start_d_b)
        sx0 = float(rng.uniform(0.15 * B, x_le - 0.38 * B))
        if rng.random() < 0.45:
            sy0 = float(rng.choice([-0.34, 0.34]) + rng.uniform(-0.05, 0.05)) * B
        else:
            sy0 = float(rng.uniform(-0.18, 0.18)) * B
        yaw0 = float(rng.uniform(-0.30, 0.30))
        spd = float(rng.choice([0.85, 0.90, 0.96]))
        max_st = 120 * n_st + 160
        add(rows, sx0, sy0, ZB, yaw0, wps, spd, max_st, cat=0, min_safe_z=ZB - 0.15)

    # Cat 1: 1-wide walled 1x1x1 stair UP (2..6 steps, tight corridor)
    hi_1w = max(3, min(6, max_steps_cap) + 1)
    for _ in range(num_per_cat):
        n_st = int(rng.integers(2, hi_1w))
        w_m = B * float(width1_scale)
        ceil_blk = int(rng.choice([3, 3, 4]))
        start_d_b = float(rng.uniform(1.4, 2.0))
        rows, wps, gx, gz, x_le = _make_up_stair(n_st, w_m, ceil_blk, start_d_b)
        sx0 = float(rng.uniform(0.20 * B, x_le - 0.40 * B))
        sy0 = float(rng.uniform(-0.05, 0.05)) * B
        yaw0 = float(rng.uniform(-0.15, 0.15))
        spd = float(rng.choice([0.82, 0.88]))
        max_st = 135 * n_st + 170
        add(rows, sx0, sy0, ZB, yaw0, wps, spd, max_st, cat=1, min_safe_z=ZB - 0.15)

    # Cat 2: tight low-ceiling (2-3 blk) + standstill close-start + angled wall-brush recovery UP
    hi_lc = max(3, min(6, max_steps_cap) + 1)
    for _ in range(num_per_cat):
        n_st = int(rng.integers(2, hi_lc))
        w_m = float(rng.choice([1.45, 2.0, 2.0])) * B
        ceil_blk = 2 if rng.random() < low_ceil_prob else 3
        start_d_b = float(rng.uniform(1.2, 1.7))
        rows, wps, gx, gz, x_le = _make_up_stair(n_st, w_m, ceil_blk, start_d_b)
        # Close/standstill right against the step face!
        sx0 = float(x_le - rng.uniform(0.28, 0.62) * B)
        sy0 = float(rng.uniform(-0.28, 0.28)) * B
        yaw0 = float(rng.uniform(-0.42, 0.42))
        spd = float(rng.choice([0.80, 0.88]))
        max_st = 130 * n_st + 180
        add(rows, sx0, sy0, ZB, yaw0, wps, spd, max_st, cat=2, min_safe_z=ZB - 0.15)

    # Cat 3: 1-to-2-wide walled 1x1x1 stair DOWN (3..6 steps)
    hi_dn = max(4, min(6, max_steps_cap) + 1)
    for _ in range(num_per_cat):
        n_st = int(rng.integers(3, hi_dn))
        w_m = float(rng.choice([max(1.0, width1_scale), 2.0, 2.0])) * B
        hw = 0.5 * w_m
        ceil_blk = int(rng.choice([3, 3, 4]))
        rows = []
        x_start = -1.0 * B
        x_le = 1.8 * B
        top_z = ZB + n_st * B
        add_box(rows, x_start, x_le, -hw, hw, 0.0, top_z)
        cur_x = x_le
        step_wps = []
        for s_i in range(1, n_st + 1):
            td = B if s_i < n_st else 2.2 * B
            hz = top_z - s_i * B
            add_box(rows, cur_x, cur_x + td, -hw, hw, 0.0, hz)
            if s_i < n_st and (s_i % 2 == 0):
                step_wps.append((cur_x + 0.5 * td, 0.0, hz))
            cur_x += td
        x_end = cur_x
        z_top = top_z + (ceil_blk + 1) * B
        add_box(rows, x_start - wt, x_end + wt, -hw - wt, -hw, 0.0, z_top)
        add_box(rows, x_start - wt, x_end + wt, hw, hw + wt, 0.0, z_top)
        if back_wall:
            add_box(rows, x_start - wt, x_start, -hw, hw, 0.0, top_z + (ceil_blk + 1) * B)
        for s_i in range(n_st + 1):
            x0 = x_start if s_i == 0 else x_le + (s_i - 1) * B
            x1 = x_le + s_i * B if s_i < n_st else x_end + wt
            cz0 = (top_z - max(0, s_i - 1) * B) + ceil_blk * B
            add_box(rows, x0, x1, -hw, hw, cz0, cz0 + B)
        gx = x_end - 1.05 * B
        gz = ZB
        step_wps.append((gx, 0.0, gz))
        sx0 = float(rng.uniform(0.25 * B, x_le - 0.50 * B))
        sy0 = float(rng.uniform(-0.12 if w_m < 1.5 * B else -0.25, 0.12 if w_m < 1.5 * B else 0.25)) * B
        yaw0 = float(rng.uniform(-0.22, 0.22))
        spd = 0.78
        max_st = 95 * n_st + 160
        add(rows, sx0, sy0, top_z, yaw0, _even_waypoints(step_wps), spd, max_st, cat=3, min_safe_z=ZB - 0.15)

    return ConstrainedBankV5(
        boxes=torch.tensor(np.asarray(boxes_l), dtype=torch.float32, device=device),
        qpos0=torch.tensor(np.asarray(q0_l), dtype=torch.float32, device=device),
        start_xy=torch.tensor(np.asarray(sxy_l), dtype=torch.float32, device=device),
        start_z=torch.tensor(np.asarray(sz_l), dtype=torch.float32, device=device),
        wp_xyz=torch.tensor(np.asarray(wp_l), dtype=torch.float32, device=device),
        n_wps=torch.tensor(np.asarray(nw_l), dtype=torch.long, device=device),
        min_safe_z=torch.tensor(np.asarray(mz_l), dtype=torch.float32, device=device),
        des_speed=torch.tensor(np.asarray(spd_l), dtype=torch.float32, device=device),
        max_steps=torch.tensor(np.asarray(ms_l), dtype=torch.long, device=device),
        goal_r=torch.tensor(np.asarray(gr_l), dtype=torch.float32, device=device),
        hold_req=torch.tensor(np.asarray(hr_l), dtype=torch.long, device=device),
        cats=torch.tensor(np.asarray(cat_l), dtype=torch.long, device=device),
        has_gaps=torch.tensor(np.asarray(gap_l), dtype=torch.bool, device=device),
    )
