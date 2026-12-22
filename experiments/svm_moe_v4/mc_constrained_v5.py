"""Strict Real-Constraint Minecraft Parkour Scenario Suite (`SVM-LoopedMoE v5`).

All constrained geometries sit on elevated `MC_BLOCK_M = 0.7323 m` grids (`z_base = 2.5 * B = 1.8308 m`
above `z = 0.0`) with ZERO guardrails/walls so:
  1. The actor's pure-causal torso depth camera (`TorsoDepthCameraV4`, `d_far = 3.0 m`) and
     `CausalDepthEgoMapV4` physically perceive the exact 1-block-wide edges and sheer drops.
  2. Stepping ~15-20 cm past the 1-block centerline drops G1 straight into the void (lethal fail).
  3. Success requires reaching the tight goal pad (`goal_r = 0.38 m` = ~0.52 block) AND holding
     upright for `hold_req = 12` consecutive ticks (0.24 s) — no grazing/overshooting off the edge.
  4. Multi-waypoint paths (`wp_xyz: (M, 4, 3)`) match live A* in `mc_bridge_survival.py` for L-turns
     and S-zigzags without changing the deployable 15-dim discrete PHP command interface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from experiments.svm_moe_v4.mc_cmd_v4 import (
    BOX_DIM_V4,
    MAX_BOXES_V4,
    MC_BLOCK_M,
    _box,
    _quat_yaw,
    wrap_pi_t,
)

CONSTRAINED_CAT_NAMES_V5 = (
    "c_beam_1blk",        # 0: 1-block-wide guardrailless elevated bridge/catwalk
    "c_stair_up_1blk",    # 1: 1-block-wide guardrailless staircase UP (2-4 steps)
    "c_stair_dn_1blk",    # 2: 1-block-wide guardrailless staircase DOWN (2-4 steps)
    "c_tight_climb_pad",  # 3: zero-runway tight-pad climb + hard stop on top
    "c_lturn_1blk",       # 4: 1-block-wide 90-deg L-turn & S-zigzag over sheer drop
    "c_stones_rim_1blk",  # 5: 1-block stepping stones w/ gaps & cliffside wall-rim
)
NUM_CONSTRAINED_CATS_V5 = len(CONSTRAINED_CAT_NAMES_V5)
MAX_WPS_V5 = 4
Z_BASE_V5 = 2.5 * MC_BLOCK_M  # 1.83075 m above z=0 ground plane


@dataclass
class ConstrainedBankV5:
    boxes: torch.Tensor       # (M, 24, 10)
    qpos0: torch.Tensor       # (M, 36)
    start_xy: torch.Tensor    # (M, 2)
    start_z: torch.Tensor     # (M,)
    wp_xyz: torch.Tensor      # (M, 4, 3)
    n_wps: torch.Tensor       # (M,) long
    min_safe_z: torch.Tensor  # (M,)
    des_speed: torch.Tensor   # (M,)
    max_steps: torch.Tensor   # (M,) long
    goal_r: torch.Tensor      # (M,)
    hold_req: torch.Tensor    # (M,) long
    cats: torch.Tensor        # (M,) long (0..5)
    has_gaps: torch.Tensor    # (M,) bool (True for stepping stones; don't penalize mid-air gap hz)


def goal_to_php_cmd_v5(
    robot_xy: torch.Tensor,
    robot_z_floor: torch.Tensor,
    robot_yaw: torch.Tensor,
    wp_xyz: torch.Tensor,
    des_speed: torch.Tensor,
    arrive_r: float = 0.36,
    is_last_wp: torch.Tensor | None = None,
    run_thresh: float = 1.02,
    turn45_rad: float = 0.24,
    turn90_rad: float = 0.72,
) -> torch.Tensor:
    """Vectorized 15-dim PHP discrete command mapper with height-aware stop gating."""
    diff = wp_xyz[:, :2] - robot_xy
    dist = diff.norm(dim=-1)
    dz = (wp_xyz[:, 2] - robot_z_floor).abs()
    move_yaw = torch.atan2(diff[:, 1], diff[:, 0])
    err = wrap_pi_t(move_yaw - robot_yaw)
    ae = err.abs()

    if is_last_wp is None:
        can_stop = torch.ones_like(dist, dtype=torch.bool)
    else:
        can_stop = is_last_wp
    # Never emit STAND while sitting at the foot of an unclimbed step!
    is_stop = (can_stop & (dist < arrive_r) & (dz < 0.26)) | (des_speed < 0.18)
    is_run = (des_speed >= run_thresh) & (ae < 0.55)
    base = torch.where(is_run, torch.full_like(dist, 6, dtype=torch.long), torch.ones_like(dist, dtype=torch.long))

    t45 = torch.where(err >= 0.0, torch.ones_like(base), torch.full_like(base, 3))
    t90 = torch.where(err >= 0.0, torch.full_like(base, 2), torch.full_like(base, 4))
    turn_off = torch.where(ae < turn45_rad, torch.zeros_like(base), torch.where(ae < turn90_rad, t45, t90))
    cmd = base + turn_off
    return torch.where(is_stop, torch.zeros_like(cmd), cmd)


def point_to_segment_dist_xy(
    p: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    """Euclidean distance from point `p (B, 2)` to finite 2D segment `a -> b`."""
    ab = b - a
    denom = (ab * ab).sum(dim=-1).clamp(min=1e-6)
    t = ((p - a) * ab).sum(dim=-1) / denom
    t = t.clamp(0.0, 1.0)
    proj = a + t[:, None] * ab
    return (p - proj).norm(dim=-1)


def build_constrained_bank_v5(
    init_qpos: np.ndarray,
    num_per_cat: int,
    seed: int,
    device: torch.device,
    width_scale: float = 1.0,
    gap_scale: float = 1.0,
    hard_tread_prob: float = 0.30,
) -> ConstrainedBankV5:
    """Build deterministic strict real-constraint Minecraft parkour scenario bank.

    Use `width_scale=1.0, gap_scale=1.0, hard_tread_prob=0.30` for the frozen evaluation benchmark.
    """
    rng = np.random.default_rng(seed)
    B = MC_BLOCK_M
    W = B * float(width_scale)
    ZB = Z_BASE_V5

    boxes_l, q0_l, sxy_l, sz_l, wp_l, nw_l = [], [], [], [], [], []
    mz_l, spd_l, ms_l, gr_l, hr_l, cat_l, gap_l = [], [], [], [], [], [], []

    def pillar(cx: float, cy: float, top_z: float, sx: float, sy: float, bot_z: float = 0.0) -> list[float]:
        h = max(0.08, top_z - bot_z)
        return _box(cx, cy, bot_z + 0.5 * h, sx, sy, h)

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
        min_safe_z: float = ZB,
        goal_r: float = 0.38,
        hold_req: int = 12,
        has_gaps: bool = False,
    ) -> None:
        assert 1 <= len(b_rows) <= MAX_BOXES_V4, f"Invalid box count {len(b_rows)} (cat={cat})"
        assert 1 <= len(wps) <= MAX_WPS_V5, f"Invalid wp count {len(wps)}"
        arr = np.zeros((MAX_BOXES_V4, BOX_DIM_V4), dtype=np.float32)
        arr[:, 2] = -1.0e4
        arr[:, 3] = 1.0
        arr[:, 7:10] = 0.2
        arr[: len(b_rows)] = np.asarray(b_rows, dtype=np.float32)
        q0 = np.asarray(init_qpos, dtype=np.float32).copy()
        q0[0], q0[1], q0[2] = sx, sy, sz_floor + float(init_qpos[2]) + 0.01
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
        gap_l.append(has_gaps)

    # Cat 0: 1-block-wide guardrailless elevated bridge/catwalk over sheer drop
    for _ in range(num_per_cat):
        length_b = int(rng.integers(4, 8))  # 4..7 blocks (2.9..5.1 m)
        L = length_b * B
        # Extra 0.45B behind x=0 so heels stay comfortably on beam at spawn while still strict width W
        x_lo = -0.55 * B
        x_hi = L
        cx = 0.5 * (x_lo + x_hi)
        sx_box = x_hi - x_lo
        if rng.random() < 0.25 and width_scale <= 1.05:
            # Extra-tight 0.85-block mid-beam pinch (0.62 m)
            w_mid = 0.86 * W
            seg = sx_box / 3.0
            b_rows = [
                pillar(x_lo + 0.5 * seg, 0.0, ZB, seg, W),
                pillar(x_lo + 1.5 * seg, 0.0, ZB, seg, w_mid),
                pillar(x_lo + 2.5 * seg, 0.0, ZB, seg, W),
            ]
        else:
            b_rows = [pillar(cx, 0.0, ZB, sx_box, W)]
        sy0 = float(rng.uniform(-0.10, 0.10))
        yaw0 = float(rng.uniform(-0.28, 0.28))
        gx = x_hi - 0.55 * B
        spd = float(rng.choice([0.72, 0.88, 1.05]))
        # Mid waypoint on long beams keeps heading lock tight
        if length_b >= 6:
            wps = [(0.5 * gx, 0.0, ZB), (gx, 0.0, ZB)]
        else:
            wps = [(gx, 0.0, ZB)]
        add(b_rows, 0.0, sy0, ZB, yaw0, wps, spd, 360, cat=0)

    # Cat 1: 1-block-wide guardrailless staircase UP (2-4 steps, zero walls!)
    for _ in range(num_per_cat):
        r = rng.random()
        if r < 0.40:
            step_h = 0.5 * B
            tread = float(rng.choice([1.0 * B, 1.25 * B, 1.5 * B]))
            n_st = int(rng.integers(2, 5))
            spd = 0.82
        elif r < 1.0 - hard_tread_prob:
            step_h = B
            tread = float(rng.choice([1.5 * B, 2.0 * B]))
            n_st = int(rng.integers(2, 4))
            spd = 0.90
        else:
            # Hardcore true Minecraft 1x1x1 full-block guardrailless staircase!
            step_h = B
            tread = B
            n_st = int(rng.integers(2, 4))
            spd = 0.85
        start_d = float(rng.uniform(1.35 * B, 1.95 * B))
        top_d = float(rng.uniform(1.35 * B, 1.85 * B))
        b_rows = [pillar(0.5 * start_d, 0.0, ZB, start_d, W)]
        cur_x = start_d
        for s_i in range(1, n_st + 1):
            hz = ZB + s_i * step_h
            td = tread if s_i < n_st else top_d
            b_rows.append(pillar(cur_x + 0.5 * td, 0.0, hz, td, W))
            cur_x += td
        sx0 = float(rng.uniform(0.38 * B, start_d - 0.55 * B))
        sy0 = float(rng.uniform(-0.08, 0.08))
        yaw0 = float(rng.uniform(-0.22, 0.22))
        gx = cur_x - 0.55 * top_d
        gz = ZB + n_st * step_h
        add(b_rows, sx0, sy0, ZB, yaw0, [(gx, 0.0, gz)], spd, 460, cat=1, min_safe_z=ZB)

    # Cat 2: 1-block-wide guardrailless staircase DOWN (2-4 steps, zero walls!)
    for _ in range(num_per_cat):
        r = rng.random()
        if r < 0.40:
            step_h = 0.5 * B
            tread = float(rng.choice([1.0 * B, 1.25 * B, 1.5 * B]))
            n_st = int(rng.integers(2, 5))
            spd = 0.78
        elif r < 1.0 - hard_tread_prob:
            step_h = B
            tread = float(rng.choice([1.5 * B, 2.0 * B]))
            n_st = int(rng.integers(2, 4))
            spd = 0.78
        else:
            step_h = B
            tread = B
            n_st = int(rng.integers(2, 4))
            spd = 0.75
        top_z = ZB + n_st * step_h
        start_d = float(rng.uniform(1.45 * B, 1.95 * B))
        bot_d = float(rng.uniform(1.55 * B, 2.05 * B))
        b_rows = [pillar(0.5 * start_d, 0.0, top_z, start_d, W)]
        cur_x = start_d
        for s_i in range(1, n_st + 1):
            hz = top_z - s_i * step_h
            td = tread if s_i < n_st else bot_d
            b_rows.append(pillar(cur_x + 0.5 * td, 0.0, hz, td, W))
            cur_x += td
        sx0 = float(rng.uniform(0.45 * B, start_d - 0.60 * B))
        sy0 = float(rng.uniform(-0.08, 0.08))
        yaw0 = float(rng.uniform(-0.20, 0.20))
        gx = cur_x - 0.55 * bot_d
        add(b_rows, sx0, sy0, top_z, yaw0, [(gx, 0.0, ZB)], spd, 420, cat=2, min_safe_z=ZB)

    # Cat 3: Zero-runway tight-pad climb + hard stop on top (no room to step back or overshoot!)
    for _ in range(num_per_cat):
        is_slab = rng.random() < 0.35
        step_h = 0.5 * B if is_slab else B
        start_d = float(rng.uniform(1.05 * B, 1.65 * B))
        top_d = float(rng.uniform(1.05 * B, 1.55 * B))
        # Match user's "0.1 to 1 block away" tight standstill distance!
        d_app = float(rng.uniform(0.32, min(0.88, start_d - 0.26)))
        sx0 = start_d - d_app
        sy0 = float(rng.uniform(-0.08, 0.08))
        yaw0 = float(rng.uniform(-0.24, 0.24))
        b_rows = [
            pillar(0.5 * start_d, 0.0, ZB, start_d, W),
            pillar(start_d + 0.5 * top_d, 0.0, ZB + step_h, top_d, W),
        ]
        gx = start_d + 0.50 * top_d
        add(b_rows, sx0, sy0, ZB, yaw0, [(gx, 0.0, ZB + step_h)], 0.80, 320, cat=3, min_safe_z=ZB, goal_r=0.36, hold_req=18)

    # Cat 4: 1-block-wide 90-deg L-turn (70%) & S-zigzag (30%) over sheer drop
    for _ in range(num_per_cat):
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        l1 = int(rng.integers(3, 5)) * B  # 3..4 blocks including corner
        l2 = int(rng.integers(3, 5)) * B
        step_leg2 = (0.5 * B) if (rng.random() < 0.30) else 0.0
        # Leg 1 along +X: x in [-0.5*B, l1], y in [-0.5*W, 0.5*W]
        x_lo = -0.5 * B
        corner_x = l1 - 0.5 * W
        b_rows = [pillar(0.5 * (x_lo + l1), 0.0, ZB, l1 - x_lo, W)]
        # Leg 2 along sgn*Y starting right after the corner box (no overlapping duplicate top)
        y_start = sgn * 0.5 * W
        y_end = sgn * (0.5 * W + l2)
        b_rows.append(pillar(corner_x, 0.5 * (y_start + y_end), ZB + step_leg2, W, l2))
        corner_y = sgn * l2
        wps = [(corner_x, 0.0, ZB)]
        if rng.random() < 0.30:
            # S-zigzag: 3rd leg back along +X
            l3 = int(rng.integers(2, 4)) * B
            x3_start = corner_x + 0.5 * W
            x3_end = x3_start + l3
            b_rows.append(pillar(0.5 * (x3_start + x3_end), corner_y, ZB + step_leg2, l3, W))
            wps.append((corner_x, corner_y, ZB + step_leg2))
            wps.append((x3_end - 0.55 * B, corner_y, ZB + step_leg2))
            max_st = 480
        else:
            wps.append((corner_x, corner_y, ZB + step_leg2))
            max_st = 400
        add(b_rows, 0.0, float(rng.uniform(-0.08, 0.08)), ZB, float(rng.uniform(-0.18, 0.18)),
            wps, 0.72, max_st, cat=4, min_safe_z=ZB)

    # Cat 5: 1-block stepping stones w/ gaps (50%) & 1-block cliffside wall-rim (50%)
    for i in range(num_per_cat):
        if i % 2 == 0:
            # Stepping stones over sheer drop (small traversable gaps 0.16..0.46 m)
            n_stones = int(rng.integers(3, 5))
            start_d = 1.25 * B
            b_rows = [pillar(0.5 * start_d, 0.0, ZB, start_d, W)]
            cur_x = start_d
            cur_z = ZB
            min_z = ZB
            wps = []
            for s_i in range(n_stones):
                gap = float(rng.uniform(0.16, 0.44)) * float(gap_scale)
                sd = float(rng.uniform(1.0 * B, 1.30 * B)) if s_i < n_stones - 1 else 1.45 * B
                dz_opt = float(rng.choice([0.0, 0.0, 0.5 * B, -0.5 * B])) if (s_i > 0 and cur_z > 1.8 * B) else 0.0
                cur_z = max(1.5 * B, cur_z + dz_opt)
                min_z = min(min_z, cur_z)
                lat = float(rng.uniform(-0.16, 0.16)) if s_i < n_stones - 1 else 0.0
                cur_x += gap
                b_rows.append(pillar(cur_x + 0.5 * sd, lat, cur_z, sd, W))
                if s_i == n_stones - 1 or (s_i == n_stones // 2 and abs(lat) > 0.08):
                    wps.append((cur_x + 0.5 * sd, lat, cur_z))
                cur_x += sd
            add(b_rows, 0.45 * B, float(rng.uniform(-0.07, 0.07)), ZB, float(rng.uniform(-0.15, 0.15)),
                wps[:MAX_WPS_V5], 0.92, 400, cat=5, min_safe_z=min_z, has_gaps=True)
        else:
            # 1-block cliffside ledge: solid 2.5B wall on one side, sheer void drop on the other!
            side = 1.0 if rng.random() < 0.5 else -1.0
            has_step = rng.random() < 0.55
            step_h = (0.5 * B if rng.random() < 0.55 else B) if has_step else 0.0
            x_lo = -0.5 * B
            if has_step:
                l1 = float(rng.uniform(1.8 * B, 2.6 * B))
                l2 = float(rng.uniform(1.8 * B, 2.6 * B))
                b_rows = [
                    pillar(0.5 * (x_lo + l1), 0.0, ZB, l1 - x_lo, W),
                    pillar(l1 + 0.5 * l2, 0.0, ZB + step_h, l2, W),
                    # Solid sheer wall flush against `side` edge
                    pillar(0.5 * (x_lo + l1 + l2), side * (0.5 * W + 0.5 * B), ZB + step_h + 2.5 * B, l1 + l2 - x_lo, B),
                ]
                gx = l1 + l2 - 0.60 * B
                gz = ZB + step_h
            else:
                L = float(rng.integers(4, 7)) * B
                b_rows = [
                    pillar(0.5 * (x_lo + L), 0.0, ZB, L - x_lo, W),
                    pillar(0.5 * (x_lo + L), side * (0.5 * W + 0.5 * B), ZB + 2.5 * B, L - x_lo, B),
                ]
                gx = L - 0.60 * B
                gz = ZB
            add(b_rows, 0.0, -side * float(rng.uniform(0.0, 0.08)), ZB, float(rng.uniform(-0.20, 0.20)),
                [(gx, 0.0, gz)], 0.80, 360, cat=5, min_safe_z=ZB)

    return ConstrainedBankV5(
        boxes=torch.from_numpy(np.stack(boxes_l, axis=0)).to(device),
        qpos0=torch.from_numpy(np.stack(q0_l, axis=0)).to(device),
        start_xy=torch.tensor(sxy_l, dtype=torch.float32, device=device),
        start_z=torch.tensor(sz_l, dtype=torch.float32, device=device),
        wp_xyz=torch.from_numpy(np.stack(wp_l, axis=0)).to(device),
        n_wps=torch.tensor(nw_l, dtype=torch.long, device=device),
        min_safe_z=torch.tensor(mz_l, dtype=torch.float32, device=device),
        des_speed=torch.tensor(spd_l, dtype=torch.float32, device=device),
        max_steps=torch.tensor(ms_l, dtype=torch.long, device=device),
        goal_r=torch.tensor(gr_l, dtype=torch.float32, device=device),
        hold_req=torch.tensor(hr_l, dtype=torch.long, device=device),
        cats=torch.tensor(cat_l, dtype=torch.long, device=device),
        has_gaps=torch.tensor(gap_l, dtype=torch.bool, device=device),
    )
