"""Shared Minecraft <-> SVM-LoopedMoE v4 command mapper, box packer, & solid-physics scenario pools.

Used IDENTICALLY in:
  1. `train_mc_ppo_v4.py` (GPU PPO fine-tuning of `SVM-LoopedMoE v4` on Minecraft geometry)
  2. `eval_mc_v4.py` (frozen before/after evaluation + 30 FPS side-by-side MP4 rendering)
  3. `gameborn/mc_bridge_survival.py` (live PaperMC 26.1.2 <-> MuJoCo deployment)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

MC_BLOCK_M = 0.7323
MAX_BOXES_V4 = 24
BOX_DIM_V4 = 10
DIRECTION_DIM_V4 = 15

# Empirical PHP-5 discrete command indices (0..10 active; 11..14 unused in PHP-5):
#   0: STAND   (vx~0.19, wz=0)
#   1: W_FWD   (vx~0.64, wz=0)     2: W_L45 (+39 deg/s)   3: W_L90 (+78 deg/s)
#   4: W_R45   (-39 deg/s)         5: W_R90 (-78 deg/s)
#   6: R_FWD   (vx~1.18, wz=0)     7: R_L45 (+36 deg/s)   8: R_L90 (+81 deg/s)
#   9: R_R45   (-39 deg/s)        10: R_R90 (-79 deg/s)
CAT_NAMES_V4 = (
    "mc_flat_nav",
    "mc_block_run",
    "mc_block_close",
    "mc_stairs_hill",
    "mc_vanish_floor",
)
NUM_MC_CATS_V4 = len(CAT_NAMES_V4)


def wrap_pi_np(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_pi_t(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def heading_from_quat_np(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def vel_to_php_cmd_idx(
    des_vx: float,
    des_vy: float,
    des_yaw: float,
    robot_yaw: float,
    stop_thresh: float = 0.18,
    run_thresh: float = 1.02,
    turn45_rad: float = 0.28,
    turn90_rad: float = 0.82,
    force_run: bool = False,
) -> int:
    """Map desired world XY velocity & heading to the closest active PHP-5 discrete command (0..10)."""
    spd = math.hypot(des_vx, des_vy)
    if spd < stop_thresh:
        err = wrap_pi_np(des_yaw - robot_yaw)
        if abs(err) < 0.55:
            return 0
        return 3 if err > 0.0 else 5

    move_yaw = math.atan2(des_vy, des_vx)
    err = wrap_pi_np(move_yaw - robot_yaw)
    base = 6 if (force_run or spd >= run_thresh) else 1
    ae = abs(err)
    if ae < turn45_rad:
        return base
    if ae < turn90_rad:
        return base + (1 if err > 0.0 else 3)
    return base + (2 if err > 0.0 else 4)


def goal_to_php_cmd_batch(
    robot_xy: torch.Tensor,
    robot_yaw: torch.Tensor,
    goal_xy: torch.Tensor,
    des_speed: torch.Tensor,
    arrive_r: float = 0.48,
    run_thresh: float = 1.02,
    turn45_rad: float = 0.28,
    turn90_rad: float = 0.82,
) -> torch.Tensor:
    """Vectorized torch mapping from `(robot_xy, robot_yaw, goal_xy, des_speed)` -> cmd index `(B,)`."""
    diff = goal_xy - robot_xy
    dist = diff.norm(dim=-1)
    move_yaw = torch.atan2(diff[:, 1], diff[:, 0])
    err = wrap_pi_t(move_yaw - robot_yaw)
    ae = err.abs()

    is_stop = (dist < arrive_r) | (des_speed < 0.18)
    # Keep run command active all the way across the climb (do NOT abruptly drop 6->1 mid-vault at dist<1.05!)
    is_run = (des_speed >= run_thresh) & (ae < 0.65)
    base = torch.where(is_run, torch.full_like(dist, 6, dtype=torch.long), torch.ones_like(dist, dtype=torch.long))

    t45 = torch.where(err >= 0.0, torch.ones_like(base), torch.full_like(base, 3))
    t90 = torch.where(err >= 0.0, torch.full_like(base, 2), torch.full_like(base, 4))
    turn_off = torch.where(ae < turn45_rad, torch.zeros_like(base), torch.where(ae < turn90_rad, t45, t90))
    cmd = base + turn_off
    return torch.where(is_stop, torch.zeros_like(cmd), cmd)


def select_nearest_pool_boxes(
    pool_pos: np.ndarray,
    pool_half: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
    yaw: float,
    floor_z: float,
    max_boxes: int = MAX_BOXES_V4,
    drop_depth: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Select up to `max_boxes` nearest forward-weighted solid Minecraft boxes relative to `z_ref`.

    Returns:
      boxes: `(max_boxes, 10)` float32 in `SvmBoxSim24V3` format `[cx, cy, cz, 1, 0, 0, 0, sx, sy, sz]`
             with vertical coordinates shifted by `-z_ref` so the local standing floor sits near `z_ref=0`.
      z_ref: scalar Z offset subtracted from boxes (and to subtract from robot `rpos[2]`).
    """
    out = np.zeros((max_boxes, BOX_DIM_V4), dtype=np.float32)
    out[:, 2] = -1.0e4
    out[:, 3] = 1.0
    out[:, 7:10] = 0.2

    valid = (pool_pos[:, 2] > -100.0) & (pool_half[:, 2] > 0.02)
    if not np.any(valid):
        return out, float(floor_z)

    vp = pool_pos[valid]
    vh = pool_half[valid]
    z_floor = float(floor_z)
    dd = max(0.0, float(drop_depth))
    z_ref = z_floor - dd
    top_z = vp[:, 2] + vh[:, 2]
    bot_z = vp[:, 2] - vh[:, 2]

    # CRITICAL: `to_boxes()` greedy-merges full cubes into large slabs (e.g. 14m riverbanks, top > 3.5m).
    # Filter & score by CLOSEST POINT ON EACH AABB (never box center!) and do NOT drop tall cliffs/banks!
    lo_x = vp[:, 0] - vh[:, 0]
    hi_x = vp[:, 0] + vh[:, 0]
    lo_y = vp[:, 1] - vh[:, 1]
    hi_y = vp[:, 1] + vh[:, 1]
    cx_n = np.clip(rx, lo_x, hi_x)
    cy_n = np.clip(ry, lo_y, hi_y)
    dx = cx_n - rx
    dy = cy_n - ry
    d2 = dx * dx + dy * dy

    # Keep any box within 6.5m of robot that rises above shifted z_ref (= z_floor - drop_depth) and reaches torso/head height.
    # When drop_depth > 0 (e.g. 2.5 MC blocks for SVM-v5), standing & nearby floor slabs stay included so sheer drops below z_floor render!
    protruding = (d2 < 42.25) & (top_z > z_ref + 0.08) & (bot_z < z_floor + 2.6)
    if not np.any(protruding):
        return out, z_floor

    vp = vp[protruding]
    vh = vh[protruding]
    lo_x, hi_x = lo_x[protruding], hi_x[protruding]
    lo_y, hi_y = lo_y[protruding], hi_y[protruding]
    top_z = top_z[protruding]
    dx = dx[protruding]
    dy = dy[protruding]
    d2_p = d2[protruding]

    fx, fy = math.cos(yaw), math.sin(yaw)
    fwd_near = dx * fx + dy * fy
    lat_near = -dx * fy + dy * fx
    # Farthest forward extent of each AABB along heading so a long wall starting behind/beside the robot stays visible!
    far_x = np.where(fx >= 0.0, hi_x, lo_x) - rx
    far_y = np.where(fy >= 0.0, hi_y, lo_y) - ry
    fwd_max = far_x * fx + far_y * fy
    in_front = (fwd_max > -0.35) | ((dd > 0.0) & (d2_p <= 0.09))
    if np.any(in_front):
        vp = vp[in_front]
        vh = vh[in_front]
        top_z = top_z[in_front]
        fwd_near = fwd_near[in_front]
        lat_near = lat_near[in_front]
        d2_p = d2_p[in_front]

    # Touching/adjacent obstacles & standing support slabs always win; lightly favor forward & climbable ledges when >24 boxes exist
    score = np.hypot(np.maximum(fwd_near, 0.0) * 0.75 + np.maximum(-fwd_near, 0.0) * 2.0, np.abs(lat_near) * 1.05)
    if dd > 0.0:
        is_support = (d2_p <= 0.09) & (top_z >= z_floor - 0.25) & (top_z <= z_floor + 0.15)
        score = np.where(is_support, score - 6.0, score)
        score = score + np.where(top_z < z_floor - 0.85, 0.65, 0.0)
    score = score + np.where(top_z - z_floor > 1.8, 0.25, 0.0)
    order = np.argsort(score)[:max_boxes]
    k = len(order)
    out[:k, 0] = vp[order, 0]
    out[:k, 1] = vp[order, 1]
    out[:k, 2] = vp[order, 2] - z_ref
    out[:k, 3] = 1.0
    out[:k, 7:10] = 2.0 * vh[order]
    return out, z_ref


def analytical_height_at_xy(
    boxes: torch.Tensor, xy: torch.Tensor, max_bot_z: torch.Tensor | None = None
) -> torch.Tensor:
    """Exact max box top Z (or 0.0 floor) for batch `boxes (B, K, 10)` at query `xy (B, P, 2)`.

    When `max_bot_z` `(B,)` is given, overhead ceiling boxes whose bottom sits above `max_bot_z` are ignored.
    """
    rel = xy[:, :, None, :] - boxes[:, None, :, 0:2]  # (B, P, K, 2)
    hx = 0.5 * boxes[:, None, :, 7]
    hy = 0.5 * boxes[:, None, :, 8]
    top = boxes[:, None, :, 2] + 0.5 * boxes[:, None, :, 9]
    inside = (boxes[:, None, :, 2] > -50.0) & (rel[..., 0].abs() <= hx) & (rel[..., 1].abs() <= hy)
    if max_bot_z is not None:
        bot = boxes[:, None, :, 2] - 0.5 * boxes[:, None, :, 9]
        inside = inside & (bot <= max_bot_z[:, None, None])
    z_cand = torch.where(inside, top, torch.zeros_like(top))
    return z_cand.max(dim=-1).values


def critic_local_hmap5x5(boxes: torch.Tensor, rpos: torch.Tensor, ryaw: torch.Tensor, step_m: float = 0.45) -> torch.Tensor:
    """Privileged 5x5 ego-centric height scan `(B, 25)` for the asymmetric PPO CRITIC ONLY (never passed to actor!)."""
    dev = boxes.device
    B = boxes.shape[0]
    offs = torch.tensor([-1, 0, 1, 2, 3], dtype=torch.float32, device=dev) * step_m  # biased forward!
    lats = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.float32, device=dev) * step_m
    gx, gy = torch.meshgrid(offs, lats, indexing="ij")
    lx = gx.reshape(1, 25)
    ly = gy.reshape(1, 25)
    c = torch.cos(ryaw)[:, None]
    s = torch.sin(ryaw)[:, None]
    wx = rpos[:, 0:1] + c * lx - s * ly
    wy = rpos[:, 1:2] + s * lx + c * ly
    xy = torch.stack([wx, wy], dim=-1)
    hz = analytical_height_at_xy(boxes, xy, max_bot_z=rpos[:, 2] + 0.55)
    return (hz - (rpos[:, 2:3] - 0.78)).clamp(-2.0, 2.5)


@dataclass
class MCScenarioBankV4:
    boxes: torch.Tensor      # (M, 24, 10)
    qpos0: torch.Tensor      # (M, 36)
    goal_xyz: torch.Tensor   # (M, 3)
    des_speed: torch.Tensor  # (M,)
    max_steps: torch.Tensor  # (M,) long
    cats: torch.Tensor       # (M,) long
    haz_idx: torch.Tensor    # (M,) long (-1 if none)
    haz_drop: torch.Tensor   # (M,) bool


def _box(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> list[float]:
    return [cx, cy, cz, 1.0, 0.0, 0.0, 0.0, sx, sy, sz]


def _quat_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def build_mc_scenario_bank(
    init_qpos: np.ndarray,
    num_per_cat: int,
    seed: int,
    device: torch.device,
) -> MCScenarioBankV4:
    """Build deterministic solid-contact Minecraft (`0.7323 m` grid) scenario bank."""
    rng = np.random.default_rng(seed)
    B = MC_BLOCK_M
    boxes_l, q0_l, g_l, spd_l, ms_l, cat_l, hi_l, hd_l = [], [], [], [], [], [], [], []

    def add(b_rows: list[list[float]], sx: float, sy: float, sz_floor: float, yaw: float,
            gx: float, gy: float, gz: float, spd: float, max_st: int, cat: int,
            haz_idx: int = -1, haz_drop: bool = False) -> None:
        assert len(b_rows) <= MAX_BOXES_V4, f"Too many boxes: {len(b_rows)}"
        arr = np.zeros((MAX_BOXES_V4, BOX_DIM_V4), dtype=np.float32)
        arr[:, 2] = -1.0e4
        arr[:, 3] = 1.0
        arr[:, 7:10] = 0.2
        if b_rows:
            arr[: len(b_rows)] = np.asarray(b_rows, dtype=np.float32)
        q0 = np.asarray(init_qpos, dtype=np.float32).copy()
        q0[0], q0[1], q0[2] = sx, sy, sz_floor + float(init_qpos[2]) + 0.01
        q0[3:7] = _quat_yaw(yaw)
        boxes_l.append(arr)
        q0_l.append(q0)
        g_l.append([gx, gy, gz])
        spd_l.append(spd)
        ms_l.append(max_st)
        cat_l.append(cat)
        hi_l.append(haz_idx)
        hd_l.append(haz_drop)

    # Cat 0: Flat MC walk / run / curve / stop (with occasional offset distractor blocks)
    for _ in range(num_per_cat):
        yaw0 = float(rng.uniform(-math.pi, math.pi))
        r_mode = rng.random()
        if r_mode < 0.12:
            # Stand / stop cleanly
            dist = float(rng.uniform(0.0, 0.25))
            rel_a = 0.0
            spd = 0.0
        else:
            dist = float(rng.uniform(2.6, 5.8))
            rel_a = float(rng.uniform(-1.35, 1.35))
            spd = float(rng.choice([0.75, 1.05, 1.40]))
        gx = dist * math.cos(yaw0 + rel_a)
        gy = dist * math.sin(yaw0 + rel_a)
        b_rows: list[list[float]] = []
        if rng.random() < 0.45:
            side = 1.0 if rng.random() < 0.5 else -1.0
            bx = 0.55 * gx - side * 1.45 * math.sin(yaw0 + rel_a)
            by = 0.55 * gy + side * 1.45 * math.cos(yaw0 + rel_a)
            b_rows.append(_box(bx, by, 0.5 * B, B, B, B))
        add(b_rows, 0.0, 0.0, 0.0, yaw0, gx, gy, 0.0, spd, 280, cat=0)

    # Cat 1: Running-approach MC half-slab (0.366m) & full-block (0.7323m) climb / vault
    for _ in range(num_per_cat):
        is_slab = rng.random() < 0.30
        h = 0.5 * B if is_slab else B
        w = float(rng.choice([2.0 * B, 3.0 * B, 4.0 * B]))
        d = float(rng.choice([1.0 * B, 2.0 * B, 3.0 * B]))
        d_app = float(rng.uniform(1.8, 3.1))
        yaw0 = float(rng.uniform(-0.22, 0.22))
        y_off = float(rng.uniform(-0.22, 0.22))
        cx = d_app + 0.5 * d
        b_rows = [_box(cx, 0.0, 0.5 * h, d, w, h)]
        if rng.random() < 0.55 and d >= 2.0 * B:
            # Goal on top of plateau
            gx, gz = cx + 0.15 * d, h
        else:
            # Goal across the block on the far floor
            gx, gz = cx + 0.5 * d + 1.35, 0.0
        spd = 1.35 if (not is_slab) else float(rng.choice([0.85, 1.25]))
        add(b_rows, 0.0, y_off, 0.0, yaw0, gx, y_off * 0.3, gz, spd, 320, cat=1)

    # Cat 2: Close-range / standstill MC block climb (0.45..1.35 m before wall, angled +/-22 deg)
    for _ in range(num_per_cat):
        is_slab = rng.random() < 0.35
        h = 0.5 * B if is_slab else B
        w = float(rng.choice([2.0 * B, 3.0 * B]))
        d = 2.5 * B
        d_app = float(rng.uniform(0.48, 1.35))
        yaw0 = float(rng.uniform(-0.35, 0.35))
        cx = d_app + 0.5 * d
        b_rows = [_box(cx, 0.0, 0.5 * h, d, w, h)]
        gx = cx - 0.15 * d
        # PHP-5 `low_climb` uses cmd=1 (walk climb) at 0.76m — ideal when starting close from standstill!
        spd = 0.85
        add(b_rows, 0.0, 0.0, 0.0, yaw0, gx, 0.0, h, spd, 280, cat=2)

    # Cat 3: Multi-step MC terrace hills / stairs UP & 1-block drop DOWN
    for i in range(num_per_cat):
        mode = rng.random()
        w = 3.0 * B
        if mode < 0.35:
            # 1-block or 1/2-block drop DOWN from elevated platform
            h = B if rng.random() < 0.75 else 0.5 * B
            plat_d = 2.6 * B
            b_rows = [_box(0.0, 0.0, 0.5 * h, plat_d, w, h)]
            gx = 0.5 * plat_d + float(rng.uniform(1.3, 2.2))
            yaw0 = float(rng.uniform(-0.20, 0.20))
            add(b_rows, -0.35, 0.0, h, yaw0, gx, 0.0, 0.0, float(rng.choice([0.80, 1.15])), 260, cat=3)
        elif mode < 0.72:
            # 2-tier half-step or full-block staircase UP
            step_h = B if rng.random() < 0.65 else 0.5 * B
            tread = float(rng.choice([1.5 * B, 2.0 * B, 2.5 * B])) if step_h == B else float(rng.choice([1.0 * B, 1.5 * B]))
            d_app = float(rng.uniform(1.3, 2.2))
            x1 = d_app + 0.5 * tread
            top_d = 2.5 * B
            x2 = d_app + tread + 0.5 * top_d
            b_rows = [
                _box(x1, 0.0, 0.5 * step_h, tread, w, step_h),
                _box(x2, 0.0, step_h, top_d, w, 2.0 * step_h),
            ]
            gx = x2 - 0.1 * top_d
            spd = 1.25 if step_h == B else 0.90
            add(b_rows, 0.0, 0.0, 0.0, float(rng.uniform(-0.18, 0.18)), gx, 0.0, 2.0 * step_h, spd, 400, cat=3)
        else:
            # 3-tier half-slab ramp (0.37 -> 0.73 -> 1.10 m) — super common in MC hills!
            tread = float(rng.choice([1.0 * B, 1.5 * B]))
            d_app = float(rng.uniform(1.0, 1.8))
            b_rows = []
            for t_i in range(3):
                ht = (t_i + 1) * 0.5 * B
                td = tread if t_i < 2 else 2.2 * B
                xt = d_app + (t_i + 0.5) * tread if t_i < 2 else d_app + 2.0 * tread + 0.5 * td
                b_rows.append(_box(xt, 0.0, 0.5 * ht, td, w, ht))
            gx = d_app + 2.0 * tread + 0.9 * B
            add(b_rows, 0.0, 0.0, 0.0, float(rng.uniform(-0.18, 0.18)), gx, 0.0, 1.5 * B, 0.95, 380, cat=3)

    # Cat 4: Changing support / vanishing center block on elevated 3x3 MC platform (50% drop, 50% stay)
    for i in range(num_per_cat):
        h = 2.0 * B  # 1.46m platform so falling in is a clear pit
        b_rows = []
        # 3x3 grid of 0.7323m blocks centered at (1.5*B, 0), spawn on column ix=0, goal on column ix=2
        haz_idx = -1
        for ix in range(3):
            for iy in (-1, 0, 1):
                cx = (ix + 0.5) * B
                cy = iy * B
                if ix == 1 and iy == 0:
                    haz_idx = len(b_rows)
                b_rows.append(_box(cx, cy, 0.5 * h, B, B, h))
        # Extra wider landing row behind & ahead for comfortable start/finish
        b_rows.append(_box(-0.5 * B, 0.0, 0.5 * h, B, 3.0 * B, h))
        b_rows.append(_box(3.5 * B, 0.0, 0.5 * h, B, 3.0 * B, h))
        drop = (i % 2 == 0)
        # Goal offset slightly to a side tile if drop? No, keep identical goal so policy MUST see the hole!
        add(b_rows, -0.35 * B, float(rng.uniform(-0.12, 0.12)), h, 0.0, 3.25 * B, 0.0, h, 0.80, 260, cat=4, haz_idx=haz_idx, haz_drop=drop)

    return MCScenarioBankV4(
        boxes=torch.from_numpy(np.stack(boxes_l, axis=0)).to(device),
        qpos0=torch.from_numpy(np.stack(q0_l, axis=0)).to(device),
        goal_xyz=torch.tensor(g_l, dtype=torch.float32, device=device),
        des_speed=torch.tensor(spd_l, dtype=torch.float32, device=device),
        max_steps=torch.tensor(ms_l, dtype=torch.long, device=device),
        cats=torch.tensor(cat_l, dtype=torch.long, device=device),
        haz_idx=torch.tensor(hi_l, dtype=torch.long, device=device),
        haz_drop=torch.tensor(hd_l, dtype=torch.bool, device=device),
    )
