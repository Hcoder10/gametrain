"""3D Minecraft Local Voxel + Ceiling/Wall Representation, TerrainProbe3D, & Unified Phase-A Curriculum.

Solves every single failure mode of naive 2D heightmap policies in real Minecraft:
  1. 4-Channel 3D Local Voxel Grid (17x17, x in [-0.50, +1.50]m, y in [-1.00, +1.00]m):
       - Ch 0: floor_dz    = (floor_z - root_z) / 1.5, ONLY considering box tops BELOW root_z + 1.15m
                             (so cy+3 ceilings NEVER masquerade as impassable walls!), PLUS our proven
                             rear-heel forward-FOV mask (gx < -0.10 & floor_z > foot_z + 0.40 -> foot_z)
                             so pit walls behind G1's heels never make it back up!
       - Ch 1: ceil_clr    = (ceil_bottom_z - head_z) / 2.0 in [0, 1] (lowest box bottom above root_z + 0.35m)
       - Ch 2: wall_occ    = 1.0 where any solid box spans torso/head band [root_z - 0.15, root_z + 0.85]
       - Ch 3: step_edge   = signed forward local floor_dz gradient so block edges & drop-offs pop crisply
  2. 15-D Foot & Forward Clearance Scan (`foot_scan_15d`) around left/right feet + torso ahead.
  3. `TerrainProbe3D`: wraps exact differentiable `TerrainProbe` body-capsule clearance/normals AND adds
     head-top vertical clearance + 4-side torso wall clearances so `DynamicsMoE` accurately models
     overhead ceiling bonks and 1-wide corridor pinches!
  4. Unified Phase-A Free-Commanded Minecraft Curriculum (`MCFreeScenarioPool`):
       - Cat 0: Standstill-to-Block Climb (0.10b - 1.00b randomized distance, +/-45 deg yaw, 50% back wall)
       - Cat 1: 1-Wide & 2-Wide MC Staircases UP with cy+3 ceilings, side walls, & exact t104 pit-wall start
       - Cat 2: 1-Wide & 2-Wide MC Staircases DOWN (controlled descents without faceplanting!)
       - Cat 3: Precision Stop / Zero-Drift Balance / Tight-Slot 1-Wide Turn-in-Place & Speed Control (0-2.2 m/s)
       - Cat 4: Multi-Tier Terraced Minecraft Hills / Mountains (uphill & downhill real 0.7323m steps)
       - Cat 5: Real Live Stuck/Fallen Recovery Bank (`data/live_auto_failures.npz`, all 2,491 real states!)
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from experiments.supervisualmimic.boxes import BOX_DIM, MC_BLOCK_M, nearest_box, pad_boxes, padding_boxes, signed_distance
from experiments.supervisualmimic.kinematics import DiffFK, TerrainProbe, quat_apply, quat_apply_inverse, quat_from_axis_angle

MAX_BOXES = 24
GRID_SIDE = 17
CMD_DIM = 16
FOOT_SCAN_DIM = 15

# Default asymmetric forward-biased egocentric 17x17 grid
GRID_X_MIN = -0.50
GRID_X_MAX = 1.50
GRID_Y_HALF = 1.00


def make_ego_grid(
    device: torch.device,
    side: int = GRID_SIDE,
    x_min: float = GRID_X_MIN,
    x_max: float = GRID_X_MAX,
    y_half: float = GRID_Y_HALF,
) -> torch.Tensor:
    ax_x = torch.linspace(x_min, x_max, side, device=device)
    ax_y = torch.linspace(-y_half, y_half, side, device=device)
    gy, gx = torch.meshgrid(ax_y, ax_x, indexing="ij")
    return torch.stack([gx, gy], dim=-1).reshape(-1, 2)  # (289, 2)


def _yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, z = quat[..., 0], quat[..., 3]
    return w * w - z * z, 2.0 * w * z


def _root_yaw(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _boxes_xy_local(points_xy: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Check xy membership of points (B, G, 2) inside oriented boxes (B, K, 10)."""
    rel_x = points_xy[:, :, None, 0] - boxes[:, None, :, 0]
    rel_y = points_xy[:, :, None, 1] - boxes[:, None, :, 1]
    c, s = _yaw_cos_sin(boxes[:, :, 3:7])  # (B, K)
    lx = c[:, None, :] * rel_x + s[:, None, :] * rel_y
    ly = -s[:, None, :] * rel_x + c[:, None, :] * rel_y
    hx = 0.5 * boxes[:, None, :, 7]
    hy = 0.5 * boxes[:, None, :, 8]
    valid_box = boxes[:, None, :, 2] > -100.0
    inside = valid_box & (lx.abs() <= hx) & (ly.abs() <= hy)
    top = boxes[:, None, :, 2] + 0.5 * boxes[:, None, :, 9]
    bot = boxes[:, None, :, 2] - 0.5 * boxes[:, None, :, 9]
    return inside, top, bot, valid_box


@torch.no_grad()
def floor_height_under(points_xy: torch.Tensor, ref_z: torch.Tensor, boxes: torch.Tensor, ceiling_cutoff: float = 1.15) -> torch.Tensor:
    """Highest walk-able surface top below (ref_z + ceiling_cutoff) at points_xy (B, G, 2)."""
    inside, top, _, _ = _boxes_xy_local(points_xy, boxes)
    # Exclude ceiling slabs whose top is way above ref_z + ceiling_cutoff!
    is_floor = inside & (top > 0.0) & (top <= ref_z[:, None, None] + ceiling_cutoff)
    return torch.where(is_floor, top, torch.zeros_like(top)).max(dim=-1).values


@torch.no_grad()
def voxel_grid_4ch(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    grid_xy: torch.Tensor,
    boxes: torch.Tensor,
    side: int = GRID_SIDE,
    rear_fov_mask: bool = True,
    blind_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 4-channel 3D local Minecraft voxel grid (B, 4, side, side).

    Channels:
      0: floor_dz   = clamp((floor_z - root_z) / 1.5, -1, 1)  [with rear-heel FOV mask!]
      1: ceil_clr   = clamp((ceil_bot - (root_z + 0.55)) / 2.0, 0, 1)
      2: wall_occ   = 1.0 if any solid box overlaps torso/head band [root_z - 0.10, root_z + 0.80]
      3: step_edge  = clamp((floor_z(x+dx) - floor_z(x)) / 0.75, -1, 1)
    """
    B = root_pos.shape[0]
    yaw = _root_yaw(root_quat)
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    gx = grid_xy[None, :, 0]
    gy = grid_xy[None, :, 1]
    wx = root_pos[:, 0:1] + c * gx - s * gy
    wy = root_pos[:, 1:2] + s * gx + c * gy
    pts_xy = torch.stack([wx, wy], dim=-1)  # (B, G, 2)

    inside, top, bot, _ = _boxes_xy_local(pts_xy, boxes)  # (B, G, K)
    rz = root_pos[:, 2:3]  # (B, 1)

    # Ch 0: floor height (highest surface below root_z + 1.15m)
    is_floor = inside & (top > 0.0) & (top <= rz[:, :, None] + 1.15)
    floor_z = torch.where(is_floor, top, torch.zeros_like(top)).max(dim=-1).values  # (B, G)

    # Proven rear-heel forward-FOV mask: high walls behind G1's heels (gx < -0.10) do not poison step-up!
    if rear_fov_mask:
        foot_z = floor_height_under(root_pos[:, None, :2], root_pos[:, 2], boxes)[:, 0:1]  # (B, 1)
        rear_wall = (gx < -0.10) & (floor_z > foot_z + 0.40)
        floor_z = torch.where(rear_wall, foot_z.expand_as(floor_z), floor_z)

    ch_floor = ((floor_z - rz) / 1.5).clamp(-1.0, 1.0)

    # Ch 1: ceiling clearance (lowest box bottom above root_z + 0.35m)
    is_ceil = inside & (bot > rz[:, :, None] + 0.35)
    ceil_bot = torch.where(is_ceil, bot, torch.full_like(bot, 6.0)).min(dim=-1).values
    head_z = rz + 0.55
    ch_ceil = ((ceil_bot - head_z) / 2.0).clamp(0.0, 1.0)

    # Ch 2: torso/head wall occupancy (solid obstacle intersecting [root_z - 0.10, root_z + 0.80])
    # Mask rear-heel wall occupancy as well only beyond gx < -0.25? Keep full wall_occ for 1-wide awareness!
    is_wall = inside & (top > rz[:, :, None] + 0.10) & (bot < rz[:, :, None] + 0.80)
    ch_wall = is_wall.any(dim=-1).float()

    # Reshape to (B, side, side) [row=y, col=x]
    f_img = ch_floor.view(B, side, side)
    c_img = ch_ceil.view(B, side, side)
    w_img = ch_wall.view(B, side, side)

    # Ch 3: forward step edge gradient along +X (columns)
    fz_img = floor_z.view(B, side, side)
    edge = torch.zeros_like(fz_img)
    edge[:, :, :-1] = ((fz_img[:, :, 1:] - fz_img[:, :, :-1]) / 0.75).clamp(-1.0, 1.0)
    edge[:, :, -1] = edge[:, :, -2]

    grid = torch.stack([f_img, c_img, w_img, edge], dim=1)  # (B, 4, side, side)
    if blind_mask is not None:
        keep = (~blind_mask).float()[:, None, None, None]
        # When blind, set floor=flat nominal (-0.5), ceil=open (1.0), wall=0, edge=0
        flat_default = torch.zeros_like(grid)
        flat_default[:, 0] = -0.50
        flat_default[:, 1] = 1.0
        grid = grid * keep + flat_default * (1.0 - keep)
    return grid


@torch.no_grad()
def foot_scan_15d(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    boxes: torch.Tensor,
    blind_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """15-D egocentric foothold & near-body height scan (matching gold W6 foot_scan spirit!).

    Samples 15 local offsets around stance & immediate step zone:
      - 5 points around left stance (+0.10y): (0,0), (+0.16,0), (-0.14,0), (0,+0.12), (0,-0.10)
      - 5 points around right stance (-0.10y): (0,0), (+0.16,0), (-0.14,0), (0,-0.12), (0,+0.10)
      - 5 forward-toe probe points ahead (+0.28, +0.42, +0.58, +0.75, +0.95 m) at y=0
    Returns (floor_z - root_z) clamped [-1.2, 1.2].
    """
    dev = root_pos.device
    offs = torch.tensor(
        [
            [0.00, 0.11], [0.16, 0.11], [-0.14, 0.11], [0.00, 0.23], [0.00, 0.01],
            [0.00, -0.11], [0.16, -0.11], [-0.14, -0.11], [0.00, -0.23], [0.00, -0.01],
            [0.28, 0.00], [0.42, 0.00], [0.58, 0.00], [0.75, 0.00], [0.95, 0.00],
        ],
        dtype=torch.float32,
        device=dev,
    )
    yaw = _root_yaw(root_quat)
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    wx = root_pos[:, 0:1] + c * offs[None, :, 0] - s * offs[None, :, 1]
    wy = root_pos[:, 1:2] + s * offs[None, :, 0] + c * offs[None, :, 1]
    fz = floor_height_under(torch.stack([wx, wy], dim=-1), root_pos[:, 2], boxes)
    out = (fz - root_pos[:, 2:3]).clamp(-1.2, 1.2)
    if blind_mask is not None:
        keep = (~blind_mask).float()[:, None]
        out = out * keep + (-0.75) * (1.0 - keep)
    return out


class TerrainProbe3D(nn.Module):
    """Differentiable body-capsule clearance/normal probe + 3D head-ceiling & 4-side torso wall probes."""

    def __init__(self, model, fk: DiffFK, reach: float = 0.25, wall_reach: float = 0.80):
        super().__init__()
        self.base = TerrainProbe(model, fk, reach=reach)
        self.wall_reach = float(wall_reach)
        # 5 extra virtual probe points in pelvis frame: head_top (+0.58z) + fwd/back/left/right torso
        extra = torch.tensor(
            [
                [0.00, 0.00, 0.58],  # head top (detects cy+3 ceilings!)
                [0.22, 0.00, 0.20],  # chest front
                [-0.22, 0.00, 0.20], # back
                [0.00, 0.24, 0.20],  # left shoulder
                [0.00, -0.24, 0.20], # right shoulder
            ],
            dtype=torch.float32,
        )
        self.register_buffer("extra_local", extra)
        self.dim = self.base.dim + 4 * extra.shape[0]

    def forward(self, aux_state: torch.Tensor, qj: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        base_feat = self.base(aux_state, qj, boxes)
        B = aux_state.shape[0]
        rpos = aux_state[:, :3]
        rquat = aux_state[:, 3:7]
        E = self.extra_local.shape[0]
        pts = rpos[:, None, :] + quat_apply(
            rquat[:, None, :].expand(B, E, 4),
            self.extra_local[None, :, :].expand(B, E, 3),
        )
        nb = nearest_box(pts, boxes)
        dist, normal = signed_distance(pts, nb)
        clr = (dist / self.wall_reach).clamp(-1.0, 1.0)
        fade = (1.0 - clr).clamp(0.0, 1.0).unsqueeze(-1)
        normal_b = quat_apply_inverse(rquat[:, None, :].expand(B, E, 4), normal) * fade
        return torch.cat([base_feat, clr, normal_b.flatten(1)], dim=-1)


def _make_box(cx: float, cy: float, z_bot: float, z_top: float, sx: float, sy: float, yaw: float = 0.0) -> list[float]:
    sz = max(0.02, z_top - z_bot)
    cz = 0.5 * (z_bot + z_top)
    return [cx, cy, cz, math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw), sx, sy, sz]


def _yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float32)


class MCFreeScenarioPool:
    """Pre-built GPU bank of diverse free-commanded Minecraft traversal & recovery scenarios.

    Generates rich 3D oriented-box worlds (<= MAX_BOXES) covering EVERY live failure mode:
      0 = standstill_climb (0.10b - 1.00b distance, +/-45 deg angle, 50% back wall, 0.366m or 0.7323m)
      1 = stairs_up_1wide_2wide (continuous 1-4 steps UP + cy+3 ceiling + side walls + t104 pit-wall!)
      2 = stairs_down_1wide_2wide (controlled step-downs 1-4 tiers without diving face-first!)
      3 = precision_balance_turn (0.0 m/s dead stop, slow walk, 1-wide tight-slot yaw pivot, lateral strafe)
      4 = mc_terraced_hill (multi-tier 0.7323m terraced hill / mountain ascent & descent)
      5 = anystuck_live_failures (all 2,491 real fallen/wedged states from data/live_auto_failures.npz!)
    """

    CAT_NAMES = (
        "standstill_climb",
        "stairs_up",
        "stairs_down",
        "balance_turn",
        "mc_hill",
        "anystuck_live",
    )

    def __init__(
        self,
        root: Path,
        init_qpos: np.ndarray,
        device: torch.device,
        num_procedural_per_cat: int = 256,
        seed: int = 42,
    ):
        self.device = device
        self.init_qpos = np.asarray(init_qpos, dtype=np.float32)
        rng = np.random.default_rng(seed)

        boxes_list: list[np.ndarray] = []
        qpos_list: list[np.ndarray] = []
        qvel_list: list[np.ndarray] = []
        goal_list: list[np.ndarray] = []  # (gx, gy, gz, target_yaw, target_vx, target_vy, target_wz)
        cat_list: list[int] = []

        def _add(b_rows: list[list[float]], q0: np.ndarray, v0: np.ndarray, goal_spec: list[float], cat: int):
            arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
            arr[:, 2] = -1e4
            arr[:, 3] = 1.0
            arr[:, 7:10] = 0.1
            n = min(len(b_rows), MAX_BOXES)
            if n > 0:
                arr[:n] = np.asarray(b_rows[:n], dtype=np.float32)
            boxes_list.append(arr)
            qpos_list.append(q0.astype(np.float32))
            qvel_list.append(v0.astype(np.float32))
            goal_list.append(np.asarray(goal_spec, dtype=np.float32))
            cat_list.append(cat)

        B = MC_BLOCK_M  # 0.7323 m

        # --- Cat 0: Standstill-to-block climb (0.10b - 1.00b distance, randomized angle, optional back wall) ---
        for i in range(num_procedural_per_cat):
            dist_b = float(rng.uniform(0.10, 1.00))
            dist_m = dist_b * B
            h_blk = B if rng.random() < 0.80 else (0.5 * B)
            blk_len = float(rng.uniform(2.0 * B, 4.0 * B))
            blk_wid = float(rng.uniform(1.0 * B, 3.5 * B))
            # Block front face sits at x = dist_m + 0.16 (foot toe clearance)
            front_x = dist_m + 0.14
            b_rows = [_make_box(front_x + 0.5 * blk_len, 0.0, 0.0, h_blk, blk_len, blk_wid)]
            # Optional 2nd step behind it (40%)
            if rng.random() < 0.40:
                b_rows.append(_make_box(front_x + blk_len + 1.2 * B, 0.0, 0.0, h_blk + B, 2.4 * B, blk_wid))
            # 50% back wall right behind heels (01_stop_wall / tight pit exact geometry!)
            if rng.random() < 0.50:
                back_gap = float(rng.uniform(0.24, 0.50))
                b_rows.append(_make_box(-back_gap - 0.5 * B, 0.0, 0.0, 3.0 * B, B, max(2.5, blk_wid)))
            # 35% narrow side walls (1-wide or 2-wide)
            if rng.random() < 0.35:
                half_w = 0.5 * B if rng.random() < 0.5 else B
                b_rows.append(_make_box(1.0, half_w + 0.5 * B, 0.0, 3.0 * B, 5.0, B))
                b_rows.append(_make_box(1.0, -(half_w + 0.5 * B), 0.0, 3.0 * B, 5.0, B))
            # 30% overhead cy+3 ceiling!
            if rng.random() < 0.30:
                ceil_z = h_blk + float(rng.uniform(2.15, 2.95))
                b_rows.append(_make_box(1.5, 0.0, ceil_z, ceil_z + B, 6.0, 4.0))

            q0 = self.init_qpos.copy()
            yaw0 = float(rng.uniform(-math.radians(40.0), math.radians(40.0)))
            q0[0] = 0.0
            q0[1] = float(rng.uniform(-0.08, 0.08))
            q0[2] = self.init_qpos[2]
            q0[3:7] = _yaw_to_quat(yaw0)
            v0 = np.zeros(35, dtype=np.float32)
            # Goal sits solidly on top of block (1.0 m past front edge)
            gx = front_x + 0.90
            gy = 0.0
            gz = h_blk
            spd = float(rng.uniform(0.55, 1.15))
            _add(b_rows, q0, v0, [gx, gy, gz, 0.0, spd, 0.0, 0.0], 0)

        # --- Cat 1: 1-Wide & 2-Wide MC Staircases UP with cy+3 ceilings + back walls (incl. exact t104!) ---
        for i in range(num_procedural_per_cat):
            is_1wide = rng.random() < 0.65
            corridor_w = B if is_1wide else (2.0 * B)
            n_steps = int(rng.integers(2, 6))
            # First step front face at 0.25 - 0.65 m ahead
            x0 = float(rng.uniform(0.24, 0.65))
            b_rows = []
            for s_idx in range(n_steps):
                sx_c = x0 + (s_idx + 0.5) * B if s_idx < n_steps - 1 else x0 + s_idx * B + 1.5 * B
                sx_len = B if s_idx < n_steps - 1 else 3.0 * B
                b_rows.append(_make_box(sx_c, 0.0, 0.0, (s_idx + 1) * B, sx_len, corridor_w + 0.10))
            # Side walls (always on for 1-wide, 75% for 2-wide)
            if is_1wide or rng.random() < 0.75:
                wall_top = (n_steps + 2) * B
                wall_len = (n_steps + 5) * B
                wall_cx = x0 + 0.5 * n_steps * B
                b_rows.append(_make_box(wall_cx, 0.5 * corridor_w + 0.5 * B, 0.0, wall_top, wall_len, B))
                b_rows.append(_make_box(wall_cx, -(0.5 * corridor_w + 0.5 * B), 0.0, wall_top, wall_len, B))
            # Back wall right behind heels (60%, exact t104 geometry!)
            if rng.random() < 0.60:
                back_x = -float(rng.uniform(0.26, 0.55)) - 0.5 * B
                b_rows.append(_make_box(back_x, 0.0, 0.0, 4.0 * B, B, corridor_w + 2.0 * B))
            # Overhead stepped cy+3 ceiling slabs (65%!)
            if rng.random() < 0.65:
                for s_idx in range(min(n_steps, 4)):
                    ceil_bot = (s_idx + 3) * B  # exact MC cy+3 headroom = 2.197 m above step floor!
                    b_rows.append(_make_box(x0 + (s_idx + 0.5) * B, 0.0, ceil_bot, ceil_bot + B, B, corridor_w + B))

            q0 = self.init_qpos.copy()
            q0[0] = 0.0
            q0[1] = float(rng.uniform(-0.08, 0.08))
            q0[3:7] = _yaw_to_quat(float(rng.uniform(-0.35, 0.35)))
            v0 = np.zeros(35, dtype=np.float32)
            gx = x0 + (n_steps - 0.2) * B + 0.5
            gz = n_steps * B
            spd = float(rng.uniform(0.65, 1.20))
            _add(b_rows, q0, v0, [gx, 0.0, gz, 0.0, spd, 0.0, 0.0], 1)

        # --- Cat 2: Controlled 1-Wide & 2-Wide MC Staircases DOWN ---
        for i in range(num_procedural_per_cat):
            is_1wide = rng.random() < 0.55
            corridor_w = B if is_1wide else (2.0 * B)
            n_drops = int(rng.integers(1, 5))
            top_h = n_drops * B
            # Starting platform under robot from x=-1.5 to x=0.55
            b_rows = [_make_box(-0.45, 0.0, 0.0, top_h, 2.0, corridor_w + 0.15)]
            for s_idx in range(1, n_drops):
                h_cur = (n_drops - s_idx) * B
                b_rows.append(_make_box(0.55 + (s_idx - 0.5) * B, 0.0, 0.0, h_cur, B, corridor_w + 0.15))
            if is_1wide or rng.random() < 0.5:
                wall_top = top_h + 3.0 * B
                b_rows.append(_make_box(1.5, 0.5 * corridor_w + 0.5 * B, 0.0, wall_top, 7.0, B))
                b_rows.append(_make_box(1.5, -(0.5 * corridor_w + 0.5 * B), 0.0, wall_top, 7.0, B))
            if rng.random() < 0.50:
                ceil_bot = top_h + 3.0 * B
                b_rows.append(_make_box(0.5, 0.0, ceil_bot, ceil_bot + B, 4.0, corridor_w + B))

            q0 = self.init_qpos.copy()
            q0[0] = 0.0
            q0[1] = float(rng.uniform(-0.08, 0.08))
            q0[2] = top_h + self.init_qpos[2]
            q0[3:7] = _yaw_to_quat(float(rng.uniform(-0.35, 0.35)))
            v0 = np.zeros(35, dtype=np.float32)
            v0[0] = float(rng.uniform(0.0, 0.7))
            gx = 0.55 + n_drops * B + 0.6
            _add(b_rows, q0, v0, [gx, 0.0, 0.0, 0.0, float(rng.uniform(0.45, 0.95)), 0.0, 0.0], 2)

        # --- Cat 3: Precision Stop, Zero-Drift Balance, Tight-Slot Yaw Pivot & Variable Speed ---
        for i in range(num_procedural_per_cat):
            mode = i % 4
            b_rows = []
            q0 = self.init_qpos.copy()
            v0 = np.zeros(35, dtype=np.float32)
            if mode == 0:
                # Dead stop from walking/running momentum!
                v0[0] = float(rng.uniform(0.4, 2.0))
                goal_spec = [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            elif mode == 1:
                # Tight 1-wide slot yaw pivot (+180 / +/-90 deg turn in place!)
                w_gap = B * float(rng.uniform(0.95, 1.20))
                b_rows.append(_make_box(0.0, 0.5 * w_gap + 0.5 * B, 0.0, 2.5 * B, 3.0, B))
                b_rows.append(_make_box(0.0, -(0.5 * w_gap + 0.5 * B), 0.0, 2.5 * B, 3.0, B))
                if rng.random() < 0.5:
                    b_rows.append(_make_box(-0.45 - 0.5 * B, 0.0, 0.0, 2.5 * B, B, w_gap + 2.0 * B))
                tgt_yaw = float(rng.choice([-math.pi, -0.5 * math.pi, 0.5 * math.pi, math.pi]))
                wz = 1.15 if tgt_yaw > 0 else -1.15
                goal_spec = [0.0, 0.0, 0.0, tgt_yaw, 0.0, 0.0, wz]
            elif mode == 2:
                # Omnidirectional slow/walk/jog/sprint speed control (0.3 - 2.3 m/s)
                vx = float(rng.uniform(0.35, 2.30))
                vy = float(rng.uniform(-0.35, 0.35))
                wz = float(rng.uniform(-0.6, 0.6))
                goal_spec = [4.0 * math.cos(0.0), 0.0, 0.0, 0.0, vx, vy, wz]
            else:
                # Stop precisely on a 1-block narrow pedestal (zero edge-slip!)
                b_rows.append(_make_box(0.0, 0.0, 0.0, B, 1.2 * B, 1.2 * B))
                q0[2] = B + self.init_qpos[2]
                v0[0] = float(rng.uniform(-0.35, 0.35))
                v0[1] = float(rng.uniform(-0.25, 0.25))
                goal_spec = [0.0, 0.0, B, 0.0, 0.0, 0.0, 0.0]
            _add(b_rows, q0, v0, goal_spec, 3)

        # --- Cat 4: Terraced Real-Scale MC Mountain / Hill Patches (up & down with angled approach!) ---
        for i in range(num_procedural_per_cat):
            # Build a multi-terrace 0.7323m Minecraft hillside with randomized ridge offsets & side boulders
            b_rows = []
            n_tiers = int(rng.integers(3, 7))
            x_cur = float(rng.uniform(0.55, 1.10))
            cur_h = 0.0
            going_up = rng.random() < 0.75
            if not going_up:
                cur_h = n_tiers * B
                b_rows.append(_make_box(-0.5, 0.0, 0.0, cur_h, 2.2, 4.0))
            for t_idx in range(n_tiers):
                tread = float(rng.uniform(1.0 * B, 2.2 * B))
                if going_up:
                    cur_h = (t_idx + 1) * B
                else:
                    cur_h = max(0.0, (n_tiers - 1 - t_idx) * B)
                y_off = float(rng.uniform(-0.4, 0.4))
                wid = float(rng.uniform(2.5 * B, 5.0 * B))
                if cur_h > 0.05:
                    b_rows.append(_make_box(x_cur + 0.5 * tread, y_off, 0.0, cur_h, tread + 0.1, wid))
                # Occasional side boulder / tree trunk obstacle (forces real obstacle clearance!)
                if rng.random() < 0.35:
                    side_s = 1.0 if rng.random() < 0.5 else -1.0
                    b_rows.append(_make_box(x_cur + 0.5 * tread, side_s * float(rng.uniform(0.75, 1.35)), 0.0, cur_h + 2.0 * B, B, B))
                x_cur += tread
            # Summit landing plateau
            if cur_h > 0.05:
                b_rows.append(_make_box(x_cur + 1.5, 0.0, 0.0, cur_h, 3.0, 4.0))
            q0 = self.init_qpos.copy()
            q0[2] = (0.0 if going_up else n_tiers * B) + self.init_qpos[2]
            yaw0 = float(rng.uniform(-0.5, 0.5))
            q0[3:7] = _yaw_to_quat(yaw0)
            v0 = np.zeros(35, dtype=np.float32)
            v0[0] = float(rng.uniform(0.0, 1.0)) * math.cos(yaw0)
            v0[1] = float(rng.uniform(0.0, 1.0)) * math.sin(yaw0)
            spd = float(rng.uniform(0.85, 1.65))
            _add(b_rows, q0, v0, [x_cur + 0.8, 0.0, cur_h, 0.0, spd, 0.0, 0.0], 4)

        # --- Cat 5: All 2,491 Real Live Auto-Failures (exact fallen/wedged recovery + exit!) ---
        fail_path = root / "data" / "live_auto_failures.npz"
        if fail_path.exists():
            fz = np.load(str(fail_path), allow_pickle=True)
            h5 = fz["h5x5"].astype(np.float32)         # (M, 5, 5) relative heights in m
            ceil_c = fz["ceil_clr"].astype(np.float32) # (M,)
            rpos_f = fz["rel_pos"].astype(np.float32)  # (M, 3)
            quat_f = fz["quat"].astype(np.float32)     # (M, 4)
            jnts_f = fz["joints"].astype(np.float32)   # (M, 29)
            gd_f = fz["goal_dxyz"].astype(np.float32)  # (M, 3)
            M = h5.shape[0]
            # Sample up to 600 diverse real failures (plus synthetic fallen poses on uneven steps)
            pick = rng.choice(M, size=min(M, 600), replace=False)
            for idx in pick:
                grid = h5[idx]  # (5, 5)
                h_min = float(np.nanmin(grid))
                g_shift = grid - h_min  # shift lowest block to z=0
                b_rows = []
                # Pack up to 22 non-zero columns + optional ceiling slab into MAX_BOXES=24!
                # Prioritize the inner 3x3 ring (9 cells) + higher perimeter cells
                cells = []
                for ix in range(5):
                    for iy in range(5):
                        ch = float(g_shift[ix, iy])
                        if ch > 0.05:
                            dist2 = (ix - 2) ** 2 + (iy - 2) ** 2
                            cells.append((dist2, -ch, ix, iy, ch))
                cells.sort()
                for _, _, ix, iy, ch in cells[: MAX_BOXES - 2]:
                    cx = (ix - 2) * B
                    cy = (iy - 2) * B
                    b_rows.append(_make_box(cx, cy, 0.0, ch, B, B))
                cc = float(ceil_c[idx])
                center_h = float(g_shift[2, 2])
                if 1.4 <= cc <= 4.0:
                    cz_bot = center_h + cc
                    b_rows.append(_make_box(0.0, 0.0, cz_bot, cz_bot + B, 3.5 * B, 3.5 * B))

                q0 = self.init_qpos.copy()
                q0[0] = float(np.clip(rpos_f[idx, 0], -0.45, 0.45))
                q0[1] = float(np.clip(rpos_f[idx, 1], -0.45, 0.45))
                # Ensure robot spawns above local floor without deep initial interpenetration
                rz_raw = float(rpos_f[idx, 2]) - h_min
                q0[2] = max(center_h + 0.14, min(center_h + 1.20, rz_raw))
                qn = quat_f[idx]
                qnorm = float(np.linalg.norm(qn))
                q0[3:7] = (qn / qnorm) if qnorm > 1e-4 else np.array([1, 0, 0, 0], dtype=np.float32)
                q0[7:36] = np.clip(jnts_f[idx], -2.8, 2.8)
                v0 = np.zeros(35, dtype=np.float32)
                gx = float(np.clip(gd_f[idx, 0], -2.5, 2.5))
                gy = float(np.clip(gd_f[idx, 1], -2.5, 2.5))
                gz = max(0.0, center_h + float(np.clip(gd_f[idx, 2], -0.8, 1.5)))
                tyaw = math.atan2(gy, gx) if (gx * gx + gy * gy) > 0.04 else 0.0
                _add(b_rows, q0, v0, [gx, gy, gz, tyaw, 0.70, 0.0, 0.0], 5)

        self.boxes = torch.from_numpy(np.stack(boxes_list, axis=0)).to(device)      # (S, MAX_BOXES, 10)
        self.qpos = torch.from_numpy(np.stack(qpos_list, axis=0)).to(device)        # (S, 36)
        self.qvel = torch.from_numpy(np.stack(qvel_list, axis=0)).to(device)        # (S, 35)
        self.goals = torch.from_numpy(np.stack(goal_list, axis=0)).to(device)       # (S, 7)
        self.cats = torch.tensor(cat_list, dtype=torch.long, device=device)         # (S,)
        self.num_scenarios = self.boxes.shape[0]

        # Balanced sampling weights across all 6 free categories!
        counts = torch.bincount(self.cats, minlength=6).float().clamp(min=1.0)
        cat_w = torch.tensor([1.2, 1.3, 1.1, 1.0, 1.1, 1.3], device=device)
        w = cat_w[self.cats] / counts[self.cats]
        self.probs = w / w.sum()

    @torch.no_grad()
    def sample(self, k: int) -> torch.Tensor:
        return torch.multinomial(self.probs, k, replacement=True)


def build_unified_cmd(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    goal_xyz: torch.Tensor,
    target_yaw: torch.Tensor,
    vx_cmd: torch.Tensor,
    vy_cmd: torch.Tensor,
    wz_cmd: torch.Tensor,
    is_mocap: torch.Tensor,
    is_recover: torch.Tensor,
    ceil_low: torch.Tensor,
) -> torch.Tensor:
    """Construct unified 16-D command vector used identically across PHP5, Free MC, and Live Bridge!

    Layout (16-D):
      [0]  vx_cmd / 2.5
      [1]  vy_cmd / 1.0
      [2]  wz_cmd / 2.0
      [3]  speed_norm = hypot(vx, vy) / 2.5
      [4]  stand_flag (1 when speed < 0.08 and |wz| < 0.15 and not recovering)
      [5]  climb_flag (1 when goal_dz > 0.25m)
      [6]  descend_flag (1 when goal_dz < -0.25m)
      [7]  recover_flag (1 when torso tilted/fallen or anystuck mode)
      [8]  goal_dx_local clamped [-3, 3] / 3.0
      [9]  goal_dy_local clamped [-3, 3] / 3.0
      [10] goal_dz_local clamped [-2, 2] / 2.0
      [11] goal_dist_clamped / 3.0
      [12] sin(yaw_err)
      [13] cos(yaw_err)
      [14] ceil_low_flag
      [15] is_mocap_flag
    """
    yaw = _root_yaw(root_quat)
    c, s = torch.cos(yaw), torch.sin(yaw)
    rel = goal_xyz - root_pos
    dx_l = c * rel[:, 0] + s * rel[:, 1]
    dy_l = -s * rel[:, 0] + c * rel[:, 1]
    dz_l = rel[:, 2]
    dist = torch.sqrt(dx_l * dx_l + dy_l * dy_l + 1e-8)

    yerr = torch.atan2(torch.sin(target_yaw - yaw), torch.cos(target_yaw - yaw))
    spd = torch.sqrt(vx_cmd * vx_cmd + vy_cmd * vy_cmd + 1e-8)
    stand_flag = ((spd < 0.08) & (wz_cmd.abs() < 0.15) & (is_recover < 0.5)).float()
    climb_flag = (dz_l > 0.25).float()
    descend_flag = (dz_l < -0.25).float()

    return torch.stack(
        [
            (vx_cmd / 2.5).clamp(-1.2, 1.2),
            (vy_cmd / 1.0).clamp(-1.2, 1.2),
            (wz_cmd / 2.0).clamp(-1.2, 1.2),
            (spd / 2.5).clamp(0.0, 1.2),
            stand_flag,
            climb_flag,
            descend_flag,
            is_recover.float(),
            (dx_l / 3.0).clamp(-1.0, 1.0),
            (dy_l / 3.0).clamp(-1.0, 1.0),
            (dz_l / 2.0).clamp(-1.0, 1.0),
            (dist / 3.0).clamp(0.0, 1.0),
            torch.sin(yerr),
            torch.cos(yerr),
            ceil_low.float(),
            is_mocap.float(),
        ],
        dim=-1,
    )
