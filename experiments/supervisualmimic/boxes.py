"""Batched oriented-box terrain SDF & Minecraft voxel height helpers for SVM-MC.

Strictly isolated in experiments/supervisualmimic/.
Box layout: [cx, cy, cz, qw, qx, qy, qz, sx, sy, sz] (full sizes sx, sy, sz; yaw-only quat).
"""
from __future__ import annotations

import torch

BOX_DIM = 10
_FAR = 1.0e3
MC_BLOCK_M = 0.7323


def padding_boxes(count: int, device: str | torch.device = "cpu") -> torch.Tensor:
    boxes = torch.zeros(count, BOX_DIM, device=device, dtype=torch.float32)
    boxes[:, 2] = -_FAR
    boxes[:, 3] = 1.0
    boxes[:, 7:10] = 0.1
    return boxes


def pad_boxes(boxes: torch.Tensor, count: int) -> torch.Tensor:
    if boxes.shape[0] > count:
        boxes = boxes[:count]
    if boxes.shape[0] == count:
        return boxes.to(torch.float32)
    pad = padding_boxes(count - boxes.shape[0], boxes.device)
    return torch.cat([boxes.to(torch.float32), pad], dim=0)


def _yaw_cos_sin(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, z = quat[..., 0], quat[..., 3]
    return w * w - z * z, 2.0 * w * z


def _to_local(points: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    rel = points - box[..., 0:3]
    cos, sin = _yaw_cos_sin(box[..., 3:7])
    x = cos * rel[..., 0] + sin * rel[..., 1]
    y = -sin * rel[..., 0] + cos * rel[..., 1]
    return torch.stack([x, y, rel[..., 2]], dim=-1)


def _box_distance(local: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    q = local.abs() - half
    return q.clamp(min=0.0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0.0)


@torch.no_grad()
def nearest_box(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """For points (B, P, 3) and boxes (B, K, 10), return nearest box (B, P, 10)."""
    local = _to_local(points.unsqueeze(2), boxes.unsqueeze(1))
    nearest = _box_distance(local, 0.5 * boxes[:, None, :, 7:10]).argmin(dim=-1)
    return boxes.gather(1, nearest.unsqueeze(-1).expand(-1, -1, BOX_DIM))


def signed_distance(points: torch.Tensor, box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable signed distance + world-frame outward normal to nearest box or z=0 ground."""
    local = _to_local(points, box)
    q = local.abs() - 0.5 * box[..., 7:10]
    outside = q.clamp(min=0.0)
    outside_dist = outside.norm(dim=-1)
    dist = outside_dist + q.max(dim=-1).values.clamp(max=0.0)

    inside_axis = torch.nn.functional.one_hot(q.argmax(dim=-1), 3).to(q.dtype)
    direction = torch.where(
        (outside_dist > 0.0).unsqueeze(-1),
        outside / outside_dist.clamp(min=1e-9).unsqueeze(-1),
        inside_axis,
    )
    normal_local = direction * torch.where(local >= 0.0, 1.0, -1.0)
    cos, sin = _yaw_cos_sin(box[..., 3:7])
    normal = torch.stack(
        [
            cos * normal_local[..., 0] - sin * normal_local[..., 1],
            sin * normal_local[..., 0] + cos * normal_local[..., 1],
            normal_local[..., 2],
        ],
        dim=-1,
    )

    ground_dist = points[..., 2]
    use_ground = ground_dist < dist
    up = torch.zeros_like(normal)
    up[..., 2] = 1.0
    normal = torch.where(use_ground.unsqueeze(-1), up, normal)
    return torch.where(use_ground, ground_dist, dist), normal


def _top(boxes: torch.Tensor) -> torch.Tensor:
    return boxes[..., 2] + 0.5 * boxes[..., 9]


@torch.no_grad()
def height_at(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Terrain height (B, G) under points_xy (B, G, 2) over boxes (B, K, 10) + ground z=0."""
    pts = torch.cat([points_xy, torch.zeros_like(points_xy[..., :1])], dim=-1)
    local = _to_local(pts.unsqueeze(2), boxes.unsqueeze(1))
    inside = (local[..., :2].abs() <= 0.5 * boxes[:, None, :, 7:9]).all(dim=-1)
    top = _top(boxes)[:, None, :]
    valid = inside & (top > 0.0)
    return torch.where(valid, top, torch.zeros_like(top)).max(dim=-1).values


@torch.no_grad()
def grid_heights(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    grid_xy: torch.Tensor,
    boxes: torch.Tensor,
    offset: float = 0.5,
) -> torch.Tensor:
    """Egocentric torso-heading height scan (B, G) = root_z - terrain_z - offset."""
    w, x, y, z = root_quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    gx = grid_xy[None, :, 0]
    gy = grid_xy[None, :, 1]
    wx = root_pos[:, 0:1] + c * gx - s * gy
    wy = root_pos[:, 1:2] + s * gx + c * gy
    h = height_at(torch.stack([wx, wy], dim=-1), boxes)
    return (root_pos[:, 2:3] - h - offset).clamp(-1.5, 1.5)


def minecraft_snap_boxes(boxes_np):
    """Snap obstacle box heights to exact Minecraft block/slab increments (0.366m / 0.7323m)."""
    import numpy as np
    out = np.array(boxes_np, dtype=np.float32, copy=True)
    if out.size == 0:
        return out
    for i in range(out.shape[0]):
        top = out[i, 2] + 0.5 * out[i, 9]
        if top > 0.05:
            # Snap top to nearest half-block (0.36615m) with bias toward 1-block (0.7323m) when near 0.65-0.85m
            if 0.55 <= top <= 0.90:
                new_top = MC_BLOCK_M
            else:
                new_top = max(0.5 * MC_BLOCK_M, round(top / (0.5 * MC_BLOCK_M)) * (0.5 * MC_BLOCK_M))
            out[i, 9] = new_top
            out[i, 2] = 0.5 * new_top
    return out
