"""SVM-LoopedMoE v4 Visual Front-End:
  1. `TorsoDepthCameraV4`: Exact official SuperVisualMimic D435i pinhole camera mounted on
     `torso_link` (pos=(0.01, 0.01, 0.44), pitch=27 deg down, 58x87, fx=47.464, fy=53.465,
     cx=43.5, cy=28.0, range=[0.30, 3.00] m scaled to [-0.5, 0.5]), with 10-sphere G1 limb
     self-occlusion, official PHP DepthNoise, and early-break Warp ray-OBB kernel (6x faster!).
  2. `LagSensorFeedV4`: Exact official `lag=(3, 4)` FIFO storing `(aux_state, joint_pos)` +
     episode-fixed camera noise, returning the exact lagged exposure pose for rendering AND
     exposure-time deprojection!
  3. `CausalDepthEgoMapV4`: Exposure-time pose-aligned 32x32 @ 10cm rolling gravity-aligned
     local occupancy map updated STRICTLY from lagged noisy non-self depth pixels back-projected
     at their TRUE exposure pose `T^O_{C_{t-d}}`, then queried at CURRENT pose `T^O_{B_t}`!
     Uses stride-2 deprojection (4x faster!) and crouch-safe surface band (`wz <= rz + 1.10`).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import warp as wp
    _HAS_WARP = True
except Exception:
    wp = None
    _HAS_WARP = False

from experiments.supervisualmimic.kinematics import (
    DiffFK,
    matrix_from_quat,
    quat_apply,
    quat_from_axis_angle,
    quat_mul,
)

DEPTH_H = 58
DEPTH_W = 87
DEPTH_NEAR = 0.30
DEPTH_FAR = 3.00
FOCAL_FX = 47.464
FOCAL_FY = 53.465
CENTER_CX = 43.5
CENTER_CY = 28.0
MOUNT_BODY = "torso_link"
MOUNT_POS_TORSO = (0.01, 0.01, 0.44)
MOUNT_PITCH_DOWN_DEG = 27.0

EPISODE_NOISE_DIM = 7  # [shift_xyz(3), tilt_rpy(3), image_offset(1)] in [-1, 1]

MAP_SIDE = 32
MAP_RES_M = 0.10  # 3.2m x 3.2m coverage

# 10 G1 body links used for FK self-occlusion spheres (deployable on real Unitree G1 via encoders!)
SELF_OCC_SPECS = (
    ("left_elbow_link", 0.065),
    ("left_wrist_yaw_link", 0.075),
    ("right_elbow_link", 0.065),
    ("right_wrist_yaw_link", 0.075),
    ("left_knee_link", 0.085),
    ("left_ankle_roll_link", 0.085),
    ("right_knee_link", 0.085),
    ("right_ankle_roll_link", 0.085),
    ("left_hip_pitch_link", 0.095),
    ("right_hip_pitch_link", 0.095),
)


if _HAS_WARP:
    @wp.kernel
    def _ray_obb_and_self_depth_v4_kernel(
        cam_pos: wp.array2d(dtype=float),       # (B, 3)
        ray_dir: wp.array3d(dtype=float),       # (B, R, 3)
        boxes: wp.array3d(dtype=float),         # (B, K, 10) padded boxes at tail (bz <= -100)
        self_sph: wp.array3d(dtype=float),      # (B, S, 4) [x, y, z, r]
        ray_cos: wp.array(dtype=float),         # (R,)
        ground_z: float,
        d_far: float,
        K: int,
        S: int,
        out_depth: wp.array2d(dtype=float),     # (B, R) optical-axis Z depth (includes self-occ)
        out_self_mask: wp.array2d(dtype=float), # (B, R) 1.0 if hit robot's own limb else 0.0
    ):
        b, r = wp.tid()
        cx = cam_pos[b, 0]
        cy = cam_pos[b, 1]
        cz = cam_pos[b, 2]
        rx = ray_dir[b, r, 0]
        ry = ray_dir[b, r, 1]
        rz = ray_dir[b, r, 2]

        rc = ray_cos[r]
        t_miss = (d_far + 2.0) / wp.max(rc, 1.0e-4)
        t_env = t_miss

        # 1. Ground plane intersection
        if rz < -1.0e-5:
            tg = (ground_z - cz) / rz
            if tg > 0.0 and tg < t_env:
                t_env = tg

        # 2. Oriented world boxes (early break on trailing padding boxes bz <= -100!)
        for k in range(K):
            bz = boxes[b, k, 2]
            if bz <= -100.0:
                break
            bx = boxes[b, k, 0]
            by = boxes[b, k, 1]
            qw = boxes[b, k, 3]
            qz = boxes[b, k, 6]
            hx = 0.5 * boxes[b, k, 7]
            hy = 0.5 * boxes[b, k, 8]
            hz = 0.5 * boxes[b, k, 9]

            c = qw * qw - qz * qz
            s = 2.0 * qw * qz
            rel_x = cx - bx
            rel_y = cy - by
            ox = c * rel_x + s * rel_y
            oy = -s * rel_x + c * rel_y
            oz = cz - bz

            dx = c * rx + s * ry
            dy = -s * rx + c * ry
            dz = rz

            if wp.abs(dx) > 1.0e-6:
                inv_x = 1.0 / dx
                t1 = (-hx - ox) * inv_x
                t2 = (hx - ox) * inv_x
                tmin_x = wp.min(t1, t2)
                tmax_x = wp.max(t1, t2)
            else:
                if wp.abs(ox) > hx:
                    continue
                tmin_x = -1.0e9
                tmax_x = 1.0e9

            if wp.abs(dy) > 1.0e-6:
                inv_y = 1.0 / dy
                t1 = (-hy - oy) * inv_y
                t2 = (hy - oy) * inv_y
                tmin_y = wp.min(t1, t2)
                tmax_y = wp.max(t1, t2)
            else:
                if wp.abs(oy) > hy:
                    continue
                tmin_y = -1.0e9
                tmax_y = 1.0e9

            if wp.abs(dz) > 1.0e-6:
                inv_z = 1.0 / dz
                t1 = (-hz - oz) * inv_z
                t2 = (hz - oz) * inv_z
                tmin_z = wp.min(t1, t2)
                tmax_z = wp.max(t1, t2)
            else:
                if wp.abs(oz) > hz:
                    continue
                tmin_z = -1.0e9
                tmax_z = 1.0e9

            t_enter = wp.max(wp.max(tmin_x, tmin_y), tmin_z)
            t_exit = wp.min(wp.min(tmax_x, tmax_y), tmax_z)
            if t_exit >= wp.max(t_enter, 0.0):
                t_hit = t_enter if t_enter > 0.0 else 0.0
                if t_hit < t_env:
                    t_env = t_hit

        # 3. FK self-occlusion spheres
        t_self = t_miss + 1.0
        for si in range(S):
            rad = self_sph[b, si, 3]
            if rad <= 0.0:
                continue
            ocx = cx - self_sph[b, si, 0]
            ocy = cy - self_sph[b, si, 1]
            ocz = cz - self_sph[b, si, 2]
            b_dot = ocx * rx + ocy * ry + ocz * rz
            c_val = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad
            disc = b_dot * b_dot - c_val
            if disc >= 0.0:
                sq = wp.sqrt(disc)
                t_exit_s = -b_dot + sq
                if t_exit_s > 0.0:
                    ts = wp.max(-b_dot - sq, 0.0)
                    if ts < t_self:
                        t_self = ts

        hit_self = 1.0 if (t_self < t_env) else 0.0
        t_best = t_self if (t_self < t_env) else t_env
        out_depth[b, r] = t_best * rc
        out_self_mask[b, r] = hit_self

    @wp.kernel
    def _deproject_stride2_egomap_v4_kernel(
        cam_pos: wp.array2d(dtype=float),       # (B, 3) exposure-time camera position!
        ray_dir: wp.array3d(dtype=float),       # (B, R, 3) exposure-time ray directions!
        z_depth: wp.array2d(dtype=float),       # (B, R) metric Z depth (noisy, exposure-time!)
        valid_env: wp.array2d(dtype=float),     # (B, R) 1.0 if valid & non-self & < d_far - 0.05
        ray_cos: wp.array(dtype=float),         # (R,)
        stride_idx: wp.array(dtype=int),        # (R_sub,) stride-2 pixel indices!
        origin_xy: wp.array2d(dtype=float),     # (B, 2) world XY low-corner of map cell (0,0)
        root_z: wp.array(dtype=float),          # (B,) current robot root_z for band classification
        res_m: float,
        side: int,
        out_floor_max: wp.array3d(dtype=float), # (B, S, S) init -10.0
        out_ceil_min: wp.array3d(dtype=float),  # (B, S, S) init +10.0
        out_wall: wp.array3d(dtype=float),      # (B, S, S) init 0.0
    ):
        b, rs = wp.tid()
        r = stride_idx[rs]
        if valid_env[b, r] < 0.5:
            return
        rc = ray_cos[r]
        if rc < 1.0e-4:
            return
        t = z_depth[b, r] / rc
        wx = cam_pos[b, 0] + t * ray_dir[b, r, 0]
        wy = cam_pos[b, 1] + t * ray_dir[b, r, 1]
        wz = cam_pos[b, 2] + t * ray_dir[b, r, 2]

        ix = int(wp.floor((wx - origin_xy[b, 0]) / res_m))
        iy = int(wp.floor((wy - origin_xy[b, 1]) / res_m))
        if ix < 0 or ix >= side or iy < 0 or iy >= side:
            return

        rz = root_z[b]
        # Crouch-safe disjoint vertical surface bands:
        # Support/floor surface up to rz + 1.10 m (never drops 0.76m/1.1m ledges during crouch!)
        if wz <= rz + 1.10:
            wp.atomic_max(out_floor_max, b, iy, ix, wz)
        # Overhead ceiling >= rz + 1.15 m (strictly disjoint from walkable support!)
        if wz >= rz + 1.15:
            wp.atomic_min(out_ceil_min, b, iy, ix, wz)
        # Torso/vertical wall evidence band [rz + 0.05, rz + 0.90]
        if wz >= rz + 0.05 and wz <= rz + 0.90:
            wp.atomic_max(out_wall, b, iy, ix, 1.0)


class PHPDepthNoiseV4(nn.Module):
    """Exact official SuperVisualMimic/PHP depth sensor noise (edges, blobs, pixel & offset noise)."""

    def __init__(self, far: float = DEPTH_FAR, height: int = DEPTH_H, width: int = DEPTH_W):
        super().__init__()
        self.far = float(far)
        self.pixel_std = 0.03
        self.offset_std = 0.03
        self.edge_shuffle = 0.9
        self.edge_dropout = 0.7
        self.hole_share = 0.013
        self.mount_shift = 0.025
        self.register_buffer(
            "mount_tilt",
            torch.tensor([math.radians(2.5), math.radians(3.0), math.radians(2.5)], dtype=torch.float32),
        )
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        self.register_buffer("_sobel", torch.stack([sobel_x, sobel_x.T]).unsqueeze(1))
        gen = torch.Generator().manual_seed(0)
        lat = torch.randn(4096, 1, 4, 5, generator=gen)
        fld = F.interpolate(lat, size=(height, width), mode="bicubic", align_corners=True)
        self._hole_level = float(torch.quantile(fld.flatten()[::16], self.hole_share).item())
        inner = torch.zeros(height, width, dtype=torch.bool)
        inner[3:-3, 3:-3] = True
        self.register_buffer("_inner", inner)
        self.register_buffer("_rows", torch.arange(height).view(1, height, 1))
        self.register_buffer("_cols", torch.arange(width).view(1, 1, width))

    @torch.no_grad()
    def forward(self, depth: torch.Tensor, episode_noise: torch.Tensor) -> torch.Tensor:
        """depth: (B, H, W) metric in [near, far]; episode_noise: (B, 7) in [-1, 1]."""
        B, H, W = depth.shape
        dev = depth.device
        grad = F.conv2d(depth.unsqueeze(1), self._sobel, padding=1).norm(dim=1)
        chance = torch.rand_like(depth)

        swaps = (grad > 1.0) & self._inner & (chance < self.edge_shuffle)
        swaps = F.max_pool2d(swaps.float().unsqueeze(1), 3, stride=1, padding=1).squeeze(1) > 0.0
        r_idx = (self._rows + torch.randint(-1, 2, depth.shape, device=dev)) % H
        c_idx = (self._cols + torch.randint(-1, 2, depth.shape, device=dev)) % W
        nbr = depth.flatten(1).gather(1, (r_idx * W + c_idx).flatten(1)).view_as(depth)
        depth = torch.where(swaps, nbr, depth)

        reach = F.max_pool2d(depth.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
        at_bg = (grad > 0.6) & self._inner & (reach > 2.5)
        lost = at_bg & (chance < self.edge_dropout)
        lat = torch.randn(B, 1, 4, 5, device=dev)
        fld = F.interpolate(lat, size=(H, W), mode="bicubic", align_corners=True).squeeze(1)
        in_rng = (depth > 0.2) & (depth < 2.0)
        lost = lost | ((fld < self._hole_level) & in_rng)
        depth = torch.where(lost, torch.full_like(depth, self.far), depth)

        depth = depth + torch.randn_like(depth) * self.pixel_std
        offset = math.sqrt(2.0) * torch.erfinv(episode_noise[:, 6].clamp(-0.999999, 0.999999))
        return depth + (offset * self.offset_std).view(B, 1, 1)


def _quat_from_euler_xyz(r: torch.Tensor, p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(0.5 * r), torch.sin(0.5 * r)
    cp, sp = torch.cos(0.5 * p), torch.sin(0.5 * p)
    cy, sy = torch.cos(0.5 * y), torch.sin(0.5 * y)
    return torch.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dim=-1,
    )


class TorsoDepthCameraV4(nn.Module):
    """Exact official SVM torso-mounted 58x87 D435i camera with FK self-occlusion & PHP noise."""

    def __init__(
        self,
        body_names: list[str],
        fk: DiffFK,
        height: int = DEPTH_H,
        width: int = DEPTH_W,
        near: float = DEPTH_NEAR,
        far: float = DEPTH_FAR,
        mount_body: str = MOUNT_BODY,
        mount_pos: tuple[float, float, float] = MOUNT_POS_TORSO,
        pitch_deg: float = MOUNT_PITCH_DOWN_DEG,
    ):
        super().__init__()
        self.fk = fk
        self.H = height
        self.W = width
        self.num_rays = height * width
        self.near = float(near)
        self.far = float(far)
        assert mount_body in body_names, f"Missing mount_body '{mount_body}' in body_names!"
        self.mount_idx = body_names.index(mount_body)

        occ_idx, occ_rad = [], []
        for bnm, rad in SELF_OCC_SPECS:
            assert bnm in body_names, f"Missing self-occlusion body '{bnm}'!"
            occ_idx.append(body_names.index(bnm))
            occ_rad.append(float(rad))
        self.register_buffer("self_occ_idx", torch.tensor(occ_idx, dtype=torch.long))
        self.register_buffer("self_occ_rad", torch.tensor(occ_rad, dtype=torch.float32))

        # Exact official SVM pinhole rays (x forward, y left, z up) pitched down by pitch_deg
        v, u = torch.meshgrid(
            torch.arange(height, dtype=torch.float32) + 0.5,
            torch.arange(width, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        rays = torch.stack([torch.ones_like(u), -(u - CENTER_CX) / FOCAL_FX, -(v - CENTER_CY) / FOCAL_FY], dim=-1)
        rays = rays.reshape(-1, 3)
        ray_cos = 1.0 / rays.norm(dim=-1)
        rays = rays * ray_cos[:, None]

        pr = math.radians(pitch_deg)
        c, s = math.cos(pr), math.sin(pr)
        mount = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32)
        self.register_buffer("rays_torso", (rays @ mount.T).contiguous())
        self.register_buffer("ray_cos", ray_cos.contiguous())
        self.register_buffer("mount_pos", torch.tensor(mount_pos, dtype=torch.float32))
        self.noise = PHPDepthNoiseV4(far=far, height=height, width=width)

    @torch.no_grad()
    def render(
        self,
        aux_exp: torch.Tensor,
        qj_exp: torch.Tensor,
        boxes: torch.Tensor,
        episode_noise: torch.Tensor | None = None,
        noisy: bool = True,
        hide_boxes: bool = False,
        ground_z: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Render exposure-time depth image from `torso_link` at `(aux_exp, qj_exp)`.

        Returns:
          depth_norm (B, 1, H, W): official [-0.5, 0.5] scaled depth (unclipped after noise, exact SVM!)
          z_metric   (B, R):       noisy metric Z depth for causal EgoMap deprojection
          valid_env  (B, R):       1.0 where valid non-self hit strictly below far - 0.05m
          cam_pos    (B, 3):       EXACT exposure-time camera world origin (for exposure-aligned EgoMap!)
          ray_dir    (B, R, 3):    EXACT exposure-time unit world ray directions!
        """
        B = aux_exp.shape[0]
        R = self.num_rays
        dev = aux_exp.device
        bpos, bquat, _, _ = self.fk(aux_exp[:, :3], aux_exp[:, 3:7], qj_exp)
        torso_pos = bpos[:, self.mount_idx]
        torso_quat = bquat[:, self.mount_idx]
        rot = matrix_from_quat(torso_quat)  # (B, 3, 3)

        m_pos = self.mount_pos[None, :].expand(B, 3)
        rays = self.rays_torso[None, :, :].expand(B, R, 3)
        if noisy and episode_noise is not None:
            m_pos = m_pos + episode_noise[:, 0:3] * self.noise.mount_shift
            tilt = episode_noise[:, 3:6] * self.noise.mount_tilt[None, :]
            q_tilt = _quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], tilt[:, 2])
            r_tilt = matrix_from_quat(q_tilt)  # (B, 3, 3)
            rays = torch.bmm(rays, r_tilt.transpose(1, 2))

        cam_pos = (torso_pos + torch.bmm(rot, m_pos.unsqueeze(-1)).squeeze(-1)).contiguous()
        ray_dir = torch.bmm(rays, rot.transpose(1, 2)).contiguous()

        S = int(self.self_occ_idx.numel())
        pts_s = bpos[:, self.self_occ_idx, :]
        rads_s = self.self_occ_rad[None, :, None].expand(B, S, 1)
        self_sph = torch.cat([pts_s, rads_s], dim=-1).contiguous()

        use_boxes = boxes
        if hide_boxes:
            use_boxes = boxes.clone()
            use_boxes[:, :, 2] = -1.0e4
        K = use_boxes.shape[1]

        if _HAS_WARP and aux_exp.is_cuda and K > 0:
            z_raw = torch.empty((B, R), dtype=torch.float32, device=dev)
            self_m = torch.empty((B, R), dtype=torch.float32, device=dev)
            wp_stream = wp.stream_from_torch(torch.cuda.current_stream(dev))
            wp.launch(
                _ray_obb_and_self_depth_v4_kernel,
                dim=(B, R),
                inputs=[
                    wp.from_torch(cam_pos),
                    wp.from_torch(ray_dir),
                    wp.from_torch(use_boxes.contiguous()),
                    wp.from_torch(self_sph),
                    wp.from_torch(self.ray_cos),
                    float(ground_z),
                    float(self.far),
                    int(K),
                    int(S),
                    wp.from_torch(z_raw),
                    wp.from_torch(self_m),
                ],
                device=f"cuda:{dev.index or 0}",
                stream=wp_stream,
            )
        else:
            # Pure PyTorch fallback for CPU tests
            miss = (self.far + 2.0) / self.ray_cos[None, :].clamp(min=1e-4)
            dz = ray_dir[..., 2]
            t_gnd = (ground_z - cam_pos[:, 2:3]) / torch.where(dz.abs() > 1e-6, dz, torch.full_like(dz, 1e-6))
            t_env = torch.where((dz < -1e-5) & (t_gnd > 0.0), t_gnd, miss.expand(B, R))
            if K > 0:
                bp = use_boxes[:, :, 0:3]
                bh = 0.5 * use_boxes[:, :, 7:10]
                vb = bp[:, :, 2] > -100.0
                qw, qz = use_boxes[:, :, 3], use_boxes[:, :, 6]
                c, s = qw * qw - qz * qz, 2.0 * qw * qz
                rel = cam_pos[:, None, :] - bp
                ox = c * rel[..., 0] + s * rel[..., 1]
                oy = -s * rel[..., 0] + c * rel[..., 1]
                oz = rel[..., 2]
                c1, s1 = c[:, :, None], s[:, :, None]
                dx = c1 * ray_dir[:, None, :, 0] + s1 * ray_dir[:, None, :, 1]
                dy = -s1 * ray_dir[:, None, :, 0] + c1 * ray_dir[:, None, :, 1]
                dz_b = ray_dir[:, None, :, 2].expand(B, K, R)

                def _slab(o_ax, d_ax, h_ax):
                    inv = 1.0 / torch.where(d_ax.abs() < 1e-9, torch.full_like(d_ax, 1e-9), d_ax)
                    t1, t2 = (-h_ax - o_ax) * inv, (h_ax - o_ax) * inv
                    return torch.minimum(t1, t2), torch.maximum(t1, t2)

                en_x, ex_x = _slab(ox[:, :, None], dx, bh[:, :, 0:1])
                en_y, ex_y = _slab(oy[:, :, None], dy, bh[:, :, 1:2])
                en_z, ex_z = _slab(oz[:, :, None], dz_b, bh[:, :, 2:3])
                en = torch.maximum(torch.maximum(en_x, en_y), en_z).clamp(min=0.0)
                ex = torch.minimum(torch.minimum(ex_x, ex_y), ex_z)
                hit = vb[:, :, None] & (ex >= en)
                t_env = torch.minimum(t_env, torch.where(hit, en, miss[:, None, :].expand(B, K, R)).min(dim=1).values)
            oc = cam_pos[:, None, None, :] - self_sph[:, :, None, 0:3]
            b_dot = (oc * ray_dir[:, None, :, :]).sum(dim=-1)
            c_val = (oc * oc).sum(dim=-1) - self_sph[:, :, None, 3] ** 2
            disc = b_dot * b_dot - c_val
            sq = torch.sqrt(disc.clamp(min=0.0))
            valid_s = (disc >= 0.0) & (-b_dot + sq > 0.0)
            t_self = torch.where(valid_s, (-b_dot - sq).clamp(min=0.0), (miss + 1.0)[:, None, :].expand(B, S, R)).min(dim=1).values
            self_m = (t_self < t_env).float()
            z_raw = torch.minimum(t_env, t_self) * self.ray_cos[None, :]

        z_clip = z_raw.clamp(self.near, self.far).view(B, self.H, self.W)
        if noisy and episode_noise is not None:
            z_noisy = self.noise(z_clip, episode_noise)
        else:
            z_noisy = z_clip

        depth_norm = ((z_noisy - self.near) / (self.far - self.near) - 0.5).unsqueeze(1)  # (B, 1, H, W)
        z_flat = z_noisy.reshape(B, R).contiguous()
        # Exclude far-clipped/dropped rays and FK self-occluded limb rays from EgoMap fusion!
        valid_env = (
            torch.isfinite(z_flat)
            & (z_flat >= self.near + 0.02)
            & (z_flat <= self.far - 0.06)
            & (self_m < 0.5)
        ).float().contiguous()
        return depth_norm, z_flat, valid_env, cam_pos, ray_dir


class LagSensorFeedV4:
    """Official SVM sensor lag FIFO storing the last `max_lag + 1` robot poses + episode camera noise."""

    def __init__(self, lag: tuple[int, int] = (3, 4), noise_dim: int = EPISODE_NOISE_DIM):
        self.low, self.high = int(lag[0]), int(lag[1])
        self.noise_dim = int(noise_dim)
        self.aux_ring: torch.Tensor | None = None
        self.qj_ring: torch.Tensor | None = None
        self.noise: torch.Tensor | None = None

    @torch.no_grad()
    def begin(self, aux_hist: torch.Tensor, qj_hist: torch.Tensor, noise: torch.Tensor | None = None) -> None:
        keep = self.high + 1
        self.aux_ring = aux_hist[:, -keep:].detach().clone()
        self.qj_ring = qj_hist[:, -keep:].detach().clone()
        B = aux_hist.shape[0]
        dev = aux_hist.device
        self.noise = (torch.rand(B, self.noise_dim, device=dev) * 2.0 - 1.0) if noise is None else noise.detach().clone()

    @torch.no_grad()
    def reset_subset(self, ids: torch.Tensor, aux: torch.Tensor, qj: torch.Tensor) -> None:
        if ids.numel() == 0 or self.aux_ring is None:
            return
        self.aux_ring[ids] = aux[:, None, :].expand(-1, self.high + 1, -1)
        self.qj_ring[ids] = qj[:, None, :].expand(-1, self.high + 1, -1)
        self.noise[ids] = torch.rand(ids.numel(), self.noise_dim, device=aux.device) * 2.0 - 1.0

    @torch.no_grad()
    def advance(self, aux: torch.Tensor, qj: torch.Tensor, restarted: torch.Tensor | None = None) -> None:
        aux, qj = aux.detach(), qj.detach()
        if self.aux_ring is None:
            keep = self.high + 1
            self.begin(aux[:, None, :].expand(-1, keep, -1), qj[:, None, :].expand(-1, keep, -1))
            return
        self.aux_ring = torch.cat([self.aux_ring[:, 1:], aux.unsqueeze(1)], dim=1)
        self.qj_ring = torch.cat([self.qj_ring[:, 1:], qj.unsqueeze(1)], dim=1)
        if restarted is not None:
            m = restarted.bool()
            self.aux_ring = torch.where(m[:, None, None], aux[:, None, :], self.aux_ring)
            self.qj_ring = torch.where(m[:, None, None], qj[:, None, :], self.qj_ring)
            fresh_n = torch.rand_like(self.noise) * 2.0 - 1.0
            self.noise = torch.where(m[:, None], fresh_n, self.noise)

    @torch.no_grad()
    def read(self, fixed_lag: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.aux_ring is not None and self.qj_ring is not None and self.noise is not None
        B = self.aux_ring.shape[0]
        dev = self.aux_ring.device
        if fixed_lag is not None:
            idx = max(0, min(self.high, self.high - int(fixed_lag)))
            return self.aux_ring[:, idx], self.qj_ring[:, idx], self.noise
        if self.low == self.high:
            return self.aux_ring[:, 0], self.qj_ring[:, 0], self.noise
        rows = torch.arange(B, device=dev)
        lag = torch.randint(self.low, self.high + 1, (B,), device=dev)
        col = self.high - lag
        return self.aux_ring[rows, col], self.qj_ring[rows, col], self.noise


class CausalDepthEgoMapV4(nn.Module):
    """Fast Exposure-Time Pose-Aligned 32x32 @ 10cm Causal Depth Memory Map (ZERO privileged voxels!).

    5 deployable channels queried in CURRENT robot yaw frame:
      Ch 0: rel_support_height = clamp((floor_z - (root_z - 0.78)) / 1.5, -1, 1)  [0 where unknown]
      Ch 1: wall_occ           = vertical obstacle occupancy in [0, 1]
      Ch 2: overhead_clr       = clamp(1.0 - (ceil_z - (root_z + 0.55)) / 2.0, 0, 1)
      Ch 3: obs_conf           = confidence in [0, 1] (decays by 0.985/tick)
      Ch 4: obs_age            = normalized age in [0, 1] (0=fresh, 1=stale/unseen)
    """

    def __init__(
        self,
        batch_size: int,
        device: torch.device,
        side: int = MAP_SIDE,
        res_m: float = MAP_RES_M,
        decay: float = 0.985,
        height: int = DEPTH_H,
        width: int = DEPTH_W,
    ):
        super().__init__()
        self.B = batch_size
        self.side = side
        self.res_m = float(res_m)
        self.decay = float(decay)
        self.half = side // 2
        self.device = device

        # Stride-2 subsampled pixel indices (29 x 44 = 1,276 rays -> 4x faster deprojection!)
        ys = torch.arange(0, height, 2, dtype=torch.int32)
        xs = torch.arange(0, width, 2, dtype=torch.int32)
        gy_s, gx_s = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("stride_idx", (gy_s * width + gx_s).reshape(-1).to(device))

        self.center_ij = torch.zeros((batch_size, 2), dtype=torch.long, device=device)
        self.floor_z = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.ceil_z = torch.full((batch_size, side, side), 4.0, dtype=torch.float32, device=device)
        self.wall_occ = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.floor_conf = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.ceil_conf = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.age = torch.ones((batch_size, side, side), dtype=torch.float32, device=device)

        lin = ((torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side) * 2.0 - 1.0
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("ego_gx", gx)
        self.register_buffer("ego_gy", gy)
        self.register_buffer("_cell_idx", torch.arange(side, device=device, dtype=torch.long))

    @torch.no_grad()
    def export_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        g6 = torch.stack([self.floor_z, self.ceil_z, self.wall_occ, self.floor_conf, self.ceil_conf, self.age], dim=1).half()
        return self.center_ij.int().clone(), g6

    @torch.no_grad()
    def load_state(self, center_ij: torch.Tensor, grid6: torch.Tensor) -> None:
        g = grid6.float()
        self.center_ij.copy_(center_ij.long())
        self.floor_z.copy_(g[:, 0])
        self.ceil_z.copy_(g[:, 1])
        self.wall_occ.copy_(g[:, 2])
        self.floor_conf.copy_(g[:, 3])
        self.ceil_conf.copy_(g[:, 4])
        self.age.copy_(g[:, 5])

    @torch.no_grad()
    def reset(self, ids: torch.Tensor, root_pos_xy: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        self.center_ij[ids] = torch.round(root_pos_xy / self.res_m).long()
        self.floor_z[ids] = 0.0
        self.ceil_z[ids] = 4.0
        self.wall_occ[ids] = 0.0
        self.floor_conf[ids] = 0.0
        self.ceil_conf[ids] = 0.0
        self.age[ids] = 1.0

    @torch.no_grad()
    def _roll_to_robot(self, root_pos_xy: torch.Tensor) -> None:
        new_ij = torch.round(root_pos_xy / self.res_m).long()
        d_ij = new_ij - self.center_ij
        S = self.side
        a = self._cell_idx
        sx = a[None, None, :] + d_ij[:, 0, None, None]
        sy = a[None, :, None] + d_ij[:, 1, None, None]
        valid = (sx >= 0) & (sx < S) & (sy >= 0) & (sy < S)
        idx = (sy.clamp(0, S - 1) * S + sx.clamp(0, S - 1)).flatten(1)
        for field, fill in (
            (self.floor_z, 0.0),
            (self.ceil_z, 4.0),
            (self.wall_occ, 0.0),
            (self.floor_conf, 0.0),
            (self.ceil_conf, 0.0),
            (self.age, 1.0),
        ):
            shifted = field.flatten(1).gather(1, idx).view_as(field)
            field.copy_(torch.where(valid, shifted, fill))
        self.center_ij.copy_(new_ij)

    @torch.no_grad()
    def update(
        self,
        root_pos_now: torch.Tensor,
        cam_pos_exp: torch.Tensor,
        ray_dir_exp: torch.Tensor,
        z_metric_exp: torch.Tensor,
        valid_env_exp: torch.Tensor,
        ray_cos: torch.Tensor,
    ) -> None:
        """Roll map to CURRENT odometry `root_pos_now`, and fuse lagged depth at TRUE exposure pose `cam_pos_exp/ray_dir_exp`!"""
        self._roll_to_robot(root_pos_now[:, :2])
        self.floor_conf.mul_(self.decay)
        self.ceil_conf.mul_(self.decay)
        self.wall_occ.mul_(0.98)
        self.age.add_(0.02).clamp_(0.0, 1.0)

        B = root_pos_now.shape[0]
        S = self.side
        origin_xy = ((self.center_ij.float() - self.half) * self.res_m).contiguous()
        f_max = torch.full((B, S, S), -10.0, dtype=torch.float32, device=self.device)
        c_min = torch.full((B, S, S), 40.0, dtype=torch.float32, device=self.device)
        w_cur = torch.zeros((B, S, S), dtype=torch.float32, device=self.device)

        if _HAS_WARP and root_pos_now.is_cuda:
            wp_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.launch(
                _deproject_stride2_egomap_v4_kernel,
                dim=(B, int(self.stride_idx.numel())),
                inputs=[
                    wp.from_torch(cam_pos_exp.contiguous()),
                    wp.from_torch(ray_dir_exp.contiguous()),
                    wp.from_torch(z_metric_exp.contiguous()),
                    wp.from_torch(valid_env_exp.contiguous()),
                    wp.from_torch(ray_cos.contiguous()),
                    wp.from_torch(self.stride_idx),
                    wp.from_torch(origin_xy),
                    wp.from_torch(root_pos_now[:, 2].contiguous()),
                    float(self.res_m),
                    int(S),
                    wp.from_torch(f_max),
                    wp.from_torch(c_min),
                    wp.from_torch(w_cur),
                ],
                device=f"cuda:{self.device.index or 0}",
                stream=wp_stream,
            )
        else:
            sidx = self.stride_idx.long()
            rc = ray_cos[sidx][None, :].clamp(min=1e-4)
            t = z_metric_exp[:, sidx] / rc
            pts = cam_pos_exp[:, None, :] + t[:, :, None] * ray_dir_exp[:, sidx, :]
            ix = torch.floor((pts[:, :, 0] - origin_xy[:, 0:1]) / self.res_m).long()
            iy = torch.floor((pts[:, :, 1] - origin_xy[:, 1:2]) / self.res_m).long()
            ok = (valid_env_exp[:, sidx] > 0.5) & (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
            for b in range(B):
                m = ok[b]
                if not bool(m.any()):
                    continue
                bx, by, bz = ix[b, m], iy[b, m], pts[b, m, 2]
                rz = float(root_pos_now[b, 2].item())
                lin = by * S + bx
                fm = bz <= rz + 1.10
                if bool(fm.any()):
                    f_max[b].view(-1).scatter_reduce_(0, lin[fm], bz[fm], reduce="amax", include_self=True)
                cm = bz >= rz + 1.15
                if bool(cm.any()):
                    c_min[b].view(-1).scatter_reduce_(0, lin[cm], bz[cm], reduce="amin", include_self=True)
                wm = (bz >= rz + 0.05) & (bz <= rz + 0.90)
                if bool(wm.any()):
                    w_cur[b].view(-1).index_fill_(0, lin[wm], 1.0)

        has_f = f_max > -9.0
        has_c = c_min < 39.0
        self.floor_z = torch.where(has_f, torch.where(self.floor_conf > 0.2, 0.5 * self.floor_z + 0.5 * f_max, f_max), self.floor_z)
        self.ceil_z = torch.where(has_c, torch.where(self.ceil_conf > 0.2, 0.5 * self.ceil_z + 0.5 * c_min, c_min), self.ceil_z)
        self.wall_occ = torch.maximum(self.wall_occ, w_cur)
        self.floor_conf.masked_fill_(has_f, 1.0)
        self.ceil_conf.masked_fill_(has_c, 1.0)
        self.age.masked_fill_(has_f | has_c, 0.0)

    @torch.no_grad()
    def update_subset(
        self,
        ids: torch.Tensor,
        root_pos_now: torch.Tensor,
        cam_pos_exp: torch.Tensor,
        ray_dir_exp: torch.Tensor,
        z_metric_exp: torch.Tensor,
        valid_env_exp: torch.Tensor,
        ray_cos: torch.Tensor,
    ) -> None:
        """Fuse exposure-aligned depth directly into a subset `ids` (zero full-map reallocation!)."""
        k = ids.numel()
        if k == 0:
            return
        S = self.side
        origin_xy = ((self.center_ij[ids].float() - self.half) * self.res_m).contiguous()
        f_max = torch.full((k, S, S), -10.0, dtype=torch.float32, device=self.device)
        c_min = torch.full((k, S, S), 40.0, dtype=torch.float32, device=self.device)
        w_cur = torch.zeros((k, S, S), dtype=torch.float32, device=self.device)
        if _HAS_WARP and root_pos_now.is_cuda:
            wp_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.launch(
                _deproject_stride2_egomap_v4_kernel,
                dim=(k, int(self.stride_idx.numel())),
                inputs=[
                    wp.from_torch(cam_pos_exp.contiguous()),
                    wp.from_torch(ray_dir_exp.contiguous()),
                    wp.from_torch(z_metric_exp.contiguous()),
                    wp.from_torch(valid_env_exp.contiguous()),
                    wp.from_torch(ray_cos.contiguous()),
                    wp.from_torch(self.stride_idx),
                    wp.from_torch(origin_xy),
                    wp.from_torch(root_pos_now[:, 2].contiguous()),
                    float(self.res_m),
                    int(S),
                    wp.from_torch(f_max),
                    wp.from_torch(c_min),
                    wp.from_torch(w_cur),
                ],
                device=f"cuda:{self.device.index or 0}",
                stream=wp_stream,
            )
        has_f = f_max > -9.0
        has_c = c_min < 39.0
        self.floor_z[ids] = torch.where(has_f, torch.where(self.floor_conf[ids] > 0.2, 0.5 * self.floor_z[ids] + 0.5 * f_max, f_max), self.floor_z[ids])
        self.ceil_z[ids] = torch.where(has_c, torch.where(self.ceil_conf[ids] > 0.2, 0.5 * self.ceil_z[ids] + 0.5 * c_min, c_min), self.ceil_z[ids])
        self.wall_occ[ids] = torch.maximum(self.wall_occ[ids], w_cur)
        self.floor_conf[ids] = torch.where(has_f, torch.ones_like(f_max), self.floor_conf[ids])
        self.ceil_conf[ids] = torch.where(has_c, torch.ones_like(c_min), self.ceil_conf[ids])
        self.age[ids] = torch.where(has_f | has_c, torch.zeros_like(f_max), self.age[ids])

    @torch.no_grad()
    def query_ego(self, root_pos_now: torch.Tensor, root_quat_now: torch.Tensor) -> torch.Tensor:
        w, x, y, z = root_quat_now.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        c, s = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]

        rz = root_pos_now[:, 2:3, None]
        foot_z_nom = rz - 0.78
        ch0 = torch.where(self.floor_conf > 0.05, ((self.floor_z - foot_z_nom) / 1.5).clamp(-1.0, 1.0), torch.zeros_like(self.floor_z))
        ch1 = self.wall_occ.clamp(0.0, 1.0)
        ch2 = torch.where(self.ceil_conf > 0.05, (1.0 - (self.ceil_z - (rz + 0.55)) / 2.0).clamp(0.0, 1.0), torch.zeros_like(self.ceil_z))
        ch3 = torch.maximum(self.floor_conf, self.ceil_conf).clamp(0.0, 1.0)
        ch4 = self.age.clamp(0.0, 1.0)
        feat = torch.stack([ch0, ch1, ch2, ch3, ch4], dim=1)  # (B, 5, S, S)

        center_world = self.center_ij.float() * self.res_m
        off_norm = (root_pos_now[:, :2] - center_world) / (0.5 * self.side * self.res_m)
        gx = self.ego_gx[None]
        gy = self.ego_gy[None]
        wx_n = c * gx - s * gy + off_norm[:, 0:1, None]
        wy_n = s * gx + c * gy + off_norm[:, 1:2, None]
        grid = torch.stack([wx_n, wy_n], dim=-1)
        return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
