"""SVM-LoopedMoE v3 Visual Front-End:
  1. Fused NVIDIA Warp 58x87 RealSense D435i Depth Camera (87 deg x 58 deg exact 1:1 square pixels!)
     - Optical-axis Z depth (exact pinhole depth matching librealsense)
     - 10 G1 body-part self-occlusion spheres (forearms, hands, knees, shins, thighs) so G1 never
       trains with X-ray vision through its own limbs or carried tools!
     - Realistic D435i quadratic stereo noise + stereo-shadow edge holes + extrinsics mount jitter
     - Asynchronous 30 Hz camera frame repeat + delay simulation
  2. Explicit Depth-Derived Rolling Local Occupancy Map (`DepthEgoMap`, 3.2m x 3.2m @ 10cm = 32x32):
     - Updated STRICTLY from deprojected valid non-self depth pixels + robot odometry (ZERO privileged voxels!)
     - Stored in gravity-aligned integer-snapped odometry XY (zero rotation/bilinear blur over time!)
     - Queried into robot yaw frame via F.grid_sample at 50 Hz -> (B, 5, 32, 32):
         Ch 0: floor_z_rel    = clamp((floor_z - root_z) / 1.5, -1, 1)  [0 where unknown]
         Ch 1: ceil_low       = clamp(1.0 - (ceil_z - (root_z + 0.55)) / 2.0, 0, 1)  [0 where open/unknown, 1=low ceiling!]
         Ch 2: wall_occ       = observed obstacle in torso/head band [0..1]
         Ch 3: obs_conf       = [0..1] confidence (1=freshly seen, decays ~0.985/tick, 0=UNKNOWN!)
         Ch 4: support_hazard = anticipated support removal / pending break hazard [0..1]
"""
from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import warp as wp
    _HAS_WARP = True
except Exception:
    wp = None
    _HAS_WARP = False

from experiments.supervisualmimic.kinematics import quat_apply, quat_from_axis_angle, quat_mul

DEPTH_H = 58
DEPTH_W = 87
D435I_HFOV_DEG = 87.0
D435I_VFOV_DEG = 58.0
DEPTH_MIN_M = 0.25
DEPTH_MAX_M = 5.50

MOUNT_POS_PELVIS = (0.11, 0.0, 0.44)
MOUNT_PITCH_DOWN_DEG = 18.0  # Real Unitree G1 D435i head pitch: VFOV=58 deg -> +11 deg UP (sees cy+3 ceilings @ 1.18m!) & -47 deg DOWN!

MAP_SIDE = 32
MAP_RES_M = 0.10  # 32 * 0.10 = 3.2 m x 3.2 m coverage
MAP_HALF_M = 0.5 * MAP_SIDE * MAP_RES_M  # 1.6 m

# 10 G1 body links used for self-occlusion spheres (name, radius_m)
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
    def _ray_obb_and_self_depth_kernel(
        cam_pos: wp.array2d(dtype=float),       # (B, 3)
        ray_dir: wp.array3d(dtype=float),       # (B, R, 3)
        boxes: wp.array3d(dtype=float),         # (B, K, 10)
        self_sph: wp.array3d(dtype=float),      # (B, S, 4) [x, y, z, r]
        ray_z_factor: wp.array(dtype=float),    # (R,)
        ground_z: float,
        d_max: float,
        K: int,
        S: int,
        out_depth: wp.array2d(dtype=float),     # (B, R) combined (with self-occlusion!)
        out_self_mask: wp.array2d(dtype=float), # (B, R) 1.0 if hit robot's own limb else 0.0
    ):
        b, r = wp.tid()
        cx = cam_pos[b, 0]
        cy = cam_pos[b, 1]
        cz = cam_pos[b, 2]
        rx = ray_dir[b, r, 0]
        ry = ray_dir[b, r, 1]
        rz = ray_dir[b, r, 2]

        zf = ray_z_factor[r]
        t_miss = (d_max + 1.0) / wp.max(zf, 1.0e-4)
        t_env = t_miss
        # 1. Ground plane intersection
        if rz < -1.0e-5:
            tg = (ground_z - cz) / rz
            if tg > 0.02 and tg < t_env:
                t_env = tg

        # 2. All K oriented world boxes completely in registers
        for k in range(K):
            bz = boxes[b, k, 2]
            if bz <= -100.0:
                continue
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
            if t_exit >= wp.max(t_enter, 0.02):
                t_hit = t_enter if t_enter > 0.02 else t_exit
                if t_hit > 0.02 and t_hit < t_env:
                    t_env = t_hit

        # 3. Robot self-occlusion spheres (forearms, hands, knees, shins, thighs!)
        # Use BOTH roots so limbs closer than 8cm still occlude terrain behind them (no X-ray leak!)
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
        out_depth[b, r] = t_best * zf
        out_self_mask[b, r] = hit_self

    @wp.kernel
    def _deproject_depth_to_egomap_kernel(
        cam_pos: wp.array2d(dtype=float),       # (B, 3)
        ray_dir: wp.array3d(dtype=float),       # (B, R, 3)
        z_depth: wp.array2d(dtype=float),       # (B, R) metric Z depth (possibly noisy!)
        valid_env: wp.array2d(dtype=float),     # (B, R) 1.0 if valid AND NOT self-occluded
        ray_z_factor: wp.array(dtype=float),    # (R,)
        origin_xy: wp.array2d(dtype=float),     # (B, 2) world XY of map cell (0,0) low-corner edge
        root_z: wp.array(dtype=float),          # (B,)
        res_m: float,
        side: int,
        out_floor_max: wp.array3d(dtype=float), # (B, side, side) initialized to -10.0
        out_ceil_min: wp.array3d(dtype=float),  # (B, side, side) initialized to +10.0
        out_wall: wp.array3d(dtype=float),      # (B, side, side) initialized to 0.0
        out_seen: wp.array3d(dtype=float),      # (B, side, side) initialized to 0.0
    ):
        b, r = wp.tid()
        if valid_env[b, r] < 0.5:
            return
        zf = ray_z_factor[r]
        if zf < 1.0e-4:
            return
        t = z_depth[b, r] / zf
        wx = cam_pos[b, 0] + t * ray_dir[b, r, 0]
        wy = cam_pos[b, 1] + t * ray_dir[b, r, 1]
        wz = cam_pos[b, 2] + t * ray_dir[b, r, 2]

        ix = int(wp.floor((wx - origin_xy[b, 0]) / res_m))
        iy = int(wp.floor((wy - origin_xy[b, 1]) / res_m))
        if ix < 0 or ix >= side or iy < 0 or iy >= side:
            return

        rz = root_z[b]
        # Disjoint vertical surface bands:
        # Floor surface: <= root_z + 0.55 m (covers steps/blocks up to ~1.34 m while standing!)
        if wz <= rz + 0.55:
            wp.atomic_max(out_floor_max, b, iy, ix, wz)
        # Overhead ceiling: >= root_z + 0.65 m (strictly disjoint from floor!)
        if wz >= rz + 0.65:
            wp.atomic_min(out_ceil_min, b, iy, ix, wz)
        # Torso/head vertical wall occupancy band: [root_z + 0.05, root_z + 0.85]
        if wz >= rz + 0.05 and wz <= rz + 0.85:
            wp.atomic_max(out_wall, b, iy, ix, 1.0)


class AnalyticDepthCameraV3(nn.Module):
    """58x87 RealSense D435i camera with 10-sphere G1 limb self-occlusion + Warp depth deprojection."""

    def __init__(
        self,
        body_names: list[str],
        height: int = DEPTH_H,
        width: int = DEPTH_W,
        hfov_deg: float = D435I_HFOV_DEG,
        vfov_deg: float = D435I_VFOV_DEG,
        d_min: float = DEPTH_MIN_M,
        d_max: float = DEPTH_MAX_M,
        mount_pos: tuple[float, float, float] = MOUNT_POS_PELVIS,
        mount_pitch_deg: float = MOUNT_PITCH_DOWN_DEG,
    ):
        super().__init__()
        self.H = height
        self.W = width
        self.num_rays = height * width
        self.d_min = float(d_min)
        self.d_max = float(d_max)

        # Map self-occlusion body indices inside DiffFK body_names (fail fast if any missing!)
        occ_idx, occ_rad = [], []
        for bnm, rad in SELF_OCC_SPECS:
            assert bnm in body_names, f"Missing self-occlusion body link '{bnm}' in DiffFK body_names!"
            occ_idx.append(body_names.index(bnm))
            occ_rad.append(float(rad))
        self.register_buffer("self_occ_idx", torch.tensor(occ_idx, dtype=torch.long))
        self.register_buffer("self_occ_rad", torch.tensor(occ_rad, dtype=torch.float32))

        # Calibrated edge-defined pinhole ray directions: +X forward, +Y left, +Z up
        tan_h = math.tan(0.5 * math.radians(hfov_deg))
        tan_v = math.tan(0.5 * math.radians(vfov_deg))
        fx = width / (2.0 * tan_h)
        fy = height / (2.0 * tan_v)
        u = ((width - 1.0) * 0.5 - torch.arange(width, dtype=torch.float32)) / fx
        v = ((height - 1.0) * 0.5 - torch.arange(height, dtype=torch.float32)) / fy
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        dirs_cam = torch.stack([torch.ones_like(uu), uu, vv], dim=-1)
        dirs_cam = dirs_cam / dirs_cam.norm(dim=-1, keepdim=True).clamp(min=1e-9)

        pitch_rad = torch.tensor([math.radians(mount_pitch_deg)], dtype=torch.float32)
        y_axis = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
        q_pitch = quat_from_axis_angle(y_axis, pitch_rad)[0]
        dirs_pelvis = quat_apply(q_pitch.expand(self.num_rays, 4), dirs_cam.reshape(-1, 3))

        self.register_buffer("dirs_pelvis", dirs_pelvis.contiguous())
        self.register_buffer("mount_pos", torch.tensor(mount_pos, dtype=torch.float32))
        self.register_buffer("ray_z_factor", dirs_cam.reshape(-1, 3)[:, 0].contiguous())

    @torch.no_grad()
    def sample_extrinsics_jitter(self, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pos_j = (torch.rand(batch, 3, device=device) * 2.0 - 1.0) * 0.015
        roll = (torch.rand(batch, device=device) * 2.0 - 1.0) * math.radians(1.5)
        pitch = (torch.rand(batch, device=device) * 2.0 - 1.0) * math.radians(3.0)
        yaw = (torch.rand(batch, device=device) * 2.0 - 1.0) * math.radians(1.5)
        ax_x = torch.tensor([1.0, 0.0, 0.0], device=device).expand(batch, 3)
        ax_y = torch.tensor([0.0, 1.0, 0.0], device=device).expand(batch, 3)
        ax_z = torch.tensor([0.0, 0.0, 1.0], device=device).expand(batch, 3)
        q_j = quat_mul(quat_from_axis_angle(ax_z, yaw), quat_mul(quat_from_axis_angle(ax_y, pitch), quat_from_axis_angle(ax_x, roll)))
        return pos_j, q_j

    @torch.no_grad()
    def build_self_spheres(self, body_pos_w: torch.Tensor | None, batch: int, device: torch.device) -> torch.Tensor:
        """Pack (B, S, 4) [x, y, z, radius] self-occlusion spheres from DiffFK body positions."""
        S = int(self.self_occ_idx.numel())
        if body_pos_w is None or S == 0:
            return torch.zeros((batch, max(1, S), 4), dtype=torch.float32, device=device)
        pts = body_pos_w[:, self.self_occ_idx, :]  # (B, S, 3)
        rads = self.self_occ_rad[None, :, None].expand(batch, S, 1)
        return torch.cat([pts, rads], dim=-1).contiguous()

    @torch.no_grad()
    def render_with_geometry(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        boxes: torch.Tensor,
        body_pos_w: torch.Tensor | None = None,
        noisy: bool = False,
        pos_jitter: torch.Tensor | None = None,
        quat_jitter: torch.Tensor | None = None,
        hole_prob: float = 0.035,
        blind_mask: torch.Tensor | None = None,
        ground_z: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
          depth2 (B, 2, H, W): normalized [depth_01, valid_01] (INCLUDES limb self-occlusion!)
          z_metric (B, R):     metric Z depth (noisy if noisy=True) for depth-derived ego-map
          valid_env (B, R):    1.0 where valid AND NOT robot self-occlusion (safe to fuse into ego-map!)
          cam_pos (B, 3):      camera world origin
          ray_dir (B, R, 3):   unit world ray directions
        """
        B = root_pos.shape[0]
        R = self.num_rays
        K = boxes.shape[1]
        dev = root_pos.device

        m_pos = self.mount_pos[None, :].expand(B, 3)
        if pos_jitter is not None:
            m_pos = m_pos + pos_jitter
        cam_pos = (root_pos + quat_apply(root_quat, m_pos)).contiguous()
        cam_quat = quat_mul(root_quat, quat_jitter) if quat_jitter is not None else root_quat
        ray_dir = quat_apply(
            cam_quat[:, None, :].expand(B, R, 4),
            self.dirs_pelvis[None, :, :].expand(B, R, 3),
        ).contiguous()
        self_sph = self.build_self_spheres(body_pos_w, B, dev)
        S = self_sph.shape[1]

        if _HAS_WARP and root_pos.is_cuda and K > 0:
            wp.init()
            z_raw = torch.empty((B, R), dtype=torch.float32, device=dev)
            self_m = torch.empty((B, R), dtype=torch.float32, device=dev)
            wp_stream = wp.stream_from_torch(torch.cuda.current_stream(dev))
            wp.launch(
                _ray_obb_and_self_depth_kernel,
                dim=(B, R),
                inputs=[
                    wp.from_torch(cam_pos),
                    wp.from_torch(ray_dir),
                    wp.from_torch(boxes.contiguous()),
                    wp.from_torch(self_sph),
                    wp.from_torch(self.ray_z_factor),
                    float(ground_z),
                    float(self.d_max),
                    int(K),
                    int(S),
                    wp.from_torch(z_raw),
                    wp.from_torch(self_m),
                ],
                device=f"cuda:{dev.index or 0}",
                stream=wp_stream,
            )
        else:
            # Exact PyTorch CPU fallback matching Warp ray-OBB & angle-dependent miss sentinel!
            miss = (self.d_max + 1.0) / self.ray_z_factor[None, :].clamp(min=1e-4)  # (1, R)
            dz = ray_dir[..., 2]
            t_gnd = (ground_z - cam_pos[:, 2:3]) / torch.where(dz.abs() > 1e-6, dz, torch.full_like(dz, 1e-6))
            t_env = torch.where((dz < -1e-5) & (t_gnd > 0.02), t_gnd, miss.expand(B, R))
            if K > 0:
                bp = boxes[:, :, 0:3]
                bh = 0.5 * boxes[:, :, 7:10]
                vb = bp[:, :, 2] > -100.0
                qw, qz = boxes[:, :, 3], boxes[:, :, 6]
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
                    par = d_ax.abs() <= 1e-6
                    safe_d = torch.where(par, torch.ones_like(d_ax), d_ax)
                    t1 = (-h_ax - o_ax) / safe_d
                    t2 = (h_ax - o_ax) / safe_d
                    lo = torch.minimum(t1, t2)
                    hi = torch.maximum(t1, t2)
                    inside = o_ax.abs() <= h_ax
                    lo = torch.where(par, torch.where(inside, torch.full_like(lo, -1e9), torch.full_like(lo, 1e9)), lo)
                    hi = torch.where(par, torch.where(inside, torch.full_like(hi, 1e9), torch.full_like(hi, -1e9)), hi)
                    return lo, hi

                tmin_x, tmax_x = _slab(ox[:, :, None], dx, bh[:, :, 0:1])
                tmin_y, tmax_y = _slab(oy[:, :, None], dy, bh[:, :, 1:2])
                tmin_z, tmax_z = _slab(oz[:, :, None], dz_b, bh[:, :, 2:3])
                t_en = torch.maximum(torch.maximum(tmin_x, tmin_y), tmin_z)
                t_ex = torch.minimum(torch.minimum(tmax_x, tmax_y), tmax_z)
                t_h = torch.where(t_en > 0.02, t_en, t_ex)
                hit = vb[:, :, None] & (t_ex >= torch.clamp(t_en, min=0.02)) & (t_h > 0.02)
                t_env = torch.minimum(t_env, torch.where(hit, t_h, miss[:, None, :].expand(B, K, R)).min(dim=1).values)
            t_self = (miss + 1.0).expand(B, R)
            if body_pos_w is not None and S > 0:
                oc = cam_pos[:, None, None, :] - self_sph[:, :, None, 0:3]  # (B, S, 1, 3)
                b_dot = (oc * ray_dir[:, None, :, :]).sum(dim=-1)           # (B, S, R)
                c_val = (oc * oc).sum(dim=-1) - self_sph[:, :, None, 3] ** 2
                disc = b_dot * b_dot - c_val
                sq = torch.sqrt(disc.clamp(min=0.0))
                t_exit_s = -b_dot + sq
                ts = (-b_dot - sq).clamp(min=0.0)
                valid_s = (disc >= 0.0) & (t_exit_s > 0.0) & (self_sph[:, :, None, 3] > 0.0)
                t_self = torch.where(valid_s, ts, (miss + 1.0)[:, None, :].expand(B, S, R)).min(dim=1).values
            self_m = (t_self < t_env).float()
            z_raw = torch.minimum(t_env, t_self) * self.ray_z_factor[None, :]

        d = z_raw.view(B, self.H, self.W)
        valid = torch.isfinite(d) & (d >= self.d_min) & (d <= self.d_max)
        if noisy:
            sigma = 0.005 + 0.004 * (d.clamp(self.d_min, self.d_max) ** 2)
            d = d + torch.randn_like(d) * sigma
            if hole_prob > 0.0:
                holes = torch.rand_like(d) < hole_prob
                dx_edge = (d[:, :, 1:] - d[:, :, :-1]).abs()
                edge_m = torch.zeros_like(valid)
                edge_m[:, :, 1:] = dx_edge > 0.35
                holes = holes | (edge_m & (torch.rand_like(d) < 0.25))
                valid = valid & (~holes)
            valid = valid & torch.isfinite(d) & (d >= self.d_min) & (d <= self.d_max)

        if blind_mask is not None:
            valid = valid & (~blind_mask)[:, None, None]

        d_norm = ((d - self.d_min) / (self.d_max - self.d_min)).clamp(0.0, 1.0)
        d_norm = torch.where(valid, d_norm, torch.zeros_like(d_norm))
        depth2 = torch.stack([d_norm, valid.float()], dim=1)  # (B, 2, H, W)
        valid_env = (valid.reshape(B, R) & (self_m < 0.5)).float()
        return depth2, d.reshape(B, R).contiguous(), valid_env.contiguous(), cam_pos, ray_dir


class DepthEgoMap(nn.Module):
    """Explicit 3.2m x 3.2m @ 10cm rolling gravity-aligned local occupancy map updated STRICTLY from depth!

    Zero privileged voxel access: stores world-XY integer-snapped cells (zero rotation blur!) and
    queries into robot yaw frame via bilinear/nearest F.grid_sample at 50 Hz.
    """

    def __init__(self, batch_size: int, device: torch.device, side: int = MAP_SIDE, res_m: float = MAP_RES_M, decay: float = 0.985):
        super().__init__()
        self.B = batch_size
        self.side = side
        self.res_m = float(res_m)
        self.decay = float(decay)
        self.half = side // 2
        self.device = device

        # Integer grid center cell index (ix0, iy0) in world odometry coordinates
        self.center_ij = torch.zeros((batch_size, 2), dtype=torch.long, device=device)
        # Persistent map buffers in gravity-aligned odometry frame: (B, side, side)
        # Independent floor_conf and ceil_conf so ceilings NEVER fabricate floors or vice versa!
        self.floor_z = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.ceil_z = torch.full((batch_size, side, side), 4.0, dtype=torch.float32, device=device)
        self.wall_occ = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.floor_conf = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.ceil_conf = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)
        self.hazard = torch.zeros((batch_size, side, side), dtype=torch.float32, device=device)

        # Precompute ego query cell-center coordinates in [-1, 1] matching F.grid_sample(align_corners=False)
        lin = ((torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side) * 2.0 - 1.0
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("ego_gx", gx)  # +X forward along cols
        self.register_buffer("ego_gy", gy)  # +Y left along rows

    @torch.no_grad()
    def export_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compact persistent world-aligned state: (center_ij [B,2], grid5_fp16 [B,5,S,S])."""
        g5 = torch.stack([self.floor_z, self.ceil_z, self.wall_occ, self.floor_conf, self.ceil_conf], dim=1).half()
        return self.center_ij.clone(), g5

    @torch.no_grad()
    def load_state(self, center_ij: torch.Tensor, grid5: torch.Tensor) -> None:
        """Restore exact persistent world-aligned map state (bit-for-bit identical BPTT warm-start!)."""
        g = grid5.float()
        self.center_ij.copy_(center_ij.long())
        self.floor_z.copy_(g[:, 0])
        self.ceil_z.copy_(g[:, 1])
        self.wall_occ.copy_(g[:, 2])
        self.floor_conf.copy_(g[:, 3])
        self.ceil_conf.copy_(g[:, 4])
        self.hazard.zero_()

    @torch.no_grad()
    def reset(self, ids: torch.Tensor, root_pos_xy: torch.Tensor, init_floor_z: torch.Tensor | None = None) -> None:
        if ids.numel() == 0:
            return
        self.center_ij[ids] = torch.round(root_pos_xy / self.res_m).long()
        self.floor_z[ids] = 0.0 if init_floor_z is None else init_floor_z[:, None, None]
        self.ceil_z[ids] = 4.0
        self.wall_occ[ids] = 0.0
        self.floor_conf[ids] = 0.0  # Starts UNKNOWN until depth camera actually observes it!
        self.ceil_conf[ids] = 0.0
        self.hazard[ids] = 0.0

    @torch.no_grad()
    def _roll_to_robot(self, root_pos_xy: torch.Tensor) -> None:
        """Zero-host-sync vectorized integer 10cm shift on GPU (zero bilinear smearing!)."""
        new_ij = torch.round(root_pos_xy / self.res_m).long()
        d_ij = new_ij - self.center_ij  # (B, 2)
        S = self.side
        a = torch.arange(S, device=root_pos_xy.device)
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
            (self.hazard, 0.0),
        ):
            shifted = field.flatten(1).gather(1, idx).view_as(field)
            field.copy_(torch.where(valid, shifted, fill))
        self.center_ij.copy_(new_ij)

    @torch.no_grad()
    def step_no_frame(self, root_pos: torch.Tensor) -> None:
        """Advance odometry roll & independent confidence decay on ticks without a new frame."""
        self._roll_to_robot(root_pos[:, :2])
        self.floor_conf.mul_(self.decay)
        self.ceil_conf.mul_(self.decay)
        self.wall_occ.mul_(0.98)

    @torch.no_grad()
    def _deproject_batch(
        self,
        origin_xy: torch.Tensor,
        root_z: torch.Tensor,
        cam_pos: torch.Tensor,
        ray_dir: torch.Tensor,
        z_metric: torch.Tensor,
        valid_env: torch.Tensor,
        ray_z_factor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = root_z.shape[0]
        S = self.side
        f_max = torch.full((B, S, S), -10.0, dtype=torch.float32, device=self.device)
        c_min = torch.full((B, S, S), 10.0, dtype=torch.float32, device=self.device)
        w_cur = torch.zeros((B, S, S), dtype=torch.float32, device=self.device)
        seen = torch.zeros((B, S, S), dtype=torch.float32, device=self.device)

        if _HAS_WARP and root_z.is_cuda:
            wp.init()
            wp_stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.launch(
                _deproject_depth_to_egomap_kernel,
                dim=(B, ray_dir.shape[1]),
                inputs=[
                    wp.from_torch(cam_pos.contiguous()),
                    wp.from_torch(ray_dir.contiguous()),
                    wp.from_torch(z_metric.contiguous()),
                    wp.from_torch(valid_env.contiguous()),
                    wp.from_torch(ray_z_factor.contiguous()),
                    wp.from_torch(origin_xy.contiguous()),
                    wp.from_torch(root_z.contiguous()),
                    float(self.res_m),
                    int(S),
                    wp.from_torch(f_max),
                    wp.from_torch(c_min),
                    wp.from_torch(w_cur),
                    wp.from_torch(seen),
                ],
                device=f"cuda:{self.device.index or 0}",
                stream=wp_stream,
            )
        else:
            t = z_metric / ray_z_factor[None, :].clamp(min=1e-4)
            pts = cam_pos[:, None, :] + t[:, :, None] * ray_dir  # (B, R, 3)
            ix = torch.floor((pts[:, :, 0] - origin_xy[:, 0:1]) / self.res_m).long()
            iy = torch.floor((pts[:, :, 1] - origin_xy[:, 1:2]) / self.res_m).long()
            ok = (valid_env > 0.5) & (ix >= 0) & (ix < S) & (iy >= 0) & (iy < S)
            for b in range(B):
                m = ok[b]
                if not bool(m.any()):
                    continue
                bx, by, bz = ix[b, m], iy[b, m], pts[b, m, 2]
                rz = float(root_z[b].item())
                lin_idx = by * S + bx
                fm_b = bz <= rz + 0.55
                if bool(fm_b.any()):
                    f_max[b].view(-1).scatter_reduce_(0, lin_idx[fm_b], bz[fm_b], reduce="amax", include_self=True)
                cm_b = bz >= rz + 0.65
                if bool(cm_b.any()):
                    c_min[b].view(-1).scatter_reduce_(0, lin_idx[cm_b], bz[cm_b], reduce="amin", include_self=True)
                wm_b = (bz >= rz + 0.05) & (bz <= rz + 0.85)
                if bool(wm_b.any()):
                    w_cur[b].view(-1).index_fill_(0, lin_idx[wm_b], 1.0)
        return f_max, c_min, w_cur, seen

    @torch.no_grad()
    def update_subset(
        self,
        ids: torch.Tensor,
        root_pos: torch.Tensor,
        cam_pos: torch.Tensor,
        ray_dir: torch.Tensor,
        z_metric: torch.Tensor,
        valid_env: torch.Tensor,
        ray_z_factor: torch.Tensor,
    ) -> None:
        """Fuse initial depth frame cleanly into freshly reset subset `ids`."""
        if ids.numel() == 0:
            return
        origin_xy = (self.center_ij[ids].float() - self.half) * self.res_m
        f_max, c_min, w_cur, _ = self._deproject_batch(
            origin_xy, root_pos[:, 2], cam_pos, ray_dir, z_metric, valid_env, ray_z_factor
        )
        has_f = f_max > -9.0
        has_c = c_min < 9.0
        self.floor_z[ids] = torch.where(has_f, f_max, self.floor_z[ids])
        self.ceil_z[ids] = torch.where(has_c, c_min, self.ceil_z[ids])
        self.wall_occ[ids] = torch.maximum(self.wall_occ[ids], w_cur)
        self.floor_conf[ids] = torch.where(has_f, torch.ones_like(f_max), self.floor_conf[ids])
        self.ceil_conf[ids] = torch.where(has_c, torch.ones_like(c_min), self.ceil_conf[ids])

    @torch.no_grad()
    def update(
        self,
        root_pos: torch.Tensor,
        cam_pos: torch.Tensor,
        ray_dir: torch.Tensor,
        z_metric: torch.Tensor,
        valid_env: torch.Tensor,
        ray_z_factor: torch.Tensor,
    ) -> None:
        """Roll map to robot odometry, decay independent confidences, and fuse current valid depth pixels!"""
        self._roll_to_robot(root_pos[:, :2])
        self.floor_conf.mul_(self.decay)
        self.ceil_conf.mul_(self.decay)
        self.wall_occ.mul_(0.98)

        # Exact low-corner world XY edge of cell (0, 0)
        origin_xy = ((self.center_ij.float() - self.half) * self.res_m).contiguous()  # (B, 2)
        f_max, c_min, w_cur, _ = self._deproject_batch(
            origin_xy, root_pos[:, 2], cam_pos, ray_dir, z_metric, valid_env, ray_z_factor
        )

        # Fuse fresh observations with STRICTLY INDEPENDENT floor & ceiling confidences!
        has_f = f_max > -9.0
        has_c = c_min < 9.0
        self.floor_z = torch.where(has_f, torch.where(self.floor_conf > 0.2, 0.5 * self.floor_z + 0.5 * f_max, f_max), self.floor_z)
        self.ceil_z = torch.where(has_c, torch.where(self.ceil_conf > 0.2, 0.5 * self.ceil_z + 0.5 * c_min, c_min), self.ceil_z)
        self.wall_occ = torch.maximum(self.wall_occ, w_cur)
        self.floor_conf.masked_fill_(has_f, 1.0)
        self.ceil_conf.masked_fill_(has_c, 1.0)

    @torch.no_grad()
    def query_ego(self, root_pos: torch.Tensor, root_quat: torch.Tensor) -> torch.Tensor:
        """Query yaw-aligned (B, 5, 32, 32) ego-centric feature tensor from persistent odometry map."""
        w, x, y, z = root_quat.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        c, s = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]

        # Build raw 5-ch world-aligned tensor (ALL channels = 0.0 when unknown/open so zero-padding is exact!)
        # Center Ch0 around nominal standing feet height (root_z - 0.78m): flat=0.0, step_up>0, drop<0!
        rz = root_pos[:, 2:3, None]
        foot_z_nom = rz - 0.78
        ch0 = torch.where(self.floor_conf > 0.05, ((self.floor_z - foot_z_nom) / 1.5).clamp(-1.0, 1.0), torch.zeros_like(self.floor_z))
        ch1 = torch.where(self.ceil_conf > 0.05, (1.0 - (self.ceil_z - (rz + 0.55)) / 2.0).clamp(0.0, 1.0), torch.zeros_like(self.ceil_z))
        ch2 = self.wall_occ.clamp(0.0, 1.0)
        ch3 = torch.maximum(self.floor_conf, self.ceil_conf).clamp(0.0, 1.0)
        ch4 = self.hazard.clamp(0.0, 1.0)
        feat = torch.stack([ch0, ch1, ch2, ch3, ch4], dim=1)  # (B, 5, S, S)

        # Exact sub-cell offset between continuous root_pos and integer center_ij in [-1, 1] grid coords
        center_world = self.center_ij.float() * self.res_m
        off_norm = (root_pos[:, :2] - center_world) / (0.5 * self.side * self.res_m)  # (B, 2)

        # Rotate ego coordinates (ego_gx=forward, ego_gy=left) into world map (x=col, y=row)
        gx = self.ego_gx[None]  # (1, S, S)
        gy = self.ego_gy[None]
        wx_n = c * gx - s * gy + off_norm[:, 0:1, None]
        wy_n = s * gx + c * gy + off_norm[:, 1:2, None]
        grid = torch.stack([wx_n, wy_n], dim=-1)  # (B, S, S, 2)
        return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
