"""Flow-Matching Motion Prior (FMP) for physics-based humanoid control (ETH Zurich, arXiv:2611.38630).

Upgraded with Claude Opus 5.5 audit fixes for multi-stroke human swordplay + real 50 Hz mocap banks:
  - Exact H=10 (0.2s @ 50 Hz), D=59 heading-canonicalized G1 representation (Table B-2).
  - Exact 50 Hz resampling (linear + quaternion SLERP) for 30 Hz LAFAN1 CSV & 60 Hz G1-Moves NPZ clips.
  - Unified 12D stroke condition c_t (identical in mocap training and RL):
      [stroke_onehot(7), d_cut_heading(3), t_c(1), h_c(1)]
    covering 6 distinct stroke directions (forehand_diag, backhand_diag, overhead, horiz_L2R,
    horiz_R2L, riposte_thrust) + guard/none, keeping vertical cut component intact.
  - Per-stroke EMA e_bar normalization (no rare-stroke penalty), kappa=2.0, independent upper/lower
    projection times (tau_upper=0.70, tau_lower=0.60), and NaN/Inf safety guards.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FMP_WINDOW = 10  # H = 10 frames (0.2 s at 50 Hz)
FMP_DIM = 59     # 3 + 6 + 29 + 15 + 3 + 3 (Table B-2)
KEY_SITE_NAMES = ("left_foot", "right_foot", "imu_in_torso", "left_palm", "right_palm")

# Feature slices inside each D=59 frame (Table B-2)
SLICE_ROOT_POS = slice(0, 3)
SLICE_ROOT_ROT = slice(3, 9)
SLICE_JOINTS = slice(9, 38)       # 29 actuated G1 joints: 0..11 lower, 12..28 upper
SLICE_KEYS = slice(38, 53)        # 5 key sites x 3: 0..5 feet (lower), 6..14 torso+palms (upper)
SLICE_LIN_VEL = slice(53, 56)
SLICE_ANG_VEL = slice(56, 59)

# 6 canonical sword/strike directions in robot heading frame (+x forward, +y left, +z up) + none (6)
STROKE_NAMES = (
    "forehand_diag",   # 0: high-right to low-left diagonal cut (+y, -z)
    "backhand_diag",   # 1: high-left to low-right diagonal cut (-y, -z)
    "overhead",        # 2: downward vertical cleave (+x slight, -z)
    "horiz_R2L",       # 3: horizontal sweep right-to-left (+y)
    "horiz_L2R",       # 4: horizontal sweep left-to-right (-y)
    "riposte",         # 5: upward/forward rising riposte cut (+x, +z)
    "none",            # 6: guard / footwork / idle
)
NUM_STROKES = 7
COND_DIM_C12 = 12  # 7 one-hot + 3 d_cut + 1 t_c + 1 h_c

_RAW_DIRS = np.array([
    [0.15,  0.70, -0.70],  # 0: forehand_diag (R->L downward)
    [0.15, -0.70, -0.70],  # 1: backhand_diag (L->R downward)
    [0.25,  0.00, -0.97],  # 2: overhead cleave
    [0.10,  0.99,  0.00],  # 3: horiz_R2L
    [0.10, -0.99,  0.00],  # 4: horiz_L2R
    [0.70,  0.15,  0.70],  # 5: rising riposte / thrust-cut
    [0.00,  0.00,  0.00],  # 6: none
], dtype=np.float32)
_n = np.linalg.norm(_RAW_DIRS[:6], axis=-1, keepdims=True)
STROKE_DIRS_NP = _RAW_DIRS.copy()
STROKE_DIRS_NP[:6] /= _n


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert MuJoCo wxyz quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).reshape(*q.shape[:-1], 3, 3)


def heading_yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Extract heading yaw angle (radians) from MuJoCo wxyz quaternion [..., 4]."""
    w, x, y, z = q.unbind(-1)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny, cosy)


def rot_z_inv(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vectors v [..., 3] by -yaw around the world z-axis."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx, vy, vz = v.unbind(-1)
    return torch.stack([c * vx + s * vy, -s * vx + c * vy, vz], dim=-1)


def canonicalize_window(
    root_pos: torch.Tensor,     # [B, H, 3]
    root_quat: torch.Tensor,    # [B, H, 4] wxyz
    joint_pos: torch.Tensor,    # [B, H, 29]
    key_pos: torch.Tensor,      # [B, H, 5, 3]
    root_lin_vel: torch.Tensor, # [B, H, 3]
    root_ang_vel: torch.Tensor, # [B, H, 3]
) -> torch.Tensor:
    """Canonicalize an H-frame window into the heading frame of its last frame (Table B-2)."""
    B, H, _ = root_pos.shape
    ref_xy = root_pos[:, -1:, :2]
    yaw = heading_yaw_from_quat(root_quat[:, -1:])

    rel_pos = torch.cat([root_pos[:, :, :2] - ref_xy, root_pos[:, :, 2:3]], dim=-1)
    can_root_pos = rot_z_inv(yaw, rel_pos)

    R = quat_to_rotmat(root_quat)
    c, s = torch.cos(yaw), torch.sin(yaw)
    r0 = c[..., None] * R[..., 0, :] + s[..., None] * R[..., 1, :]
    r1 = -s[..., None] * R[..., 0, :] + c[..., None] * R[..., 1, :]
    r2 = R[..., 2, :]
    R_can = torch.stack([r0, r1, r2], dim=-2)
    rot6d = R_can[..., :, :2].reshape(B, H, 6)

    rel_keys = key_pos - root_pos[:, :, None, :]
    can_keys = rot_z_inv(yaw[..., None], rel_keys).reshape(B, H, 15)
    can_lin = rot_z_inv(yaw, root_lin_vel)
    can_ang = rot_z_inv(yaw, root_ang_vel)
    return torch.cat([can_root_pos, rot6d, joint_pos[:, :, :29], can_keys, can_lin, can_ang], dim=-1)


def body_part_feature_mask(part: Literal["full", "upper", "lower"] = "full", device=None) -> torch.Tensor:
    """Per-feature [59] binary mask enabling part-wise style rewards without retraining (Section V-E2)."""
    m = torch.zeros(FMP_DIM, dtype=torch.float32, device=device)
    if part == "full":
        m[:] = 1.0
    elif part == "upper":
        m[SLICE_ROOT_ROT] = 1.0
        m[9 + 12 : 9 + 29] = 1.0          # 17 upper-body joints
        m[38 + 6 : 38 + 15] = 1.0         # torso + left/right palms
        m[SLICE_ANG_VEL] = 1.0
    elif part == "lower":
        m[SLICE_ROOT_POS] = 1.0
        m[SLICE_ROOT_ROT] = 1.0
        m[9 + 0 : 9 + 12] = 1.0           # 12 lower-body joints
        m[38 + 0 : 38 + 6] = 1.0          # left/right feet
        m[SLICE_LIN_VEL] = 1.0
        m[SLICE_ANG_VEL] = 1.0
    else:
        raise ValueError(f"unknown FMP body part {part!r}; expected 'full', 'upper', or 'lower'")
    return m


class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1))
        ang = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(emb)


class _AdaLNBlock(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, ffn: int = 512):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s1, b1, g1, s2, b2, g2 = self.mod(cond).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1) + b1
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1 * a
        h2 = self.norm2(x) * (1.0 + s2) + b2
        x = x + g2 * self.ffn(h2)
        return x


class FlowMatchingPrior(nn.Module):
    """AdaLN Transformer velocity field v_theta(x_tau, tau, c) (Table B-1 / scaled width-192 3-block)."""

    def __init__(
        self,
        window: int = FMP_WINDOW,
        feat_dim: int = FMP_DIM,
        cond_dim: int = 0,
        dim: int = 128,
        blocks: int = 2,
        heads: int = 4,
        ffn: int = 512,
    ):
        super().__init__()
        self.window = window
        self.feat_dim = feat_dim
        self.cond_dim = cond_dim
        self.dim = dim

        self.in_proj = nn.Linear(feat_dim, dim)
        pos = torch.arange(window, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe = torch.zeros(1, window, dim)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_emb", pe)

        self.time_emb = _SinusoidalTimeEmb(dim)
        self.cond_proj = nn.Linear(cond_dim, dim) if cond_dim > 0 else None
        self.blocks = nn.ModuleList([_AdaLNBlock(dim, heads, ffn) for _ in range(blocks)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        self.out_proj = nn.Linear(dim, feat_dim)

        self.register_buffer("feat_lo", -torch.ones(feat_dim))
        self.register_buffer("feat_hi", torch.ones(feat_dim))
        self.register_buffer("cond_mean", torch.zeros(max(cond_dim, 1)))
        self.register_buffer("cond_std", torch.ones(max(cond_dim, 1)))

    def fit_normalizers(self, windows: torch.Tensor, conds: torch.Tensor | None = None) -> None:
        flat = windows.reshape(-1, self.feat_dim).float()
        # Subsample if huge (>500k rows) so quantile stays fast & exact
        if len(flat) > 500_000:
            idx = torch.randperm(len(flat), device=flat.device)[:500_000]
            flat = flat[idx]
        lo = torch.quantile(flat, 0.01, dim=0)
        hi = torch.quantile(flat, 0.99, dim=0)
        span = (hi - lo).clamp(min=1e-3)
        mid = 0.5 * (lo + hi)
        self.feat_lo.copy_(mid - 0.5 * span)
        self.feat_hi.copy_(mid + 0.5 * span)
        if conds is not None and self.cond_dim > 0:
            c = conds.reshape(-1, self.cond_dim).float()
            self.cond_mean[: self.cond_dim].copy_(c.mean(dim=0))
            self.cond_std[: self.cond_dim].copy_(c.std(dim=0).clamp(min=1e-2))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (2.0 * (x - self.feat_lo) / (self.feat_hi - self.feat_lo).clamp(min=1e-3) - 1.0).clamp(-5.0, 5.0)

    def denormalize(self, xn: torch.Tensor) -> torch.Tensor:
        return 0.5 * (xn + 1.0) * (self.feat_hi - self.feat_lo) + self.feat_lo

    def norm_cond(self, cond: torch.Tensor | None) -> torch.Tensor | None:
        if cond is None or self.cond_dim == 0:
            return None
        return ((cond - self.cond_mean[: self.cond_dim]) / self.cond_std[: self.cond_dim]).clamp(-5.0, 5.0)

    def forward(self, x_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.in_proj(x_tau) + self.pos_emb
        t_c = self.time_emb(tau)
        if self.cond_proj is not None and cond is not None:
            t_c = t_c + self.cond_proj(cond)
        for blk in self.blocks:
            h = blk(h, t_c)
        s, b = self.final_mod(t_c).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + s) + b
        return self.out_proj(h)

    def fm_loss(self, x1_norm: torch.Tensor, cond_norm: torch.Tensor | None = None) -> torch.Tensor:
        B = x1_norm.shape[0]
        eps = torch.randn_like(x1_norm)
        tau = torch.rand(B, device=x1_norm.device, dtype=x1_norm.dtype)
        t_v = tau[:, None, None]
        x_tau = (1.0 - t_v) * eps + t_v * x1_norm
        v_pred = self(x_tau, tau, cond_norm)
        return F.l1_loss(v_pred, x1_norm - eps)

    @torch.no_grad()
    def project(
        self,
        x1_norm: torch.Tensor,
        eps: torch.Tensor,
        cond_norm: torch.Tensor | None = None,
        tau_s: float = 0.6,
        steps: int = 4,
    ) -> torch.Tensor:
        x = (1.0 - tau_s) * eps + tau_s * x1_norm
        dt = (1.0 - tau_s) / steps
        B = x.shape[0]
        for n in range(steps):
            tau = torch.full((B,), tau_s + n * dt, device=x.device, dtype=x.dtype)
            x = x + dt * self(x, tau, cond_norm)
        return x

    @torch.no_grad()
    def sample(self, batch_size: int, cond_raw: torch.Tensor | None = None, steps: int = 20) -> torch.Tensor:
        dev = self.feat_lo.device
        x = torch.randn(batch_size, self.window, self.feat_dim, device=dev)
        c = self.norm_cond(cond_raw) if cond_raw is not None else None
        dt = 1.0 / steps
        for n in range(steps):
            tau = torch.full((batch_size,), n * dt, device=dev)
            x = x + dt * self(x, tau, c)
        return self.denormalize(x)


def save_fmp(path: str | Path, prior: FlowMatchingPrior, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "cfg": dict(
            window=prior.window, feat_dim=prior.feat_dim, cond_dim=prior.cond_dim,
            dim=prior.dim, blocks=len(prior.blocks),
            heads=prior.blocks[0].attn.num_heads, ffn=prior.blocks[0].ffn[0].out_features,
        ),
        "state_dict": prior.state_dict(),
        "meta": meta or {},
    }, path)


def load_fmp(path: str | Path, device: str | torch.device = "cuda:0") -> tuple[FlowMatchingPrior, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    prior = FlowMatchingPrior(**ckpt["cfg"]).to(device)
    prior.load_state_dict(ckpt["state_dict"])
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)
    return prior, ckpt.get("meta", {})


def arena_fmp_condition(env) -> torch.Tensor:
    """Legacy 7D condition (kept for backward compat with runs/fmp_slash_cond.pt)."""
    rp = env.sim.qpos[:, :3]
    rq = env.sim.qpos[:, 3:7]
    yaw = heading_yaw_from_quat(rq)
    from .env import ground_at
    opp_z = ground_at(env.heights, env.cell, env.opp[:, 0], env.opp[:, 1])
    opp_pos = torch.stack([env.opp[:, 0], env.opp[:, 1], opp_z + 1.05], dim=-1)
    p_rel = rot_z_inv(yaw, opp_pos - rp).clamp(-3.0, 3.0)
    to_xy = p_rel[:, :2]
    dist = to_xy.norm(dim=-1, keepdim=True).clamp(min=1e-4)
    u = to_xy / dist
    d_slash = torch.stack([-u[:, 1], u[:, 0], torch.zeros_like(u[:, 0])], dim=-1)
    ready = (1.5 - dist.squeeze(-1)).clamp(-1.0, 1.0)
    return torch.cat([p_rel, d_slash, ready[:, None]], dim=-1)


def arena_fmp_condition_c12(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified 12D stroke condition c_t (Claude Opus 5.5 audit):
      - [0:7]  stroke one-hot (0..5 active strike strokes, 6 = none/guard)
      - [7:10] d_cut in robot heading frame (3D, vertical kept!)
      - [10:11] t_c time-to-contact in [0, 0.6] s
      - [11:12] contact height relative to root (m)
    Returns (cond [N, 12], stroke_id [N] long).
    """
    from .arena import COOLDOWN_S, ROBOT_REACH
    from .env import ground_at

    n, dev = env.n, env.dev
    rp = env.sim.qpos[:, :3]
    me = rp[:, 0:2]
    dist = (env.opp - me).norm(dim=1)
    opp_z = ground_at(env.heights, env.cell, env.opp[:, 0], env.opp[:, 1])

    # Time to contact: cooldown remaining + approach time (clamped to [0, 0.6] s)
    t_cd = (0.9 * COOLDOWN_S - env.my_cd).clamp(min=0.0)
    t_app = (dist - ROBOT_REACH).clamp(min=0.0) / 1.5
    t_c = (t_cd + t_app).clamp(0.0, 0.6)

    # Stroke ID from env.stroke_id if combat_v2 active, else alternate by fight clock
    if hasattr(env, "stroke_id"):
        sid = env.stroke_id.clone()
    else:
        sid = torch.zeros(n, dtype=torch.long, device=dev)

    # Guard / none when far or well before recharge (t_c >= 0.55)
    is_none = (t_c >= 0.55) | env._no_strike()
    sid = torch.where(is_none, torch.full_like(sid, 6), sid.clamp(0, 5))
    t_c = torch.where(is_none, torch.full_like(t_c, 0.6), t_c)

    dirs = torch.as_tensor(STROKE_DIRS_NP, device=dev)
    d_cut = dirs[sid]  # [N, 3]
    onehot = F.one_hot(sid, num_classes=NUM_STROKES).float()
    h_c = ((opp_z + 1.0) - rp[:, 2]).clamp(-0.6, 0.8)
    cond = torch.cat([onehot, d_cut, t_c[:, None], h_c[:, None]], dim=-1)
    return cond, sid


class FMPReward:
    """Batched GPU Flow-Matching Motion Prior reward engine (Algorithm 1 + dual upper/lower + per-class EMA e_bar)."""

    def __init__(
        self,
        prior: FlowMatchingPrior,
        env,
        part: Literal["full", "upper", "lower", "dual"] = "full",
        tau_s: float = 0.7,
        tau_lower: float = 0.6,
        steps: int = 4,
        kappa: float = 2.0,
        warmup_samples: int = 50_000_000,
        use_bf16: bool = True,
        per_class_ebar: bool = True,
    ):
        self.prior = prior.eval()
        self.env = env
        self.n = env.n
        self.dev = env.dev
        self.H = prior.window
        self.part = part
        self.tau_s = float(tau_s)
        self.tau_lower = float(tau_lower)
        self.steps = int(steps)
        self.kappa = float(kappa)
        self.warmup_samples = int(warmup_samples)
        self.use_bf16 = bool(use_bf16 and torch.device(self.dev).type == "cuda")
        self.per_class_ebar = bool(per_class_ebar and prior.cond_dim == COND_DIM_C12)

        m = env.robot.model
        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEY_SITE_NAMES],
            dtype=torch.long, device=self.dev,
        )
        assert (self.site_ids >= 0).all(), f"missing FMP key sites in robot model: {KEY_SITE_NAMES}"

        if part == "dual":
            self.mask_upper = body_part_feature_mask("upper", device=self.dev)
            self.mask_lower = body_part_feature_mask("lower", device=self.dev)
            self.active_upper = float(self.mask_upper.sum().item())
            self.active_lower = float(self.mask_lower.sum().item())
            self.mask = body_part_feature_mask("full", device=self.dev)
            self.active_dim = float(self.mask.sum().item())
        else:
            self.mask = body_part_feature_mask(part, device=self.dev)
            self.active_dim = float(self.mask.sum().item())

        self.buf_pos = torch.zeros(self.n, self.H, 3, device=self.dev)
        self.buf_quat = torch.zeros(self.n, self.H, 4, device=self.dev)
        self.buf_quat[:, :, 0] = 1.0
        self.buf_q = torch.zeros(self.n, self.H, 29, device=self.dev)
        self.buf_keys = torch.zeros(self.n, self.H, 5, 3, device=self.dev)
        self.buf_lin = torch.zeros(self.n, self.H, 3, device=self.dev)
        self.buf_ang = torch.zeros(self.n, self.H, 3, device=self.dev)
        self.eps = torch.randn(self.n, self.H, FMP_DIM, device=self.dev)

        # Per-stroke EMA e_bar (prevents rare strokes from being penalized!)
        self.e_bar = 0.08
        self.e_bar_cls = torch.full((NUM_STROKES,), 0.08, device=self.dev)
        self.e_bar_lo = 0.08
        self._e_cnt = 0
        self.frozen_ebar = False

    def _snapshot(self):
        pos = self.env.sim.qpos[:, :3]
        quat = self.env.sim.qpos[:, 3:7]
        q = self.env.sim.qpos[:, self.env.qadr][:, :29]
        keys = self.env.site[:, self.site_ids]
        lin = self.env.sim.qvel[:, :3]
        ang = self.env.sim.qvel[:, 3:6]
        return pos, quat, q, keys, lin, ang

    def reset(self, done_mask: torch.Tensor | None = None) -> None:
        pos, quat, q, keys, lin, ang = self._snapshot()
        if done_mask is None:
            self.buf_pos[:] = pos[:, None, :]
            self.buf_quat[:] = quat[:, None, :]
            self.buf_q[:] = q[:, None, :]
            self.buf_keys[:] = keys[:, None, :, :]
            self.buf_lin[:] = lin[:, None, :]
            self.buf_ang[:] = ang[:, None, :]
            self.eps.normal_()
        elif done_mask.any():
            idx = done_mask.nonzero(as_tuple=False).squeeze(-1)
            self.buf_pos[idx] = pos[idx, None, :]
            self.buf_quat[idx] = quat[idx, None, :]
            self.buf_q[idx] = q[idx, None, :]
            self.buf_keys[idx] = keys[idx, None, :, :]
            self.buf_lin[idx] = lin[idx, None, :]
            self.buf_ang[idx] = ang[idx, None, :]
            self.eps[idx] = torch.randn(len(idx), self.H, FMP_DIM, device=self.dev)

    def _proj(self, x1: torch.Tensor, c_norm: torch.Tensor | None, tau_s: float) -> torch.Tensor:
        if self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.prior.project(x1, self.eps, c_norm, tau_s=tau_s, steps=self.steps).float()
        return self.prior.project(x1, self.eps, c_norm, tau_s=tau_s, steps=self.steps)

    @torch.no_grad()
    def step_reward(
        self,
        cond_raw: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        stroke_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        pos, quat, q, keys, lin, ang = self._snapshot()
        self.buf_pos = torch.roll(self.buf_pos, -1, dims=1); self.buf_pos[:, -1] = pos
        self.buf_quat = torch.roll(self.buf_quat, -1, dims=1); self.buf_quat[:, -1] = quat
        self.buf_q = torch.roll(self.buf_q, -1, dims=1); self.buf_q[:, -1] = q
        self.buf_keys = torch.roll(self.buf_keys, -1, dims=1); self.buf_keys[:, -1] = keys
        self.buf_lin = torch.roll(self.buf_lin, -1, dims=1); self.buf_lin[:, -1] = lin
        self.buf_ang = torch.roll(self.buf_ang, -1, dims=1); self.buf_ang[:, -1] = ang

        x1_raw = canonicalize_window(self.buf_pos, self.buf_quat, self.buf_q, self.buf_keys, self.buf_lin, self.buf_ang)
        x1_raw = torch.nan_to_num(x1_raw, nan=0.0, posinf=0.0, neginf=0.0)
        x1 = self.prior.normalize(x1_raw)
        if cond_raw is not None and self.prior.cond_dim > 0:
            c_norm = self.prior.norm_cond(torch.nan_to_num(cond_raw, nan=0.0, posinf=0.0, neginf=0.0))
        else:
            c_norm = None

        valid = ((~done) if done is not None else torch.ones(self.n, dtype=torch.bool, device=self.dev))

        if self.part == "dual":
            # Separate upper-body (tau_s=0.7) and lower-body (tau_lower=0.6) projections multiplied together
            x_up = self._proj(x1, c_norm, self.tau_s)
            x_lo = self._proj(x1, c_norm, self.tau_lower) if abs(self.tau_lower - self.tau_s) > 1e-4 else x_up
            e_up = torch.nan_to_num(((x_up - x1).square() * self.mask_upper[None, None, :]).sum((1, 2)) / (self.H * self.active_upper),
                                    nan=0.0, posinf=10.0, neginf=0.0).clamp(0.0, 10.0)
            e_lo = torch.nan_to_num(((x_lo - x1).square() * self.mask_lower[None, None, :]).sum((1, 2)) / (self.H * self.active_lower),
                                    nan=0.0, posinf=10.0, neginf=0.0).clamp(0.0, 10.0)
            if not self.frozen_ebar and valid.any():
                self._e_cnt += int(valid.sum().item())
                beta = 0.995
                self.e_bar_lo = beta * self.e_bar_lo + (1.0 - beta) * float(e_lo[valid].mean().item())
                if self.per_class_ebar and stroke_id is not None:
                    for k in range(NUM_STROKES):
                        mk = valid & (stroke_id == k)
                        if mk.any():
                            self.e_bar_cls[k] = beta * self.e_bar_cls[k] + (1.0 - beta) * e_up[mk].mean()
                    self.e_bar = float(self.e_bar_cls.mean().item())
                else:
                    self.e_bar = beta * self.e_bar + (1.0 - beta) * float(e_up[valid].mean().item())
                if self._e_cnt >= self.warmup_samples:
                    self.frozen_ebar = True

            denom_up = self.e_bar_cls[stroke_id.clamp(0, NUM_STROKES - 1)].clamp(min=1e-4) if (self.per_class_ebar and stroke_id is not None) else max(self.e_bar, 1e-4)
            r_up = torch.exp(-self.kappa * e_up / denom_up)
            r_lo = torch.exp(-self.kappa * e_lo / max(self.e_bar_lo, 1e-4))
            r_style = r_up * r_lo
            e_total = 0.5 * (e_up + e_lo)
        else:
            x_hat = self._proj(x1, c_norm, self.tau_s)
            delta_sq = (x_hat - x1).square() * self.mask[None, None, :]
            e_total = torch.nan_to_num(delta_sq.sum(dim=(1, 2)) / (self.H * max(self.active_dim, 1.0)),
                                       nan=0.0, posinf=10.0, neginf=0.0).clamp(0.0, 10.0)
            if not self.frozen_ebar and valid.any():
                self._e_cnt += int(valid.sum().item())
                beta = 0.995
                if self.per_class_ebar and stroke_id is not None:
                    for k in range(NUM_STROKES):
                        mk = valid & (stroke_id == k)
                        if mk.any():
                            self.e_bar_cls[k] = beta * self.e_bar_cls[k] + (1.0 - beta) * e_total[mk].mean()
                    self.e_bar = float(self.e_bar_cls.mean().item())
                else:
                    self.e_bar = beta * self.e_bar + (1.0 - beta) * float(e_total[valid].mean().item())
                if self._e_cnt >= self.warmup_samples:
                    self.frozen_ebar = True
            denom = self.e_bar_cls[stroke_id.clamp(0, NUM_STROKES - 1)].clamp(min=1e-4) if (self.per_class_ebar and stroke_id is not None) else max(self.e_bar, 1e-4)
            r_style = torch.exp(-self.kappa * e_total / denom)

        if done is not None:
            r_style = r_style * (~done).float()
            self.reset(done)

        stats = {
            "r": float(r_style.mean().item()),
            "err": float(e_total.mean().item()),
            "e_bar": float(self.e_bar),
            "frozen": self.frozen_ebar,
        }
        return r_style, stats


def _slerp_quats(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized SLERP for wxyz quaternions [M, 4], alpha [M, 1]."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    lin = (1.0 - alpha) * q0 + alpha * q1
    lin /= np.linalg.norm(lin, axis=-1, keepdims=True).clip(min=1e-8)
    theta = np.arccos(dot)
    sin_t = np.sin(theta).clip(min=1e-6)
    s0 = np.sin((1.0 - alpha) * theta) / sin_t
    s1 = np.sin(alpha * theta) / sin_t
    sl = s0 * q0 + s1 * q1
    sl /= np.linalg.norm(sl, axis=-1, keepdims=True).clip(min=1e-8)
    return np.where(dot > 0.9995, lin, sl).astype(np.float32)


def resample_clip_50hz(root_pos: np.ndarray, root_quat: np.ndarray, q: np.ndarray, src_fps: float, dst_fps: float = 50.0):
    """Exact linear + SLERP resampling to 50 Hz (fixes 30 Hz LAFAN1 & 60 Hz G1-Moves timing mismatch!)."""
    T = len(q)
    if abs(src_fps - dst_fps) < 0.25 or T < 2:
        return root_pos.astype(np.float32), root_quat.astype(np.float32), q.astype(np.float32)
    dur = (T - 1) / src_fps
    n_dst = max(2, int(round(dur * dst_fps)) + 1)
    t_dst = np.linspace(0.0, T - 1, n_dst, dtype=np.float64)
    i0 = np.floor(t_dst).astype(np.int64).clip(0, T - 2)
    i1 = i0 + 1
    a = (t_dst - i0)[:, None]
    rp = ((1.0 - a) * root_pos[i0] + a * root_pos[i1]).astype(np.float32)
    q_out = ((1.0 - a) * q[i0] + a * q[i1]).astype(np.float32)
    rq = _slerp_quats(root_quat[i0], root_quat[i1], a)
    return rp, rq, q_out


def clip_to_fmp_frames(path: str | Path, robot, target_fps: float = 50.0) -> dict[str, np.ndarray]:
    """Load any G1 29-DOF motion clip (.npz from amp_motions/g1-moves OR .csv from LAFAN1), resample to 50 Hz, and run MuJoCo FK."""
    path = Path(path)
    has_root = True
    if path.suffix.lower() == ".csv":
        # LAFAN1_Retargeting_Dataset g1/*.csv: 30 Hz, cols [x, y, z, qx, qy, qz, qw, 29 joints]
        arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
        src_fps = 30.0
        root_pos = arr[:, 0:3]
        root_quat = arr[:, [6, 3, 4, 5]]  # xyzw -> MuJoCo wxyz
        q = arr[:, 7:36]
    else:
        d = np.load(path, allow_pickle=True)
        src_fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in d else 50.0
        if "joint_pos" in d:
            # exptech/g1-moves format (60 Hz, wxyz body_quat_w[:, 0])
            q = np.asarray(d["joint_pos"], dtype=np.float32)[:, :29]
            root_pos = np.asarray(d["body_pos_w"], dtype=np.float32)[:, 0, :]
            root_quat = np.asarray(d["body_quat_w"], dtype=np.float32)[:, 0, :]
        else:
            q = np.asarray(d["q"], dtype=np.float32)[:, :29]
            has_root = "root_pos" in d
            root_pos = np.asarray(d["root_pos"], dtype=np.float32) if has_root else np.tile(robot.init_qpos[:3].astype(np.float32), (len(q), 1))
            root_quat = np.asarray(d["root_quat"], dtype=np.float32) if "root_quat" in d else np.tile(robot.init_qpos[3:7].astype(np.float32), (len(q), 1))

    root_pos, root_quat, q = resample_clip_50hz(root_pos, root_quat, q, src_fps, target_fps)
    T = len(q)
    dt = float(1.0 / target_fps)

    m = robot.model
    mj_d = mujoco.MjData(m)
    site_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEY_SITE_NAMES]
    qadr = np.asarray(robot.qadr, dtype=np.int64)[:29]

    keys = np.zeros((T, 5, 3), dtype=np.float32)
    for t in range(T):
        mj_d.qpos[:] = robot.init_qpos
        mj_d.qpos[:3] = root_pos[t]
        mj_d.qpos[3:7] = root_quat[t]
        mj_d.qpos[qadr] = q[t]
        mujoco.mj_forward(m, mj_d)
        if not has_root:
            foot_z = min(mj_d.site_xpos[site_ids[0], 2], mj_d.site_xpos[site_ids[1], 2])
            mj_d.qpos[2] -= (foot_z - 0.03)
            mujoco.mj_forward(m, mj_d)
            root_pos[t] = mj_d.qpos[:3]
        keys[t] = mj_d.site_xpos[site_ids]

    # Floor-align clips with floating feet using 5th-percentile lowest foot sole (Appendix A-B)
    if has_root:
        min_foot_z = np.minimum(keys[:, 0, 2], keys[:, 1, 2])
        dz = float(np.percentile(min_foot_z, 5)) - 0.03
        if abs(dz) > 0.005:
            root_pos = root_pos.copy(); root_pos[:, 2] -= dz
            keys = keys.copy(); keys[:, :, 2] -= dz

    lin_vel = np.gradient(root_pos, dt, axis=0).astype(np.float32)
    ang_vel = np.zeros((T, 3), dtype=np.float32)
    for t in range(T - 1):
        res = np.zeros(3, dtype=np.float64)
        mujoco.mju_subQuat(res, root_quat[t + 1].astype(np.float64), root_quat[t].astype(np.float64))
        ang_vel[t] = (res / dt).astype(np.float32)
    if T > 1:
        ang_vel[-1] = ang_vel[-2]

    return dict(root_pos=root_pos, root_quat=root_quat, q=q, key_pos=keys,
                root_lin_vel=lin_vel, root_ang_vel=ang_vel, dt=np.float32(dt))


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Feature-space Fréchet distance between two sets of motion vectors [N, F] (Appendix F-B)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mu1, mu2 = a.mean(0), b.mean(0)
    s1 = np.cov(a, rowvar=False) + np.eye(a.shape[1]) * 1e-6
    s2 = np.cov(b, rowvar=False) + np.eye(b.shape[1]) * 1e-6
    diff = mu1 - mu2
    w1, v1 = np.linalg.eigh(s1)
    s1_half = (v1 * np.sqrt(np.maximum(w1, 0.0))) @ v1.T
    prod = s1_half @ s2 @ s1_half
    wp, _ = np.linalg.eigh(0.5 * (prod + prod.T))
    tr_sqrt = float(np.sqrt(np.maximum(wp, 0.0)).sum())
    return float(max(0.0, diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_sqrt))
