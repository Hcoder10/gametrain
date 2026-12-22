"""System 2 Learned Neural Mountain Planner (Zero-A* Hierarchical Navigator over System 1).

Runs at 5 Hz (every 10 System 1 physics ticks = 0.20 s) on top of our 50 Hz Unitree G1
Factorized Looped MoE System 1 policy:
  - Input 1: 6-channel ego-centric multi-scale terrain map (13x13, rotated into robot yaw frame)
      ch0: local fine heightmap (1.0*BLK = 0.7323m grid -> +-4.4m block-exact stairs/ledges/trunks)
      ch1: local hazard mask (fluid / void / border)
      ch2: local climbability mask (+1 climbable 1-block step, -1 unclimbable >=2-block cliff/tree, -0.5 drop)
      ch3: wide mountain topography (3.5*BLK = 2.563m grid -> +-15.4m ridges/valleys/ramps)
      ch4: wide hazard mask
      ch5: wide goal-progress potential (signed distance reduction toward summit on 31m map)
  - Input 2: 24-dim robot-local goal & proprioceptive state (ZERO privileged info, ZERO A*!)
  - Core: Spatial CNN (128-d) + State MLP (64-d) -> GRUCell(192)
  - Output: 4-dim continuous System 1 command (v_fwd in [-0.7, 2.0], v_lat in [-0.55, 0.55],
            dyaw in [-0.65, 0.65] rad, stop/getup gate g_stop) -> mapped directly to (vx_w, vy_w, cmd_yaw)!
  - Asymmetric Critic (training only): adds 10-dim privileged geodesic-distance-to-summit features.
"""
from __future__ import annotations

import heapq
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BLK = 0.7323
S2_MAP_CH = 8
S2_MAP_SZ = 21
S2_VEC_DIM = 24
S2_PRIV_DIM = 10
S2_ACT_DIM = 4
S2_FINE_STEP = BLK           # 0.7323 m -> 15.4 m x 15.4 m ZERO-ALIASING block-exact grid!
S2_WIDE_STEP = 2.2 * BLK     # 1.611 m  -> 33.8 m x 33.8 m wide mountain topography!


def compute_geodesic_field(
    h_sim: np.ndarray,
    is_fluid: np.ndarray,
    goal_cell: tuple[int, int],
    margin: int = 6,
    is_obstacle: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact physically-climbable geodesic distance-to-summit D_geo[x, y] (metres)
    and wall-immune walkable descent gradient (gx, gy) via backwards Dijkstra from goal_cell.

    Strictly avoids fluids, tree trunks, 1-block wooden stumps, isolated pillars, and overhangs!
    Used ONLY during System 2 training (dense reward shaping + asymmetric critic).
    NEVER passed to System 2's actor or used at eval time!
    """
    S = h_sim.shape[0]
    gx0 = int(np.clip(goal_cell[0], margin, S - margin - 1))
    gy0 = int(np.clip(goal_cell[1], margin, S - margin - 1))
    obs_m = np.zeros_like(is_fluid, dtype=np.bool_) if is_obstacle is None else is_obstacle.astype(np.bool_)
    blocked = is_fluid | obs_m

    h_pad = np.pad(h_sim, 1, mode="edge")
    fl_pad = np.pad(blocked, 1, constant_values=True)
    obs_pad = np.pad(obs_m, 1, constant_values=True)
    near_wall = (
        ((h_pad[:-2, 1:-1] - h_sim) > 1.10)
        | ((h_pad[2:, 1:-1] - h_sim) > 1.10)
        | ((h_pad[1:-1, :-2] - h_sim) > 1.10)
        | ((h_pad[1:-1, 2:] - h_sim) > 1.10)
    )
    near_obs = obs_pad[:-2, 1:-1] | obs_pad[2:, 1:-1] | obs_pad[1:-1, :-2] | obs_pad[1:-1, 2:]
    near_fluid = fl_pad[:-2, 1:-1] | fl_pad[2:, 1:-1] | fl_pad[1:-1, :-2] | fl_pad[1:-1, 2:]
    near_cliff = (
        ((h_sim - h_pad[:-2, 1:-1]) > 1.45)
        | ((h_sim - h_pad[2:, 1:-1]) > 1.45)
        | ((h_sim - h_pad[1:-1, :-2]) > 1.45)
        | ((h_sim - h_pad[1:-1, 2:]) > 1.45)
    )
    n_higher = (
        ((h_pad[:-2, 1:-1] - h_sim) > 0.55).astype(np.int32)
        + ((h_pad[2:, 1:-1] - h_sim) > 0.55).astype(np.int32)
        + ((h_pad[1:-1, :-2] - h_sim) > 0.55).astype(np.int32)
        + ((h_pad[1:-1, 2:] - h_sim) > 0.55).astype(np.int32)
    )

    INF = 1e9
    dist = np.full((S, S), INF, dtype=np.float32)
    dist[gx0, gy0] = 0.0
    pq: list[tuple[float, int, int]] = [(0.0, gx0, gy0)]
    dirs8 = (
        (1, 0, BLK), (-1, 0, BLK), (0, 1, BLK), (0, -1, BLK),
        (1, 1, 1.4142 * BLK), (1, -1, 1.4142 * BLK), (-1, 1, 1.4142 * BLK), (-1, -1, 1.4142 * BLK),
    )

    # Backwards Dijkstra: popping (x, y) relaxes predecessor (px, py) that moves (px, py) -> (x, y)
    while pq:
        d0, x, y = heapq.heappop(pq)
        if d0 > dist[x, y] + 1e-4:
            continue
        hx = float(h_sim[x, y])
        # Penalty for entering (x, y): strongly favors wide open ramps over 1-block pits & tree/stump-adjacent edges!
        cell_pen = (
            (1.8 if near_wall[x, y] else 0.0)
            + (2.8 if near_obs[x, y] else 0.0)
            + (1.2 if near_cliff[x, y] else 0.0)
            + (1.4 if near_fluid[x, y] else 0.0)
            + (0.9 if n_higher[x, y] == 2 else (3.8 if n_higher[x, y] >= 3 else 0.0))
        )
        for dx, dy, step_m in dirs8:
            px, py = x - dx, y - dy
            if px < margin or py < margin or px >= S - margin or py >= S - margin:
                continue
            if blocked[px, py]:
                continue
            hp = float(h_sim[px, py])
            # Forward transition is (px, py) -> (x, y): dh = hx - hp
            dh = hx - hp
            if dh > 0.78 or dh < -1.15:
                continue
            if dx != 0 and dy != 0:
                if abs(dh) > 0.25:
                    continue
                if abs(float(h_sim[px + dx, py]) - hp) > 0.35 or abs(float(h_sim[px, py + dy]) - hp) > 0.35:
                    continue
                if blocked[px + dx, py] or blocked[px, py + dy]:
                    continue
            cost = step_m * (1.0 + (0.20 if dh > 0.35 else 0.0) + (0.25 if dh < -0.55 else 0.0)) + cell_pen * 0.35
            nd = d0 + cost
            if nd < dist[px, py]:
                dist[px, py] = nd
                heapq.heappush(pq, (nd, px, py))

    # Also make sure xs, ys exist before the wall-immune gradient loop
    xs, ys = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32), indexing="ij")
    # Exact wall-immune optimal walkable descent direction (gx, gy):
    # For every cell (x, y), pick the best physically-valid neighbor (nx, ny) minimizing dist[nx, ny]
    # (NEVER corrupted by central-difference jumps across tree trunks, cliffs, or water!)
    gx = np.zeros((S, S), dtype=np.float32)
    gy = np.zeros((S, S), dtype=np.float32)
    best_d = dist.copy()
    for dx, dy, _step_m in dirs8:
        sx0, sx1 = max(0, -dx), min(S, S - dx)
        sy0, sy1 = max(0, -dy), min(S, S - dy)
        nx0, nx1 = max(0, dx), min(S, S + dx)
        ny0, ny1 = max(0, dy), min(S, S + dy)
        h_src = h_sim[sx0:sx1, sy0:sy1]
        h_dst = h_sim[nx0:nx1, ny0:ny1]
        dh = h_dst - h_src
        fl_dst = blocked[nx0:nx1, ny0:ny1]
        ok = (~fl_dst) & (dh <= 0.78) & (dh >= -1.15)
        if dx != 0 and dy != 0:
            ok &= (np.abs(dh) <= 0.25)
            ok &= (np.abs(h_sim[nx0:nx1, sy0:sy1] - h_src) <= 0.35) & (~blocked[nx0:nx1, sy0:sy1])
            ok &= (np.abs(h_sim[sx0:sx1, ny0:ny1] - h_src) <= 0.35) & (~blocked[sx0:sx1, ny0:ny1])
        d_cand = np.where(ok, dist[nx0:nx1, ny0:ny1], INF)
        better = d_cand < best_d[sx0:sx1, sy0:sy1]
        best_d[sx0:sx1, sy0:sy1] = np.where(better, d_cand, best_d[sx0:sx1, sy0:sy1])
        dn = math.hypot(dx, dy)
        gx[sx0:sx1, sy0:sy1] = np.where(better, float(dx) / dn, gx[sx0:sx1, sy0:sy1])
        gy[sx0:sx1, sy0:sy1] = np.where(better, float(dy) / dn, gy[sx0:sx1, sy0:sy1])

    # Fallback for goal cell or isolated unreachable cell: point toward goal
    zero_m = (gx * gx + gy * gy) < 1e-4
    fx_g = gx0 - xs
    fy_g = gy0 - ys
    fn_g = np.hypot(fx_g, fy_g) + 1e-6
    gx = np.where(zero_m, fx_g / fn_g, gx).astype(np.float32)
    gy = np.where(zero_m, fy_g / fn_g, gy).astype(np.float32)

    # Fill any unreachable cells smoothly AFTER computing clean walkable gradients!
    # Keep unreachable cells >= 120m so start sampling (dg < 90m) NEVER spawns in disconnected dry pockets!
    valid = dist < 1e8
    max_v = float(dist[valid].max()) if valid.any() else 40.0
    euclid = np.hypot(xs - gx0, ys - gy0) * BLK
    dist = np.where(valid, dist, max(120.0, max_v + 25.0) + euclid)
    return dist.astype(np.float32), gx, gy


def make_ego_grid_offsets(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (fx, fy, wx, wy) each [21, 21] body-frame local coords (x=forward, y=left)."""
    half_k = S2_MAP_SZ // 2  # 10 -> [-10..+10]
    ar = torch.arange(-half_k, half_k + 1, dtype=torch.float32, device=device)
    gx, gy = torch.meshgrid(ar, ar, indexing="ij")  # gx=forward, gy=left
    return gx * S2_FINE_STEP, gy * S2_FINE_STEP, gx * S2_WIDE_STEP, gy * S2_WIDE_STEP


def build_s2_map_gpu(
    rx: torch.Tensor,
    ry: torch.Tensor,
    gz: torch.Tensor,
    yaw: torch.Tensor,
    goal_xyz: torch.Tensor,
    cid: torch.Tensor,
    mc_h: torch.Tensor,
    mc_fl: torch.Tensor,
    mc_side: torch.Tensor,
    grid_offsets: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mc_obs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build exact [B, 8, 21, 21] ego-centric multi-scale mountain map on GPU (with explicit tree/stump/overhang channels!)."""
    fx, fy, wx, wy = grid_offsets  # [21, 21]
    cy = torch.cos(yaw)[:, None, None]
    sy = torch.sin(yaw)[:, None, None]
    S = mc_side[cid]  # [B]
    half = 0.5 * S.float()[:, None, None]  # [B, 1, 1]
    Sf = S[:, None, None]
    cid3 = cid[:, None, None]

    def _sample(ox: torch.Tensor, oy: torch.Tensor):
        px = rx[:, None, None] + cy * ox[None] - sy * oy[None]
        py = ry[:, None, None] + sy * ox[None] + cy * oy[None]
        ix_raw = torch.floor(px / BLK + half).long()
        iy_raw = torch.floor(py / BLK + half).long()
        oob = (ix_raw < 5) | (iy_raw < 5) | (ix_raw >= Sf - 5) | (iy_raw >= Sf - 5)
        ix = ix_raw.clamp(min=0).minimum(Sf - 1)
        iy = iy_raw.clamp(min=0).minimum(Sf - 1)
        h = mc_h[cid3, ix, iy]
        fl = mc_fl[cid3, ix, iy] | oob
        ob = mc_obs[cid3, ix, iy] if mc_obs is not None else torch.zeros_like(fl)
        return h, fl, ob, px, py

    hf, flf, obf, _, _ = _sample(fx, fy)
    hw, flw, obw, pxw, pyw = _sample(wx, wy)

    dh_f = hf - gz[:, None, None]
    ch0 = (dh_f / 3.0).clamp(-1.5, 1.5)
    ch1 = flf.float()
    # Climbability channel: +1 = climbable 1-block NON-OBSTACLE step, -1 = unclimbable cliff/tree/stump/fluid, -0.5 = deep drop!
    climbable = ((dh_f > 0.30) & (dh_f <= 0.80) & (~flf) & (~obf)).float()
    wall_block = ((dh_f > 0.85) | flf | obf).float()
    steep_drop = ((dh_f < -1.15) & (~flf) & (~obf)).float()
    ch2 = climbable - wall_block - 0.5 * steep_drop

    ch3 = ((hw - gz[:, None, None]) / 10.0).clamp(-2.0, 2.0)
    ch4 = flw.float()
    d_robot = torch.hypot(goal_xyz[:, 0] - rx, goal_xyz[:, 1] - ry)[:, None, None]
    d_cell = torch.hypot(goal_xyz[:, 0:1, None] - pxw, goal_xyz[:, 1:2, None] - pyw)
    ch5 = ((d_robot - d_cell) / 15.0).clamp(-1.5, 1.5)
    # Explicit tree-trunk / wooden-stump / isolated-pillar / overhang obstacle channels!
    ch6 = obf.float()
    ch7 = obw.float()
    return torch.stack([ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7], dim=1)


def build_s2_map_cpu(
    rx: float,
    ry: float,
    gz: float,
    yaw: float,
    goal_xyz: tuple[float, float, float],
    h_sim: np.ndarray,
    is_fluid: np.ndarray,
    is_obstacle: np.ndarray | None = None,
) -> torch.Tensor:
    """Exact bit-for-bit CPU twin of build_s2_map_gpu returning [1, 8, 21, 21]."""
    S = h_sim.shape[0]
    mc_h = torch.from_numpy(h_sim).float()[None]
    mc_fl = torch.from_numpy(is_fluid).bool()[None]
    mc_obs = torch.from_numpy(is_obstacle).bool()[None] if is_obstacle is not None else None
    mc_side = torch.tensor([S], dtype=torch.long)
    dev = torch.device("cpu")
    return build_s2_map_gpu(
        torch.tensor([rx], dtype=torch.float32),
        torch.tensor([ry], dtype=torch.float32),
        torch.tensor([gz], dtype=torch.float32),
        torch.tensor([yaw], dtype=torch.float32),
        torch.tensor([goal_xyz], dtype=torch.float32),
        torch.tensor([0], dtype=torch.long),
        mc_h, mc_fl, mc_side,
        make_ego_grid_offsets(dev),
        mc_obs=mc_obs,
    )


def decode_s2_action(
    raw_act: torch.Tensor,
    cur_yaw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map raw 4-dim System 2 output -> 100% IN-DISTRIBUTION System 1 command manifold!

    CRITICAL INSIGHT: System 1 (P20) was trained ONLY on pure forward velocity (v_lat=0, v_fwd >= 0)
    aligned with cmd_yaw! Sending OOD v_lat or backwards v_fwd caused 83% falls.
      - u[:, 0] -> v_fwd in [0.35, 1.85] m/s (smooth walk -> jog -> climb -> sprint!)
      - u[:, 1] -> unused / reserved (v_lat = 0.0 ALWAYS for frozen S1 compatibility!)
      - u[:, 2] -> dyaw in [-0.48, +0.48] rad per 0.20s (smoothly interpolated over 10 S1 ticks!)
      - u[:, 3] -> stop/getup gate (>0.35 snaps v_fwd=0.0, dyaw=0.0 for clean Stand/0.000N GetUp!)
    Returns (vx_w, vy_w, cmd_yaw, v_fwd, dyaw, is_stop_bool).
    """
    u = torch.tanh(raw_act)
    is_stop = u[:, 3] > 0.0
    # v_fwd in [0.65, 1.85] m/s (1.25 center; 0.68 un-wedge / 0.85 pivot / 1.58 straight climb!)
    v_fwd = torch.where(is_stop, torch.zeros_like(u[:, 0]), 1.25 + 0.60 * u[:, 0])
    dyaw = torch.where(is_stop, torch.zeros_like(u[:, 2]), 0.48 * u[:, 2])
    cmd_yaw = cur_yaw + dyaw
    cy = torch.cos(cmd_yaw)
    sy = torch.sin(cmd_yaw)
    vx_w = v_fwd * cy
    vy_w = v_fwd * sy
    return vx_w, vy_w, cmd_yaw, v_fwd, dyaw, is_stop


class MountainSystem2Planner(nn.Module):
    """Lightweight 5 Hz Recurrent CNN+MLP System 2 Mountain Planner (~210k params, <0.15ms CPU)."""

    def __init__(self, hidden_dim: int = 192):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(S2_MAP_CH, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 21x21 -> 11x11
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 11x11 -> 6x6
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 6x6 -> 3x3
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        # Preserve spatial layout (3x3x64 -> flatten 576 -> 128) so left/right/front/back stays razor-sharp!
        self.cnn_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.vec_enc = nn.Sequential(
            nn.Linear(S2_VEC_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(192, hidden_dim)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, S2_ACT_DIM),
        )
        self.log_std = nn.Parameter(torch.full((S2_ACT_DIM,), math.log(0.28)))

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim + S2_PRIV_DIM, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

        # Gentle forward-moving initial bias (v_fwd ~ 1.32 m/s jog/climb, dyaw=0, stop_gate=-0.75 OFF)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        with torch.no_grad():
            self.actor[-1].bias.copy_(torch.tensor([0.30, 0.0, 0.0, -0.75]))

    def init_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch, self.hidden_dim, device=device)

    def encode(self, m_in: torch.Tensor, v_in: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        fm = self.cnn_proj(self.cnn(m_in))
        fv = self.vec_enc(v_in)
        return self.gru(torch.cat([fm, fv], dim=-1), h_in)

    def forward_actor(self, m_in: torch.Tensor, v_in: torch.Tensor, h_in: torch.Tensor):
        h_out = self.encode(m_in, v_in, h_in)
        mu = self.actor(h_out)
        std = self.log_std.clamp(-2.8, 0.1).exp().expand_as(mu)
        return torch.distributions.Normal(mu, std), h_out

    def forward_critic(self, h_out: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([h_out, priv], dim=-1)).squeeze(-1)

    def forward_seq(
        self,
        m_seq: torch.Tensor,     # [T, B, 6, 13, 13]
        v_seq: torch.Tensor,     # [T, B, 24]
        p_seq: torch.Tensor,     # [T, B, 10]
        d_seq: torch.Tensor,     # [T, B] float done AFTER step t (so masks step t+1!)
        h0: torch.Tensor,        # [B, H]
    ):
        T, B = m_seq.shape[:2]
        fm = self.cnn_proj(self.cnn(m_seq.reshape(T * B, S2_MAP_CH, S2_MAP_SZ, S2_MAP_SZ))).reshape(T, B, 128)
        fv = self.vec_enc(v_seq.reshape(T * B, S2_VEC_DIM)).reshape(T, B, 64)
        x = torch.cat([fm, fv], dim=-1)  # [T, B, 192]
        hs = []
        h = h0
        for t in range(T):
            h = self.gru(x[t], h)
            hs.append(h)
            h = h * (1.0 - d_seq[t, :, None])
        h_all = torch.stack(hs, dim=0)  # [T, B, H]
        mu = self.actor(h_all)
        std = self.log_std.clamp(-2.8, 0.1).exp().expand_as(mu)
        vals = self.critic(torch.cat([h_all, p_seq], dim=-1)).squeeze(-1)
        return torch.distributions.Normal(mu, std), vals
