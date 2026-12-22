"""SVM-LoopedMoE Architecture:
  1. 3-Encoder Shared 64-D Tanh Latent z:
       - E_track: Train-only Mocap Future Anchor (10 future frames -> 64-D tanh z_track)
       - E_vox:   3D Local Voxel+Ceiling Grid (4x17x17) + 15-D Foot Scan + 16-D Cmd + Proprio -> 64-D tanh z_vox
       - E_depth: 1:1 RealSense D435i Depth Camera (2x24x32) + 16-D Cmd + Proprio -> 64-D tanh z_depth
  2. Shared Factorized Looped MoE Motor Decoder (`LoopedMoEMotor`):
       - Reuses GatedSinkAttention, SparseSwiGLUMoE, AttnResidualGate, RMSNorm from gameborn/models.py
       - 8-step temporal history of [proprio(93), cmd(16), z(64)] -> 2-layer looped core (loops=3,
         8 SwiGLU experts top_k=2, dim=192, heads=4) -> 29-DoF real Unitree G1 PD targets
       - Built-in MoE load-balancing loss, anytime refinement loss, and per-expert utilization stats!
  3. Contact-Aware `DynamicsMoE` Differentiable World Model:
       - Exact GenCoordRep (68-D state -> 35-D accel deltas, substep_coeff=0.625)
       - TerrainProbe3D (body-capsule clearances + head-ceiling + 4-side torso wall clearances)
       - 4-Expert Top-2 SwiGLU MoE Dynamics Head so free-flight, flat stance, step-climb, wall-pinch,
         and fallen ground-contact regimes never interfere!
  4. Asymmetric Privileged Critic (`PrivilegedCritic`) for hybrid SHAC + PPO/AMP training.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gameborn.models import AttnResidualGate, GatedSinkAttention, RMSNorm, SparseSwiGLUMoE, SwiGLU, _sinusoidal_step
from experiments.supervisualmimic.models import GenCoordRep, RunningNorm, build_mlp


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn = nn.GroupNorm(min(8, c_out), c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.gn(self.conv(x)))


class TrackEncoder(nn.Module):
    """Train-only privileged Mocap Anchor encoder: future reference frames -> 64-D tanh latent."""

    def __init__(self, motion_goal_dim: int, latent_dim: int = 64, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        self.net = build_mlp(motion_goal_dim, hidden, latent_dim)

    def forward(self, motion_goal_norm: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(motion_goal_norm))


class Voxel3DEncoder(nn.Module):
    """Deployable Minecraft 3D Voxel+Ceiling encoder: (4, 17, 17) + foot_scan(15) + cmd(16) + proprio_ctx -> 64-D tanh."""

    def __init__(
        self,
        grid_side: int,
        foot_scan_dim: int,
        cmd_dim: int,
        proprio_dim: int,
        latent_dim: int = 64,
        feat_dim: int = 128,
        hidden: tuple[int, ...] = (512, 256),
    ):
        super().__init__()
        self.cnn = nn.Sequential(
            _ConvBlock(4, 24, stride=2),   # 17 -> 9
            _ConvBlock(24, 48, stride=2),  # 9 -> 5
            _ConvBlock(48, 64, stride=2),  # 5 -> 3
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, 4, grid_side, grid_side)).shape[1]
        self.vis_proj = nn.Sequential(nn.Linear(flat, feat_dim), nn.LayerNorm(feat_dim), nn.SiLU())
        self.head = build_mlp(feat_dim + foot_scan_dim + cmd_dim + proprio_dim, hidden, latent_dim)

    def forward(
        self,
        vox4: torch.Tensor,
        foot_scan: torch.Tensor,
        cmd_n: torch.Tensor,
        proprio_now: torch.Tensor,
    ) -> torch.Tensor:
        vis = self.vis_proj(self.cnn(vox4))
        return torch.tanh(self.head(torch.cat([vis, foot_scan, cmd_n, proprio_now], dim=-1)))


class DepthD435iEncoder(nn.Module):
    """Deployable RealSense D435i IRL Depth encoder: (2, 24, 32) + cmd(16) + proprio_ctx -> 64-D tanh."""

    def __init__(
        self,
        depth_h: int,
        depth_w: int,
        cmd_dim: int,
        proprio_dim: int,
        latent_dim: int = 64,
        feat_dim: int = 128,
        hidden: tuple[int, ...] = (512, 256),
    ):
        super().__init__()
        self.cnn = nn.Sequential(
            _ConvBlock(2, 24, stride=2),   # 24x32 -> 12x16
            _ConvBlock(24, 48, stride=2),  # 12x16 -> 6x8
            _ConvBlock(48, 64, stride=2),  # 6x8 -> 3x4
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, 2, depth_h, depth_w)).shape[1]
        self.vis_proj = nn.Sequential(nn.Linear(flat, feat_dim), nn.LayerNorm(feat_dim), nn.SiLU())
        self.head = build_mlp(feat_dim + cmd_dim + proprio_dim, hidden, latent_dim)

    def forward(
        self,
        depth2: torch.Tensor,
        cmd_n: torch.Tensor,
        proprio_now: torch.Tensor,
    ) -> torch.Tensor:
        vis = self.vis_proj(self.cnn(depth2))
        return torch.tanh(self.head(torch.cat([vis, cmd_n, proprio_now], dim=-1)))


class _LoopedMoECoreLayer(nn.Module):
    """AdaLN-conditioned GatedSinkAttention + SparseSwiGLUMoE layer."""

    def __init__(self, dim: int, heads: int, expert_hidden: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.n1 = RMSNorm(dim)
        self.attn = GatedSinkAttention(dim, heads)
        self.n2 = RMSNorm(dim)
        self.moe = SparseSwiGLUMoE(dim, expert_hidden, num_experts=num_experts, top_k=top_k)
        self.ada = nn.Linear(dim, 4 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, step_cond: torch.Tensor) -> torch.Tensor:
        s1, b1, s2, b2 = self.ada(step_cond).chunk(4, dim=-1)
        h1 = self.n1(x) * (1.0 + s1.unsqueeze(1)) + b1.unsqueeze(1)
        x = x + self.attn(h1)
        h2 = self.n2(x) * (1.0 + s2.unsqueeze(1)) + b2.unsqueeze(1)
        x = x + self.moe(h2)
        return x


class LoopedMoEMotor(nn.Module):
    """Shared Factorized Looped MoE Motor Decoder (2.5M params, fast 50 Hz real G1 deploy).

    Takes an H-step history sequence of proprio(93), current cmd(16), and shared 64-D latent z,
    runs `loops` recurrent passes through `core_layers` of GatedSinkAttention + 8-expert Top-2 SwiGLU MoE
    with AttnResidualGate depth-wise residual routing, and outputs 29-DoF PD action targets.
    """

    def __init__(
        self,
        proprio_dim: int,
        cmd_dim: int,
        latent_dim: int,
        action_dim: int,
        history_len: int = 8,
        dim: int = 192,
        heads: int = 4,
        core_layers: int = 2,
        num_experts: int = 8,
        top_k: int = 2,
        loops: int = 3,
    ):
        super().__init__()
        self.history_len = history_len
        self.dim = dim
        self.loops = loops
        self.core_layers = core_layers
        self.num_experts = num_experts
        self.action_dim = action_dim

        # Tokenize each history frame's proprio + fuse current (cmd, z) into a dedicated goal/latent token!
        # Sequence length = history_len + 1 tokens (0..H-1: temporal proprio tokens, H: goal+latent token).
        self.proprio_embed = nn.Linear(proprio_dim, dim)
        self.latent_embed = nn.Linear(latent_dim + cmd_dim + proprio_dim, dim)
        self.pos = nn.Parameter(torch.randn(1, history_len + 1, dim) * 0.02)

        self.step_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        expert_hidden = dim  # 8 experts x 192 hidden, top_k=2 active = 384 active SwiGLU width
        self.core = nn.ModuleList(
            [_LoopedMoECoreLayer(dim, heads, expert_hidden, num_experts=num_experts, top_k=top_k) for _ in range(core_layers)]
        )
        self.gates = nn.ModuleList([AttnResidualGate(dim, rank=24) for _ in range(core_layers)])
        self.coda_gate = AttnResidualGate(dim, rank=24)
        self.coda_norm = RMSNorm(dim)
        self.coda_ff = SwiGLU(dim, dim * 2)

        self.any_norm = RMSNorm(dim)
        self.any_head = nn.Linear(dim, action_dim)
        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, action_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.05)
        nn.init.zeros_(self.head.bias)
        nn.init.orthogonal_(self.any_head.weight, gain=0.05)
        nn.init.zeros_(self.any_head.bias)

        self.last_balance: torch.Tensor | None = None
        self.last_usage: torch.Tensor | None = None
        self.last_passes: list[torch.Tensor] = []

    def forward(
        self,
        hist_n: torch.Tensor,
        cmd_n: torch.Tensor,
        z: torch.Tensor,
        loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass -> (action (B, 29), aux_loss scalar = balance + anytime)."""
        B = hist_n.shape[0]
        p_tok = self.proprio_embed(hist_n)  # (B, H, D)
        g_tok = self.latent_embed(torch.cat([z, cmd_n, hist_n[:, -1]], dim=-1)).unsqueeze(1)  # (B, 1, D)
        e = torch.cat([p_tok, g_tok], dim=1) + self.pos.to(hist_n.dtype)  # (B, H+1, D)

        n_loops = self.loops if loops is None else loops
        last_outs: list[torch.Tensor] = []
        bal_losses: list[torch.Tensor] = []
        usages: list[torch.Tensor] = []
        probes: list[torch.Tensor] = []

        for k in range(n_loops):
            cond = self.step_proj(_sinusoidal_step(k + 1, self.dim, e.device, e.dtype)).expand(B, -1)
            x = e
            pass_outs: list[torch.Tensor] = []
            for blk, gate in zip(self.core, self.gates):
                if k == 0:
                    if pass_outs:
                        x = gate(x, torch.stack([e, *pass_outs], dim=1))
                else:
                    x = gate(x, torch.stack([e, *last_outs, *pass_outs], dim=1))
                x = blk(x, cond)
                pass_outs.append(x)
                bal_losses.append(blk.moe.balance_loss())
                if blk.moe.usage is not None:
                    usages.append(blk.moe.usage)
            last_outs = pass_outs
            probes.append(self.any_head(self.any_norm(x[:, -1])))

        coda_in = self.coda_gate(last_outs[-1], torch.stack([e, *last_outs], dim=1))
        coda_out = coda_in + self.coda_ff(self.coda_norm(coda_in))
        action = self.head(self.out_norm(coda_out[:, -1]))

        self.last_balance = torch.stack(bal_losses).mean() if bal_losses else e.new_zeros(())
        self.last_usage = torch.stack(usages).mean(dim=0) if usages else None
        self.last_passes = [*probes, action]

        # Anytime loss encourages intermediate loop passes to already approach final action smoothly
        tgt = action.detach()
        any_l = sum(((k + 1) / len(probes)) * (pr - tgt).square().mean() for k, pr in enumerate(probes)) / max(1, len(probes))
        return action, self.last_balance, any_l


class SVMLoopedMoEActor(nn.Module):
    """Complete 3-Encoder + Shared Looped MoE Policy with Stage-2 PPO log_std support!"""

    def __init__(
        self,
        proprio_dim: int,
        history_len: int,
        motion_goal_dim: int,
        grid_side: int,
        foot_scan_dim: int,
        depth_h: int,
        depth_w: int,
        cmd_dim: int,
        action_dim: int,
        latent_dim: int = 64,
        dim: int = 192,
        heads: int = 4,
        core_layers: int = 2,
        num_experts: int = 8,
        top_k: int = 2,
        loops: int = 3,
        latent_align_w: float = 0.25,
    ):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.history_len = history_len
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.latent_align_w = latent_align_w

        self.obs_norm = RunningNorm(proprio_dim)
        self.motion_goal_norm = RunningNorm(motion_goal_dim)
        self.cmd_norm = RunningNorm(cmd_dim)
        self.foot_norm = RunningNorm(foot_scan_dim)

        self.e_track = TrackEncoder(motion_goal_dim, latent_dim=latent_dim)
        self.e_vox = Voxel3DEncoder(grid_side, foot_scan_dim, cmd_dim, proprio_dim, latent_dim=latent_dim)
        self.e_depth = DepthD435iEncoder(depth_h, depth_w, cmd_dim, proprio_dim, latent_dim=latent_dim)
        self.motor = LoopedMoEMotor(
            proprio_dim=proprio_dim,
            cmd_dim=cmd_dim,
            latent_dim=latent_dim,
            action_dim=action_dim,
            history_len=history_len,
            dim=dim,
            heads=heads,
            core_layers=core_layers,
            num_experts=num_experts,
            top_k=top_k,
            loops=loops,
        )
        # Learnable action std for Stage-2 true-MuJoCo PPO exploration & Gaussian log_prob
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.6))

    def encode_all(
        self,
        hist_n: torch.Tensor,
        cmd_n: torch.Tensor,
        vox4: torch.Tensor,
        foot_scan_n: torch.Tensor,
        depth2: torch.Tensor,
        motion_goal_n: torch.Tensor | None = None,
        has_mocap: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        p_now = hist_n[:, -1]
        z_vox = self.e_vox(vox4, foot_scan_n, cmd_n, p_now)
        z_depth = self.e_depth(depth2, cmd_n, p_now)
        z_track = None
        if motion_goal_n is not None and has_mocap is not None and bool(has_mocap.any()):
            z_track = self.e_track(motion_goal_n)
        return z_track, z_vox, z_depth

    def forward_mixed(
        self,
        history: torch.Tensor,
        cmd: torch.Tensor,
        vox4: torch.Tensor,
        foot_scan: torch.Tensor,
        depth2: torch.Tensor,
        motion_goal: torch.Tensor,
        has_mocap: torch.Tensor,
        encoder_mode: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mixed 3-encoder forward pass with latent alignment!

        encoder_mode (B,) int64:
          0 = E_track (only valid when has_mocap=True; falls back to E_vox if free MC!)
          1 = E_vox
          2 = E_depth
        Returns: (action (B, 29), align_loss (B,), bal_loss scalar, any_loss scalar)
        """
        hist_n = self.obs_norm(history)
        cmd_n = self.cmd_norm(cmd)
        foot_n = self.foot_norm(foot_scan)
        mg_n = self.motion_goal_norm(motion_goal)

        B = history.shape[0]
        p_now = hist_n[:, -1]
        use_track = (encoder_mode == 0) & has_mocap
        use_depth = encoder_mode == 2
        use_vox = (~use_track) & (~use_depth)

        # Compute each encoder ONLY where needed (plus alignment target without grad!) -> 2x faster & half VRAM!
        z = torch.empty((B, self.latent_dim), device=history.device, dtype=p_now.dtype)
        align = torch.zeros(B, device=history.device, dtype=torch.float32)

        if bool(use_track.any()):
            z[use_track] = self.e_track(mg_n[use_track]).to(z.dtype)
        if bool(use_vox.any()):
            z_v = self.e_vox(vox4[use_vox], foot_n[use_vox], cmd_n[use_vox], p_now[use_vox])
            z[use_vox] = z_v.to(z.dtype)
            if self.training and self.latent_align_w > 0.0:
                vm = has_mocap[use_vox]
                if bool(vm.any()):
                    with torch.no_grad():
                        zt_tgt = self.e_track(mg_n[use_vox][vm])
                    align_v = torch.zeros(int(use_vox.sum().item()), device=history.device)
                    align_v[vm] = self.latent_align_w * ((z_v[vm].float() - zt_tgt.float()) ** 2).mean(dim=-1)
                    align[use_vox] = align_v
        if bool(use_depth.any()):
            z_d = self.e_depth(depth2[use_depth], cmd_n[use_depth], p_now[use_depth])
            z[use_depth] = z_d.to(z.dtype)
            if self.training and self.latent_align_w > 0.0:
                dm = has_mocap[use_depth]
                align_d = torch.zeros(int(use_depth.sum().item()), device=history.device)
                if bool(dm.any()):
                    with torch.no_grad():
                        zt_tgt = self.e_track(mg_n[use_depth][dm])
                    align_d[dm] = self.latent_align_w * ((z_d[dm].float() - zt_tgt.float()) ** 2).mean(dim=-1)
                if bool((~dm).any()):
                    with torch.no_grad():
                        zv_tgt = self.e_vox(vox4[use_depth][~dm], foot_n[use_depth][~dm], cmd_n[use_depth][~dm], p_now[use_depth][~dm])
                    align_d[~dm] = self.latent_align_w * ((z_d[~dm].float() - zv_tgt.float()) ** 2).mean(dim=-1)
                align[use_depth] = align_d

        action, bal_loss, any_loss = self.motor(hist_n, cmd_n, z)
        return action, align, bal_loss, any_loss

    def act_voxel(self, history: torch.Tensor, cmd: torch.Tensor, vox4: torch.Tensor, foot_scan: torch.Tensor) -> torch.Tensor:
        """Pure deployable 3D-voxel mode (Minecraft live bridge — ZERO mocap needed!)."""
        hist_n = self.obs_norm(history)
        cmd_n = self.cmd_norm(cmd)
        foot_n = self.foot_norm(foot_scan)
        z = self.e_vox(vox4, foot_n, cmd_n, hist_n[:, -1])
        act, _, _ = self.motor(hist_n, cmd_n, z)
        return act

    def act_depth(self, history: torch.Tensor, cmd: torch.Tensor, depth2: torch.Tensor) -> torch.Tensor:
        """Pure deployable 1:1 RealSense D435i IRL mode (real Unitree G1 — ZERO voxel/mocap needed!)."""
        hist_n = self.obs_norm(history)
        cmd_n = self.cmd_norm(cmd)
        z = self.e_depth(depth2, cmd_n, hist_n[:, -1])
        act, _, _ = self.motor(hist_n, cmd_n, z)
        return act

    def act_track(self, history: torch.Tensor, cmd: torch.Tensor, motion_goal: torch.Tensor) -> torch.Tensor:
        """Privileged mocap anchor upper-bound diagnostic."""
        hist_n = self.obs_norm(history)
        cmd_n = self.cmd_norm(cmd)
        z = self.e_track(self.motion_goal_norm(motion_goal))
        act, _, _ = self.motor(hist_n, cmd_n, z)
        return act


class DynamicsMoE(nn.Module):
    """Contact-Aware 4-Expert Top-2 SwiGLU World Model over GenCoordRep + TerrainProbe3D."""

    def __init__(
        self,
        rep: GenCoordRep,
        num_actions: int,
        sim_ctx_dim: int,
        terrain_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dim: int = 768,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        self.rep = rep
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer("action_offset", action_offset.clone().float())
        self.state_norm = RunningNorm(rep.rep_dim)
        self.action_norm = RunningNorm(num_actions)

        in_dim = rep.rep_dim + 2 * num_actions + sim_ctx_dim + terrain_dim
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # 4-expert Top-2 SwiGLU MoE residual layer specializes by contact/motion regime!
        self.moe = SparseSwiGLUMoE(hidden_dim, hidden_dim, num_experts=num_experts, top_k=top_k)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, rep.pred_dim)

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        return action * self.action_scale + self.action_offset

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        held_action: torch.Tensor,
        aux_state: torch.Tensor,
        sim_ctx: torch.Tensor,
        terrain_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sn = self.state_norm(rep_state)
        an = self.action_norm(self.proc(action))
        hn = self.action_norm(self.proc(held_action))
        h = self.stem(torch.cat([sn, an, hn, sim_ctx, terrain_feat], dim=-1))
        h = h + self.moe(h.unsqueeze(1)).squeeze(1)
        pred = self.head(self.out_norm(h))
        with torch.amp.autocast("cuda", enabled=False):
            return self.rep.apply_prediction(aux_state.float(), rep_state.float(), pred.float())

    def balance_loss(self) -> torch.Tensor:
        return self.moe.balance_loss()
