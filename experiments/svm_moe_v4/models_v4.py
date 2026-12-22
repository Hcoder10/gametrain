"""SVM-LoopedMoE v4 vs Normal SVM Baseline Models, Optimizers (Muon+Adam), & ReturnSampler.

Converged Architecture Lock (co-designed with GPT 6.3 Astra xhigh):
  Shared across BOTH arms (100% matched!):
    - `DynamicsV4`: Official (2048, 2048, 2048) MLP + RunningNorm + exact 0.625 GenCoordRep +
      differentiable TerrainProbe + action delay support!
    - `TrackEncoder` (`E_track`): Official (2048, 1024, 512, 256) -> 64-D tanh latent `z64`!
    - `DepthEncoderBase`: Official unpooled Conv(5,s2)->Conv(3,s2)->Conv(3,s2)->Flatten->Linear(5632,128)
      + 15-dim direction cmd + full 10-step proprio history -> (2048, 1024, 512, 256) -> `z64`!
    - `ReturnSamplerV4`: Exact official ReturnSampler(steepness=25.0, explore=0.5, keep=0.1)!
    - `build_svm_optimizers`: Exact official Muon (hidden 2D Linear weights) + fused Adam!

  Difference ONLY in the two experimental hypotheses of `SVM-LoopedMoE v4`:
    1. Causal exposure-aligned `DepthEgoMap` (`32x32` 5-ch) encoded via unpooled `8x8` MapCNN
       (`Conv(5->16,s2)->SiLU->Conv(16->32,s2)->SiLU->Flatten(2048)->Linear(2048,128)` with ZERO-INIT
       residual `visual128 = depth128 + map_proj(map_feat)`) inside `E_vis`!
    2. Factorized Soft-Gated Looped-MoE Motor (`768`-wide, `4 x 192` packed SwiGLU experts,
       dense softmax gating, `2` weight-tied refinement loops, zero-init router & loop embeddings)
       — 10.5% FEWER MACs than Normal SVM's `2048->1024->512->256` MLP motor, smooth BPTT gradients,
       identical `z64` interface (ZERO `E_track` dummy token mismatch!)!
"""
from __future__ import annotations

from collections.abc import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.supervisualmimic.models import GenCoordRep, RunningNorm, build_mlp

DIRECTION_DIM = 15


class DynamicsV4(nn.Module):
    """Exact official SuperVisualMimic (2048, 2048, 2048) differentiable World Model."""

    def __init__(
        self,
        rep: GenCoordRep,
        num_actions: int,
        sim_ctx_dim: int,
        terrain_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
        delayed: bool = True,
    ):
        super().__init__()
        self.rep = rep
        self.delayed = delayed
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer("action_offset", action_offset.clone().float())
        self.state_norm = RunningNorm(rep.rep_dim)
        self.action_norm = RunningNorm(num_actions)

        in_dim = rep.rep_dim + num_actions * (2 if delayed else 1) + sim_ctx_dim + terrain_dim
        self.mlp = build_mlp(in_dim, hidden_dims, rep.pred_dim)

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
        if self.delayed:
            hn = self.action_norm(self.proc(held_action))
            x = torch.cat([sn, an, hn, sim_ctx, terrain_feat], dim=-1)
        else:
            x = torch.cat([sn, an, sim_ctx, terrain_feat], dim=-1)
        pred = self.mlp(x)
        with torch.amp.autocast("cuda", enabled=False):
            return self.rep.apply_prediction(aux_state.float(), rep_state.float(), pred.float())


class OfficialDepthEncoderV4(nn.Module):
    """Official SVM unpooled DepthEncoder (+ optional zero-init unpooled 8x8 Causal EgoMap residual!)."""

    def __init__(
        self,
        depth_shape: tuple[int, int],
        cmd_dim: int,
        proprio_dim: int,
        history_len: int,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
        latent_dim: int = 64,
        feature_dim: int = 128,
        use_egomap: bool = False,
        map_side: int = 32,
    ):
        super().__init__()
        self.use_egomap = use_egomap
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.ELU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            d_flat = self.cnn(torch.zeros(1, 1, *depth_shape)).shape[1]
        self.project = nn.Linear(d_flat, feature_dim)

        if use_egomap:
            # Preserves full 8x8 spatial feature grid (ZERO pooling blur!)
            self.map_cnn = nn.Sequential(
                nn.Conv2d(5, 16, kernel_size=3, stride=2, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(inplace=True),
                nn.Flatten(),
            )
            with torch.no_grad():
                m_flat = self.map_cnn(torch.zeros(1, 5, map_side, map_side)).shape[1]
            self.map_project = nn.Linear(m_flat, feature_dim)
            # Zero-init map residual so v4 starts clean and adds exposure-aligned spatial memory!
            nn.init.zeros_(self.map_project.weight)
            nn.init.zeros_(self.map_project.bias)
        else:
            self.map_cnn = None
            self.map_project = None

        self.mlp = build_mlp(feature_dim + cmd_dim + history_len * proprio_dim, hidden_dims, latent_dim)

    def embed(self, depth1: torch.Tensor, cmd: torch.Tensor, ego_map5: torch.Tensor | None = None) -> torch.Tensor:
        feat = F.elu(self.project(self.cnn(depth1)))
        if self.use_egomap and ego_map5 is not None and self.map_cnn is not None and self.map_project is not None:
            feat = feat + self.map_project(self.map_cnn(ego_map5))
        return torch.cat([feat, cmd], dim=-1)

    def head(self, emb: torch.Tensor, hist_flat: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([emb, hist_flat], dim=-1))


class PackedSoftLoopedMoEMotorV4(nn.Module):
    """Astra-converged 768-wide Factorized Soft-Gated Looped-MoE Motor (4x192 packed SwiGLU, 2 loops).

    - 10.5% FEWER MACs than Normal SVM's (2048, 1024, 512, 256) MLP decoder!
    - Dense softmax gating -> 100% smooth BPTT gradients, ZERO discrete router discontinuities!
    - 2 large packed GEMMs per loop -> ultra-fast torch.compile & Muon on `up`, `down`, `head[0]`!
    """

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        width: int = 768,
        num_experts: int = 4,
        expert_dim: int = 192,
        loops: int = 2,
    ):
        super().__init__()
        self.width = width
        self.num_experts = num_experts
        self.expert_dim = expert_dim
        self.loops = loops

        self.stem = nn.Linear(in_dim, width)
        self.norm = nn.RMSNorm(width)
        self.loop_embed = nn.Parameter(torch.zeros(loops, width))
        # Packed expert projections (2 large GEMMs per loop, eligible for Muon!)
        self.up = nn.Linear(width, 2 * num_experts * expert_dim, bias=False)
        self.router = nn.Linear(width, num_experts)
        self.down = nn.Linear(num_experts * expert_dim, width, bias=False)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

        self.head = nn.Sequential(
            nn.Linear(width, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
        )
        self.last_gate_mean: torch.Tensor | None = None
        self.last_lb_loss: torch.Tensor | None = None

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x_in))
        E, D = self.num_experts, self.expert_dim
        gate_acc = None
        lb_acc = x_in.new_zeros((), dtype=torch.float32)
        for i in range(self.loops):
            x = self.norm(h + self.loop_embed[i])
            ab = self.up(x).view(-1, E, 2, D)
            a, b = ab.unbind(dim=2)
            g = self.router(x).float().softmax(dim=-1)
            gm = g.mean(dim=0)
            lb_acc = lb_acc + ((gm - (1.0 / float(E))) ** 2).sum()
            y = F.silu(a) * b * (float(E) * g.to(x.dtype).unsqueeze(-1))
            h = h + 0.5 * self.down(y.reshape(-1, E * D))
            if not torch.compiler.is_compiling():
                gm_d = gm.detach()
                gate_acc = gm_d if gate_acc is None else (gate_acc + gm_d)
        if gate_acc is not None:
            self.last_gate_mean = gate_acc / float(self.loops)
        self.last_lb_loss = lb_acc / float(self.loops)
        return self.head(h)


class UnifiedSVMActorV4(nn.Module):
    """Unified Actor supporting BOTH:
      - `arch='svm_baseline'`: Exact official SuperVisualMimic MultiEncoderAE (MLP motor, depth-only!)
      - `arch='looped_moe_v4'`: SVM-LoopedMoE v4 (Causal EgoMap residual + 2-loop 4x192 Soft-MoE motor!)
    Identical `z64` interface, identical `E_track`, identical latent-BC loss!
    """

    def __init__(
        self,
        arch: str,
        proprio_dim: int,
        history_len: int,
        motion_goal_dim: int,
        depth_shape: tuple[int, int] = (58, 87),
        cmd_dim: int = DIRECTION_DIM,
        action_dim: int = 29,
        latent_dim: int = 64,
        hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
        latent_bc_weight: float = 0.1,
        map_side: int = 32,
        moe_width: int = 768,
        moe_experts: int = 4,
        moe_expert_dim: int = 192,
        moe_loops: int = 2,
    ):
        super().__init__()
        assert arch in ("svm_baseline", "looped_moe_v4"), f"Unknown arch: {arch}"
        self.arch = arch
        self.use_egomap = (arch == "looped_moe_v4")
        self.proprio_dim = proprio_dim
        self.history_len = history_len
        self.latent_dim = latent_dim
        self.latent_bc_weight = latent_bc_weight

        self.obs_norm = RunningNorm(proprio_dim)
        self.motion_goal_norm = RunningNorm(motion_goal_dim)

        self.e_track = build_mlp(motion_goal_dim, hidden_dims, latent_dim)
        self.e_vis = OfficialDepthEncoderV4(
            depth_shape=depth_shape,
            cmd_dim=cmd_dim,
            proprio_dim=proprio_dim,
            history_len=history_len,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            feature_dim=128,
            use_egomap=self.use_egomap,
            map_side=map_side,
        )

        motor_in = latent_dim + history_len * proprio_dim
        if arch == "svm_baseline":
            self.motor = build_mlp(motor_in, hidden_dims, action_dim)
        else:
            self.motor = PackedSoftLoopedMoEMotorV4(
                in_dim=motor_in,
                action_dim=action_dim,
                width=moe_width,
                num_experts=moe_experts,
                expert_dim=moe_expert_dim,
                loops=moe_loops,
            )

    def forward_mixed(
        self,
        history: torch.Tensor,
        motion_goal: torch.Tensor,
        depth1_vis: torch.Tensor,
        cmd_vis: torch.Tensor,
        ego_map5_vis: torch.Tensor | None,
        n_anchor: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact official MultiEncoderAE mixed forward!

        NOTE: `depth1_vis`, `cmd_vis`, `ego_map5_vis` have batch size `B - n_anchor` (vision slot ONLY!).
        Returns: `(action (B, 29), bc_loss (B,))` where `bc_loss` is exact `0.1 * MSE(z_vis, z_track.detach())`
        with `hist_flat.detach()` so BC NEVER drags `obs_norm` or `motor` off-policy!
        """
        B = history.shape[0]
        hist_n = self.obs_norm(history)
        hist_flat = hist_n.reshape(B, -1)
        mg_n = self.motion_goal_norm(motion_goal)

        z_parts = []
        bc_loss = torch.zeros(B, device=history.device, dtype=torch.float32)

        if n_anchor > 0:
            z_a = torch.tanh(self.e_track(mg_n[:n_anchor]))
            z_parts.append(z_a)
        if n_anchor < B:
            emb = self.e_vis.embed(depth1_vis, cmd_vis, ego_map5_vis if self.use_egomap else None)
            z_v = torch.tanh(self.e_vis.head(emb, hist_flat[n_anchor:]))
            z_parts.append(z_v)
            if self.training and self.latent_bc_weight > 0.0 and n_anchor > 0:
                z_v_bc = torch.tanh(self.e_vis.head(emb, hist_flat[n_anchor:].detach()))
                with torch.no_grad():
                    z_a_tgt = torch.tanh(self.e_track(mg_n[n_anchor:].detach()))
                bc_loss[n_anchor:] = self.latent_bc_weight * ((z_v_bc.float() - z_a_tgt.float()) ** 2).mean(dim=-1)

        z = torch.cat(z_parts, dim=0)
        act = self.motor(torch.cat([z, hist_flat], dim=-1))
        if self.training and isinstance(self.motor, PackedSoftLoopedMoEMotorV4) and self.motor.last_lb_loss is not None:
            bc_loss = bc_loss + 0.005 * self.motor.last_lb_loss
        return act, bc_loss

    def act_vision(
        self,
        history: torch.Tensor,
        depth1: torch.Tensor,
        cmd: torch.Tensor,
        ego_map5: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure deployable visual inference — ZERO reference motion, ZERO privileged voxels!"""
        B = history.shape[0]
        hist_flat = self.obs_norm(history).reshape(B, -1)
        emb = self.e_vis.embed(depth1, cmd, ego_map5 if self.use_egomap else None)
        z = torch.tanh(self.e_vis.head(emb, hist_flat))
        return self.motor(torch.cat([z, hist_flat], dim=-1))

    def act_track(self, history: torch.Tensor, motion_goal: torch.Tensor) -> torch.Tensor:
        B = history.shape[0]
        hist_flat = self.obs_norm(history).reshape(B, -1)
        z = torch.tanh(self.e_track(self.motion_goal_norm(motion_goal)))
        return self.motor(torch.cat([z, hist_flat], dim=-1))


def build_svm_optimizers(
    modules: Sequence[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    device: str = "cuda:0",
) -> list[torch.optim.Optimizer]:
    """Exact official SVM optimizer partition: Muon on hidden 2D Linear weights + fused Adam on rest!

    Covers BOTH `nn.Sequential` hidden Linear layers (Dynamics, E_track, E_vis MLP, SVM motor, Critic)
    AND `PackedSoftLoopedMoEMotorV4`'s packed hidden projection matrices (`up`, `down`, `head[0]`)!
    """
    hidden: list[torch.nn.Parameter] = []
    hidden_ids: set[int] = set()

    def _add(p: torch.nn.Parameter):
        if p.ndim == 2 and id(p) not in hidden_ids:
            hidden.append(p)
            hidden_ids.add(id(p))

    for module in modules:
        for sub in module.modules():
            if isinstance(sub, nn.Sequential):
                lins = [m for m in sub if isinstance(m, nn.Linear)]
                for lin in lins[1:-1]:
                    _add(lin.weight)
            elif isinstance(sub, PackedSoftLoopedMoEMotorV4):
                _add(sub.up.weight)
                _add(sub.down.weight)
                _add(sub.head[0].weight)

    rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
    is_cuda = torch.device(device).type == "cuda"
    adam = torch.optim.Adam(rest, lr=lr, betas=betas, fused=is_cuda)
    if not hidden or not hasattr(torch.optim, "Muon"):
        return [adam]
    muon = torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")
    return [adam, muon]


class ReturnSamplerV4:
    """Exact official SuperVisualMimic ReturnSampler (steepness=25.0, explore=0.5, keep=0.1).

    Measures per-bin discounted return V[b] across the entire training motion timeline and
    focuses 40% of resets onto the exact failing obstacle-contact windows + 10% anti-forgetting keep!
    """

    def __init__(
        self,
        bin_count: int,
        frame_count: int,
        num_envs: int,
        max_step_reward: float,
        device: torch.device,
        gamma: float = 0.99,
        horizon: int = 20,
        memory: int = 256,
        steepness: float = 25.0,
        explore: float = 0.5,
        keep: float = 0.1,
    ):
        self.bin_count = int(bin_count)
        self.frame_count = int(frame_count)
        self.gamma = float(gamma)
        self.horizon = int(horizon)
        self.memory = float(memory)
        self.steepness = float(steepness)
        self.explore = float(explore)
        self.keep = float(keep)
        self.v_max = float(max_step_reward) / (1.0 - self.gamma)

        self.value = torch.full((self.bin_count,), self.v_max, device=device)
        self.count = torch.zeros(self.bin_count, device=device)
        self.effort = torch.zeros(self.bin_count, dtype=torch.float64, device=device)
        self.probs = torch.full((self.bin_count,), 1.0 / self.bin_count, device=device)

        shape = (num_envs, self.horizon)
        self._frames = torch.zeros(shape, dtype=torch.long, device=device)
        self._rewards = torch.zeros(shape, device=device)
        self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
        self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
        self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
        self._step = 0

    def _bins(self, frames: torch.Tensor) -> torch.Tensor:
        return (frames * self.bin_count // self.frame_count).clamp(0, self.bin_count - 1)

    @torch.no_grad()
    def record(
        self,
        frames: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        clip_end: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> bool:
        col = self._step
        self._frames[:, col] = frames
        self._rewards[:, col] = rewards
        self._terminated[:, col] = terminated
        self._clip_end[:, col] = clip_end
        self._timed_out[:, col] = timed_out
        self._step += 1
        if self._step < self.horizon:
            return False
        self._step = 0
        self._update()
        self.probs = self._distribution()
        return True

    @torch.no_grad()
    def _update(self) -> None:
        dones = self._terminated | self._clip_end | self._timed_out
        next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
        next_value = torch.where(
            self._terminated,
            torch.zeros_like(self._rewards),
            torch.where(self._clip_end, self.value.mean(), self.value[self._bins(next_frames)]),
        )
        returns = torch.empty_like(self._rewards)
        next_ret = next_value[:, -1]
        for t in reversed(range(self.horizon)):
            next_ret = torch.where(dones[:, t], next_value[:, t], next_ret)
            returns[:, t] = self._rewards[:, t] + self.gamma * next_ret
            next_ret = returns[:, t]

        num_envs, H = dones.shape
        episode = torch.cumsum(dones.long(), dim=1) - dones.long()
        envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
        key = (envs * H + episode) * self.bin_count + self._bins(self._frames)
        keys, inverse, visits = torch.unique(key.reshape(-1), return_inverse=True, return_counts=True)
        samples = torch.zeros(keys.numel(), device=returns.device)
        samples.scatter_add_(0, inverse, returns.reshape(-1))
        samples /= visits
        bins = keys % self.bin_count
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.memory) + new
        self.value = torch.where(new > 0, self.value + (total - new * self.value) / self.count, self.value)

    @torch.no_grad()
    def _distribution(self) -> torch.Tensor:
        focus = torch.softmax(-self.steepness * self.value / self.v_max, dim=0)
        self.effort += focus.double().square()
        keep = (self.effort / self.effort.sum().clamp(min=1e-12)).float()
        explore = self.explore / self.bin_count
        p = explore + (1.0 - self.explore - self.keep) * focus + self.keep * keep
        return p / p.sum()

    @torch.no_grad()
    def sample_frames(self, k: int, clip_starts: torch.Tensor, clip_ends: torch.Tensor, frame_to_clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample `k` `(clip_id, frame_id)` pairs according to current ReturnSampler bin distribution!"""
        bins = torch.multinomial(self.probs, k, replacement=True)
        bin_lo = (bins * self.frame_count) // self.bin_count
        bin_hi = ((bins + 1) * self.frame_count) // self.bin_count
        span = (bin_hi - bin_lo).clamp(min=1)
        fids = bin_lo + (torch.rand(k, device=bins.device) * span.float()).long()
        fids = fids.clamp(0, self.frame_count - 1)
        cids = frame_to_clip[fids]
        # Keep at least 20 frames before clip end so imagined rollouts don't start dead!
        max_f = (clip_ends[cids] - 20).clamp(min=clip_starts[cids])
        fids = torch.minimum(fids, max_f)
        return cids, fids
