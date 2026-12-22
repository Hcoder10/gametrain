"""SuperVisualMimic-Minecraft models: GenCoordRep, Dynamics, MultiEncoderAE, Critic.

Faithful to SuperVisualMimic (2026) with:
- GenCoordRepresentation (68-dim rep_state, 35-dim accel delta, substep_coeff=0.625)
- Action-delay-aware Dynamics MLP + TerrainProbe clearance/normal features
- MultiEncoderAE: 50% Motion Tracker anchor + 50% Perceptive (egocentric heightmap + command + 10-step proprio)
  sharing a 32-dim tanh latent and motor decoder, with latent alignment BC loss (0.1 * MSE).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from .kinematics import (
    DiffFK,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_integrate,
    quat_inv,
    quat_mul,
    quat_to_rot6d,
    rotation_error_angle,
    yaw_quat,
)


class RunningNorm(nn.Module):
    """Welford running mean/std normalizer."""

    def __init__(self, dim: int, eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).float()
        n = flat.shape[0]
        if n == 0:
            return
        b_mean = flat.mean(dim=0)
        b_var = flat.var(dim=0, unbiased=False)
        tot = self.count + n
        delta = b_mean - self.mean
        new_mean = self.mean + delta * (n / tot)
        m_a = self.var * self.count
        m_b = b_var * n
        m2 = m_a + m_b + (delta * delta) * (self.count * n / tot)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / tot).clamp(min=1e-6))
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


def build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    c = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(c, h), nn.LayerNorm(h), nn.GELU()]
        c = h
    layers.append(nn.Linear(c, out_dim))
    return nn.Sequential(*layers)


class GenCoordRep(nn.Module):
    """Exact SuperVisualMimic generalized-coordinate representation for 29-DOF G1."""

    def __init__(
        self,
        num_joints: int,
        default_q: torch.Tensor,
        soft_lo: torch.Tensor,
        soft_hi: torch.Tensor,
        fk: DiffFK,
        dt: float = 0.02,
        decimation: int = 4,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.dt = dt
        self.substep_coeff = (decimation + 1) / (2.0 * decimation)
        self.rep_dim = 10 + 2 * num_joints  # [z(1), g_b(3), v_b(3), w_b(3), qj(29), vj(29)] = 68
        self.pred_dim = 6 + num_joints  # [dv_b(3), dw_b(3), dvj(29)] = 35
        self.proprio_dim = 6 + 3 * num_joints  # [g_b(3), w_b(3), qj-def(29), vj(29), last_act(29)] = 93
        self.fk = fk
        self.register_buffer("default_q", default_q.clone().float())
        self.register_buffer("soft_lo", soft_lo.clone().float())
        self.register_buffer("soft_hi", soft_hi.clone().float())
        # Bryson's rule weights: 1 / nominal_error^2
        self.loss_weights = {
            "root_pos": 1.0 / (0.01 ** 2),
            "root_ori": 1.0 / (0.02 ** 2),
            "joint_pos": 1.0 / (0.1 ** 2),
            "joint_vel": 1.0 / (3.14 ** 2),
        }

    def represent(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        root_lin_vel: torch.Tensor,
        root_ang_vel: torch.Tensor,
        qj: torch.Tensor,
        vj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        world_down = torch.zeros_like(root_pos)
        world_down[..., 2] = -1.0
        g_b = quat_apply_inverse(root_quat, world_down)
        v_b = quat_apply_inverse(root_quat, root_lin_vel)
        w_b = quat_apply_inverse(root_quat, root_ang_vel)
        aux = torch.cat([root_pos, root_quat], dim=-1)
        rep = torch.cat([root_pos[..., 2:3], g_b, v_b, w_b, qj, vj], dim=-1)
        return aux, rep

    def decompose(self, rep: torch.Tensor):
        N = self.num_joints
        z = rep[..., 0:1]
        g_b = rep[..., 1:4]
        v_b = rep[..., 4:7]
        w_b = rep[..., 7:10]
        qj = rep[..., 10 : 10 + N]
        vj = rep[..., 10 + N : 10 + 2 * N]
        return z, g_b, v_b, w_b, qj, vj

    def apply_prediction(
        self, aux: torch.Tensor, rep: torch.Tensor, pred: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = self.num_joints
        c = self.substep_coeff
        dt = self.dt
        _, _, v_b, w_b, qj, vj = self.decompose(rep)
        dv_b = pred[..., 0:3]
        dw_b = pred[..., 3:6]
        dvj = pred[..., 6 : 6 + N]

        next_v_cur = v_b + dv_b
        next_w_cur = w_b + dw_b
        next_vj = vj + dvj
        next_qj = qj + (vj + c * dvj) * dt

        root_pos = aux[..., :3]
        root_quat = aux[..., 3:7]
        v_global = quat_apply(root_quat, next_v_cur)
        w_global = quat_apply(root_quat, next_w_cur)
        v_pose = quat_apply(root_quat, v_b + c * dv_b)
        w_pose = quat_apply(root_quat, w_b + c * dw_b)
        next_root_pos = root_pos + v_pose * dt
        next_root_quat = quat_integrate(root_quat, w_pose, dt)

        next_v_b = quat_apply_inverse(next_root_quat, v_global)
        next_w_b = quat_apply_inverse(next_root_quat, w_global)
        world_down = torch.zeros_like(v_global)
        world_down[..., 2] = -1.0
        next_g_b = quat_apply_inverse(next_root_quat, world_down)

        next_aux = torch.cat([next_root_pos, next_root_quat], dim=-1)
        next_rep = torch.cat(
            [next_root_pos[..., 2:3], next_g_b, next_v_b, next_w_b, next_qj, next_vj],
            dim=-1,
        )
        return next_aux, next_rep

    def loss_blocks(self, rep: torch.Tensor, aux: torch.Tensor) -> dict[str, torch.Tensor]:
        _, _, _, _, qj, vj = self.decompose(rep)
        rot = matrix_from_quat(aux[..., 3:7]).flatten(-2, -1) * math.sqrt(0.5)
        return {"root_pos": aux[..., :3], "root_ori": rot, "joint_pos": qj, "joint_vel": vj}

    def proprio(self, rep: torch.Tensor, last_action: torch.Tensor, noisy: bool = False) -> torch.Tensor:
        _, g_b, _, w_b, qj, vj = self.decompose(rep)
        if noisy:
            g_b = g_b + (torch.rand_like(g_b) * 2.0 - 1.0) * 0.05
            w_b = w_b + (torch.rand_like(w_b) * 2.0 - 1.0) * 0.20
            qj_o = (qj - self.default_q) + (torch.rand_like(qj) * 2.0 - 1.0) * 0.01
            vj_o = vj + (torch.rand_like(vj) * 2.0 - 1.0) * 0.50
        else:
            qj_o = qj - self.default_q
            vj_o = vj
        return torch.cat([g_b, w_b, qj_o, vj_o, last_action], dim=-1)

    def tracking_reward(
        self,
        aux: torch.Tensor,
        rep: torch.Tensor,
        action: torch.Tensor,
        last_action: torch.Tensor,
        tgt_body_pos: torch.Tensor,
        tgt_body_quat: torch.Tensor,
        tgt_body_lin_vel: torch.Tensor,
        tgt_body_ang_vel: torch.Tensor,
    ) -> torch.Tensor:
        """Exact SuperVisualMimic Gaussian-kernel tracking reward with root xy+yaw re-anchoring."""
        _, _, v_b, w_b, qj, vj = self.decompose(rep)
        rpos, rquat = aux[..., :3], aux[..., 3:7]
        pred_pos, pred_quat, pred_lv, pred_av = self.fk(
            rpos, rquat, qj, quat_apply(rquat, v_b), quat_apply(rquat, w_b), vj
        )
        pred_rmat = matrix_from_quat(pred_quat)

        # Re-anchor target bodies to predicted root xy + yaw
        anchor_pos = tgt_body_pos[:, 0:1, :]
        delta_pos = torch.cat([rpos[:, :2], tgt_body_pos[:, 0, 2:3]], dim=-1)
        delta_q = yaw_quat(quat_mul(rquat, quat_inv(tgt_body_quat[:, 0, :])))
        delta_mat = matrix_from_quat(delta_q).unsqueeze(1)
        rel_pos = tgt_body_pos - anchor_pos
        re_pos = delta_pos.unsqueeze(1) + torch.matmul(delta_mat, rel_pos.unsqueeze(-1)).squeeze(-1)
        re_mat = torch.matmul(delta_mat, matrix_from_quat(tgt_body_quat))

        root_pos_err = ((pred_pos[:, 0, :] - tgt_body_pos[:, 0, :]) ** 2).sum(-1)
        root_ori_err = rotation_error_angle(pred_rmat[:, 0], matrix_from_quat(tgt_body_quat[:, 0])) ** 2
        body_pos_err = ((pred_pos - re_pos) ** 2).sum(-1).mean(-1)
        body_ori_err = (rotation_error_angle(pred_rmat, re_mat) ** 2).mean(-1)
        body_lv_err = ((pred_lv - tgt_body_lin_vel) ** 2).sum(-1).mean(-1)
        body_av_err = ((pred_av - tgt_body_ang_vel) ** 2).sum(-1).mean(-1)

        r = (
            0.5 * torch.exp(-root_pos_err / (0.3 ** 2))
            + 0.5 * torch.exp(-root_ori_err / (0.4 ** 2))
            + 1.0 * torch.exp(-body_pos_err / (0.3 ** 2))
            + 1.0 * torch.exp(-body_ori_err / (0.4 ** 2))
            + 1.0 * torch.exp(-body_lv_err / (1.0 ** 2))
            + 1.0 * torch.exp(-body_av_err / (3.14 ** 2))
        )
        action_rate = ((action - last_action) ** 2).sum(-1)
        jlim = ((self.soft_lo - qj).clamp(min=0.0) + (qj - self.soft_hi).clamp(min=0.0)).sum(-1)
        return self.dt * (r - 0.1 * action_rate - 2.0 * jlim)


class Dynamics(nn.Module):
    """Action-delay-aware differentiable forward model with TerrainProbe inputs."""

    def __init__(
        self,
        rep: GenCoordRep,
        num_actions: int,
        sim_ctx_dim: int,
        terrain_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...] = (1024, 1024, 1024),
    ):
        super().__init__()
        self.rep = rep
        self.register_buffer("action_scale", action_scale.clone().float())
        self.register_buffer("action_offset", action_offset.clone().float())
        self.state_norm = RunningNorm(rep.rep_dim)
        self.action_norm = RunningNorm(num_actions)
        in_dim = rep.rep_dim + 2 * num_actions + sim_ctx_dim + terrain_dim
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
        hn = self.action_norm(self.proc(held_action))
        pred = self.mlp(torch.cat([sn, an, hn, sim_ctx, terrain_feat], dim=-1))
        return self.rep.apply_prediction(aux_state, rep_state, pred)


class PerceptiveEncoder(nn.Module):
    """Deployable perceptive encoder: 17x17 egocentric heightmap CNN + command + 10-frame proprio -> latent."""

    def __init__(
        self,
        grid_side: int,
        cmd_dim: int,
        proprio_dim: int,
        history_len: int,
        hidden_dims: tuple[int, ...],
        latent_dim: int,
        feat_dim: int = 128,
    ):
        super().__init__()
        self.grid_side = grid_side
        self.n_pix = grid_side * grid_side
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ELU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.cnn(torch.zeros(1, 1, grid_side, grid_side)).shape[1]
        self.proj = nn.Linear(flat, feat_dim)
        self.mlp = build_mlp(feat_dim + cmd_dim + history_len * proprio_dim, hidden_dims, latent_dim)

    def embed(self, hmap: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        img = hmap.reshape(-1, 1, self.grid_side, self.grid_side)
        feat = torch.nn.functional.elu(self.proj(self.cnn(img)))
        return torch.cat([feat, cmd], dim=-1)

    def head(self, emb: torch.Tensor, hist_flat: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([emb, hist_flat], dim=-1))


class MultiEncoderAE(nn.Module):
    """SuperVisualMimic MultiEncoderAE: Motion Anchor + Deployable Perceptive Encoder + Shared Decoder."""

    def __init__(
        self,
        proprio_dim: int,
        history_len: int,
        motion_goal_dim: int,
        grid_side: int,
        cmd_dim: int,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dims: tuple[int, ...] = (1024, 512, 256),
        latent_bc_weight: float = 0.1,
    ):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.history_len = history_len
        self.latent_dim = latent_dim
        self.latent_bc_weight = latent_bc_weight

        self.obs_norm = RunningNorm(proprio_dim)
        self.motion_goal_norm = RunningNorm(motion_goal_dim)
        self.cmd_norm = RunningNorm(cmd_dim)

        self.motion_enc = build_mlp(motion_goal_dim, hidden_dims, latent_dim)
        self.perc_enc = PerceptiveEncoder(grid_side, cmd_dim, proprio_dim, history_len, hidden_dims, latent_dim)
        self.decoder = build_mlp(latent_dim + history_len * proprio_dim, hidden_dims, action_dim)

    def forward_mixed(
        self,
        history: torch.Tensor,
        motion_goal: torch.Tensor,
        hmap: torch.Tensor,
        cmd: torch.Tensor,
        n_anchor: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """First n_anchor envs use motion_enc; remaining envs use perc_enc + latent BC toward motion_enc."""
        B = history.shape[0]
        hist_n = self.obs_norm(history)
        hist_flat = hist_n.reshape(B, -1)
        m_goal_n = self.motion_goal_norm(motion_goal)
        cmd_n = self.cmd_norm(cmd)

        z_parts = []
        aux_bc = torch.zeros(B, device=history.device)

        if n_anchor > 0:
            z_a = torch.tanh(self.motion_enc(m_goal_n[:n_anchor]))
            z_parts.append(z_a)
        if n_anchor < B:
            emb = self.perc_enc.embed(hmap[n_anchor:], cmd_n[n_anchor:])
            z_p = torch.tanh(self.perc_enc.head(emb, hist_flat[n_anchor:]))
            z_parts.append(z_p)
            if self.training and self.latent_bc_weight > 0.0 and n_anchor > 0:
                # Latent alignment BC updates ONLY perceptive encoder (detach history & anchor target!)
                z_p_bc = torch.tanh(self.perc_enc.head(emb, hist_flat[n_anchor:].detach()))
                with torch.no_grad():
                    z_a_tgt = torch.tanh(self.motion_enc(m_goal_n[n_anchor:].detach()))
                aux_bc[n_anchor:] = self.latent_bc_weight * ((z_p_bc - z_a_tgt) ** 2).mean(dim=-1)

        z = torch.cat(z_parts, dim=0)
        act = self.decoder(torch.cat([z, hist_flat], dim=-1))
        return act, aux_bc

    def act_perceptive(self, history: torch.Tensor, hmap: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        """Pure deployable inference — ZERO motion reference needed!"""
        B = history.shape[0]
        hist_flat = self.obs_norm(history).reshape(B, -1)
        cmd_n = self.cmd_norm(cmd)
        emb = self.perc_enc.embed(hmap, cmd_n)
        z = torch.tanh(self.perc_enc.head(emb, hist_flat))
        return self.decoder(torch.cat([z, hist_flat], dim=-1))

    def act_motion(self, history: torch.Tensor, motion_goal: torch.Tensor) -> torch.Tensor:
        B = history.shape[0]
        hist_flat = self.obs_norm(history).reshape(B, -1)
        z = torch.tanh(self.motion_enc(self.motion_goal_norm(motion_goal)))
        return self.decoder(torch.cat([z, hist_flat], dim=-1))
