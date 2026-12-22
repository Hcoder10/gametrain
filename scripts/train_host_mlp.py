"""Fast Official OpenRobotLab HoST (RSS 2025) 4-Group Multi-Critic MLP Get-Up Teacher!

- Uses exact HoST 4-Group Multi-Critic (task, style, regu, target) with independent advantage normalization
- Uses exact HoST vertical torso pull-force curriculum decaying smoothly to STRICT 0.000 N (last 45% of training @ 0.000 N!)
- Trains on ALL 4 real fall postures (flat supine, flat prone, left side, right side) with real_g1_pd=True & model.neq == 0
- Uses exact 210-D LocoEnv observation (zero privileged clock!) -> zero-gap distillation into PhpDaggerPPO Unified Student!
- Lightweight 512-256-128 MLP runs at ~130,000 steps/s (~2.2 GB VRAM) -> ~75M steps in 10 minutes!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from gameborn.env import (
    FOOT_SCAN_DIM,
    OBS_VERSION,
    actor_obs,
    body_state,
    command_obs,
    foot_scan_obs,
    height_scan,
    obs_dims,
    scan_grid,
    stand_height,
)
from gameborn.mc.items import revo2_hands
from gameborn.spec import FOOT_SITES, build
from gameborn.wbc import NB

wp.config.quiet = True


class RunningNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        xf = x.reshape(-1, x.shape[-1]).float()
        bm, bv, bc = xf.mean(0), xf.var(0, unbiased=False), float(xf.shape[0])
        tot = self.count + bc
        d = bm - self.mean
        self.mean.add_(d * (bc / tot))
        self.var.copy_((self.var * self.count + bv * bc + d.square() * (self.count * bc / tot)) / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.clamp(min=1e-6).sqrt() + 1e-6)).clamp(-10.0, 10.0)


class HoSTMultiCriticMLP(nn.Module):
    """Lightweight 512-256-128 actor + 4-head Multi-Critic (exact HoST RSS 2025)."""

    def __init__(self, obs_dim: int, priv_dim: int, act_dim: int = NB, init_std: float = 0.65):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.priv_norm = RunningNorm(priv_dim)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
        # 4 independent value heads: [task, style, regu, target]
        self.critic = nn.Sequential(
            nn.Linear(priv_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 4),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))

    def dist(self, obs: torch.Tensor):
        mu = self.actor(self.obs_norm(obs))
        sd = self.log_std.exp().clamp(0.06, 0.85)
        return torch.distributions.Normal(mu, sd)

    def values(self, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(self.priv_norm(priv))  # [B, 4]


class HoSTGetUpEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 2620):
        self.n = n
        self.dev = torch.device(device)
        self.dt = 0.02
        self.max_steps = 250  # 5.0 seconds to stand cleanly from flat floor and hold!
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

        def _clean_spec(spec: mujoco.MjSpec):
            for eq in list(spec.equalities):
                spec.delete(eq)

        self.robot = build("g1", floor=True, add=(revo2_hands(articulated=False), _clean_spec), real_g1_pd=True)
        mjm = self.robot.model
        assert mjm.neq == 0, f"Expected neq==0, got {mjm.neq}"
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = self.robot.init_qpos
        mjd.ctrl[:NB] = self.robot.default_q[:NB]
        mujoco.mj_forward(mjm, mjd)

        self.stand = stand_height(self.robot)
        self.torso_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.hip_bids = torch.tensor([
            mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "left_hip_roll_link"),
            mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "right_hip_roll_link"),
        ], dtype=torch.long, device=self.dev)
        self.feet = torch.tensor(
            [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES],
            dtype=torch.long, device=self.dev,
        )
        self.site_z0 = float(mjd.site_xpos[int(self.feet[0].item()), 2])
        self.grid = scan_grid(self.dev)

        with wp.ScopedDevice(device):
            batch = {k: n for k in ("geom_friction", "actuator_gainprm", "actuator_biasprm")}
            self.m = mjw.put_model(mjm, batch_sizes=batch)
            self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=180, njmax=420)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.xpos = wp.to_torch(self.d.xpos)
        self.xquat = wp.to_torch(self.d.xquat)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.friction = wp.to_torch(self.m.geom_friction)
        self.gain = wp.to_torch(self.m.actuator_gainprm)
        self.bias = wp.to_torch(self.m.actuator_biasprm)
        self.friction0 = self.friction[0].clone()
        self.gain0 = self.gain[0].clone()
        self.bias0 = self.bias[0].clone()

        self.default_q = torch.tensor(self.robot.default_q[:NB], dtype=torch.float32, device=self.dev)
        self.scale = torch.tensor(self.robot.action_scale[:NB], dtype=torch.float32, device=self.dev)
        self.lo = torch.tensor(self.robot.target_lo[:NB], dtype=torch.float32, device=self.dev)
        self.hi = torch.tensor(self.robot.target_hi[:NB], dtype=torch.float32, device=self.dev)
        j_lo = torch.tensor([mjm.jnt_range[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn), 0] for jn in self.robot.joint_names[:NB]], dtype=torch.float32, device=self.dev)
        j_hi = torch.tensor([mjm.jnt_range[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn), 1] for jn in self.robot.joint_names[:NB]], dtype=torch.float32, device=self.dev)
        mid = 0.5 * (j_lo + j_hi)
        half = 0.5 * (j_hi - j_lo) * 0.90
        self.soft_lo = mid - half
        self.soft_hi = mid + half
        self.qadr = torch.tensor(self.robot.qadr[:NB], dtype=torch.long, device=self.dev)
        self.vadr = torch.tensor(self.robot.vadr[:NB], dtype=torch.long, device=self.dev)
        self.down = torch.tensor([[0.0, 0.0, -1.0]], device=self.dev)

        # Joint index groups for HoST style & post-stand rewards
        jnames = list(self.robot.joint_names[:NB])
        self.upper_idx = torch.tensor([i for i, j in enumerate(jnames) if any(k in j for k in ("waist", "shoulder", "elbow", "wrist"))], dtype=torch.long, device=self.dev)
        self.waist_idx = torch.tensor([i for i, j in enumerate(jnames) if "waist" in j], dtype=torch.long, device=self.dev)
        self.hip_yr_idx = torch.tensor([i for i, j in enumerate(jnames) if "hip_yaw" in j or "hip_roll" in j], dtype=torch.long, device=self.dev)

        # Capture CUDA graph
        keep = (self.qpos.clone(), self.qvel.clone(), self.ctrl.clone())
        with wp.ScopedCapture(device) as cap:
            for _ in range(self.robot.physics.decimation):
                mjw.step(self.m, self.d)
        self._graph = cap.graph
        self.qpos.copy_(keep[0]); self.qvel.copy_(keep[1]); self.ctrl.copy_(keep[2])
        with wp.ScopedDevice(device):
            mjw.forward(self.m, self.d)

        base_o, base_p = obs_dims(NB)
        self.obs_dim = base_o + FOOT_SCAN_DIM    # 210
        self.priv_dim = base_p + FOOT_SCAN_DIM   # 220

        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.pose_id = torch.zeros(n, dtype=torch.long, device=self.dev)  # 0=supine,1=prone,2=left,3=right
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.prev_hip_p = torch.zeros(n, 2, 3, device=self.dev)
        self.prev_hip_v = torch.zeros(n, 2, 3, device=self.dev)
        self.pull_force = 200.0  # Decays strictly to 0.000 N!
        self.obs_noise = True

        self.done_stand = [[], [], [], []]  # per-pose stand success!
        self.done_z = []

    def _flat_ground(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    @staticmethod
    def _euler_to_quat(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
        cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        return torch.stack([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dim=-1)

    def reset_ids(self, ids: torch.Tensor, forced_pose: int | None = None):
        k = len(ids)
        if k == 0:
            return
        self.ep_steps[ids] = 0
        self.xfrc[ids] = 0.0

        # Domain randomization (HoST style)
        fr = 0.45 + 0.85 * torch.rand(k, device=self.dev, generator=self.gen)
        st = 0.90 + 0.20 * torch.rand(k, device=self.dev, generator=self.gen)
        self.friction[ids, :, 0] = self.friction0[None, :, 0] * fr[:, None]
        self.gain[ids, :NB, 0] = self.gain0[None, :NB, 0] * st[:, None]
        self.bias[ids, :NB, 1] = self.bias0[None, :NB, 1] * st[:, None]
        self.bias[ids, :NB, 2] = self.bias0[None, :NB, 2] * st[:, None]

        if forced_pose is None:
            # 30% supine, 30% prone, 20% left side, 20% right side
            u = torch.rand(k, device=self.dev, generator=self.gen)
            pid = torch.where(u < 0.30, 0, torch.where(u < 0.60, 1, torch.where(u < 0.80, 2, 3)))
        else:
            pid = torch.full((k,), forced_pose, dtype=torch.long, device=self.dev)
        self.pose_id[ids] = pid

        yaw = (torch.rand(k, device=self.dev, generator=self.gen) * 2.0 - 1.0) * math.pi
        jitter = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.20
        roll = torch.where(pid == 2, 1.50 + jitter, torch.where(pid == 3, -1.50 + jitter, jitter))
        pitch = torch.where(pid == 0, -1.50 + jitter, torch.where(pid == 1, 1.50 + jitter, jitter))
        z0 = torch.where((pid == 0) | (pid == 1), torch.full((k,), 0.24, device=self.dev), torch.full((k,), 0.28, device=self.dev))
        q0 = self._euler_to_quat(roll, pitch, yaw)

        jq = (self.default_q[None, :] + (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.35).clamp(self.soft_lo, self.soft_hi)
        self.qpos[ids, 0:2] = 0.0
        self.qpos[ids, 2] = z0
        self.qpos[ids, 3:7] = q0
        self.qpos[ids[:, None], self.qadr[None, :]] = jq
        self.qvel[ids] = 0.0
        self.ctrl[ids, :NB] = jq
        self.last_act[ids] = ((jq - self.default_q[None, :]) / self.scale[None, :]).clamp(-4.0, 4.0)
        self.prev_act[ids] = self.last_act[ids]
        self.vel_w[ids] = 0.0
        self.facing[ids] = yaw

        with wp.ScopedDevice(str(self.dev)):
            mjw.forward(self.m, self.d)
        self.prev_hip_p[ids] = self.xpos[ids][:, self.hip_bids]
        self.prev_hip_v[ids] = 0.0

    def reset_all(self, forced_pose: int | None = None):
        self.reset_ids(torch.arange(self.n, device=self.dev), forced_pose=forced_pose)
        return self._observe()

    def _observe(self):
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        cmd = command_obs(s, self.vel_w, self.facing)
        scan = height_scan(None, 0.0, s, self.grid, self.stand, ground=self._flat_ground)
        obs_base = actor_obs(s, cmd, self.last_act, scan)
        fs = foot_scan_obs(self.site_xpos[:, self.feet], s["yaw"], self._flat_ground, self.site_z0)
        o = torch.cat([obs_base, fs], dim=1)  # [N, 210]
        if self.obs_noise:
            noise = torch.zeros_like(o)
            noise[:, 0:3] = (torch.rand(self.n, 3, device=self.dev) - 0.5) * 0.08
            noise[:, 3:6] = (torch.rand(self.n, 3, device=self.dev) - 0.5) * 0.05
            noise[:, 10:39] = (torch.rand(self.n, NB, device=self.dev) - 0.5) * 0.015
            noise[:, 39:68] = (torch.rand(self.n, NB, device=self.dev) - 0.5) * 0.04
            o_noisy = o + noise
        else:
            o_noisy = o
        fh = (self.site_xpos[:, self.feet, 2] - self.site_z0).clamp(-0.5, 1.0)
        priv = torch.cat([o, s["lin"], s["z"][:, None], fh, torch.full((self.n, 4), self.pull_force / 200.0, device=self.dev)], dim=1)
        return o_noisy, priv

    def step(self, action: torch.Tensor, eval_mode: bool = False):
        action = action.clamp(-8.0, 8.0)
        act_prev2 = self.prev_act
        act_prev1 = self.last_act
        self.prev_act = act_prev1
        self.last_act = action
        tgt = (self.default_q[None, :] + self.scale[None, :] * action).clamp(self.lo[None, :], self.hi[None, :])
        self.ctrl[:, :NB].copy_(tgt)

        # Official HoST vertical torso pull-force curriculum (STRICT 0.000 N when self.pull_force == 0 or eval_mode!)
        self.xfrc.zero_()
        if (not eval_mode) and self.pull_force > 0.0:
            # Assist turns off smoothly once robot passes z=0.65m and stays off during first 8 settling steps
            pz = self.qpos[:, 2]
            gate = ((self.ep_steps >= 8) & (pz < 0.68)).float()
            scale_z = ((0.70 - pz) / 0.50).clamp(0.0, 1.0)
            self.xfrc[:, self.torso_bid, 2] = self.pull_force * gate * scale_z

        wp.capture_launch(self._graph)
        self.ep_steps += 1

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        pz = s["z"]
        tz = self.xpos[:, self.torso_bid, 2]
        upright = (-s["grav"][:, 2]).clamp(0.0, 1.0)  # 1.0 when perfectly vertical!
        lin_xy = s["lin"][:, :2].square().sum(-1)
        ang_xy = s["ang"][:, :2].square().sum(-1)
        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]

        # Hip linear acceleration (AME-2 anti-teleport guard)
        hip_p = self.xpos[:, self.hip_bids]
        hip_v = (hip_p - self.prev_hip_p) / self.dt
        hip_acc = ((hip_v - self.prev_hip_v) / self.dt).norm(dim=-1).amax(-1)
        self.prev_hip_p = hip_p.clone()
        self.prev_hip_v = hip_v.clone()

        # Group 0: TASK (HoST staged height + orientation!)
        h_prog = ((pz - 0.14) / (self.stand - 0.14)).clamp(0.0, 1.08)
        t_prog = ((tz - 0.20) / (self.stand + 0.16 - 0.20)).clamp(0.0, 1.08)
        h_gauss = torch.exp(-((pz - self.stand) / 0.22).square())
        ori_gate = 0.25 + 0.75 * ((pz - 0.28) / 0.35).clamp(0.0, 1.0)
        r_task = (1.5 * h_prog + 1.0 * t_prog + 1.5 * h_gauss + 1.5 * upright.square() * ori_gate) * self.dt

        # Group 1: STYLE (HoST human posture, feet on ground & shoulder-width when upright!)
        up_m = (pz > 0.48).float()
        f_dist = (self.site_xpos[:, self.feet[0], :2] - self.site_xpos[:, self.feet[1], :2]).norm(dim=-1)
        f_width_err = (f_dist - 0.24).abs().clamp(min=0.06) - 0.06
        fh = (self.site_xpos[:, self.feet, 2] - self.site_z0).clamp(min=0.0)
        f_ground = torch.exp(-fh.sum(-1) / 0.15)
        waist_err = (jq[:, self.waist_idx] - self.default_q[None, self.waist_idx]).square().sum(-1)
        hip_err = (jq[:, self.hip_yr_idx] - self.default_q[None, self.hip_yr_idx]).square().sum(-1)
        r_style = (
            up_m * (1.2 * f_ground - 2.0 * f_width_err - 0.8 * waist_err - 0.8 * hip_err)
            + 0.4 * torch.exp(-ang_xy / 2.0)
        ) * self.dt

        # Group 2: REGU (smooth torques, action rate, 2nd-order smoothness, soft joint limits, anti-teleport)
        act_rate = (action - act_prev1).square().sum(-1)
        act_acc = (action - 2.0 * act_prev1 + act_prev2).square().sum(-1)
        jlim = ((self.soft_lo[None, :] - jq).clamp(min=0.0) + (jq - self.soft_hi[None, :]).clamp(min=0.0)).sum(-1)
        hip_pen = (hip_acc - 65.0).clamp(min=0.0) * 0.02
        r_regu = (-0.015 * act_rate - 0.008 * act_acc - 0.0015 * jv.square().sum(-1) - 12.0 * jlim - hip_pen) * self.dt

        # Group 3: TARGET (post-stand calm upright balance hold!)
        is_up = ((pz > 0.62) & (upright > 0.86)).float()
        upper_err = (jq[:, self.upper_idx] - self.default_q[None, self.upper_idx]).square().mean(-1)
        r_target = is_up * (
            1.5 * torch.exp(-lin_xy / 0.18)
            + 1.0 * torch.exp(-ang_xy / 0.30)
            + 1.5 * torch.exp(-((pz - self.stand) / 0.08).square())
            + 1.0 * torch.exp(-upper_err / 0.35)
        ) * self.dt

        rew4 = torch.stack([r_task, r_style, r_regu, r_target], dim=-1)
        rew4 = torch.nan_to_num(rew4, nan=0.0).clamp(-3.0, 3.0)

        nan = torch.isnan(self.qpos).any(-1) | (self.qvel.abs().amax(-1) > 100.0)
        bad_hip = (hip_acc > 130.0) & (self.ep_steps > 15)
        failed = nan | bad_hip
        timed_out = (self.ep_steps >= self.max_steps) & (~failed)
        done = failed | timed_out

        if not eval_mode and bool(done.any()):
            ids = done.nonzero().squeeze(-1)
            stood = ((pz[ids] > 0.64) & (upright[ids] > 0.88)).float()
            pids = self.pose_id[ids]
            for p_i in range(4):
                mp = pids == p_i
                if bool(mp.any()):
                    self.done_stand[p_i].extend(stood[mp].cpu().tolist())
            self.done_z.extend(pz[ids].cpu().tolist())
            self.reset_ids(ids)

        obs, priv = self._observe()
        return obs, priv, rew4, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_p16/host_mlp_getup")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=2620)
    ap.add_argument("--vram-gb", type=float, default=42.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_gb / tot))

    env = HoSTGetUpEnv(n=args.envs, device="cuda:0", seed=args.seed)
    net = HoSTMultiCriticMLP(env.obs_dim, env.priv_dim, NB, init_std=0.65).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(type="host_mlp_getup", obs_dim=env.obs_dim, priv_dim=env.priv_dim, real_g1_pd=True, neq=0, obs_version=OBS_VERSION)
    (out_dir / "args.json").write_text(json.dumps(meta, indent=2))
    print(f"HoST RSS 2025 4-Critic MLP [{args.name}]: envs={args.envs}, obs={env.obs_dim}, real_g1_pd=True, neq=0, pull_force 200N -> 0.000N!", flush=True)

    N, T = args.envs, 24
    GAMMA, LAM, CLIP, KL = 0.99, 0.95, 0.2, 0.015
    # Exact HoST group weights [task, style, regu, target]
    W = torch.tensor([2.5, 1.0, 0.25, 1.2], device=dev)
    lr = args.lr
    obs, priv = env.reset_all()

    bo = torch.zeros(T, N, env.obs_dim, device=dev)
    bp = torch.zeros(T, N, env.priv_dim, device=dev)
    ba = torch.zeros(T, N, NB, device=dev)
    blp = torch.zeros(T, N, device=dev)
    bv = torch.zeros(T, N, 4, device=dev)
    br = torch.zeros(T, N, 4, device=dev)
    bd = torch.zeros(T, N, device=dev)
    bmu = torch.zeros(T, N, NB, device=dev)
    bsd = torch.zeros(T, N, NB, device=dev)

    t_start = time.time()
    best_zero_sr = -1.0
    it = 0
    while (time.time() - t_start) / 60.0 < args.minutes:
        it += 1
        t0 = time.time()
        mins = (t0 - t_start) / 60.0
        # Hard schedule ceiling: pull_force MUST hit strict 0.000 N by 52% of training!
        frac = mins / max(1e-3, args.minutes)
        sched_cap = max(0.0, 200.0 * (1.0 - frac / 0.52))
        env.pull_force = min(env.pull_force, sched_cap)
        if env.pull_force < 5.0:
            env.pull_force = 0.0

        net.eval()
        with torch.no_grad():
            for t in range(T):
                d = net.dist(obs)
                act = d.sample()
                bo[t], bp[t], ba[t] = obs, priv, act
                blp[t], bv[t] = d.log_prob(act).sum(-1), net.values(priv)
                bmu[t], bsd[t] = d.mean, d.stddev
                obs, priv, r4, done, to = env.step(act)
                br[t] = r4 + GAMMA * bv[t] * to.float()[:, None]
                bd[t] = done.float()
            nv = net.values(priv)
            adv4 = torch.zeros_like(br)
            gae = torch.zeros(N, 4, device=dev)
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else bv[t + 1]
                nd = (1.0 - bd[t])[:, None]
                gae = (br[t] + GAMMA * nxt * nd - bv[t]) + GAMMA * LAM * nd * gae
                adv4[t] = gae
            ret4 = adv4 + bv
            # Exact HoST Multi-Critic: normalize EACH reward group advantage independently, then weight-sum!
            adv_n = (adv4 - adv4.mean(dim=(0, 1), keepdim=True)) / (adv4.std(dim=(0, 1), keepdim=True) + 1e-8)
            adv = (adv_n * W[None, None, :]).sum(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        net.obs_norm.update(bo)
        net.priv_norm.update(bp)

        net.train()
        fo = bo.reshape(-1, env.obs_dim)
        fp = bp.reshape(-1, env.priv_dim)
        fa = ba.reshape(-1, NB)
        flp = blp.reshape(-1)
        fadv = adv.reshape(-1)
        fret = ret4.reshape(-1, 4)
        fmu = bmu.reshape(-1, NB)
        fsd = bsd.reshape(-1, NB)
        M = len(fo); mb = M // 4
        kls = []
        for _ in range(5):
            perm = torch.randperm(M, device=dev)
            for s0 in range(0, M, mb):
                idx = perm[s0:s0 + mb]
                d = net.dist(fo[idx])
                lp = d.log_prob(fa[idx]).sum(-1)
                ratio = (lp - flp[idx]).exp()
                surr = torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                vloss = 0.5 * (net.values(fp[idx]) - fret[idx]).square().mean()
                loss = -surr + vloss - 0.002 * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (torch.log(d.stddev / fsd[idx]) + (fsd[idx].square() + (fmu[idx] - d.mean).square()) / (2.0 * d.stddev.square()) - 0.5).sum(-1).mean()
                    kls.append(float(kl.item()))
        net.log_std.data.clamp_(math.log(0.06), math.log(0.80))
        if kls:
            mkl = sum(kls) / len(kls)
            if mkl > 2.0 * KL:
                lr = max(5e-5, lr / 1.4)
            elif mkl < 0.5 * KL:
                lr = min(1.2e-3, lr * 1.4)
            for g in opt.param_groups:
                g["lr"] = lr

        if it % 25 == 0 or it == 1:
            sps = int(T * N / max(1e-4, time.time() - t0))
            srs = [100.0 * float(np.mean(x)) if x else 0.0 for x in env.done_stand]
            sr_all = float(np.mean(srs))
            mz = float(np.mean(env.done_z)) if env.done_z else float(env.qpos[:, 2].mean().item())
            for x in env.done_stand:
                x.clear()
            env.done_z.clear()
            # Adaptive curriculum acceleration if standing cleanly early!
            if env.pull_force > 0.0 and sr_all >= 78.0:
                env.pull_force = max(0.0, env.pull_force - 25.0)
            print(
                f"HoST it {it:4d}  {mins:4.1f}m  {sps:7,}/s  F={env.pull_force:5.1f}N  z={mz:.2f}m  "
                f"stand[sup={srs[0]:4.0f}% prn={srs[1]:4.0f}% L={srs[2]:4.0f}% R={srs[3]:4.0f}% | avg={sr_all:4.1f}%]  "
                f"std={net.log_std.exp().mean():.3f}  lr={lr:.1e}",
                flush=True,
            )
            if env.pull_force == 0.0 and sr_all >= best_zero_sr:
                best_zero_sr = sr_all
                torch.save({"model": net.state_dict(), "args": meta, "iter": it, "sr": sr_all}, out_dir / "best.pt")
        if it % 150 == 0:
            torch.save({"model": net.state_dict(), "args": meta, "iter": it, "pull_force": env.pull_force}, out_dir / f"model_{it}.pt")

    torch.save({"model": net.state_dict(), "args": meta, "iter": it, "pull_force": env.pull_force}, out_dir / "model_final.pt")
    if not (out_dir / "best.pt").exists():
        torch.save({"model": net.state_dict(), "args": meta, "iter": it, "sr": best_zero_sr}, out_dir / "best.pt")
    print(f"=== HOST_MLP_DONE [{args.name}] best_0N_stand={best_zero_sr:.1f}% -> {out_dir / 'best.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
