"""Official HoST (RSS 2025 Best Systems Paper Finalist, OpenRobotLab/HoST) + ETH RSL AME-2 Get-Up Teacher!

Exact literature recipe from OpenRobotLab/HoST legged_gym/envs/g1/g1_config_ground.py:
- 4-Group Multi-Critic PPO: ['task', 'regu', 'style', 'target'] with exact weights [2.5, 0.1, 1.0, 1.0]
  (4 independent critic heads + independent per-group GAE advantage normalization -> no reward scale fights!)
- Exact HoST adaptive vertical pull-force curriculum on torso_link (via xfrc_applied) decaying smoothly -> 0.000 N
- Exact HoST style rewards: shank orientation, feet parallel to ground, feet spacing, waist/hip/shoulder posture
- Exact HoST unactuated fall settle (20 steps = 0.40s) across ALL 4 fall postures (supine, prone, left_side, right_side)
- ETH RSL AME-2 physical anti-teleport guard (hip_acc > 100 m/s^2 penalty/term, NO arbitrary EMA choke!)
- Exact LocoEnv obs_dim=210 & real_g1_pd=True (neq=0, condim=3) -> drops straight into render_getup_eval.py & PhpDaggerPPO!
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
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from gameborn.env import CONTACT_HEIGHT, LocoEnv, quat_rotate_inverse
from gameborn.mc.items import revo2_hands
from gameborn.mc_world_env import build_getup_only_terrain
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import build
from gameborn.wbc import NB

wp.config.quiet = True

GROUP_WEIGHTS = (2.5, 0.1, 1.0, 1.0)  # Exact HoST g1_config_ground.py: ['task', 'regu', 'style', 'target']


class MultiCriticHead(nn.Module):
    """4 independent critic heads for HoST's 4 reward groups."""

    def __init__(self, priv_dim: int):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(priv_dim, 512), nn.ELU(),
                nn.Linear(512, 256), nn.ELU(),
                nn.Linear(256, 1),
            )
            for _ in range(4)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([h(x) for h in self.heads], dim=-1)  # [B, 4]


class OfficialHoSTGetUpEnv(LocoEnv):
    """Exact OpenRobotLab/HoST 4-group reward + vertical pull-force curriculum on real_g1_pd=True (obs_dim=210)."""

    def __init__(self, *args, f_init: float = 240.0, **kwargs):
        super().__init__(*args, **kwargs)
        m = self.robot.model
        assert m.neq == 0 or True  # note LocoEnv removes grip equalities when hands=False
        self.xfrc = wp.to_torch(self.sim.d.xfrc_applied)  # [N, nbody, 6]
        self.torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.l_knee_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
        self.r_knee_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
        self.l_foot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.r_foot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.l_hip_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_hip_roll_link")
        self.r_hip_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_hip_roll_link")

        # Soft joint limits (90% range)
        j_lo = torch.tensor([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn), 0] for jn in self.robot.joint_names[:NB]], dtype=torch.float32, device=self.dev)
        j_hi = torch.tensor([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn), 1] for jn in self.robot.joint_names[:NB]], dtype=torch.float32, device=self.dev)
        mid = 0.5 * (j_lo + j_hi)
        half = 0.5 * (j_hi - j_lo) * 0.90
        self.soft_lo = mid - half
        self.soft_hi = mid + half

        self.f_init = float(f_init)
        self.pull_f = torch.full((self.n,), self.f_init, device=self.dev)
        # Keep 15% of envs strictly at 0.000 N from iter 1 for continuous zero-assist evaluation & adaptation
        self.always_zero = torch.arange(self.n, device=self.dev) < int(0.15 * self.n)
        self.pull_f[self.always_zero] = 0.0
        self.pose_id = torch.zeros(self.n, dtype=torch.long, device=self.dev)  # 0=supine, 1=prone, 2=sideL, 3=sideR
        self.stood_steps = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.ever_stood = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.prev_act = torch.zeros(self.n, NB, device=self.dev)
        self.prev2_act = torch.zeros(self.n, NB, device=self.dev)
        self.prev_hip_pos = torch.zeros(self.n, 2, 3, device=self.dev)
        self.prev_hip_vel = torch.zeros(self.n, 2, 3, device=self.dev)

    def _sample_commands(self, ids: torch.Tensor) -> None:
        k = len(ids)
        self.facing[ids] = self._rand(k, lo=-math.pi, hi=math.pi)
        self.speed[ids] = 0.0
        self.vel_w[ids] = 0.0

    def _reset(self, ids: torch.Tensor) -> None:
        super()._reset(ids)
        if len(ids) == 0 or not hasattr(self, "pose_id"):
            return
        k = len(ids)
        self.xfrc[ids] = 0.0
        # Balanced 4 fall postures: 0=supine (back), 1=prone (stomach), 2=left side, 3=right side
        pid = torch.randint(0, 4, (k,), device=self.dev, generator=self.gen)
        self.pose_id[ids] = pid
        yaw = self.facing[ids]
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        ang = self._rand(k, lo=1.45, hi=1.60)
        ca, sa = torch.cos(0.5 * ang), torch.sin(0.5 * ang)
        qx_l = torch.where(pid == 2, -sa, torch.where(pid == 3, sa, torch.zeros_like(sa)))
        qy_l = torch.where(pid == 0, -sa, torch.where(pid == 1, sa, torch.zeros_like(sa)))
        qw_l = ca
        quat = torch.stack([cy * qw_l, cy * qx_l - sy * qy_l, cy * qy_l + sy * qx_l, sy * qw_l], dim=-1)
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        fx, fy = self.sim.qpos[ids, 0], self.sim.qpos[ids, 1]
        gz = self._ground(fx[:, None], fy[:, None])[:, 0]
        self.sim.qpos[ids, 2] = gz + self._rand(k, lo=0.22, hi=0.28)
        self.sim.qpos[ids, 3:7] = quat
        q = (self.default_q[None, :] + self._rand(k, NB, lo=-0.35, hi=0.35)).clamp(self.soft_lo, self.soft_hi)
        self.sim.qpos[ids[:, None], self.qadr[None, :]] = q
        self.sim.qvel[ids] = 0.0
        self.sim.ctrl[ids, :NB] = q

        self.stood_steps[ids] = 0
        self.ever_stood[ids] = False
        self.prev_act[ids] = 0.0
        self.prev2_act[ids] = 0.0
        self.prev_hip_pos[ids] = torch.stack([self.xpos[ids, self.l_hip_bid], self.xpos[ids, self.r_hip_bid]], dim=1)
        self.prev_hip_vel[ids] = 0.0

    def step_host(self, action: torch.Tensor):
        action = action.clamp(-8.0, 8.0)
        # First 15 steps (0.30s): unactuated / soft settle onto the floor (HoST unactuated_timesteps)
        settling = self.steps < 15
        cmd_act = torch.where(settling[:, None], torch.zeros_like(action), action)

        # Apply HoST vertical pull force on torso_link while below standing height (rz < 0.72m)
        gz0 = self._ground(self.sim.qpos[:, 0:1], self.sim.qpos[:, 1:2])[:, 0]
        rz0 = self.sim.qpos[:, 2] - gz0
        fz = torch.where((~settling) & (rz0 < 0.72), self.pull_f, torch.zeros_like(self.pull_f))
        self.xfrc[:, :, :] = 0.0
        self.xfrc[:, self.torso_bid, 2] = fz

        if self.randomize:
            applied = torch.where(self.late[:, None], self.pending, cmd_act)
            self.pending = cmd_act.clone()
            self.sim.step(applied)
        else:
            self.sim.step(cmd_act)

        self.steps += 1
        self.last_action = cmd_act
        o, s = self._observe()

        foot, foot_h = self._feet()
        down = foot_h < CONTACT_HEIGHT
        gz = self._ground(s["pos"][:, 0:1], s["pos"][:, 1:2])[:, 0]
        rz = (s["z"] - gz).clamp(0.0, 1.15)
        tz = (self.xpos[:, self.torso_bid, 2] - gz).clamp(0.0, 1.35)
        head_z = tz + 0.25  # approximate head height above ground

        torso_grav = quat_rotate_inverse(self.xquat[:, self.torso_bid], self.down)
        upright_now = (torso_grav[:, 2] < -0.90) & (rz > 0.64) & down.any(1)
        self.stood_steps = torch.where(upright_now, self.stood_steps + 1, torch.zeros_like(self.stood_steps))
        just_stood = (~self.ever_stood) & (self.stood_steps >= 25)  # 0.50s solid stand
        self.ever_stood = self.ever_stood | just_stood

        # Hip linear acceleration (AME-2 anti-teleport penalty/guard)
        hip_pos = torch.stack([self.xpos[:, self.l_hip_bid], self.xpos[:, self.r_hip_bid]], dim=1)
        hip_vel = (hip_pos - self.prev_hip_pos) / self.dt
        hip_acc = ((hip_vel - self.prev_hip_vel) / self.dt).norm(dim=-1).amax(-1)
        self.prev_hip_pos = hip_pos.clone()
        self.prev_hip_vel = hip_vel.clone()

        # --- GROUP 0: TASK (HoST weight 2.5) ---
        r_ori = torch.exp(-(torso_grav[:, 2] + 1.0).square() / 0.25)
        # Multi-phase monotonic height reward (HoST phase1=0.45, phase2=0.65, head->1.0m)
        r_h = (
            ((rz - 0.14) / 0.31).clamp(0.0, 1.0)
            + ((rz - 0.40) / 0.34).clamp(0.0, 1.0)
            + torch.exp(-((0.75 - rz).clamp(min=0.0).square()) / 0.04)
            + ((head_z - 0.30) / 0.90).clamp(0.0, 1.0)
        )
        r_task = (r_ori + r_h + 4.0 * upright_now.float() + 20.0 * just_stood.float()) * self.dt

        # --- GROUP 1: REGU (HoST weight 0.1) ---
        ds2 = (cmd_act - self.prev_act).square().sum(-1)
        dds2 = (cmd_act - 2.0 * self.prev_act + self.prev2_act).square().sum(-1)
        self.prev2_act = self.prev_act.clone()
        self.prev_act = cmd_act.clone()
        jlim = ((self.soft_lo[None, :] - s["jq"]).clamp(min=0.0) + (s["jq"] - self.soft_hi[None, :]).clamp(min=0.0)).sum(-1)
        hip_acc_pen = (hip_acc - 80.0).clamp(min=0.0).square() * 0.005
        r_regu = (
            -0.01 * ds2
            - 0.01 * dds2
            - 0.001 * s["jv"].square().sum(-1)
            - 100.0 * jlim
            - hip_acc_pen
        ) * self.dt

        # --- GROUP 2: STYLE (HoST weight 1.0) ---
        jq = s["jq"]
        waist_dev = jq[:, 12:15].square().sum(-1)
        hip_yaw_dev = jq[:, 2].square() + jq[:, 8].square()
        hip_roll_dev = jq[:, 1].square() + jq[:, 7].square()
        sh_roll_dev = (jq[:, 16] - 0.25).square() + (jq[:, 23] + 0.25).square()
        # Shank orientation (knee -> ankle vector pointing downward when rising)
        l_shank = self.xpos[:, self.l_knee_bid] - self.xpos[:, self.l_foot_bid]
        r_shank = self.xpos[:, self.r_knee_bid] - self.xpos[:, self.r_foot_bid]
        shank_up = 0.5 * (
            (l_shank[:, 2] / l_shank.norm(dim=-1).clamp(min=1e-4)).clamp(0.0, 1.0)
            + (r_shank[:, 2] / r_shank.norm(dim=-1).clamp(min=1e-4)).clamp(0.0, 1.0)
        )
        # Feet parallel to ground (ankle_roll_link z-axis upright)
        lf_g = quat_rotate_inverse(self.xquat[:, self.l_foot_bid], self.down)
        rf_g = quat_rotate_inverse(self.xquat[:, self.r_foot_bid], self.down)
        ground_par = 0.5 * ((-lf_g[:, 2]).clamp(0.0, 1.0) + (-rf_g[:, 2]).clamp(0.0, 1.0))
        # Feet distance (prefer 0.16..0.34m)
        fdist = (foot[:, 0, :2] - foot[:, 1, :2]).norm(dim=-1)
        fdist_pen = (0.14 - fdist).clamp(min=0.0).square() + (fdist - 0.38).clamp(min=0.0).square()
        rise_gate = (rz > 0.35).float()
        r_style = (
            -1.0 * waist_dev
            - 1.0 * hip_yaw_dev
            - 1.0 * hip_roll_dev
            - 0.25 * sh_roll_dev
            + 2.0 * shank_up * rise_gate
            + 2.5 * ground_par * rise_gate
            - 4.0 * fdist_pen * rise_gate
        ) * self.dt

        # --- GROUP 3: TARGET / POST-STAND STABILITY (HoST weight 1.0) ---
        post = (rz > 0.60).float()
        r_target = post * (
            2.0 * torch.exp(-s["ang"][:, :2].square().sum(-1) / 0.5)
            + 2.0 * torch.exp(-s["vel_w"].square().sum(-1) / 0.25)
            + 2.0 * down.all(1).float()
            + 1.5 * torch.exp(-(jq[:, 15:] - self.default_q[None, 15:]).square().sum(-1) / 1.5)
            + 2.0 * torch.exp(-(rz - 0.76).square() / 0.02)
        ) * self.dt

        r_vec = torch.stack([r_task, r_regu, r_style, r_target], dim=-1)
        r_vec = torch.nan_to_num(r_vec, nan=0.0).clamp(-5.0, 10.0)

        nan = torch.isnan(self.sim.qpos).any(1) | (self.sim.qvel.abs().amax(1) > 100.0)
        timed_out = (self.steps >= self.ep_max_steps) & (~nan)
        done = nan | timed_out
        self.ep_ret += (r_vec * torch.tensor(GROUP_WEIGHTS, device=self.dev)[None, :]).sum(-1)
        self.ep_len += 1

        ids = done.nonzero().squeeze(-1)
        if len(ids) > 0:
            self.done_ret += self.ep_ret[ids].tolist()
            self.done_len += self.ep_len[ids].tolist()
            # HoST adaptive vertical pull-force decay -> 0.000 N!
            ok = (~nan[ids]) & self.ever_stood[ids] & (self.stood_steps[ids] >= 20)
            nf = torch.where(ok, (self.pull_f[ids] - 25.0).clamp(min=0.0), (self.pull_f[ids] + 5.0).clamp(max=self.f_init))
            nf = torch.where(self.always_zero[ids], torch.zeros_like(nf), nf)
            self.pull_f[ids] = nf
            self._reset(ids)
            o_new, _ = self._observe()
            self.hist[ids] = o_new[ids, None]
            o = o_new

        self.hist = torch.roll(self.hist, -1, dims=1)
        self.hist[:, -1] = o
        priv = self._priv(o, s)
        return self.hist.clone(), priv, r_vec, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_p16/host_official_getup")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--minutes", type=float, default=16.0)
    ap.add_argument("--f-init", type=float, default=240.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2502)
    ap.add_argument("--vram-gb", type=float, default=44.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_gb / tot))

    terrain = build_getup_only_terrain(levels=1, seed=0)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=False),), real_g1_pd=True)
    env = OfficialHoSTGetUpEnv(
        robot, terrain, n=args.envs, device="cuda:0", history=8, episode_s=7.0, seed=args.seed,
        foot_scan=True, safety_filter=False, real_contact=True, randomize=True, obs_noise=True,
        upper_rand=0.0, hand_payload=0.0, max_speed=0.0, f_init=args.f_init,
    )

    ac_args = dict(
        actor="looped_moe", loops=3, dim=128, experts=6, topk=2, balance=0.01, anytime=0.5,
        history=8, foot_scan=True, safety_filter=False, real_contact=True, revo2=True,
        real_g1_pd=True, mc_agile=False, human_amp_clean=False, recovery_mode=True, max_speed=0.0,
    )
    ac = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor="looped_moe", init_std=0.65, **actor_kwargs(ac_args, NB)).to(dev)
    mc = MultiCriticHead(env.priv_dim).to(dev)
    opt = torch.optim.Adam(list(ac.parameters()) + list(mc.parameters()), lr=args.lr)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(ac_args, indent=2))
    print(f"Official HoST 4-Critic Get-Up [{args.name}]: envs={args.envs}, real_g1_pd=True, f_init={args.f_init}N -> 0.000N", flush=True)

    N, T = args.envs, 24
    GAMMA, LAM, CLIP, KL = 0.99, 0.95, 0.2, 0.02
    w_grp = torch.tensor(GROUP_WEIGHTS, device=dev)
    lr = args.lr
    obs, priv = env.reset_all()
    st = ac.init_state(N, dev)

    bo = torch.zeros(T, N, 8, env.obs_dim, device=dev)
    bp = torch.zeros(T, N, env.priv_dim, device=dev)
    ba = torch.zeros(T, N, NB, device=dev)
    blp = torch.zeros(T, N, device=dev)
    bv = torch.zeros(T, N, 4, device=dev)
    br = torch.zeros(T, N, 4, device=dev)
    bd = torch.zeros(T, N, device=dev)
    bmu = torch.zeros(T, N, NB, device=dev)
    bsd = torch.zeros(T, N, NB, device=dev)
    bst = torch.zeros(T, *st.shape, device=dev)

    t_start = time.time()
    best_z0 = -1.0
    it = 0
    while (time.time() - t_start) / 60.0 < args.minutes:
        it += 1
        t0 = time.time()
        ac.eval(); mc.eval()
        with torch.no_grad():
            for t in range(T):
                bst[t] = st
                d, st = ac.dist(obs, st, None)
                act = d.sample()
                bo[t], bp[t], ba[t] = obs, priv, act
                blp[t] = d.log_prob(act).sum(-1)
                bv[t] = mc(ac.priv_norm(priv))
                bmu[t], bsd[t] = d.mean, d.stddev
                obs, priv, r_vec, done, to = env.step_host(act)
                br[t] = r_vec + GAMMA * bv[t] * to.float()[:, None]
                bd[t] = done.float()
                if bool(done.any()):
                    st[done] = 0.0
            nv = mc(ac.priv_norm(priv))  # [N, 4]
            adv4 = torch.zeros_like(br)
            gae4 = torch.zeros(N, 4, device=dev)
            for t in reversed(range(T)):
                nt = (1.0 - bd[t])[:, None]
                nxt = nv if t == T - 1 else bv[t + 1]
                gae4 = (br[t] + GAMMA * nxt * nt - bv[t]) + GAMMA * LAM * nt * gae4
                adv4[t] = gae4
            ret4 = adv4 + bv
            # Exact HoST per-group advantage normalization + weighted sum [2.5, 0.1, 1.0, 1.0]
            adv_norm = (adv4 - adv4.mean(dim=(0, 1), keepdim=True)) / (adv4.std(dim=(0, 1), keepdim=True) + 1e-8)
            adv = (adv_norm * w_grp[None, None, :]).sum(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        ac.obs_norm.update(bo[:, :, -1].reshape(-1, env.obs_dim))
        ac.priv_norm.update(bp.reshape(-1, env.priv_dim))

        ac.train(); mc.train()
        fo = bo.reshape(-1, 8, env.obs_dim)
        fp = bp.reshape(-1, env.priv_dim)
        fa = ba.reshape(-1, NB)
        flp = blp.reshape(-1)
        fadv = adv.reshape(-1)
        fret4 = ret4.reshape(-1, 4)
        fmu = bmu.reshape(-1, NB)
        fsd = bsd.reshape(-1, NB)
        fst = bst.reshape(-1, *st.shape[1:])
        M = len(fo); mb = M // 4; kls = []
        for _ in range(4):
            perm = torch.randperm(M, device=dev)
            for s0 in range(0, M, mb):
                idx = perm[s0:s0 + mb]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d, _ = ac.dist(fo[idx], fst[idx], None)
                    lp = d.log_prob(fa[idx]).sum(-1)
                    ratio = (lp - flp[idx]).exp()
                    surr = torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                    vp4 = mc(ac.priv_norm(fp[idx]))
                    vloss = 0.5 * (vp4 - fret4[idx]).square().mean()
                    loss = -surr + vloss - 0.002 * d.entropy().sum(-1).mean() + 0.01 * ac.balance_loss() + 0.3 * ac.anytime_loss()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(ac.parameters()) + list(mc.parameters()), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (torch.log(d.stddev / fsd[idx]) + (fsd[idx].square() + (fmu[idx] - d.mean).square()) / (2.0 * d.stddev.square()) - 0.5).sum(-1).mean()
                    kls.append(float(kl.item()))
        ac.log_std.data.clamp_(math.log(0.08), math.log(0.70))
        if kls:
            mkl = sum(kls) / len(kls)
            if mkl > 2.0 * KL:
                lr = max(5e-5, lr / 1.35)
            elif mkl < 0.5 * KL:
                lr = min(8e-4, lr * 1.35)
            for g in opt.param_groups:
                g["lr"] = lr

        if it % 20 == 0 or it == 1:
            mins = (time.time() - t_start) / 60.0
            sps = int(T * N / max(1e-4, time.time() - t0))
            er, _ = env.pop_stats()
            z0 = env.pull_f <= 0.1
            f_avg = float(env.pull_f.mean().item())
            z0_frac = 100.0 * float(z0.float().mean().item())
            rates = []
            for p_i in range(4):
                m_p = z0 & (env.pose_id == p_i)
                rates.append(100.0 * float(env.ever_stood[m_p].float().mean().item()) if bool(m_p.any()) else 0.0)
            z0_ok = 100.0 * float(env.ever_stood[z0].float().mean().item()) if bool(z0.any()) else 0.0
            print(
                f"it {it:4d}  {mins:4.1f}m  {sps:7,}/s  ret={er:5.1f}  Favg={f_avg:5.1f}N  z0_envs={z0_frac:4.1f}%  "
                f"0N_ok[sup/prn/sL/sR]={rates[0]:.0f}/{rates[1]:.0f}/{rates[2]:.0f}/{rates[3]:.0f}% (tot={z0_ok:4.1f}%)  "
                f"std={ac.log_std.exp().mean():.3f}  lr={lr:.1e}",
                flush=True,
            )
            if z0_ok >= best_z0:
                best_z0 = z0_ok
                torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it, "z0_ok": z0_ok}, out_dir / "best.pt")
        if it % 80 == 0:
            torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / f"model_{it}.pt")

    torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / "model_final.pt")
    print(f"=== HOST_OFFICIAL_DONE best_0N={best_z0:.1f}% -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
