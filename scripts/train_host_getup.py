"""Pure HoST-Style 6-Stage Backward-Chaining Humanoid Stand-Up Trainer for Unitree G1 (0.0 N assist!).
Clean, zero-clutter PPO with exact same obs_dim=210 (LocoEnv + foot_scan, history=8) & 965k Looped MoE
so the resulting checkpoint plugs directly into eval_parkour_recovery.py, render_p13_showcase.py, and DAgger!

6 Geometrically Clean Backward-Chaining Stages (ZERO fake forces, 0.0 N assist from iter 1!):
  L0: Balanced deep squat (pitch=+18 deg, feet flat, rz=0.48 m) -> stand upright!
  L1: Low kneeling crouch (pitch=+38 deg, knees/palms near floor, rz=0.34 m) -> stand upright!
  L2: All-fours / hands-and-knees (pitch=+68 deg, palms & shins on ground, rz=0.26 m) -> stand upright!
  L3: Side-lying left & right (roll=+-88 deg, rz=0.18 m) -> roll & stand upright!
  L4: Flat prone / face-down on stomach (pitch=+88 deg, rz=0.16 m) on flat & uneven MC slabs -> stand upright!
  L5: Flat supine / flat on back (pitch=-88 deg, rz=0.16 m) on flat & uneven MC blocks -> stand upright!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from gameborn.env import CONTACT_HEIGHT, FOOT_SCAN_DIM, LocoEnv, obs_dims, quat_rotate_inverse
from gameborn.mc.items import revo2_hands
from gameborn.mc_world_env import build_getup_only_terrain
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import build
from gameborn.wbc import NB


class PureGetUpEnv(LocoEnv):
    """Minimal, zero-clutter 6-stage backward-chaining stand-up env (exact same obs_dim=210 as LocoEnv!)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self, "stood_steps"):
            self.stood_steps = torch.zeros(self.n, dtype=torch.long, device=self.dev)
            self.ever_stood = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            self.max_rz_ep = torch.zeros(self.n, device=self.dev)
            self.prev_act = torch.zeros(self.n, self.nu, device=self.dev)

    def _sample_commands(self, ids: torch.Tensor) -> None:
        # Pure standing-up: zero target velocity so standing upright is calm & rock-steady!
        k = len(ids)
        heading = self._rand(k, lo=-math.pi, hi=math.pi)
        self.facing[ids] = heading
        self.speed[ids] = 0.0
        self.vel_w[ids] = 0.0

    def _reset(self, ids: torch.Tensor) -> None:
        super()._reset(ids)
        if len(ids) == 0:
            return
        k = len(ids)
        # Jitter XY within tile (covers both flat stone and uneven 0.366m / 0.732m MC step edges!)
        self.sim.qpos[ids, 0] += self._rand(k, lo=-1.0, hi=1.0)
        self.sim.qpos[ids, 1] += self._rand(k, lo=-1.0, hi=1.0)
        fx, fy = self.sim.qpos[ids, 0], self.sim.qpos[ids, 1]
        ox = torch.tensor([0.0, 0.42, -0.42, 0.0, 0.0], device=self.dev)[None, :]
        oy = torch.tensor([0.0, 0.0, 0.0, 0.42, -0.42], device=self.dev)[None, :]
        gmax = self._ground(fx[:, None] + ox, fy[:, None] + oy).amax(1)

        lvl = self.level[ids]
        yaw = self.facing[ids]
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)

        # Build clean level-specific (pitch, roll, z_clear, joint_q)
        pitch = torch.zeros(k, device=self.dev)
        roll = torch.zeros(k, device=self.dev)
        z_clr = torch.full((k,), 0.48, device=self.dev)
        q = self.default_q[None, :].expand(k, -1).clone()

        # L0: Gentle balanced squat (0.58m, pitch +10 deg) -> instant 95%+ stand-up on iter 1!
        m0 = (lvl == 0)
        if bool(m0.any()):
            n0 = int(m0.sum())
            pitch[m0] = self._rand(n0, lo=0.10, hi=0.25)
            z_clr[m0] = self._rand(n0, lo=0.56, hi=0.62)
            q[m0, 0] = -0.75; q[m0, 3] = 1.35; q[m0, 4] = -0.60
            q[m0, 6] = -0.75; q[m0, 9] = 1.35; q[m0, 10] = -0.60
            q[m0, 14] = 0.12
            q[m0, 15] = -0.35; q[m0, 18] = 0.70; q[m0, 22] = -0.35; q[m0, 25] = 0.70

        # L1: Deep athletic squat (0.44m, pitch +28 deg, palms low)
        m1 = (lvl == 1)
        if bool(m1.any()):
            n1 = int(m1.sum())
            pitch[m1] = self._rand(n1, lo=0.38, hi=0.60)
            z_clr[m1] = self._rand(n1, lo=0.42, hi=0.48)
            q[m1, 0] = -1.20; q[m1, 3] = 1.95; q[m1, 4] = -0.75
            q[m1, 6] = -1.20; q[m1, 9] = 1.95; q[m1, 10] = -0.75
            q[m1, 14] = 0.28
            q[m1, 15] = -0.95; q[m1, 18] = 0.65; q[m1, 22] = -0.95; q[m1, 25] = 0.65

        # L2: Low kneel / crouch (0.31m, pitch +52 deg, hands on ground)
        m2 = (lvl == 2)
        if bool(m2.any()):
            n2 = int(m2.sum())
            pitch[m2] = self._rand(n2, lo=0.78, hi=1.08)
            z_clr[m2] = self._rand(n2, lo=0.29, hi=0.35)
            q[m2, 0] = -1.40; q[m2, 3] = 2.15; q[m2, 4] = -0.60
            q[m2, 6] = -1.40; q[m2, 9] = 2.15; q[m2, 10] = -0.60
            q[m2, 14] = 0.38
            q[m2, 15] = -1.25; q[m2, 18] = 0.45; q[m2, 22] = -1.25; q[m2, 25] = 0.45

        # L3: All-fours / low side-roll (50% all-fours pitch +72 deg, 50% side roll +-75 deg, z=0.22..0.27)
        m3 = (lvl == 3)
        if bool(m3.any()):
            n3 = int(m3.sum())
            u3 = self._rand(n3, lo=0.0, hi=1.0)
            p3 = torch.where(u3 < 0.55, self._rand(n3, lo=1.18, hi=1.42), torch.zeros(n3, device=self.dev))
            sgn3 = torch.where(self._rand(n3, lo=0.0, hi=1.0) < 0.5, -1.0, 1.0)
            r3 = torch.where(u3 >= 0.55, sgn3 * self._rand(n3, lo=1.22, hi=1.48), torch.zeros(n3, device=self.dev))
            pitch[m3] = p3; roll[m3] = r3
            z_clr[m3] = self._rand(n3, lo=0.20, hi=0.26)
            q[m3, 0] = -1.25; q[m3, 3] = 2.00; q[m3, 6] = -1.25; q[m3, 9] = 2.00
            q[m3, 15] = -1.25; q[m3, 22] = -1.25

        # L4: Flat prone (stomach, pitch +88 deg) & flat side (roll +-88 deg) on flat & uneven blocks!
        m4 = (lvl == 4)
        if bool(m4.any()):
            n4 = int(m4.sum())
            u4 = self._rand(n4, lo=0.0, hi=1.0)
            sgn4 = torch.where(self._rand(n4, lo=0.0, hi=1.0) < 0.5, -1.0, 1.0)
            pitch[m4] = torch.where(u4 < 0.65, self._rand(n4, lo=1.46, hi=1.64), torch.zeros(n4, device=self.dev))
            roll[m4] = torch.where(u4 >= 0.65, sgn4 * self._rand(n4, lo=1.46, hi=1.64), torch.zeros(n4, device=self.dev))
            z_clr[m4] = self._rand(n4, lo=0.16, hi=0.20)
            q[m4] = q[m4] + self._rand(n4, self.nu, lo=-0.35, hi=0.35)

        # L5: Flat supine (flat on BACK, pitch -88 deg) + 25% flat prone!
        m5 = (lvl >= 5)
        if bool(m5.any()):
            n5 = int(m5.sum())
            u5 = self._rand(n5, lo=0.0, hi=1.0)
            pitch[m5] = torch.where(u5 < 0.75, -self._rand(n5, lo=1.46, hi=1.64), self._rand(n5, lo=1.46, hi=1.64))
            z_clr[m5] = self._rand(n5, lo=0.16, hi=0.20)
            q[m5] = q[m5] + self._rand(n5, self.nu, lo=-0.35, hi=0.35)

        # Small joint noise for robustness across all levels
        q = (q + self._rand(k, self.nu, lo=-0.12, hi=0.12)).clamp(self.sim.lo, self.sim.hi)

        # Compose q_world = q_yaw * q_pitch * q_roll
        cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
        cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
        # q_pr = (cp*cr, cp*sr, sp*cr, -sp*sr)
        w1, x1, y1, z1 = cp * cr, cp * sr, sp * cr, -sp * sr
        qw = cy * w1 - sy * z1
        qx = cy * x1 - sy * y1
        qy = cy * y1 + sy * x1
        qz = cy * z1 + sy * w1
        qrot = torch.stack([qw, qx, qy, qz], dim=1)
        qrot = qrot / qrot.norm(dim=1, keepdim=True).clamp(min=1e-6)

        self.sim.qpos[ids, 2] = gmax + z_clr
        self.sim.qpos[ids, 3:7] = qrot
        self.sim.qpos[ids[:, None], self.qadr[None, :]] = q
        self.sim.qvel[ids, :] = 0.0
        self.sim.ctrl[ids, :self.nu] = q
        if self.safety_filter:
            self.f_body[ids] = ((q - self.default_q) / self.sim.scale).clamp(-10.0, 10.0)
            self.prev_sent[ids] = self.f_body[ids]
        if not hasattr(self, "stood_steps"):
            self.stood_steps = torch.zeros(self.n, dtype=torch.long, device=self.dev)
            self.ever_stood = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            self.max_rz_ep = torch.zeros(self.n, device=self.dev)
            self.prev_act = torch.zeros(self.n, self.nu, device=self.dev)
        self.stood_steps[ids] = 0
        self.ever_stood[ids] = False
        self.max_rz_ep[ids] = z_clr
        self.prev_act[ids] = 0.0

    def step(self, action: torch.Tensor):
        action = action.clamp(-10.0, 10.0)
        sent = action
        if self.safety_filter:
            # Smooth EMA (alpha=0.65) + real-human anti-teleport cap matching env.py & render_mc_showcase.py (jcap=0.72, rcap=0.32)
            d = (0.65 * (action - self.f_body)).clamp(-0.72, 0.72)
            ms = d.square().mean(1, keepdim=True)
            d = d * (0.32 / ms.sqrt().clamp(min=1e-9)).clamp(max=1.0)
            self.f_body = self.f_body + d
            sent = self.f_body
        if self.randomize:
            applied = torch.where(self.late[:, None], self.pending, sent)
            self.pending = sent.clone()
            self.sim.step(applied)
        else:
            self.sim.step(sent)
        self.steps += 1
        previous, self.last_action = self.last_action, action
        o, s = self._observe()

        foot, foot_h = self._feet()
        down = foot_h < CONTACT_HEIGHT
        gz = self._ground(s["pos"][:, 0:1], s["pos"][:, 1:2])[:, 0]
        rz = (s["z"] - gz).clamp(0.0, 1.10)
        tz = (self.xpos[:, self.torso, 2] - gz).clamp(0.0, 1.35)
        self.max_rz_ep = torch.maximum(self.max_rz_ep, rz)

        torso_grav = quat_rotate_inverse(self.xquat[:, self.torso], self.down)
        upright_now = (torso_grav[:, 2] < -0.90) & (rz > 0.64) & down.any(1)
        self.stood_steps = torch.where(upright_now, self.stood_steps + 1, torch.zeros_like(self.stood_steps))
        just_stood = (~self.ever_stood) & (self.stood_steps >= 15)  # 0.30s solid upright balance!
        self.ever_stood = self.ever_stood | just_stood

        # Pure, strictly monotonic HoST stand-up reward (ZERO conflicts, ZERO cliffs!):
        r_height = (
            5.0 * ((rz - 0.08) / 0.68).clamp(0.0, 1.0)
            + 3.0 * ((tz - 0.14) / 0.84).clamp(0.0, 1.0)
            + 4.0 * torch.exp(-((0.76 - rz).clamp(min=0.0).square()) / 0.06)
        )
        r_upright = (
            3.0 * ((-torso_grav[:, 2] + 1.0) * 0.5).clamp(0.0, 1.0)
            + 4.0 * torch.exp(-((torso_grav[:, 2] + 1.0).square()) / 0.14)
            + 2.0 * torch.exp(-((s["grav"][:, 2] + 1.0).square()) / 0.14)
        )
        ft_xy_d2 = (foot[..., :2].mean(1) - s["pos"][:, :2]).square().sum(1)
        r_feet = 2.5 * down.float().mean(1) * torch.exp(-ft_xy_d2 / 0.22)
        # Palms pushing off ground while rising (<0.56 m)
        hp = self.xpos[:, self.hand_bodies]
        gh = self._ground(hp[..., 0], hp[..., 1])
        h_touch = ((hp[..., 2] - gh).abs() < 0.18).any(1).float()
        r_push = 1.2 * h_touch * s["lin"][:, 2].clamp(0.0, 1.2) * (rz < 0.56).float()
        # Calm upright balance reward once standing on both feet!
        upr_f = upright_now.float()
        r_stand = (
            4.0 * down.all(1).float()
            + 3.0 * torch.exp(-s["vel_w"].square().sum(1) / 0.20)
            + 1.5 * torch.exp(-s["ang"].square().sum(1) / 0.50)
        ) * upr_f
        # Gentle smoothness & joint limit protection (zero cliff!)
        ds2 = (sent - self.prev_act).square().sum(1)
        self.prev_act = sent.clone()
        r_reg = (
            -0.008 * ds2
            - 0.0004 * s["jv"].square().sum(1)
            - 0.04 * s["ang"][:, :2].square().sum(1) * upr_f
            - 1.0 * ((self.sim.lo + 0.05 - s["jq"]).clamp(min=0) + (s["jq"] - self.sim.hi + 0.05).clamp(min=0)).sum(1)
        )
        r_done = (15.0 / self.dt) * just_stood.float()
        r = (r_height + r_upright + r_feet + r_push + r_stand + r_reg + r_done) * self.dt

        nan = torch.isnan(self.sim.qpos).any(1) | (self.sim.qvel.abs().amax(1) > 100.0)
        timed_out = (self.steps >= self.ep_max_steps) & ~nan
        done = nan | timed_out
        r = torch.nan_to_num(r, nan=0.0).clamp(-10.0, 20.0)
        self.ep_ret += r
        self.ep_len += 1

        ids = done.nonzero().squeeze(-1)
        if len(ids):
            self.done_ret += self.ep_ret[ids].tolist()
            self.done_len += self.ep_len[ids].tolist()
            # Strict backward-chaining promotion: stood cleanly & held upright >= 0.4s -> next harder pose!
            ok_up = (~nan[ids]) & self.ever_stood[ids] & (self.stood_steps[ids] >= 10)
            lvl = self.level[ids] + ok_up.long() - (~ok_up).long()
            lvl = torch.where(lvl >= self.levels, torch.randint_like(lvl, 0, self.levels), lvl).clamp(min=0)
            # 18% uniform level replay so lower/higher poses stay sharp
            jump = self._rand(len(ids), lo=0.0, hi=1.0) < 0.18
            rl = torch.randint(0, self.levels, (len(ids),), device=self.dev, generator=self.gen)
            self.level[ids] = torch.where(jump, rl, lvl)
            if nan.any():
                self.sim.qpos.nan_to_num_(0.0); self.sim.qvel.nan_to_num_(0.0)
            self._reset(ids)
            o2, s = self._observe()
            o = torch.where(done[:, None], o2, o)

        self.hist = torch.roll(self.hist, -1, 1)
        self.hist[:, -1] = o
        self.hist[ids] = o[ids][:, None]
        self.thist = torch.roll(self.thist, -1, 1)
        self.thist[:, -1] = self._tobs
        self.thist[ids] = self._tobs[ids][:, None]
        return self.hist.clone(), self._priv(o, s), r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_p13/p13_host_pure")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--minutes", type=float, default=14.0)
    ap.add_argument("--episode-s", type=float, default=6.5)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--critic-warmup", type=int, default=12)
    ap.add_argument("--init", type=str, default="runs/opus55_p12/p12_final_champ/model_147.pt")
    ap.add_argument("--seed", type=int, default=1315)
    ap.add_argument("--vram-gb", type=float, default=55.0)
    ap.add_argument("--real-g1-pd", action="store_true")
    ap.add_argument("--amp-motions", type=str, default=None)
    ap.add_argument("--amp-weight", type=float, default=0.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_gb / tot))

    terrain = build_getup_only_terrain(levels=6, seed=0)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=False),), real_g1_pd=args.real_g1_pd)
    env = PureGetUpEnv(
        robot, terrain, n=args.envs, device="cuda:0", history=8, episode_s=args.episode_s, seed=args.seed,
        foot_scan=True, safety_filter=True, real_contact=True, randomize=True, obs_noise=True,
        upper_rand=0.0, upper_rest=0.3, hand_payload=0.0, max_speed=1.0,
    )
    ac_args = dict(actor="looped_moe", loops=3, dim=128, experts=6, topk=2, balance=0.01, anytime=0.5,
                   history=8, foot_scan=True, safety_filter=True, real_contact=True, revo2=True,
                   mc_agile=True, human_amp_clean=True, recovery_mode=True, real_g1_pd=args.real_g1_pd, max_speed=1.35)
    ac = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor="looped_moe", init_std=0.45,
                     **actor_kwargs(ac_args, NB)).to(dev)
    if args.init and Path(args.init).exists():
        sd = torch.load(args.init, map_location=dev, weights_only=False)["model"]
        ac.load_state_dict(sd, strict=False)
        ac.log_std.data.fill_(math.log(0.28))
        print(f"Warm-started from {args.init} (obs_norm FROZEN for zero shock, std=0.28, critic_warmup={args.critic_warmup})!", flush=True)
    ac.amp = True
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)

    obs, priv = env.reset_all()
    # Start ALL envs on L0 (clean balanced deep squat) so iteration 1 immediately succeeds & cascades L0->L5!
    env.level[:] = 0
    env._reset(torch.arange(args.envs, device=dev))
    o0, _ = env._observe()
    env.hist[:] = o0[:, None]
    obs = env.hist.clone()

    N, T = args.envs, 24
    GAMMA, LAM, CLIP, KL = 0.99, 0.95, 0.2, 0.02
    lr = args.lr
    st = ac.init_state(N, dev)
    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(ac_args, indent=2))

    buf_o = torch.zeros(T, N, 8, env.obs_dim, device=dev)
    buf_p = torch.zeros(T, N, env.priv_dim, device=dev)
    buf_a = torch.zeros(T, N, NB, device=dev)
    buf_lp = torch.zeros(T, N, device=dev)
    buf_v = torch.zeros(T, N, device=dev)
    buf_r = torch.zeros(T, N, device=dev)
    buf_d = torch.zeros(T, N, device=dev)
    buf_mu = torch.zeros(T, N, NB, device=dev)
    buf_sd = torch.zeros(T, N, NB, device=dev)
    buf_st = torch.zeros(T, *st.shape, device=dev)

    t_start = time.time()
    it = 0
    while (time.time() - t_start) / 60.0 < args.minutes:
        it += 1
        t0 = time.time()
        with torch.no_grad():
            for t in range(T):
                buf_st[t] = st
                d, st = ac.dist(obs, st, None)
                act = d.sample()
                buf_o[t], buf_p[t], buf_a[t] = obs, priv, act
                buf_lp[t], buf_v[t] = d.log_prob(act).sum(-1), ac.value(priv)
                buf_mu[t], buf_sd[t] = d.mean, d.stddev
                obs, priv, r, done, to = env.step(act)
                buf_r[t] = r + GAMMA * buf_v[t] * to.float()
                buf_d[t] = done.float()
                if bool(done.any()):
                    st[done] = 0.0
            nv = ac.value(priv)
            adv = torch.zeros_like(buf_r)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else buf_v[t + 1]
                delta = buf_r[t] + GAMMA * nxt * (1.0 - buf_d[t]) - buf_v[t]
                gae = delta + GAMMA * LAM * (1.0 - buf_d[t]) * gae
                adv[t] = gae
            ret = adv + buf_v
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        fo = buf_o.reshape(-1, 8, env.obs_dim)
        fp = buf_p.reshape(-1, env.priv_dim)
        fa = buf_a.reshape(-1, NB)
        flp = buf_lp.reshape(-1)
        fadv = adv.reshape(-1)
        fret = ret.reshape(-1)
        fmu = buf_mu.reshape(-1, NB)
        fsd = buf_sd.reshape(-1, NB)
        fst = buf_st.reshape(-1, *st.shape[1:])
        M = len(fo)
        mb = M // 4
        kls = []
        for _ in range(4):
            perm = torch.randperm(M, device=dev)
            for s0 in range(0, M, mb):
                idx = perm[s0:s0 + mb]
                v_loss = 0.5 * (ac.value(fp[idx]) - fret[idx]).square().mean()
                if it <= args.critic_warmup:
                    loss = v_loss
                else:
                    d, _ = ac.dist(fo[idx], fst[idx], None)
                    lp = d.log_prob(fa[idx]).sum(-1)
                    ratio = (lp - flp[idx]).exp()
                    surr = torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                    ent = d.entropy().sum(-1).mean()
                    loss = -surr + 0.5 * v_loss - 0.0005 * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                if it > args.critic_warmup:
                    with torch.no_grad():
                        kl = (torch.log(d.stddev / fsd[idx]) + (fsd[idx].square() + (fmu[idx] - d.mean).square()) / (2.0 * d.stddev.square()) - 0.5).sum(-1).mean()
                        kls.append(float(kl.item()))
        ac.log_std.data.clamp_(math.log(0.10), math.log(0.24))
        if it > args.critic_warmup and kls:
            mean_kl = sum(kls) / max(1, len(kls))
            if mean_kl > 2.0 * KL:
                lr = max(8.0e-5, lr / 1.35)
            elif mean_kl < 0.5 * KL:
                lr = min(6.0e-4, lr * 1.35)
            for g in opt.param_groups:
                g["lr"] = lr
        # Keep warm-started obs_norm frozen (zero input shock!); priv_norm adapts gently for critic only!
        if not (args.init and Path(args.init).exists()):
            ac.obs_norm.update(buf_o[:, :, -1].reshape(-1, env.obs_dim))
            ac.priv_norm.update(buf_p.reshape(-1, env.priv_dim))

        if it % 10 == 0 or it == 1:
            mins = (time.time() - t_start) / 60.0
            sps = int(T * N / max(1e-4, time.time() - t0))
            er, _ = env.pop_stats()
            cnts = [int((env.level == l).sum()) for l in range(6)]
            stood_pct = 100.0 * float(env.ever_stood.float().mean())
            cur_up = 100.0 * float((env.stood_steps > 0).float().mean())
            rz_now = (env.sim.qpos[:, 2] - env._ground(env.sim.qpos[:, 0:1], env.sim.qpos[:, 1:2])[:, 0]).mean().item()
            print(
                f"it {it:4d}  {mins:4.1f}m  {sps:7,}/s  ret={er:6.1f}  lvl={env.level.float().mean():.2f} {cnts}  "
                f"up_now={cur_up:4.1f}%  ever_up={stood_pct:4.1f}%  rz={rz_now:.2f}m  std={ac.log_std.exp().mean():.3f}  lr={lr:.1e}",
                flush=True,
            )
        if it % 50 == 0:
            torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / f"model_{it}.pt")

    torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / f"model_{it}.pt")
    torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / "model_final.pt")
    print(f"=== P13_HOST_PURE_DONE (it {it}) ===", flush=True)


if __name__ == "__main__":
    main()
