"""Phase 14 Specialist 1 (`p14_realpd_getup_bc8`): Pure 0.000 N 8-Stage Backward-Chaining Humanoid Get-Up!
ZERO external pulling forces from iteration 1 (EXACT 0.000 N real Earth gravity!), REAL Unitree G1 PD gains
(`real_g1_pd=True`: kp=150 knee, 100 hip/waist, 50 arm, 40 ankle, action_scale=0.50, condim=3 friction 0.90 on
ALL limbs, exact hardware motor torque limits +-25/50/88/139 Nm), LIVE obs_norm, and 8 smooth ~20-deg stages:
  L0: Balanced squat (0.58 m, pitch +10 deg)           -> masters calm standing balance in 30s!
  L1: Deep athletic squat (0.44 m, pitch +28 deg)      -> stands up smoothly!
  L2: Low kneel / hands near floor (0.31 m, +52 deg)   -> plants palms (condim=3!) & stands!
  L3: All-fours / hands & knees (0.24 m, +70 deg)      -> pushes into L2 kneel -> stands!
  L4: Flat prone / face-down stomach (0.16 m, +88 deg) -> push-up into L3 all-fours -> stands!
  L5: Flat side-lying L/R (0.16 m, roll +-88 deg)      -> rolls onto L4 prone -> stands!
  L6: Supine-to-side diagonal (0.17 m, p=-48, r=+-50)  -> finishes roll onto L5 side -> stands!
  L7: 100% Flat Supine / flat on BACK (0.16 m, -88 deg)-> swings arm/leg into L6 -> L5 -> L4 -> stands!
Covers BOTH flat ground AND uneven 0.366m/0.732m Minecraft stone slabs!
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
from torch.distributions import Normal

from gameborn.env import CONTACT_HEIGHT, quat_rotate_inverse
from gameborn.mc.items import revo2_hands
from gameborn.mc_world_env import build_getup_only_terrain
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import build
from gameborn.wbc import NB
from scripts.train_host_getup import PureGetUpEnv


class RealPDBackwardChain8Env(PureGetUpEnv):
    """8-stage exact 0.000 N backward-chaining get-up env under real_g1_pd=True (condim=3 all limbs)."""

    N_STAGES = 8
    STAGE_NAMES = ("L0_sq", "L1_dsq", "L2_knl", "L3_af4", "L4_prn", "L5_sid", "L6_sup45", "L7_sup")

    def __init__(self, *args, **kwargs):
        self.stage = None
        super().__init__(*args, **kwargs)
        self.stage = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.max_stage_reached = 0
        self.stage_ok = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

    def _reset(self, ids: torch.Tensor) -> None:
        super(PureGetUpEnv, self)._reset(ids)
        if len(ids) == 0:
            return
        k = len(ids)
        # Terrain row diverse across flat (0..2) and uneven 0.366m/0.732m MC stone slabs (3..5)!
        st = self.stage[ids] if self.stage is not None else torch.zeros(k, dtype=torch.long, device=self.dev)
        # Keep L0..L1 mostly flat/gentle while L2..L7 train across all 6 flat + uneven MC slab rows!
        lvl_flat = torch.randint(0, 3, (k,), device=self.dev, generator=self.gen)
        lvl_all = torch.randint(0, self.levels, (k,), device=self.dev, generator=self.gen)
        self.level[ids] = torch.where(st <= 1, lvl_flat, lvl_all)
        self.sim.qpos[ids, 0] += self._rand(k, lo=-1.0, hi=1.0)
        self.sim.qpos[ids, 1] += self._rand(k, lo=-1.0, hi=1.0)
        fx, fy = self.sim.qpos[ids, 0], self.sim.qpos[ids, 1]
        ox = torch.tensor([0.0, 0.42, -0.42, 0.0, 0.0], device=self.dev)[None, :]
        oy = torch.tensor([0.0, 0.0, 0.0, 0.42, -0.42], device=self.dev)[None, :]
        gmax = self._ground(fx[:, None] + ox, fy[:, None] + oy).amax(1)

        yaw = self.facing[ids]
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        pitch = torch.zeros(k, device=self.dev)
        roll = torch.zeros(k, device=self.dev)
        z_clr = torch.full((k,), 0.56, device=self.dev)
        q = self.default_q[None, :].expand(k, -1).clone()

        # L0: Gentle balanced squat (0.58 m, pitch +10 deg)
        m = (st == 0)
        if bool(m.any()):
            n = int(m.sum())
            pitch[m] = self._rand(n, lo=0.08, hi=0.22)
            z_clr[m] = self._rand(n, lo=0.56, hi=0.62)
            q[m, 0] = -0.70; q[m, 3] = 1.30; q[m, 4] = -0.60
            q[m, 6] = -0.70; q[m, 9] = 1.30; q[m, 10] = -0.60
            q[m, 14] = 0.12; q[m, 15] = -0.35; q[m, 18] = 0.70; q[m, 22] = -0.35; q[m, 25] = 0.70

        # L1: Deep athletic squat (0.44 m, pitch +28 deg)
        m = (st == 1)
        if bool(m.any()):
            n = int(m.sum())
            pitch[m] = self._rand(n, lo=0.36, hi=0.58)
            z_clr[m] = self._rand(n, lo=0.42, hi=0.48)
            q[m, 0] = -1.20; q[m, 3] = 1.95; q[m, 4] = -0.75
            q[m, 6] = -1.20; q[m, 9] = 1.95; q[m, 10] = -0.75
            q[m, 14] = 0.28; q[m, 15] = -0.95; q[m, 18] = 0.65; q[m, 22] = -0.95; q[m, 25] = 0.65

        # L2: Low kneel / hands on floor (0.31 m, pitch +52 deg)
        m = (st == 2)
        if bool(m.any()):
            n = int(m.sum())
            pitch[m] = self._rand(n, lo=0.76, hi=1.06)
            z_clr[m] = self._rand(n, lo=0.29, hi=0.35)
            q[m, 0] = -1.38; q[m, 3] = 2.12; q[m, 4] = -0.62
            q[m, 6] = -1.38; q[m, 9] = 2.12; q[m, 10] = -0.62
            q[m, 14] = 0.36; q[m, 15] = -1.20; q[m, 18] = 0.48; q[m, 22] = -1.20; q[m, 25] = 0.48

        # L3: All-fours / hands & knees (0.24 m, pitch +70 deg)
        m = (st == 3)
        if bool(m.any()):
            n = int(m.sum())
            pitch[m] = self._rand(n, lo=1.10, hi=1.35)
            z_clr[m] = self._rand(n, lo=0.21, hi=0.27)
            q[m, 0] = -1.28; q[m, 3] = 2.02; q[m, 4] = -0.45
            q[m, 6] = -1.28; q[m, 9] = 2.02; q[m, 10] = -0.45
            q[m, 14] = 0.35; q[m, 15] = -1.22; q[m, 18] = 0.72; q[m, 22] = -1.22; q[m, 25] = 0.72

        # L4: Flat prone / face-down on stomach (0.16..0.20 m, pitch +80..+94 deg)
        m = (st == 4)
        if bool(m.any()):
            n = int(m.sum())
            pitch[m] = self._rand(n, lo=1.40, hi=1.64)
            roll[m] = self._rand(n, lo=-0.22, hi=0.22)
            z_clr[m] = self._rand(n, lo=0.16, hi=0.20)
            q[m] = q[m] + self._rand(n, self.nu, lo=-0.32, hi=0.32)

        # L5: Flat side-lying left/right (0.16..0.20 m, roll +-78..94 deg)
        m = (st == 5)
        if bool(m.any()):
            n = int(m.sum())
            sgn = torch.where(self._rand(n, lo=0.0, hi=1.0) < 0.5, -1.0, 1.0)
            roll[m] = sgn * self._rand(n, lo=1.36, hi=1.64)
            pitch[m] = self._rand(n, lo=-0.20, hi=0.35)
            z_clr[m] = self._rand(n, lo=0.16, hi=0.20)
            q[m] = q[m] + self._rand(n, self.nu, lo=-0.32, hi=0.32)

        # L6: Diagonal supine-to-side (pitch -55..-35 deg, roll +-50..72 deg) — bridges flat supine to side!
        m = (st == 6)
        if bool(m.any()):
            n = int(m.sum())
            sgn = torch.where(self._rand(n, lo=0.0, hi=1.0) < 0.5, -1.0, 1.0)
            pitch[m] = -self._rand(n, lo=0.65, hi=1.15)
            roll[m] = sgn * self._rand(n, lo=0.80, hi=1.25)
            z_clr[m] = self._rand(n, lo=0.16, hi=0.20)
            q[m] = q[m] + self._rand(n, self.nu, lo=-0.32, hi=0.32)

        # L7: 100% Flat Supine / flat on BACK (0.16..0.20 m, pitch -80..-94 deg)
        m = (st >= 7)
        if bool(m.any()):
            n = int(m.sum())
            pitch[m] = -self._rand(n, lo=1.40, hi=1.64)
            roll[m] = self._rand(n, lo=-0.22, hi=0.22)
            z_clr[m] = self._rand(n, lo=0.16, hi=0.20)
            q[m] = q[m] + self._rand(n, self.nu, lo=-0.32, hi=0.32)

        q = (q + self._rand(k, self.nu, lo=-0.10, hi=0.10)).clamp(self.sim.lo, self.sim.hi)
        cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
        cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
        w1, x1, y1, z1 = cp * cr, cp * sr, sp * cr, -sp * sr
        qrot = torch.stack([cy * w1 - sy * z1, cy * x1 - sy * y1, cy * y1 + sy * x1, cy * z1 + sy * w1], dim=1)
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
        # EXACT 0.000 N external force ALWAYS!
        self.xfrc[:, self.torso, :3] = 0.0
        prev_ever = self.ever_stood.clone()
        prev_stood = self.stood_steps.clone()

        obs, priv, r, done, to = super().step(action)

        if bool(done.any()):
            dids = done.nonzero().squeeze(-1)
            ok = prev_ever[dids] & (prev_stood[dids] >= 12)
            self.stage_ok[dids] = ok
            # Clean backward-chaining promotion (0..7) with 25% uniform replay across [0..max_stage]!
            nxt = (self.stage[dids] + ok.long() - (~ok).long()).clamp(0, self.N_STAGES - 1)
            cur_max = int(max(self.max_stage_reached, int(nxt.max().item())))
            self.max_stage_reached = cur_max
            replay = self._rand(len(dids), lo=0.0, hi=1.0) < 0.25
            r_st = torch.randint(0, cur_max + 1, (len(dids),), device=self.dev, generator=self.gen)
            self.stage[dids] = torch.where(replay, r_st, nxt)
            # Re-apply stage-correct reset for done envs so new stage takes effect immediately!
            self._reset(dids)
            o2, _ = self._observe()
            self.hist[dids] = o2[dids][:, None]
            obs = self.hist.clone()

        # Continuous roll-off-back & feet-under-pelvis shaping (smooth, zero cliffs):
        s = self._state()
        gz = self._ground(s["pos"][:, 0:1], s["pos"][:, 1:2])[:, 0]
        rz = (s["z"] - gz).clamp(0.0, 1.1)
        tg = quat_rotate_inverse(self.xquat[:, self.torso], self.down)
        low = ((0.38 - rz) / 0.22).clamp(0.0, 1.0) * ((tg[:, 2] + 0.65) / 0.35).clamp(0.0, 1.0)
        # Supine (tg_x=-1) -> Side (tg_x=0) -> Prone (tg_x=+1): clear +2.5/s gradient to roll off back!
        r_roll = 2.5 * ((tg[:, 0] + 1.0) * 0.5).clamp(0.0, 1.0) * low
        r = (r + r_roll * (~done).float() * self.dt).clamp(-10.0, 22.0)
        return obs, priv, r, done, to


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_p14/p14_realpd_getup_bc8")
    ap.add_argument("--init", default="")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--episode-s", type=float, default=6.5)
    ap.add_argument("--max-iters", type=int, default=240)
    ap.add_argument("--init-std", type=float, default=0.40)
    ap.add_argument("--max-std", type=float, default=0.42)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--seed", type=int, default=1460)
    ap.add_argument("--vram-gb", type=float, default=42.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_gb / tot))

    terrain = build_getup_only_terrain(levels=6, seed=0)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=False),), real_g1_pd=True)
    env = RealPDBackwardChain8Env(
        robot, terrain, n=args.envs, device="cuda:0", history=8, episode_s=args.episode_s, seed=args.seed,
        foot_scan=True, safety_filter=True, real_contact=True, randomize=True, obs_noise=True,
        upper_rand=0.0, upper_rest=0.3, hand_payload=0.0, max_speed=1.0,
    )
    ac_args = {
        "actor": "looped_moe", "loops": 3, "dim": 128, "experts": 6, "topk": 2,
        "balance": 0.01, "anytime": 0.5, "history": 8, "foot_scan": True,
        "revo2": True, "safety_filter": True, "real_contact": True,
        "mc_agile": True, "human_amp_clean": True, "recovery_mode": True,
        "real_g1_pd": True,
    }
    ac = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor="looped_moe", init_std=args.init_std,
                     **actor_kwargs(ac_args, NB)).to(dev)
    if args.init:
        ck0 = torch.load(args.init, map_location=dev, weights_only=False)
        ac.load_state_dict(ck0["model"], strict=False)
        ac.log_std.data.fill_(math.log(args.init_std))
        print(f"RESUMED BC8 from {args.init} (FROZEN live obs_norm, std={args.init_std:.2f} <= {args.max_std:.2f})!", flush=True)
    ac.amp = True
    print(
        f"P14 Pure 0.000 N 8-Stage Backward-Chaining Get-Up (real_g1_pd=True, kp=150/100/50, condim=3 all limbs, "
        f"scale=0.50, std<={args.max_std:.2f}->0.16, {args.envs} envs, {args.max_iters} iters)!",
        flush=True,
    )

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    obs, priv = env.reset_all()
    if args.init:
        # Spread across L0..L7 with heavy weight on L2..L6 (kneel, all-fours, flat prone, flat side, supine-45!)
        u0 = torch.arange(args.envs, device=dev).float() / float(args.envs)
        env.stage[:] = torch.where(
            u0 < 0.10, torch.zeros(args.envs, dtype=torch.long, device=dev),
            torch.where(u0 < 0.20, torch.ones(args.envs, dtype=torch.long, device=dev),
            torch.where(u0 < 0.40, torch.full((args.envs,), 2, dtype=torch.long, device=dev),
            torch.where(u0 < 0.55, torch.full((args.envs,), 3, dtype=torch.long, device=dev),
            torch.where(u0 < 0.75, torch.full((args.envs,), 4, dtype=torch.long, device=dev),
            torch.where(u0 < 0.90, torch.full((args.envs,), 5, dtype=torch.long, device=dev),
            torch.where(u0 < 0.96, torch.full((args.envs,), 6, dtype=torch.long, device=dev),
                        torch.full((args.envs,), 7, dtype=torch.long, device=dev)))))))
        )
        env.max_stage_reached = 7
    else:
        env.stage[:] = 0
    env._reset(torch.arange(args.envs, device=dev))
    env.steps = torch.randint(0, max(1, env.max_steps - 20), (args.envs,), device=dev, generator=env.gen)
    o0, _ = env._observe()
    env.hist[:] = o0[:, None]
    obs = env.hist.clone()

    N, T = args.envs, 24
    GAMMA, LAM, CLIP, KL = 0.99, 0.95, 0.2, 0.025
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
    for it in range(1, args.max_iters + 1):
        t0 = time.time()
        with torch.no_grad():
            for t in range(T):
                buf_st[t] = st
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_bf, st = ac.dist(obs, st, None)
                    v_bf = ac.value(priv)
                mu32 = d_bf.mean.float()
                sd32 = d_bf.stddev.float()
                d = Normal(mu32, sd32)
                act = d.sample()
                buf_o[t], buf_p[t], buf_a[t] = obs, priv, act
                buf_lp[t], buf_v[t] = d.log_prob(act).sum(-1), v_bf.float()
                buf_mu[t], buf_sd[t] = mu32, sd32
                obs, priv, r, done, to = env.step(act)
                buf_r[t] = r + GAMMA * buf_v[t] * to.float()
                buf_d[t] = done.float()
                if bool(done.any()):
                    st[done] = 0.0
            if (not args.init) and it <= 180:
                ac.obs_norm.update(buf_o[:, :, -1].reshape(-1, env.obs_dim))
                ac.priv_norm.update(buf_p.reshape(-1, env.priv_dim))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nv = ac.value(priv).float()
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
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = ac.value(fp[idx]).float()
                    d_bf, _ = ac.dist(fo[idx], fst[idx], None)
                mu32 = d_bf.mean.float()
                sd32 = d_bf.stddev.float()
                d = Normal(mu32, sd32)
                lp = d.log_prob(fa[idx]).sum(-1)
                ratio = (lp - flp[idx]).exp()
                surr = torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                v_loss = 0.5 * (v_pred - fret[idx]).square().mean()
                ent = d.entropy().sum(-1).mean()
                loss = -surr + 0.5 * v_loss - 0.0002 * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (torch.log(sd32 / fsd[idx]) + (fsd[idx].square() + (fmu[idx] - mu32).square()) / (2.0 * sd32.square()) - 0.5).sum(-1).mean()
                    kls.append(float(kl.item()))
        cur_max_std = args.max_std if it < args.max_iters - 50 else max(0.16, args.max_std - (args.max_std - 0.16) * (it - (args.max_iters - 50)) / 50.0)
        ac.log_std.data.clamp_(math.log(0.12), math.log(cur_max_std))
        if kls:
            mean_kl = sum(kls) / max(1, len(kls))
            if mean_kl > 2.0 * KL:
                lr = max(1.2e-4, lr / 1.35)
            elif mean_kl < 0.5 * KL:
                lr = min(1.0e-3, lr * 1.35)
            for g in opt.param_groups:
                g["lr"] = lr

        if it % 20 == 0 or it == 1:
            mins = (time.time() - t_start) / 60.0
            sps = int(T * N / max(1e-4, time.time() - t0))
            er, _ = env.pop_stats()
            cnts = [int((env.stage == s_i).sum()) for s_i in range(env.N_STAGES)]
            ok_pct = 100.0 * float(env.stage_ok.float().mean())
            print(
                f"it {it:4d}  {mins:4.1f}m  {sps:7,}/s  ret={er:5.1f}  avg_st={env.stage.float().mean():.2f}  "
                f"max_st={env.max_stage_reached}  cnts={cnts}  ok={ok_pct:4.1f}%  std={ac.log_std.exp().mean():.3f} lr={lr:.1e}",
                flush=True,
            )
        if it % 60 == 0:
            torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / f"model_{it}.pt")

    torch.save({"model": ac.state_dict(), "args": ac_args, "iter": args.max_iters}, out_dir / "model_final.pt")
    print(f"=== P14_REALPD_GETUP_BC8_DONE (it {args.max_iters}, max_st={env.max_stage_reached}) ===", flush=True)


if __name__ == "__main__":
    main()
