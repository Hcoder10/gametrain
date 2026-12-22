"""Phase 15 Wave 1A (GPU 0): Real-Mocap Human-Style 0.000 N Get-Up Specialist under Real Unitree G1 PD!
Upgrades Phase 14 BC8 with REAL 120 Hz optical human mocap (`bank_getup_50hz_win5.pt` from CMRobot/MotionDecode
Lie_Down_to_Stand + Prone_to_Stand + Sit_to_Stand + LAFAN1 fallAndGetUp1-3):
  1. Multi-Critic Win5 AMP Discriminator (225-D, 5-frame 0.40s windows, 100% rising human get-up transitions)
     -> teaches real human roll -> hand-plant (condim=3) -> push-up -> tripod -> stand biomechanics!
  2. Stage-matched Real-Mocap RSI (35% of resets sample actual human mid-getup states at the stage's height band!)
     -> breaks the sparse-exploration wall at L4 (flat prone), L5 (side), L6 (supine-45), and L7 (flat supine)!
  3. 100% Real Unitree G1 PD (`real_g1_pd=True`: kp=150/100/50/40, condim=3 all limbs, hardware torque limits,
     Phase 15 hardware-safe joint velocity caps jcap<=0.72 / rcap<=0.30, EXACT 0.000 N external force ALWAYS!).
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

from gameborn.amp import AMPDiscriminator, StrideWindowMotionLibrary, amp_kinematic_45_features
from gameborn.env import quat_rotate_inverse
from gameborn.mc.items import revo2_hands
from gameborn.mc_world_env import build_getup_only_terrain
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import build
from gameborn.wbc import NB
from scripts.train_p14_realpd_getup_bc8 import RealPDBackwardChain8Env


class MocapGetUpBC8Env(RealPDBackwardChain8Env):
    """8-stage 0.000 N backward-chaining get-up env augmented with real-human mocap RSI poses."""

    STAGE_RZ_BANDS = (
        (0.50, 0.70),  # L0: squat
        (0.38, 0.56),  # L1: deep squat
        (0.26, 0.44),  # L2: kneel
        (0.18, 0.36),  # L3: all-fours
        (0.08, 0.28),  # L4: prone
        (0.08, 0.28),  # L5: side
        (0.06, 0.25),  # L6: diag supine
        (0.05, 0.24),  # L7: flat supine
    )

    def __init__(self, *args, getup_lib: StrideWindowMotionLibrary | None = None, mocap_rsi_prob: float = 0.35, **kwargs):
        self._getup_lib = getup_lib
        self._mocap_rsi_prob = float(mocap_rsi_prob)
        self.last_rsi_ids = None
        super().__init__(*args, **kwargs)

    def _reset(self, ids: torch.Tensor) -> None:
        super()._reset(ids)
        self.last_rsi_ids = None
        if len(ids) == 0 or self.stage is None or self._getup_lib is None or self._mocap_rsi_prob <= 0.0:
            return
        use_rsi = self._rand(len(ids), lo=0.0, hi=1.0) < self._mocap_rsi_prob
        if not bool(use_rsi.any()):
            return
        rids = ids[use_rsi]
        st_r = self.stage[rids]
        # Sample stage-matched real human rising poses from MotionDecode + LAFAN1!
        for s_i in range(self.N_STAGES):
            m = (st_r == s_i)
            if not bool(m.any()):
                continue
            sub = rids[m]
            lo, hi = self.STAGE_RZ_BANDS[s_i]
            pose = self._getup_lib.sample_getup_rsi(len(sub), rz_lo=lo, rz_hi=hi)
            if pose is None:
                continue
            # Preserve spawn XY and align yaw + terrain height cleanly
            fx, fy = self.sim.qpos[sub, 0], self.sim.qpos[sub, 1]
            ox = torch.tensor([0.0, 0.40, -0.40, 0.0, 0.0], device=self.dev)[None, :]
            oy = torch.tensor([0.0, 0.0, 0.0, 0.40, -0.40], device=self.dev)[None, :]
            gmax = self._ground(fx[:, None] + ox, fy[:, None] + oy).amax(1)
            rz = pose["root_z"].clamp(0.10, 0.78)
            q_pose = pose["q"].clamp(self.sim.lo, self.sim.hi)
            quat = pose["quat"]
            quat = quat / quat.norm(dim=1, keepdim=True).clamp(min=1e-6)
            self.sim.qpos[sub, 2] = gmax + rz + 0.03
            self.sim.qpos[sub, 3:7] = quat
            self.sim.qpos[sub[:, None], self.qadr[None, :]] = q_pose
            # Start calmly with damped reference velocities (35%) so contact settles without bounce!
            self.sim.qvel[sub, :] = 0.0
            self.sim.qvel[sub[:, None], self.vadr[None, :]] = (0.35 * pose["qd"]).clamp(-4.0, 4.0)
            self.sim.ctrl[sub, :self.nu] = q_pose
            if self.safety_filter:
                self.f_body[sub] = ((q_pose - self.default_q) / self.sim.scale).clamp(-10.0, 10.0)
                self.prev_sent[sub] = self.f_body[sub]
            self.max_rz_ep[sub] = rz
        self.last_rsi_ids = rids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_p15/p15_realpd_getup_mocap")
    ap.add_argument("--init", default="runs/opus55_p15/p15_realpd_walk_clean/model_final.pt")
    ap.add_argument("--amp-bank", default="data/mocap_g1/banks/bank_getup_50hz_win5.pt")
    ap.add_argument("--amp-weight", type=float, default=1.8)
    ap.add_argument("--mocap-rsi-prob", type=float, default=0.35)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--episode-s", type=float, default=7.0)
    ap.add_argument("--max-iters", type=int, default=280)
    ap.add_argument("--init-std", type=float, default=0.44)
    ap.add_argument("--max-std", type=float, default=0.45)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--seed", type=int, default=1510)
    ap.add_argument("--vram-gb", type=float, default=42.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_gb / tot))

    amp_lib = StrideWindowMotionLibrary(args.amp_bank, device=dev)
    print(f"Loaded Get-Up Win5 AMP+RSI bank: {len(amp_lib):,} windows | cats={amp_lib.clip_names}", flush=True)

    terrain = build_getup_only_terrain(levels=6, seed=args.seed)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=False),), real_g1_pd=True)
    env = MocapGetUpBC8Env(
        robot, terrain, n=args.envs, device="cuda:0", history=8, episode_s=args.episode_s, seed=args.seed,
        foot_scan=True, safety_filter=True, real_contact=True, randomize=True, obs_noise=True,
        upper_rand=0.0, upper_rest=0.15, hand_payload=0.0, payload=1.5, body_contact_w=0.0,
        trench_fail=0.0, mc_agile=True, human_amp_clean=True, max_speed=0.0,
        getup_lib=amp_lib, mocap_rsi_prob=args.mocap_rsi_prob,
    )

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    ac_args = dict(ck["args"])
    ac_args["real_g1_pd"] = True
    ac_args["amp_bank"] = args.amp_bank
    ac = ActorCritic(
        env.obs_dim, env.priv_dim, NB, 8,
        actor=ac_args["actor"], init_std=args.init_std, multi_critic=True, **actor_kwargs(ac_args, NB),
    ).to(dev)
    # Warm-start actor & obs_norm from clean real-G1-PD walker, fresh value heads for multi-critic get-up!
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("critic") and not k.startswith("style_critic")}
    ac.load_state_dict(sd, strict=False)
    # Soften loaded obs_norm so fallen grav_z / pitch / roll immediately adapt cleanly!
    for norm_attr in ("obs_norm", "priv_norm"):
        nm = getattr(ac, norm_attr, None)
        if nm is not None and hasattr(nm, "count"):
            nm.count.clamp_(max=5000.0)
    ac.log_std.data.fill_(math.log(args.init_std))
    (out_dir / "args.json").write_text(json.dumps(ac_args, indent=2))

    amp_disc = AMPDiscriminator(amp_lib.trans_dim, hidden=(512, 256), grad_pen=5.0).to(dev)
    amp_disc.set_norm(amp_lib.mean, amp_lib.std)
    amp_opt = torch.optim.Adam(amp_disc.parameters(), lr=1e-4)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    lr = args.lr
    N, T = args.envs, 24
    GAMMA, LAM, CLIP, KL = 0.99, 0.95, 0.20, 0.012

    obs, priv = env.reset_all()
    st = ac.init_state(N, dev)
    H_LEN = amp_lib.stride_ticks * (amp_lib.n_win - 1) + 1
    H_IDX = torch.arange(0, H_LEN, amp_lib.stride_ticks, device=dev)
    f0 = amp_kinematic_45_features(env)
    amp_hist = f0[:, None, :].repeat(1, H_LEN, 1)

    buf_o = torch.zeros(T, N, 8, env.obs_dim, device=dev)
    buf_p = torch.zeros(T, N, env.priv_dim, device=dev)
    buf_a = torch.zeros(T, N, NB, device=dev)
    buf_lp = torch.zeros(T, N, device=dev)
    buf_v = torch.zeros(T, N, device=dev)
    buf_sv = torch.zeros(T, N, device=dev)
    buf_r = torch.zeros(T, N, device=dev)
    buf_sr = torch.zeros(T, N, device=dev)
    buf_d = torch.zeros(T, N, device=dev)
    buf_to = torch.zeros(T, N, device=dev)
    buf_mu = torch.zeros(T, N, NB, device=dev)
    buf_sd = torch.zeros(T, N, NB, device=dev)
    buf_st = torch.zeros(T, *st.shape, device=dev)
    buf_amp = torch.zeros(T, N, amp_lib.trans_dim, device=dev)
    buf_low = torch.zeros(T, N, dtype=torch.bool, device=dev)

    t_start = time.time()
    print(f"=== P15 REAL-PD MOCAP GET-UP: {args.name} | {N} envs | 0.000 N | amp_w={args.amp_weight} | rsi={args.mocap_rsi_prob} ===", flush=True)

    for it in range(1, args.max_iters + 1):
        t0 = time.time()
        ac.eval()
        with torch.no_grad():
            for t in range(T):
                buf_st[t] = st
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_bf, st = ac.dist(obs, st, None)
                    v_pred = ac.value(priv).float()
                    sv_pred = ac.style_value(priv).float()
                d = Normal(d_bf.mean.float(), d_bf.stddev.float())
                act = d.sample()
                buf_o[t], buf_p[t], buf_a[t] = obs, priv, act
                buf_lp[t] = d.log_prob(act).sum(-1)
                buf_v[t], buf_sv[t] = v_pred, sv_pred
                buf_mu[t], buf_sd[t] = d.mean, d.stddev

                obs, priv, rew, done, to = env.step(act)
                f1 = amp_kinematic_45_features(env)
                amp_hist[:, :-1] = amp_hist[:, 1:].clone()
                amp_hist[:, -1] = f1
                win_fake = amp_hist[:, H_IDX, :].reshape(N, amp_lib.trans_dim)
                buf_amp[t] = win_fake
                # Track whether robot is currently rising from fallen/low posture vs standing
                rz_now = f1[:, 32]
                buf_low[t] = (rz_now < 0.66)
                r_amp = amp_disc.reward(win_fake) * args.amp_weight * env.dt

                buf_r[t] = rew
                buf_sr[t] = r_amp
                buf_d[t] = done.float()
                buf_to[t] = to.float()

                if bool(done.any()):
                    dids = done.nonzero().squeeze(-1)
                    st[dids] = 0.0
                    f_rst = amp_kinematic_45_features(env)[dids]
                    amp_hist[dids] = f_rst[:, None, :].repeat(1, H_LEN, 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nv = ac.value(priv).float()
                nsv = ac.style_value(priv).float()

        # Train Win5 AMP Discriminator on rising human get-up windows + calm standing windows!
        amp_disc.train()
        fake_all = buf_amp.reshape(-1, amp_lib.trans_dim)
        low_all = buf_low.reshape(-1)
        amp_stats = {"loss": 0.0, "d_real": 0.0, "d_fake": 0.0}
        bs_amp = 4096
        for _ in range(3):
            idx = torch.randint(0, len(fake_all), (bs_amp,), device=dev)
            fk = fake_all[idx]
            gu_m = low_all[idx]
            real_b, _ = amp_lib.sample_speed_matched(torch.full((bs_amp,), 0.45, device=dev), getup_mask=gu_m)
            aloss, st_a = amp_disc.loss(real_b, fk)
            amp_opt.zero_grad()
            aloss.backward()
            torch.nn.utils.clip_grad_norm_(amp_disc.parameters(), 1.0)
            amp_opt.step()
            for k in amp_stats:
                amp_stats[k] += st_a[k] / 3.0

        # Multi-Critic GAE: separate normalized advantage for task reward + human AMP style reward!
        adv_t = torch.zeros_like(buf_r)
        adv_s = torch.zeros_like(buf_sr)
        last_t = torch.zeros(N, device=dev)
        last_s = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nt = 1.0 - buf_d[t]
            nv_t = nv if t == T - 1 else buf_v[t + 1]
            nsv_t = nsv if t == T - 1 else buf_sv[t + 1]
            r_t = buf_r[t] + GAMMA * buf_to[t] * nv_t
            r_s = buf_sr[t] + GAMMA * buf_to[t] * nsv_t
            delta_t = r_t + GAMMA * nv_t * nt - buf_v[t]
            delta_s = r_s + GAMMA * nsv_t * nt - buf_sv[t]
            last_t = delta_t + GAMMA * LAM * nt * last_t
            last_s = delta_s + GAMMA * LAM * nt * last_s
            adv_t[t], adv_s[t] = last_t, last_s
        ret_t = adv_t + buf_v
        ret_s = adv_s + buf_sv
        adv_t_n = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        adv_s_n = (adv_s - adv_s.mean()) / (adv_s.std() + 1e-8)
        # Task reward drives 100% standup reliability; AMP style reward sculpts smooth human biomechanics!
        adv = 0.72 * adv_t_n + 0.28 * adv_s_n
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        ac.train()
        fo = buf_o.reshape(-1, 8, env.obs_dim)
        fp = buf_p.reshape(-1, env.priv_dim)
        fa = buf_a.reshape(-1, NB)
        flp = buf_lp.reshape(-1)
        fadv = adv.reshape(-1)
        fret_t = ret_t.reshape(-1)
        fret_s = ret_s.reshape(-1)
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
                    vp = ac.value(fp[idx]).float()
                    svp = ac.style_value(fp[idx]).float()
                    d_bf, _ = ac.dist(fo[idx], fst[idx], None)
                mu32 = d_bf.mean.float()
                sd32 = d_bf.stddev.float()
                d = Normal(mu32, sd32)
                lp = d.log_prob(fa[idx]).sum(-1)
                ratio = (lp - flp[idx]).exp()
                surr = torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                v_loss = 0.5 * (vp - fret_t[idx]).square().mean() + 0.5 * (svp - fret_s[idx]).square().mean()
                ent = d.entropy().sum(-1).mean()
                loss = -surr + 0.5 * v_loss - 0.0002 * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = (torch.log(sd32 / fsd[idx]) + (fsd[idx].square() + (fmu[idx] - mu32).square()) / (2.0 * sd32.square()) - 0.5).sum(-1).mean()
                    kls.append(float(kl.item()))

        cur_max_std = args.max_std if it < args.max_iters - 60 else max(0.16, args.max_std - (args.max_std - 0.16) * (it - (args.max_iters - 60)) / 60.0)
        ac.log_std.data.clamp_(math.log(0.12), math.log(cur_max_std))
        if kls:
            mkl = sum(kls) / max(1, len(kls))
            if mkl > 2.0 * KL:
                lr = max(1.0e-4, lr / 1.35)
            elif mkl < 0.5 * KL:
                lr = min(8.0e-4, lr * 1.35)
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
                f"max_st={env.max_stage_reached}  cnts={cnts}  ok={ok_pct:4.1f}%  "
                f"amp(r={amp_stats['d_real']:+.2f}/f={amp_stats['d_fake']:+.2f})  std={ac.log_std.exp().mean():.3f} lr={lr:.1e}",
                flush=True,
            )
        if it % 70 == 0:
            torch.save({"model": ac.state_dict(), "args": ac_args, "iter": it}, out_dir / f"model_{it}.pt")

    torch.save({"model": ac.state_dict(), "args": ac_args, "iter": args.max_iters}, out_dir / "model_final.pt")
    print(f"=== P15_REALPD_GETUP_MOCAP_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
