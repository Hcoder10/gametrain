"""Week 4 — Task-Conditioned Full-Body AMP + Real-Tool Minecraft Manipulation Trainer (`neq == 0`, `real_g1_pd=True`).

Trains a Factorized Looped MoE policy with:
  - Real free-body Phase-4 Revo2 tools (`iron_axe`, `iron_pickaxe`, `iron_sword`, `model.neq == 0`)
  - Real dexterous Revo2 hand skills (`pick_item`, `place_block`, `furnace_load`, `model.neq == 0`)
  - Task-conditioned full-body LSGAN AMP Discriminator (`q[29] + 0.1*qd[29]`, GP=10) over 33 real 50 Hz human mocap clips!
  - Optional Stage-3 multi-teacher distillation (`--tools-teacher`, `--dex-teacher`) into one unified 6-skill policy!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gameborn.mc_amp_tools_env import (
    MCToolsAMPEnv,
    N_TASKS,
    OBS_DIM,
    POLICY_ACT_DIM,
    T_AXE_CHOP,
    T_FURNACE_LOAD,
    T_PICK_ITEM,
    T_PICKAXE_MINE,
    T_PLACE_BLOCK,
    T_SWORD_FIGHT,
    TASK_NAMES,
)
from gameborn.models import ActorCritic
from gameborn.wbc import NB

TASK_AMP_GLOBS: dict[int, tuple[str, ...]] = {
    T_AXE_CHOP: (
        "data/amp_motions/mining/axe_chop.npz",
        "data/amp_motions/opus55/chop_log.npz",
        "data/amp_motions/survival/chop_grounded.npz",
    ),
    T_PICKAXE_MINE: (
        "data/amp_motions/mining/pickaxe_overhead.npz",
        "data/amp_motions/slash/overhead_cleave.npz",
    ),
    T_SWORD_FIGHT: (
        "data/amp_motions/opus55/sword_*.npz",
        "data/amp_motions/slash/*.npz",
    ),
    T_PICK_ITEM: (
        "data/amp_motions/survival/craft_pick_place.npz",
        "data/amp_motions/opus55/v3/build_carry_place.npz",
        "data/amp_motions/opus55/v3/craft_place_a.npz",
    ),
    T_PLACE_BLOCK: (
        "data/amp_motions/opus55/v3/build_carry_place.npz",
        "data/amp_motions/opus55/v3/craft_place_b.npz",
    ),
    T_FURNACE_LOAD: (
        "data/amp_motions/opus55/v3/furnace_squat_load.npz",
        "data/amp_motions/opus55/v3/chest_open_deposit.npz",
        "data/amp_motions/survival/furnace_squat_load.npz",
    ),
}


AMP_UPPER11_IDX = (12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25)
AMP_TRANS_DIM = 44  # 2 * (11 q + 11 qd)


class TaskAMPLibrary:
    """Per-task expressive upper-body (q[11], 0.1*qd[11]) 50 Hz transition library aligned strictly by joint_names."""

    def __init__(self, root_dir: Path, joint_names: list[str], default_q: np.ndarray, tasks: tuple[int, ...], device: torch.device):
        self.dev = device
        self.tasks = tuple(tasks)
        self.pools: dict[int, torch.Tensor] = {}
        amp_jnames = [joint_names[i] for i in AMP_UPPER11_IDX]
        amp_def = default_q[list(AMP_UPPER11_IDX)]
        all_tr = []
        for tid in self.tasks:
            files = []
            for pat in TASK_AMP_GLOBS[tid]:
                files.extend(sorted(glob.glob(str(root_dir / pat))))
            files = sorted(set(files))
            if not files:
                raise FileNotFoundError(f"No AMP mocap clips found for task {TASK_NAMES[tid]}")
            pairs = []
            for f in files:
                d = np.load(f, allow_pickle=True)
                q_raw = d["q"].astype(np.float32)
                fps = float(d["fps"]) if "fps" in d else 50.0
                if "qd" in d:
                    qd_raw = d["qd"].astype(np.float32)
                else:
                    qd_raw = np.gradient(q_raw, 1.0 / max(fps, 1.0), axis=0).astype(np.float32)
                j_ref = [str(x) for x in d["joint_names"]] if "joint_names" in d else list(joint_names)
                imap = {nm: i for i, nm in enumerate(j_ref)}
                q = np.tile(amp_def[None, :], (q_raw.shape[0], 1)).astype(np.float32)
                qd = np.zeros_like(q)
                for k, jnm in enumerate(amp_jnames):
                    if jnm in imap:
                        q[:, k] = q_raw[:, imap[jnm]]
                        qd[:, k] = qd_raw[:, imap[jnm]]
                phi = np.concatenate([q, 0.1 * qd], axis=-1)  # (T, 22)
                if phi.shape[0] >= 2:
                    tr = np.concatenate([phi[:-1], phi[1:]], axis=-1)  # (T-1, 44)
                    pairs.append(torch.tensor(tr, dtype=torch.float32, device=device))
            pool = torch.cat(pairs, dim=0)
            self.pools[tid] = pool
            all_tr.append(pool)
            print(f"  [AMP Bank 11-DoF] Task {tid} ({TASK_NAMES[tid]:13s}): {len(files):2d} clips, {len(pool):5d} real 50Hz transitions", flush=True)
        cat = torch.cat(all_tr, dim=0)
        self.mean = cat.mean(dim=0)
        self.std = cat.std(dim=0).clamp(min=0.10)

    def normalize(self, trans: torch.Tensor) -> torch.Tensor:
        return ((trans - self.mean) / self.std).clamp(-6.0, 6.0)

    def sample_matched(self, task_ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((task_ids.shape[0], AMP_TRANS_DIM), dtype=torch.float32, device=self.dev)
        for tid in self.tasks:
            m = task_ids == tid
            km = int(m.sum().item())
            if km > 0:
                pool = self.pools[tid]
                idx = torch.randint(0, len(pool), (km,), device=self.dev)
                out[m] = pool[idx]
        return out


class TaskAMPDisc(nn.Module):
    """Task-conditioned LSGAN AMP Discriminator: [norm_trans(44), task_oh(6)] -> logit."""

    def __init__(self, trans_dim: int = AMP_TRANS_DIM, n_tasks: int = N_TASKS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trans_dim + n_tasks, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, norm_trans: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(task_ids, N_TASKS).float()
        return self.net(torch.cat([norm_trans, oh], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def style_reward(self, norm_trans: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        d = self.forward(norm_trans, task_ids)
        return (1.0 - 0.25 * (d - 1.0).square()).clamp(0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w4_amp_tools/stage1_tools_combat")
    ap.add_argument("--tasks", default="0,1,2", help="Comma-separated task IDs (0=axe,1=pickaxe,2=sword,3=pick,4=place,5=furnace)")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--iters", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--amp-weight", type=float, default=2.6, help="Bounded AMP human style reward weight (x dt)")
    ap.add_argument("--amp-lr", type=float, default=1.2e-4)
    ap.add_argument("--amp-gp", type=float, default=10.0)
    ap.add_argument("--init-std", type=float, default=0.32)
    ap.add_argument("--max-std", type=float, default=0.45)
    ap.add_argument("--hand-std", type=float, default=0.22)
    ap.add_argument("--init", default="")
    ap.add_argument("--tools-teacher", default="")
    ap.add_argument("--dex-teacher", default="")
    ap.add_argument("--pick-teacher", default="")
    ap.add_argument("--bc-weight", type=float, default=1.2)
    ap.add_argument("--pick-bc-mult", type=float, default=1.0, help="Extra BC loss multiplier for millimeter-precision pick_item")
    ap.add_argument("--pick-dagger-prob", type=float, default=0.0, help="Initial DAgger teacher-rollout fraction on pick_item envs (anneals to 0 at 65% iters)")
    ap.add_argument("--seed", type=int, default=4101)
    ap.add_argument("--vram-frac", type=float, default=0.575)
    ap.add_argument("--live-terrain", action="store_true", help="Train directly under real live-run uneven Minecraft terraces, 1-wide mineshafts, arrival momentum, and 200-400N recoil!")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda:0")
    tasks = tuple(int(x.strip()) for x in args.tasks.split(",") if x.strip() != "")

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print(f"=== W4/W5 AMP REAL-TOOL MANIP START ({args.name}, live_terrain={args.live_terrain}, tasks={[TASK_NAMES[t] for t in tasks]}) ===", flush=True)
    env = MCToolsAMPEnv(n=args.envs, device="cuda:0", tasks=tasks, dr=True, seed=args.seed, live_terrain=args.live_terrain)
    root_dir = Path(__file__).resolve().parent.parent
    amp_lib = TaskAMPLibrary(root_dir, list(env.robot.robot.joint_names[:NB]), env.robot.robot.default_q[:NB], tasks, dev)
    disc = TaskAMPDisc().to(dev)
    disc_opt = torch.optim.AdamW(disc.parameters(), lr=args.amp_lr, weight_decay=1e-4)

    ac_kwargs = dict(dim=256, heads=8, loops=2, core_layers=2, experts=8, topk=2)
    ac = ActorCritic(OBS_DIM, OBS_DIM, POLICY_ACT_DIM, env.history, actor="looped_moe", init_std=args.init_std, **ac_kwargs).to(dev)
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        ac.load_state_dict(ck["model"], strict=False)
        if "disc" in ck:
            disc.load_state_dict(ck["disc"], strict=False)
        ac.log_std.data.clamp_(math.log(0.08), math.log(args.max_std))
        print(f"Warm-started from {args.init}", flush=True)
    if args.hand_std > 0:
        ac.log_std.data[20:32] = math.log(args.hand_std)

    def _load_t(path: str):
        if not path:
            return None
        ck = torch.load(path, map_location=dev, weights_only=False)
        mod = ActorCritic(OBS_DIM, OBS_DIM, POLICY_ACT_DIM, env.history, actor="looped_moe", init_std=0.2, **ac_kwargs).to(dev).eval()
        mod.load_state_dict(ck["model"], strict=False)
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod

    t_tools = _load_t(args.tools_teacher)
    t_dex = _load_t(args.dex_teacher)
    t_pick = _load_t(args.pick_teacher)

    opt = torch.optim.AdamW(ac.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=4e-5)

    obs = env.reset_all()
    st = ac.init_state(args.envs, dev)
    st_tl = t_tools.init_state(args.envs, dev) if t_tools is not None else None
    st_dx = t_dex.init_state(args.envs, dev) if t_dex is not None else None
    st_pk = t_pick.init_state(args.envs, dev) if t_pick is not None else None

    N, T = args.envs, args.horizon
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.20
    EPOCHS, MB = 4, 8

    buf_o = torch.zeros(T, N, env.history, OBS_DIM, device=dev)
    buf_a = torch.zeros(T, N, POLICY_ACT_DIM, device=dev)
    buf_y = torch.zeros(T, N, POLICY_ACT_DIM, device=dev)
    buf_hy = torch.zeros(T, N, dtype=torch.bool, device=dev)
    buf_ppo = torch.ones(T, N, dtype=torch.bool, device=dev)
    buf_lp = torch.zeros(T, N, device=dev)
    buf_r = torch.zeros(T, N, device=dev)
    buf_v = torch.zeros(T, N, device=dev)
    buf_d = torch.zeros(T, N, device=dev)
    buf_to = torch.zeros(T, N, device=dev)
    buf_tk = torch.zeros(T, N, dtype=torch.long, device=dev)
    buf_amp = torch.zeros(T, N, AMP_TRANS_DIM, device=dev)
    buf_st = torch.zeros(T, N, *st.shape[1:], device=dev)

    t0 = time.time()
    for it in range(1, args.iters + 1):
        ac.eval()
        disc.eval()
        ep_succ = {t: 0 for t in tasks}
        ep_done = {t: 0 for t in tasks}
        ep_fell = {t: 0 for t in tasks}
        ep_hits = {t: [] for t in tasks}
        ep_held = {t: [] for t in tasks}
        amp_rew_sum = 0.0
        task_rew_sum = 0.0

        p_dag = args.pick_dagger_prob * max(0.0, 1.0 - float(it - 1) / max(1.0, 0.65 * args.iters))
        use_pk_roll = (torch.rand(N, device=dev) < p_dag) if (t_pick is not None and p_dag > 0.0) else torch.zeros(N, dtype=torch.bool, device=dev)

        with torch.no_grad():
            for t in range(T):
                buf_o[t] = obs
                buf_st[t] = st
                buf_tk[t] = env.task
                ac.obs_norm.update(obs[:, -1])
                ac.priv_norm.update(obs[:, -1])
                d_pol, st_next = ac.dist(obs, st, None)
                act = d_pol.sample()

                y_t = torch.zeros(N, POLICY_ACT_DIM, device=dev)
                hy_t = torch.zeros(N, dtype=torch.bool, device=dev)
                pk_exec = torch.zeros(N, dtype=torch.bool, device=dev)
                if t_tools is not None:
                    dtl, st_tl = t_tools.dist(obs, st_tl, None)
                    mtl = env.task < 3
                    y_t = torch.where(mtl[:, None], dtl.mean, y_t)
                    hy_t |= mtl
                if t_dex is not None:
                    ddx, st_dx = t_dex.dist(obs, st_dx, None)
                    mdx = (env.task >= 4) if (t_pick is not None) else (env.task >= 3)
                    y_t = torch.where(mdx[:, None], ddx.mean, y_t)
                    hy_t |= mdx
                if t_pick is not None:
                    dpk, st_pk = t_pick.dist(obs, st_pk, None)
                    mpk = env.task == T_PICK_ITEM
                    y_t = torch.where(mpk[:, None], dpk.mean, y_t)
                    hy_t |= mpk
                    pk_exec = mpk & use_pk_roll
                    if bool(pk_exec.any()):
                        act = torch.where(pk_exec[:, None], dpk.mean, act)

                val = ac.value(obs[:, -1])
                buf_a[t] = act
                buf_y[t] = y_t
                buf_hy[t] = hy_t
                buf_ppo[t] = ~pk_exec
                buf_lp[t] = d_pol.log_prob(act).sum(-1)
                buf_v[t] = val

                obs_next, r_task, done, to, info = env.step(act)
                trans_n = amp_lib.normalize(info["amp_trans"])
                r_style = disc.style_reward(trans_n, info["task"])
                # Gate style reward cleanly on holding tool & not falling so AMP never rewards flailing/dropping!
                r_amp = args.amp_weight * env.dt * r_style * info["held"].float() * (~info["fell"]).float()
                r_tot = r_task + r_amp

                buf_r[t] = r_tot
                buf_d[t] = done
                buf_to[t] = to
                buf_amp[t] = info["amp_trans"]
                amp_rew_sum += float(r_style.mean().item())
                task_rew_sum += float(r_task.mean().item())

                d_m = done > 0.5
                if bool(d_m.any()):
                    st_next[d_m] = 0.0
                    if st_tl is not None:
                        st_tl[d_m] = 0.0
                    if st_dx is not None:
                        st_dx[d_m] = 0.0
                    if st_pk is not None:
                        st_pk[d_m] = 0.0
                    for tid in tasks:
                        mt = d_m & (info["task"] == tid)
                        nt = int(mt.sum().item())
                        if nt > 0:
                            ep_done[tid] += nt
                            ep_succ[tid] += int(info["success"][mt].sum().item())
                            ep_fell[tid] += int(info["fell"][mt].sum().item())
                            ep_hits[tid].append(float(info["hits"][mt].float().mean().item()))
                for tid in tasks:
                    mt = info["task"] == tid
                    if bool(mt.any()):
                        ep_held[tid].append(float(info["held"][mt].float().mean().item()))

                obs = obs_next
                st = st_next

            last_v = ac.value(obs[:, -1])

        # ---- 1. UPDATE TASK-CONDITIONED AMP DISCRIMINATOR (LSGAN + GP=10, 1 step/iter, smooth targets +-0.9!) ----
        disc.train()
        flat_amp = buf_amp.reshape(-1, AMP_TRANS_DIM)
        flat_tk = buf_tk.reshape(-1)
        tot_n = flat_amp.shape[0]
        d_loss_acc, d_real_acc, d_fake_acc = 0.0, 0.0, 0.0
        n_dsteps = 1
        for _ in range(n_dsteps):
            idx = torch.randint(0, tot_n, (2048,), device=dev)
            tk_b = flat_tk[idx]
            fake_n = amp_lib.normalize(flat_amp[idx]) + 0.03 * torch.randn(2048, AMP_TRANS_DIM, device=dev)
            real_n = (amp_lib.normalize(amp_lib.sample_matched(tk_b)) + 0.03 * torch.randn(2048, AMP_TRANS_DIM, device=dev)).requires_grad_(True)
            d_real = disc(real_n, tk_b)
            d_fake = disc(fake_n, tk_b)
            loss_ls = 0.5 * ((d_real - 0.90).square().mean() + (d_fake + 0.90).square().mean())
            grad = torch.autograd.grad(d_real.sum(), real_n, create_graph=True)[0]
            gp = grad.square().sum(dim=-1).mean()
            d_loss = loss_ls + args.amp_gp * gp
            disc_opt.zero_grad()
            d_loss.backward()
            nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            disc_opt.step()
            d_loss_acc += float(d_loss.item())
            d_real_acc += float(d_real.mean().item())
            d_fake_acc += float(d_fake.mean().item())

        # ---- 2. COMPUTE GAE & UPDATE PPO (+ OPTIONAL DISTILL BC) ----
        adv = torch.zeros(T, N, device=dev)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            # Bootstrap on timeouts!
            non_term = 1.0 - (buf_d[t] * (1.0 - buf_to[t]))
            delta = buf_r[t] + GAMMA * nv * non_term - buf_v[t]
            gae = delta + GAMMA * LAM * (1.0 - buf_d[t]) * gae
            adv[t] = gae
        ret = adv + buf_v
        # Per-task advantage normalization so delicate skills (pick_item) NEVER starve beside high-win skills!
        fadv = adv.reshape(-1).clone()
        for tid in tasks:
            mt_a = flat_tk == tid
            if int(mt_a.sum().item()) > 16:
                fadv[mt_a] = (fadv[mt_a] - fadv[mt_a].mean()) / (fadv[mt_a].std() + 1e-6)

        ac.train()
        fo = buf_o.reshape(-1, env.history, OBS_DIM)
        fa = buf_a.reshape(-1, POLICY_ACT_DIM)
        fy = buf_y.reshape(-1, POLICY_ACT_DIM)
        fhy = buf_hy.reshape(-1)
        fppo = buf_ppo.reshape(-1)
        flp = buf_lp.reshape(-1)
        fret = ret.reshape(-1)
        fst = buf_st.reshape(-1, *st.shape[1:])
        bsize = tot_n // MB

        for _ in range(EPOCHS):
            perm = torch.randperm(tot_n, device=dev)
            for mb in range(MB):
                idx = perm[mb * bsize:(mb + 1) * bsize]
                d_new, _ = ac.dist(fo[idx], fst[idx], None)
                m_ppo = fppo[idx]
                if bool(m_ppo.any()):
                    lp_new = d_new.log_prob(fa[idx]).sum(-1)[m_ppo]
                    ratio = (lp_new - flp[idx][m_ppo]).clamp(-10.0, 10.0).exp()
                    s1 = ratio * fadv[idx][m_ppo]
                    s2 = ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx][m_ppo]
                    p_loss = -torch.minimum(s1, s2).mean()
                    ent = d_new.entropy().sum(-1)[m_ppo].mean()
                else:
                    p_loss = torch.zeros((), device=dev)
                    ent = torch.zeros((), device=dev)
                v_new = ac.value(fo[idx, -1])
                v_loss = 0.5 * (v_new - fret[idx]).square().mean()
                loss = p_loss + 0.5 * v_loss - 0.002 * ent
                if bool(fhy[idx].any()) and args.bc_weight > 0:
                    m_bc = fhy[idx]
                    per_s = (d_new.mean[m_bc] - fy[idx][m_bc]).square().mean(dim=-1)
                    w_bc = torch.where(flat_tk[idx][m_bc] == T_PICK_ITEM, float(args.pick_bc_mult), 1.0)
                    bc_loss = (per_s * w_bc).sum() / w_bc.sum().clamp(min=1.0)
                    loss = loss + args.bc_weight * bc_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()
        ac.log_std.data[:20].clamp_(math.log(0.06), math.log(args.max_std))
        hmax = max(args.max_std, args.hand_std) if args.hand_std > 0 else args.max_std
        ac.log_std.data[20:32].clamp_(math.log(0.06), math.log(hmax))
        sched.step()

        if it == 1 or it % 10 == 0 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            std_b = float(ac.log_std[:20].exp().mean().item())
            std_h = float(ac.log_std[20:].exp().mean().item())
            parts = []
            for tid in tasks:
                nd = max(1, ep_done[tid])
                sr = 100.0 * ep_succ[tid] / nd
                fr = 100.0 * ep_fell[tid] / nd
                hl = 100.0 * (sum(ep_held[tid]) / max(1, len(ep_held[tid])))
                ht = sum(ep_hits[tid]) / max(1, len(ep_hits[tid])) if ep_hits[tid] else 0.0
                if tid < 3:
                    parts.append(f"{TASK_NAMES[tid][:4]}={sr:4.0f}%(h={ht:.1f},g={hl:3.0f}%,f={fr:2.0f}%)")
                else:
                    parts.append(f"{TASK_NAMES[tid][:4]}={sr:4.0f}%(f={fr:2.0f}%)")
            print(
                f"W4-AMP it {it:3d}/{args.iters} {mins:4.1f}m std={std_b:.2f}/{std_h:.2f} "
                f"amp={amp_rew_sum/T:.2f}(D={d_real_acc/n_dsteps:+.2f}/{d_fake_acc/n_dsteps:+.2f}) "
                f"r={task_rew_sum/T:+.2f} | " + " ".join(parts),
                flush=True,
            )

        if it % 40 == 0 or it == args.iters:
            ckpt = {
                "model": ac.state_dict(),
                "disc": disc.state_dict(),
                "iter": it,
                "args": vars(args),
                "obs_dim": OBS_DIM,
                "act_dim": POLICY_ACT_DIM,
                "history": env.history,
            }
            torch.save(ckpt, out_dir / f"model_it{it}.pt")
            torch.save(ckpt, out_dir / "model_latest.pt")
            if it == args.iters:
                torch.save(ckpt, out_dir / "model_final.pt")

    print(f"=== W4 AMP TOOLS DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
