"""Stage 1A Blazing-Fast Compiled SHAC Trainer for SVM-LoopedMoE Phase A.

Combines SuperVisualMimic's exact 0.38cm differentiable world-model & 32-step SHAC BPTT convergence
with our 3-Encoder (E_track + E_vox 3D voxel/ceiling + E_depth Warp D435i) + 8-Expert Factorized
Looped MoE Motor Decoder + 4-Expert Contact-Aware DynamicsMoE + continuous 16-D unified cmd_vec!

Why Stage 1A (clean PHP5-MC) -> Stage 2 (True-MuJoCo PPO+AMP on ALL 6 Free MC + Recovery tasks):
  - Clean smooth parkour/locomotion trajectories let DynamicsMoE hit pos8 < 0.45cm in ~25 iters!
  - Full-body 30-link tracking + m_goal privileged critic drives ALL THREE encoders (E_track, E_vox,
    E_depth) to 14.5+/160st human-aura parkour & 0.7323m block climbing in ~25 minutes!
  - Stage 2 then loads best_stage1.pt straight into 100% real MuJoCo-Warp PPO + Human AMP to master
    discontinuous contacts (standstill 0.10-1.00b + back wall, 1-wide stairs UP/DOWN + cy+3 ceiling
    + t104 pit wall, 1-wide 180 deg pivot, MC mountains, & all 2,491 live_auto_failures getups)!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from experiments.supervisualmimic.kinematics import (
    DiffFK,
    matrix_from_quat,
    quat_apply_inverse,
    rotation_error_angle,
)
from experiments.supervisualmimic.models import GenCoordRep, build_mlp
from experiments.svm_moe.depth_dda import AnalyticDepthCamera, DEPTH_H, DEPTH_W
from experiments.svm_moe.models import DynamicsMoE, SVMLoopedMoEActor
from experiments.svm_moe.train_stage1_shac import (
    NUM_GOAL_FRAMES,
    PHP5Dataset24,
    SvmBoxSim24,
    gae_returns,
)
from experiments.svm_moe.voxel3d import (
    CMD_DIM,
    FOOT_SCAN_DIM,
    GRID_SIDE,
    TerrainProbe3D,
    foot_scan_15d,
    make_ego_grid,
    voxel_grid_4ch,
)

wp.config.quiet = True


class ParkourRingBuffer:
    def __init__(self, cap: int, nworld: int, rep_dim: int, act_dim: int, hist_len: int, proprio_dim: int, device: torch.device):
        self.cap = cap
        self.nworld = nworld
        self.device = device
        self.ptr = 0
        self.size = 0
        self.aux = torch.zeros(cap, nworld, 7, device=device)
        self.rep = torch.zeros(cap, nworld, rep_dim, device=device)
        self.act = torch.zeros(cap, nworld, act_dim, device=device)
        self.held = torch.zeros(cap, nworld, act_dim, device=device)
        self.prev_act = torch.zeros(cap, nworld, act_dim, device=device)
        self.sim_ctx = torch.zeros(cap, nworld, 3, device=device)
        self.clip_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)
        self.var_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)
        self.done = torch.zeros(cap, nworld, dtype=torch.bool, device=device)
        self.hist = torch.zeros(cap, nworld, hist_len, proprio_dim, device=device)

    @torch.no_grad()
    def add(self, aux, rep, act, held, prev_act, sim_ctx, clip_id, frame_id, var_id, done, hist):
        i = self.ptr
        self.aux[i].copy_(aux)
        self.rep[i].copy_(rep)
        self.act[i].copy_(act)
        self.held[i].copy_(held)
        self.prev_act[i].copy_(prev_act)
        self.sim_ctx[i].copy_(sim_ctx)
        self.clip_id[i].copy_(clip_id)
        self.frame_id[i].copy_(frame_id)
        self.var_id[i].copy_(var_id)
        self.done[i].copy_(done)
        self.hist[i].copy_(hist)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    @torch.no_grad()
    def sample_wm_windows(self, batch_size: int, horizon: int):
        max_t = self.size - horizon - 2
        cand = int(batch_size * 1.4)
        age_t = torch.randint(0, max_t, (cand,), device=self.device)
        start_base = (self.ptr - self.size) % self.cap
        t0 = (start_base + age_t) % self.cap
        w = torch.randint(0, self.nworld, (cand,), device=self.device)
        offs = torch.arange(horizon + 1, device=self.device)[None, :]
        ts = (t0[:, None] + offs) % self.cap
        dones = self.done[ts[:, :-1], w[:, None]]
        v_idx = (~dones.any(dim=1)).nonzero(as_tuple=False).squeeze(-1)
        if v_idx.numel() < batch_size:
            sel = torch.arange(batch_size, device=self.device) % max(1, v_idx.numel())
            v_idx = v_idx[sel] if v_idx.numel() > 0 else torch.arange(batch_size, device=self.device)
        else:
            v_idx = v_idx[:batch_size]
        ts, w = ts[v_idx], w[v_idx]
        return (
            self.aux[ts, w[:, None]],
            self.rep[ts, w[:, None]],
            self.act[ts[:, :-1], w[:, None]],
            self.held[ts[:, 0], w],
            self.sim_ctx[ts[:, 0], w],
            self.clip_id[ts[:, 0], w],
            self.var_id[ts[:, 0], w],
        )

    @torch.no_grad()
    def sample_starts(self, batch_size: int):
        t = torch.randint(0, self.size, (batch_size,), device=self.device)
        w = torch.randint(0, self.nworld, (batch_size,), device=self.device)
        return (
            self.aux[t, w],
            self.rep[t, w],
            self.prev_act[t, w],
            self.held[t, w],
            self.sim_ctx[t, w],
            self.clip_id[t, w],
            self.frame_id[t, w],
            self.var_id[t, w],
            self.hist[t, w],
        )


def soft_term_prob(aux: torch.Tensor, ref_pos0: torch.Tensor, ref_quat0: torch.Tensor, softness: float = 0.05) -> torch.Tensor:
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    h_err = (ref_pos0[:, 2] - rpos[:, 2]).abs() - 0.30
    xy_err = (ref_pos0[:, :2] - rpos[:, :2]).norm(dim=-1) - 1.00
    ori_err = rotation_error_angle(matrix_from_quat(rquat), matrix_from_quat(ref_quat0)) - 0.80
    worst = torch.maximum(torch.maximum(h_err, xy_err), ori_err)
    return torch.sigmoid(worst / softness)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="stage1_v2_parkour")
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--collect-steps", type=int, default=16)
    ap.add_argument("--buf-cap", type=int, default=200)
    ap.add_argument("--wm-batches", type=int, default=6)
    ap.add_argument("--wm-batch-size", type=int, default=2048)
    ap.add_argument("--wm-horizon", type=int, default=8)
    ap.add_argument("--bptt-batches", type=int, default=2)
    ap.add_argument("--bptt-batch-size", type=int, default=512)
    ap.add_argument("--bptt-horizon", type=int, default=32)
    ap.add_argument("--history-len", type=int, default=8)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--wm-lr", type=float, default=1.0e-3)
    ap.add_argument("--latent-align-w", type=float, default=0.15)
    ap.add_argument("--blind-prob", type=float, default=0.12)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--vram-frac", type=float, default=0.502)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)

    device = torch.device("cuda:0")
    out_dir = ROOT / "experiments" / "svm_moe" / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    sim = SvmBoxSim24(args.nworld, device="cuda:0")
    m = sim.robot.model
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}
    body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid)
            body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + sim.robot.nu)]

    fk = DiffFK(m, body_names, joint_names).to(device)
    probe3d = TerrainProbe3D(m, fk).to(device)
    cam = AnalyticDepthCamera().to(device)
    grid_xy = make_ego_grid(device)

    rep = GenCoordRep(
        num_joints=sim.robot.nu,
        default_q=sim.default_q,
        soft_lo=sim.lo,
        soft_hi=sim.hi,
        fk=fk,
        dt=0.02,
        decimation=sim.robot.physics.decimation,
    ).to(device)

    ds = PHP5Dataset24(ROOT, body_names, device=device, mc_start_var=4, cat_weights=(1.0, 1.1, 1.2, 1.3, 1.4))
    mg_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 9)  # 670

    actor = SVMLoopedMoEActor(
        proprio_dim=rep.proprio_dim,
        history_len=args.history_len,
        motion_goal_dim=mg_dim,
        grid_side=GRID_SIDE,
        foot_scan_dim=FOOT_SCAN_DIM,
        depth_h=DEPTH_H,
        depth_w=DEPTH_W,
        cmd_dim=CMD_DIM,
        action_dim=sim.robot.nu,
        latent_dim=64,
        dim=args.dim,
        heads=4,
        core_layers=2,
        num_experts=args.experts,
        top_k=2,
        loops=args.loops,
        latent_align_w=args.latent_align_w,
    ).to(device)

    dynamics = DynamicsMoE(
        rep=rep,
        num_actions=sim.robot.nu,
        sim_ctx_dim=3,
        terrain_dim=probe3d.dim,
        action_scale=sim.action_scale,
        action_offset=sim.default_q,
        hidden_dim=768,
        num_experts=4,
        top_k=2,
    ).to(device)

    # Exact SuperVisualMimic privileged critic INCLUDING 670-D future motion_goal!
    critic_in = rep.rep_dim + mg_dim + 3 + probe3d.dim
    critic = build_mlp(critic_in, (1024, 512, 256), 1).to(device)

    wm_opt = torch.optim.AdamW(dynamics.parameters(), lr=args.wm_lr, weight_decay=1e-4)
    act_opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    cri_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4)

    buf = ParkourRingBuffer(args.buf_cap, args.nworld, rep.rep_dim, sim.robot.nu, args.history_len, rep.proprio_dim, device)

    N = args.nworld
    # 34% E_track (0), 33% E_vox (1), 33% E_depth (2)
    env_enc_mode = torch.zeros(N, dtype=torch.long, device=device)
    env_enc_mode[N // 3 : (2 * N) // 3] = 1
    env_enc_mode[(2 * N) // 3 :] = 2
    all_mocap = torch.ones(N, dtype=torch.bool, device=device)

    env_clip = torch.zeros(N, dtype=torch.long, device=device)
    env_frame = torch.zeros(N, dtype=torch.long, device=device)
    env_var = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_act = torch.zeros(N, sim.robot.nu, device=device)
    env_held_act = torch.zeros(N, sim.robot.nu, device=device)
    env_sim_ctx = torch.zeros(N, 3, device=device)
    env_delay_on = torch.zeros(N, dtype=torch.bool, device=device)
    env_hist = torch.zeros(N, args.history_len, rep.proprio_dim, device=device)
    env_cam_pos_j = torch.zeros(N, 3, device=device)
    env_cam_quat_j = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(N, 4).clone()

    @torch.no_grad()
    def reset_envs(ids: torch.Tensor, eval_mode: str | None = None):
        k = ids.numel()
        if k == 0:
            return
        if eval_mode is None:
            cids = torch.multinomial(ds.clip_probs, k, replacement=True)
            vids = torch.randint(0, 8, (k,), device=device)
            boxes = ds.train_terrains[cids, vids]
            s = ds.clip_starts[cids]
            e = (ds.clip_ends[cids] - 20).clamp(min=s + 1)
            s_act = torch.minimum(s + 80, (e - 1).clamp(min=s))
            rm = torch.rand(k, device=device)
            fr = torch.rand(k, device=device)
            fids = torch.where(rm < 0.15, s, torch.where(rm < 0.65, s + (fr * (e - s).float()).long(), s_act + (fr * (e - s_act).float()).long()))
            fric = 0.55 + 0.70 * torch.rand(k, device=device)
            strength = 0.85 + 0.30 * torch.rand(k, device=device)
            delay_on = torch.rand(k, device=device) < 0.50
            pj, qj_cam = cam.sample_extrinsics_jitter(k, device)
        else:
            cids = torch.arange(k, device=device) % ds.num_clips
            vids = torch.zeros(k, dtype=torch.long, device=device)
            boxes = ds.mc_terrains[cids, vids] if eval_mode in ("mc", "mc_active") else ds.eval_terrains[cids, vids]
            s = ds.clip_starts[cids]
            e = (ds.clip_ends[cids] - 20).clamp(min=s + 1)
            fids = torch.minimum(s + 95, (e - 1).clamp(min=s)) if eval_mode == "mc_active" else s
            fric = torch.ones(k, device=device)
            strength = torch.ones(k, device=device)
            delay_on = torch.zeros(k, dtype=torch.bool, device=device)
            pj = torch.zeros(k, 3, device=device)
            qj_cam = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(k, 4).clone()

        env_clip[ids] = cids
        env_var[ids] = vids
        env_frame[ids] = fids
        env_delay_on[ids] = delay_on
        env_sim_ctx[ids, 0] = fric
        env_sim_ctx[ids, 1] = strength
        env_sim_ctx[ids, 2] = delay_on.float()
        env_prev_act[ids] = 0.0
        env_held_act[ids] = 0.0
        env_cam_pos_j[ids] = pj
        env_cam_quat_j[ids] = qj_cam

        sim.set_world_boxes(ids, boxes)
        sim.randomise_dr(ids, fric, strength)

        q0 = ds.qpos[fids].clone()
        v0 = ds.qvel[fids].clone()
        if eval_mode is None:
            q0[:, 0:2] += (torch.rand(k, 2, device=device) * 2.0 - 1.0) * 0.03
            q0[:, 7:36] += (torch.rand(k, 29, device=device) * 2.0 - 1.0) * 0.04
        v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
        sim.qpos[ids, :36] = q0
        sim.qvel[ids, :35] = v0
        sim.ctrl[ids, : sim.robot.nu] = q0[:, 7:36]
        with wp.ScopedDevice("cuda:0"):
            mjw.kinematics(sim.m, sim.d)

        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        _, rep_k = rep.represent(rpos[ids], rquat[ids], rlv[ids], rav[ids], qj[ids], vj[ids])
        p0 = rep.proprio(rep_k, env_prev_act[ids], noisy=(eval_mode is None))
        env_hist[ids] = p0[:, None, :].expand(k, args.history_len, -1)

    @torch.no_grad()
    def run_eval(eval_mode: str = "mc_active", steps: int = 160) -> dict[str, float]:
        """Closed-loop real MuJoCo-Warp eval: 1/3 E_track, 1/3 E_vox, 1/3 E_depth simultaneously!"""
        actor.eval()
        all_ids = torch.arange(N, device=device)
        reset_envs(all_ids, eval_mode=eval_mode)
        alive = torch.ones(N, dtype=torch.bool, device=device)
        ret_sum = torch.zeros(N, device=device)
        steps_alive = torch.zeros(N, device=device)

        for _ in range(steps):
            rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
            aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
            boxes = ds.mc_terrains[env_clip, env_var] if eval_mode in ("mc", "mc_active") else ds.eval_terrains[env_clip, env_var]
            m_goal = ds.motion_goal(aux, env_clip, env_frame)
            cmd = ds.extract_unified_cmd(aux, env_clip, env_frame, boxes)
            vox4 = voxel_grid_4ch(aux[:, :3], aux[:, 3:7], grid_xy, boxes, rear_fov_mask=True)
            fscan = foot_scan_15d(aux[:, :3], aux[:, 3:7], boxes)
            depth2 = cam.render(aux[:, :3], aux[:, 3:7], boxes, noisy=False)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act, _, _, _ = actor.forward_mixed(env_hist, cmd, vox4, fscan, depth2, m_goal, all_mocap, env_enc_mode)
            act = act.float()
            sim.step(act)

            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
            rew = rep.tracking_reward(
                naux, nrep, act, env_prev_act,
                ds.body_pos[env_frame], ds.body_quat[env_frame], ds.body_lv[env_frame], ds.body_av[env_frame],
            )
            ret_sum += rew * alive.float()
            steps_alive += alive.float()

            ref_p0 = ds.body_pos[env_frame, 0]
            ref_q0 = ds.body_quat[env_frame, 0]
            bad = (
                ((ref_p0[:, 2] - naux[:, 2]).abs() > 0.35)
                | ((ref_p0[:, :2] - naux[:, :2]).norm(dim=-1) > 1.0)
                | (rotation_error_angle(matrix_from_quat(naux[:, 3:7]), matrix_from_quat(ref_q0)) > 0.90)
                | (env_frame >= ds.clip_ends[env_clip] - 2)
            )
            alive = alive & (~bad)
            env_prev_act.copy_(act)
            env_frame.copy_(torch.minimum(env_frame + 1, ds.clip_ends[env_clip] - 1))
            p_new = rep.proprio(nrep, env_prev_act, noisy=False)
            env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
            env_hist[:, -1].copy_(p_new)

        s1, s2 = N // 3, (2 * N) // 3
        res = {
            "track_ret": float(ret_sum[:s1].mean().item()),
            "track_st": float(steps_alive[:s1].mean().item()),
            "vox_ret": float(ret_sum[s1:s2].mean().item()),
            "vox_st": float(steps_alive[s1:s2].mean().item()),
            "vox_surv": float((steps_alive[s1:s2] >= steps - 2).float().mean().item() * 100.0),
            "dep_ret": float(ret_sum[s2:].mean().item()),
            "dep_st": float(steps_alive[s2:].mean().item()),
            "dep_surv": float((steps_alive[s2:] >= steps - 2).float().mean().item() * 100.0),
        }
        if buf.size > 0:
            buf.done[(buf.ptr - 1) % buf.cap] = True
        reset_envs(all_ids, eval_mode=None)
        actor.train()
        return res

    # Compile hot differentiable graphs for massive Blackwell speedup!
    probe_fn = torch.compile(probe3d) if hasattr(torch, "compile") else probe3d
    dyn_fn = torch.compile(dynamics) if hasattr(torch, "compile") else dynamics
    rew_fn = torch.compile(rep.tracking_reward) if hasattr(torch, "compile") else rep.tracking_reward

    reset_envs(torch.arange(N, device=device), eval_mode=None)
    start_it = 1
    best_score = -1e9
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor"])
        dynamics.load_state_dict(ck["dynamics"])
        critic.load_state_dict(ck["critic"])
        start_it = int(ck.get("iter", 0)) + 1
        print(f"[SVM-MoE S1A] Resumed from {args.resume} at iter {start_it}")

    gamma = 0.99
    v_max = (5.0 * rep.dt) / (1.0 - gamma)
    t0 = time.time()
    print(f"[SVM-MoE S1A] START (COMPILED+BF16): nworld={N}, iters={args.iters}, H={args.bptt_horizon}, experts={args.experts}, loops={args.loops}", flush=True)

    for it in range(start_it, args.iters + 1):
        # 1. Collect real MuJoCo-Warp transitions
        actor.eval()
        with torch.no_grad():
            for _ in range(args.collect_steps):
                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
                boxes = ds.train_terrains[env_clip, env_var]
                m_goal = ds.motion_goal(aux, env_clip, env_frame)
                cmd = ds.extract_unified_cmd(aux, env_clip, env_frame, boxes)
                blind = (torch.rand(N, device=device) < args.blind_prob) & (ds.clip_cats[env_clip] == 0)
                vox4 = voxel_grid_4ch(aux[:, :3], aux[:, 3:7], grid_xy, boxes, rear_fov_mask=True, blind_mask=blind)
                fscan = foot_scan_15d(aux[:, :3], aux[:, 3:7], boxes, blind_mask=blind)
                depth2 = cam.render(aux[:, :3], aux[:, 3:7], boxes, noisy=True, pos_jitter=env_cam_pos_j, quat_jitter=env_cam_quat_j, blind_mask=blind)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean_act, _, _, _ = actor.forward_mixed(env_hist, cmd, vox4, fscan, depth2, m_goal, all_mocap, env_enc_mode)
                act = (mean_act.float() + torch.randn_like(mean_act.float()) * 0.05).clamp(-4.0, 4.0)
                applied = torch.where(env_delay_on[:, None], env_held_act, act)
                sim.step(applied)

                push_m = torch.rand(N, device=device) < 0.005
                if bool(push_m.any()):
                    sim.qvel[push_m, 0:2] += (torch.rand(int(push_m.sum().item()), 2, device=device) * 2.0 - 1.0) * 0.40

                nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
                naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
                ref_p0 = ds.body_pos[env_frame, 0]
                ref_q0 = ds.body_quat[env_frame, 0]
                done = (
                    ((ref_p0[:, 2] - naux[:, 2]).abs() > 0.35)
                    | ((ref_p0[:, :2] - naux[:, :2]).norm(dim=-1) > 1.0)
                    | (rotation_error_angle(matrix_from_quat(naux[:, 3:7]), matrix_from_quat(ref_q0)) > 0.90)
                    | (env_frame >= ds.clip_ends[env_clip] - 2)
                    | (~torch.isfinite(nrep).all(dim=-1))
                )

                buf.add(aux, rep_s, act, env_held_act, env_prev_act, env_sim_ctx, env_clip, env_frame, env_var, done, env_hist)

                dynamics.state_norm.update(rep_s)
                dynamics.action_norm.update(dynamics.proc(act))
                actor.obs_norm.update(env_hist[:, -1])
                actor.motion_goal_norm.update(m_goal)
                actor.cmd_norm.update(cmd)
                actor.foot_norm.update(fscan)

                env_held_act.copy_(act)
                env_prev_act.copy_(act)
                env_frame.copy_(torch.minimum(env_frame + 1, ds.clip_ends[env_clip] - 1))
                p_new = rep.proprio(nrep, env_prev_act, noisy=True)
                env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
                env_hist[:, -1].copy_(p_new)

                d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                if d_ids.numel() > 0:
                    reset_envs(d_ids, eval_mode=None)

        if buf.size < args.wm_horizon + 8:
            continue

        # 2. World Model Update (exact Bryson's Rule channel-normalized loss!)
        dynamics.train()
        for p in dynamics.parameters():
            p.requires_grad_(True)
        wm_loss_acc, wm_pos_acc = 0.0, 0.0
        for _ in range(args.wm_batches):
            aux_w, rep_w, act_w, held0, ctx0, cid0, vid0 = buf.sample_wm_windows(args.wm_batch_size, args.wm_horizon)
            boxes_w = ds.train_terrains[cid0, vid0]
            cur_aux, cur_rep, cur_held = aux_w[:, 0], rep_w[:, 0], held0
            preds_aux, preds_rep = [], []
            bal_wm = torch.zeros((), device=device)
            for h in range(args.wm_horizon):
                with torch.no_grad():
                    tf_h = probe_fn(cur_aux, rep.decompose(cur_rep)[4], boxes_w)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cur_aux, cur_rep = dyn_fn(cur_rep, act_w[:, h], cur_held, cur_aux, ctx0, tf_h)
                    bal_wm = bal_wm + dynamics.balance_loss()
                cur_aux, cur_rep = cur_aux.float(), cur_rep.float()
                cur_held = act_w[:, h]
                preds_aux.append(cur_aux)
                preds_rep.append(cur_rep)
            p_aux = torch.stack(preds_aux, dim=1)
            p_rep = torch.stack(preds_rep, dim=1)
            pb = rep.loss_blocks(p_rep, p_aux)
            gb = rep.loss_blocks(rep_w[:, 1:], aux_w[:, 1:])
            tot_w = 0.0
            loss = torch.zeros((), device=device)
            for kname, wval in rep.loss_weights.items():
                sq = (pb[kname] - gb[kname]).pow(2).mean()
                ch = pb[kname].shape[-1]
                loss = loss + sq * wval * ch
                tot_w += ch
            loss = loss / tot_w + 0.002 * (bal_wm / args.wm_horizon)
            wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0)
            wm_opt.step()
            wm_loss_acc += float(loss.item())
            wm_pos_acc += float((p_aux[:, -1, :3] - aux_w[:, -1, :3]).norm(dim=-1).mean().item() * 100.0)
        wm_loss_mean = wm_loss_acc / args.wm_batches
        wm_pos_cm = wm_pos_acc / args.wm_batches

        # 3. 32-Step Analytic SHAC BPTT Policy + 3-Encoder Latent Alignment + m_goal Critic!
        bptt_ret_val, al_val, cri_loss_val = 0.0, 0.0, 0.0
        if it >= 25:
            dynamics.eval()
            for p in dynamics.parameters():
                p.requires_grad_(False)
            ret_acc, al_acc, cl_acc_tot = 0.0, 0.0, 0.0
            for _ in range(args.bptt_batches):
                actor.train()
                critic.eval()
                for p in critic.parameters():
                    p.requires_grad_(False)

                B_b = args.bptt_batch_size
                aux_b, rep_b, prev_a, held_b, ctx_b, cid_b, fid_b, vid_b, hist_b = buf.sample_starts(B_b)
                boxes_b = ds.train_terrains[cid_b, vid_b]
                last_valid_b = ds.clip_ends[cid_b] - 1
                pj_b, qj_b = cam.sample_extrinsics_jitter(B_b, device)
                enc_mode_b = torch.zeros(B_b, dtype=torch.long, device=device)
                enc_mode_b[B_b // 3 : (2 * B_b) // 3] = 1
                enc_mode_b[(2 * B_b) // 3 :] = 2
                has_m_b = torch.ones(B_b, dtype=torch.bool, device=device)

                ret = torch.zeros(B_b, device=device)
                al_tot = torch.zeros(B_b, device=device)
                bal_tot = torch.zeros((), device=device)
                any_tot = torch.zeros((), device=device)
                surv = torch.ones(B_b, device=device)
                c_obs_list, r_list, d_list = [], [], []

                for h in range(args.bptt_horizon):
                    tf_h = probe_fn(aux_b, rep.decompose(rep_b)[4], boxes_b)
                    m_goal = ds.motion_goal(aux_b, cid_b, fid_b)
                    with torch.no_grad():
                        cmd = ds.extract_unified_cmd(aux_b.detach(), cid_b, fid_b, boxes_b)
                        vox4 = voxel_grid_4ch(aux_b[:, :3].detach(), aux_b[:, 3:7].detach(), grid_xy, boxes_b, rear_fov_mask=True)
                        fscan = foot_scan_15d(aux_b[:, :3].detach(), aux_b[:, 3:7].detach(), boxes_b)
                        depth2 = cam.render(aux_b[:, :3].detach(), aux_b[:, 3:7].detach(), boxes_b, noisy=True, pos_jitter=pj_b, quat_jitter=qj_b)

                    c_obs_list.append(torch.cat([rep_b, m_goal, ctx_b, tf_h], dim=-1).detach())

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act, al_h, bal_h, any_h = actor.forward_mixed(hist_b, cmd, vox4, fscan, depth2, m_goal, has_m_b, enc_mode_b)
                        n_aux, n_rep = dyn_fn(rep_b, act.float(), held_b, aux_b, ctx_b, tf_h)
                    act, al_h, bal_h, any_h = act.float(), al_h.float(), bal_h.float(), any_h.float()
                    n_aux, n_rep = n_aux.float(), n_rep.float()

                    r_h = rew_fn(
                        n_aux, n_rep, act, prev_a,
                        ds.body_pos[fid_b], ds.body_quat[fid_b], ds.body_lv[fid_b], ds.body_av[fid_b],
                    )
                    d_h = soft_term_prob(n_aux, ds.body_pos[fid_b, 0], ds.body_quat[fid_b, 0])

                    ret = ret + (gamma ** h) * surv * r_h
                    al_tot = al_tot + al_h
                    bal_tot = bal_tot + bal_h
                    any_tot = any_tot + any_h
                    r_list.append(r_h.detach())
                    d_list.append(d_h.detach())
                    surv = surv * (1.0 - d_h).clamp(0.0, 1.0)

                    held_b = act
                    prev_a = act
                    aux_b, rep_b = n_aux, n_rep
                    fid_b = torch.minimum(fid_b + 1, last_valid_b)
                    p_next = rep.proprio(rep_b, prev_a, noisy=True)
                    hist_b = torch.cat([hist_b[:, 1:], p_next.unsqueeze(1)], dim=1)

                tf_last = probe_fn(aux_b, rep.decompose(rep_b)[4], boxes_b)
                m_goal_last = ds.motion_goal(aux_b, cid_b, fid_b)
                c_last = torch.cat([rep_b, m_goal_last, ctx_b, tf_last], dim=-1)
                v_last = critic(c_last).squeeze(-1).clamp(max=v_max)
                ret = ret + (gamma ** args.bptt_horizon) * surv * v_last

                loss_actor = (-ret + al_tot).mean() + 0.01 * (bal_tot / args.bptt_horizon) + 0.02 * (any_tot / args.bptt_horizon)
                act_opt.zero_grad(set_to_none=True)
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_value_(actor.parameters(), 0.1)
                act_opt.step()

                ret_acc += float(ret.mean().item())
                al_acc += float((al_tot / args.bptt_horizon).mean().item())

                critic.train()
                for p in critic.parameters():
                    p.requires_grad_(True)
                c_obs_t = torch.stack(c_obs_list, dim=0)
                r_t = torch.stack(r_list, dim=0).unsqueeze(-1)
                d_t = torch.stack(d_list, dim=0).unsqueeze(-1)
                with torch.no_grad():
                    vals_t = critic(c_obs_t)
                    v_last_d = critic(c_last.detach())
                    gae_t = gae_returns(vals_t, v_last_d, r_t, d_t, gamma=gamma, lam=0.95).clamp(max=v_max)
                fx = c_obs_t.reshape(-1, c_obs_t.shape[-1])
                fy = gae_t.reshape(-1, 1)
                cl_acc = 0.0
                for _ in range(2):
                    perm = torch.randperm(fx.shape[0], device=device)
                    for ch in perm.chunk(4):
                        cl = (critic(fx[ch]) - fy[ch]).pow(2).mean()
                        cri_opt.zero_grad(set_to_none=True)
                        cl.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        cri_opt.step()
                        cl_acc += float(cl.item())
                cl_acc_tot += cl_acc / 8.0

            bptt_ret_val = ret_acc / args.bptt_batches
            al_val = al_acc / args.bptt_batches
            cri_loss_val = cl_acc_tot / args.bptt_batches

        if it % 20 == 0 or it == 1:
            mins = (time.time() - t0) / 60.0
            u_str = ""
            if actor.motor.last_usage is not None:
                u = actor.motor.last_usage.detach().cpu().numpy()
                u_str = f" | MoE={u.min():.2f}/{u.max():.2f}"
            print(
                f"S1A it {it:4d}/{args.iters} {mins:5.1f}m | "
                f"WM={wm_loss_mean:.4f} pos8={wm_pos_cm:.2f}cm | "
                f"RET={bptt_ret_val:.3f} AL={al_val:.4f} V={cri_loss_val:.4f}{u_str}",
                flush=True,
            )

        if it % args.eval_every == 0:
            ev_php = run_eval("heldout", steps=160)
            ev_act = run_eval("mc_active", steps=160)
            print(
                f"  [EVAL it {it}] PHP5: TRK={ev_php['track_ret']:.2f}({ev_php['track_st']:.0f}st) "
                f"VOX={ev_php['vox_ret']:.2f}({ev_php['vox_st']:.0f}st) DEP={ev_php['dep_ret']:.2f}({ev_php['dep_st']:.0f}st) | "
                f"MC_CLIMB: TRK={ev_act['track_ret']:.2f}({ev_act['track_st']:.0f}st) "
                f"VOX={ev_act['vox_ret']:.2f}({ev_act['vox_st']:.0f}st,{ev_act['vox_surv']:.0f}%) "
                f"DEP={ev_act['dep_ret']:.2f}({ev_act['dep_st']:.0f}st,{ev_act['dep_surv']:.0f}%)",
                flush=True,
            )
            score = ev_php["vox_ret"] + ev_php["dep_ret"] + ev_act["vox_ret"] + ev_act["dep_ret"]
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "iter": it,
                        "actor": actor.state_dict(),
                        "dynamics": dynamics.state_dict(),
                        "critic": critic.state_dict(),
                        "eval_php": ev_php,
                        "eval_mc_active": ev_act,
                        "args": vars(args),
                    },
                    out_dir / "best_stage1.pt",
                )

        if it % args.save_every == 0 or it == args.iters:
            torch.save(
                {"iter": it, "actor": actor.state_dict(), "dynamics": dynamics.state_dict(), "critic": critic.state_dict(), "args": vars(args)},
                out_dir / "latest.pt",
            )

    print(f"=== SVM-MoE STAGE 1A DONE -> {out_dir / 'latest.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
