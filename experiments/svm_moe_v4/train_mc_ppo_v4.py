"""Clean, Audited PPO Fine-Tuning of `SVM-LoopedMoE v4` on Solid-Physics Minecraft Terrain.

Key design guarantees:
  1. Warm-starts directly from `v4_looped_moe_s42/best_actor.pt` (12.89M, 91.25% PHP-5 primary, 100% high_climb).
  2. Actor stays 100% pure deployable causal vision: 10-step proprio + lagged 58x87 D435i depth +
     exposure-aligned `CausalDepthEgoMapV4` (32x32, 5 ch) + 15-dim PHP discrete cmd. ZERO privileged voxels!
  3. Asymmetric critic sees privileged local 5x5 heightmap + relative goal + category (discarded at deploy).
  4. Freezes `obs_norm`, `e_track`, and `motion_goal_norm` so PHP-5 latent geometry & normalization never drift.
  5. Exact unclipped Gaussian `log_prob(raw_act)` (actions clamped only when passed to `sim.step`),
     fixing the clipped-Gaussian density bug.
  6. 30% PHP-5 solid-box anchor envs (MSE anchor to frozen `ref_actor`, `retain_php_w=1.0`) +
     70% Minecraft solid-box RL envs (PPO + gentle `style_mc_w=0.06` anchor to preserve human-like aura).
  7. Saves checkpoints in the EXACT `best_actor.pt` schema so `eval_v4.py` and `mc_bridge_survival.py`
     load them directly with zero changes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from experiments.supervisualmimic.kinematics import DiffFK, quat_apply_inverse
from experiments.supervisualmimic.models import GenCoordRep, build_mlp
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v4.camera_v4 import (
    CausalDepthEgoMapV4,
    DEPTH_H,
    DEPTH_W,
    EPISODE_NOISE_DIM,
    LagSensorFeedV4,
    MAP_SIDE,
    TorsoDepthCameraV4,
)
from experiments.svm_moe_v4.dataset_v4 import (
    DIRECTION_DIM,
    OfficialPHP5SplitDataset,
    heading_of,
)
from experiments.svm_moe_v4.eval_v4 import load_v4_actor
from experiments.svm_moe_v4.mc_cmd_v4 import (
    CAT_NAMES_V4,
    MAX_BOXES_V4,
    MC_BLOCK_M,
    NUM_MC_CATS_V4,
    MCScenarioBankV4,
    analytical_height_at_xy,
    build_mc_scenario_bank,
    critic_local_hmap5x5,
    goal_to_php_cmd_batch,
)
from experiments.svm_moe_v4.models_v4 import UnifiedSVMActorV4

wp.config.quiet = True

HAZARD_DROP_TICK = 35


def extract_robot_names(m: mujoco.MjModel, nu: int) -> tuple[list[str], list[str], int]:
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}
    body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid)
            body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + nu)]
    torso_idx = body_names.index("torso_link") if "torso_link" in body_names else 0
    return body_names, joint_names, torso_idx


def up_z_from_quat(q: torch.Tensor) -> torch.Tensor:
    # World Z component of body's local +Z axis (1.0 when upright, -1.0 when inverted)
    return 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])


def build_critic_obs(
    hist: torch.Tensor,
    cmd_oh: torch.Tensor,
    boxes: torch.Tensor,
    rpos: torch.Tensor,
    rquat: torch.Tensor,
    goal_xyz: torch.Tensor,
    cats: torch.Tensor,
    is_php: torch.Tensor,
) -> torch.Tensor:
    B = hist.shape[0]
    ryaw = heading_of(rquat)
    c, s = torch.cos(ryaw), torch.sin(ryaw)
    d = goal_xyz - rpos
    dx_l = c * d[:, 0] + s * d[:, 1]
    dy_l = -s * d[:, 0] + c * d[:, 1]
    dz = goal_xyz[:, 2] - (rpos[:, 2] - 0.78)
    dist = d[:, :2].norm(dim=-1)
    g_feat = torch.stack([
        dx_l.clamp(-6.0, 6.0) / 3.0,
        dy_l.clamp(-6.0, 6.0) / 3.0,
        dz.clamp(-2.0, 2.0),
        dist.clamp(0.0, 8.0) / 4.0,
    ], dim=-1)
    hmap = critic_local_hmap5x5(boxes, rpos, ryaw)
    cat_oh = F.one_hot(cats.clamp(0, NUM_MC_CATS_V4 - 1), NUM_MC_CATS_V4).float()
    php_f = is_php.float()[:, None]
    return torch.cat([hist[:, -2:].reshape(B, -1), cmd_oh, g_feat, hmap, cat_oh, php_f], dim=-1)


@torch.no_grad()
def evaluate_mc_bank(
    actor: UnifiedSVMActorV4,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    bank: MCScenarioBankV4,
    device: torch.device,
    cam_lag: int = 3,
    noisy_cam: bool = False,
) -> dict:
    """Evaluate `actor` on the frozen 120-trial Minecraft scenario bank (pure causal vision)."""
    was_train = actor.training
    actor.eval()
    M = int(bank.boxes.shape[0])
    assert M <= sim.nworld
    ids = torch.arange(M, device=device)
    boxes = bank.boxes.clone()
    sim.set_world_boxes(ids, boxes)
    sim.randomise_dr(ids, torch.ones(M, device=device), torch.ones(M, device=device))

    q0 = bank.qpos0.clone()
    v0 = torch.zeros(M, 35, device=device)
    sim.qpos[ids, :36] = q0
    sim.qvel[ids, :35] = v0
    sim.ctrl[ids, : sim.robot.nu] = q0[:, 7:36]
    with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
        mjw.kinematics(sim.m, sim.d)

    rpos, rquat, rlv, rav, qj, vj = [t[:M] for t in sim.get_state_parts()]
    aux, rstate = rep.represent(rpos, rquat, rlv, rav, qj, vj)
    prev_act = torch.zeros(M, sim.robot.nu, device=device)
    p0 = rep.proprio(rstate, prev_act, noisy=False)
    hist = p0[:, None, :].expand(M, actor.history_len, -1).clone()

    rng = torch.Generator(device=device).manual_seed(777)
    ep_noise = torch.rand((M, EPISODE_NOISE_DIM), generator=rng, device=device) * 2.0 - 1.0
    feed = LagSensorFeedV4(lag=(cam_lag, cam_lag))
    feed.begin(aux[:, None, :].expand(M, cam_lag + 1, -1), qj[:, None, :].expand(M, cam_lag + 1, -1), noise=ep_noise)
    emap = CausalDepthEgoMapV4(M, device=device) if actor.use_egomap else None
    if emap is not None:
        emap.reset(ids, aux[:, :2])

    eye_cmd = torch.eye(DIRECTION_DIM, device=device)
    active = torch.ones(M, dtype=torch.bool, device=device)
    survived = torch.ones(M, dtype=torch.bool, device=device)
    succeeded = torch.zeros(M, dtype=torch.bool, device=device)
    fall_streak = torch.zeros(M, dtype=torch.long, device=device)
    peak_dz = torch.zeros(M, device=device)
    min_dxy = (bank.goal_xyz[:, :2] - rpos[:, :2]).norm(dim=-1)
    init_z = rpos[:, 2].clone()
    max_T = int(bank.max_steps.max().item())
    full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)
    haz_mask = (bank.haz_idx >= 0) & bank.haz_drop

    for step in range(max_T):
        if not bool(active.any()):
            break
        if step == HAZARD_DROP_TICK and bool(haz_mask.any()):
            d_ids = ids[haz_mask]
            boxes[d_ids, bank.haz_idx[d_ids], 2] = -1.0e4
            sim.set_world_boxes(d_ids, boxes[d_ids])
            if emap is not None:
                # Clear stale floor memory so the newly opened hole is re-observed immediately
                emap.reset(d_ids, rpos[d_ids, :2])

        ryaw = heading_of(rquat)
        cmd_i = goal_to_php_cmd_batch(rpos[:, :2], ryaw, bank.goal_xyz[:, :2], bank.des_speed)
        cmd_oh = eye_cmd[cmd_i]
        aux_e, qj_e, ep_n = feed.read(fixed_lag=cam_lag)
        dep1, zm, ve, cpos_e, rdir_e = cam.render(aux_e, qj_e, boxes, episode_noise=ep_n if noisy_cam else None, noisy=noisy_cam)
        if emap is not None:
            emap.update(rpos, cpos_e, rdir_e, zm, ve, cam.ray_cos)
            em5 = emap.query_ego(rpos, rquat)
        else:
            em5 = None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act = actor.act_vision(hist, dep1, cmd_oh, em5).float().clamp(-4.0, 4.0)
        full_act[:M] = act
        sim.step(full_act)

        rpos, rquat, rlv, rav, qj, vj = [t[:M] for t in sim.get_state_parts()]
        aux, rstate = rep.represent(rpos, rquat, rlv, rav, qj, vj)
        hz = analytical_height_at_xy(boxes, rpos[:, None, :2])[:, 0]
        up = up_z_from_quat(rquat)
        h_rel = rpos[:, 2] - hz
        # NOTE: Human PHP-5 0.76m wall mantles naturally reach pelvis_up ~ 0.31 and h_rel ~ 0.28 mid-vault!
        # Only terminate on genuine collapse/inversion (or sustained low posture >= 0.4s), NOT mid-mantle.
        is_low = (up < 0.12) | ((h_rel < 0.24) & (up < 0.42))
        fall_streak = torch.where(is_low, fall_streak + 1, torch.zeros_like(fall_streak))
        fallen = (fall_streak >= 20) | (up < -0.25) | ((hz < 0.05) & (rpos[:, 2] < 0.16))
        # On cat 4 elevated platform, falling into the pit counts as fail
        pit_fall = (bank.cats == 4) & (rpos[:, 2] < bank.goal_xyz[:, 2] - 0.25)
        bad = fallen | pit_fall

        dxy = (bank.goal_xyz[:, :2] - rpos[:, :2]).norm(dim=-1)
        min_dxy = torch.where(active, torch.minimum(min_dxy, dxy), min_dxy)
        peak_dz = torch.where(active, torch.maximum(peak_dz, rpos[:, 2] - init_z), peak_dz)

        c4_ready = (bank.cats != 4) | (step >= HAZARD_DROP_TICK + 15)
        ok_now = active & (~bad) & (up > 0.72) & (dxy < 0.60) & ((hz - bank.goal_xyz[:, 2]).abs() < 0.25) & c4_ready & ((rpos[:, 2] - hz) > 0.48)
        succeeded |= ok_now
        survived &= ~(active & bad)
        done = bad | ok_now | (step + 1 >= bank.max_steps)
        active &= ~done

        prev_act.copy_(act)
        feed.advance(aux, qj)
        p_new = rep.proprio(rstate, prev_act, noisy=False)
        hist = torch.cat([hist[:, 1:], p_new[:, None, :]], dim=1)

    res: dict = {"by_cat": {}}
    succ_list, surv_list = [], []
    for ci, cname in enumerate(CAT_NAMES_V4):
        cm = bank.cats == ci
        sc = float(succeeded[cm].float().mean().item() * 100.0)
        sv = float(survived[cm].float().mean().item() * 100.0)
        md = float(min_dxy[cm].mean().item())
        pz = float(peak_dz[cm].mean().item())
        entry = {"succ_pct": round(sc, 1), "surv_pct": round(sv, 1), "min_dxy": round(md, 2), "peak_dz": round(pz, 2), "n": int(cm.sum().item())}
        if ci == 4:
            dm = cm & bank.haz_drop
            sm = cm & (~bank.haz_drop)
            entry["drop_succ_pct"] = round(float(succeeded[dm].float().mean().item() * 100.0), 1)
            entry["stay_succ_pct"] = round(float(succeeded[sm].float().mean().item() * 100.0), 1)
        res["by_cat"][cname] = entry
        succ_list.append(sc)
        surv_list.append(sv)
    res["mean_succ_pct"] = round(float(np.mean(succ_list)), 2)
    res["mean_surv_pct"] = round(float(np.mean(surv_list)), 2)
    if was_train:
        actor.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", default="experiments/svm_moe_v4/runs/v4_looped_moe_s42/best_actor.pt")
    ap.add_argument("--out-dir", default="/dev/shm/svm_v4_mc/run_s42")
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--iters", type=int, default=350)
    ap.add_argument("--warmup-iters", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--lr-min", type=float, default=1.5e-5)
    ap.add_argument("--critic-lr", type=float, default=3.0e-4)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--init-std", type=float, default=0.22)
    ap.add_argument("--min-std", type=float, default=0.06)
    ap.add_argument("--max-std", type=float, default=0.35)
    ap.add_argument("--ent-coef", type=float, default=0.0015)
    ap.add_argument("--php-frac", type=float, default=0.30)
    ap.add_argument("--php-onpol-frac", type=float, default=0.0)
    ap.add_argument("--retain-php-w", type=float, default=1.2)
    ap.add_argument("--style-mc-w", type=float, default=0.04)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--vram-frac", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    N = int(args.nworld)
    H = int(args.horizon)
    sim = SvmBoxSim24V3(N, device="cuda:0")
    nu = sim.robot.nu
    body_names, joint_names, torso_idx = extract_robot_names(sim.robot.model, nu)
    fk = DiffFK(sim.robot.model, body_names, joint_names).to(device)
    cam = TorsoDepthCameraV4(body_names, fk).to(device)
    rep = GenCoordRep(nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(device)
    mg_dim = NUM_GOAL_FRAMES * (2 * nu + 9)

    actor, init_ck = load_v4_actor(args.init_ckpt, rep.proprio_dim, mg_dim, nu, device)
    print(f"[svm_v4_mc] Loaded {args.init_ckpt} arch={actor.arch} use_egomap={actor.use_egomap} proprio={rep.proprio_dim} nu={nu}", flush=True)

    # Frozen reference actor for PHP-5 retention & style anchoring
    ref_actor = copy.deepcopy(actor).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    # Freeze running normalizers & e_track so PHP-5 latent geometry cannot drift
    for mod in (actor.obs_norm, actor.motion_goal_norm, actor.e_track):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    log_std = nn.Parameter(torch.full((nu,), math.log(args.init_std), device=device, dtype=torch.float32))
    critic_in = 2 * rep.proprio_dim + DIRECTION_DIM + 4 + 25 + NUM_MC_CATS_V4 + 1
    critic = build_mlp(critic_in, (512, 512, 256), 1).to(device)

    actor_params = [p for p in actor.parameters() if p.requires_grad] + [log_std]
    opt_actor = torch.optim.AdamW(actor_params, lr=args.lr, weight_decay=1e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-4, eps=1e-5)

    init_qpos_np = np.asarray(sim.robot.init_qpos[:36], dtype=np.float32)
    eval_bank = build_mc_scenario_bank(init_qpos_np, num_per_cat=24, seed=20261216, device=device)

    ev0 = evaluate_mc_bank(actor, sim, rep, cam, eval_bank, device, cam_lag=3, noisy_cam=False)
    print(f"[svm_v4_mc] ITER 0 (ZERO-SHOT) mean_succ={ev0['mean_succ_pct']:.2f}% mean_surv={ev0['mean_surv_pct']:.2f}% | "
          + " ".join(
              f"{k}={v['succ_pct']:.0f}%({v['surv_pct']:.0f}%)"
              + (f"[d={v['drop_succ_pct']:.0f}/s={v['stay_succ_pct']:.0f}]" if 'drop_succ_pct' in v else "")
              for k, v in ev0["by_cat"].items()
          ), flush=True)
    if args.eval_only:
        (out_dir / "eval_zeroshot.json").write_text(json.dumps(ev0, indent=2))
        return

    train_bank = build_mc_scenario_bank(init_qpos_np, num_per_cat=240, seed=101, device=device)
    ds_train = OfficialPHP5SplitDataset(ROOT, body_names, "train", device=device)
    print(f"[svm_v4_mc] Banks ready: MC train={train_bank.boxes.shape[0]} eval={eval_bank.boxes.shape[0]} PHP-5 train clips={ds_train.num_clips}", flush=True)

    n_php = max(4, int(round(args.php_frac * N)))
    n_php_onpol = int(round(n_php * max(0.0, min(1.0, args.php_onpol_frac))))
    all_ids = torch.arange(N, device=device)
    is_php = all_ids < n_php
    is_php_onpol = all_ids < n_php_onpol
    eye_cmd = torch.eye(DIRECTION_DIM, device=device)

    # Active per-env state
    env_boxes = torch.zeros(N, MAX_BOXES_V4, 10, device=device)
    env_boxes[:, :, 2] = -1.0e4
    env_boxes[:, :, 3] = 1.0
    env_boxes[:, :, 7:10] = 0.2
    env_goal = torch.zeros(N, 3, device=device)
    env_spd = torch.zeros(N, device=device)
    env_max_st = torch.full((N,), 250, dtype=torch.long, device=device)
    env_cat = torch.zeros(N, dtype=torch.long, device=device)
    env_haz_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    env_haz_drop = torch.zeros(N, dtype=torch.bool, device=device)
    env_step = torch.zeros(N, dtype=torch.long, device=device)
    env_php_cid = torch.zeros(N, dtype=torch.long, device=device)
    env_php_gf = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_dxy = torch.zeros(N, device=device)
    env_prev_hz = torch.zeros(N, device=device)
    env_peak_z = torch.zeros(N, device=device)
    env_fall_streak = torch.zeros(N, dtype=torch.long, device=device)

    prev_act = torch.zeros(N, nu, device=device)
    hist = torch.zeros(N, actor.history_len, rep.proprio_dim, device=device)
    feed = LagSensorFeedV4(lag=(3, 4))
    emap = CausalDepthEgoMapV4(N, device=device) if actor.use_egomap else None

    M_mc = int(train_bank.boxes.shape[0])
    cat_w = torch.tensor([0.12, 0.24, 0.24, 0.24, 0.16], device=device)
    mc_sample_w = cat_w[train_bank.cats]
    mc_sample_w = mc_sample_w / mc_sample_w.sum()
    C_php = int(ds_train.num_clips)
    V_php = int(ds_train.num_variants)

    def reset_envs(ids: torch.Tensor, first: bool = False) -> None:
        if ids.numel() == 0:
            return
        php_ids = ids[ids < n_php]
        mc_ids = ids[ids >= n_php]
        q0_all = torch.zeros(ids.numel(), 36, device=device)
        v0_all = torch.zeros(ids.numel(), 35, device=device)

        if php_ids.numel() > 0:
            K = php_ids.numel()
            cids = torch.randint(0, C_php, (K,), device=device)
            vids = torch.randint(0, V_php, (K,), device=device)
            lens = ds_train.clip_lens[cids]
            off = (torch.rand(K, device=device) * (lens.float() - 32.0).clamp(min=1.0)).long()
            gfs = ds_train.clip_starts[cids] + off
            env_php_cid[php_ids] = cids
            env_php_gf[php_ids] = gfs
            env_boxes[php_ids] = ds_train.terrains[cids, vids]
            env_goal[php_ids] = ds_train.qpos[ds_train.clip_ends[cids] - 1, :3]
            env_spd[php_ids] = 1.0
            env_max_st[php_ids] = (ds_train.clip_ends[cids] - gfs).clamp(min=24, max=320)
            env_cat[php_ids] = 0
            env_haz_idx[php_ids] = -1
            env_haz_drop[php_ids] = False
            qp = ds_train.qpos[gfs].clone()
            qv = ds_train.qvel[gfs].clone()
            qv[:, 3:6] = quat_apply_inverse(qp[:, 3:7], qv[:, 3:6])
            sim.qpos[php_ids, :36] = qp
            sim.qvel[php_ids, :35] = qv
            sim.ctrl[php_ids, :nu] = qp[:, 7:36]

        if mc_ids.numel() > 0:
            K = mc_ids.numel()
            sidx = torch.multinomial(mc_sample_w, K, replacement=True)
            env_boxes[mc_ids] = train_bank.boxes[sidx]
            env_goal[mc_ids] = train_bank.goal_xyz[sidx]
            env_spd[mc_ids] = train_bank.des_speed[sidx]
            env_max_st[mc_ids] = train_bank.max_steps[sidx]
            env_cat[mc_ids] = train_bank.cats[sidx]
            env_haz_idx[mc_ids] = train_bank.haz_idx[sidx]
            env_haz_drop[mc_ids] = train_bank.haz_drop[sidx]
            qp = train_bank.qpos0[sidx].clone()
            # Mild pose jitter for robustness
            qp[:, 0:2] += (torch.rand(K, 2, device=device) * 2.0 - 1.0) * 0.05
            qp[:, 7:36] = (qp[:, 7:36] + torch.randn(K, nu, device=device) * 0.02).clamp(sim.lo, sim.hi)
            sim.qpos[mc_ids, :36] = qp
            sim.qvel[mc_ids, :35] = 0.0
            sim.ctrl[mc_ids, :nu] = qp[:, 7:36]

        sim.set_world_boxes(ids, env_boxes[ids])
        fric = torch.empty(ids.numel(), device=device).uniform_(0.68, 1.32)
        strength = torch.empty(ids.numel(), device=device).uniform_(0.86, 1.14)
        sim.randomise_dr(ids, fric, strength)
        env_step[ids] = 0
        env_fall_streak[ids] = 0
        prev_act[ids] = 0.0

        with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            mjw.kinematics(sim.m, sim.d)

        rpos_a, rquat_a, rlv_a, rav_a, qj_a, vj_a = sim.get_state_parts()
        rp, rq, rl, ra, qj, vj = rpos_a[ids], rquat_a[ids], rlv_a[ids], rav_a[ids], qj_a[ids], vj_a[ids]
        aux, rs = rep.represent(rp, rq, rl, ra, qj, vj)
        p0 = rep.proprio(rs, prev_act[ids], noisy=False)
        hist[ids] = p0[:, None, :].expand(-1, actor.history_len, -1)
        if first:
            feed.begin(aux[:, None, :].expand(-1, feed.high + 1, -1), qj[:, None, :].expand(-1, feed.high + 1, -1))
        else:
            feed.reset_subset(ids, aux, qj)
        if emap is not None:
            emap.reset(ids, aux[:, :2])
        env_prev_dxy[ids] = (env_goal[ids, :2] - rp[:, :2]).norm(dim=-1)
        env_prev_hz[ids] = analytical_height_at_xy(env_boxes[ids], rp[:, None, :2])[:, 0]
        env_peak_z[ids] = rp[:, 2]

    reset_envs(all_ids, first=True)

    # Pre-allocate rollout buffers (float16 for vision tensors to keep VRAM tiny!)
    buf_hist = torch.empty((H, N, actor.history_len, rep.proprio_dim), dtype=torch.float16, device=device)
    buf_dep = torch.empty((H, N, 1, DEPTH_H, DEPTH_W), dtype=torch.float16, device=device)
    buf_em = torch.empty((H, N, 5, MAP_SIDE, MAP_SIDE), dtype=torch.float16, device=device) if emap is not None else None
    buf_cmd = torch.empty((H, N, DIRECTION_DIM), dtype=torch.float16, device=device)
    buf_cobs = torch.empty((H, N, critic_in), dtype=torch.float16, device=device)
    buf_act = torch.empty((H, N, nu), dtype=torch.float32, device=device)
    buf_ref = torch.empty((H, N, nu), dtype=torch.float16, device=device)
    buf_logp = torch.empty((H, N), dtype=torch.float32, device=device)
    buf_val = torch.empty((H, N), dtype=torch.float32, device=device)
    buf_rew = torch.empty((H, N), dtype=torch.float32, device=device)
    buf_done = torch.empty((H, N), dtype=torch.float32, device=device)
    buf_timeout = torch.empty((H, N), dtype=torch.float32, device=device)
    buf_php = is_php[None, :].expand(H, N).contiguous()

    best_score = ev0["mean_succ_pct"]
    best_path = out_dir / "best_mc_actor.pt"
    latest_path = out_dir / "latest_mc_actor.pt"
    t_start = time.time()
    metrics_f = (out_dir / "metrics.jsonl").open("a")

    def save_ckpt(path: Path, it: int, ev: dict | None) -> None:
        ck = {
            "arch": actor.arch,
            "cycles": int(init_ck.get("cycles", 2400)),
            "mc_iter": it,
            "tick": int(init_ck.get("tick", 0)) + it * H,
            "actor": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
            "log_std": log_std.detach().cpu(),
            "args": init_ck.get("args", {}),
            "mc_args": vars(args),
            "mc_eval": ev,
        }
        torch.save(ck, path)

    save_ckpt(best_path, 0, ev0)

    for it in range(1, args.iters + 1):
        # Cosine LR schedule for actor (0 during critic warmup!)
        if it <= args.warmup_iters:
            a_lr = 0.0
        else:
            prog = (it - args.warmup_iters) / max(1, args.iters - args.warmup_iters)
            a_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt_actor.param_groups:
            pg["lr"] = a_lr

        actor.eval()
        critic.eval()
        std_now = log_std.exp().clamp(args.min_std, args.max_std)
        ep_succ_cnt = 0
        ep_fail_cnt = 0
        ep_tot_cnt = 0

        with torch.no_grad():
            for t in range(H):
                # Trigger vanishing-floor hazard for cat 4 MC envs at HAZARD_DROP_TICK
                drop_now = (~is_php) & (env_haz_idx >= 0) & env_haz_drop & (env_step == HAZARD_DROP_TICK)
                if bool(drop_now.any()):
                    d_ids = all_ids[drop_now]
                    env_boxes[d_ids, env_haz_idx[d_ids], 2] = -1.0e4
                    sim.set_world_boxes(d_ids, env_boxes[d_ids])
                    if emap is not None:
                        emap.reset(d_ids, sim.qpos[d_ids, :2])

                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                ryaw = heading_of(rquat)
                cmd_mc = goal_to_php_cmd_batch(rpos[:, :2], ryaw, env_goal[:, :2], env_spd)
                cmd_php = ds_train.vel_idx[env_php_gf.clamp(max=ds_train.total_frames - 1)]
                cmd_i = torch.where(is_php, cmd_php, cmd_mc)
                cmd_oh = eye_cmd[cmd_i]

                aux_e, qj_e, ep_n = feed.read()
                dep1, zm, ve, cpos_e, rdir_e = cam.render(aux_e, qj_e, env_boxes, episode_noise=ep_n, noisy=True)
                # Random 3% frame blackout for OOD robustness
                bo = torch.rand(N, device=device) < 0.03
                if bool(bo.any()):
                    dep1 = torch.where(bo[:, None, None, None], torch.full_like(dep1, 0.5), dep1)
                    ve = torch.where(bo[:, None], torch.zeros_like(ve), ve)
                if emap is not None:
                    emap.update(rpos, cpos_e, rdir_e, zm, ve, cam.ray_cos)
                    em5 = emap.query_ego(rpos, rquat)
                else:
                    em5 = None

                cobs = build_critic_obs(hist, cmd_oh, env_boxes, rpos, rquat, env_goal, env_cat, is_php)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean_a = actor.act_vision(hist, dep1, cmd_oh, em5).float()
                    ref_a = ref_actor.act_vision(hist, dep1, cmd_oh, em5).float()
                    val = critic(cobs).squeeze(-1).float()

                dist = torch.distributions.Normal(mean_a, std_now)
                raw_a = dist.sample()
                # Exact unclipped Gaussian log_prob!
                lp = dist.log_prob(raw_a).sum(dim=-1)
                # On PHP anchor envs, execute frozen ref_a (or mean_a on on-policy DAgger fraction to prevent covariate shift)
                php_exec = torch.where(is_php_onpol[:, None], mean_a.clamp(-4.0, 4.0), ref_a.clamp(-4.0, 4.0))
                exec_a = torch.where(is_php[:, None], php_exec, raw_a.clamp(-4.0, 4.0))

                buf_hist[t] = hist.half()
                buf_dep[t] = dep1.half()
                if buf_em is not None and em5 is not None:
                    buf_em[t] = em5.half()
                buf_cmd[t] = cmd_oh.half()
                buf_cobs[t] = cobs.half()
                buf_act[t] = raw_a
                buf_ref[t] = ref_a.half()
                buf_logp[t] = lp
                buf_val[t] = val

                sim.step(exec_a)
                env_step += 1
                env_php_gf = torch.where(is_php, (env_php_gf + 1).clamp(max=ds_train.total_frames - 1), env_php_gf)

                nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
                naux, nrs = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
                hz = analytical_height_at_xy(env_boxes, nrpos[:, None, :2])[:, 0]
                up = up_z_from_quat(nrquat)
                h_rel = nrpos[:, 2] - hz
                dxy = (env_goal[:, :2] - nrpos[:, :2]).norm(dim=-1)

                # MC dense + sparse reward (NO constant survival farming — time penalty forces decisive climbs!)
                prog_xy = (env_prev_dxy - dxy).clamp(-0.10, 0.10)
                dhz_up = (hz - env_prev_hz).clamp(-0.5, 1.0)
                want_climb = (env_goal[:, 2] > env_prev_hz + 0.12) & (dxy < 2.8)
                r_climb = torch.where(want_climb & (dhz_up > 0.15), 8.0 * dhz_up, torch.zeros_like(dhz_up))
                # Upward pelvis gain bonus when actively climbing onto a block (capped near goal height)
                new_peak = torch.maximum(env_peak_z, nrpos[:, 2])
                r_peak = torch.where((env_goal[:, 2] > 0.2) & (dxy < 2.4) & (nrpos[:, 2] <= env_goal[:, 2] + 0.90),
                                     4.0 * (new_peak - env_peak_z).clamp(0.0, 0.18), torch.zeros_like(dxy))
                # Standing/stopping reward for stand targets; for navigation targets apply -0.045/tick urgency penalty
                is_stand_tgt = env_spd < 0.18
                r_stand = torch.where(is_stand_tgt, torch.exp(-2.5 * nrlv[:, :2].norm(dim=-1)) * 0.25, torch.full_like(dxy, -0.045))
                # Smooth style (keep human-like aura; NO free upright tick reward!)
                r_rate = -0.006 * ((exec_a - prev_act) ** 2).mean(dim=-1)
                r_vel = -0.0003 * (nvj ** 2).mean(dim=-1)
                # Heading alignment bonus only when actually moving toward goal
                nryaw = heading_of(nrquat)
                g_yaw = torch.atan2(env_goal[:, 1] - nrpos[:, 1], env_goal[:, 0] - nrpos[:, 0])
                r_head = torch.where((~is_stand_tgt) & (dxy > 0.7) & (prog_xy > 0.005), 0.05 * torch.cos(g_yaw - nryaw), torch.zeros_like(dxy))
                # Bonus for staying on side tiles when crossing the dropped cat-4 hole + penalty over pit
                in_hole_x = (env_cat == 4) & env_haz_drop & (env_step > HAZARD_DROP_TICK) & (nrpos[:, 0] > 0.5 * MC_BLOCK_M) & (nrpos[:, 0] < 2.5 * MC_BLOCK_M)
                r_detour = torch.where(in_hole_x & (nrpos[:, 1].abs() > 0.42) & (hz > env_goal[:, 2] - 0.2), torch.full_like(dxy, 0.14), torch.zeros_like(dxy))
                over_pit = (env_cat == 4) & (env_step > HAZARD_DROP_TICK) & (hz < env_goal[:, 2] - 0.5)
                r_pit = torch.where(over_pit, torch.full_like(dxy, -2.5), torch.zeros_like(dxy))

                is_low = (up < 0.12) | ((h_rel < 0.24) & (up < 0.42))
                env_fall_streak = torch.where(is_low, env_fall_streak + 1, torch.zeros_like(env_fall_streak))
                fallen = (env_fall_streak >= 20) | (up < -0.25) | ((hz < 0.05) & (nrpos[:, 2] < 0.16))
                pit_fall = (env_cat == 4) & (nrpos[:, 2] < env_goal[:, 2] - 0.25)
                bad_mc = (~is_php) & (fallen | pit_fall)
                bad_php = is_php & ((up < 0.15) | (nrpos[:, 2] < 0.20))
                bad = bad_mc | bad_php

                c4_ready = (env_cat != 4) | (env_step >= HAZARD_DROP_TICK + 15)
                succ_mc = (~is_php) & (~bad_mc) & (up > 0.72) & (dxy < 0.60) & ((hz - env_goal[:, 2]).abs() < 0.25) & c4_ready & (h_rel > 0.48)
                succ_mc = succ_mc & ((~is_stand_tgt) | (env_step >= 150))
                timeout = (env_step >= env_max_st) & (~bad) & (~succ_mc)

                spd_bonus = 4.0 * ((env_max_st - env_step).float() / env_max_st.float().clamp(min=1.0))
                r_mc = (4.0 * prog_xy + r_climb + r_peak + r_stand + r_head + r_rate + r_vel + r_detour + r_pit
                        + torch.where(succ_mc, 22.0 + spd_bonus, torch.zeros_like(dxy))
                        + torch.where(bad_mc, torch.full_like(dxy, -2.0), torch.zeros_like(dxy)))
                rew = torch.where(is_php, torch.zeros_like(r_mc), r_mc)

                done = bad | succ_mc | timeout
                buf_rew[t] = rew
                buf_done[t] = done.float()
                buf_timeout[t] = timeout.float()

                ep_succ_cnt += int(succ_mc.sum().item())
                ep_fail_cnt += int(bad_mc.sum().item())
                ep_tot_cnt += int((bad_mc | succ_mc | (timeout & (~is_php))).sum().item())

                env_prev_dxy = dxy
                env_prev_hz = hz
                env_peak_z = new_peak
                prev_act.copy_(exec_a)
                feed.advance(naux, nqj)
                p_new = rep.proprio(nrs, prev_act, noisy=True)
                hist = torch.cat([hist[:, 1:], p_new[:, None, :]], dim=1)

                if bool(done.any()):
                    reset_envs(all_ids[done], first=False)

            # Bootstrap value (without mutating feed or emap!)
            rpos_b, rquat_b = sim.qpos[:, :3], sim.qpos[:, 3:7]
            ryaw_b = heading_of(rquat_b)
            cmd_b = eye_cmd[torch.where(
                is_php,
                ds_train.vel_idx[env_php_gf.clamp(max=ds_train.total_frames - 1)],
                goal_to_php_cmd_batch(rpos_b[:, :2], ryaw_b, env_goal[:, :2], env_spd),
            )]
            cobs_b = build_critic_obs(hist, cmd_b, env_boxes, rpos_b, rquat_b, env_goal, env_cat, is_php)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                next_val = critic(cobs_b).squeeze(-1).float()

            # GAE (bootstrapping properly on timeouts!)
            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv = next_val if t == H - 1 else buf_val[t + 1]
                # On timeout, bootstrap with nv instead of zeroing terminal return
                rew_t = buf_rew[t] + args.gamma * buf_timeout[t] * buf_val[t]
                delta = rew_t + args.gamma * nv * nt - buf_val[t]
                last_gae = delta + args.gamma * args.lam * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val
            mc_mask = ~buf_php
            adv_mc = adv[mc_mask]
            adv_mean = adv_mc.mean()
            adv_std = adv_mc.std().clamp(min=1e-6)
            adv = torch.where(mc_mask, (adv - adv_mean) / adv_std, torch.zeros_like(adv))

        # PPO + Anchor update
        B_tot = H * N
        mb_sz = B_tot // args.minibatches
        f_hist = buf_hist.reshape(B_tot, actor.history_len, rep.proprio_dim)
        f_dep = buf_dep.reshape(B_tot, 1, DEPTH_H, DEPTH_W)
        f_em = buf_em.reshape(B_tot, 5, MAP_SIDE, MAP_SIDE) if buf_em is not None else None
        f_cmd = buf_cmd.reshape(B_tot, DIRECTION_DIM)
        f_cobs = buf_cobs.reshape(B_tot, critic_in)
        f_act = buf_act.reshape(B_tot, nu)
        f_ref = buf_ref.reshape(B_tot, nu)
        f_logp = buf_logp.reshape(B_tot)
        f_adv = adv.reshape(B_tot)
        f_ret = ret.reshape(B_tot)
        f_php = buf_php.reshape(B_tot)

        actor.train()
        actor.obs_norm.eval()
        actor.motion_goal_norm.eval()
        critic.train()

        kl_sum = pg_sum = vf_sum = php_mse_sum = mc_mse_sum = 0.0
        n_upd = 0
        for _ in range(args.epochs):
            perm = torch.randperm(B_tot, device=device)
            for s0 in range(0, B_tot, mb_sz):
                idx = perm[s0 : s0 + mb_sz]
                m_php = f_php[idx]
                m_mc = ~m_php
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = critic(f_cobs[idx].float()).squeeze(-1).float()
                v_loss = 0.5 * ((v_pred[m_mc] - f_ret[idx][m_mc]) ** 2).mean() if bool(m_mc.any()) else torch.zeros((), device=device)
                opt_critic.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_critic.step()
                vf_sum += float(v_loss.item())

                if a_lr > 0.0:
                    em_mb = f_em[idx].float() if f_em is not None else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        mean_a = actor.act_vision(f_hist[idx].float(), f_dep[idx].float(), f_cmd[idx].float(), em_mb).float()
                    std_p = log_std.exp().clamp(args.min_std, args.max_std)
                    dist_p = torch.distributions.Normal(mean_a, std_p)
                    lp_new = dist_p.log_prob(f_act[idx]).sum(dim=-1)
                    log_r = (lp_new - f_logp[idx]).clamp(-10.0, 10.0)
                    ratio = log_r.exp()
                    a_mb = f_adv[idx]
                    surr1 = ratio * a_mb
                    surr2 = ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * a_mb
                    pg_loss = -torch.minimum(surr1[m_mc], surr2[m_mc]).mean() if bool(m_mc.any()) else torch.zeros((), device=device)
                    ent = dist_p.entropy().sum(dim=-1)[m_mc].mean() if bool(m_mc.any()) else torch.zeros((), device=device)

                    ref_mb = f_ref[idx].float()
                    mse_all = ((mean_a - ref_mb) ** 2).mean(dim=-1)
                    php_mse = mse_all[m_php].mean() if bool(m_php.any()) else torch.zeros((), device=device)
                    mc_mse = mse_all[m_mc].mean() if bool(m_mc.any()) else torch.zeros((), device=device)

                    # Mild MoE load-balance regularization (same 0.005 weight as v4 SHAC!)
                    lb = torch.zeros((), device=device)
                    if hasattr(actor.motor, "last_lb_loss") and actor.motor.last_lb_loss is not None:
                        lb = 0.005 * actor.motor.last_lb_loss

                    loss_a = pg_loss - args.ent_coef * ent + args.retain_php_w * php_mse + args.style_mc_w * mc_mse + lb
                    opt_actor.zero_grad(set_to_none=True)
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(actor_params, 1.0)
                    opt_actor.step()
                    with torch.no_grad():
                        log_std.clamp_(math.log(args.min_std), math.log(args.max_std))
                        kl_approx = ((ratio[m_mc] - 1.0) - log_r[m_mc]).mean().item() if bool(m_mc.any()) else 0.0
                    kl_sum += kl_approx
                    pg_sum += float(pg_loss.item())
                    php_mse_sum += float(php_mse.item())
                    mc_mse_sum += float(mc_mse.item())
                n_upd += 1

        if it % 10 == 0 or it == 1:
            mins = (time.time() - t_start) / 60.0
            sr = (100.0 * ep_succ_cnt / max(1, ep_tot_cnt))
            fr = (100.0 * ep_fail_cnt / max(1, ep_tot_cnt))
            print(
                f"V4-MC it {it:3d}/{args.iters} {mins:5.1f}m lr={a_lr:.1e} std={float(log_std.detach().exp().mean().item()):.2f} "
                f"rew={float(buf_rew[~buf_php].mean()):+.3f} vf={vf_sum/n_upd:.3f} kl={kl_sum/max(1,n_upd):.4f} "
                f"php_mse={php_mse_sum/max(1,n_upd):.4f} mc_mse={mc_mse_sum/max(1,n_upd):.4f} "
                f"ep(S/F/T)={ep_succ_cnt}/{ep_fail_cnt}/{ep_tot_cnt} ({sr:.0f}%/{fr:.0f}%)",
                flush=True,
            )

        if it % args.eval_every == 0 or it == args.iters:
            ev = evaluate_mc_bank(actor, sim, rep, cam, eval_bank, device, cam_lag=3, noisy_cam=False)
            mins = (time.time() - t_start) / 60.0
            print(
                f"  [EVAL it {it:3d} {mins:5.1f}m] mean_succ={ev['mean_succ_pct']:.2f}% (best {best_score:.2f}%) "
                f"mean_surv={ev['mean_surv_pct']:.2f}% | "
                + " ".join(
                    f"{k}={v['succ_pct']:.0f}%({v['surv_pct']:.0f}%)"
                    + (f"[d={v['drop_succ_pct']:.0f}/s={v['stay_succ_pct']:.0f}]" if 'drop_succ_pct' in v else "")
                    for k, v in ev["by_cat"].items()
                ),
                flush=True,
            )
            save_ckpt(latest_path, it, ev)
            if it % 100 == 0 and it < args.iters:
                save_ckpt(out_dir / f"iter_{it:03d}.pt", it, ev)
            if ev["mean_succ_pct"] > best_score:
                best_score = ev["mean_succ_pct"]
                save_ckpt(best_path, it, ev)
                print(f"  -> NEW BEST saved: {best_path} ({best_score:.2f}%)", flush=True)
            metrics_f.write(json.dumps({"iter": it, "min": round(mins, 2), "eval": ev}) + "\n")
            metrics_f.flush()
            # Re-reset training envs cleanly after eval touched sim slots 0..M-1!
            reset_envs(all_ids, first=True)

    metrics_f.close()
    print(f"=== SVM_V4_MC_DONE best={best_score:.2f}% (from zeroshot {ev0['mean_succ_pct']:.2f}%) -> {best_path} ===", flush=True)


if __name__ == "__main__":
    main()
