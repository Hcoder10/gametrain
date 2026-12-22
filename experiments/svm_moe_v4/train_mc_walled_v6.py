"""RL Fine-Tuning of `SVM-LoopedMoE v4` on Strict Real-Constraint Minecraft Parkour (v5).

Trains 100% pure deployable causal vision (`UnifiedSVMActorV4.act_vision`, exact `best_actor.pt`
schema for `SVMV4BridgeAdapter` & `mc_bridge_survival.py`) on `SvmBoxSim24V3` (`real_g1_pd=True`,
`model.neq == 0`) with:
  - 60% strict constrained-parkour envs (6 categories, curriculum width `1.22B -> 1.10B -> 1.00B`)
  - 15% original MC-5 envs (retention of wide climbs, flat nav, vanishing floor)
  - 25% PHP-5 anchor envs (MSE anchor to frozen `ref_actor` `v4_looped_moe_s42/best_actor.pt`,
    preserving zero-forgetting PHP-5 parkour & smooth human-like aura)
  - Asymmetric privileged critic (discarded at deploy) with 0.36m 5x5 local hmap, cur/next waypoint,
    and active centerline lateral offset.
  - Exact unclipped Gaussian `log_prob(raw_act)`, cosine LR, critic warmup, and frozen normalizers.
  - Strict evaluation on frozen `width_scale=1.00` (`0.7323 m`) Constrained-6 bank (144 trials,
    `goal_r=0.38 m`, `hold_req=12` ticks) AND original frozen MC-5 bank (120 trials).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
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

from gameborn import spec as gspec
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
    MAX_BOXES_V4,
    MC_BLOCK_M,
    NUM_MC_CATS_V4,
    analytical_height_at_xy,
    build_mc_scenario_bank,
    critic_local_hmap5x5,
    goal_to_php_cmd_batch,
)
from experiments.svm_moe_v4.mc_constrained_v5 import (
    CONSTRAINED_CAT_NAMES_V5,
    MAX_WPS_V5,
    NUM_CONSTRAINED_CATS_V5,
    ConstrainedBankV5,
    build_constrained_bank_v5,
    goal_to_php_cmd_v5,
    point_to_segment_dist_xy,
)
from experiments.svm_moe_v4.train_mc_ppo_v4 import (
    HAZARD_DROP_TICK,
    evaluate_mc_bank,
    extract_robot_names,
    up_z_from_quat,
)
from experiments.svm_moe_v4.models_v4 import UnifiedSVMActorV4
from experiments.svm_moe_v4.mc_walled_v6 import (
    NUM_WALLED_CATS_V6,
    WALLED_CAT_NAMES_V6,
    build_walled_bank_v6,
)

wp.config.quiet = True

TOTAL_CATS = NUM_CONSTRAINED_CATS_V5 + NUM_MC_CATS_V4 + NUM_WALLED_CATS_V6  # 6 con + 5 mc5 + 4 walled = 15
WP_ADVANCE_R = 0.42


def build_critic_obs_v5(
    hist: torch.Tensor,
    cmd_oh: torch.Tensor,
    boxes: torch.Tensor,
    rpos: torch.Tensor,
    rquat: torch.Tensor,
    cur_wp: torch.Tensor,
    next_wp: torch.Tensor,
    lat_dist: torch.Tensor,
    hold_frac: torch.Tensor,
    cats: torch.Tensor,
    env_kind: torch.Tensor,  # 0=php, 1=mc5, 2=constrained
) -> torch.Tensor:
    B = hist.shape[0]
    ryaw = heading_of(rquat)
    c, s = torch.cos(ryaw), torch.sin(ryaw)

    def _loc(pt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = pt - rpos
        return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], pt[:, 2] - (rpos[:, 2] - 0.78)

    dx1, dy1, dz1 = _loc(cur_wp)
    dx2, dy2, dz2 = _loc(next_wp)
    dist1 = (cur_wp[:, :2] - rpos[:, :2]).norm(dim=-1)
    g_feat = torch.stack([
        dx1.clamp(-6.0, 6.0) / 3.0,
        dy1.clamp(-6.0, 6.0) / 3.0,
        dz1.clamp(-2.5, 2.5),
        dist1.clamp(0.0, 8.0) / 4.0,
        dx2.clamp(-6.0, 6.0) / 3.0,
        dy2.clamp(-6.0, 6.0) / 3.0,
        dz2.clamp(-2.5, 2.5),
        lat_dist.clamp(0.0, 2.0),
        hold_frac.clamp(0.0, 1.0),
    ], dim=-1)
    # 0.36m spacing (~0.5 MC block) resolves 1-block-wide edges & drops sharply for the critic!
    hmap = critic_local_hmap5x5(boxes, rpos, ryaw, step_m=0.36)
    cat_oh = F.one_hot(cats.clamp(0, TOTAL_CATS - 1), TOTAL_CATS).float()
    kind_oh = F.one_hot(env_kind.clamp(0, 3), 4).float()
    return torch.cat([hist[:, -2:].reshape(B, -1), cmd_oh, g_feat, hmap, cat_oh, kind_oh], dim=-1)


@torch.no_grad()
def evaluate_constrained_bank(
    actor: UnifiedSVMActorV4,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    bank: ConstrainedBankV5,
    device: torch.device,
    cam_lag: int = 3,
    noisy_cam: bool = False,
    seed_noise: int = 999,
    cat_names: tuple[str, ...] = CONSTRAINED_CAT_NAMES_V5,
    freeze_vault_cmd: bool = False,
) -> dict:
    """Evaluate `actor` on the frozen strict constrained-parkour bank (pure causal vision)."""
    was_train = actor.training
    actor.eval()
    M = int(bank.boxes.shape[0])
    assert M <= sim.nworld
    ids = torch.arange(M, device=device)
    boxes = bank.boxes.clone()
    sim.set_world_boxes(ids, boxes)
    sim.randomise_dr(ids, torch.ones(M, device=device), torch.ones(M, device=device))

    q0 = bank.qpos0.clone()
    sim.qpos[ids, :36] = q0
    sim.qvel[ids, :35] = 0.0
    sim.ctrl[ids, : sim.robot.nu] = q0[:, 7:36]
    with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
        mjw.kinematics(sim.m, sim.d)

    rpos, rquat, rlv, rav, qj, vj = [t[:M] for t in sim.get_state_parts()]
    aux, rstate = rep.represent(rpos, rquat, rlv, rav, qj, vj)
    prev_act = torch.zeros(M, sim.robot.nu, device=device)
    p0 = rep.proprio(rstate, prev_act, noisy=False)
    hist = p0[:, None, :].expand(M, actor.history_len, -1).clone()

    rng = torch.Generator(device=device).manual_seed(seed_noise)
    ep_noise = torch.rand((M, EPISODE_NOISE_DIM), generator=rng, device=device) * 2.0 - 1.0
    feed = LagSensorFeedV4(lag=(cam_lag, cam_lag))
    feed.begin(aux[:, None, :].expand(M, cam_lag + 1, -1), qj[:, None, :].expand(M, cam_lag + 1, -1), noise=ep_noise)
    emap = CausalDepthEgoMapV4(M, device=device) if actor.use_egomap else None
    if emap is not None:
        emap.reset(ids, aux[:, :2])

    eye_cmd = torch.eye(DIRECTION_DIM, device=device)
    wp_idx = torch.zeros(M, dtype=torch.long, device=device)
    prev_cmd_ev = torch.zeros(M, dtype=torch.long, device=device)
    hold_cnt = torch.zeros(M, dtype=torch.long, device=device)
    fall_streak = torch.zeros(M, dtype=torch.long, device=device)
    active = torch.ones(M, dtype=torch.bool, device=device)
    survived = torch.ones(M, dtype=torch.bool, device=device)
    succeeded = torch.zeros(M, dtype=torch.bool, device=device)
    cliff_fell = torch.zeros(M, dtype=torch.bool, device=device)
    final_goal = bank.wp_xyz[ids, bank.n_wps - 1]
    min_dxy = (final_goal[:, :2] - rpos[:, :2]).norm(dim=-1)
    max_lat = torch.zeros(M, device=device)
    max_T = int(bank.max_steps.max().item())
    full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)

    for step in range(max_T):
        if not bool(active.any()):
            break
        cur_wp = bank.wp_xyz[ids, wp_idx]
        is_last = wp_idx >= (bank.n_wps - 1)
        hz_pre = analytical_height_at_xy(boxes, rpos[:, None, :2], max_bot_z=rpos[:, 2] + 0.35)[:, 0]
        ryaw = heading_of(rquat)
        cmd_i = goal_to_php_cmd_v5(
            rpos[:, :2], hz_pre, ryaw, cur_wp, bank.des_speed, arrive_r=0.34, is_last_wp=is_last
        )
        if freeze_vault_cmd:
            up_e = up_z_from_quat(rquat)
            cmd_i = torch.where((up_e < 0.65) & ((prev_cmd_ev == 1) | (prev_cmd_ev == 6)), prev_cmd_ev, cmd_i)
            prev_cmd_ev = cmd_i
        cmd_oh = eye_cmd[cmd_i]

        aux_e, qj_e, ep_n = feed.read(fixed_lag=cam_lag)
        dep1, zm, ve, cpos_e, rdir_e = cam.render(
            aux_e, qj_e, boxes, episode_noise=ep_n if noisy_cam else None, noisy=noisy_cam
        )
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
        hz = analytical_height_at_xy(boxes, rpos[:, None, :2], max_bot_z=rpos[:, 2] + 0.35)[:, 0]
        up = up_z_from_quat(rquat)
        h_rel = rpos[:, 2] - hz

        is_low = (up < 0.12) | ((h_rel < 0.24) & (up < 0.42))
        fall_streak = torch.where(is_low, fall_streak + 1, torch.zeros_like(fall_streak))
        fallen = (fall_streak >= 16) | (up < -0.25)
        dropped_cliff = rpos[:, 2] < (bank.min_safe_z - 0.12)
        bad = fallen | dropped_cliff

        # Track lateral deviation on current segment
        prev_xy = torch.where(wp_idx[:, None] == 0, bank.start_xy, bank.wp_xyz[ids, (wp_idx - 1).clamp(min=0), :2])
        lat = point_to_segment_dist_xy(rpos[:, :2], prev_xy, cur_wp[:, :2])
        max_lat = torch.where(active & (~bad), torch.maximum(max_lat, lat), max_lat)

        # Advance intermediate waypoints (e.g. 90-deg L-turn corners)
        d_wp = (cur_wp[:, :2] - rpos[:, :2]).norm(dim=-1)
        adv = active & (~is_last) & (d_wp < WP_ADVANCE_R) & ((hz - cur_wp[:, 2]).abs() < 0.30)
        wp_idx = torch.where(adv, (wp_idx + 1).clamp(max=MAX_WPS_V5 - 1), wp_idx)

        d_fin = (final_goal[:, :2] - rpos[:, :2]).norm(dim=-1)
        min_dxy = torch.where(active, torch.minimum(min_dxy, d_fin), min_dxy)

        on_goal = (
            active & (~bad) & (wp_idx >= (bank.n_wps - 1))
            & (up > 0.72) & (h_rel > 0.46)
            & (d_fin < bank.goal_r) & ((hz - final_goal[:, 2]).abs() < 0.25)
        )
        hold_cnt = torch.where(on_goal, hold_cnt + 1, torch.zeros_like(hold_cnt))
        ok_now = active & (~bad) & (hold_cnt >= bank.hold_req)

        succeeded |= ok_now
        cliff_fell |= active & dropped_cliff
        survived &= ~(active & bad)
        done = bad | ok_now | (step + 1 >= bank.max_steps)
        active &= ~done

        prev_act.copy_(act)
        feed.advance(aux, qj)
        p_new = rep.proprio(rstate, prev_act, noisy=False)
        hist = torch.cat([hist[:, 1:], p_new[:, None, :]], dim=1)

    res: dict = {"by_cat": {}}
    succ_l, surv_l, cliff_l = [], [], []
    for ci, cname in enumerate(cat_names):
        cm = bank.cats == ci
        sc = float(succeeded[cm].float().mean().item() * 100.0)
        sv = float(survived[cm].float().mean().item() * 100.0)
        cf = float(cliff_fell[cm].float().mean().item() * 100.0)
        md = float(min_dxy[cm].mean().item())
        ml = float(max_lat[cm].mean().item())
        res["by_cat"][cname] = {
            "succ_pct": round(sc, 1),
            "surv_pct": round(sv, 1),
            "cliff_pct": round(cf, 1),
            "min_dxy": round(md, 2),
            "max_lat": round(ml, 2),
            "n": int(cm.sum().item()),
        }
        succ_l.append(sc)
        surv_l.append(sv)
        cliff_l.append(cf)
    res["mean_succ_pct"] = round(float(np.mean(succ_l)), 2)
    res["mean_surv_pct"] = round(float(np.mean(surv_l)), 2)
    res["mean_cliff_pct"] = round(float(np.mean(cliff_l)), 2)
    up_vals = [res["by_cat"][k]["succ_pct"] for k in res["by_cat"] if "stair_up" in k]
    if up_vals:
        res["up_mean_pct"] = round(float(np.mean(up_vals)), 2)
    if was_train:
        actor.train()
    return res


def _fmt_ev(ev: dict) -> str:
    return " ".join(
        f"{k.replace('c_', '').replace('_1blk', '')}={v['succ_pct']:.0f}%({v['surv_pct']:.0f}%)"
        for k, v in ev["by_cat"].items()
    )


def _fmt_mc5(ev: dict) -> str:
    return " ".join(f"{k.replace('mc_', '')[:6]}={v['succ_pct']:.0f}%" for k, v in ev["by_cat"].items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", default="checkpoints/gold_w6_svm_v4_mc_20261216/best_actor.pt")
    ap.add_argument("--ref-ckpt", default="experiments/svm_moe_v4/runs/v4_looped_moe_s42/best_actor.pt")
    ap.add_argument("--out-dir", default="/dev/shm/svm_v5_constrained/run_s42")
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--warmup-iters", type=int, default=14)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--lr-min", type=float, default=2.0e-6)
    ap.add_argument("--critic-lr", type=float, default=3.0e-4)
    ap.add_argument("--clip", type=float, default=0.18)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--init-std", type=float, default=0.16)
    ap.add_argument("--min-std", type=float, default=0.05)
    ap.add_argument("--max-std", type=float, default=0.24)
    ap.add_argument("--ent-coef", type=float, default=0.0004)
    ap.add_argument("--php-frac", type=float, default=0.25)
    ap.add_argument("--mc5-frac", type=float, default=0.10)
    ap.add_argument("--walled-frac", type=float, default=0.45)
    ap.add_argument("--walled-cat-weights", default="0.38,0.26,0.22,0.14")
    ap.add_argument("--up-move-w", type=float, default=0.05)
    ap.add_argument("--php-onpol-frac", type=float, default=0.50)
    ap.add_argument("--retain-php-w", type=float, default=20.0)
    ap.add_argument("--style-mc-w", type=float, default=0.04)
    ap.add_argument("--fall-pen", type=float, default=8.0)
    ap.add_argument("--lat-w", type=float, default=0.25)
    ap.add_argument("--easy-width", type=float, default=1.22)
    ap.add_argument("--med-width", type=float, default=1.10)
    ap.add_argument("--con-cat-weights", default="0.12,0.22,0.20,0.16,0.18,0.12")
    ap.add_argument("--lturn-drill", action="store_true", help="Spawn 50% of train L-turns near corner + dense pivot shaping")
    ap.add_argument("--focus-weak", action="store_true", help="Oversample slab stair-up, stepping stones, zigzag L-turns & full-wide stair-dn")
    ap.add_argument("--easy-gap", type=float, default=0.35)
    ap.add_argument("--med-gap", type=float, default=0.70)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--vram-frac", type=float, default=0.48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--revo2-hands", action="store_true", help="Match live Revo2 rigid hand geometry/inertia + REAL_CONTACT_PHYSICS (elliptic, impratio=5)")
    ap.add_argument("--nconmax", type=int, default=0)
    ap.add_argument("--njmax", type=int, default=0)
    ap.add_argument("--score-dn-w", type=float, default=0.0, help="Selection score weight on w_stair_dn_2w (taken from up_mean_pct)")
    ap.add_argument("--desc-upright-w", type=float, default=5.5, help="Per-step descent shaping gain when upright")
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
    sim = SvmBoxSim24V3(N, device="cuda:0", revo2_hands=args.revo2_hands, nconmax=(args.nconmax or None), njmax=(args.njmax or None))
    nu = sim.robot.nu
    assert not bool(sim.robot.model.eq_active0.any()), f"Zero-cheat check failed: active eq={sim.robot.model.eq_active0}"
    body_names, joint_names, _ = extract_robot_names(sim.robot.model, nu)
    fk = DiffFK(sim.robot.model, body_names, joint_names).to(device)
    cam = TorsoDepthCameraV4(body_names, fk).to(device)
    rep = GenCoordRep(nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(device)
    mg_dim = NUM_GOAL_FRAMES * (2 * nu + 9)

    actor, init_ck = load_v4_actor(args.init_ckpt, rep.proprio_dim, mg_dim, nu, device)
    ref_actor, _ = load_v4_actor(args.ref_ckpt, rep.proprio_dim, mg_dim, nu, device)
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    print(f"[svm_v5_con] init={args.init_ckpt} ref={args.ref_ckpt} arch={actor.arch} egomap={actor.use_egomap} nu={nu} neq={sim.robot.model.neq}", flush=True)

    # Freeze running normalizers & e_track so PHP-5 latent geometry cannot drift
    for mod in (actor.obs_norm, actor.motion_goal_norm, actor.e_track):
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)

    log_std = nn.Parameter(torch.full((nu,), math.log(args.init_std), device=device, dtype=torch.float32))
    critic_in = 2 * rep.proprio_dim + DIRECTION_DIM + 9 + 25 + TOTAL_CATS + 4
    critic = build_mlp(critic_in, (512, 512, 256), 1).to(device)

    actor_params = [p for p in actor.parameters() if p.requires_grad] + [log_std]
    opt_actor = torch.optim.AdamW(actor_params, lr=args.lr, weight_decay=1e-4, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-4, eps=1e-5)

    init_qpos_np = np.asarray(sim.robot.init_qpos[:36], dtype=np.float32)
    eval_con = build_constrained_bank_v5(init_qpos_np, num_per_cat=24, seed=20261218, device=device, width_scale=1.0, gap_scale=1.0, hard_tread_prob=0.30)
    eval_mc5 = build_mc_scenario_bank(init_qpos_np, num_per_cat=24, seed=20261216, device=device)
    eval_wal = build_walled_bank_v6(init_qpos_np, num_per_cat=24, seed=20261219, device=device, width1_scale=1.0, max_steps_cap=8, min_steps_2w=3, low_ceil_prob=0.50)

    ev_c0 = evaluate_constrained_bank(actor, sim, rep, cam, eval_con, device, cam_lag=3, noisy_cam=False)
    ev_cn0 = evaluate_constrained_bank(actor, sim, rep, cam, eval_con, device, cam_lag=3, noisy_cam=True)
    ev_m0 = evaluate_mc_bank(actor, sim, rep, cam, eval_mc5, device, cam_lag=3, noisy_cam=False)
    ev_w0 = evaluate_constrained_bank(actor, sim, rep, cam, eval_wal, device, cam_lag=3, noisy_cam=False, cat_names=WALLED_CAT_NAMES_V6)
    ev_wn0 = evaluate_constrained_bank(actor, sim, rep, cam, eval_wal, device, cam_lag=3, noisy_cam=True, cat_names=WALLED_CAT_NAMES_V6)
    print(f"[svm_v5_con] IT 0 CON-6 nom={ev_c0['mean_succ_pct']:.2f}% (surv={ev_c0['mean_surv_pct']:.1f}% cliff={ev_c0['mean_cliff_pct']:.1f}%) | {_fmt_ev(ev_c0)}", flush=True)
    print(f"[svm_v5_con] IT 0 CON-6 n3 ={ev_cn0['mean_succ_pct']:.2f}% (surv={ev_cn0['mean_surv_pct']:.1f}% cliff={ev_cn0['mean_cliff_pct']:.1f}%)", flush=True)
    print(f"[svm_v6_wal] IT 0 MC-5  nom={ev_m0['mean_succ_pct']:.2f}% (surv={ev_m0['mean_surv_pct']:.1f}%) | {_fmt_mc5(ev_m0)}", flush=True)
    print(f"[svm_v6_wal] IT 0 WAL-4 nom={ev_w0['mean_succ_pct']:.2f}% up={ev_w0.get('up_mean_pct',0):.2f}% (surv={ev_w0['mean_surv_pct']:.1f}%) | {_fmt_ev(ev_w0)}", flush=True)
    print(f"[svm_v6_wal] IT 0 WAL-4 n3 ={ev_wn0['mean_succ_pct']:.2f}% up={ev_wn0.get('up_mean_pct',0):.2f}% (surv={ev_wn0['mean_surv_pct']:.1f}%)", flush=True)
    if args.eval_only:
        (out_dir / "eval_baseline.json").write_text(json.dumps({"walled4_nom": ev_w0, "walled4_noisy": ev_wn0, "con6_nom": ev_c0, "con6_noisy": ev_cn0, "mc5_nom": ev_m0}, indent=2))
        return

    # 3 curriculum tiers for constrained parkour + original MC-5 retention bank + PHP-5 train clips
    tr_easy = build_constrained_bank_v5(init_qpos_np, num_per_cat=200, seed=501, device=device, width_scale=args.easy_width, gap_scale=args.easy_gap, hard_tread_prob=0.15)
    tr_med = build_constrained_bank_v5(init_qpos_np, num_per_cat=200, seed=502, device=device, width_scale=args.med_width, gap_scale=args.med_gap, hard_tread_prob=0.25)
    tr_str = build_constrained_bank_v5(init_qpos_np, num_per_cat=280, seed=503, device=device, width_scale=1.00, gap_scale=1.00, hard_tread_prob=0.35)
    tr_mc5 = build_mc_scenario_bank(init_qpos_np, num_per_cat=160, seed=101, device=device)
    tr_w_easy = build_walled_bank_v6(init_qpos_np, num_per_cat=240, seed=601, device=device, width1_scale=1.35, max_steps_cap=4, min_steps_2w=2, low_ceil_prob=0.15)
    tr_w_med = build_walled_bank_v6(init_qpos_np, num_per_cat=240, seed=602, device=device, width1_scale=1.15, max_steps_cap=6, min_steps_2w=3, low_ceil_prob=0.35)
    tr_w_str = build_walled_bank_v6(init_qpos_np, num_per_cat=320, seed=603, device=device, width1_scale=1.00, max_steps_cap=8, min_steps_2w=3, low_ceil_prob=0.50)
    ds_train = OfficialPHP5SplitDataset(ROOT, body_names, "train", device=device)
    print(f"[svm_v5_con] Banks ready: con(E/M/S)={tr_easy.boxes.shape[0]}/{tr_med.boxes.shape[0]}/{tr_str.boxes.shape[0]} mc5={tr_mc5.boxes.shape[0]} php={ds_train.num_clips}", flush=True)

    n_php = max(4, int(round(args.php_frac * N)))
    n_mc5 = max(4, int(round(args.mc5_frac * N)))
    n_wal = max(4, int(round(args.walled_frac * N)))
    n_con = N - n_php - n_mc5 - n_wal
    assert n_con >= 4, f"n_con={n_con}"
    print(f"[svm_v6_wal] Env split (N={N}): php={n_php} mc5={n_mc5} con6={n_con} walled4={n_wal}", flush=True)
    all_ids = torch.arange(N, device=device)
    env_kind = torch.full((N,), 2, dtype=torch.long, device=device)  # 2=con6, 3=walled4
    env_kind[:n_php] = 0
    env_kind[n_php : n_php + n_mc5] = 1
    env_kind[n_php + n_mc5 + n_con :] = 3
    is_php = env_kind == 0
    is_mc5 = env_kind == 1
    is_wal = env_kind == 3
    is_con = (env_kind == 2) | (env_kind == 3)  # both share waypoint/climb/hold shaping
    n_php_onpol = int(round(n_php * max(0.0, min(1.0, args.php_onpol_frac))))
    is_php_onpol = all_ids < n_php_onpol
    eye_cmd = torch.eye(DIRECTION_DIM, device=device)

    # Category weights for constrained envs (slightly boost hardest: stairs UP/DN, L-turn, tight climb)
    con_w_list = [float(x) for x in args.con_cat_weights.split(",")]
    assert len(con_w_list) == NUM_CONSTRAINED_CATS_V5
    con_cat_w = torch.tensor(con_w_list, device=device)
    def _bank_weights(bank: ConstrainedBankV5) -> torch.Tensor:
        w = con_cat_w[bank.cats].clone()
        if args.focus_weak:
            # First step delta & tread from box 0 -> box 1
            t0 = bank.boxes[:, 0, 2] + 0.5 * bank.boxes[:, 0, 9]
            t1 = bank.boxes[:, 1, 2] + 0.5 * bank.boxes[:, 1, 9]
            sh = (t1 - t0).abs()
            td = bank.boxes[:, 1, 7]
            is_slab_up = (bank.cats == 1) & (sh < 0.7 * MC_BLOCK_M)
            is_wide_dn = (bank.cats == 2) & (sh >= 0.7 * MC_BLOCK_M) & (td >= 1.2 * MC_BLOCK_M)
            is_zigzag = (bank.cats == 4) & (bank.n_wps >= 3)
            is_stones = (bank.cats == 5) & bank.has_gaps
            w[is_slab_up] *= 3.5
            w[is_wide_dn] *= 2.0
            w[is_zigzag] *= 2.0
            w[is_stones] *= 3.5
        w /= w.sum()
        return w

    w_easy = _bank_weights(tr_easy)
    w_med = _bank_weights(tr_med)
    w_str = _bank_weights(tr_str)
    mc5_cat_w = torch.tensor([0.12, 0.24, 0.24, 0.24, 0.16], device=device)
    wal_w_list = [float(x) for x in args.walled_cat_weights.split(",")]
    assert len(wal_w_list) == NUM_WALLED_CATS_V6
    wal_cat_w = torch.tensor(wal_w_list, device=device)
    ww_easy = wal_cat_w[tr_w_easy.cats]; ww_easy /= ww_easy.sum()
    ww_med = wal_cat_w[tr_w_med.cats]; ww_med /= ww_med.sum()
    ww_str = wal_cat_w[tr_w_str.cats]; ww_str /= ww_str.sum()
    w_mc5 = mc5_cat_w[tr_mc5.cats]; w_mc5 /= w_mc5.sum()

    # Active per-env buffers
    env_boxes = torch.zeros(N, MAX_BOXES_V4, 10, device=device)
    env_boxes[:, :, 2] = -1.0e4; env_boxes[:, :, 3] = 1.0; env_boxes[:, :, 7:10] = 0.2
    env_start_xy = torch.zeros(N, 2, device=device)
    env_start_z = torch.zeros(N, device=device)
    env_wps = torch.zeros(N, MAX_WPS_V5, 3, device=device)
    env_nwps = torch.ones(N, dtype=torch.long, device=device)
    env_wp_idx = torch.zeros(N, dtype=torch.long, device=device)
    env_min_z = torch.full((N,), -10.0, device=device)
    env_spd = torch.zeros(N, device=device)
    env_max_st = torch.full((N,), 300, dtype=torch.long, device=device)
    env_goal_r = torch.full((N,), 0.38, device=device)
    env_hold_req = torch.full((N,), 12, dtype=torch.long, device=device)
    env_hold_cnt = torch.zeros(N, dtype=torch.long, device=device)
    env_cat = torch.zeros(N, dtype=torch.long, device=device)  # 0..5 con, 6..10 mc5
    env_has_gaps = torch.zeros(N, dtype=torch.bool, device=device)
    env_haz_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    env_haz_drop = torch.zeros(N, dtype=torch.bool, device=device)
    env_step = torch.zeros(N, dtype=torch.long, device=device)
    env_php_cid = torch.zeros(N, dtype=torch.long, device=device)
    env_php_gf = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_dxy = torch.zeros(N, device=device)
    env_prev_hz = torch.zeros(N, device=device)
    env_max_hz = torch.zeros(N, device=device)
    env_min_hz = torch.zeros(N, device=device)
    env_peak_z = torch.zeros(N, device=device)
    env_fall_streak = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_cmd = torch.zeros(N, dtype=torch.long, device=device)

    prev_act = torch.zeros(N, nu, device=device)
    hist = torch.zeros(N, actor.history_len, rep.proprio_dim, device=device)
    feed = LagSensorFeedV4(lag=(3, 4))
    emap = CausalDepthEgoMapV4(N, device=device) if actor.use_egomap else None
    C_php, V_php = int(ds_train.num_clips), int(ds_train.num_variants)

    cur_prog = [0.0]

    def _fill_con_subset(sub_ids: torch.Tensor, bank: ConstrainedBankV5, w: torch.Tensor, cat_offset: int = 0, allow_lturn_drill: bool = True) -> None:
        K = sub_ids.numel()
        if K == 0:
            return
        si = torch.multinomial(w, K, replacement=True)
        env_boxes[sub_ids] = bank.boxes[si]
        env_start_xy[sub_ids] = bank.start_xy[si]
        env_start_z[sub_ids] = bank.start_z[si]
        env_wps[sub_ids] = bank.wp_xyz[si]
        env_nwps[sub_ids] = bank.n_wps[si]
        env_min_z[sub_ids] = bank.min_safe_z[si]
        env_spd[sub_ids] = bank.des_speed[si]
        env_max_st[sub_ids] = bank.max_steps[si]
        env_goal_r[sub_ids] = bank.goal_r[si]
        env_hold_req[sub_ids] = bank.hold_req[si]
        env_cat[sub_ids] = bank.cats[si] + cat_offset
        env_has_gaps[sub_ids] = bank.has_gaps[si]
        env_haz_idx[sub_ids] = -1
        env_haz_drop[sub_ids] = False
        qp = bank.qpos0[si].clone()
        if args.lturn_drill and allow_lturn_drill:
            # Spawn 55% of L-turn envs 0.50..1.05 m before the 90-deg corner for 4x more pivot reps (training only!)
            is_lt = (bank.cats[si] == 4) & (torch.rand(K, device=device) < 0.55)
            if bool(is_lt.any()):
                cx_c = bank.wp_xyz[si[is_lt], 0, 0]
                back = torch.empty(int(is_lt.sum().item()), device=device).uniform_(0.50, 1.05)
                qp[is_lt, 0] = (cx_c - back).clamp(min=0.0)
                env_start_xy[sub_ids[is_lt], 0] = qp[is_lt, 0]
        # Tiny jitter that won't spawn a foot off the 0.73m beam
        qp[:, 0:2] += (torch.rand(K, 2, device=device) * 2.0 - 1.0) * 0.025
        qp[:, 7:36] = (qp[:, 7:36] + torch.randn(K, nu, device=device) * 0.015).clamp(sim.lo, sim.hi)
        sim.qpos[sub_ids, :36] = qp
        sim.qvel[sub_ids, :35] = 0.0
        sim.ctrl[sub_ids, :nu] = qp[:, 7:36]

    def reset_envs(ids: torch.Tensor, first: bool = False) -> None:
        if ids.numel() == 0:
            return
        php_ids = ids[ids < n_php]
        mc5_ids = ids[(ids >= n_php) & (ids < n_php + n_mc5)]
        con_ids = ids[(ids >= n_php + n_mc5) & (ids < n_php + n_mc5 + n_con)]
        wal_ids = ids[ids >= n_php + n_mc5 + n_con]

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
            g_end = ds_train.qpos[ds_train.clip_ends[cids] - 1, :3]
            env_wps[php_ids] = g_end[:, None, :].expand(-1, MAX_WPS_V5, -1)
            env_nwps[php_ids] = 1
            env_min_z[php_ids] = -10.0
            env_spd[php_ids] = 1.0
            env_max_st[php_ids] = (ds_train.clip_ends[cids] - gfs).clamp(min=24, max=320)
            env_goal_r[php_ids] = 0.60
            env_hold_req[php_ids] = 1
            env_cat[php_ids] = 0
            env_has_gaps[php_ids] = False
            env_haz_idx[php_ids] = -1
            env_haz_drop[php_ids] = False
            qp = ds_train.qpos[gfs].clone()
            qv = ds_train.qvel[gfs].clone()
            qv[:, 3:6] = quat_apply_inverse(qp[:, 3:7], qv[:, 3:6])
            env_start_xy[php_ids] = qp[:, :2]
            env_start_z[php_ids] = qp[:, 2] - 0.78
            sim.qpos[php_ids, :36] = qp
            sim.qvel[php_ids, :35] = qv
            sim.ctrl[php_ids, :nu] = qp[:, 7:36]

        if mc5_ids.numel() > 0:
            K = mc5_ids.numel()
            si = torch.multinomial(w_mc5, K, replacement=True)
            env_boxes[mc5_ids] = tr_mc5.boxes[si]
            env_wps[mc5_ids] = tr_mc5.goal_xyz[si, None, :].expand(-1, MAX_WPS_V5, -1)
            env_nwps[mc5_ids] = 1
            env_min_z[mc5_ids] = -10.0
            env_spd[mc5_ids] = tr_mc5.des_speed[si]
            env_max_st[mc5_ids] = tr_mc5.max_steps[si]
            env_goal_r[mc5_ids] = 0.60
            env_hold_req[mc5_ids] = 1
            env_cat[mc5_ids] = NUM_CONSTRAINED_CATS_V5 + tr_mc5.cats[si]
            env_has_gaps[mc5_ids] = False
            env_haz_idx[mc5_ids] = tr_mc5.haz_idx[si]
            env_haz_drop[mc5_ids] = tr_mc5.haz_drop[si]
            qp = tr_mc5.qpos0[si].clone()
            qp[:, 0:2] += (torch.rand(K, 2, device=device) * 2.0 - 1.0) * 0.04
            qp[:, 7:36] = (qp[:, 7:36] + torch.randn(K, nu, device=device) * 0.02).clamp(sim.lo, sim.hi)
            env_start_xy[mc5_ids] = qp[:, :2]
            env_start_z[mc5_ids] = qp[:, 2] - 0.78
            sim.qpos[mc5_ids, :36] = qp
            sim.qvel[mc5_ids, :35] = 0.0
            sim.ctrl[mc5_ids, :nu] = qp[:, 7:36]

        if con_ids.numel() > 0:
            K = con_ids.numel()
            pr = cur_prog[0]
            if pr < 0.15:
                p_e, p_m = 0.50, 0.35
            elif pr < 0.45:
                p_e, p_m = 0.15, 0.35
            else:
                p_e, p_m = 0.00, 0.15
            u = torch.rand(K, device=device)
            _fill_con_subset(con_ids[u < p_e], tr_easy, w_easy)
            _fill_con_subset(con_ids[(u >= p_e) & (u < p_e + p_m)], tr_med, w_med)
            _fill_con_subset(con_ids[u >= p_e + p_m], tr_str, w_str)

        if wal_ids.numel() > 0:
            Kw = wal_ids.numel()
            pr = cur_prog[0]
            if pr < 0.12:
                pw_e, pw_m = 0.45, 0.35
            elif pr < 0.38:
                pw_e, pw_m = 0.15, 0.35
            else:
                pw_e, pw_m = 0.00, 0.15
            uw = torch.rand(Kw, device=device)
            off_w = NUM_CONSTRAINED_CATS_V5 + NUM_MC_CATS_V4
            _fill_con_subset(wal_ids[uw < pw_e], tr_w_easy, ww_easy, cat_offset=off_w, allow_lturn_drill=False)
            _fill_con_subset(wal_ids[(uw >= pw_e) & (uw < pw_e + pw_m)], tr_w_med, ww_med, cat_offset=off_w, allow_lturn_drill=False)
            _fill_con_subset(wal_ids[uw >= pw_e + pw_m], tr_w_str, ww_str, cat_offset=off_w, allow_lturn_drill=False)

        sim.set_world_boxes(ids, env_boxes[ids])
        fric = torch.empty(ids.numel(), device=device).uniform_(0.68, 1.32)
        strength = torch.empty(ids.numel(), device=device).uniform_(0.86, 1.14)
        sim.randomise_dr(ids, fric, strength)
        env_step[ids] = 0
        env_wp_idx[ids] = 0
        env_hold_cnt[ids] = 0
        env_fall_streak[ids] = 0
        env_prev_cmd[ids] = 0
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
        cur_w = env_wps[ids, 0]
        env_prev_dxy[ids] = (cur_w[:, :2] - rp[:, :2]).norm(dim=-1)
        hz_init = analytical_height_at_xy(env_boxes[ids], rp[:, None, :2], max_bot_z=rp[:, 2] + 0.35)[:, 0]
        env_prev_hz[ids] = hz_init
        env_max_hz[ids] = hz_init
        env_min_hz[ids] = hz_init
        env_peak_z[ids] = rp[:, 2]

    reset_envs(all_ids, first=True)

    # Pre-allocated float16 vision rollout buffers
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

    def _score(ev_c: dict, ev_m: dict, ev_w: dict) -> float:
        dn_pct = ev_w.get("by_cat", {}).get("w_stair_dn_2w", {}).get("succ_pct", 0.0)
        up_w = max(0.0, 0.50 - args.score_dn_w)
        return up_w * ev_w.get("up_mean_pct", ev_w["mean_succ_pct"]) + args.score_dn_w * dn_pct + 0.30 * ev_c["mean_succ_pct"] + 0.20 * ev_m["mean_succ_pct"]

    best_score = _score(ev_c0, ev_m0, ev_w0)
    best_con = ev_c0["mean_succ_pct"]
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

    save_ckpt(best_path, 0, {"con6_nom": ev_c0, "mc5_nom": ev_m0})
    metrics_f.write(json.dumps({"iter": 0, "min": 0.0, "con6_nom": ev_c0, "mc5_nom": ev_m0, "score": round(best_score, 2)}) + "\n")
    metrics_f.flush()

    for it in range(1, args.iters + 1):
        cur_prog[0] = it / max(1, args.iters)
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
        ep_s_con = ep_f_con = ep_t_con = 0
        ep_s_wal = ep_f_wal = ep_t_wal = 0
        ep_s_mc5 = ep_f_mc5 = ep_t_mc5 = 0

        with torch.no_grad():
            for t in range(H):
                drop_now = is_mc5 & (env_haz_idx >= 0) & env_haz_drop & (env_step == HAZARD_DROP_TICK)
                if bool(drop_now.any()):
                    d_ids = all_ids[drop_now]
                    env_boxes[d_ids, env_haz_idx[d_ids], 2] = -1.0e4
                    sim.set_world_boxes(d_ids, env_boxes[d_ids])
                    if emap is not None:
                        emap.reset(d_ids, sim.qpos[d_ids, :2])

                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                ryaw = heading_of(rquat)
                cur_wp = env_wps[all_ids, env_wp_idx]
                next_wp = env_wps[all_ids, (env_wp_idx + 1).clamp(max=MAX_WPS_V5 - 1)]
                is_last = env_wp_idx >= (env_nwps - 1)
                hz_pre = analytical_height_at_xy(env_boxes, rpos[:, None, :2], max_bot_z=rpos[:, 2] + 0.35)[:, 0]

                cmd_php = ds_train.vel_idx[env_php_gf.clamp(max=ds_train.total_frames - 1)]
                cmd_mc5 = goal_to_php_cmd_batch(rpos[:, :2], ryaw, cur_wp[:, :2], env_spd)
                cmd_con = goal_to_php_cmd_v5(rpos[:, :2], hz_pre, ryaw, cur_wp, env_spd, arrive_r=0.34, is_last_wp=is_last)
                cmd_i = torch.where(is_php, cmd_php, torch.where(is_mc5, cmd_mc5, cmd_con))
                env_prev_cmd = cmd_i
                cmd_oh = eye_cmd[cmd_i]

                aux_e, qj_e, ep_n = feed.read()
                dep1, zm, ve, cpos_e, rdir_e = cam.render(aux_e, qj_e, env_boxes, episode_noise=ep_n, noisy=True)
                if emap is not None:
                    emap.update(rpos, cpos_e, rdir_e, zm, ve, cam.ray_cos)
                    em5 = emap.query_ego(rpos, rquat)
                else:
                    em5 = None

                prev_xy = torch.where(env_wp_idx[:, None] == 0, env_start_xy, env_wps[all_ids, (env_wp_idx - 1).clamp(min=0), :2])
                lat_pre = torch.where(is_con, point_to_segment_dist_xy(rpos[:, :2], prev_xy, cur_wp[:, :2]), torch.zeros(N, device=device))
                hold_f = env_hold_cnt.float() / env_hold_req.float().clamp(min=1.0)
                cobs = build_critic_obs_v5(hist, cmd_oh, env_boxes, rpos, rquat, cur_wp, next_wp, lat_pre, hold_f, env_cat, env_kind)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean_a = actor.act_vision(hist, dep1, cmd_oh, em5).float()
                    ref_a = ref_actor.act_vision(hist, dep1, cmd_oh, em5).float()
                    val = critic(cobs).squeeze(-1).float()

                dist_a = torch.distributions.Normal(mean_a, std_now)
                raw_a = dist_a.sample()
                lp = dist_a.log_prob(raw_a).sum(dim=-1)
                exec_a = torch.where(is_php_onpol[:, None], mean_a, torch.where(is_php[:, None], ref_a, raw_a)).clamp(-4.0, 4.0)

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
                hz = analytical_height_at_xy(env_boxes, nrpos[:, None, :2], max_bot_z=nrpos[:, 2] + 0.35)[:, 0]
                up = up_z_from_quat(nrquat)
                h_rel = nrpos[:, 2] - hz
                dxy = (cur_wp[:, :2] - nrpos[:, :2]).norm(dim=-1)

                # Progress toward active waypoint (monotone max/min hz prevents step-edge oscillation farming)
                prog_xy = (env_prev_dxy - dxy).clamp(-0.10, 0.10)
                dhz_up = (hz - env_max_hz).clamp(0.0, 1.0)
                dhz_dn = (env_min_hz - hz).clamp(0.0, 1.0)
                want_climb = (cur_wp[:, 2] > env_max_hz + 0.12) & (dxy < 2.8)
                valid_up = want_climb & (dhz_up > 0.15) & (dhz_up < 0.95) & (hz <= cur_wp[:, 2] + 0.18)
                r_climb = torch.where(valid_up, torch.clamp(9.0 * dhz_up, min=4.8), torch.zeros_like(dxy))
                want_desc = is_con & (cur_wp[:, 2] < env_min_hz - 0.12)
                valid_dn = want_desc & (dhz_dn > 0.15) & (dhz_dn < 0.95) & (hz >= env_min_z - 0.05) & (hz >= cur_wp[:, 2] - 0.18)
                r_desc = torch.where(valid_dn & (up > 0.55), args.desc_upright_w * dhz_dn, torch.where(valid_dn, 2.5 * dhz_dn, torch.zeros_like(dxy)))

                new_peak = torch.maximum(env_peak_z, nrpos[:, 2])
                r_peak = torch.where(
                    (cur_wp[:, 2] > env_start_z + 0.15) & (dxy < 2.4) & (nrpos[:, 2] <= cur_wp[:, 2] + 0.90),
                    4.0 * (new_peak - env_peak_z).clamp(0.0, 0.18),
                    torch.zeros_like(dxy),
                )

                is_stand_tgt = env_spd < 0.18
                r_stand = torch.where(is_stand_tgt, torch.exp(-2.5 * nrlv[:, :2].norm(dim=-1)) * 0.25, torch.full_like(dxy, -0.035))
                r_rate = -0.007 * ((exec_a - prev_act) ** 2).mean(dim=-1)
                r_vel = -0.0003 * (nvj ** 2).mean(dim=-1)
                nryaw = heading_of(nrquat)
                g_yaw = torch.atan2(cur_wp[:, 1] - nrpos[:, 1], cur_wp[:, 0] - nrpos[:, 0])
                r_head = torch.where((~is_stand_tgt) & (dxy > 0.45) & (prog_xy > 0.003), 0.06 * torch.cos(g_yaw - nryaw), torch.zeros_like(dxy))
                if args.lturn_drill:
                    is_lt_env = is_con & (env_cat == 4)
                    # Non-positive corner-pivot shaping (cannot be farmed by standing still!)
                    in_turn = is_lt_env & (env_wp_idx >= 1) & (dxy > 0.40)
                    r_head = r_head + torch.where(in_turn, 0.16 * (torch.cos(g_yaw - nryaw) - 1.0), torch.zeros_like(dxy))
                    # Discourage sprinting >0.38 m/s straight into an un-turned 90-deg sheer-drop corner
                    pre_turn = is_lt_env & (~is_last) & (dxy < 0.90) & (dxy > 0.20)
                    r_head = r_head + torch.where(pre_turn, -0.06 * (nrlv[:, :2].norm(dim=-1) - 0.38).clamp(min=0.0), torch.zeros_like(dxy))

                # Constrained centerline discipline & off-ledge penalty (zero cliff cheating!)
                lat_now = point_to_segment_dist_xy(nrpos[:, :2], prev_xy, cur_wp[:, :2])
                r_lat = torch.where(is_con, -args.lat_w * ((lat_now - 0.12).clamp(min=0.0) ** 2) * 8.0, torch.zeros_like(dxy))
                off_ledge = is_con & (~env_has_gaps) & (hz < env_min_z - 0.35)
                r_ledge = torch.where(off_ledge, torch.full_like(dxy, -0.9), torch.zeros_like(dxy))

                # Original MC-5 cat 4 vanish-floor shaping
                is_c4 = is_mc5 & (env_cat == NUM_CONSTRAINED_CATS_V5 + 4)
                in_hole_x = is_c4 & env_haz_drop & (env_step > HAZARD_DROP_TICK) & (nrpos[:, 0] > 0.5 * MC_BLOCK_M) & (nrpos[:, 0] < 2.5 * MC_BLOCK_M)
                r_detour = torch.where(in_hole_x & (nrpos[:, 1].abs() > 0.42) & (hz > cur_wp[:, 2] - 0.2), torch.full_like(dxy, 0.14), torch.zeros_like(dxy))
                over_pit = is_c4 & (env_step > HAZARD_DROP_TICK) & (hz < cur_wp[:, 2] - 0.5)
                r_pit = torch.where(over_pit, torch.full_like(dxy, -2.5), torch.zeros_like(dxy))

                # Termination
                is_low = (up < 0.12) | ((h_rel < 0.24) & (up < 0.42))
                env_fall_streak = torch.where(is_low, env_fall_streak + 1, torch.zeros_like(env_fall_streak))
                fallen_mc = (env_fall_streak >= torch.where(is_con, 16, 20)) | (up < -0.25) | (is_mc5 & (hz < 0.05) & (nrpos[:, 2] < 0.16))
                cliff_drop = is_con & (nrpos[:, 2] < env_min_z - 0.12)
                pit_fall = is_c4 & (nrpos[:, 2] < cur_wp[:, 2] - 0.25)
                bad_mc = (~is_php) & (fallen_mc | cliff_drop | pit_fall)
                bad_php = is_php & ((up < 0.15) | (nrpos[:, 2] < 0.20))
                bad = bad_mc | bad_php

                # Waypoint advance on constrained L-turns / long beams
                adv = is_con & (~bad_mc) & (~is_last) & (dxy < WP_ADVANCE_R) & ((hz - cur_wp[:, 2]).abs() < 0.30)
                r_wp = torch.where(adv, torch.full_like(dxy, 5.0), torch.zeros_like(dxy))
                env_wp_idx = torch.where(adv, (env_wp_idx + 1).clamp(max=MAX_WPS_V5 - 1), env_wp_idx)
                new_cur_wp = env_wps[all_ids, env_wp_idx]
                new_dxy = torch.where(adv, (new_cur_wp[:, :2] - nrpos[:, :2]).norm(dim=-1), dxy)

                # Hold/braking check on final goal pad
                c4_ready = (~is_c4) | (env_step >= HAZARD_DROP_TICK + 15)
                on_goal = (
                    (~is_php) & (~bad_mc) & (env_wp_idx >= (env_nwps - 1))
                    & (up > 0.72) & (h_rel > 0.46)
                    & (new_dxy < env_goal_r) & ((hz - new_cur_wp[:, 2]).abs() < 0.25) & c4_ready
                )
                r_hold = torch.where(is_con & on_goal, 0.35 + 0.35 * torch.exp(-3.0 * nrlv[:, :2].norm(dim=-1)), torch.zeros_like(dxy))
                env_hold_cnt = torch.where(on_goal, env_hold_cnt + 1, torch.zeros_like(env_hold_cnt))
                succ_mc = (~is_php) & (~bad_mc) & (env_hold_cnt >= env_hold_req) & ((~is_stand_tgt) | (env_step >= 150))
                timeout = (env_step >= env_max_st) & (~bad) & (~succ_mc)

                spd_bonus = 3.5 * ((env_max_st - env_step).float() / env_max_st.float().clamp(min=1.0))
                f_pen = torch.where(is_con, torch.full_like(dxy, -args.fall_pen), torch.full_like(dxy, -2.5))
                r_up_move = torch.where(is_wal & (prog_xy > 0.002), args.up_move_w * up, torch.zeros_like(dxy))
                r_mc = (
                    4.2 * prog_xy + r_climb + r_desc + r_peak + r_stand + r_head + r_up_move
                    + r_rate + r_vel + r_lat + r_ledge + r_detour + r_pit + r_wp + r_hold
                    + torch.where(succ_mc, 24.0 + spd_bonus, torch.zeros_like(dxy))
                    + torch.where(bad_mc, f_pen, torch.zeros_like(dxy))
                )
                rew = torch.where(is_php, torch.zeros_like(r_mc), r_mc)

                done = bad | succ_mc | timeout
                buf_rew[t] = rew
                buf_done[t] = done.float()
                buf_timeout[t] = timeout.float()

                only_con = is_con & (~is_wal)
                ep_s_con += int((succ_mc & only_con).sum().item())
                ep_f_con += int((bad_mc & only_con).sum().item())
                ep_t_con += int(((bad_mc | succ_mc | timeout) & only_con).sum().item())
                ep_s_wal += int((succ_mc & is_wal).sum().item())
                ep_f_wal += int((bad_mc & is_wal).sum().item())
                ep_t_wal += int(((bad_mc | succ_mc | timeout) & is_wal).sum().item())
                ep_s_mc5 += int((succ_mc & is_mc5).sum().item())
                ep_f_mc5 += int((bad_mc & is_mc5).sum().item())
                ep_t_mc5 += int(((bad_mc | succ_mc | timeout) & is_mc5).sum().item())

                env_prev_dxy = new_dxy
                env_prev_hz = hz
                env_max_hz = torch.where(adv, hz, torch.where(valid_up, hz, env_max_hz))
                env_min_hz = torch.where(adv, hz, torch.where(valid_dn, hz, env_min_hz))
                env_peak_z = torch.where(adv, nrpos[:, 2], new_peak)
                prev_act.copy_(exec_a)
                feed.advance(naux, nqj)
                p_new = rep.proprio(nrs, prev_act, noisy=True)
                hist = torch.cat([hist[:, 1:], p_new[:, None, :]], dim=1)

                if bool(done.any()):
                    reset_envs(all_ids[done], first=False)

            # Bootstrap value
            rpos_b, rquat_b = sim.qpos[:, :3], sim.qpos[:, 3:7]
            ryaw_b = heading_of(rquat_b)
            cur_wb = env_wps[all_ids, env_wp_idx]
            nxt_wb = env_wps[all_ids, (env_wp_idx + 1).clamp(max=MAX_WPS_V5 - 1)]
            hz_b = analytical_height_at_xy(env_boxes, rpos_b[:, None, :2], max_bot_z=rpos_b[:, 2] + 0.35)[:, 0]
            cmd_b = eye_cmd[torch.where(
                is_php,
                ds_train.vel_idx[env_php_gf.clamp(max=ds_train.total_frames - 1)],
                torch.where(
                    is_mc5,
                    goal_to_php_cmd_batch(rpos_b[:, :2], ryaw_b, cur_wb[:, :2], env_spd),
                    goal_to_php_cmd_v5(rpos_b[:, :2], hz_b, ryaw_b, cur_wb, env_spd, arrive_r=0.34, is_last_wp=(env_wp_idx >= env_nwps - 1)),
                ),
            )]
            prev_xyb = torch.where(env_wp_idx[:, None] == 0, env_start_xy, env_wps[all_ids, (env_wp_idx - 1).clamp(min=0), :2])
            lat_b = torch.where(is_con, point_to_segment_dist_xy(rpos_b[:, :2], prev_xyb, cur_wb[:, :2]), torch.zeros(N, device=device))
            hf_b = env_hold_cnt.float() / env_hold_req.float().clamp(min=1.0)
            cobs_b = build_critic_obs_v5(hist, cmd_b, env_boxes, rpos_b, rquat_b, cur_wb, nxt_wb, lat_b, hf_b, env_cat, env_kind)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                next_val = critic(cobs_b).squeeze(-1).float()

            # GAE with timeout bootstrapping
            adv_buf = torch.zeros((H, N), dtype=torch.float32, device=device)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in range(H - 1, -1, -1):
                nv = next_val if t == H - 1 else buf_val[t + 1]
                nt = 1.0 - buf_done[t] * (1.0 - buf_timeout[t])
                delta = buf_rew[t] + args.gamma * nv * nt - buf_val[t]
                last_gae = delta + args.gamma * args.lam * (1.0 - buf_done[t]) * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + buf_val

        # Flatten & normalize MC advantages
        T_all = H * N
        f_hist = buf_hist.reshape(T_all, actor.history_len, rep.proprio_dim)
        f_dep = buf_dep.reshape(T_all, 1, DEPTH_H, DEPTH_W)
        f_em = buf_em.reshape(T_all, 5, MAP_SIDE, MAP_SIDE) if buf_em is not None else None
        f_cmd = buf_cmd.reshape(T_all, DIRECTION_DIM)
        f_cobs = buf_cobs.reshape(T_all, critic_in)
        f_act = buf_act.reshape(T_all, nu)
        f_ref = buf_ref.reshape(T_all, nu)
        f_logp = buf_logp.reshape(T_all)
        f_adv = adv_buf.reshape(T_all)
        f_ret = ret_buf.reshape(T_all)
        f_php = buf_php.reshape(T_all)
        f_mc = ~f_php
        if bool(f_mc.any()):
            am = f_adv[f_mc].mean()
            as_ = f_adv[f_mc].std().clamp(min=1e-6)
            f_adv = torch.where(f_mc, (f_adv - am) / as_, torch.zeros_like(f_adv))

        mb = T_all // args.minibatches
        critic.train()
        actor.train()
        for mod in (actor.obs_norm, actor.motion_goal_norm, actor.e_track):
            mod.eval()
        vf_sum = pg_sum = kl_sum = php_mse_sum = mc_mse_sum = 0.0
        n_upd = 0
        for _ in range(args.epochs):
            perm = torch.randperm(T_all, device=device)
            for k in range(args.minibatches):
                idx = perm[k * mb : (k + 1) * mb]
                m_php = f_php[idx]
                m_mc = f_mc[idx]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_pred = critic(f_cobs[idx].float()).squeeze(-1).float()
                vf_loss = F.mse_loss(v_pred[m_mc], f_ret[idx][m_mc]) if bool(m_mc.any()) else torch.zeros((), device=device)
                opt_critic.zero_grad(set_to_none=True)
                vf_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_critic.step()
                vf_sum += float(vf_loss.item())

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

                    lb = 0.005 * actor.motor.last_lb_loss if (hasattr(actor.motor, "last_lb_loss") and actor.motor.last_lb_loss is not None) else torch.zeros((), device=device)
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
            sc = 100.0 * ep_s_con / max(1, ep_t_con)
            fc = 100.0 * ep_f_con / max(1, ep_t_con)
            sm = 100.0 * ep_s_mc5 / max(1, ep_t_mc5)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"V6-WAL it {it:3d}/{args.iters} {mins:5.1f}m lr={a_lr:.1e} std={float(log_std.detach().exp().mean()):.2f} "
                f"rew={float(buf_rew[:, n_php + n_mc5:].mean()):+.3f} vf={vf_sum/n_upd:.2f} kl={kl_sum/max(1,n_upd):.4f} "
                f"php={php_mse_sum/max(1,n_upd):.4f} mc={mc_mse_sum/max(1,n_upd):.4f} "
                f"wal({100.0*ep_s_wal/max(1,ep_t_wal):.0f}%/{100.0*ep_f_wal/max(1,ep_t_wal):.0f}% n={ep_t_wal}) con({sc:.0f}%/{fc:.0f}%) mc5({sm:.0f}%) vram={vram_gb:.1f}G",
                flush=True,
            )

        if it % args.eval_every == 0 or it == args.iters:
            ev_c = evaluate_constrained_bank(actor, sim, rep, cam, eval_con, device, cam_lag=3, noisy_cam=False)
            ev_m = evaluate_mc_bank(actor, sim, rep, cam, eval_mc5, device, cam_lag=3, noisy_cam=False)
            ev_w = evaluate_constrained_bank(actor, sim, rep, cam, eval_wal, device, cam_lag=3, noisy_cam=False, cat_names=WALLED_CAT_NAMES_V6)
            sc_now = _score(ev_c, ev_m, ev_w)
            mins = (time.time() - t_start) / 60.0
            print(
                f"  [EVAL it {it:3d} {mins:5.1f}m] score={sc_now:.2f} (best {best_score:.2f}) | "
                f"CON-6={ev_c['mean_succ_pct']:.2f}% (surv={ev_c['mean_surv_pct']:.1f}% cliff={ev_c['mean_cliff_pct']:.1f}%) | {_fmt_ev(ev_c)}",
                flush=True,
            )
            print(
                f"                    WAL-4={ev_w['mean_succ_pct']:.2f}% up={ev_w.get('up_mean_pct',0):.2f}% (surv={ev_w['mean_surv_pct']:.1f}%) | {_fmt_ev(ev_w)}",
                flush=True,
            )
            print(
                f"                    MC-5 ={ev_m['mean_succ_pct']:.2f}% (surv={ev_m['mean_surv_pct']:.1f}%) | {_fmt_mc5(ev_m)}",
                flush=True,
            )
            save_ckpt(latest_path, it, {"walled4_nom": ev_w, "con6_nom": ev_c, "mc5_nom": ev_m, "score": sc_now})
            if it % 100 == 0 and it < args.iters:
                save_ckpt(out_dir / f"iter_{it:03d}.pt", it, {"walled4_nom": ev_w, "con6_nom": ev_c, "mc5_nom": ev_m, "score": sc_now})
            if sc_now > best_score:
                best_score = sc_now
                save_ckpt(best_path, it, {"walled4_nom": ev_w, "con6_nom": ev_c, "mc5_nom": ev_m, "score": sc_now})
                print(f"  -> NEW BEST saved: {best_path} (score={best_score:.2f})", flush=True)
            if ev_c["mean_succ_pct"] > best_con:
                best_con = ev_c["mean_succ_pct"]
                save_ckpt(out_dir / "best_con_actor.pt", it, {"walled4_nom": ev_w, "con6_nom": ev_c, "mc5_nom": ev_m, "score": sc_now})
            metrics_f.write(json.dumps({"iter": it, "min": round(mins, 2), "walled4_nom": ev_w, "con6_nom": ev_c, "mc5_nom": ev_m, "score": round(sc_now, 2)}) + "\n")
            metrics_f.flush()
            reset_envs(all_ids, first=True)

    metrics_f.close()
    print(f"=== SVM_V6_WAL_DONE best_score={best_score:.2f} best_con={best_con:.2f}% -> {best_path} ===", flush=True)


if __name__ == "__main__":
    main()
