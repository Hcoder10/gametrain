"""Paired Head-to-Head Parkour Benchmark & Synchronized Side-by-Side Video Recorder:
    Normal SuperVisualMimic (`svm_baseline`) vs `SVM-LoopedMoE v4` (`looped_moe_v4`).

Evaluates BOTH policies on IDENTICAL solid-physics `SvmBoxSim24V3` (real_g1_pd=True, 0.000 N assist)
over the strict 30 held-out PHP-5 clips x variants 8 & 9 = 60 episodes per mode (120 primary episodes!):
  1. Primary Official Benchmark (`crossed_all_on_feet`, clock + commander + 30-clip cluster bootstrap 95% CI)
  2. Official Vision Dependence Gate (`hide_boxes`) & Tracker Ceiling (`track`)
  3. Comprehensive OOD Parkour & Real-G1 Stress Suite (paired identical episodes & perturbations!):
       - box_shift: -0.25m, -0.15m, +0.15m, +0.25m
       - box_height_scale: 0.85x, 1.10x
       - camera_lag: 4 (ID boundary), 6, 8 ticks
       - depth_blackout: 10 consecutive ticks during obstacle approach!
       - action_lag: 1 tick (20ms), 2 ticks (40ms)
       - lateral_push: +/-0.50 m/s impulses
       - combined_irl_stress: push + strength 0.85 + friction 0.60 + noisy depth
  4. Optional Synchronized 2-Panel Side-by-Side MP4 + Contact Sheet Renderer (`Normal_SVM | SVM_LoopedMoE_v4`)
     with live depth-inset overlay (using MUJOCO_GL=egl headless CPU/EGL renderer, zero sim cheats!).
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw

from experiments.supervisualmimic.kinematics import DiffFK, quat_apply_inverse
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v4.camera_v4 import (
    CausalDepthEgoMapV4,
    DEPTH_H,
    DEPTH_W,
    LagSensorFeedV4,
    MAP_SIDE,
    TorsoDepthCameraV4,
)
from experiments.svm_moe_v4.dataset_v4 import (
    Crossings,
    DIRECTION_DIM,
    OfficialCommander,
    OfficialPHP5SplitDataset,
    displace_boxes,
    find_obstacles,
    heading_of,
)
from experiments.svm_moe_v4.models_v4 import UnifiedSVMActorV4

wp.config.quiet = True


def load_v4_actor(ckpt_path: str, proprio_dim: int, mg_dim: int, nu: int, device: torch.device) -> tuple[UnifiedSVMActorV4, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    cargs = ck.get("args", {})
    actor = UnifiedSVMActorV4(
        arch=arch,
        proprio_dim=proprio_dim,
        history_len=int(cargs.get("history_len", 10)),
        motion_goal_dim=mg_dim,
        depth_shape=(DEPTH_H, DEPTH_W),
        cmd_dim=DIRECTION_DIM,
        action_dim=nu,
        latent_dim=int(cargs.get("latent_dim", 64)),
        hidden_dims=(2048, 1024, 512, 256),
        latent_bc_weight=float(cargs.get("latent_bc_w", 0.1)),
        map_side=MAP_SIDE,
        moe_width=int(cargs.get("moe_width", 768)),
        moe_experts=int(cargs.get("moe_experts", 4)),
        moe_expert_dim=int(cargs.get("moe_expert_dim", 192)),
        moe_loops=int(cargs.get("moe_loops", 2)),
    ).to(device)
    actor.load_state_dict(ck["actor"], strict=True)
    actor.eval()
    return actor, ck


@torch.no_grad()
def run_condition(
    actor: UnifiedSVMActorV4,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    ds_test: OfficialPHP5SplitDataset,
    device: torch.device,
    mode: str = "clock",  # clock | commander | track | hide_boxes
    box_shift: float = 0.0,
    box_height_scale: float = 1.0,
    cam_lag: int = 3,
    action_lag: int = 0,
    blackout_ticks: int = 0,
    push_speed: float = 0.0,
    fric: float = 1.0,
    strength: float = 1.0,
    noisy_cam: bool = False,
    seed: int = 1234,
) -> dict:
    """Run all 30 held-out clips x 2 unseen variants (60 episodes) under an exact paired perturbation schedule."""
    rng = torch.Generator(device=device).manual_seed(seed)
    C = ds_test.num_clips
    V = ds_test.num_variants
    M = C * V  # 60 episodes
    ids = torch.arange(M, device=device)
    cids = torch.arange(C, device=device).repeat_interleave(V)
    vids = torch.arange(V, device=device).repeat(C)

    terrains = ds_test.terrains
    if box_shift != 0.0 or box_height_scale != 1.0:
        terrains = displace_boxes(terrains, ds_test.qpos[:, :3], ds_test.clip_starts, ds_test.clip_ends, box_shift, box_height_scale)
    boxes = terrains[cids, vids]

    lengths = ds_test.clip_lens[cids]
    starts = ds_test.clip_starts[cids]
    max_len = int(lengths.max().item())

    t_grid = torch.arange(max_len, device=device)[None, :]
    f_idx = torch.minimum(starts[:, None] + t_grid, ds_test.clip_ends[cids, None] - 1)
    ref_path = ds_test.qpos[f_idx, 0:2]
    ref_head = heading_of(ds_test.qpos[f_idx, 3:7])
    ref_cmd_idx = ds_test.vel_idx[f_idx]
    obstacles = find_obstacles(ref_path, lengths, boxes, gap=25)
    crossings = Crossings(obstacles, boxes, beyond=0.5)

    commander = OfficialCommander(device=device, step_dt=0.02) if mode == "commander" else None
    if commander is not None:
        commander.reset(ref_path, ref_head, ref_cmd_idx, lengths, obstacles)
        max_steps = int(math.ceil(max_len * commander.cfg.time_limit))
    else:
        max_steps = max_len

    # Schedule blackout right before first obstacle entry (0.5s before obstacle.first!)
    blackout_start = (obstacles.first[:, 0] - 25).clamp(min=20)
    blackout_end = blackout_start + blackout_ticks

    # Deterministic paired push schedule per step & episode!
    push_steps = torch.zeros((max_steps, M), dtype=torch.bool, device=device)
    push_vel = torch.zeros((max_steps, M, 2), device=device)
    if push_speed > 0.0:
        # Apply paired impulses every 100 steps starting at step 60
        for s_t in range(60, max_steps, 100):
            push_steps[s_t] = True
            push_vel[s_t] = (torch.rand((M, 2), generator=rng, device=device) * 2.0 - 1.0) * push_speed

    sim.set_world_boxes(ids, boxes)
    sim.randomise_dr(ids, torch.full((M,), fric, device=device), torch.full((M,), strength, device=device))
    q0 = ds_test.qpos[starts].clone()
    v0 = ds_test.qvel[starts].clone()
    v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
    sim.qpos[ids, :36] = q0
    sim.qvel[ids, :35] = v0
    sim.ctrl[ids, : sim.robot.nu] = q0[:, 7:36]
    with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
        mjw.kinematics(sim.m, sim.d)

    rpos0, rquat0, rlv0, rav0, qj0, vj0 = sim.get_state_parts()
    aux0, rep0 = rep.represent(rpos0[:M], rquat0[:M], rlv0[:M], rav0[:M], qj0[:M], vj0[:M])
    prev_act = torch.zeros(M, sim.robot.nu, device=device)
    p0 = rep.proprio(rep0, prev_act, noisy=False)
    hist = p0[:, None, :].expand(M, actor.history_len, -1).clone()

    # Paired episode camera noise
    ep_noise = torch.rand((M, 7), generator=rng, device=device) * 2.0 - 1.0
    feed = LagSensorFeedV4(lag=(cam_lag, cam_lag))
    feed.begin(aux0[:, None, :].expand(M, cam_lag + 1, -1), qj0[:M, None, :].expand(M, cam_lag + 1, -1), noise=ep_noise)
    emap = CausalDepthEgoMapV4(M, device=device) if actor.use_egomap else None
    if emap is not None:
        emap.reset(ids, aux0[:, :2])

    act_fifo = [torch.zeros(M, sim.robot.nu, device=device) for _ in range(max(1, action_lag + 1))]
    eye_cmd = torch.eye(DIRECTION_DIM, device=device)
    active = torch.ones(M, dtype=torch.bool, device=device)
    lost_end = torch.zeros(M, dtype=torch.bool, device=device)
    ret_sum = torch.zeros(M, device=device)
    full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)

    for step in range(max_steps):
        if not bool(active.any()):
            break
        rpos_a, rquat_a, rlv_a, rav_a, qj_a, vj_a = sim.get_state_parts()
        rpos, rquat, rlv, rav, qj, vj = rpos_a[:M], rquat_a[:M], rlv_a[:M], rav_a[:M], qj_a[:M], vj_a[:M]
        aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)

        if commander is not None:
            ref_lf, cmd_i = commander(rpos[:, :2], heading_of(rquat))
            cmd_oh = eye_cmd[cmd_i]
            ref_gf = torch.minimum(starts + ref_lf, ds_test.clip_ends[cids] - 1)
            done_route = ref_lf >= (lengths - 1)
        else:
            ref_lf = torch.minimum(torch.full((M,), step, dtype=torch.long, device=device), lengths - 1)
            ref_gf = starts + ref_lf
            cmd_oh = ds_test.vel_cmd[ref_gf]
            done_route = step >= (lengths - 1)

        if mode == "track":
            mg = ds_test.motion_goal(aux, cids, ref_gf)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_track(hist, mg).float().clamp(-4.0, 4.0)
        else:
            aux_e, qj_e, ep_n = feed.read(fixed_lag=cam_lag)
            dep1, zm, ve, cpos_e, rdir_e = cam.render(
                aux_e, qj_e, boxes, episode_noise=ep_n if noisy_cam else None,
                noisy=noisy_cam, hide_boxes=(mode == "hide_boxes"),
            )
            if blackout_ticks > 0:
                bo = (step >= blackout_start) & (step < blackout_end)
                if bool(bo.any()):
                    dep1 = torch.where(bo[:, None, None, None], torch.full_like(dep1, 0.5), dep1)
                    ve = torch.where(bo[:, None], torch.zeros_like(ve), ve)
            if emap is not None:
                emap.update(rpos, cpos_e, rdir_e, zm, ve, cam.ray_cos)
                em5 = emap.query_ego(rpos, rquat)
            else:
                em5 = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_vision(hist, dep1, cmd_oh, em5).float().clamp(-4.0, 4.0)

        act_fifo.append(act)
        applied = act_fifo.pop(0) if action_lag > 0 else act
        full_act[:M] = applied
        sim.step(full_act)

        if push_speed > 0.0 and bool(push_steps[step].any()):
            pm = push_steps[step]
            sim.qvel[ids[pm], 0:2] += push_vel[step, pm]

        nrpos_a, nrquat_a, nrlv_a, nrav_a, nqj_a, nvj_a = sim.get_state_parts()
        nrpos, nrquat, nrlv, nrav, nqj, nvj = nrpos_a[:M], nrquat_a[:M], nrlv_a[:M], nrav_a[:M], nqj_a[:M], nvj_a[:M]
        naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
        crossings.update(nrpos[:, :2], active)

        next_gf = torch.minimum(ref_gf + 1, ds_test.clip_ends[cids] - 1)
        rew = rep.tracking_reward(
            naux, nrep, act, prev_act,
            ds_test.body_pos[next_gf], ds_test.body_quat[next_gf], ds_test.body_lv[next_gf], ds_test.body_av[next_gf],
        ).reshape(M)
        ret_sum += rew * active.float()

        ref_p0 = ds_test.body_pos[next_gf, 0]
        ref_q0 = ds_test.body_quat[next_gf, 0]
        h_bad = (ref_p0[:, 2] - nrpos[:, 2]).abs() > 0.25
        ref_gz = 2.0 * (ref_q0[:, 1:3] ** 2).sum(dim=-1) - 1.0
        root_gz = 2.0 * (nrquat[:, 1:3] ** 2).sum(dim=-1) - 1.0
        tilt_bad = (ref_gz - root_gz).abs() > 0.80
        fail_now = h_bad | tilt_bad
        finishing = active & (done_route | (step == max_steps - 1))
        if mode == "track":
            lost_end |= active & fail_now
            active = active & (~fail_now) & (~done_route)
        else:
            lost_end = torch.where(finishing, fail_now, lost_end)
            active = active & (~finishing)

        prev_act.copy_(act)
        feed.advance(naux, nqj)
        p_new = rep.proprio(nrep, prev_act, noisy=False)
        hist[:, :-1].copy_(hist[:, 1:].clone())
        hist[:, -1].copy_(p_new)

    has_obs = crossings.count > 0
    cof = has_obs & (crossings.crossed == crossings.count) & (~lost_end)
    per_ep = cof.cpu().numpy().astype(np.int32)
    has_obs_np = has_obs.cpu().numpy().astype(np.int32)
    cats_np = ds_test.clip_cats[cids].cpu().numpy()

    by_cat = {}
    for ci, cname in enumerate(["locomotion", "low_step", "high_step", "low_climb", "high_climb"]):
        m_c = (cats_np == ci) & (has_obs_np == 1)
        if m_c.sum() > 0:
            by_cat[cname] = f"{int(per_ep[m_c].sum())}/{int(m_c.sum())} ({100.0*per_ep[m_c].mean():.1f}%)"

    n_obs = int(has_obs_np.sum())
    n_cof = int(per_ep.sum())
    return {
        "obs_episodes": n_obs,
        "crossed_all_on_feet": n_cof,
        "pct": round(100.0 * n_cof / max(1, n_obs), 2),
        "all_on_feet_pct": round(100.0 * float((~lost_end).float().mean().item()), 2),
        "mean_ret": round(float(ret_sum.mean().item()), 2),
        "by_cat": by_cat,
        "per_ep_cof": per_ep.tolist(),
        "per_ep_has_obs": has_obs_np.tolist(),
    }


def cluster_bootstrap_ci(base_eps: np.ndarray, v4_eps: np.ndarray, has_obs: np.ndarray, n_clips: int = 30, n_boot: int = 5000, seed: int = 0):
    """30-clip cluster bootstrap 95% CI on paired `crossed_all_on_feet` success rate difference (pp)."""
    rng = np.random.default_rng(seed)
    # Reshape (K_modes, 30, 2) -> per-clip obstacle counts & wins
    b_c = base_eps.reshape(-1, n_clips, 2)
    v_c = v4_eps.reshape(-1, n_clips, 2)
    h_c = has_obs.reshape(-1, n_clips, 2)
    obs_clips = np.where(h_c.sum(axis=(0, 2)) > 0)[0]
    b_clip = b_c[:, obs_clips, :].sum(axis=(0, 2))
    v_clip = v_c[:, obs_clips, :].sum(axis=(0, 2))
    n_clip = h_c[:, obs_clips, :].sum(axis=(0, 2))
    diff_obs = 100.0 * (v_clip.sum() - b_clip.sum()) / max(1, n_clip.sum())
    boots = []
    m = len(obs_clips)
    for _ in range(n_boot):
        idx = rng.integers(0, m, size=m)
        boots.append(100.0 * (v_clip[idx].sum() - b_clip[idx].sum()) / max(1, n_clip[idx].sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    v4_only = int(((v4_eps == 1) & (base_eps == 0) & (has_obs == 1)).sum())
    base_only = int(((v4_eps == 0) & (base_eps == 1) & (has_obs == 1)).sum())
    return {
        "diff_pp": round(float(diff_obs), 2),
        "ci95_lo_pp": round(float(lo), 2),
        "ci95_hi_pp": round(float(hi), 2),
        "v4_only_wins": v4_only,
        "base_only_wins": base_only,
        "n_obs_clusters": int(m),
    }


def render_side_by_side_clip(
    actor_base: UnifiedSVMActorV4,
    actor_v4: UnifiedSVMActorV4,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    ds_test: OfficialPHP5SplitDataset,
    clip_idx: int,
    var_idx: int,
    out_mp4: Path,
    device: torch.device,
    title: str = "",
    box_shift: float = 0.0,
    box_height_scale: float = 1.0,
    cam_lag: int = 3,
    blackout_ticks: int = 0,
):
    """Render synchronized 2-panel side-by-side MP4 (`Normal SVM | SVM-LoopedMoE v4`) + 15+ FPS contact sheet!"""
    terrains = ds_test.terrains
    if box_shift != 0.0 or box_height_scale != 1.0:
        terrains = displace_boxes(terrains, ds_test.qpos[:, :3], ds_test.clip_starts, ds_test.clip_ends, box_shift, box_height_scale)
    boxes1 = terrains[clip_idx, var_idx].unsqueeze(0)  # (1, 24, 10)
    s = int(ds_test.clip_starts[clip_idx].item())
    e = int(ds_test.clip_ends[clip_idx].item())
    T = e - s
    boxes_np = boxes1[0].cpu().numpy()

    def _rollout_qpos(actor: UnifiedSVMActorV4):
        ids = torch.tensor([0], dtype=torch.long, device=device)
        sim.set_world_boxes(ids, boxes1)
        sim.randomise_dr(ids, torch.ones(1, device=device), torch.ones(1, device=device))
        q0 = ds_test.qpos[s : s + 1].clone()
        v0 = ds_test.qvel[s : s + 1].clone()
        v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
        sim.qpos[0, :36] = q0[0]
        sim.qvel[0, :35] = v0[0]
        sim.ctrl[0, : sim.robot.nu] = q0[0, 7:36]
        with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            mjw.kinematics(sim.m, sim.d)

        rpos0, rquat0, rlv0, rav0, qj0, vj0 = sim.get_state_parts()
        aux0, rep0 = rep.represent(rpos0[:1], rquat0[:1], rlv0[:1], rav0[:1], qj0[:1], vj0[:1])
        prev_a = torch.zeros(1, sim.robot.nu, device=device)
        hist = rep.proprio(rep0, prev_a, noisy=False)[:, None, :].expand(1, actor.history_len, -1).clone()
        feed = LagSensorFeedV4(lag=(cam_lag, cam_lag))
        feed.begin(aux0[:, None, :].expand(1, cam_lag + 1, -1), qj0[:1, None, :].expand(1, cam_lag + 1, -1))
        emap = CausalDepthEgoMapV4(1, device=device) if actor.use_egomap else None
        if emap is not None:
            emap.reset(ids, aux0[:, :2])

        ref_path = ds_test.qpos[s:e, 0:2].unsqueeze(0)
        obs = find_obstacles(ref_path, torch.tensor([T], device=device), boxes1, gap=25)
        cross = Crossings(obs, boxes1, beyond=0.5)
        bo_s = max(20, int(obs.first[0, 0].item()) - 25)
        bo_e = bo_s + blackout_ticks

        q_traj, dep_traj = [], []
        full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)
        for t in range(T):
            rpos_a, rquat_a, rlv_a, rav_a, qj_a, vj_a = sim.get_state_parts()
            rpos, rquat, rlv, rav, qj, vj = rpos_a[:1], rquat_a[:1], rlv_a[:1], rav_a[:1], qj_a[:1], vj_a[:1]
            aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
            aux_e, qj_e, _ = feed.read(fixed_lag=cam_lag)
            dep1, zm, ve, cpos_e, rdir_e = cam.render(aux_e, qj_e, boxes1, noisy=False)
            if blackout_ticks > 0 and bo_s <= t < bo_e:
                dep1 = torch.full_like(dep1, 0.5)
                ve = torch.zeros_like(ve)
            if emap is not None:
                emap.update(rpos, cpos_e, rdir_e, zm, ve, cam.ray_cos)
                em5 = emap.query_ego(rpos, rquat)
            else:
                em5 = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_vision(hist, dep1, ds_test.vel_cmd[s + t : s + t + 1], em5).float().clamp(-4.0, 4.0)
            full_act[0] = act[0]
            sim.step(full_act)
            nrpos_a, nrquat_a, nrlv_a, nrav_a, nqj_a, nvj_a = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos_a[:1], nrquat_a[:1], nrlv_a[:1], nrav_a[:1], nqj_a[:1], nvj_a[:1])
            cross.update(nrpos_a[:1, :2], torch.ones(1, dtype=torch.bool, device=device))
            prev_a.copy_(act)
            feed.advance(naux, nqj_a[:1])
            p_n = rep.proprio(nrep, prev_a, noisy=False)
            hist[:, :-1].copy_(hist[:, 1:].clone())
            hist[:, -1].copy_(p_n)
            if t % 2 == 0:  # 25 FPS!
                q_traj.append(sim.qpos[0, :36].detach().cpu().numpy().copy())
                dep_traj.append(dep1[0, 0].detach().cpu().numpy().copy())
        ref_p0 = ds_test.body_pos[e - 1, 0]
        ref_q0 = ds_test.body_quat[e - 1, 0]
        h_bad = bool((ref_p0[2] - nrpos_a[0, 2]).abs().item() > 0.25)
        ref_gz = float(2.0 * (ref_q0[1:3] ** 2).sum().item() - 1.0)
        root_gz = float(2.0 * (nrquat_a[0, 1:3] ** 2).sum().item() - 1.0)
        on_feet = (not h_bad) and (abs(ref_gz - root_gz) <= 0.80)
        ok = (int(cross.crossed[0].item()) == int(cross.count[0].item())) and on_feet
        return q_traj, dep_traj, ok

    q_b, d_b, ok_b = _rollout_qpos(actor_base)
    q_v, d_v, ok_v = _rollout_qpos(actor_v4)

    # Render with CPU MuJoCo EGL offscreen renderer
    mjm = mujoco.MjModel.from_xml_string(sim.robot.model_xml) if hasattr(sim.robot, "model_xml") else sim.robot.model
    # Use sim.robot.model directly and set box geom poses on CPU MjModel copy!
    import copy
    m_cpu = copy.deepcopy(sim.robot.model)
    for k in range(boxes_np.shape[0]):
        gid = mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{k}")
        m_cpu.geom_pos[gid] = boxes_np[k, 0:3]
        m_cpu.geom_quat[gid] = boxes_np[k, 3:7]
        m_cpu.geom_size[gid] = 0.5 * boxes_np[k, 7:10]
        m_cpu.geom_rgba[gid] = [0.22, 0.58, 0.82, 1.0] if boxes_np[k, 2] > -10.0 else [0, 0, 0, 0]
    d_cpu = mujoco.MjData(m_cpu)
    W_p, H_p = 560, 400
    renderer = mujoco.Renderer(m_cpu, height=H_p, width=W_p)
    camera = mujoco.MjvCamera()
    camera.distance = 3.6
    camera.elevation = -18.0
    camera.azimuth = 135.0

    def _render_panel(qv, dv, label, ok_flag):
        d_cpu.qpos[:36] = qv
        mujoco.mj_forward(m_cpu, d_cpu)
        camera.lookat[:] = [float(qv[0]), float(qv[1]), max(0.75, float(qv[2]))]
        renderer.update_scene(d_cpu, camera=camera)
        img = renderer.render().copy()
        # Paste depth inset in top-right (2x zoom = 174x116)
        shade = np.clip((0.5 - dv) * 255.0, 0, 255).astype(np.uint8)
        tile = np.repeat(np.repeat(shade, 2, axis=0), 2, axis=1)
        tile_rgb = np.stack([tile, tile, tile], axis=-1)
        th, tw = tile_rgb.shape[:2]
        img[8 : 8 + th, W_p - 8 - tw : W_p - 8] = tile_rgb
        pil = Image.fromarray(img)
        dr = ImageDraw.Draw(pil)
        col = (60, 230, 100) if ok_flag else (245, 80, 80)
        dr.rectangle([0, 0, W_p, 28], fill=(15, 18, 24))
        dr.text((10, 7), f"{label} | {'PASS' if ok_flag else 'FAIL'} | z={qv[2]:.2f}m", fill=col)
        return np.asarray(pil)

    frames = []
    n_f = min(len(q_b), len(q_v))
    for i in range(n_f):
        p0 = _render_panel(q_b[i], d_b[i], f"Normal SVM ({title})", ok_b)
        p1 = _render_panel(q_v[i], d_v[i], f"SVM-LoopedMoE v4 ({title})", ok_v)
        frames.append(np.concatenate([p0, p1], axis=1))
    renderer.close()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Encode crisp <15MB H.264 MP4 @ 25 FPS
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_p*2}x{H_p}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    # Save 6-frame contact sheet
    idxs = np.linspace(0, max(0, len(frames) - 1), 6, dtype=int)
    rows_img = [np.concatenate([frames[idxs[r * 2]], frames[idxs[r * 2 + 1]]], axis=1) for r in range(3)]
    sheet = Image.fromarray(np.concatenate(rows_img, axis=0))
    sheet.thumbnail((1600, 1200))
    sheet.save(out_mp4.with_name(out_mp4.stem + "_sheet.jpg"), quality=88)
    return ok_b, ok_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--v4", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--video-dir", default="")
    ap.add_argument("--vram-frac", type=float, default=0.35)
    args = ap.parse_args()

    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    device = torch.device("cuda:0")
    sim = SvmBoxSim24V3(64, device="cuda:0")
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
    cam = TorsoDepthCameraV4(body_names, fk).to(device)
    rep = GenCoordRep(sim.robot.nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(device)
    ds_test = OfficialPHP5SplitDataset(ROOT, body_names, "test", device=device)
    mg_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 9)

    actor_base, ck_base = load_v4_actor(args.baseline, rep.proprio_dim, mg_dim, sim.robot.nu, device)
    actor_v4, ck_v4 = load_v4_actor(args.v4, rep.proprio_dim, mg_dim, sim.robot.nu, device)

    suites = [
        ("primary_clock", dict(mode="clock", cam_lag=3)),
        ("primary_commander", dict(mode="commander", cam_lag=3)),
        ("track_ceiling", dict(mode="track", cam_lag=3)),
        ("hide_boxes_gate", dict(mode="hide_boxes", cam_lag=3)),
        ("id_boundary_lag4", dict(mode="commander", cam_lag=4)),
        ("ood_shift_m015", dict(mode="commander", cam_lag=3, box_shift=-0.15)),
        ("ood_shift_p015", dict(mode="commander", cam_lag=3, box_shift=0.15)),
        ("ood_shift_m025", dict(mode="commander", cam_lag=3, box_shift=-0.25)),
        ("ood_shift_p025", dict(mode="commander", cam_lag=3, box_shift=0.25)),
        ("ood_height_085", dict(mode="commander", cam_lag=3, box_height_scale=0.85)),
        ("ood_height_110", dict(mode="commander", cam_lag=3, box_height_scale=1.10)),
        ("ood_cam_lag6", dict(mode="commander", cam_lag=6)),
        ("ood_cam_lag8", dict(mode="commander", cam_lag=8)),
        ("ood_blackout10", dict(mode="commander", cam_lag=3, blackout_ticks=10)),
        ("ood_act_lag1", dict(mode="commander", cam_lag=3, action_lag=1)),
        ("ood_act_lag2", dict(mode="commander", cam_lag=3, action_lag=2)),
        ("ood_push_050", dict(mode="commander", cam_lag=3, push_speed=0.50)),
        ("ood_irl_combined", dict(mode="commander", cam_lag=4, action_lag=1, push_speed=0.50, fric=0.60, strength=0.85, noisy_cam=True)),
    ]

    results = {"baseline_meta": {k: ck_base.get(k) for k in ("arch", "cycles", "tick", "elapsed_min")},
               "v4_meta": {k: ck_v4.get(k) for k in ("arch", "cycles", "tick", "elapsed_min")},
               "suites": {}}
    print(f"\n{'SUITE':<20} | {'NORMAL SVM':>16} | {'SVM-LoopedMoE v4':>16} | {'DELTA':>8}", flush=True)
    print("-" * 70, flush=True)

    ood_b, ood_v = [], []
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    for sname, kw in suites:
        rb = run_condition(actor_base, sim, rep, cam, ds_test, device, **kw)
        rv = run_condition(actor_v4, sim, rep, cam, ds_test, device, **kw)
        delta = rv["pct"] - rb["pct"]
        results["suites"][sname] = {"baseline": rb, "v4": rv, "delta_pp": round(delta, 2)}
        if sname.startswith("ood_"):
            ood_b.append(rb["pct"])
            ood_v.append(rv["pct"])
        print(
            f"{sname:<20} | {rb['crossed_all_on_feet']:2d}/{rb['obs_episodes']:2d} ({rb['pct']:5.1f}%)   | "
            f"{rv['crossed_all_on_feet']:2d}/{rv['obs_episodes']:2d} ({rv['pct']:5.1f}%)   | {delta:+6.1f}pp",
            flush=True,
        )
        out_p.write_text(json.dumps(results, indent=2))

    # Primary 120-episode aggregate + 30-clip cluster bootstrap CI!
    p_b = np.concatenate([
        np.array(results["suites"]["primary_clock"]["baseline"]["per_ep_cof"]),
        np.array(results["suites"]["primary_commander"]["baseline"]["per_ep_cof"]),
    ])
    p_v = np.concatenate([
        np.array(results["suites"]["primary_clock"]["v4"]["per_ep_cof"]),
        np.array(results["suites"]["primary_commander"]["v4"]["per_ep_cof"]),
    ])
    p_h = np.concatenate([
        np.array(results["suites"]["primary_clock"]["baseline"]["per_ep_has_obs"]),
        np.array(results["suites"]["primary_commander"]["baseline"]["per_ep_has_obs"]),
    ])
    prim_ci = cluster_bootstrap_ci(p_b, p_v, p_h, n_clips=ds_test.num_clips)
    results["primary_aggregate"] = {
        "baseline_pct": round(float(100.0 * p_b.sum() / max(1, p_h.sum())), 2),
        "v4_pct": round(float(100.0 * p_v.sum() / max(1, p_h.sum())), 2),
        **prim_ci,
    }
    results["ood_aggregate"] = {
        "baseline_mean_pct": round(float(np.mean(ood_b)), 2),
        "v4_mean_pct": round(float(np.mean(ood_v)), 2),
        "delta_pp": round(float(np.mean(ood_v) - np.mean(ood_b)), 2),
    }
    print("-" * 70)
    print(f"PRIMARY AGG (120 ep): Base={results['primary_aggregate']['baseline_pct']:.1f}% | v4={results['primary_aggregate']['v4_pct']:.1f}% | "
          f"Delta={prim_ci['diff_pp']:+.2f}pp (95% CI [{prim_ci['ci95_lo_pp']:+.2f}, {prim_ci['ci95_hi_pp']:+.2f}], wins v4={prim_ci['v4_only_wins']} vs base={prim_ci['base_only_wins']})")
    print(f"OOD AGG (13 suites):  Base={results['ood_aggregate']['baseline_mean_pct']:.1f}% | v4={results['ood_aggregate']['v4_mean_pct']:.1f}% | "
          f"Delta={results['ood_aggregate']['delta_pp']:+.2f}pp", flush=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))

    if args.video_dir:
        vdir = Path(args.video_dir)
        vdir.mkdir(parents=True, exist_ok=True)
        # Pick representative high_climb, low_climb, high_step + OOD blackout/shift win clips!
        # Find clip indices for each category in ds_test
        cats = ds_test.clip_cats.cpu().numpy()
        picks = []
        for ci, tag in [(4, "high_climb"), (3, "low_climb"), (2, "high_step")]:
            idxs = np.where(cats == ci)[0]
            if len(idxs) > 0:
                picks.append((int(idxs[0]), 0, f"{tag}_nominal", {}))
        # Also pick 2 high_climb OOD clips (blackout10 and shift +0.15m)
        hc_idxs = np.where(cats == 4)[0]
        if len(hc_idxs) > 0:
            picks.append((int(hc_idxs[0]), 0, "high_climb_blackout10", {"blackout_ticks": 10}))
            picks.append((int(hc_idxs[min(1, len(hc_idxs) - 1)]), 0, "high_climb_shift_p015", {"box_shift": 0.15}))
        for c_i, v_i, tag, kw in picks:
            mp4 = vdir / f"h2h_{tag}.mp4"
            ob, ov = render_side_by_side_clip(actor_base, actor_v4, sim, rep, cam, ds_test, c_i, v_i, mp4, device, title=tag, **kw)
            print(f"[VIDEO] {mp4.name}: base={'PASS' if ob else 'FAIL'} vs v4={'PASS' if ov else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
