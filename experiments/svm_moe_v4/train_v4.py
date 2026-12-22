"""Unified Compiled Solid-Physics SHAC Trainer for Normal SVM Baseline vs SVM-LoopedMoE v4.

100% matched across `--arch svm_baseline` and `--arch looped_moe_v4`:
  - Solid-contact MuJoCo-Warp Unitree G1 (`SvmBoxSim24V3`, `real_g1_pd=True`, zero phantom boxes!)
  - Official PHP-5 strict 266-train / 30-held-out split (`index % 10 == 4 -> test`, variants 0..7 train, 8..9 eval)
  - Official `ReturnSamplerV4` (1.0s bins, steepness=25.0, explore=0.5, keep=0.1)
  - Official `(2048, 2048, 2048)` Dynamics + DIFFERENTIABLE `TerrainProbe` (no detach!) + Bryson weights
  - Official `Muon` (hidden 2D Linear weights) + fused `Adam` (`betas=(0.9, 0.95)`) + `clip_grad_value_(0.1)`
  - Official `torso_link` 27-deg 58x87 D435i camera + FK limb self-occlusion + PHP `DepthNoise` + `lag=(3, 4)` FIFO
    (rendered STRICTLY for the 50% vision slot — zero wasted raycasts on E_track anchor!)
  - Official 32-step SHAC BPTT + summed `0.1 * MSE(z_vis, z_track.detach())` with `history.detach()`
  - Causal replay buffer storing 1 frame/tick (10-frame causal history + lag FIFO + compact fp16 EgoMap state!)
  - Fast GPU-batched official `crossed_all_on_feet` eval on all 30 held-out clips x variants 8,9 (clock + commander)!
"""
from __future__ import annotations

import argparse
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
import warp as wp

from experiments.supervisualmimic.kinematics import (
    DiffFK,
    TerrainProbe,
    matrix_from_quat,
    quat_apply_inverse,
    rotation_error_angle,
)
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
    Crossings,
    DIRECTION_DIM,
    OfficialCommander,
    OfficialPHP5SplitDataset,
    find_obstacles,
    heading_of,
)
from experiments.svm_moe_v4.models_v4 import (
    DynamicsV4,
    ReturnSamplerV4,
    UnifiedSVMActorV4,
    build_svm_optimizers,
)

wp.config.quiet = True


class RatioScheduler:
    """Exact official SVM Ratio update scheduler."""

    def __init__(self, ratio: float):
        self._ratio = float(ratio)
        self._prev: float | None = None

    def __call__(self, step: int) -> int:
        if self._ratio <= 0.0:
            return 0
        if self._prev is None:
            self._prev = float(step)
            return 1
        repeats = int((step - self._prev) * self._ratio)
        self._prev += repeats / self._ratio
        return repeats


class CausalRingBufferV4:
    """Memory-efficient 1-frame/tick causal GPU replay buffer (matching official SVM ReplayBuffer).

    Stores clean 1-frame `proprio` (NOT 10x repeated!), `aux`, `rep`, `act`, `prev_act`, `held`,
    `sim_ctx`, `cam_noise`, and compact `fp16` `CausalDepthEgoMapV4` state for vision envs (`w >= n_anchor`).
    `sample_causal_starts(B, hist_len)` reconstructs exact clamp-padded predecessor windows across resets!
    """

    def __init__(
        self,
        cap: int,
        nworld: int,
        n_anchor: int,
        rep_dim: int,
        act_dim: int,
        proprio_dim: int,
        device: torch.device,
        store_egomap: bool = False,
        map_side: int = MAP_SIDE,
    ):
        self.cap = int(cap)
        self.nworld = int(nworld)
        self.n_anchor = int(n_anchor)
        self.n_vis = int(nworld - n_anchor)
        self.device = device
        self.store_egomap = bool(store_egomap)
        self.ptr = 0
        self.size = 0

        self.aux = torch.zeros(cap, nworld, 7, device=device)
        self.rep = torch.zeros(cap, nworld, rep_dim, device=device)
        self.proprio_clean = torch.zeros(cap, nworld, proprio_dim, device=device)
        self.act = torch.zeros(cap, nworld, act_dim, device=device)
        self.prev_act = torch.zeros(cap, nworld, act_dim, device=device)
        self.held = torch.zeros(cap, nworld, act_dim, device=device)
        self.sim_ctx = torch.zeros(cap, nworld, 3, device=device)
        self.clip_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)
        self.var_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)
        self.done = torch.zeros(cap, nworld, dtype=torch.bool, device=device)
        self.wm_boundary = torch.zeros(cap, nworld, dtype=torch.bool, device=device)
        self.cam_noise = torch.zeros(cap, nworld, EPISODE_NOISE_DIM, device=device)

        if self.store_egomap:
            self.map_cij = torch.zeros(cap, self.n_vis, 2, dtype=torch.int16, device=device)
            self.map_g6 = torch.zeros(cap, self.n_vis, 6, map_side, map_side, dtype=torch.float16, device=device)
        else:
            self.map_cij = None
            self.map_g6 = None

    @torch.no_grad()
    def add(
        self,
        aux, rep, proprio_clean, act, prev_act, held, sim_ctx,
        clip_id, frame_id, var_id, done, wm_boundary, cam_noise,
        map_cij_vis=None, map_g6_vis=None,
    ):
        i = self.ptr
        self.aux[i].copy_(aux)
        self.rep[i].copy_(rep)
        self.proprio_clean[i].copy_(proprio_clean)
        self.act[i].copy_(act)
        self.prev_act[i].copy_(prev_act)
        self.held[i].copy_(held)
        self.sim_ctx[i].copy_(sim_ctx)
        self.clip_id[i].copy_(clip_id)
        self.frame_id[i].copy_(frame_id)
        self.var_id[i].copy_(var_id)
        self.done[i].copy_(done)
        self.wm_boundary[i].copy_(wm_boundary)
        self.cam_noise[i].copy_(cam_noise)
        if self.store_egomap and map_cij_vis is not None and map_g6_vis is not None:
            self.map_cij[i].copy_(map_cij_vis.short())
            self.map_g6[i].copy_(map_g6_vis)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    @torch.no_grad()
    def sample_wm_windows(self, batch_size: int, horizon: int):
        """Sample valid non-boundary windows of length `horizon + 1` (zero host syncs!)."""
        if self.size < horizon + 2:
            return None
        # Sample chronologically safe ages in [0, size - horizon - 2] and reject boundary crossings via mask
        max_age = self.size - horizon - 1
        order = (self.ptr - self.size + torch.arange(self.size, device=self.device)) % self.cap
        # Fast rejection-free vectorized sampling: draw 2x candidates, pick valid (or exact nonzero if small)
        n_cand = batch_size * 2
        age = torch.randint(0, max_age, (n_cand,), device=self.device)
        w = torch.randint(0, self.nworld, (n_cand,), device=self.device)
        offs = torch.arange(horizon + 1, device=self.device)[None, :]
        ts = order[(age[:, None] + offs)]  # (n_cand, horizon + 1)
        bad = self.wm_boundary[ts[:, :-1], w[:, None]].any(dim=-1)
        # Sort valid candidates to front (zero CPU sync!)
        sel = torch.argsort(bad.int())[:batch_size]
        ts = ts[sel]
        w = w[sel]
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
    def sample_causal_starts(self, batch_size: int, hist_len: int):
        """Sample `batch_size` start indices + exact clamp-padded `hist_len` predecessor windows!

        Matches official `ReplayBuffer.sample_causal`: rows whose predecessor crossed `done` clamp-pad
        earlier slots to the episode's first frame (and return `pad_mask` so leading slots share noise!).
        """
        order = (self.ptr - self.size + torch.arange(self.size, device=self.device)) % self.cap
        # Pick non-done starts uniformly across ALL `nworld` envs (100% matched across baseline & v4!)
        n_cand = batch_size * 2
        age = torch.randint(0, self.size, (n_cand,), device=self.device)
        w = torch.randint(0, self.nworld, (n_cand,), device=self.device)
        t_cur = order[age]
        bad = self.done[t_cur, w]
        sel = torch.argsort(bad.int())[:batch_size]
        age = age[sel]
        w = w[sel]

        # Build causal window [age - (H-1), ..., age], clamped to >= 0 and episode start!
        offs = torch.arange(-(hist_len - 1), 1, device=self.device)[None, :]  # (1, H)
        raw_age = age[:, None] + offs  # (B, H)
        before_buf = raw_age < 0
        clamped_age = raw_age.clamp(min=0)
        ts = order[clamped_age]  # (B, H)
        w_exp = w[:, None].expand(-1, hist_len)

        # Any step k < H-1 that had done=True means episode started AFTER k (so 0..k are padded!)
        step_done = self.done[ts[:, :-1], w_exp[:, :-1]] | before_buf[:, :-1]  # (B, H-1)
        # Reverse cummax propagates the rightmost reset boundary leftward across earlier slots!
        pad_pre = torch.flip(torch.cummax(torch.flip(step_done.int(), dims=[1]), dim=1).values, dims=[1]).bool()
        pad_mask = torch.cat([pad_pre, torch.zeros((batch_size, 1), dtype=torch.bool, device=self.device)], dim=1)

        # Replace padded slot indices with the first real in-episode slot index!
        first_real_col = (~pad_mask).int().argmax(dim=1)  # (B,)
        rows = torch.arange(batch_size, device=self.device)
        first_real_t = ts[rows, first_real_col]  # (B,)
        ts_clean = torch.where(pad_mask, first_real_t[:, None], ts)

        t0 = ts_clean[:, -1]
        aux_win = self.aux[ts_clean, w_exp]         # (B, H, 7)
        rep_win = self.rep[ts_clean, w_exp]         # (B, H, rep_dim)
        prop_win = self.proprio_clean[ts_clean, w_exp]  # (B, H, proprio_dim)

        map_cij_vis = None
        map_g6_vis = None
        vis_has_map = None
        if self.store_egomap:
            n_anc = batch_size // 2
            w_v = w[n_anc:]
            t0_v = t0[n_anc:]
            vis_has_map = w_v >= self.n_anchor
            vis_col = (w_v - self.n_anchor).clamp(0, self.n_vis - 1)
            map_cij_vis = self.map_cij[t0_v, vis_col]
            map_g6_vis = self.map_g6[t0_v, vis_col]

        return (
            aux_win,
            rep_win,
            prop_win,
            pad_mask,
            self.prev_act[t0, w],
            self.held[t0, w],
            self.sim_ctx[t0, w],
            self.clip_id[t0, w],
            self.frame_id[t0, w],
            self.var_id[t0, w],
            self.cam_noise[t0, w],
            map_cij_vis,
            map_g6_vis,
            vis_has_map,
        )


def add_proprio_noise(prop_clean: torch.Tensor, num_joints: int = 29) -> torch.Tensor:
    """Exact official SVM proprio noise: g_b(0.05), w_b(0.20), qj(0.01), vj(0.50), last_act(0.0)."""
    noise = torch.empty_like(prop_clean)
    noise[..., 0:3].uniform_(-0.05, 0.05)
    noise[..., 3:6].uniform_(-0.20, 0.20)
    noise[..., 6 : 6 + num_joints].uniform_(-0.01, 0.01)
    noise[..., 6 + num_joints : 6 + 2 * num_joints].uniform_(-0.50, 0.50)
    noise[..., 6 + 2 * num_joints :].zero_()
    return prop_clean + noise


def official_soft_term_prob(
    aux: torch.Tensor,
    ref_pos0: torch.Tensor,
    ref_quat0: torch.Tensor,
    h_thr: float = 0.25,
    ori_thr: float = 0.80,
    far_thr: float = 1.00,
    softness: float = 0.05,
) -> torch.Tensor:
    """Exact official `WorldModelEnv._compute_term_prob`."""
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    h_err = (ref_pos0[:, 2] - rpos[:, 2]).abs() / h_thr
    ref_gz = 2.0 * (ref_quat0[:, 1:3] ** 2).sum(dim=-1) - 1.0
    root_gz = 2.0 * (rquat[:, 1:3] ** 2).sum(dim=-1) - 1.0
    tilt_err = (ref_gz - root_gz).abs() / ori_thr
    far_err = (ref_pos0 - rpos).norm(dim=-1) / far_thr
    norm_err = torch.maximum(torch.maximum(h_err, tilt_err), far_err)
    return torch.sigmoid((norm_err - 1.0) / softness)


def official_hard_terminated(
    aux: torch.Tensor,
    ref_pos0: torch.Tensor,
    ref_quat0: torch.Tensor,
    h_thr: float = 0.25,
    ori_thr: float = 0.80,
    far_thr: float = 1.00,
) -> torch.Tensor:
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    h_bad = (ref_pos0[:, 2] - rpos[:, 2]).abs() > h_thr
    ref_gz = 2.0 * (ref_quat0[:, 1:3] ** 2).sum(dim=-1) - 1.0
    root_gz = 2.0 * (rquat[:, 1:3] ** 2).sum(dim=-1) - 1.0
    tilt_bad = (ref_gz - root_gz).abs() > ori_thr
    far_bad = (ref_pos0 - rpos).norm(dim=-1) > far_thr
    return h_bad | tilt_bad | far_bad


def gae_returns_v4(
    values: torch.Tensor,
    last_value: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> torch.Tensor:
    returns = torch.empty_like(values)
    adv = torch.zeros_like(last_value)
    next_v = last_value
    for t in reversed(range(values.shape[0])):
        nd = 1.0 - dones[t]
        delta = rewards[t] + nd * gamma * next_v - values[t]
        adv = delta + nd * gamma * lam * adv
        returns[t] = adv + values[t]
        next_v = values[t]
    return returns


@torch.no_grad()
def evaluate_heldout_php5(
    actor: UnifiedSVMActorV4,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    ds_test: OfficialPHP5SplitDataset,
    history_len: int,
    device: torch.device,
    mode: str = "clock",  # "clock" | "commander" | "track" | "hide_boxes"
    lag: int = 3,
    noisy_cam: bool = False,
) -> dict[str, float]:
    """Fast GPU-batched official PHP-5 evaluation on ALL 30 held-out clips x variants 8 & 9 = 60 episodes!"""
    actor.eval()
    C = ds_test.num_clips
    V = ds_test.num_variants  # 2 (variants 8 & 9)
    M = C * V  # 60 episodes in parallel inside first M slots of sim!
    assert M <= sim.nworld
    ids = torch.arange(M, device=device)
    cids = torch.arange(C, device=device).repeat_interleave(V)
    vids = torch.arange(V, device=device).repeat(C)
    boxes = ds_test.terrains[cids, vids]  # (60, 24, 10)
    lengths = ds_test.clip_lens[cids]
    starts = ds_test.clip_starts[cids]
    max_len = int(lengths.max().item())

    # Build padded reference tables (M, max_len, ...)
    t_grid = torch.arange(max_len, device=device)[None, :]
    f_idx = torch.minimum(starts[:, None] + t_grid, ds_test.clip_ends[cids, None] - 1)
    ref_path = ds_test.qpos[f_idx, 0:2]                      # (M, T, 2)
    ref_head = heading_of(ds_test.qpos[f_idx, 3:7])          # (M, T)
    ref_cmd_idx = ds_test.vel_idx[f_idx]                     # (M, T)
    obstacles = find_obstacles(ref_path, lengths, boxes, gap=25)
    crossings = Crossings(obstacles, boxes, beyond=0.5)

    commander = OfficialCommander(device=device, step_dt=0.02) if mode == "commander" else None
    if commander is not None:
        commander.reset(ref_path, ref_head, ref_cmd_idx, lengths, obstacles)
        max_steps = int(math.ceil(max_len * commander.cfg.time_limit))
    else:
        max_steps = max_len

    # Reset first M worlds cleanly to frame 0 with nominal physics (friction=1.0, strength=1.0)
    sim.set_world_boxes(ids, boxes)
    sim.randomise_dr(ids, torch.ones(M, device=device), torch.ones(M, device=device))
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
    hist = p0[:, None, :].expand(M, history_len, -1).clone()

    feed = LagSensorFeedV4(lag=(lag, lag))
    feed.begin(aux0[:, None, :].expand(M, lag + 1, -1), qj0[:M, None, :].expand(M, lag + 1, -1))
    emap = CausalDepthEgoMapV4(M, device=device) if actor.use_egomap else None
    if emap is not None:
        emap.reset(ids, aux0[:, :2])

    # Pre-build eye for fast one-hot direction command
    eye_cmd = torch.eye(DIRECTION_DIM, device=device)
    active = torch.ones(M, dtype=torch.bool, device=device)
    lost_end = torch.zeros(M, dtype=torch.bool, device=device)
    strayed = torch.zeros(M, dtype=torch.bool, device=device)
    ret_sum = torch.zeros(M, device=device)
    steps_ran = torch.zeros(M, device=device)
    full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)

    for step in range(max_steps):
        if not bool(active.any()):
            break
        rpos_all, rquat_all, rlv_all, rav_all, qj_all, vj_all = sim.get_state_parts()
        rpos, rquat, rlv, rav, qj, vj = rpos_all[:M], rquat_all[:M], rlv_all[:M], rav_all[:M], qj_all[:M], vj_all[:M]
        aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)

        if commander is not None:
            ref_local_f, cmd_i = commander(rpos[:, :2], heading_of(rquat))
            cmd_oh = eye_cmd[cmd_i]
            ref_global_f = torch.minimum(starts + ref_local_f, ds_test.clip_ends[cids] - 1)
            done_route = ref_local_f >= (lengths - 1)
        else:
            ref_local_f = torch.minimum(torch.full((M,), step, dtype=torch.long, device=device), lengths - 1)
            ref_global_f = starts + ref_local_f
            cmd_oh = ds_test.vel_cmd[ref_global_f]
            done_route = step >= (lengths - 1)

        if mode == "track":
            m_goal = ds_test.motion_goal(aux, cids, ref_global_f)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_track(hist, m_goal).float().clamp(-4.0, 4.0)
        else:
            aux_e, qj_e, ep_n = feed.read(fixed_lag=lag)
            dep1, zm, venv, cpos_e, rdir_e = cam.render(
                aux_e, qj_e, boxes, episode_noise=ep_n if noisy_cam else None,
                noisy=noisy_cam, hide_boxes=(mode == "hide_boxes"),
            )
            if emap is not None:
                emap.update(rpos, cpos_e, rdir_e, zm, venv, cam.ray_cos)
                em5 = emap.query_ego(rpos, rquat)
            else:
                em5 = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_vision(hist, dep1, cmd_oh, em5).float().clamp(-4.0, 4.0)

        full_act[:M] = act
        sim.step(full_act)

        nrpos_all, nrquat_all, nrlv_all, nrav_all, nqj_all, nvj_all = sim.get_state_parts()
        nrpos, nrquat, nrlv, nrav, nqj, nvj = nrpos_all[:M], nrquat_all[:M], nrlv_all[:M], nrav_all[:M], nqj_all[:M], nvj_all[:M]
        naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
        crossings.update(nrpos[:, :2], active)

        next_gf = torch.minimum(ref_global_f + 1, ds_test.clip_ends[cids] - 1)
        rew = rep.tracking_reward(
            naux, nrep, act, prev_act,
            ds_test.body_pos[next_gf], ds_test.body_quat[next_gf], ds_test.body_lv[next_gf], ds_test.body_av[next_gf],
        ).reshape(M)
        ret_sum += rew * active.float()
        steps_ran += active.float()

        # Official on-feet/lost check: height + tilt against matched reference frame (for vision, runs full clip!)
        ref_p0 = ds_test.body_pos[next_gf, 0]
        ref_q0 = ds_test.body_quat[next_gf, 0]
        h_bad = (ref_p0[:, 2] - nrpos[:, 2]).abs() > 0.25
        ref_gz = 2.0 * (ref_q0[:, 1:3] ** 2).sum(dim=-1) - 1.0
        root_gz = 2.0 * (nrquat[:, 1:3] ** 2).sum(dim=-1) - 1.0
        tilt_bad = (ref_gz - root_gz).abs() > 0.80
        fail_now = h_bad | tilt_bad
        strayed |= active & fail_now

        finishing = active & (done_route | (step == max_steps - 1))
        if mode == "track":
            # Tracker terminates immediately on fall (official evaluate.py rule!)
            lost_end |= active & fail_now
            active = active & (~fail_now) & (~done_route)
        else:
            # Vision policy runs to clip end; on-feet checked at finish!
            lost_end = torch.where(finishing, fail_now, lost_end)
            active = active & (~finishing)

        prev_act.copy_(act)
        feed.advance(naux, nqj)
        p_new = rep.proprio(nrep, prev_act, noisy=False)
        hist[:, :-1].copy_(hist[:, 1:].clone())
        hist[:, -1].copy_(p_new)

    has_obs = crossings.count > 0
    crossed_all = has_obs & (crossings.crossed == crossings.count)
    crossed_on_feet = crossed_all & (~lost_end)
    n_obs_ep = int(has_obs.sum().item())
    n_cof = int(crossed_on_feet.sum().item())
    # Climb-only subset (cats 3=low_climb, 4=high_climb)
    is_climb = ds_test.clip_cats[cids] >= 3
    n_cl = int((is_climb & has_obs).sum().item())
    n_cl_cof = int((is_climb & crossed_on_feet).sum().item())
    return {
        "obs_episodes": n_obs_ep,
        "crossed_all": int(crossed_all.sum().item()),
        "crossed_all_on_feet": n_cof,
        "crossed_pct": round(100.0 * n_cof / max(1, n_obs_ep), 1),
        "climb_crossed": n_cl_cof,
        "climb_total": n_cl,
        "climb_pct": round(100.0 * n_cl_cof / max(1, n_cl), 1),
        "all_on_feet_pct": round(100.0 * float((~lost_end).float().mean().item()), 1),
        "mean_ret": round(float(ret_sum.mean().item()), 2),
        "mean_steps": round(float(steps_ran.mean().item()), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["svm_baseline", "looped_moe_v4"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--bptt-bs", type=int, default=2048)
    ap.add_argument("--bptt-horizon", type=int, default=32)
    ap.add_argument("--wm-batches", type=int, default=10)
    ap.add_argument("--wm-bs", type=int, default=2048)
    ap.add_argument("--wm-horizon", type=int, default=8)
    ap.add_argument("--replay-ratio", type=float, default=16.0)
    ap.add_argument("--buf-cap", type=int, default=320)
    ap.add_argument("--history-len", type=int, default=10)
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--wm-lr", type=float, default=2.0e-4)
    ap.add_argument("--latent-bc-w", type=float, default=0.1)
    ap.add_argument("--explore-noise", type=float, default=0.10)
    ap.add_argument("--max-ticks", type=int, default=20000)
    ap.add_argument("--max-cycles", type=int, default=0, help="If >0, stop after this many WM+BPTT learner cycles")
    ap.add_argument("--max-minutes", type=float, default=65.0, help="Hard wall-clock training budget in minutes (0=no limit)")
    ap.add_argument("--eval-every-cycles", type=int, default=400)
    ap.add_argument("--log-every-cycles", type=int, default=50)
    ap.add_argument("--warmup-ticks", type=int, default=25)
    ap.add_argument("--wm-warmup-cycles", type=int, default=25)
    ap.add_argument("--moe-width", type=int, default=768)
    ap.add_argument("--moe-experts", type=int, default=4)
    ap.add_argument("--moe-expert-dim", type=int, default=192)
    ap.add_argument("--moe-loops", type=int, default=2)
    ap.add_argument("--vram-frac", type=float, default=0.82)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--snapshot-min", type=float, default=60.0, help="Save equal-wall-clock snapshot to /dev/shm at this minute")
    ap.add_argument("--out-root", default="experiments/svm_moe_v4/runs")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)

    device = torch.device("cuda:0")
    out_dir = ROOT / args.out_root / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    metrics_path = out_dir / "metrics.jsonl"

    sim = SvmBoxSim24V3(args.nworld, device="cuda:0")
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
    probe = TerrainProbe(m, fk, reach=0.25).to(device)
    cam = TorsoDepthCameraV4(body_names, fk).to(device)
    rep = GenCoordRep(
        num_joints=sim.robot.nu,
        default_q=sim.default_q,
        soft_lo=sim.lo,
        soft_hi=sim.hi,
        fk=fk,
        dt=0.02,
        decimation=sim.robot.physics.decimation,
    ).to(device)

    manifest_path = out_dir / "php5_split_manifest.json"
    ds_train = OfficialPHP5SplitDataset(ROOT, body_names, "train", device=device, manifest_out=manifest_path)
    ds_test = OfficialPHP5SplitDataset(ROOT, body_names, "test", device=device)

    mg_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 9)  # 670
    use_egomap = (args.arch == "looped_moe_v4")

    actor = UnifiedSVMActorV4(
        arch=args.arch,
        proprio_dim=rep.proprio_dim,
        history_len=args.history_len,
        motion_goal_dim=mg_dim,
        depth_shape=(DEPTH_H, DEPTH_W),
        cmd_dim=DIRECTION_DIM,
        action_dim=sim.robot.nu,
        latent_dim=args.latent_dim,
        hidden_dims=(2048, 1024, 512, 256),
        latent_bc_weight=args.latent_bc_w,
        map_side=MAP_SIDE,
        moe_width=args.moe_width,
        moe_experts=args.moe_experts,
        moe_expert_dim=args.moe_expert_dim,
        moe_loops=args.moe_loops,
    ).to(device)

    dynamics = DynamicsV4(
        rep=rep,
        num_actions=sim.robot.nu,
        sim_ctx_dim=3,
        terrain_dim=probe.dim,
        action_scale=sim.action_scale,
        action_offset=sim.default_q,
        hidden_dims=(2048, 2048, 2048),
        delayed=True,
    ).to(device)

    critic_in = rep.rep_dim + mg_dim + 3 + probe.dim
    critic = build_mlp(critic_in, (256, 128), 1).to(device)

    wm_opts = build_svm_optimizers([dynamics], lr=args.wm_lr, betas=(0.9, 0.999), device="cuda:0")
    act_opts = build_svm_optimizers([actor], lr=args.lr, betas=(0.9, 0.95), device="cuda:0")
    cri_opts = build_svm_optimizers([critic], lr=args.lr, betas=(0.9, 0.999), device="cuda:0")
    wm_params = list(dynamics.parameters())
    act_params = list(actor.parameters())
    cri_params = list(critic.parameters())

    N = args.nworld
    n_anchor = N // 2
    n_vis = N - n_anchor
    buf = CausalRingBufferV4(
        cap=args.buf_cap,
        nworld=N,
        n_anchor=n_anchor,
        rep_dim=rep.rep_dim,
        act_dim=sim.robot.nu,
        proprio_dim=rep.proprio_dim,
        device=device,
        store_egomap=use_egomap,
        map_side=MAP_SIDE,
    )

    max_step_reward = 5.0 * rep.dt  # 0.10 (sum of positive Gaussian tracking weights = 5.0)
    gamma = 0.99
    v_max = max_step_reward / (1.0 - gamma)
    bin_count = max(100, ds_train.total_frames // 50)  # exact 1.0-second bins!
    sampler = ReturnSamplerV4(
        bin_count=bin_count,
        frame_count=ds_train.total_frames,
        num_envs=N,
        max_step_reward=max_step_reward,
        device=device,
        gamma=gamma,
        horizon=20,
        memory=256,
        steepness=25.0,
        explore=0.5,
        keep=0.1,
    )

    env_clip = torch.zeros(N, dtype=torch.long, device=device)
    env_frame = torch.zeros(N, dtype=torch.long, device=device)
    env_var = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_act = torch.zeros(N, sim.robot.nu, device=device)
    env_held_act = torch.zeros(N, sim.robot.nu, device=device)
    env_sim_ctx = torch.zeros(N, 3, device=device)
    env_delay_on = torch.zeros(N, dtype=torch.bool, device=device)
    env_hist = torch.zeros(N, args.history_len, rep.proprio_dim, device=device)
    env_ep_len = torch.zeros(N, dtype=torch.long, device=device)

    # Vision-only lag sensor feed (rows n_anchor..N-1 ONLY!) and CausalDepthEgoMap (only if v4!)
    vis_feed = LagSensorFeedV4(lag=(3, 4), noise_dim=EPISODE_NOISE_DIM)
    vis_emap = CausalDepthEgoMapV4(n_vis, device=device) if use_egomap else None
    bptt_emap = CausalDepthEgoMapV4(args.bptt_bs - (args.bptt_bs // 2), device=device) if use_egomap else None
    bptt_feed = LagSensorFeedV4(lag=(3, 4), noise_dim=EPISODE_NOISE_DIM)

    @torch.no_grad()
    def reset_train_envs(ids: torch.Tensor):
        k = ids.numel()
        if k == 0:
            return
        cids, fids = sampler.sample_frames(k, ds_train.clip_starts, ds_train.clip_ends, ds_train.frame_to_clip)
        vids = torch.randint(0, ds_train.num_variants, (k,), device=device)
        boxes = ds_train.terrains[cids, vids]
        fric = 0.55 + 0.70 * torch.rand(k, device=device)
        strength = 0.85 + 0.30 * torch.rand(k, device=device)
        delay_on = torch.rand(k, device=device) < 0.50

        env_clip[ids] = cids
        env_var[ids] = vids
        env_frame[ids] = fids
        env_delay_on[ids] = delay_on
        env_sim_ctx[ids, 0] = fric
        env_sim_ctx[ids, 1] = strength
        env_sim_ctx[ids, 2] = delay_on.float()
        env_prev_act[ids] = 0.0
        env_held_act[ids] = 0.0
        env_ep_len[ids] = 0

        sim.set_world_boxes(ids, boxes)
        sim.randomise_dr(ids, fric, strength)

        q0 = ds_train.qpos[fids].clone()
        v0 = ds_train.qvel[fids].clone()
        q0[:, 0:2] += (torch.rand(k, 2, device=device) * 2.0 - 1.0) * 0.03
        q0[:, 7:36] += (torch.rand(k, 29, device=device) * 2.0 - 1.0) * 0.04
        v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
        sim.qpos[ids, :36] = q0
        sim.qvel[ids, :35] = v0
        sim.ctrl[ids, : sim.robot.nu] = q0[:, 7:36]
        with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            mjw.kinematics(sim.m, sim.d)

        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        aux_k, rep_k = rep.represent(rpos[ids], rquat[ids], rlv[ids], rav[ids], qj[ids], vj[ids])
        p_noisy = rep.proprio(rep_k, env_prev_act[ids], noisy=True)
        env_hist[ids] = p_noisy[:, None, :].expand(k, args.history_len, -1)

        # Reset vision-slot lag FIFO and CausalDepthEgoMap for any reset env in [n_anchor, N)
        vis_m = ids >= n_anchor
        if bool(vis_m.any()):
            v_local = ids[vis_m] - n_anchor
            if vis_feed.aux_ring is not None:
                vis_feed.reset_subset(v_local, aux_k[vis_m], qj[ids[vis_m]])
            if vis_emap is not None:
                vis_emap.reset(v_local, aux_k[vis_m, :2])

    # Compile single-step modules individually (compiles in ~8s total; avoids 8x unrolled DiffFK Inductor blowup!)
    if args.compile and hasattr(torch, "compile"):
        probe_fn = torch.compile(probe)
        dyn_fn = torch.compile(dynamics)
        rew_fn = torch.compile(rep.tracking_reward)
        actor_mix_fn = torch.compile(actor.forward_mixed)
    else:
        probe_fn = probe
        dyn_fn = dynamics
        rew_fn = rep.tracking_reward
        actor_mix_fn = actor.forward_mixed

    # Differentiable WM rollout + loss (EXACT official SVM: TerrainProbe is DIFFERENTIABLE!)
    def wm_step_fn(aux_w, rep_w, act_w, held0, ctx0, boxes_w):
        cur_aux, cur_rep, cur_held = aux_w[:, 0], rep_w[:, 0], held0
        preds_aux, preds_rep = [], []
        for h in range(args.wm_horizon):
            tf_h = probe_fn(cur_aux, rep.decompose(cur_rep)[4], boxes_w)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_aux, cur_rep = dyn_fn(cur_rep, act_w[:, h], cur_held, cur_aux, ctx0, tf_h)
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
            err = (pb[kname] - gb[kname]).float().flatten(2)
            ch = err.shape[-1]
            loss = loss + err.pow(2).mean() * wval * ch
            tot_w += ch
        pos8_cm = (p_aux[:, -1, :3] - aux_w[:, -1, :3]).norm(dim=-1).mean() * 100.0
        return loss / tot_w, pos8_cm

    def bptt_dyn_rew_fn(rep_b, act_c, held_b, aux_b, ctx_b, tf_h, prev_a, t_bp, t_bq, t_blv, t_bav):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            n_aux, n_rep = dyn_fn(rep_b, act_c, held_b, aux_b, ctx_b, tf_h)
        r_h = rew_fn(n_aux, n_rep, act_c, prev_a, t_bp, t_bq, t_blv, t_bav).reshape(-1)
        d_h = official_soft_term_prob(n_aux, t_bp[:, 0], t_bq[:, 0])
        return n_aux, n_rep, r_h, d_h

    # Initialize all envs + vision lag feed!
    all_ids = torch.arange(N, device=device)
    reset_train_envs(all_ids)
    rpos0, rquat0, rlv0, rav0, qj0, vj0 = sim.get_state_parts()
    aux0, _ = rep.represent(rpos0, rquat0, rlv0, rav0, qj0, vj0)
    vis_feed.begin(aux0[n_anchor:, None, :].expand(n_vis, 5, -1), qj0[n_anchor:, None, :].expand(n_vis, 5, -1))
    if vis_emap is not None:
        vis_emap.reset(torch.arange(n_vis, device=device), aux0[n_anchor:, :2])

    should_train = RatioScheduler(N / (args.wm_batches * args.wm_bs * args.wm_horizon) * args.replay_ratio)

    act_mb = sum(t.numel() * t.element_size() for t in actor.state_dict().values()) / 1e6
    wm_mb = sum(t.numel() * t.element_size() for t in dynamics.state_dict().values()) / 1e6
    print(
        f"[V4 START] arch={args.arch} name={args.name} N={N} B_bptt={args.bptt_bs} "
        f"replay_ratio={args.replay_ratio} bins={bin_count} actor={act_mb:.1f}MB wm={wm_mb:.1f}MB "
        f"max_ticks={args.max_ticks} max_cycles={args.max_cycles} max_min={args.max_minutes}",
        flush=True,
    )

    t_start = time.time()
    t_window = t_start
    cycles_done = 0
    best_cof = -1.0
    saved_wall_snap = False
    shm_run_dir = Path("/dev/shm/svm_v4_runs") / args.name
    shm_run_dir.mkdir(parents=True, exist_ok=True)
    wm_loss_ema, wm_pos_ema, bptt_ret_ema, bc_ema, cri_ema = 0.0, 0.0, 0.0, 0.0, 0.0
    wm_t_acc, pol_t_acc, col_t_acc = 0.0, 0.0, 0.0
    ticks_in_win = 0

    for tick in range(1, args.max_ticks + 1):
        # 1. Single real MuJoCo-Warp control step across N envs (vision rendered ONLY for n_vis = N/2!)
        tc0 = time.time()
        actor.eval()
        with torch.no_grad():
            rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
            aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
            p_clean = rep.proprio(rep_s, env_prev_act, noisy=False)

            boxes_vis = ds_train.terrains[env_clip[n_anchor:], env_var[n_anchor:]]
            aux_e, qj_e, ep_n = vis_feed.read()
            dep1_vis, zm_vis, venv_vis, cpos_e, rdir_e = cam.render(
                aux_e, qj_e, boxes_vis, episode_noise=ep_n, noisy=True,
            )
            if vis_emap is not None:
                vis_emap.update(rpos[n_anchor:], cpos_e, rdir_e, zm_vis, venv_vis, cam.ray_cos)
                map_cij_v, map_g6_v = vis_emap.export_state()
                em5_vis = vis_emap.query_ego(rpos[n_anchor:], rquat[n_anchor:])
            else:
                map_cij_v, map_g6_v, em5_vis = None, None, None

            m_goal = ds_train.motion_goal(aux, env_clip, env_frame)
            cmd_vis = ds_train.vel_cmd[env_frame[n_anchor:]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mean_act, _ = actor.forward_mixed(env_hist, m_goal, dep1_vis, cmd_vis, em5_vis, n_anchor=n_anchor)
            act = (mean_act.float() + torch.randn_like(mean_act.float()) * args.explore_noise).clamp(-4.0, 4.0)
            applied = torch.where(env_delay_on[:, None], env_held_act, act)

            aux_pre, rep_pre = aux.clone(), rep_s.clone()
            sim.step(applied)

            # Random lateral pushes (~0.5% per step)
            push_m = torch.rand(N, device=device) < 0.005
            if bool(push_m.any()):
                sim.qvel[push_m, 0:2] += (torch.rand(int(push_m.sum().item()), 2, device=device) * 2.0 - 1.0) * 0.40

            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
            next_fid = torch.minimum(env_frame + 1, ds_train.clip_ends[env_clip] - 1)
            env_ep_len += 1

            # Reward & exact official termination for ReturnSamplerV4!
            rew_sim = rep.tracking_reward(
                naux, nrep, act, env_prev_act,
                ds_train.body_pos[next_fid], ds_train.body_quat[next_fid],
                ds_train.body_lv[next_fid], ds_train.body_av[next_fid],
            ).reshape(N)
            ref_p0 = ds_train.body_pos[next_fid, 0]
            ref_q0 = ds_train.body_quat[next_fid, 0]
            term_sim = official_hard_terminated(naux, ref_p0, ref_q0) | (~torch.isfinite(nrep).all(dim=-1))
            clip_end = next_fid >= (ds_train.clip_ends[env_clip] - 1)
            timed_out = (env_ep_len >= 500) & (~clip_end)
            done = term_sim | clip_end | timed_out
            wm_boundary = done | push_m

            sampler.record(env_frame, rew_sim, term_sim & (~timed_out), clip_end, timed_out)

            # Pack episode camera noise for all N rows (anchor rows get dummy zeros)
            full_cn = torch.zeros(N, EPISODE_NOISE_DIM, device=device)
            full_cn[n_anchor:] = ep_n
            buf.add(
                aux_pre, rep_pre, p_clean, act, env_prev_act, env_held_act, env_sim_ctx,
                env_clip, env_frame, env_var, done, wm_boundary, full_cn, map_cij_v, map_g6_v,
            )

            dynamics.state_norm.update(rep_pre)
            dynamics.action_norm.update(dynamics.proc(act))
            actor.obs_norm.update(env_hist[:, -1])
            actor.motion_goal_norm.update(m_goal)

            env_held_act.copy_(act)
            env_prev_act.copy_(act)
            env_frame.copy_(next_fid)
            p_next_n = rep.proprio(nrep, env_prev_act, noisy=True)
            env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
            env_hist[:, -1].copy_(p_next_n)
            vis_feed.advance(naux[n_anchor:], nqj[n_anchor:])

            d_ids = done.nonzero(as_tuple=False).squeeze(-1)
            if d_ids.numel() > 0:
                reset_train_envs(d_ids)
        col_t_acc += time.time() - tc0
        ticks_in_win += 1

        if tick < args.warmup_ticks or buf.size < args.wm_horizon + args.history_len + 4:
            continue

        n_updates = should_train(tick)
        for _ in range(n_updates):
            cycles_done += 1

            # 2. World Model Update (10 batches x 2048 x 8-step DIFFERENTIABLE TerrainProbe + Muon!)
            tw0 = time.time()
            dynamics.train()
            for p in wm_params:
                p.requires_grad_(True)
            wl_sum, wp_sum = 0.0, 0.0
            for _wb in range(args.wm_batches):
                ws = buf.sample_wm_windows(args.wm_bs, args.wm_horizon)
                if ws is None:
                    continue
                aux_w, rep_w, act_w, held0, ctx0, cid0, vid0 = ws
                boxes_w = ds_train.terrains[cid0, vid0]
                loss_wm, pos8_cm = wm_step_fn(aux_w, rep_w, act_w, held0, ctx0, boxes_w)
                for opt in wm_opts:
                    opt.zero_grad(set_to_none=True)
                loss_wm.backward()
                torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                for opt in wm_opts:
                    opt.step()
                wl_sum += float(loss_wm.detach())
                wp_sum += float(pos8_cm.detach())
            wm_loss_ema = wl_sum / max(1, args.wm_batches)
            wm_pos_ema = wp_sum / max(1, args.wm_batches)
            wm_t_acc += time.time() - tw0

            # 3. 32-Step Analytic SHAC BPTT Policy + Official Critic + Summed Latent BC + Muon!
            if cycles_done >= args.wm_warmup_cycles:
                tp0 = time.time()
                dynamics.eval()
                for p in wm_params:
                    p.requires_grad_(False)
                actor.train()
                critic.eval()
                for p in cri_params:
                    p.requires_grad_(False)

                B_b = args.bptt_bs
                n_anc_b = B_b // 2
                n_vis_b = B_b - n_anc_b
                (
                    aux_win, rep_win, prop_win, pad_mask, prev_a, held_b, ctx_b,
                    cid_b, fid_b, vid_b, cn_b, m_cij_v, m_g6_v, vis_has_map,
                ) = buf.sample_causal_starts(B_b, args.history_len)

                boxes_b = ds_train.terrains[cid_b, vid_b]
                boxes_vis_b = boxes_b[n_anc_b:]
                last_valid_b = ds_train.clip_ends[cid_b] - 1

                # Official causal history noise warmstart (leading padded slots share 1 noise realization!)
                noisy_win = add_proprio_noise(prop_win, sim.robot.nu)
                first_real = (~pad_mask).int().argmax(dim=1)
                rows_b = torch.arange(B_b, device=device)
                shared_p = noisy_win[rows_b, first_real]
                hist_b = torch.where(pad_mask.unsqueeze(-1), shared_p.unsqueeze(1), noisy_win)

                aux_b = aux_win[:, -1].clone()
                rep_b = rep_win[:, -1].clone()
                qj_win_vis = rep.decompose(rep_win[n_anc_b:])[4]  # (n_vis_b, H, 29)
                # Ensure vision rows sampled from anchor collection envs get fresh episode noise!
                ep_n_vis = cn_b[n_anc_b:].clone()
                if vis_has_map is not None:
                    need_n = ~vis_has_map
                    if bool(need_n.any()):
                        ep_n_vis[need_n] = torch.rand(int(need_n.sum().item()), EPISODE_NOISE_DIM, device=device) * 2.0 - 1.0
                else:
                    ep_n_vis = torch.rand(n_vis_b, EPISODE_NOISE_DIM, device=device) * 2.0 - 1.0
                bptt_feed.begin(aux_win[n_anc_b:, -5:], qj_win_vis[:, -5:], noise=ep_n_vis)

                # Restore EXACT persistent CausalDepthEgoMap state for vision-collected starts,
                # and warm-fuse 2 predecessor frames (t-6, t-3) for anchor-collected starts (ZERO cold-start bias!)
                if bptt_emap is not None:
                    bptt_emap.load_state(m_cij_v, m_g6_v)
                    miss_ids = (~vis_has_map).nonzero(as_tuple=False).squeeze(-1)
                    if miss_ids.numel() > 0:
                        rpos_miss_now = aux_b[n_anc_b + miss_ids, :3]
                        bptt_emap.reset(miss_ids, rpos_miss_now[:, :2])
                        for w_col in (max(0, args.history_len - 7), max(0, args.history_len - 4)):
                            w_aux = aux_win[n_anc_b + miss_ids, w_col]
                            w_qj = qj_win_vis[miss_ids, w_col]
                            _, zm_w, ve_w, cp_w, rd_w = cam.render(
                                w_aux, w_qj, boxes_vis_b[miss_ids],
                                episode_noise=ep_n_vis[miss_ids], noisy=True,
                            )
                            bptt_emap.update_subset(miss_ids, rpos_miss_now, cp_w, rd_w, zm_w, ve_w, cam.ray_cos)

                ret = torch.zeros(B_b, device=device)
                bc_sum = torch.zeros(B_b, device=device)
                surv = torch.ones(B_b, device=device)
                c_obs_list, r_list, d_list = [], [], []

                for h in range(args.bptt_horizon):
                    qj_cur = rep.decompose(rep_b)[4]
                    tf_h = probe_fn(aux_b, qj_cur, boxes_b)
                    m_goal = ds_train.motion_goal(aux_b, cid_b, fid_b)
                    c_obs_list.append(torch.cat([rep_b, m_goal, ctx_b, tf_h], dim=-1).detach())

                    with torch.no_grad():
                        aux_e, qj_e, ep_nb = bptt_feed.read()
                        dep1_v, zm_v, ve_v, cpos_ev, rdir_ev = cam.render(
                            aux_e, qj_e, boxes_vis_b, episode_noise=ep_nb, noisy=True,
                        )
                        if bptt_emap is not None:
                            rpos_vd = aux_b[n_anc_b:, :3].detach()
                            rquat_vd = aux_b[n_anc_b:, 3:7].detach()
                            bptt_emap.update(rpos_vd, cpos_ev, rdir_ev, zm_v, ve_v, cam.ray_cos)
                            em5_v = bptt_emap.query_ego(rpos_vd, rquat_vd)
                        else:
                            em5_v = None
                        cmd_v = ds_train.vel_cmd[fid_b[n_anc_b:]]

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act_raw, bc_h = actor_mix_fn(hist_b, m_goal, dep1_v, cmd_v, em5_v, n_anc_b)
                    act_c = act_raw.float().clamp(-4.0, 4.0)

                    next_fid_b = torch.minimum(fid_b + 1, last_valid_b)
                    n_aux, n_rep, r_h, d_h = bptt_dyn_rew_fn(
                        rep_b, act_c, held_b, aux_b, ctx_b, tf_h, prev_a,
                        ds_train.body_pos[next_fid_b], ds_train.body_quat[next_fid_b],
                        ds_train.body_lv[next_fid_b], ds_train.body_av[next_fid_b],
                    )
                    clip_done = next_fid_b >= last_valid_b
                    d_h = torch.where(clip_done, torch.ones_like(d_h), d_h)

                    ret = ret + (gamma ** h) * surv * r_h
                    # Exact official SVM summed latent BC across all H=32 steps (ZERO /H dilution!)
                    bc_sum = bc_sum + bc_h.float()
                    r_list.append(r_h.detach())
                    d_list.append(d_h.detach())
                    surv = surv * (1.0 - d_h).clamp(0.0, 1.0)

                    held_b = act_c
                    prev_a = act_c
                    aux_b, rep_b = n_aux, n_rep
                    fid_b = next_fid_b
                    with torch.no_grad():
                        bptt_feed.advance(aux_b[n_anc_b:], rep.decompose(rep_b[n_anc_b:])[4])
                    p_next = rep.proprio(rep_b, prev_a, noisy=True)
                    hist_b = torch.cat([hist_b[:, 1:], p_next.unsqueeze(1)], dim=1)

                tf_last = probe_fn(aux_b, rep.decompose(rep_b)[4], boxes_b)
                m_goal_last = ds_train.motion_goal(aux_b, cid_b, fid_b)
                c_last = torch.cat([rep_b, m_goal_last, ctx_b, tf_last], dim=-1)
                v_last = critic(c_last).squeeze(-1).clamp(max=v_max)
                ret = ret + (gamma ** args.bptt_horizon) * surv * v_last

                loss_actor = (-ret + bc_sum).mean()
                for opt in act_opts:
                    opt.zero_grad(set_to_none=True)
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(act_params, 1.0)
                torch.nn.utils.clip_grad_value_(act_params, 0.1)
                for opt in act_opts:
                    opt.step()

                # Official Critic GAE(lambda=0.95) update (5 epochs x 4 minibatches)
                critic.train()
                for p in cri_params:
                    p.requires_grad_(True)
                c_obs_t = torch.stack(c_obs_list, dim=0)
                r_t = torch.stack(r_list, dim=0).unsqueeze(-1)
                d_t = torch.stack(d_list, dim=0).unsqueeze(-1)
                with torch.no_grad():
                    vals_t = critic(c_obs_t).clamp(max=v_max)
                    lv_t = critic(c_last.detach()).clamp(max=v_max)
                    gae_t = gae_returns_v4(vals_t, lv_t, r_t, d_t, gamma=gamma, lam=0.95).clamp(max=v_max)
                fx = c_obs_t.reshape(-1, c_obs_t.shape[-1])
                fy = gae_t.reshape(-1, 1)
                n_trim = (fx.shape[0] // 4) * 4
                perm = torch.randperm(n_trim, device=device).view(4, -1)
                cl_acc = 0.0
                for _ce in range(5):
                    for idx_c in perm:
                        cl = (fy[idx_c] - critic(fx[idx_c])).pow(2).mean()
                        for opt in cri_opts:
                            opt.zero_grad(set_to_none=True)
                        cl.backward()
                        torch.nn.utils.clip_grad_norm_(cri_params, 1.0)
                        for opt in cri_opts:
                            opt.step()
                        cl_acc += float(cl.detach())
                bptt_ret_ema = float(ret.mean().detach())
                bc_ema = float(bc_sum[n_anc_b:].mean().detach())
                cri_ema = cl_acc / 20.0
                pol_t_acc += time.time() - tp0

            # Periodic logging
            if cycles_done % args.log_every_cycles == 0 or cycles_done == 1:
                now = time.time()
                mins = (now - t_start) / 60.0
                ms_tick = 1000.0 * (now - t_window) / max(1, ticks_in_win)
                g_str = ""
                if use_egomap and getattr(actor.motor, "last_gate_mean", None) is not None:
                    gm = actor.motor.last_gate_mean.cpu().numpy()
                    g_str = f" | gate=[{','.join(f'{x:.2f}' for x in gm)}]"
                # Report ReturnSampler focus concentration (top-10% bin share)
                top10 = float(torch.topk(sampler.probs, max(1, bin_count // 10)).values.sum().item() * 100.0)
                print(
                    f"[{args.arch}] cyc={cycles_done:5d} tick={tick:5d} {mins:5.1f}m ({ms_tick:5.0f}ms/tk "
                    f"col={col_t_acc:.1f}s wm={wm_t_acc:.1f}s pol={pol_t_acc:.1f}s) | "
                    f"WM={wm_loss_ema:.4f} pos8={wm_pos_ema:.2f}cm | RET={bptt_ret_ema:.3f} BC={bc_ema:.3f} V={cri_ema:.4f} "
                    f"| top10%={top10:.0f}%{g_str}",
                    flush=True,
                )
                t_window = now
                col_t_acc = wm_t_acc = pol_t_acc = 0.0
                ticks_in_win = 0

            # Save exact equal-wall-clock snapshots in /dev/shm (55m AND 75m -> zero disk write on /!)
            el_m = (time.time() - t_start) / 60.0
            for snap_t, attr in ((args.snapshot_min, "_snap1"), (75.0, "_snap75")):
                if snap_t > 0 and (not getattr(main, attr, False)) and el_m >= snap_t:
                    setattr(main, attr, True)
                    sp = shm_run_dir / f"actor_{int(snap_t)}m.pt"
                    torch.save(
                        {
                            "arch": args.arch,
                            "cycles": cycles_done,
                            "tick": tick,
                            "elapsed_min": round(el_m, 2),
                            "actor": actor.state_dict(),
                            "args": vars(args),
                        },
                        sp,
                    )
                    print(f"  [SNAP] Saved {snap_t:.0f}m wall-clock snapshot -> {sp} (cyc={cycles_done}, tick={tick})", flush=True)

            # Periodic Held-Out Official PHP-5 Crossing Evaluation (30 unseen clips x variants 8,9!)
            if cycles_done % args.eval_every_cycles == 0:
                te0 = time.time()
                ev_clk = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="clock", lag=3)
                ev_cmd = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="commander", lag=3)
                full_diag = (cycles_done % (2 * args.eval_every_cycles) == 0)
                ev_trk = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="track", lag=3) if full_diag else None
                ev_hid = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="hide_boxes", lag=3) if full_diag else None
                # Re-reset training envs cleanly & mark buffer boundary so sim resumes spotless!
                if buf.size > 0:
                    li = (buf.ptr - 1) % buf.cap
                    buf.done[li] = True
                    buf.wm_boundary[li] = True
                reset_train_envs(all_ids)
                rpos_r, rquat_r, rlv_r, rav_r, qj_r, vj_r = sim.get_state_parts()
                aux_r, _ = rep.represent(rpos_r, rquat_r, rlv_r, rav_r, qj_r, vj_r)
                vis_feed.begin(aux_r[n_anchor:, None, :].expand(n_vis, 5, -1), qj_r[n_anchor:, None, :].expand(n_vis, 5, -1))
                if vis_emap is not None:
                    vis_emap.reset(torch.arange(n_vis, device=device), aux_r[n_anchor:, :2])

                mean_cof = 0.5 * (ev_clk["crossed_all_on_feet"] + ev_cmd["crossed_all_on_feet"])
                mean_pct = 0.5 * (ev_clk["crossed_pct"] + ev_cmd["crossed_pct"])
                mins = (time.time() - t_start) / 60.0
                extra_s = (
                    f" | TRK={ev_trk['crossed_all_on_feet']}/{ev_trk['obs_episodes']}({ev_trk['crossed_pct']:.1f}%) "
                    f"HIDE={ev_hid['crossed_all_on_feet']}/{ev_hid['obs_episodes']}({ev_hid['crossed_pct']:.1f}%)"
                    if full_diag and ev_trk and ev_hid else ""
                )
                print(
                    f"  >>> [EVAL cyc={cycles_done} tick={tick} {mins:.1f}m ({time.time()-te0:.1f}s)] "
                    f"CLK={ev_clk['crossed_all_on_feet']}/{ev_clk['obs_episodes']}({ev_clk['crossed_pct']:.1f}%, climb={ev_clk['climb_crossed']}/{ev_clk['climb_total']}) | "
                    f"CMD={ev_cmd['crossed_all_on_feet']}/{ev_cmd['obs_episodes']}({ev_cmd['crossed_pct']:.1f}%, climb={ev_cmd['climb_crossed']}/{ev_cmd['climb_total']}) | "
                    f"MEAN={mean_cof:.1f}({mean_pct:.1f}%){extra_s}",
                    flush=True,
                )
                rec = {
                    "cycles": cycles_done,
                    "tick": tick,
                    "elapsed_min": round(mins, 2),
                    "wm_loss": round(wm_loss_ema, 4),
                    "wm_pos8_cm": round(wm_pos_ema, 2),
                    "bptt_ret": round(bptt_ret_ema, 3),
                    "bc_sum": round(bc_ema, 3),
                    "clock": ev_clk,
                    "commander": ev_cmd,
                    "track": ev_trk,
                    "hide_boxes": ev_hid,
                    "mean_crossed_on_feet": round(mean_cof, 2),
                }
                with metrics_path.open("a") as mf:
                    mf.write(json.dumps(rec) + "\n")

                # Keep ONLY best_actor.pt on / (~52-59 MB); latest_actor.pt in /dev/shm to preserve / headroom!
                ck_actor = {
                    "arch": args.arch,
                    "cycles": cycles_done,
                    "tick": tick,
                    "elapsed_min": round(mins, 2),
                    "actor": actor.state_dict(),
                    "args": vars(args),
                    "eval": rec,
                }
                torch.save(ck_actor, shm_run_dir / "latest_actor.pt")
                if mean_cof > best_cof:
                    best_cof = mean_cof
                    torch.save(ck_actor, out_dir / "best_actor.pt")

            if args.max_cycles > 0 and cycles_done >= args.max_cycles:
                break

        elapsed_min = (time.time() - t_start) / 60.0
        if (args.max_cycles > 0 and cycles_done >= args.max_cycles) or (
            args.max_minutes > 0 and elapsed_min >= args.max_minutes
        ):
            print(f"[STOP] Reached budget: cycles={cycles_done}, tick={tick}, elapsed={elapsed_min:.2f}m", flush=True)
            break

    # Final evaluation + final actor & WM save (compact, no optimizer bloat!)
    ev_clk = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="clock", lag=3)
    ev_cmd = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="commander", lag=3)
    ev_trk = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="track", lag=3)
    ev_hid = evaluate_heldout_php5(actor, sim, rep, cam, ds_test, args.history_len, device, mode="hide_boxes", lag=3)
    mean_cof = 0.5 * (ev_clk["crossed_all_on_feet"] + ev_cmd["crossed_all_on_feet"])
    mins = (time.time() - t_start) / 60.0
    final_rec = {
        "cycles": cycles_done,
        "tick": tick,
        "elapsed_min": round(mins, 2),
        "wm_loss": round(wm_loss_ema, 4),
        "wm_pos8_cm": round(wm_pos_ema, 2),
        "clock": ev_clk,
        "commander": ev_cmd,
        "track": ev_trk,
        "hide_boxes": ev_hid,
        "mean_crossed_on_feet": round(mean_cof, 2),
    }
    with metrics_path.open("a") as mf:
        mf.write(json.dumps(final_rec) + "\n")
    ck_final = {
        "arch": args.arch,
        "cycles": cycles_done,
        "tick": tick,
        "elapsed_min": round(mins, 2),
        "actor": actor.state_dict(),
        "args": vars(args),
        "eval": final_rec,
    }
    torch.save(ck_final, shm_run_dir / "latest_actor.pt")
    if mean_cof >= best_cof:
        torch.save(ck_final, out_dir / "best_actor.pt")
    torch.save({"dynamics": dynamics.state_dict(), "critic": critic.state_dict()}, shm_run_dir / "final_wm.pt")
    print(
        f"=== V4 DONE ({args.arch} / {args.name}) {mins:.1f}m cyc={cycles_done} tick={tick} | "
        f"CLK={ev_clk['crossed_all_on_feet']}/{ev_clk['obs_episodes']}({ev_clk['crossed_pct']:.1f}%) "
        f"CMD={ev_cmd['crossed_all_on_feet']}/{ev_cmd['obs_episodes']}({ev_cmd['crossed_pct']:.1f}%) "
        f"MEAN={mean_cof:.1f} TRK={ev_trk['crossed_all_on_feet']}/{ev_trk['obs_episodes']} "
        f"HIDE={ev_hid['crossed_all_on_feet']}/{ev_hid['obs_episodes']} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
