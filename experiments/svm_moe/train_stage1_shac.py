"""Stage 1 Trainer for SVM-LoopedMoE Phase A: Hybrid SHAC + 3-Encoder Latent Alignment.

Trains ONE unified Traversal + Recovery policy (`SVMLoopedMoEActor`) with 3 encoders sharing
a single 64-D tanh latent `z` and a Factorized Looped MoE Motor Decoder (8 SwiGLU experts top-2,
3 loops) + 4-expert Contact-Aware `DynamicsMoE` differentiable world model on:
  - 50% Track A: All 296 official PHP5 parkour & locomotion clips (50% MC-snapped 0.7323m/0.366m
    + 25% overhead ceiling/corridor augmentation), with continuous 16-D unified cmd extraction!
  - 50% Track B: All 6 free-commanded Minecraft traversal & recovery categories:
      0: standstill_climb (0.10b - 1.00b + 50% back wall)
      1: stairs_up (1/2-wide + cy+3 ceiling + t104 back wall)
      2: stairs_down (1/2-wide controlled descents)
      3: balance_turn (dead stop, 1-wide yaw pivot, 0-2.3 m/s speed control, narrow pedestal)
      4: mc_hill (multi-tier 0.7323m terraced hillsides + side boulders)
      5: anystuck_live (all 2,491 real live fallen/wedged states from data/live_auto_failures.npz!)

Every rollout mixes E_track (on mocap), E_vox (3D voxel+ceiling grid + 15D foot scan), and
E_depth (1:1 RealSense D435i Warp ray-OBB depth with noise/holes/extrinsics jitter) while
aligning z_depth -> z_vox -> z_track and enforcing hardware-safe torque/rate/posture priors!

Outputs strictly isolated in experiments/svm_moe/runs/<name>/.
"""
from __future__ import annotations

import argparse
import glob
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
import warp as wp

from gameborn import spec
from experiments.supervisualmimic.boxes import BOX_DIM, MC_BLOCK_M, minecraft_snap_boxes, pad_boxes
from experiments.supervisualmimic.kinematics import (
    DiffFK,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    quat_to_rot6d,
    rotation_error_angle,
)
from experiments.supervisualmimic.models import GenCoordRep, build_mlp
from experiments.svm_moe.depth_dda import AnalyticDepthCamera, DEPTH_H, DEPTH_W
from experiments.svm_moe.models import DynamicsMoE, SVMLoopedMoEActor
from experiments.svm_moe.voxel3d import (
    CMD_DIM,
    FOOT_SCAN_DIM,
    GRID_SIDE,
    MAX_BOXES,
    MCFreeScenarioPool,
    TerrainProbe3D,
    _root_yaw,
    build_unified_cmd,
    floor_height_under,
    foot_scan_15d,
    make_ego_grid,
    voxel_grid_4ch,
)

wp.config.quiet = True

NUM_GOAL_FRAMES = 10
GOAL_STRIDE = 5


def _add_ceiling_corridor_aug(boxes_np: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Occasionally add an overhead cy+3 ceiling slab (never clipping the clip's obstacle tops!) to PHP5 boxes."""
    out = np.array(boxes_np, dtype=np.float32, copy=True)
    if out.shape[0] >= MAX_BOXES - 1:
        return out
    max_top = 0.0
    if out.shape[0] > 0:
        valid = out[:, 2] > -100.0
        if valid.any():
            max_top = float((out[valid, 2] + 0.5 * out[valid, 9]).max())
    ceil_bot = max_top + float(rng.uniform(2.15, 2.85))
    ceil_box = np.array([[2.0, 0.0, ceil_bot + 0.5 * MC_BLOCK_M, 1, 0, 0, 0, 12.0, 6.0, MC_BLOCK_M]], dtype=np.float32)
    return np.concatenate([out, ceil_box], axis=0) if out.shape[0] > 0 else ceil_box


class PHP5Dataset24:
    """PHP5 motion + MAX_BOXES=24 terrain table on GPU with MC block snapping & ceiling augmentation."""

    SUBDIRS = [
        ("locomotion", "data/php_official/php-motions-locomotion-v1"),
        ("low_step", "data/php_official/php-motions-low-step-v1"),
        ("high_step", "data/php_official/php-motions-high-step-v1"),
        ("low_climb", "data/php_official/php-motions-low-climb-76-v1"),
        ("high_climb", "data/php_official/php-motions-high-climb-76-v1"),
    ]

    def __init__(
        self,
        root: Path,
        body_names: list[str],
        device: torch.device,
        mc_start_var: int = 4,
        cat_weights: tuple[float, ...] = (1.0, 1.1, 1.2, 1.3, 1.4),
    ):
        self.device = device
        rng = np.random.default_rng(123)
        qpos_all, qvel_all = [], []
        bpos_all, bquat_all, blv_all, bav_all = [], [], [], []
        starts, ends, clip_cats = [], [], []
        train_terrains, eval_terrains, mc_terrains = [], [], []
        offset = 0

        for cat_idx, (_, rel) in enumerate(self.SUBDIRS):
            npzs = sorted(glob.glob(str(root / rel / "*_motion.npz")))
            for f in npzs:
                z = np.load(f, allow_pickle=True)
                pb = [str(b) for b in z["body_names"]]
                b_idx = [pb.index(b) for b in body_names]
                jp = z["joint_pos"].astype(np.float32)
                jv = z["joint_vel"].astype(np.float32)
                T = jp.shape[0]
                if T < 40:
                    continue
                qpos_all.append(jp)
                qvel_all.append(jv)
                bpos_all.append(z["body_pos_w"][:, b_idx, :].astype(np.float32))
                bquat_all.append(z["body_quat_w"][:, b_idx, :].astype(np.float32))
                blv_all.append(z["body_lin_vel_w"][:, b_idx, :].astype(np.float32))
                bav_all.append(z["body_ang_vel_w"][:, b_idx, :].astype(np.float32))
                starts.append(offset)
                ends.append(offset + T)
                clip_cats.append(cat_idx)
                offset += T

                tf = f.replace("_motion.npz", "_terrain.npy")
                t_raw = np.load(tf).astype(np.float32) if os.path.exists(tf) else np.zeros((0, 10, 10), np.float32)
                tr_v, ev_v, mc_v = [], [], []
                for v in range(10):
                    boxes_v = t_raw[:, v, :] if t_raw.shape[0] > 0 else np.zeros((0, 10), np.float32)
                    if v < 8:
                        if v >= mc_start_var and boxes_v.shape[0] > 0:
                            boxes_v = minecraft_snap_boxes(boxes_v)
                        if v in (6, 7):
                            boxes_v = _add_ceiling_corridor_aug(boxes_v, rng)
                        tr_v.append(pad_boxes(torch.from_numpy(boxes_v), MAX_BOXES))
                    else:
                        ev_v.append(pad_boxes(torch.from_numpy(boxes_v), MAX_BOXES))
                        mc_b = minecraft_snap_boxes(boxes_v) if boxes_v.shape[0] > 0 else boxes_v
                        mc_v.append(pad_boxes(torch.from_numpy(mc_b), MAX_BOXES))
                train_terrains.append(torch.stack(tr_v, dim=0))
                eval_terrains.append(torch.stack(ev_v, dim=0))
                mc_terrains.append(torch.stack(mc_v, dim=0))

        self.num_clips = len(starts)
        self.total_frames = offset
        self.qpos = torch.from_numpy(np.concatenate(qpos_all, axis=0)).to(device)
        self.qvel = torch.from_numpy(np.concatenate(qvel_all, axis=0)).to(device)
        self.body_pos = torch.from_numpy(np.concatenate(bpos_all, axis=0)).to(device)
        self.body_quat = torch.from_numpy(np.concatenate(bquat_all, axis=0)).to(device)
        self.body_lv = torch.from_numpy(np.concatenate(blv_all, axis=0)).to(device)
        self.body_av = torch.from_numpy(np.concatenate(bav_all, axis=0)).to(device)
        self.clip_starts = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_ends = torch.tensor(ends, dtype=torch.long, device=device)
        self.clip_cats = torch.tensor(clip_cats, dtype=torch.long, device=device)
        self.train_terrains = torch.stack(train_terrains, dim=0).to(device)  # (C, 8, 24, 10)
        self.eval_terrains = torch.stack(eval_terrains, dim=0).to(device)    # (C, 2, 24, 10)
        self.mc_terrains = torch.stack(mc_terrains, dim=0).to(device)        # (C, 2, 24, 10)
        cat_counts = torch.bincount(self.clip_cats, minlength=5).float().clamp(min=1.0)
        cw = torch.tensor(cat_weights, dtype=torch.float32, device=device)
        w = cw[self.clip_cats] / cat_counts[self.clip_cats]
        self.clip_probs = w / w.sum()
        print(f"[SVM-MoE] PHP5 loaded: {self.num_clips} clips ({self.total_frames} frames, cats={cat_counts.long().tolist()})")

    def motion_goal(self, aux: torch.Tensor, clip_ids: torch.Tensor, frame_ids: torch.Tensor) -> torch.Tensor:
        B = frame_ids.shape[0]
        last_valid = self.clip_ends[clip_ids] - 1
        offs = torch.arange(NUM_GOAL_FRAMES, device=self.device) * GOAL_STRIDE
        idx = torch.minimum(frame_ids[:, None] + offs[None, :], last_valid[:, None])
        qj = self.qpos[idx, 7:36]
        vj = self.qvel[idx, 6:35]
        tpos = self.qpos[idx, 0:3]
        tquat = self.qpos[idx, 3:7]
        rpos = aux[:, None, :3].expand(B, NUM_GOAL_FRAMES, 3)
        rquat = aux[:, None, 3:7].expand(B, NUM_GOAL_FRAMES, 4)
        rel_pos = quat_apply_inverse(rquat, tpos - rpos)
        rel_ori = quat_to_rot6d(quat_mul(quat_inv(rquat), tquat))
        return torch.cat([qj, vj, rel_pos, rel_ori], dim=-1).reshape(B, -1)

    @torch.no_grad()
    def extract_unified_cmd(
        self,
        aux: torch.Tensor,
        clip_ids: torch.Tensor,
        frame_ids: torch.Tensor,
        boxes: torch.Tensor,
    ) -> torch.Tensor:
        """Extract exact 16-D unified command from PHP5 future reference (1.0 s goal lookahead, 0.2 s vel)!"""
        last_valid = self.clip_ends[clip_ids] - 1
        f_fut = torch.minimum(frame_ids + 50, last_valid)  # +1.00 s goal/climb lookahead
        f_vel = torch.minimum(frame_ids + 10, last_valid)  # +0.20 s velocity window
        dt_v = ((f_vel - frame_ids).float() * 0.02).clamp(min=0.02)

        p_now = self.qpos[frame_ids, 0:3]
        p_vel = self.qpos[f_vel, 0:3]
        p_fut = self.qpos[f_fut, 0:3]
        q_now = self.qpos[frame_ids, 3:7]
        q_fut = self.qpos[f_fut, 3:7]
        y_now = _root_yaw(q_now)
        y_fut = _root_yaw(q_fut)

        # World velocity -> robot body-frame (vx, vy, wz)
        dv_w = (p_vel - p_now) / dt_v[:, None]
        c, s = torch.cos(y_now), torch.sin(y_now)
        vx = c * dv_w[:, 0] + s * dv_w[:, 1]
        vy = -s * dv_w[:, 0] + c * dv_w[:, 1]
        dyaw = torch.atan2(torch.sin(y_fut - y_now), torch.cos(y_fut - y_now))
        wz = (dyaw / 0.50).clamp(-1.8, 1.8)

        # Goal point is reference pelvis position 0.5s ahead (with floor height shifted to feet)
        goal_xyz = torch.stack([p_fut[:, 0], p_fut[:, 1], (p_fut[:, 2] - 0.76).clamp(min=0.0)], dim=-1)
        is_mocap = torch.ones(aux.shape[0], device=self.device)
        is_rec = torch.zeros(aux.shape[0], device=self.device)
        ceil_low = torch.zeros(aux.shape[0], device=self.device)
        return build_unified_cmd(aux[:, :3], aux[:, 3:7], goal_xyz, y_fut, vx, vy, wz, is_mocap, is_rec, ceil_low)


class SvmBoxSim24:
    """Batched GPU MuJoCo-Warp Unitree G1 (real_g1_pd=True, model.neq==0) with MAX_BOXES=24."""

    def __init__(self, nworld: int, device: str = "cuda:0"):
        self.nworld = nworld
        self.device = device
        self.tdev = torch.device(device)

        def add_boxes(ms: mujoco.MjSpec):
            wb = ms.worldbody
            for i in range(MAX_BOXES):
                g = wb.add_geom()
                g.name = f"svm_box_{i}"
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.pos = [0.0, 0.0, -50.0]
                g.quat = [1.0, 0.0, 0.0, 0.0]
                g.size = [0.1, 0.1, 0.1]
                g.contype = 1
                g.conaffinity = 1
                g.friction = [1.0, 0.005, 0.0001]

        self.robot = spec.build("g1", add=(add_boxes,), real_g1_pd=True)
        mjm = self.robot.model
        assert not bool(mjm.eq_active0.any()), f"Zero-cheat check failed: active eq={mjm.eq_active0}"
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = self.robot.init_qpos
        mjd.ctrl[: self.robot.nu] = self.robot.default_q
        mujoco.mj_forward(mjm, mjd)

        self.box_gids = torch.tensor(
            [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{i}") for i in range(MAX_BOXES)],
            dtype=torch.long,
            device=self.tdev,
        )
        self.ground_gids = torch.tensor(
            [g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] == 0],
            dtype=torch.long,
            device=self.tdev,
        )

        with wp.ScopedDevice(device):
            fields = (
                "geom_pos",
                "geom_quat",
                "geom_size",
                "geom_aabb",
                "geom_rbound",
                "geom_friction",
                "actuator_gainprm",
                "actuator_biasprm",
            )
            self.m = mjw.put_model(mjm, batch_sizes={k: nworld for k in fields})
            self.d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=160, njmax=420)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.geom_pos = wp.to_torch(self.m.geom_pos)
        self.geom_quat = wp.to_torch(self.m.geom_quat)
        self.geom_size = wp.to_torch(self.m.geom_size)
        self.geom_aabb = wp.to_torch(self.m.geom_aabb)
        self.geom_rbound = wp.to_torch(self.m.geom_rbound)
        self.friction = wp.to_torch(self.m.geom_friction)
        self.gain = wp.to_torch(self.m.actuator_gainprm)
        self.bias = wp.to_torch(self.m.actuator_biasprm)
        self.friction0 = self.friction[0].clone()
        self.gain0 = self.gain[0].clone()
        self.bias0 = self.bias[0].clone()

        self.default_q = torch.tensor(self.robot.default_q, dtype=torch.float32, device=self.tdev)
        self.action_scale = torch.tensor(self.robot.action_scale, dtype=torch.float32, device=self.tdev)
        self.lo = torch.tensor(self.robot.target_lo, dtype=torch.float32, device=self.tdev)
        self.hi = torch.tensor(self.robot.target_hi, dtype=torch.float32, device=self.tdev)

        keep_q, keep_v, keep_c = self.qpos.clone(), self.qvel.clone(), self.ctrl.clone()
        t0 = wp.to_torch(self.d.time).clone()
        with wp.ScopedCapture(device) as cap:
            for _ in range(self.robot.physics.decimation):
                mjw.step(self.m, self.d)
        self._graph = cap.graph
        self.qpos.copy_(keep_q)
        self.qvel.copy_(keep_v)
        self.ctrl.copy_(keep_c)
        wp.to_torch(self.d.time).copy_(t0)
        with wp.ScopedDevice(device):
            mjw.forward(self.m, self.d)

    @torch.no_grad()
    def set_world_boxes(self, ids: torch.Tensor, boxes: torch.Tensor) -> None:
        gids = self.box_gids[None, :]
        idx = ids[:, None]
        half = 0.5 * boxes[:, :, 7:10]
        self.geom_pos[idx, gids] = boxes[:, :, 0:3]
        self.geom_quat[idx, gids] = boxes[:, :, 3:7]
        self.geom_size[idx, gids] = half
        self.geom_rbound[idx, gids] = half.norm(dim=-1)
        if self.geom_aabb.ndim == 4:
            self.geom_aabb[idx, gids, 0, :] = 0.0
            self.geom_aabb[idx, gids, 1, :] = half
        else:
            self.geom_aabb[idx, gids, 0:3] = 0.0
            self.geom_aabb[idx, gids, 3:6] = half

    @torch.no_grad()
    def randomise_dr(self, ids: torch.Tensor, fric: torch.Tensor, strength: torch.Tensor) -> None:
        self.friction[ids[:, None], self.ground_gids[None], 0] = self.friction0[self.ground_gids, 0][None] * fric[:, None]
        nu = self.robot.nu
        self.gain[ids, :nu, 0] = self.gain0[:nu, 0][None] * strength[:, None]
        self.bias[ids, :nu, 1] = self.bias0[:nu, 1][None] * strength[:, None]
        self.bias[ids, :nu, 2] = self.bias0[:nu, 2][None] * strength[:, None]

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> None:
        tgt = torch.clamp(self.default_q + self.action_scale * action, self.lo, self.hi)
        self.ctrl[:, : self.robot.nu].copy_(tgt)
        wp.capture_launch(self._graph)

    def get_state_parts(self):
        rpos = self.qpos[:, 0:3]
        rquat = self.qpos[:, 3:7]
        qj = self.qpos[:, 7:36]
        rlv = self.qvel[:, 0:3]
        rav_world = quat_apply(rquat, self.qvel[:, 3:6])
        vj = self.qvel[:, 6:35]
        return rpos, rquat, rlv, rav_world, qj, vj


class UnifiedRingBuffer:
    """GPU ring buffer storing BOTH Track A (mocap) and Track B (free MC) transitions."""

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
        self.is_mocap = torch.zeros(cap, nworld, dtype=torch.bool, device=device)
        self.src_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)   # clip_id OR free_scen_id
        self.frame_id = torch.zeros(cap, nworld, dtype=torch.long, device=device) # PHP5 frame (0 if free)
        self.var_id = torch.zeros(cap, nworld, dtype=torch.long, device=device)   # PHP5 terrain var (0 if free)
        self.done = torch.zeros(cap, nworld, dtype=torch.bool, device=device)
        self.hist = torch.zeros(cap, nworld, hist_len, proprio_dim, device=device)

    @torch.no_grad()
    def add(self, aux, rep, act, held, prev_act, sim_ctx, is_mocap, src_id, frame_id, var_id, done, hist):
        i = self.ptr
        self.aux[i].copy_(aux)
        self.rep[i].copy_(rep)
        self.act[i].copy_(act)
        self.held[i].copy_(held)
        self.prev_act[i].copy_(prev_act)
        self.sim_ctx[i].copy_(sim_ctx)
        self.is_mocap[i].copy_(is_mocap)
        self.src_id[i].copy_(src_id)
        self.frame_id[i].copy_(frame_id)
        self.var_id[i].copy_(var_id)
        self.done[i].copy_(done)
        self.hist[i].copy_(hist)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    @torch.no_grad()
    def sample_wm_windows(self, batch_size: int, horizon: int):
        max_t = self.size - horizon - 2
        cand = int(batch_size * 1.5)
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
            self.is_mocap[ts[:, 0], w],
            self.src_id[ts[:, 0], w],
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
            self.is_mocap[t, w],
            self.src_id[t, w],
            self.frame_id[t, w],
            self.var_id[t, w],
            self.hist[t, w],
        )


def gae_returns(values, last_val, rewards, dones, gamma=0.99, lam=0.95):
    T = values.shape[0]
    rets = torch.empty_like(values)
    adv = torch.zeros_like(last_val)
    nxt = last_val
    for t in reversed(range(T)):
        nd = 1.0 - dones[t]
        delta = rewards[t] + nd * gamma * nxt - values[t]
        adv = delta + nd * gamma * lam * adv
        rets[t] = adv + values[t]
        nxt = values[t]
    return rets


def compute_free_mc_reward(
    rep: GenCoordRep,
    aux: torch.Tensor,
    rep_s: torch.Tensor,
    act: torch.Tensor,
    prev_act: torch.Tensor,
    boxes: torch.Tensor,
    goal_spec: torch.Tensor,
    cat_id: torch.Tensor,
    terrain_feat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable physics + posture reward & soft termination prob for ALL 6 free MC categories!

    goal_spec (B, 7) = [gx, gy, gz, target_yaw, target_vx, target_vy, target_wz]
    Returns: (reward (B,), soft_done (B,))
    """
    _, g_b, v_b, w_b, qj, vj = rep.decompose(rep_s)
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    # Upward torso alignment: world_down in body frame is g_b; upright -> g_b.z = -1 -> up_z = -g_b.z in [-1, 1]
    up_z = (-g_b[:, 2]).clamp(-1.0, 1.0)
    floor_z = floor_height_under(rpos[:, None, :2], rpos[:, 2], boxes)[:, 0]
    h_above = rpos[:, 2] - floor_z

    # World linear velocity
    v_w = quat_apply(rquat, v_b)
    w_w = quat_apply(rquat, w_b)
    yaw = _root_yaw(rquat)

    gx, gy, gz = goal_spec[:, 0], goal_spec[:, 1], goal_spec[:, 2]
    tyaw = goal_spec[:, 3]
    tvx, tvy, twz = goal_spec[:, 4], goal_spec[:, 5], goal_spec[:, 6]

    dx = gx - rpos[:, 0]
    dy = gy - rpos[:, 1]
    dist_xy = torch.sqrt(dx * dx + dy * dy + 1e-6)
    dir_x = dx / dist_xy.clamp(min=0.15)
    dir_y = dy / dist_xy.clamp(min=0.15)
    v_toward = v_w[:, 0] * dir_x + v_w[:, 1] * dir_y

    is_stand_turn = (cat_id == 3).float()
    is_recover = (cat_id == 5).float()
    is_climb_nav = ((cat_id == 0) | (cat_id == 1) | (cat_id == 2) | (cat_id == 4)).float()

    # 1. Upright & standing height reward (strong differentiable gradient from ANY fallen/upside-down pose!)
    # Differentiable pelvis height above local floor (floor_z is piecewise constant, rpos[:, 2] carries exact d/da!)
    r_up = 1.6 * torch.exp(-((1.0 - up_z) ** 2) / 0.25) + 1.0 * up_z
    r_h = 1.2 * torch.exp(-((h_above - 0.76) ** 2) / 0.12) + 0.5 * (h_above / 0.76).clamp(-0.2, 1.05)

    # 2. Navigation / climb / descent progress (100% DIFFERENTIABLE root xyz + velocity gradients!)
    # Target pelvis z is gz + 0.76m; linear + smooth Huber progress so even 3-step stairs have strong gradient!
    tgt_pelvis_z = gz + 0.76
    z_err = (rpos[:, 2] - tgt_pelvis_z).abs()
    v_des = tvx * (dist_xy / 0.45).clamp(0.0, 1.0)
    r_vel_nav = 1.4 * torch.exp(-((v_toward - v_des) ** 2) / 0.35) + 0.9 * v_toward.clamp(-0.5, 1.6)
    r_goal_xy = 1.2 * torch.exp(-(dist_xy ** 2) / 2.2) - 0.35 * dist_xy.clamp(0.0, 4.0)
    # Differentiable elevation progress toward target block top (strong gradient to climb UP or step DOWN cleanly!)
    r_goal_z = 2.0 * torch.exp(-(z_err ** 2) / 0.35) - 1.2 * z_err.clamp(0.0, 3.0) + 1.0 * torch.exp(-((floor_z - gz) ** 2) / 0.25)
    # Heading toward goal when far, or target yaw when close
    g_yaw = torch.where(dist_xy > 0.35, torch.atan2(dy, dx), tyaw)
    yerr_nav = torch.atan2(torch.sin(g_yaw - yaw), torch.cos(g_yaw - yaw))
    r_yaw_nav = 0.6 * torch.cos(yerr_nav)
    r_nav_tot = r_vel_nav + r_goal_xy + r_goal_z + r_yaw_nav

    # 3. Balance / stop / 1-wide tight-slot yaw pivot / speed control
    r_vel_bal = (
        1.6 * torch.exp(-((v_b[:, 0] - tvx) ** 2 + (v_b[:, 1] - tvy) ** 2) / 0.12)
        + 1.4 * torch.exp(-((w_w[:, 2] - twz) ** 2) / 0.22)
    )
    is_stop = ((tvx.abs() < 0.05) & (tvy.abs() < 0.05)).float()
    r_stop_hold = is_stop * 1.2 * torch.exp(-((rpos[:, 0] - gx) ** 2 + (rpos[:, 1] - gy) ** 2) / 0.12)
    r_bal_tot = r_vel_bal + r_stop_hold

    # 4. Any-stuck recovery: MASSIVE smooth linear + Gaussian gradient for rotating torso upright AND lifting pelvis!
    upright_gate = ((up_z - 0.72) / 0.22).clamp(0.0, 1.0)
    r_rec_tot = (
        2.5 * up_z
        + 2.0 * torch.exp(-((1.0 - up_z) ** 2) / 0.25)
        + 2.2 * (h_above / 0.76).clamp(-0.2, 1.1)
        + 1.5 * torch.exp(-((h_above - 0.76) ** 2) / 0.14)
        + 0.6 * v_w[:, 2].clamp(-0.5, 1.2) * (1.0 - upright_gate)
        + upright_gate * (1.0 * torch.exp(-(dist_xy ** 2) / 2.0) + 0.8 * v_toward.clamp(-0.3, 1.0))
    )

    # 5. Human-like posture & real-G1 hardware safety penalties (prevents flailing & torque saturation!)
    posture_err = ((qj[:, 12:] - rep.default_q[12:]) ** 2).mean(dim=-1)  # waist + arms natural posture
    leg_sym = ((qj[:, :12] - rep.default_q[:12]) ** 2).mean(dim=-1)
    act_rate = ((act - prev_act) ** 2).sum(dim=-1)
    act_mag = (act ** 2).sum(dim=-1)
    jlim = ((rep.soft_lo - qj).clamp(min=0.0) + (qj - rep.soft_hi).clamp(min=0.0)).sum(dim=-1)
    # Head-ceiling clearance is terrain_feat[:, -20] (first of 5 extra probe points in TerrainProbe3D!)
    head_clr = terrain_feat[:, -20]
    head_bonk = (-head_clr + 0.08).clamp(min=0.0)

    task_r = is_climb_nav * (r_up + r_h + r_nav_tot) + is_stand_turn * (r_up + r_h + r_bal_tot) + is_recover * r_rec_tot
    pen = 0.25 * posture_err + 0.05 * leg_sym + 0.12 * act_rate + 0.012 * act_mag + 2.0 * jlim + 0.8 * head_bonk
    rew = rep.dt * (task_r - pen)

    # Soft termination: ONLY terminate non-recovery envs if they collapse (up_z < 0.35 or h_above < 0.28)!
    # Recovery envs NEVER terminate on low height so they get full BPTT credit for standing back up!
    bad_up = 0.38 - up_z
    bad_h = 0.28 - h_above
    worst = torch.maximum(bad_up, bad_h)
    soft_d = torch.sigmoid(worst / 0.05) * (1.0 - is_recover)
    return rew, soft_d


def compute_free_cmd(
    aux: torch.Tensor,
    rep_s: torch.Tensor,
    goal_spec: torch.Tensor,
    cat_id: torch.Tensor,
    vox4: torch.Tensor,
) -> torch.Tensor:
    _, g_b, _, _, _, _ = (
        rep_s[:, 0:1], rep_s[:, 1:4], rep_s[:, 4:7], rep_s[:, 7:10], rep_s[:, 10:39], rep_s[:, 39:68]
    )
    up_z = -g_b[:, 2]
    is_rec = ((cat_id == 5) | (up_z < 0.65)).float()
    is_mocap = torch.zeros(aux.shape[0], device=aux.device)
    # Center of ceiling channel (ch 1) tells policy if ceiling overhead is low (<1.3m clearance above head)
    ceil_low = (vox4[:, 1, 7:10, 4:10].amin(dim=(1, 2)) < 0.45).float()
    return build_unified_cmd(
        aux[:, :3], aux[:, 3:7],
        goal_spec[:, 0:3], goal_spec[:, 3],
        goal_spec[:, 4], goal_spec[:, 5], goal_spec[:, 6],
        is_mocap, is_rec, ceil_low,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="stage1_v1")
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--collect-steps", type=int, default=16)
    ap.add_argument("--buf-cap", type=int, default=192)
    ap.add_argument("--wm-batches", type=int, default=6)
    ap.add_argument("--wm-batch-size", type=int, default=2048)
    ap.add_argument("--wm-horizon", type=int, default=8)
    ap.add_argument("--bptt-batches", type=int, default=2)
    ap.add_argument("--bptt-batch-size", type=int, default=512)
    ap.add_argument("--bptt-horizon", type=int, default=24)
    ap.add_argument("--bptt-warmup-iters", type=int, default=120)
    ap.add_argument("--history-len", type=int, default=8)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--wm-lr", type=float, default=1.0e-3)
    ap.add_argument("--latent-align-w", type=float, default=0.25)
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

    php_ds = PHP5Dataset24(ROOT, body_names, device=device)
    free_pool = MCFreeScenarioPool(ROOT, sim.robot.init_qpos, device=device, num_procedural_per_cat=256)
    print(f"[SVM-MoE] Free MC pool: {free_pool.num_scenarios} scenarios | cats={torch.bincount(free_pool.cats).tolist()}")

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

    # Privileged asymmetric critic sees rep(68) + cmd(16) + sim_ctx(3) + terrain_probe(220) + is_mocap(1) + cat_oh(6)
    critic_in = rep.rep_dim + CMD_DIM + 3 + probe3d.dim + 1 + 6
    critic = build_mlp(critic_in, (512, 512, 256), 1).to(device)

    wm_opt = torch.optim.AdamW(dynamics.parameters(), lr=args.wm_lr, weight_decay=1e-4)
    act_opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    cri_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4)

    buf = UnifiedRingBuffer(args.buf_cap, args.nworld, rep.rep_dim, sim.robot.nu, args.history_len, rep.proprio_dim, device)

    N = args.nworld
    n_mocap = N // 2  # Envs [0 .. n_mocap-1] = Track A (PHP5+MC); [n_mocap .. N-1] = Track B (Free MC!)

    # Fixed per-env encoder mode assignment so every trajectory experiences consistent sensor mode:
    # Track A: 34% E_track (0), 33% E_vox (1), 33% E_depth (2)
    # Track B: 50% E_vox (1), 50% E_depth (2)
    env_enc_mode = torch.ones(N, dtype=torch.long, device=device)
    env_enc_mode[: n_mocap // 3] = 0
    env_enc_mode[n_mocap // 3 : (2 * n_mocap) // 3] = 1
    env_enc_mode[(2 * n_mocap) // 3 : n_mocap] = 2
    env_enc_mode[n_mocap : n_mocap + (N - n_mocap) // 2] = 1
    env_enc_mode[n_mocap + (N - n_mocap) // 2 :] = 2

    env_is_mocap = torch.zeros(N, dtype=torch.bool, device=device)
    env_is_mocap[:n_mocap] = True
    env_src_id = torch.zeros(N, dtype=torch.long, device=device)
    env_frame = torch.zeros(N, dtype=torch.long, device=device)
    env_var = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_act = torch.zeros(N, sim.robot.nu, device=device)
    env_held_act = torch.zeros(N, sim.robot.nu, device=device)
    env_sim_ctx = torch.zeros(N, 3, device=device)
    env_delay_on = torch.zeros(N, dtype=torch.bool, device=device)
    env_hist = torch.zeros(N, args.history_len, rep.proprio_dim, device=device)
    env_step_cnt = torch.zeros(N, dtype=torch.long, device=device)
    env_cam_pos_j = torch.zeros(N, 3, device=device)
    env_cam_quat_j = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(N, 4).clone()

    @torch.no_grad()
    def get_boxes(is_m: torch.Tensor, src_id: torch.Tensor, var_id: torch.Tensor, eval_split: str | None = None) -> torch.Tensor:
        B = is_m.shape[0]
        out = torch.empty((B, MAX_BOXES, BOX_DIM), device=device, dtype=torch.float32)
        if bool(is_m.any()):
            if eval_split == "mc":
                out[is_m] = php_ds.mc_terrains[src_id[is_m], var_id[is_m]]
            elif eval_split == "heldout":
                out[is_m] = php_ds.eval_terrains[src_id[is_m], var_id[is_m]]
            else:
                out[is_m] = php_ds.train_terrains[src_id[is_m], var_id[is_m]]
        if bool((~is_m).any()):
            out[~is_m] = free_pool.boxes[src_id[~is_m]]
        return out

    @torch.no_grad()
    def reset_envs(ids: torch.Tensor, eval_mode: str | None = None):
        k = ids.numel()
        if k == 0:
            return
        m_mask = env_is_mocap[ids]
        ids_m = ids[m_mask]
        ids_f = ids[~m_mask]

        # Reset camera extrinsics jitter & physics DR
        if eval_mode is None:
            fric = 0.55 + 0.65 * torch.rand(k, device=device)
            strength = 0.85 + 0.30 * torch.rand(k, device=device)
            delay_on = torch.rand(k, device=device) < 0.50
            pj, qj_cam = cam.sample_extrinsics_jitter(k, device)
        else:
            fric = torch.ones(k, device=device)
            strength = torch.ones(k, device=device)
            delay_on = torch.zeros(k, dtype=torch.bool, device=device)
            pj = torch.zeros(k, 3, device=device)
            qj_cam = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(k, 4).clone()

        env_delay_on[ids] = delay_on
        env_sim_ctx[ids, 0] = fric
        env_sim_ctx[ids, 1] = strength
        env_sim_ctx[ids, 2] = delay_on.float()
        env_prev_act[ids] = 0.0
        env_held_act[ids] = 0.0
        env_step_cnt[ids] = 0
        env_cam_pos_j[ids] = pj
        env_cam_quat_j[ids] = qj_cam
        sim.randomise_dr(ids, fric, strength)

        if ids_m.numel() > 0:
            km = ids_m.numel()
            if eval_mode is None:
                cids = torch.multinomial(php_ds.clip_probs, km, replacement=True)
                vids = torch.randint(0, 8, (km,), device=device)
                s = php_ds.clip_starts[cids]
                e = (php_ds.clip_ends[cids] - 25).clamp(min=s + 1)
                s_act = torch.minimum(s + 80, (e - 1).clamp(min=s))
                rm = torch.rand(km, device=device)
                fr = torch.rand(km, device=device)
                fids = torch.where(rm < 0.15, s, torch.where(rm < 0.65, s + (fr * (e - s).float()).long(), s_act + (fr * (e - s_act).float()).long()))
            else:
                cids = torch.arange(km, device=device) % php_ds.num_clips
                vids = torch.zeros(km, dtype=torch.long, device=device)
                s = php_ds.clip_starts[cids]
                e = (php_ds.clip_ends[cids] - 25).clamp(min=s + 1)
                fids = torch.minimum(s + 90, (e - 1).clamp(min=s)) if eval_mode == "mc" else s

            env_src_id[ids_m] = cids
            env_var[ids_m] = vids
            env_frame[ids_m] = fids
            b_m = get_boxes(torch.ones(km, dtype=torch.bool, device=device), cids, vids, eval_split=eval_mode)
            sim.set_world_boxes(ids_m, b_m)

            q0 = php_ds.qpos[fids].clone()
            v0 = php_ds.qvel[fids].clone()
            if eval_mode is None:
                q0[:, 0:2] += (torch.rand(km, 2, device=device) * 2.0 - 1.0) * 0.03
                q0[:, 7:36] += (torch.rand(km, 29, device=device) * 2.0 - 1.0) * 0.04
            v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
            sim.qpos[ids_m, :36] = q0
            sim.qvel[ids_m, :35] = v0
            sim.ctrl[ids_m, : sim.robot.nu] = q0[:, 7:36]

        if ids_f.numel() > 0:
            kf = ids_f.numel()
            if eval_mode is None:
                sids = free_pool.sample(kf)
            else:
                # Deterministic balanced evaluation across all 6 free MC categories!
                sids = torch.arange(kf, device=device) % free_pool.num_scenarios
            env_src_id[ids_f] = sids
            env_var[ids_f] = 0
            env_frame[ids_f] = 0
            sim.set_world_boxes(ids_f, free_pool.boxes[sids])

            q0 = free_pool.qpos[sids].clone()
            v0 = free_pool.qvel[sids].clone()
            if eval_mode is None:
                q0[:, 7:36] += (torch.rand(kf, 29, device=device) * 2.0 - 1.0) * 0.03
            v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
            sim.qpos[ids_f, :36] = q0
            sim.qvel[ids_f, :35] = v0
            sim.ctrl[ids_f, : sim.robot.nu] = q0[:, 7:36]

        with wp.ScopedDevice("cuda:0"):
            mjw.kinematics(sim.m, sim.d)

        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        _, rep_k = rep.represent(rpos[ids], rquat[ids], rlv[ids], rav[ids], qj[ids], vj[ids])
        p0 = rep.proprio(rep_k, env_prev_act[ids], noisy=(eval_mode is None))
        env_hist[ids] = p0[:, None, :].expand(k, args.history_len, -1)

    @torch.no_grad()
    def build_obs_batch(aux, rep_s, is_m, src_id, frame_id, var_id, boxes, noisy: bool, pj=None, qj_cam=None, eval_split=None):
        B = aux.shape[0]
        vox4 = voxel_grid_4ch(aux[:, :3], aux[:, 3:7], grid_xy, boxes, rear_fov_mask=True)
        fscan = foot_scan_15d(aux[:, :3], aux[:, 3:7], boxes)
        depth2 = cam.render(aux[:, :3], aux[:, 3:7], boxes, noisy=noisy, pos_jitter=pj, quat_jitter=qj_cam)

        cmd = torch.zeros(B, CMD_DIM, device=device)
        m_goal = torch.zeros(B, mg_dim, device=device)
        if bool(is_m.any()):
            cmd[is_m] = php_ds.extract_unified_cmd(aux[is_m], src_id[is_m], frame_id[is_m], boxes[is_m])
            m_goal[is_m] = php_ds.motion_goal(aux[is_m], src_id[is_m], frame_id[is_m])
        if bool((~is_m).any()):
            cmd[~is_m] = compute_free_cmd(aux[~is_m], rep_s[~is_m], free_pool.goals[src_id[~is_m]], free_pool.cats[src_id[~is_m]], vox4[~is_m])
        return vox4, fscan, depth2, cmd, m_goal

    @torch.no_grad()
    def run_eval(sensor_mode: str = "voxel", steps: int = 160) -> dict[str, float]:
        """Closed-loop real MuJoCo-Warp eval in pure E_vox or pure E_depth mode across PHP5-MC + ALL 6 Free MC cats!"""
        actor.eval()
        all_ids = torch.arange(N, device=device)
        reset_envs(all_ids, eval_mode="mc")
        alive = torch.ones(N, dtype=torch.bool, device=device)
        ret_sum = torch.zeros(N, device=device)
        steps_alive = torch.zeros(N, device=device)
        max_h_gain = torch.zeros(N, device=device)
        init_fz = floor_height_under(sim.qpos[:, None, :2], sim.qpos[:, 2], get_boxes(env_is_mocap, env_src_id, env_var, "mc"))[:, 0]

        for _ in range(steps):
            rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
            aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
            boxes = get_boxes(env_is_mocap, env_src_id, env_var, eval_split="mc")
            vox4, fscan, depth2, cmd, m_goal = build_obs_batch(
                aux, rep_s, env_is_mocap, env_src_id, env_frame, env_var, boxes, noisy=False, eval_split="mc"
            )
            if sensor_mode == "voxel":
                act = actor.act_voxel(env_hist, cmd, vox4, fscan)
            elif sensor_mode == "depth":
                act = actor.act_depth(env_hist, cmd, depth2)
            else:
                act = actor.act_track(env_hist, cmd, m_goal)
            sim.step(act)

            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
            tf3d = probe3d(naux, nqj, boxes)

            rew = torch.zeros(N, device=device)
            # Track A reward
            rew[:n_mocap] = rep.tracking_reward(
                naux[:n_mocap], nrep[:n_mocap], act[:n_mocap], env_prev_act[:n_mocap],
                php_ds.body_pos[env_frame[:n_mocap]], php_ds.body_quat[env_frame[:n_mocap]],
                php_ds.body_lv[env_frame[:n_mocap]], php_ds.body_av[env_frame[:n_mocap]],
            )
            # Track B reward
            r_free, _ = compute_free_mc_reward(
                rep, naux[n_mocap:], nrep[n_mocap:], act[n_mocap:], env_prev_act[n_mocap:],
                boxes[n_mocap:], free_pool.goals[env_src_id[n_mocap:]], free_pool.cats[env_src_id[n_mocap:]], tf3d[n_mocap:],
            )
            rew[n_mocap:] = r_free
            ret_sum += rew * alive.float()
            steps_alive += alive.float()

            cur_fz = floor_height_under(naux[:, None, :2], naux[:, 2], boxes)[:, 0]
            max_h_gain = torch.maximum(max_h_gain, cur_fz - init_fz)

            # Hard termination check
            ref_p0 = php_ds.body_pos[env_frame[:n_mocap], 0]
            ref_q0 = php_ds.body_quat[env_frame[:n_mocap], 0]
            bad_m = (
                ((ref_p0[:, 2] - naux[:n_mocap, 2]).abs() > 0.35)
                | ((ref_p0[:, :2] - naux[:n_mocap, :2]).norm(dim=-1) > 1.0)
                | (rotation_error_angle(matrix_from_quat(naux[:n_mocap, 3:7]), matrix_from_quat(ref_q0)) > 0.90)
                | (env_frame[:n_mocap] >= php_ds.clip_ends[env_src_id[:n_mocap]] - 2)
            )
            up_f = -nrep[n_mocap:, 3]
            h_f = naux[n_mocap:, 2] - cur_fz[n_mocap:]
            is_rec_f = free_pool.cats[env_src_id[n_mocap:]] == 5
            bad_f = (~is_rec_f) & ((up_f < 0.35) | (h_f < 0.28))
            bad = torch.cat([bad_m, bad_f], dim=0)
            alive = alive & (~bad)

            env_prev_act.copy_(act)
            env_frame[:n_mocap] = torch.minimum(env_frame[:n_mocap] + 1, php_ds.clip_ends[env_src_id[:n_mocap]] - 1)
            p_new = rep.proprio(nrep, env_prev_act, noisy=False)
            env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
            env_hist[:, -1].copy_(p_new)

        # Final upright % on recovery envs
        _, _, _, _, _, _ = sim.get_state_parts()
        rpos_f, rquat_f, rlv_f, rav_f, qj_f, vj_f = sim.get_state_parts()
        _, nrep_end = rep.represent(rpos_f[n_mocap:], rquat_f[n_mocap:], rlv_f[n_mocap:], rav_f[n_mocap:], qj_f[n_mocap:], vj_f[n_mocap:])
        cats_f = free_pool.cats[env_src_id[n_mocap:]]
        rec_mask = cats_f == 5
        rec_up_pct = float(((-nrep_end[rec_mask, 3]) > 0.85).float().mean().item() * 100.0) if bool(rec_mask.any()) else 0.0
        climb_mask = (cats_f == 0) | (cats_f == 1)
        climb_dz = float(max_h_gain[n_mocap:][climb_mask].mean().item()) if bool(climb_mask.any()) else 0.0

        res = {
            "php_mc_ret": float(ret_sum[:n_mocap].mean().item()),
            "php_mc_steps": float(steps_alive[:n_mocap].mean().item()),
            "free_ret": float(ret_sum[n_mocap:].mean().item()),
            "free_surv_pct": float((steps_alive[n_mocap:] >= steps - 2).float().mean().item() * 100.0),
            "climb_dz_m": climb_dz,
            "rec_up_pct": rec_up_pct,
        }
        if buf.size > 0:
            buf.done[(buf.ptr - 1) % buf.cap] = True
        reset_envs(all_ids, eval_mode=None)
        actor.train()
        return res

    # Warm-start
    reset_envs(torch.arange(N, device=device), eval_mode=None)
    start_it = 1
    best_score = -1e9
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor"])
        dynamics.load_state_dict(ck["dynamics"])
        critic.load_state_dict(ck["critic"])
        start_it = int(ck.get("iter", 0)) + 1
        print(f"[SVM-MoE] Resumed from {args.resume} at iter {start_it}")

    gamma = 0.99
    v_max = (5.5 * rep.dt) / (1.0 - gamma)
    t0 = time.time()
    print(f"[SVM-MoE] Stage 1 START: nworld={N} (50% PHP5-MC / 50% Free MC), iters={args.iters}, H={args.bptt_horizon}, experts={args.experts}, loops={args.loops}", flush=True)

    for it in range(start_it, args.iters + 1):
        # 1. Collect real MuJoCo-Warp transitions
        actor.eval()
        with torch.no_grad():
            for _ in range(args.collect_steps):
                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
                boxes = get_boxes(env_is_mocap, env_src_id, env_var)
                vox4, fscan, depth2, cmd, m_goal = build_obs_batch(
                    aux, rep_s, env_is_mocap, env_src_id, env_frame, env_var, boxes,
                    noisy=True, pj=env_cam_pos_j, qj_cam=env_cam_quat_j,
                )
                # Update normalizers cleanly during collection
                actor.obs_norm.update(env_hist[:, -1])
                actor.cmd_norm.update(cmd)
                actor.foot_norm.update(fscan)
                if bool(env_is_mocap.any()):
                    actor.motion_goal_norm.update(m_goal[env_is_mocap])
                dynamics.state_norm.update(rep_s)

                act, _, _, _ = actor.forward_mixed(
                    env_hist, cmd, vox4, fscan, depth2, m_goal, env_is_mocap, env_enc_mode
                )
                # Small exploration noise during collection (decays smoothly)
                expl = max(0.02, 0.10 * (1.0 - it / max(1, args.iters)))
                act_noisy = (act + torch.randn_like(act) * expl).clamp(-4.0, 4.0)
                dynamics.action_norm.update(dynamics.proc(act_noisy))

                applied = torch.where(env_delay_on[:, None], env_held_act, act_noisy)
                sim.step(applied)

                # Occasional random push DR on standing/walking envs (sim2real balance robustness!)
                if torch.rand(1).item() < 0.04:
                    push_mask = torch.rand(N, device=device) < 0.05
                    if bool(push_mask.any()):
                        pm_idx = push_mask.nonzero(as_tuple=False).squeeze(-1)
                        sim.qvel[pm_idx, 0:2] += (torch.rand(pm_idx.numel(), 2, device=device) * 2.0 - 1.0) * 0.35

                nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
                naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
                env_step_cnt += 1

                # Done check
                ref_p0 = php_ds.body_pos[env_frame[:n_mocap], 0]
                ref_q0 = php_ds.body_quat[env_frame[:n_mocap], 0]
                done_m = (
                    ((ref_p0[:, 2] - naux[:n_mocap, 2]).abs() > 0.38)
                    | ((ref_p0[:, :2] - naux[:n_mocap, :2]).norm(dim=-1) > 1.1)
                    | (rotation_error_angle(matrix_from_quat(naux[:n_mocap, 3:7]), matrix_from_quat(ref_q0)) > 0.95)
                    | (env_frame[:n_mocap] >= php_ds.clip_ends[env_src_id[:n_mocap]] - 3)
                    | (env_step_cnt[:n_mocap] >= 220)
                )
                cur_fz_f = floor_height_under(naux[n_mocap:, None, :2], naux[n_mocap:, 2], boxes[n_mocap:])[:, 0]
                up_f = -nrep[n_mocap:, 3]
                h_f = naux[n_mocap:, 2] - cur_fz_f
                is_rec_f = free_pool.cats[env_src_id[n_mocap:]] == 5
                done_f = ((~is_rec_f) & ((up_f < 0.32) | (h_f < 0.25))) | (env_step_cnt[n_mocap:] >= 200)
                # Guard against any physics NaN/explosion
                bad_num = (~torch.isfinite(naux).all(dim=-1)) | (~torch.isfinite(nrep).all(dim=-1)) | (naux[:, 2].abs() > 15.0)
                done = torch.cat([done_m, done_f], dim=0) | bad_num

                buf.add(
                    aux, rep_s, act_noisy, env_held_act, env_prev_act, env_sim_ctx,
                    env_is_mocap, env_src_id, env_frame, env_var, done, env_hist,
                )

                env_held_act.copy_(act_noisy)
                env_prev_act.copy_(act_noisy)
                env_frame[:n_mocap] = torch.minimum(env_frame[:n_mocap] + 1, php_ds.clip_ends[env_src_id[:n_mocap]] - 1)
                p_new = rep.proprio(nrep, env_prev_act, noisy=True)
                env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
                env_hist[:, -1].copy_(p_new)

                d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                if d_ids.numel() > 0:
                    reset_envs(d_ids, eval_mode=None)

        if buf.size < args.wm_horizon + 8:
            continue

        # 2. Train DynamicsMoE differentiable world model on 8-step real MuJoCo-Warp windows
        dynamics.train()
        for p in dynamics.parameters():
            p.requires_grad_(True)
        wm_loss_acc, wm_pos_acc = 0.0, 0.0
        for _ in range(args.wm_batches):
            aux_w, rep_w, act_w, held0, ctx_w, ism_w, sid_w, vid_w = buf.sample_wm_windows(args.wm_batch_size, args.wm_horizon)
            boxes_w = get_boxes(ism_w, sid_w, vid_w)
            cur_aux, cur_rep, cur_held = aux_w[:, 0], rep_w[:, 0], held0
            delay_b = ctx_w[:, 2] > 0.5
            w_loss = torch.zeros((), device=device)
            bal_wm = torch.zeros((), device=device)
            for h in range(args.wm_horizon):
                a_h = act_w[:, h]
                with torch.no_grad():
                    tf_h = probe3d(cur_aux, rep.decompose(cur_rep)[4], boxes_w)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cur_aux, cur_rep = dynamics(cur_rep, a_h, cur_held, cur_aux, ctx_w, tf_h)
                    bal_wm = bal_wm + dynamics.balance_loss()
                cur_aux, cur_rep = cur_aux.float(), cur_rep.float()
                pred_b = rep.loss_blocks(cur_rep, cur_aux)
                tgt_b = rep.loss_blocks(rep_w[:, h + 1], aux_w[:, h + 1])
                step_l = sum(rep.loss_weights[k] * (pred_b[k] - tgt_b[k]).pow(2).mean() for k in rep.loss_weights)
                w_loss = w_loss + step_l
                cur_held = a_h
            w_loss = w_loss / args.wm_horizon + 0.01 * (bal_wm / args.wm_horizon)
            wm_opt.zero_grad(set_to_none=True)
            w_loss.backward()
            torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 2.0)
            wm_opt.step()
            wm_loss_acc += float(w_loss.item())
            wm_pos_acc += float((cur_aux[:, :3] - aux_w[:, -1, :3]).norm(dim=-1).mean().item() * 100.0)
        wm_loss_mean = wm_loss_acc / args.wm_batches
        wm_pos_cm = wm_pos_acc / args.wm_batches

        # 3. Hybrid Analytic SHAC BPTT Policy + 3-Encoder Latent Alignment + Critic Update!
        bptt_ret_val, align_val, bal_val, cri_loss_val = 0.0, 0.0, 0.0, 0.0
        if it > args.bptt_warmup_iters:
            dynamics.eval()
            for p in dynamics.parameters():
                p.requires_grad_(False)
            for p in critic.parameters():
                p.requires_grad_(False)
            actor.train()

            # Smooth horizon ramp 16 -> bptt_horizon as world model sharpens!
            cur_H = min(args.bptt_horizon, 16 + max(0, (it - args.bptt_warmup_iters) // 40) * 2)
            ret_acc, al_acc, bl_acc, cl_acc_tot = 0.0, 0.0, 0.0, 0.0

            for _ in range(args.bptt_batches):
                aux_b, rep_b, prev_a, held_b, ctx_b, ism_b, sid_b, fid_b, vid_b, hist_b = buf.sample_starts(args.bptt_batch_size)
                B_b = aux_b.shape[0]
                boxes_b = get_boxes(ism_b, sid_b, vid_b)
                pj_b, qj_b = cam.sample_extrinsics_jitter(B_b, device)
                # Assign mixed 3-encoder modes per BPTT batch:
                # On mocap: 34% E_track, 33% E_vox, 33% E_depth; On free MC: 50% E_vox, 50% E_depth
                r_enc = torch.rand(B_b, device=device)
                enc_mode_b = torch.where(
                    ism_b,
                    torch.where(r_enc < 0.34, torch.zeros_like(sid_b), torch.where(r_enc < 0.67, torch.ones_like(sid_b), torch.full_like(sid_b, 2))),
                    torch.where(r_enc < 0.50, torch.ones_like(sid_b), torch.full_like(sid_b, 2)),
                )
                last_valid_b = torch.where(ism_b, php_ds.clip_ends[sid_b.clamp(max=php_ds.num_clips - 1)] - 1, torch.zeros_like(sid_b))
                free_sids_safe = sid_b.clamp(max=free_pool.num_scenarios - 1)
                free_goals_b = free_pool.goals[free_sids_safe]
                free_cats_b = free_pool.cats[free_sids_safe]
                cat_oh_b = torch.nn.functional.one_hot(torch.where(ism_b, torch.zeros_like(free_cats_b), free_cats_b), num_classes=6).float()

                surv = torch.ones(B_b, device=device)
                ret = torch.zeros(B_b, device=device)
                align_tot = torch.zeros(B_b, device=device)
                bal_tot = torch.zeros((), device=device)
                any_tot = torch.zeros((), device=device)

                c_obs_list, r_list, d_list = [], [], []
                for h in range(cur_H):
                    vox4, fscan, depth2, cmd, m_goal = build_obs_batch(
                        aux_b.detach(), rep_b.detach(), ism_b, sid_b, fid_b, vid_b, boxes_b,
                        noisy=True, pj=pj_b, qj_cam=qj_b,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act, align_h, bal_h, any_h = actor.forward_mixed(
                            hist_b, cmd, vox4, fscan, depth2, m_goal, ism_b, enc_mode_b
                        )
                    act, align_h, bal_h, any_h = act.float(), align_h.float(), bal_h.float(), any_h.float()
                    tf_h = probe3d(aux_b, rep.decompose(rep_b)[4], boxes_b)
                    c_obs_h = torch.cat([rep_b.detach(), cmd.detach(), ctx_b, tf_h.detach(), ism_b.float()[:, None], cat_oh_b], dim=-1)
                    c_obs_list.append(c_obs_h)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        n_aux, n_rep = dynamics(rep_b, act, held_b, aux_b, ctx_b, tf_h)
                    n_aux, n_rep = n_aux.float(), n_rep.float()
                    n_tf = probe3d(n_aux, rep.decompose(n_rep)[4], boxes_b)

                    # Compute exact differentiable reward for BOTH Track A (mocap) and Track B (free MC)!
                    r_h = torch.zeros(B_b, device=device)
                    d_h = torch.zeros(B_b, device=device)
                    if bool(ism_b.any()):
                        fm = fid_b[ism_b]
                        r_h[ism_b] = rep.tracking_reward(
                            n_aux[ism_b], n_rep[ism_b], act[ism_b], prev_a[ism_b],
                            php_ds.body_pos[fm], php_ds.body_quat[fm], php_ds.body_lv[fm], php_ds.body_av[fm],
                        )
                        rp0 = php_ds.body_pos[fm, 0]
                        rq0 = php_ds.body_quat[fm, 0]
                        he = (rp0[:, 2] - n_aux[ism_b, 2]).abs() - 0.30
                        xe = (rp0[:, :2] - n_aux[ism_b, :2]).norm(dim=-1) - 1.00
                        oe = rotation_error_angle(matrix_from_quat(n_aux[ism_b, 3:7]), matrix_from_quat(rq0)) - 0.80
                        d_h[ism_b] = torch.sigmoid(torch.maximum(torch.maximum(he, xe), oe) / 0.05)
                    if bool((~ism_b).any()):
                        nf = ~ism_b
                        rf, df = compute_free_mc_reward(
                            rep, n_aux[nf], n_rep[nf], act[nf], prev_a[nf],
                            boxes_b[nf], free_goals_b[nf], free_cats_b[nf], n_tf[nf],
                        )
                        r_h[nf] = rf
                        d_h[nf] = df

                    disc = gamma ** h
                    ret = ret + disc * surv * r_h
                    align_tot = align_tot + align_h
                    bal_tot = bal_tot + bal_h
                    any_tot = any_tot + any_h
                    r_list.append(r_h.detach())
                    d_list.append(d_h.detach())
                    surv = surv * (1.0 - d_h).clamp(0.0, 1.0)

                    held_b = act
                    prev_a = act
                    aux_b, rep_b = n_aux, n_rep
                    fid_b = torch.where(ism_b, torch.minimum(fid_b + 1, last_valid_b), fid_b)
                    p_next = rep.proprio(rep_b, prev_a, noisy=True)
                    hist_b = torch.cat([hist_b[:, 1:], p_next.unsqueeze(1)], dim=1)

                # Terminal value bootstrap
                _, _, _, cmd_last, _ = build_obs_batch(
                    aux_b.detach(), rep_b.detach(), ism_b, sid_b, fid_b, vid_b, boxes_b, noisy=False
                )
                tf_last = probe3d(aux_b, rep.decompose(rep_b)[4], boxes_b)
                c_last = torch.cat([rep_b, cmd_last, ctx_b, tf_last, ism_b.float()[:, None], cat_oh_b], dim=-1)
                v_last = critic(c_last).squeeze(-1).clamp(max=v_max)
                ret = ret + (gamma ** cur_H) * surv * v_last

                loss_actor = (
                    (-ret).mean()
                    + (align_tot / cur_H).mean()
                    + 0.015 * (bal_tot / cur_H)
                    + 0.03 * (any_tot / cur_H)
                )
                act_opt.zero_grad(set_to_none=True)
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_value_(actor.parameters(), 0.2)
                act_opt.step()

                ret_acc += float(ret.mean().item())
                al_acc += float((align_tot / cur_H).mean().item())
                bl_acc += float((bal_tot / cur_H).item())

                # Update asymmetric privileged critic with GAE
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
            align_val = al_acc / args.bptt_batches
            bal_val = bl_acc / args.bptt_batches
            cri_loss_val = cl_acc_tot / args.bptt_batches

        if it % 20 == 0 or it == 1:
            mins = (time.time() - t0) / 60.0
            u_str = ""
            if actor.motor.last_usage is not None:
                u = actor.motor.last_usage.detach().cpu().numpy()
                u_str = f" | MoE_min/max={u.min():.2f}/{u.max():.2f}"
            print(
                f"SVM-MoE S1 it {it:4d}/{args.iters} {mins:5.1f}m | "
                f"WM={wm_loss_mean:.3f} pos8={wm_pos_cm:.2f}cm | "
                f"RET={bptt_ret_val:.3f} AL={align_val:.4f} BAL={bal_val:.4f} V={cri_loss_val:.4f}{u_str}",
                flush=True,
            )

        if it % args.eval_every == 0:
            ev_vox = run_eval("voxel", steps=160)
            ev_dep = run_eval("depth", steps=160)
            print(
                f"  [EVAL it {it}] VOX: phpMC={ev_vox['php_mc_ret']:.2f}({ev_vox['php_mc_steps']:.0f}st) "
                f"free={ev_vox['free_ret']:.2f}(surv={ev_vox['free_surv_pct']:.0f}%, dz={ev_vox['climb_dz_m']:.2f}m, rec={ev_vox['rec_up_pct']:.0f}%) | "
                f"DEPTH(D435i): phpMC={ev_dep['php_mc_ret']:.2f}({ev_dep['php_mc_steps']:.0f}st) "
                f"free={ev_dep['free_ret']:.2f}(surv={ev_dep['free_surv_pct']:.0f}%, dz={ev_dep['climb_dz_m']:.2f}m, rec={ev_dep['rec_up_pct']:.0f}%)",
                flush=True,
            )
            score = ev_vox["php_mc_ret"] + ev_vox["free_ret"] + ev_dep["php_mc_ret"] + ev_dep["free_ret"]
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "iter": it,
                        "actor": actor.state_dict(),
                        "dynamics": dynamics.state_dict(),
                        "critic": critic.state_dict(),
                        "eval_vox": ev_vox,
                        "eval_depth": ev_dep,
                        "args": vars(args),
                    },
                    out_dir / "best_stage1.pt",
                )

        if it % args.save_every == 0 or it == args.iters:
            torch.save(
                {
                    "iter": it,
                    "actor": actor.state_dict(),
                    "dynamics": dynamics.state_dict(),
                    "critic": critic.state_dict(),
                    "args": vars(args),
                },
                out_dir / "latest.pt",
            )

    print(f"=== SVM-MoE STAGE 1 DONE -> {out_dir / 'latest.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
