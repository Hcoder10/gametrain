"""SuperVisualMimic-Minecraft (SVM-MC) Parallel Trainer (STRICTLY ISOLATED).

Trains a differentiable body-contact world model (Dynamics + TerrainProbe) and a
deployable MultiEncoderAE parkour/locomotion policy via 32-step analytic BPTT on:
- All 296 official PHP5 parkour & locomotion clips (locomotion, low-step, high-step,
  low-climb-76, high-climb-76) on exact real_g1_pd=True Unitree G1 in MuJoCo-Warp,
- 30% Minecraft voxel block height snapping (0.7323m / 0.366m) + deploy-grade real-G1 DR
  (motor strength, ground friction, 0-20ms action delay, proprio noise, pushes, 15% blind dropout).

Outputs live strictly in experiments/supervisualmimic/runs/<name>/.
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
from experiments.supervisualmimic.boxes import grid_heights, minecraft_snap_boxes, pad_boxes
from experiments.supervisualmimic.kinematics import (
    DiffFK,
    TerrainProbe,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    quat_to_rot6d,
    rotation_error_angle,
)
from experiments.supervisualmimic.models import Dynamics, GenCoordRep, MultiEncoderAE, build_mlp

wp.config.quiet = True

NUM_GOAL_FRAMES = 10
GOAL_STRIDE = 5
MAX_BOXES = 16
GRID_SIDE = 17
GRID_SPACING = 0.10


class PHP5Dataset:
    """Concatenated PHP5 motion + terrain table on GPU with Minecraft voxel augmentation."""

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
        max_clips_per_dir: int = 0,
        mc_start_var: int = 5,
        cat_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0),
    ):
        self.device = device
        qpos_all, qvel_all = [], []
        bpos_all, bquat_all, blv_all, bav_all = [], [], [], []
        vcmd_all = []
        starts, ends, clip_cats = [], [], []
        train_terrains = []  # list of (8, MAX_BOXES, 10)
        eval_terrains = []   # list of (2, MAX_BOXES, 10)
        mc_terrains = []     # list of (2, MAX_BOXES, 10) Minecraft-snapped held-out
        offset = 0

        for cat_idx, (cat_name, rel) in enumerate(self.SUBDIRS):
            npzs = sorted(glob.glob(str(root / rel / "*_motion.npz")))
            if max_clips_per_dir > 0:
                npzs = npzs[:max_clips_per_dir]
            for f in npzs:
                z = np.load(f, allow_pickle=True)
                pb = [str(b) for b in z["body_names"]]
                b_idx = [pb.index(b) for b in body_names]
                jp = z["joint_pos"].astype(np.float32)  # (T, 36)
                jv = z["joint_vel"].astype(np.float32)  # (T, 35)
                T = jp.shape[0]
                if T < 40:
                    continue
                qpos_all.append(jp)
                qvel_all.append(jv)
                bpos_all.append(z["body_pos_w"][:, b_idx, :].astype(np.float32))
                bquat_all.append(z["body_quat_w"][:, b_idx, :].astype(np.float32))
                blv_all.append(z["body_lin_vel_w"][:, b_idx, :].astype(np.float32))
                bav_all.append(z["body_ang_vel_w"][:, b_idx, :].astype(np.float32))
                vc = z["vel_cmd"].astype(np.float32) if "vel_cmd" in z else np.zeros((T, 15), np.float32)
                vcmd_all.append(vc)
                starts.append(offset)
                ends.append(offset + T)
                clip_cats.append(cat_idx)
                offset += T

                # Load matching terrain (K, 10, 10) -> variants 0..7 train, 8..9 eval
                tf = f.replace("_motion.npz", "_terrain.npy")
                t_raw = np.load(tf).astype(np.float32) if os.path.exists(tf) else np.zeros((0, 10, 10), np.float32)
                tr_v, ev_v, mc_v = [], [], []
                for v in range(10):
                    boxes_v = t_raw[:, v, :] if t_raw.shape[0] > 0 else np.zeros((0, 10), np.float32)
                    if v < 8:
                        # Augment training variants (v >= mc_start_var) with Minecraft 0.7323m snapping!
                        if v >= mc_start_var and boxes_v.shape[0] > 0:
                            boxes_v = minecraft_snap_boxes(boxes_v)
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
        self.vel_cmd = torch.from_numpy(np.concatenate(vcmd_all, axis=0)).to(device)
        self.clip_starts = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_ends = torch.tensor(ends, dtype=torch.long, device=device)
        self.clip_cats = torch.tensor(clip_cats, dtype=torch.long, device=device)
        # Flatten terrains: train (C*8, K, 10), eval (C*2, K, 10), mc (C*2, K, 10)
        self.train_terrains = torch.stack(train_terrains, dim=0).to(device)  # (C, 8, K, 10)
        self.eval_terrains = torch.stack(eval_terrains, dim=0).to(device)    # (C, 2, K, 10)
        self.mc_terrains = torch.stack(mc_terrains, dim=0).to(device)        # (C, 2, K, 10)
        # Category-weighted sampling across the 5 categories
        cat_counts = torch.bincount(self.clip_cats, minlength=5).float().clamp(min=1.0)
        cw = torch.tensor(cat_weights, dtype=torch.float32, device=device)
        w = cw[self.clip_cats] / cat_counts[self.clip_cats]
        self.clip_probs = w / w.sum()
        print(
            f"[SVM-MC] Loaded {self.num_clips} PHP5 clips ({self.total_frames} frames, "
            f"cats={cat_counts.long().tolist()}), train_terrains={tuple(self.train_terrains.shape)}"
        )

    def motion_goal(self, aux: torch.Tensor, clip_ids: torch.Tensor, frame_ids: torch.Tensor) -> torch.Tensor:
        """10-frame strided future window: [qj(29), vj(29), rel_pos(3), rel_ori6d(6)] * 10 = 670 dims."""
        B = frame_ids.shape[0]
        last_valid = self.clip_ends[clip_ids] - 1
        offs = torch.arange(NUM_GOAL_FRAMES, device=self.device) * GOAL_STRIDE
        idx = torch.minimum(frame_ids[:, None] + offs[None, :], last_valid[:, None])  # (B, 10)

        qj = self.qpos[idx, 7:36]  # (B, 10, 29)
        vj = self.qvel[idx, 6:35]  # (B, 10, 29)
        tpos = self.qpos[idx, 0:3]
        tquat = self.qpos[idx, 3:7]
        rpos = aux[:, None, :3].expand(B, NUM_GOAL_FRAMES, 3)
        rquat = aux[:, None, 3:7].expand(B, NUM_GOAL_FRAMES, 4)

        rel_pos = quat_apply_inverse(rquat, tpos - rpos)
        rel_q = quat_mul(quat_inv(rquat), tquat)
        rel_ori = quat_to_rot6d(rel_q)
        return torch.cat([qj, vj, rel_pos, rel_ori], dim=-1).reshape(B, -1)


class SvmBoxSim:
    """Batched MuJoCo-Warp Unitree G1 (real_g1_pd=True) with per-world dynamic obstacle boxes."""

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
            self.d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=120, njmax=360)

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

        # Capture 4-substep CUDA graph (50 Hz control, 200 Hz physics)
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
        """Assign oriented boxes (k, MAX_BOXES, 10) to worlds ids."""
        gids = self.box_gids[None, :]
        idx = ids[:, None]
        half = 0.5 * boxes[:, :, 7:10]
        self.geom_pos[idx, gids] = boxes[:, :, 0:3]
        self.geom_quat[idx, gids] = boxes[:, :, 3:7]
        self.geom_size[idx, gids] = half
        # Update AABB & rbound for broadphase contact accuracy!
        rbound = half.norm(dim=-1)
        self.geom_rbound[idx, gids] = rbound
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
        # MuJoCo freejoint qvel[0:3] is world linear velocity; qvel[3:6] is BODY-frame angular velocity!
        rlv = self.qvel[:, 0:3]
        rav_world = quat_apply(rquat, self.qvel[:, 3:6])
        vj = self.qvel[:, 6:35]
        return rpos, rquat, rlv, rav_world, qj, vj


class RingBuffer:
    """GPU circular trajectory buffer of shape (T_buf, N, ...) supporting contiguous window sampling."""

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
    def push(self, aux, rep, act, held, prev_act, sim_ctx, clip_id, frame_id, var_id, done, hist):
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
        """Sample valid contiguous windows of length horizon+1 with no episode reset inside."""
        max_t = self.size - horizon - 2
        assert max_t > 0
        # Over-sample slightly and filter windows that cross buffer ptr or have done=True inside
        cand = int(batch_size * 1.4)
        age_t = torch.randint(0, max_t, (cand,), device=self.device)
        start_base = (self.ptr - self.size) % self.cap
        t0 = (start_base + age_t) % self.cap
        w = torch.randint(0, self.nworld, (cand,), device=self.device)
        offs = torch.arange(horizon + 1, device=self.device)[None, :]
        ts = (t0[:, None] + offs) % self.cap  # (cand, H+1)
        dones = self.done[ts[:, :-1], w[:, None]]  # (cand, H)
        valid = (~dones.any(dim=1))
        v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
        if v_idx.numel() < batch_size:
            sel = torch.arange(batch_size, device=self.device) % max(1, v_idx.numel())
            v_idx = v_idx[sel] if v_idx.numel() > 0 else torch.arange(batch_size, device=self.device)
        else:
            v_idx = v_idx[:batch_size]
        ts = ts[v_idx]
        w = w[v_idx]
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


def soft_term_prob(aux: torch.Tensor, ref_pos0: torch.Tensor, ref_quat0: torch.Tensor, softness: float = 0.05) -> torch.Tensor:
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    h_err = (ref_pos0[:, 2] - rpos[:, 2]).abs() - 0.30
    xy_err = (ref_pos0[:, :2] - rpos[:, :2]).norm(dim=-1) - 1.00
    ori_err = rotation_error_angle(matrix_from_quat(rquat), matrix_from_quat(ref_quat0)) - 0.80
    worst = torch.maximum(torch.maximum(h_err, xy_err), ori_err)
    return torch.sigmoid(worst / softness)


def verify_fk(sim: SvmBoxSim, fk: DiffFK) -> float:
    """Verify differentiable PyTorch FK against MuJoCo mj_forward to <1e-4m."""
    m = sim.robot.model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(42)
    d.qpos[:] = sim.robot.init_qpos
    d.qpos[0:3] += rng.uniform(-1.0, 1.0, 3)
    q = rng.normal(size=4)
    d.qpos[3:7] = q / np.linalg.norm(q)
    d.qpos[7:36] += rng.uniform(-0.35, 0.35, 29)
    d.qvel[:] = rng.uniform(-1.0, 1.0, m.nv)
    mujoco.mj_forward(m, d)
    mujoco.mj_subtreeVel(m, d)

    dev = next(fk.buffers()).device
    rpos = torch.tensor(d.qpos[0:3], dtype=torch.float32, device=dev)[None]
    rquat = torch.tensor(d.qpos[3:7], dtype=torch.float32, device=dev)[None]
    qj = torch.tensor(d.qpos[7:36], dtype=torch.float32, device=dev)[None]
    rlv = torch.tensor(d.qvel[0:3], dtype=torch.float32, device=dev)[None]
    rav_w = quat_apply(rquat, torch.tensor(d.qvel[3:6], dtype=torch.float32, device=dev)[None])
    vj = torch.tensor(d.qvel[6:35], dtype=torch.float32, device=dev)[None]

    p, q_out, lv, av = fk(rpos, rquat, qj, rlv, rav_w, vj)
    mj_p = np.stack([d.xpos[b] for b in fk.body_ids])
    pos_err = float(np.abs(p[0].detach().cpu().numpy() - mj_p).max())
    # Verify quat equivalence up to sign
    mj_q = np.stack([d.xquat[b] for b in fk.body_ids])
    q_np = q_out[0].detach().cpu().numpy()
    q_err = float(np.min([np.abs(q_np - mj_q).max(), np.abs(q_np + mj_q).max()]))
    # Compare per-body max abs quat dot
    q_dot_err = float((1.0 - np.abs((q_np * mj_q).sum(axis=-1))).max())
    print(f"[SVM-MC] DiffFK vs MuJoCo verification: max_pos_err={pos_err:.2e} m, max_q_dot_err={q_dot_err:.2e}")
    assert pos_err < 1e-4 and q_dot_err < 1e-4, f"DiffFK mismatch: pos={pos_err}, q={q_dot_err}"
    return pos_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="svm_mc_v1")
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--collect-steps", type=int, default=8)
    ap.add_argument("--wm-batches", type=int, default=4)
    ap.add_argument("--wm-bs", type=int, default=2048)
    ap.add_argument("--wm-horizon", type=int, default=8)
    ap.add_argument("--bptt-batches", type=int, default=4)
    ap.add_argument("--bptt-bs", type=int, default=2048)
    ap.add_argument("--bptt-horizon", type=int, default=32)
    ap.add_argument("--history-len", type=int, default=10)
    ap.add_argument("--buf-cap", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--noise", type=float, default=0.10)
    ap.add_argument("--blind-prob", type=float, default=0.15)
    ap.add_argument("--vram-frac", type=float, default=0.75)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", default="")
    ap.add_argument("--reset-iter", action="store_true")
    ap.add_argument("--grid-x-min", type=float, default=-0.8)
    ap.add_argument("--grid-x-max", type=float, default=0.8)
    ap.add_argument("--grid-y-half", type=float, default=0.8)
    ap.add_argument("--mc-start-var", type=int, default=5)
    ap.add_argument("--cat-weights", default="1.0,1.0,1.0,1.0,1.0")
    ap.add_argument("--climb-safe-blind", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.vram_frac, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / "experiments" / "supervisualmimic" / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # Build sim, FK, TerrainProbe, dataset
    sim = SvmBoxSim(args.nworld, device="cuda:0")
    # 30 canonical G1 bodies (matching PHP5 minus virtual foot contact sites)
    body_names = [
        sim.robot.model.body(i).name
        for i in range(1, sim.robot.model.nbody)
        if not sim.robot.model.body(i).name.endswith("_grip")
    ]
    fk = DiffFK(sim.robot.model, body_names, list(sim.robot.joint_names)).to(device)
    verify_fk(sim, fk)
    probe = TerrainProbe(sim.robot.model, fk, reach=0.25).to(device)
    print(f"[SVM-MC] TerrainProbe: {probe.num_points} body probe points -> {probe.dim} dims")

    cat_w = tuple(float(x) for x in args.cat_weights.split(","))
    ds = PHP5Dataset(ROOT, body_names, device, mc_start_var=args.mc_start_var, cat_weights=cat_w)

    # Soft joint limits (90% of hardware range)
    jmid = 0.5 * (sim.lo + sim.hi)
    jhalf = 0.45 * (sim.hi - sim.lo)
    rep = GenCoordRep(
        sim.robot.nu,
        sim.default_q,
        jmid - jhalf,
        jmid + jhalf,
        fk,
        dt=sim.robot.physics.control_dt,
        decimation=sim.robot.physics.decimation,
    ).to(device)

    dynamics = Dynamics(
        rep,
        num_actions=sim.robot.nu,
        sim_ctx_dim=3,
        terrain_dim=probe.dim,
        action_scale=sim.action_scale,
        action_offset=sim.default_q,
        hidden_dims=(1024, 1024, 1024),
    ).to(device)

    motion_goal_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 3 + 6)  # 670
    cmd_dim = 15
    actor = MultiEncoderAE(
        proprio_dim=rep.proprio_dim,
        history_len=args.history_len,
        motion_goal_dim=motion_goal_dim,
        grid_side=GRID_SIDE,
        cmd_dim=cmd_dim,
        action_dim=sim.robot.nu,
        latent_dim=32,
        hidden_dims=(1024, 512, 256),
        latent_bc_weight=0.1,
    ).to(device)

    critic_in = rep.rep_dim + motion_goal_dim + 3 + probe.dim
    critic = build_mlp(critic_in, (512, 256), 1).to(device)

    wm_opt = torch.optim.Adam(dynamics.parameters(), lr=args.lr)
    act_opt = torch.optim.Adam(actor.parameters(), lr=args.lr, betas=(0.9, 0.95))
    cri_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)

    # Egocentric 17x17 heightmap grid (configurable asymmetric forward lookahead!)
    ax_x = torch.linspace(args.grid_x_min, args.grid_x_max, GRID_SIDE, device=device)
    ax_y = torch.linspace(-args.grid_y_half, args.grid_y_half, GRID_SIDE, device=device)
    gy, gx = torch.meshgrid(ax_y, ax_x, indexing="ij")
    hmap_grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2)  # (289, 2)
    print(f"[SVM-MC] Heightmap grid: x=[{args.grid_x_min:.2f}, {args.grid_x_max:.2f}]m, y=[{-args.grid_y_half:.2f}, {args.grid_y_half:.2f}]m, climb_safe_blind={args.climb_safe_blind}")

    buf = RingBuffer(args.buf_cap, args.nworld, rep.rep_dim, sim.robot.nu, args.history_len, rep.proprio_dim, device)

    # Per-env state trackers
    N = args.nworld
    n_anchor = N // 2
    env_clip = torch.zeros(N, dtype=torch.long, device=device)
    env_frame = torch.zeros(N, dtype=torch.long, device=device)
    env_var = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_act = torch.zeros(N, sim.robot.nu, device=device)
    env_held_act = torch.zeros(N, sim.robot.nu, device=device)
    env_sim_ctx = torch.zeros(N, 3, device=device)  # [fric, strength, delay_frac]
    env_delay_on = torch.zeros(N, dtype=torch.bool, device=device)
    env_hist = torch.zeros(N, args.history_len, rep.proprio_dim, device=device)
    env_step_cnt = torch.zeros(N, dtype=torch.long, device=device)

    @torch.no_grad()
    def reset_envs(ids: torch.Tensor, eval_mode: str | None = None):
        k = ids.numel()
        if k == 0:
            return
        if eval_mode is None:
            cids = torch.multinomial(ds.clip_probs, k, replacement=True)
            vids = torch.randint(0, 8, (k,), device=device)
            boxes = ds.train_terrains[cids, vids]
            # Balanced RSI: 15% frame 0 (clean start), 50% uniform (full clip), 35% active (post-stand running/climbing)
            s = ds.clip_starts[cids]
            e = (ds.clip_ends[cids] - 20).clamp(min=s + 1)
            s_active = torch.minimum(s + 80, (e - 1).clamp(min=s))
            r_mode = torch.rand(k, device=device)
            frac = torch.rand(k, device=device)
            f_start = s
            f_unif = s + (frac * (e - s).float()).long()
            f_act = s_active + (frac * (e - s_active).float()).long()
            fids = torch.where(r_mode < 0.15, f_start, torch.where(r_mode < 0.65, f_unif, f_act))
            fric = 0.55 + 0.70 * torch.rand(k, device=device)
            strength = 0.85 + 0.30 * torch.rand(k, device=device)
            delay_on = torch.rand(k, device=device) < 0.50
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

        env_clip[ids] = cids
        env_var[ids] = vids
        env_frame[ids] = fids
        env_delay_on[ids] = delay_on
        env_sim_ctx[ids, 0] = fric
        env_sim_ctx[ids, 1] = strength
        env_sim_ctx[ids, 2] = delay_on.float()
        env_prev_act[ids] = 0.0
        env_held_act[ids] = 0.0
        env_step_cnt[ids] = 0

        sim.set_world_boxes(ids, boxes)
        sim.randomise_dr(ids, fric, strength)

        # Initialize robot qpos/qvel from reference clip frame (+ tiny RSI jitter in train)
        q0 = ds.qpos[fids].clone()
        v0 = ds.qvel[fids].clone()
        if eval_mode is None:
            q0[:, 0:2] += (torch.rand(k, 2, device=device) * 2.0 - 1.0) * 0.03
            q0[:, 7:36] += (torch.rand(k, 29, device=device) * 2.0 - 1.0) * 0.04
        # Convert reference world angular velocity -> MuJoCo freejoint body-frame angular velocity!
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
    def run_eval(eval_mode: str = "heldout", steps: int = 160) -> dict[str, float]:
        """Closed-loop real MuJoCo-Warp eval: first half Motion Anchor, second half Deployable Perceptive!"""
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
            hmap = grid_heights(aux[:, :3], aux[:, 3:7], hmap_grid, boxes)
            cmd = ds.vel_cmd[env_frame]
            act, _ = actor.forward_mixed(env_hist, m_goal, hmap, cmd, n_anchor=n_anchor)
            sim.step(act)
            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
            rew = rep.tracking_reward(
                naux,
                nrep,
                act,
                env_prev_act,
                ds.body_pos[env_frame],
                ds.body_quat[env_frame],
                ds.body_lv[env_frame],
                ds.body_av[env_frame],
            )
            ret_sum += rew * alive.float()
            steps_alive += alive.float()
            # Hard termination check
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
        # Re-reset into training distribution afterward & mark buffer boundary so WM never stitches across eval!
        if buf.size > 0:
            buf.done[(buf.ptr - 1) % buf.cap] = True
        reset_envs(all_ids, eval_mode=None)
        actor.train()
        return {
            "anchor_ret": float(ret_sum[:n_anchor].mean().item()),
            "anchor_steps": float(steps_alive[:n_anchor].mean().item()),
            "perc_ret": float(ret_sum[n_anchor:].mean().item()),
            "perc_steps": float(steps_alive[n_anchor:].mean().item()),
            "perc_surv": float((steps_alive[n_anchor:] >= steps - 2).float().mean().item()),
        }

    # Initial reset & warm-fill buffer
    reset_envs(torch.arange(N, device=device), eval_mode=None)
    t_start = time.time()
    best_perc = -1e9
    start_it = 1
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor"])
        dynamics.load_state_dict(ck["dynamics"])
        critic.load_state_dict(ck["critic"])
        start_it = 1 if args.reset_iter else (int(ck.get("iter", 0)) + 1)
        print(f"[SVM-MC] Resumed weights from {args.resume} -> continuing from iter {start_it}!")
    v_max = (5.0 * rep.dt) / (1.0 - 0.99)

    # Compile hot differentiable FK/probe/dynamics/reward graphs for ~3-5x speedup on Blackwell!
    if hasattr(torch, "compile"):
        probe_fn = torch.compile(probe)
        dyn_fn = torch.compile(dynamics)
        rew_fn = torch.compile(rep.tracking_reward)
    else:
        probe_fn, dyn_fn, rew_fn = probe, dynamics, rep.tracking_reward

    print(f"[SVM-MC] Starting training: nworld={N} (50/50 anchor/perceptive), iters={args.iters}, bptt_H={args.bptt_horizon}, wm_batches={args.wm_batches}, bptt_batches={args.bptt_batches}")

    for it in range(start_it, args.iters + 1):
        # 1. Collect real MuJoCo-Warp transitions
        actor.eval()
        with torch.no_grad():
            for _ in range(args.collect_steps):
                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
                boxes = ds.train_terrains[env_clip, env_var]
                m_goal = ds.motion_goal(aux, env_clip, env_frame)
                hmap = grid_heights(aux[:, :3], aux[:, 3:7], hmap_grid, boxes)
                # Blind dropout for real-G1 IRL transfer (climb-safe mode only drops flat locomotion clips!)
                if args.blind_prob > 0:
                    drop = torch.rand(N, 1, device=device) < args.blind_prob
                    if args.climb_safe_blind:
                        drop = drop & (ds.clip_cats[env_clip] == 0).unsqueeze(-1)
                    hmap = torch.where(drop, torch.zeros_like(hmap), hmap)
                cmd = ds.vel_cmd[env_frame]

                mean_act, _ = actor.forward_mixed(env_hist, m_goal, hmap, cmd, n_anchor=n_anchor)
                act = (mean_act + torch.randn_like(mean_act) * args.noise).clamp(-4.0, 4.0)
                # Apply 1-step motor delay on delayed envs
                applied = torch.where(env_delay_on[:, None], env_held_act, act)
                sim.step(applied)

                # Random lateral push (~0.5% per step -> every ~4s)
                push_m = torch.rand(N, device=device) < 0.005
                if push_m.any():
                    sim.qvel[push_m, 0:2] += (torch.rand(int(push_m.sum()), 2, device=device) * 2.0 - 1.0) * 0.40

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

                buf.push(
                    aux, rep_s, act, env_held_act, env_prev_act, env_sim_ctx,
                    env_clip, env_frame, env_var, done, env_hist
                )

                # Update normalizers online
                dynamics.state_norm.update(rep_s)
                dynamics.action_norm.update(dynamics.proc(act))
                actor.obs_norm.update(env_hist[:, -1])
                actor.motion_goal_norm.update(m_goal)
                actor.cmd_norm.update(cmd)

                env_held_act.copy_(act)
                env_prev_act.copy_(act)
                env_frame.copy_(torch.minimum(env_frame + 1, ds.clip_ends[env_clip] - 1))
                env_step_cnt += 1
                p_new = rep.proprio(nrep, env_prev_act, noisy=True)
                env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
                env_hist[:, -1].copy_(p_new)

                if done.any():
                    reset_envs(done.nonzero(as_tuple=False).squeeze(-1), eval_mode=None)

        if buf.size < args.wm_horizon + 8:
            continue

        # 2. World Model Supervised Autoregressive Rollout Update (Bryson's Rule)
        dynamics.train()
        for p in dynamics.parameters():
            p.requires_grad_(True)
        wm_loss_acc = 0.0
        pos_cm_acc = 0.0
        for _ in range(args.wm_batches):
            aux_w, rep_w, act_w, held0, ctx0, cid0, vid0 = buf.sample_wm_windows(args.wm_bs, args.wm_horizon)
            boxes_w = ds.train_terrains[cid0, vid0]
            cur_aux, cur_rep = aux_w[:, 0], rep_w[:, 0]
            cur_held = held0
            preds_aux, preds_rep = [], []
            for k in range(args.wm_horizon):
                t_feat = probe_fn(cur_aux, rep.decompose(cur_rep)[4], boxes_w)
                cur_aux, cur_rep = dyn_fn(cur_rep, act_w[:, k], cur_held, cur_aux, ctx0, t_feat)
                cur_held = act_w[:, k]
                preds_aux.append(cur_aux)
                preds_rep.append(cur_rep)
            p_aux = torch.stack(preds_aux, dim=1)
            p_rep = torch.stack(preds_rep, dim=1)
            pb = rep.loss_blocks(p_rep, p_aux)
            gb = rep.loss_blocks(rep_w[:, 1:], aux_w[:, 1:])
            tot_w = 0.0
            loss = 0.0
            for kname, wval in rep.loss_weights.items():
                sq = (pb[kname] - gb[kname]).pow(2).mean()
                ch = pb[kname].shape[-1]
                loss = loss + sq * wval * ch
                tot_w += ch
            loss = loss / tot_w
            wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0)
            wm_opt.step()
            wm_loss_acc += float(loss.item())
            pos_cm_acc += float((p_aux[:, -1, :3] - aux_w[:, -1, :3]).norm(dim=-1).mean().item() * 100.0)
        wm_loss_mean = wm_loss_acc / args.wm_batches
        wm_pos_cm = pos_cm_acc / args.wm_batches

        # 3. Actor-Critic BPTT Policy Update (32-step imagined rollouts through frozen Dynamics!)
        # Warm up world model for first 25 iters before driving BPTT
        bptt_ret_val = 0.0
        bc_loss_val = 0.0
        cri_loss_val = 0.0
        if it >= 25:
            dynamics.eval()
            for p in dynamics.parameters():
                p.requires_grad_(False)
            bptt_ret_sum, bc_loss_sum, cri_loss_sum = 0.0, 0.0, 0.0
            for _bb in range(args.bptt_batches):
                actor.train()
                critic.eval()
                for p in critic.parameters():
                    p.requires_grad_(False)

                B = args.bptt_bs
                n_anc_b = B // 2
                aux_b, rep_b, prev_a, held_b, ctx_b, cid_b, fid_b, vid_b, hist_b = buf.sample_starts(B)
                boxes_b = ds.train_terrains[cid_b, vid_b]
                last_valid_b = ds.clip_ends[cid_b] - 1

                ret = torch.zeros(B, device=device)
                aux_bc_tot = torch.zeros(B, device=device)
                surv = torch.ones(B, device=device)
                gamma = 0.99
                c_obs_list, r_list, d_list = [], [], []

                for t in range(args.bptt_horizon):
                    t_feat = probe_fn(aux_b, rep.decompose(rep_b)[4], boxes_b)
                    m_goal = ds.motion_goal(aux_b, cid_b, fid_b)
                    with torch.no_grad():
                        hmap = grid_heights(aux_b[:, :3], aux_b[:, 3:7], hmap_grid, boxes_b)
                        if args.blind_prob > 0:
                            drop = torch.rand(B, 1, device=device) < args.blind_prob
                            if args.climb_safe_blind:
                                drop = drop & (ds.clip_cats[cid_b] == 0).unsqueeze(-1)
                            hmap = torch.where(drop, torch.zeros_like(hmap), hmap)
                        cmd = ds.vel_cmd[fid_b]
                        c_obs_list.append(torch.cat([rep_b, m_goal, ctx_b, t_feat], dim=-1).detach())

                    act, aux_bc = actor.forward_mixed(hist_b, m_goal, hmap, cmd, n_anchor=n_anc_b)
                    n_aux, n_rep = dyn_fn(rep_b, act, held_b, aux_b, ctx_b, t_feat)

                    rew = rew_fn(
                        n_aux,
                        n_rep,
                        act,
                        prev_a,
                        ds.body_pos[fid_b],
                        ds.body_quat[fid_b],
                        ds.body_lv[fid_b],
                        ds.body_av[fid_b],
                    )
                    tprob = soft_term_prob(n_aux, ds.body_pos[fid_b, 0], ds.body_quat[fid_b, 0], softness=0.05)

                    ret = ret + (gamma ** t) * surv * rew
                    aux_bc_tot = aux_bc_tot + aux_bc
                    surv = surv * (1.0 - tprob)
                    r_list.append(rew.detach())
                    d_list.append(tprob.detach())

                    held_b = act
                    prev_a = act
                    aux_b, rep_b = n_aux, n_rep
                    fid_b = torch.minimum(fid_b + 1, last_valid_b)
                    p_next = rep.proprio(rep_b, prev_a, noisy=True)
                    hist_b = torch.cat([hist_b[:, 1:], p_next.unsqueeze(1)], dim=1)

                t_feat_last = probe(aux_b, rep.decompose(rep_b)[4], boxes_b)
                m_goal_last = ds.motion_goal(aux_b, cid_b, fid_b)
                c_last = torch.cat([rep_b, m_goal_last, ctx_b, t_feat_last], dim=-1)
                v_last = critic(c_last).squeeze(-1).clamp(max=v_max)
                ret = ret + (gamma ** args.bptt_horizon) * surv * v_last

                loss_actor = (-ret + aux_bc_tot).mean()
                act_opt.zero_grad(set_to_none=True)
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_value_(actor.parameters(), 0.1)
                act_opt.step()

                bptt_ret_sum += float(ret.mean().item())
                bc_loss_sum += float(aux_bc_tot[n_anc_b:].mean().item() / args.bptt_horizon)

                # Fit critic with GAE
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
                flat_x = c_obs_t.reshape(-1, c_obs_t.shape[-1])
                flat_y = gae_t.reshape(-1, 1)
                cl_acc = 0.0
                for _ in range(2):
                    perm = torch.randperm(flat_x.shape[0], device=device)
                    for chunk in perm.chunk(4):
                        cl = (critic(flat_x[chunk]) - flat_y[chunk]).pow(2).mean()
                        cri_opt.zero_grad(set_to_none=True)
                        cl.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        cri_opt.step()
                        cl_acc += float(cl.item())
                cri_loss_sum += cl_acc / 8.0
            bptt_ret_val = bptt_ret_sum / args.bptt_batches
            bc_loss_val = bc_loss_sum / args.bptt_batches
            cri_loss_val = cri_loss_sum / args.bptt_batches

        if it % 20 == 0 or it == 1:
            mins = (time.time() - t_start) / 60.0
            print(
                f"SVM-MC it {it:5d}/{args.iters} {mins:5.1f}m | "
                f"WM_loss={wm_loss_mean:.4f} pos8={wm_pos_cm:.2f}cm | "
                f"BPTT_ret={bptt_ret_val:.3f} BC={bc_loss_val:.4f} V_loss={cri_loss_val:.4f}",
                flush=True,
            )

        if it % args.eval_every == 0:
            ev_php = run_eval("heldout", steps=160)
            ev_mc = run_eval("mc", steps=160)
            ev_act = run_eval("mc_active", steps=160)
            print(
                f"  [EVAL it {it}] PHP5: anc={ev_php['anchor_ret']:.2f}({ev_php['anchor_steps']:.0f}st) "
                f"PERC={ev_php['perc_ret']:.2f}({ev_php['perc_steps']:.0f}st) | "
                f"MC: PERC={ev_mc['perc_ret']:.2f}({ev_mc['perc_steps']:.0f}st) | "
                f"MC_ACTIVE_CLIMB: anc={ev_act['anchor_ret']:.2f}({ev_act['anchor_steps']:.0f}st) "
                f"PERC={ev_act['perc_ret']:.2f}({ev_act['perc_steps']:.0f}st, surv={ev_act['perc_surv']*100:.0f}%)",
                flush=True,
            )
            score = ev_php["perc_ret"] + ev_mc["perc_ret"] + ev_act["perc_ret"]
            if score > best_perc:
                best_perc = score
                torch.save(
                    {
                        "iter": it,
                        "actor": actor.state_dict(),
                        "dynamics": dynamics.state_dict(),
                        "critic": critic.state_dict(),
                        "eval_php": ev_php,
                        "eval_mc": ev_mc,
                        "eval_mc_active": ev_act,
                        "args": vars(args),
                    },
                    out_dir / "best_perceptive.pt",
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

    print(f"=== SVM-MC DONE -> {out_dir / 'latest.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
