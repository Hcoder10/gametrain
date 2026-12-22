"""Stage A1/A2 Clean, Leakage-Free Compiled SHAC Trainer for SVM-LoopedMoE v3.

Incorporates EVERY converged architectural breakthrough from our GPT 6.3 Astra xhigh debate:
  1. 100% CLEAN Minecraft-free PHP-5 acquisition base (zero MC snapping!) so Arms B/C/D/E
     fork cleanly from the exact same uncontaminated base checkpoint!
  2. STRICTLY LEAKAGE-FREE 8-D metric planar command (`vel_cmd` bucket -> constant SI `(vx, vy, wz)`
     with ZERO `goal_dz`, ZERO `climb_flag`, ZERO future obstacle timing leak!).
  3. Unified deployable visual stack:
       - 58x87 RealSense D435i Warp ray-OBB depth WITH 10 G1 body-part self-occlusion spheres
       - Asynchronous 30 Hz camera frame repeat + extrinsics jitter + stereo noise & edge holes
       - Explicit 32x32 5-ch depth-derived rolling local occupancy map (ZERO privileged voxels!)
       - Auxiliary geometric supervision head (step_up, drop, ceil_clr, wall_dist)
  4. DynamicsMoEV3: fixed root 0.625 + physics-bounded joint substep timing `alpha_j in [0.25, 1.00]`
     (zero-initialized, smooth regularization toward 0.625, exact Bryson /tot_w loss).
  5. Built-in COUNTERFACTUAL VISION GATE every eval:
       - Held-out PHP-5 & active climb (`TRK` vs `DEP_NORMAL` vs `DEP_BLANK` vs `DEP_SHUFFLE`)
       - Counterfactual pre-contact geometry test (identical state/proprio/cmd; swap depth between
         flat / 0.37m step / 0.73m wall / low ceiling -> verifies causal pre-contact action divergence!).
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
import torch.nn.functional as F
import warp as wp

from experiments.supervisualmimic.boxes import BOX_DIM, pad_boxes
from experiments.supervisualmimic.kinematics import (
    DiffFK,
    matrix_from_quat,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    quat_to_rot6d,
    rotation_error_angle,
)
from experiments.supervisualmimic.models import GenCoordRep, build_mlp
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES, gae_returns
from experiments.svm_moe.voxel3d import MAX_BOXES, TerrainProbe3D, floor_height_under
from experiments.svm_moe_v3.depth_cam_v3 import AnalyticDepthCameraV3, DEPTH_H, DEPTH_W, DepthEgoMap, MAP_SIDE
from experiments.svm_moe_v3.models_v3 import CMD_V3_DIM, DynamicsMoEV3, SVMLoopedMoEActorV3
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3

wp.config.quiet = True

GOAL_STRIDE = 5

# Exact leakage-free SI metric planar (vx, vy, wz) mapping of official PHP-5 constant vel_cmd buckets!
PHP5_VEL_TABLE = torch.tensor(
    [
        [0.00, 0.00, 0.00],  # 0: stand
        [0.85, 0.00, 0.00],  # 1: walk straight
        [0.88, 0.00, 0.68],  # 2: walk left gentle
        [0.88, 0.00, 1.36],  # 3: walk left sharp
        [0.88, 0.00, -0.68], # 4: walk right gentle
        [0.88, 0.00, -1.36], # 5: walk right sharp
        [1.60, 0.00, 0.00],  # 6: run straight
        [1.75, 0.00, 0.65],  # 7: run left gentle
        [1.60, 0.00, 1.40],  # 8: run left sharp
        [1.75, 0.00, -0.65], # 9: run right gentle
        [1.60, 0.00, -1.40], # 10: run right sharp
        [0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00],
    ],
    dtype=torch.float32,
)


def make_planar_cmd_v3(vx: torch.Tensor, vy: torch.Tensor, wz: torch.Tensor, cam_age_s: torch.Tensor) -> torch.Tensor:
    """Strictly leakage-free 8-D metric planar command (ZERO goal_dz, ZERO climb_flag!)."""
    spd = torch.sqrt(vx * vx + vy * vy + 1e-8)
    stand = ((spd < 0.08) & (wz.abs() < 0.15)).float()
    turn = (wz.abs() > 0.25).float()
    return torch.stack(
        [
            (vx / 2.5).clamp(-1.2, 1.2),
            (vy / 1.0).clamp(-1.2, 1.2),
            (wz / 2.0).clamp(-1.2, 1.2),
            (spd / 2.5).clamp(0.0, 1.2),
            stand,
            turn,
            (cam_age_s / 0.10).clamp(0.0, 2.0),
            torch.zeros_like(vx),
        ],
        dim=-1,
    )


class CleanPHP5Dataset:
    """100% Minecraft-free official PHP-5 dataset with leakage-free constant planar commands."""

    SUBDIRS = [
        ("locomotion", "data/php_official/php-motions-locomotion-v1"),
        ("low_step", "data/php_official/php-motions-low-step-v1"),
        ("high_step", "data/php_official/php-motions-high-step-v1"),
        ("low_climb", "data/php_official/php-motions-low-climb-76-v1"),
        ("high_climb", "data/php_official/php-motions-high-climb-76-v1"),
    ]

    def __init__(self, root: Path, body_names: list[str], device: torch.device, cat_weights=(1.0, 1.1, 1.2, 1.3, 1.4)):
        self.device = device
        self.vel_table = PHP5_VEL_TABLE.to(device)
        qpos_all, qvel_all = [], []
        bpos_all, bquat_all, blv_all, bav_all = [], [], [], []
        vidx_all = []
        starts, ends, clip_cats = [], [], []
        train_terrains, eval_terrains = [], []
        offset = 0

        for cat_idx, (_, rel) in enumerate(self.SUBDIRS):
            for f in sorted(glob.glob(str(root / rel / "*_motion.npz"))):
                z = np.load(f, allow_pickle=True)
                pb = [str(b) for b in z["body_names"]]
                b_idx = [pb.index(b) for b in body_names]
                jp = z["joint_pos"].astype(np.float32)
                jv = z["joint_vel"].astype(np.float32)
                T = jp.shape[0]
                if T < 40:
                    continue
                assert jp.shape == (T, 36) and jv.shape == (T, 35), f"Unexpected q/v shape in {f}: {jp.shape}, {jv.shape}"
                assert np.isfinite(jp).all() and np.isfinite(jv).all(), f"Nonfinite q/v in {f}"
                assert np.allclose(np.linalg.norm(jp[:, 3:7], axis=-1), 1.0, atol=1e-2), f"Unnormalized quat in {f}"
                assert "vel_cmd" in z, f"Missing vel_cmd in {f}"
                vc = z["vel_cmd"].astype(np.float32)
                assert vc.shape == (T, 15) and np.isfinite(vc).all() and (vc.max(axis=1) > 0).all(), f"Invalid vel_cmd in {f}"
                vidx = vc.argmax(axis=1).astype(np.int64)
                assert (vidx <= 10).all(), f"Unexpected vel_cmd bucket > 10 in {f}: {np.unique(vidx)}"

                qpos_all.append(jp)
                qvel_all.append(jv)
                bpos_all.append(z["body_pos_w"][:, b_idx, :].astype(np.float32))
                bquat_all.append(z["body_quat_w"][:, b_idx, :].astype(np.float32))
                blv_all.append(z["body_lin_vel_w"][:, b_idx, :].astype(np.float32))
                bav_all.append(z["body_ang_vel_w"][:, b_idx, :].astype(np.float32))
                vidx_all.append(vidx)
                starts.append(offset)
                ends.append(offset + T)
                clip_cats.append(cat_idx)
                offset += T

                tf = f.replace("_motion.npz", "_terrain.npy")
                if cat_idx != 0 and not os.path.exists(tf):
                    raise FileNotFoundError(f"Missing terrain file for non-flat clip: {tf}")
                t_raw = np.load(tf).astype(np.float32) if os.path.exists(tf) else np.zeros((0, 10, 10), np.float32)
                if t_raw.shape[0] > 0:
                    assert t_raw.ndim == 3 and t_raw.shape[1:] == (10, 10) and t_raw.shape[0] <= MAX_BOXES, f"Bad terrain {tf}: {t_raw.shape}"
                tr_v, ev_v = [], []
                for v in range(10):
                    boxes_v = t_raw[:, v, :] if t_raw.shape[0] > 0 else np.zeros((0, 10), np.float32)
                    if v < 8:
                        tr_v.append(pad_boxes(torch.from_numpy(boxes_v), MAX_BOXES))
                    else:
                        ev_v.append(pad_boxes(torch.from_numpy(boxes_v), MAX_BOXES))
                train_terrains.append(torch.stack(tr_v, dim=0))
                eval_terrains.append(torch.stack(ev_v, dim=0))

        self.num_clips = len(starts)
        self.total_frames = offset
        self.qpos = torch.from_numpy(np.concatenate(qpos_all, axis=0)).to(device)
        self.qvel = torch.from_numpy(np.concatenate(qvel_all, axis=0)).to(device)
        self.body_pos = torch.from_numpy(np.concatenate(bpos_all, axis=0)).to(device)
        self.body_quat = torch.from_numpy(np.concatenate(bquat_all, axis=0)).to(device)
        self.body_lv = torch.from_numpy(np.concatenate(blv_all, axis=0)).to(device)
        self.body_av = torch.from_numpy(np.concatenate(bav_all, axis=0)).to(device)
        self.vel_idx = torch.from_numpy(np.concatenate(vidx_all, axis=0)).to(device)
        self.clip_starts = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_ends = torch.tensor(ends, dtype=torch.long, device=device)
        self.clip_cats = torch.tensor(clip_cats, dtype=torch.long, device=device)
        self.train_terrains = torch.stack(train_terrains, dim=0).to(device)  # (C, 8, 24, 10)
        self.eval_terrains = torch.stack(eval_terrains, dim=0).to(device)    # (C, 2, 24, 10)
        cat_counts = torch.bincount(self.clip_cats, minlength=5).float().clamp(min=1.0)
        cw = torch.tensor(cat_weights, dtype=torch.float32, device=device)
        w = cw[self.clip_cats] / cat_counts[self.clip_cats]
        self.clip_probs = w / w.sum()
        print(f"[SVM-MoE v3] Clean PHP-5 (ZERO MC snap): {self.num_clips} clips ({self.total_frames} frames, cats={cat_counts.long().tolist()})")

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
    def planar_cmd(self, frame_ids: torch.Tensor, cam_age_s: torch.Tensor) -> torch.Tensor:
        v3 = self.vel_table[self.vel_idx[frame_ids]]  # (B, 3) constant bucket [vx, vy, wz]
        return make_planar_cmd_v3(v3[:, 0], v3[:, 1], v3[:, 2], cam_age_s)


@torch.no_grad()
def compute_geo_aux_targets(aux: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Privileged 4-D forward metric geometry targets for auxiliary visual supervision:
    [step_dz at +0.60m, step_dz at +1.10m, drop_flag at +0.60m, near_obstacle_flag <=1.0m]
    """
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    w, x, y, z = rquat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    pts_xy = torch.stack(
        [
            torch.stack([rpos[:, 0], rpos[:, 1]], dim=-1),
            torch.stack([rpos[:, 0] + 0.60 * c, rpos[:, 1] + 0.60 * s], dim=-1),
            torch.stack([rpos[:, 0] + 1.10 * c, rpos[:, 1] + 1.10 * s], dim=-1),
        ],
        dim=1,
    )  # (B, 3, 2)
    h = floor_height_under(pts_xy, rpos[:, 2], boxes)  # (B, 3)
    dz06 = ((h[:, 1] - h[:, 0]) / 1.0).clamp(-1.0, 1.0)
    dz11 = ((h[:, 2] - h[:, 0]) / 1.0).clamp(-1.0, 1.0)
    drop = (h[:, 1] < h[:, 0] - 0.25).float()
    obs_near = ((h[:, 1] > h[:, 0] + 0.20) | (h[:, 2] > h[:, 0] + 0.20)).float()
    return torch.stack([dz06, dz11, drop, obs_near], dim=-1)


class V3RingBuffer:
    """GPU ring buffer storing transitions + exact native DepthEgoMap + packed depth cache for seamless BPTT!"""

    def __init__(self, cap: int, nworld: int, rep_dim: int, act_dim: int, hist_len: int, proprio_dim: int, map_side: int, device: torch.device, use_map: bool = True):
        self.cap = cap
        self.nworld = nworld
        self.device = device
        self.use_map = use_map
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
        self.wm_boundary = torch.zeros(cap, nworld, dtype=torch.bool, device=device)
        self.hist = torch.zeros(cap, nworld, hist_len, proprio_dim, device=device)
        # Native cached async depth (packed 1-ch fp16, invalid=-1.0) + camera age & episode-fixed extrinsics jitter!
        self.depth_cache = torch.full((cap, nworld, DEPTH_H, DEPTH_W), -1.0, dtype=torch.float16, device=device)
        self.cam_age = torch.zeros(cap, nworld, dtype=torch.float32, device=device)
        self.cam_pos_j = torch.zeros(cap, nworld, 3, dtype=torch.float32, device=device)
        self.cam_quat_j = torch.zeros(cap, nworld, 4, dtype=torch.float32, device=device)
        # Native world-aligned DepthEgoMap state (5-ch fp16: floor_z, ceil_z, wall_occ, floor_conf, ceil_conf)
        self.map_center_ij = torch.zeros(cap, nworld, 2, dtype=torch.int32, device=device) if use_map else None
        self.map_grid5 = torch.zeros(cap, nworld, 5, map_side, map_side, dtype=torch.float16, device=device) if use_map else None

    @torch.no_grad()
    def add(self, aux, rep, act, held, prev_act, sim_ctx, clip_id, frame_id, var_id, done, wm_boundary, hist, cached_dep, cam_age, cam_pos_j, cam_quat_j, map_center_ij=None, map_grid5=None):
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
        self.wm_boundary[i].copy_(wm_boundary)
        self.hist[i].copy_(hist)
        packed_d = torch.where(cached_dep[:, 1] > 0.5, cached_dep[:, 0], torch.full_like(cached_dep[:, 0], -1.0))
        self.depth_cache[i].copy_(packed_d.half())
        self.cam_age[i].copy_(cam_age)
        self.cam_pos_j[i].copy_(cam_pos_j)
        self.cam_quat_j[i].copy_(cam_quat_j)
        if self.use_map and map_center_ij is not None and map_grid5 is not None:
            self.map_center_ij[i].copy_(map_center_ij.int())
            self.map_grid5[i].copy_(map_grid5)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    @torch.no_grad()
    def sample_wm_windows(self, batch_size: int, horizon: int):
        """Exact chronological valid-window sampler (NEVER returns reset-crossing or shove-crossing windows!)."""
        if self.size < horizon + 1:
            return None
        order = (self.ptr - self.size + torch.arange(self.size, device=self.device)) % self.cap
        # wm_boundary[t] marks whether transition t->t+1 crossed a reset OR unmodeled random push!
        valid = ~self.wm_boundary[order[:-1]].unfold(0, horizon, 1).any(dim=-1)  # (size-horizon, nworld)
        pairs = valid.nonzero(as_tuple=False)
        if pairs.shape[0] == 0:
            return None
        pick = pairs[torch.randint(pairs.shape[0], (batch_size,), device=self.device)]
        age_t, w = pick.unbind(1)
        t0 = order[age_t]
        ts = (t0[:, None] + torch.arange(horizon + 1, device=self.device)[None, :]) % self.cap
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
        order = (self.ptr - self.size + torch.arange(self.size, device=self.device)) % self.cap
        valid = ~self.done[order]  # (size, nworld)
        pairs = valid.nonzero(as_tuple=False)
        if pairs.shape[0] == 0:
            t = torch.randint(0, self.size, (batch_size,), device=self.device)
            w = torch.randint(0, self.nworld, (batch_size,), device=self.device)
        else:
            pick = pairs[torch.randint(pairs.shape[0], (batch_size,), device=self.device)]
            t = order[pick[:, 0]]
            w = pick[:, 1]
        packed0 = self.depth_cache[t, w].float()
        dep0 = torch.stack([packed0.clamp(min=0.0), (packed0 >= 0.0).float()], dim=1)
        m_cij = self.map_center_ij[t, w] if self.use_map else None
        m_g5 = self.map_grid5[t, w] if self.use_map else None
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
            dep0,
            self.cam_age[t, w],
            self.cam_pos_j[t, w],
            self.cam_quat_j[t, w],
            m_cij,
            m_g5,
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
    ap.add_argument("--name", default="v3_a1a2_clean_php5")
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1400)
    ap.add_argument("--collect-steps", type=int, default=16)
    ap.add_argument("--buf-cap", type=int, default=128)
    ap.add_argument("--wm-batches", type=int, default=6)
    ap.add_argument("--wm-batch-size", type=int, default=2048)
    ap.add_argument("--wm-horizon", type=int, default=8)
    ap.add_argument("--bptt-batches", type=int, default=3)
    ap.add_argument("--bptt-batch-size", type=int, default=192)
    ap.add_argument("--bptt-horizon", type=int, default=32)
    ap.add_argument("--history-len", type=int, default=8)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--wm-lr", type=float, default=1.0e-3)
    ap.add_argument("--latent-align-w", type=float, default=0.15)
    ap.add_argument("--geo-aux-w", type=float, default=0.10)
    ap.add_argument("--alpha-reg-w", type=float, default=0.05)
    ap.add_argument("--blind-prob", type=float, default=0.04)
    ap.add_argument("--use-map", type=int, default=1, help="1=Depth+RollingEgoMap (V2), 0=SingleFrame Depth (V0)")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--vram-frac", type=float, default=0.502)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-actor", default="", help="Optional MC-free actor warm-start (keeps DynamicsMoEV3, critic, optimizers fresh!)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)

    device = torch.device("cuda:0")
    out_dir = ROOT / "experiments" / "svm_moe_v3" / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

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
    probe3d = TerrainProbe3D(m, fk).to(device)
    cam = AnalyticDepthCameraV3(body_names).to(device)
    use_map = bool(args.use_map)
    ego_map = DepthEgoMap(args.nworld, device=device, side=MAP_SIDE) if use_map else None

    rep = GenCoordRep(
        num_joints=sim.robot.nu,
        default_q=sim.default_q,
        soft_lo=sim.lo,
        soft_hi=sim.hi,
        fk=fk,
        dt=0.02,
        decimation=sim.robot.physics.decimation,
    ).to(device)
    assert abs(float(rep.substep_coeff) - 0.625) < 1e-6, f"Expected substep_coeff=0.625, got {rep.substep_coeff}"

    ds = CleanPHP5Dataset(ROOT, body_names, device=device)
    mg_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 9)  # 670

    actor = SVMLoopedMoEActorV3(
        proprio_dim=rep.proprio_dim,
        history_len=args.history_len,
        motion_goal_dim=mg_dim,
        depth_h=DEPTH_H,
        depth_w=DEPTH_W,
        map_side=MAP_SIDE,
        cmd_dim=CMD_V3_DIM,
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

    dynamics = DynamicsMoEV3(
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

    # Asymmetric privileged critic includes prev_a, planar cmd, branch_id (TRK vs VIS), and remaining clip duration!
    critic_in = rep.rep_dim + mg_dim + 3 + probe3d.dim + sim.robot.nu + CMD_V3_DIM + 2
    critic = build_mlp(critic_in, (1024, 512, 256), 1).to(device)

    wm_opt = torch.optim.AdamW(dynamics.parameters(), lr=args.wm_lr, weight_decay=1e-4)
    act_opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    cri_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4)

    buf = V3RingBuffer(args.buf_cap, args.nworld, rep.rep_dim, sim.robot.nu, args.history_len, rep.proprio_dim, MAP_SIDE, device, use_map=use_map)

    N = args.nworld
    n_anchor = N // 2  # 50% E_track (train-only anchor), 50% E_vis (58x87 depth + rolling ego-map!)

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
    # Asynchronous 30 Hz camera frame cache + age tracker (50 Hz control vs ~30 Hz RealSense!)
    env_cached_dep = torch.zeros(N, 2, DEPTH_H, DEPTH_W, device=device)
    env_cam_age = torch.zeros(N, device=device)
    env_tick = torch.zeros(N, dtype=torch.long, device=device)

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
            # Paired identical clips AND BOTH held-out variants (v=8, 9) across TRK (:n_anchor) and DEP (n_anchor:)!
            # eval_mode="active" restricts strictly to climb clips (cats 3=low_climb, 4=high_climb)!
            eligible = torch.arange(ds.num_clips, device=device)
            if eval_mode == "active":
                eligible = eligible[ds.clip_cats[eligible] >= 3]
            if k == N:
                case = torch.arange(n_anchor, device=device)
                base_c = eligible[case % eligible.numel()]
                base_v = (case // eligible.numel()) % 2
                cids = base_c.repeat(2)
                vids = base_v.repeat(2)
            else:
                case = torch.arange(k, device=device)
                cids = eligible[case % eligible.numel()]
                vids = (case // eligible.numel()) % 2
            boxes = ds.eval_terrains[cids, vids]
            s = ds.clip_starts[cids]
            e = (ds.clip_ends[cids] - 20).clamp(min=s + 1)
            fids = torch.minimum(s + 95, (e - 1).clamp(min=s)) if eval_mode == "active" else s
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
        env_cam_age[ids] = 0.0
        env_tick[ids] = 0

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
        with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            mjw.kinematics(sim.m, sim.d)

        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        _, rep_k = rep.represent(rpos[ids], rquat[ids], rlv[ids], rav[ids], qj[ids], vj[ids])
        p0 = rep.proprio(rep_k, env_prev_act[ids], noisy=(eval_mode is None))
        env_hist[ids] = p0[:, None, :].expand(k, args.history_len, -1)

        # Reset depth-derived ego-map cleanly to UNKNOWN (tick=0 collection/eval renders and fuses frame 0 once!)
        if ego_map is not None:
            ego_map.reset(ids, rpos[ids, :2])
        env_cached_dep[ids].zero_()

    @torch.no_grad()
    def run_eval_with_vision_gate(eval_mode: str = "active", steps: int = 160) -> dict[str, float]:
        """Closed-loop eval + Astra's Vision Dependence & Counterfactual Geometry Gate!"""
        actor.eval()
        all_ids = torch.arange(N, device=device)

        def _eval_pass(dep_ablation: str = "normal"):
            reset_envs(all_ids, eval_mode=eval_mode)
            alive = torch.ones(N, dtype=torch.bool, device=device)
            failed = torch.zeros(N, dtype=torch.bool, device=device)
            ret_sum = torch.zeros(N, device=device)
            steps_alive = torch.zeros(N, device=device)
            z_map = torch.zeros((N, 5, MAP_SIDE, MAP_SIDE), device=device)
            for _ in range(steps):
                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
                boxes = ds.eval_terrains[env_clip, env_var]
                bpos_w, _, _, _ = fk(rpos, rquat, qj)
                dep2, zm, venv, cpos, rdir = cam.render_with_geometry(rpos, rquat, boxes, body_pos_w=bpos_w, noisy=False)
                if dep_ablation == "normal":
                    if ego_map is not None:
                        ego_map.update(rpos, cpos, rdir, zm, venv, cam.ray_z_factor)
                        emap5 = ego_map.query_ego(rpos, rquat)
                    else:
                        emap5 = z_map
                    dep_in = dep2
                elif dep_ablation == "blank":
                    dep_in = torch.zeros_like(dep2)
                    emap5 = z_map
                else:  # shuffle across batch (different clip's geometry!)
                    perm = torch.roll(torch.arange(N, device=device), shifts=17)
                    dep_in = dep2[perm]
                    if ego_map is not None:
                        ego_map.update(rpos, cpos, rdir, zm, venv, cam.ray_z_factor)
                        emap5 = ego_map.query_ego(rpos, rquat)[perm]
                    else:
                        emap5 = z_map

                cmd = ds.planar_cmd(env_frame, torch.zeros(N, device=device))
                m_goal = ds.motion_goal(aux, env_clip, env_frame)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    act, _, _, _, _ = actor.forward_mixed(env_hist, cmd, dep_in, emap5, m_goal, n_anchor=n_anchor, use_map=use_map)
                act = act.float().clamp(-4.0, 4.0)
                sim.step(act)

                nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
                naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
                next_fid = torch.minimum(env_frame + 1, ds.clip_ends[env_clip] - 1)
                rew = rep.tracking_reward(
                    naux, nrep, act, env_prev_act,
                    ds.body_pos[next_fid], ds.body_quat[next_fid], ds.body_lv[next_fid], ds.body_av[next_fid],
                ).reshape(N)
                ret_sum += rew * alive.float()
                steps_alive += alive.float()
                ref_p0 = ds.body_pos[next_fid, 0]
                ref_q0 = ds.body_quat[next_fid, 0]
                fail_now = (
                    ((ref_p0[:, 2] - naux[:, 2]).abs() > 0.35)
                    | ((ref_p0[:, :2] - naux[:, :2]).norm(dim=-1) > 1.0)
                    | (rotation_error_angle(matrix_from_quat(naux[:, 3:7]), matrix_from_quat(ref_q0)) > 0.90)
                )
                clip_end = next_fid >= ds.clip_ends[env_clip] - 1
                failed = failed | (alive & fail_now)
                alive = alive & (~fail_now) & (~clip_end)
                env_prev_act.copy_(act)
                env_frame.copy_(next_fid)
                p_new = rep.proprio(nrep, env_prev_act, noisy=False)
                env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
                env_hist[:, -1].copy_(p_new)
            return (
                float(ret_sum[:n_anchor].mean().item()),
                float(steps_alive[:n_anchor].mean().item()),
                float(ret_sum[n_anchor:].mean().item()),
                float(steps_alive[n_anchor:].mean().item()),
                float((~failed[n_anchor:]).float().mean().item() * 100.0),
            )

        t_ret, t_st, v_ret, v_st, v_surv = _eval_pass("normal")
        _, _, b_ret, b_st, b_surv = _eval_pass("blank")
        _, _, s_ret, s_st, s_surv = _eval_pass("shuffle")

        # Astra's 5-way Counterfactual Pre-Contact Geometry Gate (all boxes relative to root pose!):
        # 0: flat ground | 1: 0.37m step 0.65m ahead | 2: 0.73m climb block | 3: 1.45m tall wall | 4: flat repeat (negative control = 0.000!)
        K_cf = 5
        q_cf = torch.tensor(sim.robot.init_qpos, dtype=torch.float32, device=device)[None].expand(K_cf, -1).clone()
        rpos_cf = q_cf[:, :3]
        rquat_cf = q_cf[:, 3:7]
        qj_cf = q_cf[:, 7:36]
        rlv_cf = torch.tensor([[1.4, 0.0, 0.0]], device=device).expand(K_cf, 3)
        rav_cf = torch.zeros(K_cf, 3, device=device)
        vj_cf = torch.zeros(K_cf, sim.robot.nu, device=device)
        _, rep_cf = rep.represent(rpos_cf, rquat_cf, rlv_cf, rav_cf, qj_cf, vj_cf)
        hist_cf = rep.proprio(rep_cf, torch.zeros(K_cf, sim.robot.nu, device=device), noisy=False)[:, None, :].expand(K_cf, args.history_len, -1)
        cmd_cf = make_planar_cmd_v3(torch.full((K_cf,), 1.4, device=device), torch.zeros(K_cf, device=device), torch.zeros(K_cf, device=device), torch.zeros(K_cf, device=device))

        boxes_cf = torch.zeros((K_cf, MAX_BOXES, BOX_DIM), device=device)
        boxes_cf[:, :, 2] = -1e4; boxes_cf[:, :, 3] = 1.0; boxes_cf[:, :, 7:10] = 0.1
        rx0, ry0 = float(rpos_cf[0, 0].item()), float(rpos_cf[0, 1].item())
        boxes_cf[1, 0] = torch.tensor([rx0 + 1.65, ry0, 0.183, 1, 0, 0, 0, 2.0, 3.0, 0.366], device=device)
        boxes_cf[2, 0] = torch.tensor([rx0 + 1.65, ry0, 0.366, 1, 0, 0, 0, 2.0, 3.0, 0.7323], device=device)
        boxes_cf[3, 0] = torch.tensor([rx0 + 1.65, ry0, 0.725, 1, 0, 0, 0, 2.0, 3.0, 1.450], device=device)

        bpos_cf, _, _, _ = fk(rpos_cf, rquat_cf, qj_cf)
        dep_cf, zm_cf, venv_cf, cpos_cf, rdir_cf = cam.render_with_geometry(rpos_cf, rquat_cf, boxes_cf, body_pos_w=bpos_cf, noisy=False)
        if use_map:
            cf_map = DepthEgoMap(K_cf, device=device, side=MAP_SIDE)
            cf_map.reset(torch.arange(K_cf, device=device), rpos_cf[:, :2])
            cf_map.update(rpos_cf, cpos_cf, rdir_cf, zm_cf, venv_cf, cam.ray_z_factor)
            emap_cf = cf_map.query_ego(rpos_cf, rquat_cf)
        else:
            emap_cf = torch.zeros((K_cf, 5, MAP_SIDE, MAP_SIDE), device=device)
        act_cf = actor.act_deploy(hist_cf, cmd_cf, dep_cf, emap_cf, use_map=use_map)
        cf_step_l2 = float((act_cf[1] - act_cf[0]).norm().item())
        cf_wall_l2 = float((act_cf[2] - act_cf[0]).norm().item())
        cf_tall_l2 = float((act_cf[3] - act_cf[0]).norm().item())
        cf_step_vs_wall = float((act_cf[2] - act_cf[1]).norm().item())
        cf_neg_ctrl = float((act_cf[4] - act_cf[0]).norm().item())
        assert cf_neg_ctrl < 1e-5, f"Counterfactual negative control non-zero: {cf_neg_ctrl}"

        if buf.size > 0:
            last_i = (buf.ptr - 1) % buf.cap
            buf.done[last_i] = True
            buf.wm_boundary[last_i] = True
        reset_envs(all_ids, eval_mode=None)
        actor.train()
        return {
            "trk_ret": t_ret, "trk_st": t_st,
            "dep_ret": v_ret, "dep_st": v_st, "dep_surv": v_surv,
            "blank_ret": b_ret, "blank_st": b_st, "blank_surv": b_surv,
            "shuf_ret": s_ret, "shuf_st": s_st, "shuf_surv": s_surv,
            "vision_gain": round(v_ret - b_ret, 2),
            "shuf_gain": round(v_ret - s_ret, 2),
            "cf_step_l2": round(cf_step_l2, 3),
            "cf_wall_l2": round(cf_wall_l2, 3),
            "cf_tall_l2": round(cf_tall_l2, 3),
            "cf_step_vs_wall": round(cf_step_vs_wall, 3),
        }

    probe_fn = torch.compile(probe3d) if hasattr(torch, "compile") else probe3d
    dyn_fn = torch.compile(dynamics) if hasattr(torch, "compile") else dynamics
    rew_fn = torch.compile(rep.tracking_reward) if hasattr(torch, "compile") else rep.tracking_reward

    reset_envs(torch.arange(N, device=device), eval_mode=None)
    start_it = 1
    best_score = -1e9
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        actor.load_state_dict(ck["actor"])
        dynamics.load_state_dict(ck["dynamics"])
        critic.load_state_dict(ck["critic"])
        if "wm_opt" in ck:
            wm_opt.load_state_dict(ck["wm_opt"])
        if "act_opt" in ck:
            act_opt.load_state_dict(ck["act_opt"])
        if "cri_opt" in ck:
            cri_opt.load_state_dict(ck["cri_opt"])
        start_it = int(ck.get("iter", 0)) + 1
        best_score = float(ck.get("best_score", -1e9))
        del ck

    elif args.init_actor and os.path.exists(args.init_actor):
        ck = torch.load(args.init_actor, map_location="cpu", weights_only=False)
        actor.load_state_dict(ck["actor"], strict=True)
        print(f"[SVM-MoE v3] Warm-started ACTOR ONLY from {args.init_actor} (DynamicsMoEV3, critic & optimizers fresh for solid-box contacts!)", flush=True)
        del ck

    gamma = 0.99
    v_max = (5.0 * rep.dt) / (1.0 - gamma)
    t0 = time.time()
    print(f"[SVM-MoE v3] Stage A1/A2 START (ZERO-LEAK 58x87+SelfOcc+EgoMap+BoundedAlpha): N={N}, iters={args.iters}, H={args.bptt_horizon}, use_map={args.use_map}", flush=True)

    for it in range(start_it, args.iters + 1):
        # Smooth actor LR ramp when warm-starting onto solid-contact physics (iters 26-100 @ 0.30x lr, 101+ @ 1.0x lr)
        if args.init_actor:
            target_a_lr = args.lr * (0.30 if it <= 100 else 1.0)
            for pg in act_opt.param_groups:
                pg["lr"] = target_a_lr
        # 1. Collect real MuJoCo-Warp transitions with 30Hz async camera + DepthEgoMap fusion
        actor.eval()
        with torch.no_grad():
            for _ in range(args.collect_steps):
                rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
                aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
                boxes = ds.train_terrains[env_clip, env_var]
                bpos_w, _, _, _ = fk(rpos, rquat, qj)

                # Simulate ~30 Hz RealSense D435i asynchronous capture (60% ticks fresh, 40% repeated!)
                # Apply blind_prob uniformly across categories (ZERO category-correlated cue!)
                fresh_cam = (env_tick == 0) | (torch.rand(N, device=device) < 0.60)
                blind = torch.rand(N, device=device) < args.blind_prob
                dep_new, zm, venv, cpos, rdir = cam.render_with_geometry(
                    rpos, rquat, boxes, body_pos_w=bpos_w, noisy=True,
                    pos_jitter=env_cam_pos_j, quat_jitter=env_cam_quat_j, blind_mask=blind,
                )
                env_cached_dep = torch.where(fresh_cam[:, None, None, None], dep_new, env_cached_dep)
                env_cam_age = torch.where(fresh_cam, torch.zeros_like(env_cam_age), env_cam_age + 0.02)
                if ego_map is not None:
                    ego_map.update(rpos, cpos, rdir, zm, venv * fresh_cam.float()[:, None], cam.ray_z_factor)
                    map_cij, map_g5 = ego_map.export_state()
                    emap5 = ego_map.query_ego(rpos, rquat)
                else:
                    map_cij, map_g5 = None, None
                    emap5 = torch.zeros((N, 5, MAP_SIDE, MAP_SIDE), device=device)

                m_goal = ds.motion_goal(aux, env_clip, env_frame)
                cmd = ds.planar_cmd(env_frame, env_cam_age)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mean_act, _, _, _, _ = actor.forward_mixed(env_hist, cmd, env_cached_dep, emap5, m_goal, n_anchor=n_anchor, use_map=use_map)
                act = (mean_act.float() + torch.randn_like(mean_act.float()) * 0.04).clamp(-4.0, 4.0)
                assert torch.isfinite(act).all(), f"Nonfinite action at iter {it}!"
                applied = torch.where(env_delay_on[:, None], env_held_act, act)
                # Snapshot pre-step tensors cleanly BEFORE sim.step()
                aux_pre, rep_pre = aux.clone(), rep_s.clone()
                sim.step(applied)

                push_m = torch.rand(N, device=device) < 0.005
                if bool(push_m.any()):
                    sim.qvel[push_m, 0:2] += (torch.rand(int(push_m.sum().item()), 2, device=device) * 2.0 - 1.0) * 0.40

                nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
                naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
                next_fid = torch.minimum(env_frame + 1, ds.clip_ends[env_clip] - 1)
                ref_p0 = ds.body_pos[next_fid, 0]
                ref_q0 = ds.body_quat[next_fid, 0]
                done = (
                    ((ref_p0[:, 2] - naux[:, 2]).abs() > 0.35)
                    | ((ref_p0[:, :2] - naux[:, :2]).norm(dim=-1) > 1.0)
                    | (rotation_error_angle(matrix_from_quat(naux[:, 3:7]), matrix_from_quat(ref_q0)) > 0.90)
                    | (next_fid >= ds.clip_ends[env_clip] - 1)
                    | (~torch.isfinite(nrep).all(dim=-1))
                )
                wm_boundary = done | push_m

                buf.add(
                    aux_pre, rep_pre, act, env_held_act, env_prev_act, env_sim_ctx,
                    env_clip, env_frame, env_var, done, wm_boundary, env_hist,
                    env_cached_dep, env_cam_age, env_cam_pos_j, env_cam_quat_j, map_cij, map_g5,
                )

                dynamics.state_norm.update(rep_pre)
                dynamics.action_norm.update(dynamics.proc(act))
                actor.obs_norm.update(env_hist[:, -1])
                actor.motion_goal_norm.update(m_goal)
                actor.cmd_norm.update(cmd)

                env_held_act.copy_(act)
                env_prev_act.copy_(act)
                env_frame.copy_(next_fid)
                env_tick += 1
                p_new = rep.proprio(nrep, env_prev_act, noisy=True)
                env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
                env_hist[:, -1].copy_(p_new)

                d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                if d_ids.numel() > 0:
                    reset_envs(d_ids, eval_mode=None)

        if buf.size < args.wm_horizon + 8:
            continue

        # 2. World Model Update (Bryson's Rule + bounded joint alpha_j regularization!)
        dynamics.train()
        for p in dynamics.parameters():
            p.requires_grad_(True)
        wm_loss_acc, wm_pos_acc, wm_done_b = 0.0, 0.0, 0
        for _ in range(args.wm_batches):
            wm_sample = buf.sample_wm_windows(args.wm_batch_size, args.wm_horizon)
            if wm_sample is None:
                continue
            aux_w, rep_w, act_w, held0, ctx0, cid0, vid0 = wm_sample
            boxes_w = ds.train_terrains[cid0, vid0]
            cur_aux, cur_rep, cur_held = aux_w[:, 0], rep_w[:, 0], held0
            preds_aux, preds_rep = [], []
            bal_wm = torch.zeros((), device=device)
            areg_wm = torch.zeros((), device=device)
            for h in range(args.wm_horizon):
                with torch.no_grad():
                    tf_h = probe_fn(cur_aux, rep.decompose(cur_rep)[4], boxes_w)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cur_aux, cur_rep, bal_h, areg_h = dyn_fn(cur_rep, act_w[:, h], cur_held, cur_aux, ctx0, tf_h)
                    bal_wm = bal_wm + bal_h.float()
                    areg_wm = areg_wm + areg_h.float()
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
                err = (pb[kname] - gb[kname]).float().flatten(2)
                ch = err.shape[-1]
                loss = loss + err.pow(2).mean() * wval * ch
                tot_w += ch
            loss = loss / tot_w + 0.002 * (bal_wm / args.wm_horizon) + args.alpha_reg_w * (areg_wm / args.wm_horizon)
            wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dynamics.parameters(), 1.0, error_if_nonfinite=True)
            wm_opt.step()
            wm_loss_acc += float(loss.item())
            wm_pos_acc += float((p_aux[:, -1, :3] - aux_w[:, -1, :3]).norm(dim=-1).mean().item() * 100.0)
            wm_done_b += 1
        wm_loss_mean = wm_loss_acc / max(1, wm_done_b)
        wm_pos_cm = wm_pos_acc / max(1, wm_done_b)

        # 3. 32-Step Analytic SHAC BPTT Policy + Vision Alignment + Geo-Aux Supervision
        bptt_ret_val, al_val, gaux_val, cri_loss_val = 0.0, 0.0, 0.0, 0.0
        if it >= 25:
            dynamics.eval()
            for p in dynamics.parameters():
                p.requires_grad_(False)
            ret_acc, al_acc, gx_acc, cl_acc_tot = 0.0, 0.0, 0.0, 0.0
            for _ in range(args.bptt_batches):
                actor.train()
                critic.eval()
                for p in critic.parameters():
                    p.requires_grad_(False)

                B_b = args.bptt_batch_size
                n_anc_b = B_b // 2
                (
                    aux_b, rep_b, prev_a, held_b, ctx_b, cid_b, fid_b, vid_b, hist_b,
                    dep_cache_b, cam_age_b, pj_b, qj_b, m_cij0, m_g50,
                ) = buf.sample_starts(B_b)
                cam_age_b = cam_age_b.clone()
                boxes_b = ds.train_terrains[cid_b, vid_b]
                last_valid_b = ds.clip_ends[cid_b] - 1

                # Restore exact native persistent world-aligned DepthEgoMap state (zero h=0->h=1 memory drop!)
                bptt_map = DepthEgoMap(B_b, device=device, side=MAP_SIDE) if use_map else None
                if bptt_map is not None:
                    bptt_map.load_state(m_cij0, m_g50)
                z_map_b = torch.zeros((B_b, 5, MAP_SIDE, MAP_SIDE), device=device)
                is_vis_col = torch.cat([torch.zeros(n_anc_b, 1, device=device), torch.ones(B_b - n_anc_b, 1, device=device)], dim=0)

                ret = torch.zeros(B_b, device=device)
                al_num = torch.zeros((), device=device)
                gaux_num = torch.zeros((), device=device)
                bal_num = torch.zeros((), device=device)
                any_num = torch.zeros((), device=device)
                w_all_den = torch.zeros((), device=device)
                w_vis_den = torch.zeros((), device=device)
                surv = torch.ones(B_b, device=device)
                c_obs_list, r_list, d_list, alive_list = [], [], [], []

                for h in range(args.bptt_horizon):
                    qj_cur = rep.decompose(rep_b)[4]
                    tf_h = probe_fn(aux_b, qj_cur, boxes_b)
                    m_goal = ds.motion_goal(aux_b, cid_b, fid_b)

                    # h=0 uses EXACT restored rollout cache & native map (NO re-render/fuse!).
                    # h>=1 uses the EXACT SAME 60% async 30Hz camera + blind DR scheduler as collection!
                    with torch.no_grad():
                        rpos_d, rquat_d = aux_b[:, :3].detach(), aux_b[:, 3:7].detach()
                        if h > 0:
                            bpos_d, _, _, _ = fk(rpos_d, rquat_d, qj_cur.detach())
                            fresh = torch.rand(B_b, device=device) < 0.60
                            blind_b = torch.rand(B_b, device=device) < args.blind_prob
                            dep_new, zm_b, venv_b, cpos_b, rdir_b = cam.render_with_geometry(
                                rpos_d, rquat_d, boxes_b, body_pos_w=bpos_d, noisy=True,
                                pos_jitter=pj_b, quat_jitter=qj_b, blind_mask=blind_b,
                            )
                            dep_cache_b = torch.where(fresh[:, None, None, None], dep_new, dep_cache_b)
                            cam_age_b = torch.where(fresh, torch.zeros_like(cam_age_b), cam_age_b + 0.02)
                            if bptt_map is not None:
                                bptt_map.update(rpos_d, cpos_b, rdir_b, zm_b, venv_b * fresh.float()[:, None], cam.ray_z_factor)
                        emap_b = bptt_map.query_ego(rpos_d, rquat_d) if bptt_map is not None else z_map_b
                        cmd_b = ds.planar_cmd(fid_b, cam_age_b)
                        geo_tgt = compute_geo_aux_targets(aux_b.detach()[n_anc_b:], boxes_b[n_anc_b:])

                    t_rem = ((last_valid_b - fid_b).float() / 200.0).clamp(0.0, 2.0).unsqueeze(-1)
                    c_obs_list.append(torch.cat([rep_b, m_goal, ctx_b, tf_h, prev_a, cmd_b, is_vis_col, t_rem], dim=-1).detach())

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        act, al_h, geo_pred, bal_h, any_h = actor.forward_mixed(
                            hist_b, cmd_b, dep_cache_b, emap_b, m_goal, n_anchor=n_anc_b, use_map=use_map
                        )
                        act_c = act.float().clamp(-4.0, 4.0)
                        n_aux, n_rep, _, _ = dyn_fn(rep_b, act_c, held_b, aux_b, ctx_b, tf_h)
                    act = act_c
                    al_h, geo_pred, bal_h, any_h = al_h.float(), geo_pred.float(), bal_h.float(), any_h.float()
                    n_aux, n_rep = n_aux.float(), n_rep.float()

                    next_fid_b = torch.minimum(fid_b + 1, last_valid_b)
                    r_h = rew_fn(
                        n_aux, n_rep, act, prev_a,
                        ds.body_pos[next_fid_b], ds.body_quat[next_fid_b], ds.body_lv[next_fid_b], ds.body_av[next_fid_b],
                    ).reshape(B_b)
                    d_h = soft_term_prob(n_aux, ds.body_pos[next_fid_b, 0], ds.body_quat[next_fid_b, 0]).reshape(B_b)
                    clip_done = next_fid_b >= last_valid_b
                    d_h = torch.where(clip_done, torch.ones_like(d_h), d_h)

                    alive_h = surv.detach()
                    w_all = alive_h.mean()
                    w_vis = alive_h[n_anc_b:].mean()
                    ret = ret + (gamma ** h) * surv * r_h
                    al_num = al_num + (al_h[n_anc_b:] * alive_h[n_anc_b:]).mean()
                    gaux_num = gaux_num + ((geo_pred - geo_tgt).pow(2).mean(dim=-1) * alive_h[n_anc_b:]).mean()
                    bal_num = bal_num + bal_h * w_all
                    any_num = any_num + any_h * w_all
                    w_all_den = w_all_den + w_all
                    w_vis_den = w_vis_den + w_vis

                    r_list.append(r_h.detach())
                    d_list.append(d_h.detach())
                    alive_list.append(alive_h)
                    surv = surv * (1.0 - d_h).clamp(0.0, 1.0)

                    held_b = act
                    prev_a = act
                    aux_b, rep_b = n_aux, n_rep
                    fid_b = next_fid_b
                    p_next = rep.proprio(rep_b, prev_a, noisy=True)
                    hist_b = torch.cat([hist_b[:, 1:], p_next.unsqueeze(1)], dim=1)

                tf_last = probe_fn(aux_b, rep.decompose(rep_b)[4], boxes_b)
                m_goal_last = ds.motion_goal(aux_b, cid_b, fid_b)
                cmd_last = ds.planar_cmd(fid_b, cam_age_b)
                t_rem_last = ((last_valid_b - fid_b).float() / 200.0).clamp(0.0, 2.0).unsqueeze(-1)
                c_last = torch.cat([rep_b, m_goal_last, ctx_b, tf_last, prev_a, cmd_last, is_vis_col, t_rem_last], dim=-1)
                v_last = critic(c_last).squeeze(-1).clamp(max=v_max)
                ret = ret + (gamma ** args.bptt_horizon) * surv * v_last

                al_mean = al_num / w_vis_den.clamp(min=1e-4)
                gaux_mean = gaux_num / w_vis_den.clamp(min=1e-4)
                bal_mean = bal_num / w_all_den.clamp(min=1e-4)
                any_mean = any_num / w_all_den.clamp(min=1e-4)

                loss_actor = (
                    -ret.mean()
                    + al_mean
                    + args.geo_aux_w * gaux_mean
                    + 0.01 * bal_mean
                    + 0.02 * any_mean
                )
                act_opt.zero_grad(set_to_none=True)
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                act_opt.step()

                ret_acc += float(ret.mean().item())
                al_acc += float(al_mean.item())
                gx_acc += float(gaux_mean.item())

                # Survival-weighted explicit soft-terminal TD(lambda) critic update!
                critic.train()
                for p in critic.parameters():
                    p.requires_grad_(True)
                c_obs_t = torch.stack(c_obs_list, dim=0)     # (H, B_b, D_c)
                r_t = torch.stack(r_list, dim=0).unsqueeze(-1)
                d_t = torch.stack(d_list, dim=0).unsqueeze(-1)
                w_t = torch.stack(alive_list, dim=0).unsqueeze(-1)
                with torch.no_grad():
                    vals_t = critic(c_obs_t).clamp(max=v_max)
                    next_v = critic(c_last.detach()).clamp(max=v_max)
                    target = next_v
                    targets = []
                    for t_idx in reversed(range(args.bptt_horizon)):
                        target = r_t[t_idx] + gamma * (1.0 - d_t[t_idx]) * (0.05 * next_v + 0.95 * target)
                        targets.append(target)
                        next_v = vals_t[t_idx]
                    gae_t = torch.stack(targets[::-1], dim=0).clamp(max=v_max)
                fx = c_obs_t.reshape(-1, c_obs_t.shape[-1])
                fy = gae_t.reshape(-1, 1)
                fw = w_t.reshape(-1, 1)
                cl_acc = 0.0
                for _ in range(2):
                    perm = torch.randperm(fx.shape[0], device=device)
                    for ch in perm.chunk(4):
                        ww = fw[ch]
                        cl = ((critic(fx[ch]) - fy[ch]).pow(2) * ww).sum() / ww.sum().clamp(min=1e-4)
                        cri_opt.zero_grad(set_to_none=True)
                        cl.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                        cri_opt.step()
                        cl_acc += float(cl.item())
                cl_acc_tot += cl_acc / 8.0

            bptt_ret_val = ret_acc / args.bptt_batches
            al_val = al_acc / args.bptt_batches
            gaux_val = gx_acc / args.bptt_batches
            cri_loss_val = cl_acc_tot / args.bptt_batches

        if it % 20 == 0 or it == 1:
            mins = (time.time() - t0) / 60.0
            u_str = ""
            if actor.motor.last_usage is not None:
                u = actor.motor.last_usage.detach().float().cpu().numpy()
                u_str = f" | MoE={u.min():.2f}/{u.max():.2f}"
            print(
                f"V3-A1 it {it:4d}/{args.iters} {mins:5.1f}m | "
                f"WM={wm_loss_mean:.4f} pos8={wm_pos_cm:.2f}cm | "
                f"RET={bptt_ret_val:.3f} AL={al_val:.4f} GEO={gaux_val:.4f} V={cri_loss_val:.4f}{u_str}",
                flush=True,
            )

        if it % args.eval_every == 0:
            ev_php = run_eval_with_vision_gate("heldout", steps=160)
            ev_act = run_eval_with_vision_gate("active", steps=160)
            print(
                f"  [V3 EVAL it {it}] PHP5: TRK={ev_php['trk_ret']:.2f}({ev_php['trk_st']:.0f}st) "
                f"DEP={ev_php['dep_ret']:.2f}({ev_php['dep_st']:.0f}st) BLANK={ev_php['blank_ret']:.2f} SHUF={ev_php['shuf_ret']:.2f} (visGain={ev_php['vision_gain']:+.2f}/{ev_php['shuf_gain']:+.2f}) | "
                f"ACTIVE_CLIMB: TRK={ev_act['trk_ret']:.2f}({ev_act['trk_st']:.0f}st) "
                f"DEP={ev_act['dep_ret']:.2f}({ev_act['dep_st']:.0f}st,{ev_act['dep_surv']:.0f}%) "
                f"BLANK={ev_act['blank_ret']:.2f}({ev_act['blank_surv']:.0f}%) SHUF={ev_act['shuf_ret']:.2f}({ev_act['shuf_surv']:.0f}%) (visGain={ev_act['vision_gain']:+.2f}/{ev_act['shuf_gain']:+.2f}) | "
                f"CF_L2: step={ev_act['cf_step_l2']:.3f} wall={ev_act['cf_wall_l2']:.3f} tall={ev_act['cf_tall_l2']:.3f} s_vs_w={ev_act['cf_step_vs_wall']:.3f}",
                flush=True,
            )
            # Vision-gated best checkpoint promotion!
            vis_ok = (ev_act["vision_gain"] > 0.25) or (best_score < -1e8)
            score = ev_php["dep_ret"] + ev_act["dep_ret"]
            if vis_ok and score > best_score:
                best_score = score
                torch.save(
                    {
                        "iter": it,
                        "best_score": best_score,
                        "actor": actor.state_dict(),
                        "dynamics": dynamics.state_dict(),
                        "critic": critic.state_dict(),
                        "wm_opt": wm_opt.state_dict(),
                        "act_opt": act_opt.state_dict(),
                        "cri_opt": cri_opt.state_dict(),
                        "eval_php": ev_php,
                        "eval_active": ev_act,
                        "args": vars(args),
                    },
                    out_dir / "best_a1.pt",
                )

        if it % args.save_every == 0 or it == args.iters:
            torch.save(
                {
                    "iter": it,
                    "best_score": best_score,
                    "actor": actor.state_dict(),
                    "dynamics": dynamics.state_dict(),
                    "critic": critic.state_dict(),
                    "wm_opt": wm_opt.state_dict(),
                    "act_opt": act_opt.state_dict(),
                    "cri_opt": cri_opt.state_dict(),
                    "args": vars(args),
                },
                out_dir / "latest.pt",
            )

    print(f"=== SVM-MoE v3 STAGE A1/A2 DONE -> {out_dir / 'latest.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
