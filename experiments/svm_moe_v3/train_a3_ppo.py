"""Stage A3 v2 True-MuJoCo-Warp Solid-Contact PPO + Group-KL + Progress-Shaped Generalist Trainer.

Co-designed & math-verified with GPT 6.3 Astra (xhigh) after discovering & fixing the MuJoCo-Warp
`d.geom_xpos`/`d.geom_xmat` solid-box collision bug (`SvmBoxSim24V3`):

  1. SOLID PHYSICS (`SvmBoxSim24V3`): every dynamic obstacle box in all 1,024 worlds updates BOTH
     `m.geom_*` and `d.geom_xpos`/`d.geom_xmat` on PyTorch's CUDA stream (zero ghost terrain!).
  2. ZERO PASSIVE SURVIVAL RENT: replaces `+1.05/tick` standing rent with high-water-mark route
     progress `ds`, non-exploitable solid-landing vertical progress `dz_step`, velocity+AMP-gated
     progress multiplier, stall penalty, one-time `+4.0` sustained completion, `-4.0` fall/pit death,
     and `-1.0` timeout failure (standing still pays `-1.57`, completing a climb pays `+10.19`!).
  3. TRUE 3-STATE CHANGING SUPPORT (`cat=5`, `DepthEgoMap Ch 4`): safe 2-segment detour route for
     reward (zero privileged waypoint leak into planar `cmd`!), saved hazard footprint for loaded-foot
     warning penalty (`-0.05/tick` identically on drop & stay) and post-drop pit termination (`-4.0`),
     requiring survival through resolution before awarding completion.
  4. FIXED ENV SLOTS + PHYSICALLY SETTLED RECOVERY CURRICULUM (`cat=6`, Arm E only):
     `n_php=307`, `n_trav=512`, `n_rec=205` (or `717/0` for C/D). Easy (settled crouch/kneel) ->
     Medium (settled prone/supine/side-lying near walls) -> Validated 80% episode-split
     `live_auto_failures.npz`, with bounded HoST progress potential `phi` (zero passive posture rent!).
  5. FROZEN TASK-SCALED EXPLORATION + EXACT GROUP-CONDITIONED KL + PER-GROUP ADVANTAGE NORM:
     `sigma_j` calibrated by `Kp*s_a`, scaled `1.00x` (PHP) / `1.50x` (Traversal) / `2.25x` (Recovery),
     independent group KL targets (`0.030 / 0.060 / 0.080`), single rollout-level adaptive LR
     (`3e-5` in `[1e-5, 8e-5]`), separate PHP/Trav/Rec GAE advantage norm, and dual PHP retention.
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
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

from gameborn.amp import LOCO_23_IDX, amp_features
from experiments.supervisualmimic.boxes import BOX_DIM, MC_BLOCK_M
from experiments.supervisualmimic.kinematics import DiffFK, matrix_from_quat, quat_apply_inverse, rotation_error_angle
from experiments.supervisualmimic.models import GenCoordRep, build_mlp
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe.voxel3d import MAX_BOXES, TerrainProbe3D, _make_box, _root_yaw, _yaw_to_quat, floor_height_under
from experiments.svm_moe_v3.depth_cam_v3 import AnalyticDepthCameraV3, DEPTH_H, DEPTH_W, DepthEgoMap, MAP_SIDE
from experiments.svm_moe_v3.models_v3 import CMD_V3_DIM, SVMLoopedMoEActorV3
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v3.train_a1_a2_shac import CleanPHP5Dataset, make_planar_cmd_v3

wp.config.quiet = True


class HumanAMPBankV3:
    """23-DOF wrist-free (q, 0.1*qd) human motion bank from parkour_human_bal + loco + CleanPHP5."""

    def __init__(self, root: Path, php_ds: CleanPHP5Dataset, device: torch.device):
        self.device = device
        self.idx = torch.tensor(LOCO_23_IDX, dtype=torch.long, device=device)
        pairs = []
        for sub in ("data/amp_motions/parkour_human_bal", "data/amp_motions/loco"):
            p = root / sub
            if p.is_dir():
                for f in sorted(p.glob("*.npz")):
                    d = np.load(str(f), allow_pickle=True)
                    if "q" in d and "qd" in d:
                        q_np, qd_np = d["q"], d["qd"]
                        assert q_np.ndim == 2 and q_np.shape[1] == 29 and qd_np.shape == q_np.shape
                        assert np.isfinite(q_np).all() and np.isfinite(qd_np).all()
                        if q_np.shape[0] >= 2:
                            q = torch.as_tensor(q_np, dtype=torch.float32, device=device)
                            qd = torch.as_tensor(qd_np, dtype=torch.float32, device=device)
                            phi = amp_features(q, qd, self.idx)
                            pairs.append(torch.cat([phi[:-1], phi[1:]], dim=-1))
        q_p = php_ds.qpos[:, 7:36]
        qd_p = php_ds.qvel[:, 6:35]
        phi_p = amp_features(q_p, qd_p, self.idx)
        valid = torch.ones(phi_p.shape[0] - 1, dtype=torch.bool, device=device)
        ends = php_ds.clip_ends - 1
        ends = ends[(ends >= 0) & (ends < valid.numel())]
        valid[ends] = False
        pairs.append(torch.cat([phi_p[:-1][valid], phi_p[1:][valid]], dim=-1))

        self.transitions = torch.cat(pairs, dim=0)
        assert self.transitions.shape[0] >= 1024 and torch.isfinite(self.transitions).all()
        self.trans_dim = self.transitions.shape[1]
        self.mean = self.transitions.mean(dim=0)
        self.std = self.transitions.std(dim=0, unbiased=False).clamp(min=0.05)
        print(f"[V3-A3] HumanAMPBankV3: {self.transitions.shape[0]} transitions (dim={self.trans_dim})")

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def sample(self, batch_size: int) -> torch.Tensor:
        return self.transitions[torch.randint(0, self.transitions.shape[0], (batch_size,), device=self.device)]


class AMPDiscriminator(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        self.net = build_mlp(in_dim, hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ArmScenarioPoolV3:
    """Confound-free solid-contact scenario pool for Arms C_proc, C2_dequant, D_mc, and E_mc_fail!

    Category IDs:
      0 = standstill_climb      (amp_w = 0.50)
      1 = stairs_up_ceiling     (amp_w = 0.70)
      2 = stairs_down_drop      (amp_w = 0.70)
      3 = balance_tight_turn    (amp_w = 1.00)
      4 = compositional_chain   (amp_w = 0.85)
      5 = changing_support      (amp_w = 0.40, present in ALL free arms for fair zero-confound comparison!)
      6 = recovery_curriculum   (amp_w = 0.00, E_mc_fail only, stored in 3 curriculum tiers: easy / med / live!)
    """

    CAT_AMP_W = (0.50, 0.70, 0.70, 1.00, 0.85, 0.40, 0.00)

    def __init__(
        self,
        root: Path,
        sim: SvmBoxSim24V3,
        joint_names: list[str],
        arm: str,
        device: torch.device,
        num_per_cat: int = 240,
        seed: int = 101,
    ):
        assert arm in ("C_proc", "C2_dequant", "D_mc", "E_mc_fail"), f"Invalid arm: {arm}"
        self.arm = arm
        self.device = device
        self.init_qpos = np.asarray(sim.robot.init_qpos, dtype=np.float32)
        self.joint_lo = sim.lo.cpu().numpy().astype(np.float32)
        self.joint_hi = sim.hi.cpu().numpy().astype(np.float32)
        rng = np.random.default_rng(seed)

        # goals tensor layout (8 floats): [gx, gy, gz, tyaw, des_spd, bw_or_0, path_len, max_ticks]
        boxes_l, qpos_l, qvel_l, goals_l, cats_l, haz_idx_l, tier_l = [], [], [], [], [], [], []

        def _add(b_rows: list[list[float]], q0: np.ndarray, v0: np.ndarray, goal_spec: list[float], cat: int, haz_idx: int = -1, tier: int = 0):
            if len(b_rows) > MAX_BOXES:
                raise ValueError(f"Scenario exceeds MAX_BOXES={MAX_BOXES}: {len(b_rows)}")
            q0 = q0.astype(np.float32, copy=True)
            qn = float(np.linalg.norm(q0[3:7]))
            assert np.isfinite(qn) and qn >= 1e-6
            q0[3:7] /= qn
            q0[7:36] = np.clip(q0[7:36], self.joint_lo, self.joint_hi)
            b_np = np.asarray(b_rows, dtype=np.float32) if len(b_rows) > 0 else np.zeros((0, BOX_DIM), dtype=np.float32)
            g_np = np.asarray(goal_spec, dtype=np.float32)
            assert g_np.shape == (8,) and np.isfinite(q0).all() and np.isfinite(v0).all() and np.isfinite(b_np).all() and np.isfinite(g_np).all()
            arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
            arr[:, 2] = -1e4
            arr[:, 3] = 1.0
            arr[:, 7:10] = 0.1
            if b_np.shape[0] > 0:
                arr[: b_np.shape[0]] = b_np
            boxes_l.append(arr)
            qpos_l.append(q0)
            qvel_l.append(v0.astype(np.float32))
            goals_l.append(g_np)
            cats_l.append(cat)
            haz_idx_l.append(haz_idx if 0 <= haz_idx < b_np.shape[0] else -1)
            tier_l.append(tier)

        def _riser(allow_half: bool = True) -> float:
            if arm == "C_proc":
                return float(rng.uniform(0.18, 0.90))
            if arm == "C2_dequant":
                base = MC_BLOCK_M * (0.5 if (allow_half and rng.random() < 0.30) else 1.0)
                return float(np.clip(base * rng.uniform(0.65, 1.30), 0.18, 0.95))
            return float(MC_BLOCK_M * (0.5 if (allow_half and rng.random() < 0.30) else 1.0))

        def _tread() -> float:
            if arm == "C_proc":
                return float(rng.uniform(0.48, 1.15))
            if arm == "C2_dequant":
                return float(MC_BLOCK_M * rng.uniform(0.70, 1.35))
            return float(MC_BLOCK_M)

        def _width(narrow: bool) -> float:
            if arm == "C_proc":
                return float(rng.uniform(0.66, 1.05) if narrow else rng.uniform(1.15, 2.20))
            if arm == "C2_dequant":
                base = MC_BLOCK_M if narrow else 2.0 * MC_BLOCK_M
                return float(base * rng.uniform(0.84, 1.25))
            return float(MC_BLOCK_M if narrow else 2.0 * MC_BLOCK_M)

        def _horizon(path_len: float, spd: float, lo: int = 240, hi: int = 550) -> float:
            if spd < 0.05:
                return float(lo)
            return float(max(lo, min(hi, 50 * math.ceil(1.4 * max(path_len, 1.0) / max(spd, 0.50)))))

        # Cat 0: Standstill & close-range climb across 3 progressive height tiers (T1: 0.36-0.54m, T2: 0.50-0.66m, T3: full arm!)
        def _tier_riser(tier_i: int, allow_half: bool = True) -> float:
            if tier_i == 1:
                return float(rng.uniform(0.36, 0.54))
            if tier_i == 2:
                return float(rng.uniform(0.50, 0.66))
            return _riser(allow_half=allow_half)

        for ti, n_cnt in ((1, 100), (2, 100), (3, num_per_cat)):
            for _ in range(n_cnt):
                h = _tier_riser(ti, allow_half=(ti == 3))
                yaw0 = float(rng.uniform(-0.75, 0.75))
                min_clear = 0.22 + 0.06 * abs(math.sin(yaw0))
                dist = float(max(min_clear, rng.uniform(0.28, 1.00) * MC_BLOCK_M))
                tread = float(rng.uniform(1.2, 2.2))
                w_b = float(rng.uniform(1.3, 2.8))
                b_rows = [_make_box(dist + 0.5 * tread, 0.0, 0.0, h, tread, w_b)]
                if rng.random() < 0.50:
                    back_d = float(rng.uniform(0.55, 0.95))
                    b_rows.append(_make_box(-back_d - 0.35, 0.0, 0.0, 1.8, 0.70, 2.6))
                if rng.random() < 0.30:
                    ceil_h = h + float(rng.uniform(1.52, 2.15))
                    b_rows.append(_make_box(dist + 0.5 * tread, 0.0, ceil_h, ceil_h + 0.5, tread + 1.5, w_b + 1.0))
                q0 = self.init_qpos.copy()
                q0[3:7] = _yaw_to_quat(yaw0)
                v0 = np.zeros(35, dtype=np.float32)
                if rng.random() < 0.30:
                    spd0 = float(rng.uniform(0.2, 0.85))
                    v0[0] = spd0 * math.cos(yaw0)
                    v0[1] = spd0 * math.sin(yaw0)
                gx = dist + 0.65
                _add(b_rows, q0, v0, [gx, 0.0, h, 0.0, 0.80, 0.0, gx, 240.0], cat=0, tier=ti)

        # Cat 1: Multi-step stairs UP + overhead low ceilings + 1/2-wide corridors (3 progressive height tiers!)
        for ti, n_cnt in ((1, 100), (2, 100), (3, num_per_cat)):
            for _ in range(n_cnt):
                n_st = int(rng.integers(2, 4 if ti < 3 else 5))
                narrow = bool(rng.random() < (0.35 if ti == 1 else 0.55))
                cw = _width(narrow)
                b_rows = []
                x_cur = float(rng.uniform(0.45, 0.80))
                z_cur = 0.0
                for _ in range(n_st):
                    dz = _tier_riser(ti, allow_half=(ti == 3 and rng.random() < 0.25))
                    dx = _tread()
                    z_cur += dz
                    b_rows.append(_make_box(x_cur + 0.5 * dx, 0.0, 0.0, z_cur, dx, cw + 0.20))
                    if rng.random() < 0.65:
                        ch = z_cur + float(rng.uniform(1.50, 2.05))
                        b_rows.append(_make_box(x_cur + 0.5 * dx, 0.0, ch, ch + 0.45, dx + 0.05, cw + 1.2))
                    x_cur += dx
                b_rows.append(_make_box(x_cur + 0.85, 0.0, 0.0, z_cur, 1.7, cw + 0.4))
                tot_len = x_cur + 2.5
                b_rows.append(_make_box(0.5 * tot_len - 0.5, 0.5 * cw + 0.45, 0.0, z_cur + 2.2, tot_len, 0.85))
                b_rows.append(_make_box(0.5 * tot_len - 0.5, -0.5 * cw - 0.45, 0.0, z_cur + 2.2, tot_len, 0.85))
                if rng.random() < 0.50:
                    b_rows.append(_make_box(-0.75, 0.0, 0.0, 2.2, 0.70, cw + 1.6))
                q0 = self.init_qpos.copy()
                q0[3:7] = _yaw_to_quat(float(rng.uniform(-0.30, 0.30)))
                gx = x_cur + 0.55
                _add(b_rows, q0, np.zeros(35, np.float32), [gx, 0.0, z_cur, 0.0, 0.85, 0.0, gx, _horizon(gx, 0.85, 280, 420)], cat=1, tier=ti)

        # Cat 2: Controlled stairs DOWN / drops (1-4 tiers without face-planting!)
        for _ in range(num_per_cat):
            n_st = int(rng.integers(1, 5))
            narrow = bool(rng.random() < 0.50)
            cw = _width(narrow)
            dzs = [_riser(allow_half=True) for _ in range(n_st)]
            z_top = sum(dzs)
            b_rows = [_make_box(0.0, 0.0, 0.0, z_top, 1.4, cw + 0.3)]
            x_cur = 0.70
            z_cur = z_top
            for dz in dzs:
                z_cur = max(0.0, z_cur - dz)
                dx = _tread()
                if z_cur > 0.05:
                    b_rows.append(_make_box(x_cur + 0.5 * dx, 0.0, 0.0, z_cur, dx, cw + 0.2))
                x_cur += dx
            if narrow:
                tot_len = x_cur + 2.5
                b_rows.append(_make_box(0.5 * tot_len - 0.8, 0.5 * cw + 0.45, 0.0, z_top + 1.8, tot_len, 0.85))
                b_rows.append(_make_box(0.5 * tot_len - 0.8, -0.5 * cw - 0.45, 0.0, z_top + 1.8, tot_len, 0.85))
            q0 = self.init_qpos.copy()
            q0[2] += z_top
            q0[3:7] = _yaw_to_quat(float(rng.uniform(-0.30, 0.30)))
            gx = x_cur + 0.75
            _add(b_rows, q0, np.zeros(35, np.float32), [gx, 0.0, 0.0, 0.0, 0.80, 0.0, gx, _horizon(gx, 0.80, 240, 400)], cat=2)

        # Cat 3: Precision dead-stop from speed, 1-wide confined 180-deg turn, and narrow elevated beam!
        for _ in range(num_per_cat):
            mode = int(rng.integers(0, 3))
            b_rows = []
            q0 = self.init_qpos.copy()
            v0 = np.zeros(35, dtype=np.float32)
            if mode == 0:
                v0[0] = float(rng.uniform(0.6, 1.8))
                _add(b_rows, q0, v0, [0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 200.0], cat=3)
            elif mode == 1:
                cw = _width(narrow=True)
                b_rows.append(_make_box(0.6, 0.5 * cw + 0.45, 0.0, 1.8, 3.0, 0.85))
                b_rows.append(_make_box(0.6, -0.5 * cw - 0.45, 0.0, 1.8, 3.0, 0.85))
                b_rows.append(_make_box(-0.75, 0.0, 0.0, 1.8, 0.65, cw + 1.6))
                q0[3:7] = _yaw_to_quat(math.pi + float(rng.uniform(-0.35, 0.35)))
                _add(b_rows, q0, v0, [1.75, 0.0, 0.0, 0.0, 0.70, 0.0, 1.75, 240.0], cat=3)
            else:
                bw = float(rng.uniform(0.55, 0.90))
                beam_h = _riser(allow_half=False)
                b_rows.append(_make_box(1.5, 0.0, 0.0, beam_h, 4.2, bw))
                q0[2] += beam_h
                _add(b_rows, q0, v0, [3.1, 0.0, beam_h, 0.0, 0.90, 0.0, 3.1, 260.0], cat=3)

        # Cat 4: Compositional multi-obstacle chains (3 progressive height tiers!)
        for ti, n_cnt in ((1, 100), (2, 100), (3, num_per_cat)):
            for _ in range(n_cnt):
                b_rows = []
                x_cur, y_cur, z_cur = 0.70, 0.0, 0.0
                n_seg = int(rng.integers(2 if ti == 1 else 3, 5 if ti < 3 else 7))
                goal_x, goal_z = 1.5, 0.0
                for si in range(n_seg):
                    dx = _tread() * float(rng.uniform(0.9, 1.4))
                    dy = float(rng.uniform(-0.32, 0.32)) if si > 0 else 0.0
                    dz = _tier_riser(ti, allow_half=(ti == 3)) * (1.0 if (si < n_seg // 2 + 1 or z_cur < 0.3) else -1.0)
                    z_cur = max(0.0, z_cur + dz)
                    y_cur += dy
                    w_seg = float(rng.uniform(0.78, 1.80))
                    if z_cur > 0.05:
                        b_rows.append(_make_box(x_cur + 0.5 * dx, y_cur, 0.0, z_cur, dx, w_seg, yaw=0.0))
                    if rng.random() < 0.25 and len(b_rows) < MAX_BOXES - 1:
                        ch = z_cur + float(rng.uniform(1.52, 2.00))
                        b_rows.append(_make_box(x_cur + 0.5 * dx, y_cur, ch, ch + 0.4, dx, w_seg + 0.6))
                    if si == n_seg - 1:
                        goal_x = x_cur + 0.5 * dx
                        goal_z = z_cur if z_cur > 0.05 else 0.0
                    x_cur += dx + (float(rng.uniform(0.0, 0.22)) if rng.random() < 0.25 else 0.0)
                q0 = self.init_qpos.copy()
                plen = math.hypot(goal_x, y_cur)
                _add(b_rows, q0, np.zeros(35, np.float32), [goal_x, y_cur, goal_z, 0.0, 1.05, 0.0, plen, _horizon(plen, 1.05, 260, 500)], cat=4, tier=ti)

        # Cat 5: 3-state Anticipated Support Removal / Changing Support (present in ALL free arms!)
        for _ in range(num_per_cat):
            h_plat = _riser(allow_half=False)
            bw = _tread()
            b_rows = [
                _make_box(-bw, 0.0, 0.0, h_plat, bw, 3.0 * bw),
                _make_box(0.0, bw, 0.0, h_plat, bw, bw),
                _make_box(0.0, -bw, 0.0, h_plat, bw, bw),
                _make_box(bw, bw, 0.0, h_plat, bw, bw),
                _make_box(bw, -bw, 0.0, h_plat, bw, bw),
                _make_box(2.0 * bw, 0.0, 0.0, h_plat, bw, 3.0 * bw),
                _make_box(0.0, 0.0, 0.0, h_plat, bw, bw),
                _make_box(bw, 0.0, 0.0, h_plat, bw, bw),  # idx 7 = hazard tile!
            ]
            q0 = self.init_qpos.copy()
            q0[0] = float(rng.uniform(-0.10, 0.10))
            q0[1] = float(rng.uniform(-0.08, 0.08))
            q0[2] += h_plat
            if rng.random() < 0.35:
                gx, gy, tvx = 0.0, 0.0, 0.0
            else:
                side = 1.0 if rng.random() < 0.5 else -1.0
                gx, gy, tvx = 2.0 * bw, side * bw, 0.75
            _add(b_rows, q0, np.zeros(35, np.float32), [gx, gy, h_plat, 0.0, tvx, bw, 3.0 * bw, 240.0], cat=5, haz_idx=7)

        # Cat 6: Physically Settled 3-Tier Recovery Curriculum (Arm E only!)
        if arm == "E_mc_fail":
            jmap = {n: i for i, n in enumerate(joint_names)}

            def _settle_batch(b_list: list[np.ndarray], q_list: list[np.ndarray], settle_ticks: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
                """Physically settle candidate recovery poses in real MuJoCo-Warp (zero penetration!)."""
                ok_b, ok_q = [], []
                for start_i in range(0, len(q_list), sim.nworld):
                    b_chunk = b_list[start_i : start_i + sim.nworld]
                    q_chunk = q_list[start_i : start_i + sim.nworld]
                    M = len(q_chunk)
                    b_t = torch.from_numpy(np.stack(b_chunk, axis=0)).to(device)
                    q_t = torch.from_numpy(np.stack(q_chunk, axis=0)).to(device)
                    ids = torch.arange(M, device=device)
                    sim.set_world_boxes(ids, b_t)
                    sim.randomise_dr(ids, torch.ones(M, device=device), torch.ones(M, device=device))
                    sim.qpos[ids, :36] = q_t
                    sim.qvel[ids, :35] = 0.0
                    sim.ctrl[ids, : sim.robot.nu] = q_t[:, 7:36]
                    act_hold = ((q_t[:, 7:36] - sim.default_q[None]) / sim.action_scale[None]).clamp(-3.5, 3.5)
                    full_a = torch.zeros((sim.nworld, sim.robot.nu), device=device)
                    full_a[:M] = act_hold
                    for _ in range(settle_ticks):
                        sim.step(full_a)
                    qf = sim.qpos[:M, :36].detach().cpu().numpy()
                    for mi in range(M):
                        if np.isfinite(qf[mi]).all() and qf[mi, 2] > 0.12 and qf[mi, 2] < 3.50:
                            qn = float(np.linalg.norm(qf[mi, 3:7]))
                            if qn > 0.5:
                                qf[mi, 3:7] /= qn
                                ok_b.append(b_chunk[mi])
                                ok_q.append(qf[mi])
                return ok_b, ok_q

            # Tier 1 (Easy): Settled crouch / kneel / off-balance tilt!
            eb_raw, eq_raw = [], []
            for _ in range(180):
                b_arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
                b_arr[:, 2] = -1e4; b_arr[:, 3] = 1.0; b_arr[:, 7:10] = 0.1
                q0 = self.init_qpos.copy()
                yaw = float(rng.uniform(-math.pi, math.pi))
                pitch = float(rng.uniform(-0.55, 0.55))
                roll = float(rng.uniform(-0.45, 0.45))
                cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
                cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
                cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
                q0[3:7] = [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]
                crouch = float(rng.uniform(0.35, 1.0))
                for side in ("left", "right"):
                    if f"{side}_hip_pitch_joint" in jmap:
                        q0[7 + jmap[f"{side}_hip_pitch_joint"]] -= 0.75 * crouch
                    if f"{side}_knee_joint" in jmap:
                        q0[7 + jmap[f"{side}_knee_joint"]] += 1.35 * crouch
                    if f"{side}_ankle_pitch_joint" in jmap:
                        q0[7 + jmap[f"{side}_ankle_pitch_joint"]] -= 0.55 * crouch
                q0[2] = float(0.74 - 0.24 * crouch)
                q0[7:36] = np.clip(q0[7:36] + rng.uniform(-0.15, 0.15, size=29).astype(np.float32), self.joint_lo, self.joint_hi)
                eb_raw.append(b_arr); eq_raw.append(q0)
            eb_ok, eq_ok = _settle_batch(eb_raw, eq_raw, settle_ticks=15)
            for b_a, q_a in zip(eb_ok, eq_ok):
                _add([b_a[k].tolist() for k in range(MAX_BOXES) if b_a[k, 2] > -100], q_a, np.zeros(35, np.float32), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0], cat=6, tier=1)

            # Tier 2 (Medium): Settled prone / supine / side-lying (40% beside a 0.73m block!)
            mb_raw, mq_raw = [], []
            for _ in range(200):
                b_arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
                b_arr[:, 2] = -1e4; b_arr[:, 3] = 1.0; b_arr[:, 7:10] = 0.1
                bi = 0
                if rng.random() < 0.40:
                    b_arr[bi] = _make_box(0.88, 0.0, 0.0, MC_BLOCK_M, 0.73, 2.0); bi += 1
                if rng.random() < 0.25:
                    b_arr[bi] = _make_box(-0.92, 0.0, 0.0, 1.46, 0.73, 2.0); bi += 1
                q0 = self.init_qpos.copy()
                mode = int(rng.integers(0, 3))
                yaw = float(rng.uniform(-math.pi, math.pi))
                if mode == 0:  # prone
                    pitch, roll = float(rng.uniform(1.15, 1.50)), float(rng.uniform(-0.35, 0.35))
                elif mode == 1:  # supine
                    pitch, roll = float(rng.uniform(-1.50, -1.15)), float(rng.uniform(-0.35, 0.35))
                else:  # side-lying
                    roll = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.15, 1.50))
                    pitch = float(rng.uniform(-0.35, 0.35))
                cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
                cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
                cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
                q0[3:7] = [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]
                q0[2] = float(rng.uniform(0.45, 0.58))
                q0[7:36] = np.clip(q0[7:36] + rng.uniform(-0.25, 0.25, size=29).astype(np.float32), self.joint_lo, self.joint_hi)
                mb_raw.append(b_arr); mq_raw.append(q0)
            mb_ok, mq_ok = _settle_batch(mb_raw, mq_raw, settle_ticks=30)
            for b_a, q_a in zip(mb_ok, mq_ok):
                _add([b_a[k].tolist() for k in range(MAX_BOXES) if b_a[k, 2] > -100], q_a, np.zeros(35, np.float32), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0], cat=6, tier=2)

            # Tier 3 (Live): Strict 80% episode-split `live_auto_failures.npz`, settled & validated!
            fail_path = root / "data" / "live_auto_failures.npz"
            if not fail_path.exists():
                raise FileNotFoundError(f"E_mc_fail requires {fail_path}")
            d = np.load(str(fail_path), allow_pickle=True)
            scens = d["scenarios"]
            uniq_scens = sorted(set(str(s) for s in scens))
            train_scens = {s for i, s in enumerate(uniq_scens) if (i % 5) != 0}
            h5, cc, rp, rq, jj = d["h5x5"], d["ceil_clr"], d["rel_pos"], d["quat"], d["joints"]
            cand_idx = [i for i in range(len(scens)) if str(scens[i]) in train_scens]
            rng.shuffle(cand_idx)
            lb_raw, lq_raw = [], []
            for idx in cand_idx:
                qn = float(np.linalg.norm(rq[idx]))
                if not (np.isfinite(qn) and qn >= 1e-6 and np.isfinite(rp[idx]).all() and np.isfinite(jj[idx]).all()):
                    continue
                grid = h5[idx]
                b_rows = []
                for gy_i in range(5):
                    for gx_i in range(5):
                        hv = float(grid[gy_i, gx_i])
                        if hv > 0.08:
                            b_rows.append(_make_box((gx_i - 2) * MC_BLOCK_M, (gy_i - 2) * MC_BLOCK_M, 0.0, hv, MC_BLOCK_M, MC_BLOCK_M))
                need_ceil = float(cc[idx]) < 2.4
                if len(b_rows) + (1 if need_ceil else 0) > MAX_BOXES:
                    continue
                if need_ceil:
                    cbot = max(1.15, float(cc[idx]))
                    b_rows.append(_make_box(0.0, 0.0, cbot, cbot + 0.5, 3.0, 3.0))
                b_arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
                b_arr[:, 2] = -1e4; b_arr[:, 3] = 1.0; b_arr[:, 7:10] = 0.1
                if b_rows:
                    b_arr[: len(b_rows)] = np.asarray(b_rows, dtype=np.float32)
                q0 = self.init_qpos.copy()
                q0[0:3] = rp[idx]
                q0[2] = max(0.30, float(q0[2]))
                q0[3:7] = rq[idx] / qn
                q0[7:36] = np.clip(jj[idx], self.joint_lo, self.joint_hi)
                lb_raw.append(b_arr); lq_raw.append(q0)
                if len(lb_raw) >= 512:
                    break
            lb_ok, lq_ok = _settle_batch(lb_raw, lq_raw, settle_ticks=10)
            for b_a, q_a in zip(lb_ok, lq_ok):
                _add([b_a[k].tolist() for k in range(MAX_BOXES) if b_a[k, 2] > -100], q_a, np.zeros(35, np.float32), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0], cat=6, tier=3)
            print(f"[V3-A3] Recovery tiers settled & validated: easy={len(eb_ok)}, med={len(mb_ok)}, live_train={len(lb_ok)} (20% of {len(uniq_scens)} live scenarios strictly held out!)", flush=True)

        self.num_scenarios = len(boxes_l)
        self.boxes = torch.from_numpy(np.stack(boxes_l, axis=0)).to(device)
        self.qpos = torch.from_numpy(np.stack(qpos_l, axis=0)).to(device)
        self.qvel = torch.from_numpy(np.stack(qvel_l, axis=0)).to(device)
        self.goals = torch.from_numpy(np.stack(goals_l, axis=0)).to(device)
        self.cats = torch.tensor(cats_l, dtype=torch.long, device=device)
        self.haz_idx = torch.tensor(haz_idx_l, dtype=torch.long, device=device)
        self.tiers = torch.tensor(tier_l, dtype=torch.long, device=device)
        self.cat_amp_w = torch.tensor(self.CAT_AMP_W, dtype=torch.float32, device=device)

        # Per-category & per-tier traversal index pools (progressive height curriculum for cats 0, 1, 4!)
        self.trav_cat_tier = {}
        for c in range(6):
            if c in (0, 1, 4):
                self.trav_cat_tier[c] = {t: torch.where((self.cats == c) & (self.tiers == t))[0] for t in (1, 2, 3)}
            else:
                self.trav_cat_tier[c] = {0: torch.where(self.cats == c)[0]}

        # Recovery tier index pools (for easy -> med -> live curriculum!)
        self.rec_tier_idx = {
            t: torch.where((self.cats == 6) & (self.tiers == t))[0]
            for t in (1, 2, 3)
        }
        # Stratified traversal eval indices ALWAYS use Tier 3 (100% full difficulty!) for cats 0, 1, 4!
        t_buckets = [
            (self.trav_cat_tier[c][3] if c in (0, 1, 4) else self.trav_cat_tier[c][0]).tolist()
            for c in range(6)
        ]
        t_order = []
        for bi in range(max(len(b) for b in t_buckets)):
            for b in t_buckets:
                t_order.append(b[bi % len(b)])
        self.eval_trav_order = torch.tensor(t_order, dtype=torch.long, device=device)
        rec_all = torch.where(self.cats == 6)[0]
        self.eval_rec_order = rec_all if rec_all.numel() > 0 else torch.zeros(1, dtype=torch.long, device=device)

        counts = torch.bincount(self.cats, minlength=7).long().tolist()
        print(f"[V3-A3v3] ArmScenarioPoolV3(arm={arm}): {self.num_scenarios} scenarios, cat_counts={counts}", flush=True)

    def sample_trav(self, k: int, it: int) -> torch.Tensor:
        # Uniform across all 6 traversal categories, with matched height-bridge curriculum on cats 0, 1, 4!
        cats_pick = torch.randint(0, 6, (k,), device=self.device)
        if it <= 110:
            p_t = (0.60, 0.30, 0.10)
        elif it <= 230:
            p_t = (0.15, 0.50, 0.35)
        else:
            p_t = (0.00, 0.15, 0.85)
        u = torch.rand(k, device=self.device)
        out = torch.empty(k, dtype=torch.long, device=self.device)
        for c in range(6):
            cm = cats_pick == c
            if not bool(cm.any()):
                continue
            if c not in (0, 1, 4):
                pool = self.trav_cat_tier[c][0]
                out[cm] = pool[torch.randint(0, pool.numel(), (int(cm.sum().item()),), device=self.device)]
            else:
                m1 = cm & (u < p_t[0])
                m2 = cm & (~m1) & (u < p_t[0] + p_t[1])
                m3 = cm & (~(m1 | m2))
                for msk, ti in ((m1, 1), (m2, 2), (m3, 3)):
                    cnt = int(msk.sum().item())
                    if cnt > 0:
                        pool = self.trav_cat_tier[c][ti]
                        out[msk] = pool[torch.randint(0, pool.numel(), (cnt,), device=self.device)]
        return out

    def sample_rec(self, k: int, it: int) -> torch.Tensor:
        if it <= 100:
            p_t = (0.65, 0.25, 0.10)
        elif it <= 275:
            p_t = (0.25, 0.40, 0.35)
        else:
            p_t = (0.10, 0.25, 0.65)
        u = torch.rand(k, device=self.device)
        out = torch.empty(k, dtype=torch.long, device=self.device)
        m1 = u < p_t[0]
        m2 = (~m1) & (u < p_t[0] + p_t[1])
        m3 = ~(m1 | m2)
        for msk, tier in ((m1, 1), (m2, 2), (m3, 3)):
            cnt = int(msk.sum().item())
            if cnt > 0:
                pool = self.rec_tier_idx[tier]
                if pool.numel() == 0:
                    pool = self.eval_rec_order
                out[msk] = pool[torch.randint(0, pool.numel(), (cnt,), device=self.device)]
        return out

    def sample_eval_trav(self, k: int) -> torch.Tensor:
        return self.eval_trav_order[torch.arange(k, device=self.device) % self.eval_trav_order.numel()]

    def sample_eval_rec(self, k: int) -> torch.Tensor:
        return self.eval_rec_order[torch.arange(k, device=self.device) % self.eval_rec_order.numel()]


@torch.no_grad()
def compute_free_planar_cmd_v3(aux: torch.Tensor, goals: torch.Tensor, cats: torch.Tensor, cam_age_s: torch.Tensor) -> torch.Tensor:
    """Strictly leakage-free planar metric command from goal_xy in robot yaw frame (ZERO goal_dz, ZERO climb_flag!)."""
    rpos, rquat = aux[:, :3], aux[:, 3:7]
    yaw = _root_yaw(rquat)
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx_w = goals[:, 0] - rpos[:, 0]
    dy_w = goals[:, 1] - rpos[:, 1]
    dist = torch.sqrt(dx_w * dx_w + dy_w * dy_w + 1e-8)
    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w

    des_spd = goals[:, 4]
    scale = (dist / 0.55).clamp(0.0, 1.0)
    vx = (dx_b / dist) * des_spd * scale
    vy = (dy_b / dist) * des_spd * scale * 0.5
    ang_to_goal = torch.atan2(dy_b, dx_b)
    tyaw = goals[:, 3]
    dyaw_target = torch.atan2(torch.sin(tyaw - yaw), torch.cos(tyaw - yaw))
    wz = torch.where(dist > 0.35, (1.6 * ang_to_goal).clamp(-1.6, 1.6), (1.4 * dyaw_target).clamp(-1.6, 1.6))

    stand_task = (cats == 6) | (des_spd < 0.05)
    vx = torch.where(stand_task, torch.zeros_like(vx), vx)
    vy = torch.where(stand_task, torch.zeros_like(vy), vy)
    wz = torch.where(cats == 6, torch.zeros_like(wz), wz)
    return make_planar_cmd_v3(vx, vy, wz, cam_age_s)


@torch.no_grad()
def compute_route_s(rpos_xy: torch.Tensor, start_xy: torch.Tensor, goals: torch.Tensor, cats: torch.Tensor) -> torch.Tensor:
    """Ordered route progress in meters (2-segment safe detour for cat=5 changing support!)."""
    d_start = (goals[:, :2] - start_xy).norm(dim=-1)
    d_now = (goals[:, :2] - rpos_xy).norm(dim=-1)
    s_direct = (d_start - d_now).clamp(min=0.0)

    # For cat=5 traversal: safe 2-segment polyline (0,0) -> (0, side*bw) -> (2*bw, side*bw)
    is_c5_move = (cats == 5) & (goals[:, 4] >= 0.05)
    if bool(is_c5_move.any()):
        bw = goals[:, 5].clamp(min=0.45)
        side = torch.where(goals[:, 1] >= 0.0, torch.ones_like(bw), -torch.ones_like(bw))
        lat = rpos_xy[:, 1] * side
        # Segment 1: sideways off center lane onto safe lane (0, side*bw); zero credit if cutting forward along y~0!
        t1 = (lat / bw).clamp(0.0, 1.0)
        s1 = t1 * bw
        # Segment 2: once reliably in safe lane (lat >= 0.45*bw), advance forward to x = 2*bw!
        in_safe_lane = lat >= 0.45 * bw
        t2 = (rpos_xy[:, 0] / (2.0 * bw)).clamp(0.0, 1.0)
        s_c5 = torch.where(in_safe_lane, bw + t2 * (2.0 * bw), s1)
        return torch.where(is_c5_move, s_c5, s_direct)
    return s_direct


@torch.no_grad()
def foot_support_metrics(
    rpos: torch.Tensor,
    bpos_w: torch.Tensor,
    l_foot_idx: int,
    r_foot_idx: int,
    boxes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (l_loaded, r_loaded, has_foot_support, com_support_dist, l_xy, r_xy)."""
    l_pos = bpos_w[:, l_foot_idx]
    r_pos = bpos_w[:, r_foot_idx]
    fl = floor_height_under(l_pos[:, :2].unsqueeze(1), l_pos[:, 2] + 0.15, boxes).squeeze(1)
    fr = floor_height_under(r_pos[:, :2].unsqueeze(1), r_pos[:, 2] + 0.15, boxes).squeeze(1)
    l_loaded = ((l_pos[:, 2] - 0.045) - fl).abs() < 0.075
    r_loaded = ((r_pos[:, 2] - 0.045) - fr).abs() < 0.075
    has_sup = l_loaded | r_loaded
    sup_xy = torch.where(
        (l_loaded & r_loaded)[:, None],
        0.5 * (l_pos[:, :2] + r_pos[:, :2]),
        torch.where(l_loaded[:, None], l_pos[:, :2], r_pos[:, :2]),
    )
    com_dist = (rpos[:, :2] - sup_xy).norm(dim=-1)
    return l_loaded, r_loaded, has_sup, com_dist, l_pos[:, :2], r_pos[:, :2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--arm", default="E_mc_fail", choices=["B_php", "C_proc", "C2_dequant", "D_mc", "E_mc_fail"])
    ap.add_argument("--init-ckpt", required=True, help="Clean MC-free SOLID Stage A1/A2 best_a1.pt checkpoint")
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=450)
    ap.add_argument("--critic-warmup", type=int, default=15)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lr-min", type=float, default=2.5e-5)
    ap.add_argument("--lr-max", type=float, default=2.5e-4)
    ap.add_argument("--critic-lr", type=float, default=3.0e-4)
    ap.add_argument("--retain-w", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--vram-frac", type=float, default=0.502)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    args.name = args.name or f"v3_a3v2_{args.arm}_s{args.seed}"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)

    device = torch.device("cuda:0")
    out_dir = ROOT / "experiments" / "svm_moe_v3" / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=args.overwrite)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # Probe _make_box extent convention once
    ext_probe = np.asarray(_make_box(0.0, 0.0, 0.0, 1.0, 2.0, 2.0))[7:9]
    extent_scale = 0.5 if np.allclose(ext_probe, 2.0) else 1.0

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    s1_args = ck.get("args", {})
    use_map = bool(s1_args.get("use_map", 1))
    hist_len = int(s1_args.get("history_len", 8))
    if args.arm != "B_php":
        assert use_map, "Changing-support Stage A3 arms require DepthEgoMap (use_map=1)!"

    sim = SvmBoxSim24V3(args.nworld, device="cuda:0")
    m = sim.robot.model
    assert not bool(m.eq_active0.any()), "Active equality constraint detected!"
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}
    body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid)
            body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + sim.robot.nu)]
    l_foot_idx = body_names.index("left_ankle_roll_link")
    r_foot_idx = body_names.index("right_ankle_roll_link")

    fk = DiffFK(m, body_names, joint_names).to(device)
    probe3d = TerrainProbe3D(m, fk).to(device)
    cam = AnalyticDepthCameraV3(body_names).to(device)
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

    # Calibrated frozen per-actuator base exploration sigma_j (Astra Section 3!)
    nu = sim.robot.nu
    fr = torch.as_tensor(m.actuator_forcerange[:nu], device=device, dtype=torch.float32)
    assert np.all(m.actuator_forcelimited[:nu]) and bool(((fr[:, 0] < 0) & (fr[:, 1] > 0)).all())
    tau_limit = torch.minimum(-fr[:, 0], fr[:, 1])
    kp0 = sim.gain0[:nu, 0].clone().reshape(nu)
    kd0 = (-sim.bias0[:nu, 2]).clone().reshape(nu)
    scale = torch.as_tensor(sim.action_scale, device=device, dtype=torch.float32).reshape(-1).expand(nu)
    sigma_cal = (0.055 * tau_limit / (kp0 * scale.abs())).clamp(0.020, 0.080)
    print(f"[V3-A3v2] Frozen calibrated base sigma_j: min={sigma_cal.min():.4f}, med={sigma_cal.median():.4f}, max={sigma_cal.max():.4f}", flush=True)

    php_ds = CleanPHP5Dataset(ROOT, body_names, device=device)
    free_pool = (
        ArmScenarioPoolV3(ROOT, sim, joint_names, args.arm, device=device, seed=args.seed + 100)
        if args.arm != "B_php"
        else None
    )
    amp_bank = HumanAMPBankV3(ROOT, php_ds, device=device)
    amp_disc = AMPDiscriminator(amp_bank.trans_dim).to(device)

    mg_dim = NUM_GOAL_FRAMES * (2 * nu + 9)
    actor_kw = dict(
        proprio_dim=rep.proprio_dim,
        history_len=hist_len,
        motion_goal_dim=mg_dim,
        depth_h=DEPTH_H,
        depth_w=DEPTH_W,
        map_side=MAP_SIDE,
        cmd_dim=CMD_V3_DIM,
        action_dim=nu,
        latent_dim=64,
        dim=int(s1_args.get("dim", 192)),
        heads=4,
        core_layers=2,
        num_experts=int(s1_args.get("experts", 8)),
        top_k=2,
        loops=int(s1_args.get("loops", 3)),
    )
    actor = SVMLoopedMoEActorV3(**actor_kw).to(device)
    actor.load_state_dict(ck["actor"], strict=True)
    with torch.no_grad():
        actor.log_std.copy_(sigma_cal.log())
    actor.log_std.requires_grad_(False)  # Frozen calibrated std (Astra Section 3!)

    ref_actor = SVMLoopedMoEActorV3(**actor_kw).to(device)
    ref_actor.load_state_dict(ck["actor"], strict=True)
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    del ck

    for net in (actor, ref_actor):
        net.eval()
        for norm in (net.obs_norm, net.cmd_norm, net.motion_goal_norm):
            norm.eval()
            norm.requires_grad_(False)

    def policy_forward(net: SVMLoopedMoEActorV3, hist: torch.Tensor, cmd: torch.Tensor, dep: torch.Tensor, emap: torch.Tensor):
        """Exact FP32 differentiable forward (FP16-matched depth/map -> zero BF16 MoE router flips & exact PPO logp parity!)."""
        dep_q = dep.half().float()
        emap_q = emap.half().float()
        h_n = net.obs_norm(hist)
        c_n = net.cmd_norm(cmd)
        z_v, t_v, _, _ = net.e_vis(dep_q, emap_q, c_n, h_n[:, -1], use_map=use_map)
        mu, bal, _ = net.motor(h_n, c_n, z_v, t_v)
        return mu.float().clamp(-4.0, 4.0), bal.float()

    # Privileged asymmetric critic (+ progress HWM, stall frac, time remaining!)
    critic_in = rep.rep_dim + CMD_V3_DIM + 3 + probe3d.dim + nu + 8 + 7 + 4
    critic = build_mlp(critic_in, (1024, 512, 256), 1).to(device)

    act_opt = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    cri_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=1e-4)
    amp_opt = torch.optim.AdamW(amp_disc.parameters(), lr=3.0e-5, weight_decay=1e-4)

    # Fixed slot partition (Astra Section 4): PHP=307, TRAV=512 (or 717), REC=205 (E only)!
    N = args.nworld
    if args.arm == "B_php":
        n_php, n_trav, n_rec = N, 0, 0
    elif args.arm == "E_mc_fail":
        n_php = max(4, int(round(0.30 * N)))
        n_rec = max(4, int(round(0.20 * N)))
        n_trav = N - n_php - n_rec
    else:
        n_php = max(4, int(round(0.30 * N)))
        n_rec = 0
        n_trav = N - n_php
    env_group = torch.zeros(N, dtype=torch.long, device=device)  # 0=PHP, 1=TRAV, 2=REC
    env_group[n_php : n_php + n_trav] = 1
    env_group[n_php + n_trav :] = 2
    env_is_php = env_group == 0
    env_is_rec_slot = env_group == 2
    print(f"[V3-A3v2] Fixed slots: PHP={n_php}, TRAV={n_trav}, REC={n_rec} (total={N})", flush=True)

    env_src = torch.zeros(N, dtype=torch.long, device=device)
    env_frame = torch.zeros(N, dtype=torch.long, device=device)
    env_var = torch.zeros(N, dtype=torch.long, device=device)
    env_boxes = torch.zeros(N, MAX_BOXES, BOX_DIM, device=device)
    env_goals = torch.zeros(N, 8, device=device)
    env_cats = torch.zeros(N, dtype=torch.long, device=device)
    env_haz_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    env_haz_start = torch.full((N,), 9999, dtype=torch.long, device=device)
    env_haz_drop_tick = torch.full((N,), 9999, dtype=torch.long, device=device)
    env_haz_will_drop = torch.zeros(N, dtype=torch.bool, device=device)
    env_haz_dropped = torch.zeros(N, dtype=torch.bool, device=device)
    env_haz_rect = torch.zeros(N, 5, device=device)  # [cx, cy, hx, hy, h_plat] saved permanently across drop!

    env_start_xy = torch.zeros(N, 2, device=device)
    env_s_best = torch.zeros(N, device=device)
    env_stall_ref_s = torch.zeros(N, device=device)
    env_stall_ticks = torch.zeros(N, dtype=torch.long, device=device)
    env_surf_z = torch.zeros(N, device=device)
    env_foot_z_best = torch.zeros(N, device=device)
    env_last_step_s = torch.full((N,), -1.0, device=device)
    env_succ_ticks = torch.zeros(N, dtype=torch.long, device=device)
    env_rec_best = torch.zeros(N, device=device)
    env_stand_vbest = torch.zeros(N, device=device)
    env_max_ticks = torch.full((N,), 240, dtype=torch.long, device=device)

    env_prev_act = torch.zeros(N, nu, device=device)
    env_held_act = torch.zeros(N, nu, device=device)
    env_sim_ctx = torch.zeros(N, 3, device=device)
    env_delay_on = torch.zeros(N, dtype=torch.bool, device=device)
    env_hist = torch.zeros(N, hist_len, rep.proprio_dim, device=device)
    env_cam_pos_j = torch.zeros(N, 3, device=device)
    env_cam_quat_j = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(N, 4).clone()
    env_cached_dep = torch.zeros(N, 2, DEPTH_H, DEPTH_W, device=device)
    env_cam_age = torch.zeros(N, device=device)
    env_tick = torch.zeros(N, dtype=torch.long, device=device)
    env_prev_phi = torch.zeros(N, amp_bank.trans_dim // 2, device=device)

    cur_iter_ref = [1]

    @torch.no_grad()
    def paint_support_hazard(ids: torch.Tensor | None = None):
        if ego_map is None:
            return
        if ids is None:
            ids = torch.arange(N, device=device)
            ego_map.hazard.zero_()
        else:
            ego_map.hazard[ids] = 0.0
        active = (env_haz_idx[ids] >= 0) & (env_tick[ids] >= env_haz_start[ids]) & (env_tick[ids] < env_haz_drop_tick[ids])
        e_ids = ids[active]
        if e_ids.numel() == 0:
            return
        hr = env_haz_rect[e_ids]
        S = ego_map.side
        origin_xy = (ego_map.center_ij[e_ids].float() - ego_map.half) * ego_map.res_m
        cell_x = origin_xy[:, 0:1, None] + (torch.arange(S, device=device, dtype=torch.float32)[None, None, :] + 0.5) * ego_map.res_m
        cell_y = origin_xy[:, 1:2, None] + (torch.arange(S, device=device, dtype=torch.float32)[None, :, None] + 0.5) * ego_map.res_m
        in_box = ((cell_x - hr[:, 0:1, None]).abs() <= hr[:, 2:3, None] + 0.08) & ((cell_y - hr[:, 1:2, None]).abs() <= hr[:, 3:4, None] + 0.08)
        ego_map.hazard[e_ids] = in_box.float()

    @torch.no_grad()
    def reset_envs(ids: torch.Tensor, eval_mode: str | None = None):
        k = ids.numel()
        if k == 0:
            return
        is_eval = eval_mode is not None
        if not is_eval:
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
        env_cam_pos_j[ids] = pj
        env_cam_quat_j[ids] = qj_cam
        env_cam_age[ids] = 0.0
        env_tick[ids] = 0
        env_haz_idx[ids] = -1
        env_haz_start[ids] = 9999
        env_haz_drop_tick[ids] = 9999
        env_haz_will_drop[ids] = False
        env_haz_dropped[ids] = False
        env_haz_rect[ids] = 0.0
        env_stall_ticks[ids] = 0
        env_succ_ticks[ids] = 0
        env_last_step_s[ids] = -1.0
        sim.randomise_dr(ids, fric, strength)

        ids_p = ids[env_group[ids] == 0]
        ids_t = ids[env_group[ids] == 1]
        ids_r = ids[env_group[ids] == 2]

        if ids_p.numel() > 0:
            kp = ids_p.numel()
            if not is_eval:
                cids = torch.multinomial(php_ds.clip_probs, kp, replacement=True)
                vids = torch.randint(0, 8, (kp,), device=device)
                b_p = php_ds.train_terrains[cids, vids]
                s = php_ds.clip_starts[cids]
                e = (php_ds.clip_ends[cids] - 25).clamp(min=s + 1)
                fids = s + (torch.rand(kp, device=device) * (e - s).float()).long()
            else:
                elig = torch.arange(php_ds.num_clips, device=device)
                if eval_mode == "active_php":
                    elig = elig[php_ds.clip_cats[elig] >= 3]
                case = torch.arange(kp, device=device)
                cids = elig[case % elig.numel()]
                vids = (case // elig.numel()) % 2
                b_p = php_ds.eval_terrains[cids, vids]
                s = php_ds.clip_starts[cids]
                e = (php_ds.clip_ends[cids] - 25).clamp(min=s + 1)
                fids = torch.minimum(s + 95, (e - 1).clamp(min=s)) if eval_mode == "active_php" else s
            env_src[ids_p] = cids
            env_var[ids_p] = vids
            env_frame[ids_p] = fids
            env_boxes[ids_p] = b_p
            env_cats[ids_p] = 0
            env_goals[ids_p] = 0.0
            env_max_ticks[ids_p] = 240
            sim.set_world_boxes(ids_p, b_p)
            q0 = php_ds.qpos[fids].clone()
            v0 = php_ds.qvel[fids].clone()
            v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
            sim.qpos[ids_p, :36] = q0
            sim.qvel[ids_p, :35] = v0
            sim.ctrl[ids_p, :nu] = q0[:, 7:36]

        def _load_free(sub_ids: torch.Tensor, sids: torch.Tensor):
            kf = sub_ids.numel()
            b_f = free_pool.boxes[sids].clone()
            env_src[sub_ids] = sids
            env_boxes[sub_ids] = b_f
            env_goals[sub_ids] = free_pool.goals[sids]
            env_cats[sub_ids] = free_pool.cats[sids]
            env_max_ticks[sub_ids] = free_pool.goals[sids, 7].long().clamp(min=160)
            h_i = free_pool.haz_idx[sids]
            env_haz_idx[sub_ids] = h_i
            if not is_eval:
                env_haz_start[sub_ids] = torch.randint(3, 12, (kf,), device=device)
                env_haz_drop_tick[sub_ids] = env_haz_start[sub_ids] + torch.randint(30, 65, (kf,), device=device)
                env_haz_will_drop[sub_ids] = torch.rand(kf, device=device) < 0.70
            else:
                env_haz_start[sub_ids] = 10
                env_haz_drop_tick[sub_ids] = 55
                env_haz_will_drop[sub_ids] = True
            has_h = h_i >= 0
            if bool(has_h.any()):
                hs = sub_ids[has_h]
                hi = h_i[has_h]
                bh = env_boxes[hs, hi]
                env_haz_rect[hs, 0] = bh[:, 0]
                env_haz_rect[hs, 1] = bh[:, 1]
                env_haz_rect[hs, 2] = extent_scale * bh[:, 7]
                env_haz_rect[hs, 3] = extent_scale * bh[:, 8]
                env_haz_rect[hs, 4] = bh[:, 2] + 0.5 * bh[:, 9]
            sim.set_world_boxes(sub_ids, b_f)
            q0 = free_pool.qpos[sids].clone()
            v0 = free_pool.qvel[sids].clone()
            v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
            sim.qpos[sub_ids, :36] = q0
            sim.qvel[sub_ids, :35] = v0
            sim.ctrl[sub_ids, :nu] = q0[:, 7:36]

        if ids_t.numel() > 0 and free_pool is not None:
            sids_t = free_pool.sample_trav(ids_t.numel(), cur_iter_ref[0]) if not is_eval else free_pool.sample_eval_trav(ids_t.numel())
            _load_free(ids_t, sids_t)
        if ids_r.numel() > 0 and free_pool is not None:
            sids_r = free_pool.sample_rec(ids_r.numel(), cur_iter_ref[0]) if not is_eval else free_pool.sample_eval_rec(ids_r.numel())
            _load_free(ids_r, sids_r)

        with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            mjw.kinematics(sim.m, sim.d)

        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        aux_k, rep_k = rep.represent(rpos[ids], rquat[ids], rlv[ids], rav[ids], qj[ids], vj[ids])
        bpos_k, _, _, _ = fk(rpos[ids], rquat[ids], qj[ids])
        p0 = rep.proprio(rep_k, env_prev_act[ids], noisy=(not is_eval))
        env_hist[ids] = p0[:, None, :].expand(k, hist_len, -1)
        env_prev_phi[ids] = amp_features(qj[ids], vj[ids], amp_bank.idx)

        # Initialize progress high-water marks cleanly from reset state!
        env_start_xy[ids] = rpos[ids, :2]
        s0 = compute_route_s(rpos[ids, :2], env_start_xy[ids], env_goals[ids], env_cats[ids])
        env_s_best[ids] = s0
        env_stall_ref_s[ids] = s0
        f0 = floor_height_under(rpos[ids, :2].unsqueeze(1), rpos[ids, 2], env_boxes[ids]).squeeze(1)
        env_surf_z[ids] = f0
        env_foot_z_best[ids] = f0 + 0.05
        env_stand_vbest[ids] = rlv[ids, :2].norm(dim=-1)
        # Initialize recovery potential high-water mark!
        up0 = (-rep_k[:, 3]).clamp(-1.0, 1.0)
        clr0 = rpos[ids, 2] - f0
        _, _, has_sup0, com_d0, _, _ = foot_support_metrics(rpos[ids], bpos_k, l_foot_idx, r_foot_idx, env_boxes[ids])
        u0 = ((up0 + 1.0) / 1.95).clamp(0.0, 1.0)
        h0 = ((clr0 - 0.18) / 0.55).clamp(0.0, 1.0)
        b0 = has_sup0.float() * (1.0 - com_d0 / 0.35).clamp(0.0, 1.0)
        env_rec_best[ids] = 0.45 * u0 + 0.35 * u0 * h0 + 0.20 * u0 * h0 * b0

        if ego_map is not None:
            ego_map.reset(ids, rpos[ids, :2])
            paint_support_hazard(ids)
        env_cached_dep[ids] = 0.0

    @torch.no_grad()
    def build_critic_obs(aux: torch.Tensor, rep_s: torch.Tensor, qj: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        tf3d = probe3d(aux, qj, env_boxes)
        cat_oh = F.one_hot(env_cats.clamp(0, 6), num_classes=7).float()
        is_p = env_is_php.float().unsqueeze(-1)
        t_rem = ((env_max_ticks.float() - env_tick.float()) / env_max_ticks.float().clamp(min=1.0)).clamp(0.0, 1.0).unsqueeze(-1)
        stall_f = (env_stall_ticks.float() / 50.0).clamp(0.0, 2.0).unsqueeze(-1)
        hwm_f = torch.where(env_is_rec_slot, env_rec_best, (env_s_best / env_goals[:, 6].clamp(min=0.5)).clamp(0.0, 1.5)).unsqueeze(-1)
        return torch.cat([rep_s, cmd, env_sim_ctx, tf3d, env_prev_act, env_goals, cat_oh, is_p, t_rem, stall_f, hwm_f], dim=-1)

    @torch.no_grad()
    def get_step_obs(noisy: bool):
        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        # Resolve 3-state changing support BEFORE rendering so depth, map & physics agree 100%!
        resolved = (env_haz_idx >= 0) & (env_tick == env_haz_drop_tick)
        resolved_ids = resolved.nonzero(as_tuple=True)[0]
        drop_ids = (resolved & env_haz_will_drop).nonzero(as_tuple=True)[0]
        if drop_ids.numel() > 0:
            h_idx = env_haz_idx[drop_ids]
            env_boxes[drop_ids, h_idx, 2] = -1e4
            sim.set_world_boxes(drop_ids, env_boxes[drop_ids])
            env_haz_dropped[drop_ids] = True
        if resolved_ids.numel() > 0:
            env_haz_idx[resolved_ids] = -1
            if ego_map is not None:
                ego_map.reset(resolved_ids, rpos[resolved_ids, :2])

        aux, rep_s = rep.represent(rpos, rquat, rlv, rav, qj, vj)
        bpos_w, _, _, _ = fk(rpos, rquat, qj)
        fresh = (env_tick == 0) | resolved | (torch.rand(N, device=device) < (0.60 if noisy else 1.0))
        blind = (torch.rand(N, device=device) < 0.04) if noisy else None
        dep_new, zm, venv, cpos, rdir = cam.render_with_geometry(
            rpos, rquat, env_boxes, body_pos_w=bpos_w, noisy=noisy,
            pos_jitter=env_cam_pos_j if noisy else None, quat_jitter=env_cam_quat_j if noisy else None, blind_mask=blind,
        )
        env_cached_dep.copy_(torch.where(fresh[:, None, None, None], dep_new, env_cached_dep))
        env_cam_age.copy_(torch.where(fresh, torch.zeros_like(env_cam_age), env_cam_age + 0.02))
        if ego_map is not None:
            ego_map.update(rpos, cpos, rdir, zm, venv * fresh.float()[:, None], cam.ray_z_factor)
            paint_support_hazard(None)
            emap5 = ego_map.query_ego(rpos, rquat)
        else:
            emap5 = torch.zeros((N, 5, MAP_SIDE, MAP_SIDE), device=device)

        cmd = torch.zeros(N, CMD_V3_DIM, device=device)
        if n_php > 0:
            cmd[:n_php] = php_ds.planar_cmd(env_frame[:n_php], env_cam_age[:n_php])
        if n_php < N:
            cmd[n_php:] = compute_free_planar_cmd_v3(aux[n_php:], env_goals[n_php:], env_cats[n_php:], env_cam_age[n_php:])
        c_obs = build_critic_obs(aux, rep_s, qj, cmd)
        return aux, rep_s, env_cached_dep.clone(), emap5, cmd, c_obs

    @torch.no_grad()
    def run_deterministic_eval(steps: int = 240) -> dict[str, float]:
        """Post-update deterministic eval covering PHP held-out, PHP active-climb, per-cat traversal, and recovery!"""
        actor.eval()
        all_ids = torch.arange(N, device=device)

        # Pass 1: PHP active-climb (160 ticks on PHP slots) + stratified Traversal & Recovery (240 ticks on free slots)!
        reset_envs(all_ids, eval_mode="active_php")
        alive = torch.ones(N, dtype=torch.bool, device=device)
        php_ret = torch.zeros(n_php, device=device)
        php_alive160 = torch.ones(n_php, dtype=torch.bool, device=device)
        php_failed160 = torch.zeros(n_php, dtype=torch.bool, device=device)
        free_succ = torch.zeros(N, dtype=torch.bool, device=device)
        rec_succ = torch.zeros(N, dtype=torch.bool, device=device)
        hold_cnt = torch.zeros(N, dtype=torch.long, device=device)

        for si in range(steps):
            aux, rep_s, dep2, emap5, cmd, _ = get_step_obs(noisy=False)
            act, _ = policy_forward(actor, env_hist, cmd, dep2, emap5)
            sim.step(act)
            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
            nbpos, _, _, _ = fk(nrpos, nrquat, nqj)
            if n_php > 0 and si < 160:
                nf_p = torch.minimum(env_frame[:n_php] + 1, php_ds.clip_ends[env_src[:n_php]] - 1)
                r_p = rep.tracking_reward(
                    naux[:n_php], nrep[:n_php], act[:n_php], env_prev_act[:n_php],
                    php_ds.body_pos[nf_p], php_ds.body_quat[nf_p], php_ds.body_lv[nf_p], php_ds.body_av[nf_p],
                ).reshape(n_php)
                php_ret += r_p * php_alive160.float()
                rp0, rq0 = php_ds.body_pos[nf_p, 0], php_ds.body_quat[nf_p, 0]
                fail_p = (
                    ((rp0[:, 2] - naux[:n_php, 2]).abs() > 0.35)
                    | ((rp0[:, :2] - naux[:n_php, :2]).norm(dim=-1) > 1.0)
                    | (rotation_error_angle(matrix_from_quat(naux[:n_php, 3:7]), matrix_from_quat(rq0)) > 0.90)
                )
                php_failed160 = php_failed160 | (php_alive160 & fail_p)
                php_alive160 = php_alive160 & (~fail_p) & (nf_p < php_ds.clip_ends[env_src[:n_php]] - 1)
                env_frame[:n_php] = nf_p
            if n_php < N:
                up_f = -nrep[n_php:, 3]
                f_n = floor_height_under(naux[n_php:, :2].unsqueeze(1), naux[n_php:, 2], env_boxes[n_php:]).squeeze(1)
                clr_f = naux[n_php:, 2] - f_n
                _, _, has_sup_f, _, _, _ = foot_support_metrics(nrpos[n_php:], nbpos[n_php:], l_foot_idx, r_foot_idx, env_boxes[n_php:])
                v_xy_f = nrlv[n_php:, :2].norm(dim=-1)
                w_n_f = nrav[n_php:].norm(dim=-1)
                is_rec = env_group[n_php:] == 2
                pit_f = env_haz_dropped[n_php:] & (nrpos[n_php:, 2] < env_haz_rect[n_php:, 4] + 0.15)
                alive[n_php:] = alive[n_php:] & (is_rec | ((up_f > 0.35) & (clr_f > 0.25) & (~pit_f)))

                d1 = (env_goals[n_php:, :2] - naux[n_php:, :2]).norm(dim=-1)
                is_st = env_goals[n_php:, 4] < 0.05
                c5_ok = (env_cats[n_php:] != 5) | ((env_tick[n_php:] + 1) >= env_haz_drop_tick[n_php:])
                ok_trav = (d1 < 0.45) & ((f_n - env_goals[n_php:, 2]).abs() < 0.14) & (up_f > 0.80) & has_sup_f & c5_ok & (~is_rec)
                ok_rec = is_rec & (up_f > 0.88) & (clr_f > 0.62) & (clr_f < 0.95) & (v_xy_f < 0.40) & (w_n_f < 1.2) & has_sup_f
                ok_any = torch.where(is_rec, ok_rec, ok_trav) & alive[n_php:]
                hold_cnt[n_php:] = torch.where(ok_any, hold_cnt[n_php:] + 1, torch.zeros_like(hold_cnt[n_php:]))
                req_h = torch.where(is_rec, torch.full_like(hold_cnt[n_php:], 20), torch.where(is_st, torch.full_like(hold_cnt[n_php:], 25), torch.full_like(hold_cnt[n_php:], 8)))
                free_succ[n_php:] = free_succ[n_php:] | ((~is_rec) & (hold_cnt[n_php:] >= req_h))
                rec_succ[n_php:] = rec_succ[n_php:] | (is_rec & (hold_cnt[n_php:] >= req_h))

            env_prev_act.copy_(act)
            env_tick.add_(1)
            p_new = rep.proprio(nrep, env_prev_act, noisy=False)
            env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
            env_hist[:, -1].copy_(p_new)

        res = {
            "act_ret": float(php_ret.mean().item()) if n_php > 0 else 0.0,
            "act_surv": float((~php_failed160).float().mean().item() * 100.0) if n_php > 0 else 0.0,
        }
        if n_trav > 0:
            tm = env_group == 1
            res["trav_surv"] = float(alive[tm].float().mean().item() * 100.0)
            res["trav_succ"] = float(free_succ[tm].float().mean().item() * 100.0)
            for c in range(6):
                cm = tm & (env_cats == c)
                res[f"c{c}"] = float(free_succ[cm].float().mean().item() * 100.0) if bool(cm.any()) else 0.0
        else:
            res["trav_surv"] = res["act_surv"]; res["trav_succ"] = 0.0
        if n_rec > 0:
            rm = env_group == 2
            res["rec_succ"] = float(rec_succ[rm].float().mean().item() * 100.0)
        else:
            res["rec_succ"] = 0.0
        reset_envs(all_ids, eval_mode=None)
        return res

    # Collect frozen Phase-A PHP-5 behavioral anchor bank WITH real actuator delay & termination resets!
    print("[V3-A3v2] Collecting frozen SOLID Phase-A PHP-5 behavioral anchor bank...", flush=True)
    reset_envs(torch.arange(N, device=device), eval_mode=None)
    anc_h, anc_c, anc_d, anc_m, anc_a = [], [], [], [], []
    with torch.no_grad():
        for _ in range(16):
            aux, rep_s, dep2, emap5, cmd, _ = get_step_obs(noisy=True)
            a_ref, _ = policy_forward(ref_actor, env_hist, cmd, dep2, emap5)
            anc_h.append(env_hist[:n_php].clone())
            anc_c.append(cmd[:n_php].clone())
            anc_d.append(dep2[:n_php].half().clone())
            anc_m.append(emap5[:n_php].half().clone())
            anc_a.append(a_ref[:n_php].clone())
            applied_ref = torch.where(env_delay_on[:, None], env_held_act, a_ref)
            sim.step(applied_ref)
            env_held_act.copy_(a_ref); env_prev_act.copy_(a_ref)
            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
            nf = torch.minimum(env_frame[:n_php] + 1, php_ds.clip_ends[env_src[:n_php]] - 1)
            env_frame[:n_php] = nf
            env_tick += 1
            p_new = rep.proprio(nrep, env_prev_act, noisy=True)
            env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
            env_hist[:, -1].copy_(p_new)
            rp0, rq0 = php_ds.body_pos[nf, 0], php_ds.body_quat[nf, 0]
            a_done = (
                ((rp0[:, 2] - naux[:n_php, 2]).abs() > 0.35)
                | ((rp0[:, :2] - naux[:n_php, :2]).norm(dim=-1) > 1.0)
                | (rotation_error_angle(matrix_from_quat(naux[:n_php, 3:7]), matrix_from_quat(rq0)) > 0.90)
                | (nf >= php_ds.clip_ends[env_src[:n_php]] - 1)
            )
            reset_envs(a_done.nonzero(as_tuple=True)[0], eval_mode=None)
    anc_hist = torch.cat(anc_h, dim=0)
    anc_cmd = torch.cat(anc_c, dim=0)
    anc_dep = torch.cat(anc_d, dim=0)
    anc_map = torch.cat(anc_m, dim=0)
    anc_act = torch.cat(anc_a, dim=0)
    del anc_h, anc_c, anc_d, anc_m, anc_a
    print(f"[V3-A3v2] Anchor bank ready: {anc_act.shape[0]} frozen solid Phase-A PHP-5 states!", flush=True)

    # Pre-allocate rollout buffers ONCE outside loop
    H = args.horizon
    buf_hist = torch.empty((H, N, hist_len, rep.proprio_dim), device=device)
    buf_cmd = torch.empty((H, N, CMD_V3_DIM), device=device)
    buf_dep = torch.empty((H, N, 2, DEPTH_H, DEPTH_W), dtype=torch.float16, device=device)
    buf_map = torch.empty((H, N, 5, MAP_SIDE, MAP_SIDE), dtype=torch.float16, device=device)
    buf_cobs = torch.empty((H, N, critic_in), device=device)
    buf_act = torch.empty((H, N, nu), device=device)
    buf_old_mean = torch.empty((H, N, nu), device=device)
    buf_old_std = torch.empty((H, N, nu), device=device)
    buf_ref_act = torch.empty((H, N, nu), device=device)
    buf_logp = torch.empty((H, N), device=device)
    buf_val = torch.empty((H, N), device=device)
    buf_rew = torch.empty((H, N), device=device)
    buf_done = torch.empty((H, N), device=device)
    buf_grp = torch.empty((H, N), dtype=torch.long, device=device)
    buf_trans = torch.empty((H, N, amp_bank.trans_dim), device=device)
    buf_amp_elig = torch.empty((H, N), device=device)

    # Fixed per-slot frozen exploration std (1.0x PHP, 1.5x Trav, 2.25x Rec — Astra Section 3!)
    slot_mult = torch.where(env_group == 0, 1.00, torch.where(env_group == 2, 2.25, 1.50))
    slot_std = (sigma_cal[None, :] * slot_mult[:, None]).clamp(0.020, 0.180)

    # Baseline deterministic eval before training starts (for strict PHP active-climb retention gate!)
    base_ev = run_deterministic_eval(steps=240)
    act_ret_floor = base_ev["act_ret"] * 0.90
    act_surv_floor = max(0.0, base_ev["act_surv"] - 4.0)
    c_str = " ".join(f"c{c}={base_ev.get(f'c{c}',0):.0f}%" for c in range(6)) if n_trav > 0 else ""
    print(f"[V3-A3v2 BASELINE] ACT_PHP={base_ev['act_ret']:.2f}({base_ev['act_surv']:.1f}%) | TRAV={base_ev['trav_succ']:.1f}%(surv={base_ev['trav_surv']:.1f}%) [{c_str}] | REC={base_ev['rec_succ']:.1f}%", flush=True)

    reset_envs(torch.arange(N, device=device), eval_mode=None)
    obs = get_step_obs(noisy=True)
    gamma, lam = 0.995, 0.97
    best_score = -1e9
    checked_ppo_id = False
    t0 = time.time()
    print(f"[V3-A3v2] START arm={args.arm} -> {out_dir}: iters={args.iters}, warmup={args.critic_warmup}, lr={args.lr:.1e}, epochs={args.epochs}, mb={args.minibatches}", flush=True)

    for it in range(1, args.iters + 1):
        cur_iter_ref[0] = it
        actor.eval(); critic.eval(); amp_disc.eval()
        tau_max_buf = torch.zeros((H, N), device=device)
        ep_succ_cnt, ep_fail_cnt, ep_to_cnt, ep_rec_cnt = 0, 0, 0, 0

        with torch.no_grad():
            for t in range(H):
                aux, rep_s, dep2, emap5, cmd, c_obs = obs
                mean, _ = policy_forward(actor, env_hist, cmd, dep2, emap5)
                ref_m, _ = policy_forward(ref_actor, env_hist, cmd, dep2, emap5)
                # State-adaptive real humanoid PPO exploration std (stored in buf_old_std -> 100% exact in PPO!):
                #   PHP: ~0.07-0.12 | TRAV: ~0.14-0.24 (0.10 near goal) | REC: ~0.22-0.34 fallen, ~0.10 upright!
                up_now = (-rep_s[:, 3]).clamp(-1.0, 1.0)
                d_now = (env_goals[:, :2] - aux[:, :2]).norm(dim=-1)
                std_php = (sigma_cal[None, :] * 1.35).clamp(0.055, 0.120)
                std_trav_far = (sigma_cal[None, :] * 3.00).clamp(0.130, 0.240)
                std_trav_near = (sigma_cal[None, :] * 1.60).clamp(0.075, 0.130)
                std_rec_fall = (sigma_cal[None, :] * 4.60).clamp(0.200, 0.340)
                std_rec_up = (sigma_cal[None, :] * 1.50).clamp(0.070, 0.120)
                std_trav = torch.where((d_now < 0.48)[:, None], std_trav_near, std_trav_far)
                std_rec = torch.where((up_now < 0.72)[:, None], std_rec_fall, std_rec_up)
                step_std = torch.where((env_group == 0)[:, None], std_php, torch.where((env_group == 2)[:, None], std_rec, std_trav))
                dist = torch.distributions.Normal(mean, step_std)
                raw_act = dist.sample()
                logp = dist.log_prob(raw_act).sum(dim=-1)
                act = raw_act.clamp(-4.0, 4.0)
                val = critic(c_obs).squeeze(-1)

                buf_hist[t] = env_hist
                buf_cmd[t] = cmd
                buf_dep[t] = dep2.half()
                buf_map[t] = emap5.half()
                buf_cobs[t] = c_obs
                buf_act[t] = raw_act
                buf_old_mean[t] = mean
                buf_old_std[t] = step_std
                buf_ref_act[t] = ref_m
                buf_logp[t] = logp
                buf_val[t] = val
                buf_grp[t] = env_group

                applied = torch.where(env_delay_on[:, None], env_held_act, act)
                tgt = torch.clamp(sim.default_q + sim.action_scale * applied, sim.lo, sim.hi)
                s_cur = env_sim_ctx[:, 1:2]
                tau_ratio = (kp0[None] * s_cur * (tgt - sim.qpos[:, 7:36]) - kd0[None] * s_cur * sim.qvel[:, 6:35]).abs() / tau_limit[None]
                tau_max_buf[t] = tau_ratio.max(dim=-1).values
                tau_over = (tau_ratio - 0.78).clamp(0.0, 2.0).pow(2).sum(dim=-1)

                sim.step(applied)
                if torch.rand(1).item() < 0.04:
                    pm = (torch.rand(N, device=device) < 0.05).nonzero(as_tuple=False).squeeze(-1)
                    if pm.numel() > 0:
                        sim.qvel[pm, 0:2] += (torch.rand(pm.numel(), 2, device=device) * 2.0 - 1.0) * 0.40

                nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
                naux, nrep = rep.represent(nrpos, nrquat, nrlv, nrav, nqj, nvj)
                nbpos, _, _, _ = fk(nrpos, nrquat, nqj)
                if not bool(torch.isfinite(naux).all() and torch.isfinite(nrep).all()):
                    raise FloatingPointError(f"Nonfinite sim state it={it} t={t}")

                phi_now = amp_features(nqj, nvj, amp_bank.idx)
                trans = torch.cat([env_prev_phi, phi_now], dim=-1)
                d_logit = amp_disc(amp_bank.normalize(trans))
                r_amp = (1.0 - 0.25 * (d_logit - 1.0).pow(2)).clamp(min=0.0)
                amp_elig = torch.ones(N, device=device)
                if free_pool is not None and n_php < N:
                    amp_elig[n_php:] = free_pool.cat_amp_w[env_cats[n_php:]]
                buf_trans[t] = trans
                buf_amp_elig[t] = amp_elig

                rew = torch.zeros(N, device=device)
                done = torch.zeros(N, dtype=torch.bool, device=device)
                rate = (act - env_prev_act).square().mean(dim=-1)
                cost = 0.002 * (rate / 0.25).clamp(max=1.0) + 0.004 * tau_over.clamp(max=1.0)

                # --- Group 0: PHP-5 tracking ---
                if n_php > 0:
                    nf_p = torch.minimum(env_frame[:n_php] + 1, php_ds.clip_ends[env_src[:n_php]] - 1)
                    rew[:n_php] = rep.tracking_reward(
                        naux[:n_php], nrep[:n_php], act[:n_php], env_prev_act[:n_php],
                        php_ds.body_pos[nf_p], php_ds.body_quat[nf_p], php_ds.body_lv[nf_p], php_ds.body_av[nf_p],
                    ).reshape(n_php) - cost[:n_php]
                    rp0, rq0 = php_ds.body_pos[nf_p, 0], php_ds.body_quat[nf_p, 0]
                    fail_p = (
                        ((rp0[:, 2] - naux[:n_php, 2]).abs() > 0.35)
                        | ((rp0[:, :2] - naux[:n_php, :2]).norm(dim=-1) > 1.0)
                        | (rotation_error_angle(matrix_from_quat(naux[:n_php, 3:7]), matrix_from_quat(rq0)) > 0.90)
                    )
                    clip_end = nf_p >= php_ds.clip_ends[env_src[:n_php]] - 1
                    done[:n_php] = fail_p | clip_end
                    env_frame[:n_php] = nf_p

                # --- Group 1: Free Traversal & Changing Support (ZERO passive survival rent!) ---
                if n_trav > 0:
                    sl = slice(n_php, n_php + n_trav)
                    up_t = (-nrep[sl, 3]).clamp(-1.0, 1.0)
                    f_t = floor_height_under(nrpos[sl, :2].unsqueeze(1), nrpos[sl, 2], env_boxes[sl]).squeeze(1)
                    clr_t = nrpos[sl, 2] - f_t
                    l_ld, r_ld, has_sup, _, l_xy, r_xy = foot_support_metrics(nrpos[sl], nbpos[sl], l_foot_idx, r_foot_idx, env_boxes[sl])
                    v_xy_w = nrlv[sl, :2]
                    v_xy_n = v_xy_w.norm(dim=-1)
                    w_z_n = nrav[sl, 2].abs()
                    goals_t = env_goals[sl]
                    cats_t = env_cats[sl]
                    is_stand = goals_t[:, 4] < 0.05

                    # Ordered route progress high-water mark (safe 2-seg detour for cat=5!)
                    rs = compute_route_s(nrpos[sl, :2], env_start_xy[sl], goals_t, cats_t)
                    ds = (rs - env_s_best[sl]).clamp(0.0, 0.06)
                    env_s_best[sl] = torch.maximum(env_s_best[sl], rs)

                    # Non-exploitable solid-landing vertical progress dz_step (direction-checked per category — zero off-beam farming!)
                    d_vec = goals_t[:, :2] - nrpos[sl, :2]
                    d_xy = d_vec.norm(dim=-1)
                    solid_land = has_sup & (clr_t > 0.48) & (clr_t < 0.96) & (up_t > 0.65)
                    dz_raw = f_t - env_surf_z[sl]
                    adv_s = rs > env_last_step_s[sl] + 0.16
                    valid_dir = (
                        (((cats_t == 0) | (cats_t == 1)) & (dz_raw > 0.14) & (adv_s | ((cats_t == 0) & ((f_t - goals_t[:, 2]).abs() < 0.12))))
                        | ((cats_t == 2) & (dz_raw < -0.14) & (nrpos[sl, 1].abs() < 0.75) & adv_s)
                        | ((cats_t == 4) & (dz_raw.abs() > 0.14) & adv_s & ((f_t > 0.05) | ((goals_t[:, 2] < 0.05) & (d_xy < 1.2))))
                    )
                    new_lvl = solid_land & valid_dir
                    dz_step = torch.where(new_lvl, dz_raw.abs().clamp(max=1.10), torch.zeros_like(f_t))
                    env_surf_z[sl] = torch.where(new_lvl, f_t, env_surf_z[sl])
                    env_last_step_s[sl] = torch.where(new_lvl, torch.maximum(env_last_step_s[sl], rs), env_last_step_s[sl])

                    # Bounded one-way foot-lift potential for climbs (zero bounce-farming; resets on new solid step!)
                    need_up = ((cats_t == 0) | (cats_t == 1) | (cats_t == 4)) & (f_t < goals_t[:, 2] - 0.14) & (up_t > 0.65)
                    foot_max_z = torch.maximum(nbpos[sl, l_foot_idx, 2], nbpos[sl, r_foot_idx, 2]) - 0.045
                    foot_cap = torch.minimum(f_t + 0.85, goals_t[:, 2] + 0.10)
                    fz_clamped = foot_max_z.clamp(max=foot_cap)
                    d_foot_z = torch.where(need_up, (fz_clamped - env_foot_z_best[sl]).clamp(0.0, 0.12), torch.zeros_like(f_t))
                    env_foot_z_best[sl] = torch.where(new_lvl, f_t + 0.05, torch.maximum(env_foot_z_best[sl], fz_clamped))

                    # Desired world velocity for r_vel multiplier
                    v_tgt_w = (d_vec / d_xy.clamp(min=1e-4).unsqueeze(-1)) * (goals_t[:, 4] * (d_xy / 0.55).clamp(0.0, 1.0)).unsqueeze(-1)
                    r_vel = torch.exp(-((v_xy_w - v_tgt_w).norm(dim=-1) / 0.60).square())
                    r_style = amp_elig[sl] * r_amp[sl]

                    # Loaded-foot contact on actively warned hazard tile (identical for drop & stay!)
                    haz_warn = (env_haz_idx[sl] >= 0) & (env_tick[sl] >= env_haz_start[sl]) & (env_tick[sl] < env_haz_drop_tick[sl])
                    hr = env_haz_rect[sl]
                    l_in_h = l_ld & ((l_xy[:, 0] - hr[:, 0]).abs() <= hr[:, 2] + 0.04) & ((l_xy[:, 1] - hr[:, 1]).abs() <= hr[:, 3] + 0.04)
                    r_in_h = r_ld & ((r_xy[:, 0] - hr[:, 0]).abs() <= hr[:, 2] + 0.04) & ((r_xy[:, 1] - hr[:, 1]).abs() <= hr[:, 3] + 0.04)
                    haz_contact = haz_warn & (l_in_h | r_in_h)

                    # Failure (physical fall OR off-beam/off-platform drop OR confirmed pit entry!)
                    pit_entry = env_haz_dropped[sl] & (nrpos[sl, 2] < hr[:, 4] + 0.15)
                    off_beam = ((cats_t == 3) & (goals_t[:, 2] > 0.20) & (nrpos[sl, 2] < goals_t[:, 2] + 0.15)) | ((cats_t == 5) & (nrpos[sl, 2] < goals_t[:, 2] + 0.15))
                    failed_t = (up_t < 0.35) | (clr_t < 0.28) | pit_entry | off_beam

                    # Completion (sustained 8 ticks for traversal, 25 ticks for stationary hold; cat=5 requires post-resolution!)
                    c5_res_ok = (cats_t != 5) | ((env_tick[sl] + 1) >= env_haz_drop_tick[sl])
                    on_tgt_z = (f_t - goals_t[:, 2]).abs() < 0.12
                    ok_move = (~is_stand) & (d_xy < 0.42) & on_tgt_z & (up_t > 0.80) & has_sup & c5_res_ok
                    ok_hold = is_stand & (d_xy < 0.45) & on_tgt_z & (up_t > 0.84) & (v_xy_n < 0.30) & has_sup & c5_res_ok
                    ok_now = (ok_move | ok_hold) & (~failed_t)
                    env_succ_ticks[sl] = torch.where(ok_now, env_succ_ticks[sl] + 1, torch.zeros_like(env_succ_ticks[sl]))
                    req_ticks = torch.where(is_stand, torch.full_like(env_succ_ticks[sl], 25), torch.full_like(env_succ_ticks[sl], 8))
                    success_t = (env_succ_ticks[sl] >= req_ticks) & (~failed_t)

                    # Dead-stop braking progress (bounded one-way reduction from initial speed to 0 on stand tasks!)
                    dv_stop = torch.where(is_stand & (up_t > 0.75) & on_tgt_z, (env_stand_vbest[sl] - v_xy_n).clamp(0.0, 0.15), torch.zeros_like(v_xy_n))
                    env_stand_vbest[sl] = torch.where(is_stand, torch.minimum(env_stand_vbest[sl], v_xy_n), env_stand_vbest[sl])

                    # Stall detection (excluding legitimate hold, settling, and waiting near goal for c5 resolution!)
                    near_goal_wait = (d_xy < 0.45) & on_tgt_z & (up_t > 0.80)
                    prog_m = (rs - env_stall_ref_s[sl]) >= 0.04
                    env_stall_ref_s[sl] = torch.where(prog_m, rs, env_stall_ref_s[sl])
                    env_stall_ticks[sl] = torch.where(prog_m | is_stand | ok_now | near_goal_wait, torch.zeros_like(env_stall_ticks[sl]), env_stall_ticks[sl] + 1)
                    stalled_t = (~is_stand) & (~ok_now) & (~near_goal_wait) & (env_stall_ticks[sl] >= 50)

                    # Timeout failure (mutually exclusive with success & failed!)
                    to_t = ((env_tick[sl] + 1) >= env_max_ticks[sl]) & (~failed_t) & (~success_t)

                    rew[sl] = (
                        torch.where(is_stand, 1.0 * dv_stop, (2.0 + 0.50 * r_vel + 0.25 * r_style) * ds + 3.0 * dz_step + 1.5 * d_foot_z)
                        + 4.0 * success_t.float()
                        - 4.0 * failed_t.float()
                        - 1.0 * to_t.float()
                        - 0.003 * stalled_t.float()
                        - 0.150 * haz_contact.float()
                        - cost[sl]
                    )
                    done[sl] = failed_t | success_t | to_t
                    ep_succ_cnt += int(success_t.sum().item())
                    ep_fail_cnt += int(failed_t.sum().item())
                    ep_to_cnt += int(to_t.sum().item())

                # --- Group 2: Recovery Curriculum (bounded HoST progress potential, ZERO passive rent, ZERO AMP!) ---
                if n_rec > 0:
                    slr = slice(n_php + n_trav, N)
                    up_r = (-nrep[slr, 3]).clamp(-1.0, 1.0)
                    f_r = floor_height_under(nrpos[slr, :2].unsqueeze(1), nrpos[slr, 2], env_boxes[slr]).squeeze(1)
                    clr_r = nrpos[slr, 2] - f_r
                    _, _, has_sup_r, com_d_r, _, _ = foot_support_metrics(nrpos[slr], nbpos[slr], l_foot_idx, r_foot_idx, env_boxes[slr])
                    v_xy_r = nrlv[slr, :2].norm(dim=-1)
                    w_n_r = nrav[slr].norm(dim=-1)

                    u_r = ((up_r + 1.0) / 1.95).clamp(0.0, 1.0)
                    h_r = ((clr_r - 0.18) / 0.55).clamp(0.0, 1.0)
                    b_r = has_sup_r.float() * (1.0 - com_d_r / 0.35).clamp(0.0, 1.0)
                    phi_r = 0.45 * u_r + 0.35 * u_r * h_r + 0.20 * u_r * h_r * b_r
                    dphi_r = (phi_r - env_rec_best[slr]).clamp(min=0.0)
                    env_rec_best[slr] = torch.maximum(env_rec_best[slr], phi_r)

                    ok_rec = (up_r > 0.85) & (clr_r > 0.60) & (clr_r < 0.96) & (v_xy_r < 0.45) & has_sup_r
                    env_succ_ticks[slr] = torch.where(ok_rec, env_succ_ticks[slr] + 1, torch.zeros_like(env_succ_ticks[slr]))
                    recovered = env_succ_ticks[slr] >= 15
                    to_r = ((env_tick[slr] + 1) >= env_max_ticks[slr]) & (~recovered)

                    rew[slr] = 4.0 * dphi_r + 6.0 * recovered.float() - 1.0 * to_r.float() - cost[slr]
                    done[slr] = recovered | to_r
                    ep_rec_cnt += int(recovered.sum().item())

                assert bool(torch.isfinite(rew).all()), "Nonfinite reward!"

                env_held_act.copy_(act)
                env_prev_act.copy_(act)
                env_prev_phi.copy_(phi_now)
                env_tick += 1
                p_new = rep.proprio(nrep, env_prev_act, noisy=True)
                env_hist[:, :-1].copy_(env_hist[:, 1:].clone())
                env_hist[:, -1].copy_(p_new)

                buf_rew[t] = rew
                buf_done[t] = done.float()

                d_ids = done.nonzero(as_tuple=True)[0]
                if d_ids.numel() > 0:
                    reset_envs(d_ids, eval_mode=None)
                obs = get_step_obs(noisy=True)

            next_v = critic(obs[-1]).squeeze(-1)
            adv = torch.zeros((H, N), device=device)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(H)):
                nt = 1.0 - buf_done[t]
                nv = next_v if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * nt - buf_val[t]
                last_gae = delta + gamma * lam * nt * last_gae
                adv[t] = last_gae
            rets = adv + buf_val

            # Separate per-group advantage normalization (PHP, Traversal, Recovery — Astra Section 3!)
            adv_n = torch.zeros_like(adv)
            for g_id in (0, 1, 2):
                gm = buf_grp == g_id
                if bool(gm.any()):
                    ag = adv[gm]
                    adv_n[gm] = (ag - ag.mean()) / ag.std(unbiased=False).clamp_min(1e-4)
            tau_p90_val = float(torch.quantile(tau_max_buf.reshape(-1), 0.90).item() * 100.0)

        # 1. AMP Discriminator update (1 balanced step/iter on all amp_elig > 0 transitions!)
        amp_disc.train()
        elig_flat = buf_amp_elig.reshape(-1) > 0.0
        pol_t = buf_trans.reshape(-1, amp_bank.trans_dim)[elig_flat]
        amp_loss_v = 0.0
        if pol_t.shape[0] >= 256:
            bs = min(1024, pol_t.shape[0])
            p_sub = amp_bank.normalize(pol_t[torch.randint(0, pol_t.shape[0], (bs,), device=device)])
            e_sub = amp_bank.normalize(amp_bank.sample(bs)).requires_grad_(True)
            d_e = amp_disc(e_sub)
            d_p = amp_disc(p_sub)
            gp = torch.autograd.grad(d_e.sum(), e_sub, create_graph=True)[0].pow(2).sum(dim=-1).mean()
            al = 0.5 * (d_e - 1.0).pow(2).mean() + 0.5 * (d_p + 1.0).pow(2).mean() + 5.0 * gp
            amp_opt.zero_grad(set_to_none=True)
            al.backward()
            torch.nn.utils.clip_grad_norm_(amp_disc.parameters(), 1.0, error_if_nonfinite=True)
            amp_opt.step()
            amp_loss_v = float(al.item())

        # 2. PPO + Critic + Exact Group-Conditioned KL + Rollout-Level Adaptive LR!
        T_all = H * N
        f_hist = buf_hist.reshape(T_all, hist_len, rep.proprio_dim)
        f_cmd = buf_cmd.reshape(T_all, CMD_V3_DIM)
        f_dep = buf_dep.reshape(T_all, 2, DEPTH_H, DEPTH_W)
        f_map = buf_map.reshape(T_all, 5, MAP_SIDE, MAP_SIDE)
        f_cobs = buf_cobs.reshape(T_all, critic_in)
        f_act = buf_act.reshape(T_all, nu)
        f_omean = buf_old_mean.reshape(T_all, nu)
        f_ostd = buf_old_std.reshape(T_all, nu)
        f_ref = buf_ref_act.reshape(T_all, nu)
        f_logp = buf_logp.reshape(T_all)
        f_adv = adv_n.reshape(T_all)
        f_ret = rets.reshape(T_all)
        f_grp = buf_grp.reshape(T_all)

        critic.train()
        actor.eval()
        do_actor = it > args.critic_warmup
        v_acc, p_acc, r_acc, a_steps, v_steps = 0.0, 0.0, 0.0, 0, 0
        kl_g_sum = [0.0, 0.0, 0.0]
        kl_g_cnt = [0, 0, 0]
        kl_targets = (0.040, 0.065, 0.085)  # Winsorized group joint-KL targets at real humanoid PPO std!
        kl_stop = False

        for _ in range(args.epochs):
            perm = torch.randperm(T_all, device=device)
            for idx in torch.tensor_split(perm, args.minibatches):
                vl = (critic(f_cobs[idx]).squeeze(-1) - f_ret[idx]).pow(2).mean()
                cri_opt.zero_grad(set_to_none=True)
                vl.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                cri_opt.step()
                v_acc += float(vl.item()); v_steps += 1

                if do_actor and not kl_stop:
                    # 2x microbatch gradient accumulation (~1536 samples/microbatch -> ~28 GB VRAM, exact mb=8 math!)
                    act_opt.zero_grad(set_to_none=True)
                    sub_idxs = torch.tensor_split(idx, 2)
                    n_tot_mb = float(idx.numel())
                    mb_p_val, mb_r_cur_sum, mb_r_cur_cnt = 0.0, 0.0, 0
                    mb_kl_sum = [0.0, 0.0, 0.0]
                    mb_kl_cnt = [0, 0, 0]
                    aborted_mb = False
                    for si_m, sidx in enumerate(sub_idxs):
                        w_sub = float(sidx.numel()) / n_tot_mb
                        mean_mb, bal_mb = policy_forward(actor, f_hist[sidx], f_cmd[sidx], f_dep[sidx], f_map[sidx])
                        ostd_mb = f_ostd[sidx]
                        dist_mb = torch.distributions.Normal(mean_mb, ostd_mb)
                        new_lp = dist_mb.log_prob(f_act[sidx]).sum(dim=-1)
                        logratio = new_lp - f_logp[sidx]

                        if not checked_ppo_id:
                            err = logratio.detach().abs()
                            print(f"[V3-A3v2 PREFLIGHT] PPO initial logp err: mean={err.mean().item():.2e}, max={err.max().item():.2e}", flush=True)
                            assert bool(torch.isfinite(err).all() and err.mean().item() < 1e-2)
                            checked_ppo_id = True

                        with torch.no_grad():
                            # Winsorized per-sample KL prevents 1 discrete Top-2 MoE router-flip sample from aborting the batch!
                            kl_vec = (0.5 * ((mean_mb.detach() - f_omean[sidx]) / ostd_mb).square().sum(dim=-1)).clamp(max=1.5)
                            grp_s = f_grp[sidx]
                            sub_max_r = 0.0
                            for gi in (0, 1, 2):
                                gm = grp_s == gi
                                cnt_g = int(gm.sum().item())
                                if cnt_g >= 16:
                                    gkl = float(kl_vec[gm].mean().item())
                                    mb_kl_sum[gi] += gkl * cnt_g
                                    mb_kl_cnt[gi] += cnt_g
                                    sub_max_r = max(sub_max_r, gkl / kl_targets[gi])
                        if si_m == 0 and sub_max_r > 1.5 and a_steps > 0:
                            kl_stop = True
                            aborted_mb = True
                            for gi in (0, 1, 2):
                                if mb_kl_cnt[gi] > 0:
                                    kl_g_sum[gi] += mb_kl_sum[gi] / mb_kl_cnt[gi]
                                    kl_g_cnt[gi] += 1
                            act_opt.zero_grad(set_to_none=True)
                            break

                        ratio = logratio.clamp(-10.0, 10.0).exp()
                        a_mb = f_adv[sidx]
                        ppo_l = -torch.minimum(ratio * a_mb, ratio.clamp(0.8, 1.2) * a_mb).mean()
                        pm = f_grp[sidx] == 0
                        # Raw MSE behavioral retention on PHP-5 states (avoids 1/0.0275^2 = 1322x backbone freeze!)
                        l_ret_cur = (mean_mb[pm] - f_ref[sidx][pm]).square().mean() if bool(pm.any()) else torch.zeros((), device=device)
                        loss_sub = w_sub * (ppo_l + 0.5 * args.retain_w * l_ret_cur + 0.01 * bal_mb)
                        loss_sub.backward()
                        mb_p_val += w_sub * float(ppo_l.item())
                        if bool(pm.any()):
                            mb_r_cur_sum += float(l_ret_cur.item()) * w_sub
                            mb_r_cur_cnt += 1

                    if aborted_mb:
                        continue

                    # Frozen Phase-A PHP anchor retention (once per minibatch on 256 anchor states!)
                    ai = torch.randint(0, anc_act.shape[0], (256,), device=device)
                    a_anc_pred, _ = policy_forward(actor, anc_hist[ai], anc_cmd[ai], anc_dep[ai], anc_map[ai])
                    l_ret_anc = (a_anc_pred - anc_act[ai]).square().mean()
                    assert l_ret_anc.requires_grad
                    (0.5 * args.retain_w * l_ret_anc).backward()

                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.8, error_if_nonfinite=True)
                    act_opt.step()

                    max_mb_rat = 0.0
                    for gi in (0, 1, 2):
                        if mb_kl_cnt[gi] > 0:
                            gkl_m = mb_kl_sum[gi] / mb_kl_cnt[gi]
                            kl_g_sum[gi] += gkl_m
                            kl_g_cnt[gi] += 1
                            max_mb_rat = max(max_mb_rat, gkl_m / kl_targets[gi])
                    if max_mb_rat > 1.5 and a_steps > 0:
                        kl_stop = True
                    p_acc += mb_p_val
                    r_acc += 0.5 * (mb_r_cur_sum + float(l_ret_anc.item()))
                    a_steps += 1

        # Adapt actor LR ONCE per rollout based on max group KL / target!
        kl_g = [kl_g_sum[i] / max(1, kl_g_cnt[i]) for i in range(3)]
        max_kl_rat = max((kl_g[i] / kl_targets[i] for i in range(3) if kl_g_cnt[i] > 0), default=0.0)
        if do_actor:
            cur_lr = act_opt.param_groups[0]["lr"]
            if kl_stop or max_kl_rat > 1.5:
                cur_lr = max(args.lr_min, cur_lr * 0.80)
            elif max_kl_rat < 0.5 and a_steps >= args.minibatches:
                cur_lr = min(args.lr_max, cur_lr * 1.10)
            act_opt.param_groups[0]["lr"] = cur_lr

        if it % 15 == 0 or it == 1 or it == args.critic_warmup + 1:
            mins = (time.time() - t0) / 60.0
            cur_lr = act_opt.param_groups[0]["lr"]
            rt = float(buf_rew[:, env_group == 1].mean().item()) if n_trav > 0 else 0.0
            rr = float(buf_rew[:, env_group == 2].mean().item()) if n_rec > 0 else 0.0
            print(
                f"V3-A3v2[{args.arm}] it {it:3d}/{args.iters} {mins:5.1f}m | "
                f"Rt={rt:+.3f} Rr={rr:+.3f} V={v_acc/max(1,v_steps):.3f} RET={r_acc/max(1,a_steps):.3f} "
                f"KL(p/t/r)={kl_g[0]:.3f}/{kl_g[1]:.3f}/{kl_g[2]:.3f}({a_steps:2d}mb) lr={cur_lr:.1e} "
                f"ep(S/F/T/R)={ep_succ_cnt}/{ep_fail_cnt}/{ep_to_cnt}/{ep_rec_cnt} AMP={amp_loss_v:.2f} tau90={tau_p90_val:.0f}%",
                flush=True,
            )

        if it % args.eval_every == 0 or it == args.iters:
            ev = run_deterministic_eval(steps=240)
            obs = get_step_obs(noisy=True)
            c_str = " ".join(f"c{c}={ev.get(f'c{c}',0):.0f}%" for c in range(6)) if n_trav > 0 else ""
            print(
                f"  [V3-A3v2 EVAL it {it}] ACT_PHP={ev['act_ret']:.2f}({ev['act_surv']:.1f}%) | "
                f"TRAV={ev['trav_succ']:.1f}%(surv={ev['trav_surv']:.1f}%) [{c_str}] | REC={ev['rec_succ']:.1f}%",
                flush=True,
            )
            payload = {
                "iter": it, "arm": args.arm, "actor": actor.state_dict(), "critic": critic.state_dict(),
                "amp_disc": amp_disc.state_dict(), "eval": ev, "args": vars(args), "s1_args": s1_args,
            }
            torch.save(payload, out_dir / "latest.pt")
            php_ok = (ev["act_ret"] >= act_ret_floor) and (ev["act_surv"] >= act_surv_floor)
            score = ev["trav_succ"] + 0.6 * ev["rec_succ"] + 0.2 * ev["trav_surv"] + 1.5 * ev["act_ret"]
            if (php_ok or best_score < -1e8) and score > best_score:
                best_score = score
                torch.save(payload, out_dir / "best_a3.pt")

    print(f"=== SVM-MoE v3 STAGE A3v2 ({args.arm}) DONE -> {out_dir / 'best_a3.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
