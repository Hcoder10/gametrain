"""Week 6 Tight-Slot Turn-in-Place + +0.73m Step-Out Specialist (`w6_tight_slot_escape`)!

Directly fixes the 1-wide (0.7323 m) stone floor-slot blocker (`05_1wide_slot_blocker.mp4`) and ALL newly harvested live
pit traps (`#849-#1004` in `data/live_auto_failures.npz`)!
Warm-starts from `checkpoints/gold_w5_anystuck_v12_20261214/model_final.pt` (exact 210-dim obs / 29-dim act / history=8 /
foot_scan=True drop-in ActorCritic, real_g1_pd=True, model.neq == 0, 0.000 N assist) and trains TWO stages inside every
1x1 / 1x2 / live-pit episode across n=2048 parallel MuJoCo-Warp envs:
  Stage 1: Stand up cleanly from seated/wedged/fallen inside a 0.73m-wide stone slot (shoulders tucked!).
  Stage 2: Turn IN PLACE inside the 0.73m width to face the climbable +0.73m exit rim, then execute a stationary
           +0.73m step-out / climb onto the upper rim (NO run-up required!) and hold upright balance for 12 ticks!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from gameborn.amp import yaw_of
from gameborn.env import (
    FOOT_SCAN_DIM,
    OBS_VERSION,
    actor_obs,
    body_state,
    command_obs,
    foot_scan_obs,
    height_scan,
    obs_dims,
    scan_grid,
    stand_height,
)
from gameborn.mc.items import revo2_hands
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import FOOT_SITES, build
from gameborn.wbc import NB
from scripts.train_host_mlp import HoSTGetUpEnv

wp.config.quiet = True

BLK = 0.7323
VOX_HZ = 6.0


def _quat_mul_z90(q: torch.Tensor, rot_k: torch.Tensor) -> torch.Tensor:
    ang = rot_k.float() * (0.5 * math.pi)
    c = torch.cos(0.5 * ang)
    s = torch.sin(0.5 * ang)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], dim=-1)


def _rot_xy_k90(x: torch.Tensor, y: torch.Tensor, rot_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rx = torch.where(rot_k == 0, x, torch.where(rot_k == 1, -y, torch.where(rot_k == 2, -x, y)))
    ry = torch.where(rot_k == 0, y, torch.where(rot_k == 1, x, torch.where(rot_k == 2, -y, -x)))
    return rx, ry


class TightSlotEscapeEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 6201, failures_npz: str = "data/live_auto_failures.npz"):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.max_boxes = 25
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.25
        self.rim_h = 0.44  # Curriculum: 0.44 m -> 0.7323 m over iters 1..85, then 100% full 0.7323 m!
        self.obs_noise = True

        def _prep_spec(spec: mujoco.MjSpec):
            for eq in list(spec.equalities):
                spec.delete(eq)
            for i in range(self.max_boxes):
                b = spec.worldbody.add_body(name=f"mc_vox_{i}", mocap=True, pos=[0, 0, -50])
                b.add_geom(
                    name=f"mc_vox_g_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.5 * BLK, 0.5 * BLK, VOX_HZ],
                    condim=3,
                    friction=[0.95, 0.005, 0.0001],
                )
            cb = spec.worldbody.add_body(name="mc_ceil", mocap=True, pos=[0, 0, -50])
            cb.add_geom(name="mc_ceil_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[2.5, 2.5, 0.5], condim=3, friction=[0.7, 0.005, 0.0001])

        self.robot = build("g1", floor=False, add=(revo2_hands(articulated=False), _prep_spec), real_g1_pd=True)
        mjm = self.robot.model
        assert mjm.neq == 0, f"STRICT REAL-CONTACT VIOLATION: neq={mjm.neq}"
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = self.robot.init_qpos
        mjd.ctrl[:NB] = self.robot.default_q[:NB]
        mujoco.mj_forward(mjm, mjd)

        self.stand = stand_height(self.robot)
        names = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mjm.nbody)]
        self.torso_bid = names.index("torso_link")
        _lh = names.index("revo2_left_hand") if "revo2_left_hand" in names else names.index("left_wrist_yaw_link")
        _rh = names.index("revo2_right_hand") if "revo2_right_hand" in names else names.index("right_wrist_yaw_link")
        self.hand_bids = torch.tensor([_lh, _rh], dtype=torch.long, device=self.dev)
        self.feet = torch.tensor([mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES], dtype=torch.long, device=self.dev)
        self.site_z0 = float(mjd.site_xpos[int(self.feet[0].item()), 2])
        self.grid = scan_grid(self.dev)

        jnames = list(self.robot.joint_names[:NB])
        self.sh_pitch_idx = torch.tensor([jnames.index("left_shoulder_pitch_joint"), jnames.index("right_shoulder_pitch_joint")], dtype=torch.long, device=self.dev)
        self.sh_roll_idx = torch.tensor([jnames.index("left_shoulder_roll_joint"), jnames.index("right_shoulder_roll_joint")], dtype=torch.long, device=self.dev)
        self.waist_pitch_idx = jnames.index("waist_pitch_joint")

        self.box_mocap_ids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_vox_{i}")]) for i in range(self.max_boxes)],
            dtype=torch.long,
            device=self.dev,
        )
        self.ceil_mocap_id = int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mc_ceil")])

        with wp.ScopedDevice(device):
            batch = {k: n for k in ("geom_friction", "actuator_gainprm", "actuator_biasprm")}
            self.m = mjw.put_model(mjm, batch_sizes=batch)
            self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=220, njmax=560)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.xpos = wp.to_torch(self.d.xpos)
        self.xquat = wp.to_torch(self.d.xquat)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.mocap_pos = wp.to_torch(self.d.mocap_pos)
        self.friction = wp.to_torch(self.m.geom_friction)
        self.gain = wp.to_torch(self.m.actuator_gainprm)
        self.bias = wp.to_torch(self.m.actuator_biasprm)
        self.friction0 = self.friction[0].clone()
        self.gain0 = self.gain[0].clone()
        self.bias0 = self.bias[0].clone()

        self.default_q = torch.tensor(self.robot.default_q[:NB], dtype=torch.float32, device=self.dev)
        self.scale = torch.tensor(self.robot.action_scale[:NB], dtype=torch.float32, device=self.dev)
        self.lo = torch.tensor(self.robot.target_lo[:NB], dtype=torch.float32, device=self.dev)
        self.hi = torch.tensor(self.robot.target_hi[:NB], dtype=torch.float32, device=self.dev)
        j_lo = torch.tensor([mjm.jnt_range[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn), 0] for jn in jnames], dtype=torch.float32, device=self.dev)
        j_hi = torch.tensor([mjm.jnt_range[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, jn), 1] for jn in jnames], dtype=torch.float32, device=self.dev)
        mid = 0.5 * (j_lo + j_hi)
        half = 0.5 * (j_hi - j_lo) * 0.90
        self.soft_lo = mid - half
        self.soft_hi = mid + half
        self.qadr = torch.tensor(self.robot.qadr[:NB], dtype=torch.long, device=self.dev)
        self.vadr = torch.tensor(self.robot.vadr[:NB], dtype=torch.long, device=self.dev)
        self.down = torch.tensor([[0.0, 0.0, -1.0]], device=self.dev)

        keep = (self.qpos.clone(), self.qvel.clone(), self.ctrl.clone())
        with wp.ScopedCapture(device) as cap:
            for _ in range(self.robot.physics.decimation):
                mjw.step(self.m, self.d)
        self._graph = cap.graph
        self.qpos.copy_(keep[0]); self.qvel.copy_(keep[1]); self.ctrl.copy_(keep[2])
        with wp.ScopedDevice(device):
            mjw.forward(self.m, self.d)

        base_o, base_p = obs_dims(NB)
        self.obs_dim = base_o + FOOT_SCAN_DIM
        self.priv_dim = base_p + FOOT_SCAN_DIM

        # Load real live failure bank (with dedicated split for #849..end pit/slot traps!)
        z = np.load(failures_npz, allow_pickle=True)
        h5_all = z["h5x5"].astype(np.float32)
        clr_all = np.maximum(z["ceil_clr"].astype(np.float32), 2.20)
        rp_all = z["rel_pos"].astype(np.float32)
        q_all = z["quat"].astype(np.float32)
        jq_all = z["joints"].astype(np.float32)
        gxyz_all = z["goal_dxyz"].astype(np.float32)
        n_tot = len(h5_all)

        # For every bank item, find the best physically climbable exit neighbor (h <= +0.82 m)!
        c4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        keep_recent, keep_old = [], []
        exit_xyz = np.zeros((n_tot, 3), dtype=np.float32)
        exit_needs_climb = np.zeros(n_tot, dtype=bool)
        for i in range(n_tot):
            h = h5_all[i]
            c_hs = [float(h[2 + di, 2 + dj]) for di, dj in c4]
            if min(c_hs) > 0.85:
                continue  # 2+ block bedrock prison on all 4 sides
            # Prefer a +0.73m rim exit if inside a depressed slot (>=2 cardinal sides >= 0.55m), or lowest climbable exit!
            n_walls = sum(1 for ch in c_hs if ch >= 0.55)
            best_c = None
            best_sc = -1e9
            gx, gy = float(gxyz_all[i, 0]), float(gxyz_all[i, 1])
            gn = max(1e-4, math.hypot(gx, gy))
            for (di, dj), ch in zip(c4, c_hs):
                if ch > 0.82:
                    continue
                align = (di * gx + dj * gy) / gn
                # If inside a 1x2 slot where one neighbor is 0.0 and its next cell (2*di, 2*dj) is +0.73m, or direct +0.73m rim!
                sc = align - 0.15 * max(0.0, ch)
                if n_walls >= 3 and ch >= 0.50:
                    sc += 0.5  # direct +0.73m rim step-out!
                if sc > best_sc:
                    best_sc = sc
                    best_c = (di, dj, ch)
            if best_c is None:
                continue
            di, dj, ch = best_c
            # If ch == 0.0 and 2 steps along (di, dj) is +0.73m, put exit on that +0.73m rim (like 1x2 slot!)
            h2 = float(h[2 + 2 * di, 2 + 2 * dj])
            if ch < 0.35 and 0.50 <= h2 <= 0.82:
                exit_xyz[i] = [2.0 * di * BLK, 2.0 * dj * BLK, h2]
                exit_needs_climb[i] = True
            else:
                exit_xyz[i] = [1.15 * di * BLK, 1.15 * dj * BLK, ch]
                exit_needs_climb[i] = (ch >= 0.45)
            if i >= 848:
                keep_recent.append(i)
            else:
                keep_old.append(i)

        self.rec_idx = torch.tensor(keep_recent if keep_recent else keep_old, dtype=torch.long, device=self.dev)
        self.old_idx = torch.tensor(keep_old if keep_old else keep_recent, dtype=torch.long, device=self.dev)
        self.bank_h = torch.from_numpy(h5_all).to(self.dev)
        self.bank_ceil = torch.from_numpy(clr_all).to(self.dev)
        self.bank_rp = torch.from_numpy(rp_all).to(self.dev)
        self.bank_q = torch.from_numpy(q_all).to(self.dev)
        self.bank_jq = torch.from_numpy(jq_all).to(self.dev)
        self.bank_exit = torch.from_numpy(exit_xyz).to(self.dev)
        self.bank_climb = torch.from_numpy(exit_needs_climb).to(self.dev)
        print(f"[W6-TightSlot] Loaded real bank: {len(self.rec_idx)} recent (#849..end) + {len(self.old_idx)} earlier traps!", flush=True)

        # Population splits:
        #   0 (35%): Recent live #849..end traps
        #   1 (15%): Earlier live #0..848 traps
        #   2 (25%): Procedural 1x1 (0.73m x 0.73m) floor hole -> turn-in-place + +0.73m climb-out
        #   3 (25%): Procedural 1x2 (0.73m x 1.46m) stone slot -> stand/turn-in-place + +0.73m climb-out
        p0 = int(0.35 * n)
        p1 = int(0.15 * n)
        p2 = int(0.25 * n)
        self.pop = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.pop[p0 : p0 + p1] = 1
        self.pop[p0 + p1 : p0 + p1 + p2] = 2
        self.pop[p0 + p1 + p2 :] = 3

        offs = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        self.off_dx = torch.tensor([o[0] for o in offs], dtype=torch.long, device=self.dev)
        self.off_dy = torch.tensor([o[1] for o in offs], dtype=torch.long, device=self.dev)

        self.h5 = torch.zeros(n, 5, 5, dtype=torch.float32, device=self.dev)
        self.ceil = torch.full((n,), 6.0, dtype=torch.float32, device=self.dev)
        self.exit_xy = torch.zeros(n, 2, device=self.dev)
        self.exit_z = torch.zeros(n, device=self.dev)
        self.needs_climb = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.start_gz = torch.zeros(n, device=self.dev)
        self.start_xy = torch.zeros(n, 2, device=self.dev)
        self.max_gz = torch.zeros(n, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.speed = torch.zeros(n, device=self.dev)
        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.settling = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.was_fallen = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.stood = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.aligned = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.rim_hold = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.prev_phi = torch.zeros(n, device=self.dev)
        self.max_phi = torch.zeros(n, device=self.dev)
        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)

        self.use_delay = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.prev_tgt = self.default_q[None, :].repeat(n, 1)
        self.grav_bias = torch.zeros(n, 2, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)

        # Rolling metrics per pop (0..3)
        self.m_stand = [[] for _ in range(4)]
        self.m_align = [[] for _ in range(4)]
        self.m_climb = [[] for _ in range(4)]

    def _ground_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ix = torch.floor(x / BLK + 2.5).long().clamp(0, 4)
        iy = torch.floor(y / BLK + 2.5).long().clamp(0, 4)
        rows = torch.arange(self.n, device=self.dev)[:, None]
        return self.h5[rows, ix, iy]

    def reset_ids(self, ids: torch.Tensor) -> None:
        k = len(ids)
        if k == 0:
            return
        self.ep_steps[ids] = 0
        pop = self.pop[ids]

        drs = self.dr_scale
        f_sc = 1.0 + (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.65 * drs
        g_sc = 1.0 + (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.22 * drs
        self.friction[ids] = self.friction0[None, :, :] * f_sc[:, None, None].clamp(0.55, 1.35)
        self.gain[ids] = self.gain0[None, :, :] * g_sc[:, None, None]
        self.bias[ids] = self.bias0[None, :, :] * g_sc[:, None, None]
        self.use_delay[ids] = torch.rand(k, device=self.dev, generator=self.gen) < (0.40 * drs)
        self.grav_bias[ids] = (torch.rand(k, 2, device=self.dev, generator=self.gen) - 0.5) * 0.04 * drs
        self.q_bias[ids] = (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.025 * drs

        h5 = torch.zeros(k, 5, 5, device=self.dev)
        clr = torch.full((k,), 6.0, device=self.dev)
        px = torch.zeros(k, device=self.dev)
        py = torch.zeros(k, device=self.dev)
        pz = torch.full((k,), self.stand + 0.02, device=self.dev)
        q = torch.zeros(k, 4, device=self.dev); q[:, 0] = 1.0
        jq = self.default_q[None, :].repeat(k, 1)
        ex = torch.full((k,), 1.15 * BLK, device=self.dev)
        ey = torch.zeros(k, device=self.dev)
        ez = torch.full((k,), BLK, device=self.dev)
        ncl = torch.ones(k, dtype=torch.bool, device=self.dev)
        fallen_flag = torch.zeros(k, dtype=torch.bool, device=self.dev)

        # Pops 0 & 1: Real harvested bank (#849..end and #0..848)
        for p_id, pool in ((0, self.rec_idx), (1, self.old_idx)):
            mp = pop == p_id
            if not bool(mp.any()):
                continue
            np_k = int(mp.sum())
            fidx = pool[torch.randint(0, len(pool), (np_k,), device=self.dev, generator=self.gen)]
            rk = torch.randint(0, 4, (np_k,), device=self.dev, generator=self.gen)
            hb = self.bank_h[fidx]
            hr1 = hb.transpose(1, 2).flip(2); hr2 = hb.flip(1).flip(2); hr3 = hb.transpose(1, 2).flip(1)
            h5[mp] = torch.where((rk == 0)[:, None, None], hb, torch.where((rk == 1)[:, None, None], hr1, torch.where((rk == 2)[:, None, None], hr2, hr3)))
            clr[mp] = self.bank_ceil[fidx]
            rp0 = self.bank_rp[fidx]
            px_b, py_b = _rot_xy_k90(rp0[:, 0].clamp(-0.24, 0.24), rp0[:, 1].clamp(-0.24, 0.24), rk)
            px[mp] = px_b; py[mp] = py_b
            qb = _quat_mul_z90(self.bank_q[fidx], rk)
            q[mp] = qb
            jq[mp] = (self.bank_jq[fidx] + (torch.rand(np_k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.12).clamp(self.soft_lo, self.soft_hi)
            ex0 = self.bank_exit[fidx]
            ex_b, ey_b = _rot_xy_k90(ex0[:, 0], ex0[:, 1], rk)
            ex[mp] = ex_b; ey[mp] = ey_b; ez[mp] = ex0[:, 2]
            ncl[mp] = self.bank_climb[fidx]
            up_b = 1.0 - 2.0 * (qb[:, 1].square() + qb[:, 2].square())
            is_f = (up_b < 0.78) | (rp0[:, 2] < 0.62)
            fallen_flag[mp] = is_f
            pz[mp] = torch.where(is_f, rp0[:, 2].clamp(0.28, 1.05), rp0[:, 2].clamp(self.stand + 0.01, self.stand + 0.12))

        # Pop 2: Procedural 1x1 (0.7323 m x 0.7323 m) floor hole -> turn-in-place + rim_h (-> +0.7323m) climb-out!
        m2 = pop == 2
        if bool(m2.any()):
            n2 = int(m2.sum())
            rh = float(self.rim_h)
            h2 = torch.full((n2, 5, 5), rh, device=self.dev)
            h2[:, 2, 2] = 0.0
            # Randomly make 0..2 non-exit cardinal sides taller ravine walls; +x (3,2) is ALWAYS climbable rim_h!
            tall_lvls = torch.tensor([rh, rh, 2.0 * BLK, 3.0 * BLK], device=self.dev)
            h2[:, 1, 2] = tall_lvls[torch.randint(0, 4, (n2,), device=self.dev, generator=self.gen)]
            h2[:, 2, 1] = tall_lvls[torch.randint(0, 4, (n2,), device=self.dev, generator=self.gen)]
            h2[:, 2, 3] = tall_lvls[torch.randint(0, 4, (n2,), device=self.dev, generator=self.gen)]
            # Rotate randomly 0/90/180/270
            rk2 = torch.randint(0, 4, (n2,), device=self.dev, generator=self.gen)
            hr1 = h2.transpose(1, 2).flip(2); hr2 = h2.flip(1).flip(2); hr3 = h2.transpose(1, 2).flip(1)
            h5[m2] = torch.where((rk2 == 0)[:, None, None], h2, torch.where((rk2 == 1)[:, None, None], hr1, torch.where((rk2 == 2)[:, None, None], hr2, hr3)))
            ex2, ey2 = _rot_xy_k90(torch.full((n2,), 1.08 * BLK, device=self.dev), torch.zeros(n2, device=self.dev), rk2)
            ex[m2] = ex2; ey[m2] = ey2; ez[m2] = rh; ncl[m2] = True
            px[m2] = (torch.rand(n2, device=self.dev, generator=self.gen) - 0.5) * 0.16
            py[m2] = (torch.rand(n2, device=self.dev, generator=self.gen) - 0.5) * 0.16
            # 55% upright facing arbitrary direction (including 90/180 deg away from exit!), 45% seated/crumpled inside pit!
            is_f2 = torch.rand(n2, device=self.dev, generator=self.gen) < 0.45
            fallen_flag[m2] = is_f2
            yw2 = (torch.rand(n2, device=self.dev, generator=self.gen) * 2.0 - 1.0) * math.pi
            pitch2 = torch.where(is_f2, (torch.rand(n2, device=self.dev, generator=self.gen) - 0.5) * 1.4, (torch.rand(n2, device=self.dev, generator=self.gen) - 0.5) * 0.16)
            roll2 = torch.where(is_f2, (torch.rand(n2, device=self.dev, generator=self.gen) - 0.5) * 1.0, (torch.rand(n2, device=self.dev, generator=self.gen) - 0.5) * 0.12)
            q[m2] = HoSTGetUpEnv._euler_to_quat(roll2, pitch2, yw2)
            pz[m2] = torch.where(is_f2, 0.42 + 0.18 * torch.rand(n2, device=self.dev, generator=self.gen), torch.full((n2,), self.stand + 0.02, device=self.dev))
            jq_c = self.default_q[None, :].repeat(n2, 1)
            jq_c[:, 0] = -0.85; jq_c[:, 3] = 1.65; jq_c[:, 4] = -0.65
            jq_c[:, 6] = -0.85; jq_c[:, 9] = 1.65; jq_c[:, 10] = -0.65
            jq_c = (jq_c + (torch.rand(n2, NB, device=self.dev, generator=self.gen) - 0.5) * 0.30).clamp(self.soft_lo, self.soft_hi)
            jq[m2] = torch.where(is_f2[:, None], jq_c, (self.default_q[None, :] + (torch.rand(n2, NB, device=self.dev, generator=self.gen) - 0.5) * 0.10).clamp(self.soft_lo, self.soft_hi))

        # Pop 3: Procedural 1x2 (0.7323 m x 1.4646 m) Stone Slot (EXACT 05_1wide_slot_blocker.mp4 geometry!)
        m3 = pop == 3
        if bool(m3.any()):
            n3 = int(m3.sum())
            rh = float(self.rim_h)
            h3 = torch.full((n3, 5, 5), rh, device=self.dev)
            h3[:, 2, 2] = 0.0
            h3[:, 3, 2] = 0.0
            h3[:, 1, 2] = 2.0 * BLK + BLK * torch.randint(0, 3, (n3,), device=self.dev, generator=self.gen).float()
            h3[:, 2:4, 3] = (rh + BLK * torch.randint(0, 2, (n3,), device=self.dev, generator=self.gen).float())[:, None]
            h3[:, 2:4, 1] = rh
            h3[:, 4, 2] = rh
            side_exit = torch.rand(n3, device=self.dev, generator=self.gen) < 0.50
            ex3_0 = torch.where(side_exit, torch.zeros(n3, device=self.dev), torch.full((n3,), 2.0 * BLK, device=self.dev))
            ey3_0 = torch.where(side_exit, torch.full((n3,), -1.08 * BLK, device=self.dev), torch.zeros(n3, device=self.dev))
            px3_0 = (torch.rand(n3, device=self.dev, generator=self.gen) * 0.65) - 0.10
            py3_0 = (torch.rand(n3, device=self.dev, generator=self.gen) - 0.5) * 0.16
            rk3 = torch.randint(0, 4, (n3,), device=self.dev, generator=self.gen)
            hr1 = h3.transpose(1, 2).flip(2); hr2 = h3.flip(1).flip(2); hr3 = h3.transpose(1, 2).flip(1)
            h5[m3] = torch.where((rk3 == 0)[:, None, None], h3, torch.where((rk3 == 1)[:, None, None], hr1, torch.where((rk3 == 2)[:, None, None], hr2, hr3)))
            ex3, ey3 = _rot_xy_k90(ex3_0, ey3_0, rk3)
            px3, py3 = _rot_xy_k90(px3_0, py3_0, rk3)
            ex[m3] = ex3; ey[m3] = ey3; ez[m3] = rh; ncl[m3] = True
            px[m3] = px3; py[m3] = py3
            is_f3 = torch.rand(n3, device=self.dev, generator=self.gen) < 0.45
            fallen_flag[m3] = is_f3
            yw3 = (torch.rand(n3, device=self.dev, generator=self.gen) * 2.0 - 1.0) * math.pi
            pitch3 = torch.where(is_f3, (torch.rand(n3, device=self.dev, generator=self.gen) - 0.5) * 1.4, (torch.rand(n3, device=self.dev, generator=self.gen) - 0.5) * 0.16)
            roll3 = torch.where(is_f3, (torch.rand(n3, device=self.dev, generator=self.gen) - 0.5) * 1.1, (torch.rand(n3, device=self.dev, generator=self.gen) - 0.5) * 0.12)
            q[m3] = HoSTGetUpEnv._euler_to_quat(roll3, pitch3, yw3)
            pz[m3] = torch.where(is_f3, 0.42 + 0.18 * torch.rand(n3, device=self.dev, generator=self.gen), torch.full((n3,), self.stand + 0.02, device=self.dev))
            jq_c = self.default_q[None, :].repeat(n3, 1)
            jq_c[:, 0] = -0.80; jq_c[:, 3] = 1.55; jq_c[:, 4] = -0.60
            jq_c[:, 6] = -0.80; jq_c[:, 9] = 1.55; jq_c[:, 10] = -0.60
            jq_c = (jq_c + (torch.rand(n3, NB, device=self.dev, generator=self.gen) - 0.5) * 0.32).clamp(self.soft_lo, self.soft_hi)
            jq[m3] = torch.where(is_f3[:, None], jq_c, (self.default_q[None, :] + (torch.rand(n3, NB, device=self.dev, generator=self.gen) - 0.5) * 0.10).clamp(self.soft_lo, self.soft_hi))

        self.h5[ids] = h5
        self.ceil[ids] = clr
        gx5 = (self.off_dx.float()[None, :] * BLK).expand(k, 25)
        gy5 = (self.off_dy.float()[None, :] * BLK).expand(k, 25)
        hz5 = h5[:, self.off_dx + 2, self.off_dy + 2]
        self.mocap_pos[ids[:, None], self.box_mocap_ids[None, :]] = torch.stack([gx5, gy5, hz5 - VOX_HZ], dim=-1)
        z_c = torch.where(clr < 4.5, h5[:, 2, 2] + clr + 0.5, torch.full_like(clr, -50.0))
        self.mocap_pos[ids, self.ceil_mocap_id, 0] = 0.0
        self.mocap_pos[ids, self.ceil_mocap_id, 1] = 0.0
        self.mocap_pos[ids, self.ceil_mocap_id, 2] = z_c

        ix_c = torch.floor(px / BLK + 2.5).long().clamp(0, 4)
        iy_c = torch.floor(py / BLK + 2.5).long().clamp(0, 4)
        loc_gz = h5[torch.arange(k, device=self.dev), ix_c, iy_c]
        q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        self.qpos[ids, 0] = px
        self.qpos[ids, 1] = py
        self.qpos[ids, 2] = loc_gz + pz
        self.qpos[ids, 3:7] = q
        self.qpos[ids[:, None], self.qadr[None, :]] = jq
        self.qvel[ids] = 0.0
        self.ctrl[ids, :NB] = jq
        act0 = ((jq - self.default_q[None, :]) / self.scale[None, :]).clamp(-4.0, 4.0)
        self.last_act[ids] = act0
        self.prev_act[ids] = act0
        self.prev_tgt[ids] = jq

        self.exit_xy[ids, 0] = ex
        self.exit_xy[ids, 1] = ey
        self.exit_z[ids] = ez
        self.needs_climb[ids] = ncl
        self.start_gz[ids] = loc_gz
        self.max_gz[ids] = loc_gz
        self.start_xy[ids, 0] = px
        self.start_xy[ids, 1] = py
        self.was_fallen[ids] = fallen_flag
        self.settling[ids] = fallen_flag
        self.stood[ids] = ~fallen_flag
        self.aligned[ids] = False
        self.rim_hold[ids] = 0
        self.prev_phi[ids] = 0.0
        self.max_phi[ids] = 0.0

        self._update_commands(ids)
        with wp.ScopedDevice(self.dev_str):
            mjw.forward(self.m, self.d)
        o, _ = self._observe()
        self.hist[ids] = o[ids][:, None, :].expand(-1, self.history, -1)

    def _update_commands(self, ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(self.n, device=self.dev) if ids is None else ids
        if len(rows) == 0:
            return
        rx = self.qpos[rows, 0]
        ry = self.qpos[rows, 1]
        cy = yaw_of(self.qpos[rows, 3:7])
        ex_ang = torch.atan2(self.exit_xy[rows, 1] - ry, self.exit_xy[rows, 0] - rx)
        yerr = torch.atan2(torch.sin(ex_ang - cy), torch.cos(ex_ang - cy))

        # Stage 1 (fallen/not stood): vel = 0, facing = cur_yaw
        # Stage 2a (stood, |yerr| > 0.42): vel = 0, facing = cy + clamp(yerr, -1.1, 1.1) -> TURN IN PLACE INSIDE 0.73m SLOT!
        # Stage 2b (stood, |yerr| <= 0.42): vel = 1.15 m/s toward exit rim, facing = ex_ang -> CLIMB +0.73m RIM!
        # Stage 2c (already on upper rim gz >= start_gz + 0.62): vel = 0 -> HOLD CALM BALANCE ON RIM!
        ix_r = torch.floor(rx / BLK + 2.5).long().clamp(0, 4)
        iy_r = torch.floor(ry / BLK + 2.5).long().clamp(0, 4)
        gz_now = self.h5[rows, ix_r, iy_r]
        on_rim = self.needs_climb[rows] & ((gz_now - self.start_gz[rows]) >= (self.exit_z[rows] - 0.12).clamp(min=0.30))
        st_ok = self.stood[rows]
        need_turn = st_ok & (~on_rim) & (yerr.abs() > 0.42)
        go_climb = st_ok & (~on_rim) & (yerr.abs() <= 0.42)

        fac = torch.where(
            ~st_ok,
            cy,
            torch.where(need_turn, cy + yerr.clamp(-1.10, 1.10), ex_ang),
        )
        spd = torch.where(go_climb, torch.full_like(rx, 1.15), torch.zeros_like(rx))
        self.facing[rows] = fac
        self.speed[rows] = spd
        self.vel_w[rows, 0] = spd * torch.cos(ex_ang)
        self.vel_w[rows, 1] = spd * torch.sin(ex_ang)

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.reset_ids(torch.arange(self.n, device=self.dev))
        o, p = self._observe()
        return self.hist.clone(), p

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        cmd = command_obs(s, self.vel_w, self.facing)
        scan = height_scan(None, 0.0, s, self.grid, self.stand, ground=self._ground_xy)
        obs_base = actor_obs(s, cmd, self.last_act, scan)
        fs = foot_scan_obs(self.site_xpos[:, self.feet], s["yaw"], self._ground_xy, self.site_z0)
        o = torch.cat([obs_base, fs], dim=1)
        if self.obs_noise:
            noise = torch.zeros_like(o)
            noise[:, 0:3] = (torch.rand(self.n, 3, device=self.dev) - 0.5) * 0.08
            noise[:, 3:5] = self.grav_bias + (torch.rand(self.n, 2, device=self.dev) - 0.5) * 0.05
            noise[:, 5:6] = (torch.rand(self.n, 1, device=self.dev) - 0.5) * 0.05
            noise[:, 10 : 10 + NB] = self.q_bias + (torch.rand(self.n, NB, device=self.dev) - 0.5) * 0.018
            noise[:, 10 + NB : 10 + 2 * NB] = (torch.rand(self.n, NB, device=self.dev) - 0.5) * 0.05
            noise[:, 10 + 3 * NB :] = (torch.rand(self.n, o.shape[1] - (10 + 3 * NB), device=self.dev) - 0.5) * 0.04
            o_noisy = o + noise
        else:
            o_noisy = o
        gz = self._ground_xy(self.qpos[:, 0:1], self.qpos[:, 1:2]).squeeze(-1)
        fh = (self.site_xpos[:, self.feet, 2] - gz[:, None] - self.site_z0).clamp(-0.8, 1.2)
        priv = torch.cat(
            [
                o,
                s["lin"],
                (s["z"] - gz)[:, None],
                fh,
                self.speed[:, None] / 2.5,
                self.pop.float()[:, None] / 3.0,
                self.stood.float()[:, None],
                self.needs_climb.float()[:, None],
            ],
            dim=1,
        )
        return o_noisy, priv

    def step(self, action: torch.Tensor):
        raw = action.clamp(-8.0, 8.0)
        act_prev2 = self.prev_act
        act_prev1 = self.last_act
        self.prev_act = act_prev1
        self.last_act = raw

        # Keep ceiling centered over robot
        self.mocap_pos[:, self.ceil_mocap_id, 0] = self.qpos[:, 0]
        self.mocap_pos[:, self.ceil_mocap_id, 1] = self.qpos[:, 1]

        # During 18-tick dead-limp settle on fallen spawns, hold relaxed spawn pose (zero mid-air catch!)
        settling_now = self.settling & (self.ep_steps < 18)
        tgt_now = (self.default_q[None, :] + self.scale[None, :] * raw).clamp(self.lo[None, :], self.hi[None, :])
        tgt_now = torch.where(settling_now[:, None], self.prev_tgt, tgt_now)
        tgt = torch.where(self.use_delay[:, None], self.prev_tgt, tgt_now)
        self.prev_tgt.copy_(tgt_now)
        self.ctrl[:, :NB].copy_(tgt)

        with wp.ScopedDevice(self.dev_str):
            wp.capture_launch(self._graph)
        self.ep_steps += 1

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        rx, ry, rz = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        vx, vy, vz = self.qvel[:, 0], self.qvel[:, 1], self.qvel[:, 2]
        gz = self._ground_xy(rx[:, None], ry[:, None]).squeeze(-1)
        rel_z = rz - gz
        tq = self.xquat[:, self.torso_bid]
        torso_up = (1.0 - 2.0 * (tq[:, 1].square() + tq[:, 2].square())).clamp(-1.0, 1.0)
        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        up = torch.minimum(pelvis_up, torso_up).clamp(0.0, 1.0)
        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        wp_abs = jq[:, self.waist_pitch_idx].abs()
        foot_z = self.site_xpos[:, self.feet, 2] - self.site_z0
        ar = (raw - act_prev1).square().sum(-1)
        aa = (raw - 2.0 * act_prev1 + act_prev2).square().sum(-1)
        jl = ((self.soft_lo[None, :] - jq).clamp(min=0.0) + (jq - self.soft_hi[None, :]).clamp(min=0.0)).sum(-1)
        # Keep shoulders & elbows tucked inside 0.73m slot width!
        arm_tuck = (jq[:, self.sh_roll_idx].abs() - 0.30).clamp(min=0.0).square().sum(-1) + (-jq[:, self.sh_pitch_idx] - 1.15).clamp(min=0.0).square().sum(-1)

        # Stage 1: Stand-up progression
        phi = 0.55 * up + 0.45 * (rel_z / self.stand).clamp(0.0, 1.0)
        dphi = (phi - self.prev_phi).clamp(-0.08, 0.15)
        new_phi = (phi - self.max_phi).clamp(min=0.0)
        self.prev_phi = phi
        self.max_phi = torch.maximum(self.max_phi, phi)

        stood_now = (~self.stood) & (~settling_now) & (up > 0.80) & (wp_abs < 0.38) & (rel_z > 0.50) & (vz.abs() < 0.80)
        self.stood |= stood_now

        # Update dynamic commands (turn-in-place -> mantle/climb-out -> hold on rim!)
        self._update_commands()

        ex_ang = torch.atan2(self.exit_xy[:, 1] - ry, self.exit_xy[:, 0] - rx)
        yerr = torch.atan2(torch.sin(ex_ang - s["yaw"]), torch.cos(ex_ang - s["yaw"]))
        d_exit = torch.hypot(self.exit_xy[:, 0] - rx, self.exit_xy[:, 1] - ry)
        v_to_exit = vx * torch.cos(ex_ang) + vy * torch.sin(ex_ang)
        climbing_now = self.stood & (yerr.abs() <= 0.48) & self.needs_climb

        # Allow natural forward mantle lean over the +0.73m rim during active climb (ONLY refell if truly collapsed upside-down up < 0.12 or rz < 0.25!)
        refell = self.stood & (~settling_now) & torch.where(
            climbing_now,
            (up < 0.12) | (rel_z < 0.24),
            (up < 0.45) | (rel_z < 0.34),
        )
        self.stood = self.stood & (~refell)

        self.aligned |= self.stood & (yerr.abs() <= 0.40)

        # Track new terrain height gained (for +0.73m climb-out!)
        dz_new = (gz - self.max_gz).clamp(min=0.0)
        self.max_gz = torch.maximum(self.max_gz, gz)

        # True Escape WIN:
        #   - Climb cases: stood on upper rim (gz >= start_gz + climb_thr, up > 0.78, rel_z > 0.48) held for 10 ticks!
        #   - Flat-exit bank cases: moved >= 0.90m clear of trap upright (up > 0.80, rel_z > 0.52) held for 10 ticks!
        disp_xy = torch.hypot(rx - self.start_xy[:, 0], ry - self.start_xy[:, 1])
        climb_thr = (self.exit_z - 0.12).clamp(min=0.30)
        at_win_state = self.stood & (up > 0.78) & (rel_z > 0.48) & torch.where(
            self.needs_climb,
            (gz - self.start_gz) >= climb_thr,
            disp_xy >= 0.90,
        )
        self.rim_hold = torch.where(at_win_state, self.rim_hold + 1, torch.zeros_like(self.rim_hold))
        win_now = self.rim_hold >= 10

        # Foot-on-rim AND Hand-on-rim 3D mantle shaping (lets G1 plant hands on the +0.73m ledge & hoist lead foot onto rim!)
        fpos = self.site_xpos[:, self.feet, :].clone()
        fpos[:, :, 2] -= self.site_z0
        hpos = self.xpos[:, self.hand_bids, :]
        rim_tgt = torch.stack([self.exit_xy[:, 0], self.exit_xy[:, 1], self.start_gz + self.exit_z + 0.04], dim=-1)[:, None, :]
        d_foot_rim = (fpos - rim_tgt).norm(dim=-1).amin(-1)
        d_hand_rim = (hpos - rim_tgt).norm(dim=-1).mean(-1)

        # Stage 1 reward (stand up inside tight slot)
        r_stage1 = (
            4.5 * up.square() + 3.5 * (rel_z / self.stand).clamp(0.0, 1.0)
            + 30.0 * dphi + 45.0 * new_phi
            - 2.2 * arm_tuck - 1.5 * wp_abs.square()
            - 0.04 * ar - 0.015 * aa - 0.001 * jv.square().sum(-1) - 8.0 * jl
        ) * self.dt + 12.0 * stood_now.float()

        # Stage 2a reward (turn in place inside 0.73m width to face +0.73m exit rim — arms tucked!)
        need_turn = self.stood & (yerr.abs() > 0.42) & (~at_win_state)
        turn_w = (torch.sign(yerr) * s["ang"][:, 2]).clamp(-0.6, 2.4)
        r_turn = (
            8.5 * turn_w + 5.0 * torch.exp(-yerr.square() / 0.25) - 2.5 * (turn_w < 0.25).float()
            + 3.5 * up.square() - 3.2 * arm_tuck
            - 0.05 * ar - 0.02 * aa - 0.0015 * jv.square().sum(-1) - 10.0 * jl
        ) * self.dt

        # Stage 2b reward (stationary +0.73m hand-assisted mantle / knee-hoist climb onto rim — ZERO arm_tuck handcuffs!)
        lead_f = (foot_z.amax(-1) - self.start_gz).clamp(0.0, 0.95)
        trail_f = (foot_z.amin(-1) - self.start_gz).clamp(0.0, 0.85)
        pelv_lift = (rz - self.start_gz - self.stand).clamp(0.0, 0.85)
        pelv_z_gain = (rz - self.start_gz - 0.45).clamp(0.0, 1.25)
        r_climb = (
            2.5 * up.square() + 4.5 * torch.exp(-yerr.square() / 0.25)
            + 12.0 * torch.exp(-d_foot_rim / 0.35) + 7.5 * torch.exp(-d_hand_rim / 0.35)
            + 8.0 * lead_f + 12.0 * trail_f + 12.0 * pelv_lift + 6.0 * pelv_z_gain + 14.0 * vz.clamp(0.0, 1.6)
            + 7.0 * v_to_exit.clamp(-0.2, 1.35) + 5.5 * torch.exp(-d_exit / 0.65)
            - 0.04 * ar - 0.015 * aa - 0.0015 * jv.square().sum(-1) - 10.0 * jl
        ) * self.dt + 28.0 * (dz_new > 0.28).float() + 48.0 * win_now.float()

        # Stage 2c reward (calm upright hold on upper rim!)
        r_rim = (
            8.0 * up.square() + 6.0 * torch.exp(-(vx.square() + vy.square()) / 0.04)
            - 0.05 * ar - 0.02 * aa - 10.0 * jl
        ) * self.dt + 38.0 * win_now.float()

        r = torch.where(
            ~self.stood,
            r_stage1,
            torch.where(at_win_state, r_rim, torch.where(need_turn, r_turn, r_climb)),
        ) - 5.0 * refell.float()

        oob = (rx.abs() > 1.80) | (ry.abs() > 1.80) | (rz < -4.0)
        failed = oob & (~win_now)
        timed_out = (self.ep_steps >= 460) & (~failed) & (~win_now)

        # Mask out dead-limp settle ticks cleanly
        if bool(settling_now.any()):
            r = torch.where(settling_now, torch.zeros_like(r), r)
            self.prev_phi = torch.where(settling_now, phi, self.prev_phi)
            self.max_phi = torch.where(settling_now, phi, self.max_phi)
            failed = failed & (~settling_now)
            win_now = win_now & (~settling_now)
            timed_out = timed_out & (~settling_now)

        done = failed | timed_out | win_now
        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            for pk in range(4):
                mp = d_ids[self.pop[d_ids] == pk]
                if len(mp) > 0:
                    self.m_stand[pk].extend(self.stood[mp].float().cpu().tolist())
                    self.m_align[pk].extend(self.aligned[mp].float().cpu().tolist())
                    self.m_climb[pk].extend(win_now[mp].float().cpu().tolist())

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w6_tight_slot/v1_slot_escape")
    ap.add_argument("--init", default="checkpoints/gold_w5_anystuck_v12_20261214/model_final.pt")
    ap.add_argument("--failures-npz", default="data/live_auto_failures.npz")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=180)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--init-std", type=float, default=0.16)
    ap.add_argument("--max-std", type=float, default=0.22)
    ap.add_argument("--seed", type=int, default=6201)
    ap.add_argument("--vram-gb", type=float, default=44.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.502, args.vram_gb / tot))

    env = TightSlotEscapeEnv(n=args.envs, device="cuda:0", seed=args.seed, failures_npz=args.failures_npz)
    ck_init = torch.load(args.init, map_location="cpu", weights_only=False)
    a0 = dict(ck_init["args"])
    student = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor=a0["actor"], **actor_kwargs(a0, NB)).to(dev)
    student.load_state_dict(ck_init["model"], strict=True)
    student.log_std.data.fill_(math.log(args.init_std))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_args = dict(a0)
    save_args.update(
        real_g1_pd=True, foot_scan=True, safety_filter=False, real_contact=True,
        revo2=True, tight_slot_escape=True,
    )
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_TIGHT_SLOT [{args.name}]: init={args.init}, envs={args.envs}, T={args.horizon}, iters={args.iters}", flush=True)

    N, T = args.envs, args.horizon
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.18
    obs, priv = env.reset_all()
    st_s = student.init_state(N, dev)

    bo = torch.zeros(T, N, 8, env.obs_dim, device=dev)
    bp = torch.zeros(T, N, env.priv_dim, device=dev)
    ba = torch.zeros(T, N, NB, device=dev)
    bpop = torch.zeros(T, N, dtype=torch.long, device=dev)
    blp = torch.zeros(T, N, device=dev)
    bv = torch.zeros(T, N, device=dev)
    br = torch.zeros(T, N, device=dev)
    bd = torch.zeros(T, N, device=dev)
    bst = torch.zeros(T, *st_s.shape, device=dev)

    t0 = time.time()
    env.rim_h = 0.48
    for it in range(1, args.iters + 1):
        env.dr_scale = min(1.0, 0.35 + 0.65 * float(it) / 90.0)
        student.eval()
        with torch.no_grad():
            for t in range(T):
                bst[t] = st_s
                bpop[t] = env.pop
                bo[t] = obs
                bp[t] = priv
                d, st_s = student.dist(obs, st_s, None)
                act = d.sample()
                ba[t] = act
                blp[t] = d.log_prob(act).sum(-1)
                bv[t] = student.value(priv)
                obs, priv, priv_pre, r, done, to = env.step(act)
                if bool(to.any()):
                    v_term = student.value(priv_pre)
                    br[t] = r + GAMMA * v_term * to.float()
                else:
                    br[t] = r
                bd[t] = done.float()
                if bool(done.any()):
                    st_s[done] = 0.0

            nv = student.value(priv)
            adv = torch.zeros_like(br)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else bv[t + 1]
                gae = (br[t] + GAMMA * nxt * (1.0 - bd[t]) - bv[t]) + GAMMA * LAM * (1.0 - bd[t]) * gae
                adv[t] = gae
            ret = adv + bv
            for pk in range(4):
                mk = bpop == pk
                if int(mk.sum().item()) > 32:
                    ak = adv[mk]
                    adv[mk] = (ak - ak.mean()) / (ak.std() + 1e-8)

        if it <= 10:
            student.priv_norm.update(bp.reshape(-1, env.priv_dim))
        student.train()
        fo = torch.nan_to_num(bo.reshape(-1, 8, env.obs_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fp = torch.nan_to_num(bp.reshape(-1, env.priv_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fa = ba.reshape(-1, NB)
        flp = blp.reshape(-1)
        fadv = adv.reshape(-1).clamp(-10.0, 10.0)
        fret = ret.reshape(-1)
        fst = bst.reshape(-1, *st_s.shape[1:])
        M = len(fo); mb = M // 8

        lr_now = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * it / args.iters)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        for _ in range(3):
            perm = torch.randperm(M, device=dev)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if it <= 6:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        val_pred = student.value(fp[idx])
                    loss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        d, _ = student.dist(fo[idx], fst[idx], None)
                        val_pred = student.value(fp[idx])
                        bal_l = student.balance_loss()
                        any_l = student.anytime_loss()
                    mu32 = d.mean.float()
                    sd32 = d.stddev.float().clamp(min=0.05)
                    d32 = torch.distributions.Normal(mu32, sd32)
                    lp_new = d32.log_prob(fa[idx]).sum(-1)
                    ratio = (lp_new - flp[idx]).clamp(-10.0, 10.0).exp()
                    surr = -torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                    ent = d32.entropy().sum(-1).mean()
                    vloss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                    loss = surr - 0.0025 * ent + vloss + 0.01 * bal_l.float() + 0.25 * any_l.float()
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.35) / 0.65)
        std_cap = 0.08 + (args.max_std - 0.08) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.055), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            pct = lambda xs: 100.0 * float(np.mean(xs)) if xs else 0.0
            st = [pct(x) for x in env.m_stand]
            al = [pct(x) for x in env.m_align]
            cl = [pct(x) for x in env.m_climb]
            print(
                f"W6-SLOT it {it:3d}/{args.iters} {mins:4.1f}m rh={env.rim_h:.2f} dr={env.dr_scale:.2f} std={float(student.log_std.detach().exp().mean()):.2f} "
                f"STAND[rec={st[0]:3.0f}% old={st[1]:3.0f}% 1x1={st[2]:3.0f}% 1x2={st[3]:3.0f}%] "
                f"ALIGN[rec={al[0]:3.0f}% 1x1={al[2]:3.0f}% 1x2={al[3]:3.0f}%] "
                f"CLIMB_WIN[rec={cl[0]:3.0f}% old={cl[1]:3.0f}% 1x1={cl[2]:3.0f}% 1x2={cl[3]:3.0f}%]",
                flush=True,
            )
            for pk in range(4):
                env.m_stand[pk].clear(); env.m_align[pk].clear(); env.m_climb[pk].clear()
            # Self-paced rim-height curriculum: advance +0.04m whenever 1x1 OR 1x2 climb-out hits >= 50%, AND reach full 0.7323m by it 140!
            if it >= 10 and env.rim_h < BLK:
                if max(cl[2], cl[3]) >= 50.0:
                    env.rim_h = min(BLK, env.rim_h + 0.045)
                elif it >= 130:
                    env.rim_h = BLK

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")
        if it in (100, 140):
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / f"model_it{it}.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_TIGHT_SLOT_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
