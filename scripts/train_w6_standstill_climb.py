"""Week 6 Generalist Standstill-to-Block & Multi-Step Climbing Policy (`w6_standstill_climb`).

Trains Unitree G1 (`real_g1_pd=True`, `model.neq == 0`, `0.000 N` assist, exact 210-dim obs /
29-dim act / history=8 / foot_scan=True drop-in compatible with `mc_bridge_survival.py`) to:
  1. Climb onto a Minecraft block (+0.7323m) from a DEAD STANDSTILL (`v0 = 0`) right in front
     of the block, with randomized initial standoff distance `0.10 .. 1.00` blocks (7.3 cm .. 73.2 cm)!
  2. Land and STOP DEAD ON TOP of that front block WITHOUT going any further forward when needed
     (including 1x1 narrow pedestals and 1-block ledges backed by a solid wall!).
  3. Generalize across 1-wide corridors (0.73m), 2-wide staircases (1.46m), asymmetric mine walls/holes,
     2..5 step 45-deg staircases, dead-end back walls, oblique angles (-55..+55 deg), yaw offsets
     (-38..+38 deg), varied step heights (0.35..0.78m slabs & full blocks), and full open-world
     locomotion + domain randomization (friction, Kp/Kd, latency, sensor bias, random shoves).

Warm-starts from `checkpoints/gold_w6_omni_steps_20261215/model_final.pt` with selective
`gold_p28` Aura Anchor on open flat/hill locomotion so human-like gait quality is preserved.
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

from gameborn.amp import quat_rotate_inverse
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

wp.config.quiet = True

BLK = 0.7323
FOOT_FWD = 0.16  # G1 toe extends ~15cm forward of pelvis center: true toe-to-block standoff = d_blk * BLK (ZERO spawn penetration!)
VOX_HZ = 6.0


class StandstillClimbEnv:
    def __init__(self, n: int = 1536, device: str = "cuda:0", seed: int = 6801):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.max_boxes = 25
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.20
        self.stair_max = 2  # self-paced staircase curriculum: 2 -> 3 -> 4 -> 5 steps from standstill!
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
                    friction=[0.98, 0.005, 0.0001],
                )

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
        self.feet = torch.tensor([mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES], dtype=torch.long, device=self.dev)
        self.site_z0 = float(mjd.site_xpos[int(self.feet[0].item()), 2])
        self.grid = scan_grid(self.dev)

        jnames = list(self.robot.joint_names[:NB])
        self.box_mocap_ids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_vox_{i}")]) for i in range(self.max_boxes)],
            dtype=torch.long, device=self.dev,
        )

        with wp.ScopedDevice(device):
            batch = {k: n for k in ("geom_friction", "actuator_gainprm", "actuator_biasprm")}
            self.m = mjw.put_model(mjm, batch_sizes=batch)
            self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=190, njmax=480)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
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
        self.sh_roll_idx = torch.tensor([i for i, jn in enumerate(jnames) if "shoulder_roll" in jn], dtype=torch.long, device=self.dev)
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

        # 6 Generalist Regimes (v5 focus: 42% SS_STOP zero-overshoot + 32% 1w/2w/mine stairs with tucked arms + 26% cont/height/aura):
        cuts = [int(f * n) for f in (0.42, 0.56, 0.76, 0.88, 0.94)]
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        for rk, c0 in enumerate(cuts, start=1):
            self.regime[c0:] = rk

        self.map_n = 25
        self.map_c = 12
        self.hmap = torch.zeros(n, self.map_n, self.map_n, dtype=torch.float32, device=self.dev)
        offs = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        self.off_dx = torch.tensor([o[0] for o in offs], dtype=torch.long, device=self.dev)
        self.off_dy = torch.tensor([o[1] for o in offs], dtype=torch.long, device=self.dev)
        self.g_idx = torch.arange(self.map_n, device=self.dev) - self.map_c

        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.wp1 = torch.zeros(n, 2, device=self.dev)
        self.wp2 = torch.zeros(n, 2, device=self.dev)
        self.on_wp2 = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.stop_at_end = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.strict_block_stop = torch.zeros(n, dtype=torch.bool, device=self.dev)  # Regime 0: MUST stop inside the single target block!
        self.target_h = torch.full((n,), BLK, device=self.dev)
        self.target_xy = torch.zeros(n, 2, device=self.dev)
        self.max_x_allow = torch.full((n,), 8.5, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.cmd_spd = torch.zeros(n, device=self.dev)
        self.prev_dist = torch.zeros(n, device=self.dev)
        self.prev_gz_blk = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.start_gz = torch.zeros(n, device=self.dev)
        self.elev_crossings = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.last_prog_xy = torch.zeros(n, 2, device=self.dev)
        self.stall_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.reached_end = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.stop_hold = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.push_tick = torch.full((n,), 9999, dtype=torch.long, device=self.dev)

        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_tgt = self.default_q[None, :].repeat(n, 1)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.use_delay = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.grav_bias = torch.zeros(n, 2, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)

        self.m_win = [[] for _ in range(6)]
        self.m_fell = [[] for _ in range(6)]
        self.m_cross = [[] for _ in range(6)]
        self.m_overshoot = []

    def _update_local_voxels(self, ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(self.n, device=self.dev) if ids is None else ids
        if len(rows) == 0:
            return
        cx = torch.floor(self.qpos[rows, 0] / BLK).long()
        cy = torch.floor(self.qpos[rows, 1] / BLK).long()
        ix = cx[:, None] + self.off_dx[None, :]
        iy = cy[:, None] + self.off_dy[None, :]
        slots = (ix % 5) * 5 + (iy % 5)
        mids = self.box_mocap_ids[slots]
        mx = (ix + self.map_c).clamp(0, self.map_n - 1)
        my = (iy + self.map_c).clamp(0, self.map_n - 1)
        hz = self.hmap[rows[:, None], mx, my]
        self.mocap_pos[rows[:, None], mids, 0] = (ix.float() + 0.5) * BLK
        self.mocap_pos[rows[:, None], mids, 1] = (iy.float() + 0.5) * BLK
        self.mocap_pos[rows[:, None], mids, 2] = hz - VOX_HZ

    def _ground_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ix = (torch.floor(x / BLK).long() + self.map_c).clamp(0, self.map_n - 1)
        iy = (torch.floor(y / BLK).long() + self.map_c).clamp(0, self.map_n - 1)
        rows = torch.arange(self.n, device=self.dev)
        while rows.ndim < ix.ndim:
            rows = rows.unsqueeze(-1)
        return self.hmap[rows, ix, iy]

    def _build_terrains_and_waypoints(self, ids: torch.Tensor):
        m = len(ids)
        reg = self.regime[ids]
        X = self.g_idx[None, :, None].expand(m, self.map_n, self.map_n)
        Y = self.g_idx[None, None, :].expand(m, self.map_n, self.map_n)
        hm = torch.zeros(m, self.map_n, self.map_n, dtype=torch.float32, device=self.dev)

        x0 = torch.zeros(m, device=self.dev)
        y0 = torch.zeros(m, device=self.dev)
        yaw0 = torch.zeros(m, device=self.dev)
        w1 = torch.zeros(m, 2, device=self.dev)
        w2 = torch.zeros(m, 2, device=self.dev)
        spd = torch.full((m,), 1.0, device=self.dev)
        stop_e = torch.zeros(m, dtype=torch.bool, device=self.dev)
        strict_s = torch.zeros(m, dtype=torch.bool, device=self.dev)
        tgt_h = torch.full((m,), BLK, device=self.dev)
        tgt_xy = torch.zeros(m, 2, device=self.dev)
        max_xa = torch.full((m,), 8.5, device=self.dev)

        u = lambda n_, lo, hi: lo + (hi - lo) * torch.rand(n_, device=self.dev, generator=self.gen)

        # ---- Regime 0: SS_STOP (Standstill 0.10..1.00 blk -> Climb onto Front Block & STOP DEAD WITHOUT GOING FORWARD!) ----
        m0 = reg == 0
        if bool(m0.any()):
            idx = m0.nonzero().squeeze(-1)
            k = len(idx)
            # Randomize standoff distance STRICTLY across 0.10 .. 1.00 blocks in front of edge X = 1*BLK!
            # Front block occupies X in [1*BLK, 2*BLK] (cell ix=1); robot starts on cell ix=0 at X = BLK - d_blk * BLK!
            d_blk = u(k, 0.10, 1.00)
            # Slight height randomization (85% exact 0.7323m full block, 15% 0.366..0.78m generalized step)
            is_full = torch.rand(k, device=self.dev, generator=self.gen) < 0.85
            sh = torch.where(is_full, torch.full((k,), BLK, device=self.dev), u(k, 0.36, 0.78))
            # 4 sub-geometries — v6 puts 70% on OPEN-BACK 1x1 pedestals & open terraces (NO back-wall crutch!) so G1 sticks landings dead-center!
            # 0 (15%): wall-backed ledge, 1 (40%): 1x1 / 1x3 standalone pedestal, 2 (15%): walled corridor, 3 (30%): open-back terrace (strict zero overshoot!)
            u_sub = torch.rand(k, device=self.dev, generator=self.gen)
            sub = torch.where(u_sub < 0.15, torch.zeros(k, dtype=torch.long, device=self.dev),
                  torch.where(u_sub < 0.55, torch.ones(k, dtype=torch.long, device=self.dev),
                  torch.where(u_sub < 0.70, torch.full((k,), 2, dtype=torch.long, device=self.dev),
                              torch.full((k,), 3, dtype=torch.long, device=self.dev))))
            xi, yi = X[idx], Y[idx]
            sh3 = sh[:, None, None]

            # sub 0: ledge at X==1, solid +3*BLK wall at X>=2
            h0 = torch.where(xi >= 2, torch.full_like(hm[idx], 3.0 * BLK),
                 torch.where(xi == 1, sh3.expand_as(hm[idx]), torch.zeros_like(hm[idx])))
            # sub 1: narrow 1-deep pedestal (70% strict 1x1 cube Y==0, 30% 1x3 ledge |Y|<=1)
            ped_w = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.70,
                                torch.zeros(k, dtype=torch.long, device=self.dev),
                                torch.ones(k, dtype=torch.long, device=self.dev))[:, None, None]
            h1 = torch.where((xi == 1) & (yi.abs() <= ped_w), sh3.expand_as(hm[idx]), torch.zeros_like(hm[idx]))
            # sub 2: walled corridor (half 1-wide: Y==0; half 2-wide: Y in {0,1}) + step at X>=1 (+ wall at X>=2 50%)
            is_1w = torch.rand(k, device=self.dev, generator=self.gen) < 0.50
            in_corr = torch.where(is_1w[:, None, None], yi == 0, (yi >= 0) & (yi <= 1))
            has_fwall = (torch.rand(k, device=self.dev, generator=self.gen) < 0.50)[:, None, None]
            base_c = torch.where((xi >= 2) & has_fwall, torch.full_like(hm[idx], 3.0 * BLK),
                     torch.where(xi >= 1, sh3.expand_as(hm[idx]), torch.zeros_like(hm[idx])))
            h2 = torch.where(in_corr, base_c, torch.full_like(hm[idx], 3.0 * BLK))
            # sub 3: open-air step X>=1
            h3 = torch.where(xi >= 1, sh3.expand_as(hm[idx]), torch.zeros_like(hm[idx]))

            hm_k = torch.where(sub[:, None, None] == 0, h0,
                   torch.where(sub[:, None, None] == 1, h1,
                   torch.where(sub[:, None, None] == 2, h2, h3)))

            # Optional back-wall (40% of envs, placed safely behind x0 at X <= -2 or -3 so ZERO spawn penetration even at d=1.0 blk!)
            has_bwall = (torch.rand(k, device=self.dev, generator=self.gen) < 0.40)[:, None, None]
            bwall_x = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.55,
                                  torch.full((k,), -2, dtype=torch.long, device=self.dev),
                                  torch.full((k,), -3, dtype=torch.long, device=self.dev))[:, None, None]
            hm_k = torch.where(has_bwall & (xi <= bwall_x), torch.full_like(hm_k, 3.0 * BLK), hm_k)

            # Lateral center: 0.5*BLK (center of cell Y=0) for 1-wide/pedestal, or 1.0*BLK (center of Y=0..1) for 2-wide!
            y_cen = torch.where((sub == 2) & (~is_1w), torch.full((k,), 1.0 * BLK, device=self.dev),
                                torch.full((k,), 0.5 * BLK, device=self.dev))
            y_jit = torch.where((sub == 2) & is_1w, u(k, -0.07, 0.07), u(k, -0.20, 0.20))
            sx_ = 1.0 * BLK - FOOT_FWD - d_blk * BLK  # TRUE toe-to-block clearance 0.10..1.00 blocks (ZERO collider penetration!)
            sy_ = y_cen + y_jit
            x0[idx] = sx_; y0[idx] = sy_
            yaw0[idx] = u(k, -0.58, 0.58)  # +-33 deg misalignment from standstill!
            # Target: DEAD CENTER of front block (1.50*BLK, y_cen) — STOP right there without going past 2.0*BLK!
            w1[idx, 0] = 1.50 * BLK; w1[idx, 1] = y_cen
            w2[idx, 0] = 1.50 * BLK; w2[idx, 1] = y_cen
            tgt_xy[idx, 0] = 1.50 * BLK; tgt_xy[idx, 1] = y_cen
            tgt_h[idx] = sh
            max_xa[idx] = 2.02 * BLK
            spd[idx] = u(k, 0.42, 0.82)  # deliberate controlled step-up speed (zero overshoot off 1x1 pillars / back walls!)
            stop_e[idx] = True
            strict_s[idx] = True
            hm[idx] = hm_k

        # ---- Regime 1: SS_CONT (Standstill 0.10..1.00 blk -> Climb Front Block & Continue / Turn at Any Angle!) ----
        m1 = reg == 1
        if bool(m1.any()):
            idx = m1.nonzero().squeeze(-1)
            k = len(idx)
            d_blk = u(k, 0.10, 1.00)
            shape = torch.randint(0, 4, (k,), device=self.dev, generator=self.gen)
            xi, yi = X[idx], Y[idx]
            # 0: straight X>=1, 1: outside corner (X>=1 & Y>=0), 2: inside L-corner (X>=1 | Y>=2), 3: 2-wide walled entry into open top
            c0 = xi >= 1
            c1 = (xi >= 1) & (yi >= 0)
            c2 = (xi >= 1) | (yi >= 2)
            h_open = torch.where(shape[:, None, None] == 0, c0,
                     torch.where(shape[:, None, None] == 1, c1, c2)).float() * BLK
            h_2w = torch.where((xi <= 0) & ((yi < 0) | (yi > 1)), torch.full_like(hm[idx], 3.0 * BLK),
                               (xi >= 1).float() * BLK)
            hm[idx] = torch.where(shape[:, None, None] == 3, h_2w, h_open)

            ang = torch.where(shape == 3, u(k, -0.20, 0.20), u(k, -0.85, 0.85))  # up to +-49 deg oblique!
            sx_ = 1.0 * BLK - FOOT_FWD - d_blk * BLK
            sy_ = torch.where(shape == 3, 1.0 * BLK + u(k, -0.25, 0.25), 0.5 * BLK + u(k, -0.30, 0.30))
            x0[idx] = sx_; y0[idx] = sy_
            yaw0[idx] = ang + u(k, -0.55, 0.55)
            w1[idx, 0] = (1.6 * BLK + 0.5 * torch.cos(ang)).clamp(-7.0, 7.0)
            w1[idx, 1] = (sy_ + 1.1 * torch.sin(ang)).clamp(-7.0, 7.0)
            turn_a = ang + torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.50,
                                       u(k, -1.45, 1.45), torch.zeros(k, device=self.dev))
            w2[idx, 0] = (w1[idx, 0] + 2.4 * torch.cos(turn_a)).clamp(-7.6, 7.6)
            w2[idx, 1] = (w1[idx, 1] + 2.4 * torch.sin(turn_a)).clamp(-7.6, 7.6)
            tgt_xy[idx] = w2[idx]
            tgt_h[idx] = BLK
            spd[idx] = u(k, 0.55, 1.50)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.35

        # ---- Regime 2: SS_STAIR (Standstill 0.10..1.00 blk -> 1..stair_max Step Minecraft Staircase: 1-wide / 2-wide / open + Back Wall!) ----
        m2 = reg == 2
        if bool(m2.any()):
            idx = m2.nonzero().squeeze(-1)
            k = len(idx)
            d_blk = u(k, 0.10, 1.00)
            s_hi = max(2, min(5, int(self.stair_max)))
            n_st = torch.randint(max(1, s_hi - 1), s_hi + 1, (k,), device=self.dev, generator=self.gen)
            # Tread depth: 75% strict 1-block 45-deg stairs, 25% 2-block gentle stairs
            tw = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.75,
                             torch.ones(k, dtype=torch.long, device=self.dev),
                             torch.full((k,), 2, dtype=torch.long, device=self.dev))
            xi, yi = X[idx], Y[idx]
            # Steps start at xi == 1! So xi <= 0 is floor (0), xi == 1 is step 1 (+BLK), ..., clamped at n_st!
            k_st = (((xi - 1) // tw[:, None, None]) + 1).clamp(min=0)
            k_st = torch.where(xi <= 0, torch.zeros_like(k_st), torch.minimum(k_st, n_st[:, None, None]))
            st_h = k_st.float() * BLK
            # Corridor width: 0 = 1-wide (35%), 1 = 2-wide (35%), 2 = open-air (30%)
            w_mode = torch.randint(0, 3, (k,), device=self.dev, generator=self.gen)
            top_x = 1 + n_st * tw  # first flat cell at top of stairs!
            in_1w = (yi == 0) | (xi >= top_x[:, None, None])
            in_2w = ((yi >= 0) & (yi <= 1)) | (xi >= top_x[:, None, None])
            wall_h = (n_st[:, None, None].float() + 2.5) * BLK
            h_st = torch.where(w_mode[:, None, None] == 0, torch.where(in_1w, st_h, wall_h),
                   torch.where(w_mode[:, None, None] == 1, torch.where(in_2w, st_h, wall_h), st_h))
            # 45% dead-end back wall at xi <= -2 or -3 (exact underground mine bottom, zero spawn penetration!)
            has_bw = (torch.rand(k, device=self.dev, generator=self.gen) < 0.45)[:, None, None]
            bw_x = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.5,
                               torch.full((k,), -2, dtype=torch.long, device=self.dev),
                               torch.full((k,), -3, dtype=torch.long, device=self.dev))[:, None, None]
            hm[idx] = torch.where(has_bw & (xi <= bw_x), wall_h, h_st)

            y_cen = torch.where(w_mode == 1, torch.full((k,), 1.0 * BLK, device=self.dev),
                                torch.full((k,), 0.5 * BLK, device=self.dev))
            y_jit = torch.where(w_mode == 0, u(k, -0.07, 0.07), u(k, -0.22, 0.22))
            x0[idx] = 1.0 * BLK - FOOT_FWD - d_blk * BLK
            y0[idx] = y_cen + y_jit
            yaw0[idx] = u(k, -0.45, 0.45)
            mid_x = (1.0 + 0.5 * (n_st.float() * tw.float())) * BLK
            end_x = ((top_x.float() + 1.2) * BLK).clamp(max=7.6)
            w1[idx, 0] = mid_x; w1[idx, 1] = y_cen
            w2[idx, 0] = end_x; w2[idx, 1] = y_cen
            tgt_xy[idx] = w2[idx]
            tgt_h[idx] = n_st.float() * BLK
            spd[idx] = u(k, 0.90, 1.58)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.45

        # ---- Regime 3: SS_MINE (Asymmetric Real-Mine Geometry: Wall on One Side, Drop/Hole on Other Side, Standstill 0.1..1.0 blk!) ----
        m3 = reg == 3
        if bool(m3.any()):
            idx = m3.nonzero().squeeze(-1)
            k = len(idx)
            d_blk = u(k, 0.10, 1.00)
            m_hi = max(1, min(4, int(self.stair_max) - 1))
            n_st = torch.randint(1, m_hi + 1, (k,), device=self.dev, generator=self.gen)
            xi, yi = X[idx], Y[idx]
            k_st = torch.where(xi <= 0, torch.zeros_like(xi), torch.minimum(xi, n_st[:, None, None]))
            st_h = k_st.float() * BLK
            # Randomize which side has the solid wall (+1 or -1) and which side has a 1-block drop/pit!
            wall_sgn = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.5,
                                   torch.ones(k, dtype=torch.long, device=self.dev),
                                   -torch.ones(k, dtype=torch.long, device=self.dev))[:, None, None]
            # Primary lane is Y == 0; wall side (Y * wall_sgn >= 1) is +3*BLK; opposite side (Y * wall_sgn <= -1) is a lower drop (0.0 or st_h - BLK)!
            is_wall_side = (yi * wall_sgn) >= 1
            is_hole_side = (yi * wall_sgn) <= -1
            hole_h = torch.where((torch.rand(k, device=self.dev, generator=self.gen) < 0.60)[:, None, None],
                                 torch.zeros_like(st_h), (st_h - BLK).clamp(min=0.0))
            h_m = torch.where(is_wall_side, (n_st[:, None, None].float() + 2.5) * BLK,
                  torch.where(is_hole_side & (xi >= 1) & (xi <= n_st[:, None, None]), hole_h, st_h))
            # Optional back wall at xi <= -2 (zero spawn penetration even at d=1.0 blk!)
            has_bw = (torch.rand(k, device=self.dev, generator=self.gen) < 0.50)[:, None, None]
            hm[idx] = torch.where(has_bw & (xi <= -2), (n_st[:, None, None].float() + 2.5) * BLK, h_m)

            x0[idx] = 1.0 * BLK - FOOT_FWD - d_blk * BLK
            y0[idx] = 0.5 * BLK + u(k, -0.12, 0.12)
            yaw0[idx] = u(k, -0.45, 0.45)
            end_x = ((n_st.float() + 1.5) * BLK).clamp(max=7.5)
            w1[idx, 0] = (0.5 * (1.0 + n_st.float()) + 0.5) * BLK; w1[idx, 1] = 0.5 * BLK
            w2[idx, 0] = end_x; w2[idx, 1] = 0.5 * BLK
            tgt_xy[idx] = w2[idx]
            tgt_h[idx] = n_st.float() * BLK
            spd[idx] = u(k, 0.85, 1.50)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.45

        # ---- Regime 4: SS_HEIGHT (Generalized Heights 0.35..0.78m + Random Blocky Hills UP & DOWN from Standstill!) ----
        m4 = reg == 4
        if bool(m4.any()):
            idx = m4.nonzero().squeeze(-1)
            k = len(idx)
            is_hill = torch.rand(k, device=self.dev, generator=self.gen) < 0.45
            xi, yi = X[idx], Y[idx]
            # Sub A (55%): 1..3 steps of randomized height H in [0.35, 0.78]m from standstill d_blk in [0.10, 1.00]!
            sh = u(k, 0.35, 0.78)
            n_st = torch.randint(1, 4, (k,), device=self.dev, generator=self.gen)
            k_st = torch.where(xi <= 0, torch.zeros_like(xi), torch.minimum(xi, n_st[:, None, None]))
            h_var = k_st.float() * sh[:, None, None]
            # Sub B (45%): Random smooth 2D quantized Minecraft hills (UP + DOWN)
            fx, fy = xi.float() * 0.25, yi.float() * 0.25
            p1, p2 = u(k, 0.0, 6.28)[:, None, None], u(k, 0.0, 6.28)[:, None, None]
            qh = torch.round(1.6 * torch.sin(fx + p1) + 1.4 * torch.cos(fy + p2)).clamp(-2.0, 3.0)
            for _ in range(2):
                nb_max = torch.maximum(torch.roll(qh, 1, 1), torch.maximum(torch.roll(qh, -1, 1), torch.maximum(torch.roll(qh, 1, 2), torch.roll(qh, -1, 2))))
                nb_min = torch.minimum(torch.roll(qh, 1, 1), torch.minimum(torch.roll(qh, -1, 1), torch.minimum(torch.roll(qh, 1, 2), torch.roll(qh, -1, 2))))
                qh = torch.clamp(qh, nb_max - 1.0, nb_min + 1.0)
            h_hill = (qh + 2.0) * BLK
            hm[idx] = torch.where(is_hill[:, None, None], h_hill, h_var)

            d_blk = u(k, 0.10, 1.00)
            ang_h = u(k, -math.pi, math.pi)
            x0[idx] = torch.where(is_hill, -2.2 * torch.cos(ang_h), 1.0 * BLK - FOOT_FWD - d_blk * BLK)
            y0[idx] = torch.where(is_hill, -2.2 * torch.sin(ang_h), 0.5 * BLK + u(k, -0.3, 0.3))
            yaw0[idx] = torch.where(is_hill, ang_h + u(k, -0.5, 0.5), u(k, -0.60, 0.60))
            w1[idx, 0] = torch.where(is_hill, 0.6 * torch.cos(ang_h), (1.5 * BLK) * torch.ones(k, device=self.dev))
            w1[idx, 1] = torch.where(is_hill, 0.6 * torch.sin(ang_h), y0[idx])
            w2[idx, 0] = torch.where(is_hill, (3.8 * torch.cos(ang_h)).clamp(-7.5, 7.5), ((n_st.float() + 0.5) * BLK).clamp(max=7.5))
            w2[idx, 1] = torch.where(is_hill, (3.8 * torch.sin(ang_h)).clamp(-7.5, 7.5), y0[idx])
            tgt_xy[idx] = w2[idx]
            tgt_h[idx] = torch.where(is_hill, torch.zeros(k, device=self.dev), n_st.float() * sh)
            spd[idx] = u(k, 0.60, 1.45)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.50

        # ---- Regime 5: AURA_GEN (Open-World Flat/Walk/Jog/Run, Running-Start Step UP/DOWN & Dead-Stops + gold_p28 Aura Anchor!) ----
        m5 = reg == 5
        if bool(m5.any()):
            idx = m5.nonzero().squeeze(-1)
            k = len(idx)
            xi, yi = X[idx], Y[idx]
            sub = torch.randint(0, 3, (k,), device=self.dev, generator=self.gen)
            # 0: flat speed control & turns, 1: running-start 1-blk UP, 2: running-start 1-blk DOWN
            h_up = (xi >= 1).float() * BLK
            h_dn = (xi < 1).float() * BLK
            hm[idx] = torch.where(sub[:, None, None] == 0, torch.zeros_like(hm[idx]),
                      torch.where(sub[:, None, None] == 1, h_up, h_dn))
            ang_a = torch.where(sub == 0, u(k, -math.pi, math.pi), u(k, -0.80, 0.80))
            x0[idx] = torch.where(sub == 0, -2.4 * torch.cos(ang_a), BLK - u(k, 1.2, 2.2) * torch.cos(ang_a))
            y0[idx] = torch.where(sub == 0, -2.4 * torch.sin(ang_a), -u(k, 1.2, 2.2) * torch.sin(ang_a))
            yaw0[idx] = ang_a + u(k, -0.8, 0.8)
            w1[idx, 0] = torch.where(sub == 0, torch.zeros(k, device=self.dev), (BLK + 1.8 * torch.cos(ang_a)).clamp(-7.2, 7.2))
            w1[idx, 1] = torch.where(sub == 0, torch.zeros(k, device=self.dev), (1.8 * torch.sin(ang_a)).clamp(-7.2, 7.2))
            ang_b = ang_a + u(k, -1.6, 1.6)
            w2[idx, 0] = (w1[idx, 0] + 2.8 * torch.cos(ang_b)).clamp(-7.5, 7.5)
            w2[idx, 1] = (w1[idx, 1] + 2.8 * torch.sin(ang_b)).clamp(-7.5, 7.5)
            tgt_xy[idx] = w2[idx]
            tgt_h[idx] = torch.where(sub == 1, torch.full((k,), BLK, device=self.dev), torch.zeros(k, device=self.dev))
            spd[idx] = u(k, 0.45, 1.55)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.45

        self.hmap[ids] = hm
        return x0, y0, yaw0, w1, w2, spd, stop_e, strict_s, tgt_h, tgt_xy, max_xa

    def _apply_dr(self, ids: torch.Tensor) -> None:
        m = len(ids)
        sc = float(self.dr_scale)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(m, device=self.dev, generator=self.gen)
        fr = u(1.0 - 0.32 * sc, 1.0 + 0.30 * sc)
        self.friction[ids] = self.friction0[None] * fr[:, None, None]
        kp_m = u(1.0 - 0.14 * sc, 1.0 + 0.14 * sc)[:, None]
        kd_m = u(1.0 - 0.14 * sc, 1.0 + 0.14 * sc)[:, None]
        self.gain[ids] = self.gain0[None]
        self.bias[ids] = self.bias0[None]
        self.gain[ids, :NB, 0] = self.gain0[:NB, 0] * kp_m
        self.bias[ids, :NB, 1] = self.bias0[:NB, 1] * kp_m
        self.bias[ids, :NB, 2] = self.bias0[:NB, 2] * kd_m
        self.use_delay[ids] = torch.rand(m, device=self.dev, generator=self.gen) < (0.40 * sc)
        self.grav_bias[ids] = (torch.rand(m, 2, device=self.dev, generator=self.gen) * 2.0 - 1.0) * (0.016 * sc)
        self.q_bias[ids] = (torch.rand(m, NB, device=self.dev, generator=self.gen) * 2.0 - 1.0) * (0.009 * sc)

    def reset_ids(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        x0, y0, yaw0, w1, w2, spd, stop_e, strict_s, tgt_h, tgt_xy, max_xa = self._build_terrains_and_waypoints(ids)
        self._apply_dr(ids)
        ix0 = (torch.floor(x0 / BLK).long() + self.map_c).clamp(0, self.map_n - 1)
        iy0 = (torch.floor(y0 / BLK).long() + self.map_c).clamp(0, self.map_n - 1)
        gz0 = self.hmap[ids, ix0, iy0]

        self.qpos[ids] = torch.tensor(self.robot.init_qpos, dtype=torch.float32, device=self.dev)[None, :]
        self.qpos[ids, 0] = x0
        self.qpos[ids, 1] = y0
        self.qpos[ids, 2] = gz0 + self.stand + 0.012
        self.qpos[ids, 3] = torch.cos(0.5 * yaw0)
        self.qpos[ids, 4] = 0.0
        self.qpos[ids, 5] = 0.0
        self.qpos[ids, 6] = torch.sin(0.5 * yaw0)
        self.qpos[ids[:, None], self.qadr[None, :]] = (self.default_q[None, :] + (torch.rand(m, NB, device=self.dev, generator=self.gen) - 0.5) * 0.04).clamp(self.lo, self.hi)
        self.qvel[ids] = 0.0  # STRICT DEAD STANDSTILL!
        self.ctrl[ids, :NB] = self.qpos[ids[:, None], self.qadr[None, :]]

        self.wp1[ids] = w1
        self.wp2[ids] = w2
        self.on_wp2[ids] = strict_s
        self.stop_at_end[ids] = stop_e
        self.strict_block_stop[ids] = strict_s
        self.target_h[ids] = tgt_h
        self.target_xy[ids] = tgt_xy
        self.max_x_allow[ids] = max_xa
        self.cmd_spd[ids] = spd
        self.reached_end[ids] = False
        self.stop_hold[ids] = 0
        self.start_gz[ids] = gz0

        # Occasional mild IRL perturbation shove after landing (only once dr_scale >= 0.45)
        do_push = torch.rand(m, device=self.dev, generator=self.gen) < (0.30 * max(0.0, self.dr_scale - 0.35))
        self.push_tick[ids] = torch.where(do_push, torch.randint(70, 180, (m,), device=self.dev, generator=self.gen), torch.full((m,), 9999, dtype=torch.long, device=self.dev))

        dx = w1[:, 0] - x0; dy = w1[:, 1] - y0
        ang = torch.atan2(dy, dx)
        self.facing[ids] = ang
        self.vel_w[ids, 0] = spd * torch.cos(ang)
        self.vel_w[ids, 1] = spd * torch.sin(ang)
        self.prev_dist[ids] = torch.hypot(dx, dy)
        self.prev_gz_blk[ids] = torch.round(gz0 / BLK).long()
        self.elev_crossings[ids] = 0
        self.last_prog_xy[ids, 0] = x0
        self.last_prog_xy[ids, 1] = y0
        self.stall_ticks[ids] = 0
        self.ep_steps[ids] = 0

        self.last_act[ids] = 0.0
        self.prev_act[ids] = 0.0
        self.f_body[ids] = 0.0
        self.prev_tgt[ids] = self.qpos[ids[:, None], self.qadr[None, :]]

        self._update_local_voxels(ids)
        with wp.ScopedDevice(self.dev_str):
            mjw.forward(self.m, self.d)
        o, _ = self._observe()
        self.hist[ids] = o[ids, None, :].repeat(1, self.history, 1)

    def reset_all(self):
        self.reset_ids(torch.arange(self.n, device=self.dev))
        o, p = self._observe()
        return self.hist.clone(), p

    def _observe(self):
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        cmd = command_obs(s, self.vel_w, self.facing)
        scan = height_scan(None, 0.0, s, self.grid, self.stand, ground=self._ground_xy)
        fscan = foot_scan_obs(self.site_xpos[:, self.feet], s["yaw"], self._ground_xy, self.site_z0)
        ao = actor_obs(s, cmd, self.last_act, scan)
        if self.obs_noise:
            sc = float(self.dr_scale)
            ao = ao.clone()
            ao[:, 0:3] += torch.randn((self.n, 3), device=self.dev, generator=self.gen) * (0.04 * sc)
            ao[:, 3:5] += self.grav_bias
            ao[:, 3:6] += torch.randn((self.n, 3), device=self.dev, generator=self.gen) * (0.015 * sc)
            ao[:, 9 : 9 + NB] += self.q_bias + torch.randn((self.n, NB), device=self.dev, generator=self.gen) * (0.008 * sc)
            ao[:, 9 + NB : 9 + 2 * NB] += torch.randn((self.n, NB), device=self.dev, generator=self.gen) * (0.04 * sc)
            fscan = fscan + torch.randn_like(fscan) * (0.01 * sc)
        o = torch.cat([ao, fscan], dim=1)
        gz = self._ground_xy(self.qpos[:, 0], self.qpos[:, 1])
        fh = (self.site_xpos[:, self.feet, 2] - gz[:, None] - self.site_z0).clamp(-1.2, 1.8)
        priv = torch.cat([
            o, s["lin"], (s["z"] - gz)[:, None], fh,
            self.cmd_spd[:, None] / 2.0,
            self.regime.float()[:, None] / 5.0,
            self.strict_block_stop.float()[:, None],
        ], dim=1)
        if priv.shape[1] > self.priv_dim:
            priv = priv[:, : self.priv_dim]
        elif priv.shape[1] < self.priv_dim:
            priv = torch.cat([priv, torch.zeros(self.n, self.priv_dim - priv.shape[1], device=self.dev)], dim=1)
        return o, priv

    def step(self, raw_act: torch.Tensor):
        raw = raw_act.clamp(-10.0, 10.0)
        rx0, ry0 = self.qpos[:, 0], self.qpos[:, 1]
        gz0 = self._ground_xy(rx0, ry0)
        ca, sa = torch.cos(self.facing), torch.sin(self.facing)
        near_step = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for dd in (0.14, 0.35, 0.65, 1.00, 1.40, -0.25, -0.45):
            g_probe = self._ground_xy(rx0 + dd * ca, ry0 + dd * sa)
            near_step = near_step | ((g_probe - gz0).abs() > 0.14)
        sp_f = ((self.cmd_spd - 1.00) / 1.50).clamp(0.0, 1.0)[:, None]
        jcap = torch.where(near_step[:, None], torch.full((self.n, 1), 8.00, device=self.dev), 0.45 + 0.20 * sp_f)
        rcap = torch.where(near_step[:, None], torch.full((self.n, 1), 8.00, device=self.dev), 0.16 + 0.08 * sp_f)
        delta = (raw - self.f_body).clamp(-jcap, jcap)
        rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
        self.f_body = self.f_body + delta * (rcap / rms).clamp(max=1.0)
        tgt = (self.default_q[None, :] + self.scale[None, :] * self.f_body).clamp(self.lo, self.hi)
        ctrl_in = torch.where(self.use_delay[:, None], self.prev_tgt, tgt)
        self.prev_tgt = tgt.clone()
        self.ctrl[:, :NB] = ctrl_in

        # Random IRL perturbation shove on selected tick
        push_now = self.ep_steps == self.push_tick
        if bool(push_now.any()):
            pids = push_now.nonzero().squeeze(-1)
            mag = 0.30 * float(self.dr_scale)
            ang_p = torch.rand(len(pids), device=self.dev, generator=self.gen) * (2.0 * math.pi)
            self.qvel[pids, 0] += mag * torch.cos(ang_p)
            self.qvel[pids, 1] += mag * torch.sin(ang_p)

        self._update_local_voxels()
        with wp.ScopedDevice(self.dev_str):
            wp.capture_launch(self._graph)

        self.ep_steps += 1
        ar = (raw - self.last_act).square().mean(-1)
        aa = (raw - 2.0 * self.last_act + self.prev_act).square().mean(-1)
        self.prev_act = self.last_act.clone()
        self.last_act = raw.clone()

        rx, ry, rz = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        vx, vy = self.qvel[:, 0], self.qvel[:, 1]
        v_xy_sq = vx.square() + vy.square()

        gz = self._ground_xy(rx, ry)
        gz_sup = gz
        for ox, oy in ((0.32, 0.0), (-0.32, 0.0), (0.0, 0.32), (0.0, -0.32)):
            gz_sup = torch.minimum(gz_sup, self._ground_xy(rx + ox, ry + oy))
        rel_z = rz - gz
        rel_safe = rz - gz_sup

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        t_grav = quat_rotate_inverse(self.xquat[:, self.torso_bid], self.down.expand(self.n, -1))
        torso_up = (-t_grav[:, 2]).clamp(-1.0, 1.0)

        # Advance 2-stage waypoint (or lock straight onto top of front block for Regime 0 SS_STOP!)
        d_wp1 = torch.hypot(self.wp1[:, 0] - rx, self.wp1[:, 1] - ry)
        hit_wp1 = (~self.on_wp2) & (d_wp1 < 0.72)
        self.on_wp2 = self.on_wp2 | hit_wp1
        tgt_wp = torch.where(self.on_wp2[:, None], self.wp2, self.wp1)
        dx_w = tgt_wp[:, 0] - rx
        dy_w = tgt_wp[:, 1] - ry
        dist_wp = torch.hypot(dx_w, dy_w)
        self.prev_dist = torch.where(hit_wp1, dist_wp, self.prev_dist)
        d_prog = (self.prev_dist - dist_wp).clamp(-0.15, 0.25)
        self.prev_dist = torch.minimum(self.prev_dist, dist_wp)

        # Strict block-stop trigger: for Regime 0 (SS_STOP), brake cleanly once pelvis is solidly over the front block (`rx >= 1.16*BLK`)!
        on_front_block = (
            self.strict_block_stop
            & (gz >= self.target_h - 0.10)
            & (rx >= 1.16 * BLK)
            & (rx <= 1.96 * BLK)
            & (torch.abs(ry - self.target_xy[:, 1]) <= 0.42 * BLK)
        )
        at_goal_gen = (~self.strict_block_stop) & self.on_wp2 & (dist_wp < 0.62) & ((gz - self.start_gz) >= (self.target_h - 0.35).clamp(min=0.0))
        self.reached_end = self.reached_end | on_front_block | at_goal_gen
        stop_now = self.reached_end & self.stop_at_end

        des_ang = torch.atan2(dy_w, dx_w)
        gz_fwd = self._ground_xy(rx + 0.45 * torch.cos(des_ang), ry + 0.45 * torch.sin(des_ang))
        climbing_now = (gz_fwd - gz) > 0.25
        descending_now = (gz - gz_fwd) > 0.25
        upright = torch.where(climbing_now, 0.65 * pelvis_up + 0.35 * torso_up, torch.minimum(pelvis_up, torso_up))
        tilt = torch.hypot(s["grav"][:, 0], s["grav"][:, 1])
        ang_xy = s["ang"][:, 0].square() + s["ang"][:, 1].square()

        err_a = torch.atan2(torch.sin(des_ang - s["yaw"]), torch.cos(des_ang - s["yaw"]))
        carrot = s["yaw"] + err_a.clamp(-0.65, 0.65)
        self.facing = torch.where(stop_now, self.facing, carrot)
        # Smooth proportional braking into block center (1.46*BLK) for SS_STOP so G1 plants dead-still on 1x1 pillars & walled ledges!
        eff_s = torch.where(
            stop_now,
            torch.zeros_like(rx),
            torch.where(
                self.strict_block_stop & (rx >= 0.94 * BLK),
                (1.15 * dist_wp).clamp(0.10, 0.52),
                torch.where(err_a.abs() > 0.72, 0.65 * self.cmd_spd, self.cmd_spd),
            ),
        )
        self.vel_w[:, 0] = eff_s * torch.cos(des_ang)
        self.vel_w[:, 1] = eff_s * torch.sin(des_ang)

        # Elevation gain reward (rewards actually climbing UP onto the block / staircase!)
        cur_gz_blk = torch.round(gz / BLK).long()
        climbed_up = (cur_gz_blk > self.prev_gz_blk) & (upright > 0.52) & (rel_safe > 0.36)
        crossed_step = (cur_gz_blk != self.prev_gz_blk) & (upright > 0.52) & (rel_safe > 0.36)
        self.prev_gz_blk = torch.where(crossed_step, cur_gz_blk, self.prev_gz_blk)
        self.elev_crossings += crossed_step.long()

        # Both feet planted cleanly on top of the target block (exact standstill stop-on-top check!)
        feet_pos = self.site_xpos[:, self.feet, :]  # (n, 2, 3)
        feet_x = feet_pos[:, :, 0]
        feet_z = feet_pos[:, :, 2] - self.site_z0  # (n, 2)
        both_feet_up = (feet_z.min(dim=1).values >= (self.target_h - 0.16)) & (gz >= self.target_h - 0.10)
        overshot_front = self.strict_block_stop & (rx > self.max_x_allow)

        # Hold counter: must stay calm, upright, zero-velocity ON TOP of the block (smooth decay -1 on micro-step instead of hard wipe!)
        calm_on_top = stop_now & (v_xy_sq < 0.09) & (upright > 0.78) & (~overshot_front) & ((~self.strict_block_stop) | both_feet_up)
        self.stop_hold = torch.where(calm_on_top, self.stop_hold + 1, (self.stop_hold - 1).clamp(min=0))

        moved = torch.hypot(rx - self.last_prog_xy[:, 0], ry - self.last_prog_xy[:, 1]) > 0.22
        self.last_prog_xy[:, 0] = torch.where(moved, rx, self.last_prog_xy[:, 0])
        self.last_prog_xy[:, 1] = torch.where(moved, ry, self.last_prog_xy[:, 1])
        self.stall_ticks = torch.where(moved | stop_now, torch.zeros_like(self.stall_ticks), self.stall_ticks + 1)

        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        jl = ((jq - self.soft_hi).clamp(min=0) + (self.soft_lo - jq).clamp(min=0)).square().sum(-1)

        v_along = vx * torch.cos(des_ang) + vy * torch.sin(des_ang)
        # Allow free vertical knee-drive / micro-shift right in front of a vertical block face without punishing vx != cmd_spd into a solid wall!
        facing_riser = climbing_now | (self.strict_block_stop & (~self.reached_end))
        go_gate = torch.where(stop_now | facing_riser, torch.ones_like(rx), (v_along / (0.45 * self.cmd_spd).clamp(min=0.20)).clamp(0.0, 1.0))

        v_err = (vx - self.vel_w[:, 0]).square() + (vy - self.vel_w[:, 1]).square()
        yaw_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        vel_w_sc = torch.where(facing_riser, torch.full_like(rx, 0.18), torch.ones_like(rx))
        yaw_w = torch.where(near_step | climbing_now | descending_now, torch.full_like(rx, 0.20), torch.ones_like(rx))

        r_vel = vel_w_sc * (5.5 * torch.exp(-v_err / 0.16) - 1.6 * v_err)
        r_yaw = yaw_w * (2.8 * torch.exp(-yaw_err.square() / 0.14) - 1.5 * yaw_err.square())
        r_up = 4.2 * upright.square() * go_gate - 7.0 * tilt.square() - 0.65 * ang_xy
        r_z = 2.2 * torch.exp(-((rel_z - self.stand) / 0.20).square()) * go_gate
        r_prog = (
            16.0 * d_prog.clamp(min=0.0) * (upright > 0.50).float()
            + torch.where(climbed_up, torch.full_like(rx, 8.0), torch.where(crossed_step, torch.full_like(rx, 3.5), torch.zeros_like(rx)))
        )
        # Dense biomechanical foot-lift + SOLID BLOCK-CENTER top-surface plant shaping (1.24..1.92*BLK, NOT 1cm razor edge!)
        next_h = torch.where(self.strict_block_stop, self.target_h, (gz + BLK).clamp(max=self.target_h + BLK))
        lead_fz = feet_z.max(dim=1).values
        foot_on_top = ((feet_x >= 1.24 * BLK) & (feet_x <= 1.94 * BLK) & (feet_z >= (next_h[:, None] - 0.14))).float().sum(dim=1)
        pelvis_h_frac = ((rz - self.stand - self.start_gz) / self.target_h.clamp(min=0.30)).clamp(0.0, 1.05)
        h_frac = ((gz - self.start_gz) / self.target_h.clamp(min=0.30)).clamp(0.0, 1.05)
        r_h = torch.where(
            self.regime <= 4,
            (
                3.5 * h_frac
                + 2.5 * pelvis_h_frac
                + torch.where(
                    facing_riser,
                    3.0 * (lead_fz / next_h.clamp(min=0.30)).clamp(0.0, 1.05) + 4.0 * foot_on_top,
                    torch.zeros_like(rx),
                )
            ) * (upright > 0.52).float(),
            torch.zeros_like(rx),
        )
        # Crisp dead-stop & stay-inside-block reward for SS_STOP (gymnast-stick landing on 1x1 cube with ZERO forward drift!)
        d_center = torch.hypot(rx - self.target_xy[:, 0], ry - self.target_xy[:, 1])
        r_stop = torch.where(
            stop_now,
            10.0 * torch.exp(-v_xy_sq / 0.020)
            + 6.5 * torch.exp(-d_center.square() / 0.045)
            + 3.5 * upright.square()
            + torch.where(both_feet_up, torch.full_like(rx, 5.0), torch.zeros_like(rx)),
            torch.zeros_like(rx),
        )
        # Active forward-momentum braking penalty once pelvis crosses 1.25*BLK on SS_STOP (absorbs that last 10cm forward drift!)
        brake_fwd_pen = torch.where(
            self.strict_block_stop & (rx >= 1.25 * BLK),
            -14.0 * vx.clamp(min=0.0).square() - 10.0 * (rx - 1.55 * BLK).clamp(min=0.0).square(),
            torch.zeros_like(rx),
        )
        r_over = torch.where(overshot_front, torch.full_like(rx, -30.0), torch.zeros_like(rx)) + brake_fwd_pen
        # Anti-moon-jump cap + tight-corridor tucked-elbows shaping (stops elbows snagging 0.73m 1-wide walls!) + lateral centering on 1x1 blocks!
        excess_z = (rz - (next_h + self.stand + 0.14)).clamp(min=0.0)
        excess_vz = (self.qvel[:, 2] - 1.55).clamp(min=0.0)
        gz_l = self._ground_xy(rx, ry + 0.55)
        gz_r = self._ground_xy(rx, ry - 0.55)
        in_tight_wall = ((gz_l - gz) > 0.55) | ((gz_r - gz) > 0.55)
        arm_flare = (jq[:, self.sh_roll_idx].abs() - 0.30).clamp(min=0.0).square().sum(dim=-1)
        lat_pen = torch.where(self.strict_block_stop, (ry - self.target_xy[:, 1]).square(), torch.zeros_like(rx))
        r_reg = (
            -0.075 * ar - 0.028 * aa - 0.0016 * jv.square().sum(-1) - 12.0 * jl
            - 18.0 * excess_z.square() - 1.8 * excess_vz.square()
            - torch.where(in_tight_wall, 4.5 * arm_flare, torch.zeros_like(rx))
            - 6.0 * lat_pen
        )

        r = (r_vel + r_yaw + r_up + r_z + r_h + r_stop + r_over + r_reg) * self.dt + r_prog

        min_up_ok = torch.where(climbing_now, torch.full_like(upright, 0.22), torch.full_like(upright, 0.36))
        failed = (upright < min_up_ok) | (rel_safe < 0.25) | (rx.abs() > 8.6) | (ry.abs() > 8.6) | (gz < -0.5 * BLK) | overshot_front
        stalled_out = (self.stall_ticks >= 145) & (~stop_now) & (~failed)
        won_stop = self.reached_end & (
            ((~self.stop_at_end) & (self.ep_steps >= 45))
            | (self.stop_at_end & (self.stop_hold >= 28))
        )
        timed_out = ((self.ep_steps >= 340) | stalled_out | won_stop) & (~failed)

        r = torch.where(failed, r - 12.0, r)
        r = torch.where(stalled_out, r - 6.5, r)
        r = torch.where(won_stop & (~failed) & (~overshot_front), r + 18.0, r)
        done = failed | timed_out

        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            for rk in range(6):
                dk = d_ids[self.regime[d_ids] == rk]
                if len(dk) > 0:
                    self.m_fell[rk].extend(failed[dk].float().cpu().tolist())
                    ok_dk = won_stop[dk] & (~failed[dk]) & (~overshot_front[dk])
                    self.m_win[rk].extend(ok_dk.float().cpu().tolist())
                    self.m_cross[rk].extend(self.elev_crossings[dk].float().cpu().tolist())
                    if rk == 0:
                        self.m_overshoot.extend(overshot_front[dk].float().cpu().tolist())

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w6_standstill_climb/v1")
    ap.add_argument("--init", default="checkpoints/gold_w6_omni_steps_20261215/model_final.pt")
    ap.add_argument("--aura-anchor", default="checkpoints/gold_p28_astar_mountain_20261213/model_final.pt")
    ap.add_argument("--aura-w", type=float, default=0.35)
    ap.add_argument("--envs", type=int, default=1536)
    ap.add_argument("--iters", type=int, default=360)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--init-std", type=float, default=0.16)
    ap.add_argument("--max-std", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=6801)
    ap.add_argument("--vram-frac", type=float, default=0.293)
    ap.add_argument("--pace-ms", type=float, default=1.5)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(float(args.vram_frac))

    env = StandstillClimbEnv(n=args.envs, device="cuda:0", seed=args.seed)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    a0 = dict(ck["args"])
    student = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor=a0["actor"], **actor_kwargs(a0, NB)).to(dev)
    student.load_state_dict(ck["model"], strict=True)
    student.log_std.data.fill_(math.log(args.init_std))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)

    teacher = None
    if args.aura_anchor and args.aura_w > 0.0:
        ck_t = torch.load(args.aura_anchor, map_location="cpu", weights_only=False)
        at = dict(ck_t["args"])
        teacher = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor=at["actor"], **actor_kwargs(at, NB)).to(dev).eval()
        teacher.load_state_dict(ck_t["model"], strict=True)
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"AURA ANCHOR ENABLED: teacher={args.aura_anchor}, aura_w={args.aura_w}", flush=True)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_args = dict(a0)
    save_args.update(real_g1_pd=True, foot_scan=True, safety_filter=False, real_contact=True, revo2=True, standstill_climb=True)
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_STANDSTILL_CLIMB [{args.name}]: init={args.init}, envs={args.envs}, iters={args.iters}", flush=True)

    N, T = args.envs, args.horizon
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.18
    obs, priv = env.reset_all()
    st_s = student.init_state(N, dev)
    st_t = teacher.init_state(N, dev) if teacher is not None else None

    bo = torch.zeros(T, N, 8, env.obs_dim, device=dev)
    bp = torch.zeros(T, N, env.priv_dim, device=dev)
    ba = torch.zeros(T, N, NB, device=dev)
    bta = torch.zeros(T, N, NB, device=dev)
    breg = torch.zeros(T, N, dtype=torch.long, device=dev)
    blp = torch.zeros(T, N, device=dev)
    bv = torch.zeros(T, N, device=dev)
    br = torch.zeros(T, N, device=dev)
    bd = torch.zeros(T, N, device=dev)
    bst = torch.zeros(T, *st_s.shape, device=dev)

    t0 = time.time()
    best_score = -1.0
    env.dr_scale = 0.20
    for it in range(1, args.iters + 1):
        # Self-paced DR ramp: stay mild (0.20..0.35) until STOP & STAIR master standstill climbs, then ramp -> 1.00 in final 45%!
        if env.stair_max >= 4 or it > int(0.50 * args.iters):
            env.dr_scale = min(1.0, env.dr_scale + 0.008)
        else:
            env.dr_scale = min(0.35, 0.20 + 0.15 * float(it) / 140.0)

        student.eval()
        with torch.no_grad():
            for t in range(T):
                bst[t] = st_s; breg[t] = env.regime; bo[t] = obs; bp[t] = priv
                d, st_s = student.dist(obs, st_s, None)
                if teacher is not None:
                    dt_m, st_t = teacher.dist(obs, st_t, None)
                    bta[t] = dt_m.mean.clamp(-10.0, 10.0)
                act = d.sample()
                ba[t] = act; blp[t] = d.log_prob(act).sum(-1); bv[t] = student.value(priv)
                obs, priv, priv_pre, r, done, to = env.step(act)
                br[t] = (r + GAMMA * student.value(priv_pre) * to.float()) if bool(to.any()) else r
                bd[t] = done.float()
                if bool(done.any()):
                    st_s[done] = 0.0
                    if st_t is not None:
                        st_t[done] = 0.0
                if args.pace_ms > 0.0:
                    time.sleep(args.pace_ms * 1e-3)

            nv = student.value(priv)
            adv = torch.zeros_like(br)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else bv[t + 1]
                gae = (br[t] + GAMMA * nxt * (1.0 - bd[t]) - bv[t]) + GAMMA * LAM * (1.0 - bd[t]) * gae
                adv[t] = gae
            ret = adv + bv
            for rk in range(6):
                mk = breg == rk
                if int(mk.sum().item()) > 32:
                    ak = adv[mk]
                    adv[mk] = (ak - ak.mean()) / (ak.std() + 1e-8)

        if it <= 6:
            student.priv_norm.update(bp.reshape(-1, env.priv_dim))
        student.train()
        fo = torch.nan_to_num(bo.reshape(-1, 8, env.obs_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fp = torch.nan_to_num(bp.reshape(-1, env.priv_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fa = ba.reshape(-1, NB); flp = blp.reshape(-1)
        fta = bta.reshape(-1, NB); freg = breg.reshape(-1)
        fadv = adv.reshape(-1).clamp(-10.0, 10.0); fret = ret.reshape(-1)
        fst = bst.reshape(-1, *st_s.shape[1:])
        M = len(fo); mb = M // 8

        lr_now = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * it / args.iters)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        for _ in range(3):
            perm = torch.randperm(M, device=dev)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if it <= 5:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        val_pred = student.value(fp[idx])
                    loss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        d, _ = student.dist(fo[idx], fst[idx], None)
                        val_pred = student.value(fp[idx])
                        bal_l = student.balance_loss()
                        any_l = student.anytime_loss()
                    d32 = torch.distributions.Normal(d.mean.float(), d.stddev.float().clamp(min=0.05))
                    lp_new = d32.log_prob(fa[idx]).sum(-1)
                    ratio = (lp_new - flp[idx]).clamp(-10.0, 10.0).exp()
                    surr = -torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                    ent = d32.entropy().sum(-1).mean()
                    vloss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                    loss = surr - 0.0022 * ent + vloss + 0.01 * bal_l.float() + 0.25 * any_l.float()
                    if teacher is not None and args.aura_w > 0.0:
                        # Selective Aura Anchor ONLY on Regime 5 (open flat/walk/jog/run) so PPO freely learns standstill climbs!
                        aw = (freg[idx] == 5).float()
                        if float(aw.sum().item()) > 1.0:
                            aura_mse = (d.mean.float() - fta[idx]).square().mean(dim=-1)
                            loss = loss + float(args.aura_w) * (aura_mse * aw).sum() / (aw.sum() + 1e-6)
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.55) / 0.45)
        std_cap = 0.065 + (args.max_std - 0.065) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.05), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mf = lambda xs: float(np.mean(xs)) if xs else 0.0
            tags = ("STOP", "CONT", "STAIR", "MINE", "HGHT", "AURA")
            wins = [mf(env.m_win[rk]) for rk in range(6)]
            fells = [mf(env.m_fell[rk]) for rk in range(6)]
            ov = mf(env.m_overshoot)
            parts = [f"{tags[rk]}[w={100*wins[rk]:2.0f}% f={100*fells[rk]:2.0f}%]" for rk in range(6)]
            for rk in range(6):
                env.m_win[rk].clear(); env.m_fell[rk].clear(); env.m_cross[rk].clear()
            env.m_overshoot.clear()
            sc_now = 0.30 * wins[0] + 0.18 * wins[1] + 0.25 * wins[2] + 0.15 * wins[3] + 0.12 * wins[4] - 0.25 * float(np.mean(fells))
            print(f"SS_CLIMB it {it:3d}/{args.iters} {mins:4.1f}m st={env.stair_max} dr={env.dr_scale:.2f} std={float(student.log_std.detach().exp().mean()):.2f} ov={100*ov:2.0f}% " + " ".join(parts), flush=True)
            if it >= 20 and env.stair_max < 5 and wins[2] >= 0.48:
                env.stair_max += 1
                print(f"  >>> GROW STAIR DEPTH: stair_max -> {env.stair_max} (STAIR={100*wins[2]:.0f}%)", flush=True)
            if it >= 30 and sc_now > best_score and (env.stair_max >= 3 or it >= int(0.6 * args.iters)):
                best_score = sc_now
                torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION, "score": sc_now}, out_dir / "model_best.pt")

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_STANDSTILL_CLIMB_DONE -> {out_dir / 'model_final.pt'} (best_score={best_score:.3f}) ===", flush=True)


if __name__ == "__main__":
    main()
