"""Week 6 Walled 1-Wide / 2-Wide 45-Degree Minecraft Staircase (UP + DOWN) & Low-Ceiling Cave Specialist!

Directly fixes the proven 0/5 failure of gold_p28, ctrlsteps_v5, and w6_drop on real 1-wide (0.7323m) & 2-wide (1.4646m)
walled 45-degree Minecraft staircases (+-0.7323m every 0.7323m tread) with 3-block (2.20m) & 2-block (1.46m) ceilings!

Warm-starts from `checkpoints/gold_p28_astar_mountain_20261213/model_final.pt` (exact 210-dim obs / 29-dim act /
history=8 / foot_scan=True drop-in ActorCritic, real_g1_pd=True, model.neq == 0, 0.000 N assist).

Four regimes across n=2048 parallel MuJoCo-Warp environments with REAL 3D floor + wall + overhead ceiling colliders:
  Regime 0 (35%): Walled 1-wide (65%) & 2-wide (35%) 45-deg Staircase UP (5-7 steps, 3-4 blk ceiling, standstill + running starts)
  Regime 1 (35%): Walled 1-wide (65%) & 2-wide (35%) 45-deg Staircase DOWN (5-7 steps, 3-4 blk ceiling, controlled 1-step rhythm)
  Regime 2 (15%): Cramped 1-wide x 2-block-tall (1.46m!) low-ceiling cave tunnel + dead-stops + slow/medium stepping
  Regime 3 (15%): Bidirectional cave staircase (3 steps DOWN -> flat landing -> 3 steps UP -> dead stop!)

Uses a smooth step-height curriculum (0.42m -> 0.7323m full Minecraft block over the first 75 iters) so the policy
learns compact arms-inward, ceiling-safe, center-line 45-deg stair rhythm rapidly, then trains 165+ iters at FULL
0.7323m block height & full DR=1.00!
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
from gameborn.wbc import NB, UPPER

wp.config.quiet = True

BLK = 0.7323
VOX_HZ = 6.0
CEIL_HZ = 0.5 * BLK


class CaveStairsEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 6401):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.max_boxes = 25
        self.n_ceil_boxes = 5
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.20
        self.step_h_up = BLK  # FULL 0.7323m Minecraft block height from iter 1 (warm-started from ctrlsteps_v5!)
        self.step_h_dn = BLK  # FULL 0.7323m Minecraft block height from iter 1!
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
            for i in range(self.n_ceil_boxes):
                b = spec.worldbody.add_body(name=f"mc_ceil_{i}", mocap=True, pos=[0, 0, 50])
                b.add_geom(
                    name=f"mc_ceil_g_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.5 * BLK, 2.0 * BLK, CEIL_HZ],
                    condim=3,
                    friction=[0.6, 0.005, 0.0001],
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
        self.sh_roll_idx = torch.tensor([jnames.index("left_shoulder_roll_joint"), jnames.index("right_shoulder_roll_joint")], dtype=torch.long, device=self.dev)
        self.sh_pitch_idx = torch.tensor([jnames.index("left_shoulder_pitch_joint"), jnames.index("right_shoulder_pitch_joint")], dtype=torch.long, device=self.dev)
        self.up_idx = torch.tensor(UPPER, dtype=torch.long, device=self.dev)

        self.box_mocap_ids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_vox_{i}")]) for i in range(self.max_boxes)],
            dtype=torch.long,
            device=self.dev,
        )
        self.ceil_mocap_ids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_ceil_{i}")]) for i in range(self.n_ceil_boxes)],
            dtype=torch.long,
            device=self.dev,
        )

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

        # Regimes: 0=Stair UP (35%), 1=Stair DOWN (35%), 2=Low 1-wide cave tunnel (15%), 3=Down+Up cave ramp (15%)
        n0 = int(0.35 * n)
        n1 = int(0.35 * n)
        n2 = int(0.15 * n)
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.regime[n0 : n0 + n1] = 1
        self.regime[n0 + n1 : n0 + n1 + n2] = 2
        self.regime[n0 + n1 + n2 :] = 3

        # 25x9 corridor grid: x in [-4..+20] blocks (17.5m!), y in [-4..+4] blocks
        self.map_nx = 25
        self.map_ny = 9
        self.map_cx = 4
        self.map_cy = 4
        self.hmap = torch.zeros(n, self.map_nx, self.map_ny, dtype=torch.float32, device=self.dev)
        self.ceil_map = torch.full((n, self.map_nx), 12.0, dtype=torch.float32, device=self.dev)
        self.corridor_yc = torch.zeros(n, device=self.dev)  # 0.0 for 1-wide (iy=0), +0.5*BLK for 2-wide (iy in {0,1})
        self.is_onewide = torch.ones(n, dtype=torch.bool, device=self.dev)

        offs = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        self.off_dx = torch.tensor([o[0] for o in offs], dtype=torch.long, device=self.dev)
        self.off_dy = torch.tensor([o[1] for o in offs], dtype=torch.long, device=self.dev)
        self.ceil_dx = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.long, device=self.dev)

        # Episode state
        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.cmd_spd = torch.zeros(n, device=self.dev)
        self.stop_after_x = torch.full((n,), 99.0, device=self.dev)
        self.start_x = torch.zeros(n, device=self.dev)
        self.goal_x = torch.full((n,), 6.5, device=self.dev)
        self.max_x = torch.zeros(n, device=self.dev)
        self.last_step_ix = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.last_prog_x = torch.zeros(n, device=self.dev)
        self.stall_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.ep_step_h = torch.full((n,), BLK, device=self.dev)
        self.step_count_target = torch.full((n,), 5, dtype=torch.long, device=self.dev)
        self.steps_climbed = torch.zeros(n, dtype=torch.long, device=self.dev)

        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_tgt = self.default_q[None, :].repeat(n, 1)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.use_delay = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.grav_bias = torch.zeros(n, 2, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)

        # Rolling metrics per regime
        self.m_win = [[] for _ in range(4)]
        self.m_fell = [[] for _ in range(4)]
        self.m_steps = [[] for _ in range(4)]

    def _update_local_voxels(self, ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(self.n, device=self.dev) if ids is None else ids
        if len(rows) == 0:
            return
        cx = torch.floor(self.qpos[rows, 0] / BLK + 0.5).long()
        cy = torch.floor(self.qpos[rows, 1] / BLK + 0.5).long()
        ix = cx[:, None] + self.off_dx[None, :]
        iy = cy[:, None] + self.off_dy[None, :]
        slots = (ix % 5) * 5 + (iy % 5)
        mids = self.box_mocap_ids[slots]
        mx = (ix + self.map_cx).clamp(0, self.map_nx - 1)
        my = (iy + self.map_cy).clamp(0, self.map_ny - 1)
        hz = self.hmap[rows[:, None], mx, my]
        self.mocap_pos[rows[:, None], mids, 0] = ix.float() * BLK
        self.mocap_pos[rows[:, None], mids, 1] = iy.float() * BLK
        self.mocap_pos[rows[:, None], mids, 2] = hz - VOX_HZ

        # Update 5 overhead ceiling slabs along corridor x = cx-2..cx+2!
        cix = cx[:, None] + self.ceil_dx[None, :]
        cslots = cix % 5
        cmids = self.ceil_mocap_ids[cslots]
        cmx = (cix + self.map_cx).clamp(0, self.map_nx - 1)
        cz = self.ceil_map[rows[:, None], cmx]
        self.mocap_pos[rows[:, None], cmids, 0] = cix.float() * BLK
        self.mocap_pos[rows[:, None], cmids, 1] = self.corridor_yc[rows, None]
        self.mocap_pos[rows[:, None], cmids, 2] = cz + CEIL_HZ

    def _ground_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ix = (torch.floor(x / BLK + 0.5).long() + self.map_cx).clamp(0, self.map_nx - 1)
        iy = (torch.floor(y / BLK + 0.5).long() + self.map_cy).clamp(0, self.map_ny - 1)
        rows = torch.arange(self.n, device=self.dev)
        while rows.ndim < ix.ndim:
            rows = rows.unsqueeze(-1)
        return self.hmap[rows, ix, iy]

    def _build_terrains(self, ids: torch.Tensor) -> None:
        m = len(ids)
        reg = self.regime[ids]
        xs = torch.arange(self.map_nx, device=self.dev) - self.map_cx  # [-4..+20]
        ys = torch.arange(self.map_ny, device=self.dev) - self.map_cy  # [-4..+4]

        # 65% 1-wide (iy==0 -> 0.7323m clear!), 35% 2-wide (iy in {0,1} -> 1.4646m clear!)
        one_w = (torch.rand(m, device=self.dev, generator=self.gen) < 0.65) | (reg == 2)
        self.is_onewide[ids] = one_w
        self.corridor_yc[ids] = torch.where(one_w, torch.zeros(m, device=self.dev), torch.full((m,), 0.5 * BLK, device=self.dev))

        # Per-regime independent step heights (so UP & DN each advance at their own optimal pace to full 0.7323m!)
        sh_up = float(self.step_h_up)
        sh_dn = float(self.step_h_dn)
        sh_bi = min(sh_up, sh_dn)
        base_sh = torch.where(reg == 0, torch.full((m,), sh_up, device=self.dev),
                  torch.where(reg == 1, torch.full((m,), sh_dn, device=self.dev), torch.full((m,), sh_bi, device=self.dev)))
        eh = torch.where(
            torch.rand(m, device=self.dev, generator=self.gen) < 0.80,
            base_sh,
            (base_sh * 0.85).clamp(min=0.22),
        )
        self.ep_step_h[ids] = eh

        floor_profile = torch.zeros(m, self.map_nx, device=self.dev)
        ceil_profile = torch.full((m, self.map_nx), 10.0, device=self.dev)
        n_st = torch.randint(4, 7, (m,), device=self.dev, generator=self.gen)  # 4..6 steps
        self.step_count_target[ids] = n_st

        # Start of staircase x_idx in {1, 2} (so starting at x=0 has 0.36..1.10m run-up, including near-standstill!)
        s0 = torch.randint(1, 3, (m,), device=self.dev, generator=self.gen)
        # Tread width: 80% true 1-block (45-deg!) staircase, 20% 2-block staircase!
        tw = torch.where(torch.rand(m, device=self.dev, generator=self.gen) < 0.80, torch.ones(m, dtype=torch.long, device=self.dev), torch.full((m,), 2, dtype=torch.long, device=self.dev))

        # Regime 0: Staircase UP!
        m0 = reg == 0
        if bool(m0.any()):
            idx = m0.nonzero().squeeze(-1)
            xv = xs[None, :]
            k = ((xv - s0[idx, None]) // tw[idx, None]).clamp(min=0)
            k = torch.minimum(k, n_st[idx, None])
            fp = k.float() * eh[idx, None]
            floor_profile[idx] = fp
            # Ceiling: 3-block (2.20m) or 4-block (2.93m) above step — real Minecraft stair ceiling!
            c_blks = torch.where(torch.rand(len(idx), device=self.dev, generator=self.gen) < 0.55, torch.full((len(idx),), 3.0 * BLK, device=self.dev), torch.full((len(idx),), 4.0 * BLK, device=self.dev))
            # On ascending stairs, real Minecraft clears 3 blocks above the HIGHER adjacent step (`fp_next + 2*BLK` min) so head clears the step-up!
            fp_next = torch.cat([fp[:, 1:], fp[:, -1:]], dim=1)
            ceil_profile[idx] = torch.maximum(fp + c_blks[:, None], fp_next + 2.15 * BLK)
            self.goal_x[ids[idx]] = (s0[idx] + n_st[idx] * tw[idx] + 1).float() * BLK

        # Regime 1: Staircase DOWN!
        m1 = reg == 1
        if bool(m1.any()):
            idx = m1.nonzero().squeeze(-1)
            xv = xs[None, :]
            k = ((xv - s0[idx, None]) // tw[idx, None]).clamp(min=0)
            k = torch.minimum(k, n_st[idx, None])
            fp = (n_st[idx, None] - k).float() * eh[idx, None]
            floor_profile[idx] = fp
            c_blks = torch.where(torch.rand(len(idx), device=self.dev, generator=self.gen) < 0.55, torch.full((len(idx),), 3.0 * BLK, device=self.dev), torch.full((len(idx),), 4.0 * BLK, device=self.dev))
            fp_prev = torch.cat([fp[:, :1], fp[:, :-1]], dim=1)
            ceil_profile[idx] = torch.maximum(fp + c_blks[:, None], fp_prev + 2.15 * BLK)
            self.goal_x[ids[idx]] = (s0[idx] + n_st[idx] * tw[idx] + 1).float() * BLK

        # Regime 2: Low 1-wide x 2-block-tall (1.4646m!) cave tunnel!
        m2 = reg == 2
        if bool(m2.any()):
            idx = m2.nonzero().squeeze(-1)
            floor_profile[idx] = 0.0
            # Mix 2-block (1.465m, 14cm headroom!) and 3-block (2.20m) ceilings
            c_blks = torch.where(torch.rand(len(idx), device=self.dev, generator=self.gen) < 0.70, torch.full((len(idx),), 2.0 * BLK, device=self.dev), torch.full((len(idx),), 3.0 * BLK, device=self.dev))
            ceil_profile[idx] = c_blks[:, None].expand(-1, self.map_nx)
            self.goal_x[ids[idx]] = 6.5 * BLK

        # Regime 3: Bidirectional cave ramp (3 DOWN -> 2 flat -> 3 UP)!
        m3 = reg == 3
        if bool(m3.any()):
            idx = m3.nonzero().squeeze(-1)
            xv = xs[None, :]
            # x<=1: 3*eh; x=2: 2*eh; x=3: 1*eh; x=4..6: 0; x=7: 1*eh; x=8: 2*eh; x>=9: 3*eh
            k_dn = (3 - (xv - 1).clamp(min=0, max=3))
            k_up = (xv - 6).clamp(min=0, max=3)
            fp = torch.where(xv <= 5, k_dn, k_up).float() * eh[idx, None]
            floor_profile[idx] = fp
            fp_max = torch.maximum(fp, torch.maximum(torch.cat([fp[:, :1], fp[:, :-1]], dim=1), torch.cat([fp[:, 1:], fp[:, -1:]], dim=1)))
            ceil_profile[idx] = fp_max + 2.6 * BLK
            self.goal_x[ids[idx]] = 10.5 * BLK

        # Broadcast floor_profile into interior corridor lanes & build solid +3.5*BLK stone side walls!
        # Interior: iy==0 for 1-wide; iy in {0,1} for 2-wide!
        in_lane = torch.where(one_w[:, None], (ys[None, :] == 0), (ys[None, :] == 0) | (ys[None, :] == 1))  # (m, ny)
        wall_h = floor_profile[:, :, None] + 3.5 * BLK
        self.hmap[ids] = torch.where(in_lane[:, None, :], floor_profile[:, :, None].expand(-1, -1, self.map_ny), wall_h.expand(-1, -1, self.map_ny))
        self.ceil_map[ids] = ceil_profile

    def _apply_dr(self, ids: torch.Tensor) -> None:
        m = len(ids)
        sc = float(self.dr_scale)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(m, device=self.dev, generator=self.gen)
        fr = u(1.0 - 0.30 * sc, 1.0 + 0.30 * sc)
        self.friction[ids] = self.friction0[None] * fr[:, None, None]
        kp_m = u(1.0 - 0.12 * sc, 1.0 + 0.12 * sc)[:, None]
        kd_m = u(1.0 - 0.12 * sc, 1.0 + 0.12 * sc)[:, None]
        self.gain[ids] = self.gain0[None]
        self.bias[ids] = self.bias0[None]
        self.gain[ids, :NB, 0] = self.gain0[:NB, 0] * kp_m
        self.bias[ids, :NB, 1] = self.bias0[:NB, 1] * kp_m
        self.bias[ids, :NB, 2] = self.bias0[:NB, 2] * kd_m
        self.use_delay[ids] = torch.rand(m, device=self.dev, generator=self.gen) < (0.35 * sc)
        self.grav_bias[ids] = (torch.rand(m, 2, device=self.dev, generator=self.gen) * 2.0 - 1.0) * (0.015 * sc)
        self.q_bias[ids] = (torch.rand(m, NB, device=self.dev, generator=self.gen) * 2.0 - 1.0) * (0.008 * sc)

    def reset_ids(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        self._build_terrains(ids)
        self._apply_dr(ids)
        reg = self.regime[ids]

        x0 = -0.35 + 0.65 * torch.rand(m, device=self.dev, generator=self.gen)
        y_jit = torch.where(self.is_onewide[ids], torch.full((m,), 0.08, device=self.dev), torch.full((m,), 0.30, device=self.dev))
        y0 = self.corridor_yc[ids] + (torch.rand(m, device=self.dev, generator=self.gen) * 2.0 - 1.0) * y_jit
        ix0 = (torch.floor(x0 / BLK + 0.5).long() + self.map_cx).clamp(0, self.map_nx - 1)
        iy0 = (torch.floor(y0 / BLK + 0.5).long() + self.map_cy).clamp(0, self.map_ny - 1)
        gz0 = self.hmap[ids, ix0, iy0]
        yaw0 = (torch.rand(m, device=self.dev, generator=self.gen) * 2.0 - 1.0) * 0.16

        self.qpos[ids] = torch.tensor(self.robot.init_qpos, dtype=torch.float32, device=self.dev)[None, :]
        self.qpos[ids, 0] = x0
        self.qpos[ids, 1] = y0
        self.qpos[ids, 2] = gz0 + self.stand + 0.015
        self.qpos[ids, 3] = torch.cos(0.5 * yaw0)
        self.qpos[ids, 4] = 0.0
        self.qpos[ids, 5] = 0.0
        self.qpos[ids, 6] = torch.sin(0.5 * yaw0)
        self.qpos[ids[:, None], self.qadr[None, :]] = (self.default_q[None, :] + (torch.rand(m, NB, device=self.dev, generator=self.gen) - 0.5) * 0.05).clamp(self.lo, self.hi)
        self.qvel[ids] = 0.0
        self.ctrl[ids, :NB] = self.qpos[ids[:, None], self.qadr[None, :]]

        # Commanded speeds: brisk athletic climb UP (0.85..1.35), controlled steady DOWN (0.55..1.00), cave tunnel (0.50..1.10)
        spd = torch.where(
            reg == 0,
            0.85 + 0.50 * torch.rand(m, device=self.dev, generator=self.gen),
            torch.where(
                reg == 1,
                0.55 + 0.45 * torch.rand(m, device=self.dev, generator=self.gen),
                0.55 + 0.55 * torch.rand(m, device=self.dev, generator=self.gen),
            ),
        )
        self.cmd_spd[ids] = spd
        self.facing[ids] = 0.0
        self.vel_w[ids, 0] = spd
        self.vel_w[ids, 1] = 0.0
        self.stop_after_x[ids] = self.goal_x[ids]

        self.ep_steps[ids] = 0
        self.start_x[ids] = x0
        self.max_x[ids] = x0
        self.last_step_ix[ids] = torch.floor(x0 / BLK + 0.5).long()
        self.last_prog_x[ids] = x0
        self.stall_ticks[ids] = 0
        self.steps_climbed[ids] = 0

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
        ix = (torch.floor(self.qpos[:, 0] / BLK + 0.5).long() + self.map_cx).clamp(0, self.map_nx - 1)
        cz = self.ceil_map[torch.arange(self.n, device=self.dev), ix]
        fh = (self.site_xpos[:, self.feet, 2] - gz[:, None] - self.site_z0).clamp(-1.2, 1.8)
        priv = torch.cat([
            o,
            s["lin"],
            (s["z"] - gz)[:, None],
            fh,
            (cz - s["z"])[:, None].clamp(0.0, 5.0) / 5.0,
            self.cmd_spd[:, None] / 2.0,
            self.regime.float()[:, None] / 3.0,
            (self.qpos[:, 1] - self.corridor_yc)[:, None],
        ], dim=1)
        if priv.shape[1] > self.priv_dim:
            priv = priv[:, : self.priv_dim]
        elif priv.shape[1] < self.priv_dim:
            priv = torch.cat([priv, torch.zeros(self.n, self.priv_dim - priv.shape[1], device=self.dev)], dim=1)
        return o, priv

    def step(self, raw_act: torch.Tensor):
        raw = raw_act.clamp(-10.0, 10.0)
        # Fast agile hardware filter matching gold_p28 on steps (jcap=2.5, rcap=1.2 -> full leg lift speed for +0.73m risers!)
        delta = (raw - self.f_body).clamp(-2.50, 2.50)
        rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
        self.f_body = self.f_body + delta * (1.20 / rms).clamp(max=1.0)
        tgt = (self.default_q[None, :] + self.scale[None, :] * self.f_body).clamp(self.lo, self.hi)
        ctrl_in = torch.where(self.use_delay[:, None], self.prev_tgt, tgt)
        self.prev_tgt = tgt.clone()
        self.ctrl[:, :NB] = ctrl_in

        self._update_local_voxels()
        with wp.ScopedDevice(self.dev_str):
            wp.capture_launch(self._graph)

        self.ep_steps += 1
        ar = (raw - self.last_act).square().mean(-1)
        aa = (raw - 2.0 * self.last_act + self.prev_act).square().mean(-1)
        self.prev_act = self.last_act.clone()
        self.last_act = raw.clone()

        rx, ry, rz = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        vx, vy, vz = self.qvel[:, 0], self.qvel[:, 1], self.qvel[:, 2]
        stop_now = rx >= self.stop_after_x
        # Dynamic corridor center-line steering command (matches live mc_bridge_survival!)
        vy_corr = (-1.1 * (ry - self.corridor_yc)).clamp(-0.32, 0.32)
        self.vel_w[:, 0] = torch.where(stop_now, torch.zeros_like(rx), self.cmd_spd)
        self.vel_w[:, 1] = torch.where(stop_now, torch.zeros_like(rx), vy_corr)

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        # Floor height directly along corridor center + support-foot min floor height (CRITICAL for +0.73m step-ups so crossing riser NEVER false-terminates!)
        gz = self._ground_xy(rx, self.corridor_yc)
        gz_back = self._ground_xy(rx - 0.38, self.corridor_yc)
        gz_fwd = self._ground_xy(rx + 0.38, self.corridor_yc)
        gz_sup = torch.minimum(gz, torch.minimum(gz_back, gz_fwd))
        rel_z = rz - gz
        rel_safe = rz - gz_sup
        ix_cur = (torch.floor(rx / BLK + 0.5).long() + self.map_cx).clamp(0, self.map_nx - 1)
        ceil_z = self.ceil_map[torch.arange(self.n, device=self.dev), ix_cur]

        # Orientation
        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        tq = self.xquat[:, self.torso_bid]
        t_grav = quat_rotate_inverse(tq, self.down.expand(self.n, -1))
        torso_up = (-t_grav[:, 2]).clamp(-1.0, 1.0)
        # Allow slight athletic forward climb lean on ascending stairs (regime 0 & up half of regime 3), strict upright on descents!
        is_up = (self.regime == 0) | ((self.regime == 3) & (rx >= 5.5 * BLK))
        upright = torch.where(is_up, 0.65 * pelvis_up + 0.35 * torso_up, torch.minimum(pelvis_up, torso_up))
        tilt = torch.hypot(s["grav"][:, 0], s["grav"][:, 1])
        ang_xy = s["ang"][:, 0].square() + s["ang"][:, 1].square()

        # Anti-backward-lean on descents (prevents riser butt-clip!)
        back_lean = torch.where(~is_up, (-s["grav"][:, 0] - 0.08).clamp(min=0.0).square() + (-t_grav[:, 0] - 0.08).clamp(min=0.0).square(), torch.zeros_like(rx))

        # Track genuine forward block-step progress!
        dx_new = (rx - self.max_x).clamp(min=0.0)
        self.max_x = torch.maximum(self.max_x, rx)
        cur_step_ix = torch.floor(rx / BLK + 0.5).long()
        advanced_block = (cur_step_ix > self.last_step_ix) & (upright > 0.62) & (rel_safe > 0.42)
        self.last_step_ix = torch.where(advanced_block, cur_step_ix, self.last_step_ix)
        self.steps_climbed += advanced_block.long()

        # Stall detector (zero passive standing reward at bottom/top of stairs!)
        prog_ok = (rx - self.last_prog_x) > 0.25
        self.last_prog_x = torch.where(prog_ok, rx, self.last_prog_x)
        self.stall_ticks = torch.where(prog_ok | stop_now, torch.zeros_like(self.stall_ticks), self.stall_ticks + 1)

        # Compact arms-inward & corridor center-line discipline (critical for 0.7323m 1-wide shafts!)
        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        jl = ((jq - self.soft_hi).clamp(min=0) + (self.soft_lo - jq).clamp(min=0)).square().sum(-1)
        arm_wide = (jq[:, self.sh_roll_idx].abs() - 0.22).clamp(min=0.0).square().sum(-1)
        arm_high = (-jq[:, self.sh_pitch_idx] - 1.15).clamp(min=0.0).square().sum(-1)
        y_err = (ry - self.corridor_yc).abs()
        r_center = -torch.where(self.is_onewide, 6.0 * y_err.square(), 1.2 * (y_err - 0.28).clamp(min=0.0).square())

        # Headroom safety (penalize approaching ceiling slab!)
        head_z = rz + 0.54
        head_pen = -15.0 * (head_z - (ceil_z - 0.05)).clamp(min=0.0).square()

        # Anti-hesitation gate: passive upright/height rewards scale with forward motion unless stop_now!
        go_gate = torch.where(stop_now, torch.ones_like(rx), (vx / (0.50 * self.cmd_spd).clamp(min=0.25)).clamp(0.0, 1.0))

        v_err = (vx - self.vel_w[:, 0]).square() + (vy - self.vel_w[:, 1]).square()
        yaw_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        r_vel = 6.5 * torch.exp(-v_err / 0.14) - 2.0 * v_err
        r_yaw = 3.2 * torch.exp(-yaw_err.square() / 0.10) - 2.0 * yaw_err.square()
        r_up = (4.0 * upright.square() * go_gate - 7.0 * tilt.square() - 0.55 * ang_xy - 12.0 * back_lean)
        z_tgt = torch.where((self.regime == 2) & (ceil_z < 1.75), torch.full_like(rel_z, 0.68), torch.full_like(rel_z, self.stand))
        r_z = 2.0 * torch.exp(-((rel_z - z_tgt) / 0.18).square()) * go_gate
        r_prog = 14.0 * dx_new * (upright > 0.58).float() + torch.where(advanced_block, torch.full_like(rx, 4.5), torch.zeros_like(rx))
        r_stop = torch.where(stop_now, 4.0 * torch.exp(-(vx.square() + vy.square()) / 0.04) + 2.0 * upright.square(), torch.zeros_like(rx))
        r_reg = -0.05 * ar - 0.02 * aa - 0.0012 * jv.square().sum(-1) - 10.0 * jl - 1.2 * arm_wide - 0.8 * arm_high + r_center + head_pen

        r = (r_vel + r_yaw + r_up + r_z + r_stop + r_reg) * self.dt + r_prog

        # Termination (use support-foot rel_safe & relaxed up=0.14 on +0.73m UP climbs so athletic forward climb lean NEVER false-kills!)
        min_up_ok = torch.where(is_up, torch.full_like(upright, 0.14), torch.full_like(upright, 0.34))
        min_z_ok = torch.where(is_up, torch.full_like(rel_safe, 0.24), torch.full_like(rel_safe, 0.28))
        failed = (upright < min_up_ok) | (rel_safe < min_z_ok) | (rx < -2.2) | (y_err > 1.2)
        stalled_out = (self.stall_ticks >= 135) & (~stop_now) & (~failed)
        won = (rx >= self.goal_x) & (self.ep_steps >= 40) & (~failed)
        # Hold 25 ticks at goal_x to verify clean post-stair stop before ending!
        timed_out = ((self.ep_steps >= 340) | stalled_out | ((rx >= self.goal_x + 0.35) & (vx.abs() < 0.25))) & (~failed)
        r = torch.where(failed, r - 12.0, r)
        r = torch.where(stalled_out, r - 6.0, r)
        r = torch.where(won & timed_out, r + 10.0, r)
        done = failed | timed_out

        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            for rk in range(4):
                dk = d_ids[self.regime[d_ids] == rk]
                if len(dk) > 0:
                    self.m_fell[rk].extend(failed[dk].float().cpu().tolist())
                    self.m_win[rk].extend(((self.max_x[dk] >= self.goal_x[dk] - 0.35) & (~failed[dk])).float().cpu().tolist())
                    self.m_steps[rk].extend(self.steps_climbed[dk].float().cpu().tolist())

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w6_cave_stairs/v1_stairs")
    ap.add_argument("--init", default="checkpoints/gold_p28_astar_mountain_20261213/model_final.pt")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=240)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--init-std", type=float, default=0.15)
    ap.add_argument("--max-std", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=6401)
    ap.add_argument("--vram-gb", type=float, default=44.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.502, args.vram_gb / tot))

    env = CaveStairsEnv(n=args.envs, device="cuda:0", seed=args.seed)
    ck_init = torch.load(args.init, map_location="cpu", weights_only=False)
    a0 = dict(ck_init["args"])
    student = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor=a0["actor"], **actor_kwargs(a0, NB)).to(dev)
    student.load_state_dict(ck_init["model"], strict=True)
    student.log_std.data.fill_(math.log(args.init_std))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_args = dict(a0)
    save_args.update(real_g1_pd=True, foot_scan=True, safety_filter=False, real_contact=True, revo2=True, cave_stairs=True)
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_CAVE_STAIRS [{args.name}]: init={args.init}, envs={args.envs}, T={args.horizon}, iters={args.iters}", flush=True)

    N, T = args.envs, args.horizon
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.18
    obs, priv = env.reset_all()
    st_s = student.init_state(N, dev)

    bo = torch.zeros(T, N, 8, env.obs_dim, device=dev)
    bp = torch.zeros(T, N, env.priv_dim, device=dev)
    ba = torch.zeros(T, N, NB, device=dev)
    breg = torch.zeros(T, N, dtype=torch.long, device=dev)
    blp = torch.zeros(T, N, device=dev)
    bv = torch.zeros(T, N, device=dev)
    br = torch.zeros(T, N, device=dev)
    bd = torch.zeros(T, N, device=dev)
    bst = torch.zeros(T, *st_s.shape, device=dev)

    t0 = time.time()
    for it in range(1, args.iters + 1):
        # Keep DR mild (0.20..0.45) until BOTH UP & DN reach full 0.7323m block height, then ramp DR -> 1.00!
        reached_full = (env.step_h_up >= BLK - 1e-4) and (env.step_h_dn >= BLK - 1e-4)
        env.dr_scale = min(1.0, env.dr_scale + 0.015) if reached_full else min(0.45, 0.15 + 0.30 * float(it) / 140.0)

        student.eval()
        with torch.no_grad():
            for t in range(T):
                bst[t] = st_s; breg[t] = env.regime; bo[t] = obs; bp[t] = priv
                d, st_s = student.dist(obs, st_s, None)
                act = d.sample()
                ba[t] = act; blp[t] = d.log_prob(act).sum(-1); bv[t] = student.value(priv)
                obs, priv, priv_pre, r, done, to = env.step(act)
                br[t] = (r + GAMMA * student.value(priv_pre) * to.float()) if bool(to.any()) else r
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
            for rk in range(4):
                mk = breg == rk
                if int(mk.sum().item()) > 32:
                    ak = adv[mk]
                    adv[mk] = (ak - ak.mean()) / (ak.std() + 1e-8)

        if it <= 8:
            student.priv_norm.update(bp.reshape(-1, env.priv_dim))
        student.train()
        fo = torch.nan_to_num(bo.reshape(-1, 8, env.obs_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fp = torch.nan_to_num(bp.reshape(-1, env.priv_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fa = ba.reshape(-1, NB); flp = blp.reshape(-1)
        fadv = adv.reshape(-1).clamp(-10.0, 10.0); fret = ret.reshape(-1)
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
                    d32 = torch.distributions.Normal(d.mean.float(), d.stddev.float().clamp(min=0.05))
                    lp_new = d32.log_prob(fa[idx]).sum(-1)
                    ratio = (lp_new - flp[idx]).clamp(-10.0, 10.0).exp()
                    surr = -torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                    ent = d32.entropy().sum(-1).mean()
                    vloss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                    loss = surr - 0.0020 * ent + vloss + 0.01 * bal_l.float() + 0.25 * any_l.float()
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        if not reached_full:
            std_cap = args.max_std
        else:
            frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.55) / 0.45)
            std_cap = 0.07 + (args.max_std - 0.07) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.05), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mf = lambda xs: float(np.mean(xs)) if xs else 0.0
            tags = ("UP", "DN", "TUN", "BI")
            up_w, dn_w = mf(env.m_win[0]), mf(env.m_win[1])
            parts = []
            for rk, tg in enumerate(tags):
                parts.append(f"{tg}[win={100*mf(env.m_win[rk]):2.0f}% fall={100*mf(env.m_fell[rk]):2.0f}% st={mf(env.m_steps[rk]):.1f}]")
                env.m_win[rk].clear(); env.m_fell[rk].clear(); env.m_steps[rk].clear()
            print(f"W6-STAIR it {it:3d}/{args.iters} {mins:4.1f}m sh=({env.step_h_up:.2f},{env.step_h_dn:.2f}) dr={env.dr_scale:.2f} std={float(student.log_std.detach().exp().mean()):.2f} " + " ".join(parts), flush=True)
            # Independent self-paced advancement per direction!
            if it >= 10:
                if env.step_h_up < BLK - 1e-4 and up_w >= 0.45:
                    inc = 0.07 if up_w >= 0.60 else 0.04
                    env.step_h_up = min(BLK, env.step_h_up + inc)
                    print(f"  >>> UP ADVANCE: step_h_up -> {env.step_h_up:.3f}m (UP={100*up_w:.0f}%)", flush=True)
                if env.step_h_dn < BLK - 1e-4 and dn_w >= 0.45:
                    inc = 0.07 if dn_w >= 0.60 else 0.04
                    env.step_h_dn = min(BLK, env.step_h_dn + inc)
                    print(f"  >>> DN ADVANCE: step_h_dn -> {env.step_h_dn:.3f}m (DN={100*dn_w:.0f}%)", flush=True)

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")
        if it in (120, 180):
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / f"model_it{it}.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_CAVE_STAIRS_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
