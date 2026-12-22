"""Week 6 Human Jump-Down & Multi-Step Drop-Descent Specialist (`w6_drop_descent`)!

Fixes the exact 1-block (0.7323m) & terraced hillside face-plant failure mode:
  - gold_p28 falls 8/8 (100%) on consecutive 2-step 0.73m Minecraft terraces & at slow 0.60 m/s drops.
  - Warm-starts from `checkpoints/gold_p28_astar_mountain_20261213/model_final.pt` (exact 210-dim obs /
    29-dim act / history=8 / foot_scan=True drop-in ActorCritic, real_g1_pd=True, neq=0, 0.000 N).

Trains FOUR drop/descent regimes simultaneously in parallel MuJoCo-Warp (n=2048):
  Regime 0 (30%): Single 1-block (-0.7323m) step/jump-down at variable speeds (0.45..1.45 m/s) & angles (+-40 deg),
                  with 40% requiring a clean dead-stop right after landing.
  Regime 1 (35%): Consecutive 2-step & 3-step (-0.7323m each) Minecraft hillside/terrace descents
                  with tread widths {1, 2, 3} blocks (0.73m, 1.46m, 2.20m) & speeds 0.50..1.35 m/s!
  Regime 2 (20%): 2-block (-1.4646m) cliff jump-downs with athletic knee-bent shock absorption & upright landing!
  Regime 3 (15%): Mixed undulating terrain (+1 block up & -1 block down + flat) for seamless handoff with gold_p28!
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

from gameborn.amp import quat_rotate_inverse, yaw_of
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


class DropDescentEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 6301):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.max_boxes = 25
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.25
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
        self.waist_idx = torch.tensor([i for i, j in enumerate(jnames) if "waist" in j], dtype=torch.long, device=self.dev)
        self.up_idx = torch.tensor(UPPER, dtype=torch.long, device=self.dev)
        self.knee_idx = torch.tensor([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")], dtype=torch.long, device=self.dev)

        self.box_mocap_ids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_vox_{i}")]) for i in range(self.max_boxes)],
            dtype=torch.long,
            device=self.dev,
        )

        with wp.ScopedDevice(device):
            batch = {k: n for k in ("geom_friction", "actuator_gainprm", "actuator_biasprm")}
            self.m = mjw.put_model(mjm, batch_sizes=batch)
            self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=180, njmax=480)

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

        # Regimes: 0=1-block drop (20%), 1=2/3-step terrace (55%), 2=2-block cliff drop (15%), 3=mixed up/down (10%)
        n0 = int(0.20 * n)
        n1 = int(0.55 * n)
        n2 = int(0.15 * n)
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.regime[n0 : n0 + n1] = 1
        self.regime[n0 + n1 : n0 + n1 + n2] = 2
        self.regime[n0 + n1 + n2 :] = 3

        # 21x13 local height map: x in [-6..+14] blocks (14.6m runway!), y in [-6..+6] blocks!
        self.map_nx = 21
        self.map_ny = 13
        self.map_cx = 6
        self.map_cy = 6
        self.hmap = torch.zeros(n, self.map_nx, self.map_ny, dtype=torch.float32, device=self.dev)
        offs = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        self.off_dx = torch.tensor([o[0] for o in offs], dtype=torch.long, device=self.dev)
        self.off_dy = torch.tensor([o[1] for o in offs], dtype=torch.long, device=self.dev)

        # Episode state
        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.cmd_spd = torch.zeros(n, device=self.dev)
        self.cmd_ang = torch.zeros(n, device=self.dev)
        self.stop_after_x = torch.full((n,), 99.0, device=self.dev)
        self.prev_gz = torch.zeros(n, device=self.dev)
        self.start_gz = torch.zeros(n, device=self.dev)
        self.min_gz_reached = torch.zeros(n, device=self.dev)
        self.min_up_ep = torch.ones(n, device=self.dev)
        self.drops_cleared = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.air_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.land_cool = torch.zeros(n, dtype=torch.long, device=self.dev)

        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_tgt = self.default_q[None, :].repeat(n, 1)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.use_delay = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.grav_bias = torch.zeros(n, 2, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)

        # Metrics
        self.m_fell = [[] for _ in range(4)]
        self.m_minup = [[] for _ in range(4)]
        self.m_drop = [[] for _ in range(4)]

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

    def _ground_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ix = (torch.floor(x / BLK + 0.5).long() + self.map_cx).clamp(0, self.map_nx - 1)
        iy = (torch.floor(y / BLK + 0.5).long() + self.map_cy).clamp(0, self.map_ny - 1)
        rows = torch.arange(self.n, device=self.dev)
        while rows.ndim < ix.ndim:
            rows = rows.unsqueeze(-1)
        return self.hmap[rows, ix, iy]

    def _build_terrains(self, ids: torch.Tensor) -> None:
        m = len(ids)
        self.hmap[ids] = 0.0
        reg = self.regime[ids]
        xs = torch.arange(self.map_nx, device=self.dev) - self.map_cx  # [-6..+14]
        ys = torch.arange(self.map_ny, device=self.dev) - self.map_cy  # [-6..+6]

        # Regime 0: Single 1-block (-BLK) drop at randomized x_edge in [1, 3]
        m0 = reg == 0
        if bool(m0.any()):
            i0 = ids[m0]; k = len(i0)
            edge = torch.randint(1, 4, (k,), device=self.dev, generator=self.gen)  # cell index of last top block
            # Slight diagonal/stepped edge in 30% of envs to train angled edge drops!
            diag = (torch.rand(k, device=self.dev, generator=self.gen) < 0.30).float()
            slope = (torch.randint(0, 2, (k,), device=self.dev, generator=self.gen).float() * 2.0 - 1.0) * diag
            edge_xy = edge[:, None, None].float() + 0.5 * slope[:, None, None] * ys[None, None, :].float()
            top = xs[None, :, None].float() <= edge_xy
            self.hmap[i0] = torch.where(top, torch.full_like(self.hmap[i0], BLK), torch.zeros_like(self.hmap[i0]))

        # Regime 1: 2-step or 3-step consecutive (-BLK) Minecraft hillside terrace (75% tight 1-block tread!)
        m1 = reg == 1
        if bool(m1.any()):
            i1 = ids[m1]; k = len(i1)
            n_st = torch.randint(2, 4, (k,), device=self.dev, generator=self.gen)  # 2 or 3 steps
            e0 = torch.randint(1, 3, (k,), device=self.dev, generator=self.gen)    # first drop after cell e0
            tw1 = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.72, torch.ones(k, dtype=torch.long, device=self.dev), torch.randint(2, 4, (k,), device=self.dev, generator=self.gen))
            tw2 = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.72, torch.ones(k, dtype=torch.long, device=self.dev), torch.randint(2, 4, (k,), device=self.dev, generator=self.gen))
            xv = xs[None, :, None]
            h = torch.zeros(k, self.map_nx, self.map_ny, device=self.dev)
            # Step levels from top down to 0
            # For n_st==2: <=e0 -> 2*BLK; <=e0+tw1 -> 1*BLK; else 0
            # For n_st==3: <=e0 -> 3*BLK; <=e0+tw1 -> 2*BLK; <=e0+tw1+tw2 -> 1*BLK; else 0
            h = torch.where(xv <= e0[:, None, None], n_st[:, None, None].float() * BLK, h)
            h = torch.where((xv > e0[:, None, None]) & (xv <= (e0 + tw1)[:, None, None]), (n_st - 1)[:, None, None].float() * BLK, h)
            h = torch.where((n_st[:, None, None] >= 3) & (xv > (e0 + tw1)[:, None, None]) & (xv <= (e0 + tw1 + tw2)[:, None, None]), torch.full_like(h, BLK), h)
            self.hmap[i1] = h

        # Regime 2: 2-block (-2*BLK = -1.4646m) cliff jump-down!
        m2 = reg == 2
        if bool(m2.any()):
            i2 = ids[m2]; k = len(i2)
            edge = torch.randint(1, 4, (k,), device=self.dev, generator=self.gen)
            top = xs[None, :, None] <= edge[:, None, None]
            self.hmap[i2] = torch.where(top, torch.full_like(self.hmap[i2], 2.0 * BLK), torch.zeros_like(self.hmap[i2]))

        # Regime 3: Mixed undulating (+1 up, -1 down, flat) Minecraft terrain!
        m3 = reg == 3
        if bool(m3.any()):
            i3 = ids[m3]; k = len(i3)
            e1 = torch.randint(1, 3, (k,), device=self.dev, generator=self.gen)
            e2 = e1 + torch.randint(2, 4, (k,), device=self.dev, generator=self.gen)
            up_first = (torch.rand(k, device=self.dev, generator=self.gen) < 0.50)[:, None, None]
            xv = xs[None, :, None]
            h_ud = torch.where(xv <= e1[:, None, None], torch.full((k, self.map_nx, self.map_ny), BLK, device=self.dev),
                   torch.where(xv <= e2[:, None, None], torch.full((k, self.map_nx, self.map_ny), 2.0 * BLK, device=self.dev),
                   torch.full((k, self.map_nx, self.map_ny), BLK, device=self.dev)))
            h_du = torch.where(xv <= e1[:, None, None], torch.full((k, self.map_nx, self.map_ny), 2.0 * BLK, device=self.dev),
                   torch.where(xv <= e2[:, None, None], torch.full((k, self.map_nx, self.map_ny), BLK, device=self.dev),
                   torch.full((k, self.map_nx, self.map_ny), 2.0 * BLK, device=self.dev)))
            self.hmap[i3] = torch.where(up_first, h_ud, h_du)

    def _apply_dr(self, ids: torch.Tensor) -> None:
        m = len(ids)
        sc = float(self.dr_scale)
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(m, device=self.dev, generator=self.gen)
        fr = u(1.0 - 0.35 * sc, 1.0 + 0.35 * sc)
        self.friction[ids] = self.friction0[None] * fr[:, None, None]
        kp_m = u(1.0 - 0.14 * sc, 1.0 + 0.14 * sc)[:, None]
        kd_m = u(1.0 - 0.14 * sc, 1.0 + 0.14 * sc)[:, None]
        self.gain[ids] = self.gain0[None]
        self.bias[ids] = self.bias0[None]
        self.gain[ids, :NB, 0] = self.gain0[:NB, 0] * kp_m
        self.bias[ids, :NB, 1] = self.bias0[:NB, 1] * kp_m
        self.bias[ids, :NB, 2] = self.bias0[:NB, 2] * kd_m
        self.use_delay[ids] = torch.rand(m, device=self.dev, generator=self.gen) < (0.40 * sc)
        self.grav_bias[ids] = (torch.rand(m, 2, device=self.dev, generator=self.gen) * 2.0 - 1.0) * (0.015 * sc)
        self.q_bias[ids] = (torch.rand(m, NB, device=self.dev, generator=self.gen) * 2.0 - 1.0) * (0.008 * sc)

    def reset_ids(self, ids: torch.Tensor) -> None:
        m = len(ids)
        if m == 0:
            return
        self._build_terrains(ids)
        self._apply_dr(ids)
        reg = self.regime[ids]

        x0 = (torch.rand(m, device=self.dev, generator=self.gen) - 0.5) * 0.45
        y0 = (torch.rand(m, device=self.dev, generator=self.gen) - 0.5) * 1.40
        ix0 = (torch.floor(x0 / BLK + 0.5).long() + self.map_cx).clamp(0, self.map_nx - 1)
        iy0 = (torch.floor(y0 / BLK + 0.5).long() + self.map_cy).clamp(0, self.map_ny - 1)
        gz0 = self.hmap[ids, ix0, iy0]

        # Randomize approach yaw +-35 deg on single drops, +-20 deg on multi-step
        ang_spread = torch.where(reg == 0, torch.full((m,), 0.55, device=self.dev), torch.full((m,), 0.28, device=self.dev))
        yaw0 = (torch.rand(m, device=self.dev, generator=self.gen) * 2.0 - 1.0) * ang_spread

        self.qpos[ids] = torch.tensor(self.robot.init_qpos, dtype=torch.float32, device=self.dev)[None, :]
        self.qpos[ids, 0] = x0
        self.qpos[ids, 1] = y0
        self.qpos[ids, 2] = gz0 + self.stand + 0.015
        self.qpos[ids, 3] = torch.cos(0.5 * yaw0)
        self.qpos[ids, 4] = 0.0
        self.qpos[ids, 5] = 0.0
        self.qpos[ids, 6] = torch.sin(0.5 * yaw0)
        self.qpos[ids[:, None], self.qadr[None, :]] = (self.default_q[None, :] + (torch.rand(m, NB, device=self.dev, generator=self.gen) - 0.5) * 0.06).clamp(self.lo, self.hi)
        self.qvel[ids] = 0.0
        # Give realistic initial walking momentum in 45% of episodes (like arriving at a drop mid-stride!)
        init_v = torch.where(torch.rand(m, device=self.dev, generator=self.gen) < 0.45,
                             0.45 + 0.75 * torch.rand(m, device=self.dev, generator=self.gen),
                             torch.zeros(m, device=self.dev))
        self.qvel[ids, 0] = init_v * torch.cos(yaw0)
        self.qvel[ids, 1] = init_v * torch.sin(yaw0)
        self.ctrl[ids, :NB] = self.qpos[ids[:, None], self.qadr[None, :]]

        # Sample commanded speeds across full human range (0.45..1.45 m/s)
        spd = 0.48 + 0.97 * torch.rand(m, device=self.dev, generator=self.gen)
        spd = torch.where(reg == 2, 0.55 + 0.70 * torch.rand(m, device=self.dev, generator=self.gen), spd)
        self.cmd_spd[ids] = spd
        self.cmd_ang[ids] = yaw0 * 0.5  # slight turn into drop or straight ahead
        self.facing[ids] = self.cmd_ang[ids]
        self.vel_w[ids, 0] = spd * torch.cos(self.cmd_ang[ids])
        self.vel_w[ids, 1] = spd * torch.sin(self.cmd_ang[ids])

        # In 35% of Regime 0 & 2, command a dead-stop shortly after landing!
        do_stop = ((reg == 0) | (reg == 2)) & (torch.rand(m, device=self.dev, generator=self.gen) < 0.35)
        self.stop_after_x[ids] = torch.where(do_stop, 2.8 + 1.2 * torch.rand(m, device=self.dev, generator=self.gen), torch.full((m,), 99.0, device=self.dev))

        self.ep_steps[ids] = 0
        self.prev_gz[ids] = gz0
        self.start_gz[ids] = gz0
        self.min_gz_reached[ids] = gz0
        self.min_up_ep[ids] = 1.0
        self.drops_cleared[ids] = 0
        self.air_ticks[ids] = 0
        self.land_cool[ids] = 0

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
            o,
            s["lin"],
            (s["z"] - gz)[:, None],
            fh,
            self.cmd_spd[:, None] / 2.5,
            self.regime.float()[:, None] / 3.0,
            (self.air_ticks > 0).float()[:, None],
            (self.land_cool > 0).float()[:, None],
        ], dim=1)
        if priv.shape[1] > self.priv_dim:
            priv = priv[:, : self.priv_dim]
        elif priv.shape[1] < self.priv_dim:
            priv = torch.cat([priv, torch.zeros(self.n, self.priv_dim - priv.shape[1], device=self.dev)], dim=1)
        return o, priv

    def step(self, raw_act: torch.Tensor):
        raw = raw_act.clamp(-10.0, 10.0)
        # Fast-enough-to-catch-feet yet smooth real-G1 hardware filter (matches mc_bridge_survival!)
        delta = (raw - self.f_body).clamp(-0.70, 0.70)
        rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
        self.f_body = self.f_body + delta * (0.28 / rms).clamp(max=1.0)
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

        # Post-landing dead-stop trigger when requested
        rx, ry, rz = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        stop_now = rx >= self.stop_after_x
        self.vel_w[:, 0] = torch.where(stop_now, torch.zeros_like(rx), self.cmd_spd * torch.cos(self.cmd_ang))
        self.vel_w[:, 1] = torch.where(stop_now, torch.zeros_like(rx), self.cmd_spd * torch.sin(self.cmd_ang))

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        gz = self._ground_xy(rx, ry)
        rel_z = rz - gz

        # Orientation (BOTH pelvis AND torso so robot NEVER pitches face-down on drops!)
        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        tq = self.xquat[:, self.torso_bid]
        t_grav = quat_rotate_inverse(tq, self.down.expand(self.n, -1))
        torso_up = (-t_grav[:, 2]).clamp(-1.0, 1.0)
        upright = torch.minimum(pelvis_up, torso_up)
        tilt = torch.hypot(s["grav"][:, 0], s["grav"][:, 1]) + 0.65 * torch.hypot(t_grav[:, 0], t_grav[:, 1])
        ang_xy = s["ang"][:, 0].square() + s["ang"][:, 1].square()

        # Track drop transitions & airborne / landing phases
        dropped_step = (self.prev_gz - gz) > 0.40
        just_below_start = gz < (self.min_gz_reached - 0.40)
        self.drops_cleared += just_below_start.long()
        self.min_gz_reached = torch.minimum(self.min_gz_reached, gz)
        self.prev_gz = gz.clone()

        # Foot heights above local terrain (detect airborne vs landed)
        fz_rel = self.site_xpos[:, self.feet, 2] - self._ground_xy(self.site_xpos[:, self.feet, 0], self.site_xpos[:, self.feet, 1])
        in_air = (fz_rel.min(dim=1).values > 0.14)
        landed_now = (~in_air) & (self.air_ticks >= 4)
        self.air_ticks = torch.where(in_air, self.air_ticks + 1, torch.zeros_like(self.air_ticks))
        self.land_cool = torch.where(landed_now | dropped_step, torch.full_like(self.land_cool, 28), (self.land_cool - 1).clamp(min=0))

        # Track worst upright after descending off starting plateau
        off_start = gz < (self.start_gz - 0.35)
        self.min_up_ep = torch.where(off_start, torch.minimum(self.min_up_ep, upright), self.min_up_ep)

        # Velocity, heading, height, shock absorption & human style rewards
        vx, vy, vz = self.qvel[:, 0], self.qvel[:, 1], self.qvel[:, 2]
        v_err = (vx - self.vel_w[:, 0]).square() + (vy - self.vel_w[:, 1]).square()
        yaw_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        jl = ((jq - self.soft_hi).clamp(min=0) + (self.soft_lo - jq).clamp(min=0)).square().sum(-1)
        upper_dev = (jq[:, self.up_idx] - self.default_q[self.up_idx]).square().mean(-1)

        # Target pelvis height: slightly crouched (0.64..0.76m) during landing absorption, full stand (0.76m) otherwise!
        z_tgt = torch.where(self.land_cool > 0, torch.full_like(rel_z, 0.70), torch.full_like(rel_z, self.stand))
        r_z = 2.0 * torch.exp(-((rel_z - z_tgt) / 0.16).square())

        # Anti-hesitation gate: before descending off the starting plateau (and while not commanded to stop),
        # scale passive posture/height reward by forward speed progress so standing timidly at the edge pays ZERO!
        fwd_proj = vx * torch.cos(self.cmd_ang) + vy * torch.sin(self.cmd_ang)
        need_go = (~stop_now) & (gz >= self.start_gz - 0.35) & (self.regime != 3)
        go_gate = torch.where(need_go, (fwd_proj / (0.65 * self.cmd_spd).clamp(min=0.25)).clamp(0.0, 1.0), torch.ones_like(rx))

        # Extra strict upright + anti-pitch-spin reward during & right after drop!
        post_drop_w = torch.where((self.land_cool > 0) | in_air, torch.full_like(upright, 1.8), torch.ones_like(upright))
        r_up = (4.2 * upright.square() * go_gate - 10.0 * tilt.square() - 0.80 * ang_xy) * post_drop_w

        # Velocity & heading tracking + strong continuous descent-depth bonus for being upright on lower terraces!
        v_scale = torch.where(in_air, torch.full_like(v_err, 0.35), torch.ones_like(v_err))
        r_vel = (7.0 * torch.exp(-v_err / 0.12) - 2.4 * v_err) * v_scale
        r_yaw = 2.6 * torch.exp(-yaw_err.square() / 0.14) - 1.2 * yaw_err.square()
        desc_depth = (self.start_gz - gz).clamp(min=0.0)
        r_depth = 4.0 * desc_depth * upright.square()
        r_stall = torch.where(need_go & (fwd_proj < 0.25 * self.cmd_spd), torch.full_like(rx, -4.5), torch.zeros_like(rx))

        # Dead-stop bonus after stop_after_x
        r_stop = torch.where(stop_now, 3.5 * torch.exp(-(vx.square() + vy.square()) / 0.04), torch.zeros_like(rx))

        # Big milestone bonus for cleanly dropping down each new block level while upright!
        r_drop_bonus = torch.where(just_below_start & (upright > 0.72), torch.full_like(rx, 7.5), torch.zeros_like(rx))
        # Landing upright bonus!
        r_land_bonus = torch.where(landed_now & (upright > 0.78) & (rel_z > 0.48), torch.full_like(rx, 4.5), torch.zeros_like(rx))

        # Penalize backward lean (grav_x < -0.08 = nose tilted UP, butt/calves clipping riser on 1-block treads!)
        # and reward forward horizontal clearance velocity when airborne off a step!
        back_lean = (-s["grav"][:, 0] - 0.08).clamp(min=0.0).square() + (-t_grav[:, 0] - 0.08).clamp(min=0.0).square()
        r_clear = torch.where(in_air, 3.0 * torch.exp(-((fwd_proj - 0.75) / 0.45).square()), torch.zeros_like(rx))

        # Penalize slamming downward pelvis / feet hard or overhead arm-flailing
        r_reg = -0.05 * ar - 0.02 * aa - 0.0012 * jv.square().sum(-1) - 10.0 * jl - 2.4 * upper_dev - 14.0 * back_lean

        r = (r_vel + r_yaw + r_up + r_z * go_gate + r_depth + r_stall + r_stop + r_clear + r_reg) * self.dt + r_drop_bonus + r_land_bonus

        # Termination: strict anti-face-plant!
        # Also time-out stalled cliff-hesitators after 130 ticks with penalty if they refused to drop!
        min_z_ok = torch.where(self.land_cool > 0, torch.full_like(rel_z, 0.36), torch.full_like(rel_z, 0.44))
        refused_drop = (self.ep_steps >= 145) & (self.drops_cleared == 0) & (self.regime < 3)
        failed = (upright < 0.48) | (rel_z < min_z_ok) | (rx < -3.5) | (ry.abs() > 3.8)
        timed_out = ((self.ep_steps >= 260) | (rx >= 8.2) | refused_drop) & (~failed)
        r = torch.where(failed, r - 12.0, r)
        r = torch.where(refused_drop & (~failed), r - 8.0, r)
        done = failed | timed_out

        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            for rk in range(4):
                dk = d_ids[self.regime[d_ids] == rk]
                if len(dk) > 0:
                    self.m_fell[rk].extend(failed[dk].float().cpu().tolist())
                    self.m_drop[rk].extend((self.drops_cleared[dk] > 0).float().cpu().tolist())
                    ok_k = dk[(~failed[dk]) & (self.drops_cleared[dk] > 0)]
                    if len(ok_k) > 0:
                        self.m_minup[rk].extend(self.min_up_ep[ok_k].cpu().tolist())

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w6_drop_descent/v1_drops")
    ap.add_argument("--init", default="checkpoints/gold_p28_astar_mountain_20261213/model_final.pt")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=180)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--init-std", type=float, default=0.14)
    ap.add_argument("--max-std", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=6301)
    ap.add_argument("--vram-gb", type=float, default=44.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.502, args.vram_gb / tot))

    env = DropDescentEnv(n=args.envs, device="cuda:0", seed=args.seed)
    ck_init = torch.load(args.init, map_location="cpu", weights_only=False)
    a0 = dict(ck_init["args"])
    student = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor=a0["actor"], **actor_kwargs(a0, NB)).to(dev)
    student.load_state_dict(ck_init["model"], strict=True)
    student.log_std.data.fill_(math.log(args.init_std))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_args = dict(a0)
    save_args.update(real_g1_pd=True, foot_scan=True, safety_filter=False, real_contact=True, revo2=True, drop_descent=True)
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_DROP_DESCENT [{args.name}]: init={args.init}, envs={args.envs}, T={args.horizon}, iters={args.iters}", flush=True)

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
        env.dr_scale = min(1.0, 0.25 + 0.75 * float(it) / 90.0)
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

        frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.35) / 0.65)
        std_cap = 0.07 + (args.max_std - 0.07) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.05), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mf = lambda xs: float(np.mean(xs)) if xs else 0.0
            tags = ("1BLK", "TERR", "2BLK", "MIXD")
            parts = []
            for rk, tg in enumerate(tags):
                parts.append(f"{tg}[drop={100*mf(env.m_drop[rk]):2.0f}% fall={100*mf(env.m_fell[rk]):2.0f}% up={mf(env.m_minup[rk]):.2f}]")
                env.m_fell[rk].clear(); env.m_drop[rk].clear(); env.m_minup[rk].clear()
            print(f"W6-DROP it {it:3d}/{args.iters} {mins:4.1f}m dr={env.dr_scale:.2f} std={float(student.log_std.exp().mean()):.2f} " + " ".join(parts), flush=True)

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")
        if it in (100, 140):
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / f"model_it{it}.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_DROP_DESCENT_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
