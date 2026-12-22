"""Week 6 Dedicated 1-Wide / 2-Wide 45-Degree Staircase UP + Low-Ceiling Cave Tunnel Specialist (`w6_stair_up_1wide`).

Warm-starts from `checkpoints/gold_w4d_ctrlsteps_v5_20261214/model_final.pt` (which ALREADY climbs 5/5 full 0.7323m
2-wide 45-deg stairs UP with zero falls!) and uses a smooth corridor wall-squeeze curriculum (`half_w: 0.7323m -> 0.36615m`,
i.e. 1.4646m 2-wide -> EXACT 0.7323m 1-wide Minecraft shaft) at FULL 0.7323m block height from iter 1!

Uses ultra-fast 14-mocap-box continuous-wall MuJoCo-Warp geometry (zero floor gaps at any corridor width, exact real 3D
walls + overhead ceiling slabs, real_g1_pd=True, model.neq == 0, 0.000 N assist, agile jcap=2.50/rcap=1.20 filter).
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


class StairUp1WideEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 6501):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.n_fl = 7       # x offsets -2..+4
        self.n_cl = 5       # x offsets -2..+2
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.20
        self.cur_half_w = 0.7323  # starts at 2-wide (1.4646m clear), squeezes smoothly -> 0.36615m (EXACT 1-wide!)
        self.obs_noise = True

        def _prep_spec(spec: mujoco.MjSpec):
            for eq in list(spec.equalities):
                spec.delete(eq)
            for i in range(self.n_fl):
                b = spec.worldbody.add_body(name=f"mc_fl_{i}", mocap=True, pos=[0, 0, -50])
                b.add_geom(
                    name=f"mc_fl_g_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.5 * BLK, 1.5 * BLK, VOX_HZ],
                    condim=3,
                    friction=[0.98, 0.005, 0.0001],
                )
            for side in ("L", "R"):
                b = spec.worldbody.add_body(name=f"mc_wl_{side}", mocap=True, pos=[0, 0, 50])
                b.add_geom(
                    name=f"mc_wl_g_{side}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[12.0, 0.5 * BLK, 8.0],
                    condim=3,
                    friction=[0.85, 0.005, 0.0001],
                )
            for i in range(self.n_cl):
                b = spec.worldbody.add_body(name=f"mc_cl_{i}", mocap=True, pos=[0, 0, 50])
                b.add_geom(
                    name=f"mc_cl_g_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.5 * BLK, 1.5 * BLK, CEIL_HZ],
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

        self.fl_mids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_fl_{i}")]) for i in range(self.n_fl)],
            dtype=torch.long, device=self.dev,
        )
        self.wl_L_mid = int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mc_wl_L")])
        self.wl_R_mid = int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "mc_wl_R")])
        self.cl_mids = torch.tensor(
            [int(mjm.body_mocapid[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, f"mc_cl_{i}")]) for i in range(self.n_cl)],
            dtype=torch.long, device=self.dev,
        )

        with wp.ScopedDevice(device):
            batch = {k: n for k in ("geom_friction", "actuator_gainprm", "actuator_biasprm")}
            self.m = mjw.put_model(mjm, batch_sizes=batch)
            self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=180, njmax=460)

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

        # 80% Walled 45-deg Staircase UP (FULL 0.7323m steps!), 20% Low 1-wide x 2-blk cave tunnel!
        n0 = int(0.80 * n)
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.regime[n0:] = 1

        self.map_nx = 24
        self.map_cx = 4
        self.floor_map = torch.zeros(n, self.map_nx, dtype=torch.float32, device=self.dev)
        self.ceil_map = torch.full((n, self.map_nx), 10.0, dtype=torch.float32, device=self.dev)
        self.ep_half_w = torch.full((n,), 0.7323, dtype=torch.float32, device=self.dev)
        self.fl_dx = torch.tensor([-2, -1, 0, 1, 2, 3, 4], dtype=torch.long, device=self.dev)
        self.cl_dx = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.long, device=self.dev)

        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.cmd_spd = torch.zeros(n, device=self.dev)
        self.goal_x = torch.full((n,), 6.0, device=self.dev)
        self.max_x = torch.zeros(n, device=self.dev)
        self.last_step_ix = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.last_prog_x = torch.zeros(n, device=self.dev)
        self.stall_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.steps_climbed = torch.zeros(n, dtype=torch.long, device=self.dev)

        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_tgt = self.default_q[None, :].repeat(n, 1)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.use_delay = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.grav_bias = torch.zeros(n, 2, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)

        self.m_win = [[], []]
        self.m_fell = [[], []]
        self.m_steps = [[], []]

    def _update_local_voxels(self, ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(self.n, device=self.dev) if ids is None else ids
        if len(rows) == 0:
            return
        # Exact integer-floor cell matching box [i*BLK, (i+1)*BLK] centered at (i+0.5)*BLK!
        cx = torch.floor(self.qpos[rows, 0] / BLK).long()
        ix = cx[:, None] + self.fl_dx[None, :]
        slots = ix % self.n_fl
        mids = self.fl_mids[slots]
        mx = (ix + self.map_cx).clamp(0, self.map_nx - 1)
        hz = self.floor_map[rows[:, None], mx]
        self.mocap_pos[rows[:, None], mids, 0] = (ix.float() + 0.5) * BLK
        self.mocap_pos[rows[:, None], mids, 1] = 0.0
        self.mocap_pos[rows[:, None], mids, 2] = hz - VOX_HZ

        # Continuous side walls at exact +/- (ep_half_w + 0.5*BLK)!
        hw = self.ep_half_w[rows]
        self.mocap_pos[rows, self.wl_L_mid, 0] = 6.0
        self.mocap_pos[rows, self.wl_L_mid, 1] = hw + 0.5 * BLK
        self.mocap_pos[rows, self.wl_L_mid, 2] = 4.0
        self.mocap_pos[rows, self.wl_R_mid, 0] = 6.0
        self.mocap_pos[rows, self.wl_R_mid, 1] = -(hw + 0.5 * BLK)
        self.mocap_pos[rows, self.wl_R_mid, 2] = 4.0

        cix = cx[:, None] + self.cl_dx[None, :]
        cslots = cix % self.n_cl
        cmids = self.cl_mids[cslots]
        cmx = (cix + self.map_cx).clamp(0, self.map_nx - 1)
        cz = self.ceil_map[rows[:, None], cmx]
        self.mocap_pos[rows[:, None], cmids, 0] = (cix.float() + 0.5) * BLK
        self.mocap_pos[rows[:, None], cmids, 1] = 0.0
        self.mocap_pos[rows[:, None], cmids, 2] = cz + CEIL_HZ

    def _ground_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ix = (torch.floor(x / BLK).long() + self.map_cx).clamp(0, self.map_nx - 1)
        rows = torch.arange(self.n, device=self.dev)
        hw = self.ep_half_w
        while rows.ndim < ix.ndim:
            rows = rows.unsqueeze(-1)
            hw = hw.unsqueeze(-1)
        fl = self.floor_map[rows, ix]
        return torch.where(y.abs() > hw, fl + 3.5 * BLK, fl)

    def _build_terrains(self, ids: torch.Tensor) -> None:
        m = len(ids)
        reg = self.regime[ids]
        xs = torch.arange(self.map_nx, device=self.dev) - self.map_cx  # [-4..+19]

        # 85% at current squeezed half_w (exact 0.36615m 1-wide!), 15% at 2-wide (0.7323m) so BOTH widths stay crisp!
        cur_hw = float(self.cur_half_w)
        hw = torch.where(
            (reg == 1) | (torch.rand(m, device=self.dev, generator=self.gen) < 0.85),
            torch.full((m,), cur_hw, device=self.dev),
            torch.full((m,), BLK, device=self.dev),
        )
        # On low cave tunnel (reg == 1), always exact 1-wide (0.36615m)!
        hw = torch.where(reg == 1, torch.full((m,), 0.5 * BLK, device=self.dev), hw)
        self.ep_half_w[ids] = hw

        fp = torch.zeros(m, self.map_nx, device=self.dev)
        cp = torch.full((m, self.map_nx), 10.0, device=self.dev)

        m0 = reg == 0
        if bool(m0.any()):
            idx = m0.nonzero().squeeze(-1)
            n_st = torch.randint(4, 7, (len(idx),), device=self.dev, generator=self.gen)  # 4..6 steps
            s0 = torch.randint(1, 3, (len(idx),), device=self.dev, generator=self.gen)    # step 1 at i=1 or i=2
            tw = torch.where(torch.rand(len(idx), device=self.dev, generator=self.gen) < 0.85,
                             torch.ones(len(idx), dtype=torch.long, device=self.dev),
                             torch.full((len(idx),), 2, dtype=torch.long, device=self.dev))
            xv = xs[None, :]
            k = ((xv - s0[:, None]) // tw[:, None]).clamp(min=0)
            k = torch.minimum(k, n_st[:, None])
            f0 = k.float() * BLK
            fp[idx] = f0
            c_blks = torch.where(torch.rand(len(idx), device=self.dev, generator=self.gen) < 0.60,
                                 torch.full((len(idx),), 3.0 * BLK, device=self.dev),
                                 torch.full((len(idx),), 4.0 * BLK, device=self.dev))
            f0_next = torch.cat([f0[:, 1:], f0[:, -1:]], dim=1)
            cp[idx] = torch.maximum(f0 + c_blks[:, None], f0_next + 2.15 * BLK)
            self.goal_x[ids[idx]] = (s0 + n_st * tw + 1).float() * BLK

        m1 = reg == 1
        if bool(m1.any()):
            idx = m1.nonzero().squeeze(-1)
            fp[idx] = 0.0
            c_blks = torch.where(torch.rand(len(idx), device=self.dev, generator=self.gen) < 0.70,
                                 torch.full((len(idx),), 2.0 * BLK, device=self.dev),
                                 torch.full((len(idx),), 3.0 * BLK, device=self.dev))
            cp[idx] = c_blks[:, None].expand(-1, self.map_nx)
            self.goal_x[ids[idx]] = 6.0 * BLK

        self.floor_map[ids] = fp
        self.ceil_map[ids] = cp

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

        x0 = -0.25 + 0.70 * torch.rand(m, device=self.dev, generator=self.gen)
        y_jit = (self.ep_half_w[ids] - 0.28).clamp(min=0.05, max=0.25)
        y0 = (torch.rand(m, device=self.dev, generator=self.gen) * 2.0 - 1.0) * y_jit
        ix0 = (torch.floor(x0 / BLK).long() + self.map_cx).clamp(0, self.map_nx - 1)
        gz0 = self.floor_map[ids, ix0]
        yaw0 = (torch.rand(m, device=self.dev, generator=self.gen) * 2.0 - 1.0) * 0.15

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

        spd = torch.where(reg == 0, 0.90 + 0.45 * torch.rand(m, device=self.dev, generator=self.gen),
                          0.60 + 0.50 * torch.rand(m, device=self.dev, generator=self.gen))
        self.cmd_spd[ids] = spd
        self.facing[ids] = 0.0
        self.vel_w[ids, 0] = spd
        self.vel_w[ids, 1] = 0.0

        self.ep_steps[ids] = 0
        self.max_x[ids] = x0
        self.last_step_ix[ids] = torch.floor(x0 / BLK).long()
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
        ix = (torch.floor(self.qpos[:, 0] / BLK).long() + self.map_cx).clamp(0, self.map_nx - 1)
        gz = self.floor_map[torch.arange(self.n, device=self.dev), ix]
        cz = self.ceil_map[torch.arange(self.n, device=self.dev), ix]
        fh = (self.site_xpos[:, self.feet, 2] - gz[:, None] - self.site_z0).clamp(-1.2, 1.8)
        priv = torch.cat([
            o, s["lin"], (s["z"] - gz)[:, None], fh,
            (cz - s["z"])[:, None].clamp(0.0, 5.0) / 5.0,
            self.cmd_spd[:, None] / 2.0,
            self.ep_half_w[:, None],
            self.qpos[:, 1:2],
        ], dim=1)
        if priv.shape[1] > self.priv_dim:
            priv = priv[:, : self.priv_dim]
        elif priv.shape[1] < self.priv_dim:
            priv = torch.cat([priv, torch.zeros(self.n, self.priv_dim - priv.shape[1], device=self.dev)], dim=1)
        return o, priv

    def step(self, raw_act: torch.Tensor):
        raw = raw_act.clamp(-10.0, 10.0)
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
        vx, vy = self.qvel[:, 0], self.qvel[:, 1]
        stop_now = rx >= self.goal_x
        vy_corr = (-1.1 * ry).clamp(-0.32, 0.32)
        self.vel_w[:, 0] = torch.where(stop_now, torch.zeros_like(rx), self.cmd_spd)
        self.vel_w[:, 1] = torch.where(stop_now, torch.zeros_like(rx), vy_corr)

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        ix_c = (torch.floor(rx / BLK).long() + self.map_cx).clamp(0, self.map_nx - 1)
        ix_b = (torch.floor((rx - 0.38) / BLK).long() + self.map_cx).clamp(0, self.map_nx - 1)
        ix_f = (torch.floor((rx + 0.38) / BLK).long() + self.map_cx).clamp(0, self.map_nx - 1)
        rows = torch.arange(self.n, device=self.dev)
        gz = self.floor_map[rows, ix_c]
        gz_sup = torch.minimum(gz, torch.minimum(self.floor_map[rows, ix_b], self.floor_map[rows, ix_f]))
        rel_z = rz - gz
        rel_safe = rz - gz_sup
        ceil_z = self.ceil_map[rows, ix_c]

        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        t_grav = quat_rotate_inverse(self.xquat[:, self.torso_bid], self.down.expand(self.n, -1))
        torso_up = (-t_grav[:, 2]).clamp(-1.0, 1.0)
        upright = 0.65 * pelvis_up + 0.35 * torso_up
        tilt = torch.hypot(s["grav"][:, 0], s["grav"][:, 1])
        ang_xy = s["ang"][:, 0].square() + s["ang"][:, 1].square()

        dx_new = (rx - self.max_x).clamp(min=0.0)
        self.max_x = torch.maximum(self.max_x, rx)
        cur_ix = torch.floor(rx / BLK).long()
        adv_blk = (cur_ix > self.last_step_ix) & (upright > 0.55) & (rel_safe > 0.38)
        self.last_step_ix = torch.where(adv_blk, cur_ix, self.last_step_ix)
        self.steps_climbed += adv_blk.long()

        prog_ok = (rx - self.last_prog_x) > 0.25
        self.last_prog_x = torch.where(prog_ok, rx, self.last_prog_x)
        self.stall_ticks = torch.where(prog_ok | stop_now, torch.zeros_like(self.stall_ticks), self.stall_ticks + 1)

        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        jl = ((jq - self.soft_hi).clamp(min=0) + (self.soft_lo - jq).clamp(min=0)).square().sum(-1)
        # Compact elbows/shoulders inside 0.7323m walls without killing athletic forward pump!
        arm_wide = (jq[:, self.sh_roll_idx].abs() - 0.18).clamp(min=0.0).square().sum(-1)
        arm_high = (-jq[:, self.sh_pitch_idx] - 1.20).clamp(min=0.0).square().sum(-1)
        r_center = -torch.where(self.ep_half_w < 0.50, 7.0 * ry.square(), 1.5 * (ry.abs() - 0.22).clamp(min=0.0).square())
        head_pen = -14.0 * ((rz + 0.54) - (ceil_z - 0.05)).clamp(min=0.0).square()

        go_gate = torch.where(stop_now, torch.ones_like(rx), (vx / (0.45 * self.cmd_spd).clamp(min=0.25)).clamp(0.0, 1.0))
        v_err = (vx - self.vel_w[:, 0]).square() + (vy - self.vel_w[:, 1]).square()
        yaw_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        r_vel = 6.5 * torch.exp(-v_err / 0.16) - 1.8 * v_err
        r_yaw = 3.2 * torch.exp(-yaw_err.square() / 0.10) - 2.0 * yaw_err.square()
        r_up = 4.0 * upright.square() * go_gate - 6.0 * tilt.square() - 0.50 * ang_xy
        z_tgt = torch.where((self.regime == 1) & (ceil_z < 1.75), torch.full_like(rel_z, 0.68), torch.full_like(rel_z, self.stand))
        r_z = 2.0 * torch.exp(-((rel_z - z_tgt) / 0.20).square()) * go_gate
        r_prog = 16.0 * dx_new * (upright > 0.50).float() + torch.where(adv_blk, torch.full_like(rx, 5.5), torch.zeros_like(rx))
        r_stop = torch.where(stop_now, 4.0 * torch.exp(-(vx.square() + vy.square()) / 0.04) + 2.0 * upright.square(), torch.zeros_like(rx))
        r_reg = -0.05 * ar - 0.02 * aa - 0.0012 * jv.square().sum(-1) - 10.0 * jl - 1.8 * arm_wide - 0.8 * arm_high + r_center + head_pen

        r = (r_vel + r_yaw + r_up + r_z + r_stop + r_reg) * self.dt + r_prog

        failed = (upright < 0.14) | (rel_safe < 0.24) | (rx < -2.0) | (ry.abs() > 1.3)
        stalled_out = (self.stall_ticks >= 130) & (~stop_now) & (~failed)
        won = (rx >= self.goal_x) & (self.ep_steps >= 35) & (~failed)
        timed_out = ((self.ep_steps >= 320) | stalled_out | ((rx >= self.goal_x + 0.35) & (vx.abs() < 0.25))) & (~failed)
        r = torch.where(failed, r - 12.0, r)
        r = torch.where(stalled_out, r - 6.0, r)
        r = torch.where(won & timed_out, r + 12.0, r)
        done = failed | timed_out

        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            for rk in range(2):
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
    ap.add_argument("--name", default="opus55_w6_stair_up_1wide/v1")
    ap.add_argument("--init", default="checkpoints/gold_w4d_ctrlsteps_v5_20261214/model_final.pt")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--init-std", type=float, default=0.14)
    ap.add_argument("--max-std", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=6501)
    ap.add_argument("--start-half-w", type=float, default=0.7323)
    ap.add_argument("--vram-gb", type=float, default=42.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.502, args.vram_gb / tot))

    env = StairUp1WideEnv(n=args.envs, device="cuda:0", seed=args.seed)
    env.cur_half_w = float(args.start_half_w)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    a0 = dict(ck["args"])
    student = ActorCritic(env.obs_dim, env.priv_dim, NB, 8, actor=a0["actor"], **actor_kwargs(a0, NB)).to(dev)
    student.load_state_dict(ck["model"], strict=True)
    student.log_std.data.fill_(math.log(args.init_std))
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0)

    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_args = dict(a0)
    save_args.update(real_g1_pd=True, foot_scan=True, safety_filter=False, real_contact=True, revo2=True, stair_up_1wide=True)
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_STAIR_UP_1WIDE [{args.name}]: init={args.init}, envs={args.envs}, iters={args.iters}", flush=True)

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
        reached_1w = env.cur_half_w <= 0.5 * BLK + 1e-4
        env.dr_scale = min(1.0, env.dr_scale + 0.016) if reached_1w else 0.25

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
            for rk in range(2):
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
                    loss = surr - 0.0020 * ent + vloss + 0.01 * bal_l.float() + 0.25 * any_l.float()
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        std_cap = args.max_std if not reached_1w else (0.07 + (args.max_std - 0.07) * 0.5 * (1.0 + math.cos(math.pi * max(0.0, (it / args.iters - 0.6) / 0.4))))
        student.log_std.data.clamp_(math.log(0.05), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mf = lambda xs: float(np.mean(xs)) if xs else 0.0
            up_w, up_f, up_s = mf(env.m_win[0]), mf(env.m_fell[0]), mf(env.m_steps[0])
            tn_w, tn_f, tn_s = mf(env.m_win[1]), mf(env.m_fell[1]), mf(env.m_steps[1])
            for rk in range(2):
                env.m_win[rk].clear(); env.m_fell[rk].clear(); env.m_steps[rk].clear()
            print(f"STAIR-UP it {it:3d}/{args.iters} {mins:4.1f}m w={2*env.cur_half_w:.2f}m dr={env.dr_scale:.2f} std={float(student.log_std.detach().exp().mean()):.2f} UP[win={100*up_w:2.0f}% fall={100*up_f:2.0f}% st={up_s:.1f}] TUN[win={100*tn_w:2.0f}% fall={100*tn_f:2.0f}% st={tn_s:.1f}]", flush=True)
            if it >= 10 and env.cur_half_w > 0.5 * BLK + 1e-4 and up_w >= 0.52:
                dec = 0.06 if up_w >= 0.70 else 0.04
                env.cur_half_w = max(0.5 * BLK, env.cur_half_w - dec)
                print(f"  >>> SQUEEZE WALLS: clear_width -> {2*env.cur_half_w:.4f}m (1-wide target={BLK:.4f}m)", flush=True)

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_STAIR_UP_1WIDE_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
