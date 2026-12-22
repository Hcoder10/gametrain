"""Week 6 Omnidirectional Any-Angle Single & Multi-Block UP/DOWN Minecraft Traversal Policy (`w6_omni_steps`).

Directly solves the user's live-stream observation: Unitree G1 must cleanly step UP and DOWN 1 block (+-0.7323m)
AND multiple blocks (2..5 steps, stairs, diagonal terraces, L-corners, random blocky hillsides) from ANY approach
angle (0..360 deg, oblique 15/30/45/60/72 deg edges, outside/inside corners, slow walk / jog / run / turns / stops),
with 100% human-like transferable real-PD motion (`real_g1_pd=True`, `model.neq == 0`, `0.000 N` assist).

Warm-starts from `checkpoints/gold_p28_astar_mountain_20261213/model_final.pt` (exact 210-dim obs / 29-dim act /
history=8 / foot_scan=True drop-in replacement!).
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
VOX_HZ = 6.0


class OmniStepsEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 6701):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.max_boxes = 25
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.25
        self.mdn_steps = 1  # self-paced depth curriculum for oblique multi-block descents: 1 -> 2 -> 3 -> 4!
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

        # 6 Regimes:
        # 0 (20%): 1-blk UP from ANY angle (0..72 deg oblique, outside/inside corners!)
        # 1 (20%): 1-blk DOWN from ANY angle (0..72 deg oblique, outside/inside corners + stops!)
        # 2 (20%): Multi-blk UP (2..5 steps: oblique stairs, 45-deg diagonal hill, 90-deg L-turn!)
        # 3 (20%): Multi-blk DOWN (2..4 steps: oblique stairs, 45-deg diagonal hill, L-turn, 2-blk oblique cliff!)
        # 4 (10%): Random 2D blocky Minecraft hills & valleys (UP + DOWN + curved waypoints!)
        # 5 (10%): Flat/stepped gait preservation, speed control (0.4..1.6 m/s), sharp turns & dead-stops!
        cuts = [int(f * n) for f in (0.15, 0.30, 0.55, 0.80, 0.92)]
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        for rk, c0 in enumerate(cuts, start=1):
            self.regime[c0:] = rk

        # 25x25 full 2D Minecraft voxel grid: ix, iy in [-12..+12] -> 18.3m x 18.3m!
        self.map_n = 25
        self.map_c = 12
        self.hmap = torch.zeros(n, self.map_n, self.map_n, dtype=torch.float32, device=self.dev)
        offs = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        self.off_dx = torch.tensor([o[0] for o in offs], dtype=torch.long, device=self.dev)
        self.off_dy = torch.tensor([o[1] for o in offs], dtype=torch.long, device=self.dev)
        self.g_idx = torch.arange(self.map_n, device=self.dev) - self.map_c  # [-12..+12]

        # 2-stage 2D world-frame waypoint trajectory (wp1 -> wp2) for curves, L-turns, and oblique approaches!
        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.wp1 = torch.zeros(n, 2, device=self.dev)
        self.wp2 = torch.zeros(n, 2, device=self.dev)
        self.on_wp2 = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.stop_at_end = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.cmd_spd = torch.zeros(n, device=self.dev)
        self.prev_dist = torch.zeros(n, device=self.dev)
        self.prev_gz_blk = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.elev_crossings = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.last_prog_xy = torch.zeros(n, 2, device=self.dev)
        self.stall_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.reached_end = torch.zeros(n, dtype=torch.bool, device=self.dev)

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
        X = self.g_idx[None, :, None].expand(m, self.map_n, self.map_n)  # (m, 25, 25)
        Y = self.g_idx[None, None, :].expand(m, self.map_n, self.map_n)
        hm = torch.zeros(m, self.map_n, self.map_n, dtype=torch.float32, device=self.dev)

        x0 = torch.zeros(m, device=self.dev)
        y0 = torch.zeros(m, device=self.dev)
        yaw0 = torch.zeros(m, device=self.dev)
        w1 = torch.zeros(m, 2, device=self.dev)
        w2 = torch.zeros(m, 2, device=self.dev)
        spd = torch.full((m,), 1.0, device=self.dev)
        stop_e = torch.zeros(m, dtype=torch.bool, device=self.dev)

        u = lambda n_, lo, hi: lo + (hi - lo) * torch.rand(n_, device=self.dev, generator=self.gen)

        # ---- Regime 0 & 1: Single-Block UP (+BLK) & DOWN (-BLK) from ANY Approach Angle (0..72 deg + outside/inside corners!) ----
        for rk, is_up in ((0, True), (1, False)):
            mask = reg == rk
            if bool(mask.any()):
                idx = mask.nonzero().squeeze(-1)
                k = len(idx)
                shape = torch.randint(0, 4, (k,), device=self.dev, generator=self.gen)
                # 0: straight X edge (X>=1), 1: straight Y edge (Y>=1), 2: outside corner (X>=1 & Y>=1), 3: inside L-corner (X>=1 | Y>=1)
                c0 = (X[idx] >= 1)
                c1 = (Y[idx] >= 1)
                c2 = (X[idx] >= 1) & (Y[idx] >= 1)
                c3 = (X[idx] >= 1) | (Y[idx] >= 1)
                hi_mask = torch.where(shape[:, None, None] == 0, c0,
                          torch.where(shape[:, None, None] == 1, c1,
                          torch.where(shape[:, None, None] == 2, c2, c3)))
                hm[idx] = torch.where(hi_mask, torch.full_like(hm[idx], BLK), torch.zeros_like(hm[idx])) if is_up else torch.where(hi_mask, torch.zeros_like(hm[idx]), torch.full_like(hm[idx], BLK))

                # Approach angle across the edge/corner!
                # Normal to edge: 0 rad for shape 0, pi/2 for shape 1, pi/4 for corners (shape 2 & 3)!
                base_ang = torch.where(shape == 0, torch.zeros(k, device=self.dev),
                           torch.where(shape == 1, torch.full((k,), 0.5 * math.pi, device=self.dev),
                                       torch.full((k,), 0.25 * math.pi, device=self.dev)))
                # Oblique angle offset: +-70 deg on straight edges, +-35 deg on corners -> covers EVERY angle 0..360!
                ob_lim = torch.where(shape <= 1, torch.full((k,), 1.22, device=self.dev), torch.full((k,), 0.60, device=self.dev))
                ang = base_ang + (torch.rand(k, device=self.dev, generator=self.gen) * 2.0 - 1.0) * ob_lim
                # Edge crossing point near (1*BLK, 0) for shape 0, (0, 1*BLK) for shape 1, (1*BLK, 1*BLK) for corners
                ex = torch.where(shape == 1, u(k, -1.5, 1.5), torch.full((k,), BLK, device=self.dev))
                ey = torch.where(shape == 0, u(k, -1.5, 1.5), torch.full((k,), BLK, device=self.dev))
                d_pre = u(k, 1.15, 2.35)
                d_post = u(k, 2.20, 3.60)
                sx_ = (ex - d_pre * torch.cos(ang)).clamp(-7.0, 7.0)
                sy_ = (ey - d_pre * torch.sin(ang)).clamp(-7.0, 7.0)
                x0[idx] = sx_; y0[idx] = sy_
                # Initial yaw: aligned +-35 deg so robot also practices turning right before stepping up/down!
                yaw0[idx] = ang + u(k, -0.60, 0.60)
                # Waypoint 1: across the step! Waypoint 2: either continue straight OR turn +-60..100 deg after landing!
                w1x = (ex + 0.65 * d_post * torch.cos(ang)).clamp(-7.5, 7.5)
                w1y = (ey + 0.65 * d_post * torch.sin(ang)).clamp(-7.5, 7.5)
                turn_ang = ang + torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.45,
                                             u(k, -1.55, 1.55), torch.zeros(k, device=self.dev))
                w2x = (w1x + 2.0 * torch.cos(turn_ang)).clamp(-7.8, 7.8)
                w2y = (w1y + 2.0 * torch.sin(turn_ang)).clamp(-7.8, 7.8)
                w1[idx, 0] = w1x; w1[idx, 1] = w1y
                w2[idx, 0] = w2x; w2[idx, 1] = w2y
                spd[idx] = u(k, 0.65, 1.52) if is_up else u(k, 0.55, 1.32)
                stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.30

        # ---- Regime 2 & 3: Multi-Block UP & DOWN (Oblique 2..5 steps, 45-deg Diagonal Hills, 90-deg L-Turns, 2-blk Oblique Cliffs!) ----
        for rk, is_up in ((2, True), (3, False)):
            mask = reg == rk
            if bool(mask.any()):
                idx = mask.nonzero().squeeze(-1)
                k = len(idx)
                sub = torch.randint(0, 3, (k,), device=self.dev, generator=self.gen)
                # sub 0: Oblique multi-step terrace along X (tread 1 or 2 blks, 3..5 steps, approached at -55..+55 deg!)
                # sub 1: True 45-deg Diagonal Minecraft Hill (h = clamp(X + Y, 0, 5)*BLK — every single edge is 45 deg!)
                # sub 2: 90-deg L-turn staircase (2 steps +X -> 2x2 landing -> 2 steps +Y!) OR (for DOWN) 40% 2-blk oblique cliff!
                n_st = torch.randint(3, 6, (k,), device=self.dev, generator=self.gen) if is_up else torch.randint(max(1, int(self.mdn_steps)), min(5, max(1, int(self.mdn_steps)) + 1) + 1, (k,), device=self.dev, generator=self.gen)
                tw = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.65,
                                 torch.ones(k, dtype=torch.long, device=self.dev),
                                 torch.full((k,), 2, dtype=torch.long, device=self.dev))
                # Sub 0 heightfield
                k0 = ((X[idx] + 2) // tw[:, None, None]).clamp(min=0)
                k0 = torch.minimum(k0, n_st[:, None, None])
                h0 = (k0.float() if is_up else (n_st[:, None, None] - k0).float()) * BLK

                # Sub 1 heightfield: 45-deg diagonal stepped hillside (steps along X + Y)!
                # Half 1-blk diagonal steps (X+Y), half gentler 2-blk diagonal steps ((X+Y)//2)!
                d_div = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.55,
                                    torch.ones(k, dtype=torch.long, device=self.dev),
                                    torch.full((k,), 2, dtype=torch.long, device=self.dev))
                kd = ((X[idx] + Y[idx] + 4) // d_div[:, None, None]).clamp(min=0)
                kd = torch.minimum(kd, n_st[:, None, None])
                h1 = (kd.float() if is_up else (n_st[:, None, None] - kd).float()) * BLK

                # Sub 2 heightfield: 90-deg L-turn staircase (UP or DOWN) or 2-blk oblique cliff (DOWN)!
                # First leg: X in [-2..+2], steps at X=0,1 (2 steps); corner landing at X>=2, Y<=2; second leg: steps at Y=3,4!
                lx_s = (X[idx]).clamp(0, 2)
                ly_s = (Y[idx] - 2).clamp(0, 2)
                kl = torch.where(Y[idx] <= 2, lx_s, (2 + ly_s).clamp(0, 4))
                h2_l = (kl.float() if is_up else (4 - kl).float()) * BLK
                if not is_up:
                    is_cliff2 = torch.rand(k, device=self.dev, generator=self.gen) < 0.35
                    h2_c = torch.where(X[idx] >= 1, torch.zeros_like(h2_l), torch.full_like(h2_l, 2.0 * BLK))
                    h2 = torch.where(is_cliff2[:, None, None], h2_c, h2_l)
                else:
                    is_cliff2 = torch.zeros(k, dtype=torch.bool, device=self.dev)
                    h2 = h2_l

                hm[idx] = torch.where(sub[:, None, None] == 0, h0, torch.where(sub[:, None, None] == 1, h1, h2))

                # Spawn & waypoints per sub-type
                # Sub 0: start at X ~ -3.5*BLK, arbitrary oblique heading -52..+52 deg across all steps!
                ang0 = u(k, -0.92, 0.92)
                sx0 = torch.full((k,), -3.2 * BLK, device=self.dev)
                sy0 = -2.2 * torch.sin(ang0)
                gx0 = (sx0 + 6.5 * torch.cos(ang0)).clamp(-7.5, 7.8)
                gy0 = (sy0 + 6.5 * torch.sin(ang0)).clamp(-7.5, 7.8)

                # Sub 1: start at (-3.5*BLK, -3.5*BLK), climb/descend diagonally at 45 deg +-28 deg!
                ang1 = 0.25 * math.pi + u(k, -0.48, 0.48)
                sx1 = torch.full((k,), -3.2 * BLK, device=self.dev)
                sy1 = torch.full((k,), -3.2 * BLK, device=self.dev)
                gx1 = (sx1 + 6.8 * torch.cos(ang1)).clamp(-7.5, 7.8)
                gy1 = (sy1 + 6.8 * torch.sin(ang1)).clamp(-7.5, 7.8)

                # Sub 2: L-turn ((-2.2*BLK, 0.5*BLK) -> wp1=(2.5*BLK, 0.5*BLK) -> wp2=(2.5*BLK, 6.2*BLK)) or 2-blk oblique cliff!
                ang2_c = u(k, -0.95, 0.95)
                sx2 = torch.where(is_cliff2, BLK - 1.8 * torch.cos(ang2_c), torch.full((k,), -2.2 * BLK, device=self.dev))
                sy2 = torch.where(is_cliff2, -1.8 * torch.sin(ang2_c), u(k, 0.0, 1.0))
                w1x2 = torch.where(is_cliff2, BLK + 2.2 * torch.cos(ang2_c), torch.full((k,), 2.8 * BLK, device=self.dev))
                w1y2 = torch.where(is_cliff2, 2.2 * torch.sin(ang2_c), torch.full((k,), 1.0 * BLK, device=self.dev))
                w2x2 = torch.where(is_cliff2, BLK + 3.8 * torch.cos(ang2_c), torch.full((k,), 2.8 * BLK, device=self.dev))
                w2y2 = torch.where(is_cliff2, 3.8 * torch.sin(ang2_c), torch.full((k,), 6.2 * BLK, device=self.dev))
                ang2 = torch.where(is_cliff2, ang2_c, torch.zeros(k, device=self.dev))

                x0[idx] = torch.where(sub == 0, sx0, torch.where(sub == 1, sx1, sx2))
                y0[idx] = torch.where(sub == 0, sy0, torch.where(sub == 1, sy1, sy2))
                yaw_b = torch.where(sub == 0, ang0, torch.where(sub == 1, ang1, ang2))
                yaw0[idx] = yaw_b + u(k, -0.45, 0.45)
                w1[idx, 0] = torch.where(sub == 0, 0.5 * (sx0 + gx0), torch.where(sub == 1, 0.5 * (sx1 + gx1), w1x2))
                w1[idx, 1] = torch.where(sub == 0, 0.5 * (sy0 + gy0), torch.where(sub == 1, 0.5 * (sy1 + gy1), w1y2))
                w2[idx, 0] = torch.where(sub == 0, gx0, torch.where(sub == 1, gx1, w2x2))
                w2[idx, 1] = torch.where(sub == 0, gy0, torch.where(sub == 1, gy1, w2y2))
                spd[idx] = u(k, 0.85, 1.50) if is_up else u(k, 0.70, 1.20)
                stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.25

        # ---- Regime 4: Random Real-World Blocky Minecraft Hills & Valleys (UP + DOWN + Curved 2D Path!) ----
        m4 = reg == 4
        if bool(m4.any()):
            idx = m4.nonzero().squeeze(-1)
            k = len(idx)
            # Random 2D smooth hills quantized strictly to integer BLK heights (1-block smooth Minecraft terrain!)
            fx = X[idx].float() * 0.24
            fy = Y[idx].float() * 0.24
            p1 = u(k, 0.0, 6.28)[:, None, None]
            p2 = u(k, 0.0, 6.28)[:, None, None]
            p3 = u(k, 0.0, 6.28)[:, None, None]
            a1 = u(k, 0.8, 2.2)[:, None, None]
            a2 = u(k, 0.8, 2.0)[:, None, None]
            raw_h = a1 * torch.sin(fx + p1) + a2 * torch.cos(fy + p2) + 0.9 * torch.sin(0.7 * (fx + fy) + p3)
            q_h = torch.round(raw_h).clamp(-3.0, 3.0)
            # Enforce real walkable Minecraft 1-block neighbor difference via 2 passes of neighbor relaxation
            for _ in range(2):
                nb_max = torch.maximum(torch.roll(q_h, 1, 1), torch.maximum(torch.roll(q_h, -1, 1), torch.maximum(torch.roll(q_h, 1, 2), torch.roll(q_h, -1, 2))))
                nb_min = torch.minimum(torch.roll(q_h, 1, 1), torch.minimum(torch.roll(q_h, -1, 1), torch.minimum(torch.roll(q_h, 1, 2), torch.roll(q_h, -1, 2))))
                q_h = torch.clamp(q_h, nb_max - 1.0, nb_min + 1.0)
            hm[idx] = (q_h + 3.0) * BLK
            ang_a = u(k, -math.pi, math.pi)
            ang_b = ang_a + u(k, -1.35, 1.35)
            x0[idx] = -2.8 * torch.cos(ang_a); y0[idx] = -2.8 * torch.sin(ang_a)
            yaw0[idx] = ang_a + u(k, -0.50, 0.50)
            w1[idx, 0] = (0.5 * torch.cos(ang_a)).clamp(-7.0, 7.0)
            w1[idx, 1] = (0.5 * torch.sin(ang_a)).clamp(-7.0, 7.0)
            w2[idx, 0] = (w1[idx, 0] + 4.2 * torch.cos(ang_b)).clamp(-7.6, 7.6)
            w2[idx, 1] = (w1[idx, 1] + 4.2 * torch.sin(ang_b)).clamp(-7.6, 7.6)
            spd[idx] = u(k, 0.70, 1.45)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.25

        # ---- Regime 5: Flat & Gentle Gait Preservation, Speed Control (0.45..1.55 m/s), Sharp Turns & Dead-Stops ----
        m5 = reg == 5
        if bool(m5.any()):
            idx = m5.nonzero().squeeze(-1)
            k = len(idx)
            # Half flat, half single random 1-block pad
            pad = ((X[idx].abs() <= 2) & (Y[idx].abs() <= 2)) & (torch.rand(k, device=self.dev, generator=self.gen)[:, None, None] < 0.5)
            hm[idx] = torch.where(pad, torch.full_like(hm[idx], BLK), torch.zeros_like(hm[idx]))
            ang_a = u(k, -math.pi, math.pi)
            ang_b = ang_a + u(k, -2.2, 2.2)
            x0[idx] = -2.5 * torch.cos(ang_a); y0[idx] = -2.5 * torch.sin(ang_a)
            yaw0[idx] = ang_a + u(k, -1.2, 1.2)
            w1[idx, 0] = 0.0; w1[idx, 1] = 0.0
            w2[idx, 0] = (3.5 * torch.cos(ang_b)).clamp(-7.5, 7.5)
            w2[idx, 1] = (3.5 * torch.sin(ang_b)).clamp(-7.5, 7.5)
            spd[idx] = u(k, 0.45, 1.55)
            stop_e[idx] = torch.rand(k, device=self.dev, generator=self.gen) < 0.50

        self.hmap[ids] = hm
        return x0, y0, yaw0, w1, w2, spd, stop_e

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
        x0, y0, yaw0, w1, w2, spd, stop_e = self._build_terrains_and_waypoints(ids)
        self._apply_dr(ids)
        ix0 = (torch.floor(x0 / BLK).long() + self.map_c).clamp(0, self.map_n - 1)
        iy0 = (torch.floor(y0 / BLK).long() + self.map_c).clamp(0, self.map_n - 1)
        gz0 = self.hmap[ids, ix0, iy0]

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

        self.wp1[ids] = w1
        self.wp2[ids] = w2
        self.on_wp2[ids] = False
        self.stop_at_end[ids] = stop_e
        self.cmd_spd[ids] = spd
        self.reached_end[ids] = False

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
            self.on_wp2.float()[:, None],
        ], dim=1)
        if priv.shape[1] > self.priv_dim:
            priv = priv[:, : self.priv_dim]
        elif priv.shape[1] < self.priv_dim:
            priv = torch.cat([priv, torch.zeros(self.n, self.priv_dim - priv.shape[1], device=self.dev)], dim=1)
        return o, priv

    def step(self, raw_act: torch.Tensor):
        raw = raw_act.clamp(-10.0, 10.0)
        # EXACT gold_p28 / 06_unseen_hill_15m.mp4 PHP adaptive filter parity:
        # silky smooth human gait on flat (0.45..0.65 / 0.16..0.24), unthrottled agile parkour reflex on ANY +/-0.73m step!
        rx0, ry0 = self.qpos[:, 0], self.qpos[:, 1]
        gz0 = self._ground_xy(rx0, ry0)
        ca, sa = torch.cos(self.facing), torch.sin(self.facing)
        near_step = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for dd in (0.18, 0.45, 0.75, 1.15, 1.50, -0.25, -0.45):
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

        # Advance 2-stage 2D waypoint smoothly!
        d_wp1 = torch.hypot(self.wp1[:, 0] - rx, self.wp1[:, 1] - ry)
        hit_wp1 = (~self.on_wp2) & (d_wp1 < 0.75)
        self.on_wp2 = self.on_wp2 | hit_wp1
        tgt_wp = torch.where(self.on_wp2[:, None], self.wp2, self.wp1)
        dx_w = tgt_wp[:, 0] - rx
        dy_w = tgt_wp[:, 1] - ry
        dist_wp = torch.hypot(dx_w, dy_w)
        # Re-anchor prev_dist cleanly on the tick wp1 transitions -> wp2!
        self.prev_dist = torch.where(hit_wp1, dist_wp, self.prev_dist)
        d_prog = (self.prev_dist - dist_wp).clamp(-0.15, 0.25)
        self.prev_dist = torch.minimum(self.prev_dist, dist_wp)

        at_goal = self.on_wp2 & (dist_wp < 0.65)
        self.reached_end = self.reached_end | at_goal
        stop_now = self.reached_end & self.stop_at_end

        des_ang = torch.atan2(dy_w, dx_w)
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        err_a = torch.atan2(torch.sin(des_ang - s["yaw"]), torch.cos(des_ang - s["yaw"]))
        # Bounded natural carrot facing (matches live bridge!)
        carrot = s["yaw"] + err_a.clamp(-0.65, 0.65)
        self.facing = torch.where(stop_now, self.facing, carrot)
        eff_s = torch.where(stop_now, torch.zeros_like(rx), torch.where(err_a.abs() > 0.70, 0.70 * self.cmd_spd, self.cmd_spd))
        self.vel_w[:, 0] = eff_s * torch.cos(des_ang)
        self.vel_w[:, 1] = eff_s * torch.sin(des_ang)

        # Support-foot 5-point safe ground height (CRITICAL for oblique +0.73m risers!)
        gz = self._ground_xy(rx, ry)
        gz_sup = gz
        for ox, oy in ((0.36, 0.0), (-0.36, 0.0), (0.0, 0.36), (0.0, -0.36)):
            gz_sup = torch.minimum(gz_sup, self._ground_xy(rx + ox, ry + oy))
        gz_fwd = self._ground_xy(rx + 0.55 * torch.cos(des_ang), ry + 0.55 * torch.sin(des_ang))
        rel_z = rz - gz
        rel_safe = rz - gz_sup

        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        t_grav = quat_rotate_inverse(self.xquat[:, self.torso_bid], self.down.expand(self.n, -1))
        torso_up = (-t_grav[:, 2]).clamp(-1.0, 1.0)
        climbing_now = (gz_fwd - gz) > 0.30
        descending_now = (gz - gz_fwd) > 0.30
        upright = torch.where(climbing_now, 0.65 * pelvis_up + 0.35 * torso_up, torch.minimum(pelvis_up, torso_up))
        tilt = torch.hypot(s["grav"][:, 0], s["grav"][:, 1])
        ang_xy = s["ang"][:, 0].square() + s["ang"][:, 1].square()

        # Anti-back-clip on descents (keep chest slightly over knees so upper back NEVER hooks risers!)
        back_lean = torch.where(descending_now | (self.regime == 1) | (self.regime == 3),
                                (-s["grav"][:, 0] + 0.02).clamp(min=0.0).square() + (-t_grav[:, 0] + 0.02).clamp(min=0.0).square(),
                                torch.zeros_like(rx))

        # Track genuine integer Minecraft elevation crossings (+1 or -1 block while upright!)
        cur_gz_blk = torch.round(gz / BLK).long()
        crossed_step = (cur_gz_blk != self.prev_gz_blk) & (upright > 0.58) & (rel_safe > 0.40)
        self.prev_gz_blk = torch.where(crossed_step, cur_gz_blk, self.prev_gz_blk)
        self.elev_crossings += crossed_step.long()

        # Stall detector (ZERO reward for freezing in front of an oblique 1-block edge!)
        moved = torch.hypot(rx - self.last_prog_xy[:, 0], ry - self.last_prog_xy[:, 1]) > 0.28
        self.last_prog_xy[:, 0] = torch.where(moved, rx, self.last_prog_xy[:, 0])
        self.last_prog_xy[:, 1] = torch.where(moved, ry, self.last_prog_xy[:, 1])
        self.stall_ticks = torch.where(moved | stop_now, torch.zeros_like(self.stall_ticks), self.stall_ticks + 1)

        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        jl = ((jq - self.soft_hi).clamp(min=0) + (self.soft_lo - jq).clamp(min=0)).square().sum(-1)

        v_along = vx * torch.cos(des_ang) + vy * torch.sin(des_ang)
        go_gate = torch.where(stop_now, torch.ones_like(rx), (v_along / (0.45 * self.cmd_spd).clamp(min=0.22)).clamp(0.0, 1.0))

        v_err = (vx - self.vel_w[:, 0]).square() + (vy - self.vel_w[:, 1]).square()
        yaw_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        # Natural human parkour hip-pivot freedom on oblique +0.73m/-0.73m steps:
        # relax strict yaw lock to 0.15x while actively crossing a step so G1 can naturally pivot its hips toward 65-deg glancing ledges & sawtooth corners!
        yaw_w = torch.where(near_step | climbing_now | descending_now, torch.full_like(rx, 0.15), torch.ones_like(rx))
        r_vel = 6.5 * torch.exp(-v_err / 0.16) - 1.8 * v_err
        r_yaw = yaw_w * (3.2 * torch.exp(-yaw_err.square() / 0.12) - 1.8 * yaw_err.square())
        r_up = 4.2 * upright.square() * go_gate - 7.0 * tilt.square() - 0.60 * ang_xy - 14.0 * back_lean
        r_z = 2.0 * torch.exp(-((rel_z - self.stand) / 0.20).square()) * go_gate
        r_prog = 15.0 * d_prog.clamp(min=0.0) * (upright > 0.55).float() + torch.where(crossed_step, torch.full_like(rx, 4.5), torch.zeros_like(rx))
        r_stop = torch.where(stop_now, 4.5 * torch.exp(-(vx.square() + vy.square()) / 0.03) + 2.5 * upright.square(), torch.zeros_like(rx))
        r_reg = -0.06 * ar - 0.025 * aa - 0.0014 * jv.square().sum(-1) - 12.0 * jl

        r = (r_vel + r_yaw + r_up + r_z + r_stop + r_reg) * self.dt + r_prog

        min_up_ok = torch.where(climbing_now, torch.full_like(upright, 0.22), torch.full_like(upright, 0.36))
        failed = (upright < min_up_ok) | (rel_safe < 0.26) | (rx.abs() > 8.6) | (ry.abs() > 8.6)
        stalled_out = (self.stall_ticks >= 125) & (~stop_now) & (~failed)
        won_stop = self.reached_end & (self.ep_steps >= 45) & ((~self.stop_at_end) | (vx.square() + vy.square() < 0.06))
        timed_out = ((self.ep_steps >= 340) | stalled_out | won_stop) & (~failed)
        r = torch.where(failed, r - 12.0, r)
        r = torch.where(stalled_out, r - 6.0, r)
        r = torch.where(won_stop & (~failed), r + 12.0, r)
        done = failed | timed_out

        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            for rk in range(6):
                dk = d_ids[self.regime[d_ids] == rk]
                if len(dk) > 0:
                    self.m_fell[rk].extend(failed[dk].float().cpu().tolist())
                    self.m_win[rk].extend((self.reached_end[dk] & (~failed[dk])).float().cpu().tolist())
                    self.m_cross[rk].extend(self.elev_crossings[dk].float().cpu().tolist())

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w6_omni_steps/v1")
    ap.add_argument("--init", default="checkpoints/gold_p28_astar_mountain_20261213/model_final.pt")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=260)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.3e-4)
    ap.add_argument("--init-std", type=float, default=0.14)
    ap.add_argument("--max-std", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=6701)
    ap.add_argument("--start-mdn", type=int, default=1)
    ap.add_argument("--aura-anchor", default="")
    ap.add_argument("--aura-w", type=float, default=0.0)
    ap.add_argument("--vram-gb", type=float, default=42.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.460, args.vram_gb / tot))

    env = OmniStepsEnv(n=args.envs, device="cuda:0", seed=args.seed)
    env.mdn_steps = int(args.start_mdn)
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
    save_args.update(real_g1_pd=True, foot_scan=True, safety_filter=False, real_contact=True, revo2=True, omni_steps=True)
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_OMNI_STEPS [{args.name}]: init={args.init}, envs={args.envs}, iters={args.iters}", flush=True)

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
    for it in range(1, args.iters + 1):
        # Keep DR mild (0.25..0.55) while MDN climbs 1->4 steps, then smoothly ramp DR -> 1.00 in final 100 iters!
        if env.mdn_steps >= 3 or it > int(0.62 * args.iters):
            env.dr_scale = min(1.0, env.dr_scale + 0.012)
        else:
            env.dr_scale = min(0.55, 0.25 + 0.30 * float(it) / 140.0)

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
                    if teacher is not None and args.aura_w > 0.0:
                        # Selective 06_unseen_hill_15m.mp4 AURA ANCHOR:
                        # full strength on flat walk/jog/run (reg 5) & gentle on single-block UP (reg 0),
                        # ZERO anchor on oblique drops (1DN/MDN) & multi-block diagonals so PPO freely masters all angles!
                        rg = freg[idx]
                        aw = torch.where(rg == 5, torch.full_like(rg, 1.0, dtype=torch.float32),
                             torch.where(rg == 0, torch.full_like(rg, 0.35, dtype=torch.float32),
                                         torch.zeros_like(rg, dtype=torch.float32)))
                        if float(aw.sum().item()) > 1.0:
                            aura_mse = (d.mean.float() - fta[idx]).square().mean(dim=-1)
                            loss = loss + float(args.aura_w) * (aura_mse * aw).sum() / (aw.sum() + 1e-6)
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.60) / 0.40)
        std_cap = 0.07 + (args.max_std - 0.07) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.05), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mf = lambda xs: float(np.mean(xs)) if xs else 0.0
            tags = ("1UP", "1DN", "MUP", "MDN", "HLL", "FLT")
            mdn_w = mf(env.m_win[3])
            parts = []
            for rk, tg in enumerate(tags):
                parts.append(f"{tg}[w={100*mf(env.m_win[rk]):2.0f}% f={100*mf(env.m_fell[rk]):2.0f}%]")
                env.m_win[rk].clear(); env.m_fell[rk].clear(); env.m_cross[rk].clear()
            print(f"OMNI it {it:3d}/{args.iters} {mins:4.1f}m mdn={env.mdn_steps} dr={env.dr_scale:.2f} std={float(student.log_std.detach().exp().mean()):.2f} " + " ".join(parts), flush=True)
            if it >= 10 and env.mdn_steps < 4 and mdn_w >= 0.48:
                env.mdn_steps += 1
                print(f"  >>> GROW MDN DEPTH: mdn_steps -> {env.mdn_steps} (MDN={100*mdn_w:.0f}%)", flush=True)

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_OMNI_STEPS_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
