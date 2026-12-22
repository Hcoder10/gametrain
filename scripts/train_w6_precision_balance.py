"""Week 6 Precision Balance, Hard Braking, In-Place Turning, Omnidirectional Micro-Stepping & Planted Task Stance!

Warm-starts directly from `checkpoints/gold_p28_astar_mountain_20261213/model_final.pt` (exact 210-dim obs / 29-dim act /
history=8 / foot_scan=True drop-in ActorCritic, real_g1_pd=True, model.neq == 0, 0.000 N assist) and trains FOUR
precision control & balance regimes simultaneously in parallel MuJoCo-Warp (n=2048):

  Regime 0 (25%): Hard Sprint-to-Stop Braking (`0.85..1.55 m/s -> 0.00 m/s` in <0.35m on flat & +/-1-block ledges)
  Regime 1 (25%): Zero-Drift In-Place Turning (`v=0.00 m/s, d_yaw in [-pi, +pi]` with <0.14m XY drift on flat & corners)
  Regime 2 (20%): Omnidirectional Precision Micro-Stepping (`vx in [-0.55, +0.75], vy in [-0.45, +0.45]` + sudden stops)
  Regime 3 (30%): Planted Manipulation Stance under REAL True-FMP-style upper-body swing/squat overrides (`mask_arms=True`)
                  AND heavy 300-750 N impact recoil impulses (keeps feet planted <0.12m drift & 0% falls!).

Keeps `gold_p28_astar_mountain_20261213` completely untouched for open-world mountain sprinting, while giving the live
Minecraft bridge a razor-sharp balance/stopping/alignment/manipulation-stance base controller!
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
from gameborn.mc_overworld_manip import ARM_IDX, R_ARM_IDX, SQUAT_ANKLE, SQUAT_HIP, WAIST_PITCH_IDX
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import FOOT_SITES, build
from gameborn.wbc import NB, UPPER

wp.config.quiet = True

BLK = 0.7323
VOX_HZ = 6.0


class PrecisionBalanceEnv:
    def __init__(self, n: int = 2048, device: str = "cuda:0", seed: int = 6101):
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
        self.sh_pitch_idx = torch.tensor([jnames.index("left_shoulder_pitch_joint"), jnames.index("right_shoulder_pitch_joint")], dtype=torch.long, device=self.dev)
        self.sh_roll_idx = torch.tensor([jnames.index("left_shoulder_roll_joint"), jnames.index("right_shoulder_roll_joint")], dtype=torch.long, device=self.dev)
        self.waist_idx = torch.tensor([i for i, j in enumerate(jnames) if "waist" in j], dtype=torch.long, device=self.dev)
        self.hip_idx = torch.tensor([jnames.index("left_hip_pitch_joint"), jnames.index("right_hip_pitch_joint")], dtype=torch.long, device=self.dev)
        self.knee_idx = torch.tensor([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")], dtype=torch.long, device=self.dev)
        self.ankle_idx = torch.tensor([jnames.index("left_ankle_pitch_joint"), jnames.index("right_ankle_pitch_joint")], dtype=torch.long, device=self.dev)
        self.up_idx = torch.tensor(UPPER, dtype=torch.long, device=self.dev)
        self.arm_idx = torch.tensor(ARM_IDX, dtype=torch.long, device=self.dev)
        self.r_arm_idx = torch.tensor(R_ARM_IDX, dtype=torch.long, device=self.dev)
        self.waist_yaw_idx = jnames.index("waist_yaw_joint")
        self.waist_roll_idx = jnames.index("waist_roll_joint")
        self.waist_pitch_idx = WAIST_PITCH_IDX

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

        # 4 precision regimes across N=2048:
        #   0 (25%): Hard sprint-to-stop braking
        #   1 (25%): Zero-drift in-place turning
        #   2 (20%): Omnidirectional precision micro-stepping (back/side/slow/stop)
        #   3 (30%): Planted task stance under True-FMP upper-body swings/squats + heavy recoil impulses!
        n0 = int(0.25 * n)
        n1 = int(0.25 * n)
        n2 = int(0.20 * n)
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.regime[n0 : n0 + n1] = 1
        self.regime[n0 + n1 : n0 + n1 + n2] = 2
        self.regime[n0 + n1 + n2 :] = 3

        # 13x13 local height map per env centered at (0, 0), cell = BLK -> covers +-4.4 m!
        self.map_s = 13
        self.map_c = 6
        self.hmap = torch.zeros(n, self.map_s, self.map_s, dtype=torch.float32, device=self.dev)
        offs = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        self.off_dx = torch.tensor([o[0] for o in offs], dtype=torch.long, device=self.dev)
        self.off_dy = torch.tensor([o[1] for o in offs], dtype=torch.long, device=self.dev)

        # State buffers
        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.vel_w = torch.zeros(n, 2, device=self.dev)
        self.facing = torch.zeros(n, device=self.dev)
        self.speed = torch.zeros(n, device=self.dev)
        self.anchor_xy = torch.zeros(n, 2, device=self.dev)
        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_tgt = self.default_q[None, :].repeat(n, 1)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)

        # DR & obs noise buffers
        self.use_delay = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.grav_bias = torch.zeros(n, 2, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)

        # Regime-specific state
        self.r0_stop_tick = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.r0_stopped = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.r0_run_spd = torch.zeros(n, device=self.dev)
        self.r0_max_drift = torch.zeros(n, device=self.dev)

        self.r1_next_turn = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.r2_next_cmd = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.r2_sub = torch.zeros(n, dtype=torch.long, device=self.dev)  # 0=stop,1=back,2=side,3=fwd

        self.r3_sub = torch.zeros(n, dtype=torch.long, device=self.dev)  # 0=swing_planted,1=squat_place,2=armed_footwork
        self.r3_phase = torch.zeros(n, device=self.dev)
        self.r3_freq = torch.full((n,), 1.15, device=self.dev)
        self.r3_next_hit = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.r3_squat_cur = torch.zeros(n, device=self.dev)
        self.r3_pitch_cur = torch.zeros(n, device=self.dev)
        self.r3_squat_tgt = torch.zeros(n, device=self.dev)
        self.r3_pitch_tgt = torch.zeros(n, device=self.dev)
        self.r3_next_cmd = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.r3_max_drift = torch.zeros(n, device=self.dev)
        self.r3_impulse_hold = torch.zeros(n, dtype=torch.long, device=self.dev)

        # Rolling metrics
        self.m_r0_drift: list[float] = []
        self.m_r0_endv: list[float] = []
        self.m_r0_fell: list[float] = []
        self.m_r1_yerr: list[float] = []
        self.m_r1_drift: list[float] = []
        self.m_r1_fell: list[float] = []
        self.m_r2_backv: list[float] = []
        self.m_r2_sidev: list[float] = []
        self.m_r2_fell: list[float] = []
        self.m_r3_drift: list[float] = []
        self.m_r3_fell: list[float] = []

    def _update_local_voxels(self, ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(self.n, device=self.dev) if ids is None else ids
        if len(rows) == 0:
            return
        cx = torch.floor(self.qpos[rows, 0] / BLK + 0.5).long()
        cy = torch.floor(self.qpos[rows, 1] / BLK + 0.5).long()
        ix = cx[:, None] + self.off_dx[None, :]
        iy = cy[:, None] + self.off_dy[None, :]
        # Modulo slot assignment keeps all nearby voxels stationary in the same mocap body!
        slots = (ix % 5) * 5 + (iy % 5)
        mids = self.box_mocap_ids[slots]
        mx = (ix + self.map_c).clamp(0, self.map_s - 1)
        my = (iy + self.map_c).clamp(0, self.map_s - 1)
        hz = self.hmap[rows[:, None], mx, my]
        pos = torch.stack([ix.float() * BLK, iy.float() * BLK, hz - VOX_HZ], dim=-1)
        self.mocap_pos[rows[:, None], mids] = pos

    def _ground_xy(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mx = (torch.floor(x / BLK + 0.5).long() + self.map_c).clamp(0, self.map_s - 1)
        my = (torch.floor(y / BLK + 0.5).long() + self.map_c).clamp(0, self.map_s - 1)
        rows = torch.arange(self.n, device=self.dev)[:, None]
        return self.hmap[rows, mx, my]

    def _leg_offset(self) -> torch.Tensor:
        off = torch.zeros(self.n, NB, device=self.dev)
        m3 = self.regime == 3
        if bool(m3.any()):
            k = torch.where(m3, self.r3_squat_cur, torch.zeros_like(self.r3_squat_cur))
            p = torch.where(m3, self.r3_pitch_cur, torch.zeros_like(self.r3_pitch_cur))
            off[:, self.knee_idx] = k[:, None]
            off[:, self.hip_idx] = SQUAT_HIP * k[:, None]
            off[:, self.ankle_idx] = SQUAT_ANKLE * k[:, None]
            off[:, self.waist_pitch_idx] = p
        return off / self.scale[None, :]

    def _sample_r2_cmd(self, rows: torch.Tensor) -> None:
        k = len(rows)
        if k == 0:
            return
        u = torch.rand(k, device=self.dev, generator=self.gen)
        # 20% stop, 28% back-step, 28% side-step, 24% slow forward/diag
        sub = torch.where(u < 0.20, 0, torch.where(u < 0.48, 1, torch.where(u < 0.76, 2, 3)))
        self.r2_sub[rows] = sub
        vx_b = torch.zeros(k, device=self.dev)
        vy_b = torch.zeros(k, device=self.dev)
        m1 = sub == 1
        vx_b = torch.where(m1, -(0.20 + 0.35 * torch.rand(k, device=self.dev, generator=self.gen)), vx_b)
        m2 = sub == 2
        sgn = torch.where(torch.rand(k, device=self.dev, generator=self.gen) < 0.5, -1.0, 1.0)
        vy_b = torch.where(m2, sgn * (0.20 + 0.25 * torch.rand(k, device=self.dev, generator=self.gen)), vy_b)
        m3 = sub == 3
        vx_b = torch.where(m3, 0.22 + 0.53 * torch.rand(k, device=self.dev, generator=self.gen), vx_b)
        vy_b = torch.where(m3, (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.30, vy_b)
        # Keep facing mostly steady (occasional small +-0.35 rad twist)
        yw = self.facing[rows] + (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.50
        self.facing[rows] = yw
        c, s = torch.cos(yw), torch.sin(yw)
        self.vel_w[rows, 0] = c * vx_b - s * vy_b
        self.vel_w[rows, 1] = s * vx_b + c * vy_b
        self.speed[rows] = torch.hypot(vx_b, vy_b)
        self.r2_next_cmd[rows] = self.ep_steps[rows] + torch.randint(70, 115, (k,), device=self.dev, generator=self.gen)

    def reset_ids(self, ids: torch.Tensor) -> None:
        k = len(ids)
        if k == 0:
            return
        self.ep_steps[ids] = 0
        self.hmap[ids] = 0.0
        reg = self.regime[ids]

        # Domain randomization
        drs = self.dr_scale
        f_sc = 1.0 + (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.70 * drs
        g_sc = 1.0 + (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.24 * drs
        self.friction[ids] = self.friction0[None, :, :] * f_sc[:, None, None].clamp(0.55, 1.35)
        self.gain[ids] = self.gain0[None, :, :] * g_sc[:, None, None]
        self.bias[ids] = self.bias0[None, :, :] * g_sc[:, None, None]
        self.use_delay[ids] = torch.rand(k, device=self.dev, generator=self.gen) < (0.45 * drs)
        self.grav_bias[ids] = (torch.rand(k, 2, device=self.dev, generator=self.gen) - 0.5) * 0.04 * drs
        self.q_bias[ids] = (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.025 * drs

        # Build terrain variations per regime
        c = self.map_c
        # Regime 0 (braking): 50% have a +1 wall or -1 drop 4..5 cells ahead along +x (robot faces yaw0!)
        m0 = reg == 0
        if bool(m0.any()):
            r0 = ids[m0]; n0 = len(r0)
            has_edge = torch.rand(n0, device=self.dev, generator=self.gen) < 0.50
            edge_dist = torch.randint(4, 6, (n0,), device=self.dev, generator=self.gen)
            is_drop = torch.rand(n0, device=self.dev, generator=self.gen) < 0.50
            for d_off in (4, 5):
                md = has_edge & (edge_dist == d_off)
                if bool(md.any()):
                    h_val = torch.where(is_drop[md], torch.full((int(md.sum()),), -BLK, device=self.dev), torch.full((int(md.sum()),), BLK, device=self.dev))
                    self.hmap[r0[md], c + d_off :, :] = h_val[:, None, None]

        # Regime 1 (in-place turning): 55% flat, 25% single +/-1 step edge at c+1 (robot centered safely), 20% L-corner at c+2 / waist-high c+1
        m1 = reg == 1
        if bool(m1.any()):
            r1 = ids[m1]; n1 = len(r1)
            u1 = torch.rand(n1, device=self.dev, generator=self.gen)
            e1a = (u1 >= 0.55) & (u1 < 0.80)
            if bool(e1a.any()):
                na = int(e1a.sum())
                hv = torch.where(torch.rand(na, device=self.dev, generator=self.gen) < 0.45, -BLK, BLK)
                self.hmap[r1[e1a], c + 1 :, :] = hv[:, None, None]
            e1b = u1 >= 0.80
            if bool(e1b.any()):
                nb = int(e1b.sum())
                self.hmap[r1[e1b], c + 2 :, :] = BLK
                self.hmap[r1[e1b], :, c + 2 :] = BLK

        # Regime 3 (planted manipulation stance): 45% stand beside a +1 block/wall (at c+1) or -1 drop (at c+2, realistic rim clearance!)
        m3 = reg == 3
        if bool(m3.any()):
            r3 = ids[m3]; n3 = len(r3)
            has_st = torch.rand(n3, device=self.dev, generator=self.gen) < 0.45
            if bool(has_st.any()):
                r3s = r3[has_st]; n3s = len(r3s)
                side = torch.randint(0, 4, (n3s,), device=self.dev, generator=self.gen)
                is_dr3 = torch.rand(n3s, device=self.dev, generator=self.gen) < 0.35
                for sd in range(4):
                    msd = side == sd
                    if not bool(msd.any()):
                        continue
                    rs_w = r3s[msd & (~is_dr3)]
                    rs_d = r3s[msd & is_dr3]
                    if len(rs_w) > 0:
                        if sd == 0: self.hmap[rs_w, c + 1 :, :] = BLK
                        elif sd == 1: self.hmap[rs_w, : c, :] = BLK
                        elif sd == 2: self.hmap[rs_w, :, c + 1 :] = BLK
                        else: self.hmap[rs_w, :, : c] = BLK
                    if len(rs_d) > 0:
                        if sd == 0: self.hmap[rs_d, c + 2 :, :] = -BLK
                        elif sd == 1: self.hmap[rs_d, : c - 1, :] = -BLK
                        elif sd == 2: self.hmap[rs_d, :, c + 2 :] = -BLK
                        else: self.hmap[rs_d, :, : c - 1] = -BLK

        # Reset robot pose upright on center cell (0, 0)
        q0 = torch.tensor(self.robot.init_qpos, dtype=torch.float32, device=self.dev)[None, :].repeat(k, 1)
        # Random yaw (0.0 for Regime 0 so it sprints toward the +x ledge!)
        yaw0 = (torch.rand(k, device=self.dev, generator=self.gen) * 2.0 - 1.0) * math.pi
        yaw0 = torch.where(reg == 0, (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.25, yaw0)
        q0[:, 0] = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.14
        q0[:, 1] = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.14
        q0[:, 2] = self.stand + 0.015
        q0[:, 3] = torch.cos(0.5 * yaw0)
        q0[:, 4] = 0.0
        q0[:, 5] = 0.0
        q0[:, 6] = torch.sin(0.5 * yaw0)
        jq_j = self.default_q[None, :] + (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.08
        q0[:, self.qadr] = jq_j.clamp(self.soft_lo, self.soft_hi)

        self.qpos[ids] = q0
        self.qvel[ids] = 0.0
        self.ctrl[ids, :NB] = q0[:, self.qadr]
        self.last_act[ids] = 0.0
        self.prev_act[ids] = 0.0
        self.f_body[ids] = 0.0
        self.prev_tgt[ids] = q0[:, self.qadr]
        self.anchor_xy[ids] = q0[:, :2]
        self.facing[ids] = yaw0
        self.vel_w[ids] = 0.0
        self.speed[ids] = 0.0

        # Regime-specific init
        if bool(m0.any()):
            r0 = ids[m0]; n0 = len(r0)
            spd0 = 0.85 + 0.70 * torch.rand(n0, device=self.dev, generator=self.gen)
            self.r0_run_spd[r0] = spd0
            self.r0_stop_tick[r0] = torch.randint(35, 68, (n0,), device=self.dev, generator=self.gen)
            self.r0_stopped[r0] = False
            self.r0_max_drift[r0] = 0.0
            y0 = self.facing[r0]
            self.vel_w[r0, 0] = spd0 * torch.cos(y0)
            self.vel_w[r0, 1] = spd0 * torch.sin(y0)
            self.speed[r0] = spd0
            # Give initial gentle forward push on 40% so braking starts from full gait speed
            push_m = torch.rand(n0, device=self.dev, generator=self.gen) < 0.40
            v_init = torch.where(push_m, 0.55 * spd0, torch.zeros_like(spd0))
            self.qvel[r0, 0] = v_init * torch.cos(y0)
            self.qvel[r0, 1] = v_init * torch.sin(y0)

        if bool(m1.any()):
            r1 = ids[m1]; n1 = len(r1)
            # Immediate large yaw jump (35..180 deg) at t=0!
            sgn = torch.where(torch.rand(n1, device=self.dev, generator=self.gen) < 0.5, -1.0, 1.0)
            dy = sgn * (0.60 + 2.52 * torch.rand(n1, device=self.dev, generator=self.gen))
            self.facing[r1] = yaw0[m1] + dy
            self.vel_w[r1] = 0.0
            self.speed[r1] = 0.0
            self.r1_next_turn[r1] = torch.randint(90, 130, (n1,), device=self.dev, generator=self.gen)

        m2 = reg == 2
        if bool(m2.any()):
            self._sample_r2_cmd(ids[m2])

        if bool(m3.any()):
            r3 = ids[m3]; n3 = len(r3)
            u3 = torch.rand(n3, device=self.dev, generator=self.gen)
            # 45% heavy swings planted, 30% squat/place planted, 25% armed micro-footwork + swings
            sub3 = torch.where(u3 < 0.45, 0, torch.where(u3 < 0.75, 1, 2))
            self.r3_sub[r3] = sub3
            self.r3_phase[r3] = torch.rand(n3, device=self.dev, generator=self.gen) * 2.0 * math.pi
            self.r3_freq[r3] = 0.90 + 0.55 * torch.rand(n3, device=self.dev, generator=self.gen)
            self.r3_next_hit[r3] = torch.randint(18, 42, (n3,), device=self.dev, generator=self.gen)
            self.r3_squat_cur[r3] = 0.0
            self.r3_pitch_cur[r3] = 0.0
            self.r3_squat_tgt[r3] = torch.where(sub3 == 1, 0.25 + 0.42 * torch.rand(n3, device=self.dev, generator=self.gen), torch.zeros(n3, device=self.dev))
            self.r3_pitch_tgt[r3] = torch.where(sub3 == 1, 0.08 + 0.20 * torch.rand(n3, device=self.dev, generator=self.gen), torch.zeros(n3, device=self.dev))
            self.r3_max_drift[r3] = 0.0
            self.r3_impulse_hold[r3] = 0
            self.r3_next_cmd[r3] = torch.randint(45, 85, (n3,), device=self.dev, generator=self.gen)
            # Small footwork on sub3==2
            fw = sub3 == 2
            vx3 = torch.where(fw, (torch.rand(n3, device=self.dev, generator=self.gen) - 0.45) * 0.75, torch.zeros(n3, device=self.dev))
            vy3 = torch.where(fw, (torch.rand(n3, device=self.dev, generator=self.gen) - 0.50) * 0.50, torch.zeros(n3, device=self.dev))
            c3, s3 = torch.cos(yaw0[m3]), torch.sin(yaw0[m3])
            self.vel_w[r3, 0] = c3 * vx3 - s3 * vy3
            self.vel_w[r3, 1] = s3 * vx3 + c3 * vy3
            self.speed[r3] = torch.hypot(vx3, vy3)

        self._update_local_voxels(ids)
        with wp.ScopedDevice(self.dev_str):
            mjw.forward(self.m, self.d)
        o, _ = self._observe()
        self.hist[ids] = o[ids][:, None, :].expand(-1, self.history, -1)

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.reset_ids(torch.arange(self.n, device=self.dev))
        o, p = self._observe()
        return self.hist.clone(), p

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        m3 = self.regime == 3
        jq = s["jq"] - self._leg_offset() * self.scale[None, :]
        jv = s["jv"].clone()
        # EXACT mc_bridge_survival.py mask_arms=True parity during Regime 3 manipulation!
        if bool(m3.any()):
            jq_m = jq.clone()
            jq_m[:, self.arm_idx] = self.last_act[:, self.arm_idx] * self.scale[None, self.arm_idx]
            jv_m = jv.clone()
            jv_m[:, self.arm_idx] = 0.0
            jq = torch.where(m3[:, None], jq_m, jq)
            jv = torch.where(m3[:, None], jv_m, jv)
        s_obs = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s_obs, self.vel_w, self.facing)
        scan = height_scan(None, 0.0, s_obs, self.grid, self.stand, ground=self._ground_xy)
        obs_base = actor_obs(s_obs, cmd, self.last_act, scan)
        fs = foot_scan_obs(self.site_xpos[:, self.feet], s_obs["yaw"], self._ground_xy, self.site_z0)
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
                self.regime.float()[:, None] / 3.0,
                self.r0_stopped.float()[:, None],
                self.r3_squat_cur[:, None],
            ],
            dim=1,
        )
        return o_noisy, priv

    def _r3_upper_override(self) -> torch.Tensor:
        """Synthesize realistic True-FMP axe/pickaxe/sword swing & block-carry/squat upper-body target joint actions!"""
        m3 = self.regime == 3
        up = torch.zeros(self.n, len(UPPER), device=self.dev)
        if not bool(m3.any()):
            return up
        self.r3_phase = self.r3_phase + self.r3_freq * 2.0 * math.pi * self.dt
        ph = self.r3_phase
        # Overhead / diagonal chop & mine wave: wind-up (-1.35 sh_pitch, -0.45 waist_yaw) -> slam (+0.85 sh_pitch, +0.40 waist_yaw)
        sw = torch.sin(ph)
        sw2 = torch.cos(ph)
        # UPPER order (len 15): [waist_yaw(0), L_arm(1..7), R_arm(8..14)]
        # Compute directly in joint radians around default_q then divide by scale!
        q_up = self.default_q[self.up_idx][None, :].repeat(self.n, 1)
        is_swing = (self.r3_sub == 0) | (self.r3_sub == 2)
        # Waist yaw
        q_up[:, 0] = torch.where(is_swing, 0.45 * sw, 0.12 * sw2)
        # Left counter-balance arm (indices 1..7)
        q_up[:, 1] = torch.where(is_swing, 0.35 * sw, -0.35)
        q_up[:, 2] = torch.where(is_swing, 0.25 + 0.16 * sw2, 0.18)
        q_up[:, 4] = torch.where(is_swing, 0.50, 0.65)
        # Right swing/carry arm (indices 8..14)
        q_up[:, 8] = torch.where(is_swing, -0.45 - 1.15 * sw, -0.55 - 0.35 * sw2)   # right shoulder pitch (overhead -1.6 -> slam +0.7!)
        q_up[:, 9] = torch.where(is_swing, -0.28 + 0.32 * sw2, -0.15)               # right shoulder roll
        q_up[:, 10] = torch.where(is_swing, 0.35 * sw, 0.10)                        # right shoulder yaw
        q_up[:, 11] = torch.where(is_swing, 0.55 - 0.35 * sw, 0.75)                 # right elbow
        up = (q_up - self.default_q[self.up_idx][None, :]) / self.scale[self.up_idx][None, :].clamp(min=1e-4)
        return up.clamp(-3.5, 3.5)

    def step(self, action: torch.Tensor):
        raw = action.clamp(-8.0, 8.0)
        act_prev2 = self.prev_act
        act_prev1 = self.last_act
        self.prev_act = act_prev1
        self.last_act = raw

        self._update_local_voxels()
        m3 = self.regime == 3

        # Smooth squat & waist pitch tracking on Regime 3
        self.r3_squat_cur = self.r3_squat_cur + (self.r3_squat_tgt - self.r3_squat_cur).clamp(-0.018, 0.018)
        self.r3_pitch_cur = self.r3_pitch_cur + (self.r3_pitch_tgt - self.r3_pitch_cur).clamp(-0.012, 0.012)

        # Responsive precision balance filter (faster than old 0.45/0.16 flat filter so braking & recoil catches are crisp!)
        rx0, ry0 = self.qpos[:, 0], self.qpos[:, 1]
        gz0 = self._ground_xy(rx0[:, None], ry0[:, None]).squeeze(-1)
        s0 = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        agile = (self.r3_impulse_hold > 0) | (-s0["grav"][:, 2] < 0.90) | (self.speed > 0.85)
        jcap = torch.where(agile, torch.full((self.n,), 2.20, device=self.dev), torch.full((self.n,), 0.85, device=self.dev))[:, None]
        rcap = torch.where(agile, torch.full((self.n,), 0.85, device=self.dev), torch.full((self.n,), 0.34, device=self.dev))[:, None]
        delta = (raw - self.f_body).clamp(-jcap, jcap)
        rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
        self.f_body = self.f_body + delta * (rcap / rms).clamp(max=1.0)

        cmd_body = self.f_body + self._leg_offset()
        if bool(m3.any()):
            up_ov = self._r3_upper_override()
            cmd_body = cmd_body.clone()
            cmd_body_up = cmd_body[:, self.up_idx]
            cmd_body[:, self.up_idx] = torch.where(m3[:, None], up_ov, cmd_body_up)

        tgt_now = (self.default_q[None, :] + self.scale[None, :] * cmd_body).clamp(self.lo[None, :], self.hi[None, :])
        tgt = torch.where(self.use_delay[:, None], self.prev_tgt, tgt_now)
        self.prev_tgt.copy_(tgt_now)
        self.ctrl[:, :NB].copy_(tgt)

        # Inject realistic tool-recoil impulses on Regime 3 (simulating 300-750 N 25ms stone/oak impact on 35kg G1: 0.14..0.44 m/s kick!)
        hit_now = m3 & (self.ep_steps == self.r3_next_hit) & (self.dr_scale > 0.05)
        if bool(hit_now.any()):
            hi_ids = hit_now.nonzero().squeeze(-1)
            nh = len(hi_ids)
            sc = self.dr_scale
            yw_h = yaw_of(self.qpos[hi_ids, 3:7])
            is_sw_h = (self.r3_sub[hi_ids] == 0) | (self.r3_sub[hi_ids] == 2)
            dv_b = torch.where(is_sw_h, -(0.14 + 0.30 * torch.rand(nh, device=self.dev, generator=self.gen)), (torch.rand(nh, device=self.dev, generator=self.gen) - 0.5) * 0.22) * sc
            dv_l = (torch.rand(nh, device=self.dev, generator=self.gen) - 0.5) * 0.32 * sc
            c_h, s_h = torch.cos(yw_h), torch.sin(yw_h)
            self.qvel[hi_ids, 0] += c_h * dv_b - s_h * dv_l
            self.qvel[hi_ids, 1] += s_h * dv_b + c_h * dv_l
            self.qvel[hi_ids, 3] += (torch.rand(nh, device=self.dev, generator=self.gen) - 0.5) * 0.85 * sc
            self.qvel[hi_ids, 4] += (torch.rand(nh, device=self.dev, generator=self.gen) - 0.5) * 0.95 * sc
            self.r3_impulse_hold[hi_ids] = 22
            self.r3_next_hit[hi_ids] = self.ep_steps[hi_ids] + torch.randint(36, 68, (nh,), device=self.dev, generator=self.gen)
        self.r3_impulse_hold = (self.r3_impulse_hold - 1).clamp(min=0)

        with wp.ScopedDevice(self.dev_str):
            wp.capture_launch(self._graph)
        self.ep_steps += 1

        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        rx, ry, rz = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        vx, vy = self.qvel[:, 0], self.qvel[:, 1]
        gz = self._ground_xy(rx[:, None], ry[:, None]).squeeze(-1)
        rel_z = rz - gz
        tq = self.xquat[:, self.torso_bid]
        torso_up = (1.0 - 2.0 * (tq[:, 1].square() + tq[:, 2].square())).clamp(-1.0, 1.0)
        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)
        upright = torch.minimum(pelvis_up, torso_up).clamp(0.0, 1.0)
        tilt = torch.hypot(s["grav"][:, 0], s["grav"][:, 1])
        ang_xy = s["ang"][:, 0].square() + s["ang"][:, 1].square()
        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        v_sq = vx.square() + vy.square()
        v_err = (vx - self.vel_w[:, 0]).square() + (vy - self.vel_w[:, 1]).square()
        yaw_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        xy_drift = torch.hypot(rx - self.anchor_xy[:, 0], ry - self.anchor_xy[:, 1])
        q_def_err = (jq - self.default_q[None, :]).square().sum(-1)
        ar = (raw - act_prev1).square().sum(-1)
        aa = (raw - 2.0 * act_prev1 + act_prev2).square().sum(-1)
        jl = ((self.soft_lo[None, :] - jq).clamp(min=0.0) + (jq - self.soft_hi[None, :]).clamp(min=0.0)).sum(-1)
        arm_spread = (jq[:, self.sh_roll_idx].abs() - 0.35).clamp(min=0.0).square().sum(-1) + (-jq[:, self.sh_pitch_idx] - 0.75).clamp(min=0.0).square().sum(-1)
        leg_ar = (raw[:, :12] - act_prev1[:, :12]).square().sum(-1)
        leg_aa = (raw[:, :12] - 2.0 * act_prev1[:, :12] + act_prev2[:, :12]).square().sum(-1)

        r = torch.zeros(self.n, device=self.dev)
        failed = (upright < 0.48) | (rel_z < 0.36) | (tilt > 0.78) | (rx.abs() > 4.2) | (ry.abs() > 4.2)
        timed_out = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

        # ---- REGIME 0: HARD SPRINT-TO-STOP BRAKING ----
        m0 = self.regime == 0
        if bool(m0.any()):
            rows0 = m0.nonzero().squeeze(-1)
            just_stop = m0 & (~self.r0_stopped) & (self.ep_steps >= self.r0_stop_tick)
            if bool(just_stop.any()):
                self.r0_stopped[just_stop] = True
                self.vel_w[just_stop] = 0.0
                self.speed[just_stop] = 0.0
                self.anchor_xy[just_stop] = self.qpos[just_stop, :2]
                self.r0_max_drift[just_stop] = 0.0
            st0 = self.r0_stopped[rows0]
            dr0 = xy_drift[rows0]
            self.r0_max_drift[rows0] = torch.where(st0, torch.maximum(self.r0_max_drift[rows0], dr0), self.r0_max_drift[rows0])
            # Running phase: track sprint velocity cleanly; Stop phase: BRAKE HARD within <0.35m and lock dead-still!
            r_run0 = 4.5 * torch.exp(-v_err[rows0] / 0.12) - 3.0 * v_err[rows0] - 2.0 * yaw_err[rows0].square()
            ex_dr = (dr0 - 0.14).clamp(min=0.0)
            over_dr = (dr0 - 0.30).clamp(min=0.0)
            r_brk0 = (
                8.0 * torch.exp(-v_sq[rows0] / 0.015) - 9.0 * v_sq[rows0]
                + 5.5 * torch.exp(-ex_dr.square() / 0.035) - 16.0 * over_dr.square()
                + 2.2 * torch.exp(-q_def_err[rows0] / 0.45) * (v_sq[rows0] < 0.04).float()
                - 1.0 * s["ang"][rows0, 2].square() - 2.5 * yaw_err[rows0].square()
            )
            r[rows0] = (
                torch.where(st0, r_brk0, r_run0) + 2.5 * upright[rows0].square()
                - 4.0 * tilt[rows0].square() - 0.45 * ang_xy[rows0] - 1.5 * arm_spread[rows0]
                - 0.06 * ar[rows0] - 0.025 * aa[rows0] - 0.002 * jv[rows0].square().sum(-1) - 10.0 * jl[rows0]
            ) * self.dt
            timed_out[rows0] = (self.ep_steps[rows0] >= self.r0_stop_tick[rows0] + 135) & (~failed[rows0])

        # ---- REGIME 1: ZERO-DRIFT IN-PLACE TURNING ----
        m1 = self.regime == 1
        if bool(m1.any()):
            rows1 = m1.nonzero().squeeze(-1)
            ye1 = yaw_err[rows1]
            turning = ye1.abs() > 0.14
            turn_w = (torch.sign(ye1) * s["ang"][rows1, 2]).clamp(-0.6, 2.6)
            dr1_ex = (xy_drift[rows1] - 0.16).clamp(min=0.0)
            r_turn = (
                12.0 * turn_w + 5.0 * torch.exp(-ye1.square() / 0.35) - 6.0 * (turn_w < 0.45).float()
                + 2.5 * torch.exp(-dr1_ex.square() / 0.025) - 22.0 * dr1_ex.square()
            )
            r_hold = (
                8.0 * torch.exp(-v_sq[rows1] / 0.012) - 9.0 * v_sq[rows1]
                + 5.5 * torch.exp(-xy_drift[rows1].square() / 0.015) - 22.0 * xy_drift[rows1].square()
                + 4.5 * torch.exp(-ye1.square() / 0.04) - 1.2 * s["ang"][rows1, 2].square()
                + 1.8 * torch.exp(-q_def_err[rows1] / 0.40)
            )
            r[rows1] = (
                torch.where(turning, r_turn, r_hold) + 2.5 * upright[rows1].square()
                - 4.5 * tilt[rows1].square() - 0.45 * ang_xy[rows1] - 2.0 * arm_spread[rows1]
                - 0.05 * ar[rows1] - 0.02 * aa[rows1] - 0.0015 * jv[rows1].square().sum(-1) - 10.0 * jl[rows1]
            ) * self.dt
            # Resample next large yaw jump mid-episode!
            nxt1 = m1 & (self.ep_steps == self.r1_next_turn)
            if bool(nxt1.any()):
                nn1 = int(nxt1.sum())
                sgn = torch.where(torch.rand(nn1, device=self.dev, generator=self.gen) < 0.5, -1.0, 1.0)
                dy = sgn * (0.65 + 2.48 * torch.rand(nn1, device=self.dev, generator=self.gen))
                self.facing[nxt1] = s["yaw"][nxt1] + dy
                self.anchor_xy[nxt1] = self.qpos[nxt1, :2]
                self.r1_next_turn[nxt1] = self.ep_steps[nxt1] + torch.randint(90, 130, (nn1,), device=self.dev, generator=self.gen)
            timed_out[rows1] = (self.ep_steps[rows1] >= 300) & (~failed[rows1])

        # ---- REGIME 2: OMNIDIRECTIONAL PRECISION MICRO-STEPPING ----
        m2 = self.regime == 2
        if bool(m2.any()):
            rows2 = m2.nonzero().squeeze(-1)
            is_st2 = self.r2_sub[rows2] == 0
            spd2 = self.speed[rows2].clamp(min=1e-4)
            v_dot2 = (vx[rows2] * self.vel_w[rows2, 0] + vy[rows2] * self.vel_w[rows2, 1]) / spd2
            r_mv2 = (
                10.0 * torch.exp(-v_err[rows2] / 0.065) + 5.0 * torch.exp(-v_err[rows2] / 0.18)
                + 8.5 * v_dot2.clamp(-0.4, 0.75) - 14.0 * v_err[rows2] - 5.0 * (v_dot2 < 0.14).float()
                + 3.5 * torch.exp(-yaw_err[rows2].square() / 0.10) - 3.5 * yaw_err[rows2].square()
            )
            r_st2 = (
                8.5 * torch.exp(-v_sq[rows2] / 0.014) - 9.5 * v_sq[rows2]
                + 2.0 * torch.exp(-q_def_err[rows2] / 0.40) - 1.0 * s["ang"][rows2, 2].square()
                + 3.0 * torch.exp(-yaw_err[rows2].square() / 0.08)
            )
            r[rows2] = (
                torch.where(is_st2, r_st2, r_mv2) + 2.5 * upright[rows2].square()
                - 4.0 * tilt[rows2].square() - 0.45 * ang_xy[rows2] - 1.5 * arm_spread[rows2]
                - 0.04 * ar[rows2] - 0.015 * aa[rows2] - 0.0015 * jv[rows2].square().sum(-1) - 10.0 * jl[rows2]
            ) * self.dt
            nxt2 = m2 & (self.ep_steps == self.r2_next_cmd)
            if bool(nxt2.any()):
                self._sample_r2_cmd(nxt2.nonzero().squeeze(-1))
            timed_out[rows2] = (self.ep_steps[rows2] >= 320) & (~failed[rows2])

        # ---- REGIME 3: PLANTED TASK STANCE UNDER HEAVY UPPER-BODY SWINGS & RECOIL ----
        if bool(m3.any()):
            rows3 = m3.nonzero().squeeze(-1)
            is_pl3 = self.r3_sub[rows3] < 2
            dr3 = xy_drift[rows3]
            self.r3_max_drift[rows3] = torch.where(is_pl3, torch.maximum(self.r3_max_drift[rows3], dr3), self.r3_max_drift[rows3])
            r_pl3 = (
                5.0 * torch.exp(-dr3 / 0.22) + 5.0 * torch.exp(-dr3.square() / 0.025) - 12.0 * dr3.square()
                + 5.5 * torch.exp(-v_sq[rows3] / 0.030) - 6.0 * v_sq[rows3]
                + 3.8 * torch.exp(-yaw_err[rows3].square() / 0.10) - 4.0 * yaw_err[rows3].square()
            )
            r_fw3 = (
                6.0 * torch.exp(-v_err[rows3] / 0.055) - 7.5 * v_err[rows3]
                + 3.5 * torch.exp(-yaw_err[rows3].square() / 0.10) - 3.5 * yaw_err[rows3].square()
            )
            r[rows3] = (
                torch.where(is_pl3, r_pl3, r_fw3) + 4.2 * upright[rows3].square()
                - 8.0 * tilt[rows3].square() - 0.60 * ang_xy[rows3]
                - 0.05 * leg_ar[rows3] - 0.02 * leg_aa[rows3] - 0.0015 * jv[rows3, :12].square().sum(-1) - 10.0 * jl[rows3]
            ) * self.dt
            # Periodically vary squat/footwork commands
            nxt3 = m3 & (self.r3_sub == 2) & (self.ep_steps == self.r3_next_cmd)
            if bool(nxt3.any()):
                i3c = nxt3.nonzero().squeeze(-1); nc = len(i3c)
                stop_c = torch.rand(nc, device=self.dev, generator=self.gen) < 0.45
                vx3 = torch.where(stop_c, torch.zeros(nc, device=self.dev), (torch.rand(nc, device=self.dev, generator=self.gen) - 0.45) * 0.75)
                vy3 = torch.where(stop_c, torch.zeros(nc, device=self.dev), (torch.rand(nc, device=self.dev, generator=self.gen) - 0.50) * 0.50)
                yw3 = s["yaw"][i3c] + (torch.rand(nc, device=self.dev, generator=self.gen) - 0.5) * 0.85
                self.facing[i3c] = yw3
                c3, s3 = torch.cos(yw3), torch.sin(yw3)
                self.vel_w[i3c, 0] = c3 * vx3 - s3 * vy3
                self.vel_w[i3c, 1] = s3 * vx3 + c3 * vy3
                self.speed[i3c] = torch.hypot(vx3, vy3)
                self.r3_next_cmd[i3c] = self.ep_steps[i3c] + torch.randint(45, 85, (nc,), device=self.dev, generator=self.gen)
            timed_out[rows3] = (self.ep_steps[rows3] >= 280) & (~failed[rows3])

        # Fall penalty
        r = torch.where(failed, r - 12.0, r)
        done = failed | timed_out

        # Log diagnostics on completed episodes
        if bool(done.any()):
            d_ids = done.nonzero().squeeze(-1)
            d_reg = self.regime[d_ids]
            d0 = d_ids[d_reg == 0]
            if len(d0) > 0:
                self.m_r0_fell.extend(failed[d0].float().cpu().tolist())
                ok0 = d0[~failed[d0]]
                if len(ok0) > 0:
                    self.m_r0_drift.extend(self.r0_max_drift[ok0].cpu().tolist())
                    self.m_r0_endv.extend(torch.hypot(vx[ok0], vy[ok0]).cpu().tolist())
            d1 = d_ids[d_reg == 1]
            if len(d1) > 0:
                self.m_r1_fell.extend(failed[d1].float().cpu().tolist())
                ok1 = d1[~failed[d1]]
                if len(ok1) > 0:
                    self.m_r1_yerr.extend(yaw_err[ok1].abs().cpu().tolist())
                    self.m_r1_drift.extend(xy_drift[ok1].cpu().tolist())
            d2 = d_ids[d_reg == 2]
            if len(d2) > 0:
                self.m_r2_fell.extend(failed[d2].float().cpu().tolist())
            d3 = d_ids[d_reg == 3]
            if len(d3) > 0:
                self.m_r3_fell.extend(failed[d3].float().cpu().tolist())
                ok3 = d3[(~failed[d3]) & (self.r3_sub[d3] < 2)]
                if len(ok3) > 0:
                    self.m_r3_drift.extend(self.r3_max_drift[ok3].cpu().tolist())

        # Sample step-level back/side velocity tracking on Regime 2
        if int(self.ep_steps[0].item()) % 10 == 0:
            m2b = (self.regime == 2) & (self.r2_sub == 1)
            m2s = (self.regime == 2) & (self.r2_sub == 2)
            c_y, s_y = torch.cos(s["yaw"]), torch.sin(s["yaw"])
            vb_x = c_y * vx + s_y * vy
            vb_y = -s_y * vx + c_y * vy
            if bool(m2b.any()):
                self.m_r2_backv.append(float(vb_x[m2b].mean().item()))
            if bool(m2s.any()):
                self.m_r2_sidev.append(float(vb_y[m2s].abs().mean().item()))

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="opus55_w6_precision_balance/v1_balance")
    ap.add_argument("--init", default="checkpoints/gold_p28_astar_mountain_20261213/model_final.pt")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--init-std", type=float, default=0.14)
    ap.add_argument("--max-std", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=6101)
    ap.add_argument("--vram-gb", type=float, default=44.0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.502, args.vram_gb / tot))

    env = PrecisionBalanceEnv(n=args.envs, device="cuda:0", seed=args.seed)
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
        revo2=True, precision_balance=True,
    )
    (out_dir / "args.json").write_text(json.dumps(save_args, indent=2))
    print(f"W6_PRECISION_BALANCE [{args.name}]: init={args.init}, envs={args.envs}, T={args.horizon}, iters={args.iters}", flush=True)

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
                bst[t] = st_s
                breg[t] = env.regime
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
                    loss = surr - 0.0020 * ent + vloss + 0.01 * bal_l.float() + 0.25 * any_l.float()
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        # Smooth std anneal -> 0.07 in second half for razor-sharp deterministic deployment!
        frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.35) / 0.65)
        std_cap = 0.07 + (args.max_std - 0.07) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.05), math.log(max(0.06, std_cap)))

        if it % 10 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mean_fn = lambda xs: float(np.mean(xs)) if xs else 0.0
            print(
                f"W6-BAL it {it:3d}/{args.iters} {mins:4.1f}m dr={env.dr_scale:.2f} std={float(student.log_std.exp().mean()):.2f} "
                f"BRK[dr={mean_fn(env.m_r0_drift):.2f}m v={mean_fn(env.m_r0_endv):.2f} fall={100*mean_fn(env.m_r0_fell):2.0f}%] "
                f"TRN[ye={mean_fn(env.m_r1_yerr):.2f} dr={mean_fn(env.m_r1_drift):.2f}m fall={100*mean_fn(env.m_r1_fell):2.0f}%] "
                f"OMN[bk={mean_fn(env.m_r2_backv):+.2f} sd={mean_fn(env.m_r2_sidev):.2f} fall={100*mean_fn(env.m_r2_fell):2.0f}%] "
                f"MNP[dr={mean_fn(env.m_r3_drift):.2f}m fall={100*mean_fn(env.m_r3_fell):2.0f}%]",
                flush=True,
            )
            for buf in (env.m_r0_drift, env.m_r0_endv, env.m_r0_fell, env.m_r1_yerr, env.m_r1_drift, env.m_r1_fell, env.m_r2_backv, env.m_r2_sidev, env.m_r2_fell, env.m_r3_drift, env.m_r3_fell):
                buf.clear()

        if it % 40 == 0:
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / "model_latest.pt")
        if it in (100, 150):
            torch.save({"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}, out_dir / f"model_it{it}.pt")

    torch.save({"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}, out_dir / "model_final.pt")
    print(f"=== W6_PRECISION_BALANCE_DONE -> {out_dir / 'model_final.pt'} ===", flush=True)


if __name__ == "__main__":
    main()
