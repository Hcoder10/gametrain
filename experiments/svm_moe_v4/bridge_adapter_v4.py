"""Drop-in deployable adapter for `SVM-LoopedMoE v4` inside `gameborn/mc_bridge_survival.py`.

Wraps:
  - `UnifiedSVMActorV4` (12.89M, 2x weight-tied packed soft-gated Looped-MoE + unpooled 8x8 EgoMap CNN)
  - `TorsoDepthCameraV4` (58x87 D435i raycast against the nearest <=24 solid Minecraft boxes + FK self-occlusion)
  - `CausalDepthEgoMapV4` (exposure-time pose-aligned 32x32 @ 10 cm rolling 5-ch ego map)
  - `LagSensorFeedV4` (matches training's 3-tick / 60 ms torso camera lag, or 0-tick if desired)
  - `GenCoordRep` + `DiffFK` built from the exact canonical 29-DoF G1 skeleton (matching `SvmBoxSim24V3`)

Runs on either `cpu` (4 threads, ~5-7 ms/tick total) or `cuda:0` (<1 ms/tick), with ZERO privileged
voxels and ZERO reference motions.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from gameborn import spec as gspec
from gameborn.wbc import NB
from experiments.supervisualmimic.kinematics import DiffFK, quat_apply
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe_v4.camera_v4 import (
    CausalDepthEgoMapV4,
    LagSensorFeedV4,
    TorsoDepthCameraV4,
)
from experiments.svm_moe_v4.dataset_v4 import DIRECTION_DIM
from experiments.svm_moe_v4.eval_v4 import load_v4_actor
from experiments.svm_moe_v4.mc_cmd_v4 import (
    MAX_BOXES_V4,
    MC_BLOCK_M,
    heading_from_quat_np,
    select_nearest_pool_boxes,
    wrap_pi_np,
)


class SVMV4BridgeAdapter:
    """Single-robot stateful 50 Hz visual locomotion adapter for live PaperMC <-> MuJoCo."""

    def __init__(
        self,
        ckpt_path: str | Path,
        qadr: np.ndarray,
        vadr: np.ndarray,
        default_q: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        decimation: int,
        dt: float = 0.02,
        device: torch.device = torch.device("cpu"),
        cam_lag: int = 3,
    ) -> None:
        self.dev = device
        self.cam_lag = int(cam_lag)
        self.qadr = np.asarray(qadr[:NB], dtype=np.int32)
        self.vadr = np.asarray(vadr[:NB], dtype=np.int32)

        # Build canonical 29-DoF G1 model for exact DiffFK body/joint parity with SvmBoxSim24V3!
        g1 = gspec.build("g1", real_g1_pd=True)
        m = g1.model
        pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        in_tree = {pelvis_id}
        body_names = ["pelvis"]
        for bid in range(pelvis_id + 1, m.nbody):
            if int(m.body_parentid[bid]) in in_tree:
                in_tree.add(bid)
                body_names.append(m.body(bid).name)
        joint_names = [m.joint(i).name for i in range(1, 1 + NB)]

        self.fk = DiffFK(m, body_names, joint_names).to(device)
        self.cam = TorsoDepthCameraV4(body_names, self.fk).to(device)
        self.rep = GenCoordRep(
            NB,
            default_q[:NB].to(device),
            lo[:NB].to(device),
            hi[:NB].to(device),
            self.fk,
            dt=float(dt),
            decimation=int(decimation),
        ).to(device)
        mg_dim = NUM_GOAL_FRAMES * (2 * NB + 9)
        self.actor, self.meta = load_v4_actor(str(ckpt_path), self.rep.proprio_dim, mg_dim, NB, device)
        self.actor.eval()
        self.hist_len = int(self.actor.history_len)
        self.emap = CausalDepthEgoMapV4(1, device=device) if self.actor.use_egomap else None
        self.feed = LagSensorFeedV4(lag=(self.cam_lag, self.cam_lag))
        self.eye_cmd = torch.eye(DIRECTION_DIM, device=device)
        self.ids0 = torch.zeros(1, dtype=torch.long, device=device)

        self.hist: torch.Tensor | None = None
        self.prev_act = torch.zeros(1, NB, device=device)
        # Shift depth-camera ground plane 2.5 MC blocks below standing floor (matches SVM-v5 Z_BASE_V5 = 1.8308 m)
        # so sheer drop-offs, 1-block guardrailless edges, and pits render as true depth cliffs!
        self.drop_depth: float = 2.5 * MC_BLOCK_M
        self.floor_ref: float = 0.0
        self.z_ref: float = -self.drop_depth
        self._lvl_cand: float = 0.0
        self._lvl_streak: int = 0
        self.last_cmd_idx: int = 0
        self._cmd_hold: int = 0
        self._is_run: bool = False
        self._close_slow: bool = False
        self._turn_state: int = 0  # -2=R90, -1=R45, 0=FWD, +1=L45, +2=L90
        self._need_feed_reseed: bool = False
        self.initialized: bool = False

    def reset(self) -> None:
        self.initialized = False
        self.hist = None
        self.prev_act.zero_()
        self._lvl_streak = 0
        self._cmd_hold = 0
        self._is_run = False
        self._close_slow = False
        self._turn_state = 0
        self._need_feed_reseed = False

    def on_origin_shift(self, dx_s: float, dy_s: float, dz_s: float) -> None:
        """Handle _load_patch origin shift WITHOUT wiping translation-invariant proprio history!"""
        if (not self.initialized) or (abs(dx_s) < 1e-6 and abs(dy_s) < 1e-6 and abs(dz_s) < 1e-6):
            return
        self.floor_ref += float(dz_s)
        self.z_ref += float(dz_s)
        self._need_feed_reseed = True

    def _select_cmd_with_hysteresis(
        self, des_vx: float, des_vy: float, des_yaw: float, robot_yaw: float, v_act: float, step_ahead: bool
    ) -> int:
        """Map desired world velocity to active PHP-5 discrete command (0..10) with hysteresis + min-hold."""
        spd = math.hypot(des_vx, des_vy)
        if spd < 0.18:
            self._is_run = False
            self._close_slow = False
            self._turn_state = 0
            self._cmd_hold = 0
            err = wrap_pi_np(des_yaw - robot_yaw)
            if abs(err) < 0.55:
                return 0
            return 3 if err > 0.0 else 5

        move_yaw = math.atan2(des_vy, des_vx)
        err = wrap_pi_np(move_yaw - robot_yaw)
        ae = abs(err)
        sgn = 1 if err >= 0.0 else -1

        # Close-slow-step hysteresis: prefer PHP-5 low_climb (cmd=1, 100% mc_block_close) from standstill before a step
        if step_ahead:
            if (not self._close_slow) and v_act < 0.42:
                self._close_slow = True
            elif self._close_slow and v_act > 0.62:
                self._close_slow = False
        else:
            self._close_slow = False

        # Walk vs run hysteresis
        if self._close_slow:
            self._is_run = False
        elif (not self._is_run) and spd >= 1.05:
            self._is_run = True
        elif self._is_run and spd < 0.88:
            self._is_run = False

        # Turn-bucket hysteresis (matches mc_cmd_v4 training 0.28/0.82 rad without ledge chatter!)
        ts = self._turn_state
        if ts != 0 and (ts * sgn < 0) and ae > 0.18:
            ts = 0
        mag = abs(ts)
        if mag == 0:
            if ae >= 0.85:
                mag = 2
            elif ae >= 0.32:
                mag = 1
        elif mag == 1:
            if ae >= 0.85:
                mag = 2
            elif ae < 0.18:
                mag = 0
        else:
            if ae < 0.18:
                mag = 0
            elif ae < 0.62:
                mag = 1
        new_ts = sgn * mag if mag > 0 else 0

        # Drop run hysteresis whenever turning >= 45 deg bucket so we don't latch 1.57 m/s R_L45/R_R45 wide arcs!
        if mag >= 1:
            self._is_run = False
        base = 6 if (self._is_run and mag == 0) else 1
        if mag == 0:
            cand = base
        elif mag == 1:
            cand = base + (1 if new_ts > 0 else 3)
        else:
            cand = base + (2 if new_ts > 0 else 4)

        # Hold non-stop commands for >= 4 ticks (0.08 s) unless facing reversed sharply (> 1.0 rad)
        if cand != self.last_cmd_idx and self.last_cmd_idx != 0 and self._cmd_hold < 4 and ae < 1.0:
            self._cmd_hold += 1
            return self.last_cmd_idx
        self._turn_state = new_ts
        self._cmd_hold = 1 if cand != self.last_cmd_idx else self._cmd_hold + 1
        return cand

    @torch.no_grad()
    def _extract_state(self, d: mujoco.MjData, z_ref: float):
        rpos = torch.tensor([[float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2]) - z_ref]], dtype=torch.float32, device=self.dev)
        rquat = torch.tensor([[float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])]], dtype=torch.float32, device=self.dev)
        rlv = torch.tensor([[float(d.qvel[0]), float(d.qvel[1]), float(d.qvel[2])]], dtype=torch.float32, device=self.dev)
        rav_body = torch.tensor([[float(d.qvel[3]), float(d.qvel[4]), float(d.qvel[5])]], dtype=torch.float32, device=self.dev)
        rav_world = quat_apply(rquat, rav_body)
        qj = torch.tensor(np.asarray(d.qpos[self.qadr], dtype=np.float32)[None, :], device=self.dev)
        vj = torch.tensor(np.asarray(d.qvel[self.vadr], dtype=np.float32)[None, :], device=self.dev)
        return rpos, rquat, rlv, rav_world, qj, vj

    @torch.no_grad()
    def observe_only(self, d: mujoco.MjData, prev_action: torch.Tensor, floor_z: float) -> None:
        """Keep proprio history & pose-aligned feed warm even while a specialist policy (getup/manip/balance) is active."""
        self.last_cmd_idx = 0; self._cmd_hold = 0; self._turn_state = 0; self._is_run = False; self._close_slow = False
        if (not self.initialized) or abs(float(floor_z) - self.floor_ref) > 0.30:
            self.floor_ref = float(floor_z)
            self.z_ref = self.floor_ref - self.drop_depth
            self.prev_act.copy_(prev_action[:1, :NB].to(self.dev).clamp(-4.0, 4.0))
            rpos, rquat, rlv, rav, qj, vj = self._extract_state(d, self.z_ref)
            aux, rs = self.rep.represent(rpos, rquat, rlv, rav, qj, vj)
            p0 = self.rep.proprio(rs, self.prev_act, noisy=False)
            self.hist = p0[:, None, :].expand(1, self.hist_len, -1).clone()
            self.feed.begin(aux[:, None, :].expand(1, self.cam_lag + 1, -1), qj[:, None, :].expand(1, self.cam_lag + 1, -1))
            if self.emap is not None:
                self.emap.reset(self.ids0, aux[:, :2])
            self.initialized = True
            return
        self.prev_act.copy_(prev_action[:1, :NB].to(self.dev).clamp(-4.0, 4.0))
        rpos, rquat, rlv, rav, qj, vj = self._extract_state(d, self.z_ref)
        aux, rs = self.rep.represent(rpos, rquat, rlv, rav, qj, vj)
        p_new = self.rep.proprio(rs, self.prev_act, noisy=False)
        assert self.hist is not None
        self.hist = torch.cat([self.hist[:, 1:], p_new[:, None, :]], dim=1)
        if self._need_feed_reseed:
            self.feed.begin(aux[:, None, :].expand(1, self.cam_lag + 1, -1), qj[:, None, :].expand(1, self.cam_lag + 1, -1))
            if self.emap is not None:
                self.emap.reset(self.ids0, aux[:, :2])
            self._need_feed_reseed = False
        else:
            self.feed.advance(aux, qj)

    @torch.no_grad()
    def act(
        self,
        d: mujoco.MjData,
        pool_pos: np.ndarray,
        pool_half: np.ndarray,
        vel_w_xy: tuple[float, float],
        des_yaw: float,
        floor_z: float,
        prev_action: torch.Tensor,
        step_ahead: bool = False,
    ) -> torch.Tensor:
        """Compute one 29-DoF action tensor `(1, 29)` using pure causal depth + EgoMap."""
        # Reset z_ref cleanly if robot stepped onto a drastically different elevation tier
        rx, ry, rz = float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2])
        yaw = heading_from_quat_np(d.qpos[3:7])

        # Keep z_ref stable during a climb; re-anchor immediately on large jumps (>1.25m)
        # or smoothly once upright & settled on a new elevation tier for ~0.36s (frees all 24 box slots!).
        fz = float(floor_z)
        qw, qx, qy, qz = float(d.qpos[3]), float(d.qpos[4]), float(d.qpos[5]), float(d.qpos[6])
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        reanchor_z = False
        dz_shift = 0.0
        if not self.initialized:
            self.floor_ref = fz
            self.z_ref = self.floor_ref - self.drop_depth
            self._lvl_streak = 0
        elif abs(fz - self.floor_ref) > 1.25:
            dz_shift = fz - self.floor_ref
            self.floor_ref = fz
            self.z_ref = self.floor_ref - self.drop_depth
            self._lvl_streak = 0
            reanchor_z = True
        elif abs(fz - self.floor_ref) > 0.25 and up_z > 0.80:
            if abs(fz - self._lvl_cand) < 0.08:
                self._lvl_streak += 1
            else:
                self._lvl_cand = fz
                self._lvl_streak = 1
            if self._lvl_streak >= 18:
                dz_shift = fz - self.floor_ref
                self.floor_ref = fz
                self.z_ref = self.floor_ref - self.drop_depth
                self._lvl_streak = 0
                reanchor_z = True
        else:
            self._lvl_streak = 0

        bx_np, z_used = select_nearest_pool_boxes(
            pool_pos, pool_half, rx, ry, rz, yaw, self.floor_ref, MAX_BOXES_V4, drop_depth=self.drop_depth
        )
        bx = torch.from_numpy(bx_np).to(self.dev)[None, :, :]

        rpos, rquat, rlv, rav, qj, vj = self._extract_state(d, z_used)
        aux, rs = self.rep.represent(rpos, rquat, rlv, rav, qj, vj)
        self.prev_act.copy_(prev_action[:1, :NB].to(self.dev).clamp(-4.0, 4.0))
        p_now = self.rep.proprio(rs, self.prev_act, noisy=False)

        if not self.initialized or self.hist is None:
            self.hist = p_now[:, None, :].expand(1, self.hist_len, -1).clone()
            self.feed.begin(aux[:, None, :].expand(1, self.cam_lag + 1, -1), qj[:, None, :].expand(1, self.cam_lag + 1, -1))
            if self.emap is not None:
                self.emap.reset(self.ids0, aux[:, :2])
            self.initialized = True
        else:
            # GenCoordRep.proprio is Z-invariant; on smooth z_ref re-anchor keep proprio history intact
            # and re-seed the lagged camera pose ring + EgoMap in the new shifted Z frame!
            self.hist = torch.cat([self.hist[:, 1:], p_now[:, None, :]], dim=1)
            if self._need_feed_reseed:
                self.feed.begin(aux[:, None, :].expand(1, self.cam_lag + 1, -1), qj[:, None, :].expand(1, self.cam_lag + 1, -1))
                if self.emap is not None:
                    self.emap.reset(self.ids0, aux[:, :2])
                self._need_feed_reseed = False
            elif reanchor_z:
                self.feed.begin(aux[:, None, :].expand(1, self.cam_lag + 1, -1), qj[:, None, :].expand(1, self.cam_lag + 1, -1))
                if self.emap is not None and abs(dz_shift) > 1e-6:
                    self.emap.floor_z.sub_(dz_shift)
                    self.emap.ceil_z.sub_(dz_shift)
            else:
                self.feed.advance(aux, qj)

        aux_e, qj_e, _ = self.feed.read(fixed_lag=self.cam_lag)
        dep1, zm, ve, cpos_e, rdir_e = self.cam.render(aux_e, qj_e, bx, noisy=False)
        em5 = None
        if self.emap is not None:
            self.emap.update(rpos, cpos_e, rdir_e, zm, ve, self.cam.ray_cos)
            em5 = self.emap.query_ego(rpos, rquat)

        v_act = math.hypot(float(d.qvel[0]), float(d.qvel[1]))
        cmd_i = self._select_cmd_with_hysteresis(
            float(vel_w_xy[0]), float(vel_w_xy[1]), float(des_yaw), yaw, v_act, step_ahead
        )
        self.last_cmd_idx = cmd_i
        cmd_oh = self.eye_cmd[cmd_i : cmd_i + 1]
        act = self.actor.act_vision(self.hist, dep1, cmd_oh, em5).float().clamp(-4.0, 4.0)
        return act
