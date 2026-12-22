"""Privileged task experts (teachers) for RealSystem1Env, vectorised over worlds.

Every expert reads privileged state (true root pose, object poses, mechanism angles) but acts ONLY through
env.step(action) with the 41-dim action, inside the env's SafeActionFilter: legs + waist roll/pitch come from the
whole-body controller (gameborn/wbc.py) given a locomotion command; waist yaw + arms follow joint-space / IK targets
moved at a bounded rate; hands come from the task logic. The raw action is made filter-feasible (wbc.feasible).

Teacher API (for DAgger: the phase is re-derived from the current state every step, so it can take over from any state
a student visits; the only memory is the gait clock and the chop swing direction, both of which are self-correcting):

    from gameborn.experts import make_teacher
    teacher = make_teacher(env, tasks=("door", "chop"))   # env: RealSystem1Env
    teacher.reset(mask)                                    # (n,) bool, call for worlds the env just reset (done)
    a = teacher.act(env)                                   # (n, 41) action for the current env state
"""
from __future__ import annotations

import math
import os

import mujoco
import numpy as np
import torch

from . import wbc as W
from .real_env import (NB, STAND, T_BUILD, T_CHEST, T_CHOP, T_CRAFT, T_DOOR, T_FURNACE, T_SWORD, TASK_NAMES)
from .workstations import STATION_POS

DEFAULT_WBC = os.environ.get("GAMEBORN_STAND_WBC", "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/best.pt")  # MLP WBC
DEFAULT_WALKER = "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker.pt"
ARM_J = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _qrot(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """(3,) unit axis, (n,) angle -> (n, 3, 3) rotation matrices (Rodrigues)."""
    x, y, z = axis.tolist()
    K = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=ang.dtype, device=ang.device)
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=ang.device) + s * K + (1 - c) * (K @ K)


def _q2m(q) -> torch.Tensor:
    w, x, y, z = [float(v) for v in q]
    return torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class TorchFK:
    """Batched forward kinematics pelvis -> grasp site for each arm (torch twin of the MuJoCo chain), with a
    finite-difference damped-least-squares IK on the arm joints. Joint vectors are the 29 absolute body joint angles."""

    def __init__(self, robot, device):
        m = robot.model
        J = list(robot.joint_names)
        pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.dev = device
        self.chains = []
        for side in (0, 1):
            site = int(robot.grasp_site[side])
            b = int(m.site_bodyid[site])
            links = []
            while b != pel:
                jn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt) if m.jnt_bodyid[j] == b]
                ji = J.index(jn[0]) if jn and jn[0] in J else None
                ax = torch.tensor(m.jnt_axis[[j for j in range(m.njnt) if m.jnt_bodyid[j] == b][0]], dtype=torch.float32) if ji is not None else None
                links.append((torch.tensor(m.body_pos[b], dtype=torch.float32, device=device), _q2m(m.body_quat[b]).to(device), ax, ji))
                b = int(m.body_parentid[b])
            links.reverse()
            self.chains.append(dict(links=links, site=torch.tensor(m.site_pos[site], dtype=torch.float32, device=device),
                                    site_R=_q2m(m.site_quat[site]).to(device)))
        self.arm = [[J.index(f"{s}_{j}_joint") for j in ARM_J] for s in ("left", "right")]

    def fk(self, q: torch.Tensor, side: int):
        n = q.shape[0]
        R = torch.eye(3, device=q.device).expand(n, 3, 3)
        p = torch.zeros(n, 3, device=q.device)
        ch = self.chains[side]
        for pos, Rb, ax, ji in ch["links"]:
            p = p + (R @ pos)
            R = R @ Rb
            if ji is not None:
                R = R @ _qrot(ax, q[:, ji])
        return p + R @ ch["site"], R @ ch["site_R"]

    def ik(self, q: torch.Tensor, side: int, target: torch.Tensor, joints=5, iters=4, lam=1e-3, step=0.15,
           R_target: torch.Tensor | None = None, w_rot: float = 0.0):
        """Few DLS iterations from q (n, 29) toward the grasp-site target (n, 3) in the pelvis frame. Optionally also
        an orientation target (n, 3, 3) with weight w_rot (uses 7 joints). Returns the new q and the position error."""
        idx = self.arm[side][:joints]
        q = q.clone()
        eps = 1e-3
        for _ in range(iters):
            p, R = self.fk(q, side)
            err = target - p
            if R_target is not None and w_rot > 0:
                Re = R_target @ R.transpose(1, 2)
                rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
                err = torch.cat([err, w_rot * rv], 1)
            cols = []
            for j in idx:
                qp = q.clone()
                qp[:, j] += eps
                pp, Rp = self.fk(qp, side)
                c = (pp - p) / eps
                if R_target is not None and w_rot > 0:
                    dR = Rp @ R.transpose(1, 2)
                    w = 0.5 * torch.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / eps
                    c = torch.cat([c, w_rot * w], 1)
                cols.append(c)
            Jm = torch.stack(cols, 2)                                   # (n, m, k)
            A = Jm @ Jm.transpose(1, 2) + lam * torch.eye(Jm.shape[1], device=q.device)
            dq = (Jm.transpose(1, 2) @ torch.linalg.solve(A, err[..., None])).squeeze(-1)
            q[:, idx] += dq.clamp(-step, step)
        p, _ = self.fk(q, side)
        return q, (target - p).norm(dim=1)


class ArmIK:
    """CPU damped-least-squares IK on the robot model (pelvis at the origin, standing pose), used to precompute
    joint-space arm poses for hand-position targets given relative to the root."""

    def __init__(self, robot):
        self.r, self.m = robot, robot.model
        self.d = mujoco.MjData(self.m)
        J = list(robot.joint_names)
        self.J = J
        self.arm = {s: [J.index(f"{s}_{j}_joint") for j in ARM_J] for s in ("left", "right")}

    def _set(self, q):
        r, d = self.r, self.d
        d.qpos[:] = r.init_qpos
        d.qpos[0:3] = [0, 0, r.init_qpos[2]]
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[r.qadr] = q
        mujoco.mj_forward(self.m, d)

    def solve(self, side, target, q0=None, iters=150, n_joints=5):
        r, m, d = self.r, self.m, self.d
        q = (r.default_q if q0 is None else q0).copy()
        s = int(r.grasp_site[0 if side == "left" else 1])
        idx = self.arm[side][:n_joints]
        for _ in range(iters):
            self._set(q)
            err = np.asarray(target, dtype=float) - d.site_xpos[s]
            jp = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, None, s)
            Jm = jp[:, [int(r.vadr[i]) for i in idx]]
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-3 * np.eye(3), err)
            q[idx] += np.clip(dq, -0.1, 0.1)
            q = np.clip(q, r.target_lo, r.target_hi)
        self._set(q)
        return q, float(np.linalg.norm(np.asarray(target) - d.site_xpos[s]))


class Teacher:
    def __init__(self, env, tasks=None, wbc_path: str | None = None):
        self.env = env
        e = env
        self.dev = e.dev
        self.tasks = [TASK_NAMES.index(t) if isinstance(t, str) else int(t) for t in (tasks or TASK_NAMES)]
        self.kind = os.environ.get("GAMEBORN_WBC_KIND", "walker")
        if self.kind == "walker":   # the PPO-finetuned G1 walker (gameborn.wbc.WalkerWBC)
            self.wbc_path = wbc_path or os.environ.get("GAMEBORN_WBC") or DEFAULT_WALKER
            self.wbc = W.WalkerWBC(e, self.wbc_path)
        else:
            self.wbc_path = wbc_path or DEFAULT_WBC
            self.wbc = W.WBC(e, W.load_wbc(self.wbc_path, e.dev))
        self._face = torch.zeros(e.n, device=e.dev)
        # standing balance under arm swings: the MLP WBC (trained with randomised arms + sword swings) takes over from
        # the walker while a world stands and swings (chop); the walker does all walking
        self.wbc_stand = None
        if self.kind == "walker" and os.path.exists(DEFAULT_WBC) and os.environ.get("GAMEBORN_CHOP_WBC", "walker") == "mlp":
            self.wbc_stand = W.WBC(e, W.load_wbc(DEFAULT_WBC, e.dev))
        self._stand = torch.zeros(e.n, dtype=torch.bool, device=e.dev)
        self.J = list(e.robot.joint_names)
        self.dq, self.sc = e.default_q, e.scale
        self.up_idx = torch.tensor(W.UPPER, device=self.dev)
        n = e.n
        self.swing_to_cut = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.ik = ArmIK(e.robot)
        self.fk = TorchFK(e.robot, self.dev)
        self.waist = torch.tensor([12, 13, 14], device=self.dev)
        self._poses()

    # ------------------------------------------------------------------------------------------------ poses
    def upper_from(self, q_full: np.ndarray | torch.Tensor) -> torch.Tensor:
        q = torch.as_tensor(np.asarray(q_full), dtype=torch.float32, device=self.dev)
        return ((q - self.dq) / self.sc)[self.up_idx]

    def pose(self, d: dict, base: torch.Tensor | None = None) -> torch.Tensor:
        """joint-name -> angle (rad) overrides on top of `base` (upper action units, default the stand pose)."""
        a = torch.zeros(NB, device=self.dev)
        if base is not None:
            a[self.up_idx] = base
        for k, v in d.items():
            j = self.J.index(k)
            a[j] = (v - self.dq[j]) / self.sc[j]
        return a[self.up_idx]

    def _poses(self):
        e, ik = self.env, self.ik
        self.P_default = torch.zeros(W.UP_DIM, device=self.dev)
        # door: both hands forward at push-bar height, palms leading
        q = e.robot.default_q.copy()
        q, _ = ik.solve("left", (0.42, 0.20, 0.92), q)
        q, _ = ik.solve("right", (0.42, -0.20, 0.92), q)
        self.P_door = self.upper_from(q)
        self.P_door_palm, self.door_ik_err = self._palm_push_pose()
        # chop: sword guard (the reset pose), overhead wind-up and the downward cut (the env's physics-test slash)
        self.P_guard = e.sw_arm_a[self.up_idx].clone()
        variant = os.environ.get("GAMEBORN_CHOP", "small")
        if variant.startswith("custom:"):  # "custom:sp,el,wy,ro;sp,el,wy,ro" (wind; cut), radians
            w, c = [[float(x) for x in part.split(",")] for part in variant[7:].split(";")]
            nm = ("right_shoulder_pitch_joint", "right_elbow_joint", "waist_yaw_joint", "right_shoulder_roll_joint")
            self.P_wind = self.pose(dict(zip(nm, w)), self.P_guard)
            self.P_cut = self.pose(dict(zip(nm, c)), self.P_guard)
        elif variant == "overhead":  # raise the blade high, then bring it straight down onto the log top
            self.P_wind = self.pose({"right_shoulder_pitch_joint": -2.4, "right_elbow_joint": 0.6, "waist_yaw_joint": 0.0,
                                     "right_shoulder_roll_joint": -0.15}, self.P_guard)
            self.P_cut = self.pose({"right_shoulder_pitch_joint": -0.7, "right_elbow_joint": 0.3, "waist_yaw_joint": 0.0,
                                    "right_shoulder_roll_joint": -0.15}, self.P_guard)
        elif variant == "small":  # the physics-test sweep with half the waist twist
            self.P_wind = self.pose({"right_shoulder_pitch_joint": 1.0, "right_elbow_joint": 0.3, "waist_yaw_joint": 0.3,
                                     "right_shoulder_roll_joint": -0.7}, self.P_guard)
            self.P_cut = self.pose({"right_shoulder_pitch_joint": -0.6, "right_elbow_joint": 0.9, "waist_yaw_joint": -0.25,
                                    "right_shoulder_roll_joint": 0.0}, self.P_guard)
        else:  # the physics test's full-body sweep (tests/test_real_contact.py)
            self.P_wind = self.pose({"right_shoulder_pitch_joint": 1.0, "right_elbow_joint": 0.3, "waist_yaw_joint": 0.6,
                                     "right_shoulder_roll_joint": -0.7}, self.P_guard)
            self.P_cut = self.pose({"right_shoulder_pitch_joint": -0.6, "right_elbow_joint": 0.9, "waist_yaw_joint": -0.5,
                                    "right_shoulder_roll_joint": 0.0}, self.P_guard)
        # two-hand squeeze grasp: palms vertical facing each other, fingers forward (right = the physics tests'
        # PALM_VERTICAL, left mirrored); orientation targets in the pelvis frame
        pv = {"shoulder_pitch": -0.45, "elbow": 0.8, "wrist_roll": 0.3, "wrist_pitch": -0.4}
        q = torch.tensor(e.robot.default_q, dtype=torch.float32, device=self.dev).clone()
        for k, v in pv.items():
            q[self.J.index(f"right_{k}_joint")] = v
            q[self.J.index(f"left_{k}_joint")] = -v if k in ("wrist_roll",) else v
        q = q[None]
        self.R_palm = [self.fk.fk(q, 0)[1][0], self.fk.fk(q, 1)[1][0]]
        self.q_pv = q[0]


    def _palm_push_pose(self):
        """Both palms flat facing +x (forward), fingers up, palm centres at push-bar height in front of the chest;
        solved once with the torch IK (pelvis frame, standing pose). Returns (upper action units, (2,) residual m)."""
        e = self.env
        dev = self.dev
        z_rel = float(os.environ.get("GAMEBORN_DOOR_PALM_Z", 0.85)) - float(e.stand_z)
        x_rel = float(os.environ.get("GAMEBORN_DOOR_PALM_X", 0.36))
        q = torch.as_tensor(np.asarray(e.robot.default_q), dtype=torch.float32, device=dev)[None].clone()
        for k, v in {"shoulder_pitch": -1.0, "elbow": 0.6}.items():
            for s_ in ("left", "right"):
                q[0, self.J.index(f"{s_}_{k}_joint")] = v
        errs = []
        for side, n_ in ((0, -1.0), (1, 1.0)):
            fdir = os.environ.get("GAMEBORN_DOOR_FINGERS", "in")
            # fingers up, or horizontal pointing toward the midline (right hand: +y, left hand: -y)
            xp = {"up": torch.tensor([0.0, 0.0, 1.0], device=dev), "down": torch.tensor([0.0, 0.0, -1.0], device=dev),
                  "out": torch.tensor([0.0, n_, 0.0], device=dev)}.get(fdir, torch.tensor([0.0, -n_, 0.0], device=dev))
            yp = torch.tensor([n_, 0.0, 0.0], device=dev)
            zp = torch.linalg.cross(xp, yp)
            R = torch.stack([xp, yp, zp], 1)                        # columns = palm axes in the pelvis frame
            palm = torch.tensor([x_rel, 0.12 * (1 if side == 0 else -1), z_rel], device=dev)
            site = self.fk.chains[side]["site"]
            tgt = palm + R @ site
            for _ in range(20):
                q, err = self.fk.ik(q, side, tgt[None], joints=7, iters=5, R_target=R[None], w_rot=0.5)
                q = torch.maximum(torch.minimum(q, e.hi), e.lo)
            p, Rf = self.fk.fk(q, side)
            errs.append(float((p[0] - tgt).norm()))
        return ((q[0] - self.dq) / self.sc)[self.up_idx], errs

    # ------------------------------------------------------------------------------------------------ helpers
    def root(self):
        e = self.env
        return e.qpos[:, :3], yaw_of(e.qpos[:, 3:7])

    def goto(self, target_xy, target_yaw, vmax=0.4, tol=0.06, vmin=None):
        """World-frame position/heading targets -> WBC command (vx, vy, yaw_rate) in the body frame."""
        p, yaw = self.root()
        d = target_xy - p[:, :2]
        dist = d.norm(dim=1)
        c, s = torch.cos(yaw), torch.sin(yaw)
        vb = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)
        sp = (1.2 * dist).clamp(max=vmax)
        if vmin is None:   # the walker stands still below ~0.3 m/s commands: command at least that, stop inside tol
            vmin = float(os.environ.get("GAMEBORN_VMIN", 0.35 if self.kind == "walker" else 0.15))
        sp = torch.where(dist < tol, torch.zeros_like(sp), sp.clamp(min=vmin))
        v = vb / dist.clamp(min=1e-4)[:, None] * sp[:, None]
        v[:, 1] = v[:, 1].clamp(-0.3, 0.3)
        v[:, 0] = v[:, 0].clamp(-0.4, 0.6)
        self._face = target_yaw.clone()
        yerr = wrap(target_yaw - yaw)
        wz = (2.0 * yerr).clamp(-0.6, 0.6)
        wz = torch.where(yerr.abs() < 0.06, torch.zeros_like(wz), torch.where(wz.abs() < 0.2, 0.2 * torch.sign(wz), wz))
        return torch.stack([v[:, 0], v[:, 1], wz, torch.zeros_like(wz)], 1), dist, yerr

    # ------------------------------------------------------------------------------------------------ tasks
    def door_mode(self) -> str:
        """'smooth' (default with walker_v2: raise the arms at the spawn, then walk with a ramped command and still arms)
        or 'legacy' (the 17:15 freeze FSM). Override with GAMEBORN_DOOR_MODE=smooth|legacy."""
        mode = os.environ.get("GAMEBORN_DOOR_MODE")
        if mode:
            return mode
        return "smooth" if "walker_v2" in os.path.basename(str(self.wbc_path)) else "legacy"

    def plan_door(self, m):
        if self.door_mode() == "smooth":
            return self.plan_door_smooth(m)
        return self.plan_door_legacy(m)

    def plan_door_smooth(self, m):
        """Low-act_rms door push for walker_v2. The phase is a function of the env state only (episode step counter,
        root pose, touch sensors), so it can take over from any state a student visits:
          1. stand still at the spawn, arms down, for t_raise s (walker_v2 will not start walking from a standing
             start with the arms already raised, nor under a slow command ramp: both stall it in place);
          2. step the walk command to v_door, heading/lateral held by a gentle proportional correction (no dead-band
             jumps); the arms rise slowly (r_raise units/step) during the first ~1 m, then are held perfectly still
             and the walking body pushes the leaf;
          3. force-limited: the forward command is capped at hot_v while a finger > 30 N or a palm > 60 N (legacy cap);
          4. the env ends the episode on success; arms are lowered slowly only if the robot gets past the door."""
        e = self.env
        p, yaw = self.root()
        n = e.n
        dev = self.dev
        dx = STATION_POS["door"][0]

        def g(k, d):
            return float(os.environ.get(k, d))
        y_path = g("GAMEBORN_DOOR_Y", -0.14)
        v_door = g("GAMEBORN_DOOR_V", 0.46)
        t_raise = g("GAMEBORN_DOOR_TRAISE", 1.2)      # s standing (arms down) before the walk starts
        ramp = g("GAMEBORN_DOOR_RAMP", 0.01)          # s to ramp 0 -> v_door (walker_v2 does NOT start under ramps >= 1 s)
        r_raise = g("GAMEBORN_DOOR_RRAISE", 0.01)     # arm rate (action units / step) while raising / holding
        r_lower = g("GAMEBORN_DOOR_RLOWER", 0.01)
        hot_v = g("GAMEBORN_DOOR_HOTV", 0.3)          # forward command while the push force is over the cap
        k_y, k_yaw = g("GAMEBORN_DOOR_KY", 0.3), g("GAMEBORN_DOOR_KYAW", 1.0)
        tsec = e.steps.float() * e.dt
        s = ((tsec - t_raise) / max(ramp, 1e-3)).clamp(0.0, 1.0)
        s = 0.5 - 0.5 * torch.cos(math.pi * s)        # smooth-step ramp
        through = p[:, 0] > dx + 0.65
        c, sn = torch.cos(yaw), torch.sin(yaw)
        vx_w = v_door * s
        vy_w = (k_y * (y_path - p[:, 1])).clamp(-0.12, 0.12) * s
        cmd = torch.stack([c * vx_w + sn * vy_w, -sn * vx_w + c * vy_w,
                           (k_yaw * wrap(-yaw)).clamp(-0.3, 0.3) * s, torch.zeros_like(vx_w)], 1)
        self._face = torch.zeros(n, device=dev)
        touch = e.sens[:, e.touch_adr]
        fingers = touch[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].amax(1)
        palms = touch[:, [5, 11]].amax(1)
        hot = (fingers > 30.0) | (palms > 60.0)
        if os.environ.get("GAMEBORN_DOOR_FORCESTOP", "1") == "1":
            cmd[:, 0] = torch.where(hot & ~through, cmd[:, 0].clamp(max=hot_v), cmd[:, 0])
        cmd[through] = 0.0
        t_arms = g("GAMEBORN_DOOR_TARMS", 1.2)       # s after reset at which the arms start rising (with the walk)
        low = through | (tsec < t_arms)
        up = torch.where(low[:, None], self.P_default.expand(n, -1), self.P_door.expand(n, -1))
        rate = torch.where(through, torch.full((n,), r_lower, device=dev), torch.full((n,), r_raise, device=dev))
        hand = torch.ones(n, 12, device=dev)   # closed fists, thumbs along the palm
        hand[:, [1, 7]] = -1.0
        return cmd, up, hand, rate

    def plan_door_legacy(self, m):
        """Walk straight at the door with both hands forward at bar height; the palms push the leaf open as the robot
        keeps walking; walk through (root x > 2.85) and stop."""
        e = self.env
        p, yaw = self.root()
        n = e.n
        dx = STATION_POS["door"][0]
        y_path = float(os.environ.get("GAMEBORN_DOOR_Y", -0.14))
        cmd, _, _ = self.goto(torch.stack([torch.full((n,), dx + 0.75, device=self.dev), torch.full((n,), y_path, device=self.dev)], 1),
                              torch.zeros(n, device=self.dev), vmax=0.45)
        # keep a steady forward walk while pushing (do not slow down on contact)
        through = p[:, 0] > dx + 0.65
        v_door = float(os.environ.get("GAMEBORN_DOOR_V", 0.45 if self.kind == "walker" else 0.3))
        cmd[:, 0] = torch.where(through, cmd[:, 0], torch.full_like(cmd[:, 0], v_door))
        cmd[through] = 0.0
        up = (self.P_door_palm if os.environ.get("GAMEBORN_DOOR_HAND", "fingers") == "palm" else self.P_door).expand(n, -1).clone()
        # force-aware push: hold the walk (stand) while any finger reads > 30 N or a palm > 60 N
        touch = e.sens[:, e.touch_adr]
        fingers = touch[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].amax(1)
        palms = touch[:, [5, 11]].amax(1)
        hot = (fingers > 30.0) | (palms > 60.0)
        if os.environ.get("GAMEBORN_DOOR_FORCESTOP", "1") == "1":
            cmd[hot & ~through] = 0.0
        # once the leaf is well open, lower the arms so the forearms do not catch its edge in the doorway
        lower = through | ((e.qpos[:, e.door_q] > float(os.environ.get("GAMEBORN_DOOR_LOWER", 1.1))) & (p[:, 0] > dx - 0.1))
        up = torch.where(lower[:, None], self.P_default.expand(n, -1), up)
        hand = -torch.ones(n, 12, device=self.dev)
        if os.environ.get("GAMEBORN_DOOR_FIST", "1") == "1":   # closed fists: knuckles/finger backs take the push
            hand[:] = 1.0
            hand[:, [1, 7]] = -1.0   # thumbs along the palm
        return cmd, up, hand, torch.full((n,), 0.1, device=self.dev)

    def plan_chop(self, m):
        """Walk to the 0.9 m stand point facing the log with the sword in guard, then alternate overhead wind-up and a
        downward cut through the log (real strikes: the blade arrives fast, then is pulled >= 15 cm clear)."""
        e = self.env
        n = e.n
        st = torch.tensor(STAND[T_CHOP], device=self.dev).expand(n, 2)
        cmd, dist, yerr = self.goto(st, torch.zeros(n, device=self.dev), vmax=0.4, tol=0.12)
        # once swinging, stay put unless clearly off the stand point (the swing itself twists the feet a little)
        swinging = (e.filter.body[:, self.up_idx] - self.P_guard).abs().amax(1) > 0.3
        still = e.qvel[:, :2].norm(dim=1) < 0.12   # only start swinging once the walk has settled
        at = ((dist < 0.16) & (yerr.abs() < 0.25) & still) | (swinging & (dist < 0.25) & (yerr.abs() < 0.4))
        if os.environ.get("GAMEBORN_CHOP_LOOSE", "1") == "1":   # stay in the swing phase despite small stance drift
            at = (dist < 0.22) & (yerr.abs() < 0.45) & (e.qvel[:, :2].norm(dim=1) < 0.25)
        cmd[dist < 0.16] = 0.0
        if os.environ.get("GAMEBORN_CHOP_NOWALK"):  # experiment: swing from wherever the robot stands
            at = torch.ones_like(at)
        cmd[at] = 0.0
        # swing direction toggles when the applied arm command arrives at an end pose
        cur = e.filter.body[:, self.up_idx]
        seg = self.P_cut - self.P_wind
        prog = ((cur - self.P_wind) * seg).sum(1) / seg.square().sum()   # 0 at the wind-up, 1 at the cut
        at_wind = prog < 0.08
        at_cut = prog > 0.92
        if not hasattr(self, "pause"):
            self.pause = torch.zeros(n, dtype=torch.long, device=self.dev)
        n_pause = int(os.environ.get("GAMEBORN_CHOP_PAUSE", 15))
        arrive_cut = at_cut & self.swing_to_cut
        self.pause = torch.where(arrive_cut, torch.full_like(self.pause, n_pause), (self.pause - 1).clamp(min=0))
        self.swing_to_cut = torch.where(at_wind, torch.ones_like(self.swing_to_cut),
                                        torch.where(at_cut, torch.zeros_like(self.swing_to_cut), self.swing_to_cut))
        self._stand_chop = at.clone()
        tgt = torch.where(self.swing_to_cut[:, None], self.P_cut, self.P_wind)
        tgt = torch.where((self.pause > 0)[:, None], self.P_cut, tgt)   # still between strokes
        up = torch.where(at[:, None], tgt, self.P_guard.expand(n, -1))
        hand = -torch.ones(n, 12, device=self.dev)
        g = float(os.environ.get("GAMEBORN_CHOP_GRIP", 1.0))   # right-hand sword grip command (-1..1)
        hand[:, 6:] = g
        hand[:, 7] = 1.0   # thumb opposed
        r_cut, r_wind = float(os.environ.get("GAMEBORN_CHOP_RCUT", 0.2)), float(os.environ.get("GAMEBORN_CHOP_RWIND", 0.1))
        rate = torch.where(at & self.swing_to_cut, torch.full((n,), r_cut, device=self.dev), torch.full((n,), r_wind, device=self.dev))
        return cmd, up, hand, rate

    def to_pelvis(self, pw):
        e = self.env
        from .env import quat_rotate_inverse
        return quat_rotate_inverse(e.qpos[:, 3:7], pw - e.qpos[:, :3])

    def two_hand_upper(self, center_pb, s):
        """IK for both grasp sites at center (pelvis frame) +- (s along pelvis y; s > 0 squeezes past contact, s < 0 opens),
        palms vertical facing each other. Returns the upper-body action-unit target (waist yaw 0)."""
        e = self.env
        q = self.dq + self.sc * e.filter.body
        q[:, self.waist] = e.qpos[:, e.qadr[self.waist]]
        n = q.shape[0]
        off = torch.zeros(n, 3, device=self.dev)
        off[:, 1] = s
        for side, sgn in ((1, 1.0), (0, -1.0)):
            tgt = center_pb + sgn * off
            q, _ = self.fk.ik(q, side, tgt, joints=7, iters=3, R_target=self.R_palm[side].expand(n, 3, 3), w_rot=0.3)
        q = torch.maximum(torch.minimum(q, e.hi), e.lo)
        up = ((q - self.dq) / self.sc)[:, self.up_idx]
        up[:, 0] = 0.0
        return up

    def plan_pick_place(self, m, item, home, pick_st, waypoints, drop_w, goal_xy, goal_tol):
        """Generic two-hand squeeze pick (from a stand/pedestal) -> carry -> lower and release over the goal.
        Phase is inferred from the item's state relative to its home, the hands and the goal every step."""
        e = self.env
        n = e.n
        dev = self.dev
        ip = e.item_pos(item)
        sites = e.site[:, e.grasp_site]                        # (n, 2, 3)
        mid = sites.mean(1)
        gap = (sites[:, 0] - sites[:, 1]).norm(dim=1)
        in_hands = ((mid - ip).norm(dim=1) < 0.05) & (gap < 0.11)
        lifted = ip[:, 2] > home[2] + 0.025
        held = in_hands & lifted
        at_home = (ip - home).norm(dim=1) < 0.05
        placed = ((ip[:, :2] - goal_xy).norm(dim=1) < goal_tol) & (ip[:, 2] < drop_w[2] - 0.1)
        z0 = torch.zeros(n, device=dev)
        # --- locomotion targets
        p, yaw = self.root()
        wp_xy = pick_st[:2].expand(n, 2).clone()
        wp_yaw = torch.full((n,), float(pick_st[2]), device=dev)
        # carry: walk the waypoint list (first one not yet passed)
        cxy = waypoints[-1][:2].expand(n, 2).clone()
        cyaw = torch.full((n,), float(waypoints[-1][2]), device=dev)
        for w in reversed(waypoints[:-1]):
            need = (p[:, :2] - w[:2]).norm(dim=1) > 0.08
            need &= (p[:, :2] - waypoints[-1][:2]).norm(dim=1) > (w[:2] - waypoints[-1][:2]).norm() - 0.02
            cxy = torch.where(need[:, None], w[:2].expand(n, 2), cxy)
            cyaw = torch.where(need, torch.full_like(cyaw, float(w[2])), cyaw)
        txy = torch.where(held[:, None], cxy, wp_xy)
        tyaw = torch.where(held, cyaw, wp_yaw)
        cmd, dist, yerr = self.goto(txy, tyaw, vmax=0.2, tol=0.05)
        near = (mid - ip).norm(dim=1) < 0.15                # hands already working at the item: do not re-walk
        arrived = ((dist < 0.12) & (yerr.abs() < 0.2)) | (near & (dist < 0.22) & (yerr.abs() < 0.4))  # IK absorbs the rest
        cmd[arrived] = 0.0
        # --- arms
        home_pb = self.to_pelvis(home.expand(n, 3))
        item_pb = self.to_pelvis(ip)
        pre = arrived & ~held & at_home
        aligned = ((mid - ip)[:, [0, 2]].norm(dim=1) < 0.035)
        squeezing = pre & aligned & (gap < 0.15)
        lifting = squeezing & (gap < 0.035)
        center = torch.where(at_home[:, None], item_pb, home_pb)
        lift_c = self.to_pelvis(home.expand(n, 3) + torch.tensor([0.0, 0.0, 0.12], device=dev))
        center = torch.where(lifting[:, None], lift_c, center)
        s = torch.where(squeezing, torch.full((n,), 0.025, device=dev), torch.full((n,), -0.06, device=dev))
        # carrying: a fixed carry point in front of the pelvis, squeezing
        carry_c = torch.tensor([0.30, 0.0, -0.06], device=dev).expand(n, 3)
        drop_pb = self.to_pelvis(drop_w.expand(n, 3))
        over = held & arrived
        lower_c = torch.where(over[:, None], drop_pb, carry_c)
        release = over & ((ip[:, :2] - drop_w[:2]).norm(dim=1) < 0.06) & (ip[:, 2] < drop_w[2] + 0.04)
        center = torch.where(held[:, None], lower_c, center)
        s = torch.where(held, torch.where(release, torch.full_like(s, -0.06), torch.full_like(s, 0.025)), s)
        up_pp = self.two_hand_upper(center, s)
        # far from the pick stance and not holding anything: arms at the default pose while walking
        idle_arms = (~held & ~pre) | placed
        up = torch.where(idle_arms[:, None], self.P_default.expand(n, -1), up_pp)
        # dropped somewhere else: just stand
        lost = ~held & ~at_home & ~placed & ~in_hands
        cmd[lost | placed] = 0.0
        cmd[:, 3] = torch.where(over, torch.full_like(z0, -0.12), z0)
        hand = -torch.ones(n, 12, device=dev)
        hand[:, [1, 7]] = -1.0  # thumbs along the palm (flat palms)
        rate = torch.full((n,), 0.12, device=dev)
        return cmd, up, hand, rate

    def plan_build(self, m):
        dev = self.dev
        from . import real_scene as rs
        home = torch.tensor(rs.ITEMS["block"][3], device=dev, dtype=torch.float32)
        pick = torch.tensor([home[0] - 0.36, home[1], 0.0], device=dev)
        pad = torch.tensor(STATION_POS["build"][:2], device=dev, dtype=torch.float32)
        wps = [torch.tensor([home[0] - 0.36, pad[1], 0.0], device=dev), torch.tensor([pad[0] - 0.36, pad[1], 0.0], device=dev)]
        drop = torch.tensor([pad[0], pad[1], 0.42], device=dev)
        return self.plan_pick_place(m, "block", home, pick, wps, drop, pad, 0.12)

    # ------------------------------------------------------------------------------------------------ one-hand carry
    def gravity_ff(self) -> torch.Tensor:
        """Upper-body (15) action-unit feed-forward qfrc_bias / (kp * scale) from the privileged state (GRASP_READY)."""
        e = self.env
        import warp as wp
        if not hasattr(self, "_bias"):
            self._bias = wp.to_torch(e.sim.d.qfrc_bias)
            self._kp = torch.as_tensor(np.asarray(e.robot.kp), dtype=torch.float32, device=self.dev)
        j = self.up_idx
        ff = self._bias[:, e.vadr[j]] / (self._kp[j] * e.str_s[:, None] * self.sc[j])
        ff[:, 0] = 0.0
        return ff

    def onehand_upper(self, site_target_w, side=1):
        """Orientation-constrained IK (PALM_VERTICAL palm) for the right grasp site at a world target."""
        e = self.env
        n = e.n
        q = self.dq + self.sc * e.filter.body
        q[:, self.waist] = e.qpos[:, e.qadr[self.waist]]
        tgt = self.to_pelvis(site_target_w)
        q, err = self.fk.ik(q, side, tgt, joints=7, iters=3, R_target=self.R_palm[side].expand(n, 3, 3), w_rot=0.3)
        q = torch.maximum(torch.minimum(q, e.hi), e.lo)
        up = ((q - self.dq) / self.sc)[:, self.up_idx]
        up[:, 0] = 0.0
        # left arm stays at its default pose
        left = [i for i, j in enumerate(W.UPPER) if self.J[j].startswith("left_")]
        up[:, left] = 0.0
        return up

    def plan_carry_onehand(self, m, item, home, pick_st, waypoints, drop_w, goal_xy, goal_tol, half):
        """GRASP_READY recipe: PALM_VERTICAL right hand, approach along the palm normal, close thumb_rot -> fingers ->
        thumb_flex, hold, lift, carry, release over the goal. Phase from the item/hand state each step."""
        e = self.env
        n, dev = e.n, self.dev
        ip = e.item_pos(item)
        site = e.site[:, e.grasp_site[1]]
        hc = e.filter.hand[:, 6:]                                   # applied right-hand command 0..1
        R = self.fk.fk(self.dq.expand(n, -1) + self.sc * e.filter.body, 1)[1]          # palm R in pelvis frame
        from .real_env import quat_rotate
        Rw = lambda v: quat_rotate(e.qpos[:, 3:7], v)
        normal_w = Rw(torch.einsum("nij,j->ni", R, torch.tensor([0.0, 1.0, 0.0], device=dev)))   # palm normal (+y)
        seat_off = Rw(torch.einsum("nij,j->ni", R, torch.tensor([0.0, 0.004, 0.006], device=dev)))
        seat = ip - seat_off                                            # where the grasp site must be
        closed = hc[:, 2:].amin(1) > 0.9
        closing = hc[:, 1] > 0.15
        in_hand = (ip - site).norm(dim=1) < 0.04
        lifted = ip[:, 2] > home[2] + 0.03
        held = in_hand & lifted & closed
        at_home = (ip - home).norm(dim=1) < 0.04
        placed = ((ip[:, :2] - goal_xy).norm(dim=1) < goal_tol) & (ip[:, 2] < drop_w[2] - 0.1)
        p, yaw = self.root()
        # locomotion
        cxy = waypoints[-1][:2].expand(n, 2).clone()
        cyaw = torch.full((n,), float(waypoints[-1][2]), device=dev)
        for w in reversed(waypoints[:-1]):
            need = ((p[:, :2] - w[:2]).norm(dim=1) > 0.08) & ((p[:, :2] - waypoints[-1][:2]).norm(dim=1) > (w[:2] - waypoints[-1][:2]).norm() - 0.02)
            cxy = torch.where(need[:, None], w[:2].expand(n, 2), cxy)
            cyaw = torch.where(need, torch.full_like(cyaw, float(w[2])), cyaw)
        txy = torch.where(held[:, None], cxy, pick_st[:2].expand(n, 2))
        tyaw = torch.where(held, cyaw, torch.full_like(cyaw, float(pick_st[2])))
        cmd, dist, yerr = self.goto(txy, tyaw, vmax=0.2, tol=0.05)
        near = (site - ip).norm(dim=1) < 0.15
        arrived = ((dist < 0.10) & (yerr.abs() < 0.15)) | (near & (dist < 0.2) & (yerr.abs() < 0.35))
        cmd[arrived] = 0.0
        # arm targets
        pre = seat - 0.10 * normal_w
        d_pre = (site - pre).norm(dim=1)
        d_seat = (site - seat).norm(dim=1)
        # approach along the normal: once within 1.5 cm of the pre-grasp point, or already closer to the seat, go in
        go_in = arrived & at_home & ((d_pre < 0.015) | (d_seat < 0.06) | closing)
        tgt = torch.where(go_in[:, None], seat, pre)
        lift = go_in & closed & (hc.amin(1) > 0.95)
        tgt = torch.where(lift[:, None], seat + torch.tensor([0.0, 0.0, 0.15], device=dev), tgt)
        # carrying: hold the lift pose relative to the pelvis; over the goal: lower toward the drop point
        carry_w = e.qpos[:, :3] + Rw(torch.tensor([0.37, -0.15, 0.22], device=dev).expand(n, 3))
        over = held & arrived
        tgt = torch.where(held[:, None], torch.where(over[:, None], drop_w.expand(n, 3), carry_w), tgt)
        up = self.onehand_upper(tgt) + self.gravity_ff()
        idle = (~at_home & ~held) | (~arrived & ~held)
        up = torch.where(idle[:, None], self.P_default.expand(n, -1) + self.gravity_ff(), up)
        # hand: open; close sequence once seated (state-driven: thumb_rot, then fingers, then thumb_flex)
        hand = -torch.ones(n, 12, device=dev)
        seated = go_in & ((d_seat < 0.012) | closing) & (in_hand | closing)
        rh = -torch.ones(n, 6, device=dev)
        rh[:, 1] = torch.where(seated, 1.0, -1.0)
        rh[:, 2:] = torch.where((seated & (hc[:, 1] > 0.6))[:, None], 1.0, -1.0)
        rh[:, 0] = torch.where(seated & (hc[:, 2:].amin(1) > 0.6), 1.0, -1.0)
        keep = held & ~(over & ((ip[:, :2] - drop_w[:2]).norm(dim=1) < 0.05) & (ip[:, 2] < drop_w[2] + 0.05))
        rh = torch.where(keep[:, None], torch.ones_like(rh), rh)
        hand[:, 6:] = rh
        self._dbg = dict(d_pre=d_pre, d_seat=d_seat, go_in=go_in, arrived=arrived, held=held, dist=dist, yerr=yerr)
        lost = ~held & ~at_home
        cmd[lost | placed] = 0.0
        cmd[:, 3] = torch.where(over, torch.full((n,), -0.12, device=dev), torch.zeros(n, device=dev))
        rate = torch.where(go_in, torch.full((n,), 0.06, device=dev), torch.full((n,), 0.1, device=dev))
        return cmd, up, hand, rate

    def plan_build1(self, m):
        dev = self.dev
        from . import real_scene as rs
        home = torch.tensor(rs.ITEMS["block"][3], device=dev, dtype=torch.float32)
        pick = torch.tensor([home[0] - 0.37, home[1] + 0.15, 0.0], device=dev)
        pad = torch.tensor(STATION_POS["build"][:2], device=dev, dtype=torch.float32)
        wps = [torch.tensor([pick[0], pad[1] + 0.15, 0.0], device=dev), torch.tensor([pad[0] - 0.37, pad[1] + 0.15, 0.0], device=dev)]
        drop = torch.tensor([pad[0], pad[1], 0.50], device=dev)
        return self.plan_carry_onehand(m, "block", home, pick, wps, drop, pad, 0.12, 0.03)

    def plan_idle(self, m):
        n = self.env.n
        return (torch.zeros(n, 4, device=self.dev), self.env.filter.body[:, self.up_idx].clone(),
                (self.env.filter.hand * 2 - 1).clone(), torch.full((n,), 0.1, device=self.dev))

    # ------------------------------------------------------------------------------------------------ API
    def reset(self, mask: torch.Tensor):
        self.wbc.reset(mask)
        if hasattr(self, "pause"):
            self.pause[mask] = 0
        if getattr(self, "wbc_stand", None) is not None:
            self.wbc_stand.reset(mask)
        self.swing_to_cut[mask] = False

    @torch.no_grad()
    def act(self, env=None) -> torch.Tensor:
        e = self.env
        t = e.task
        n = e.n
        cmd, up, hand, rate = self.plan_idle(None)
        facing = yaw_of(e.qpos[:, 3:7])
        stand = torch.zeros(n, dtype=torch.bool, device=self.dev)
        planners = {T_DOOR: self.plan_door, T_CHOP: self.plan_chop,
                    T_BUILD: self.plan_build if os.environ.get("GAMEBORN_CARRY") == "twohand" else self.plan_build1}
        for tk, fn in planners.items():
            m = t == tk
            if tk not in self.tasks or not m.any():
                continue
            c2, u2, h2, r2 = fn(m)
            if tk == T_CHOP:
                stand = stand | (m & self._stand_chop)
            facing = torch.where(m, self._face, facing)
            cmd = torch.where(m[:, None], c2, cmd)
            up = torch.where(m[:, None], u2, up)
            hand = torch.where(m[:, None], h2, hand)
            rate = torch.where(m, r2, rate)
        # upper body: move the applied command toward the target at `rate` units/step (the request leads the applied
        # command by 2x the step because of the filter's alpha = 0.5)
        cur = e.filter.body[:, self.up_idx]
        a_ = float(e.safety_cfg.alpha)
        step = (up - cur).clamp(-rate[:, None] / a_, rate[:, None] / a_)
        # pre-scale the upper-body request to <= 30% of the per-step RMS budget (the legs keep the rest), except while
        # standing to swing (the standing WBC shares the budget itself)
        cap2 = 0.3 * (min(float(e.safety_cfg.rms_rate), 0.06) / a_) ** 2 * NB   # keep the episode-mean act_rms gate
        ss = step.square().sum(1, keepdim=True)
        step = torch.where(stand[:, None], step, step * (cap2 / ss.clamp(min=1e-12)).sqrt().clamp(max=1.0))
        if self.kind == "walker":
            yaw = yaw_of(e.qpos[:, 3:7])
            c, s_ = torch.cos(yaw), torch.sin(yaw)
            vel_w = torch.stack([c * cmd[:, 0] - s_ * cmd[:, 1], s_ * cmd[:, 0] + c * cmd[:, 1]], 1)
            upper = None if os.environ.get("GAMEBORN_WALKER_ARMS") == "own" else cur + step   # debug: walker's own arms
            mask = None
            if os.environ.get("GAMEBORN_CHOP_OWNARMS", "0") == "1":   # chop walk: the walker's own arm swing
                mask = ~((t == T_CHOP) & ~stand & (vel_w.norm(dim=1) > 0.05))
            a = self.wbc.act(vel_w, facing, upper, hand, mask)
            if self.wbc_stand is not None:
                a2 = self.wbc_stand.act(torch.zeros_like(cmd), cur + step, hand)
                a = torch.where(stand[:, None], a2, a)
            return a
        return self.wbc.act(cmd, cur + step, hand)


def make_teacher(env, tasks=None, wbc_path: str | None = None) -> Teacher:
    return Teacher(env, tasks, wbc_path)
