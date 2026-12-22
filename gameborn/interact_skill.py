"""Interact skills over walker_v2 (Phase 3, interact agent): PICK_AND_PLACE, PUSH_PULL_OPEN, CLIMB_STEP.

Every skill is a privileged, state-derived teacher: it READS env state (root pose, item/fixture poses, hinge angles,
touch sensors, the applied action) and acts ONLY through the 41-dim action, inside the env's SafeActionFilter. It never
writes env state. Its phase is re-derived from observable state every control step (distance to the stand pose,
item-in-hand, item height, applied hand command, hinge angle, foot height), so DAgger can hand it any state and a
command switched mid-episode is picked up from wherever the robot is.

Legs: walker_v2 (`gameborn.wbc.WalkerWBC`) through `PostureWalker`, which adds two things the plain walker lacks:
  * arm-masked observation: the walker reads its arm joints as if they were following its own arm output, so a raised
    carrying arm does not push it out of its training distribution (measured, dev/probe_walk.py, n=8: carry-pose walk
    act_rms 0.094 -> 0.075, tilt max 15.3 -> 9.5 deg, 0 falls);
  * a squat posture offset (hip/knee/ankle, feet flat, pelvis kept over the ankles) added to its leg output and
    subtracted from its observation, for reaching low (dev/probe_squat.py, n=8 per depth: knee +0.9 rad -> pelvis
    -0.164 m, 0 falls, tilt <= 5.3 deg; knee +1.1 rad crosses the env's 0.18 m collapse rule).
Arms: damped-least-squares IK (gameborn.experts.TorchFK) for the right grasp site with the PALM_VERTICAL palm
orientation of GRASP_READY, plus the REQUIRED gravity feed-forward qfrc_bias / (kp * scale). Arm targets move toward
the IK pose at a bounded rate (stateless: from the applied action, which is observable).

Units: body a[j] = (q_target - default_q[j]) / action_scale[j]; hands a[29:35] left, a[35:41] right =
[thumb_flex, thumb_rot, index, middle, ring, pinky], -1 open .. +1 closed.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch

from . import wbc as W
from .env import actor_obs, body_state, command_obs, height_scan, quat_rotate_inverse, yaw_of
from .experts import TorchFK
from .real_env import NB, quat_rotate

WALKER_V2 = "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker_v2.pt"


def walker_path() -> str:
    """Leg walker checkpoint (no sword): $GAMEBORN_WALKER_NOSWORD (e.g. walker_v3.pt), default walker_v2.pt."""
    return os.environ.get("GAMEBORN_WALKER_NOSWORD") or os.environ.get("GAMEBORN_INTERACT_WALKER") or WALKER_V2
ARM_IDX = list(range(15, 29))                    # 14 arm joints (left 15-21, right 22-28)
R_ARM = list(range(22, 29))
L_ARM = list(range(15, 22))
WAIST_PITCH = 14
UPPER = W.UPPER                                  # waist yaw + 14 arm joints (the walker's upper-body override)
KNEE_DEFAULT = 0.67
# squat posture: knee +k, hip pitch -0.46 k, ankle pitch -0.54 k (feet flat, pelvis over the ankles; dev/probe_squat.py)
SQUAT_HIP, SQUAT_ANKLE = -0.46, -0.54
SQUAT_K = (0.0, 0.3, 0.5, 0.7, 0.9, 1.1)              # knee offset (rad)
SQUAT_DROP = (0.0, 0.029, 0.068, 0.115, 0.164, 0.186)   # measured pelvis drop (m) at that offset (masked walker, n=8;
SQUAT_MAX = 1.1                                         # knee +1.2 falls 4/8: the deepest safe squat is +1.1)
SQUAT_USE_MAX = 0.9     # used by the teachers: at +1.0-1.1 a reaching / pushing arm tipped the robot (seed 11 w4)
# GRASP_READY seat: item centre in the palm frame = (0.048, 0.016 + hy + 0.004, 0.014); grasp site = (0.048, 0.046, 0.008)
SEAT_DY, SEAT_DZ = 0.016 + 0.007 - 0.046, 0.006   # item - site = (0, hy + SEAT_DY, SEAT_DZ) in the palm frame
HOLD_THUMB_FLEX, HOLD_FINGERS = 0.5, 0.85
# ---- v3 precision grasp (pick specialist): closed-loop hand servo + settle gate + alignment-gated close + re-grasp.
# Knobs (env, read at import) exist for A/B runs; the defaults are the measured best.
_ev = lambda k, d: float(os.environ.get(k, d))
PICK_V3 = os.environ.get("GB_PICK_V3", "1") == "1"
P_KI = _ev("GB_PICK_KI", 0.04)          # integral gain of the task-space hand servo (per step)
P_IMAX = _ev("GB_PICK_IMAX", 0.05)      # integral clamp (m)
P_SETTLE = _ev("GB_PICK_SETTLE", 0.06)  # base speed (m/s) below which the hand may go in
P_WX, P_WZ, P_WY = _ev("GB_PICK_WX", 0.008), _ev("GB_PICK_WZ", 0.007), _ev("GB_PICK_WY", 0.005)   # close window (palm frame)
P_LEAD = _ev("GB_PICK_LEAD", 0.2)       # carrot lead along the pre -> seat path (fraction of PRE_D)
# seat height: the hand aims P_DZ (m) of item-centre height in the palm frame relative to the site (GRASP_READY: +0.006).
# Measured: closes with the hand 1 cm HIGH still lift, a hand 1 cm LOW puts the wrist / pinky on the riser / plate.
P_DZ = _ev("GB_PICK_DZ", 0.0)
P_ZLO, P_ZHI = _ev("GB_PICK_ZLO", -0.010), _ev("GB_PICK_ZHI", 0.005)     # close window in z (asymmetric: hand high ok)
P_YLO, P_YHI = _ev("GB_PICK_YLO", -0.005), _ev("GB_PICK_YHI", 0.010)     # close window in the palm gap
P_ZMIN = _ev("GB_PICK_ZMIN", 0.07)      # v3: lowest site height above the standing pelvis without squat (0.03 left the
                                        # PALM_VERTICAL IK 3-5 cm short of low seats: measured residual 0.037 m)
# stand offsets (item in the heading frame at the stand pose) and their preference cost; the near one is the original
# (x, y, preference cost, site height above the pelvis the squat aims for). Measured PALM_VERTICAL IK reach (pelvis
# frame, residual 0 mm): (0.20..0.24, -0.30..-0.32) needs z >= ~0.07, (0.28..0.32, -0.30) needs z >= ~0.10; (0.36, *) and
# y <= -0.38 are out of reach. The near stand keeps the hip capsules ~3 cm off a pedestal plate; the deep one clears a
# table slab edge (item 12.5 cm in) by ~3-5 cm.
P_STANDS = ((_ev("GB_PICK_REACH_X1", 0.20), _ev("GB_PICK_REACH_Y1", -0.32), 0.0, _ev("GB_PICK_ZMIN1", 0.07)),
            (_ev("GB_PICK_REACH_X2", 0.30), -0.30, 0.5, _ev("GB_PICK_ZMIN2", 0.10)))
# squatting knees / thigh fronts reach ~0.26 m ahead of the pelvis at shin height (thigh capsule r 0.13 at knee +0.9):
# they must not go under any fixture footprint (table slab: its legs; measured thigh~table_leg falls right after arrival)
KNEE_PTS = ((0.24, -0.12), (0.24, 0.12), (0.18, -0.16), (0.18, 0.16))
# GB_PICK_GEOM: "c" = the first v3 stand geometry (2 depths 0.20 / 0.30 at y -0.32, small hip check, no knee / path
# check, overshoot allowed); "h" = reach-map stands + hip-capsule outline + knee + walk-path checks + no overshoot
P_GEOM = os.environ.get("GB_PICK_GEOM", "h")
if P_GEOM == "c":
    P_STANDS = ((0.20, -0.32, 0.0, 0.07), (0.30, -0.32, 0.6, 0.07))
    HIP_PTS = ((0.10, -0.12), (0.10, 0.12), (0.0, -0.17))
    KNEE_PTS = ()
# hip collision capsules (bounding r 0.10 around pelvis + (0.05, +-0.116), z pelvis - 0.16) sit at slab / plate height:
# their outline (+1 cm) must not be over a surface near the item's height
HIP_M = _ev("GB_PICK_HIPM", 0.03)      # Phase 4: extra hip-outline margin (walker drift while reaching; hip~slab falls)
HIP_PTS = tuple((0.05 + (0.11 + HIP_M) * math.cos(a), sg * (0.116 + (0.11 + HIP_M) * math.sin(a))) for sg in (-1, 1)
                for a in (0.0, 0.5, 1.0, 1.4))
# table items: the squat this grasp needs at table heights puts the thighs under the slab into its legs and the hip capsules
# at slab height (measured held-out: table stands 1/35 success, 6/35 falls). Default: skip them (stand still, reported as a
# failure); GB_PICK_TABLE=1 tries the clearance-checked table stands.
P_TABLE = os.environ.get("GB_PICK_TABLE", "0") == "1"
P_PATH_HARD = os.environ.get("GB_PICK_PATH_HARD", "0") == "1"
# ---- Phase 4 (pick): resolved-rate palm servo. Near its target the hand is servoed on the MEASURED grasp site / palm
# orientation: the arm action moves by gain * DLS(J(q_measured)) [site error; w_rot * rotation error] per step, with
# the APPLIED action as the integrator (observable: it is the student's last action), so the servo has no hidden state
# (replaces the Phase-3 integral + tracking-bias EMA, which were teacher-internal accumulators) and removes the
# 2-10 cm steady arm-tracking error under the walker (gravity sag, FK mismatch, pelvis sway).
P_RR = os.environ.get("GB_PICK_RR", "1") == "1"
P_GAP_IN, P_GAP_DZ = _ev("GB_PICK_GAP_IN", 0.07), _ev("GB_PICK_GAP_DZ", 0.10)
P_INS_REL = _ev("GB_PICK_INS_REL", 0.005)
# PLACE v3 (opt-in GB_PICK_PLACE_V3=1; frozen v1 = 0): lifted from the support under the item NOW (GB_PICK_SUPNOW),
# and stand 4 cm further back at a chamber (furnace: 0.32) and at the gap trench end (0.36): squatting at the slot put
# the thighs into the furnace plinth / gap ledges (held-out s7 n=64: furnace 0.062 -> 0.375, gap 0 -> 0.109, falls 6 / 3 %)
P_PLACE_V3 = os.environ.get("GB_PICK_PLACE_V3", "0") == "1"
# PICK v4 (opt-in GB_PICK_V4=1, implies PLACE v3): round-2 fixes from the failure buckets (see TEACHERS_READY ## pick v4)
P_V4 = os.environ.get("GB_PICK_V4", "0") == "1"
if P_V4:
    P_PLACE_V3 = True
P_LIFT = _ev("GB_PICK_LIFT", 0.15 if P_V4 else 0.10)
P_CHEST_IN_V4 = _ev("GB_PICK_CHEST_IN_V4", 0.04)   # v4 chest: as v1 (0.10 measured: 48 % thigh~chest_wall_front)
P_DROP_DZ_V4 = _ev("GB_PICK_DROP_DZ_V4", -0.04)   # v4 chest: item centre = rim + hz - 0.04 (bottom 4 cm inside the box)   # hand lift over the seat after the close (m)
P_SUPNOW = os.environ.get("GB_PICK_SUPNOW", "1" if P_PLACE_V3 else "0") == "1"
P_GAP_X = _ev("GB_PICK_GAP_X", 0.36 if P_PLACE_V3 else 0.32)
P_CARRY_KEEP = os.environ.get("GB_PICK_CARRY_KEEP", "1") == "1"
P_RR_GAIN = _ev("GB_PICK_RR_GAIN", 0.15)
P_RR_DAMP = _ev("GB_PICK_RR_DAMP", 0.25)     # s: velocity damping of the servo error (traced 1 Hz limit cycle at gain 0.25)
P_ALIGN = _ev("GB_PICK_ALIGN", 0.008)
P_RR_WROT = _ev("GB_PICK_RR_WROT", 0.1)        # lateral alignment gate for the descent onto the seat (m)      # fraction of the DLS joint correction applied per 20 ms step
P_RR_R = _ev("GB_PICK_RR_R", 0.06)            # servo radius (m): farther from the target the arm uses the absolute IK pose
P_RR_RATE = _ev("GB_PICK_RR_RATE", 0.03)      # per-step cap (action units)
MIRROR_Q = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)   # right -> left arm joint mirror (pitch / elbow keep, roll / yaw flip)   # Phase 3 behaviour: a blocked walk line rejects the stand
P_PATH_COST = _ev("GB_PICK_PATH_COST", 1.5)
P_WRIST = _ev("GB_PICK_WRIST", 0.0)
# ---- round 3: top-down grip (palm down, PALM_VERTICAL rolled -90 deg about the finger axis: thumb toward the midline).
# Measured palm-down IK reach (pelvis frame, residual 0): x 0.25-0.30, y -0.05..-0.25 down to z = -0.05; x 0.35 to z = 0.
# The forearm / wrist ride ABOVE the item (wrist capsule bottom ~1 cm over the item centre), so supports are not in the way.
P_TOP = os.environ.get("GB_PICK_GRIP", "top") == "top"     # round 3: default top-down; "side" = v3
TOP_STANDS = ((_ev("GB_TOP_X1", 0.32), _ev("GB_TOP_Y1", -0.12), 0.0, _ev("GB_TOP_Z1", -0.02)),
              (_ev("GB_TOP_X2", 0.36), _ev("GB_TOP_Y2", -0.08), 0.3, _ev("GB_TOP_Z2", 0.0)))
TOP_CARRY = (0.30, -0.15, 0.06)
R_TOPX = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))     # rotation -90 deg about x (applied in the pelvis frame)
if P_TOP:
    P_STANDS = TOP_STANDS
    KNEE_PTS = ((0.14, -0.12), (0.14, 0.12))   # little / no squat: knees stay ~0.14 m ahead of the pelvis
    P_ZLO, P_ZHI = -_ev("GB_TOP_WZ", 0.015), _ev("GB_TOP_WZ", 0.015)   # palm z (thumb axis) is horizontal: symmetric
    P_WX = _ev("GB_TOP_WX", 0.012)
    P_YLO, P_YHI = _ev("GB_TOP_YLO", 0.001), _ev("GB_TOP_YHI", 0.014)  # close BEFORE the palm presses the item top
                                                                        # (pressing tipped items off their 2.4 cm riser)
    HOLD_THUMB_FLEX, HOLD_FINGERS = _ev("GB_TOP_HOLD_T", 0.7 if P_V4 else 0.8), _ev("GB_TOP_HOLD_F", 0.7 if P_V4 else 0.8)   # Phase 4: 0.8 (Phase 3: 1.0 full close, finger p95 42-54 N while holding)
# thighs (capsule r 0.055 around pelvis + (0.03..0.13, +-0.116), knee end ~0.2 ahead in a small squat) vs the table legs /
# pedestal column, which are NOT in env.rects (measured: most top-down falls were thigh~table_leg / thigh~pedestal_column)
TOP_THIGH_PTS = ((0.10, -0.116), (0.18, -0.116), (0.10, 0.116), (0.18, 0.116))
TOP_LEG_CLEAR = _ev("GB_TOP_LEGCLR", 0.13)                # table post (8 cm square central column, Phase 4)
TOP_COL_CLEAR = _ev("GB_TOP_COLCLR", 0.18 if P_V4 else 0.14)                # pedestal column (5 cm square, Phase 4)
# palm yaw decoupled from the body heading (palm-down hand turns about the vertical): the body may also face along the
# support edges; the palm snaps to the item face nearest the body heading (|offset| <= 45 deg). Measured before: 9-10 of
# 16-19 held-out table items never got a stand pose (body tied to the item face, item yawed vs the table edge).
TOP_EDGE = os.environ.get("GB_TOP_EDGE", "0") == "1"      # opt-in: measured held-out 0.156/0.094 (falls 19/16 %) vs off
TOP_EDGE_COST = _ev("GB_TOP_EDGE_COST", 0.25)                # pedestal column (6 cm square): 0.11 left thigh~column falls


def support_posts_xy(env):
    """(n, k+1, 2) world xy of the table posts (general_scene.TABLE_POSTS) and the pedestal column."""
    from . import general_scene as gs
    from .general_env import FXI
    out = []
    jt, jp = FXI["table"], FXI["pedestal"]
    P, Y = env.fx_pos[:, jt, :2], env.fx_yaw[:, jt]
    c, s_ = torch.cos(Y), torch.sin(Y)
    for lx, ly in gs.TABLE_POSTS:
        out.append(P + torch.stack([c * lx - s_ * ly, s_ * lx + c * ly], 1))
    out.append(env.fx_pos[:, jp, :2])
    return torch.stack(out, 1)     # (n, len(TABLE_POSTS) + 1, 2): the last row is the pedestal column     # wrist guard clearance (m); 0 = off (0.02 measured: no gain, n=38)
P_INS_X, P_INS_Y, P_INS_DEPTH = _ev("GB_PICK_INS_X", 0.34 if P_V4 else (0.32 if P_PLACE_V3 else 0.28)), -0.18, _ev("GB_PICK_INS_DEPTH", 0.03)
P_DROP_X, P_DROP_DZ = _ev("GB_PICK_DROP_X", 0.32), _ev("GB_PICK_DROP_DZ", 0.10)   # chest / gap: stand depth, height over rim
P_IWIN = _ev("GB_PICK_IWIN", 0.025)     # the integral only runs within this distance of a waypoint (no windup in transit)
PV = {"right_shoulder_pitch_joint": -0.45, "right_shoulder_roll_joint": -0.2, "right_shoulder_yaw_joint": 0.0,
      "right_elbow_joint": 0.8, "right_wrist_roll_joint": 0.3, "right_wrist_pitch_joint": -0.4, "right_wrist_yaw_joint": 0.0}


def grasp_gate(se: torch.Tensor, closing: torch.Tensor, full: torch.Tensor, gripped: torch.Tensor,
               held: torch.Tensor):
    """v3 close gating from observable state (pure function, unit-tested).
    se (n,3): palm-frame seat error item - seat (x along the fingers, y = palm gap excess, z thumb-up; z > 0 = hand low);
    closing: the applied thumb_rot is past 0.15 (a close is under way); full: fingers + thumb_flex applied closed;
    gripped: item in the palm with finger/palm touch; held: gripped + hand closed.
    -> win_t (start a close here), win_l (keep closing here), miss (closed without the item: back off closed),
       far (hand partly closed away from the seat: open it, then re-approach)."""
    win_t = (se[:, 0].abs() < P_WX) & (se[:, 2] > P_ZLO) & (se[:, 2] < P_ZHI) & (se[:, 1] > P_YLO) & (se[:, 1] < P_YHI)
    if P_TOP:   # the keep-closing window must contain the start window (it did not: +12 mm vs +15 mm on the thumb axis,
                # so closes started at 13-15 mm reopened at once: "seated but never closed", traced in the funnels)
        win_l = (se[:, 0].abs() < P_WX + 0.008) & (se[:, 2] > P_ZLO - 0.008) & (se[:, 2] < P_ZHI + 0.008)             & (se[:, 1] > P_YLO - 0.016) & (se[:, 1] < P_YHI + 0.008)
    else:
        win_l = (se[:, 0].abs() < 0.018) & (se[:, 2] > -0.018) & (se[:, 2] < 0.012) & (se[:, 1].abs() < 0.016)
    miss = closing & full & ~gripped
    far = closing & ~win_l & ~held
    return win_t, win_l, miss, far


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3 - 2 * x)


def rotz(yaw: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(yaw), torch.ones_like(yaw)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def _rot_axis(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """(3,) unit axis, (n,) angle -> (n, 3, 3) (Rodrigues)."""
    x, y, z = axis[0], axis[1], axis[2]
    zero = torch.zeros((), device=axis.device)
    K = torch.stack([torch.stack([zero, -z, y]), torch.stack([z, zero, -x]), torch.stack([-y, x, zero])])
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=ang.device) + s * K + (1 - c) * (K @ K)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def squat_k_for_drop(drop: torch.Tensor) -> torch.Tensor:
    """Knee offset that lowers the pelvis by `drop` (m), from the measured table (clamped to SQUAT_MAX)."""
    k = torch.zeros_like(drop)
    for i in range(1, len(SQUAT_K)):
        d0, d1, k0, k1 = SQUAT_DROP[i - 1], SQUAT_DROP[i], SQUAT_K[i - 1], SQUAT_K[i]
        seg = (drop > d0) & (drop <= d1)
        k = torch.where(seg, k0 + (drop - d0) / (d1 - d0) * (k1 - k0), k)
    return torch.where(drop > SQUAT_DROP[-1], torch.full_like(drop, SQUAT_MAX), k).clamp(0.0, SQUAT_USE_MAX)


# ==================================================================================================== walker
class PostureWalker(W.WalkerWBC):
    """walker_v2 with an arm-masked observation and a leg posture (squat) offset. See the module doc.
    Per step, the caller sets `self.squat` (n,) knee offset (rad) and `self.mask_arms` (n,) bool."""

    def __init__(self, env, ckpt: str | None = None):
        super().__init__(env, ckpt or walker_path(), last_mode="raw")
        n, dev = env.n, env.dev
        self.squat = torch.zeros(n, device=dev)
        self.pitch = torch.zeros(n, device=dev)       # waist-pitch offset (rad), like the squat: added / masked
        self.mask_arms = torch.ones(n, dtype=torch.bool, device=dev)
        J = list(env.robot.joint_names)
        self.hip = torch.tensor([J.index(f"{s}_hip_pitch_joint") for s in ("left", "right")], device=dev)
        self.knee = torch.tensor([J.index(f"{s}_knee_joint") for s in ("left", "right")], device=dev)
        self.ankle = torch.tensor([J.index(f"{s}_ankle_pitch_joint") for s in ("left", "right")], device=dev)
        self.arm = torch.tensor(ARM_IDX, device=dev)
        self.terrain = torch.zeros(n, dtype=torch.bool, device=dev)   # worlds whose scan reads the true terrain

    def reset(self, mask: torch.Tensor):
        super().reset(mask)
        self.squat[mask] = 0.0
        self.pitch[mask] = 0.0

    def leg_offset(self) -> torch.Tensor:
        """(n, 29) body-action offset of the current squat (action units)."""
        e = self.env
        k = self.squat[:, None]
        off = torch.zeros(e.n, NB, device=e.dev)
        off[:, self.knee] = k
        off[:, self.hip] = SQUAT_HIP * k
        off[:, self.ankle] = SQUAT_ANKLE * k
        off[:, WAIST_PITCH] = self.pitch
        return off / e.scale

    def obs(self, vel_w, facing):
        e = self.env
        s = body_state(e.qpos, e.qvel, e.default_q, e.qadr, e.vadr)
        jq, jv = s["jq"] - self.leg_offset() * e.scale, s["jv"].clone()
        m = self.mask_arms[:, None]
        jq[:, self.arm] = torch.where(m, self.last[:, self.arm] * e.scale[self.arm], jq[:, self.arm])
        jv[:, self.arm] = torch.where(m, torch.zeros_like(jv[:, self.arm]), jv[:, self.arm])
        s = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s, vel_w, facing)
        scan = height_scan(self.flat, 0.5, s, self.grid, self.stand)
        if bool(self.terrain.any()) and hasattr(e, "support_height"):
            g = lambda x, y: e.support_height(torch.stack([x, y], -1))
            scan_t = height_scan(self.flat, 0.5, s, self.grid, self.stand, ground=g)
            scan = torch.where(self.terrain[:, None], scan_t, scan)
        ao = actor_obs(s, cmd, self.last, scan)
        if self.foot_scan:
            from .env import foot_scan_obs
            if bool(self.terrain.any()) and hasattr(e, "support_height"):
                g_fn = lambda x, y: torch.where(self.terrain[:, None], e.support_height(torch.stack([x, y], -1)), torch.zeros_like(x))
            else:
                g_fn = lambda x, y: torch.zeros_like(x)
            fpos = e.site[:, self.foot_sids]
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], g_fn, self.site_z0)], dim=1)
        return ao

    @torch.no_grad()
    def act(self, vel_w, facing, upper, hand, upper_mask=None):
        a = super().act(vel_w, facing, upper, hand, upper_mask)
        a[:, :NB] = a[:, :NB] + self.leg_offset()
        return a


# ==================================================================================================== arm kinematics
class ArmKin:
    """Right-arm IK toward a grasp-site target with the PALM_VERTICAL palm (yaw-aligned with the heading), gravity
    feed-forward, and tracking-error compensation (all stateless functions of the current env state)."""

    def __init__(self, env):
        self.env = env
        e = env
        dev = e.dev
        self.dev = dev
        self.fk = TorchFK(e.robot, dev)
        def kk(ax):
            if ax is None:
                return None
            x, y, z = [float(v) for v in ax]
            K = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float32, device=dev)
            return ax.to(dev), K, K @ K
        self.links = [[(pos, Rb, kk(ax), ji) for pos, Rb, ax, ji in ch["links"]] for ch in self.fk.chains]
        self.eye3 = torch.eye(3, device=dev)
        self.J = list(e.robot.joint_names)
        self.dq, self.sc = e.default_q, e.scale
        self.up_idx = torch.tensor(UPPER, device=dev)
        q = torch.as_tensor(np.asarray(e.robot.default_q), dtype=torch.float32, device=dev).clone()
        for k, v in PV.items():
            q[self.J.index(k)] = v
        self.q_pv = q
        _, R = self.fk.fk(q[None], 1)
        self.R_pv = R[0]                       # palm (site) orientation in the pelvis frame, standing, PALM_VERTICAL
        self.kp = torch.as_tensor(np.asarray(e.robot.kp), dtype=torch.float32, device=dev)
        import warp as wp
        self._bias = wp.to_torch(e.sim.d.qfrc_bias)
        self.rarm = torch.tensor(R_ARM, device=dev)
        self.lo, self.hi = e.lo, e.hi

    def gravity_ff(self) -> torch.Tensor:
        """(n, 29) action-unit feed-forward for the arms + waist yaw (zero elsewhere)."""
        e = self.env
        ff = torch.zeros(e.n, NB, device=self.dev)
        j = torch.tensor(ARM_IDX, device=self.dev)
        ff[:, j] = self._bias[:, e.vadr[j]] / (self.kp[j] * e.str_s[:, None] * self.sc[j])
        return ff

    def to_pelvis(self, pw: torch.Tensor) -> torch.Tensor:
        e = self.env
        return quat_rotate_inverse(e.qpos[:, 3:7], pw - e.qpos[:, :3])

    def palm_R_world(self, yaw: torch.Tensor) -> torch.Tensor:
        return rotz(yaw) @ getattr(self, "R_grip", self.R_pv)

    def fk_jac(self, q: torch.Tensor, side: int = 1):
        """FK of the grasp site in the pelvis frame plus the analytic 6 x 7 Jacobian (position, rotation) of the 7
        arm joints of `side`. One pass over the chain (TorchFK's links)."""
        ch = self.fk.chains[side]
        links = self.links[side]
        n = q.shape[0]
        R = torch.eye(3, device=q.device).expand(n, 3, 3)
        p = torch.zeros(n, 3, device=q.device)
        arm = self.fk.arm[side]
        axes, pts = {}, {}
        for pos, Rb, ak, ji in links:
            p = p + (R @ pos)
            R = R @ Rb
            if ji is not None:
                axd, K, K2 = ak
                a = q[:, ji][:, None, None]
                R = R @ (self.eye3 + torch.sin(a) * K + (1 - torch.cos(a)) * K2)
                if ji in arm:
                    axes[ji] = R @ axd
                    pts[ji] = p
        ps = p + R @ ch["site"]
        Rs = R @ ch["site_R"]
        Jp = torch.stack([torch.linalg.cross(axes[j], ps - pts[j], dim=-1) for j in arm], 2)
        Jr = torch.stack([axes[j] for j in arm], 2)
        return ps, Rs, Jp, Jr

    # ---- seed table: IK solutions on a grid of pelvis-frame targets (PALM_VERTICAL palm), found once at start-up
    # with random restarts. The runtime DLS starts from the nearest grid solution (and from the applied arm pose) so it
    # does not get stuck in the local minima a single PALM_VERTICAL seed falls into (measured: 2-7 cm residuals at
    # reachable low / lateral targets).
    GX, GY, GZ = (0.05, 0.55, 0.05), (-0.50, 0.05, 0.05), (-0.35, 0.45, 0.05)

    def _dls(self, q, tgt, Rt, iters, w_rot=0.3, lam=2e-3):
        arm = self.fk.arm[1]
        eye = torch.eye(6, device=q.device)
        for _ in range(iters):
            ps, Rs, Jp, Jr = self.fk_jac(q, 1)
            Re = Rt @ Rs.transpose(1, 2)
            rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
            err = torch.cat([tgt - ps, w_rot * rv], 1)
            Jm = torch.cat([Jp, w_rot * Jr], 1)
            A = Jm @ Jm.transpose(1, 2) + lam * eye
            dq = (Jm.transpose(1, 2) @ torch.linalg.solve(A, err[..., None]))[..., 0]
            q[:, arm] = q[:, arm] + dq.clamp(-0.3, 0.3)
            q = torch.maximum(torch.minimum(q, self.hi), self.lo)
        ps, Rs, _, _ = self.fk_jac(q, 1)
        Re = Rt @ Rs.transpose(1, 2)
        rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
        return q, (tgt - ps).norm(dim=1), rv.norm(dim=1)

    def dls_side(self, q, tgt, Rt, iters, side, w_rot=0.3, lam=2e-3):
        """_dls for either arm (side 0 left, 1 right); q (n, 29) absolute, targets in the pelvis frame."""
        arm = self.fk.arm[side]
        eye = torch.eye(6, device=q.device)
        q = q.clone()
        for _ in range(iters):
            ps, Rs, Jp, Jr = self.fk_jac(q, side)
            Re = Rt @ Rs.transpose(1, 2)
            rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
            err = torch.cat([tgt - ps, w_rot * rv], 1)
            Jm = torch.cat([Jp, w_rot * Jr], 1)
            A = Jm @ Jm.transpose(1, 2) + lam * eye
            dq = (Jm.transpose(1, 2) @ torch.linalg.solve(A, err[..., None]))[..., 0]
            q[:, arm] = q[:, arm] + dq.clamp(-0.3, 0.3)
            q = torch.maximum(torch.minimum(q, self.hi), self.lo)
        ps, _, _, _ = self.fk_jac(q, side)
        return q, (tgt - ps).norm(dim=1)

    def _build_seeds(self, restarts: int = 10, iters: int = 60):
        ax = [torch.arange(a, b + 1e-6, c, device=self.dev) for a, b, c in (self.GX, self.GY, self.GZ)]
        X, Y, Z = torch.meshgrid(*ax, indexing="ij")
        T = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], 1)
        m = T.shape[0]
        arm = self.fk.arm[1]
        g = torch.Generator(device=self.dev).manual_seed(0)
        best_q = self.q_pv.expand(m, -1).clone()
        best = torch.full((m,), 9.0, device=self.dev)
        Rt = getattr(self, "R_grip", self.R_pv).expand(m, 3, 3)
        for r in range(restarts):
            q = self.q_pv.expand(m, -1).clone()
            q[:, 12:15] = 0.0
            if r:
                lo, hi = self.lo[arm], self.hi[arm]
                q[:, arm] = lo + (hi - lo) * torch.rand(m, len(arm), device=self.dev, generator=g)
            q, ep, er = self._dls(q, T, Rt, iters)
            sc = ep + 0.05 * er
            better = sc < best
            best = torch.where(better, sc, best)
            best_q = torch.where(better[:, None], q, best_q)
        self.seed_shape = tuple(len(a) for a in ax)
        self.seed_q = best_q
        self.seed_err = best

    def seed_for(self, tgt: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "seed_q"):
            self._build_seeds()
        idx = []
        for k, (a, b, c) in enumerate((self.GX, self.GY, self.GZ)):
            idx.append(((tgt[:, k] - a) / c).round().long().clamp(0, self.seed_shape[k] - 1))
        flat = (idx[0] * self.seed_shape[1] + idx[1]) * self.seed_shape[2] + idx[2]
        return self.seed_q[flat].clone()

    def solve(self, site_w: torch.Tensor, yaw_palm: torch.Tensor, iters: int = 5, R_w: torch.Tensor | None = None,
              w_rot: float = 0.3, lam: float = 2e-3):
        """IK for the right grasp site at the world point site_w with the palm PALM_VERTICAL around world yaw yaw_palm
        (or a given world orientation R_w). Two seeds per world, both refined: the nearest seed-table solution and the
        applied arm pose (observable; keeps continuity). The applied-pose solution is kept unless the table one is
        clearly better. Returns (q29 absolute target, residual m)."""
        e = self.env
        n = e.n
        tgt = self.to_pelvis(site_w)
        Rroot = quat_to_mat(e.qpos[:, 3:7])
        Rw = R_w if R_w is not None else self.palm_R_world(yaw_palm)
        Rt = Rroot.transpose(1, 2) @ Rw
        q_tab = self.seed_for(tgt)
        q_ap = self.dq + self.sc * (e.filter.body - self.gravity_ff())
        both = torch.cat([q_tab, q_ap], 0)
        both[:, 12:15] = e.qpos[:, e.qadr[12:15]].repeat(2, 1)
        both = torch.maximum(torch.minimum(both, self.hi), self.lo)
        q2, ep, er = self._dls(both, tgt.repeat(2, 1), Rt.repeat(2, 1, 1), iters, w_rot, lam)
        sc = ep + 0.05 * er
        use_tab = (ep[n:] > 0.02) & (sc[:n] < sc[n:] - 0.01)      # keep the applied-pose branch unless it is stuck
        q = torch.where(use_tab[:, None], q2[:n], q2[n:])
        self.last_res = torch.where(use_tab, ep[:n], ep[n:])
        return q, self.last_res

    def mirror_arm(self, q: torch.Tensor) -> torch.Tensor:
        """(n, 29) with the right-arm joints mirrored into the left arm (and the left into the right)."""
        out = q.clone()
        sg = torch.tensor(MIRROR_Q, device=q.device)
        out[:, L_ARM] = q[:, R_ARM] * sg
        out[:, R_ARM] = q[:, L_ARM] * sg
        return out

    def solve_side(self, site_w: torch.Tensor, R_w: torch.Tensor, side: int, iters: int = 5, w_rot: float = 0.3,
                   lam: float = 2e-3):
        """kin.solve for either arm. side 1 = solve(); side 0: the left arm, seeded from the mirrored right seed table
        and from the applied left-arm pose. Returns (q29 absolute, residual m)."""
        if side == 1:
            return self.solve(site_w, None, iters, R_w=R_w, w_rot=w_rot, lam=lam)
        e = self.env
        n = e.n
        S = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=self.dev))
        tgt = self.to_pelvis(site_w)
        Rroot = quat_to_mat(e.qpos[:, 3:7])
        Rt = Rroot.transpose(1, 2) @ R_w
        q_tab = self.mirror_arm(self.seed_for(tgt * torch.tensor([1.0, -1.0, 1.0], device=self.dev)))
        q_ap = self.dq + self.sc * (e.filter.body - self.gravity_ff())
        both = torch.cat([q_tab, q_ap], 0)
        both[:, 12:15] = e.qpos[:, e.qadr[12:15]].repeat(2, 1)
        both = torch.maximum(torch.minimum(both, self.hi), self.lo)
        arm = self.fk.arm[0]
        eye = torch.eye(6, device=self.dev)
        T2, R2 = tgt.repeat(2, 1), Rt.repeat(2, 1, 1)
        q = both
        for _ in range(iters):
            ps, Rs, Jp, Jr = self.fk_jac(q, 0)
            Re = R2 @ Rs.transpose(1, 2)
            rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
            err = torch.cat([T2 - ps, w_rot * rv], 1)
            Jm = torch.cat([Jp, w_rot * Jr], 1)
            A = Jm @ Jm.transpose(1, 2) + lam * eye
            dq = (Jm.transpose(1, 2) @ torch.linalg.solve(A, err[..., None]))[..., 0]
            q = q.clone()
            q[:, arm] = q[:, arm] + dq.clamp(-0.3, 0.3)
            q = torch.maximum(torch.minimum(q, self.hi), self.lo)
        ps, Rs, _, _ = self.fk_jac(q, 0)
        Re = R2 @ Rs.transpose(1, 2)
        rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
        ep, er = (T2 - ps).norm(dim=1), rv.norm(dim=1)
        sc = ep + 0.05 * er
        use_tab = (ep[n:] > 0.02) & (sc[:n] < sc[n:] - 0.01)
        qq = torch.where(use_tab[:, None], q[:n], q[n:])
        self.last_res_l = torch.where(use_tab, ep[:n], ep[n:])
        return qq, self.last_res_l

    def rr_step(self, site_tgt_w: torch.Tensor, R_w: torch.Tensor, side: int, gain: float, w_rot: float = 0.3,
                lam: float = 4e-3, damp: float = 0.0) -> torch.Tensor:
        """Resolved-rate palm servo increment (n, 7) in ACTION units for the arm of `side`: gain * DLS(J) applied to
        the error between the target and the MEASURED grasp site / site orientation (Jacobian at the measured joint
        angles, pelvis frame). Stateless."""
        e = self.env
        q = e.qpos[:, e.qadr]
        _, Rs, Jp, Jr = self.fk_jac(q, side)
        Rroot = quat_to_mat(e.qpos[:, 3:7])
        Rt = Rroot.transpose(1, 2) @ R_w
        dp = quat_rotate_inverse(e.qpos[:, 3:7], site_tgt_w - e.site[:, e.grasp_site[side]])
        arm = self.fk.arm[side]
        if damp > 0:    # PI-like: subtract the site's own velocity (arm joints, pelvis frame) -> no limit cycle
            dp = dp - damp * (Jp @ e.qvel[:, e.vadr[arm]][..., None])[..., 0]
        Re = Rt @ Rs.transpose(1, 2)
        rv = 0.5 * torch.stack([Re[:, 2, 1] - Re[:, 1, 2], Re[:, 0, 2] - Re[:, 2, 0], Re[:, 1, 0] - Re[:, 0, 1]], 1)
        err = torch.cat([dp, w_rot * rv], 1)
        Jm = torch.cat([Jp, w_rot * Jr], 1)
        A = Jm @ Jm.transpose(1, 2) + lam * torch.eye(6, device=self.dev)
        dq = (Jm.transpose(1, 2) @ torch.linalg.solve(A, err[..., None]))[..., 0]
        return gain * dq / self.sc[arm]

    def site_of_applied(self) -> torch.Tensor:
        """World position the right grasp site would have if the arm sat exactly on its applied pose targets (minus
        the gravity feed-forward), from FK at the current pelvis pose."""
        e = self.env
        q = self.dq + self.sc * (e.filter.body - self.gravity_ff())
        q = q.clone()
        q[:, 12:15] = e.qpos[:, e.qadr[12:15]]
        p, _, _, _ = self.fk_jac(q, 1)
        return e.qpos[:, :3] + quat_rotate(e.qpos[:, 3:7], p)


# ==================================================================================================== base
class SkillBase:
    """Shared plumbing: the posture walker, arm kinematics, the per-step upper-body rate limit."""

    def __init__(self, env, walker: PostureWalker | None = None, kin: ArmKin | None = None):
        self.env = env
        self.dev = env.dev
        self.walker = walker or PostureWalker(env)
        self.kin = kin or ArmKin(env)
        self.up_idx = torch.tensor(UPPER, device=self.dev)
        self.J = list(env.robot.joint_names)
        self.sc, self.dq = env.scale, env.default_q
        e = env
        self.right_touch = e.touch_adr[6:]
        self.knee_idx = self.walker.knee

    def root(self):
        e = self.env
        return e.qpos[:, :3], yaw_of(e.qpos[:, 3:7])

    def touch(self):
        e = self.env
        return e.sens[:, e.touch_adr]              # (n, 12) N: left thumb..pinky, palm, right thumb..pinky, palm

    def squat_est(self) -> torch.Tensor:
        """Observable squat depth: mean knee flexion above the default (rad)."""
        e = self.env
        kq = e.qpos[:, e.qadr[self.knee_idx]].amin(1)      # the stance knee (a swing knee is not a squat)
        return (kq - KNEE_DEFAULT).clamp(0.0, 1.2)

    def squat_cmd(self, target: torch.Tensor, walking: torch.Tensor, rate: float = 0.012) -> torch.Tensor:
        """Knee offset to command this step: the walker's current offset moved toward target at <= rate rad/step
        (the offset is part of the applied leg action; it is reset with the walker). 0 while walking."""
        cur = self.walker.squat
        k = cur + (target - cur).clamp(-rate, rate)
        k = torch.where(walking, torch.zeros_like(k), k)
        return k.clamp(0.0, SQUAT_MAX)

    def goto_cmd(self, target_xy, target_yaw, vmax=0.45, vmin=0.42, tol=0.05, yaw_tol=0.06):
        """World velocity + facing for the walker toward a stand pose. walker_v2 stands still below ~0.35 m/s commands,
        so the command is a step to >= vmin while farther than tol (no ramps: it does not start under a >= 1 s ramp)."""
        p, yaw = self.root()
        d = target_xy - p[:, :2]
        dist = d.norm(dim=1)
        sp = torch.where(dist < tol, torch.zeros_like(dist), torch.full_like(dist, vmax).clamp(min=vmin))
        v = d / dist.clamp(min=1e-4)[:, None] * sp[:, None]
        # far away: face the direction of travel; near: turn to the final facing
        v = self.avoid(v, target_xy)
        travel = torch.atan2(v[:, 1], v[:, 0])
        face = torch.where(dist > 0.45, torch.where(sp > 0, travel, target_yaw), target_yaw)
        # walking backward / sideways is slow and unsteady: inside 0.45 m allow it, otherwise walk forward
        return v, face, dist, wrap(target_yaw - yaw)

    def avoid(self, v: torch.Tensor, target_xy: torch.Tensor, margin: float = 0.45, push: float = 0.30):
        """Fixture avoidance for a world velocity command (n, 2): near an obstacle box (env.rects, the fixtures'
        oriented footprints) the component of v pointing into it is removed (the robot slides along it), and inside
        `push` m of its face the robot is pushed out. A box that contains the target point's neighbourhood (the
        support being worked at) only pushes, it does not deflect. Stateless."""
        e = self.env
        R = getattr(e, "rects", None)
        if R is None:
            return v
        no = int(getattr(self, "n_obst", 10))
        R = R[:, :no]
        excl = getattr(self, "avoid_exclude", None)
        p, _ = self.root()
        out = v.clone()
        for j in range(R.shape[1]):
            if excl is not None and j in excl:
                continue
            c, yw, hx, hy = R[:, j, :2], R[:, j, 2], R[:, j, 3], R[:, j, 4]
            cy, sy = torch.cos(yw), torch.sin(yw)
            dd = p[:, :2] - c
            lx, ly = cy * dd[:, 0] + sy * dd[:, 1], -sy * dd[:, 0] + cy * dd[:, 1]
            nx_, ny_ = lx - lx.clamp(-hx, hx), ly - ly.clamp(-hy, hy)
            dist = torch.sqrt(nx_ ** 2 + ny_ ** 2).clamp(min=1e-4)
            n_w = torch.stack([cy * nx_ - sy * ny_, sy * nx_ + cy * ny_], 1) / dist[:, None]
            dt = target_xy - c
            tlx, tly = cy * dt[:, 0] + sy * dt[:, 1], -sy * dt[:, 0] + cy * dt[:, 1]
            tdist = torch.sqrt((tlx - tlx.clamp(-hx, hx)) ** 2 + (tly - tly.clamp(-hy, hy)) ** 2)
            near = (dist < margin) & (tdist > dist + 0.05)        # the target is not right at this box
            into = (out * n_w).sum(1)
            out = torch.where((near & (into < 0))[:, None], out - into[:, None] * n_w, out)
            sp_ = v.norm(dim=1)
            out = torch.where(((dist < push) & (tdist > dist + 0.05) & (sp_ > 0.05))[:, None], out + n_w * (0.25 * (push - dist) / push)[:, None], out)
            # keep the speed (the walker stands still below ~0.35 m/s): renormalize to the requested speed
            on = out.norm(dim=1, keepdim=True).clamp(min=1e-4)
            out = torch.where((near & (sp_ > 0.05))[:, None], out / on * sp_[:, None], out)
        return out

    def approach_cmd(self, stand_xy, final_yaw, back=0.45, vmax=0.45, loose=False, no_over=False):
        """Walk to a stand pose ALONG its final heading: first to a point `back` m behind it (facing the travel
        direction), then straight forward onto it, so the robot arrives facing final_yaw (walker_v2 turns readily
        while walking but barely pivots for small facing errors). Stateless: the branch is chosen from the robot's
        pose relative to the stand line."""
        p, yaw = self.root()
        c, s = torch.cos(final_yaw), torch.sin(final_yaw)
        d = p[:, :2] - stand_xy
        along = c * d[:, 0] + s * d[:, 1]
        lat = -s * d[:, 0] + c * d[:, 1]
        yerr = wrap(final_yaw - yaw)
        on_line = (lat.abs() < 0.06 + 0.25 * (-along).clamp(min=0.0)) & (along < 0.08) & (yerr.abs() < 0.6)
        near = d.norm(dim=1) < 0.30
        on_line = on_line | near
        pre = stand_xy - back * torch.stack([c, s], 1)
        aim = stand_xy + (-0.03 if no_over else 0.05) * torch.stack([c, s], 1)   # walker stops short (v3 grasp: never past)
        tgt = torch.where(on_line[:, None], aim, pre)
        v, face, dist_t, _ = self.goto_cmd(tgt, final_yaw, vmax=vmax)
        face = torch.where(on_line, final_yaw, face)
        dist = (p[:, :2] - stand_xy).norm(dim=1)
        # the work zone = where walking stops (the arm IK absorbs the remaining offset); no hysteresis needed
        zone = ((dist < 0.17) & (along > -0.10) & (lat.abs() < 0.12)) | (dist < 0.10)
        zone = zone & (yerr.abs() < 0.30)
        if no_over:      # past the stand pose toward the support (hips / thighs at a table slab): not a work pose
            zone = zone & (along < (0.03 if P_TOP else 0.05))   # Phase 4: 0.0 stalled 1-2 cm past the stand (traced)
        if loose:      # placing: the arm can absorb more stand-pose error than the precise side grasp can
            zone = zone | ((dist < 0.20) & (yerr.abs() < 0.45))
        # once working there (squatted, or the hand already out), small drifts do not end the work: wider zone
        busy = (self.walker.squat > 0.10) | getattr(self, "_busy", torch.zeros_like(zone))
        zone = zone | (busy & (dist < 0.26) & (yerr.abs() < 0.50))
        v = torch.where(zone[:, None], torch.zeros_like(v), v)
        self._zone = zone
        return v, face, dist, yerr

    def arm_step(self, up_target: torch.Tensor, rate: torch.Tensor, lin: torch.Tensor | None = None) -> torch.Tensor:
        """Move the applied upper-body action toward up_target (n, 15) by <= rate (n,) units per step, as an
        exponential approach with a rate cap (smooth, no hidden state: starts from the applied action)."""
        e = self.env
        cur = e.filter.body[:, self.up_idx]
        d = up_target - cur
        step = (0.2 * d).clamp(-rate[:, None], rate[:, None])
        step = torch.where(d.abs() < 0.004, d, step)
        if lin is not None:      # constant-rate move (fast swings): the filter's per-joint limit is 1.5 units/step
            step = torch.where(lin[:, None], d.clamp(-rate[:, None], rate[:, None]), step)
        return cur + step

    def to_upper(self, q29: torch.Tensor) -> torch.Tensor:
        return ((q29 - self.dq) / self.sc)[:, self.up_idx]


# ==================================================================================================== PICK_AND_PLACE
PH_FULL, PH_GRASP, PH_PLACE = 0, 1, 2


class PickPlaceSkill(SkillBase):
    """Right-hand side grasp (GRASP_READY recipe) -> lift -> carry while walking -> insert / drop into a slot.

    geo (per world, world frame, from the env each step): item_pos (n,3), item_quat (n,4), item_vel (n,3),
    item_half (n,3), support_z (n,) top of the item's support at command start, dst_pos (n,3) slot centre,
    dst_n (n,3) insertion direction (unit; horizontal = slot opening, (0,0,-1) = drop from above), dst_half (n,3) slot box
    half extents in its own frame, dst_yaw (n,), phase (n,) long PH_FULL / PH_GRASP / PH_PLACE, active (n,) bool.

    Phase (derived every step): held (item in the closed right hand, off its support) -> carry/insert/release;
    else released-into-slot -> retract and stand; else at the grasp stand pose -> squat/reach/seat/close/lift;
    else walk to the grasp stand pose.
    """
    REACH_X, REACH_Y = 0.20, -0.32       # item in the heading frame at the grasp stand pose (knees clear the support)
    PRE_D = 0.05                         # pre-grasp distance along the palm normal (m)
    ZMIN_REL = 0.03                      # lowest comfortable site height above the standing pelvis (m) w/o squat
    CARRY = (0.34, -0.17, 0.20)          # carried site position in the pelvis frame (lift pose, GRASP_READY)
    INS_X, INS_Y = 0.36, -0.18           # item position (heading frame) at the insertion stand pose

    def __init__(self, env, side: int = 1, **kw):
        super().__init__(env, **kw)
        self.dbg = {}
        self.side = side                       # 1 right hand (default), 0 left hand (mirror image of the right recipe)
        self.ms = 1.0 if side == 1 else -1.0   # mirror sign for lateral (y) offsets that are written for the right hand
        if P_TOP:
            self.kin.R_grip = torch.tensor(R_TOPX, device=self.dev) @ self.kin.R_pv
            self.CARRY = TOP_CARRY
        S = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=self.dev))
        Rg = getattr(self.kin, "R_grip", self.kin.R_pv)
        self.R_grip = Rg if side == 1 else S @ Rg @ S          # palm (site) orientation in the pelvis frame, this hand
        self.CARRY = (self.CARRY[0], self.ms * self.CARRY[1], self.CARRY[2])
        self.REACH_Y = self.ms * self.REACH_Y
        self.INS_Y = self.ms * self.INS_Y
        hs = slice(6 * side, 6 * side + 6)
        self.hs = hs
        self.arm_cols = [i for i, j in enumerate(UPPER) if j in (R_ARM if side == 1 else L_ARM)]
        self.other_cols = [i for i, j in enumerate(UPPER) if j in (L_ARM if side == 1 else R_ARM)]
        # set per step by the dispatcher: worlds whose OTHER hand holds something that must be kept (the sword)
        self.keep_other = torch.zeros(env.n, dtype=torch.bool, device=self.dev)

    def palm_R(self, yaw_palm):
        return rotz(yaw_palm) @ self.R_grip

    # ------------------------------------------------------------------------------------------------ geometry
    def seat_site(self, item_pos, half_y, yaw_palm):
        """World site target that puts the item at the GRASP_READY seat for a palm at world yaw yaw_palm."""
        R = self.palm_R(yaw_palm)
        off = torch.stack([torch.zeros_like(half_y), self.ms * (half_y + SEAT_DY), torch.full_like(half_y, P_DZ if PICK_V3 else SEAT_DZ)], 1)
        return item_pos - (R @ off[..., None])[..., 0], R

    def grasp_heading(self, item_pos, item_quat, clear_fn=None, height_fn=None, item_bottom=None):
        """Robot yaw for the grasp: the palm normal (robot +y) along one of the item's 4 horizontal face normals: the
        candidate closest to the robot's bearing toward the item whose stand pose (and toes, and the approach point
        behind it) is on clear floor (clear_fn(xy (n,k,2)) -> (n,k) bool, e.g. no table/fixture footprint)."""
        p, yaw = self.root()
        n = p.shape[0]
        bearing = torch.atan2(item_pos[:, 1] - p[:, 1], item_pos[:, 0] - p[:, 0])
        iy = yaw_of(item_quat)
        cand = wrap(iy[:, None] + torch.arange(4, device=self.dev)[None] * (math.pi / 2))      # (n, 4)
        self._iy = iy
        if PICK_V3:
            return self._grasp_heading_v3(item_pos, cand, yaw, bearing, clear_fn, height_fn, item_bottom)
        # at the stand pose the item sits at atan2(REACH_Y, REACH_X) (~ -42 deg) from the heading: far away, aim the
        # heading that way off the bearing; within 0.9 m keep the candidate closest to the CURRENT heading (stable:
        # the bearing swings through the 45-deg face boundaries as the robot walks around the support)
        want = bearing - math.atan2(self.REACH_Y, self.REACH_X)
        near = (item_pos[:, :2] - p[:, :2]).norm(dim=1) < 0.9
        want = torch.where(near, yaw, want)
        cost = wrap(cand - want[:, None]).abs()
        self.no_clear_stand = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if clear_fn is not None:
            c, s = torch.cos(cand), torch.sin(cand)
            pts = []
            # body footprint around the stand pose (heading frame, from the pelvis): hips/arms +-0.20, toes
            # 0.15 ahead +-0.13, the knee/shin point 0.10 ahead, and the line-approach point 0.45 behind
            for bx, by in ((0.0, 0.20), (0.0, -0.20), (0.15, 0.13), (0.15, -0.13), (0.10, 0.0), (-0.45, 0.0)):
                fx, fy = -self.REACH_X + bx, -self.REACH_Y + by
                pts.append(item_pos[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
            P = torch.stack(pts, 2).view(n, 4 * len(pts), 2)
            ok = clear_fn(P).view(n, 4, len(pts)).all(-1)
            if height_fn is not None and item_bottom is not None:
                # the forearm/elbow region behind-right of the item must not be over a surface just below the item
                # (an arm touching a table top counts as body contact = a fall): blocks table items whose support
                # extends under the arm; a pedestal's 0.2 m top does not reach that far
                # strict (default): 3 forearm points -> table items whose slab runs under the arm are skipped
                # (held-out s7: 0 falls, 6 % GRASP_ONLY); GAMEBORN_INTERACT_TABLE=1: 1 point -> reaches over table
                # edges (held-out s7: 25 % success but 16 % falls, arm-on-slab contact)
                pts_fa = ((-0.16, -0.06),) if os.environ.get("GAMEBORN_INTERACT_TABLE") == "1" else                     ((-0.10, -0.06), (-0.16, -0.06), (-0.22, -0.10))
                for fx, fy in pts_fa:
                    pe = item_pos[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1)
                    ok = ok & (height_fn(pe) < (item_bottom[:, None] - 0.20))
            cost = cost + (~ok).float() * 10.0
        best = cost.argmin(1, keepdim=True)
        self.no_clear_stand = cost.gather(1, best)[:, 0] >= 10.0      # every face blocked: the item is not reachable
        return cand.gather(1, best)[:, 0]

    def _grasp_heading_v3(self, item_pos, cand, yaw, bearing, clear_fn, height_fn, item_bottom):
        """v3: candidates = 4 item faces x 2 stand depths (REACH_X, P_REACH_X2). Body footprint on clear floor (feet,
        knees, approach line), hips/thigh fronts and the forearm/elbow clear of any surface near the item's height
        (wrist over a table edge is allowed: it rides 3+ cm above the slab). Prefers the near depth and the face closest
        to the current heading (near) / the bearing (far). Sets self.reach_x (n,)."""
        p, _ = self.root()
        n = p.shape[0]
        want = bearing - math.atan2(self.REACH_Y, self.REACH_X)
        near = (item_pos[:, :2] - p[:, :2]).norm(dim=1) < 0.9
        want = torch.where(near, yaw, want)
        K = len(P_STANDS)
        extra = 0.0
        if P_TOP and TOP_EDGE and hasattr(self.env, "fx_yaw"):
            from .general_env import FXI
            k4 = torch.arange(4, device=self.dev)[None] * (math.pi / 2)
            edges = torch.cat([wrap(self.env.fx_yaw[:, FXI["table"]][:, None] + k4),
                               wrap(self.env.fx_yaw[:, FXI["pedestal"]][:, None] + k4)], 1)       # (n, 8)
            cand = torch.cat([cand, edges], 1)                                             # (n, 12)
        NB_ = cand.shape[1]
        C = torch.cat([cand] * K, 1)                                                     # (n, NB_*K)
        RX = torch.cat([torch.full_like(cand, a) for a, _, _, _ in P_STANDS], 1)
        is_edge = torch.cat([(torch.arange(NB_, device=self.dev) >= 4).float()[None].expand(cand.shape[0], -1)] * K, 1)
        RY = torch.cat([torch.full_like(cand, self.ms * b) for _, b, _, _ in P_STANDS], 1)
        ZM = torch.cat([torch.full_like(cand, z_) for _, _, _, z_ in P_STANDS], 1)
        cost = wrap(C - want[:, None]).abs() + torch.cat([torch.full_like(cand, w) for _, _, w, _ in P_STANDS], 1)
        cost = cost + is_edge * TOP_EDGE_COST
        c, s = torch.cos(C), torch.sin(C)
        NC = NB_ * K
        if P_TOP:
            # stability: near the item, prefer the candidate whose stand pose the robot is already on (traced: the face
            # choice flipped while the hand was at the item, the stand jumped 0.2 m and the hand swept the item away)
            sxy = item_pos[:, None, :2] - torch.stack([c * RX - s * RY, s * RX + c * RY], -1)
            dst_ = (sxy - p[:, None, :2]).norm(dim=-1)
            cost = cost + torch.where(near[:, None], 3.0 * dst_, torch.zeros_like(dst_))
        if clear_fn is not None:
            pts = []
            for bx, by in ((0.0, 0.20), (0.0, -0.20), (0.15, 0.13), (0.15, -0.13), (0.10, 0.0), (-0.45, 0.0)) + KNEE_PTS:
                fx, fy = -RX + bx, -RY + by
                pts.append(item_pos[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
            # the walk there: from the robot to the line-approach point 0.45 m behind the stand pose, body width +-0.22
            fs = (0.2, 0.4, 0.6, 0.8, 0.95) if P_GEOM != "c" else ()
            sx = item_pos[:, None, 0] - (c * RX - s * RY)
            sy = item_pos[:, None, 1] - (s * RX + c * RY)
            prx, pry = sx - 0.45 * c, sy - 0.45 * s
            for f in fs:
                bx_ = p[:, None, 0] + f * (prx - p[:, None, 0])
                by_ = p[:, None, 1] + f * (pry - p[:, None, 1])
                dx_, dy_ = prx - p[:, None, 0], pry - p[:, None, 1]
                L_ = torch.sqrt(dx_ ** 2 + dy_ ** 2).clamp(min=1e-3)
                for lat in (-0.22, 0.0, 0.22):
                    pts.append(torch.stack([bx_ - lat * dy_ / L_, by_ + lat * dx_ / L_], -1))
            P = torch.stack(pts, 2).view(n, NC * len(pts), 2)
            okall = clear_fn(P).view(n, NC, len(pts))
            nfp = 6 + len(KNEE_PTS)
            self._ck = dict(foot=okall[..., :nfp].all(-1), path=okall[..., nfp:].all(-1))
            if P_PATH_HARD:
                ok = okall.all(-1)
            else:   # Phase 4: a blocked straight walk line only costs (the walker's fixture avoidance goes around);
                    # as a hard reject it left 10 of 20 stand-less table items without a stand (pick_stance_diag.py)
                ok = self._ck["foot"]
                cost = cost + (~self._ck["path"]).float() * P_PATH_COST
            if height_fn is not None and item_bottom is not None:
                # surfaces near item height: hips / thigh fronts (pelvis frame) and forearm / elbow (item frame)
                hp = []
                for bx, by in HIP_PTS:
                    fx, fy = -RX + bx, -RY + by
                    hp.append(item_pos[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
                for fx, fy in (() if P_TOP else ((-0.17, -0.06), (-0.24, -0.08))):
                    hp.append(item_pos[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
                H = torch.stack(hp, 2).view(n, NC * len(hp), 2)
                okh = (height_fn(H) < (item_bottom[:, None] - 0.20)).view(n, NC, len(hp)).all(-1)
                ok = ok & okh
                self._ck["hip"] = okh
            if P_TOP and hasattr(self.env, "fx_pos"):
                posts = support_posts_xy(self.env)                                     # (n, 5, 2)
                tp = []
                for bx, by in TOP_THIGH_PTS:
                    fx, fy = -RX + bx, -RY + by
                    tp.append(item_pos[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
                T_ = torch.stack(tp, 2)                                                  # (n, NC, k, 2)
                dpost = (T_[:, :, :, None, :] - posts[:, None, None, :, :]).norm(dim=-1).amin(2)   # (n, NC, 5)
                okp = (dpost[..., :-1].amin(-1) > TOP_LEG_CLEAR) & (dpost[..., -1] > TOP_COL_CLEAR)
                ok = ok & okp
                self._ck["post"] = okp
            cost = cost + (~ok).float() * 10.0
        best = cost.argmin(1, keepdim=True)
        self.no_clear_stand = cost.gather(1, best)[:, 0] >= 10.0
        self.reach_x = RX.gather(1, best)[:, 0]
        self.reach_y = RY.gather(1, best)[:, 0]
        self.zmin = ZM.gather(1, best)[:, 0]
        return C.gather(1, best)[:, 0]

    # ------------------------------------------------------------------------------------------------ plan
    @torch.no_grad()
    def plan(self, geo: dict):
        """-> dict(vel_w (n,2), facing (n,), upper (n,15) target, hand (n,12), rate (n,), squat (n,) target knee)."""
        e, kin = self.env, self.kin
        n, dev = e.n, self.dev
        p, yaw = self.root()
        ip, iq, iv, half = geo["item_pos"], geo["item_quat"], geo["item_vel"], geo["item_half"]
        hy = half[:, :2].amax(1)               # side grasp: the palm faces one horizontal face (cubes: any)
        hz = half[:, 2]
        if P_TOP:
            hy = hz                             # top grip: the palm faces the item's top: half extent along the normal
        sd = self.side
        site = e.site[:, e.grasp_site[sd]]
        hc = e.filter.hand[:, self.hs]          # applied command of this hand 0..1
        touch = self.touch()
        rt = touch[:, self.hs]
        # --- item relative to the hand (palm frame from the current site orientation)
        Rs = quat_to_mat(e.xquat[:, e.robot.palm_body[sd]]) if hasattr(e, "xquat") else None
        rel = (Rs.transpose(1, 2) @ (ip - site)[..., None])[..., 0]
        rel = rel * torch.tensor([1.0, self.ms, 1.0], device=dev)    # left hand: mirrored into right-hand palm coordinates
        seat_rel = torch.stack([torch.zeros_like(hy), hy + SEAT_DY, torch.full_like(hy, P_DZ if PICK_V3 else SEAT_DZ)], 1)
        in_palm = (rel - seat_rel).norm(dim=1) < 0.035
        closed = hc[:, 2:].amin(1) > (0.8 if PICK_V3 else 0.9)     # v3: the eased hold squeeze (0.85) still counts
        gripping = (rt[:, :5].sum(1) > 4.0) | (rt[:, 5] > 4.0)
        support_z = geo["support_z"]
        off_support = ip[:, 2] - hz > support_z + 0.015
        if P_SUPNOW and geo.get("height_fn") is not None:
            # v2 (opt-in): off the support = above the surface CURRENTLY under the item (the pick-time support height
            # is wrong away from the support: an item carried to a furnace hearth lower than its table read as
            # not lifted, the skill fell back to its grasp branch and never inserted; traced pick/ev/tr7.log)
            sup_now = geo["height_fn"](ip[:, None, :2], (ip[:, 2] - hz)[:, None])[:, 0]
            off_support = ip[:, 2] - hz > sup_now + 0.015
        held = in_palm & closed & gripping
        if P_TOP and getattr(e, "hand_item", None) is not None:
            # the item hangs under the palm and sags > 3.5 cm from the seat while carried / inserted: held flickered,
            # the skill fell back to the grasp branch and the insertion never converged (traced). A closed, gripping
            # right hand in contact with the item holds it.
            ar_ = torch.arange(n, device=dev)
            touch_it = e.hand_item[ar_, sd, e.c["e0"].clamp(0, 4)]
            held = held | (touch_it & closed & gripping & ((rel - seat_rel).norm(dim=1) < 0.08))
        if P_CARRY_KEEP:
            # Phase 4: a closed hand with the item hanging off its support within 10 cm of the grasp site holds it, even
            # when the touch sensors / contact flags flicker while walking (traced: a 1-step "not held" dropped the
            # skill into its grasp branch, which opens the hand: 16/64 FULL furnace items dropped during the carry)
            held = held | (closed & off_support & ((ip - site).norm(dim=1) < 0.10) & (iv.norm(dim=1) < 1.0))
        lifted = held & off_support
        # --- destination
        dpos, dn = geo["dst_pos"], geo["dst_n"]
        drop_mode = dn[:, 2] < -0.7                                  # insertion from above (chest / gap)
        dn_h = torch.nn.functional.normalize(dn[:, :2] + 1e-6, dim=1)
        in_slot = self._inside(ip, dpos, geo["dst_half"], geo["dst_yaw"])
        near_dst = (ip - dpos).norm(dim=1) < 0.35
        hand_open = hc[:, 2:].amin(1) < 0.9
        released = ~held & hand_open & near_dst & (in_slot | (iv.norm(dim=1) > 0.05) | ((site - ip).norm(dim=1) < 0.12))
        phase = geo["phase"]
        place_wanted = phase != PH_GRASP
        # =========================================================================== grasp side
        g_yaw = self.grasp_heading(ip, iq, geo.get("clear_fn"), geo.get("height_fn"), ip[:, 2] - hz)
        cg, sg = torch.cos(g_yaw), torch.sin(g_yaw)
        RXg = self.reach_x if (PICK_V3 and hasattr(self, "reach_x")) else torch.full_like(cg, self.REACH_X)
        RYg = self.reach_y if (PICK_V3 and hasattr(self, "reach_y")) else torch.full_like(cg, self.REACH_Y)
        stand_g = ip[:, :2] - torch.stack([cg * RXg - sg * RYg, sg * RXg + cg * RYg], 1)
        if P_TOP:
            # palm yaw: the item face nearest the body heading (grasp: the target heading; holding: the current one)
            iy_ = yaw_of(iq)
            snap = lambda b: wrap(iy_ + torch.round(wrap(b - iy_) / (math.pi / 2)) * (math.pi / 2))
            p_yaw_g, p_yaw_now = snap(g_yaw), (snap(yaw) if TOP_EDGE else yaw)
        else:
            p_yaw_g, p_yaw_now = g_yaw, yaw
        seat, Rp = self.seat_site(ip, hy, p_yaw_g)
        normal = self.ms * Rp[:, :, 1]                               # palm normal, world (left palm faces -y)
        pre = seat - self.PRE_D * normal
        self._busy = ((site - ip).norm(dim=1) < 0.15) | (hc[:, 1] > 0.15)
        v_g, f_g, dist_g, yerr_g = self.approach_cmd(stand_g, g_yaw, no_over=PICK_V3 and P_GEOM != "c")
        self._busy = torch.zeros_like(self._busy)
        hand_near = (site - ip).norm(dim=1) < 0.16
        at_g = self._zone
        # squat needed so that the seat sits >= ZMIN_REL above the (lowered) pelvis
        need = (e.stand_z + (self.zmin if (PICK_V3 and hasattr(self, "zmin")) else self.ZMIN_REL)) - seat[:, 2]
        sq_g = squat_k_for_drop(need.clamp(min=0.0) + 0.01)
        sq_g = torch.where(need > -0.02, sq_g, torch.zeros_like(sq_g))
        sq_now = self.walker.squat
        squat_ready = (sq_now - sq_g).abs() < 0.05
        # hand path: pre -> seat (along the palm normal); close when seated; lift when the close has settled
        d_pre = (site - pre).norm(dim=1)
        d_seat = (site - seat).norm(dim=1)
        closing = hc[:, 1] > 0.15
        # the hand goes in only along the palm normal: from the pre-grasp point, or already in the pre->seat corridor
        vps = seat - pre
        tt = ((site - pre) * vps).sum(1) / vps.square().sum(1).clamp(min=1e-6)
        off_line = (site - (pre + tt[:, None] * vps)).norm(dim=1)
        in_corr = (tt > -0.3) & (tt < 1.3) & (off_line < 0.03)
        se = rel - seat_rel                       # palm-frame seat error: x along the fingers, y gap, z thumb-up
        miss = torch.zeros_like(closing)
        far = torch.zeros_like(closing)
        if PICK_V3:
            # (1) reach only from a settled stance; (2) go in only while the item rests (a pushed item -> back off);
            # (3) close only inside the GRASP_READY seat window (palm frame), keep closing inside a loose window;
            # (4) a close that ends without the item gripped in the palm (or a hand closed away from the seat) retreats
            # to the pre-grasp point, opens there and tries again. Everything from the current state.
            base_spd = e.qvel[:, :2].norm(dim=1)
            settled = (base_spd < P_SETTLE) & (e.qvel[:, 5].abs() < 0.3)
            unsettled = (base_spd > 2 * P_SETTLE) | (e.qvel[:, 5].abs() > 0.5)     # base moving: pull the hand back
            full = (hc[:, 2:].amin(1) > 0.95) & (hc[:, 0] > 0.9)
            win_t, win_l, miss, far = grasp_gate(se, closing, full, in_palm & gripping, held)
            item_moving = (iv.norm(dim=1) > 0.04) & ~closing
            go_in = at_g & squat_ready & ~item_moving & ((settled & ((d_pre < 0.02) | in_corr)) | (closing & ~miss & ~far))
            go_in = go_in & (closing | ~unsettled)
            palm_hit = (rt[:, 5] > 1.5) & (tt > 0.5) & (se[:, 0].abs() < 0.012) & (se[:, 2].abs() < 0.010)
            seated = go_in & ((~closing & (win_t | palm_hit)) | (closing & win_l & ~miss))
            # a hand that is already gripping the item in the palm keeps closing / lifting even if the stance flags
            # (zone, squat, settle) flicker: aborting a close drags the item off its riser
            grip_hold = closing & in_palm & gripping & ~far & ~miss
            seated = seated | grip_hold
        else:
            go_in = at_g & squat_ready & ((d_pre < 0.035) | in_corr | closing)
            palm_hit = (rt[:, 5] > 1.5) & (tt > 0.5)        # the palm reached the item face early: close there
            seated = go_in & ((d_seat < 0.018) | closing | palm_hit) & (in_palm | closing)
        lift_now = seated & (hc.amin(1) > 0.97)
        # target site for the grasp branch (tracking-error compensated)
        # hand path (all stateless): READY (tucked high in front of the chest, above the item's top) while closing in
        # and while the squat settles -> PRE_HI (10 cm above the pre-grasp point) -> PRE (straight down, beside the
        # item) -> SEAT (along the palm normal). The hanging hand of a walking robot passes within ~0.1 m of an item
        # at the stand pose, so the arm is tucked before the robot gets there.
        pre_hi = pre + torch.tensor([0.0, 0.0, 0.10], device=dev)
        rel_hi = (pre_hi[:, 2] - p[:, 2]).clamp(min=0.16) + 0.02
        ready = p + (rotz(yaw) @ torch.stack([torch.full_like(rel_hi, 0.14), torch.full_like(rel_hi, -0.14 * self.ms), rel_hi], 1)[..., None])[..., 0]
        over_pre = (site - pre)[:, :2].norm(dim=1) < 0.05
        # Cartesian carrots: joint-space interpolation toward a far target arcs the hand; instead the target moves
        # along the straight path a little ahead of the hand's projection on it (pre_hi -> pre, pre -> seat)
        lead_in = P_LEAD if PICK_V3 else 0.3
        if P_RR:    # alignment-gated descent: the carrot only advances along the palm normal while the hand is within
                    # P_ALIGN of the pre -> seat line (else it holds the projection and the servo corrects sideways)
            lead_in = torch.where(off_line < P_ALIGN, torch.full_like(tt, lead_in), torch.zeros_like(tt))
        carrot_in = pre + (tt + lead_in).clamp(0.0, 1.0)[:, None] * (seat - pre)
        vd = pre - pre_hi
        td = ((site - pre_hi) * vd).sum(1) / vd.square().sum(1).clamp(min=1e-6)
        off_dn = (site - (pre_hi + td.clamp(0.0, 1.0)[:, None] * vd)).norm(dim=1)
        lead_dn = torch.where(off_dn < 2 * P_ALIGN, torch.full_like(td, 0.25), torch.zeros_like(td)) if P_RR else 0.25
        carrot_dn = pre_hi + (td + lead_dn).clamp(0.0, 1.0)[:, None] * vd
        g_tgt = torch.where(go_in[:, None], carrot_in, torch.where(over_pre[:, None], carrot_dn, pre_hi))
        g_tgt = torch.where((go_in & closing)[:, None], seat, g_tgt)
        if PICK_V3:
            g_tgt = torch.where((seated & closing)[:, None], seat, g_tgt)
        g_tgt = torch.where((~squat_ready & ~go_in & ~closing)[:, None], ready, g_tgt)
        reach_ok = at_g & squat_ready
        approach_near = ~at_g & (dist_g < 0.9)
        if PICK_V3:     # walker_v2 does not START walking with a raised arm: lower it only when standing well clear
            stalled = (e.qvel[:, :2].norm(dim=1) < 0.08) & (dist_g > 0.12) & ((site - ip).norm(dim=1) > 0.30) & (P_GEOM != "c")
            approach_near = approach_near & ~stalled & ~(closing & seated)
        g_tgt = torch.where(approach_near[:, None], ready, g_tgt)
        if P_TOP:
            lost = ~at_g & ((site - ip).norm(dim=1) < 0.13) & ~closing
            g_tgt = torch.where(lost[:, None], site + torch.tensor([0.0, 0.0, 0.10], device=dev), g_tgt)
        lift_tgt = seat + torch.tensor([0.0, 0.0, P_LIFT], device=dev)
        g_tgt = torch.where((lift_now | lifted)[:, None], lift_tgt, g_tgt)
        g_tgt = torch.where(((miss | far) & ~lifted)[:, None], pre, g_tgt)        # v3 re-grasp: back off to pre
        hold_pre = ~place_wanted
        # =========================================================================== carry / place side
        # slot frame: local +x = the fixture's front (the opening / the side the robot works from); the robot faces
        # the front (yaw + pi). Item goal: horizontal slot -> just inside the opening (item fully past the face),
        # 4.5 cm above the chamber floor (the palm reaches 2.2 cm below the item, the sill is 1.5 cm);
        # drop slot (from above) -> above the box, near its front wall, 5 cm above the rim.
        dyaw = geo["dst_yaw"]
        ax = torch.stack([torch.cos(dyaw), torch.sin(dyaw)], 1)
        ins_yaw = wrap(dyaw + math.pi)
        dh = geo["dst_half"]
        depth = torch.where(drop_mode, (dh[:, 0] - hy - (P_CHEST_IN_V4 if P_V4 else 0.04)).clamp(min=0.0),
                            (dh[:, 0] - hy - (P_INS_DEPTH if PICK_V3 else 0.06)).clamp(min=0.0))
        goal_xy = dpos[:, :2] + ax * depth[:, None]
        goal_z = torch.where(drop_mode, dpos[:, 2] + dh[:, 2] + hz + (P_DROP_DZ_V4 if P_V4 else (P_DROP_DZ if PICK_V3 else 0.05)),
                             dpos[:, 2] - dh[:, 2] + (0.06 + hz).clamp(min=0.10))
        # Phase 4: NARROW drop slots (the lava-gap trench, 9 cm wide between two 0.4 m ledges): the near ledge is too
        # deep to reach across, so the robot works from a trench END (local +-y, the side nearer to it), faces along
        # the trench, holds the item over it 0.20 m in from the end cap and releases it low (bottom P_GAP_DZ over the
        # ledge tops) once it is centred across the trench within +-1.5 cm (the item is 5.6-6 cm, the trench 9 cm).
        gapm = drop_mode & (dh[:, 0] < 0.08)
        dd_ = p[:, :2] - dpos[:, :2]
        ly_r = -torch.sin(dyaw) * dd_[:, 0] + torch.cos(dyaw) * dd_[:, 1]
        sgn = torch.where(ly_r >= 0, 1.0, -1.0)
        ay = torch.stack([-torch.sin(dyaw), torch.cos(dyaw)], 1)
        goal_xy = torch.where(gapm[:, None], dpos[:, :2] + ay * (sgn * (dh[:, 1] - P_GAP_IN))[:, None], goal_xy)
        goal_z = torch.where(gapm, dpos[:, 2] + dh[:, 2] - 0.02 + P_GAP_DZ + hz, goal_z)
        ins_yaw = torch.where(gapm, wrap(dyaw - sgn * math.pi / 2), ins_yaw)
        item_goal = torch.cat([goal_xy, goal_z[:, None]], 1)
        ci, si = torch.cos(ins_yaw), torch.sin(ins_yaw)
        IX, IY = (P_INS_X, self.ms * P_INS_Y) if PICK_V3 else (self.INS_X, self.INS_Y)
        if PICK_V3:
            IX = torch.where(drop_mode, torch.full_like(ci, P_DROP_X), torch.full_like(ci, IX))
            IX = torch.where(gapm, torch.full_like(ci, P_GAP_X), IX)
        stand_d = goal_xy - torch.stack([ci * IX - si * IY, si * IX + ci * IY], 1)
        v_d, f_d, dist_d, yerr_d = self.approach_cmd(stand_d, ins_yaw, loose=True)
        at_d = self._zone
        dn_h = -ax
        pre_ins = torch.where(drop_mode[:, None], item_goal + torch.tensor([0.0, 0.0, 0.08], device=dev),
                              item_goal - 0.16 * torch.cat([dn_h, torch.zeros(n, 1, device=dev)], 1))
        # where the site must be for the item to be at a point (current grasp offset in the hand)
        off_w = ip - site
        site_for = lambda pt: pt - off_w
        d_item_pre = (ip - pre_ins).norm(dim=1)
        d_item_goal = (ip - item_goal).norm(dim=1)
        vi = item_goal - pre_ins
        ti = ((ip - pre_ins) * vi).sum(1) / vi.square().sum(1).clamp(min=1e-6)
        off_i = (ip - (pre_ins + ti[:, None] * vi)).norm(dim=1)
        inserting = held & at_d & ((d_item_pre < 0.06) | ((ti > 0.0) & (off_i < 0.05)) | (d_item_goal < 0.08))
        carrot_ins = pre_ins + (ti + 0.3).clamp(0.0, 1.0)[:, None] * vi
        # release as soon as the item is safely over / inside the slot (not only at the exact goal): drop slots -> above
        # the box footprint shrunk by the item half + 2 cm and above its rim; chambers -> inside the box shrunk likewise
        # Phase 4: chambers (horizontal slots) release once the item centre is >= hy + 5 mm past the face plane along the
        # slot normal (was hy + 2 cm: with the goal 6 cm in, 1 cm of arm shortfall blocks the release; FULL furnace runs reached the slot stand without releasing)
        shrink = torch.stack([torch.where(drop_mode, hy + 0.02, hy + P_INS_REL), hy + 0.02, torch.zeros_like(hy)], 1)
        dxy = ip - dpos
        cyw, syw = torch.cos(geo["dst_yaw"]), torch.sin(geo["dst_yaw"])
        lx_, ly_ = cyw * dxy[:, 0] + syw * dxy[:, 1], -syw * dxy[:, 0] + cyw * dxy[:, 1]
        over_fp = (lx_.abs() < (dh[:, 0] - shrink[:, 0])) & (ly_.abs() < (dh[:, 1] - shrink[:, 1]))
        above_rim = ip[:, 2] - hz > dpos[:, 2] + dh[:, 2] + 0.01
        in_chamber = over_fp & ((ip[:, 2] - item_goal[:, 2]).abs() < 0.05)
        ok_rel = torch.where(drop_mode, over_fp & above_rim, in_chamber)
        gap_ok = gapm & (lx_.abs() < 0.015) & (ly_.abs() < dh[:, 1] - hy - 0.01) & (ip[:, 2] - hz < dpos[:, 2] + dh[:, 2] - 0.02 + P_GAP_DZ + 0.03)
        if P_V4:    # wide drop slots (chest): lower the item INTO the box (bottom below the rim) and release only there
            release = held & at_d & torch.where(drop_mode & ~gapm, (d_item_goal < 0.035) & over_fp, (d_item_goal < 0.04) | ok_rel | gap_ok)
        else:
            release = held & at_d & ((d_item_goal < 0.04) | ok_rel | (drop_mode & ~gapm & (d_item_goal < 0.12)) | gap_ok)
        release = release & ~(gapm & ~gap_ok & (d_item_goal >= 0.012))
        carry_site = p + (rotz(yaw) @ torch.tensor(self.CARRY, device=dev))
        lift_min = support_z + hz + P_LIFT - SEAT_DZ      # GRASP_ONLY success needs the item >= 8 cm off its support
        carry_site = torch.cat([carry_site[:, :2], torch.maximum(carry_site[:, 2], torch.where(hold_pre, lift_min, carry_site[:, 2]))[:, None]], 1)
        need_d = (e.stand_z + (0.10 if PICK_V3 else self.ZMIN_REL)) - (item_goal[:, 2] - SEAT_DZ)
        sq_d = squat_k_for_drop(need_d.clamp(min=0.0) + 0.01)
        sq_d = torch.where(need_d > -0.02, sq_d, torch.zeros_like(sq_d))
        squat_ready_d = (sq_now - sq_d).abs() < (0.15 if P_TOP else 0.05)
        c_tgt = torch.where(at_d[:, None] & (squat_ready_d | P_TOP)[:, None],
                            torch.where(inserting[:, None], site_for(carrot_ins), site_for(pre_ins)), carry_site)
        # =========================================================================== choose per world
        carry_mode = lifted & place_wanted
        hold_mode = lifted & ~place_wanted                            # GRASP_ONLY: lifted -> stand, keep the carry pose
        retract = released & ~held
        grasp_mode = ~carry_mode & ~hold_mode & ~retract
        # floor items / out of reach: report and stand (the squat reaches seat z >= ~0.55 m)
        unreachable = grasp_mode & ((seat[:, 2] < e.stand_z + 0.02 - SQUAT_DROP[4] - 0.03) | self.no_clear_stand) & ~held
        if PICK_V3 and not P_TABLE and not P_TOP and getattr(e, "rects", None) is not None:
            T_ = e.rects[:, 7]                                   # rects row 7 = table (general_env N_OBST order)
            dd_ = ip[:, :2] - T_[:, :2]
            cy_, sy_ = torch.cos(T_[:, 2]), torch.sin(T_[:, 2])
            on_table = ((cy_ * dd_[:, 0] + sy_ * dd_[:, 1]).abs() <= T_[:, 3] + 0.02) &                        ((-sy_ * dd_[:, 0] + cy_ * dd_[:, 1]).abs() <= T_[:, 4] + 0.02) & (ip[:, 2] > T_[:, 5])
            unreachable = unreachable | (grasp_mode & on_table & ~held & ~closing)
        z2 = torch.zeros(n, 2, device=dev)
        vel = torch.where((grasp_mode & ~held & ~closing)[:, None], v_g, z2)     # never walk with a hand on the item
        # carry walking starts only once the hand is in the carry pose (lifted clear, arm tucked): walking off with the
        # arm still out at the support swings the item out of the hand
        carry_ready = (site - carry_site).norm(dim=1) < 0.10
        vel = torch.where(carry_mode[:, None], torch.where((carry_ready | at_d)[:, None], v_d, z2), vel)
        vel = torch.where(unreachable[:, None], z2, vel)
        face = torch.where(grasp_mode, f_g, yaw)
        if PICK_V3:
            # never walk with the open hand next to the item (it sweeps the item off its riser): retract first; and do
            # not turn in place while the hand is out at the item (hold the current facing)
            hand_at_item = (site - ip).norm(dim=1) < 0.13
            vel = torch.where((grasp_mode & hand_at_item & ~lifted)[:, None], z2, vel)
            face = torch.where(grasp_mode & hand_at_item & at_g & ~lifted, yaw, face)
        face = torch.where(carry_mode, torch.where(carry_ready | at_d, f_d, yaw), face)
        walking = vel.norm(dim=1) > 0.05
        # site target and squat
        site_tgt = torch.where(grasp_mode[:, None], g_tgt, carry_site)
        site_tgt = torch.where(carry_mode[:, None], c_tgt, site_tgt)
        sq_t = torch.where(grasp_mode & at_g & ~lift_now & ~lifted & ~unreachable, sq_g, torch.zeros_like(sq_g))
        sq_t = torch.where(carry_mode & at_d, sq_d, sq_t)
        # retract: pull the open hand back out along the slot axis / up, then lower the arm
        back = site - 0.15 * torch.cat([dn_h, torch.zeros(n, 1, device=dev)], 1) * (~drop_mode).float()[:, None]             + torch.tensor([0.0, 0.0, 0.06], device=dev) * drop_mode.float()[:, None]
        hand_clear = (site - ip).norm(dim=1) > 0.12
        backing = retract & near_dst & ~hand_clear
        site_tgt = torch.where(backing[:, None], back, site_tgt)
        if PICK_V3 and P_WRIST > 0:
            # wrist guard: the wrist collision capsule (r 0.035, centre ~(-0.114, -0.046, -0.008) in the palm frame) must
            # stay >= P_WRIST above the surface under it (measured falls: right_wrist_collision ~ pedestal plate / riser /
            # table slab while the hand is low): raise the hand target by the shortfall (z only, <= 4 cm)
            wr = site + (Rs @ torch.tensor([-0.114, -0.046, -0.008], device=dev).expand(n, 3)[..., None])[..., 0]
            sup_w = e.support_height(wr[:, None, :2], wr[:, None, 2])[:, 0] if hasattr(e, "support_height") else torch.zeros_like(wr[:, 2])
            short = (P_WRIST - (wr[:, 2] - 0.045 - sup_w)).clamp(0.0, 0.04)
            guard = (grasp_mode | carry_mode) & ~lifted
            site_tgt = site_tgt + torch.where(guard, short, torch.zeros_like(short))[:, None] * torch.tensor([0.0, 0.0, 1.0], device=dev)
            self.dbg_wr = short
        # tracking-error compensation: aim the IK so the ACTUAL site lands on the target
        err = site - kin.site_of_applied()
        # slow tracking-bias estimate (EMA of actual - commanded site, ~1 s): removes the arm's steady-state offset
        # (gravity / load / FK mismatch, measured 3-4 cm) without the oscillation a per-step correction causes
        if not hasattr(self, "err_ema"):
            self.err_ema = torch.zeros(n, 3, device=dev)
        self.err_ema += 0.04 * (err.clamp(-0.08, 0.08) - self.err_ema)
        if not hasattr(self, "I"):
            self.I = torch.zeros(n, 3, device=dev)
        if PICK_V3:
            # closed-loop hand servo: integral of the task-space error (site -> waypoint, both from the current item
            # pose) while positioning / going in (lateral error only while going in: the carrot leads along the normal)
            # and while placing; frozen while closing / holding, slow decay otherwise
            e_t = (site_tgt - site).clamp(-0.06, 0.06)
            e_lat = e_t - (e_t * normal).sum(1, keepdim=True) * normal
            near_wp = torch.where(go_in, e_lat.norm(dim=1), e_t.norm(dim=1)) < P_IWIN
            fine_g = grasp_mode & at_g & squat_ready & (over_pre | go_in) & ~closing & ~miss & ~far & near_wp
            fine_p = carry_mode & at_d & squat_ready_d & (e_t.norm(dim=1) < P_IWIN)
            e_use = torch.where(go_in[:, None], e_lat, e_t)
            upd = (self.I + P_KI * e_use).clamp(-P_IMAX, P_IMAX)
            frozen = closing | lifted
            self.I = torch.where((fine_g | fine_p)[:, None], upd, torch.where(frozen[:, None], self.I, 0.97 * self.I))
        else:
            self.I.zero_()
        palm_yaw = torch.where(grasp_mode, p_yaw_g, p_yaw_now)
        R_tgt = self.palm_R(palm_yaw)
        if P_RR:
            q, res = kin.solve_side(site_tgt, R_tgt, sd)
        elif sd == 1:
            q, res = kin.solve(site_tgt + self.I - self.err_ema.clamp(-0.05, 0.05), palm_yaw, R_w=R_tgt)
        else:
            q, res = kin.solve_side(site_tgt + self.I - self.err_ema.clamp(-0.05, 0.05), R_tgt, sd)
        up = self.to_upper(q)
        up[:, 0] = 0.0
        up[:, self.other_cols] = 0.0
        arms_down = (grasp_mode & ~at_g & ~approach_near & ~go_in & ~closing & ~lift_now & ~lifted) | unreachable | (retract & ~near_dst) | (retract & hand_clear)
        up = torch.where(arms_down[:, None], torch.zeros_like(up), up)
        ff = kin.gravity_ff()[:, self.up_idx]
        up = up + ff
        cur_up = e.filter.body[:, self.up_idx]
        rr_on = torch.zeros(n, dtype=torch.bool, device=dev)
        if P_RR:
            # fine positioning (pre / descend / seat / close / hold at the support, and at the slot): servo the measured
            # palm onto the target; the applied action is the integrator
            fine = (grasp_mode & at_g & (over_pre | go_in | closing | lift_now)) | (carry_mode & at_d)
            rr_on = fine & ~arms_down & ((site_tgt - site).norm(dim=1) < P_RR_R)
            # orientation target = the IK solution's (achievable) palm orientation: the ideal palm-down frame is often
            # a few degrees outside the wrist range, and servoing on it traded 2-5 cm of position for it (traced)
            _, R_ik, _, _ = kin.fk_jac(q, sd)
            R_ach = quat_to_mat(e.qpos[:, 3:7]) @ R_ik
            inc = kin.rr_step(site_tgt, R_ach, sd, P_RR_GAIN, w_rot=P_RR_WROT, damp=P_RR_DAMP).clamp(-P_RR_RATE, P_RR_RATE)
            up_rr = cur_up.clone()
            up_rr[:, self.arm_cols] = cur_up[:, self.arm_cols] + inc
            up = torch.where(rr_on[:, None], up_rr, up)
        # the other arm: rest pose, or (keep_other: e.g. the sword in that hand) its applied pose
        up[:, self.other_cols] = torch.where(self.keep_other[:, None], cur_up[:, self.other_cols], up[:, self.other_cols])
        # hand: open; state-driven close (thumb_rot -> fingers -> thumb_flex); held closed while carrying
        rh = -torch.ones(n, 6, device=dev)
        rh[:, 1] = torch.where(seated, 1.0, -1.0)
        rh[:, 2:] = torch.where((seated & (hc[:, 1] > 0.6))[:, None], 1.0, -1.0)
        rh[:, 0] = torch.where(seated & (hc[:, 2:].amin(1) > 0.6), 1.0, -1.0)
        if PICK_V3:     # re-grasp: stay closed while backing off from a miss, open once away from the seat
            rh = torch.where((miss & ~far)[:, None], torch.ones_like(rh), rh)
            rh = torch.where(far[:, None], -torch.ones_like(rh), rh)
        keep = (held | lift_now) & ~release
        # holding (lifted): ease the squeeze to stay inside the Revo2 rating (thumb read 75 N at a full close while
        # carrying); the close itself still runs to +1 so the grasp seats
        hold_cmd = torch.tensor([HOLD_THUMB_FLEX, 1.0] + [HOLD_FINGERS] * 4, device=dev)
        rh = torch.where(keep[:, None], torch.where(lifted[:, None], hold_cmd.expand(n, 6), torch.ones_like(rh)), rh)
        rh = torch.where((release | retract)[:, None], -torch.ones_like(rh), rh)
        hand = -torch.ones(n, 12, device=dev)
        hand[:, self.hs] = rh
        oh = slice(0, 6) if sd == 1 else slice(6, 12)
        hand[:, oh] = torch.where(self.keep_other[:, None], e.filter.hand[:, oh] * 2 - 1, hand[:, oh])
        # arm rate (action units / step): slower near contact
        rate = torch.full((n,), 0.04 if P_TOP else 0.06, device=dev)
        rate = torch.where(go_in | inserting, torch.full_like(rate, 0.02), rate)
        rate = torch.where(walking, torch.full_like(rate, 0.03 if P_TOP else 0.04), rate)
        rate = torch.where(rr_on, torch.full_like(rate, P_RR_RATE), rate)
        self.dbg = dict(rr_on=rr_on, held=held, lifted=lifted, at_g=at_g, at_d=at_d, go_in=go_in, seated=seated, lift_now=lift_now,
                        d_pre=d_pre, d_seat=d_seat, dist_g=dist_g, yerr_g=yerr_g, dist_d=dist_d, released=released,
                        in_slot=in_slot, inserting=inserting, release=release, res=res, sq=sq_now, sq_t=sq_t,
                        unreachable=unreachable, rel=rel, in_palm=in_palm, d_goal=d_item_goal, ip=ip, site=site,
                        seat=seat, pre=pre, tgt=site_tgt, seat_err=se, miss=miss, far=far)
        return dict(vel_w=vel, facing=face, upper=up, hand=hand, rate=rate, squat=sq_t, walking=walking, lin=rr_on)

    def reset(self, mask):
        if hasattr(self, "err_ema"):
            self.err_ema[mask] = 0.0
        if hasattr(self, "I"):
            self.I[mask] = 0.0

    @staticmethod
    def _yaw_quat(yaw):
        return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], 1)

    @staticmethod
    def _inside(p, c, half, yaw):
        d = p - c
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        lx = cy * d[:, 0] + sy * d[:, 1]
        ly = -sy * d[:, 0] + cy * d[:, 1]
        return (lx.abs() <= half[:, 0]) & (ly.abs() <= half[:, 1]) & (d[:, 2].abs() <= half[:, 2])



# ==================================================================================================== PICK: two-hand cradle
# Round 2 (pick specialist): both palms (PALM_VERTICAL, mirrored) close on the item from opposite sides at the robot's
# midline; the squeeze self-centres the item, so cm-level lateral error is tolerated. Measured reach (pelvis frame, both
# sites at the midline): waist pitch 0 needs the site >= +5 cm over the pelvis at 0.25-0.30 m ahead; waist pitch 0.45
# reaches z = 0 at 0.25-0.40 m ahead (one-hand side grasp: z >= +7 cm at 0.20-0.24 m). Opt-in: GB_PICK_MODE=bi.
BI_X = _ev("GB_BI_X", 0.40)                 # item ahead of the pelvis at the grasp stand pose
BI_PITCH = _ev("GB_BI_PITCH", 0.40)         # waist pitch while working low (rad, PostureWalker offset)
BI_ZREL = _ev("GB_BI_ZREL", 0.03)           # site height over the pelvis the squat aims for (with BI_PITCH)
BI_GPRE, BI_GSQ = _ev("GB_BI_GPRE", 0.05), _ev("GB_BI_GSQ", -0.04)   # palm-face gap: pre-squeeze / squeeze command
BI_FING = _ev("GB_BI_FING", 0.6)
BI_DZ = _ev("GB_BI_DZ", 0.03)
BI_DESC = _ev("GB_BI_DESC", 1.0)            # 1: descent height ~ horizontal hand error; 0: straight to the pre points
BI_EMA = _ev("GB_BI_EMA", 1.0)              # 1: tracking-bias EMA compensation (as v3); 0: off              # palms grip 1.5 cm above the item centre (wrist capsules clear the plate)            # finger curl while holding (command, -1 open .. +1 closed)
BI_CARRY = (0.30, 0.0, 0.10)                # carried item centre, heading frame relative to the pelvis
BI_INS_X = _ev("GB_BI_INS_X", 0.36)         # item goal ahead of the pelvis at the placing stand pose
PALM_FACE = 0.030                           # grasp site -> palm face along the palm normal (palm-frame y 0.046 -> 0.016)
PV_L = {"left_shoulder_pitch_joint": -0.45, "left_shoulder_roll_joint": 0.2, "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 0.8, "left_wrist_roll_joint": -0.3, "left_wrist_pitch_joint": -0.4, "left_wrist_yaw_joint": 0.0}


class CradlePickSkill(SkillBase):
    """Two-hand palm-cradle PICK_AND_PLACE. Same geo as PickPlaceSkill. Phase from state every step:
    lifted (both hands on the item, off its support) -> hold (GRASP_ONLY) / carry -> place along the slot normal ->
    palms open outward -> retract; else at the stand pose -> squat + waist pitch -> both palms to the pre-squeeze points
    (closed-loop servo) -> squeeze inward (carrot on the palm gap) -> fingers curl once both hands touch the item with the
    item between the palms -> lift; a squeeze that ends without both contacts / with the item off-centre opens and retries."""

    def __init__(self, env, **kw):
        super().__init__(env, **kw)
        kin = self.kin
        q = kin.q_pv.clone()
        for k_, v in PV_L.items():
            q[self.J.index(k_)] = v
        _, RL = kin.fk.fk(q[None], 0)
        self.R_pvL, self.R_pvR = RL[0], kin.R_pv
        # bimanual seed: both sites at the midline 0.33 m ahead, 5 cm over the pelvis
        qs = q[None].clone()
        for side, y in ((1, -0.004), (0, 0.004)):
            Rt = (self.R_pvR if side else self.R_pvL)[None]
            qs, _ = kin.dls_side(qs, torch.tensor([[0.33, y, 0.05]], device=self.dev), Rt, 200, side)
        self.q_seed = qs[0]
        n = env.n
        self.I = torch.zeros(n, 2, 3, device=self.dev)
        self.ema = torch.zeros(n, 2, 3, device=self.dev)
        self.dbg = {}

    def reset(self, mask):
        self.I[mask] = 0.0
        self.ema[mask] = 0.0

    def sites_of_applied(self):
        """World grasp sites (right, left) the arms would have on their applied targets (minus gravity FF)."""
        e, kin = self.env, self.kin
        q = self.dq + self.sc * (e.filter.body - kin.gravity_ff())
        q = q.clone()
        q[:, 12:15] = e.qpos[:, e.qadr[12:15]]
        out = []
        for side in (1, 0):
            ps, _, _, _ = kin.fk_jac(q, side)
            out.append(e.qpos[:, :3] + quat_rotate(e.qpos[:, 3:7], ps))
        return out

    def _solve(self, tR, tL, yaw):
        e, kin = self.env, self.kin
        n = e.n
        Rroot = quat_to_mat(e.qpos[:, 3:7])
        q_ap = self.dq + self.sc * (e.filter.body - kin.gravity_ff())
        q_ap[:, 12:15] = e.qpos[:, e.qadr[12:15]]
        q_sd = self.q_seed.expand(n, -1).clone()
        q_sd[:, 12:15] = q_ap[:, 12:15]
        q = q_ap.clone()
        res = []
        for side, tw, Rp in ((1, tR, self.R_pvR), (0, tL, self.R_pvL)):
            tgt = kin.to_pelvis(tw)
            Rt = Rroot.transpose(1, 2) @ rotz(yaw) @ Rp
            both = torch.cat([q_ap, q_sd], 0)
            q2, ep = kin.dls_side(both, tgt.repeat(2, 1), Rt.repeat(2, 1, 1), 5, side)
            use_sd = (ep[n:] > 0.02) & (ep[:n] < ep[n:] - 0.01)
            qq = torch.where(use_sd[:, None], q2[:n], q2[n:])
            arm = kin.fk.arm[side]
            q[:, arm] = qq[:, arm]
            res.append(torch.where(use_sd, ep[:n], ep[n:]))
        return q, res[0], res[1]

    def _heading(self, ip, iq, clear_fn, height_fn, item_bottom):
        p, yaw = self.root()
        n = p.shape[0]
        bearing = torch.atan2(ip[:, 1] - p[:, 1], ip[:, 0] - p[:, 0])
        cand = wrap(yaw_of(iq)[:, None] + torch.arange(4, device=self.dev)[None] * (math.pi / 2))
        near = (ip[:, :2] - p[:, :2]).norm(dim=1) < 0.9
        want = torch.where(near, yaw, bearing)
        cost = wrap(cand - want[:, None]).abs()
        c, s = torch.cos(cand), torch.sin(cand)
        if clear_fn is not None:
            pts = []
            for bx, by in ((0.0, 0.20), (0.0, -0.20), (0.15, 0.13), (0.15, -0.13), (0.10, 0.0), (-0.45, 0.0)) + KNEE_PTS:
                fx, fy = -BI_X + bx, by
                pts.append(ip[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
            sx, sy = ip[:, None, 0] - c * BI_X, ip[:, None, 1] - s * BI_X
            prx, pry = sx - 0.45 * c, sy - 0.45 * s
            for f in (0.2, 0.4, 0.6, 0.8, 0.95):
                dx_, dy_ = prx - p[:, None, 0], pry - p[:, None, 1]
                L_ = torch.sqrt(dx_ ** 2 + dy_ ** 2).clamp(min=1e-3)
                for lat in (-0.22, 0.0, 0.22):
                    pts.append(torch.stack([p[:, None, 0] + f * dx_ - lat * dy_ / L_, p[:, None, 1] + f * dy_ + lat * dx_ / L_], -1))
            P = torch.stack(pts, 2).view(n, 4 * len(pts), 2)
            ok = clear_fn(P).view(n, 4, len(pts)).all(-1)
            if height_fn is not None:
                hp = []
                for bx, by in HIP_PTS:
                    fx, fy = -BI_X + bx, by
                    hp.append(ip[:, None, :2] + torch.stack([c * fx - s * fy, s * fx + c * fy], -1))
                H = torch.stack(hp, 2).view(n, 4 * len(hp), 2)
                ok = ok & (height_fn(H) < (item_bottom[:, None] - 0.20)).view(n, 4, len(hp)).all(-1)
            cost = cost + (~ok).float() * 10.0
        best = cost.argmin(1, keepdim=True)
        self.no_clear_stand = cost.gather(1, best)[:, 0] >= 10.0
        return cand.gather(1, best)[:, 0], best[:, 0]

    @torch.no_grad()
    def plan(self, geo: dict):
        e, kin = self.env, self.kin
        n, dev = e.n, self.dev
        ar = torch.arange(n, device=dev)
        p, yaw = self.root()
        ip, iq, iv, half = geo["item_pos"], geo["item_quat"], geo["item_vel"], geo["item_half"]
        hz = half[:, 2]
        sR, sL = e.site[:, e.grasp_site[1]], e.site[:, e.grasp_site[0]]
        hc = e.filter.hand
        touch = self.touch()
        item = e.c["e0"].clamp(0, 4)
        hi_ = getattr(e, "hand_item", None)
        cL = hi_[ar, 0, item] if hi_ is not None else touch[:, :6].sum(1) > 2
        cR = hi_[ar, 1, item] if hi_ is not None else touch[:, 6:].sum(1) > 2
        support_z = geo["support_z"]
        off_support = ip[:, 2] - hz > support_z + 0.015
        held = cL & cR
        lifted = held & off_support
        place_wanted = geo["phase"] != PH_GRASP
        # ---------------------------------------------------------------------------------------- grasp
        g_yaw, kk = self._heading(ip, iq, geo.get("clear_fn"), geo.get("height_fn"), ip[:, 2] - hz)
        f = torch.stack([torch.cos(g_yaw), torch.sin(g_yaw), torch.zeros_like(g_yaw)], 1)
        l = torch.stack([-torch.sin(g_yaw), torch.cos(g_yaw), torch.zeros_like(g_yaw)], 1)
        zz = torch.tensor([0.0, 0.0, 1.0], device=dev)
        w = torch.where(kk % 2 == 0, half[:, 1], half[:, 0])          # item half width along the squeeze axis
        stand = ip[:, :2] - BI_X * f[:, :2]
        hands_near = ((sR - ip).norm(dim=1) < 0.14) | ((sL - ip).norm(dim=1) < 0.14)
        self._busy = hands_near | (self.walker.pitch > 0.1)
        v_g, f_g, dist_g, yerr_g = self.approach_cmd(stand, g_yaw, no_over=True)
        self._busy = torch.zeros_like(hands_near)
        at_g = self._zone

        def sites(ctr, gap, dz):
            R_ = ctr + l * (-(w + gap) + PALM_FACE)[:, None] + zz * (dz + BI_DZ)
            L_ = ctr + l * ((w + gap) - PALM_FACE)[:, None] + zz * (dz + BI_DZ)
            return R_, L_
        need = (e.stand_z + BI_ZREL) - ip[:, 2]
        sq_g = torch.where(need > -0.02, squat_k_for_drop(need.clamp(min=0.0) + 0.01), torch.zeros_like(need))
        pitch_g = torch.full_like(need, BI_PITCH)
        stance_ok = at_g & ((self.walker.squat - sq_g).abs() < 0.05) & ((self.walker.pitch - pitch_g).abs() < 0.05) & (yerr_g.abs() < 0.15)
        settled = (e.qvel[:, :2].norm(dim=1) < 0.06) & (e.qvel[:, 5].abs() < 0.3)
        preR, preL = sites(ip, torch.full_like(w, BI_GPRE), 0.0)
        hiR, hiL = sites(ip, torch.full_like(w, BI_GPRE + 0.03), 0.10)
        dpre = torch.maximum((sR - preR).norm(dim=1), (sL - preL).norm(dim=1))
        over = torch.maximum((sR - preR)[:, :2].norm(dim=1), (sL - preL)[:, :2].norm(dim=1)) < 0.04
        g_now = ((sL - sR) * l).sum(1) / 2 + PALM_FACE - w                # current palm-face gap (both sides mean)
        mid = (sL + sR) / 2
        off_lat = ((ip - mid) * l).sum(1)
        centred = off_lat.abs() < 0.6 * w
        curl = (hc[:, 2:6].mean(1) > 0.2) & (hc[:, 8:12].mean(1) > 0.2)   # fingers (applied) curled: a squeeze is on
        miss = curl & (~(cL | cR) | ~centred) & ~lifted & (hc[:, 2:6].mean(1) > 0.5 * (BI_FING + 1) - 0.05)
        go_in = stance_ok & ~miss & (((dpre < 0.02) & settled & (iv.norm(dim=1) < 0.04)) |
                                     ((g_now < BI_GPRE + 0.01) & (((sR - preR) - ((sR - preR) * l).sum(1, keepdim=True) * l).norm(dim=1) < 0.03)) | curl)
        squeezed = go_in & held & centred
        g_c = torch.maximum(torch.full_like(w, BI_GSQ), g_now - 0.012)
        inR, inL = sites(ip, g_c, 0.0)
        sqR, sqL = sites(ip, torch.full_like(w, BI_GSQ), 0.0)
        fing_ok = (hc[:, 2:6].mean(1) > 0.5 * (BI_FING + 1) - 0.05) & (hc[:, 8:12].mean(1) > 0.5 * (BI_FING + 1) - 0.05)
        lift_now = squeezed & fing_ok
        # continuous descent: height over the pre-squeeze points proportional to the hands' horizontal error (no
        # above / at switching: that limit-cycled +-7 cm fore-aft, traced)
        exy = torch.maximum((sR - preR)[:, :2].norm(dim=1), (sL - preL)[:, :2].norm(dim=1))
        hgt = (0.10 * (exy - 0.01) / 0.05).clamp(0.0, 0.10) * BI_DESC
        tR = preR + zz * hgt[:, None] - l * (0.03 * hgt / 0.10)[:, None]
        tL = preL + zz * hgt[:, None] + l * (0.03 * hgt / 0.10)[:, None]
        tR = torch.where(go_in[:, None], inR, tR)
        tL = torch.where(go_in[:, None], inL, tL)
        tR = torch.where(squeezed[:, None], sqR, tR)
        tL = torch.where(squeezed[:, None], sqL, tL)
        lR, lL = sites(torch.cat([ip[:, :2], (support_z + hz + 0.12)[:, None]], 1), torch.full_like(w, BI_GSQ), 0.0)
        tR = torch.where((lift_now | lifted)[:, None], lR, tR)
        tL = torch.where((lift_now | lifted)[:, None], lL, tL)
        tR = torch.where(miss[:, None], hiR, tR)
        tL = torch.where(miss[:, None], hiL, tL)
        # ---------------------------------------------------------------------------------------- carry / place
        dpos, dn, dh, dyaw = geo["dst_pos"], geo["dst_n"], geo["dst_half"], geo["dst_yaw"]
        drop_mode = dn[:, 2] < -0.7
        ax = torch.stack([torch.cos(dyaw), torch.sin(dyaw)], 1)
        ins_yaw = wrap(dyaw + math.pi)
        hx_in = torch.where(kk % 2 == 0, half[:, 0], half[:, 1])          # item half along the insertion (robot x)
        depth = torch.where(drop_mode, (dh[:, 0] - hx_in - 0.06).clamp(min=0.0), (dh[:, 0] - hx_in - 0.03).clamp(min=0.0))
        goal_xy = dpos[:, :2] + ax * depth[:, None]
        goal_z = torch.where(drop_mode, dpos[:, 2] + dh[:, 2] + hz + 0.06, dpos[:, 2] - dh[:, 2] + (hz + 0.02).clamp(min=0.075))
        goal = torch.cat([goal_xy, goal_z[:, None]], 1)
        ci, si = torch.cos(ins_yaw), torch.sin(ins_yaw)
        stand_d = goal_xy - BI_INS_X * torch.stack([ci, si], 1)
        v_d, f_d, dist_d, _ = self.approach_cmd(stand_d, ins_yaw, loose=True)
        at_d = self._zone
        fd = torch.stack([ci, si, torch.zeros_like(ci)], 1)
        pre_ins = torch.where(drop_mode[:, None], goal + zz * 0.08, goal - 0.16 * fd)
        vi = goal - pre_ins
        ti = ((ip - pre_ins) * vi).sum(1) / vi.square().sum(1).clamp(min=1e-6)
        carrot = pre_ins + (ti + 0.25).clamp(0.0, 1.0)[:, None] * vi
        dxy = ip - dpos
        cyw, syw = torch.cos(dyaw), torch.sin(dyaw)
        lx_, ly_ = cyw * dxy[:, 0] + syw * dxy[:, 1], -syw * dxy[:, 0] + cyw * dxy[:, 1]
        hmax = half[:, :2].amax(1)
        over_fp = (lx_.abs() < dh[:, 0] - hmax - 0.015) & (ly_.abs() < dh[:, 1] - hmax - 0.015)
        above_rim = ip[:, 2] - hz > dpos[:, 2] + dh[:, 2] + 0.01
        in_ch = over_fp & ((ip[:, 2] - goal_z).abs() < 0.04)
        release = lifted & at_d & torch.where(drop_mode, over_fp & above_rim, in_ch)
        need_d = (e.stand_z + BI_ZREL) - goal_z
        sq_d = torch.where(need_d > -0.02, squat_k_for_drop(need_d.clamp(min=0.0) + 0.01), torch.zeros_like(need_d))
        stance_d = at_d & ((self.walker.squat - sq_d).abs() < 0.05) & ((self.walker.pitch - BI_PITCH).abs() < 0.05)
        carry_pos = p + (rotz(yaw) @ torch.tensor(BI_CARRY, device=dev))
        carry_pos = torch.cat([carry_pos[:, :2], torch.maximum(carry_pos[:, 2], support_z + hz + 0.12)[:, None]], 1)
        item_des = torch.where(stance_d[:, None], torch.where(((ti > 0.0) | ((ip - pre_ins).norm(dim=1) < 0.05))[:, None], carrot, pre_ins), carry_pos)
        # keep the squeeze while carrying (palm targets around the desired item position, current palm axis)
        lc = l                                                              # squeeze axis = robot left at grasp heading
        lc = torch.stack([-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)], 1)
        cR_ = item_des + lc * (-(w + BI_GSQ) + PALM_FACE)[:, None] + zz * BI_DZ
        cL_ = item_des + lc * ((w + BI_GSQ) - PALM_FACE)[:, None] + zz * BI_DZ
        # release: palms open outward, then back out along the slot axis / up
        opR = sR - lc * 0.06
        opL = sL + lc * 0.06
        near_dst = (ip - dpos).norm(dim=1) < 0.40
        hands_open = (hc[:, 2:6].mean(1) < 0.15) & (hc[:, 8:12].mean(1) < 0.15)
        released = ~held & near_dst & place_wanted & ~curl & ((sR - ip).norm(dim=1) < 0.25)
        backR = sR - torch.where(drop_mode[:, None], -zz * 0.08, fd * 0.15)
        backL = sL - torch.where(drop_mode[:, None], -zz * 0.08, fd * 0.15)
        # ---------------------------------------------------------------------------------------- choose
        carry_mode = lifted & place_wanted & ~release
        hold_mode = lifted & ~place_wanted
        grasp_mode = ~carry_mode & ~hold_mode & ~release & ~released
        unreachable = grasp_mode & ((ip[:, 2] < e.stand_z - 0.20) | self.no_clear_stand) & ~held
        z2 = torch.zeros(n, 2, device=dev)
        vel = torch.where((grasp_mode & ~hands_near & ~curl)[:, None], v_g, z2)
        carry_ready = (((sR + sL) / 2 - (cR_ + cL_) / 2).norm(dim=1) < 0.10) & (self.walker.squat < 0.03) & (self.walker.pitch < 0.03)
        vel = torch.where(carry_mode[:, None], torch.where((carry_ready | at_d)[:, None], v_d, z2), vel)
        vel = torch.where(unreachable[:, None], z2, vel)
        face = torch.where(grasp_mode, torch.where(at_g & (go_in | curl), yaw, f_g), yaw)
        face = torch.where(carry_mode, torch.where(carry_ready | at_d, f_d, yaw), face)
        walking = vel.norm(dim=1) > 0.05
        hold_pos = p + (rotz(yaw) @ torch.tensor([0.34, 0.0, 0.0], device=dev))
        hold_pos = torch.cat([hold_pos[:, :2], (support_z + hz + 0.12)[:, None]], 1)
        hR_ = hold_pos + lc * (-(w + BI_GSQ) + PALM_FACE)[:, None] + zz * BI_DZ
        hL_ = hold_pos + lc * ((w + BI_GSQ) - PALM_FACE)[:, None] + zz * BI_DZ
        TR = torch.where(grasp_mode[:, None], tR, torch.where(hold_mode[:, None], hR_, cR_))
        TL = torch.where(grasp_mode[:, None], tL, torch.where(hold_mode[:, None], hL_, cL_))
        TR = torch.where(release[:, None], opR, TR)
        TL = torch.where(release[:, None], opL, TL)
        TR = torch.where(released[:, None], backR, TR)
        TL = torch.where(released[:, None], backL, TL)
        sq_t = torch.where(grasp_mode & at_g & ~unreachable, sq_g, torch.zeros_like(sq_g))
        sq_t = torch.where(carry_mode & at_d, sq_d, sq_t)
        sq_t = torch.where(release | (released & near_dst) | hold_mode, self.walker.squat, sq_t)
        slow_up = carry_mode & ~at_d                         # stand up slowly with the item before walking
        sq_t = torch.where(slow_up, (self.walker.squat - 0.004).clamp(min=0.0), sq_t)
        pt = torch.where((grasp_mode & at_g & ~unreachable) | (carry_mode & at_d) | release, torch.full_like(sq_t, BI_PITCH), torch.zeros_like(sq_t))
        pt = torch.where((released & hands_near) | hold_mode, self.walker.pitch, pt)
        pt = torch.where(slow_up, (self.walker.pitch - 0.003).clamp(min=0.0), pt)
        # closed-loop servo per hand (near the waypoint, not while squeezing / holding)
        aR, aL = self.sites_of_applied()
        for j, (S_, A_) in enumerate(((sR, aR), (sL, aL))):
            self.ema[:, j] += 0.04 * BI_EMA * ((S_ - A_).clamp(-0.08, 0.08) - self.ema[:, j])
        fine = (grasp_mode & stance_ok & ~squeezed & ~lift_now) | (carry_mode & stance_d)
        for j, (T_, S_) in enumerate(((TR, sR), (TL, sL))):
            et = (T_ - S_).clamp(-0.06, 0.06)
            upd = (self.I[:, j] + P_KI * et).clamp(-P_IMAX, P_IMAX)
            okw = et.norm(dim=1) < 0.05
            self.I[:, j] = torch.where((fine & okw)[:, None], upd, torch.where((squeezed | lifted)[:, None], self.I[:, j], 0.97 * self.I[:, j]))
        q, resR, resL = self._solve(TR + self.I[:, 0] - self.ema[:, 0].clamp(-0.05, 0.05),
                                    TL + self.I[:, 1] - self.ema[:, 1].clamp(-0.05, 0.05), torch.where(grasp_mode, g_yaw, yaw))
        up = self.to_upper(q)
        up[:, 0] = 0.0
        arms_down = (grasp_mode & ~at_g & ~curl & ~hands_near) | unreachable | (released & ~hands_near)
        up = torch.where(arms_down[:, None], torch.zeros_like(up), up)
        up = up + kin.gravity_ff()[:, self.up_idx]
        # hands: thumbs along the palm (open), fingers curl to BI_FING once both palms touch the centred item
        hand = -torch.ones(n, 12, device=dev)
        fcmd = torch.where((squeezed | lifted | (carry_mode)) & ~release, torch.full_like(w, BI_FING), torch.full_like(w, -1.0))
        hand[:, 2:6] = fcmd[:, None]
        hand[:, 8:12] = fcmd[:, None]
        rate = torch.full((n,), 0.05, device=dev)
        rate = torch.where(go_in | (carry_mode & stance_d) | lift_now | (lifted & ~walking), torch.full_like(rate, 0.02), rate)
        rate = torch.where(walking, torch.full_like(rate, 0.04), rate)
        self.dbg = dict(held=held, lifted=lifted, at_g=at_g, at_d=at_d, go_in=go_in, seated=squeezed, lift_now=lift_now,
                        d_pre=dpre, d_seat=g_now, dist_g=dist_g, yerr_g=yerr_g, release=release, released=released,
                        miss=miss, far=~centred, res=resR, resL=resL, sq=self.walker.squat, pitch=self.walker.pitch,
                        stance=stance_ok, d_goal=(ip - goal).norm(dim=1), ip=ip, siteR=sR, siteL=sL, tgtR=TR, tgtL=TL,
                        seat_err=torch.stack([off_lat, g_now, ip[:, 2] - (sR[:, 2] + sL[:, 2]) / 2], 1),
                        closed_now=lift_now, inserting=carry_mode & stance_d, in_slot=in_ch, unreachable=unreachable)
        return dict(vel_w=vel, facing=face, upper=up, hand=hand, rate=rate, squat=sq_t, pitch=pt, walking=walking,
                    lin=torch.zeros(n, dtype=torch.bool, device=dev))


# ==================================================================================================== PUSH_PULL_OPEN
LID_PRE = {"right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": 1.2,
           "right_wrist_roll_joint": 0.3, "right_wrist_pitch_joint": 0.3}      # GRASP_READY chest-lid recipe A
LID_SWING = {"right_shoulder_pitch_joint": -3.0, "right_elbow_joint": 0.2}
LID_STAND = (0.52, -0.185)      # pelvis in the chest frame (x toward the front, y), facing the chest (recipe A)
LID_LIP_Z0 = 0.536              # lip height the recipe was measured at (Phase-2 chest)
LID_LIP_X = 0.29                # closed lip site, chest frame x (general_scene: hinge -0.25 + LID_LIP_R 0.54)
DOOR_V, DOOR_HOT_V, DOOR_KY, DOOR_KYAW = 0.46, 0.30, 0.3, 1.0
DOOR_START_X, DOOR_THROUGH_X, DOOR_Y = 1.15, -0.65, 0.14


class PushOpenSkill(SkillBase):
    """PUSH_PULL_OPEN: (a) door: walk onto the door's push line (toward its free edge), keep walking at 0.46 m/s with
    both closed fists raised slowly to push-bar height (force cap: forward 0.3 m/s while a finger > 30 N or a palm
    > 60 N), walk through, stop 0.65 m past the frame, lower the arms (the Phase-2 smooth door FSM, generalized to any
    door pose / hinge side); (b) chest lid: stand at the recipe pose, put the open hand under the lip (IK, height
    adapted by squat / arm), one overhead swing throws the lid past vertical, retry if it falls back.

    geo: kind (n,) 0 door / 1 lid, fx_pos (n,3) fixture origin (floor), fx_yaw (n,), side (n,) +1 hinge at local +y,
    -1 at -y, angle (n,) hinge angle, want (n,) requested angle, lip (n,3) lid lip site, lip_z0 (n,) closed-lip height."""

    def __init__(self, env, **kw):
        super().__init__(env, **kw)
        from .experts import ArmIK
        e = env
        ik = ArmIK(e.robot)
        def door_pose(yl, yr):
            q = e.robot.default_q.copy()
            q, _ = ik.solve("left", (0.42, yl, 0.92), q)
            q, _ = ik.solve("right", (0.42, yr, 0.92), q)
            qt = torch.as_tensor(q, dtype=torch.float32, device=self.dev)
            return ((qt - self.dq) / self.sc)[self.up_idx]
        self.P_door = door_pose(0.20, -0.20)
        # the hinge-side fist held wider (0.32 m) keeps sweeping the leaf open while the body passes the frame
        # (stalls at ~1.0 rad with the symmetric pose: the robot squeezed through without reaching 1.2 rad)
        w = float(os.environ.get("GAMEBORN_INTERACT_DOOR_WIDE", 0.20))   # 0.32 measured: 0.625 succ / 0.094 fall (no gain)
        self.P_door_hR = door_pose(0.20, -w)      # hinge on the robot's right
        self.P_door_hL = door_pose(w, -0.20)      # hinge on the robot's left
        q0 = torch.as_tensor(np.asarray(e.robot.default_q), dtype=torch.float32, device=self.dev).clone()
        for k, v in LID_PRE.items():
            q0[self.J.index(k)] = v
        self.q_lid = q0
        p, R = self.kin.fk.fk(q0[None], 1)
        self.lid_site0, self.R_lid = p[0], R[0]          # pelvis frame (standing): site and palm orientation
        # where the closed lip was relative to the pelvis in the recipe (forward, right, down from the standing pelvis)
        self.lip_rel0 = torch.tensor([LID_STAND[0] - LID_LIP_X, LID_STAND[1], LID_LIP_Z0 - float(e.stand_z)], device=self.dev)
        self.sp = self.J.index("right_shoulder_pitch_joint")
        self.el = self.J.index("right_elbow_joint")
        self.dbg = {}

    def plan(self, geo: dict):
        e, kin = self.env, self.kin
        n, dev = e.n, self.dev
        p, yaw = self.root()
        O, Y, side = geo["fx_pos"], geo["fx_yaw"], geo["side"]
        c, s = torch.cos(Y), torch.sin(Y)
        d = p[:, :2] - O[:, :2]
        xl, yl = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        face = wrap(Y + math.pi)
        yerr = wrap(face - yaw)
        door = geo["kind"] == 0
        z2 = torch.zeros(n, 2, device=dev)
        hand = -torch.ones(n, 12, device=dev)
        # ------------------------------------------------------------------------------------------ door
        y_path = -side * float(os.environ.get("GAMEBORN_INTERACT_DOOR_Y", DOOR_Y))
        to_w = lambda lx, ly: torch.stack([c * lx - s * ly, s * lx + c * ly], 1)
        start = O[:, :2] + to_w(torch.full_like(xl, DOOR_START_X), y_path)
        v_a, f_a, dist_a, _ = self.approach_cmd(start, face, back=0.5)
        corridor = ((yl - y_path).abs() < 0.16) & (yerr.abs() < 0.45) & (xl < DOOR_START_X + 0.10) & (xl > DOOR_THROUGH_X - 0.4)
        through = xl < DOOR_THROUGH_X
        touch = self.touch()
        hot = (touch[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].amax(1) > 30.0) | (touch[:, [5, 11]].amax(1) > 60.0)
        fwd = torch.where(hot & ~through, torch.full_like(xl, DOOR_HOT_V), torch.full_like(xl, DOOR_V))
        lat = (DOOR_KY * (y_path - yl)).clamp(-0.12, 0.12)
        v_push = to_w(-fwd, lat)
        v_door = torch.where(corridor[:, None], v_push, v_a)
        v_door = torch.where((corridor & through)[:, None], z2, v_door)
        f_door = torch.where(corridor, face, f_a)
        arms_up = corridor & ~through & (xl < DOOR_START_X + 0.05)
        # robot faces -x (local): its right is +y local, so a hinge at +y (side +1) is on the robot's right
        P_side = torch.where((side > 0)[:, None], self.P_door_hR.expand(n, -1), self.P_door_hL.expand(n, -1))
        up_door = torch.where(arms_up[:, None], P_side, torch.zeros(n, len(UPPER), device=dev))
        rate_door = torch.full((n,), 0.01, device=dev)
        hand_door = torch.ones(n, 12, device=dev)
        hand_door[:, [1, 7]] = -1.0                 # closed fists, thumbs along the palm
        hand_door = torch.where(arms_up[:, None], hand_door, -torch.ones_like(hand_door))
        # ------------------------------------------------------------------------------------------ chest lid
        stand = O[:, :2] + to_w(torch.full_like(xl, LID_STAND[0]), torch.full_like(xl, LID_STAND[1]))
        v_l, f_l, dist_l, yerr_l = self.approach_cmd(stand, face)
        at_l = self._zone
        theta = geo["angle"]
        dz = geo["lip_z0"] - LID_LIP_Z0
        # squat for low chests (<= 0.15 m: outside PICK the env's collapse rule is 0.18 m)
        sq_t = torch.where(at_l & (dz < -0.01), squat_k_for_drop((-dz).clamp(max=0.15)), torch.zeros_like(dz))
        sq_ready = (self.walker.squat - sq_t).abs() < 0.05
        # pre-grasp: the recipe's grasp-site offset from the CLOSED lip (world-fixed; the squat / IK take the height)
        lip0 = torch.cat([O[:, :2] + to_w(torch.full_like(xl, LID_LIP_X), torch.zeros_like(xl)), geo["lip_z0"][:, None]], 1)
        site_pre = lip0 + (rotz(face) @ (self.lid_site0 - self.lip_rel0))
        R_w = rotz(yaw) @ self.R_lid
        q_pre, res = kin.solve(site_pre, yaw, R_w=R_w)
        up_pre = self.to_upper(q_pre)
        up_pre[:, 0] = 0.0
        left = [i for i, j in enumerate(UPPER) if j in L_ARM]
        up_pre[:, left] = 0.0
        site = e.site[:, e.grasp_site[1]]
        at_pre = (site - site_pre).norm(dim=1) < 0.03
        sp_app = e.filter.body[:, self.sp] * self.sc[self.sp] + self.dq[self.sp]          # applied shoulder pitch (rad)
        sp_pre = q_pre[:, self.sp]
        swinging = (sp_app < sp_pre - 0.25) & (theta < 1.6)
        swing_done = sp_app < LID_SWING["right_shoulder_pitch_joint"] + 0.15
        opened = theta > 1.6
        do_swing = at_l & sq_ready & (theta < 1.6) & ((at_pre & (theta < 0.3)) | swinging) & ~swing_done
        q_sw = q_pre.clone()
        q_sw[:, self.sp] = LID_SWING["right_shoulder_pitch_joint"]
        q_sw[:, self.el] = LID_SWING["right_elbow_joint"]
        up_sw = self.to_upper(q_sw)
        up_sw[:, 0] = 0.0
        up_sw[:, left] = 0.0
        up_lid = torch.where(do_swing[:, None], up_sw, up_pre)
        retry = swing_done & ~opened                    # swung but the lid fell back: back to the pre-pose
        up_lid = torch.where((~at_l | opened)[:, None], torch.zeros_like(up_lid), up_lid)
        rate_lid = torch.where(do_swing, torch.full((n,), 0.20, device=dev), torch.full((n,), 0.05, device=dev))
        rate_lid = torch.where(opened, torch.full_like(rate_lid, 0.03), rate_lid)
        v_lid = torch.where(at_l[:, None], z2, v_l)
        f_lid = f_l
        sq_lid = torch.where(opened, torch.zeros_like(sq_t), sq_t)
        # ------------------------------------------------------------------------------------------ merge
        ff = kin.gravity_ff()[:, self.up_idx]
        up = torch.where(door[:, None], up_door, up_lid) + ff
        vel = torch.where(door[:, None], v_door, v_lid)
        facing = torch.where(door, f_door, f_lid)
        hand = torch.where(door[:, None], hand_door, hand)
        rate = torch.where(door, rate_door, rate_lid)
        squat = torch.where(door, torch.zeros_like(sq_lid), sq_lid)
        lin = ~door & do_swing
        self.dbg = dict(xl=xl, yl=yl, corridor=corridor, through=through, hot=hot, at_l=at_l, at_pre=at_pre,
                        do_swing=do_swing, theta=theta, res=res, retry=retry, sp_app=sp_app)
        return dict(vel_w=vel, facing=facing, upper=up, hand=hand, rate=rate, squat=squat,
                    walking=vel.norm(dim=1) > 0.05, lin=lin)


def push_geo_general(env) -> dict:
    from .general_env import EID, FXI
    from . import general_scene as gs
    n, dev = env.n, env.dev
    door = env.c["e0"] == EID["door"]
    jd, jc = FXI["door"], FXI["chest"]
    fx_pos = torch.where(door[:, None], env.fx_pos[:, jd], env.fx_pos[:, jc])
    fx_yaw = torch.where(door, env.fx_yaw[:, jd], env.fx_yaw[:, jc])
    side = torch.where(env.door_side == 0, 1.0, -1.0)
    angle = torch.where(door, env.door_angle(), env.lid_angle())
    want = env.c["dist"]
    want = torch.where(torch.isnan(want) | (want <= 0), torch.where(door, torch.full_like(want, 1.2), torch.full_like(want, 1.48)), want)
    lip_z0 = env.fx_dz[:, jc] + gs.CHEST_TOP + 0.004 + 0.012
    return dict(kind=(~door).long(), fx_pos=fx_pos, fx_yaw=fx_yaw, side=side, angle=angle, want=want,
                lip=env.site[:, env.s_chest_lip], lip_z0=lip_z0)



# ==================================================================================================== CLIMB_STEP
CLIMB_V = 0.45
TREAD1_X, TREAD3_X, STAIR_BASE_X, STAIR_LAND_X = 0.30, -0.45, 0.80, 0.85


class ClimbSkill(SkillBase):
    """CLIMB_STEP over walker_v2 by real foot contact. The walker reads the TRUE terrain in its height scan (the env's
    support surfaces), so it sees the tread edge. Up: line approach to the stair base facing the climb direction, then
    walk straight on at 0.45 m/s until the pelvis is over the target tread centre, stop. Down: turn to face away from
    the stair (pivot on the tread), walk straight off onto the landing point, stop. Arms at the default pose.

    geo: fx_pos (n,3) stair origin, fx_yaw (n,), sign (n,) +1 up / -1 down, tread_x (n,) local x of the target tread
    centre (up), rise (n,)."""

    def plan(self, geo: dict):
        e = self.env
        n, dev = e.n, self.dev
        p, yaw = self.root()
        O, Y = geo["fx_pos"], geo["fx_yaw"]
        c, s = torch.cos(Y), torch.sin(Y)
        d = p[:, :2] - O[:, :2]
        xl, yl = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        to_w = lambda lx, ly: torch.stack([c * lx - s * ly, s * lx + c * ly], 1)
        up = geo["sign"] > 0
        z2 = torch.zeros(n, 2, device=dev)
        # ---- up
        f_up = wrap(Y + math.pi)
        base = O[:, :2] + to_w(torch.full_like(xl, STAIR_BASE_X), torch.zeros_like(xl))
        v_a, f_a, dist_a, yerr_a = self.approach_cmd(base, f_up, back=0.5)
        yerr_u = wrap(f_up - yaw)
        lane = (yl.abs() < 0.15) & (yerr_u.abs() < 0.35) & (xl < STAIR_BASE_X + 0.08)
        arrived_u = xl < geo["tread_x"] + 0.02
        v_go = to_w(torch.full_like(xl, -CLIMB_V), (-0.3 * yl).clamp(-0.1, 0.1))
        v_up = torch.where(lane[:, None], torch.where(arrived_u[:, None], z2, v_go), v_a)
        f_upc = torch.where(lane, f_up, f_a)
        # ---- down: face +x (away from the stair), walk to the landing point
        f_dn = Y.clone()
        yerr_d = wrap(f_dn - yaw)
        facing_out = yerr_d.abs() < 0.30
        land_x = STAIR_LAND_X
        on_floor = xl > geo["front_x"] + 0.25
        v_off = to_w(torch.full_like(xl, CLIMB_V), (-0.3 * yl).clamp(-0.1, 0.1))
        v_dn = torch.where((facing_out & (xl < land_x))[:, None], v_off, z2)
        v_dn = torch.where((on_floor & (xl > land_x - 0.05))[:, None], z2, v_dn)
        vel = torch.where(up[:, None], v_up, v_dn)
        face = torch.where(up, f_upc, f_dn)
        self.dbg = dict(xl=xl, yl=yl, lane=lane, arrived_u=arrived_u, yerr_d=yerr_d)
        ff = self.kin.gravity_ff()[:, self.up_idx]
        return dict(vel_w=vel, facing=face, upper=ff, hand=-torch.ones(n, 12, device=dev),
                    rate=torch.full((n,), 0.04, device=dev), squat=torch.zeros(n, device=dev),
                    walking=vel.norm(dim=1) > 0.05, lin=torch.zeros(n, dtype=torch.bool, device=dev),
                    terrain=torch.ones(n, dtype=torch.bool, device=dev))


def climb_geo_general(env) -> dict:
    from .general_env import EID, FXI
    from . import general_scene as gs
    j = FXI["stair"]
    ladder = env.c["e0"] == EID["ladder"]
    tx = torch.where(ladder, torch.full_like(env.rise, 0.5 * sum(gs.TREAD_X[2])), torch.full_like(env.rise, 0.5 * sum(gs.TREAD_X[0])))
    return dict(fx_pos=env.fx_pos[:, j], fx_yaw=env.fx_yaw[:, j], sign=env.c["sign"].float(), tread_x=tx, rise=env.rise,
                front_x=torch.full_like(env.rise, gs.TREAD_X[0][1]))


# ==================================================================================================== runner
class SkillRunner:
    """Turns a skill plan into the 41-dim action through the posture walker (shared by all interact skills)."""

    def __init__(self, env, walker: PostureWalker | None = None):
        self.env = env
        self.walker = walker or PostureWalker(env)
        self.up_idx = torch.tensor(UPPER, device=env.dev)

    def reset(self, mask):
        self.walker.reset(mask)

    @torch.no_grad()
    def act(self, plan: dict, skill: SkillBase) -> torch.Tensor:
        e = self.env
        walking = plan["walking"]
        vel = plan["vel_w"]
        # never walk out of a squat: stand up first (the squat is released at <= 0.012 rad/step)
        squatted = (self.walker.squat > 0.03) | (self.walker.pitch > 0.03)
        hold = walking & squatted
        vel = torch.where(hold[:, None], torch.zeros_like(vel), vel)
        walking = walking & ~hold
        self.walker.squat = skill.squat_cmd(torch.where(hold, torch.zeros_like(plan["squat"]), plan["squat"]), walking)
        pt = plan.get("pitch")
        pt = torch.zeros_like(self.walker.pitch) if pt is None else torch.where(hold | walking, torch.zeros_like(pt), pt)
        self.walker.pitch = self.walker.pitch + (pt - self.walker.pitch).clamp(-0.008, 0.008)
        self.walker.mask_arms[:] = True
        t = plan.get("terrain", False)
        self.walker.terrain = t if torch.is_tensor(t) else torch.full_like(walking, bool(t))
        upper = skill.arm_step(plan["upper"], plan["rate"], plan.get("lin"))
        return self.walker.act(vel, plan["facing"], upper, plan["hand"])
