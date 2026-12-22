"""MOVE_FLANK and STRIKE_TARGET teachers (Phase 3, owned by the sword agent).

Goal-conditioned locomotion over the two real-contact walkers, with no sword (walker_v2) or with the 0.66 kg sword held in
the raised guard (walker_sword):
  - go to an arbitrary goal at a commanded speed, then turn to a final heading;
  - flank to a bearing around a (moving) entity, e.g. behind it (approach cos = -1), going AROUND it, never through it;
  - evade / retreat from an entity (sign -1);
and (STRIKE_TARGET) close on a moving or static target from a commanded bearing and land a waist-led cut.

Everything is a function of the CURRENT env state and the CURRENT command (privileged state is allowed, env writes are
not): there is no hidden timer, so a DAgger student can be corrected from any state it visits, and a mid-episode command
switch is picked up on the next step. The only memory is the walkers' recurrent state, the gravity feed-forward of the
guard arm applied last step, and the last seen entity heading (all functions of the observed history).

Teacher API (the dispatcher in gameborn/general_experts.py imports FlankTeacher):
    t = FlankTeacher(env)                 # env: GeneralSystem1Env (or RealSystem1Env for the prototype harness)
    t.reset(mask)                         # (n,) bool rows whose episode restarted
    a = t.act(env, mask=None, cmd=None)   # (n, 41) raw action for every world (rows outside `mask` are zeros);
                                          # cmd: (n, 32) CommandSpec vectors (default: env.cmd_vec)
Call act() every control step for all worlds (cheap) so the walkers' recurrent state stays warm across mode switches.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

from . import wbc as W
from .env import yaw_of

WALKER_V2 = "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker_v2.pt"
WALKER_SWORD = "/mnt/win/gameborn_runs/opus55_p2/swordsman/walker_sword.pt"


def walker_paths():
    """(no-sword walker, sword walker): env GAMEBORN_WALKER_NOSWORD / GAMEBORN_WALKER_SWORD override the defaults
    (read when a FlankTeacher is constructed, so a smoother walker can be swapped in without code edits)."""
    return (os.environ.get("GAMEBORN_WALKER_NOSWORD") or os.environ.get("FLANK_WALKER_V2") or WALKER_V2,
            os.environ.get("GAMEBORN_WALKER_SWORD") or os.environ.get("FLANK_WALKER_SWORD") or WALKER_SWORD)

# ------------------------------------------------------------------------------------------- CommandSpec layout (frozen)
MOVE_FLANK, PICK_AND_PLACE, STRIKE_TARGET, PUSH_PULL_OPEN, CLIMB_STEP, HOLD = range(6)
C_MODE = slice(0, 6)
C_P0, C_P1 = slice(6, 9), slice(9, 12)
C_VEL, C_HEAD = slice(12, 14), slice(14, 16)
C_VDES, C_SIZE = 16, 17
C_N = slice(18, 21)
C_DIST = 21
C_ARC = slice(22, 25)
C_APPR = slice(25, 27)
C_PHASE = slice(27, 30)
C_FLAG, C_SIGN = 30, 31
CMD_DIM = 32

NB = 29
GUARD_POSE = dict(right_shoulder_pitch_joint=-0.8, right_shoulder_roll_joint=-0.15, right_elbow_joint=0.9,
                  right_wrist_roll_joint=0.3)   # = sword_skill.FSM3_POSES["guard"]: the pose walker_sword was trained with


# STRIKE: arm (right shoulder pitch / roll, elbow, wrist roll) at impact, by target height class, from the pose probe
# (scripts/flank_pose_probe.py, sword/probe/poses.json: where the tip lands for each held pose, standing on walker_sword).
#   high = opponent torso (z ~1.0), mid = log (z 0.45-0.89), low = pig body (z 0.22-0.50)
_ARM = ("right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint", "right_wrist_roll_joint")
IMPACT_HIGH_H = (-0.9, 0.35, 1.2, 0.3)          # horizontal at torso height: tip ~0.86 m out at z ~1.07 (probe)
IMPACT = {"high": (-0.6, 0.35, 1.5, 0.0),      # Phase-2 FSM3 impact pose (tip ~0.8 m out at torso height)
          "mid": (-0.3, 0.35, 1.2, 0.3),       # tip ~0.8 m out at z ~0.85, blade middle z ~0.75
          "low": (0.15, -0.45, 1.2, -0.8)}     # tip ~0.47 m out at z ~0.45 (pig rear from behind is ~0.45 m out)
DIAG_RAISE = 0.5
RAISED = (-2.0, -0.15, 1.2, 0.3)               # blade up over the head (tip z ~1.6) for overhead / diagonal wind-ups
# waist yaw at wind-up / at the end of the cut (rad): the waist leads horizontal and diagonal cuts
ARC_WAIST = {0: (-0.8, 0.45), 1: (-0.6, 0.45), 2: (-0.35, 0.3)}   # horizontal, diagonal, overhead
# (horizontal winds the torso far enough that the extended blade is clear of a target 0.8-1.0 m ahead: trace 21:44
# showed the -0.5 wind dragging the extended blade across the opponent before the cut, so it never re-armed)
CUT_DIST = {"high": 0.80, "mid": 0.90, "low": 0.80}               # target-centre distance at the cut (cfg overrides)
HEIGHT_Z = (0.55, 0.85)                                             # z < 0.55 low, < 0.85 mid, else high


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def rot(v, yaw):
    """rotate (n,2) vectors by yaw (heading frame -> world frame; use -yaw for world -> heading frame)"""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)


@dataclass
class FlankCfg:
    # walker speed envelope (m/s). The walkers stall below ~0.35-0.44 m/s commanded, so a moving command is never
    # below vmin; v_des above vmax is clipped (vmax = the fastest pace that kept episode-mean act_rms <= 0.08, sweep1/3).
    vmin: float = 0.40
    vmax: float = 0.80
    vmax_sword: float = 0.70
    v_default: float = 0.45          # v_des == 0 in a MOVE command means "default pace"
    taper: float = 0.8               # speed taper near the goal: s <= vmin + taper * (dist - r_stop)
    # arrival / stopping (m): stop inside r_stop; resume only beyond r_go, or while still moving (state hysteresis)
    r_stop: float = 0.12
    r_go: float = 0.22
    r_face: float = 0.55             # beyond it, face the travel direction; inside it, blend to the final heading
    pivot_err: float = 3.3           # turn in place first beyond this travel-direction error (3.3 = never; sweep1:
                                     # turning while walking beats the walkers' slow in-place pivot)
    face_gain: float = 1.5           # facing over-command gain / clamp (the walkers under-turn toward a target)
    face_clamp: float = 1.5
    face_db: float = 0.15            # inside this facing error, command the true facing (no over-command)
    # flanking / evading
    stand_off: float = 0.75          # flank point distance from the entity's centre beyond its radius (m), if the env
                                     # does not give p0
    avoid: float = 0.55              # keep the robot centre this far outside the entity's radius while going around
    orbit_step: float = 0.7          # max angle (rad) of a single orbit waypoint
    lead_max: float = 2.5            # max intercept lead time (s) (P4: 1.5 -> 2.5 with k_track 2: flank-behind s33 .47 -> .59 sword,
                                     # .33 -> .52 no sword, s21 .56 -> .70; circling movers .37 -> .59)
    k_track: float = 2.0             # moving goal: vel = entity velocity + k_track * position error (P4: 1.0 -> 2.0)
    obs_clear: float = 0.45          # velocity safety layer: no motion INTO a fixture within this distance of it ...
    obs_push: float = 0.25           # ... and a gentle push away within this distance
    evade_dist: float = 2.5          # evade with no distance given: run to this distance from the entity
    # leg smoothing: send applied + leg_beta * (walker - applied) on legs + waist roll/pitch (1.0 = the walker as is)
    leg_beta: float = 0.4
    leg_beta_sword: float = 0.5
    beta_turn_max: float = 0.75      # beta while turning hard (sweep6: 0.7 no falls on any-bearing goals, 0.4 fell 3%)
    beta_turn: float = 0.5           # adaptive: no smoothing (beta -> 1) as the facing error grows past beta_turn rad
    beta_tilt: float = 6.0           # ... or as the pelvis tilt grows past beta_tilt deg (balance recovery), or while
                                     # the base yaw rate is high
    # STRIKE (Phase-2 tuned FSM3 values on walker_sword as the starting point)
    rate_guard: float = 0.15         # action units / step toward guard / wind / cut / recover
    rate_wind: float = 0.12
    rate_cut: float = 0.6
    cut_arm_frac: float = 0.6        # during the cut the arm moves at this fraction of the waist rate: the waist leads
    rate_recover: float = 0.08
    face_tol: float = 0.25           # start a wind-up only when the (led) target is within this bearing (rad)
    dwell: float = 0.3               # s settled in guard before a wind-up
    lead: float = 0.3                # s target-position prediction for facing / range
    cut_high: float = 0.80           # cut distance (target centre) for high / mid / low targets
    cut_mid: float = 0.90
    cut_low: float = 0.80            # (P4: 0.70 tested, same pig success and waist share over s21+s33 n=256, more falls)
    cut_end_meas: int = 1            # 1 = end the cut on the measured pose (see plan_strike), 0 = on the command
    cut_reach_rad: float = 0.12
    follow: float = 0.0              # follow-through past the cut pose (fraction of wind -> cut; p3: 0.15-0.4 all WORSE, 32-35% vs 52%)
    lean_low: float = 0.0             # rad of extra waist pitch (forward bend) during wind / cut on LOW targets (pig)
    lean_rate: float = 0.02          # rad / step ramp of that lean
    lunge_after_wind: int = 0        # 1 = finish the wind-up (hand at strike height) at guard distance, then lunge + cut
    squat_low: float = 0.0           # knee offset (rad) of a squat for LOW targets in the strike stance (0 = off)
    squat_rate: float = 0.012        # rad / step
    grip_thumb: float = 1.0          # right thumb-flex command cap
    low_h_raise: float = 0.0         # low horizontal: wind arm shoulder raised this much (rad) above the impact pose
    hh_mode: int = 0                 # 1 = high horizontal impact = IMPACT_HIGH_H (arm extended), 0 = the Phase-2 pose (P4 default: opp tilt>20 eps .30 -> .16, waist-led .73 -> .93)
    raise_sp: float = -1.4           # overhead wind-up shoulder pitch (rad). Round 2: -2.0 -> -1.4 cut overhead tilt>20 episodes 72-93% -> 0-33%
    over_lean: float = 0.0           # waist-pitch counter-lean (rad, + = forward) while an overhead wind/cut is active
    chamber: int = 0                 # 1 = low/mid targets: near the target, hold the WIND pose as the guard (hand already
                                     # at strike height, torso wound), so the cut is a pure waist sweep
    chamber_raise: float = 0.25      # chambered diagonal: shoulder raised this much above impact (overhead: 2x)
    grip_index: float = 1.0          # right index command cap (per-finger pattern: the index wedges hardest)
    grip_guard: float = -1.0         # grip in guard / approach (-1 = use `grip`)
    smooth_near: int = 1             # round 3 (Scientist request 00:45): continuous near-target footwork, observable
                                     # ready condition (no dwell timer), wider ready band; 0 = round-2 behaviour
    near_blend: float = 0.3          # m over which the far planner blends into the strike stance (smooth_near)
    # ---- Phase 4 (sword agent): observable-phase cycle, safe moving-target footwork
    obs_sync: int = 2                # 2 = STATELESS cut cycle: the phase is a pure function of the observable state every
                                     # step (applied pose, last applied waist step, measured waist speed, target geometry);
                                     # 1 = latch + sync rules (TEACHER-v4); 0 = round-3 latch
    sync_dw: float = 0.2             # stateless: applied waist step toward the cut side above this = a cut in progress
    sync_thr_m: float = 0.15         # obs_sync 3: waist band (units) around guard; wound below -this -> wind, above -> recover
    sync_wvel_m: float = 0.06        # obs_sync 3: measured waist speed toward the cut side (units/step) = a cut in progress
    sync_arm: float = 0.05           # stateless: applied sword-arm step toward the cut pose (summed units) = cut in progress
    sync_thr: float = 0.06           # wind sync: applied waist yaw wound past this (action units) toward the wind side
    sync_cut_tol: float = 0.25       # cut sync: all 15 upper joints within this of the wind pose and inside the cut window
    sync_wvel: float = 0.04          # cut-in-progress: measured waist yaw speed toward the cut side (action units/step; the
                                     # waist peaks at ~0.3/step in a cut, the latch cut-end stalled rule was 0.5 rad/s = 0.02)
    strike_vmax: float = 0.50        # m/s cap on the strike-stance velocity command incl. target feed-forward (no lunges
                                     # faster than this; round 3 was 0.6)
    tilt_ready: float = 12.0         # deg: above it no new wind-up starts, and the stance velocity fades out (to 30% at +8)
    fx_clear: float = 0.55           # m: wanted clearance of the robot root from fixture BOXES (oriented, not circles) in
                                     # the strike stance; below it the robot side-steps around the target toward free space
    fx_side_v: float = 0.30          # m/s cap of that side-step
    fx_ready: float = 0.30           # m: no wind-up starts with the root closer than this to a fixture box
    back_v: float = 0.30             # m/s: max backing-off speed in the strike stance (a target walking in is not fled)
    back_clear: float = 0.35         # m: no backing off when the fixture box clearance 0.45 m behind the root is below this
                                     # (render v5 pig w17: backed into a table -> collision end)
    low_wind_waist: float = 0.0      # rad (> 0): LOW targets (pig) wind the torso to -this for horizontal / diagonal cuts
                                     # (0 = ARC_WAIST): the arm drop of the wind-up then happens clear of the target
    pig_axis: float = 0.0            # LOW moving targets (pig): tangential gain (1/s) that brings the robot onto the target's
                                     # long axis (behind or in front, whichever is nearer): its ends are the only part a low
                                     # cut reaches at the 0.75 m keep-out (blade tip ~0.49 m out at z ~0.49; side ~0.61 m)
    stage_recover: int = 0           # 1 = recover turns the torso back first (arm held at the cut pose), then the arm: the
                                     # return sweep is waist-led (a backhand cut) instead of an arm lift through the target
    rate_recover_waist: float = -1.0 # waist rate in recover (-1 = rate_recover)
    high_h_rate: float = 0.0         # > 0: cut rate (waist) for HIGH horizontal cuts (opponent; extended arm), else rate_cut
    ready_widen: float = 0.10        # m added on both sides of the ready distance band (smooth_near)
    ready_vr: float = 0.20           # m/s: |radial base speed| below this counts as settled (replaces the dwell timer; 0.1 cost 4-6 pts)
    stage_wind: int = 1              # 1 = turn the torso first, then the arm (wind-up); 0 = both at once
    diag_mode: int = 0               # 1 = diagonal wind from the raised impact arm (waist-led), 0 = from the guard
    lead_cut: float = 0.3            # s lead for the cut trigger (blade arrival)
    lunge: float = 0.25              # guard distance = cut distance + lunge
    reach_tol: float = 0.18          # wind-up when |d - guard distance| < reach_tol ... and cut when d < cut + 0.12
    k_radial: float = 2.5            # radial distance gain (m/s per m) in the strike stance
    strike_near: float = 1.6         # within this target distance, the strike stance takes over from the approach
    # upper body
    grip: float = 1.0                # right-hand close command on the sword (= SWORD_HOLD_CMD, what walker_sword was
                                     # trained with). At 0.8 the finger p95 is under 40 N, BUT the sword rotates in the
                                     # grip: the blade droops from the raised guard to horizontal (render 22:12), and cuts
                                     # on the opponent's torso miss (opponent 20% vs 38%). At 1.0 the finger p95 is ~37 N
                                     # walking and 45-50 N while striking (the known Phase-2 wedge, ab98c53 xfail).
    grip_cut: float = 1.0            # grip during wind / cut / recover
    grip_hold_cmd: int = 1           # 1 = hold the sword with the per-finger real_env.SWORD_HOLD_CMD (policy units 2c-1;
                                     # all 1.0 on the Phase-3 grip = identical to grip=1.0; per-finger on the Phase-4 cradle
                                     # grip GAMEBORN_SWORD_GRIP=p4, where all-closed gives palm ~800 N), 0 = scalar grip only
    arm_rate: float = 0.06           # action units / step toward the rest pose (no sword)
    guard_rate: float = 0.15         # ... toward the guard (sword)


# ================================================================================================== geometry (pure)
def around_waypoint(p, ent, tgt, ent_r, cfg: FlankCfg, margin=None, vel=None):
    """Waypoint that goes around a circle of radius ent_r + margin (default cfg.avoid) centred on `ent` when the
    straight line p -> tgt would cross it (or steps radially out first when the robot is inside it). Rows whose target
    lies inside the circle, or whose path is clear, return tgt. Works on (..., 2) tensors (ent_r: (...)).
    vel: the robot's current ground velocity: when the target is nearly opposite (|angle| > 2.4 rad, either way is about
    as long), keep going around the way the robot is already moving (no side chatter; a state, not a memory)."""
    Ra = ent_r + (cfg.avoid if margin is None else margin)
    rp, rt = p - ent, tgt - ent
    dp = rp.norm(dim=-1)
    seg = tgt - p
    L2 = seg.square().sum(-1).clamp(min=1e-6)
    t = (-(rp * seg).sum(-1) / L2).clamp(0, 1)
    closest = (rp + seg * t[..., None]).norm(dim=-1)
    target_inside = rt.norm(dim=-1) < Ra - 1e-3
    blocked = (closest < Ra) & ~target_inside
    inside = (dp < Ra) & ~target_inside
    phr = torch.atan2(rp[..., 1], rp[..., 0])
    pht = torch.atan2(rt[..., 1], rt[..., 0])
    dphi = wrap(pht - phr)
    if vel is not None:
        tang = torch.stack([-rp[..., 1], rp[..., 0]], -1) / dp.clamp(min=1e-3)[..., None]
        vt = (vel * tang).sum(-1)
        flip = (dphi.abs() > 2.4) & (vt.abs() > 0.1) & (torch.sign(vt) != torch.sign(dphi))
        dphi = torch.where(flip, dphi - torch.sign(dphi) * 2 * math.pi, dphi)
    step = dphi.clamp(-cfg.orbit_step, cfg.orbit_step)
    Rw = torch.maximum(Ra + 0.15, torch.minimum(dp, Ra + 0.5))
    wpt = ent + Rw[..., None] * torch.stack([torch.cos(phr + step), torch.sin(phr + step)], -1)
    out = ent + (Ra + 0.2)[..., None] * rp / dp.clamp(min=1e-3)[..., None]
    wpt = torch.where(inside[..., None], out, wpt)
    return torch.where((blocked | inside)[..., None], wpt, tgt)


def project_out(tgt, obs, margin=0.40):
    """Move points that lie inside an (inflated) obstacle circle to its boundary (e.g. a flank point behind a pig that
    stands next to a furnace). obs (n, K, 3)."""
    if obs is None or obs.shape[1] == 0:
        return tgt
    c, r = obs[..., :2], obs[..., 2] + margin
    d = tgt[:, None] - c
    dn = d.norm(dim=-1).clamp(min=1e-4)
    pen = (r - dn).clamp(min=0)
    return tgt + (d / dn[..., None] * pen[..., None]).sum(1)


def box_clearance(p, rects, min_top=0.05):
    """Distance (m) from (n, 2) or (n, k, 2) points to the nearest fixture box (xy, oriented; rects (n, K, 6) cx, cy, yaw,
    hx, hy, top_z; boxes lower than min_top are ignored). Negative inside a box. Returns (n,) or (n, k)."""
    if rects is None or rects.shape[1] == 0:
        return torch.full(p.shape[:-1], 9.0, device=p.device)
    sq = p.dim() == 2
    P_ = p[:, None] if sq else p                                        # (n, k, 2)
    c, yw, h = rects[..., :2], rects[..., 2], rects[..., 3:5]
    d = P_[:, :, None] - c[:, None]                                     # (n, k, K, 2)
    cy, sy = torch.cos(yw)[:, None], torch.sin(yw)[:, None]
    lx = cy * d[..., 0] + sy * d[..., 1]
    ly = -sy * d[..., 0] + cy * d[..., 1]
    q = torch.stack([lx.abs(), ly.abs()], -1) - h[:, None]
    dist = q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0)
    dist = torch.where((rects[..., 5] > min_top)[:, None], dist, torch.full_like(dist, 9.0))
    out = dist.amin(-1)
    return out[:, 0] if sq else out


def guard_velocity(p, vel, obs, clear=0.45, push=0.25):
    """Safety layer on the commanded ground velocity near obstacle circles (n, K, 3): within `clear` m of an obstacle's
    surface the component of vel pointing INTO it is removed (slide along it), and within `push` m a small outward
    velocity is added. Keeps thighs / hips off low furniture while chasing or in the strike stance."""
    if obs is None or obs.shape[1] == 0:
        return vel
    c, r = obs[..., :2], obs[..., 2]
    d = p[:, None] - c
    dn = d.norm(dim=-1).clamp(min=1e-4)
    nout = d / dn[..., None]
    gap = dn - r
    near = (gap < clear).float()
    vin = (-(vel[:, None] * nout).sum(-1)).clamp(min=0) * near           # speed toward each obstacle
    vel = vel + (vin[..., None] * nout).sum(1)
    vel = vel + (((push - gap).clamp(min=0) / push * 0.3)[..., None] * nout).sum(1)
    return vel


def avoid_obstacles(p, tgt, obs, cfg: FlankCfg, margin=0.40, vel=None):
    """Route around the FIRST obstacle (along the path p -> tgt) that blocks it. obs: (n, K, 3) circles (cx, cy, r).
    An obstacle whose (inflated) circle contains the target is shrunk so the target stays reachable (a stand point in
    front of a fixture). Returns (n, 2)."""
    if obs is None or obs.shape[1] == 0:
        return tgt
    c, r = obs[..., :2], obs[..., 2]
    K = c.shape[1]
    P, T = p[:, None].expand(-1, K, -1), tgt[:, None].expand(-1, K, -1)
    dgt = (T - c).norm(dim=-1)
    r_eff = torch.minimum(r + margin, (dgt - 0.05).clamp(min=0.0)) - margin       # target-containing circles shrink
    seg = T - P
    L2 = seg.square().sum(-1).clamp(min=1e-6)
    tt = (-((P - c) * seg).sum(-1) / L2).clamp(0, 1)
    closest = ((P - c) + seg * tt[..., None]).norm(dim=-1)
    blocked = (closest < r_eff + margin) & (r_eff > 0.05)
    wk = around_waypoint(P, c, T, r_eff, cfg, margin=margin, vel=None if vel is None else vel[:, None].expand(-1, K, -1))
    key = torch.where(blocked, tt, torch.full_like(tt, 9.0))
    k = key.argmin(1)
    ar = torch.arange(p.shape[0], device=p.device)
    anyb = blocked.any(1)
    return torch.where(anyb[:, None], wk[ar, k], tgt)


def flank_point(p, ent, ent_v, ent_r, appr, last_head, cfg: FlankCfg, vmax: float | None = None):
    """Point at bearing `appr` (cos, sin; relative to the entity's heading = its velocity direction, or `last_head` when
    it stands still) at ent_r + stand_off from the entity, led by the entity's velocity for the time the robot needs to
    get there. Returns (point (n,2), heading (n,))."""
    sp = ent_v.norm(dim=1)
    h = torch.where(sp > 0.08, torch.atan2(ent_v[:, 1], ent_v[:, 0]), last_head)
    ang = h + torch.atan2(appr[:, 1], appr[:, 0])
    R = ent_r + cfg.stand_off
    tgt = ent + R[:, None] * torch.stack([torch.cos(ang), torch.sin(ang)], 1)
    tl = ((tgt - p).norm(dim=1) / max(vmax or cfg.vmax, 0.3)).clamp(max=cfg.lead_max)
    return tgt + ent_v * tl[:, None], h


def move_vec(p, yaw, goal=None, face=None, v_des=0.45, sword=False, ent=None, ent_v=None, size=0.0, appr=None,
             sign=1.0, dist=0.0):
    """Build MOVE_FLANK command vectors (n, 32) from world-frame quantities, re-grounded in the heading frame exactly as
    the CommandSpec contract says (harness / tests; the env has its own encoder)."""
    n, dev = p.shape[0], p.device
    f = lambda x: x if torch.is_tensor(x) else torch.full((n,), float(x), device=dev)
    c = torch.zeros(n, CMD_DIM, device=dev)
    c[:, MOVE_FLANK] = 1.0
    if goal is not None:
        c[:, 6:8] = rot(goal - p, -yaw).clamp(-6, 6)
    if face is not None:
        c[:, 14], c[:, 15] = torch.cos(face - yaw), torch.sin(face - yaw)
    else:
        c[:, 14] = 1.0
    c[:, C_VDES] = f(v_des)
    if ent is not None:
        c[:, 9:11] = rot(ent - p, -yaw).clamp(-6, 6)
        if ent_v is not None:
            c[:, 12:14] = rot(ent_v, -yaw)
        c[:, C_SIZE] = f(size)
        if appr is not None:
            c[:, 25:27] = appr
    c[:, C_DIST] = f(dist)
    c[:, 27] = 1.0
    c[:, C_FLAG] = f(sword).float() if torch.is_tensor(sword) else float(sword)
    c[:, C_SIGN] = f(sign)
    return c


# ================================================================================================== teacher
class FlankTeacher:
    """MOVE_FLANK (and STRIKE_TARGET) teacher. See the module docstring for the API."""

    def __init__(self, env, cfg: FlankCfg | None = None, walker_v2: str | None = None, walker_sword: str | None = None):
        import warp as wp
        self.env = e = env
        self.cfg = cfg or FlankCfg()
        # env override for harnesses that build the teacher themselves: FLANK_CFG="smooth_near=0;ready_vr=0.1"
        for kv in filter(None, os.environ.get("FLANK_CFG", "").split(";")):
            k, v = kv.split("=")
            setattr(self.cfg, k.strip(), type(getattr(self.cfg, k.strip()))(float(v)))
        n, dev = e.n, e.dev
        self.n, self.dev = n, dev
        wv, ws = walker_paths()
        self.walker_paths = (walker_v2 or wv, walker_sword or ws)
        self.wk = W.WalkerWBC(e, self.walker_paths[0])
        if self.cfg.squat_low > 0:     # walker_sword with a knee/hip/ankle posture offset (interact_skill.PostureWalker)
            from .interact_skill import PostureWalker
            self.wks = PostureWalker(e, self.walker_paths[1])
            self.wks.mask_arms[:] = False
        else:
            self.wks = W.WalkerWBC(e, self.walker_paths[1])
        self.up_idx = torch.tensor(W.UPPER, device=dev)
        self.leg_idx = torch.tensor(W.WBC_JOINTS, device=dev)
        self.J = list(e.robot.joint_names)
        self.kp = torch.tensor(e.robot.robot.kp, device=dev, dtype=torch.float32)
        self.bias = wp.to_torch(e.sim.d.qfrc_bias)
        self.guard = self._pose(GUARD_POSE, e.sw_arm_a[self.up_idx])
        self.rest = torch.zeros(W.UP_DIM, device=dev)
        self.ff_prev = torch.zeros(n, W.UP_DIM, device=dev)
        self.ent_head = torch.zeros(n, device=dev)       # last seen entity heading (from its velocity)
        self.dbg = {}
        # STRIKE poses (upper-body action units): per height class and arc
        self.wy_unit = 1.0 / float(e.scale[12])
        mk = lambda arm, base=None: self._pose(dict(zip(_ARM, arm)), self.guard if base is None else base)
        self.P_imp = {h: mk(v) for h, v in IMPACT.items()}
        self.P_raised = mk((self.cfg.raise_sp,) + RAISED[1:])
        self.P_imp_hh = mk(IMPACT_HIGH_H)
        # diagonal wind-up = the impact arm with the shoulder raised by DIAG_RAISE rad: the waist sweep then carries
        # most of the cut (the blade drops a little while the torso unwinds) instead of a shoulder-led chop
        self.P_diag = {h: mk((v[0] - DIAG_RAISE,) + tuple(v[1:])) for h, v in IMPACT.items()}
        self.smode = torch.zeros(n, dtype=torch.long, device=dev)     # 0 guard, 1 wind, 2 cut, 3 recover
        self.sdwell = torch.zeros(n, device=dev)
        self.strike_dbg = {}
        self.lean = torch.zeros(n, device=dev)
        self.j_wpitch = self.J.index("waist_pitch_joint")
        self.sp_col = W.UPPER.index(self.J.index("right_shoulder_pitch_joint"))
        self.sp_unit = 1.0 / float(e.scale[self.J.index("right_shoulder_pitch_joint")])
        self.cut_joints = torch.tensor([0] + list(range(8, 15)), device=dev)    # waist yaw + right arm (in UPPER)
        try:
            from .real_env import SWORD_HOLD_CMD
        except Exception:  # pragma: no cover
            SWORD_HOLD_CMD = (1.0,) * 6
        self.hold_cmd = torch.tensor([2.0 * float(x) - 1.0 for x in SWORD_HOLD_CMD], device=dev)   # policy units

    # ----------------------------------------------------------------------------------------------- helpers
    def _pose(self, d, base):
        a = torch.zeros(NB, device=self.dev)
        a[self.up_idx] = base
        for k, v in d.items():
            j = self.J.index(k)
            a[j] = (v - self.env.default_q[j]) / self.env.scale[j]
        return a[self.up_idx]

    def reset(self, mask):
        mask = mask.to(self.dev)
        self.wk.reset(mask)
        self.wks.reset(mask)
        self.ff_prev[mask] = 0.0
        self.smode[mask] = 0
        self.sdwell[mask] = 0.0
        self.lean[mask] = 0.0
        self.ent_head[mask] = yaw_of(self.env.qpos[mask, 3:7]) if mask.any() else self.ent_head[mask]

    def read_cmd(self, env):
        for nm in ("cmd_vec_clean", "cmd_vec"):     # privileged teacher: the noise-free re-grounded vector
            v = getattr(env, nm, None)
            if torch.is_tensor(v) and v.shape[-1] == CMD_DIM:
                return v
        from .commands import encode_commands   # the Architect's encoder (re-grounded from the current state)
        return encode_commands(env)

    def root(self):
        e = self.env
        return e.qpos[:, :2], yaw_of(e.qpos[:, 3:7])

    def obstacles(self):
        """(n, K, 3) circles (cx, cy, r) of the scene's fixtures + movers (GeneralSystem1Env), or None."""
        e = self.env
        out = []
        R = getattr(e, "rects", None)
        if not torch.is_tensor(R) and hasattr(e, "_rects"):
            R = e._rects()
        if torch.is_tensor(R):
            out.append(torch.cat([R[..., :2], R[..., 3:5].norm(dim=-1, keepdim=True)], -1))
        if hasattr(e, "mv_pos"):
            r = torch.tensor([0.40, 0.25], device=self.dev)[: e.mv_pos.shape[1]]
            out.append(torch.cat([e.mv_pos, r.expand(self.n, -1)[..., None]], -1))
        return torch.cat(out, 1) if out else None

    # ----------------------------------------------------------------------------------------------- locomotion
    def goal_plan(self, p, yaw, goal, face_final, v_cmd, goal_v=None, final=None):
        """World-frame goal (optionally moving at goal_v) -> (vel_w (n,2), facing (n,) absolute).
        `final` (n,) bool: the goal is the end point (stop there); else it is a waypoint (keep walking through it).
        Hysteresis on the observed base speed (state, not a timer): stop inside r_stop, and between r_stop and r_go
        stop only once the base has slowed down."""
        c, e = self.cfg, self.env
        n = p.shape[0]
        final = torch.ones(n, dtype=torch.bool, device=self.dev) if final is None else final
        gv = torch.zeros_like(p) if goal_v is None else goal_v
        d = goal - p
        dist = d.norm(dim=1)
        u = d / dist.clamp(min=1e-4)[:, None]
        beta = torch.atan2(d[:, 1], d[:, 0])
        speed_now = e.qvel[:, 0:2].norm(dim=1)
        moving_goal = gv.norm(dim=1) > 0.15
        hold = final & ((dist < c.r_stop) | ((dist < c.r_go) & (speed_now < 0.15))) & ~moving_goal
        # speed: commanded pace, tapered near a final goal; never inside the walker's dead band while moving
        s = torch.where(final, torch.minimum(v_cmd, c.vmin + c.taper * (dist - c.r_stop).clamp(min=0)), v_cmd)
        s = s.clamp(min=c.vmin)
        vel = u * s[:, None]
        # moving goal: feed-forward its velocity + proportional tracking, magnitude within [vmin, v_cmd] or zero
        vt = gv + c.k_track * d
        vtn = vt.norm(dim=1)
        mag = torch.minimum(vtn.clamp(min=c.vmin), v_cmd)
        vt = vt / vtn.clamp(min=1e-4)[:, None] * mag[:, None]
        slow_track = moving_goal & (dist < c.r_go) & (vtn < 0.5 * c.vmin)
        vel = torch.where(moving_goal[:, None], vt, vel)
        vel = torch.where((hold | slow_track)[:, None], torch.zeros_like(vel), vel)
        # facing: travel direction far away, the final heading close in (blended, no switch)
        w = ((dist - c.r_stop) / (c.r_face - c.r_stop)).clamp(0, 1)
        w = torch.where(final, w, torch.ones_like(w))
        travel = torch.where(vel.norm(dim=1) > 0.05, torch.atan2(vel[:, 1], vel[:, 0]), beta)
        fx = w * torch.cos(travel) + (1 - w) * torch.cos(face_final)
        fy = w * torch.sin(travel) + (1 - w) * torch.sin(face_final)
        face = torch.atan2(fy, fx)
        pivot = (dist > c.r_face) & (wrap(travel - yaw).abs() > c.pivot_err)
        vel = torch.where(pivot[:, None], torch.zeros_like(vel), vel)
        self.dbg.update(dist=dist, hold=hold, pivot=pivot)
        return vel, face

    def face_cmd(self, yaw, face, smooth=None):
        c = self.cfg
        yerr = wrap(face - yaw)
        g = torch.where(yerr.abs() < c.face_db, torch.ones_like(yerr), torch.full_like(yerr, c.face_gain))
        if smooth is not None:   # continuous over-command gain (no jump at face_db) for these rows
            x = ((yerr.abs() - c.face_db) / c.face_db).clamp(0, 1)
            gs_ = 1 + (c.face_gain - 1) * (3 * x ** 2 - 2 * x ** 3)
            g = torch.where(smooth, gs_, g)
        return yaw + (g * yerr).clamp(-c.face_clamp, c.face_clamp)

    def _fixture_rects(self):
        """(n, K, 6) fixture boxes of the scene (GeneralSystem1Env.rects) or None."""
        e = self.env
        R = getattr(e, "rects", None)
        if not torch.is_tensor(R) and hasattr(e, "_rects"):
            R = e._rects()
        return R if torch.is_tensor(R) else None

    def _sync_latch(self, m, cur, wind, near, distc, d_cut):
        """Observable-phase cut cycle (Phase 3 lesson: the hidden latch made DAgger labels average to ~0). The latch is
        re-derived from the applied upper-body pose (in the student obs as the last action) and the measured waist speed:
          guard/wind + near + waist off guard (either side) + moving toward the cut side faster than sync_wvel
                                                                                 -> cut (2)  (a cut in progress)
          guard (0) + near + waist wound past sync_thr toward the wind side      -> wind (1)
          guard/wind + near + waist past sync_thr on the cut side (not fast)     -> recover (3)
          wind (1) + near + all 15 joints within sync_cut_tol of the wind pose + inside the cut window -> cut (2)
        Same rules as scripts/distill_general.py strike_phase_sync (finisher), extended to recover / cut-in-progress."""
        c, e = self.cfg, self.env
        wy = cur[:, 0] - self.guard[0]
        wvel = e.qvel[:, e.vadr[12]] * e.dt / e.scale[12]          # measured waist yaw speed, action units / step
        fast = wvel > c.sync_wvel
        m = torch.where((m <= 1) & near & (wy.abs() > c.sync_thr) & fast, torch.full_like(m, 2), m)
        m = torch.where((m == 0) & near & (wy < -c.sync_thr), torch.ones_like(m), m)
        m = torch.where((m <= 1) & near & (wy > c.sync_thr), torch.full_like(m, 3), m)
        if c.sync_cut_tol > 0:
            ok = (m == 1) & near & ((cur - wind).abs().amax(1) < c.sync_cut_tol) & (distc < d_cut + 0.12)
            m = torch.where(ok, torch.full_like(m, 2), m)
        return m

    def _stateless_phase(self, cur, guard, wind, cut, near, ready, distc, d_cut, close_to):
        """STATELESS cut cycle (cfg.obs_sync = 2): the phase is recomputed every step from observable quantities only,
        so two teachers with different histories give the same label for the same state (the Scientist's
        s1_label_check: the latch version still disagreed on 16 % of student-visited steps):
          wy  = applied waist yaw - guard (action units; the last applied action is in the student obs),
          dw  = last applied waist step (a1 - a2), wv = measured waist yaw speed (units/step),
          arm = last applied right-arm step projected on (cut pose - applied pose): > 0 = still driving to the cut pose,
          end = MEASURED waist + sword arm within cut_reach_rad of the cut pose (the latch 'reached'), or the applied
                pose at the cut pose with the waist stopped (the latch 'stalled').
          cut in progress (dw > sync_dw, or wv > sync_wvel off guard, or the arm still driving to the cut pose on the
          cut side) and not at the end -> CUT
          wound (wy < -sync_thr): within sync_cut_tol of the wind pose and inside the cut window -> CUT, else WIND
          past the centre (wy > sync_thr) and not cutting -> RECOVER (back to guard)
          otherwise GUARD; GUARD + in guard pose + ready (distance band, facing, settled, upright, fixture clear) -> WIND
        Away from the target (not near) the phase is GUARD."""
        c, e = self.cfg, self.env
        wy = cur[:, 0] - self.guard[0]
        a1, a2 = getattr(e, "a1", None), getattr(e, "a2", None)
        dw = (a1 - a2)[:, 12] if torch.is_tensor(a1) else torch.zeros_like(wy)
        wv = e.qvel[:, e.vadr[12]] * e.dt / e.scale[12]
        sel = self.cut_joints
        qd = e.default_q[self.up_idx] + e.scale[self.up_idx] * cut
        q_now = e.qpos[:, e.qadr[self.up_idx]]
        reached = ((q_now - qd)[:, sel].abs() < c.cut_reach_rad).all(1)
        stalled = close_to(cut) & (e.qvel[:, e.vadr[12]].abs() < 0.5)
        at_end = reached | stalled
        if torch.is_tensor(a1):
            ui = self.up_idx[sel[1:]]
            to_cut = (cut[:, sel[1:]] - cur[:, sel[1:]])
            arm_drive = ((a1 - a2)[:, ui] * torch.sign(to_cut) * (to_cut.abs() > 0.05).float()).sum(1)
        else:
            arm_drive = torch.zeros_like(wy)
        tol = c.sync_cut_tol if c.sync_cut_tol > 0 else 0.12
        if c.obs_sync >= 3:
            # MEASURED-pose version (default): every cut test uses the PD-tracked joint state, which cannot flip from one
            # step to the next the way the applied action can (a lagged / imperfect executor -- the student, or the
            # teacher under a 1-step action delay -- made the action-based tests chatter between cut and recover)
            qa = (q_now - e.default_q[self.up_idx]) / e.scale[self.up_idx]        # measured pose, action units
            vm = e.qvel[:, e.vadr[self.up_idx]] * e.dt / e.scale[self.up_idx]     # measured speed, units / step
            to_cut = cut[:, sel[1:]] - qa[:, sel[1:]]
            arm_m = (vm[:, sel[1:]] * torch.sign(to_cut) * (to_cut.abs() > 0.05).float()).sum(1)
            start = ((qa - wind)[:, sel].abs().amax(1) < tol) & (distc < d_cut + 0.12)
            moving = (start | (vm[:, 0] > c.sync_wvel_m) | ((arm_m > c.sync_arm) & (wy > c.sync_thr_m))) & ~at_end
            thr = c.sync_thr_m
            m = torch.zeros_like(self.smode)
            m = torch.where(wy < -thr, torch.ones_like(m), m)
            # wind start: ready, arm in guard, waist inside the start band (bridges guard -> wound without a latch)
            arm_guard = (cur - guard)[:, 1:].abs().amax(1) < 0.12
            m = torch.where((m == 0) & ready & arm_guard & (wy.abs() < thr + 0.05), torch.ones_like(m), m)
            m = torch.where(moving & (wy.abs() > thr), torch.full_like(m, 2), m)
            m = torch.where(moving & (vm[:, 0] > 2 * c.sync_wvel_m), torch.full_like(m, 2), m)
            m = torch.where((m == 0) & (wy > thr), torch.full_like(m, 3), m)
            return torch.where(near, m, torch.zeros_like(m))
        moving = ((dw > c.sync_dw) | ((wv > c.sync_wvel) & (wy.abs() > c.sync_thr))
                  | ((arm_drive > c.sync_arm) & (wy > c.sync_thr))) & ~at_end
        m = torch.zeros_like(self.smode)
        m = torch.where(wy < -c.sync_thr, torch.ones_like(m), m)
        m = torch.where((m == 1) & ((cur - wind).abs().amax(1) < tol) & (distc < d_cut + 0.12), torch.full_like(m, 2), m)
        m = torch.where(moving, torch.full_like(m, 2), m)
        m = torch.where((m == 0) & (wy > c.sync_thr), torch.full_like(m, 3), m)
        m = torch.where((m == 0) & close_to(guard) & ready, torch.ones_like(m), m)
        return torch.where(near, m, torch.zeros_like(m))

    def sync_from_obs(self, env=None, mask=None):
        """Re-derive the cut-cycle latch (self.smode) from the current observable state for the rows in `mask` (default
        all), using the previous step's strike geometry. With cfg.obs_sync = 1 (default) act() already does this every
        step, so a DAgger labeller only needs it if it changes smode itself or runs with obs_sync = 0. Returns the (n,)
        bool mask of rows whose latch changed. With cfg.obs_sync = 2 (default) there is no latch to sync: the phase is
        recomputed from the observable state inside every act(), so this returns an all-False mask."""
        sd = self.strike_dbg
        if self.cfg.obs_sync >= 2 or not sd or "distc" not in sd:
            return torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        e = self.env
        wind, _ = self.strike_targets(sd["cls"], sd["arc"])
        cur = e.filter.body[:, self.up_idx] - self.ff_prev
        m0 = self.smode.clone()
        m = self._sync_latch(m0, cur, wind, sd["near"], sd["distc"], sd["d_cut"])
        if mask is not None:
            m = torch.where(mask.to(self.dev), m, m0)
        self.smode = m
        return m != m0

    def _fixtures(self):
        obs = self.obstacles()
        if obs is None:
            return None
        return obs[:, :-2] if hasattr(self.env, "mv_pos") else obs

    def _safe_vel(self, p, vel, obs):
        """guard_velocity against fixtures only (movers keep their own 0.72-0.75 m keep-out), then re-apply the walker
        dead band: a slid velocity below vmin is either raised to vmin or dropped."""
        if obs is None:
            return vel
        fx = obs[:, :-2] if hasattr(self.env, "mv_pos") else obs
        v2 = guard_velocity(p, vel, fx, clear=self.cfg.obs_clear, push=self.cfg.obs_push)
        sp = v2.norm(dim=1, keepdim=True)
        moving = vel.norm(dim=1, keepdim=True) > 1e-3
        v2 = torch.where(moving & (sp < 0.5 * self.cfg.vmin), torch.zeros_like(v2), v2)
        v2 = torch.where(moving & (sp >= 0.5 * self.cfg.vmin) & (sp < self.cfg.vmin), v2 / sp.clamp(min=1e-4) * self.cfg.vmin, v2)
        return v2

    # ----------------------------------------------------------------------------------------------- upper body
    def upper(self, sword, tgt=None, rate=None):
        """Upper-body command: rate-limited from the applied pose toward the guard (sword) / rest pose (or `tgt`),
        plus gravity feed-forward on the sword arms (as walker_sword was trained)."""
        e, c = self.env, self.cfg
        cur = e.filter.body[:, self.up_idx] - self.ff_prev
        if tgt is None:
            tgt = torch.where(sword[:, None], self.guard.expand(self.n, -1), self.rest.expand(self.n, -1))
        if rate is None:
            rate = torch.where(sword, torch.full(sword.shape, c.guard_rate, device=self.dev),
                               torch.full(sword.shape, c.arm_rate, device=self.dev))
        r_ = rate[:, None] if rate.dim() == 1 else rate
        step = torch.maximum(torch.minimum(tgt - cur, r_), -r_)
        vi = e.vadr[self.up_idx]
        ff = (self.bias[:, vi] / (self.kp[self.up_idx] * e.scale[self.up_idx])).clamp(-1.0, 1.0)
        ff[:, 0] = 0.0
        ff = ff * sword[:, None].float()
        self.ff_prev = ff
        return cur + step + ff

    def hands(self, sword):
        e = self.env
        h = (e.filter.hand * 2 - 1).clone()     # no sword: keep whatever the hands hold (hold the applied command)
        gg = self.cfg.grip if self.cfg.grip_guard < 0 else self.cfg.grip_guard
        g = torch.where(self.smode > 0, torch.full_like(h[:, 0], self.cfg.grip_cut), torch.full_like(h[:, 0], gg))
        gv = g[:, None].expand(-1, 6).clone()
        gv[:, 2] = torch.minimum(gv[:, 2], torch.full_like(gv[:, 2], self.cfg.grip_index))   # [thumb_flex, thumb_rot, INDEX, ...]
        gv[:, 0] = torch.minimum(gv[:, 0], torch.full_like(gv[:, 0], self.cfg.grip_thumb))
        if self.cfg.grip_hold_cmd:
            gv = torch.minimum(gv, self.hold_cmd.expand_as(gv))
        h[:, 6:] = torch.where(sword[:, None], gv, h[:, 6:])
        h[:, :6] = torch.where(sword[:, None], -torch.ones_like(h[:, :6]), h[:, :6])
        return h

    # ----------------------------------------------------------------------------------------------- MOVE_FLANK
    def plan_move(self, cmd, p, yaw):
        """MOVE_FLANK command -> (vel_w, facing) for every world."""
        c = self.cfg
        sword = cmd[:, C_FLAG] > 0.5
        to_w = lambda v: rot(v, yaw)
        p0 = p + to_w(cmd[:, C_P0][:, :2])
        has_p0 = cmd[:, C_P0][:, :2].abs().sum(1) > 1e-6
        has_p1 = cmd[:, C_P1][:, :2].abs().sum(1) > 1e-6
        p1 = p + to_w(cmd[:, C_P1][:, :2])
        ent_v = to_w(cmd[:, C_VEL])
        hc = cmd[:, C_HEAD]
        face_final = torch.where(hc.abs().sum(1) > 1e-6, yaw + torch.atan2(hc[:, 1], hc[:, 0]), yaw)
        vmax = torch.where(sword, torch.full_like(yaw, c.vmax_sword), torch.full_like(yaw, c.vmax))
        v_des = cmd[:, C_VDES]
        v_cmd = torch.where(v_des < 0.05, torch.full_like(v_des, c.v_default), v_des)
        v_cmd = torch.maximum(torch.minimum(v_cmd, vmax), torch.full_like(v_cmd, c.vmin))
        size = cmd[:, C_SIZE]
        appr = cmd[:, C_APPR]
        have_appr = appr.abs().sum(1) > 1e-6
        evade = has_p1 & (cmd[:, C_SIGN] < 0)
        flank = has_p1 & have_appr & ~evade

        # the flank point: the env's p0 if given (led by the entity velocity), else computed from the approach bearing
        fp, h = flank_point(p, p1, ent_v, size, appr, self.ent_head, c, float(vmax.max()))
        self.ent_head = torch.where(has_p1, h, self.ent_head)
        tl = ((p0 - p).norm(dim=1) / v_cmd).clamp(max=c.lead_max)
        p0_led = p0 + ent_v * tl[:, None]
        goal = torch.where((flank & ~has_p0)[:, None], fp, torch.where(flank[:, None], p0_led, p0))
        obs = self.obstacles()
        goal_v = torch.where(flank[:, None], ent_v, torch.zeros_like(ent_v))
        face_ent = torch.atan2((p1 - p)[:, 1], (p1 - p)[:, 0])
        fface = torch.where(flank, face_ent, face_final)
        # evade: run away from the entity to the commanded point, or straight away from it to the evade distance
        away = p - p1
        dn = away.norm(dim=1).clamp(min=1e-3)
        ed = torch.where(cmd[:, C_DIST] > 0.1, cmd[:, C_DIST], torch.full_like(dn, c.evade_dist))
        auto = p1 + away / dn[:, None] * torch.maximum(dn + 0.6, ed + 0.6)[:, None]
        goal = torch.where((evade & ~has_p0)[:, None], auto, goal)
        fface = torch.where(evade, torch.atan2(away[:, 1], away[:, 0]), fface)
        # orbit (circle around rel): the env's goal runs ahead of the robot on the circle: keep walking
        orbit = has_p1 & ~have_appr & ~evade & (cmd[:, C_DIST] > 0.05)
        # goals that move with an entity (flank / orbit / evade) are pushed out of fixtures (not movers) instead of
        # shrinking the fixture (fixture stand points stay reachable: they are in front of their fixture by design)
        fx_obs = obs[:, :-2] if obs is not None and hasattr(self.env, "mv_pos") else obs
        goal = torch.where((flank | orbit | evade)[:, None], project_out(goal, fx_obs), goal)
        # never walk through the entity: go around it (flank, or a plain goal past it), and around fixtures
        ent_led = p1 + ent_v * ((p1 - p).norm(dim=1) / v_cmd).clamp(max=c.lead_max)[:, None]
        v_now = self.env.qvel[:, 0:2]
        # the keep-out circle never reaches the goal itself (a flank point 0.9 m from a pig of radius 0.35 would sit on
        # a size + avoid = 0.9 m circle and the approach would chatter between "blocked" and "clear")
        ent_c = torch.where(flank[:, None], ent_led, p1)
        r_keep = torch.minimum(size + c.avoid, (goal - ent_c).norm(dim=1) - 0.15) - c.avoid
        wpt = around_waypoint(p, ent_c, goal, r_keep, c, vel=v_now)
        wpt = torch.where((has_p1 & ~evade)[:, None], wpt, goal)
        wpt = avoid_obstacles(p, wpt, obs, c, vel=v_now)
        is_wp = (wpt - goal).norm(dim=1) > 0.05
        goal = torch.where(is_wp[:, None], wpt, goal)
        goal_v = torch.where(is_wp[:, None], torch.zeros_like(goal_v), goal_v)
        vel, face = self.goal_plan(p, yaw, goal, fface, v_cmd, goal_v=goal_v, final=~is_wp & ~evade & ~orbit)
        vel = self._safe_vel(p, vel, obs)
        # the commanded speed is a hard ceiling (envfix 14:10: the obstacle push term could add up to 0.3 m/s on top)
        vel = vel * (v_cmd / vel.norm(dim=1).clamp(min=1e-6)).clamp(max=1.0)[:, None]
        self.dbg.update(goal=goal, flank=flank, evade=evade, is_wp=is_wp, v_cmd=v_cmd)
        return vel, face, sword

    # ----------------------------------------------------------------------------------------------- STRIKE_TARGET
    def strike_targets(self, cls, arc):
        """(wind, cut) upper-body targets (n, 15) for height class `cls` (n,) 0 low / 1 mid / 2 high and arc (n,)."""
        n = self.n
        imp = torch.stack([self.P_imp["low"], self.P_imp["mid"], self.P_imp["high"]])[cls]           # (n, 15)
        if self.cfg.hh_mode:
            imp = torch.where(((cls == 2) & (arc == 0))[:, None], self.P_imp_hh.expand(n, -1), imp)
        w0 = torch.tensor([ARC_WAIST[a][0] for a in range(3)], device=self.dev)[arc] * self.wy_unit
        w1 = torch.tensor([ARC_WAIST[a][1] for a in range(3)], device=self.dev)[arc] * self.wy_unit
        guard = self.guard.expand(n, -1)
        # wind: horizontal = arm already at the strike height; diagonal = guard (blade up); overhead = blade raised
        diag = torch.stack([self.P_diag["low"], self.P_diag["mid"], self.P_diag["high"]])[cls]
        if self.cfg.diag_mode == 0:
            diag = guard
        wind = torch.where((arc == 0)[:, None], imp, torch.where((arc == 1)[:, None], diag, self.P_raised.expand(n, -1))).clone()
        if self.cfg.low_h_raise > 0:
            lh = (cls == 0) & (arc == 0)
            wind[:, self.sp_col] = torch.where(lh, wind[:, self.sp_col] - self.cfg.low_h_raise * self.sp_unit, wind[:, self.sp_col])
        cut = imp.clone()
        if self.cfg.chamber:
            # low / mid targets: the wind-up keeps the hand at (or just above) the strike height and only winds the
            # torso (-0.8 rad): the waist sweep makes the contact for every arc
            ch = (cls <= 1)
            sp = self.sp_unit
            cw = imp.clone()
            lift = (arc == 1).float() * self.cfg.chamber_raise + (arc == 2).float() * 2 * self.cfg.chamber_raise
            cw[:, self.sp_col] = imp[:, self.sp_col] - lift * sp
            wind = torch.where(ch[:, None], cw, wind)
            w0 = torch.where(ch, torch.full_like(w0, -0.8 * self.wy_unit), w0)
            w1 = torch.where(ch, torch.full_like(w1, 0.45 * self.wy_unit), w1)
        if self.cfg.low_wind_waist > 0:
            lw = (cls == 0) & (arc <= 1)
            w0 = torch.where(lw, torch.full_like(w0, -self.cfg.low_wind_waist * self.wy_unit), w0)
        wind[:, 0] = self.guard[0] + w0
        cut[:, 0] = self.guard[0] + w1
        return wind, cut

    def plan_strike(self, cmd, p, yaw, sword):
        """STRIKE_TARGET: approach the stand point (p1) like a flank, then a state-derived guard -> wind -> cut ->
        recover cycle with a lunge from guard distance to cut distance. Returns (vel, face, upper target, rate)."""
        c, e = self.cfg, self.env
        n = self.n
        to_w = lambda v: rot(v, yaw)
        tgt = p + to_w(cmd[:, C_P0][:, :2])
        tz = cmd[:, C_P0][:, 2] + e.qpos[:, 2]
        stand = p + to_w(cmd[:, C_P1][:, :2])
        tv = to_w(cmd[:, C_VEL])
        size = cmd[:, C_SIZE]
        arc = cmd[:, C_ARC].argmax(1)
        cls = (tz >= HEIGHT_Z[0]).long() + (tz >= HEIGHT_Z[1]).long()
        d_cut = torch.tensor([c.cut_low, c.cut_mid, c.cut_high], device=self.dev)[cls]
        d_guard = d_cut + c.lunge
        pred = tgt + tv * c.lead
        pred_cut = tgt + tv * c.lead_cut                  # where the target will be when the blade arrives
        dvec = pred - p
        dist = (tgt - p).norm(dim=1)
        distp = dvec.norm(dim=1)
        face_t = torch.atan2(dvec[:, 1], dvec[:, 0])
        yerr = wrap(face_t - yaw)
        near = distp < c.strike_near
        # ---- arm cycle (memory: the cycle mode, advanced only by reaching poses / blade contact = state-derived)
        wind, cut = self.strike_targets(cls, arc)
        cur = e.filter.body[:, self.up_idx] - self.ff_prev
        close_to = lambda T: (cur - T).abs().amax(1) < 0.12
        guard = self.guard.expand(n, -1)
        if c.chamber:   # near a low / mid target the guard IS the chambered wind-up (hand at strike height, torso wound)
            guard = torch.where((near & (cls <= 1))[:, None], wind, guard)
        m = torch.where(sword & near, self.smode, torch.zeros_like(self.smode))
        u_r = dvec / distp.clamp(min=1e-3)[:, None]
        v_rad = (e.qvel[:, 0:2] * u_r).sum(1)            # measured radial base speed (observable)
        distc = (pred_cut - p).norm(dim=1)
        if c.obs_sync == 1:
            m = self._sync_latch(m, cur, wind, near & sword, distc, d_cut)
        qb = e.qpos[:, 3:7]
        tilt = torch.acos((1 - 2 * (qb[:, 1].square() + qb[:, 2].square())).clamp(-1, 1)) * 57.2958
        R_ = self._fixture_rects()
        clear_p = box_clearance(p, R_)
        if c.smooth_near:
            # observable, timer-free: in guard (pose) and not moving radially; band widened by ready_widen each side
            settled = close_to(guard) & (v_rad.abs() < c.ready_vr)
            ready = ((distp > d_cut - 0.05 - c.ready_widen) & (distp < d_guard + c.reach_tol + c.ready_widen)
                     & (yerr.abs() < c.face_tol) & settled & (tilt < c.tilt_ready) & (clear_p > c.fx_ready))
        else:
            ready = (distp > d_cut - 0.05) & (distp < d_guard + c.reach_tol) & (yerr.abs() < c.face_tol) & (self.sdwell >= c.dwell)
        if c.obs_sync >= 2:
            m = self._stateless_phase(cur, guard, wind, cut, near & sword, ready, distc, d_cut, close_to)
        else:
            m = torch.where((m == 0) & close_to(guard) & ready, torch.ones_like(m), m)
            m = torch.where((m == 1) & close_to(wind) & (distc < d_cut + 0.12), torch.full_like(m, 2), m)
        hit_now = getattr(e, "hit_now", None)        # a registered strike ends the cut (blade stops at the target)
        hit = hit_now.any(1) if torch.is_tensor(hit_now) else torch.zeros_like(near)
        # the cut ends when the MEASURED waist + sword arm reach the cut pose (the PD-tracked joints lag the command by
        # ~0.1 s: ending on the command put 60-100% of the blade contacts in the recover phase, waist already turning
        # back), on a registered hit, or when the command is there and the waist has stopped
        qd = e.default_q[self.up_idx] + e.scale[self.up_idx] * cut
        q_now = e.qpos[:, e.qadr[self.up_idx]]
        sel = self.cut_joints
        reached = ((q_now - qd)[:, sel].abs() < c.cut_reach_rad).all(1)
        stalled = close_to(cut) & (e.qvel[:, e.vadr[12]].abs() < 0.5)
        end_cut = hit | reached | stalled if c.cut_end_meas > 0.5 else (close_to(cut) | hit)
        if c.obs_sync < 2:
            m = torch.where((m == 2) & end_cut, torch.full_like(m, 3), m)
            m = torch.where((m == 3) & close_to(guard), torch.zeros_like(m), m)
        self.sdwell = torch.where((m == 0) & close_to(guard), self.sdwell + e.dt, torch.zeros_like(self.sdwell))
        self.smode = m
        # staged wind-up: turn the torso away first (arm still in the raised guard), THEN bring the arm to its wind pose,
        # so the extended blade is never dragged across a target that is already in reach (no contact before the cut)
        wind_a = guard.clone()
        wind_a[:, 0] = wind[:, 0]
        torso_wound = ((cur[:, 0] - wind[:, 0]).abs() < 0.15) | (self.cfg.stage_wind < 0.5)
        wind_t = torch.where(torso_wound[:, None], wind, wind_a)
        # follow-through: during the cut the command runs PAST the cut pose (along wind -> cut), so it is still moving
        # while the PD-lagged blade arrives (the env counts a strike only while the arm command is changing)
        cut_cmd = cut + c.follow * (cut - wind)
        rec_t = guard
        if c.stage_recover:
            # staged recover: waist back to guard first with the arm held at the cut pose, then the arm (observable:
            # decided on the applied waist, like the staged wind-up)
            rec_a = cut.clone()
            rec_a[:, 0] = guard[:, 0]
            waist_back = (cur[:, 0] - guard[:, 0]).abs() < 0.15
            rec_t = torch.where(waist_back[:, None], guard, rec_a)
        up_t = torch.stack([guard, wind_t, cut_cmd, rec_t], 1)[torch.arange(n, device=self.dev), m]
        rate = torch.tensor([c.rate_guard, c.rate_wind, c.rate_cut, c.rate_recover], device=self.dev)[m]
        if c.high_h_rate > 0:
            rate = torch.where((m == 2) & (cls == 2) & (arc == 0), torch.full_like(rate, c.high_h_rate), rate)
        rate = rate[:, None].expand(n, W.UP_DIM).clone()
        rate[:, 1:] = torch.where((m == 2)[:, None], rate[:, 1:] * c.cut_arm_frac, rate[:, 1:])
        if c.rate_recover_waist > 0:
            rate[:, 0] = torch.where(m == 3, torch.full_like(rate[:, 0], c.rate_recover_waist), rate[:, 0])
        # ---- footwork: far -> go to the stand point (around the target, obstacle-aware), near -> hold guard distance,
        # lunge to cut distance during wind/cut, follow the target's motion
        mv = cmd.clone()
        mv[:, C_MODE] = 0.0
        mv[:, MOVE_FLANK] = 1.0
        mv[:, C_P0] = cmd[:, C_P1]
        mv[:, C_P1] = cmd[:, C_P0]
        mv[:, C_APPR] = 0.0
        mv[:, C_SIGN] = 1.0
        mv[:, C_DIST] = 0.0
        vel_far, face_far, _ = self.plan_move(mv, p, yaw)
        lunging = (m == 2) | ((m == 1) & (close_to(wind) | (c.lunge_after_wind < 0.5)))
        dstar = torch.where(lunging, d_cut, d_guard)     # lunge_after_wind: the arm is set at guard distance, THEN lunge
        u = dvec / distp.clamp(min=1e-3)[:, None]
        err = distp - dstar
        if c.smooth_near:
            # continuous radial speed: k*err, with the walker's ~0.4 m/s stepping floor ramped in by a smoothstep over
            # 0.15 m of error (no deadband jump); the target-velocity feed-forward is faded in, not gated
            ss = lambda x: (3 * x.clamp(0, 1) ** 2 - 2 * x.clamp(0, 1) ** 3)
            mag = torch.maximum((c.k_radial * err.abs()).clamp(max=0.5), c.vmin * ss(err.abs() / 0.15))
            vr = torch.sign(err) * mag
            tvn = tv.norm(dim=1, keepdim=True)
            v_near = u * vr[:, None] + tv * ss((tvn - 0.05) / 0.2)
            if c.back_v > 0:
                # radial component (incl. the target feed-forward of a target walking in): back off at most back_v, and
                # not at all with a fixture right behind the robot
                v_rad_c = (v_near * u).sum(1)
                lo = torch.full_like(v_rad_c, -c.back_v)
                if R_ is not None:
                    lo = torch.where(box_clearance(p - u * 0.45, R_) < c.back_clear, torch.zeros_like(lo), lo)
                v_near = v_near + u * (v_rad_c.clamp(min=lo) - v_rad_c)[:, None]
            if c.pig_axis > 0:
                # bearing from the target's velocity (observable in the command), faded in with its speed
                phi_r = torch.atan2(p[:, 1] - pred[:, 1], p[:, 0] - pred[:, 0])
                hv = torch.atan2(tv[:, 1], tv[:, 0])
                e_b = wrap(phi_r - (hv + math.pi))
                e_f = wrap(phi_r - hv)
                e_ax = torch.where(e_b.abs() <= e_f.abs(), e_b, e_f)
                wax = ss((tvn[:, 0] - 0.1) / 0.1) * (cls == 0).float()
                vt_ax = (-c.pig_axis * e_ax * distp).clamp(-0.3, 0.3) * wax
                v_near = v_near + torch.stack([-torch.sin(phi_r), torch.cos(phi_r)], 1) * vt_ax[:, None]
            if c.fx_clear > 0 and R_ is not None:
                # fixture-aware stance: side-step around the target (same distance) toward the side with more room
                phi = torch.atan2(p[:, 1] - pred[:, 1], p[:, 0] - pred[:, 0])
                dphi = torch.tensor([-0.35, 0.35], device=self.dev)
                cand = pred[:, None] + distp[:, None, None] * torch.stack([torch.cos(phi[:, None] + dphi), torch.sin(phi[:, None] + dphi)], -1)
                cl2 = box_clearance(cand, R_)
                side = torch.sign(cl2[:, 1] - cl2[:, 0])
                deficit = (c.fx_clear - clear_p).clamp(min=0)
                tdir = torch.stack([-torch.sin(phi), torch.cos(phi)], 1)
                v_near = v_near + tdir * (side * (2.0 * deficit).clamp(max=c.fx_side_v))[:, None]
            vn = v_near.norm(dim=1, keepdim=True)
            v_near = torch.where(vn > c.strike_vmax, v_near / vn.clamp(min=1e-6) * c.strike_vmax, v_near)
            # tilted: fade the stance velocity out (no lunge / chase while off balance)
            v_near = v_near * (1 - 0.7 * ss((tilt - c.tilt_ready) / 8.0))[:, None]
            v_near = guard_velocity(p, v_near, self._fixtures(), clear=c.obs_clear, push=c.obs_push)
            vn = v_near.norm(dim=1, keepdim=True)
            v_near = torch.where(vn > c.strike_vmax, v_near / vn.clamp(min=1e-6) * c.strike_vmax, v_near)
            # blend the far planner into the stance over near_blend metres (no switch at strike_near)
            w = ss((c.strike_near - distp) / c.near_blend)[:, None]
            vel = w * v_near + (1 - w) * vel_far
            fx = w[:, 0] * torch.cos(face_t) + (1 - w[:, 0]) * torch.cos(face_far)
            fy = w[:, 0] * torch.sin(face_t) + (1 - w[:, 0]) * torch.sin(face_far)
            face = torch.atan2(fy, fx)
        else:
            vr = (c.k_radial * err).clamp(-0.5, 0.5)
            vr = torch.where(err.abs() < 0.06, torch.zeros_like(vr), torch.where(vr.abs() < c.vmin, c.vmin * torch.sign(vr), vr))
            v_near = u * vr[:, None] + tv * (tv.norm(dim=1, keepdim=True) > 0.15).float()
            vn = v_near.norm(dim=1, keepdim=True)
            v_near = torch.where(vn > 0.6, v_near / vn * 0.6, v_near)
            v_near = torch.where((vn > 1e-3) & (vn < c.vmin), v_near / vn.clamp(min=1e-3) * c.vmin, v_near)
            vel = torch.where(near[:, None], self._safe_vel(p, v_near, self.obstacles()), vel_far)
            face = torch.where(near, face_t, face_far)
        self.strike_dbg = dict(mode=m, dist=dist, yerr=yerr, cls=cls, ready=ready, near=near, arc=arc, v_rad=v_rad,
                               distc=distc, d_cut=d_cut, tilt=tilt, clear=clear_p)
        return vel, face, up_t, rate

    # ----------------------------------------------------------------------------------------------- act
    @torch.no_grad()
    def act(self, env=None, mask=None, cmd=None):
        e = self.env
        cmd = self.read_cmd(e) if cmd is None else cmd
        p, yaw = self.root()
        vel, face, sword = self.plan_move(cmd, p, yaw)
        strike = (cmd[:, C_MODE].argmax(1) == STRIKE_TARGET) & sword
        up_t, rate = None, None
        if strike.any():
            vs, fs, ut, rt = self.plan_strike(cmd, p, yaw, sword)
            vel = torch.where(strike[:, None], vs, vel)
            face = torch.where(strike, fs, face)
            base_t = torch.where(sword[:, None], self.guard.expand(self.n, -1), self.rest.expand(self.n, -1))
            up_t = torch.where(strike[:, None], ut, base_t)
            base_r = torch.where(sword, torch.full_like(rt[:, 0], self.cfg.guard_rate), torch.full_like(rt[:, 0], self.cfg.arm_rate))
            rate = torch.where(strike[:, None], rt, base_r[:, None].expand_as(rt))
        nostrike = (cmd[:, C_MODE].argmax(1) == STRIKE_TARGET) & ~sword    # no sword in hand: cannot strike, stand
        vel = torch.where(nostrike[:, None], torch.zeros_like(vel), vel)
        self.smode = torch.where(strike, self.smode, torch.zeros_like(self.smode))   # the cycle restarts on entry
        fc = self.face_cmd(yaw, face, smooth=strike if self.cfg.smooth_near else None)
        up = self.upper(sword, tgt=up_t, rate=rate)
        hand = self.hands(sword)
        if self.cfg.squat_low > 0:
            want_sq = torch.zeros(self.n, device=self.dev)
            if self.strike_dbg:
                low_near = strike & (self.strike_dbg["cls"] == 0) & self.strike_dbg["near"]
                want_sq = torch.where(low_near, torch.full_like(want_sq, self.cfg.squat_low), want_sq)
            self.wks.squat = self.wks.squat + (want_sq - self.wks.squat).clamp(-self.cfg.squat_rate, self.cfg.squat_rate)
        a0 = self.wk.act(vel, fc, up, hand)
        a1 = self.wks.act(vel, fc, up, hand)
        a = torch.where(sword[:, None], a1, a0)
        # forward lean for low cuts (pig): extra waist pitch on top of the walker's own, ramped, only in wind / cut
        want = torch.zeros_like(self.lean)
        if self.strike_dbg and self.cfg.lean_low > 0:
            low_cut = strike & (self.strike_dbg["cls"] == 0) & ((self.smode == 1) | (self.smode == 2))
            want = torch.where(low_cut, torch.full_like(want, self.cfg.lean_low), want)
        if self.strike_dbg and self.cfg.over_lean != 0:
            ov = strike & (self.strike_dbg["arc"] == 2) & ((self.smode == 1) | (self.smode == 2))
            want = torch.where(ov, torch.full_like(want, self.cfg.over_lean), want)
        self.lean = self.lean + (want - self.lean).clamp(-self.cfg.lean_rate, self.cfg.lean_rate)
        a[:, self.j_wpitch] = a[:, self.j_wpitch] + self.lean / e.scale[self.j_wpitch]
        beta = torch.where(sword, torch.full_like(vel[:, 0], self.cfg.leg_beta_sword), torch.full_like(vel[:, 0], self.cfg.leg_beta))
        q = e.qpos[:, 3:7]
        tilt = torch.acos((1 - 2 * (q[:, 1].square() + q[:, 2].square())).clamp(-1, 1)) * 57.2958
        turn = ((wrap(face - yaw).abs() - 0.5 * self.cfg.beta_turn) / self.cfg.beta_turn).clamp(0, 1)
        turn = torch.maximum(turn, ((e.qvel[:, 5].abs() - 0.3) / 0.4).clamp(0, 1))
        beta = beta + (torch.clamp(self.cfg.beta_turn_max - beta, min=0.0)) * turn
        bal = ((tilt - self.cfg.beta_tilt) / self.cfg.beta_tilt).clamp(0, 1)
        beta = beta + (1 - beta) * bal
        ap = e.filter.body[:, self.leg_idx]
        a[:, self.leg_idx] = ap + beta[:, None] * (a[:, self.leg_idx] - ap)
        self.dbg.update(vel=vel, face=face)
        if mask is not None:
            a = torch.where(mask.to(self.dev)[:, None], a, torch.zeros_like(a))
        return a


def make_flank_teacher(env, **kw):
    return FlankTeacher(env, **kw)
