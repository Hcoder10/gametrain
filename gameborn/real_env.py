"""RealSystem1Env: one batched MuJoCo-Warp env for seven real-contact tasks with the G1 + Revo2 hands.

Physics: revo2.build_g1_revo2 + real_scene.workshop. `model.neq == 0`: no grasp is ever an equality constraint and no
item is carried by mocap. Items, the sword, the door and the chest lid move only through contact forces. The two
kinematic bodies are the log (it breaks: see below) and the sparring dummy (a moving target the env drives).

API (same shape as phys_survival.PhysSurvivalEnv):
    env = RealSystem1Env(n, device="cuda", ...)
    hist, priv = env.reset_all()                      # hist (n, history, obs_dim), priv (n, priv_dim)
    hist, priv, r, done, timed_out = env.step(action) # action (n, 41): 29 body + 12 hand commands
    env.pop_stats()                                   # {task: (success, fall), metric: (mean, max)}

Action: [0:29] body joints in spec.Robot action units (target = default_q + action_scale * a), [29:35] left hand,
[35:41] right hand, each hand [thumb_flex, thumb_rot, index, middle, ring, pinky] in -1 (open) .. +1 (closed).
Everything passes through safety.SafeActionFilter (rate limit: per-step act RMS <= 0.25 peak by construction; gate = episode-mean act_rms <= 0.08),
a velocity governor at the G1's joint speed limits, the motors' torque limits, and 0-20 ms of latency.

Success is judged from physical state only (see `_evaluate`). The one non-physical event: when accumulated impact on
the log (touch sensor; only real sword strikes count: rising-edge contact, re-armed 15 cm clear,
blade tip >= 2 m/s relative to the torso, peak force > CHOP_PEAK_N) reaches CHOP_BREAK_NS after >= CHOP_MIN_HITS strikes,
the log is teleported away and the `log_drop` item is teleported to where the log was ("breaking" it).
"""
from __future__ import annotations

import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from . import real_scene as rs
from . import revo2
from . import safety as sf
from .env import CONTACT_HEIGHT, quat_rotate_inverse, yaw_of
from .gpu import GpuSim
from .spec import FOOT_SITES
from .workstations import STATION_POS

TASK_NAMES = ("door", "chest", "craft", "furnace", "chop", "build", "sword")
T_DOOR, T_CHEST, T_CRAFT, T_FURNACE, T_CHOP, T_BUILD, T_SWORD = range(7)
NB, NH = 29, 12           # body actions, hand commands
ACT_DIM = NB + NH

# where the sword's grip centre sits in the right palm frame for a power grasp (found by settling, test_real_contact)
SWORD_GRIP_IN_PALM = (0.072, 0.030, 0.00175)   # Phase 4 palm-cradle grip (real_scene)
if rs.SWORD_GRIP_VERSION == "p3":
    SWORD_GRIP_IN_PALM = (0.036, 0.034, 0.0)
# right arm pose the sword starts in (a ready guard: palm vertical, blade upright in front, inside the action box)
SWORD_ARM = (("right_shoulder_pitch_joint", -0.45), ("right_elbow_joint", 0.4), ("right_wrist_roll_joint", 0.3))
# right-hand command (0..1) [thumb_flex, thumb_rot, index, middle, ring, pinky]: thumb opposed over the handle, fingers
# wrapped on it (Phase 4; Phase 2/3 was all 1.0 = every servo at its stall torque on a 32 mm grip)
SWORD_HOLD_CMD = (0.9, 1.0, 0.65, 0.75, 0.7, 0.7)
if rs.SWORD_GRIP_VERSION == "p3":
    SWORD_HOLD_CMD = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
CHOP_PEAK_N, CHOP_BREAK_NS, CHOP_MIN_HITS = 60.0, 2.5, 3
HIT_PEAK_N, HITS_TO_WIN = 25.0, 3
# Revo2 contact rating used for the hand-force penalty: per touch sensor [thumb, index, middle, ring, pinky, palm] x2.
HAND_RATED_N = (40.0, 40.0, 40.0, 40.0, 40.0, 120.0) * 2
STRIKE_SPEED, STRIKE_REARM, CONTACT_N = 2.0, 0.15, 5.0  # a strike: blade tip >= 2 m/s (rel. torso), re-armed 15 cm clear
STRIKE_SINK = -0.3  # ... and the root not dropping faster than this (m/s): no strikes while collapsing
STRIKE_HAND_SPEED = 0.8  # ... and the sword hand itself moving >= 0.8 m/s relative to the torso
STRIKE_CMD_RATE = 0.08  # ... and the right arm's applied action changing >= 0.08 units/step (>= ~1.8 rad/s shoulder)
REST_SPEED, REST_STEPS = 0.05, 10     # an item "rests" below 5 cm/s for 0.2 s
UPRIGHT_TILT = math.radians(25.0)    # "upright" for door/sword success
FALL_TILT, FALL_Z = math.radians(50.0), 0.40
# Collapse = a fall: the root more than COLLAPSE_DROP below its standing height for COLLAPSE_S (furnace: a deliberate
# squat may go to FURNACE_DROP if the hips stay above the knees), or any non-foot, non-hand robot geom (pelvis, legs,
# torso, arms) touching the floor / furniture / door / chest / log / dummy for BODY_CONTACT_S. Leaning on things,
# sitting, kneeling and crawling all end the episode as falls.
COLLAPSE_DROP, FURNACE_DROP, COLLAPSE_S, BODY_CONTACT_S = 0.18, 0.32, 0.3, 0.2
PARK_Z = -5.0  # where kinematic bodies of other tasks wait

# spawn (x, y, yaw) relative to each station, and the stand target (x, y) the walk command points at
_S = STATION_POS
SPAWN = {
    T_DOOR: (_S["door"][0] - 1.00, _S["door"][1] - 0.15, 0.0),
    T_CHEST: (_S["chest"][0] - 1.00, _S["chest"][1] - 0.15, 0.0),
    T_CRAFT: (_S["craft"][0] - 1.05, _S["craft"][1] - 0.15, 0.0),
    T_FURNACE: (_S["furnace"][0] + 1.35, _S["furnace"][1] + 0.10, math.pi),
    T_CHOP: (_S["chop"][0] - 1.20, _S["chop"][1], 0.0),
    T_BUILD: (_S["build"][0] - 1.00, _S["build"][1] - 0.25, 0.0),
    T_SWORD: (_S["sword"][0], _S["sword"][1], 0.0),
}
STAND = {
    T_DOOR: (_S["door"][0] - 0.48, _S["door"][1] - 0.15),
    T_CHEST: (_S["chest"][0] - 0.55, _S["chest"][1] - 0.15),
    T_CRAFT: (_S["craft"][0] - 0.62, _S["craft"][1] - 0.18),
    T_FURNACE: (_S["furnace"][0] + 0.85, _S["furnace"][1] + 0.12),
    T_CHOP: (_S["chop"][0] - 0.90, _S["chop"][1]),  # room for an overhead wind-up of the 0.75 m sword
    T_BUILD: (_S["build"][0] - 0.55, _S["build"][1] - 0.25),
    T_SWORD: (_S["sword"][0], _S["sword"][1]),
}
DOOR_EXIT = (_S["door"][0] + 0.90, _S["door"][1], 0.80)


# ---------------------------------------------------------------------------------------------------- quaternions
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = q[..., :1], q[..., 1:]
    return v * (2 * w**2 - 1) + 2 * w * torch.cross(u, v, dim=-1) + 2 * u * (u * v).sum(-1, keepdim=True)


# ---------------------------------------------------------------------------------------------------- sword settle
SWORD_GRIP_CANDIDATES = tuple((x, 0.030, z) for x in (0.072, 0.070, 0.074) for z in (0.00175, 0.0025))
if rs.SWORD_GRIP_VERSION == "p3":
    SWORD_GRIP_CANDIDATES = tuple((x, y, 0.0) for x in (0.036, 0.040, 0.032, 0.044) for y in (0.034, 0.038))


def settle_sword_grip(robot: revo2.Revo2Robot, seconds: float = 1.0, candidates=None) -> dict:
    """Settle the sword grasp at each candidate grip position (palm frame) and keep the one that drifts least once
    released. Contact-rich settling is chaotic: one placement can seat the guard on the fingers while a neighbour 4 mm
    away lets it slip, so several are tried (once, at env construction, < 2 s of CPU)."""
    best = None
    for g in (candidates or (SWORD_GRIP_IN_PALM,) + SWORD_GRIP_CANDIDATES):
        st = _settle_sword_grip(robot, seconds, g)
        if best is None or st["drift"] < best["drift"]:
            best = st
        if best["drift"] < 0.01:
            break
    return best


def _settle_sword_grip(robot: revo2.Revo2Robot, seconds: float, grip) -> dict:
    """Close the right hand around the sword's grip on the CPU and return the resulting state, relative to the robot's
    root, for resets that start with the sword in hand. The robot's body is pinned (kinematically) while the hand
    settles; the sword is pinned only while the fingers close (first 1 s), then held by contact alone.

    Phase 4 fix: the robot is pinned by resetting its qpos/qvel every step. Inside each step it sags a little and the
    reset jumps it back, while the sword kept that motion: the grip used to "creep" ~0.1 m/s relative to the hand (an
    artifact of the pin) until the crossguard wedged on the index finger (150-340 N squeeze). The sword now co-moves
    with the palm through the reset (its pose and velocity are kept relative to the palm), so only the grasp holds it."""
    m = robot.model
    d = mujoco.MjData(m)
    d.qpos[:] = robot.init_qpos
    q_arm = robot.default_q.copy()
    for jn, v in SWORD_ARM:
        q_arm[robot.joint_names.index(jn)] = v
    d.qpos[robot.qadr] = q_arm
    d.ctrl[:NB] = q_arm
    # the thumb starts already swung out (opposed): sweeping it in from beside the palm would hit the crossguard
    d.qpos[robot.hand_qadr[11 + revo2.JOINT_ORDER.index("thumb_rot")]] = revo2.JOINTS["thumb_rot"][1] * SWORD_HOLD_CMD[1]
    mujoco.mj_forward(m, d)
    palm = int(robot.palm_body[1])
    sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword")
    sq, sv = int(m.jnt_qposadr[m.body_jntadr[sb]]), int(m.jnt_dofadr[m.body_jntadr[sb]])
    R = d.xmat[palm].reshape(3, 3)
    Rs = R @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])  # blade along the palm's +z, edges along the fingers
    qs = np.zeros(4)
    mujoco.mju_mat2Quat(qs, Rs.flatten())
    d.qpos[sq:sq + 3] = d.xpos[palm] + R @ np.array(grip)
    d.qpos[sq + 3:sq + 7] = qs
    pin = d.qpos.copy()
    free = m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_bodyid[0] == 1  # floating base (not a fixed stand)
    rq = np.r_[np.arange(7), robot.qadr] if free else np.asarray(robot.qadr)
    rv = np.r_[np.arange(6), robot.vadr] if free else np.asarray(robot.vadr)
    cmd = np.zeros(12)
    dt = m.opt.timestep
    close_steps, n = 200, 200 + int(seconds / dt)
    p0, R0 = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()      # the pinned palm pose
    for i in range(n):
        t = i * dt  # fingers wrap first (0.1-0.5 s), then the opposed thumb clamps (0.5-0.8 s)
        ff, tf = min(1.0, max(0.0, (t - 0.1) / 0.4)), min(1.0, max(0.0, (t - 0.5) / 0.3))
        cmd[6:] = [SWORD_HOLD_CMD[0] * tf, SWORD_HOLD_CMD[1]] + [c * ff for c in SWORD_HOLD_CMD[2:]]
        d.ctrl[robot.hand_act] = revo2.command_targets(cmd)
        if i >= close_steps and rs.SWORD_GRIP_VERSION != "p3":
            # co-move the sword with the palm through the pin reset (kinematic bookkeeping of the settle stand only)
            mujoco.mj_kinematics(m, d)
            p1, R1 = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()
            dR = R0 @ R1.T
            vpalm = (p1 - p0) / dt
            d.qpos[sq:sq + 3] = p0 + dR @ (d.qpos[sq:sq + 3] - p1)
            qd, qn = np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(qd, dR.flatten())
            mujoco.mju_mulQuat(qn, qd, d.qpos[sq + 3:sq + 7].copy())
            d.qpos[sq + 3:sq + 7] = qn
            d.qvel[sv:sv + 3] = dR @ (d.qvel[sv:sv + 3] - vpalm)
        d.qpos[rq], d.qvel[rv] = pin[rq], 0.0
        if i < close_steps:
            d.qpos[sq:sq + 7], d.qvel[sv:sv + 6] = pin[sq:sq + 7], 0.0
        mujoco.mj_step(m, d)
    if rs.SWORD_GRIP_VERSION != "p3":
        d.qpos[rq], d.qvel[rv] = pin[rq], 0.0
    mujoco.mj_forward(m, d)
    rel = R.T @ (d.xpos[sb] - d.xpos[palm])
    drift = float(np.linalg.norm(rel - np.array(grip)))
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    root_p, root_q = d.xpos[pel].copy(), d.xquat[pel].copy()
    Rr = np.zeros(9)
    mujoco.mju_quat2Mat(Rr, root_q)
    Rr = Rr.reshape(3, 3)
    qinv = np.zeros(4)
    mujoco.mju_negQuat(qinv, root_q)
    qrel = np.zeros(4)
    mujoco.mju_mulQuat(qrel, qinv, d.qpos[sq + 3:sq + 7])
    return dict(arm_q=q_arm, hand_q=d.qpos[robot.hand_qadr[11:]].copy(), pos=Rr.T @ (d.qpos[sq:sq + 3] - root_p), quat=qrel,
                cmd=np.array(SWORD_HOLD_CMD), drift=drift, rel=rel, grip=np.array(grip), touch=d.sensordata[robot.touch_adr[6:]].copy())


# ---------------------------------------------------------------------------------------------------- reward
def default_reward(env: "RealSystem1Env", c: dict) -> torch.Tensor:
    """Simple, documented default. Override with env.reward_fn = f(env, ctx) -> (n,) tensor.
    ctx keys: phi (task progress 0..1), dphi, reach (0..1, active hand near the current object), dreach,
    success (sticky bool), success_event (bool, this step), fell (bool), upright (cos tilt), tilt (rad),
    foot_slip (m/s, planted feet), act_rate (rms action change), jerk (rms 2nd difference), torque_frac (peak |tau|/limit),
    touch (n, 12) N, task (n,), knee_contact (bool), sword_held (bool), hand_force_excess (N of touch above
    HAND_RATED_N: 40 N per finger/thumb sensor, 120 N palm), collapse (root below the collapse floor this step),
    body_contact (a non-foot/hand robot geom touches floor/furniture this step), dt. Either one sustained (0.3 / 0.2 s)
    ends the episode as a fall (fell)."""
    dt = c["dt"]
    r = 6.0 * c["dphi"] + 1.5 * c["dreach"] + 10.0 * c["success_event"].float()
    r = r + dt * (0.4 * c["upright"].clamp(min=0) + 0.2)
    r = r - dt * (2.0 * c["foot_slip"].square() + 0.5 * c["torque_frac"].square() + 0.5 * c["knee_contact"].float())
    r = r - 5.0 * c["fell"].float()
    r = r - dt * 0.02 * c["hand_force_excess"]  # e.g. a 1000 N jam costs 0.4 per step
    return r


class RealSystem1Env:
    def __init__(self, n: int, device: str = "cuda", real_g1_pd: bool = False, history: int = 4, episode_s: float = 12.0, seed: int = 0,
                 tasks: tuple[int, ...] | None = None, dr: bool = True, obs_noise: bool = True,
                 safety: sf.SafetyConfig = sf.SafetyConfig(), noise: sf.NoiseConfig = sf.NoiseConfig(),
                 drc: sf.DRConfig = sf.DRConfig(), sword_in_hand: float = 1.0, push: float = 0.0, reward_fn=None,
                 nconmax: int = 160, njmax: int = 900, robot: revo2.Revo2Robot | None = None):
        self.robot = robot or revo2.build_g1_revo2(add=(rs.workshop(),), real_g1_pd=real_g1_pd)
        r, m = self.robot, self.robot.model
        assert m.neq == 0
        self.n, self.dev = n, torch.device(device)
        self.history, self.dr, self.obs_noise = history, dr, obs_noise
        self.safety_cfg, self.noise, self.drc = safety, noise, drc
        self.sword_in_hand, self.push = sword_in_hand, push
        self.reward_fn = reward_fn or default_reward
        self.dt = float(r.physics.control_dt)
        self.decim = int(r.physics.decimation)
        self.max_steps = int(episode_s / self.dt)
        self.task_pool = torch.tensor(tasks if tasks is not None else range(7), dtype=torch.long, device=self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        f = dict(device=self.dev, dtype=torch.float32)
        self.f = f

        self.sim = GpuSim(r.robot, n, device, nconmax=nconmax, njmax=njmax, capture=False, per_world=dr)
        sm, sd = self.sim.m, self.sim.d
        # one physics sub-step as a CUDA graph (launched decimation times per control step, so latency can switch
        # the motor targets between sub-steps). Same stream discipline as gpu.GpuSim.
        self._graph = None
        if self.dev.type == "cuda":
            keep = [a.clone() for a in (self.sim.qpos, self.sim.qvel, self.sim.ctrl)]
            t0 = wp.to_torch(sd.time).clone()
            with wp.ScopedDevice(device):
                with wp.ScopedCapture(device) as cap:
                    mjw.step(sm, sd)
            self._graph = cap.graph
            for a, k in zip((self.sim.qpos, self.sim.qvel, self.sim.ctrl), keep):
                a.copy_(k)
            wp.to_torch(sd.time).copy_(t0)

        # views
        self.qpos, self.qvel, self.ctrl = self.sim.qpos, self.sim.qvel, self.sim.ctrl
        self.xpos, self.xquat = wp.to_torch(sd.xpos), wp.to_torch(sd.xquat)
        self.site = wp.to_torch(sd.site_xpos)
        self.sens = wp.to_torch(sd.sensordata)
        self.mocap_pos, self.mocap_quat = wp.to_torch(sd.mocap_pos), wp.to_torch(sd.mocap_quat)
        self.act_force = wp.to_torch(sd.actuator_force)
        self.warm = wp.to_torch(sd.qacc_warmstart)
        self.con_geom = wp.to_torch(sd.contact.geom)       # (naconmax, 2)
        self.con_world = wp.to_torch(sd.contact.worldid)   # (naconmax,)
        self.nacon = wp.to_torch(sd.nacon)                 # (1,)

        # indices
        nm2 = lambda t, s: mujoco.mj_name2id(m, t, s)
        J, BODY, SITE, SENS = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_SENSOR
        L = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=self.dev)
        self.qadr, self.vadr, self.default_q = self.sim.qadr, self.sim.vadr, self.sim.default_q
        self.scale, self.lo, self.hi = self.sim.scale, self.sim.lo, self.sim.hi
        self.hand_act, self.hand_qadr, self.hand_vadr = L(r.hand_act), L(r.hand_qadr), L(r.hand_vadr)
        self.touch_adr = L(r.touch_adr)
        self.grasp_site, self.tip_site = L(r.grasp_site), L(r.tip_site)
        self.Mh = torch.tensor(revo2.command_matrix(), **f)  # (22, 12)
        self.hand_closed = self.Mh.sum(1)                      # (22,) closed angle of each hand joint
        self.hand_rated = torch.tensor(HAND_RATED_N, **f)
        self.Mh_sel = (self.Mh > 0).float()                    # which command drives each hand joint
        self.hand_onset = torch.tensor(revo2.command_onsets(), **f)
        self.vmax = torch.tensor(sf.velocity_limits(r.joint_names), **f)
        self.tau_max = torch.tensor(m.actuator_forcerange[:NB, 1], **f)
        self.items = rs.ITEM_NAMES + ("sword",)
        self.item_body = L([nm2(BODY, i) for i in self.items])
        self.item_qadr = [int(m.jnt_qposadr[nm2(J, f"{i}_free")]) for i in self.items]
        self.item_vadr = [int(m.jnt_dofadr[nm2(J, f"{i}_free")]) for i in self.items]
        self.I = {k: i for i, k in enumerate(self.items)}
        self.door_q = int(m.jnt_qposadr[nm2(J, "door_hinge")])
        self.lid_q = int(m.jnt_qposadr[nm2(J, "chest_hinge")])
        self.door_v = int(m.jnt_dofadr[nm2(J, "door_hinge")])
        self.lid_v = int(m.jnt_dofadr[nm2(J, "chest_hinge")])
        self.log_mocap = int(m.body_mocapid[nm2(BODY, "log")])
        self.dummy_mocap = int(m.body_mocapid[nm2(BODY, "dummy")])
        self.log_home = torch.tensor(m.body_pos[nm2(BODY, "log")], **f)
        self.dummy_home = torch.tensor(m.body_pos[nm2(BODY, "dummy")], **f)
        self.log_touch = int(m.sensor_adr[nm2(SENS, "log_touch")])
        self.dummy_touch = int(m.sensor_adr[nm2(SENS, "dummy_touch")])
        self.s_door_bar, self.s_chest_lip = nm2(SITE, "door_bar_site"), nm2(SITE, "chest_lip_site")
        self.s_sword_tip, self.s_sword_grip = nm2(SITE, "sword_tip"), nm2(SITE, "sword_grip_site")
        self.torso = nm2(BODY, "torso_link")
        self.knees = L([nm2(BODY, "left_knee_link"), nm2(BODY, "right_knee_link")])
        self.feet = L([nm2(SITE, s) for s in FOOT_SITES])
        self.init_qpos = torch.tensor(r.init_qpos, **f)
        # contact masks for the body-contact rule
        root_id = m.body_rootid[nm2(BODY, "pelvis")]
        gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
        on_robot = m.body_rootid[m.geom_bodyid] == root_id
        is_hand = (m.geom_contype & revo2.BIT_HAND) > 0
        robot_body = on_robot & ~is_hand & np.array(["_foot" not in g for g in gname]) & ((m.geom_contype | m.geom_conaffinity) > 0)
        item_bodies = set(int(b) for b in r.model.jnt_bodyid[r.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]) - {int(root_id)}
        env_geom = ~on_robot & np.array([int(m.geom_bodyid[g]) not in item_bodies for g in range(m.ngeom)]) & ((m.geom_contype | m.geom_conaffinity) > 0)
        self.g_robot_body = torch.tensor(robot_body, device=self.dev)
        self.g_env = torch.tensor(env_geom, device=self.dev)
        self.stand_z = float(r.init_qpos[2])
        self.hips = L([nm2(BODY, "left_hip_pitch_link"), nm2(BODY, "right_hip_pitch_link")])
        d0 = mujoco.MjData(m)
        d0.qpos[:] = r.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.feet[0]), 2])
        self.ctrl0 = torch.zeros(m.nu, **f)
        self.ctrl0[:NB] = self.default_q

        # sword-in-hand reset state (CPU settle, once)
        sw = settle_sword_grip(r)
        self.sword_settle = sw
        self.sw_hand_q = torch.tensor(sw["hand_q"], **f)
        self.sw_pos, self.sw_quat = torch.tensor(sw["pos"], **f), torch.tensor(sw["quat"], **f)
        self.sw_cmd = torch.tensor(sw["cmd"], **f)
        self.sw_arm_q = torch.tensor(sw["arm_q"], **f)
        self.sw_arm_a = (self.sw_arm_q - self.default_q) / self.scale

        # geometry constants
        lo, hi = rs.chest_volume()
        self.chest_lo, self.chest_hi = torch.tensor(lo, **f), torch.tensor(hi, **f)
        self.fire_lo, self.fire_hi = (torch.tensor(a, **f) for a in rs.furnace_volume("fuel"))
        self.hearth_lo, self.hearth_hi = (torch.tensor(a, **f) for a in rs.furnace_volume("ore"))
        self.cells = torch.tensor(np.stack([rs.craft_cell(i, j) for i in range(3) for j in range(3)]), **f)
        self.half = {k: torch.tensor(v[0], **f) for k, v in rs.ITEMS.items()}
        cx, cy, _ = STATION_POS["chest"]
        self.chest_center = torch.tensor([cx, cy, 0.10], **f)
        self.lip_open = torch.tensor([cx + rs.CHEST_D / 2 - 0.09, cy, rs.CHEST_H + 0.52], **f)
        px, py, _ = STATION_POS["build"]
        self.pad = torch.tensor([px, py, float(rs.ITEMS["block"][0][2])], **f)
        self.door_exit = torch.tensor(DOOR_EXIT, **f)
        self.spawn = torch.tensor([SPAWN[t] for t in range(7)], **f)
        self.stand = torch.tensor([STAND[t] for t in range(7)], **f)
        self.sword_station = torch.tensor(STATION_POS["sword"][:2], **f)
        cx, cy, _ = STATION_POS["chest"]
        self.coal_on_tray = torch.tensor([cx - 0.15, cy - rs.CHEST_W / 2 - 0.20, 0.50 + 0.028], **f)

        # safety, DR
        # per-joint action box = the joint range (targets are clipped to it anyway); the rate limits bound act_rms
        clip = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale
        self.filter = sf.SafeActionFilter(safety, n, NB, NH, self.dev, clip=clip)
        self.lat_sub = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.fric_s = torch.ones(n, **f)
        self.mass_s = torch.ones(n, **f)
        self.str_s = torch.ones(n, **f)
        if dr:
            self.fric0 = self.sim.friction[0].clone()
            self.mass0 = self.sim.body_mass[0, self.item_body].clone()
            self.inertia0 = self.sim.body_inertia[0, self.item_body].clone()
            self.ipos0 = self.sim.body_ipos[0, self.item_body].clone()  # nominal, not a view (world 0 gets randomised too)

        # episode state
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=self.dev)
        self.task = z(n, dt=torch.long)
        self.steps = z(n, dt=torch.long)
        self.cell_a, self.cell_b = z(n, dt=torch.long), z(n, dt=torch.long)
        self.success = z(n, dt=torch.bool)
        self.rest = z(n, 2, dt=torch.long)
        self.phi_prev, self.reach_prev = z(n), z(n)
        self.log_damage, self.log_hits, self.log_cd = z(n), z(n, dt=torch.long), z(n, dt=torch.long)
        self.log_broken = z(n, dt=torch.bool)
        self.hits = z(n, dt=torch.long)
        self.low_steps, self.contact_steps = z(n, dt=torch.long), z(n, dt=torch.long)
        self.last_tip, self.last_mid, self.last_spd = z(n, 3), z(n, 3), z(n)
        self.last_hand, self.last_hspd, self.last_arm_rate = z(n, 3), z(n), z(n)
        self.rarm = torch.tensor([i for i, j in enumerate(self.robot.joint_names) if j.startswith("right_") and
                                  ("shoulder" in j or "elbow" in j or "wrist" in j)] + [12], device=self.dev)  # + waist yaw
        self.log_touching, self.dmy_touching = z(n, dt=torch.bool), z(n, dt=torch.bool)
        self.log_armed, self.dmy_armed = torch.ones(n, dtype=torch.bool, device=self.dev), torch.ones(n, dtype=torch.bool, device=self.dev)
        self.opp_ang, self.opp_dir = z(n), torch.ones(n, **f)
        self.next_push = z(n, dt=torch.long)
        self.prev_ctrl = self.ctrl0.repeat(n, 1)
        self.a1, self.a2 = z(n, NB), z(n, NB)  # applied body actions at t-1, t-2
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.foot_xy = z(n, 2, 2)
        self.ep_ret, self.ep_len = z(n), z(n, dt=torch.long)
        self.by_task_ok = {t: [] for t in TASK_NAMES}
        self.by_task_fall = {t: [] for t in TASK_NAMES}
        self._m = {}  # metric accumulators
        self.terms: dict[str, float] = {}
        self.last_touch = z(n, 12)

        self.obs_dim = None
        o, _ = self._first_obs()
        self.obs_dim = o.shape[1]
        self.priv_dim = self.obs_dim + 10
        self.act_dim = ACT_DIM
        self.hist = z(n, history, self.obs_dim)

    # ------------------------------------------------------------------------------------------------ helpers
    def _rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(shape, device=self.dev, generator=self.gen)

    def _launch(self):
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            with wp.ScopedDevice(self.sim.device):
                mjw.step(self.sim.m, self.sim.d)

    def _hand_targets(self, cmd: torch.Tensor) -> torch.Tensor:
        """(k, 12) hand commands 0..1 -> (k, 22) servo targets (torch twin of revo2.command_targets)."""
        c = cmd.clamp(0, 1) @ self.Mh_sel.T
        return self.hand_closed * ((c - self.hand_onset) / (1 - self.hand_onset)).clamp(0, 1)

    def _kinematics(self):
        with wp.ScopedDevice(self.sim.device):
            mjw.kinematics(self.sim.m, self.sim.d)

    def item_pos(self, name: str) -> torch.Tensor:
        a = self.item_qadr[self.I[name]]
        return self.qpos[:, a:a + 3]

    def item_vel(self, name: str) -> torch.Tensor:
        a = self.item_vadr[self.I[name]]
        return self.qvel[:, a:a + 3]

    def _first_obs(self):
        self._reset(torch.arange(self.n, device=self.dev))
        self._kinematics()
        return self._observe()

    # ------------------------------------------------------------------------------------------------ reset
    def reset_all(self):
        ids = torch.arange(self.n, device=self.dev)
        self._reset(ids)
        self._kinematics()
        o, s = self._observe()
        self.hist[:] = o[:, None]
        return self.hist.clone(), self._priv(o, s)

    def _reset(self, ids: torch.Tensor):
        k = len(ids)
        if k == 0:
            return
        f = self.f
        tasks = self.task_pool[torch.randint(0, len(self.task_pool), (k,), generator=self.gen, device=self.dev)]
        self.task[ids] = tasks
        self.log_touching[ids], self.dmy_touching[ids] = False, False
        self.log_armed[ids], self.dmy_armed[ids] = True, True
        self.last_spd[ids] = 0.0
        self.last_hspd[ids] = 0.0
        self.last_arm_rate[ids] = 0.0
        for buf in (self.steps, self.rest, self.log_hits, self.log_cd, self.hits, self.ep_len, self.low_steps, self.contact_steps):
            buf[ids] = 0
        for buf in (self.phi_prev, self.reach_prev, self.log_damage, self.ep_ret, self.last_touch, self.a1, self.a2):
            buf[ids] = 0.0
        self.success[ids] = False
        self.log_broken[ids] = False
        self.fresh[ids] = True
        sa = torch.randint(3, 9, (k,), generator=self.gen, device=self.dev)
        sb = 3 + ((sa - 3 + torch.randint(1, 6, (k,), generator=self.gen, device=self.dev)) % 6)
        self.cell_a[ids], self.cell_b[ids] = sa, sb

        q = self.init_qpos.unsqueeze(0).repeat(k, 1)
        sp = self.spawn[tasks]
        yaw = sp[:, 2] + self._rand(k, lo=-0.15, hi=0.15)
        q[:, 0] = sp[:, 0] + self._rand(k, lo=-0.08, hi=0.08)
        q[:, 1] = sp[:, 1] + self._rand(k, lo=-0.08, hi=0.08)
        q[:, 3], q[:, 4], q[:, 5], q[:, 6] = torch.cos(yaw / 2), 0.0, 0.0, torch.sin(yaw / 2)
        q[:, self.door_q] = 0.0
        q[:, self.lid_q] = 0.0
        # chest task: the item to store (coal) waits on the tray beside the chest
        ch = tasks == T_CHEST
        a = self.item_qadr[self.I["coal"]]
        q[ch, a:a + 3] = self.coal_on_tray
        hand_state = torch.zeros(k, NH, **f)
        # sword and chop: start with the sword already closed in the right hand (an initial state; contact holds it after)
        sw = ((tasks == T_SWORD) | (tasks == T_CHOP)) & (self._rand(k) < self.sword_in_hand)
        if sw.any():
            root_q = q[sw, 3:7]
            a = self.item_qadr[self.I["sword"]]
            q[sw, a:a + 3] = q[sw, 0:3] + quat_rotate(root_q, self.sw_pos.expand(int(sw.sum()), 3))
            q[sw, a + 3:a + 7] = quat_mul(root_q, self.sw_quat.expand(int(sw.sum()), 4))
            q[sw.nonzero().squeeze(-1)[:, None], self.hand_qadr[11:][None]] = self.sw_hand_q
            q[sw.nonzero().squeeze(-1)[:, None], self.qadr[None]] = self.sw_arm_q
            hand_state[sw, 6:] = self.sw_cmd
        self.qpos[ids] = q
        self.qvel[ids] = 0.0
        self.warm[ids] = 0.0
        self.mocap_pos[ids, self.log_mocap] = self.log_home
        self.mocap_pos[ids, self.log_mocap, 2] = torch.where(tasks == T_CHOP, self.log_home[2], torch.full_like(yaw, PARK_Z))
        self.opp_ang[ids] = self._rand(k, lo=-0.6, hi=0.6)
        self.opp_dir[ids] = torch.where(self._rand(k) < 0.5, -1.0, 1.0)
        self.mocap_pos[ids, self.dummy_mocap] = self.dummy_home
        self.mocap_pos[ids, self.dummy_mocap, 2] = torch.where(tasks == T_SWORD, 0.0, PARK_Z)
        body_state = torch.zeros(k, NB, **f)
        body_state[sw] = self.sw_arm_a  # the filter holds the guard pose it starts in
        self.filter.reset(ids, body_state, hand_state)
        c = self.ctrl0.repeat(k, 1)
        c[:, :NB] = self.default_q + self.scale * body_state
        c[:, self.hand_act] = self._hand_targets(hand_state)
        self.ctrl[ids] = c
        self.prev_ctrl[ids] = c
        lat = self._rand(k, lo=self.safety_cfg.latency_s[0], hi=self.safety_cfg.latency_s[1])
        self.lat_sub[ids] = (lat / float(self.robot.physics.timestep)).round().long().clamp(0, self.decim)
        self.next_push[ids] = (self._rand(k, lo=self.drc.push_interval_s[0], hi=self.drc.push_interval_s[1]) / self.dt).long()
        if self.dr:
            self._randomise(ids)

    def _randomise(self, ids):
        k, d = len(ids), self.drc
        fr = sf.uniform(d.friction, k, self.dev, self.gen)
        ms = sf.uniform(d.item_mass, k, self.dev, self.gen)
        st = sf.uniform(d.strength, k, self.dev, self.gen)
        self.fric_s[ids], self.mass_s[ids], self.str_s[ids] = fr, ms, st
        self.sim.friction[ids, :, 0] = self.fric0[None, :, 0] * fr[:, None]
        g0, b0 = self.sim.gain0, self.sim.bias0
        self.sim.gain[ids, :, 0] = g0[None, :, 0] * st[:, None]
        self.sim.bias[ids, :, 1] = b0[None, :, 1] * st[:, None]
        self.sim.bias[ids, :, 2] = b0[None, :, 2] * st[:, None]
        for j, b in enumerate(self.item_body.tolist()):
            self.sim.set_body(ids, b, self.mass0[j] * ms, self.ipos0[j].expand(k, 3).clone(),
                              self.inertia0[j][None] * ms[:, None])

    # ------------------------------------------------------------------------------------------------ targets
    def _targets(self):
        """World positions of each task's two (object, goal) slots, stand target and facing."""
        n, ar = self.n, torch.arange(self.n, device=self.dev)
        site = self.site
        dummy = self.mocap_pos[:, self.dummy_mocap]
        torso_pt = dummy + torch.tensor([0.0, 0.0, 1.0], **self.f)
        log = self.mocap_pos[:, self.log_mocap]
        rgrasp = site[:, self.grasp_site[1]]
        cell_a = self.cells[self.cell_a] + torch.tensor([0, 0, float(rs.ITEMS["plank_a"][0][2])], **self.f)
        cell_b = self.cells[self.cell_b] + torch.tensor([0, 0, float(rs.ITEMS["plank_b"][0][2])], **self.f)
        fire = 0.5 * (self.fire_lo + self.fire_hi)
        hearth = 0.5 * (self.hearth_lo + self.hearth_hi)
        E = lambda v: v.expand(n, 3)
        P = self.item_pos
        o1 = torch.stack([site[:, self.s_door_bar], site[:, self.s_chest_lip], P("plank_a"), P("coal"), log, P("block"), torso_pt], 1)
        g1 = torch.stack([E(self.door_exit), E(self.lip_open), cell_a, E(fire), log, E(self.pad), torso_pt], 1)
        o2 = torch.stack([site[:, self.s_door_bar], P("coal"), P("plank_b"), P("ore"), P("log_drop"), P("block"), site[:, self.s_sword_grip]], 1)
        g2 = torch.stack([E(self.door_exit), E(self.chest_center), cell_b, E(hearth), P("log_drop"), E(self.pad), rgrasp], 1)
        t = self.task
        stand = self.stand[t].clone()
        door_open = self.qpos[:, self.door_q] > 1.0
        stand[door_open & (t == T_DOOR)] = self.door_exit[:2]
        root = self.qpos[:, :2]
        to_o = dummy[:, :2] - root
        dist = to_o.norm(dim=1, keepdim=True).clamp(min=1e-3)
        sw_stand = dummy[:, :2] - to_o / dist * 0.9
        stand = torch.where((t == T_SWORD)[:, None], sw_stand, stand)
        d_st = stand - root
        face = torch.atan2(d_st[:, 1], d_st[:, 0])
        face = torch.where(d_st.norm(dim=1) < 0.25, self.spawn[t, 2], face)
        face = torch.where(t == T_SWORD, torch.atan2(to_o[:, 1], to_o[:, 0]), face)
        return o1[ar, t], g1[ar, t], o2[ar, t], g2[ar, t], stand, face

    # ------------------------------------------------------------------------------------------------ observe
    def _observe(self):
        n, f, nz = self.n, self.f, self.noise
        quat = self.qpos[:, 3:7]
        R = lambda v: quat_rotate_inverse(quat, v)
        root = self.qpos[:, 0:3]
        g = torch.tensor([0.0, 0.0, -1.0], **f).expand(n, 3)
        s = dict(pos=root, quat=quat, lin=R(self.qvel[:, 0:3]), ang=self.qvel[:, 3:6], grav=R(g),
                 jq=self.qpos[:, self.qadr] - self.default_q, jv=self.qvel[:, self.vadr], z=root[:, 2], yaw=yaw_of(quat))
        o1, g1, o2, g2, stand, face = self._targets()
        noisy = self.obs_noise
        gen = self.gen
        N = (lambda x, sd: sf.add_noise(x, sd, gen)) if noisy else (lambda x, sd: x)
        ang, grav = N(s["ang"], nz.ang_vel), N(s["grav"], nz.gravity)
        jq, jv = N(s["jq"], nz.joint_pos), N(s["jv"], nz.joint_vel)
        hq = N(self.qpos[:, self.hand_qadr], nz.joint_pos) / self.hand_closed
        touch = self.sens[:, self.touch_adr]
        if noisy:
            touch = (touch * (1 + 0.05 * torch.randn(touch.shape, device=self.dev, generator=gen))
                     + nz.touch * torch.randn(touch.shape, device=self.dev, generator=gen)).clamp(min=0)
        touch_o = touch / (touch + 10.0)
        t_oh = torch.nn.functional.one_hot(self.task, 7).float()
        d_st = stand - root[:, :2]
        d_b = R(torch.cat([d_st, torch.zeros(n, 1, **f)], 1))[:, :2].clamp(-3, 3)
        yaw_err = torch.atan2(torch.sin(face - s["yaw"]), torch.cos(face - s["yaw"]))
        cmd = torch.cat([d_b, torch.sin(yaw_err)[:, None], torch.cos(yaw_err)[:, None]], 1)
        grasp = self.site[:, self.grasp_site]  # (n, 2, 3)
        slots = []
        for ob, go in ((o1, g1), (o2, g2)):
            ob, go = N(ob, nz.object_pos), N(go, nz.object_pos)
            slots += [R(ob - root), R(go - root), R(ob - go), R(ob - grasp[:, 0]), R(ob - grasp[:, 1])]
        slot = torch.cat(slots, 1).clamp(-3, 3)
        sw_grip, sw_tip = self.site[:, self.s_sword_grip], self.site[:, self.s_sword_tip]
        blade = sw_tip - sw_grip
        blade = blade / blade.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sword = torch.cat([R(sw_grip - grasp[:, 1]), R(blade), R(sw_tip - root)], 1).clamp(-3, 3)
        dummy = self.mocap_pos[:, self.dummy_mocap] + torch.tensor([0, 0, 1.0], **f)
        opp = R(dummy - root).clamp(-4, 4)
        mech = torch.stack([self.qpos[:, self.door_q] / 1.5, self.qpos[:, self.lid_q] / 1.5,
                            (self.log_damage / CHOP_BREAK_NS).clamp(max=1.0), self.phi_prev], 1)
        last = torch.cat([self.filter.body, self.filter.hand * 2 - 1], 1)
        o = torch.cat([ang * 0.25, grav, jq, jv * 0.05, last, hq, t_oh, cmd, slot, sword, opp, mech, touch_o], 1)
        self.obs_slices = dict(ang=(0, 3), grav=(3, 6), jq=(6, 35), jv=(35, 64), last_action=(64, 105),
                               hand_q=(105, 127), task=(127, 134), walk_cmd=(134, 138), slots=(138, 168),
                               sword=(168, 177), opponent=(177, 180), mech=(180, 184), touch=(184, 196))
        return o, s

    def _priv(self, o, s):
        lat = self.lat_sub.float() * float(self.robot.physics.timestep) / 0.02
        return torch.cat([o, s["lin"], s["z"][:, None], self.fric_s[:, None], self.mass_s[:, None], self.str_s[:, None],
                          lat[:, None], self.log_damage[:, None] / CHOP_BREAK_NS, self.hits.float()[:, None] / HITS_TO_WIN], 1)

    # ------------------------------------------------------------------------------------------------ step
    def step(self, action: torch.Tensor):
        n, f = self.n, self.f
        body_a, hand_c = self.filter(action.to(self.dev, torch.float32))
        tgt = torch.clamp(self.default_q + self.scale * body_a, self.lo, self.hi)
        if self.safety_cfg.vel_guard:
            tgt = sf.velocity_guard(tgt, self.qpos[:, self.qadr], self.qvel[:, self.vadr], self.vmax)
        new = self.prev_ctrl.clone()
        new[:, :NB] = tgt
        new[:, self.hand_act] = self._hand_targets(hand_c)
        self._move_opponent()
        if self.push > 0:
            hit = (self.steps >= self.next_push).nonzero().squeeze(-1)
            if len(hit):
                self.qvel[hit, 0:2] += self._rand(len(hit), 2, lo=-self.push, hi=self.push)
                self.next_push[hit] = self.steps[hit] + (self._rand(len(hit), lo=4.0, hi=8.0) / self.dt).long()
        log_peak, log_imp = torch.zeros(n, **f), torch.zeros(n, **f)
        dum_peak = torch.zeros(n, **f)
        ts = float(self.robot.physics.timestep)
        for k in range(self.decim):
            late = (k < self.lat_sub)[:, None]
            self.ctrl.copy_(torch.where(late, self.prev_ctrl, new))
            self._launch()
            lf = self.sens[:, self.log_touch]
            log_peak = torch.maximum(log_peak, lf)
            log_imp = log_imp + lf * ts
            dum_peak = torch.maximum(dum_peak, self.sens[:, self.dummy_touch])
        self.prev_ctrl = new
        self.steps += 1
        a0 = body_a.clone()
        act_rate = (a0 - self.a1).square().mean(1).sqrt()
        jerk = (a0 - 2 * self.a1 + self.a2).square().mean(1).sqrt()
        act_rate = torch.where(self.steps <= 1, torch.zeros_like(act_rate), act_rate)
        jerk = torch.where(self.steps <= 2, torch.zeros_like(jerk), jerk)
        self.a2, self.a1 = self.a1, a0

        ctx = self._evaluate(log_peak, log_imp, dum_peak)
        ctx.update(act_rate=act_rate, jerk=jerk, dt=self.dt)
        r = self.reward_fn(self, ctx).nan_to_num(0.0)
        fell, success = ctx["fell"], self.success
        timed_out = ((self.steps >= self.max_steps) | success) & ~fell
        done = fell | timed_out
        self.ep_ret += r
        self.ep_len += 1
        self._accumulate(ctx, done, fell)
        ids = done.nonzero().squeeze(-1)
        if len(ids):
            for ti, ok, fl in zip(self.task[ids].tolist(), success[ids].tolist(), fell[ids].tolist()):
                self.by_task_ok[TASK_NAMES[ti]].append(float(ok))
                self.by_task_fall[TASK_NAMES[ti]].append(float(fl))
            self._reset(ids)
            self._kinematics()
        o, s = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o[:, None]], 1)
        if len(ids):
            self.hist[ids] = o[ids, None]
        return self.hist.clone(), self._priv(o, s), r, done, timed_out

    def _move_opponent(self):
        sw = self.task == T_SWORD
        self.opp_ang = self.opp_ang + self.opp_dir * 0.45 * self.dt
        flip = self._rand(self.n) < 0.004
        self.opp_dir = torch.where(flip, -self.opp_dir, self.opp_dir)
        c = self.sword_station
        p = torch.stack([c[0] + rs.OPP_RADIUS * torch.cos(self.opp_ang), c[1] + rs.OPP_RADIUS * torch.sin(self.opp_ang)], 1)
        root = self.qpos[:, :2]
        d = p - root
        dn = d.norm(dim=1, keepdim=True).clamp(min=1e-3)
        p = torch.where(dn < 0.72, root + d / dn * 0.72, p)  # a kinematic body must never shove the robot
        cur = self.mocap_pos[:, self.dummy_mocap, :2]
        step = (p - cur).clamp(-0.03, 0.03)  # <= 1.5 m/s
        new = torch.where(sw[:, None], cur + step, self.dummy_home[:2].expand(self.n, 2))
        self.mocap_pos[:, self.dummy_mocap, :2] = new
        # kinematic bodies exist only where their task is: elsewhere they are parked underground, so no policy can
        # lean on an immovable dummy (or log) that happens to stand near another task's spawn
        self.mocap_pos[:, self.dummy_mocap, 2] = torch.where(sw, 0.0, PARK_Z)

    # ------------------------------------------------------------------------------------------------ evaluate
    def _resting(self, name):
        return self.item_vel(name).norm(dim=1) < REST_SPEED

    def _evaluate(self, log_peak, log_imp, dum_peak) -> dict:
        n, f, t = self.n, self.f, self.task
        quat = self.qpos[:, 3:7]
        root = self.qpos[:, :3]
        torso_up = quat_rotate(self.xquat[:, self.torso], torch.tensor([0.0, 0.0, 1.0], **f).expand(n, 3))
        tilt = torch.acos(torso_up[:, 2].clamp(-1, 1))
        upright = tilt < UPRIGHT_TILT
        nan = torch.isnan(self.qpos).any(1) | (self.qvel.abs().amax(1) > 100.0)
        # collapse: too low for too long (furnace squat allowed deeper while the hips stay above the knees)
        hips_above_knees = self.xpos[:, self.hips, 2].mean(1) > self.xpos[:, self.knees, 2].mean(1) + 0.05
        floor_z = torch.where((t == T_FURNACE) & hips_above_knees, self.stand_z - FURNACE_DROP, self.stand_z - COLLAPSE_DROP)
        low = root[:, 2] < floor_z
        self.low_steps = torch.where(low, self.low_steps + 1, torch.zeros_like(self.low_steps))
        collapse = self.low_steps * self.dt > COLLAPSE_S
        # body contact: any non-foot non-hand robot geom touching the floor / furniture / door / chest / log / dummy
        na = self.con_geom.shape[0]
        valid = torch.arange(na, device=self.dev) < self.nacon[0]
        g0, g1 = self.con_geom[:, 0].long(), self.con_geom[:, 1].long()
        bad = valid & ((self.g_robot_body[g0] & self.g_env[g1]) | (self.g_robot_body[g1] & self.g_env[g0]))
        touching = torch.zeros(n, dtype=torch.long, device=self.dev).index_add_(0, self.con_world.long().clamp(0, n - 1), bad.long()) > 0
        self.contact_steps = torch.where(touching, self.contact_steps + 1, torch.zeros_like(self.contact_steps))
        body_fall = self.contact_steps * self.dt > BODY_CONTACT_S
        fell = (tilt > FALL_TILT) | (root[:, 2] < FALL_Z) | nan | collapse | body_fall
        knee = (self.xpos[:, self.knees, 2] < 0.10).any(1)
        grasp = self.site[:, self.grasp_site]
        held = (self.site[:, self.s_sword_grip] - grasp[:, 1]).norm(dim=1) < 0.07

        # A strike (log or dummy) counts only as a real impact: blade-target contact starts this step (rising edge,
        # none the step before), the blade tip moved >= STRIKE_SPEED m/s relative to the torso (root not sinking), the blade had been
        # pulled >= STRIKE_REARM m clear of the target since the last counted strike, the robot is upright, and the
        # contact force peaked above the threshold. Pressing a still sword against the target scores nothing.
        tip, gp = self.site[:, self.s_sword_tip], self.site[:, self.s_sword_grip]
        mid = 0.5 * (tip + gp)
        fresh = self.steps <= 1
        # blade speed RELATIVE TO THE TORSO: a swing, not the whole robot toppling onto the target
        torso_p = self.xpos[:, self.torso]
        rt, rm = tip - torso_p, mid - torso_p
        rh = grasp[:, 1] - torso_p  # the sword hand: a strike is an arm swing, not a sword rattling in a still hand
        spd = (rt - self.last_tip).norm(dim=1) / self.dt
        hspd = (rh - self.last_hand).norm(dim=1) / self.dt
        spd = torch.where(fresh, torch.zeros_like(spd), spd)
        hspd = torch.where(fresh, torch.zeros_like(hspd), hspd)
        fast = ((torch.maximum(spd, self.last_spd) >= STRIKE_SPEED) & (torch.maximum(hspd, self.last_hspd) >= STRIKE_HAND_SPEED)
                & (self.qvel[:, 2] > STRIKE_SINK))  # the contact step itself decelerates, so the step before counts too
        self.last_tip, self.last_mid, self.last_spd = rt.clone(), rm.clone(), spd
        self.last_hand, self.last_hspd = rh.clone(), hspd
        # ... and the policy is actually swinging: the right arm's applied command moved >= STRIKE_CMD_RATE this step
        # or the step before (a sagging arm holding a pose, or a robot toppling, is not a strike)
        arm_rate = (self.a1 - self.a2)[:, self.rarm].abs().amax(1)
        fast &= torch.maximum(arm_rate, self.last_arm_rate) >= STRIKE_CMD_RATE
        self.last_arm_rate = torch.where(fresh, torch.zeros_like(arm_rate), arm_rate)

        logc = self.mocap_pos[:, self.log_mocap]

        def log_gap(p):  # distance outside the log's cylinder (negative inside)
            return torch.maximum((p[:, :2] - logc[:, :2]).norm(dim=1) - rs.LOG_HALF, (p[:, 2] - logc[:, 2]).abs() - rs.LOG_HALF)
        gap = torch.minimum(log_gap(tip), log_gap(mid))
        self.log_armed |= gap > STRIKE_REARM
        touch_now = log_peak > CONTACT_N
        hit = ((t == T_CHOP) & ~self.log_broken & touch_now & ~self.log_touching & fast & self.log_armed & held
               & (log_peak > CHOP_PEAK_N) & upright & (root[:, 2] > 0.6) & ~fell)
        self.log_touching = touch_now
        self.log_armed &= ~hit
        self.log_damage = self.log_damage + log_imp * hit.float()
        self.log_hits = self.log_hits + hit.long()
        brk = (t == T_CHOP) & ~self.log_broken & (self.log_damage >= CHOP_BREAK_NS) & (self.log_hits >= CHOP_MIN_HITS) & upright & ~fell
        if brk.any():  # the one teleport: the log goes, its drop appears where it was
            bi = brk.nonzero().squeeze(-1)
            a = self.item_qadr[self.I["log_drop"]]
            v = self.item_vadr[self.I["log_drop"]]
            self.qpos[bi, a:a + 3] = logc[bi]
            self.qpos[bi, a + 3:a + 7] = torch.tensor([1.0, 0, 0, 0], **f)
            self.qvel[bi, v:v + 6] = 0.0
            self.mocap_pos[bi, self.log_mocap, 2] = PARK_Z
            self.log_broken |= brk

        # sword hits on the dummy: same impact rule
        dmy = self.mocap_pos[:, self.dummy_mocap]
        dgap = torch.minimum((tip[:, :2] - dmy[:, :2]).norm(dim=1), (mid[:, :2] - dmy[:, :2]).norm(dim=1)) - 0.17
        self.dmy_armed |= dgap > STRIKE_REARM
        dtouch = dum_peak > CONTACT_N
        shit = ((t == T_SWORD) & dtouch & ~self.dmy_touching & fast & self.dmy_armed & (dum_peak > HIT_PEAK_N)
                & (dgap < 0.25) & held & upright & ~fell)
        self.dmy_touching = dtouch
        self.dmy_armed &= ~shit
        self.hits = self.hits + shit.long()

        # item placement checks
        P = self.item_pos

        def inside(p, lo, hi):
            return ((p >= lo) & (p <= hi)).all(1)

        def on_cell(p, cell, half):
            return ((p[:, :2] - cell[:, :2]).abs() < rs.CELL / 2 - 0.01).all(1) & ((p[:, 2] - cell[:, 2] - half).abs() < 0.012)

        ca, cb = self.cells[self.cell_a], self.cells[self.cell_b]
        hz = float(rs.ITEMS["plank_a"][0][2])
        c1 = torch.zeros(n, dtype=torch.bool, device=self.dev)
        c2 = torch.zeros_like(c1)
        c1 = torch.where(t == T_CHEST, inside(P("coal"), self.chest_lo, self.chest_hi) & self._resting("coal"), c1)
        c1 = torch.where(t == T_CRAFT, on_cell(P("plank_a"), ca, hz) & self._resting("plank_a"), c1)
        c2 = torch.where(t == T_CRAFT, on_cell(P("plank_b"), cb, hz) & self._resting("plank_b"), c2)
        c1 = torch.where(t == T_FURNACE, inside(P("coal"), self.fire_lo, self.fire_hi) & self._resting("coal"), c1)
        c2 = torch.where(t == T_FURNACE, inside(P("ore"), self.hearth_lo, self.hearth_hi) & self._resting("ore"), c2)
        bp = P("block")
        on_pad = ((bp[:, :2] - self.pad[:2]).abs() < 0.15).all(1) & ((bp[:, 2] - self.pad[2]).abs() < 0.012)
        c1 = torch.where(t == T_BUILD, on_pad & self._resting("block"), c1)
        self.rest[:, 0] = torch.where(c1, self.rest[:, 0] + 1, torch.zeros_like(self.rest[:, 0]))
        self.rest[:, 1] = torch.where(c2, self.rest[:, 1] + 1, torch.zeros_like(self.rest[:, 1]))
        r1, r2 = self.rest[:, 0] >= REST_STEPS, self.rest[:, 1] >= REST_STEPS
        door_ok = (self.qpos[:, self.door_q] > 1.2) & (root[:, 0] > STATION_POS["door"][0] + 0.45) & upright & (root[:, 2] > 0.6)
        ok = torch.stack([door_ok, r1, r1 & r2, r1 & r2, self.log_broken, r1, (self.hits >= HITS_TO_WIN) & held & upright], 1)
        now = ok[torch.arange(n, device=self.dev), t] & ~fell
        event = now & ~self.success
        self.success |= now

        # progress potential (0..1) and reach
        cl = lambda x: x.clamp(0.0, 1.0)
        dist = lambda a, b: (a - b).norm(dim=1)
        o1, g1, o2, g2, _, _ = self._targets()
        door_a = self.qpos[:, self.door_q]
        phi = torch.zeros(n, **f)
        phi = torch.where(t == T_DOOR, 0.5 * cl(door_a / 1.2) + 0.5 * cl((root[:, 0] - (STATION_POS["door"][0] - 0.5)) / 1.0) * (door_a > 0.9).float(), phi)
        phi = torch.where(t == T_CHEST, 0.4 * cl(self.qpos[:, self.lid_q] / 1.3) + 0.6 * (1 - cl(dist(o2, g2) / 0.8)), phi)
        two = 0.5 * (1 - cl(dist(o1, g1) / 0.6)) + 0.5 * (1 - cl(dist(o2, g2) / 0.6))
        phi = torch.where((t == T_CRAFT) | (t == T_FURNACE), two, phi)
        phi = torch.where(t == T_CHOP, cl(self.log_damage / CHOP_BREAK_NS), phi)
        phi = torch.where(t == T_BUILD, 1 - cl(dist(o1, g1) / 0.8), phi)
        opp_d = (dmy[:, :2] - root[:, :2]).norm(dim=1)
        phi = torch.where(t == T_SWORD, self.hits.float() / HITS_TO_WIN + 0.1 * (1 - cl((opp_d - 0.9).abs())), phi)
        phi = torch.where(self.success, torch.ones_like(phi), phi)
        # the object the hands should be at now: slot 1 until it is done (or for chest, until the lid is open)
        cur = torch.where((((t == T_CHEST) & (self.qpos[:, self.lid_q] > 1.0)) | (self.rest[:, 0] >= REST_STEPS))[:, None], o2, o1)
        cur = torch.where((t == T_SWORD)[:, None], o1, cur)
        rd = torch.minimum(dist(cur, grasp[:, 0]), dist(cur, grasp[:, 1]))
        rd = torch.where(t == T_SWORD, dist(self.site[:, self.s_sword_tip], cur), rd)
        reach = 1 - cl(rd / 0.6)
        fresh = self.steps <= 1
        dphi = torch.where(fresh, torch.zeros_like(phi), phi - self.phi_prev)
        dreach = torch.where(fresh, torch.zeros_like(reach), reach - self.reach_prev)
        self.phi_prev, self.reach_prev = phi, reach

        # feet, torque
        foot = self.site[:, self.feet]
        down = (foot[..., 2] - self.site_z0) < CONTACT_HEIGHT
        fv = (foot[..., :2] - self.foot_xy).norm(dim=-1) / self.dt
        fv = torch.where(self.fresh[:, None], torch.zeros_like(fv), fv)
        self.foot_xy = foot[..., :2].clone()
        self.fresh[:] = False
        slip = (fv * down).sum(1) / down.sum(1).clamp(min=1)
        tq = (self.act_force[:, :NB].abs() / self.tau_max).amax(1)
        touch = self.sens[:, self.touch_adr]
        self.last_touch = touch
        hand_excess = (touch - self.hand_rated).clamp(min=0).sum(1)  # N above the hand's rating (jammed hand, smashing)
        return dict(phi=phi, dphi=dphi, reach=reach, dreach=dreach, success=self.success.clone(), success_event=event,
                    fell=fell, upright=torso_up[:, 2], tilt=tilt, foot_slip=slip, torque_frac=tq, touch=touch, task=t,
                    knee_contact=knee, sword_held=held, hand_force_excess=hand_excess, collapse=low, body_contact=touching)

    # ------------------------------------------------------------------------------------------------ stats
    def _accumulate(self, c, done, fell):
        m = self._m
        def add(k, v):
            s = m.setdefault(k, [0.0, 0.0, 0.0])  # sum, count, max
            s[0] += float(v.sum())
            s[1] += v.numel()
            s[2] = max(s[2], float(v.max()))
        add("act_rms", c["act_rate"].square())
        add("jerk", c["jerk"].square())
        add("foot_slip", c["foot_slip"])
        add("knee_contact", c["knee_contact"].float())
        add("torso_tilt_deg", c["tilt"] * (180 / math.pi))
        add("peak_torque_frac", c["torque_frac"])
        add("touch_max_N", c["touch"].amax(1))
        add("hand_force_excess_N", c["hand_force_excess"])
        add("collapse", c["collapse"].float())          # fraction of steps the root is below the collapse floor
        add("body_contact", c["body_contact"].float())  # fraction of steps a non-foot/hand body part touches the world
        if self.steps[0] % 24 == 0:
            self.terms = {k: float(v.float().mean()) for k, v in c.items() if torch.is_tensor(v) and v.dim() == 1}

    def pop_stats(self) -> dict[str, tuple[float, float]]:
        """{task: (success rate, fall rate)} for tasks with finished episodes, plus metrics as (mean, max) since the
        last call: act_rms and jerk (RMS over steps, max of the per-step value), foot_slip (m/s), knee_contact
        (fraction of steps), torso_tilt_deg, peak_torque_frac (|tau| / limit), touch_max_N, neq (always 0)."""
        out = {}
        for nm in TASK_NAMES:
            if self.by_task_ok[nm]:
                out[nm] = (sum(self.by_task_ok[nm]) / len(self.by_task_ok[nm]), sum(self.by_task_fall[nm]) / len(self.by_task_fall[nm]))
                self.by_task_ok[nm].clear()
                self.by_task_fall[nm].clear()
        for k, (s, cnt, mx) in self._m.items():
            if k in ("act_rms", "jerk"):
                out[k] = (math.sqrt(s / max(cnt, 1)), math.sqrt(mx))
            else:
                out[k] = (s / max(cnt, 1), mx)
        out["neq"] = (float(self.robot.model.neq), float(self.robot.model.neq))
        self._m = {}
        return out
