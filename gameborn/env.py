"""Batched locomotion environment on Minecraft block terrain.

Command: a velocity in the world frame and a facing direction. The policy sees them in its own frame, so it can
walk forwards, backwards or sideways to anywhere. Progress is measured in the world frame, so turning away from
an obstacle earns nothing.

The actor sees what a robot can measure (gyro, gravity direction, joint angles and speeds, its last action, the
command) plus the height of the ground around it; the critic also sees true velocity, height and foot contacts.

The reward is mjlab's velocity-task reward set for the G1 (mjlab 1.6.1, `tasks/velocity`), term for term and weight
for weight, because that set is known to train a real stride in this simulator. Our own reward sets trained
skaters: feet sliding at walking speed, lifted a centimetre or two. Terms mjlab has that are not ported yet:
angular momentum (-0.02), soft landing (-1e-5) and self-collision (-1).
"""
from __future__ import annotations

import math

import mujoco
import torch
import warp as wp

from .gpu import GpuSim
from .spec import BLOCK_METRES, FOOT_SITES, Robot
from .terrain import TILE, Terrain

SCAN_X = [-0.6 + 0.15 * i for i in range(13)]  # metres ahead (+) and behind (-), robot's own heading
SCAN_Y = [-0.45 + 0.15 * i for i in range(7)]
N_SCAN = len(SCAN_X) * len(SCAN_Y)
# ground truth for a model's latent map (truth()): a square around the robot, its heading up, far wider than the scan
TRUTH_CELLS, TRUTH_CELL = 32, 0.25  # 8 m across
CMD_DIM = 4
OBS_VERSION = 6  # 5: mjlab's G1 model, gains and stance; 6: the critic also sees the hidden conditions
HIDDEN_DIM = 4  # what a teacher sees and a student must infer: the load on the torso (3) and whether it is blind
SWING_HEIGHT = 0.1  # metres a swinging foot should clear (mjlab's target)
CONTACT_HEIGHT = 0.02  # a foot this close to the ground counts as on it
# fallen: tilted past FALL_TILT_DEG, or the root closer than FALL_HEIGHT to the ground under it (a step's top passes
# under the root before the feet climb it, so this must stay below standing height minus a step). The game side uses
# the same rule (live.py): it once used 66 deg / 0.4 m and called every slab step a fall.
FALL_TILT_DEG, FALL_HEIGHT = 70.0, 0.3

# How far each joint may stray from the stance, by how fast the robot is asked to go (mjlab's "variable posture").
POSE_STD = {
    "standing": ((".", 0.05),),
    "walking": (("hip_pitch", 0.3), ("hip_roll", 0.15), ("hip_yaw", 0.15), ("knee", 0.35), ("ankle_pitch", 0.25),
                ("ankle_roll", 0.1), ("waist_yaw", 0.2), ("waist_roll", 0.08), ("waist_pitch", 0.1),
                ("shoulder_pitch", 0.15), ("shoulder_roll", 0.15), ("shoulder_yaw", 0.1), ("elbow", 0.15), ("wrist", 0.3)),
    "running": (("hip_pitch", 0.5), ("hip_roll", 0.2), ("hip_yaw", 0.2), ("knee", 0.6), ("ankle_pitch", 0.35),
                ("ankle_roll", 0.15), ("waist_yaw", 0.3), ("waist_roll", 0.08), ("waist_pitch", 0.2),
                ("shoulder_pitch", 0.5), ("shoulder_roll", 0.2), ("shoulder_yaw", 0.15), ("elbow", 0.35), ("wrist", 0.3)),
}
WALKING, RUNNING = 0.05, 1.5  # commanded speeds (m/s) where the posture allowance changes
# upper_rand: joint-angle box (rad) of the random carry / reach poses, in wbc.UPPER order: waist yaw, left arm
# (shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw), right arm. Shoulder pitch < 0 = arm forward / up.
UPPER_RAND_BOX = ((-0.35, 0.35),
                  (-1.5, 0.4), (-0.1, 0.7), (-0.5, 0.5), (-0.2, 1.6), (-0.6, 0.6), (-0.6, 0.6), (-0.4, 0.4),
                  (-1.5, 0.4), (-0.7, 0.1), (-0.5, 0.5), (-0.2, 1.6), (-0.6, 0.6), (-0.6, 0.6), (-0.4, 0.4))
UPPER_MIRROR = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0)  # right = mirror of left (sign per left joint) for half the poses
# opt-in (stair agent, foot_scan): points (m) along the robot's heading from each foot site where the ground is read
FOOT_SCAN_X = tuple(round(-0.10 + 0.05 * i, 3) for i in range(11))
FOOT_SCAN_DIM = 2 * len(FOOT_SCAN_X)
GAIT_STANCE = 0.55  # opt-in gait clock: stance share of each leg's cycle
HIP_RY = [1, 2, 7, 8]  # left / right hip roll + yaw (G1 joint order)


def clock_obs(phase: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """opt-in (stair agent): (n, 4) sin/cos of the left (phase) and right (phase + 0.5) leg phase, zero when standing."""
    ph = torch.stack([phase, (phase + 0.5) % 1.0], 1) * (2 * math.pi)
    return torch.cat([torch.sin(ph), torch.cos(ph)], 1) * moving.float()[:, None]


def foot_scan_obs(foot: torch.Tensor, yaw: torch.Tensor, ground, site_z0: float) -> torch.Tensor:
    """opt-in (stair agent): (n, FOOT_SCAN_DIM) ground height at FOOT_SCAN_X points ahead of / under each foot site along
    the robot's heading, minus the sole's current height (foot site z - site_z0): 0 under a planted foot on flat ground,
    +rise in front of a riser, -clearance under a swinging foot. Clipped to +-0.5 m. foot (n, 2, 3) foot-site positions
    (left, right); ground(x, y) -> ground height at (n, k) points. Shared by LocoEnv and climb_skill.StairWalker."""
    n = foot.shape[0]
    d = torch.tensor(FOOT_SCAN_X, dtype=foot.dtype, device=foot.device)
    c, sn = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
    x = foot[..., 0:1] + c * d
    y = foot[..., 1:2] + sn * d
    g = ground(x.reshape(n, -1), y.reshape(n, -1)).reshape(n, 2, -1)
    return (g - (foot[..., 2:3] - site_z0)).clamp(-0.5, 0.5).reshape(n, -1)


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate world vector v into the body frame of quaternion q (w, x, y, z)."""
    w, u = q[:, :1], q[:, 1:]
    return v * (2 * w**2 - 1) - 2 * w * torch.cross(u, v, dim=-1) + 2 * u * (u * v).sum(-1, keepdim=True)


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def body_state(qpos, qvel, default_q, qadr, vadr):
    """What the robot's body is doing. Shared by training and by the game-side runner."""
    quat = qpos[:, 3:7]
    gravity = torch.tensor([0.0, 0.0, -1.0], dtype=qpos.dtype, device=qpos.device).expand(qpos.shape[0], 3)
    return dict(lin=quat_rotate_inverse(quat, qvel[:, 0:3]), ang=qvel[:, 3:6], grav=quat_rotate_inverse(quat, gravity),
                jq=qpos[:, qadr] - default_q, jv=qvel[:, vadr], z=qpos[:, 2], yaw=yaw_of(quat), pos=qpos[:, 0:3],
                vel_w=qvel[:, 0:2])


def command_obs(s, vel_w: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
    """World-frame command (velocity to hold, direction to face) as the robot sees it: 4 numbers."""
    c, sn = torch.cos(s["yaw"]), torch.sin(s["yaw"])
    vb = torch.stack([c * vel_w[:, 0] + sn * vel_w[:, 1], -sn * vel_w[:, 0] + c * vel_w[:, 1]], 1)
    err = facing - s["yaw"]
    return torch.cat([vb, torch.sin(err)[:, None], torch.cos(err)[:, None]], 1)


def ground_at(heights: torch.Tensor, cell: float, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Ground height at simulation points (x, y). Outside the map it reads as the nearest edge cell, not a pit:
    a pit there showed robots on the map's edge tiles a 5 m cliff in their height scan beside routes that end at the
    tile's edge, and they stalled there (real-terrain walking, the grid's first column). There is still no floor
    beyond the map, so a robot that walks off it falls and is caught by the fall check."""
    ix = torch.floor(x / cell).long().clamp(0, heights.shape[0] - 1)
    iz = torch.floor(-y / cell).long().clamp(0, heights.shape[1] - 1)
    return heights[ix, iz]


def height_scan(heights: torch.Tensor, cell: float, s, grid: torch.Tensor, stand: float, ground=None) -> torch.Tensor:
    """How far below the robot's root the ground is at each scan point, minus the standing height: 0 on flat
    ground, positive over a drop, negative in front of a step. Clipped to +-1 m. ground(x, y): a ground lookup to
    use instead of the static map (with blocks placed during the episode, building.py)."""
    c, sn = torch.cos(s["yaw"])[:, None], torch.sin(s["yaw"])[:, None]
    x = s["pos"][:, 0:1] + c * grid[:, 0] - sn * grid[:, 1]
    y = s["pos"][:, 1:2] + sn * grid[:, 0] + c * grid[:, 1]
    g = ground(x, y) if ground is not None else ground_at(heights, cell, x, y)
    return (s["z"][:, None] - g - stand).clamp(-1.0, 1.0)


def actor_obs(s, cmd: torch.Tensor, last_action: torch.Tensor, scan: torch.Tensor) -> torch.Tensor:
    return torch.cat([s["ang"] * 0.25, s["grav"], cmd, s["jq"], s["jv"] * 0.05, last_action, scan], 1)


def scan_grid(device) -> torch.Tensor:
    return torch.tensor([[x, y] for x in SCAN_X for y in SCAN_Y], dtype=torch.float32, device=device)


def obs_dims(nu: int) -> tuple[int, int]:
    """Sizes of the actor's observation and the critic's (which adds the hidden conditions and true state)."""
    obs = 6 + CMD_DIM + 3 * nu + N_SCAN
    return obs, obs + HIDDEN_DIM + 6


def token_groups(nu: int, extra: tuple[int, ...] = ()) -> list[list[int]]:
    """The observation split into parts a controller can attend between: the ground scan, the legs, the upper
    body, then each part appended after the base observation (`extra`: their sizes in order, e.g. the route, each
    sketch token, the grip state), and last the core (gyro, gravity, command), which is where the action is read
    out."""
    jq, jv, act, scan = 6 + CMD_DIM, 6 + CMD_DIM + nu, 6 + CMD_DIM + 2 * nu, 6 + CMD_DIM + 3 * nu
    legs, upper = list(range(12)), list(range(12, nu))
    part = lambda idx: [jq + i for i in idx] + [jv + i for i in idx] + [act + i for i in idx]
    out, at = [list(range(scan, scan + N_SCAN)), part(legs), part(upper)], scan + N_SCAN
    for size in extra:
        out.append(list(range(at, at + size)))
        at += size
    return out + [list(range(6 + CMD_DIM))]


def stand_height(robot: Robot) -> float:
    """Root height above the ground in the stance."""
    return float(robot.init_qpos[2])


class LocoEnv:
    EXTRA_OBS = 0  # numbers a subclass appends to the observation (see _extra_obs)
    RESAMPLE = True  # draw a new command every 10 s
    # opt-in smooth-locomotion mode (class defaults = off, so bare/partial instances behave as before)
    safety_filter, jerk_w, obs_noise, start_cmds, upper_rand, upper_move, arm_obs_mask = False, 0.0, False, 0.0, 0.0, 0.0, 0.0
    slip_w, upper_rest = 0.0, 0.25
    body_contact_w, body_contact_fail = 0.0, 0.0  # opt-in (climb agent)
    climb_curr, stumble_w, clear_ahead = 0.0, 0.0, 0.0  # opt-in (climb agent)
    apex_w, stepup_w = 0.0, 0.0  # opt-in (climb agent)
    climb_keep_on_fall = 0.0  # opt-in (climb agent)
    foot_scan, climb_rand, air_time_w, air_time_thr = False, 0.0, 0.0, 0.25  # opt-in (stair agent)
    gait_clock = 0.0  # opt-in (stair agent)
    stair_cmds, overspeed_w, stop_w = 0.0, 0.0, 0.0  # opt-in (stair agent, round 3)
    trench_fail = 0.0
    gap_cross_w = 0.0
    mc_agile = False
    long_horizon = False
    recovery_mode = False
    overspeed_margin, overspeed_hard = 0.15, 0.6

    def __init__(self, robot: Robot, terrain: Terrain, n: int, device: str = "cuda:0", history: int = 8,
                 episode_s: float = 20.0, seed: int = 0, nconmax: int = 120, njmax: int = 400,
                 push: float = 0.0, max_speed: float = 1.0, fall_penalty: float = 0.0, push_every=(5.0, 10.0),
                 payload: float = 0.0, blind: float = 0.0, scan_noise: float = 0.0,
                 glimpse: tuple[float, float] | None = None, being_gate: bool = False, randomize: bool = False, sim2real: bool = False,
                 turn_cmds: float = 0.0, turn_max: float = 1.0, fine_track: float = 0.0, action_rate_w: float | None = None,
                 hand_payload: float = 0.0, turn_lin: float = 0.0, real_contact: bool = False,
                 upper_hold: dict | None = None, resample_s: float = 10.0, turn_delay: float = 0.0,
                 safety_filter: bool = False, jerk_w: float = 0.0, obs_noise: bool = False, start_cmds: float = 0.0,
                 upper_rand: float = 0.0, upper_move: float = 0.0, arm_obs_mask: float = 0.0,
                 swing_height: float | None = None, slip_w: float = 0.0,
                 upper_rest: float = 0.25, body_contact_w: float = 0.0, body_contact_fail: float = 0.0,
                 climb_curr: float = 0.0, stumble_w: float = 0.0, clear_ahead: float = 0.0,
                 apex_w: float = 0.0, stepup_w: float = 0.0, climb_keep_on_fall: float = 0.0,
                 foot_scan: bool = False, climb_rand: float = 0.0, air_time_w: float = 0.0, air_time_thr: float = 0.25,
                 gait_clock: float = 0.0, stair_cmds: float = 0.0, overspeed_w: float = 0.0, stop_w: float = 0.0, trench_fail: float = 0.0, gap_cross_w: float = 0.0, mc_agile: bool = False, long_horizon: bool = False, human_amp_clean: bool = False, rsi_lib=None, rsi_prob: float = 0.0, wall_rsi_prob: float = 0.0, recovery_mode: bool = False,
                 overspeed_margin: float = 0.15, overspeed_hard: float = 0.6):
        """push: size (m/s) of the random shoves given every 5-10 s; 0 for none.
        randomize: each episode, a ground friction of 0.5-1.25x and motor strength of 0.85-1.15x the model's, and on half
        the robots the command applied one control tick (20 ms) late, as a real robot's link delays it (robustness;
        the game's sim runs the model's own values, one draw from this range).
        being_gate: pay for being upright, posed and facing the right way only in proportion to how well the commanded
        motion is tracked (standing still when the command is to stand is still fully paid). Off by default: with
        training's fall penalty (a stall counts as a fall) standing still already nets -3.5/s against +1 to +2.3/s for a
        trained policy (audit_envs.py, Nov 25); the gate only widens that, and every policy so far trained without it.
        payload: largest hidden load (newtons) pulling on the torso, down and a little sideways; drawn per episode.
        glimpse: (seen, dark) seconds. The ground scan works for `seen` seconds, then reads zero for about `dark`
        (0.6 to 1.4 times it), over and over: what is ahead has to be remembered while it cannot be seen.
        blind: fraction of robots whose ground scan reads zero for the episode. scan_noise: metres of noise on it.
        Neither is in the actor's observation (`hist`); a teacher's observation (`thist`) has the true scan and
        the hidden conditions appended.
        fall_penalty: charged once when the robot falls. mjlab has none; with its full action noise the early
        per-step reward is negative here and, without this, robots learn to fall at once to cut their losses.

        Opt-in turning / smoothness mode (all defaults keep the original behaviour bit for bit):
        turn_cmds: fraction of command draws in the turning mode (_turn_commands): in-place pivots (speed 0), slow walks
            (0.1-0.4 m/s), a facing target that rotates continuously (0-2 rad/s, the walk direction rotating with it)
            or jumps to a new direction now and then, and a spawn yaw anywhere in +-pi of the facing target.
        turn_max: the largest yaw rate (rad/s) track_ang asks for (the original clamps the facing error to 1 rad/s).
        fine_track: weight of two sharp tracking terms (velocity std ~0.14 m/s, yaw rate std ~0.3 rad/s) so that slow
            commands and pivots are paid for actually moving; 0 = off. In the turning mode a turn command also counts
            as moving for the posture allowance and the foot terms (a pivot must step).
        action_rate_w: weight of the action-rate penalty |a_t - a_{t-1}|^2 (None = the original 0.1 / 0.14);
            settable during training (curriculum).
        hand_payload: largest extra mass (kg) hanging from the right wrist, drawn per episode (a sword-like load).
        turn_lin: weight of a linear turn-progress term, yaw rate along the requested turn clipped to [-0.5, request]
            (rad/s), for requests above 0.2 rad/s: it still has a slope when the robot is far below a big request,
            where track_ang's exp is flat. 0 = off.
        real_contact: use the contact solver settings of the real-contact env (real_env.RealSystem1Env: elliptic
            friction cone, impratio 5). The default pyramidal cone / impratio 1 lets planted feet twist on the floor, so a
            policy trained on it pivots by sliding its soles and cannot turn in place in the real env.
        upper_hold: the upper body held in a pose the way a whole-body controller overrides it (wbc.WalkerWBC with a task's
            arm targets): dict(idx=[joint indices], a=[q targets], b=[q targets], ff=bool). Each episode draws a pose
            between a and b; the policy's outputs for those joints are replaced by it (plus a gravity feed-forward
            bias / (kp * scale), as the sword teacher sends) before the latency and the PD. The observed last action
            stays the policy's raw output, as WalkerWBC's default 'raw' mode. None = off.
        resample_s: seconds between command re-draws (10 = the original).
        turn_delay: fraction of turning-mode draws whose turn starts from a SETTLED stance: the facing target stays where the
            robot faces for 0.5-3 s, then jumps (by 0.5-pi rad) or starts rotating. 0 = off.

        Opt-in smooth-locomotion mode (Phase 3 loco; all defaults keep the behaviour above bit for bit):
        safety_filter: the body action goes through real_env's default SafeActionFilter (safety.SafetyConfig: low-pass
            alpha, per-joint and per-step RMS rate caps) before the latency and the PD, as in RealSystem1Env.
        jerk_w: weight of a penalty on the 2nd difference of the leg + waist actions (0..14), |a_t - 2a_{t-1} + a_{t-2}|^2.
        obs_noise: the actor sees RealSystem1Env's observation noise (safety.NoiseConfig: gyro, gravity, joint pos/vel).
        start_cmds: fraction of command draws that start from standstill: speed 0 for 0.3-2 s, then a step (40 %) or a
            0-2 s ramp to 0.15-0.8 m/s along the facing (half of them with a slow 0-0.6 rad/s facing drift).
        upper_rand: fraction of episodes with the waist yaw + arms (wbc.UPPER) held in a random carry/reach pose (box
            UPPER_RAND_BOX, mirrored arms half the time; 25 % exactly the default pose; 30 % start at the default pose and raise to
            the goal), with a gravity
            feed-forward, as a manipulation teacher overrides them through WalkerWBC. The policy's outputs for those joints
            are ignored there; the observed last action stays its raw output.
        upper_move: rate (1/s) at which a held pose is given a new random goal, approached at 0.25-1.5 rad/s per joint.
        arm_obs_mask: fraction of episodes whose actor observation shows the 14 arm joints as following the policy's own
            arm output (jq = last_action * scale, jv = 0), as interact_skill.PostureWalker feeds walker_v2.
        swing_height: foot clearance target (m) of the foot terms (None = SWING_HEIGHT).
        slip_w: weight of an extra planted-foot slip penalty |v_foot|^2 (always on, also when standing / pivoting); 0 = off.

        Opt-in stair mode (Phase 4 stair agent; defaults keep everything above bit for bit):
        foot_scan: append foot_scan_obs (FOOT_SCAN_DIM numbers: the ground ahead of / under each foot relative to its sole)
            to the observation (actor and critic); the actor's copy gets 1 cm noise with obs_noise.
        climb_rand: with climb_curr, the fraction of episode ends whose next level is drawn uniformly (every rise is seen
            from the start, the curriculum keeps the rest).
        air_time_w: reward per landing of a foot after a single-support swing, air_time_w * clip(air time - 0.25 s,
            -0.25, 0.25), on walking / turning commands (a stepping gait is found from scratch); 0 = off.
            air_time_thr replaces the 0.25 s threshold (0 = every single-support swing pays, up to 0.25 s).
        gait_clock: gait period (s) of a legged_gym / unitree_rl_gym style phase clock (0 = off; needs foot_scan). The
            observation gets sin/cos of each leg's phase (legs 0.5 apart; zero when the command is to stand) after the
            foot scan; rewards: +1/s per foot whose contact matches the clock (stance = leg phase < 0.55; standing: both
            feet down), -20 (foot height over local ground - max(0.08, rise ahead + 0.05))^2 for a clock-swing foot, alive
            0.15, -1 (hip roll^2 + hip yaw^2). The phase starts at a random value each episode and runs freely.
        stair_cmds: fraction of command draws in the stair command-following mode: the facing is held and the speed along it
            switches every 0.4-2.5 s between stop (30 %), creep 0.1-0.25 m/s (25 %), normal 0.3-0.5 (30 %) and back-up
            -0.1..-0.25 (15 %), on flat or mid-flight alike.
        overspeed_w: penalty -w * (relu(|v| - |v_cmd| - 0.15)^2 + 4 relu(|v| - 0.6)^2) on the horizontal root speed.
        stop_w: reward w * exp(-|v|^2 / 0.01) while commanded to stand with both feet down (standing still, also on a tread)."""
        self.robot, self.terrain, self.n, self.history = robot, terrain, n, history
        self.sim2real = sim2real
        self.randomize = bool(randomize or sim2real)
        if real_contact:
            robot.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            robot.model.opt.impratio = 5.0
        self.sim = GpuSim(robot, n, device, nconmax=nconmax, njmax=njmax, per_world=self.randomize)
        self.friction_scale = torch.ones(n, device=torch.device(device))
        self.strength_scale = torch.ones(n, device=torch.device(device))
        self.late = torch.zeros(n, dtype=torch.bool, device=torch.device(device))  # commands applied one tick late
        self.delay_ticks = torch.zeros(n, dtype=torch.long, device=torch.device(device))  # 0/1/2 ticks for sim2real
        self.pending = torch.zeros(n, robot.nu, device=torch.device(device))
        self.pending2 = torch.zeros(n, robot.nu, device=torch.device(device))
        self.prev2_action = torch.zeros(n, robot.nu, device=torch.device(device))
        self.dev = self.sim.qpos.device
        self.dt = robot.physics.control_dt
        self.nu = robot.nu
        self.foot_scan, self.climb_rand, self.air_time_w = bool(foot_scan), float(climb_rand), float(air_time_w)
        self.air_time_thr = float(air_time_thr)
        self.gait_clock = float(gait_clock)
        self.stair_cmds, self.overspeed_w, self.stop_w = float(stair_cmds), float(overspeed_w), float(stop_w)
        self.trench_fail = float(trench_fail)
        self.gap_cross_w = float(gap_cross_w)
        self.mc_agile = bool(mc_agile)
        self.human_amp_clean = bool(human_amp_clean)
        self.rsi_lib = rsi_lib
        self.rsi_prob = float(rsi_prob)
        self.wall_rsi_prob = float(wall_rsi_prob)
        self.long_horizon = bool(long_horizon)
        self.recovery_mode = bool(recovery_mode)
        self.is_fallen = torch.zeros(n, dtype=torch.bool, device=torch.device(device))
        self.was_fallen = torch.zeros(n, dtype=torch.bool, device=torch.device(device))
        self.fallen_steps = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.upright_rec_steps = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.last_fallen_zone = torch.zeros(n, dtype=torch.bool, device=torch.device(device))
        self.fall_peak_vz = torch.zeros(n, device=torch.device(device))
        self.land_timer = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.land_peak_vz = torch.zeros(n, device=torch.device(device))
        self.knockdown_step = torch.full((n,), 999999, dtype=torch.long, device=torch.device(device))
        self.knockdown_grace = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.getup_count = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.post_agile_steps = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.prev_stand_g = torch.zeros(n, device=torch.device(device))
        self.assist_scale = 0.0  # HoST global cap multiplier (ALWAYS 0.0 at eval!)
        self.host_fmax = torch.full((n,), 360.0, device=torch.device(device))  # per-env HoST PD gantry cap (N) -> decays to 0.0 N!
        self.anchor_ok = torch.ones(n, dtype=torch.bool, device=torch.device(device))
        self.head_slam_now = torch.zeros(n, dtype=torch.bool, device=torch.device(device))
        self.overspeed_margin, self.overspeed_hard = float(overspeed_margin), float(overspeed_hard)
        self.stair_ep = torch.zeros(n, dtype=torch.bool, device=torch.device(device))
        self.stair_left = torch.zeros(n, dtype=torch.long, device=torch.device(device))
        self.phase = torch.zeros(n, device=torch.device(device))
        if self.foot_scan:  # opt-in (stair agent): the base LocoEnv's only extra observation
            assert type(self).EXTRA_OBS == 0, "foot_scan is for the plain LocoEnv"
            self.EXTRA_OBS = FOOT_SCAN_DIM + (4 if self.gait_clock > 0 else 0)
        self.obs_dim, self.priv_dim = (d + self.EXTRA_OBS for d in obs_dims(self.nu))
        self.tile_m = float(getattr(terrain, 'tile_m', TILE * BLOCK_METRES))
        self.spawn_jitter, self.edge_margin = 0.25, 0.6
        self.max_steps = int(episode_s / self.dt)
        self.ep_max_steps = torch.full((n,), self.max_steps, dtype=torch.long, device=self.dev)
        self.push, self.max_speed, self.fall_penalty = push, max_speed, fall_penalty
        self.payload, self.blind_frac, self.scan_noise = payload, blind, scan_noise
        self.being_gate = being_gate
        self.push_every = tuple(push_every)
        self.push_scale = torch.ones(n, device=torch.device(device))  # per robot, times push (a stage's own shoves)
        self.glimpse = None if glimpse is None else (max(1, round(glimpse[0] / robot.physics.control_dt)), glimpse[1] / robot.physics.control_dt)
        self.stand = stand_height(robot)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        f = dict(dtype=torch.float32, device=self.dev)
        self.init_qpos = torch.tensor(robot.init_qpos, **f)
        self.default_q, self.qadr, self.vadr = self.sim.default_q, self.sim.qadr, self.sim.vadr
        self.heights = torch.tensor(terrain.heights, **f)
        self.lava_map = (
            torch.tensor(terrain.lava_map, dtype=torch.bool, device=self.dev)
            if getattr(terrain, "lava_map", None) is not None
            else None
        )
        self.cell = terrain.cell
        gb = getattr(terrain, "goal_bank", None)
        self.goal_bank = torch.tensor(gb, **f) if gb is not None else None
        self.lh_level = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.lh_goal = torch.zeros(n, 2, **f)
        self.lh_prev_dist = torch.zeros(n, **f)
        self.lh_reached = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.lh_max_dist = torch.zeros(n, **f)
        self.ep_spawn_z = torch.zeros(n, **f)
        self.spawn = torch.tensor(terrain.spawn, **f)  # [level, col, 3]
        self.levels, self.cols = self.spawn.shape[:2]
        self.grid = scan_grid(self.dev)
        m = robot.model
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        self.torso = names.index("torso_link")
        _lh = names.index("revo2_left_hand") if "revo2_left_hand" in names else names.index("left_wrist_yaw_link")
        _rh = names.index("revo2_right_hand") if "revo2_right_hand" in names else names.index("right_wrist_yaw_link")
        self.hand_bodies = torch.tensor([_lh, _rh], device=self.dev)
        self.xpos = wp.to_torch(self.sim.d.xpos)
        self.feet = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES], device=self.dev)
        self.site = wp.to_torch(self.sim.d.site_xpos)
        self.xquat = wp.to_torch(self.sim.d.xquat)
        d0 = mujoco.MjData(m)
        d0.qpos[:] = robot.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.feet[0]), 2])  # foot-site height when the sole is on the ground
        self.down = torch.tensor([0.0, 0.0, -1.0], **f).expand(n, 3)
        # per-joint posture allowance for standing, walking and running; soft joint limits (90 % of the range)
        std = lambda table: torch.tensor([next(v for frag, v in table if frag == "." or frag in nm) for nm in robot.joint_names], **f)
        self.pose_std = torch.stack([std(POSE_STD[k]) for k in ("standing", "walking", "running")])
        lo, hi = torch.tensor(robot.target_lo, **f), torch.tensor(robot.target_hi, **f)
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.9
        self.soft_lo, self.soft_hi = mid - half, mid + half
        self.q0 = self.default_q
        self._warm = wp.to_torch(self.sim.d.qacc_warmstart) if hasattr(self.sim.d, "qacc_warmstart") else None
        z = lambda *s: torch.zeros(*s, **f)
        self.vel_w, self.facing, self.speed = z(n, 2), z(n), z(n)
        self.last_action, self.air_time, self.peak = z(n, self.nu), z(n, 2), z(n, 2)
        self.foot_xy = z(n, 2, 2)
        self.was_down = torch.ones(n, 2, dtype=torch.bool, device=self.dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.prev_g_root = z(n)
        self.was_over_gap = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.gap_launch_xy = z(n, 2)
        self.stall_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.stall_anchor = z(n, 2)
        self.last_agile_zone = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.path_origin = z(n, 2)
        self.path_dir = torch.tensor([1.0, 0.0], **f).expand(n, 2).clone()
        self.max_wall_z = z(n)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.next_push = torch.full((n,), 10**9, dtype=torch.long, device=self.dev)
        self.level = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.col = torch.arange(n, device=self.dev) % self.cols
        self.start, self.travel = z(n, 2), z(n)
        self.hist = z(n, history, self.obs_dim)
        self.tobs_dim = self.obs_dim + HIDDEN_DIM
        self.thist = z(n, history, self.tobs_dim)
        self.load = z(n, 3)
        self.is_blind = torch.zeros(n, dtype=torch.bool, device=self.dev)  # the scan reads zero right now
        self.ep_blind = torch.zeros(n, dtype=torch.bool, device=self.dev)  # ... for the whole episode
        self.dark = torch.zeros(n, dtype=torch.bool, device=self.dev)  # ... between glimpses
        self.glimpse_left = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.xfrc = wp.to_torch(self.sim.d.xfrc_applied)  # (n, nbody, 6): force then torque on each body
        self.ep_ret, self.ep_len = z(n), z(n)
        self.done_ret, self.done_len = [], []
        self.terms: dict[str, float] = {}
        self.turn_cmds, self.turn_max, self.fine_track = float(turn_cmds), float(turn_max), float(fine_track)
        self.action_rate_w = action_rate_w
        self.turn_ep = torch.zeros(n, dtype=torch.bool, device=self.dev)  # this command was drawn in the turning mode
        self.yaw_rate, self.jump_rate = z(n), z(n)  # facing target rotation (rad/s) and jumps per second
        self.hand_payload = float(hand_payload)
        self.turn_lin = float(turn_lin)
        self.resample_steps = max(1, int(resample_s / self.dt))
        self.turn_delay = float(turn_delay)
        self.turn_wait = torch.zeros(n, dtype=torch.long, device=self.dev)  # control ticks before a paused turn starts
        self.turn_jump = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.upper_hold = None
        if upper_hold is not None:
            idx = torch.tensor(upper_hold["idx"], device=self.dev)
            sc = self.sim.scale[idx]
            ta = (torch.tensor(upper_hold["a"], **f) - self.default_q[idx]) / sc
            tb = (torch.tensor(upper_hold["b"], **f) - self.default_q[idx]) / sc
            kp = torch.tensor(robot.kp, **f)[idx]
            self.upper_hold = dict(idx=idx, a=ta, b=tb, ff=bool(upper_hold.get("ff", True)), kps=kp * sc,
                                   vidx=self.vadr[idx], waist=(idx == 12))
            self.hold_target = ta.repeat(n, 1)
            self.bias = wp.to_torch(self.sim.d.qfrc_bias)
        # ---- opt-in smooth-locomotion mode (see the docstring); defaults off
        self.safety_filter, self.jerk_w, self.obs_noise = bool(safety_filter), float(jerk_w), bool(obs_noise)
        self.start_cmds, self.upper_rand, self.upper_move = float(start_cmds), float(upper_rand), float(upper_move)
        self.arm_obs_mask = float(arm_obs_mask)
        self.slip_w = float(slip_w)
        self.upper_rest = float(upper_rest)  # upper_rand: share of holds exactly at the default (rest) pose
        # opt-in (climb agent): body_contact_w = penalty per step while a non-foot, non-hand robot geom touches the
        # world (a shin / knee on a riser, as real_env's body-contact rule); body_contact_fail = seconds of continuous
        # such contact that end the episode as a fall (real_env: 0.2 s). 0 = off.
        self.body_contact_w, self.body_contact_fail = float(body_contact_w), float(body_contact_fail)
        self.bc_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.bc_now = torch.zeros(n, dtype=torch.bool, device=self.dev)
        # opt-in (climb agent): stumble_w = penalty per step while a foot touches the world with a near-horizontal contact
        # normal (|n_z| < 0.5: a toe / sole edge against a riser face). 0 = off.
        self.stumble_w = float(stumble_w)
        # opt-in (climb agent): clear_ahead = 1 makes the swing-foot height target terrain-aware: swing_height + the rise of
        # the ground 0.1-0.3 m ahead of each foot (along the robot's heading) over the ground under it (0..0.35 m). 0 = off.
        self.clear_ahead = float(clear_ahead)
        # opt-in (climb agent): apex_w = reward per second per swinging foot for its height over the ground under it,
        # relative to the rise ahead of it (0.1-0.3 m along the heading) + 4 cm, capped at 1, only where a rise > 3 cm is
        # ahead (lift the swing foot over the tread edge); stepup_w = reward per landing for each 10 cm of change between the
        # ground under the foot at take-off and at touch-down (a step up or down a tread). 0 = off.
        self.apex_w, self.stepup_w = float(apex_w), float(stepup_w)
        self.lift_g = torch.zeros(n, 2, device=self.dev)
        if self.body_contact_w > 0 or self.body_contact_fail > 0 or self.stumble_w > 0:
            self._setup_body_contact(robot)
        # opt-in (climb agent): curriculum by the farthest (Chebyshev) distance from the tile centre reached this episode:
        # promote past climb_curr m without a fall, demote on a fall or (walking commands) under half of it. 0 = off.
        self.climb_curr = float(climb_curr)
        self.climb_keep_on_fall = float(climb_keep_on_fall)  # 1: a fall alone does not demote (only getting nowhere does)
        self.max_r = torch.zeros(n, device=self.dev)
        self.swing_height = SWING_HEIGHT if swing_height is None else float(swing_height)
        if self.safety_filter:
            from .safety import SafetyConfig
            self.safety_cfg = SafetyConfig()
            self.f_body = z(n, self.nu)
        self.start_ep = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.start_wait = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.start_v, self.start_dv = z(n), z(n)
        self.arm_masked = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.hold_on = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.ms_sum, self.ms_walk, self.ms_cnt, self.ms_wcnt = z(()), z(()), z(()), z(())
        self.prev_sent = z(n, self.nu)
        if self.upper_rand > 0:
            assert upper_hold is None, "upper_rand and upper_hold are exclusive"
            idx = torch.tensor([12] + list(range(15, 29)), device=self.dev)
            sc = self.sim.scale[idx]
            kp = torch.tensor(robot.kp, **f)[idx]
            lo = torch.tensor([b[0] for b in UPPER_RAND_BOX], **f)
            hi = torch.tensor([b[1] for b in UPPER_RAND_BOX], **f)
            self.upper_hold = dict(idx=idx, a=None, b=None, ff=True, kps=kp * sc, vidx=self.vadr[idx], waist=(idx == 12),
                                   sc=sc, lo=(lo - self.default_q[idx]) / sc, hi=(hi - self.default_q[idx]) / sc)
            self.hold_target, self.hold_goal = z(n, len(idx)), z(n, len(idx))
            self.hold_rate = z(n, 1)
            self.bias = wp.to_torch(self.sim.d.qfrc_bias)
        self.hand_body = names.index("right_wrist_yaw_link") if hand_payload > 0 else -1
        self.reset_all()

    def _setup_body_contact(self, robot) -> None:
        import numpy as np
        m = robot.model
        root = m.body_rootid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")]
        gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
        on_robot = m.body_rootid[m.geom_bodyid] == root
        coll = (m.geom_contype | m.geom_conaffinity) > 0
        is_hand = (m.geom_contype & 2) > 0  # revo2.BIT_HAND
        bname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "" for b in m.geom_bodyid]
        hand_body = np.array([any(k in b for k in ("wrist", "hand", "palm", "thumb", "index", "middle", "ring", "pinky")) for b in bname])
        foot = np.array([("_foot" in g) or ("ankle_roll" in b) for g, b in zip(gname, bname)])
        rb = on_robot & coll & ~is_hand & ~hand_body & ~foot
        self.g_robot_body = torch.tensor(rb, device=self.dev)
        self.g_env = torch.tensor(~on_robot & coll, device=self.dev)
        self.g_foot = torch.tensor(on_robot & coll & foot & ~is_hand & ~hand_body, device=self.dev)
        self.con_frame = wp.to_torch(self.sim.d.contact.frame)
        self.con_geom = wp.to_torch(self.sim.d.contact.geom)
        self.con_world = wp.to_torch(self.sim.d.contact.worldid)
        self.nacon = wp.to_torch(self.sim.d.nacon)
        print(f"body contact: {int(rb.sum())} robot body geoms watched, {int((~on_robot & coll).sum())} world geoms", flush=True)

    def _body_contact(self) -> torch.Tensor:
        na = self.con_geom.shape[0]
        valid = torch.arange(na, device=self.dev) < self.nacon[0]
        g0, g1 = self.con_geom[:, 0].long(), self.con_geom[:, 1].long()
        bad = valid & ((self.g_robot_body[g0] & self.g_env[g1]) | (self.g_robot_body[g1] & self.g_env[g0]))
        return torch.zeros(self.n, dtype=torch.long, device=self.dev).index_add_(0, self.con_world.long().clamp(0, self.n - 1), bad.long()) > 0

    # ------------------------------------------------------------------ helpers
    def _rand(self, *shape, lo=-1.0, hi=1.0):
        return torch.rand(*shape, device=self.dev, generator=self.gen) * (hi - lo) + lo

    def _sample_commands(self, ids: torch.Tensor) -> None:
        k = len(ids)
        heading = self._rand(k, lo=-math.pi, hi=math.pi)
        speed = self._rand(k, lo=0.3, hi=self.max_speed)
        u = self._rand(k, lo=0, hi=1)
        # mostly walk the way you face; sometimes move sideways or backwards while facing elsewhere; sometimes stand
        offset = torch.where(u < 0.75, torch.zeros_like(u), self._rand(k, lo=-math.pi, hi=math.pi))
        speed = torch.where((u >= 0.75) & (u < 0.9), speed.clamp(max=1.0) * 0.5, speed)
        speed = torch.where(u >= 0.9, torch.zeros_like(speed), speed)
        _t = getattr(self, "terrain", None)
        if _t is not None and hasattr(_t, "kinds"):
            _card_kinds = ("narrow_bridge", "drop_and_bridge", "wall_climb_2to3blk", "wall_climb_4to5blk",
                           "climb_1blk_mantle", "climb_full_1blk", "climb_multi_blk", "human_walk_sprint",
                           "gap_1to2blk", "gap_horiz_vert", "mountain_descent", "getup_recovery")
            _is_card = torch.zeros(k, dtype=torch.bool, device=self.dev)
            for _ci, _kname in enumerate(_t.kinds):
                if _kname in _card_kinds:
                    _is_card |= (self.col[ids] == _ci)
            if bool(_is_card.any()):
                _card = (torch.randint(0, 4, (k,), device=self.dev, generator=self.gen).float() * (math.pi * 0.5))
                heading = torch.where(_is_card, _card, heading)
                offset = torch.where(_is_card, torch.zeros_like(offset), offset)
                _sp_dir = self._rand(k, lo=0.75, hi=max(1.4, self.max_speed))
                speed = torch.where(_is_card, _sp_dir, speed)
                # Task-matched speed ranges (athletic sprint for 1-2 blk jumps, controlled jog for mountains/get-up!)
                for _ci, _kname in enumerate(_t.kinds):
                    _m = (self.col[ids] == _ci)
                    if not bool(_m.any()):
                        continue
                    if _kname == "gap_1to2blk":
                        speed = torch.where(_m, self._rand(k, lo=1.95, hi=max(2.65, self.max_speed)), speed)
                    elif _kname == "gap_horiz_vert":
                        speed = torch.where(_m, self._rand(k, lo=1.65, hi=max(2.45, self.max_speed)), speed)
                    elif _kname in ("climb_full_1blk", "climb_multi_blk"):
                        speed = torch.where(_m, self._rand(k, lo=1.15, hi=1.85), speed)
                    elif _kname == "mountain_descent":
                        speed = torch.where(_m, self._rand(k, lo=0.90, hi=1.55), speed)
                    elif _kname == "getup_recovery":
                        _gu_spd = torch.where(self.level[ids] >= 5, self._rand(k, lo=0.75, hi=1.10), torch.zeros_like(speed))
                        speed = torch.where(_m, _gu_spd, speed)
            if "human_walk_sprint" in _t.kinds:
                _is_ws = torch.zeros(k, dtype=torch.bool, device=self.dev)
                for _ci, _kname in enumerate(_t.kinds):
                    if _kname == "human_walk_sprint":
                        _is_ws |= (self.col[ids] == _ci)
                if bool(_is_ws.any()):
                    # Clean 3-regime mix: 35% natural walk (0.55-1.05), 25% brisk jog (1.1-1.6), 40% athletic sprint (1.8-2.6)
                    _rw = self._rand(k, lo=0.0, hi=1.0)
                    _sp_ws = torch.where(_rw < 0.35, self._rand(k, lo=0.55, hi=1.05),
                             torch.where(_rw < 0.60, self._rand(k, lo=1.10, hi=1.60),
                                         self._rand(k, lo=1.80, hi=max(2.0, self.max_speed))))
                    speed = torch.where(_is_ws, _sp_ws, speed)
        self.facing[ids] = heading
        self.speed[ids] = speed
        self.vel_w[ids] = torch.stack([torch.cos(heading + offset), torch.sin(heading + offset)], 1) * speed[:, None]
        if hasattr(self, "path_origin"):
            self.path_origin[ids] = self.sim.qpos[ids, :2]
            _d = torch.stack([torch.cos(heading + offset), torch.sin(heading + offset)], 1)
            self.path_dir[ids] = _d
        if self.turn_cmds > 0:
            self._turn_commands(ids, offset)
        if self.start_cmds > 0:
            self._start_commands(ids)
        if self.stair_cmds > 0:
            self._stair_commands(ids)

    def _stair_speed(self, k: int) -> torch.Tensor:
        u = self._rand(k, lo=0, hi=1)
        v = torch.zeros(k, device=self.dev)
        v = torch.where((u >= 0.30) & (u < 0.55), self._rand(k, lo=0.10, hi=0.25), v)
        v = torch.where((u >= 0.55) & (u < 0.85), self._rand(k, lo=0.30, hi=0.50), v)
        return torch.where(u >= 0.85, self._rand(k, lo=-0.25, hi=-0.10), v)

    def _stair_commands(self, ids: torch.Tensor) -> None:
        """stair_cmds (opt-in): stop / creep / normal / back-up along a held facing, switching mid-flight."""
        k = len(ids)
        sel = self._rand(k, lo=0, hi=1) < self.stair_cmds
        self.stair_ep[ids] = sel
        if not bool(sel.any()):
            return
        self.turn_ep[ids] = self.turn_ep[ids] & ~sel
        self.start_ep[ids] = self.start_ep[ids] & ~sel
        zf = torch.zeros(k, device=self.dev)
        self.yaw_rate[ids] = torch.where(sel, zf, self.yaw_rate[ids])
        self.jump_rate[ids] = torch.where(sel, zf, self.jump_rate[ids])
        self.turn_wait[ids] = torch.where(sel, torch.zeros_like(self.turn_wait[ids]), self.turn_wait[ids])
        v = self._stair_speed(k)
        v = torch.where(self._rand(k, lo=0, hi=1) < 0.5, v.abs().clamp(min=0.25), v)   # half the draws start walking in
        self._set_stair_v(ids, sel, v)

    def _set_stair_v(self, ids, sel, v):
        dirn = torch.stack([torch.cos(self.facing[ids]), torch.sin(self.facing[ids])], 1)
        self.speed[ids] = torch.where(sel, v.abs(), self.speed[ids])
        self.vel_w[ids] = torch.where(sel[:, None], dirn * v[:, None], self.vel_w[ids])
        self.stair_left[ids] = torch.where(sel, (self._rand(len(ids), lo=0.4, hi=2.5) / self.dt).long(), self.stair_left[ids])

    def _stair_update(self) -> None:
        self.stair_left = self.stair_left - 1
        sw = (self.stair_ep & (self.stair_left <= 0)).nonzero().squeeze(-1)
        if len(sw):
            self._set_stair_v(sw, torch.ones(len(sw), dtype=torch.bool, device=self.dev), self._stair_speed(len(sw)))

    def _start_commands(self, ids: torch.Tensor) -> None:
        """start_cmds (opt-in): a fraction of the draws stand still for 0.3-2 s, then step or ramp to 0.15-0.8 m/s."""
        k = len(ids)
        sel = self._rand(k, lo=0, hi=1) < self.start_cmds
        zf = torch.zeros(k, device=self.dev)
        v = self._rand(k, lo=0.15, hi=0.8)
        ramp = self._rand(k, lo=0.0, hi=2.0)
        ramp = torch.where(self._rand(k, lo=0, hi=1) < 0.4, zf, ramp)
        self.start_ep[ids] = sel
        self.start_wait[ids] = torch.where(sel, (self._rand(k, lo=0.3, hi=2.0) / self.dt).long(), torch.zeros_like(self.start_wait[ids]))
        self.start_v[ids] = v
        self.start_dv[ids] = v * self.dt / ramp.clamp(min=self.dt)
        drift = sel & (self._rand(k, lo=0, hi=1) < 0.5)
        self.yaw_rate[ids] = torch.where(sel, torch.where(drift, self._rand(k, lo=-0.6, hi=0.6), zf), self.yaw_rate[ids])
        self.jump_rate[ids] = torch.where(sel, zf, self.jump_rate[ids])
        self.turn_wait[ids] = torch.where(sel, torch.zeros_like(self.turn_wait[ids]), self.turn_wait[ids])
        self.turn_jump[ids] = self.turn_jump[ids] & ~sel
        self.turn_ep[ids] = self.turn_ep[ids] & ~sel
        self.speed[ids] = torch.where(sel, zf, self.speed[ids])
        self.vel_w[ids] = torch.where(sel[:, None], torch.zeros_like(self.vel_w[ids]), self.vel_w[ids])

    def _start_update(self) -> None:
        st = self.start_ep
        go = st & (self.start_wait <= 0)
        self.start_wait = torch.where(st, (self.start_wait - 1).clamp(min=0), self.start_wait)
        sp = torch.where(go, torch.minimum(self.speed + self.start_dv, self.start_v), self.speed)
        sp = torch.where(st & ~go, torch.zeros_like(sp), sp)
        self.speed = sp
        dirn = torch.stack([torch.cos(self.facing), torch.sin(self.facing)], 1)
        self.vel_w = torch.where(st[:, None], dirn * sp[:, None], self.vel_w)

    def _upper_pose(self, k: int) -> torch.Tensor:
        """upper_rand: k random carry / reach poses (action units, wbc.UPPER order)."""
        h = self.upper_hold
        u = self._rand(k, 15, lo=0.0, hi=1.0)
        a = h["lo"] + u * (h["hi"] - h["lo"])
        q = a * h["sc"] + self.default_q[h["idx"]]
        mir = self._rand(k, lo=0, hi=1) < 0.5
        sg = torch.tensor(UPPER_MIRROR, device=self.dev)
        qr = torch.where(mir[:, None], q[:, 1:8] * sg, q[:, 8:15])
        q = torch.cat([q[:, :1], q[:, 1:8], qr], 1)
        return (q - self.default_q[h["idx"]]) / h["sc"]

    def _upper_update(self) -> None:
        h = self.upper_hold
        new = self.hold_on & (self._rand(self.n, lo=0, hi=1) < self.upper_move * self.dt)
        if self.upper_move > 0:
            self.hold_goal = torch.where(new[:, None], self._upper_pose(self.n), self.hold_goal)
            self.hold_rate = torch.where(new[:, None], self._rand(self.n, 1, lo=0.005, hi=0.03), self.hold_rate)
        step = self.hold_rate / h["sc"]
        self.hold_target = self.hold_target + (self.hold_goal - self.hold_target).clamp(-step, step)

    def _turn_commands(self, ids: torch.Tensor, offset: torch.Tensor) -> None:
        """Turning mode (opt-in): replace a fraction turn_cmds of the draws just made."""
        k = len(ids)
        sel = self._rand(k, lo=0, hi=1) < self.turn_cmds
        u = self._rand(k, lo=0, hi=1)
        pivot, slow = sel & (u < 0.35), sel & (u >= 0.35) & (u < 0.65)
        speed = self.speed[ids]
        speed = torch.where(slow, self._rand(k, lo=0.1, hi=0.4), speed)
        speed = torch.where(pivot, torch.zeros_like(speed), speed)
        offset = torch.where(slow & (self._rand(k, lo=0, hi=1) < 0.75), torch.zeros_like(offset), offset)
        # how the facing target moves: rotating (0-2 rad/s, either way), jumping now and then, or fixed
        v = self._rand(k, lo=0, hi=1)
        rate = self._rand(k, lo=0.0, hi=2.0) * torch.where(self._rand(k) < 0, -1.0, 1.0)
        rotating = sel & (v < 0.45)
        speed = torch.where(rotating, speed.clamp(max=0.8), speed)
        self.yaw_rate[ids] = torch.where(rotating, rate, torch.zeros_like(rate))
        self.jump_rate[ids] = torch.where(sel & (v >= 0.45) & (v < 0.8), torch.full_like(rate, 0.3), torch.zeros_like(rate))
        if self.turn_delay > 0:  # some turns start from a settled stance after a pause
            late = sel & (self._rand(k, lo=0, hi=1) < self.turn_delay)
            self.turn_wait[ids] = torch.where(late, (self._rand(k, lo=0.5, hi=3.0) / self.dt).long(), torch.zeros_like(self.turn_wait[ids]))
            self.turn_jump[ids] = late & ~rotating
            speed = torch.where(late, torch.zeros_like(speed), speed)
        heading = self.facing[ids]
        self.turn_ep[ids] = sel
        self.speed[ids] = speed
        self.vel_w[ids] = torch.stack([torch.cos(heading + offset), torch.sin(heading + offset)], 1) * speed[:, None]

    def _turn_update(self) -> None:
        """Move the facing targets of the turning mode (and the walk directions with them) by one control tick."""
        go = self.turn_wait <= 0
        d = self.yaw_rate * self.dt * go.float()
        jump = (self._rand(self.n, lo=0, hi=1) < self.jump_rate * self.dt) & go
        if self.turn_delay > 0:  # the paused turns: one big jump of the facing target when the pause ends
            first = self.turn_jump & (self.turn_wait == 1)
            big = self._rand(self.n, lo=0.5, hi=math.pi) * torch.where(self._rand(self.n) < 0, -1.0, 1.0)
            d = d + torch.where(first, big, torch.zeros_like(d))
            self.turn_wait = (self.turn_wait - 1).clamp(min=0)
        d = d + torch.where(jump, self._rand(self.n, lo=-math.pi, hi=math.pi), torch.zeros_like(d))
        f = self.facing + d
        self.facing = torch.atan2(torch.sin(f), torch.cos(f))
        c, s = torch.cos(d), torch.sin(d)
        vx, vy = self.vel_w[:, 0].clone(), self.vel_w[:, 1].clone()
        self.vel_w = torch.stack([c * vx - s * vy, s * vx + c * vy], 1)

    def _spawn_yaw(self, ids: torch.Tensor) -> torch.Tensor:
        k = len(ids)
        yaw = self.facing[ids] + self._rand(k, lo=-0.5, hi=0.5)
        if self.turn_cmds > 0:  # turning mode: mostly anywhere around the facing target
            wide = self.turn_ep[ids] & (self._rand(k, lo=0, hi=1) < 0.7) & (self.turn_wait[ids] == 0)
            yaw = torch.where(wide, self.facing[ids] + self._rand(k, lo=-math.pi, hi=math.pi), yaw)
        return yaw

    def _hold_upper(self, action: torch.Tensor) -> torch.Tensor:
        h = self.upper_hold
        tgt = self.hold_target
        if h["ff"]:  # hold the pose against gravity: the PD target is offset by the bias torque it must supply
            ff = (self.bias[:, h["vidx"]] / h["kps"]).clamp(-1.0, 1.0)
            tgt = tgt + torch.where(h["waist"], torch.zeros_like(ff), ff)
        out = action.clone()
        if self.upper_rand > 0:
            out[:, h["idx"]] = torch.where(self.hold_on[:, None], tgt, out[:, h["idx"]])
        else:
            out[:, h["idx"]] = tgt
        return out

    def _reset(self, ids: torch.Tensor) -> None:
        k = len(ids)
        if k == 0:
            return
        if self.upper_hold is not None and self.upper_rand > 0:
            self.hold_on[ids] = self._rand(k, lo=0.0, hi=1.0) < self.upper_rand
            goal = self._upper_pose(k)
            rest = self._rand(k, lo=0.0, hi=1.0) < self.upper_rest  # (default a quarter) held exactly at the default (rest) pose, as FlankTeacher
            goal = torch.where(rest[:, None], torch.zeros_like(goal), goal)
            raise_ = self._rand(k, lo=0.0, hi=1.0) < 0.3  # start at the default pose and raise the arms to the goal
            self.hold_goal[ids] = goal
            self.hold_target[ids] = torch.where(raise_[:, None], torch.zeros_like(goal), goal)
            self.hold_rate[ids] = self._rand(k, 1, lo=0.005, hi=0.03)
        elif self.upper_hold is not None:
            u = self._rand(k, 1, lo=0.0, hi=1.0)
            self.hold_target[ids] = self.upper_hold["a"] + u * (self.upper_hold["b"] - self.upper_hold["a"])
        if self.arm_obs_mask > 0:
            self.arm_masked[ids] = self._rand(k, lo=0.0, hi=1.0) < self.arm_obs_mask
        self._sample_commands(ids)
        sp = self.spawn[self.level[ids], self.col[ids]]
        qpos = self.init_qpos.repeat(k, 1)
        qpos[:, 0:2] = sp[:, 0:2] + self._rand(k, 2, lo=-self.spawn_jitter, hi=self.spawn_jitter)
        qpos[:, 2] = self.stand + sp[:, 2] + self._rand(k, lo=0.01, hi=0.05)
        yaw = self._spawn_yaw(ids)
        qpos[:, 3], qpos[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        qpos[:, 4:6] = 0.0
        self.sim.qpos[ids] = qpos
        self.sim.qvel[ids] = 0.0
        if self.randomize:
            lo_f, hi_f = (0.45, 1.35) if self.sim2real else (0.5, 1.25)
            lo_s, hi_s = (0.80, 1.20) if self.sim2real else (0.85, 1.15)
            self.friction_scale[ids] = self._rand(k, lo=lo_f, hi=hi_f)
            self.strength_scale[ids] = self._rand(k, lo=lo_s, hi=hi_s)
            self.sim.randomise(ids, self.friction_scale[ids], self.strength_scale[ids])
            self.late[ids] = self._rand(k, lo=0.0, hi=1.0) < 0.5
            self.delay_ticks[ids] = self.late[ids].long()  # 0-20ms real Unitree G1 DDS link latency
            self.pending[ids] = 0.0
            self.pending2[ids] = 0.0
        self.prev2_action[ids] = 0.0
        if self.safety_filter:  # the filter starts at the default pose (and the held upper pose, as real_env's sword)
            fb = torch.zeros(k, self.nu, device=self.dev)
            if self.upper_hold is not None:
                hi_ = self.upper_hold["idx"]
                fb[:, hi_] = torch.where(self.hold_on[ids, None], self.hold_target[ids], fb[:, hi_])
            self.f_body[ids] = fb
            self.prev_sent[ids] = fb
        self.sim.ctrl[ids, :self.nu] = qpos[:, self.qadr].clamp(self.sim.lo, self.sim.hi)
        if self.sim.ctrl.shape[1] > self.nu:
            self.sim.ctrl[ids, self.nu:] = 0.0
        if self._warm is not None:
            self._warm[ids] = 0.0
        self.last_action[ids], self.air_time[ids], self.peak[ids], self.steps[ids] = 0.0, 0.0, 0.0, 0
        self.bc_steps[ids] = 0
        self.lift_g[ids] = sp[:, 2:3].expand(-1, 2)
        if self.gait_clock > 0:
            self.phase[ids] = self._rand(k, lo=0.0, hi=1.0)
        self.max_r[ids] = 0.0
        self.fresh[ids], self.was_down[ids] = True, True
        self.prev_g_root[ids] = self.spawn[self.level[ids], self.col[ids], 2]
        self.was_over_gap[ids] = False
        self.gap_launch_xy[ids] = self.sim.qpos[ids, :2]
        self.stall_steps[ids] = 0
        self.stall_anchor[ids] = self.sim.qpos[ids, :2]
        self.last_agile_zone[ids] = False
        self.is_fallen[ids] = False
        self.was_fallen[ids] = False
        self.fallen_steps[ids] = 0
        self.upright_rec_steps[ids] = 0
        self.last_fallen_zone[ids] = False
        self.fall_peak_vz[ids] = 0.0
        self.land_timer[ids] = 0
        self.land_peak_vz[ids] = 0.0
        self.knockdown_step[ids] = 999999
        self.knockdown_grace[ids] = 0
        self.getup_count[ids] = 0
        self.post_agile_steps[ids] = 0
        self.prev_stand_g[ids] = self.spawn[self.level[ids], self.col[ids], 2]
        self.last_rsi_ids = None
        self.last_rsi_win = None
        if self.rsi_lib is not None and self.rsi_prob > 0.0 and len(ids) > 0:
            _t = getattr(self, "terrain", None)
            _ok_rsi = (self._rand(len(ids), lo=0.0, hi=1.0) < self.rsi_prob)
            if _t is not None and hasattr(_t, "kinds"):
                for _excl in ("wall_climb_2to3blk", "wall_climb_4to5blk", "climb_multi_blk", "real_mc_world", "drop_and_bridge", "mountain_descent", "getup_recovery"):
                    if _excl in _t.kinds:
                        _ok_rsi &= (self.col[ids] != _t.kinds.index(_excl))
            _rids = ids[_ok_rsi]
            if len(_rids) > 0:
                _rs = self.rsi_lib.sample_rsi(len(_rids))
                _tgt_yaw = self.facing[_rids]
                _hd = 0.5 * (_tgt_yaw - _rs["yaw"])
                _cz, _sz = torch.cos(_hd), torch.sin(_hd)
                _rq = _rs["quat"]
                _qrot = torch.stack([
                    _cz*_rq[:, 0] - _sz*_rq[:, 3],
                    _cz*_rq[:, 1] - _sz*_rq[:, 2],
                    _cz*_rq[:, 2] + _sz*_rq[:, 1],
                    _cz*_rq[:, 3] + _sz*_rq[:, 0],
                ], dim=1)
                _qrot = _qrot / _qrot.norm(dim=1, keepdim=True).clamp(min=1e-6)
                _sp_z = self.spawn[self.level[_rids], self.col[_rids], 2]
                self.sim.qpos[_rids, 2] = _sp_z + _rs["root_z"]
                self.sim.qpos[_rids, 3:7] = _qrot
                self.sim.qpos[_rids[:, None], self.qadr[None, :]] = _rs["q"]
                _vl = _rs["v_local"]
                _qw, _qx, _qy, _qz = _qrot[:, 0], _qrot[:, 1], _qrot[:, 2], _qrot[:, 3]
                _tx = 2.0 * (_qy * _vl[:, 2] - _qz * _vl[:, 1])
                _ty = 2.0 * (_qz * _vl[:, 0] - _qx * _vl[:, 2])
                _tz = 2.0 * (_qx * _vl[:, 1] - _qy * _vl[:, 0])
                _vw = torch.stack([
                    _vl[:, 0] + _qw * _tx + (_qy * _tz - _qz * _ty),
                    _vl[:, 1] + _qw * _ty + (_qz * _tx - _qx * _tz),
                    _vl[:, 2] + _qw * _tz + (_qx * _ty - _qy * _tx),
                ], dim=1)
                self.sim.qvel[_rids, 0:3] = _vw
                self.sim.qvel[_rids, 3:6] = _rs["w_local"]
                self.sim.qvel[_rids[:, None], self.vadr[None, :]] = _rs["qd"]
                _ms = _rs["speed_xy"].clamp(0.45, self.max_speed)
                self.speed[_rids] = _ms
                self.vel_w[_rids] = torch.stack([torch.cos(_tgt_yaw), torch.sin(_tgt_yaw)], dim=1) * _ms[:, None]
                self.sim.ctrl[_rids, :self.nu] = _rs['q'].clamp(self.sim.lo, self.sim.hi)
                if self.safety_filter:
                    self.f_body[_rids] = ((_rs['q'] - self.default_q) / self.sim.scale).clamp(-10.0, 10.0)
                    self.prev_sent[_rids] = self.f_body[_rids]
                if "win_frames" in _rs:
                    self.last_rsi_ids = _rids
                    self.last_rsi_win = _rs["win_frames"]

        if self.wall_rsi_prob > 0.0 and len(ids) > 0:
            _t = getattr(self, "terrain", None)
            if _t is not None and hasattr(_t, "kinds"):
                _is_w = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
                for _wk in ("wall_climb_2to3blk", "wall_climb_4to5blk", "climb_multi_blk"):
                    if _wk in _t.kinds:
                        _is_w |= (self.col[ids] == _t.kinds.index(_wk))
                _wids = ids[_is_w & (self._rand(len(ids), lo=0.0, hi=1.0) < self.wall_rsi_prob)]
                if len(_wids) > 0:
                    _ang_w = self.facing[_wids]
                    _r_off = self._rand(len(_wids), lo=1.45, hi=3.80)
                    _nx = self.sim.qpos[_wids, 0] + torch.cos(_ang_w) * _r_off
                    _ny = self.sim.qpos[_wids, 1] + torch.sin(_ang_w) * _r_off
                    _gz_w = self._ground(_nx[:, None], _ny[:, None])[:, 0]
                    self.sim.qpos[_wids, 0] = _nx
                    self.sim.qpos[_wids, 1] = _ny
                    self.sim.qpos[_wids, 2] = _gz_w + self.stand
                    _hw = 0.5 * _ang_w
                    self.sim.qpos[_wids, 3] = torch.cos(_hw)
                    self.sim.qpos[_wids, 4] = 0.0
                    self.sim.qpos[_wids, 5] = 0.0
                    self.sim.qpos[_wids, 6] = torch.sin(_hw)
                    self.sim.qpos[_wids[:, None], self.qadr[None, :]] = self.default_q[None, :]
                    self.sim.qvel[_wids, :] = 0.0
                    self.sim.ctrl[_wids, :self.nu] = self.default_q[None, :]
                    if self.safety_filter:
                        self.f_body[_wids] = 0.0
                        self.prev_sent[_wids] = 0.0
    
        # Phase 13A: Backward-chaining ledge-mantle resets on climb_full_1blk (L2..L5, 25%) — zero magic welds!
        if self.mc_agile and len(ids) > 0:
            _t = getattr(self, "terrain", None)
            if _t is not None and hasattr(_t, "kinds") and "climb_full_1blk" in _t.kinds:
                _c_c1 = _t.kinds.index("climb_full_1blk")
                _m_sel = (self.col[ids] == _c_c1) & (self.level[ids] >= 2) & (self._rand(len(ids), lo=0.0, hi=1.0) < 0.25)
                _mids = ids[_m_sel]
                if len(_mids) > 0:
                    _ang_m = self.facing[_mids]
                    # First block face is at r = 2.0 * BLOCK_METRES = 1.4646m; spawn crouched & reaching right at face or perched on lip!
                    _r_m = self._rand(len(_mids), lo=1.18, hi=1.52)
                    _mx = self.sim.qpos[_mids, 0] + torch.cos(_ang_m) * _r_m
                    _my = self.sim.qpos[_mids, 1] + torch.sin(_ang_m) * _r_m
                    _gz_m = self._ground(_mx[:, None], _my[:, None])[:, 0]
                    self.sim.qpos[_mids, 0] = _mx
                    self.sim.qpos[_mids, 1] = _my
                    self.sim.qpos[_mids, 2] = _gz_m + 0.62
                    _pit = self._rand(len(_mids), lo=0.22, hi=0.45)
                    _cy, _sy = torch.cos(0.5 * _ang_m), torch.sin(0.5 * _ang_m)
                    _cp, _sp = torch.cos(0.5 * _pit), torch.sin(0.5 * _pit)
                    self.sim.qpos[_mids, 3] = _cy * _cp
                    self.sim.qpos[_mids, 4] = -_sy * _sp
                    self.sim.qpos[_mids, 5] = _cy * _sp
                    self.sim.qpos[_mids, 6] = _sy * _cp
                    _qm = self.default_q[None, :].expand(len(_mids), -1).clone()
                    _qm[:, 0] = -0.85; _qm[:, 3] = 1.35; _qm[:, 4] = -0.50   # L crouch
                    _qm[:, 6] = -0.60; _qm[:, 9] = 1.15; _qm[:, 10] = -0.55  # R crouch
                    _qm[:, 14] = 0.25                                        # forward waist
                    _qm[:, 15] = -1.25; _qm[:, 18] = 0.75                    # L arm reaching onto block
                    _qm[:, 22] = -1.25; _qm[:, 25] = 0.75                    # R arm reaching onto block
                    _qm = _qm.clamp(self.sim.lo, self.sim.hi)
                    self.sim.qpos[_mids[:, None], self.qadr[None, :]] = _qm
                    self.sim.qvel[_mids, :] = 0.0
                    self.sim.qvel[_mids, 0] = torch.cos(_ang_m) * 0.9
                    self.sim.qvel[_mids, 1] = torch.sin(_ang_m) * 0.9
                    self.sim.qvel[_mids, 2] = 0.8
                    self.sim.ctrl[_mids, :self.nu] = _qm
                    if self.safety_filter:
                        self.f_body[_mids] = ((_qm - self.default_q) / self.sim.scale).clamp(-10.0, 10.0)
                        self.prev_sent[_mids] = self.f_body[_mids]

        # Phase 13-S1: Zero-Assist 6-Stage Backward-Chaining Get-Up Curriculum (L0 squat -> L1 kneel -> L2 all-fours -> L3 side -> L4 prone -> L5 supine+knockdown!)
        if self.recovery_mode and len(ids) > 0:
            _t = getattr(self, "terrain", None)
            _is_gu_col = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
            _is_rmc_col = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
            if _t is not None and hasattr(_t, "kinds"):
                for _ci_g, _kn_g in enumerate(_t.kinds):
                    if _kn_g == "getup_recovery":
                        _is_gu_col |= (self.col[ids] == _ci_g)
                    elif _kn_g == "real_mc_world":
                        _is_rmc_col |= (self.col[ids] == _ci_g)

            # L5: 20% walk->hard knockdown push, 80% flat supine/prone!
            _u_kd = self._rand(len(ids), lo=0.0, hi=1.0)
            _kd_sel = _is_gu_col & (self.level[ids] == 5) & (_u_kd < 0.20)
            if bool(_kd_sel.any()):
                _kdids = ids[_kd_sel]
                self.knockdown_step[_kdids] = torch.randint(60, 160, (len(_kdids),), device=self.dev, generator=self.gen)

            # All other getup_recovery envs + 10% of real_mc_world spawn in level-appropriate fallen/low pose!
            _fall_sel = (_is_gu_col & (~_kd_sel)) | (_is_rmc_col & (self._rand(len(ids), lo=0.0, hi=1.0) < 0.10))
            _fids = ids[_fall_sel]
            if len(_fids) > 0:
                nf = len(_fids)
                self.sim.qpos[_fids, 0] += self._rand(nf, lo=-0.85, hi=0.85)
                self.sim.qpos[_fids, 1] += self._rand(nf, lo=-0.85, hi=0.85)
                _fx = self.sim.qpos[_fids, 0]
                _fy = self.sim.qpos[_fids, 1]
                _ox = torch.tensor([0.0, 0.42, -0.42, 0.0, 0.0], device=self.dev)[None, :]
                _oy = torch.tensor([0.0, 0.0, 0.0, 0.42, -0.42], device=self.dev)[None, :]
                _gmax = self._ground(_fx[:, None] + _ox, _fy[:, None] + _oy).amax(1)
                _flvl = self.level[_fids]
                _has_lib = (self.rsi_lib is not None) and hasattr(self.rsi_lib, "sample_getup_rsi")

                def _apply_mocap(_sub_ids, _sub_gmax, _rz_lo, _rz_hi):
                    if len(_sub_ids) == 0:
                        return
                    _grs = self.rsi_lib.sample_getup_rsi(len(_sub_ids), rz_lo=_rz_lo, rz_hi=_rz_hi)
                    if _grs is None:
                        return
                    _tyaw = self._rand(len(_sub_ids), lo=-math.pi, hi=math.pi)
                    _hd = 0.5 * (_tyaw - _grs["yaw"])
                    _cz, _sz = torch.cos(_hd), torch.sin(_hd)
                    _rq = _grs["quat"]
                    _qrot = torch.stack([
                        _cz * _rq[:, 0] - _sz * _rq[:, 3],
                        _cz * _rq[:, 1] - _sz * _rq[:, 2],
                        _cz * _rq[:, 2] + _sz * _rq[:, 1],
                        _cz * _rq[:, 3] + _sz * _rq[:, 0],
                    ], dim=1)
                    _qrot = _qrot / _qrot.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    self.sim.qpos[_sub_ids, 2] = _sub_gmax + _grs["root_z"].clamp(min=0.14) + 0.03
                    self.sim.qpos[_sub_ids, 3:7] = _qrot
                    _qm2 = _grs["q"].clamp(self.sim.lo, self.sim.hi)
                    self.sim.qpos[_sub_ids[:, None], self.qadr[None, :]] = _qm2
                    self.sim.qvel[_sub_ids, :] = 0.0
                    self.sim.ctrl[_sub_ids, :self.nu] = _qm2
                    if self.safety_filter:
                        self.f_body[_sub_ids] = ((_qm2 - self.default_q) / self.sim.scale).clamp(-10.0, 10.0)
                        self.prev_sent[_sub_ids] = self.f_body[_sub_ids]

                def _apply_synth(_sub_ids, _sub_gmax, _mode_t):
                    ns = len(_sub_ids)
                    if ns == 0:
                        return
                    _yaw_s = self._rand(ns, lo=-math.pi, hi=math.pi)
                    _cy, _sy = torch.cos(0.5 * _yaw_s), torch.sin(0.5 * _yaw_s)
                    _ang_t = self._rand(ns, lo=1.42, hi=1.62)
                    _ct, _st = torch.cos(0.5 * _ang_t), torch.sin(0.5 * _ang_t)
                    # mode: 0=supine(back), 1=prone(stomach), 2=left side, 3=right side
                    _qx_l = torch.where(_mode_t == 2, -_st, torch.where(_mode_t == 3, _st, torch.zeros_like(_st)))
                    _qy_l = torch.where(_mode_t == 0, -_st, torch.where(_mode_t == 1, _st, torch.zeros_like(_st)))
                    _qw_l = _ct
                    _qsyn = torch.stack([_cy * _qw_l, _cy * _qx_l - _sy * _qy_l, _cy * _qy_l + _sy * _qx_l, _sy * _qw_l], dim=1)
                    _qsyn = _qsyn / _qsyn.norm(dim=1, keepdim=True).clamp(min=1e-6)
                    self.sim.qpos[_sub_ids, 2] = _sub_gmax + self._rand(ns, lo=0.17, hi=0.22)
                    self.sim.qpos[_sub_ids, 3:7] = _qsyn
                    _qs = (self.default_q[None, :] + self._rand(ns, self.nu, lo=-0.40, hi=0.40)).clamp(self.sim.lo, self.sim.hi)
                    self.sim.qpos[_sub_ids[:, None], self.qadr[None, :]] = _qs
                    self.sim.qvel[_sub_ids, :] = 0.0
                    self.sim.ctrl[_sub_ids, :self.nu] = _qs
                    if self.safety_filter:
                        self.f_body[_sub_ids] = ((_qs - self.default_q) / self.sim.scale).clamp(-10.0, 10.0)
                        self.prev_sent[_sub_ids] = self.f_body[_sub_ids]

                if _has_lib:
                    # L0: deep squat (0.46..0.60), L1: low kneel (0.34..0.48), L2: all-fours (0.22..0.36)
                    for _lv, (_r0, _r1) in ((0, (0.46, 0.60)), (1, (0.34, 0.48)), (2, (0.22, 0.36))):
                        _m = (_flvl == _lv)
                        _apply_mocap(_fids[_m], _gmax[_m], _r0, _r1)
                    # L3: 50% LAFAN1 low (0.10..0.26) + 50% synthetic Side (L/R)
                    _m3 = (_flvl == 3)
                    if bool(_m3.any()):
                        _u3 = self._rand(nf, lo=0.0, hi=1.0)
                        _m3a = _m3 & (_u3 < 0.50); _m3b = _m3 & (_u3 >= 0.50)
                        _apply_mocap(_fids[_m3a], _gmax[_m3a], 0.10, 0.26)
                        _apply_synth(_fids[_m3b], _gmax[_m3b], torch.randint(2, 4, (int(_m3b.sum()),), device=self.dev, generator=self.gen))
                    # L4: 35% LAFAN1 flat (0.04..0.22) + 65% synthetic Prone (stomach) & Side
                    _m4 = (_flvl == 4)
                    if bool(_m4.any()):
                        _u4 = self._rand(nf, lo=0.0, hi=1.0)
                        _m4a = _m4 & (_u4 < 0.35); _m4b = _m4 & (_u4 >= 0.35)
                        _apply_mocap(_fids[_m4a], _gmax[_m4a], 0.04, 0.22)
                        _m4_modes = torch.where(self._rand(int(_m4b.sum()), lo=0.0, hi=1.0) < 0.70,
                                                torch.ones(int(_m4b.sum()), dtype=torch.long, device=self.dev),
                                                torch.randint(2, 4, (int(_m4b.sum()),), device=self.dev, generator=self.gen))
                        _apply_synth(_fids[_m4b], _gmax[_m4b], _m4_modes)
                    # L5: 65% synthetic Supine (flat on back!) + 35% synthetic Prone!
                    _m5 = (_flvl >= 5)
                    if bool(_m5.any()):
                        _n5 = int(_m5.sum())
                        _m5_modes = torch.where(self._rand(_n5, lo=0.0, hi=1.0) < 0.65,
                                                torch.zeros(_n5, dtype=torch.long, device=self.dev),
                                                torch.ones(_n5, dtype=torch.long, device=self.dev))
                        _apply_synth(_fids[_m5], _gmax[_m5], _m5_modes)
                else:
                    _apply_synth(_fids, _gmax, torch.randint(0, 4, (nf,), device=self.dev, generator=self.gen))

                self.is_fallen[_fids] = True
                self.was_fallen[_fids] = True
                self.fallen_steps[_fids] = 5
                self.last_fallen_zone[_fids] = True
                self.prev_g_root[_fids] = _gmax
                self.prev_stand_g[_fids] = _gmax

        self.path_origin[ids] = self.sim.qpos[ids, :2]
        _vnorm = self.vel_w[ids].norm(dim=1, keepdim=True).clamp(min=1e-4)
        self.path_dir[ids] = torch.where(self.speed[ids, None] > 0.1, self.vel_w[ids] / _vnorm,
                                         torch.stack([torch.cos(self.facing[ids]), torch.sin(self.facing[ids])], 1))
        self.max_wall_z[ids] = self.sim.qpos[ids, 2]
        self.ep_spawn_z[ids] = self.sim.qpos[ids, 2] - self.stand
        if self.long_horizon and self.goal_bank is not None:
            _rk = torch.randint(0, self.goal_bank.shape[1], (len(ids),), device=self.dev, generator=self.gen)
            _gsp = self.goal_bank[self.col[ids], _rk]
            self.sim.qpos[ids, 0] = _gsp[:, 0]
            self.sim.qpos[ids, 1] = _gsp[:, 1]
            self.sim.qpos[ids, 2] = _gsp[:, 2] + self.stand
            self.prev_g_root[ids] = _gsp[:, 2]
            self.start[ids] = _gsp[:, :2]
            self.stall_anchor[ids] = _gsp[:, :2]
            self.gap_launch_xy[ids] = _gsp[:, :2]
            self.max_wall_z[ids] = self.sim.qpos[ids, 2]
            self.ep_spawn_z[ids] = _gsp[:, 2]
            self.lh_reached[ids] = 0
            self.lh_max_dist[ids] = 0.0
            self._sample_lh_goals(ids)
            _d0 = self.lh_goal[ids] - _gsp[:, :2]
            _dir0 = _d0 / _d0.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            _ang0 = torch.atan2(_dir0[:, 1], _dir0[:, 0])
            _h0 = 0.5 * _ang0
            self.sim.qpos[ids, 3] = torch.cos(_h0)
            self.sim.qpos[ids, 4] = 0.0
            self.sim.qpos[ids, 5] = 0.0
            self.sim.qpos[ids, 6] = torch.sin(_h0)
            self.facing[ids] = _ang0
            self.path_origin[ids] = _gsp[:, :2]
            self.path_dir[ids] = _dir0
            if not hasattr(self, "lh_leg_speed"):
                self.lh_leg_speed = torch.full((self.n,), 1.5, device=self.dev)
            self.lh_leg_speed[ids] = self._rand(len(ids), lo=0.85, hi=max(1.2, self.max_speed))
            if self.max_steps > int(25.0 / self.dt):
                _min_s = int(20.0 / self.dt)
                self.ep_max_steps[ids] = torch.randint(_min_s, self.max_steps + 1, (len(ids),), device=self.dev, generator=self.gen)
        if self.payload > 0:
            w = self._rand(k, lo=0.0, hi=self.payload)
            self.load[ids] = torch.stack([w * self._rand(k, lo=-0.25, hi=0.25), w * self._rand(k, lo=-0.25, hi=0.25), -w], 1)
            self.xfrc[ids, self.torso, :3] = self.load[ids]
        if self.hand_payload > 0:  # a sword-like mass hanging from the right wrist (not in any observation)
            self.xfrc[ids, self.hand_body, :2] = 0.0
            self.xfrc[ids, self.hand_body, 2] = -9.81 * self._rand(k, lo=0.0, hi=self.hand_payload)
        if self.blind_frac > 0:
            self.ep_blind[ids] = self._rand(k, lo=0.0, hi=1.0) < self.blind_frac
        if self.glimpse:  # every episode starts with a look
            self.dark[ids] = False
            self.glimpse_left[ids] = self.glimpse[0]
        self.is_blind[ids] = self.ep_blind[ids] | self.dark[ids]
        if self.push > 0:
            self.next_push[ids] = (self._rand(k, lo=self.push_every[0], hi=self.push_every[1]) / self.dt).long()
        self.ep_ret[ids], self.ep_len[ids], self.travel[ids] = 0.0, 0.0, 0.0
        self.start[ids] = qpos[:, 0:2]

    def reset_all(self):
        self.level[:] = torch.randint(0, max(1, self.levels // 3), (self.n,), device=self.dev, generator=self.gen)
        self._reset(torch.arange(self.n, device=self.dev))
        o, s = self._observe()
        self.hist[:] = o[:, None]
        self.thist[:] = self._tobs[:, None]
        return self.hist.clone(), self._priv(o, s)

    def _state(self):
        return body_state(self.sim.qpos, self.sim.qvel, self.default_q, self.qadr, self.vadr)

    def _observe(self):
        s = self._state()
        scan = height_scan(self.heights, self.cell, s, self.grid, self.stand, self._ground)
        cmd = command_obs(s, self.vel_w, self.facing)
        extra = self._extra_obs(s)
        more = [] if extra is None else [extra]
        # the teacher's view: the true scan and the hidden conditions
        self._tobs = torch.cat([actor_obs(s, cmd, self.last_action, scan), *more, self.load / 100.0, self.is_blind.float()[:, None]], 1)
        seen = scan
        if self.scan_noise > 0:
            seen = seen + self.scan_noise * torch.randn(seen.shape, device=self.dev, generator=self.gen)
        seen = torch.where(self.is_blind[:, None], torch.zeros_like(seen), seen)
        if self.obs_noise or self.arm_obs_mask > 0:  # opt-in: real_env obs noise / PostureWalker arm masking
            sa = dict(s)
            if self.obs_noise:
                rn = lambda x, sd: x + sd * torch.randn(x.shape, device=self.dev, generator=self.gen)
                sa["ang"], sa["grav"] = rn(s["ang"], 0.05), rn(s["grav"], 0.02)
                sa["jq"], sa["jv"] = rn(s["jq"], 0.01), rn(s["jv"], 0.15)
            if self.arm_obs_mask > 0:
                m = self.arm_masked[:, None]
                jq, jv = sa["jq"].clone(), sa["jv"].clone()
                jq[:, 15:29] = torch.where(m, self.last_action[:, 15:29] * self.sim.scale[15:29], jq[:, 15:29])
                jv[:, 15:29] = torch.where(m, torch.zeros_like(jv[:, 15:29]), jv[:, 15:29])
                sa["jq"], sa["jv"] = jq, jv
            ao = actor_obs(sa, cmd, self.last_action, seen)
        elif self.sim2real:
            s_noisy = dict(s)
            s_noisy["ang"] = s["ang"] + torch.randn(s["ang"].shape, generator=self.gen, device=self.dev) * 0.02
            s_noisy["grav"] = s["grav"] + torch.randn(s["grav"].shape, generator=self.gen, device=self.dev) * 0.012
            s_noisy["jq"] = s["jq"] + torch.randn(s["jq"].shape, generator=self.gen, device=self.dev) * 0.008
            s_noisy["jv"] = s["jv"] + torch.randn(s["jv"].shape, generator=self.gen, device=self.dev) * 0.04
            ao = actor_obs(s_noisy, cmd, self.last_action, seen)
        else:
            ao = actor_obs(s, cmd, self.last_action, seen)
        if self.foot_scan and self.obs_noise:  # opt-in (stair agent): the actor's foot scan is noisy (1 cm)
            nz = 0.01 * torch.randn(more[0].shape, device=self.dev, generator=self.gen)
            nz[:, FOOT_SCAN_DIM:] = 0.0
            more = [more[0] + nz]
        return torch.cat([ao, *more], 1), s

    # hooks for environments built on this one (see routes.RouteEnv)
    def _extra_obs(self, s):
        if self.foot_scan:  # opt-in (stair agent)
            fs = foot_scan_obs(self.site[:, self.feet], s["yaw"], self._ground, self.site_z0)
            if self.gait_clock > 0:
                fs = torch.cat([fs, clock_obs(self.phase, self._cmd_moving(s))], 1)
            return fs
        return None

    def _cmd_moving(self, s) -> torch.Tensor:
        """(n,) bool: the command asks to move (walk, or turn in place in the turning mode)."""
        mv = self.speed > WALKING
        if self.turn_cmds > 0:
            err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
            mv = mv | (err.abs() > 0.2)
        return mv

    def _ground(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Ground height under points x, y [n, k] (one row per robot). The static map; a subclass adds what its
        robots have built."""
        return ground_at(self.heights, self.cell, x, y)

    def _sample_lh_goals(self, ids: torch.Tensor) -> None:
        if self.goal_bank is None or len(ids) == 0:
            return
        pos = self.sim.qpos[ids, :2]
        c = self.col[ids]
        fracs = torch.tensor([0.12, 0.22, 0.34, 0.48, 0.62, 0.78], device=self.dev)
        radii = (fracs * float(self.tile_m)).clamp(min=5.5)
        tgt_r = radii[self.lh_level[ids].clamp(0, 5)]
        bank = self.goal_bank[c, :, :2]  # [m, K, 2]
        bank_z = self.goal_bank[c, :, 2]  # [m, K]
        cur_z = self.sim.qpos[ids, 2] - self.stand
        dists = (bank - pos[:, None, :]).norm(dim=-1)  # [m, K]
        dz_pen = ((bank_z - cur_z[:, None]).abs() - 4.0).clamp(min=0.0)
        # Score candidates by closeness to tgt_r + traversable elevation change per leg (full relief traversed over chained waypoints!)
        score = -(dists - tgt_r[:, None]).abs() - 1.2 * dz_pen + 1.5 * self._rand(len(ids), bank.shape[1], lo=-1.0, hi=1.0)
        best_k = score.argmax(dim=1)
        gxy = bank[torch.arange(len(ids), device=self.dev), best_k]
        self.lh_goal[ids] = gxy
        self.lh_prev_dist[ids] = (gxy - pos).norm(dim=-1)

    def _update_commands(self) -> None:
        """Called after the physics step and before the observation."""

    def _bonus(self, s) -> torch.Tensor | float:
        return 0.0

    def _shape(self, t: dict, s, down) -> None:
        """Change the reward terms in place before they are summed (down: which feet are on the ground)."""

    def _finished(self, s) -> torch.Tensor | bool:
        return False

    def _failed(self, s) -> torch.Tensor | bool:
        """Ways of failing besides falling over (counted as a fall)."""
        return False

    def _promote(self, ids: torch.Tensor, fell: torch.Tensor) -> None:
        """Curriculum: crossing most of the tile the way it was told earns a harder row; getting nowhere, an easier
        one (a robot keeps its kind of tile for good, so each kind's level is its own)."""
        if self.climb_curr > 0:
            mr = self.max_r[ids]
            up = ~fell[ids] & (mr > self.climb_curr)
            nowhere = (self.speed[ids] > 0.1) & (mr < 0.5 * self.climb_curr)
            if self.stair_cmds > 0:  # opt-in (stair r3): a stop/creep schedule getting nowhere is not a failure
                nowhere = nowhere & ~self.stair_ep[ids]
            down_lvl = (fell[ids] & (self.climb_keep_on_fall <= 0)) | nowhere
            if self.recovery_mode and hasattr(self, "terrain") and hasattr(self.terrain, "kinds"):
                _gu_m = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
                for _ci_p, _kn_p in enumerate(self.terrain.kinds):
                    if _kn_p == "getup_recovery":
                        _gu_m |= (self.col[ids] == _ci_p)
                if bool(_gu_m.any()):
                    _gu_ok = (~fell[ids]) & (self.getup_count[ids] >= 1)
                    up = torch.where(_gu_m, _gu_ok, up)
                    down_lvl = torch.where(_gu_m, ~_gu_ok, down_lvl)
            lvl = self.level[ids] + up.long() - (down_lvl & ~up).long()
            lvl = torch.where(lvl >= self.levels, torch.randint_like(lvl, 0, self.levels), lvl).clamp(min=0)
            if self.climb_rand > 0:  # opt-in (stair agent): some episodes at a uniformly drawn rise
                jump = self._rand(len(ids), lo=0.0, hi=1.0) < self.climb_rand
                rl = self._rand(len(ids), lo=0.0, hi=float(self.levels)).long().clamp(0, self.levels - 1)
                lvl = torch.where(jump, rl, lvl)
            self.level[ids] = lvl
            return
        asked = (self.speed[ids] * self.ep_len[ids] * self.dt).clamp(max=self.tile_m / 2 - 0.6)
        walker = (self.speed[ids] > 0.1) & ~self.turn_ep[ids]  # a rotating command's travel is not along vel_w
        if self.start_cmds > 0:  # the travel of a standstill start is not speed * time either
            walker = walker & ~self.start_ep[ids]
        up =walker & ~fell[ids] & (self.travel[ids] > 0.7 * asked)
        down_lvl = walker & (self.travel[ids] < 0.35 * asked)
        lvl = self.level[ids] + up.long() - down_lvl.long()
        lvl = torch.where(lvl >= self.levels, torch.randint_like(lvl, 0, self.levels), lvl).clamp(min=0)
        self.level[ids] = lvl

    def _feet(self):
        """Foot sites: position, and height of each sole above the ground under it."""
        foot = self.site[:, self.feet]
        h = foot[..., 2] - self._ground(foot[..., 0], foot[..., 1]) - self.site_z0
        return foot, h

    def truth(self) -> dict[str, torch.Tensor]:
        """Ground truth now, for supervising a model's latent state (phase B): what is around the robot, including
        what its scan cannot see, and its own state. Present time only; targets in the future (where the feet will be,
        the opponent's next swing) come from shifting a recorded sequence of these.

        map [n, C, C]: ground height minus the robot's feet height, metres, clipped to +-3, on a TRUTH_CELLS square
            of TRUTH_CELL cells centred on the robot, rows along its heading (row C-1 ahead), columns to its left
        pos [n, 3], yaw [n], vel [n, 3] world frame; ang [n, 3], grav [n, 3] body frame; feet_down [n, 2]"""
        s = self._state()
        if not hasattr(self, "_truth_grid"):
            k = (torch.arange(TRUTH_CELLS, device=self.dev, dtype=torch.float32) - (TRUTH_CELLS - 1) / 2) * TRUTH_CELL
            gx, gy = torch.meshgrid(k, k, indexing="ij")
            self._truth_grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
        c, sn = torch.cos(s["yaw"])[:, None], torch.sin(s["yaw"])[:, None]
        g = self._truth_grid
        x = s["pos"][:, 0:1] + c * g[:, 0] - sn * g[:, 1]
        y = s["pos"][:, 1:2] + sn * g[:, 0] + c * g[:, 1]
        feet = s["z"][:, None] - self.stand
        m = (self._ground(x, y) - feet).clamp(-3.0, 3.0).reshape(-1, TRUTH_CELLS, TRUTH_CELLS)
        _, foot_h = self._feet()
        return dict(map=m, pos=s["pos"], yaw=s["yaw"], vel=s["vel_w"], ang=s["ang"], grav=s["grav"],
                    feet_down=foot_h < CONTACT_HEIGHT, friction=self.friction_scale, strength=self.strength_scale)

    def _priv(self, o, s):
        gz = s["z"] - self._ground(s["pos"][:, 0:1], s["pos"][:, 1:2])[:, 0]
        _, h = self._feet()
        return torch.cat([self._tobs, s["lin"], gz[:, None], (h < CONTACT_HEIGHT).float()], 1)

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor):
        """Returns (obs history, privileged obs, reward, done, timed_out)."""
        action = action.clamp(-10.0, 10.0)
        if self.upper_rand > 0:
            self._upper_update()
        sent = self._hold_upper(action) if self.upper_hold is not None else action
        if self.safety_filter:  # real_env's SafeActionFilter (smooth 0.25 walk -> 0.60 sprint under human_amp_clean!)
            c = self.safety_cfg
            if self.human_amp_clean:
                ag = (self.last_agile_zone | self.last_fallen_zone)[:, None] if self.mc_agile else self.last_fallen_zone[:, None]
                _sp_f = ((self.speed - 1.00) / 1.50).clamp(0.0, 1.0)[:, None]
                # Hardware-safe real Unitree G1 velocity caps (<= 18 rad/s max EVER -> ZERO leg teleporting!)
                _flat_rcap = 0.16 + 0.08 * _sp_f
                _flat_jcap = 0.45 + 0.20 * _sp_f
                jcap = torch.where(ag, torch.full((self.n, 1), 0.72, device=self.dev), _flat_jcap)
                rcap = torch.where(ag, torch.full((self.n, 1), 0.30, device=self.dev), _flat_rcap)
                d = (c.alpha * (sent - self.f_body)).clamp(-jcap, jcap)
                ms = d.square().mean(1, keepdim=True)
                d = d * (rcap / ms.sqrt().clamp(min=1e-9)).clamp(max=1.0)
            elif self.mc_agile:
                ag = (self.last_agile_zone | self.last_fallen_zone)[:, None]
                _sp_f = ((self.speed - 1.00) / 1.50).clamp(0.0, 1.0)[:, None]
                _flat_rcap = c.rms_rate + 0.45 * _sp_f
                _flat_jcap = c.joint_rate + 1.40 * _sp_f
                jcap = torch.where(ag, torch.full((self.n, 1), 4.5, device=self.dev), _flat_jcap)
                rcap = torch.where(ag, torch.full((self.n, 1), 1.60, device=self.dev), _flat_rcap)
                d = (c.alpha * (sent - self.f_body)).clamp(-jcap, jcap)
                ms = d.square().mean(1, keepdim=True)
                d = d * (rcap / ms.sqrt().clamp(min=1e-9)).clamp(max=1.0)
            else:
                d = (c.alpha * (sent - self.f_body)).clamp(-c.joint_rate, c.joint_rate)
                ms = d.square().mean(1, keepdim=True)
                d = d * (c.rms_rate / ms.sqrt().clamp(min=1e-9)).clamp(max=1.0)
            self.f_body = self.f_body + d
            sent = self.f_body
        if self.safety_filter or self.jerk_w > 0 or self.start_cmds > 0 or self.upper_rand > 0:
            msa = (sent - self.prev_sent).square().mean(1)  # applied act_rms^2 (as real_env's act_rate^2), for the log
            wk = (self.speed > WALKING).float()
            self.ms_sum += msa.mean(); self.ms_cnt += 1.0
            self.ms_walk += (msa * wk).sum(); self.ms_wcnt += wk.sum()
            self._d_sent = sent - self.prev_sent
            self._dd_sent = sent - 2.0 * self.prev_sent + getattr(self, "prev2_sent", self.prev_sent)
            self.prev2_sent = self.prev_sent.clone()
            self.prev_sent = sent.clone()
        if self.assist_scale > 0.0:
            # Velocity-damped HoST vertical assist (strictly shuts OFF above z=0.52m / vz>0.35 so hovering is IMPOSSIBLE,
            # and linearly anneals to EXACTLY 0.0 N mid-training!)
            _pos_a = self.sim.qpos[:, :3]
            _gz_a = self._ground(_pos_a[:, 0:1], _pos_a[:, 1:2])[:, 0]
            _rz_a = (_pos_a[:, 2] - _gz_a).clamp(0.0, 1.8)
            _vz_a = self.sim.qvel[:, 2]
            _fz = torch.zeros(self.n, device=self.dev)
            if self.recovery_mode:
                # True HoST (RSS 2025) critically-damped PD gantry ONLY on getup_recovery while was_fallen!
                # F_z = (900*(0.76 - rz) - 140*vz).clamp(0, min(host_fmax, 360*assist_scale)) -> ZERO hover above 0.76m!
                _t_a = getattr(self, "terrain", None)
                _is_gu_env = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
                if _t_a is not None and hasattr(_t_a, "kinds"):
                    for _ci, _kn in enumerate(_t_a.kinds):
                        if _kn == "getup_recovery":
                            _is_gu_env |= (self.col == _ci)
                _eff_cap = torch.minimum(self.host_fmax, torch.full_like(self.host_fmax, 360.0 * self.assist_scale))
                _gu_a = _is_gu_env & self.was_fallen & (_rz_a < 0.76)
                _f_pd = (900.0 * (0.76 - _rz_a) - 140.0 * _vz_a).clamp(min=0.0)
                _fz = _fz + _gu_a.float() * torch.minimum(_f_pd, _eff_cap)
            else:
                # (b) Parkour specialist assist ONLY at tall >=0.48m blocks or wide gaps (anneals to 0.0 N mid-training!)
                _vdir_a = self.vel_w / self.speed.clamp(min=0.1)[:, None]
                _g_ah1 = self._ground(_pos_a[:, 0:1] + _vdir_a[:, 0:1] * 0.45, _pos_a[:, 1:2] + _vdir_a[:, 1:2] * 0.45)[:, 0]
                _g_ah2 = self._ground(_pos_a[:, 0:1] + _vdir_a[:, 0:1] * 0.85, _pos_a[:, 1:2] + _vdir_a[:, 1:2] * 0.85)[:, 0]
                _tall_blk = (torch.maximum(_g_ah1, _g_ah2) - _gz_a) > 0.46
                _cl_a = _tall_blk & (_rz_a < 1.00) & (_vz_a > 0.05) & (_vz_a < 1.8)
                _fz = _fz + _cl_a.float() * (self.assist_scale * 130.0)
                _over_l = self.was_over_gap & (_rz_a > 0.58) & (_rz_a < 1.15) & (_vz_a < 1.4)
                _fz = _fz + _over_l.float() * (self.assist_scale * 95.0)
            self.xfrc[:, self.torso, 2] = (self.load[:, 2] if self.payload > 0 else 0.0) + _fz
        elif self.recovery_mode or hasattr(self, "assist_scale"):
            self.xfrc[:, self.torso, 2] = self.load[:, 2] if self.payload > 0 else 0.0

        if self.recovery_mode:
            _kd_hit = (self.steps == self.knockdown_step).nonzero().squeeze(-1)
            if len(_kd_hit):
                _ka = self._rand(len(_kd_hit), lo=-math.pi, hi=math.pi)
                _km = self._rand(len(_kd_hit), lo=2.8, hi=4.2)
                self.sim.qvel[_kd_hit, 0] += torch.cos(_ka) * _km
                self.sim.qvel[_kd_hit, 1] += torch.sin(_ka) * _km
                self.sim.qvel[_kd_hit, 3:5] += self._rand(len(_kd_hit), 2, lo=-3.5, hi=3.5)
                self.knockdown_grace[_kd_hit] = 90
        if self.push > 0:
            hit = (self.steps >= self.next_push).nonzero().squeeze(-1)
            if len(hit):  # a shove: the root's horizontal velocity jumps
                self.sim.qvel[hit, 0:2] += self._rand(len(hit), 2, lo=-self.push, hi=self.push) * self.push_scale[hit, None]
                self.next_push[hit] = self.steps[hit] + (self._rand(len(hit), lo=self.push_every[0], hi=self.push_every[1]) / self.dt).long()
        if self.randomize:  # real-world link latency: 0-1 tick (default) or 0-2 ticks (0-40ms, sim2real)
            if self.sim2real:
                applied = torch.where((self.delay_ticks == 2)[:, None], self.pending2,
                                      torch.where((self.delay_ticks == 1)[:, None], self.pending, sent))
                self.pending2 = self.pending.clone()
                self.pending = sent.clone()
            else:
                applied = torch.where(self.late[:, None], self.pending, sent)
                self.pending = sent.clone()
            self.sim.step(applied)
        else:
            self.sim.step(sent)
        self.steps += 1
        if self.gait_clock > 0:  # opt-in (stair agent): the gait clock runs freely
            self.phase = (self.phase + self.dt / self.gait_clock) % 1.0
        if self.glimpse:
            self.glimpse_left -= 1
            flip = (self.glimpse_left <= 0).nonzero().squeeze(-1)
            if len(flip):
                self.dark[flip] = ~self.dark[flip]
                dark_for = (self._rand(len(flip), lo=0.6, hi=1.4) * self.glimpse[1]).long().clamp(min=1)
                self.glimpse_left[flip] = torch.where(self.dark[flip], dark_for, torch.full_like(dark_for, self.glimpse[0]))
            self.is_blind = self.ep_blind | self.dark
        prev2 = self.prev2_action
        previous, self.last_action, self.prev2_action = self.last_action, action, self.last_action.clone()
        if self.turn_cmds > 0:
            self._turn_update()
        if self.start_cmds > 0:
            self._start_update()
        if self.stair_cmds > 0:
            self._stair_update()
        self._update_commands()
        _lh_bonus = None
        if self.long_horizon and self.goal_bank is not None:
            _p_xy = self.sim.qpos[:, :2]
            _diff = self.lh_goal - _p_xy
            _dist = _diff.norm(dim=-1)
            _dir_raw = _diff / _dist.clamp(min=1e-4)[:, None]
            # Local onboard-range (1.2m / 2.4m) sheer-wall / deep-ravine / wide-lava heading filter:
            # Keeps 1-block steps (<=0.85m), 1-block lava gaps, and 1-3 block drops (<=2.6m) direct parkour,
            # while steering smoothly around >=2-block house walls, sheer cliffs, and wide lava lakes!
            _base_ang = torch.atan2(_dir_raw[:, 1], _dir_raw[:, 0])
            _offs = torch.tensor([0.0, 0.45, -0.45, 0.95, -0.95, 1.48, -1.48], device=self.dev)
            _angs = _base_ang[:, None] + _offs[None, :]  # [n, 9]
            _ca, _sa = torch.cos(_angs), torch.sin(_angs)
            _g0 = self._ground(_p_xy[:, 0:1], _p_xy[:, 1:2])  # [n, 1]
            _g1 = self._ground(_p_xy[:, 0:1] + 1.05 * _ca, _p_xy[:, 1:2] + 1.05 * _sa)
            _g2 = self._ground(_p_xy[:, 0:1] + 2.20 * _ca, _p_xy[:, 1:2] + 2.20 * _sa)
            _wall_blk = ((_g1 - _g0) > 0.56) | ((_g2 - _g0) > 0.88)
            _cliff_blk = ((_g0 - _g1) > 1.55) | ((_g0 - _g2) > 2.20)
            if self.lava_map is not None:
                _ix1 = torch.floor((_p_xy[:, 0:1] + 1.15 * _ca) / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
                _iz1 = torch.floor(-(_p_xy[:, 1:2] + 1.15 * _sa) / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
                _ix2 = torch.floor((_p_xy[:, 0:1] + 2.35 * _ca) / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
                _iz2 = torch.floor(-(_p_xy[:, 1:2] + 2.35 * _sa) / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
                _wide_lava = self.lava_map[_ix1, _iz1] & self.lava_map[_ix2, _iz2]
            else:
                _wide_lava = torch.zeros_like(_wall_blk)
            _blocked = _wall_blk | _cliff_blk | _wide_lava
            _cand_score = torch.cos(_offs)[None, :] - 2.5 * _blocked.float()
            # Tie-break smoothly toward current robot yaw so it doesn't oscillate left/right at a wall center!
            _cur_yaw = torch.atan2(2.0 * (self.sim.qpos[:, 3] * self.sim.qpos[:, 6] + self.sim.qpos[:, 4] * self.sim.qpos[:, 5]),
                                   1.0 - 2.0 * (self.sim.qpos[:, 5].square() + self.sim.qpos[:, 6].square()))
            _cand_score = _cand_score + 0.12 * torch.cos(_angs - _cur_yaw[:, None])
            _best_idx = _cand_score.argmax(dim=1, keepdim=True)
            _tgt_a = _angs.gather(1, _best_idx).squeeze(1)
            # Smooth yaw-rate limit (<= 1.8 rad/s) so a running biped NEVER gets an instantaneous snap-turn!
            _da = torch.atan2(torch.sin(_tgt_a - self.facing), torch.cos(_tgt_a - self.facing))
            _best_a = self.facing + _da.clamp(-1.8 * self.dt, 1.8 * self.dt)
            _dir = torch.stack([torch.cos(_best_a), torch.sin(_best_a)], dim=1)
            _cap_s = getattr(self, "lh_leg_speed", torch.full((self.n,), self.max_speed, device=self.dev))
            _des_spd = torch.minimum((_dist * 0.9).clamp(min=0.55), _cap_s)
            # Realistic human deceleration when steering around a wall/cliff OR stepping down a 1-2 block drop!
            _detour = _blocked[:, 0]
            _drop_sel = (_g0 - _g1.gather(1, _best_idx)).squeeze(1) > 0.58
            _des_spd = torch.where(_detour, _des_spd.clamp(max=1.18), _des_spd)
            _des_spd = torch.where(_drop_sel, _des_spd.clamp(max=1.05), _des_spd)
            self.vel_w[:] = _dir * _des_spd[:, None]
            self.speed[:] = _des_spd
            self.facing[:] = _best_a
            _prog = (self.lh_prev_dist - _dist).clamp(-0.20, 0.20)
            self.lh_prev_dist[:] = _dist
            _arrived = _dist < 1.35
            _max_prog = (self.speed * self.dt * 1.15).clamp(min=0.01)
            _prog_c = torch.minimum(_prog, _max_prog)
            _lh_bonus = 1.0 * _prog_c + 6.0 * _arrived.float()
            if _arrived.any():
                _aids = _arrived.nonzero().squeeze(-1)
                self.lh_reached[_aids] += 1
                self.lh_level[_aids] = (self.lh_level[_aids] + 1).clamp(max=5)
                self._sample_lh_goals(_aids)
                _nd = self.lh_goal[_aids] - _p_xy[_aids]
                self.path_origin[_aids] = _p_xy[_aids]
                self.path_dir[_aids] = _nd / _nd.norm(dim=-1, keepdim=True).clamp(min=1e-4)
                if hasattr(self, "lh_leg_speed"):
                    self.lh_leg_speed[_aids] = self._rand(len(_aids), lo=0.85, hi=max(1.2, self.max_speed))
        o, s = self._observe()

        foot, foot_h = self._feet()
        down = foot_h < CONTACT_HEIGHT
        foot_v = (foot[..., :2] - self.foot_xy).norm(dim=-1) / self.dt
        foot_v = torch.where(self.fresh[:, None], torch.zeros_like(foot_v), foot_v)
        self.foot_xy = foot[..., :2].clone()
        landed = down & ~self.was_down
        self.peak = torch.where(down, self.peak, torch.maximum(self.peak, foot_h))
        moving = (self.speed > WALKING).float()
        sh = self.swing_height
        _agile_zone = None
        _step_ahead = None
        _gap_ahead = None
        _g_root_now = self._ground(s["pos"][:, 0:1], s["pos"][:, 1:2])[:, 0]
        if self.mc_agile:
            _vdir = self.vel_w / self.speed.clamp(min=0.1)[:, None]
            _ds = torch.tensor([0.18, 0.40, 0.70, 1.05, 1.35], device=self.dev)
            _ax = s["pos"][:, 0:1] + _vdir[:, 0:1] * _ds[None, :]
            _ay = s["pos"][:, 1:2] + _vdir[:, 1:2] * _ds[None, :]
            _ga_all = self._ground(_ax, _ay)
            _step_ahead = (_ga_all.amax(1) - _g_root_now).clamp(0.0, 1.00)
            _drop_ahead = (_g_root_now - _ga_all.amin(1)) > 0.35
            if self.lava_map is not None:
                _ix_a = torch.floor(_ax / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
                _iz_a = torch.floor(-_ay / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
                _lava_ahead = self.lava_map[_ix_a, _iz_a].any(1)
            else:
                _lava_ahead = torch.zeros_like(_drop_ahead)
            _gap_ahead = _drop_ahead | _lava_ahead
            _over_low_now = (_g_root_now < self.prev_g_root - 0.30)
            if self.lava_map is not None:
                _ix_r0 = torch.floor(s["pos"][:, 0] / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
                _iz_r0 = torch.floor(-s["pos"][:, 1] / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
                _over_low_now = _over_low_now | self.lava_map[_ix_r0, _iz_r0]
            # Check trailing ground behind pelvis so _agile_zone NEVER slams shut the millisecond pelvis crosses a 0.73m block lip!
            _bx = s["pos"][:, 0:1] - _vdir[:, 0:1] * torch.tensor([[0.22, 0.45]], device=self.dev)
            _by = s["pos"][:, 1:2] - _vdir[:, 1:2] * torch.tensor([[0.22, 0.45]], device=self.dev)
            _gb_min = self._ground(_bx, _by).amin(1)
            _step_behind = (_g_root_now - _gb_min).clamp(0.0, 1.00)
            _foot_split = (foot[..., 2].amax(1) - foot[..., 2].amin(1)).clamp(min=0.0)
            # Track peak downward air speed & 0.44s cushioned landing window for safe mountain/hill descents!
            _in_air_now = (~down).all(1)
            self.fall_peak_vz = torch.where(_in_air_now, torch.minimum(self.fall_peak_vz, s["lin"][:, 2]), self.fall_peak_vz)
            _just_landed_drop = (~_in_air_now) & (self.fall_peak_vz < -1.15)
            self.land_peak_vz = torch.where(_just_landed_drop, self.fall_peak_vz, self.land_peak_vz)
            self.land_timer = torch.where(_just_landed_drop, torch.full_like(self.land_timer, 22), (self.land_timer - 1).clamp(min=0))
            self.fall_peak_vz = torch.where(~_in_air_now, torch.zeros_like(self.fall_peak_vz), self.fall_peak_vz)
            _raw_ag = (_step_ahead > 0.14) | (_step_behind > 0.16) | (_foot_split > 0.24) | _gap_ahead | _over_low_now | (self.land_timer > 0) | (_in_air_now & (s["lin"][:, 2] < -0.95))
            self.post_agile_steps = torch.where(_raw_ag, torch.full_like(self.post_agile_steps, 14), (self.post_agile_steps - 1).clamp(min=0))
            # Strictly obstacle/drop-gated agile zone with 0.28s post-landing hysteresis (never triggers on flat ground!)
            _agile_zone = _raw_ag | (self.post_agile_steps > 0)
        if self.clear_ahead > 0:  # opt-in (climb): lift the swing foot over a riser ahead
            cy_, sy_ = torch.cos(s["yaw"])[:, None], torch.sin(s["yaw"])[:, None]
            g_under = self._ground(foot[..., 0], foot[..., 1])
            _look_d = (0.12, 0.25, 0.42, 0.60) if self.mc_agile else (0.1, 0.2, 0.3)
            _cap_r = 0.82 if self.mc_agile else 0.35
            g_ah = torch.stack([self._ground(foot[..., 0] + dd * cy_, foot[..., 1] + dd * sy_) for dd in _look_d], -1).amax(-1)
            sh = self.swing_height + self.clear_ahead * (g_ah - g_under).clamp(0.0, _cap_r)

        face_err = torch.atan2(torch.sin(self.facing - s["yaw"]), torch.cos(self.facing - s["yaw"]))
        turn = face_err.clamp(-self.turn_max, self.turn_max)  # the yaw rate that would square the robot up
        torso_grav = quat_rotate_inverse(self.xquat[:, self.torso], self.down)
        regime = (self.speed >= WALKING).long() + (self.speed >= RUNNING).long()
        if self.turn_cmds > 0:  # turning mode: a turn in place is a walking move (it has to step)
            turning = (self.speed <= WALKING) & (turn.abs() > 0.2)
            moving = torch.where(turning, torch.ones_like(moving), moving)
            regime = torch.where(turning, torch.ones_like(regime), regime)
        q = self.sim.qpos[:, self.qadr]
        _vz_pen = torch.where(_agile_zone, torch.zeros_like(s["lin"][:, 2]), s["lin"][:, 2].square()) if self.mc_agile else s["lin"][:, 2].square()
        t = dict(
            track_lin=2.0 * torch.exp(-((self.vel_w - s["vel_w"]).square().sum(1) + _vz_pen) / 0.25),
            track_ang=2.0 * torch.exp(-((turn - s["ang"][:, 2]).square() + s["ang"][:, :2].square().sum(1)) / 0.5),
            upright=1.0 * torch.exp(-torso_grav[:, :2].square().sum(1) / 0.2),
            pose=1.0 * torch.exp(-(s["jq"].square() / self.pose_std[regime].square()).mean(1)),
            body_ang_vel=-0.05 * s["ang"][:, :2].square().sum(1),
            joint_limits=-1.0 * ((q - self.soft_hi).clamp(min=0) + (self.soft_lo - q).clamp(min=0)).sum(1),
            action_rate=-(self.action_rate_w if self.action_rate_w is not None else (0.14 if self.sim2real else 0.1))
            * (action - previous).square().sum(1),
            foot_clearance=-2.0 * ((foot_h - sh).abs() * foot_v).sum(1) * moving,
            foot_swing=-0.25 * ((self.peak / sh - 1.0).square() * landed).sum(1) * moving,
            foot_slip=(-0.20 * (foot_v.square() * down).sum(1)) if self.sim2real else (-0.1 * (foot_v.square() * down).sum(1) * moving),
        )
        if self.sim2real:
            jerk = (action - 2.0 * previous + prev2).square().sum(1)
            t["action_accel"] = -0.05 * jerk
            t["joint_vel"] = -0.0010 * s["jv"][:, :15].square().sum(1) - 0.0002 * s["jv"][:, 15:].square().sum(1)
            t["torque_eff"] = -0.002 * action.square().sum(1)
        if self.stumble_w > 0:  # opt-in (climb): a foot against a riser face
            na = self.con_geom.shape[0]
            valid = torch.arange(na, device=self.dev) < self.nacon[0]
            g0, g1 = self.con_geom[:, 0].long(), self.con_geom[:, 1].long()
            side = self.con_frame[:, 0, 2].abs() < 0.5
            st = valid & side & ((self.g_foot[g0] & self.g_env[g1]) | (self.g_foot[g1] & self.g_env[g0]))
            stw = torch.zeros(self.n, dtype=torch.long, device=self.dev).index_add_(0, self.con_world.long().clamp(0, self.n - 1), st.long()) > 0
            t["stumble"] = -self.stumble_w * stw.float()
        if self.body_contact_w > 0 or self.body_contact_fail > 0:  # opt-in (climb): shins / knees off the risers
            self.bc_now = self._body_contact()
            self.bc_steps = torch.where(self.bc_now, self.bc_steps + 1, torch.zeros_like(self.bc_steps))
            if self.body_contact_w > 0:
                t["body_contact"] = -self.body_contact_w * self.bc_now.float()
        if self.apex_w > 0 or self.stepup_w > 0:  # opt-in (climb): swing-foot apex over the riser ahead, tread changes
            cy2, sy2 = torch.cos(s["yaw"])[:, None], torch.sin(s["yaw"])[:, None]
            gu = self._ground(foot[..., 0], foot[..., 1])
            ga = torch.stack([self._ground(foot[..., 0] + dd * cy2, foot[..., 1] + dd * sy2) for dd in (0.1, 0.2, 0.3)], -1).amax(-1)
            _cap_need = 0.82 if self.mc_agile else 0.35
            _cap_gain = 0.85 if self.mc_agile else 0.30
            need = (ga - gu).clamp(0.0, _cap_need)
            if self.apex_w > 0:
                ap = (foot_h / (need + 0.05)).clamp(0.0, 1.0) * (need > 0.03).float() * (~down).float()
                t["apex"] = self.apex_w * ap.sum(1) * moving
            if self.stepup_w > 0:
                gain = (gu - self.lift_g).clamp(min=0.0, max=_cap_gain) if self.mc_agile else (gu - self.lift_g).abs().clamp(max=0.3)
                gain = torch.where(landed & (gain > 0.03), gain, torch.zeros_like(gain))
                t["stepup"] = self.stepup_w * (16.0 if self.mc_agile else 10.0) * gain.sum(1) / self.dt
            self.lift_g = torch.where(self.was_down & ~down, gu, self.lift_g)
        if self.gait_clock > 0:  # opt-in (stair agent): legged_gym-style gait clock terms
            legph = torch.stack([self.phase, (self.phase + 0.5) % 1.0], 1)
            stance = legph < GAIT_STANCE
            mv = self._cmd_moving(s)
            match = (down == stance).float().sum(1)
            t["gait_contact"] = torch.where(mv, match, 2.0 * down.all(1).float())
            cyg, syg = torch.cos(s["yaw"])[:, None], torch.sin(s["yaw"])[:, None]
            gu_ = self._ground(foot[..., 0], foot[..., 1])
            ga_ = torch.stack([self._ground(foot[..., 0] + dd * cyg, foot[..., 1] + dd * syg) for dd in (0.1, 0.2, 0.3)], -1).amax(-1)
            tgt = torch.maximum(torch.full_like(gu_, 0.08), (ga_ - gu_).clamp(0.0, 0.35) + 0.05)
            sw = (~stance) & mv[:, None]
            t["gait_swing_h"] = -20.0 * ((foot_h - tgt).square() * sw.float()).sum(1)
            t["alive"] = torch.full_like(match, 0.15)
            t["hip_dev"] = -1.0 * s["jq"][:, HIP_RY].square().sum(1)
        if self.overspeed_w > 0:  # opt-in (stair agent, round 3): never faster than asked, hard above 0.6 m/s
            vv = s["vel_w"].norm(dim=1)
            vc = self.vel_w.norm(dim=1)
            t["overspeed"] = -self.overspeed_w * ((vv - vc - self.overspeed_margin).clamp(min=0).square()
                                                  + 4.0 * (vv - self.overspeed_hard).clamp(min=0).square())
        if self.gap_cross_w > 0:  # Phase 5 survival parkour: reward radial progress across elevated pads/trenches
            deck_ = self.spawn[self.level, self.col, 2] > 0.25
            sp_ = self.spawn[self.level, self.col, :2]
            r_now = (s["pos"][:, :2] - sp_).abs().max(1).values
            dr = (r_now - self.max_r).clamp(min=0.0, max=0.25)
            on_pad = (self._ground(foot[..., 0], foot[..., 1]) > 0.25).any(1)
            t["gap_cross"] = self.gap_cross_w * (dr / self.dt) * (deck_ & on_pad).float()
        if self.stop_w > 0:  # opt-in (stair agent, round 3): stand still under a stop command (also on a tread)
            stand_cmd = self.vel_w.norm(dim=1) < 0.02
            if self.turn_cmds > 0:
                stand_cmd = stand_cmd & ~turning
            t["stop_still"] = self.stop_w * torch.exp(-s["vel_w"].square().sum(1) / 0.01) * (stand_cmd & down.all(1)).float()
        if self.air_time_w > 0:  # opt-in (stair agent): pay for real swings (single support), per landing
            other_down = down.flip(1) & self.was_down.flip(1)
            air = (self.air_time - self.air_time_thr).clamp(-0.25, 0.25) * (landed & other_down).float()
            t["air_time"] = self.air_time_w * air.sum(1) / self.dt * moving
        if self.slip_w > 0:  # opt-in: planted feet must not skate
            t["slip_extra"] = -self.slip_w * (foot_v.square() * down).sum(1)
        if self.jerk_w > 0:  # opt-in: 2nd difference of the leg + waist actions
            t["jerk"] = -self.jerk_w * (action - 2.0 * previous + prev2)[:, :15].square().sum(1)
        if self.fine_track > 0:  # sharp tracking: slow walks and pivots are paid for really moving
            t["track_lin_fine"] = self.fine_track * torch.exp(-(self.vel_w - s["vel_w"]).square().sum(1) / 0.02)
            t["track_ang_fine"] = self.fine_track * torch.exp(-(turn - s["ang"][:, 2]).square() / 0.1)
        if self.turn_lin > 0:
            asked = turn.abs()
            got = (torch.sign(turn) * s["ang"][:, 2]).clamp(min=-0.5)
            t["turn_lin"] = self.turn_lin * torch.minimum(got, asked) * (asked > 0.2).float()
        if self.mc_agile:
            self.last_agile_zone = _agile_zone.clone()
            # Keep action_rate & pose relaxed inside agile jump/climb zones so explosive 2.9 m/s jumps & knee tucks aren't suppressed!
            t["action_rate"] = torch.where(_agile_zone, 0.25 * t["action_rate"], t["action_rate"])
            t["foot_clearance"] = torch.where(
                _agile_zone,
                -0.6 * ((sh - foot_h).clamp(min=0.0) * foot_v).sum(1) * moving,
                t["foot_clearance"],
            )
            t["foot_swing"] = torch.where(_agile_zone, torch.zeros_like(t["foot_swing"]), t["foot_swing"])
            t["pose"] = torch.where(_agile_zone, 0.20 * t["pose"], t["pose"])

            # Strict UPRIGHT landing gate (never reward face-planting on the far side of a gap or block!)
            upright_ok = (torso_grav[:, 2] < -0.88) & ((s["z"] - _g_root_now) > 0.54)
            # Athletic crouch & hand-mantle gate for full 0.7323m (1-block) climbs (allows forward lean during mantle!)
            climb_upright_ok = (torso_grav[:, 2] < -0.45) & ((s["z"] - _g_root_now) > 0.24)
            if self.lava_map is not None:
                _ix_r0 = torch.floor(s["pos"][:, 0] / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
                _iz_r0 = torch.floor(-s["pos"][:, 1] / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
                _in_lava_r = self.lava_map[_ix_r0, _iz_r0]
            else:
                _in_lava_r = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            on_solid = down.any(1) & (~_in_lava_r) & (_g_root_now > -9.5)
            dz_climb = torch.where(on_solid & climb_upright_ok & ~self.fresh, (_g_root_now - self.prev_g_root).clamp(0.0, 0.90), torch.zeros_like(_g_root_now))
            t["mc_climb"] = 55.0 * dz_climb / self.dt
            # Extra upright stand-up completion bonus after conquering a tall >=0.45m block climb!
            dz_stand = torch.where(on_solid & upright_ok & ~self.fresh, (_g_root_now - self.prev_stand_g).clamp(0.0, 0.90), torch.zeros_like(_g_root_now))
            t["mc_block_standup"] = 30.0 * (dz_stand * (dz_stand > 0.42).float()) / self.dt
            self.prev_stand_g = torch.where(on_solid & upright_ok, _g_root_now, self.prev_stand_g)

            v_along = (s["vel_w"] * (self.vel_w / self.speed.clamp(min=0.1)[:, None])).sum(1)
            in_air = (~down).all(1)
            over_low = (_g_root_now < self.prev_g_root - 0.30)
            if self.lava_map is not None:
                _ix_r = torch.floor(s["pos"][:, 0] / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
                _iz_r = torch.floor(-s["pos"][:, 1] / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
                over_low = over_low | self.lava_map[_ix_r, _iz_r]

            # Takeoff impulse + high knee-tuck + lead-foot/hand block engagement strictly at real blocks & gaps!
            vz_up = s["lin"][:, 2].clamp(0.0, 3.2)
            near_climb = (_step_ahead > 0.16) & (self.speed > 0.25) & (v_along > 0.10)
            near_jump = (_gap_ahead | over_low) & (self.speed > 0.25) & (v_along > 0.25)
            t["mc_takeoff"] = (4.2 * vz_up + 1.2 * (v_along - 1.6).clamp(0.0, 1.4) * near_jump.float()) * (near_climb | near_jump).float()
            # Dense vertical pelvis-rise apex gradient for waist-high 0.55->0.7323m full 1-block box-jump / mantle!
            _pelvis_rise = (s["z"] - _g_root_now - 0.72).clamp(0.0, 0.55)
            t["mc_climb_apex"] = 5.5 * _pelvis_rise * ((_step_ahead > 0.25) & (self.speed > 0.25)).float()
            # Reward lifting feet high relative to launch floor (foot_z - _g_root_now) when climbing a 0.37..0.73m block!
            _foot_rel = (foot[..., 2] - self.site_z0 - _g_root_now[:, None]).clamp(0.0, 0.85)
            t["mc_high_foot"] = 3.2 * _foot_rel.amax(1) * (near_climb | (in_air & over_low)).float()
            # Smooth lead-foot planting reward onto an elevated block (bridges 0.37 -> 0.55 -> 0.7323m full 1-block!)
            _g_ft_now = self._ground(foot[..., 0], foot[..., 1])
            _ft_on_high = ((_g_ft_now - _g_root_now[:, None]) > 0.25) & down
            t["mc_foot_plant_high"] = 5.0 * (_ft_on_high.float() * (_g_ft_now - _g_root_now[:, None]).clamp(0.0, 0.85)).amax(1)
            # Exact 3D head position from torso pose -> detect & strictly penalize head slams during falls/descents!
            _tq = self.xquat[:, self.torso]
            _tw, _tx, _ty, _tz = _tq[:, 0], _tq[:, 1], _tq[:, 2], _tq[:, 3]
            _hux = 2.0 * (_tx * _tz + _tw * _ty)
            _huy = 2.0 * (_ty * _tz - _tw * _tx)
            _huz = 1.0 - 2.0 * (_tx * _tx + _ty * _ty)
            _head_p = self.xpos[:, self.torso] + 0.42 * torch.stack([_hux, _huy, _huz], dim=-1)
            _head_h = _head_p[:, 2] - self._ground(_head_p[:, 0:1], _head_p[:, 1:2])[:, 0]
            _head_slam = (_head_h < 0.25) & (s["lin"][:, 2] < -1.15) & (self.land_timer > 0) & (self.land_peak_vz < -1.40)

            # Active mid-air safe-fall control: slight forward pitch (+0.12), ZERO backward flip, pre-bent knees, low spin!
            _falling_drop = in_air & (s["lin"][:, 2] < -0.85)
            _back_lean = (-s["grav"][:, 0] - 0.06).clamp(min=0.0)
            _knee_mid = 0.5 * (s["jq"][:, 3] + s["jq"][:, 9])
            _knee_prep = torch.exp(-(_knee_mid - 0.80).square() / 0.20)
            t["mc_air_upright"] = (
                3.0 * torch.exp(-torso_grav[:, :2].square().sum(1) / 0.12) * (in_air & (near_climb | near_jump)).float()
                + (5.5 * torch.exp(-((s["grav"][:, 0] - 0.12).square() / 0.06 + s["grav"][:, 1].square() / 0.04))
                   + 1.8 * _knee_prep - 4.0 * _back_lean.square()
                   - 0.75 * s["ang"][:, :2].square().sum(1).clamp(max=16.0)) * _falling_drop.float()
            )
            # Cushioned shock-absorbing mountain landing window (knee flexion + upright absorb + zero head slam!)
            _land_win = (self.land_timer > 0) & (self.land_peak_vz < -1.25)
            _knee_abs = torch.exp(-(_knee_mid - 0.95).square() / 0.30)
            _upr_abs = (torso_grav[:, 2] < -0.72).float()
            self.head_slam_now = _head_slam
            # Also reward keeping head safely clear of ground (>0.45m) during deep crouch/breakfall landings!
            _head_clear = ((_head_h - 0.30) / 0.35).clamp(0.0, 1.0)
            t["mc_safe_land"] = (
                (3.2 * _knee_abs * _upr_abs + 3.5 * upright_ok.float() * down.any(1).float() + 2.0 * _head_clear - 4.0 * _back_lean.square()) * _land_win.float()
                - 15.0 * _head_slam.float()
            )
            t["mc_progress"] = 1.8 * v_along.clamp(-0.4, 1.8) * moving
            jump_flight = (in_air & (_gap_ahead | over_low) & (v_along > 0.45) & (torso_grav[:, 2] < -0.75)).float()
            t["mc_jump_air"] = 4.0 * jump_flight * (v_along / self.speed.clamp(min=0.5)).clamp(0.0, 1.8)
            # Dense flight-distance gradient across wide 1-2-3 block lava chasms (bridges 0.73 -> 1.46 -> 2.20m!)
            _leap_d = (s["pos"][:, :2] - self.gap_launch_xy).norm(dim=1).clamp(0.0, 2.5)
            t["mc_leap_progress"] = 5.5 * _leap_d * (in_air & over_low & (v_along > 0.45) & (torso_grav[:, 2] < -0.72)).float()

            just_over = over_low & ~self.was_over_gap
            self.gap_launch_xy = torch.where(just_over[:, None], s["pos"][:, :2], self.gap_launch_xy)
            self.was_over_gap = self.was_over_gap | over_low
            crossed_gap = self.was_over_gap & on_solid & (~over_low)
            cross_dist = (s["pos"][:, :2] - self.gap_launch_xy).norm(dim=1)
            # BIG landing bonus ONLY if robot clears the gap AND lands UPRIGHT on the far block!
            good_cross = crossed_gap & upright_ok & (cross_dist > 0.35)
            t["mc_gap_land"] = (65.0 / self.dt) * good_cross.float()
            self.was_over_gap = torch.where(crossed_gap, torch.zeros_like(self.was_over_gap), self.was_over_gap)

            # Physical hand ledge-grab & mantle (ZERO magic welds!): reward planting palms onto a waist-high 0.45-0.73m block
            # or far jump ledge lip while pulling the body up onto the block!
            _hpos = self.xpos[:, self.hand_bodies]  # [n, 2, 3]
            _gh = self._ground(_hpos[..., 0], _hpos[..., 1])  # [n, 2]
            _hh = _hpos[..., 2] - _gh
            _hand_on_ledge = (_gh > (_g_root_now[:, None] + 0.30)) & (_hh >= -0.08) & (_hh <= 0.24)
            _mantling = _hand_on_ledge.any(1) | _ft_on_high.any(1) | (_step_behind > 0.28)
            self._mantling_now = _mantling
            self._near_tall_climb = near_climb & (_step_ahead > 0.44)
            # Boost physical hand-ledge mantle + forward pull over lip for full 0.732m (1-block) & multi-block climbs!
            # Physical 3D-friction hand-ledge & straight-wall mantle (ZERO magic welds!)
            t["mc_ledge_grab"] = (
                8.5 * _hand_on_ledge.float().sum(1) * (0.65 + vz_up.clamp(0.0, 2.6))
                + 5.0 * (_hand_on_ledge.any(1) | _ft_on_high.any(1)).float() * v_along.clamp(0.0, 1.8)
            )
            # Safe mountain/hill drop-down landing bonus (0.35m..3.20m vertical drops onto solid ground without head slam!)
            _safe_drop_ok = (upright_ok | (climb_upright_ok & (~_head_slam)))
            dz_drop = torch.where(on_solid & _safe_drop_ok & ~self.fresh, (self.prev_g_root - _g_root_now).clamp(0.0, 3.20), torch.zeros_like(_g_root_now))
            t["mc_drop_land"] = 16.0 * (dz_drop * (dz_drop > 0.32).float()) / self.dt
            self.prev_g_root = torch.where(on_solid & climb_upright_ok, _g_root_now, self.prev_g_root)
            # Narrow 1-block bridge stability bonus (lava on both left & right sides while walking straight!)
            if self.lava_map is not None:
                _px_l = s["pos"][:, 0] - _vdir[:, 1] * 0.58
                _py_l = s["pos"][:, 1] + _vdir[:, 0] * 0.58
                _px_r = s["pos"][:, 0] + _vdir[:, 1] * 0.58
                _py_r = s["pos"][:, 1] - _vdir[:, 0] * 0.58
                _l_l = self.lava_map[torch.floor(_px_l / self.cell).long().clamp(0, self.lava_map.shape[0] - 1),
                                     torch.floor(-_py_l / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)]
                _l_r = self.lava_map[torch.floor(_px_r / self.cell).long().clamp(0, self.lava_map.shape[0] - 1),
                                     torch.floor(-_py_r / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)]
                _on_bridge = (_l_l & _l_r) & on_solid & upright_ok
                t["mc_bridge"] = 2.5 * _on_bridge.float() * v_along.clamp(0.0, 1.5)
            # --- Strict Path-Direction Following & Anti-Straying Penalty ---
            _rel_p = s["pos"][:, :2] - self.path_origin
            _lat_s = _rel_p[:, 0] * (-self.path_dir[:, 1]) + _rel_p[:, 1] * self.path_dir[:, 0]
            _lat_err = _lat_s.abs()
            _lat_vel = s["vel_w"][:, 0] * (-self.path_dir[:, 1]) + s["vel_w"][:, 1] * self.path_dir[:, 0]
            _stray_out = (_lat_vel * torch.sign(_lat_s)).clamp(min=0.0)
            _face_cos = torch.cos(face_err).clamp(min=0.0)
            _prog = (v_along / self.speed.clamp(min=0.45)).clamp(0.0, 1.15)
            # Strict straight-line anti-veer corridor + heading lock (ZERO veering around blocks or walls!)
            _on_obs = (near_climb | near_jump | _mantling).float()
            t["mc_dir_align"] = (
                3.2 * torch.exp(-(_lat_err.square()) / 0.08) * _prog * moving
                + (1.2 + 2.5 * _on_obs) * _face_cos * _prog * moving
            )
            t["mc_stray_pen"] = (
                -(6.0 + 6.0 * _on_obs) * (_lat_err - 0.10).clamp(0.0, 2.5)
                - 3.5 * _stray_out * (_lat_err > 0.10).float()
                - 4.5 * (1.0 - torch.cos(face_err)) * _on_obs
            ) * moving
            self._mc_lat_err = _lat_err

            # --- Human Biomechanical Style (Walk, Sprint, Jump, Wall-Climb) ---
            # Joint indices (29 body DOFs): L hip_p=0, knee=3; R hip_p=6, knee=9; waist_p=14; L sh_p=15, elb=18; R sh_p=22, elb=25
            _jq = s["jq"]
            _l_hp, _r_hp = _jq[:, 0], _jq[:, 6]
            _l_sp, _r_sp = _jq[:, 15], _jq[:, 22]
            _l_el, _r_el = _jq[:, 18], _jq[:, 25]
            _wp = _jq[:, 14]
            # Contralateral human arm-leg counter-swing during walk & sprint (arms swing opposite to same-side leg!)
            _arm_leg_sync = (
                (-(_l_sp - 0.10) * (_l_hp + 0.15)).clamp(-0.35, 0.45)
                + (-(_r_sp - 0.10) * (_r_hp + 0.15)).clamp(-0.35, 0.45)
            )
            _is_sprint = (self.speed >= 1.55) & (~_agile_zone)
            _is_walk = (self.speed >= WALKING) & (self.speed < 1.55) & (~_agile_zone)
            _elb_tgt = torch.where(_is_sprint, torch.full_like(_l_el, 1.30), torch.full_like(_l_el, 0.75))
            _elb_ok = torch.exp(-((_l_el - _elb_tgt).square() + (_r_el - _elb_tgt).square()) / 0.40)
            _wp_tgt = torch.where(_is_sprint, torch.full_like(_wp, 0.16), torch.full_like(_wp, 0.04))
            _lean_ok = torch.exp(-(_wp - _wp_tgt).square() / 0.04)
            # Upward human arm drive during jump takeoff
            _jump_arm = (-(_l_sp + _r_sp) * 0.5).clamp(0.0, 1.5) * (near_jump & (vz_up > 0.4)).float()
            _spr_bonus = 2.2 * (v_along / self.speed.clamp(min=0.5)).clamp(0.0, 1.15) * _is_sprint.float()
            t["mc_human_gait"] = (
                1.6 * _arm_leg_sync * (_is_walk | _is_sprint).float()
                + 0.7 * _elb_ok * (_is_walk | _is_sprint).float()
                + 0.6 * _lean_ok * (_is_walk | _is_sprint).float()
                + 1.2 * _jump_arm
                + _spr_bonus
            )

            # --- 2-5 Block (1.46m - 3.66m) Vertical Human Wall Climbing (ZERO magic welds!) ---
            _sp_z0 = self.ep_spawn_z if self.long_horizon else self.spawn[self.level, self.col, 2]
            _above_base = (s["z"] - _sp_z0 - 0.75).clamp(min=0.0)
            if self.long_horizon:
                _climbing_wall = ((_step_ahead > 0.55) & (_hand_on_ledge.any(1) | _ft_on_high.any(1))) & (torso_grav[:, 2] < -0.35)
            else:
                _climbing_wall = (
                    ((_step_ahead > 0.35) & (_hand_on_ledge.any(1) | _ft_on_high.any(1)))
                    | (_above_base > 0.65)
                ) & (torso_grav[:, 2] < -0.30)
            self._climbing_wall = _climbing_wall
            _dz_wall = torch.where(_climbing_wall & ~self.fresh, (s["z"] - self.max_wall_z).clamp(0.0, 0.35), torch.zeros_like(s["z"]))
            t["mc_wall_climb"] = 55.0 * _dz_wall / self.dt
            self.max_wall_z = torch.where(_climbing_wall, torch.maximum(self.max_wall_z, s["z"]), self.max_wall_z)

            # Anti-stall: break stand-at-edge local optimum!
            moved_from_anchor = (s["pos"][:, :2] - self.stall_anchor).norm(dim=1) > 0.35
            self.stall_anchor = torch.where(moved_from_anchor[:, None], s["pos"][:, :2], self.stall_anchor)
            want_move = self.speed > 0.25
            self.stall_steps = torch.where(moved_from_anchor | (~want_move), torch.zeros_like(self.stall_steps), self.stall_steps + 1)
            stalling = (self.stall_steps > 70) & want_move
            t["mc_stall"] = -2.5 * stalling.float()
        if self.human_amp_clean:
            _ag = _agile_zone if (self.mc_agile and _agile_zone is not None) else torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            _vel_err2 = (self.vel_w - s["vel_w"]).square().sum(1) + _vz_pen
            if self.long_horizon and self.mc_agile and (_step_ahead is not None):
                _sheer_block = (_step_ahead > 0.92) | ((_g_root_now - _ga_all.amin(1)) > 2.40)
                _spd_err2 = (s["vel_w"].norm(dim=1) - self.speed.clamp(max=1.6)).square() + _vz_pen
                _tl_free = 2.4 * torch.exp(-_vel_err2 / 0.25) + 1.8 * torch.exp(-_vel_err2 / 1.40)
                _tl_steer = 1.6 * torch.exp(-_spd_err2 / 0.45) + 1.2 * torch.exp(-_vel_err2 / 2.20)
                t["track_lin"] = torch.where(_sheer_block, _tl_steer, _tl_free)
            else:
                t["track_lin"] = 2.4 * torch.exp(-_vel_err2 / 0.25) + 1.8 * torch.exp(-_vel_err2 / 1.40)
            t["track_ang"] = 1.0 * torch.exp(-((turn - s["ang"][:, 2]).square() + 0.5 * s["ang"][:, :2].square().sum(1)) / 0.40)
            # Natural human speed-proportional forward lean (0 deg stand -> 3.5 deg walk -> 12 deg sprint) + zero roll wobble
            _tgt_gx = (0.08 * self.speed).clamp(0.0, 0.22) * (~_ag).float()
            t["upright"] = 1.2 * torch.exp(-((s["grav"][:, 0] - _tgt_gx).square() / 0.06 + s["grav"][:, 1].square() / 0.03))
            t["pose"] = torch.zeros_like(t["pose"])
            t["foot_clearance"] = torch.zeros_like(t["foot_clearance"])
            t["foot_swing"] = torch.zeros_like(t["foot_swing"])
            # Penalize APPLIED actuator rate & jerk (never PPO Gaussian exploration noise!) + alive=+1.0
            _ds2 = getattr(self, "_d_sent", action - previous).square().sum(1)
            _dds2 = getattr(self, "_dd_sent", action - 2.0 * previous + prev2).square().sum(1)
            _st_now = (self.stall_steps >= 40) & (self.speed > 0.25) if self.mc_agile else torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            _tilted_bad = (torso_grav[:, 2] > -0.925) & (~_ag)
            t["alive"] = torch.where(_st_now | _tilted_bad, torch.zeros(self.n, device=self.dev), torch.ones(self.n, device=self.dev))
            # Continuous real-hardware smoothness EVERYWHERE (never disabled in agile_zone -> kills leg-snap hacking!)
            t["action_rate"] = torch.where(_ag, -0.050 * _ds2, -0.085 * _ds2)
            t["action_accel"] = torch.where(_ag, -0.020 * _dds2, -0.035 * _dds2)
            t["body_ang_vel"] = torch.where(_ag, -0.04 * s["ang"][:, :2].square().sum(1), -0.12 * s["ang"][:, :2].square().sum(1))
            t["joint_vel"] = -0.0020 * s["jv"].square().sum(1)
            t["foot_slip"] = -0.15 * (foot_v.square() * down).sum(1)
            # Clean symmetry & arm-thigh clearance on flat ground (~_ag): fixes tilted pelvis (waist_roll) & arms slapping legs!
            _q_all = self.sim.qpos[:, self.qadr]
            _l_sp_q, _r_sp_q = _q_all[:, 15], _q_all[:, 22]
            _l_sr_q, _r_sr_q = _q_all[:, 16], _q_all[:, 23]
            _w_roll = _q_all[:, 13]
            # Penalize arm sticking forward stiffly (asymmetric/raised) + manic >18-24cm high-stepping on flat!
            _max_fh_flat = (0.15 + 0.04 * self.speed).clamp(0.15, 0.24)[:, None]
            _arm_over = (
                (-_l_sp_q - 0.45).clamp(min=0.0).square() + (-_r_sp_q - 0.45).clamp(min=0.0).square()
                + 0.40 * (_l_sp_q + _r_sp_q).square()
                + 6.0 * (foot_h - _max_fh_flat).clamp(min=0.0).square().sum(1)
            )
            # Keep shoulder_roll cleanly out away from thighs (L >= +0.20, R <= -0.20) so Revo2 hands never slap legs!
            _arm_in = ((0.27 - _l_sr_q).clamp(min=0.0).square() + (_r_sr_q + 0.27).clamp(min=0.0).square())
            # Keep 3D hands cleanly outside hips/thighs (|hand_y| >= 0.23m) + neutral wrists so walk/jog contacts -> ~0%!
            _hp_rel = self.xpos[:, self.hand_bodies] - s["pos"][:, None, :]
            _cy_h, _sy_h = torch.cos(-s["yaw"])[:, None], torch.sin(-s["yaw"])[:, None]
            _hy_loc = _sy_h * _hp_rel[..., 0] + _cy_h * _hp_rel[..., 1]
            _hand_slap = ((0.23 - _hy_loc[:, 0]).clamp(min=0.0).square() + (_hy_loc[:, 1] + 0.23).clamp(min=0.0).square())
            _w_neutral = _q_all[:, 19:22].square().sum(1) + _q_all[:, 26:29].square().sum(1)
            _fag_m = (~_ag) & (~self.last_fallen_zone) & (self.speed <= 2.25)
            t["flat_arm_guard"] = (-2.5 * _arm_over - 18.0 * _arm_in - 40.0 * _hand_slap - 6.0 * _w_roll.square() - 1.5 * _w_neutral) * _fag_m.float()
            # Corridor discipline (active BOTH in Stage 1 flat and Stage 2 parkour!)
            _rel_p0 = s["pos"][:, :2] - self.path_origin
            _lat_s0 = _rel_p0[:, 0] * (-self.path_dir[:, 1]) + _rel_p0[:, 1] * self.path_dir[:, 0]
            _lat_e0 = _lat_s0.abs()
            _lat_v0 = s["vel_w"][:, 0] * (-self.path_dir[:, 1]) + s["vel_w"][:, 1] * self.path_dir[:, 0]
            _stray0 = (_lat_v0 * torch.sign(_lat_s0)).clamp(min=0.0)
            _v_al0 = (s["vel_w"] * self.path_dir).sum(1)
            _prog0 = (_v_al0 / self.speed.clamp(min=0.45)).clamp(0.0, 1.00)
            _fcos0 = torch.cos(face_err).clamp(min=0.0)
            t["mc_dir_align"] = (1.5 * torch.exp(-(_lat_e0.square()) / 0.08) * _prog0 + 0.5 * _fcos0 * _prog0) * moving
            if self.long_horizon:
                _corr_w = max(4.0, 0.08 * float(self.tile_m))
                t["mc_stray_pen"] = (-0.5 * (_lat_e0 - _corr_w).clamp(0.0, 3.0) - 0.3 * _stray0 * (_lat_e0 > _corr_w).float()) * moving
                _v_fwd_lh = (s["vel_w"] * (self.vel_w / self.speed.clamp(min=0.1)[:, None])).sum(1)
                t["lh_overspeed"] = -2.5 * (_v_fwd_lh - self.speed - 0.35).clamp(0.0, 2.0) * moving
            else:
                t["mc_stray_pen"] = (-4.0 * (_lat_e0 - 0.12).clamp(0.0, 2.0) - 1.5 * _stray0 * (_lat_e0 > 0.12).float()) * moving
            if "mc_human_gait" in t:
                t["mc_human_gait"] = torch.zeros_like(t["mc_human_gait"])
            if "mc_progress" in t:
                t["mc_progress"] = torch.zeros_like(t["mc_progress"])
            # Strong Stage 2 parkour rewards (safe under Multi-Critic because sadv is normalized independently of task adv!)
            if "mc_stall" in t:
                t["mc_stall"] = t["mc_stall"] * 1.6
            for _pk, _sc in (("mc_gap_land", 0.85), ("mc_climb", 0.85), ("mc_wall_climb", 0.90),
                             ("mc_drop_land", 0.85), ("mc_takeoff", 0.85), ("mc_climb_apex", 0.85),
                             ("mc_high_foot", 0.85), ("mc_leap_progress", 0.85), ("mc_ledge_grab", 0.85), ("stepup", 0.65)):
                if _pk in t:
                    t[_pk] = t[_pk] * _sc
        self._shape(t, s, down)
        # --- Phase 13: Human Fall Recovery / Get-Up Mode (HoST-style multi-stage, zero flop-farming!) ---
        if self.recovery_mode:
            self.knockdown_grace = (self.knockdown_grace - 1).clamp(min=0)
            _in_air_r = (~down).all(1)
            _mant_r = getattr(self, "_mantling_now", torch.zeros(self.n, dtype=torch.bool, device=self.dev))
            _is_fallen_now = ((torso_grav[:, 2] > -0.76) | ((s["z"] - _g_root_now) < 0.48)) & (~_mant_r) & (~(_in_air_r & ((s["z"] - _g_root_now) > 0.52)))
            _prev_was_f = self.was_fallen.clone()
            self.fallen_steps = torch.where(_is_fallen_now, self.fallen_steps + 1, torch.zeros_like(self.fallen_steps))
            _just_latched = (~_prev_was_f) & (self.fallen_steps == 4)
            self.was_fallen = self.was_fallen | (self.fallen_steps >= 4)

            _upr_stand = (torso_grav[:, 2] < -0.89) & ((s["z"] - _g_root_now) > 0.60) & down.any(1)
            self.upright_rec_steps = torch.where(self.was_fallen & _upr_stand, self.upright_rec_steps + 1, torch.zeros_like(self.upright_rec_steps))
            _rec_finished = self.was_fallen & (self.upright_rec_steps >= 10)
            _bonus_ok = _rec_finished & (self.getup_count == 0)
            self.getup_count = self.getup_count + _rec_finished.long()
            self.was_fallen = torch.where(_rec_finished, torch.zeros_like(self.was_fallen), self.was_fallen)
            self.is_fallen = _is_fallen_now
            _rec_active = _is_fallen_now | self.was_fallen
            self.last_fallen_zone = _rec_active.clone()

            # Prevent flop-farming: penalize unexpected flat-ground falls (NOT mountain drops or knockdown pushes!)
            _from_drop_or_kd = (self.land_timer > 0) | (self.knockdown_grace > 0) | (_agile_zone if _agile_zone is not None else False)
            _bad_flop = _just_latched & (~_from_drop_or_kd) & (~self.fresh)
            t["mc_flop_pen"] = -(10.0 / self.dt) * _bad_flop.float()

            # Strictly MONOTONIC stand-up & walk potential (ZERO discontinuity or cliff at z=0.48m!):
            #   Lying (+0.3/s) < All-fours (+2.8/s) < Kneel (+5.5/s) < Squat (+9.2/s) < Standing (+16/s) < Walking (+21/s)!
            _rec_f = _rec_active.float()
            _keep_f = 1.0 - _rec_f
            # On getup_recovery cols, NEVER apply flat_arm_guard / stray penalty / 20x action-rate cliff while learning get-up!
            _t_gr = getattr(self, "terrain", None)
            _on_gu_col = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            if _t_gr is not None and hasattr(_t_gr, "kinds"):
                for _ci_r, _kn_r in enumerate(_t_gr.kinds):
                    if _kn_r == "getup_recovery":
                        _on_gu_col |= (self.col == _ci_r)

            for _zk in ("track_lin", "track_ang", "upright", "mc_dir_align", "mc_stray_pen",
                        "mc_progress", "mc_stall", "mc_human_gait", "foot_slip", "body_contact"):
                if _zk in t:
                    t[_zk] = t[_zk] * _keep_f
            if "flat_arm_guard" in t:
                t["flat_arm_guard"] = t["flat_arm_guard"] * (_keep_f * (~_on_gu_col).float())
            if "alive" in t:
                # Standing upright strictly earns +5.0/s alive + calm balance bonus when standing still!
                _calm_ok = torch.exp(-s["vel_w"].square().sum(1) / 0.25) * (self.speed < 0.15).float()
                t["alive"] = torch.where(_rec_active, torch.zeros_like(t["alive"]), 5.0 + 3.0 * _calm_ok)

            # Per-env adaptive HoST gantry decay (if assist enabled)
            if self.assist_scale > 0.0 and bool(_rec_finished.any()):
                self.host_fmax = torch.where(_rec_finished, (self.host_fmax - 45.0).clamp(min=0.0), self.host_fmax)

            # Continuous monotonic standing potential active on BOTH fallen AND standing frames (for getup_recovery & fallen envs)!
            _rz_rel = (s["z"] - _g_root_now).clamp(0.0, 0.90)
            _tz_rel = (self.xpos[:, self.torso, 2] - _g_root_now).clamp(0.0, 1.20)
            _r_orient = (
                2.5 * ((-torso_grav[:, 2] + 1.0) * 0.5).clamp(0.0, 1.0)
                + 1.5 * ((-s["grav"][:, 2] + 1.0) * 0.5).clamp(0.0, 1.0)
                + 1.5 * torch.exp(-((torso_grav[:, 2] + 1.0).square()) / 0.25)
            )
            _r_height = (
                5.0 * ((_rz_rel - 0.05) / 0.70).clamp(0.0, 1.0)
                + 2.5 * ((_tz_rel - 0.12) / 0.84).clamp(0.0, 1.0)
            )
            _ft_xy_d2 = (foot[..., :2].mean(1) - s["pos"][:, :2]).square().sum(1)
            _r_feet = 2.0 * down.float().mean(1) * torch.exp(-_ft_xy_d2 / 0.22)
            _hp_r = self.xpos[:, self.hand_bodies]
            _gh_r = self._ground(_hp_r[..., 0], _hp_r[..., 1])
            _hand_grnd = ((_hp_r[..., 2] - _gh_r).abs() < 0.18).any(1).float()
            _r_push = 1.2 * _hand_grnd * s["lin"][:, 2].clamp(0.0, 1.2) * (_rz_rel < 0.54).float()
            _r_vz_up = 1.5 * s["lin"][:, 2].clamp(0.0, 1.2) * (_rz_rel < 0.62).float()
            _pot_mask = (_rec_active | _on_gu_col).float()
            t["mc_getup_shape"] = (_r_orient + _r_height + _r_feet + _r_push + _r_vz_up) * _pot_mask
            t["mc_getup_done"] = (15.0 / self.dt) * _bonus_ok.float()

            # Smooth continuous regularization (NO 20x jump when crossing z=0.48m!)
            _ds2_r = getattr(self, "_d_sent", action - previous).square().sum(1)
            _dds2_r = getattr(self, "_dd_sent", action - 2.0 * previous + prev2).square().sum(1)
            _soft_reg = _rec_active | _on_gu_col
            if "action_rate" in t:
                t["action_rate"] = torch.where(_soft_reg, -0.012 * _ds2_r, t["action_rate"])
            if "action_accel" in t:
                t["action_accel"] = torch.where(_soft_reg, -0.004 * _dds2_r, t["action_accel"])
            if "joint_vel" in t:
                t["joint_vel"] = torch.where(_soft_reg, -0.0003 * s["jv"].square().sum(1), t["joint_vel"])
            if "body_ang_vel" in t:
                t["body_ang_vel"] = torch.where(_soft_reg, -0.025 * s["ang"][:, :2].square().sum(1), t["body_ang_vel"])

            # Keep action_rate / body_ang_vel gentle during recovery
            if "action_rate" in t:
                t["action_rate"] = torch.where(_rec_active, -0.004 * _ds2_r, t["action_rate"])
            if "body_ang_vel" in t:
                t["body_ang_vel"] = torch.where(_rec_active, -0.02 * s["ang"][:, :2].square().sum(1), t["body_ang_vel"])

        # Compute strict anchor mask ALWAYS (for both recovery_mode AND climb_jump_mtn specialist):
        # ONLY anchor flat upright walking (NEVER brake 2-blk sprint runways, climbs, drops, or get-ups!)
        _t_k = getattr(self, "terrain", None)
        _is_flat_col = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        if _t_k is not None and hasattr(_t_k, "kinds"):
            _free_cols = ("climb_full_1blk", "climb_multi_blk", "gap_1to2blk", "gap_horiz_vert", "mountain_descent")
            for _ci, _kn in enumerate(_t_k.kinds):
                if _kn in _free_cols:
                    _is_flat_col &= (self.col != _ci)
        self.anchor_ok = _is_flat_col & (~self.last_fallen_zone) & (~(_agile_zone if _agile_zone is not None else False)) & (self.speed <= 1.80)

        if self.being_gate:
            gate = (t["track_lin"] / 2.0).clamp(0.0, 1.0)
            if self.mc_agile and _agile_zone is not None:
                gate = torch.where(_agile_zone, torch.ones_like(gate), gate)
            for k in ("upright", "pose", "track_ang"):
                t[k] = t[k] * gate
        r = sum(t.values()) * self.dt + self._bonus(s) + (_lh_bonus if _lh_bonus is not None else 0.0)
        self.peak = torch.where(landed, torch.zeros_like(self.peak), self.peak)
        self.air_time = torch.where(down, torch.zeros_like(self.air_time), self.air_time + self.dt)
        self.was_down, self.fresh[:] = down, False
        if self.steps[0] % 24 == 0:
            self.terms = {k: float(v.mean()) for k, v in t.items()}
            self.terms.update(slip=float((foot_v * down).sum() / down.sum().clamp(min=1)), lift=float(self.peak.max(1).values.mean()),
                              airborne=float((~down).float().mean()))
            if self.turn_cmds > 0:  # in-place pivots: achieved yaw rate along the requested one, and the request
                piv = turning.float()
                self.terms.update(pivot_req=float((turn.abs() * piv).sum() / piv.sum().clamp(min=1)),
                                  pivot_got=float((torch.sign(turn) * s["ang"][:, 2] * piv).sum() / piv.sum().clamp(min=1)))

        ground = self._ground(s["pos"][:, 0:1], s["pos"][:, 1:2])[:, 0]
        # a world whose physics blew up (NaN, or moving impossibly fast) ends as a fall and is reset
        nan = torch.isnan(self.sim.qpos).any(1) | (self.sim.qvel.abs().amax(1) > 100.0)
        if self.recovery_mode:
            # Non-terminating fall recovery: NEVER kill the episode on tilt or low height — force G1 to get back up!
            fell = nan | self._failed(s)
        elif self.mc_agile and hasattr(self, "_mantling_now"):
            _climb_ok = (self._mantling_now | getattr(self, "_near_tall_climb", torch.zeros_like(self._mantling_now)) | getattr(self, "_climbing_wall", torch.zeros_like(self._mantling_now))) & (not self.long_horizon)
            _tilt_thr = torch.where(_climb_ok, torch.full((self.n,), -math.cos(math.radians(82.0)), device=self.dev),
                                    torch.full((self.n,), -math.cos(math.radians(FALL_TILT_DEG)), device=self.dev))
            _h_thr = torch.where(_climb_ok, torch.full((self.n,), 0.22, device=self.dev),
                                 torch.full((self.n,), FALL_HEIGHT, device=self.dev))
            # On 2-5 block vertical walls, measure support height from feet (not roof 3m above the climber!)
            _eff_ground = torch.where(_climb_ok, torch.minimum(ground, foot[..., 2].amin(1) - self.site_z0), ground)
            fell = (s["grav"][:, 2] > _tilt_thr) | ((s["z"] - _eff_ground) < _h_thr) | nan | self._failed(s)
        else:
            fell = (s["grav"][:, 2] > -math.cos(math.radians(FALL_TILT_DEG))) | (s["z"] - ground < FALL_HEIGHT) | nan | self._failed(s)
        if self.mc_agile and (not self.long_horizon) and (not self.recovery_mode):
            fell = fell | ((self.stall_steps >= 220) & (self.speed > 0.25))
            # Hard anti-veer corridor termination on block/wall/gap columns: NEVER allow veering sideways around blocks!
            _lat_now = getattr(self, "_mc_lat_err", None)
            _tk_v = getattr(self, "terrain", None)
            if _lat_now is not None and _tk_v is not None and hasattr(_tk_v, "kinds"):
                _strict_col = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
                for _ci, _kn in enumerate(_tk_v.kinds):
                    if _kn in ("climb_full_1blk", "climb_multi_blk", "gap_1to2blk", "gap_horiz_vert"):
                        _strict_col |= (self.col == _ci)
                fell = fell | (_strict_col & (_lat_now > 0.90) & (self.speed > 0.25))
        if self.body_contact_fail > 0:
            fell = fell | (self.bc_steps.float() * self.dt > self.body_contact_fail)
        if self.lava_map is not None:
            ix_l = torch.floor(foot[..., 0] / self.cell).long().clamp(0, self.lava_map.shape[0] - 1)
            iz_l = torch.floor(-foot[..., 1] / self.cell).long().clamp(0, self.lava_map.shape[1] - 1)
            in_lava = self.lava_map[ix_l, iz_l] & (foot_h < 0.14)
            fell = fell | in_lava.any(1)
        elif self.trench_fail > 0:
            deck = self.spawn[self.level, self.col, 2] > 0.25
            g_ft = self._ground(foot[..., 0], foot[..., 1])
            fell = fell | (deck & (((g_ft < 0.08) & (foot_h < 0.05)).any(1) | (s['z'] < 0.55)))
        self.travel = ((s["pos"][:, 0:2] - self.start) * self.vel_w).sum(1) / self.speed.clamp(min=0.1)
        tile = self.tile_m
        sp = self.spawn[self.level, self.col]
        if self.long_horizon and self.goal_bank is not None:
            _x_lo = self.col.float() * tile + self.edge_margin
            _x_hi = (self.col.float() + 1.0) * tile - self.edge_margin
            _y_lo = -(tile - self.edge_margin)
            _y_hi = -self.edge_margin
            left = ((s["pos"][:, 0] < _x_lo) | (s["pos"][:, 0] > _x_hi) | (s["pos"][:, 1] < _y_lo) | (s["pos"][:, 1] > _y_hi)) & ~fell
        else:
            left = ((s["pos"][:, 0:2] - sp[:, 0:2]).abs().max(1).values > tile / 2 - self.edge_margin) & ~fell  # walked off its tile
        if self.climb_curr > 0:
            self.max_r = torch.maximum(self.max_r, (s["pos"][:, 0:2] - sp[:, 0:2]).abs().max(1).values)
        timed_out = ((self.steps >= self.ep_max_steps) | left | self._finished(s)) & ~fell
        done = fell | timed_out
        r = r - self.fall_penalty * fell.float()
        r = torch.nan_to_num(r, nan=0.0).clamp(-20.0, 20.0)  # one exploded world must not swamp the batch
        self.ep_ret += r
        self.ep_len += 1

        ids = done.nonzero().squeeze(-1)
        if len(ids):
            self.done_ret += self.ep_ret[ids].tolist()
            self.done_len += self.ep_len[ids].tolist()
            self._promote(ids, fell)
            if nan.any():
                self.sim.qpos.nan_to_num_(0.0), self.sim.qvel.nan_to_num_(0.0)
            self._reset(ids)
            o2, s = self._observe()
            o = torch.where(done[:, None], o2, o)
        resample = ((self.steps % self.resample_steps) == 0) & ~done & (self.steps > 0)
        if self.RESAMPLE and resample.any():
            rid = resample.nonzero().squeeze(-1)
            self._sample_commands(rid)
            self.start[rid], self.travel[rid] = s["pos"][rid, 0:2], 0.0
        self.hist = torch.roll(self.hist, -1, 1)
        self.hist[:, -1] = o
        self.hist[ids] = o[ids][:, None]
        self.thist = torch.roll(self.thist, -1, 1)
        self.thist[:, -1] = self._tobs
        self.thist[ids] = self._tobs[ids][:, None]
        return self.hist.clone(), self._priv(o, s), torch.nan_to_num(r), done, timed_out

    def pop_stats(self):
        ret, ln = self.done_ret, self.done_len
        self.done_ret, self.done_len = [], []
        m = lambda x: sum(x) / len(x) if x else float("nan")
        return m(ret), m(ln) * self.dt

    def level_by_kind(self) -> dict[str, float]:
        out = {}
        for c, k in enumerate(self.terrain.kinds):
            sel = self.col == c
            out[f"{k}{c}"] = float(self.level[sel].float().mean()) if sel.any() else float("nan")
        return out
