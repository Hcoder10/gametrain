"""GeneralSystem1Env: one Warp-vectorized, randomized, command-conditioned real-contact env for the general System 1.

Built on RealSystem1Env (subclass): the same G1 + Revo2 robot (`revo2.build_g1_revo2`), SafeActionFilter, velocity
governor, latency, DR (friction / motor strength / item mass), observation noise, the same fall rules (tilt, height,
collapse, non-foot/hand body contact) and the same sword-in-hand reset. The scene is `general_scene.general_arena()`:
every fixture is a mocap body posed per world at reset only, hinged parts are real joints, items are free bodies placed
only at reset, the two movers (pig, opponent) are kinematic and driven by the env every control step.

    env = GeneralSystem1Env(n=1024, device="cuda", scheduler="mixed")
    obs, info = env.reset(seed=0)
    env.set_command(mask, CommandSpec.pick("pork", "furnace_top"))    # any time; never touches qpos/qvel
    obs, rew, done, info = env.step(action41)

Hygiene (asserted / tested): model.neq == 0; after reset the env never writes qpos/qvel of the robot or the items and
never uses xfrc_applied. Fixture mocap poses are written only in `_reset`; mover mocap poses every step (kinematic
environment entities, not robot or items). Full API: /mnt/win/gameborn_runs/opus55_s1_general/COMMAND_API.md.
"""
from __future__ import annotations

import math
import random

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from . import commands as C
from . import general_scene as gs
from . import revo2
from . import safety as sf
from .commands import CommandSpec, Mode
from .env import CONTACT_HEIGHT, quat_rotate_inverse, yaw_of
from .gpu import GpuSim
from .real_env import (BODY_CONTACT_S, COLLAPSE_DROP, COLLAPSE_S, CONTACT_N, FALL_TILT, FALL_Z, FURNACE_DROP,
                       HAND_RATED_N, HIT_PEAK_N, NB, NH, ACT_DIM, REST_SPEED, STRIKE_CMD_RATE, STRIKE_HAND_SPEED,
                       STRIKE_REARM, STRIKE_SINK, UPRIGHT_TILT, RealSystem1Env, quat_mul, quat_rotate, settle_sword_grip)
from .spec import FOOT_SITES

ENTITY_NAMES = C.ENTITY_NAMES
EID = {k: i for i, k in enumerate(ENTITY_NAMES)}
NE = len(ENTITY_NAMES)
ITEMS = C.ITEMS
NI = len(ITEMS)
FAIL_REASONS = ("none", "timeout", "fell", "dropped", "sword_lost", "invalid", "unstable", "sword_in_hand")
R_NONE, R_TIMEOUT, R_FELL, R_DROPPED, R_SWORD, R_INVALID = range(6)
R_SWORD_IN_HAND = 7                 # PICK asked for the RIGHT hand while it holds the sword (6 = executor 'unstable')
# Phase 4 (D4): PICK with the sword in the right hand uses the LEFT hand ("auto"). If the left-hand PICK teacher turns out
# physically impossible this becomes False and such PICKs are invalid with reason sword_in_hand (System 2 stows first).
PICK_LEFT_WITH_SWORD = True
LEAF_CONTACT_DIST = 0.002           # m: a contact counts as touching the door leaf / lid when dist <= this
FALL_KINDS = ("none", "topple", "collision_end")
STRIKE_SPEED_GEN = 3.0              # PHASE3_PLAN: blade tip >= 3 m/s (relative to the torso) at impact
HELDOUT_SEED0 = 1_000_000
# fixture groups (placement order); radius = footprint + stand room
FX = ("furnace", "chest", "door", "stair", "gap", "table", "pedestal", "log")
FXI = {k: i for i, k in enumerate(FX)}
FX_RAD = (0.45, 0.45, 0.65, 0.70, 0.55, 0.40, 0.20, 0.35)
N_OBST = 10                         # rects 0..9 are obstacles (furnace .. log); 10..14 are riser caps
ARENA_R = (1.5, 3.6)
# where the robot (pelvis) stands to work each fixture: local x in front of the fixture origin
STAND_X = {"furnace": 0.75, "chest": 0.68, "door": 0.62, "stair": 0.80, "gap": 0.82, "table": 0.58, "pedestal": 0.48,
           "log": 0.95}
ENT_FX = {"furnace_top": "furnace", "furnace_bottom": "furnace", "chest_interior": "chest", "gap": "gap",
          "furnace": "furnace", "chest": "chest", "chest_lid": "chest", "door": "door", "stair": "stair",
          "ladder": "stair", "table": "table", "pedestal": "pedestal", "log": "log", "gap_ledge": "gap"}
SLOT_LOCAL = {"furnace_top": gs.SLOT_FURNACE_TOP, "furnace_bottom": gs.SLOT_FURNACE_BOTTOM, "chest_interior": gs.SLOT_CHEST,
              "gap": gs.SLOT_GAP}
# randomization ranges (lo, hi) and held-out bands (never sampled in training)
RANGES = dict(furnace_dz=(-0.06, 0.32), chest_dz=(0.0, 0.36), gap_dz=(-0.06, 0.29), support_h=(0.45, 0.85),
              rise=(0.10, 0.25), item_side=(0.045, 0.070), face=(0.0, 0.6))
HELDOUT = dict(furnace_dz=(0.17, 0.25), chest_dz=(0.20, 0.26), gap_dz=(0.20, 0.26), support_h=(0.62, 0.68),
               rise=(0.17, 0.19), item_side=(0.056, 0.060), face=(0.45, 0.6))
ITEM_MASS = (0.08, 0.35)
MOVER_SPEED = (0.3, 1.0)
MOVER_MIN_D = (0.75, 0.72)          # pig, opponent: never closer than this to the robot root (kinematic bodies never shove)
MOVER_HIT_Z = (gs.PIG_Z, gs.OPP_HIT_Z)
MOVER_R = (0.35, 0.20)
FLEE_SPRINT, FLEE_REST, FLEE_TIRED_V = 2.5, 1.5, 0.25
EVADE_MOVE = 1.0                    # MOVE evade also needs the robot to have moved this far (m)
TABLE_SPOTS = gs.TABLE_SPOTS
MODE_W = {Mode.MOVE_FLANK: 0.3, Mode.PICK_AND_PLACE: 0.3, Mode.STRIKE_TARGET: 0.2, Mode.PUSH_PULL_OPEN: 0.1,
          Mode.CLIMB_STEP: 0.1}
PI = math.pi


def chains() -> dict:
    """Scripted command chains (templates; 'held' resolves when the command is issued)."""
    S = CommandSpec
    return {
        "A_pig_to_furnace": [S.move("pig", approach=PI, speed=0.8), S.strike("pig", approach=PI),
                             S.pick("pork", None, phase="GRASP_ONLY"), S.pick("held", "furnace_top", phase="PLACE_HELD")],
        "B_escape_bridge": [S.move(None, rel="opponent", sign=-1, speed=0.7), S.push("door"), S.climb("stair", 1),
                            S.climb("stair", -1), S.pick("stone", "gap")],
        "C_flank_slash": [S.move("opponent", approach=PI, speed=0.8), S.strike("opponent", approach=PI)],
        "D_smelt": [S.pick("coal", "furnace_bottom"), S.pick("ore", "furnace_top")],
        "E_store": [S.push("chest_lid"), S.pick("plank", "chest_interior")],
    }


def _band(gen, k, dev, key, heldout):
    lo, hi = RANGES[key]
    b0, b1 = HELDOUT[key]
    u = torch.rand(k, device=dev, generator=gen)
    if heldout:
        return b0 + (b1 - b0) * u
    x = lo + u * ((hi - lo) - (b1 - b0))
    return torch.where(x >= b0, x + (b1 - b0), x)


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def _rotz(yaw, v):
    """Rotate (..., 3) or (..., 2) vectors by yaw (broadcast)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    x, y = v[..., 0], v[..., 1]
    out = [c * x - s * y, s * x + c * y]
    if v.shape[-1] == 3:
        out.append(v[..., 2])
    return torch.stack(out, -1)


def _yaw_quat(yaw):
    return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)


class _Sim(GpuSim):
    """GpuSim with per-world geometry sizes too (item sizes vary per world)."""

    def __init__(self, robot, nworld, device, nconmax, njmax):
        self.robot, self.nworld, self.device = robot, nworld, device
        mjm = robot.model
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = robot.init_qpos
        mjd.ctrl[:robot.nu] = robot.default_q
        mujoco.mj_forward(mjm, mjd)
        with wp.ScopedDevice(device):
            fields = ("geom_friction", "actuator_gainprm", "actuator_biasprm", "body_mass", "body_ipos", "body_inertia",
                      "body_subtreemass", "geom_size", "geom_aabb", "geom_rbound")
            self.m = mjw.put_model(mjm, batch_sizes={k: nworld for k in fields})
            self.d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=nconmax, njmax=njmax)
        f = dict(dtype=torch.float32, device=torch.device(device))
        self.default_q = torch.tensor(robot.default_q, **f)
        self.scale = torch.tensor(robot.action_scale, **f)
        self.lo, self.hi = torch.tensor(robot.target_lo, **f), torch.tensor(robot.target_hi, **f)
        self.qadr = torch.tensor(robot.qadr, dtype=torch.long, device=device)
        self.vadr = torch.tensor(robot.vadr, dtype=torch.long, device=device)
        self.qpos, self.qvel, self.ctrl = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel), wp.to_torch(self.d.ctrl)
        self.per_world = True
        self.friction = wp.to_torch(self.m.geom_friction)
        self.gain, self.bias = wp.to_torch(self.m.actuator_gainprm), wp.to_torch(self.m.actuator_biasprm)
        self.friction0, self.gain0, self.bias0 = self.friction[0].clone(), self.gain[0].clone(), self.bias[0].clone()
        self.body_mass, self.body_ipos = wp.to_torch(self.m.body_mass), wp.to_torch(self.m.body_ipos)
        self.body_inertia = wp.to_torch(self.m.body_inertia)
        self.subtree_mass = wp.to_torch(self.m.body_subtreemass)
        self.geom_size, self.geom_aabb = wp.to_torch(self.m.geom_size), wp.to_torch(self.m.geom_aabb)
        self.geom_rbound = wp.to_torch(self.m.geom_rbound)
        self.parent = [int(p) for p in mjm.body_parentid]
        self.ground_geoms = torch.tensor([g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] == 0], dtype=torch.long, device=device)
        self._graph = None


def default_reward(env, c: dict) -> torch.Tensor:
    """5*d(progress) + 10*done_event - 5*fell + dt*(0.4*upright + 0.2) - slip/torque/hand-force penalties."""
    dt = c["dt"]
    r = 5.0 * c["dphi"] + 10.0 * c["success_event"].float() - 5.0 * c["fell"].float()
    r = r + dt * (0.4 * c["upright"].clamp(min=0) + 0.2)
    r = r - dt * (2.0 * c["foot_slip"].square() + 0.5 * c["torque_frac"].square() + 0.5 * c["knee_contact"].float())
    return r - dt * 0.02 * c["hand_force_excess"]


class GeneralSystem1Env(RealSystem1Env):
    def __init__(self, n: int, device: str = "cuda", history: int = 4, episode_s: float = 40.0, seed: int = 0,
                 split: str = "train", dr: bool = True, obs_noise: bool = True,
                 safety: sf.SafetyConfig = sf.SafetyConfig(), noise: sf.NoiseConfig = sf.NoiseConfig(),
                 drc: sf.DRConfig = sf.DRConfig(), sword_in_hand: float = 0.5, scheduler: str | None = "mixed",
                 switch_p: float = 0.15, push: float = 0.0, reward_fn=None, nconmax: int = 192, njmax: int = 1000,
                 robot: revo2.Revo2Robot | None = None, chain_names: tuple | None = None,
                 sched_modes=None, sched_mode_w: dict | None = None, sched_dwell_s: tuple = (0.0, 0.0),
                 item_supports: str = "mixed", pick_max_dist: float | None = None,
                 pick_timeout_s: float | dict | None = None, real_g1_pd: bool = False):
        assert split in ("train", "heldout")
        self.split, self.heldout = split, split == "heldout"
        assert item_supports in ("mixed", "raised", "floor")
        self.item_supports = item_supports
        # opt-in PICK scheduling knobs (pick specialist; default None = unchanged behaviour):
        #   pick_max_dist: scheduled single PICK FULL commands draw (item, slot) pairs whose reset distance (item centre ->
        #     slot centre, xy) is <= this (m); a world with no such pair gets a GRASP_ONLY of a random item instead.
        #   pick_timeout_s: timeout for PICK commands that do not set timeout_s: a float, or {"FULL"|"GRASP_ONLY"|
        #     "PLACE_HELD": seconds} (missing phases keep the commands.DEFAULT_TIMEOUT_S default).
        self.pick_max_dist = pick_max_dist
        self.pick_timeout_s = pick_timeout_s
        seed = self._check_seed(seed)
        self.robot = robot or revo2.build_g1_revo2(add=(gs.general_arena(),), real_g1_pd=real_g1_pd)
        r, m = self.robot, self.robot.model
        assert m.neq == 0, "GeneralSystem1Env: the model must have no equality constraints"
        self.n, self.dev = n, torch.device(device)
        self.history, self.dr, self.obs_noise = history, dr, obs_noise
        self.safety_cfg, self.noise, self.drc = safety, noise, drc
        assert push == 0.0, "no root-velocity kicks in GeneralSystem1Env: no qvel writes to the robot after reset"
        self.sword_in_hand, self.push = sword_in_hand, push
        self.scheduler, self.switch_p = scheduler, switch_p
        self.reward_fn = reward_fn or default_reward
        self.dt = float(r.physics.control_dt)
        self.decim = int(r.physics.decimation)
        self.max_steps = int(episode_s / self.dt)
        self.seed = seed
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.pyrng = random.Random(seed)
        self.sched_modes = None if sched_modes is None else tuple(Mode(int(x)) for x in sched_modes)
        mw = dict(MODE_W if sched_mode_w is None else {Mode(int(k)): float(v) for k, v in sched_mode_w.items()})
        if self.sched_modes is not None:
            mw = {k: v for k, v in mw.items() if k in self.sched_modes}
            if not mw and Mode.HOLD in self.sched_modes:
                mw = {Mode.HOLD: 1.0}
        assert mw, "no schedulable mode"
        self.sched_mode_w = mw
        self.sched_dwell = (int(round(sched_dwell_s[0] / 0.02)), int(round(sched_dwell_s[1] / 0.02)))
        lib = chains()
        if self.sched_modes is not None:   # drop stages whose mode is not allowed; empty chains are not drawn
            lib = {k: [s for s in v if s.mode in self.sched_modes] for k, v in lib.items()}
            lib = {k: v for k, v in lib.items() if v}
        self.chain_lib = lib
        self.chain_names = tuple(c for c in (chain_names or lib) if c in lib)
        f = dict(device=self.dev, dtype=torch.float32)
        self.f = f
        L = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=self.dev)

        self.sim = _Sim(r.robot, n, device, nconmax, njmax)
        sm, sd = self.sim.m, self.sim.d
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
        self.qpos, self.qvel, self.ctrl = self.sim.qpos, self.sim.qvel, self.sim.ctrl
        self.xpos, self.xquat = wp.to_torch(sd.xpos), wp.to_torch(sd.xquat)
        self.site = wp.to_torch(sd.site_xpos)
        self.sens = wp.to_torch(sd.sensordata)
        self.mocap_pos, self.mocap_quat = wp.to_torch(sd.mocap_pos), wp.to_torch(sd.mocap_quat)
        self.act_force = wp.to_torch(sd.actuator_force)
        self.warm = wp.to_torch(sd.qacc_warmstart)
        self.con_geom = wp.to_torch(sd.contact.geom)
        self.con_world = wp.to_torch(sd.contact.worldid)
        self.nacon = wp.to_torch(sd.nacon)
        self.con_dist = wp.to_torch(sd.contact.dist)
        self.xfrc = wp.to_torch(sd.xfrc_applied)

        # ---------------------------------------------------------------------------------------------- indices
        nm2 = lambda t, s: mujoco.mj_name2id(m, t, s)
        J, BODY, SITE, SENS, GEOM = (mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE,
                                     mujoco.mjtObj.mjOBJ_SENSOR, mujoco.mjtObj.mjOBJ_GEOM)
        self.qadr, self.vadr, self.default_q = self.sim.qadr, self.sim.vadr, self.sim.default_q
        self.scale, self.lo, self.hi = self.sim.scale, self.sim.lo, self.sim.hi
        self.hand_act, self.hand_qadr, self.hand_vadr = L(r.hand_act), L(r.hand_qadr), L(r.hand_vadr)
        self.touch_adr = L(r.touch_adr)
        self.grasp_site, self.tip_site = L(r.grasp_site), L(r.tip_site)
        self.Mh = torch.tensor(revo2.command_matrix(), **f)
        self.hand_closed = self.Mh.sum(1)
        self.hand_rated = torch.tensor(HAND_RATED_N, **f)
        self.Mh_sel = (self.Mh > 0).float()
        self.hand_onset = torch.tensor(revo2.command_onsets(), **f)
        self.vmax = torch.tensor(sf.velocity_limits(r.joint_names), **f)
        self.tau_max = torch.tensor(m.actuator_forcerange[:NB, 1], **f)
        self.items = ITEMS + ("sword",)
        self.item_body = L([nm2(BODY, i) for i in self.items])
        self.item_qadr = [int(m.jnt_qposadr[nm2(J, f"{i}_free")]) for i in self.items]
        self.item_vadr = [int(m.jnt_dofadr[nm2(J, f"{i}_free")]) for i in self.items]
        self.I = {k: i for i, k in enumerate(self.items)}
        self.item_geom = L([nm2(GEOM, f"{i}_geom") for i in ITEMS])
        self.iq = L([self.item_qadr[i] for i in range(NI)])          # (NI,) qpos address of each item
        self.iv = L([self.item_vadr[i] for i in range(NI)])
        self.mocap = {nm: int(m.body_mocapid[nm2(BODY, nm)]) for nm in gs.MOCAP_BODIES}
        self.park = {nm: torch.tensor(p, **f) for nm, p in gs.PARK.items()}
        self.door_q = L([m.jnt_qposadr[nm2(J, f"door_{s}_hinge")] for s in "lr"])
        self.door_v = L([m.jnt_dofadr[nm2(J, f"door_{s}_hinge")] for s in "lr"])
        self.lid_q = int(m.jnt_qposadr[nm2(J, "chest_hinge")])
        self.lid_v = int(m.jnt_dofadr[nm2(J, "chest_hinge")])
        self.s_door_bar = L([nm2(SITE, f"door_{s}_bar_site") for s in "lr"])
        self.door_leaf = L([nm2(BODY, f"door_{s}_leaf") for s in "lr"])
        self.s_chest_lip = nm2(SITE, "chest_lip_site")
        self.s_sword_tip, self.s_sword_grip = nm2(SITE, "sword_tip"), nm2(SITE, "sword_grip_site")
        self.tgt_touch = L([m.sensor_adr[nm2(SENS, s)] for s in ("pig_touch", "opponent_touch", "log_touch")])
        self.torso = nm2(BODY, "torso_link")
        self.knees = L([nm2(BODY, "left_knee_link"), nm2(BODY, "right_knee_link")])
        self.hips = L([nm2(BODY, "left_hip_pitch_link"), nm2(BODY, "right_hip_pitch_link")])
        self.feet = L([nm2(SITE, s) for s in FOOT_SITES])
        self.init_qpos = torch.tensor(r.init_qpos, **f)
        root_id = m.body_rootid[nm2(BODY, "pelvis")]
        gname = [mujoco.mj_id2name(m, GEOM, g) or "" for g in range(m.ngeom)]
        on_robot = m.body_rootid[m.geom_bodyid] == root_id
        is_hand = (m.geom_contype & revo2.BIT_HAND) > 0
        collides = (m.geom_contype | m.geom_conaffinity) > 0
        robot_body = on_robot & ~is_hand & np.array(["_foot" not in g for g in gname]) & collides
        free_bodies = set(int(b) for b in m.jnt_bodyid[m.jnt_type == mujoco.mjtJoint.mjJNT_FREE]) - {int(root_id)}
        env_geom = ~on_robot & np.array([int(m.geom_bodyid[g]) not in free_bodies for g in range(m.ngeom)]) & collides
        self.g_robot_body = torch.tensor(robot_body, device=self.dev)
        self.g_env = torch.tensor(env_geom, device=self.dev)
        side = np.full(m.ngeom, -1)
        side[on_robot & is_hand & np.array([g.startswith("left") for g in gname])] = 0
        side[on_robot & is_hand & np.array([g.startswith("right") for g in gname])] = 1
        self.g_side = L(side)
        gi = np.full(m.ngeom, -1)
        for i, nm in enumerate(ITEMS):
            gi[nm2(GEOM, f"{nm}_geom")] = i
        self.g_item = L(gi)
        # Phase 4 (D4): robot arm geoms (forearm/elbow, wrist, palm, fingers: every geom in the elbow-link subtrees, both
        # arms; the robot pushes doors with the unsensed fist / wrist / forearm too) and door-leaf / chest-lid geoms
        par = m.body_parentid
        def _in_sub(b, root_b):
            while b > 0:
                if b == root_b:
                    return True
                b = par[b]
            return False
        elb = [nm2(BODY, "left_elbow_link"), nm2(BODY, "right_elbow_link")]
        arm_side = np.full(m.ngeom, -1)
        for g in range(m.ngeom):
            if on_robot[g] and collides[g]:
                for s_, eb in enumerate(elb):
                    if _in_sub(int(m.geom_bodyid[g]), int(eb)):
                        arm_side[g] = s_
        self.g_arm = L(arm_side) >= 0
        leaf = np.zeros(m.ngeom, dtype=np.int64)
        lid_body = int(m.jnt_bodyid[nm2(J, "chest_hinge")])
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if not collides[g]:
                continue
            if b in (int(self.door_leaf[0]), int(self.door_leaf[1])):
                leaf[g] = 1
            elif b == lid_body:
                leaf[g] = 2
        self.g_leaf = L(leaf)
        assert int((leaf == 1).sum()) >= 2 and int((leaf == 2).sum()) >= 1 and int((arm_side >= 0).sum()) >= 10
        self.stand_z = float(r.init_qpos[2])
        d0 = mujoco.MjData(m)
        d0.qpos[:] = r.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.feet[0]), 2])
        self.ctrl0 = torch.zeros(m.nu, **f)
        self.ctrl0[:NB] = self.default_q

        sw = settle_sword_grip(r)
        self.sword_settle = sw
        self.sw_hand_q = torch.tensor(sw["hand_q"], **f)
        self.sw_pos, self.sw_quat = torch.tensor(sw["pos"], **f), torch.tensor(sw["quat"], **f)
        self.sw_cmd = torch.tensor(sw["cmd"], **f)
        self.sw_arm_q = torch.tensor(sw["arm_q"], **f)
        self.sw_arm_a = (self.sw_arm_q - self.default_q) / self.scale
        self.sword_park = torch.tensor(gs.SWORD_PARK, **f)
        self.sword_park_q = torch.tensor(gs.rs.SWORD_HOME_QUAT, **f)

        clip = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale
        self.filter = sf.SafeActionFilter(safety, n, NB, NH, self.dev, clip=clip)
        self.lat_sub = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.fric_s, self.mass_s, self.str_s = torch.ones(n, **f), torch.ones(n, **f), torch.ones(n, **f)
        self.fric0 = self.sim.friction[0].clone()
        self.mass0 = self.sim.body_mass[0, self.item_body].clone()
        self.ipos0 = self.sim.body_ipos[0, self.item_body].clone()
        self.inertia0 = self.sim.body_inertia[0, self.item_body].clone()

        # ---------------------------------------------------------------------------------------------- state
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=self.dev)
        self._z = z
        self.steps, self.ep_len = z(n, dt=torch.long), z(n, dt=torch.long)
        self.low_steps, self.contact_steps = z(n, dt=torch.long), z(n, dt=torch.long)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.foot_xy = z(n, 2, 2)
        self.ep_ret = z(n)
        self.prev_ctrl = self.ctrl0.repeat(n, 1)
        self.a1, self.a2 = z(n, NB), z(n, NB)
        self.next_push = z(n, dt=torch.long)
        self.ep_act_sq, self.ep_sat = z(n), z(n)
        self.last_touch = z(n, 12)
        # scene parameters (per world)
        self.fx_pos, self.fx_yaw = z(n, len(FX), 3), z(n, len(FX))      # fixture origins at floor level, yaw
        self.fx_dz = z(n, len(FX))                                       # vertical offset / height parameter
        self.door_side = z(n, dt=torch.long)
        self.rise = z(n)
        self.item_halfs = z(n, NI, 3)
        self.item_mass = z(n, NI)
        self.mv_pos, self.mv_yaw, self.mv_vel = z(n, 2, 2), z(n, 2), z(n, 2, 2)
        self.mv_speed, self.mv_beh, self.mv_turn = z(n, 2), z(n, 2, dt=torch.long), z(n, 2)
        self.mv_rc, self.mv_cdir, self.mv_flee_t = z(n, 2), torch.ones(n, 2, **f), z(n, 2)
        self.mv_ctr = z(n, 2, 2)                    # circle behaviour: fixed orbit centre per mover
        # strike tracking (3 targets: pig, opponent, log)
        self.last_tip, self.last_spd = z(n, 3), z(n)
        self.last_hand, self.last_hspd, self.last_arm_rate = z(n, 3), z(n), z(n)
        self.tgt_touching = z(n, 3, dt=torch.bool)
        self.tgt_armed = torch.ones(n, 3, dtype=torch.bool, device=self.dev)
        self.hits = z(n, 3, dt=torch.long)
        self.hand_item = z(n, 2, NI, dt=torch.bool)
        self.item_other = z(n, NI, dt=torch.bool)
        # command state
        self.cmd_spec: list = [None] * n
        self.sched_queue: list = [[] for _ in range(n)]
        self.sched_chain: list = [""] * n
        self._init_cmd_state()
        self.by_mode_ok = {md.name: [] for md in Mode}
        self.by_mode_fall = {md.name: [] for md in Mode}
        self._m, self.terms = {}, {}
        self.rects = None

        self._dirty, self._held_stale, self.held_idx = True, True, None
        self.mode_stats = torch.zeros(len(Mode), 5, **f)   # finished, done, fell, of which topple, collision_end
        self._mv_hit_z = torch.tensor(MOVER_HIT_Z, **f)
        self._line_ents = torch.tensor([EID[k] for k in C.ITEMS + C.MOVERS + ("held",)], dtype=torch.long, device=self.dev)
        self._line_so = torch.tensor([0.42] * NI + [0.9, 0.9, 0.42], **f)
        self.obs_dim = None
        self._reset(torch.arange(n, device=self.dev))
        self._kinematics()
        self._refresh()
        o = self._observe_g()
        self.obs_dim = o.shape[1]
        self.priv_dim = self.obs_dim + 10
        self.act_dim = ACT_DIM
        self.hist = z(n, history, self.obs_dim)
        self.hist[:] = o[:, None]
        self.priv = self._priv_g(o)

    # ================================================================================================ seeds / reset
    def _check_seed(self, seed):
        if self.heldout:
            return seed + HELDOUT_SEED0 if seed < HELDOUT_SEED0 else seed
        assert seed < HELDOUT_SEED0, f"train seeds must be < {HELDOUT_SEED0} (held-out range)"
        return seed

    def reset(self, seed: int | None = None):
        """Reset every world (new randomized scene + scheduled command). Returns (obs, info)."""
        if seed is not None:
            seed = self._check_seed(seed)
            self.seed = seed
            self.gen.manual_seed(seed)
            self.pyrng.seed(seed)
        ids = torch.arange(self.n, device=self.dev)
        self._reset(ids)
        self._kinematics()
        self._refresh()
        o = self._observe_g()
        self.hist[:] = o[:, None]
        self.priv = self._priv_g(o)
        return o, self._info(torch.zeros(self.n, dtype=torch.bool, device=self.dev), ids_reset=ids)

    def reset_all(self):
        o, _ = self.reset()
        return self.hist.clone(), self.priv

    def _rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(shape, device=self.dev, generator=self.gen)

    def _place_fixtures(self, k, cands: int = 64):
        """Non-overlapping fixture placement on a ring around the spawn: `cands` candidate layouts per world sampled at
        once, the first one with every pair >= r_i + r_j + 0.5 m apart is kept (else the least-overlapping one)."""
        nf, K = len(FX), cands
        rad = torch.tensor(FX_RAD, **self.f)
        perm = torch.argsort(self._rand(k, K, nf), -1).float()
        a = (perm + self._rand(k, K, nf, lo=-0.3, hi=0.3)) * (2 * PI / nf) + self._rand(k, K, 1, lo=0, hi=2 * PI)
        lo = ARENA_R[0] + rad
        r_ = lo + self._rand(k, K, nf) * (ARENA_R[1] - lo)
        p = torch.stack([r_ * torch.cos(a), r_ * torch.sin(a)], -1)                     # (k, K, nf, 2)
        dd = (p[:, :, :, None] - p[:, :, None]).norm(dim=-1)
        need = rad[:, None] + rad[None] + 0.5
        viol = (need - dd).clamp(min=0) * (~torch.eye(nf, dtype=torch.bool, device=self.dev))
        score = viol.sum((-1, -2))                                                       # (k, K) 0 = valid
        best = torch.where(score == 0, torch.arange(K, device=self.dev).float(), K + score).argmin(1)
        ar = torch.arange(k, device=self.dev)
        ang, rr = a[ar, best], r_[ar, best]
        pos = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang), torch.zeros_like(rr)], -1)
        off = _band(self.gen, k * nf, self.dev, "face", self.heldout).view(k, nf)
        off = off * torch.where(self._rand(k, nf) < 0.5, -1.0, 1.0)
        yaw = _wrap(ang + PI + off)                         # front (+x local) faces the arena centre (+- off)
        return pos, yaw

    def _reset(self, ids: torch.Tensor):
        k = len(ids)
        if k == 0:
            return
        f, ho = self.f, self.heldout
        for buf in (self.steps, self.ep_len, self.low_steps, self.contact_steps, self.hits, self.fell_kind):
            buf[ids] = 0
        self.leaf_touch[ids] = False
        self.push_credit[ids] = False
        for buf in (self.ep_ret, self.a1, self.a2, self.ep_act_sq, self.ep_sat, self.last_touch, self.last_spd,
                    self.last_hspd, self.last_arm_rate, self.mv_flee_t):
            buf[ids] = 0.0
        self.fresh[ids] = True
        self.tgt_touching[ids] = False
        self.tgt_armed[ids] = True
        self.hand_item[ids] = False
        self.item_other[ids] = False
        # ---- fixtures
        self._dirty = True
        self._g_valid = False
        pos, yaw = self._place_fixtures(k)
        self.fx_pos[ids], self.fx_yaw[ids] = pos, yaw
        dz = torch.zeros(k, len(FX), **f)
        dz[:, FXI["furnace"]] = _band(self.gen, k, self.dev, "furnace_dz", ho)
        dz[:, FXI["chest"]] = _band(self.gen, k, self.dev, "chest_dz", ho)
        dz[:, FXI["gap"]] = _band(self.gen, k, self.dev, "gap_dz", ho)
        dz[:, FXI["table"]] = _band(self.gen, k, self.dev, "support_h", ho)
        dz[:, FXI["pedestal"]] = _band(self.gen, k, self.dev, "support_h", ho)
        rise = _band(self.gen, k, self.dev, "rise", ho)
        self.fx_dz[ids], self.rise[ids] = dz, rise
        side = (self._rand(k) < 0.5).long()
        self.door_side[ids] = side
        mp, mq = self.mocap_pos, self.mocap_quat
        q = _yaw_quat(yaw)
        for nm, g in (("furnace", "furnace"), ("chest", "chest"), ("gap", "gap"), ("table", "table"),
                      ("pedestal", "pedestal"), ("log", "log")):
            j = FXI[g]
            p = pos[:, j].clone()
            p[:, 2] = dz[:, j]
            mp[ids, self.mocap[nm]] = p
            mq[ids, self.mocap[nm]] = q[:, j]
        for i in range(3):
            p = pos[:, FXI["stair"]].clone()
            p[:, 2] = (i + 1) * rise
            mp[ids, self.mocap[f"stair{i + 1}"]] = p
            mq[ids, self.mocap[f"stair{i + 1}"]] = q[:, FXI["stair"]]
        for s_, nm in enumerate(("door_l", "door_r")):
            act = (side == s_)[:, None]
            mp[ids, self.mocap[nm]] = torch.where(act, pos[:, FXI["door"]], self.park[nm].expand(k, 3))
            mq[ids, self.mocap[nm]] = torch.where(act, q[:, FXI["door"]], torch.tensor([1.0, 0, 0, 0], **f).expand(k, 4))
        # ---- movers
        a = self._rand(k, 2, lo=-PI, hi=PI)
        r_ = self._rand(k, 2, lo=1.4, hi=3.2)
        self.mv_pos[ids] = torch.stack([r_ * torch.cos(a), r_ * torch.sin(a)], -1)
        self.mv_yaw[ids] = self._rand(k, 2, lo=-PI, hi=PI)
        self.mv_vel[ids] = 0.0
        self.mv_speed[ids] = self._rand(k, 2, lo=MOVER_SPEED[0], hi=MOVER_SPEED[1])
        self.mv_beh[ids] = torch.randint(0, 3, (k, 2), generator=self.gen, device=self.dev)
        self.mv_turn[ids] = 0.0
        self.mv_rc[ids] = self._rand(k, 2, lo=0.8, hi=1.5)
        # circle behaviour orbits a FIXED centre (sampled near its spawn, inside the arena), not the robot
        self.mv_ctr[ids] = self.mv_pos[ids] * (1.0 - (self.mv_rc[ids] / self.mv_pos[ids].norm(dim=-1).clamp(min=1e-3)).clamp(max=0.9))[..., None]
        self.mv_cdir[ids] = torch.where(self._rand(k, 2) < 0.5, -1.0, 1.0)
        for j, nm in enumerate(("pig", "opponent")):
            p = torch.cat([self.mv_pos[ids, j], torch.zeros(k, 1, **f)], 1)
            mp[ids, self.mocap[nm]] = p
            mq[ids, self.mocap[nm]] = _yaw_quat(self.mv_yaw[ids, j])
        # ---- robot
        qp = self.init_qpos.unsqueeze(0).repeat(k, 1)
        ryaw = self._rand(k, lo=-PI, hi=PI)
        qp[:, 0], qp[:, 1] = self._rand(k, lo=-0.3, hi=0.3), self._rand(k, lo=-0.3, hi=0.3)
        qp[:, 3], qp[:, 4], qp[:, 5], qp[:, 6] = torch.cos(ryaw / 2), 0.0, 0.0, torch.sin(ryaw / 2)
        qp[:, self.door_q[0]] = 0.0
        qp[:, self.door_q[1]] = 0.0
        lid_open0 = self._rand(k) < 0.35                                    # some chests start open (resting on the stop)
        # ---- items: size, mass, support, pose
        side_ = _band(self.gen, k * NI, self.dev, "item_side", ho).view(k, NI)
        fac = self._rand(k, NI, 3, lo=0.85, hi=1.0)
        fac[:, :, 0] = 1.0
        fac[:, ITEMS.index("plank"), 2] = 0.7
        half = 0.5 * side_[..., None] * fac
        self.item_halfs[ids] = half
        mass = self._rand(k, NI, lo=ITEM_MASS[0], hi=ITEM_MASS[1])
        self.item_mass[ids] = mass
        perm = torch.argsort(self._rand(k, NI), 1)              # item order for support assignment
        n_tab = torch.randint(0, 3, (k,), generator=self.gen, device=self.dev)
        n_ped = (self._rand(k) < 0.6).long()
        if self.item_supports == "raised":          # every item on a riser: 4 on the table, 1 on the pedestal
            n_tab, n_ped = torch.full_like(n_tab, 4), torch.ones_like(n_ped)
        elif self.item_supports == "floor":
            n_tab, n_ped = torch.zeros_like(n_tab), torch.zeros_like(n_ped)
        rank = torch.argsort(perm, 1)                           # rank of each item in the permutation
        on_tab = rank < n_tab[:, None]
        on_ped = (rank >= n_tab[:, None]) & (rank < (n_tab + n_ped)[:, None])
        spots = torch.tensor(TABLE_SPOTS, **f)
        sp_perm = torch.argsort(self._rand(k, 4), 1)
        tab_local = spots[sp_perm.gather(1, rank.clamp(max=3))]  # (k, NI, 2)
        ty, tp = yaw[:, FXI["table"]], pos[:, FXI["table"]]
        tab_xy = tp[:, None, :2] + _rotz(ty[:, None], tab_local)
        ped_xy = pos[:, None, FXI["pedestal"], :2].expand(k, NI, 2)
        fa = (torch.argsort(self._rand(k, NI), 1).float() + self._rand(k, NI, lo=-0.25, hi=0.25)) * (2 * PI / NI) \
            + self._rand(k, 1, lo=0, hi=2 * PI)
        fr = self._rand(k, NI, lo=0.8, hi=1.3)
        floor_xy = torch.stack([fr * torch.cos(fa), fr * torch.sin(fa)], -1)
        xy = torch.where(on_tab[..., None], tab_xy, torch.where(on_ped[..., None], ped_xy, floor_xy))
        sup = torch.where(on_tab, dz[:, None, FXI["table"]], torch.where(on_ped, dz[:, None, FXI["pedestal"]], torch.zeros_like(fr)))
        sup = sup + (on_tab | on_ped).float() * gs.RISER_H                 # the riser cap under the item
        iz = sup + half[..., 2] + 0.0015
        iyaw = self._rand(k, NI, lo=-PI, hi=PI)
        iqt = _yaw_quat(iyaw)
        for i in range(NI):
            a0 = self.item_qadr[i]
            qp[:, a0:a0 + 2] = xy[:, i]
            qp[:, a0 + 2] = iz[:, i]
            qp[:, a0 + 3:a0 + 7] = iqt[:, i]
        self.item_support0 = getattr(self, "item_support0", torch.zeros(self.n, NI, **f))
        self.item_support0[ids] = sup
        # per-world geometry and mass properties of the items (+ item-mass DR)
        ms = sf.uniform(self.drc.item_mass, k, self.dev, self.gen) if self.dr else torch.ones(k, **f)
        self.mass_s[ids] = ms
        for i in range(NI):
            g, b = int(self.item_geom[i]), int(self.item_body[i])
            h = half[:, i]
            self.sim.geom_size[ids, g] = h
            self.sim.geom_aabb[ids, g, 0] = 0.0
            self.sim.geom_aabb[ids, g, 1] = h
            self.sim.geom_rbound[ids, g] = h.norm(dim=1)
            mm = mass[:, i] * ms
            I = mm[:, None] / 3.0 * torch.stack([h[:, 1] ** 2 + h[:, 2] ** 2, h[:, 0] ** 2 + h[:, 2] ** 2, h[:, 0] ** 2 + h[:, 1] ** 2], 1)
            self.sim.set_body(ids, b, mm, torch.zeros(k, 3, **f), I)
        sb = int(self.item_body[NI])
        self.sim.set_body(ids, sb, self.mass0[NI] * ms, self.ipos0[NI].expand(k, 3).clone(), self.inertia0[NI][None] * ms[:, None])
        # ---- sword: in the right hand (settled grasp) or parked
        hand_state = torch.zeros(k, NH, **f)
        self._new_segments(ids)            # picks each world's chain / first command (python), decides the sword
        want = torch.tensor([self._needs_sword(int(i)) for i in ids.tolist()], dtype=torch.bool, device=self.dev)
        push_lid = torch.tensor([(self.cmd_spec[i] is not None and self.cmd_spec[i].mode == Mode.PUSH_PULL_OPEN
                                  and self.cmd_spec[i].target == "chest_lid") for i in ids.tolist()], dtype=torch.bool, device=self.dev)
        qp[:, self.lid_q] = torch.where(lid_open0 & ~push_lid, 1.9, 0.0)   # a first "open the chest" starts closed
        sw = want | (self._rand(k) < self.sword_in_hand)
        a0 = self.item_qadr[NI]
        qp[:, a0:a0 + 3] = self.sword_park
        qp[:, a0 + 3:a0 + 7] = self.sword_park_q
        if sw.any():
            si = sw.nonzero().squeeze(-1)
            root_q = qp[si, 3:7]
            qp[si, a0:a0 + 3] = qp[si, 0:3] + quat_rotate(root_q, self.sw_pos.expand(len(si), 3))
            qp[si, a0 + 3:a0 + 7] = quat_mul(root_q, self.sw_quat.expand(len(si), 4))
            qp[si[:, None], self.hand_qadr[11:][None]] = self.sw_hand_q
            qp[si[:, None], self.qadr[None]] = self.sw_arm_q
            hand_state[sw, 6:] = self.sw_cmd
        self.qpos[ids] = qp
        self.qvel[ids] = 0.0
        self.warm[ids] = 0.0
        body_state = torch.zeros(k, NB, **f)
        body_state[sw] = self.sw_arm_a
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
            fr_ = sf.uniform(self.drc.friction, k, self.dev, self.gen)
            st = sf.uniform(self.drc.strength, k, self.dev, self.gen)
            self.fric_s[ids], self.str_s[ids] = fr_, st
            self.sim.friction[ids, :, 0] = self.fric0[None, :, 0] * fr_[:, None]
            g0, b0 = self.sim.gain0, self.sim.bias0
            self.sim.gain[ids, :, 0] = g0[None, :, 0] * st[:, None]
            self.sim.bias[ids, :, 1] = b0[None, :, 1] * st[:, None]
            self.sim.bias[ids, :, 2] = b0[None, :, 2] * st[:, None]
        self._pending_first = ids          # first commands are compiled after kinematics (needs the new state)

    # ================================================================================================ geometry
    def _fx_local(self, g: str, local: torch.Tensor, zoff: torch.Tensor | None = None) -> torch.Tensor:
        """World point of a fixture-local point (local (3,) or (n,3)); z += the fixture's vertical offset if zoff."""
        j = FXI[g]
        loc = local.expand(self.n, 3) if local.dim() == 1 else local
        p = self.fx_pos[:, j] + _rotz(self.fx_yaw[:, j], loc)
        if zoff is not None:
            p = p + torch.stack([torch.zeros_like(zoff), torch.zeros_like(zoff), zoff], 1)
        return p

    def _rects(self):
        """(n, 10, 6) oriented boxes (cx, cy, yaw, hx, hy, top_z): furnace, chest, door, tread1-3, gap, table,
        pedestal, log stump(+log). Obstacle features and support heights come from these."""
        n, f = self.n, self.f
        P, Y, D = self.fx_pos, self.fx_yaw, self.fx_dz
        rows = []

        def add(g, cx_l, hx, hy, top):
            j = FXI[g]
            c = P[:, j, :2] + _rotz(Y[:, j], torch.tensor([cx_l, 0.0], **f).expand(n, 2))
            rows.append(torch.stack([c[:, 0], c[:, 1], Y[:, j], torch.full((n,), hx, **f), torch.full((n,), hy, **f), top], 1))
        add("furnace", 0.0, gs.FURN_HALF, gs.FURN_HALF, gs.FURN_HEIGHT + D[:, FXI["furnace"]])
        add("chest", 0.0, gs.CHEST_D / 2, gs.CHEST_W / 2, gs.CHEST_TOP + D[:, FXI["chest"]])
        add("door", 0.0, 0.08, gs.DOOR_POST_Y + 0.06, torch.full((n,), 2.0, **f))
        for i, (x0, x1) in enumerate(gs.TREAD_X):
            add("stair", 0.5 * (x0 + x1), 0.5 * (x1 - x0), gs.TREAD_HALF_Y, (i + 1) * self.rise)
        add("gap", 0.0, gs.GAP_HALF_W + gs.GAP_LEDGE_X, gs.GAP_HALF_L, gs.GAP_LEDGE_TOP + D[:, FXI["gap"]])
        add("table", 0.0, gs.TABLE_HALF[0], gs.TABLE_HALF[1], D[:, FXI["table"]])
        add("pedestal", 0.0, gs.PEDESTAL_HALF[0], gs.PEDESTAL_HALF[1], D[:, FXI["pedestal"]])
        add("log", 0.0, 0.24, 0.24, torch.full((n,), gs.STUMP_H, **f))
        # riser caps (support only; not in the obstacle features): 4 on the table, 1 on the pedestal
        for (x, y) in gs.TABLE_SPOTS + ((0.0, 0.0),):
            g = "table" if (x, y) != (0.0, 0.0) else "pedestal"
            j = FXI[g]
            cc = P[:, j, :2] + _rotz(Y[:, j], torch.tensor([x, y], **f).expand(n, 2))
            rows.append(torch.stack([cc[:, 0], cc[:, 1], Y[:, j], torch.full((n,), gs.RISER_HALF, **f),
                                     torch.full((n,), gs.RISER_HALF, **f), D[:, j] + gs.RISER_H], 1))
        return torch.stack(rows, 1)

    def support_height(self, xy: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """(n, 2) or (n, k, 2) world xy -> top height of the supporting surface under it (floor 0; door excluded).
        z ((n,) or (n, k)): the query point's height; surfaces whose top is more than 3 cm above it do not count (a foot
        or knee under the table top stands on the floor, an item on a riser is supported by the riser cap)."""
        R = self.rects if self.rects is not None else self._rects()
        sq = xy.dim() == 2
        p = xy[:, None] if sq else xy                                   # (n, k, 2)
        d = p[:, :, None, :] - R[:, None, :, :2]                        # (n, k, 15, 2)
        loc = _rotz(-R[:, None, :, 2], d)
        inside = (loc[..., 0].abs() <= R[:, None, :, 3]) & (loc[..., 1].abs() <= R[:, None, :, 4])
        inside[..., 2] = False
        if z is not None:
            zz = z[:, None] if sq else z
            inside = inside & (R[:, None, :, 5] <= zz[..., None] + 0.03)
        h = torch.where(inside, R[:, None, :, 5], torch.zeros_like(R[:, None, :, 5])).amax(-1).clamp(min=0.0)
        return h[:, 0] if sq else h

    def door_angle(self) -> torch.Tensor:
        return self.qpos[torch.arange(self.n, device=self.dev), self.door_q[self.door_side]]

    def lid_angle(self) -> torch.Tensor:
        return self.qpos[:, self.lid_q]

    def item_half(self, name: str) -> torch.Tensor:
        """(n, 3) half extents of an item in this episode."""
        return self.item_halfs[:, ITEMS.index(C.canonical(name))]

    def item_support_z(self, name: str) -> torch.Tensor:
        """(n,) height of the surface the item rested on at reset (floor 0, riser cap top on table/pedestal)."""
        return self.item_support0[:, ITEMS.index(C.canonical(name))]

    @property
    def commands(self) -> list:
        return self.cmd_spec

    @property
    def ent_pos(self) -> torch.Tensor:
        """(n, 2, 3) mover hit points [pig, opponent] (world)."""
        z = torch.tensor(MOVER_HIT_Z, **self.f).expand(self.n, 2)[..., None]
        return torch.cat([self.mv_pos, z], -1)

    @property
    def ent_vel(self) -> torch.Tensor:
        return self.mv_vel

    @property
    def ent_yaw(self) -> torch.Tensor:
        return self.mv_yaw

    @property
    def ent_r(self) -> torch.Tensor:
        return torch.tensor(MOVER_R, **self.f)

    @property
    def ent_hits(self) -> torch.Tensor:
        """(n, 2) registered sword hits on [pig, opponent] this episode (env.hits[:, 2] = log)."""
        return self.hits[:, :2]

    def slot_box(self, name: str):
        """(centre (n,3), half (n,3), yaw (n,)) of a PICK slot volume in world (box axes = fixture axes)."""
        name = C.canonical(name, "dst")
        self._statics()
        e = EID[name]
        return self.S_pos[:, e], torch.tensor(SLOT_LOCAL[name][1], **self.f).expand(self.n, 3), self.S_yaw[:, e]

    def _slot_box_compute(self, name: str):
        c, h = SLOT_LOCAL[name]
        g = ENT_FX[name]
        j = FXI[g]
        return self._fx_local(g, torch.tensor(c, **self.f), self.fx_dz[:, j]), self.fx_yaw[:, j]

    def stair_info(self) -> dict:
        """Cached per episode: base (floor point in front of tread 1), top1..top3 (tread top centres), rise, yaw."""
        self._statics()
        return self._stair

    def _stair_compute(self) -> dict:
        j = FXI["stair"]
        tops = [self._fx_local("stair", torch.tensor([0.5 * sum(gs.TREAD_X[i]), 0.0, 0.0], **self.f), (i + 1) * self.rise)
                for i in range(3)]
        return dict(base=self._fx_local("stair", torch.tensor([STAND_X["stair"], 0.0, 0.0], **self.f)),
                    top1=tops[0], top2=tops[1], top3=tops[2], rise=self.rise, yaw=self.fx_yaw[:, j])

    def _statics(self):
        """Everything that only changes at reset (fixture rects, slot boxes, fixture entity points / stand points)."""
        if not self._dirty:
            return
        self._dirty = False
        n, f = self.n, self.f
        self.rects = self._rects()
        self._stair = self._stair_compute()
        P = torch.zeros(n, NE, 3, **f)
        Y = torch.zeros(n, NE, **f)
        ST = torch.zeros(n, NE, 3, **f)
        D = self.fx_dz
        for nm in C.SLOTS:
            P[:, EID[nm]], Y[:, EID[nm]] = self._slot_box_compute(nm)

        def fxp(nm, local, zoff=None):
            P[:, EID[nm]] = self._fx_local(ENT_FX[nm], torch.tensor(local, **f), zoff)
            Y[:, EID[nm]] = self.fx_yaw[:, FXI[ENT_FX[nm]]]
        fxp("furnace", (gs.FURN_HALF, 0.0, gs.SLOT_FURNACE_TOP[0][2]), D[:, FXI["furnace"]])
        fxp("chest", (0.0, 0.0, gs.CHEST_TOP), D[:, FXI["chest"]])
        Y[:, EID["chest_lid"]] = self.fx_yaw[:, FXI["chest"]]
        Y[:, EID["door"]] = self.fx_yaw[:, FXI["door"]]
        si = self._stair
        P[:, EID["stair"]], P[:, EID["ladder"]] = si["top1"], si["top3"]
        Y[:, EID["stair"]], Y[:, EID["ladder"]] = si["yaw"], si["yaw"]
        fxp("table", (0.0, 0.0, 0.0), D[:, FXI["table"]])
        fxp("pedestal", (0.0, 0.0, 0.0), D[:, FXI["pedestal"]])
        fxp("log", (0.0, 0.0, gs.STUMP_H + gs.LOG_HALF + 0.002))
        fxp("gap_ledge", (gs.GAP_HALF_W + gs.GAP_LEDGE_X / 2, 0.0, gs.GAP_LEDGE_TOP), D[:, FXI["gap"]])
        for nm, g in ENT_FX.items():
            sx = STAND_X[g] if nm != "chest_lid" else STAND_X["chest"] + 0.05
            ST[:, EID[nm]] = self._fx_local(g, torch.tensor([sx, 0.0, 0.0], **f))
        self.S_pos, self.S_yaw, self.S_stand = P, Y, ST
        S = torch.zeros(n, NE, **f)
        S[:, EID["log"]] = gs.LOG_HALF
        S[:, EID["pig"]], S[:, EID["opponent"]] = MOVER_R
        self.S_size = S

    def item_pos_i(self) -> torch.Tensor:
        return self.qpos[:, self.iq[:, None] + torch.arange(3, device=self.dev)]        # (n, NI, 3)

    def item_vel_i(self) -> torch.Tensor:
        return self.qvel[:, self.iv[:, None] + torch.arange(3, device=self.dev)]

    def sword_held(self) -> torch.Tensor:
        return (self.site[:, self.s_sword_grip] - self.site[:, self.grasp_site[1]]).norm(dim=1) < 0.07

    def held_item(self) -> torch.Tensor:
        """(n,) index of the item a hand holds (hand contact and off its support by >= 2 cm), -1 if none."""
        if getattr(self, "held_idx", None) is not None and not self._held_stale:
            return self.held_idx
        ip = self.item_pos_i()
        touch = self.hand_item.any(1)
        lifted = ip[..., 2] - self.item_halfs[..., 2] > self.item_support_now() + 0.02
        cand = touch & lifted
        score = torch.where(cand, -ip[..., 2], torch.full_like(ip[..., 2], 1e9))
        best = score.argmin(1)
        return torch.where(cand.any(1), best, torch.full_like(best, -1))

    def item_support_now(self) -> torch.Tensor:
        ip = self.item_pos_i()
        return self.support_height(ip[..., :2], ip[..., 2] - self.item_halfs[..., 2])

    def hand_item_contact(self) -> torch.Tensor:
        return self.hand_item

    # ================================================================================================ entities
    def _refresh(self):
        """Per-step derived state: statics (if a reset happened), contacts, entity table."""
        self._statics()
        self._contacts()
        self._entities()

    def _contacts(self):
        n = self.n
        self._held_stale = True
        na = self.con_geom.shape[0]
        g0, g1 = self.con_geom[:, 0].long(), self.con_geom[:, 1].long()
        w = self.con_world.long().clamp(0, n - 1)
        # contacts are from the last physics step: ignore them in worlds reset since (steps == 0)
        valid = (torch.arange(na, device=self.dev) < self.nacon[0]) & (self.steps[w] > 0)
        s0, s1, i0, i1 = self.g_side[g0], self.g_side[g1], self.g_item[g0], self.g_item[g1]
        hi = torch.zeros(n * 2 * NI, dtype=torch.long, device=self.dev)
        for s, i in ((s0, i1), (s1, i0)):
            m_ = valid & (s >= 0) & (i >= 0)
            hi.index_add_(0, w * 2 * NI + s.clamp(min=0) * NI + i.clamp(min=0), m_.long())
        self.hand_item = hi.view(n, 2, NI) > 0
        io = torch.zeros(n * NI, dtype=torch.long, device=self.dev)
        for i, s in ((i0, s1), (i1, s0)):
            m_ = valid & (i >= 0) & (s < 0)
            io.index_add_(0, w * NI + i.clamp(min=0), m_.long())
        self.item_other = io.view(n, NI) > 0
        bad = valid & ((self.g_robot_body[g0] & self.g_env[g1]) | (self.g_robot_body[g1] & self.g_env[g0]))
        self.body_touch = torch.zeros(n, dtype=torch.long, device=self.dev).index_add_(0, w, bad.long()) > 0
        # robot arm (forearm / wrist / palm / fingers / fist) touching the door leaf (1) or chest lid (2): PUSH credit
        lf0, lf1 = self.g_leaf[g0], self.g_leaf[g1]
        near = valid & (self.con_dist <= LEAF_CONTACT_DIST)
        al = torch.zeros(n * 3, dtype=torch.long, device=self.dev)
        for a_, lf in ((self.g_arm[g0], lf1), (self.g_arm[g1], lf0)):
            m_ = near & a_ & (lf > 0)
            al.index_add_(0, w * 3 + lf, m_.long())
        self.arm_leaf_now = al.view(n, 3)[:, 1:] > 0                 # (n, 2): [door leaf, chest lid] this step
        self.leaf_touch |= self.arm_leaf_now                         # since the current command started

    def _entities(self):
        """E_pos (n, NE, 3) reference points, E_yaw (n, NE), E_vel (n, NE, 3), E_size (n, NE), E_stand (n, NE, 3)."""
        n, f = self.n, self.f
        self._statics()
        P, Y, ST = self.S_pos.clone(), self.S_yaw.clone(), self.S_stand.clone()
        V = torch.zeros(n, NE, 3, **f)
        S = self.S_size.clone()
        ar = torch.arange(n, device=self.dev)
        ip = self.item_pos_i()
        P[:, :NI] = ip
        V[:, :NI] = self.item_vel_i()
        Y[:, :NI] = yaw_of(self.qpos[:, self.iq[:, None] + 3 + torch.arange(4, device=self.dev)].reshape(n * NI, 4)).view(n, NI)
        S[:, :NI] = self.item_halfs.amax(-1)
        P[:, EID["chest_lid"]] = self.site[:, self.s_chest_lip]
        P[:, EID["door"]] = self.site[ar, self.s_door_bar[self.door_side]]
        mv = EID["pig"]
        P[:, mv:mv + 2, :2] = self.mv_pos
        P[:, mv:mv + 2, 2] = self._mv_hit_z
        Y[:, mv:mv + 2] = self.mv_yaw
        V[:, mv:mv + 2, :2] = self.mv_vel
        bot = ip[..., 2] - self.item_halfs[..., 2]
        sup = self.support_height(ip[..., :2], bot)
        lifted = bot > sup + 0.02
        cand = self.hand_item.any(1) & lifted
        score = torch.where(cand, -ip[..., 2], torch.full_like(ip[..., 2], 1e9))
        hold = torch.where(cand.any(1), score.argmin(1), torch.full((n,), -1, dtype=torch.long, device=self.dev))
        self.held_idx, self._held_stale = hold, False
        P[:, EID["held"]] = torch.where((hold >= 0)[:, None], ip[ar, hold.clamp(min=0)], self.site[:, self.grasp_site[1]])
        root = self.qpos[:, :3]
        P[:, EID["robot"]] = root
        Y[:, EID["robot"]] = yaw_of(self.qpos[:, 3:7])
        # stand points of items / movers / held: along the line from the robot, short of the entity
        e = self._line_ents
        d = P[:, e, :2] - root[:, None, :2]
        dn = d.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        ST[:, e, :2] = P[:, e, :2] - d / dn * self._line_so[None, :, None]
        ST[:, e, 2] = 0.0
        self.E = dict(pos=P, yaw=Y, vel=V, size=S, stand=ST)
        return self.E

    def entity_pos(self, name: str) -> torch.Tensor:
        return self.E["pos"][:, EID[C.canonical(name)]]

    def entity_yaw(self, name: str) -> torch.Tensor:
        return self.E["yaw"][:, EID[C.canonical(name)]]

    def entity_vel(self, name: str) -> torch.Tensor:
        return self.E["vel"][:, EID[C.canonical(name)]]

    def stand_point(self, name: str) -> torch.Tensor:
        return self.E["stand"][:, EID[C.canonical(name)]]

    # ================================================================================================ commands
    def _init_cmd_state(self):
        n, z = self.n, self._z
        self.c = dict(mode=torch.full((n,), int(Mode.HOLD), dtype=torch.long, device=self.dev),
                      e0=z(n, dt=torch.long) - 1, e1=z(n, dt=torch.long) - 1, phase=z(n, dt=torch.long),
                      speed=z(n), app=z(n), has_app=z(n, dt=torch.bool), standoff=z(n) - 1, arc=z(n, dt=torch.long),
                      sign=torch.ones(n, dtype=torch.long, device=self.dev), dist=z(n), orbit=z(n, dt=torch.long),
                      heading=z(n), has_heading=z(n, dt=torch.bool), point=z(n, 3), has_point=z(n, dt=torch.bool),
                      timeout=torch.full((n,), 100, dtype=torch.long, device=self.dev),
                      hand=torch.ones(n, dtype=torch.long, device=self.dev))
        self.cmd_steps, self.cmd_id = z(n, dt=torch.long), z(n, dt=torch.long)
        self.cmd_done, self.cmd_failed = z(n, dt=torch.bool), z(n, dt=torch.bool)
        self.cmd_reason = z(n, dt=torch.long)
        self.cmd_progress, self.prog_prev = z(n), z(n)
        self.cnt = z(n, dt=torch.long)              # success-condition dwell counter
        self.drop_cnt = z(n, dt=torch.long)
        self.was_held = z(n, dt=torch.bool)
        self.sup0 = z(n)                            # PICK: support height under the item at command start
        self.sweep, self.prev_bear = z(n), z(n)
        self.cmd_start_xy = z(n, 2)                 # pelvis xy when the command was issued
        self.sword0 = z(n, dt=torch.bool)
        self.leaf_touch = z(n, 2, dt=torch.bool)    # robot arm touched [door leaf, chest lid] since the command started
        self.push_credit = z(n, dt=torch.bool)      # PUSH: arm touched the target leaf/lid while it was below the target angle
        self.arm_leaf_now = z(n, 2, dt=torch.bool)
        self.fell_kind = z(n, dt=torch.long)        # 0 none, 1 topple, 2 collision_end (last fall of the episode)
        self.interrupt = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.cmd_vec = z(n, C.CMD_DIM)
        self.cmd_vec_clean = z(n, C.CMD_DIM)
        self.cmd_done_event = z(n, dt=torch.bool)
        self.cmd_failed_event = z(n, dt=torch.bool)
        self._recorded = z(n, dt=torch.bool)
        self.dwell = torch.full((n,), -1, dtype=torch.long, device=self.dev)   # steps to wait after done (scheduler)
        self.since_end = z(n, dt=torch.long)

    def _compile(self, specs):
        """list of CommandSpec -> dict of CPU tensors (len(specs),)."""
        k = len(specs)
        out = {kk: [] for kk in ("mode", "e0", "e1", "phase", "speed", "app", "has_app", "standoff", "arc", "sign",
                                 "dist", "orbit", "heading", "has_heading", "point", "has_point", "timeout", "hand")}
        for s in specs:
            s = s or CommandSpec.hold()
            md = s.mode
            if md == Mode.PICK_AND_PLACE:
                e0, e1 = EID[s.src], (EID[s.dst] if s.dst else -1)
            elif md == Mode.MOVE_FLANK:
                e1 = EID[s.rel] if s.rel else -1
                e0 = EID[s.target] if s.target else e1
            elif md == Mode.HOLD:
                e0, e1 = -1, -1
            else:
                e0, e1 = EID[s.target], -1
            out["mode"].append(int(md)); out["e0"].append(e0); out["e1"].append(e1)
            out["phase"].append(C.PHASES.index(s.phase)); out["speed"].append(0.0 if md == Mode.HOLD else s.speed)
            out["app"].append(0.0 if s.approach is None else float(s.approach)); out["has_app"].append(s.approach is not None)
            out["standoff"].append(-1.0 if s.standoff is None else float(s.standoff))
            out["arc"].append(C.ARCS.index(s.arc)); out["sign"].append(int(s.sign))
            out["dist"].append(float("nan") if s.dist is None else float(s.dist)); out["orbit"].append(int(s.orbit))
            out["heading"].append(0.0 if s.heading is None else float(s.heading)); out["has_heading"].append(s.heading is not None)
            out["point"].append(list(s.point) + [0.0] * (3 - len(s.point)) if s.point is not None else [0.0, 0.0, 0.0])
            out["has_point"].append(s.point is not None)
            tmo = s.timeout
            pt = getattr(self, "pick_timeout_s", None)
            if pt is not None and md == Mode.PICK_AND_PLACE and s.timeout_s is None:
                tmo = float(pt.get(s.phase, tmo)) if isinstance(pt, dict) else float(pt)
            out["timeout"].append(int(round(tmo / self.dt)))
            out["hand"].append({"left": 0, "right": 1}.get(getattr(s, "hand", "auto"), -1))   # -1 = auto (resolved in _apply)
        dt = dict(mode=torch.long, e0=torch.long, e1=torch.long, phase=torch.long, has_app=torch.bool, arc=torch.long,
                  sign=torch.long, orbit=torch.long, has_heading=torch.bool, has_point=torch.bool, timeout=torch.long,
                  hand=torch.long)
        return {kk: torch.tensor(v, dtype=dt.get(kk, torch.float32), device=self.dev) for kk, v in out.items()}

    def set_command(self, world_mask, cmd):
        """Give worlds a new command NOW (no reset, no teleport: only the command record changes). world_mask: (n,)
        bool tensor, index tensor or list of ints; cmd: one CommandSpec for all, or a list (one per selected world)."""
        if isinstance(world_mask, torch.Tensor) and world_mask.dtype == torch.bool:
            ids = world_mask.nonzero().squeeze(-1)
        else:
            ids = torch.as_tensor(world_mask, dtype=torch.long, device=self.dev).view(-1)
        if len(ids) == 0:
            return
        il = ids.tolist()
        specs = list(cmd) if isinstance(cmd, (list, tuple)) else [cmd] * len(il)
        assert len(specs) == len(il), "one CommandSpec per selected world"
        for i, s in zip(il, specs):
            self.cmd_spec[i] = s
        self._apply(ids.to(self.dev), specs)

    def _apply(self, ids, specs):
        self._g_valid = False
        c = self._compile(specs)
        # "held" resolves now to the item in hand (or the item nearest a grasp site within 12 cm)
        held_e = EID["held"]
        isheld = c["e0"] == held_e
        invalid = torch.zeros(len(ids), dtype=torch.bool, device=self.dev)
        if True:
            hi = self.held_item()[ids]
            ip = self.item_pos_i()[ids]
            gsx = self.site[ids][:, self.grasp_site]                                  # (k, 2, 3)
            dmin = (ip[:, :, None] - gsx[:, None]).norm(dim=-1).amin(-1)              # (k, NI)
            near = dmin.argmin(1)
            ok_near = dmin.amin(1) < 0.12
            res = torch.where(hi >= 0, hi, torch.where(ok_near, near, torch.full_like(near, -1)))
            invalid = isheld & (res < 0)
            c["e0"] = torch.where(isheld, res.clamp(min=0), c["e0"])
        # evade without an explicit distance: get 1.5 m further away than now (at least 2.5 m), so it is never trivially done
        mv_ev = (c["mode"] == int(Mode.MOVE_FLANK)) & (c["sign"] < 0) & (c["orbit"] == 0) & torch.isnan(c["dist"])
        ar_ = torch.arange(len(ids), device=self.dev)
        rel_e = torch.where(c["e1"] >= 0, c["e1"], c["e0"]).clamp(min=0)
        dnow = (self.E["pos"][ids][ar_, rel_e, :2] - self.qpos[ids, :2]).norm(dim=1)
        c["dist"] = torch.where(mv_ev, torch.clamp(dnow + 1.5, min=2.5), c["dist"])
        # PICK hand: auto = LEFT while the right hand holds the sword, else RIGHT. Resolved once, at command start.
        sw_now = self.sword_held()[ids]
        pk = c["mode"] == int(Mode.PICK_AND_PLACE)
        c["hand"] = torch.where(c["hand"] < 0, torch.where(sw_now, 0, 1), c["hand"])
        rel_sw = torch.tensor([bool(getattr(s, "release_sword", False)) for s in specs], dtype=torch.bool, device=self.dev)
        sw_bad = pk & sw_now & ~rel_sw & ((c["hand"] == 1) | (not PICK_LEFT_WITH_SWORD))
        for kk, v in c.items():
            self.c[kk][ids] = v
        k = len(ids)
        self.cmd_steps[ids] = 0
        self.cmd_id[ids] += 1
        self.cmd_done[ids] = False
        self.cmd_failed[ids] = invalid | sw_bad
        self.cmd_reason[ids] = torch.where(sw_bad, R_SWORD_IN_HAND, torch.where(invalid, R_INVALID, R_NONE))
        self.leaf_touch[ids] = False
        self.push_credit[ids] = False
        self.cnt[ids] = 0
        self.drop_cnt[ids] = 0
        self.cmd_progress[ids] = 0.0
        md = c["mode"]
        pick = md == int(Mode.PICK_AND_PLACE)
        e0 = c["e0"].clamp(0, NI - 1)
        ip = self.item_pos_i()[ids]
        ar = torch.arange(k, device=self.dev)
        self.sup0[ids] = self._support_at(ids, ip[ar, e0][:, :2], ip[ar, e0, 2] - self.item_halfs[ids][ar, e0, 2])
        held_now = self.hand_item[ids].any(1)[ar, e0] & (ip[ar, e0, 2] - self.item_halfs[ids][ar, e0, 2] > self.sup0[ids] + 0.02)
        self.was_held[ids] = pick & (held_now | isheld)
        self.sweep[ids] = 0.0
        self.cmd_start_xy[ids] = self.qpos[ids, :2]
        self.dwell[ids] = -1
        self.since_end[ids] = 0
        rel = torch.where(c["e1"] >= 0, c["e1"], c["e0"]).clamp(min=0)
        rp = self.E["pos"][ids][ar, rel]
        self.prev_bear[ids] = torch.atan2(self.qpos[ids, 1] - rp[:, 1], self.qpos[ids, 0] - rp[:, 0])
        self.sword0[ids] = self.sword_held()[ids]
        # random interrupting switch
        r = torch.rand(k, device=self.dev, generator=self.gen)
        when = (torch.rand(k, device=self.dev, generator=self.gen) * 0.8 * c["timeout"].float() + 1.0 / self.dt).long()
        self.interrupt[ids] = torch.where((r < self.switch_p) & (self.scheduler is not None), when, torch.full_like(when, -1))

    def _support_at(self, ids, xy, z=None):
        R = self.rects[ids] if self.rects is not None else self._rects()[ids]
        d = xy[:, None] - R[:, :, :2]
        loc = _rotz(-R[:, :, 2], d)
        inside = (loc[..., 0].abs() <= R[:, :, 3]) & (loc[..., 1].abs() <= R[:, :, 4])
        inside[:, 2] = False
        if z is not None:
            inside = inside & (R[:, :, 5] <= z[:, None] + 0.03)
        return torch.where(inside, R[:, :, 5], torch.zeros_like(R[:, :, 5])).amax(-1).clamp(min=0.0)

    # ------------------------------------------------------------------------------------------------ grounding
    def _ground(self, c: dict, E: dict) -> dict:
        """World-frame grounding of compiled commands c against the entity table E."""
        n, f = self.n, self.f
        ar = torch.arange(n, device=self.dev)
        P, Y, V, S, ST = E["pos"], E["yaw"], E["vel"], E["size"], E["stand"]
        root = self.qpos[:, :3]
        ryaw = yaw_of(self.qpos[:, 3:7])
        md = c["mode"]
        e0, e1 = c["e0"].clamp(min=0), c["e1"].clamp(min=0)
        has0, has1 = c["e0"] >= 0, c["e1"] >= 0
        p_e0, p_e1 = P[ar, e0], P[ar, e1]
        y_e0 = Y[ar, e0]
        st_e0 = ST[ar, e0]
        dist = c["dist"]
        z3 = torch.zeros(n, 3, **f)
        g = dict(p0=z3.clone(), p1=z3.clone(), has_p1=torch.zeros(n, dtype=torch.bool, device=self.dev),
                 v=torch.zeros(n, 2, **f), face=ryaw.clone(), size=torch.zeros(n, **f), nvec=z3.clone(),
                 n_heading=torch.zeros(n, dtype=torch.bool, device=self.dev), dist=torch.zeros(n, **f))

        def W(mask, key, val):
            g[key] = torch.where(mask.view(-1, *([1] * (g[key].dim() - 1))), val, g[key])

        flat = lambda p: torch.stack([p[:, 0], p[:, 1], torch.zeros_like(p[:, 0])], 1)
        toward = lambda a, b: torch.atan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])
        so = c["standoff"]
        # ---------------- MOVE
        m = md == int(Mode.MOVE_FLANK)
        if True:
            relp = torch.where(has1[:, None], p_e1, p_e0)
            rel_ok = has1 | has0
            rel_i = torch.where(has1, e1, e0)
            tgt = torch.where(c["has_point"][:, None], c["point"], p_e0)
            is_line = (e0 < NI) | ((e0 >= EID["pig"]) & (e0 <= EID["held"]))
            sd = torch.where(so > 0, so, torch.where((e0 == EID["pig"]) | (e0 == EID["opponent"]), torch.full_like(so, 0.9), torch.full_like(so, 0.42)))
            d = tgt[:, :2] - root[:, :2]
            dn = d.norm(dim=1, keepdim=True).clamp(min=1e-4)
            line = flat(tgt - torch.cat([d / dn * sd[:, None], torch.zeros(n, 1, **f)], 1))
            fx_goal = flat(st_e0)
            # custom standoff for fixtures: along the fixture's front axis from its reference point
            fx_goal = torch.where((so > 0)[:, None] & ~is_line[:, None],
                                  flat(p_e0 + torch.stack([torch.cos(y_e0), torch.sin(y_e0), torch.zeros_like(y_e0)], 1) * so[:, None]), fx_goal)
            goal = torch.where(c["has_point"][:, None], flat(tgt), torch.where(is_line[:, None], line, fx_goal))
            # approach bearing relative to the target's own heading
            sd_app = torch.where(so > 0, so, torch.where(is_line, sd, torch.full_like(so, 0.8)))
            ab = y_e0 + c["app"]
            app_goal = flat(tgt + torch.stack([torch.cos(ab), torch.sin(ab), torch.zeros_like(ab)], 1) * sd_app[:, None])
            goal = torch.where((c["has_app"] & has0)[:, None], app_goal, goal)
            face = torch.where(c["has_point"] & ~c["has_heading"], toward(root, goal), toward(goal, tgt))
            near_goal = (goal[:, :2] - root[:, :2]).norm(dim=1) < 0.3
            face = torch.where(c["has_point"] & ~c["has_heading"] & near_goal, ryaw, face)
            # evade
            ev = c["sign"] < 0
            away = root[:, :2] - relp[:, :2]
            away = away / away.norm(dim=1, keepdim=True).clamp(min=1e-4)
            ev_goal = flat(torch.cat([root[:, :2] + away * 1.0, root[:, 2:]], 1))
            goal = torch.where(ev[:, None], ev_goal, goal)
            face = torch.where(ev, torch.atan2(away[:, 1], away[:, 0]), face)
            # orbit (circle / strafe around rel)
            orb = c["orbit"] != 0
            R0 = torch.where(so > 0, so, torch.full_like(so, 1.3))
            bear = torch.atan2(root[:, 1] - relp[:, 1], root[:, 0] - relp[:, 0])
            ob = bear + c["orbit"].float() * 0.6
            o_goal = flat(relp + torch.stack([torch.cos(ob), torch.sin(ob), torch.zeros_like(ob)], 1) * R0[:, None])
            goal = torch.where(orb[:, None], o_goal, goal)
            face = torch.where(orb, toward(root, relp), face)
            face = torch.where(c["has_heading"], c["heading"], face)
            W(m, "p0", goal)
            W(m, "p1", relp)
            W(m, "has_p1", rel_ok)
            W(m, "v", V[ar, rel_i][:, :2])
            W(m, "face", face)
            W(m, "size", S[ar, rel_i])
            dd = torch.where(orb, torch.where(torch.isnan(dist), torch.full_like(dist, PI / 2), dist),
                             torch.where(ev, torch.where(torch.isnan(dist), torch.full_like(dist, 2.5), dist), torch.zeros_like(dist)))
            W(m, "dist", dd)
        # ---------------- PICK
        m = md == int(Mode.PICK_AND_PLACE)
        if True:
            item = e0.clamp(max=NI - 1)
            ipos = P[ar, item]
            slot = P[ar, e1]
            has_slot = has1 & (c["phase"] != 1)
            held = self.hand_item.any(1)[ar, item] & (ipos[:, 2] - self.item_halfs[ar, item, 2] > self.sup0 + 0.02)
            face = torch.where(held & has_slot, toward(root, slot), toward(root, ipos))
            ins = torch.zeros(n, 3, **f)
            sy = Y[ar, e1]
            furn = (e1 == EID["furnace_top"]) | (e1 == EID["furnace_bottom"])
            ins = torch.where(furn[:, None], torch.stack([-torch.cos(sy), -torch.sin(sy), torch.zeros_like(sy)], 1),
                              torch.tensor([0.0, 0.0, -1.0], **f).expand(n, 3))
            W(m, "p0", ipos)
            W(m, "p1", torch.where(has_slot[:, None], slot, z3))
            W(m, "has_p1", has_slot)
            W(m, "face", face)
            W(m, "size", self.item_halfs[ar, item].amax(1))
            W(m, "nvec", torch.where(has_slot[:, None], ins, z3))
        # ---------------- STRIKE
        m = md == int(Mode.STRIKE_TARGET)
        if True:
            tp = p_e0
            mover = e0 != EID["log"]
            sd = torch.where(so > 0, so, torch.full_like(so, 0.85))
            ab = y_e0 + c["app"]
            app_st = flat(tp + torch.stack([torch.cos(ab), torch.sin(ab), torch.zeros_like(ab)], 1) * sd[:, None])
            d = tp[:, :2] - root[:, :2]
            dn = d.norm(dim=1, keepdim=True).clamp(min=1e-4)
            line = flat(torch.cat([tp[:, :2] - d / dn * sd[:, None], tp[:, 2:]], 1))
            stand = torch.where(mover[:, None], torch.where(c["has_app"][:, None], app_st, line), flat(st_e0))
            arc_dir = torch.tensor([C.ARC_DIR[a] for a in C.ARCS], **f)[c["arc"]]
            W(m, "p0", tp)
            W(m, "p1", stand)
            W(m, "has_p1", torch.ones(n, dtype=torch.bool, device=self.dev))
            W(m, "v", V[ar, e0][:, :2])
            W(m, "face", toward(root, tp))
            W(m, "size", S[ar, e0])
            W(m, "nvec", arc_dir)
            W(m, "n_heading", torch.ones(n, dtype=torch.bool, device=self.dev))
        # ---------------- PUSH
        m = md == int(Mode.PUSH_PULL_OPEN)
        if True:
            door = e0 == EID["door"]
            dy = self.fx_yaw[:, FXI["door"]]
            ang_d = self.door_angle()
            # leaf normal away from the front: rotate local -x by the hinge angle about the hinge axis (-side * z)
            sgn = torch.where(self.door_side == 0, -1.0, 1.0)              # door_l axis -z, door_r +z
            nyaw = dy + PI + sgn * ang_d
            n_door = torch.stack([torch.cos(nyaw), torch.sin(nyaw), torch.zeros_like(nyaw)], 1)
            wp_ = self._fx_local("door", torch.tensor([-0.9, 0.0, 0.0], **f))
            cy = self.fx_yaw[:, FXI["chest"]]
            ddist = torch.where(torch.isnan(dist), torch.where(door, torch.full_like(dist, 1.2), torch.full_like(dist, 1.48)), dist)
            hinge = self._fx_local("chest", torch.tensor(gs.LID_HINGE, **f), self.fx_dz[:, FXI["chest"]])
            Rl = gs.LID_LIP_R
            lip_open = hinge + torch.stack([torch.cos(cy) * Rl * torch.cos(ddist), torch.sin(cy) * Rl * torch.cos(ddist), Rl * torch.sin(ddist)], 1)
            th = self.lid_angle()
            n_lid = torch.stack([-torch.cos(cy) * torch.sin(th), -torch.sin(cy) * torch.sin(th), torch.cos(th)], 1)
            W(m, "p0", p_e0)
            W(m, "p1", torch.where(door[:, None], wp_, lip_open))
            W(m, "has_p1", torch.ones(n, dtype=torch.bool, device=self.dev))
            W(m, "face", torch.where(door, dy + PI, cy + PI))
            W(m, "nvec", torch.where(door[:, None], n_door, n_lid))
            W(m, "dist", ddist)
        # ---------------- CLIMB
        m = md == int(Mode.CLIMB_STEP)
        if True:
            si = self.stair_info()
            up = c["sign"] > 0
            top = torch.where((e0 == EID["ladder"])[:, None], si["top3"], si["top1"])
            under = torch.cat([root[:, :2], self.support_height(root[:, :2], root[:, 2])[:, None]], 1)
            land = self._fx_local("stair", torch.tensor([STAND_X["stair"] + 0.05, 0.0, 0.0], **f))
            W(m, "p0", torch.where(up[:, None], si["base"], under))
            W(m, "p1", torch.where(up[:, None], top, land))
            W(m, "has_p1", torch.ones(n, dtype=torch.bool, device=self.dev))
            W(m, "face", torch.where(up, si["yaw"] + PI, si["yaw"]))
            W(m, "dist", self.rise)
        return g

    def _encode(self, c: dict, g: dict) -> torch.Tensor:
        """Grounded world-frame quantities -> (n, 32) heading-frame vector (PHASE3_PLAN §3)."""
        n, f = self.n, self.f
        root = self.qpos[:, :3]
        ryaw = yaw_of(self.qpos[:, 3:7])
        md = c["mode"]
        hold = md == int(Mode.HOLD)
        H = lambda p: _rotz(-ryaw, p - root).clamp(-C.POS_CLAMP, C.POS_CLAMP)
        out = torch.zeros(n, C.CMD_DIM, **f)
        out[:, 0:6] = torch.nn.functional.one_hot(md, C.N_MODES).float()
        out[:, 6:9] = torch.where(hold[:, None], 0.0, H(g["p0"]))
        out[:, 9:12] = torch.where(g["has_p1"][:, None] & ~hold[:, None], H(g["p1"]), 0.0)
        out[:, 12:14] = _rotz(-ryaw, g["v"])
        dy = _wrap(g["face"] - ryaw)
        out[:, 14] = torch.where(hold, 1.0, torch.cos(dy))
        out[:, 15] = torch.where(hold, 0.0, torch.sin(dy))
        out[:, 16] = c["speed"]
        out[:, 17] = g["size"]
        nv = torch.where(g["n_heading"][:, None], g["nvec"], _rotz(-ryaw, g["nvec"]))
        out[:, 18:21] = nv
        out[:, 21] = g["dist"]
        strike = md == int(Mode.STRIKE_TARGET)
        out[:, 22:25] = torch.nn.functional.one_hot(c["arc"], 3).float() * strike[:, None]
        hasapp = c["has_app"] & ((md == int(Mode.MOVE_FLANK)) | strike)
        out[:, 25] = torch.where(hasapp, torch.cos(c["app"]), 0.0)
        out[:, 26] = torch.where(hasapp, torch.sin(c["app"]), 0.0)
        if getattr(self, "pick_stance_obs", True):
            # Phase 4 (scientist): PICK rows while the item is not held get the grasp STANCE grounded from the scene
            # (entity-grounded, System-2-knowable like the slot normal): slots 22:24 stance point xy (heading frame),
            # 24 item-bottom (support top) height rel. the pelvis, 25:27 cos/sin(grasp heading - robot yaw).
            # Measured: without them the student walked to ~0.4 m of the item and never crouched (s1_pick_diag).
            st = self._pick_stance(c)
            if st is not None:
                m_ = st["mask"]
                sxy = _rotz(-ryaw, torch.cat([st["stand"] - root[:, :2], torch.zeros(n, 1, **f)], 1))[:, :2]
                out[:, 22:24] = torch.where(m_[:, None], sxy.clamp(-C.POS_CLAMP, C.POS_CLAMP), out[:, 22:24])
                out[:, 24] = torch.where(m_, (st["bottom"] - root[:, 2]).clamp(-2.0, 2.0), out[:, 24])
                gy = _wrap(st["yaw"] - ryaw)
                out[:, 25] = torch.where(m_, torch.cos(gy), out[:, 25])
                out[:, 26] = torch.where(m_, torch.sin(gy), out[:, 26])
        ph = torch.where(md == int(Mode.PICK_AND_PLACE), c["phase"], torch.zeros_like(c["phase"]))
        out[:, 27:30] = torch.nn.functional.one_hot(ph, 3).float()
        out[:, 30] = self.sword_held().float()
        # slot 31: MOVE/CLIMB sign; PICK hand (+1 right = the Phase-3 value, -1 left); other modes +1; HOLD 0
        pick_hand = torch.where(c["hand"] == 0, -1.0, 1.0)
        out[:, 31] = torch.where(hold, 0.0, torch.where((md == int(Mode.MOVE_FLANK)) | (md == int(Mode.CLIMB_STEP)),
                                                         c["sign"].float(),
                                                         torch.where(md == int(Mode.PICK_AND_PLACE), pick_hand, 1.0)))
        return out

    def _pick_stance(self, c: dict):
        """Grasp stance of PICK commands whose item is not held: the PICK teacher's own (state-derived) stance rule
        (interact_skill.PickPlaceSkill.grasp_heading + reach offsets) evaluated on the current scene for the commanded
        hand. -> dict(mask (n,), stand (n,2) world xy, yaw (n,) world grasp heading, bottom (n,) item-bottom z) | None."""
        md = c["mode"]
        pk = (md == int(Mode.PICK_AND_PLACE)) & (c["e0"] >= 0)
        if not bool(pk.any()):
            return None
        if getattr(self, "_stance_sk", None) is None:
            from .interact_skill import PICK_V3, PickPlaceSkill

            class _Knee:                       # the stance rule never touches the walker
                knee = None
            self._stance_sk = [PickPlaceSkill(self, side=s_, walker=_Knee()) for s_ in (0, 1)]
            self._stance_v3 = PICK_V3
        n, dev = self.n, self.dev
        ar = torch.arange(n, device=dev)
        item = c["e0"].clamp(0, NI - 1)
        ip = self.item_pos_i()[ar, item]
        iq = self.qpos[:, self.iq[:, None] + 3 + torch.arange(4, device=dev)][ar, item]
        bottom = ip[:, 2] - self.item_halfs[ar, item, 2]
        held = self.hand_item.any(1)[ar, item] & (bottom > self.sup0 + 0.02)
        clear = lambda xy: self.support_height(xy) < 0.02
        stand = torch.zeros(n, 2, device=dev)
        gyaw = torch.zeros(n, device=dev)
        hand = c["hand"].long() if "hand" in c else torch.ones(n, dtype=torch.long, device=dev)
        for sd, sk in enumerate(self._stance_sk):
            g_ = sk.grasp_heading(ip, iq, clear, self.support_height, bottom)
            rx = sk.reach_x if (self._stance_v3 and hasattr(sk, "reach_x")) else torch.full_like(g_, sk.REACH_X)
            ry = sk.reach_y if (self._stance_v3 and hasattr(sk, "reach_y")) else torch.full_like(g_, sk.REACH_Y)
            cg, sg = torch.cos(g_), torch.sin(g_)
            st_ = ip[:, :2] - torch.stack([cg * rx - sg * ry, sg * rx + cg * ry], 1)
            on = hand == sd
            stand = torch.where(on[:, None], st_, stand)
            gyaw = torch.where(on, g_, gyaw)
        return dict(mask=pk & ~held, stand=stand, yaw=gyaw, bottom=bottom)

    def encode_current(self) -> torch.Tensor:
        self._entities()
        return self._encode(self.c, self._ground(self.c, self.E))

    def encode_specs(self, specs) -> torch.Tensor:
        """Encode arbitrary specs against the current state without changing the env's commands ('held' resolves
        to the item in hand now)."""
        self._entities()
        c = self._compile(specs)
        isheld = c["e0"] == EID["held"]
        hi = self.held_item()
        c["e0"] = torch.where(isheld, hi.clamp(min=0), c["e0"])
        c["hand"] = torch.where(c["hand"] < 0, torch.where(self.sword_held(), 0, 1), c["hand"])
        return self._encode(c, self._ground(c, self.E))

    # ================================================================================================ scheduler
    def _random_spec(self, i: int) -> CommandSpec:
        rng = self.pyrng
        modes, w = list(self.sched_mode_w), list(self.sched_mode_w.values())
        md = rng.choices(modes, w)[0]
        if md == Mode.HOLD:
            return CommandSpec.hold(dist=rng.uniform(0.5, 2.0))
        if md == Mode.MOVE_FLANK:
            kind = rng.random()
            if kind < 0.3:
                return CommandSpec.move(rng.choice(C.MOVERS), approach=rng.choice([PI, PI / 2, -PI / 2, 0.0, None]),
                                        speed=rng.choice([0.45, 0.6, 0.8]))
            if kind < 0.45:
                return CommandSpec.move(None, rel=rng.choice(C.MOVERS), sign=-1, speed=rng.choice([0.45, 0.7]))
            if kind < 0.6:
                return CommandSpec.move(rng.choice(C.MOVERS), orbit=rng.choice([1, -1]))
            if kind < 0.85:
                return CommandSpec.move(rng.choice(("furnace", "chest", "door", "stair", "table", "pedestal", "log", "gap_ledge")))
            return CommandSpec.move(rng.choice(C.ITEMS))
        if md == Mode.PICK_AND_PLACE:
            it = rng.choice(C.ITEMS)
            if rng.random() < 0.3:
                return CommandSpec.pick(it, None, phase="GRASP_ONLY")
            if getattr(self, "pick_max_dist", None) is not None:
                pairs = self._near_pick_pairs(i, float(self.pick_max_dist))
                if not pairs:
                    return CommandSpec.pick(it, None, phase="GRASP_ONLY")
                it, sl = rng.choice(pairs)
                return CommandSpec.pick(it, sl)
            return CommandSpec.pick(it, rng.choice(C.SLOTS))
        if md == Mode.STRIKE_TARGET:
            return CommandSpec.strike(rng.choice(C.MOVERS + ("log",)), arc=rng.choice(C.ARCS),
                                      approach=rng.choice([PI, PI, PI / 2, -PI / 2]))
        if md == Mode.PUSH_PULL_OPEN:
            return CommandSpec.push(rng.choice(("door", "chest_lid")))
        return CommandSpec.climb(rng.choice(("stair", "stair", "ladder")), 1)

    def _near_pick_pairs(self, i: int, dmax: float) -> list:
        """(item, slot) name pairs of world i whose current xy distance item -> slot centre is <= dmax (opt-in knob)."""
        ip = self.qpos[i, self.iq[:, None] + torch.arange(2, device=self.dev)]          # (NI, 2)
        sc = torch.stack([self._slot_box_compute(nm)[0][i, :2] for nm in C.SLOTS])          # (NS, 2)
        d = (ip[:, None] - sc[None]).norm(dim=-1).tolist()
        return [(C.ITEMS[a], C.SLOTS[b]) for a in range(NI) for b in range(len(C.SLOTS)) if d[a][b] <= dmax]

    def _feasible(self, i: int, s: CommandSpec) -> CommandSpec:
        """Make a scheduled spec physically sensible for world i's current state."""
        if s.mode == Mode.PUSH_PULL_OPEN and self.sched_open[i] is not None:
            door_open, lid_open = self.sched_open[i]
            if (s.target == "door" and door_open) or (s.target == "chest_lid" and lid_open):
                other = "chest_lid" if s.target == "door" else "door"
                if not (door_open if other == "door" else lid_open):
                    return CommandSpec.push(other)
                return CommandSpec.move(rng_choice(self.pyrng, ("furnace", "table", "stair", "log")))
        if s.mode == Mode.STRIKE_TARGET and self.sched_sword[i] is False:
            return CommandSpec.move(s.target, approach=s.approach)
        if s.mode == Mode.STRIKE_TARGET and s.target == "log":
            return CommandSpec.strike("log", arc=s.arc, approach=None)
        return s

    def _needs_sword(self, i: int) -> bool:
        specs = [self.cmd_spec[i]] + list(self.sched_queue[i])
        return any(s is not None and s.mode == Mode.STRIKE_TARGET for s in specs)

    def _new_segments(self, ids: torch.Tensor):
        """Pick each reset world's chain / first command (applied after the reset's kinematics)."""
        if not hasattr(self, "sched_sword"):
            self.sched_sword = [None] * self.n
            self.sched_open = [None] * self.n
        for i in ids.tolist():
            self.sched_sword[i] = None
            self.sched_open[i] = None
            if self.scheduler is None:
                self.sched_queue[i], self.sched_chain[i] = [], ""
                self.cmd_spec[i] = CommandSpec.hold()
                continue
            use_chain = (self.scheduler == "chain" or (self.scheduler == "mixed" and self.pyrng.random() < 0.5)) and bool(self.chain_names)
            if use_chain:
                nm = self.pyrng.choice(self.chain_names)
                q = [dataclasses_replace(s) for s in self.chain_lib[nm]]
                self.sched_chain[i] = nm
            else:
                q = [self._random_spec(i)]
                self.sched_chain[i] = "single"
            self.cmd_spec[i] = q[0]
            self.sched_queue[i] = q[1:]

    def _sched_need(self, done_reset: torch.Tensor) -> torch.Tensor:
        """(n,) worlds whose command should be switched now: done (after the dwell) / failed (not by a fall) / interrupted."""
        if self.scheduler is None:
            return torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        ended = self.cmd_done | (self.cmd_failed & (self.cmd_reason != R_FELL))
        self.since_end = torch.where(ended, self.since_end + 1, torch.zeros_like(self.since_end))
        if self.sched_dwell[1] > 0:
            newly = ended & (self.dwell < 0)
            lo, hi = self.sched_dwell
            dw = torch.randint(lo, hi + 1, (self.n,), generator=self.gen, device=self.dev)
            self.dwell = torch.where(newly, dw, self.dwell)
            ended = ended & (self.since_end >= self.dwell.clamp(min=0))
        return (ended | ((self.interrupt >= 0) & (self.cmd_steps >= self.interrupt) & ~self.cmd_done)) & ~done_reset

    def _schedule(self, ids):
        """Issue the next command to worlds `ids` (index tensor / list, or a (n,) bool mask of worlds just reset)."""
        if self.scheduler is None:
            return
        if isinstance(ids, torch.Tensor) and ids.dtype == torch.bool:
            ids = self._sched_need(ids).nonzero().squeeze(-1)
        ids = torch.as_tensor(ids, dtype=torch.long).view(-1)
        if len(ids) == 0:
            return
        ids = ids.to(self.dev)
        specs = []
        st = torch.stack([self.sword_held()[ids].float(), self.door_angle()[ids], self.lid_angle()[ids]], 1).tolist()
        for i, (h, da, la) in zip(ids.tolist(), st):
            self.sched_sword[i] = bool(h)
            self.sched_open[i] = (da > 1.0, la > 1.3)
            if self.sched_queue[i]:
                s = self.sched_queue[i].pop(0)
            else:
                s = self._random_spec(i)
            specs.append(self._feasible(i, s))
        for i, s in zip(ids.tolist(), specs):
            self.cmd_spec[i] = s
        self._apply(ids, specs)

    # ================================================================================================ movers
    def _move_movers(self):
        n, dt = self.n, self.dt
        root = self.qpos[:, :2]
        for j in range(2):
            p, yaw, spd, beh = self.mv_pos[:, j], self.mv_yaw[:, j], self.mv_speed[:, j], self.mv_beh[:, j]
            to_r = root - p
            d = to_r.norm(dim=1).clamp(min=1e-4)
            self.mv_turn[:, j] = (self.mv_turn[:, j] + torch.randn(n, device=self.dev, generator=self.gen) * 2.0 * dt).clamp(-1.0, 1.0)
            wyaw = yaw + self.mv_turn[:, j] * dt
            wdir = torch.stack([torch.cos(wyaw), torch.sin(wyaw)], 1)
            wspd = spd * 0.6
            # flee: run straight away while the robot is within 1.6 m, for up to 3 s, then tire for 3 s
            # flee with stamina: sprint away while the robot is within 2 m for FLEE_SPRINT s, then tire (FLEE_TIRED_V for
            # FLEE_REST s, catchable), then may sprint again
            ft = self.mv_flee_t[:, j]
            close = d < 2.0
            fleeing = (beh == 1) & close & (ft < FLEE_SPRINT)
            tired = (beh == 1) & (ft >= FLEE_SPRINT)
            ft = torch.where(fleeing | tired, ft + dt, torch.zeros_like(ft))
            self.mv_flee_t[:, j] = torch.where(ft > FLEE_SPRINT + FLEE_REST, torch.zeros_like(ft), ft)
            fdir = -to_r / d[:, None]
            # circle a fixed centre at radius rc (a circling mob that can be caught and flanked)
            to_c = p - self.mv_ctr[:, j]
            dc = to_c.norm(dim=1).clamp(min=1e-4)
            bear = torch.atan2(to_c[:, 1], to_c[:, 0])
            tang = torch.stack([-torch.sin(bear), torch.cos(bear)], 1) * self.mv_cdir[:, j:j + 1]
            radial = torch.stack([torch.cos(bear), torch.sin(bear)], 1) * (self.mv_rc[:, j] - dc)[:, None] * 1.5
            cdir = tang + radial
            cdir = cdir / cdir.norm(dim=1, keepdim=True).clamp(min=1e-4)
            dirv = torch.where((beh == 2)[:, None], cdir, torch.where(fleeing[:, None], fdir, wdir))
            sp = torch.where(beh == 2, spd, torch.where(fleeing, spd, torch.where(tired, torch.full_like(spd, FLEE_TIRED_V), wspd)))
            # arena wall: steer back in
            out = p.norm(dim=1) > 3.8
            inward = -p / p.norm(dim=1, keepdim=True).clamp(min=1e-4)
            dirv = torch.where(out[:, None], inward, dirv)
            new = p + dirv * sp[:, None] * dt
            dn = new - root
            dl = dn.norm(dim=1, keepdim=True).clamp(min=1e-4)
            new = torch.where(dl < MOVER_MIN_D[j], root + dn / dl * MOVER_MIN_D[j], new)
            v = (new - p) / dt
            moving = v.norm(dim=1) > 0.05
            ty = torch.atan2(v[:, 1], v[:, 0])
            yaw_new = torch.where(moving, yaw + (_wrap(ty - yaw)).clamp(-3.0 * dt, 3.0 * dt), wyaw)
            self.mv_pos[:, j], self.mv_vel[:, j], self.mv_yaw[:, j] = new, v, yaw_new
            mid = self.mocap[C.MOVERS[j]]
            self.mocap_pos[:, mid, :2] = new
            self.mocap_quat[:, mid] = _yaw_quat(yaw_new)

    # ================================================================================================ step
    def step(self, action: torch.Tensor):
        n, f = self.n, self.f
        prev = self.filter.body.clone()
        raw = action.to(self.dev, torch.float32)
        body_a, hand_c = self.filter(raw)
        req = raw[:, :NB].nan_to_num(0.0).clamp(-self.filter.clip, self.filter.clip) - prev
        sat = ((req * float(self.safety_cfg.alpha)) - (body_a - prev)).abs().amax(1) > 1e-4
        tgt = torch.clamp(self.default_q + self.scale * body_a, self.lo, self.hi)
        if self.safety_cfg.vel_guard:
            tgt = sf.velocity_guard(tgt, self.qpos[:, self.qadr], self.qvel[:, self.vadr], self.vmax)
        new = self.prev_ctrl.clone()
        new[:, :NB] = tgt
        new[:, self.hand_act] = self._hand_targets(hand_c)
        self._move_movers()
        tpeak = torch.zeros(n, 3, **f)
        for k in range(self.decim):
            late = (k < self.lat_sub)[:, None]
            self.ctrl.copy_(torch.where(late, self.prev_ctrl, new))
            self._launch()
            tpeak = torch.maximum(tpeak, self.sens[:, self.tgt_touch])
        self.prev_ctrl = new
        self.steps += 1
        self.cmd_steps += 1
        a0 = body_a.clone()
        act_rate = (a0 - self.a1).square().mean(1).sqrt()
        jerk = (a0 - 2 * self.a1 + self.a2).square().mean(1).sqrt()
        act_rate = torch.where(self.steps <= 1, torch.zeros_like(act_rate), act_rate)
        jerk = torch.where(self.steps <= 2, torch.zeros_like(jerk), jerk)
        self.a2, self.a1 = self.a1, a0
        self.ep_act_sq += act_rate.square()
        self.ep_sat += sat.float()
        self._refresh()
        ctx = self._evaluate_g(tpeak)
        ctx.update(act_rate=act_rate, jerk=jerk, dt=self.dt, filter_sat=sat)
        r = self.reward_fn(self, ctx).nan_to_num(0.0)
        fell = ctx["fell"]
        timed_out = (self.steps >= self.max_steps) & ~fell
        done = fell | timed_out
        self.ep_ret += r
        self.ep_len += 1
        self._accumulate_g(ctx)
        info = self._info(done, ctx=ctx, timed_out=timed_out)
        self._record(done)
        need = self._sched_need(done)
        flags = torch.stack([done, need]).cpu()          # the one host sync of the step
        ids = flags[0].nonzero().squeeze(-1).to(self.dev)
        if len(ids):
            self._reset(ids)          # first commands of the new episodes are applied in _observe_g (after kinematics)
            self._kinematics()
            self._refresh()
        self._schedule(flags[1].nonzero().squeeze(-1))
        o = self._observe_g()
        self.hist = torch.cat([self.hist[:, 1:], o[:, None]], 1)
        if len(ids):
            self.hist[ids] = o[ids, None]
        self.priv = self._priv_g(o)
        return o, r, done, info

    def _record(self, done):
        """Per-mode (finished, done, fell) counts of commands that ended this step (GPU, no sync)."""
        ev = (self.cmd_done_event | self.cmd_failed_event | done) & ~self._recorded
        md = self.c["mode"]
        fl = ev & (self.cmd_reason == R_FELL)
        upd = torch.stack([ev.float(), (ev & self.cmd_done).float(), fl.float(), (fl & (self.fell_kind == 1)).float(),
                           (fl & (self.fell_kind == 2)).float()], 1)
        self.mode_stats.index_add_(0, md, upd)
        self._recorded |= ev

    # ------------------------------------------------------------------------------------------------ evaluate
    def _evaluate_g(self, tpeak) -> dict:
        n, f = self.n, self.f
        ar = torch.arange(n, device=self.dev)
        quat = self.qpos[:, 3:7]
        root = self.qpos[:, :3]
        torso_up = quat_rotate(self.xquat[:, self.torso], torch.tensor([0.0, 0.0, 1.0], **f).expand(n, 3))
        tilt = torch.acos(torso_up[:, 2].clamp(-1, 1))
        upright = tilt < UPRIGHT_TILT
        nan = torch.isnan(self.qpos).any(1) | (self.qvel.abs().amax(1) > 100.0)
        md = self.c["mode"]
        foot = self.site[:, self.feet]                                     # (n, 2, 3)
        sup5 = self.support_height(torch.cat([root[:, None, :2], self.xpos[:, self.knees, :2], foot[..., :2]], 1),
                                   torch.cat([root[:, None, 2], self.xpos[:, self.knees, 2], foot[..., 2] - self.site_z0], 1))
        sup_root, sup_knee, sup_feet = sup5[:, 0], sup5[:, 1:3], sup5[:, 3:5]
        self._sup_feet = sup_feet
        hips_above_knees = self.xpos[:, self.hips, 2].mean(1) > self.xpos[:, self.knees, 2].mean(1) + 0.05
        squat_ok = (md == int(Mode.PICK_AND_PLACE)) & hips_above_knees
        floor_z = torch.where(squat_ok, self.stand_z - FURNACE_DROP, self.stand_z - COLLAPSE_DROP)
        low = root[:, 2] - sup_root < floor_z
        self.low_steps = torch.where(low, self.low_steps + 1, torch.zeros_like(self.low_steps))
        collapse = self.low_steps * self.dt > COLLAPSE_S
        touching = self.body_touch
        self.contact_steps = torch.where(touching, self.contact_steps + 1, torch.zeros_like(self.contact_steps))
        body_fall = self.contact_steps * self.dt > BODY_CONTACT_S
        # fall split (Phase 4): a real topple (tilt / root height / collapse / NaN) vs an upright collision-end
        # (sustained non-foot body / knee contact with a fixture). Termination stays strict: fell = topple | collision.
        topple = (tilt > FALL_TILT) | (root[:, 2] - sup_root < FALL_Z) | nan | collapse
        coll_end = body_fall & ~topple
        fell = topple | coll_end
        self.fell_kind = torch.where(topple, 1, torch.where(coll_end, 2, self.fell_kind))
        knee = (self.xpos[:, self.knees, 2] - sup_knee < 0.10).any(1)
        held_sw = self.sword_held()
        grasp = self.site[:, self.grasp_site]
        hit, gap = self._register_hits(tpeak, held_sw, upright, fell)
        self.hits += hit.long()
        self.hit_now = hit

        # ---- command success checks
        c, E = self.c, self.E
        g = self._ground(c, E)
        self.G = g
        self._g_valid = True
        e0, e1 = c["e0"].clamp(min=0), c["e1"].clamp(min=0)
        done_now = torch.zeros(n, dtype=torch.bool, device=self.dev)
        fail_now = torch.zeros(n, dtype=torch.bool, device=self.dev)
        reason = torch.zeros(n, dtype=torch.long, device=self.dev)
        prog = torch.zeros(n, **f)
        cl = lambda x: x.clamp(0.0, 1.0)
        dxy = (g["p0"][:, :2] - root[:, :2]).norm(dim=1)
        lin_xy = self.qvel[:, :2].norm(dim=1)
        # MOVE
        m = md == int(Mode.MOVE_FLANK)
        relp = torch.where((c["e1"] >= 0)[:, None], E["pos"][ar, e1], E["pos"][ar, e0])
        dr = (root[:, :2] - relp[:, :2]).norm(dim=1)
        bear = torch.atan2(root[:, 1] - relp[:, 1], root[:, 0] - relp[:, 0])
        self.sweep += torch.where(m & (c["orbit"] != 0), (_wrap(bear - self.prev_bear) * c["orbit"].float()), torch.zeros_like(bear))
        self.prev_bear = bear
        tb = torch.atan2(root[:, 1] - E["pos"][ar, e0, 1], root[:, 0] - E["pos"][ar, e0, 0]) - E["yaw"][ar, e0]
        bear_ok = ~c["has_app"] | (_wrap(tb - c["app"]).abs() < math.radians(35.0))
        ev, orb = c["sign"] < 0, c["orbit"] != 0
        moved = (root[:, :2] - self.cmd_start_xy).norm(dim=1)
        # evade: far enough from rel AND the robot itself moved >= 1 m (a target wandering off is not a retreat)
        mv_ok = torch.where(orb, self.sweep >= g["dist"], torch.where(ev, (dr >= g["dist"]) & (moved >= EVADE_MOVE), (dxy < 0.25) & bear_ok))
        mv_prog = torch.where(orb, cl(self.sweep / g["dist"].clamp(min=1e-3)),
                              torch.where(ev, cl(dr / g["dist"].clamp(min=1e-3)), 0.8 * (1 - cl(dxy / 4.0)) + 0.2 * bear_ok.float() * (dxy < 0.5).float()))
        done_now |= m & mv_ok
        prog = torch.where(m, mv_prog, prog)
        # PICK
        m = md == int(Mode.PICK_AND_PLACE)
        item = e0.clamp(max=NI - 1)
        ip = E["pos"][ar, item]
        iv = E["vel"][ar, item].norm(dim=1)
        ih = self.item_halfs[ar, item]
        touch_hand = self.hand_item.any(1)[ar, item]
        other = self.item_other[ar, item]
        lift = ip[:, 2] - ih[:, 2] - self.sup0
        held = touch_hand & (lift > 0.02)
        self.was_held |= m & held
        ctr, hal, sy = E["pos"][ar, e1], None, E["yaw"][ar, e1]
        hal = torch.zeros(n, 3, **f)
        for nm in C.SLOTS:
            hal = torch.where((e1 == EID[nm])[:, None], torch.tensor(SLOT_LOCAL[nm][1], **f).expand(n, 3), hal)
        loc = _rotz(-sy, ip - ctr)
        in_slot = (loc.abs() <= hal).all(1) & (c["e1"] >= 0)
        resting = iv < REST_SPEED
        grasp_only = c["phase"] == 1
        place_ok = in_slot & resting & ~touch_hand
        grasp_ok = (lift >= 0.08) & touch_hand & ~other
        cond = torch.where(grasp_only, grasp_ok, place_ok)
        need = torch.where(grasp_only, torch.full_like(self.cnt, 50), torch.full_like(self.cnt, 25))
        self.cnt = torch.where(m & cond, self.cnt + 1, torch.where(m, torch.zeros_like(self.cnt), self.cnt))
        done_now |= m & (self.cnt >= need)
        dropped = self.was_held & ~touch_hand & resting & ~in_slot & (lift < 0.03)
        self.drop_cnt = torch.where(m & dropped, self.drop_cnt + 1, torch.zeros_like(self.drop_cnt))
        drop_fail = m & (self.drop_cnt >= 25)
        fail_now |= drop_fail
        reason = torch.where(drop_fail, R_DROPPED, reason)
        hand_d = (grasp - ip[:, None]).norm(dim=-1).amin(1)
        slot_d = (ip - ctr).norm(dim=1)
        p_full = 0.3 * (1 - cl(hand_d / 1.5)) + 0.2 * cl(lift / 0.08) + 0.5 * (1 - cl(slot_d / 1.5))
        p_grasp = 0.5 * (1 - cl(hand_d / 1.5)) + 0.5 * cl(lift / 0.08)
        p_place = 1 - cl(slot_d / 1.5)
        pp = torch.where(grasp_only, p_grasp, torch.where(c["phase"] == 2, p_place, p_full))
        pp = torch.where(m & (self.cnt > 0), torch.maximum(pp, 0.9 + 0.1 * self.cnt.float() / need.float()), pp)
        prog = torch.where(m, pp, prog)
        # STRIKE
        m = md == int(Mode.STRIKE_TARGET)
        tix = torch.where(e0 == EID["pig"], 0, torch.where(e0 == EID["opponent"], 1, 2))
        hit_t = self.hit_now[ar, tix]
        done_now |= m & hit_t
        sw_fail = m & self.sword0 & ~held_sw
        fail_now |= sw_fail
        reason = torch.where(sw_fail & (reason == 0), R_SWORD, reason)
        ds = (g["p1"][:, :2] - root[:, :2]).norm(dim=1)
        prog = torch.where(m, 0.6 * (1 - cl(ds / 3.0)) + 0.4 * (1 - cl(gap[ar, tix] / 1.0)), prog)
        # PUSH
        m = md == int(Mode.PUSH_PULL_OPEN)
        ang = torch.where(e0 == EID["door"], self.door_angle(), self.lid_angle())
        # the robot must have touched the leaf / lid with an arm (hand, fist, wrist, forearm) since the command started:
        # a kinematic mover swinging the door open never credits PUSH (Phase-3 false positive)
        # ... and that touch must happen while the leaf is still short of the target angle (a door a mover already
        # swung open is not credited because the robot brushes it afterwards)
        touch_now = torch.where(e0 == EID["door"], self.arm_leaf_now[:, 0], self.arm_leaf_now[:, 1])
        self.push_credit |= m & touch_now & (ang < g["dist"])
        push_touch = self.push_credit.clone()
        done_now |= m & (ang >= g["dist"]) & push_touch
        prog = torch.where(m, 0.2 * (1 - cl((g["p0"] - grasp.mean(1)).norm(dim=1) / 2.0)) + 0.8 * cl(ang / g["dist"].clamp(min=1e-3)), prog)
        # CLIMB
        m = md == int(Mode.CLIMB_STEP)
        si = self.stair_info()
        sl = _rotz(-si["yaw"][:, None], foot - self.fx_pos[:, FXI["stair"]][:, None])   # stair-local feet
        ti = torch.where(e0 == EID["ladder"], 2, 0)
        x0 = torch.tensor([t[0] for t in gs.TREAD_X], **f)[ti]
        x1 = torch.tensor([t[1] for t in gs.TREAD_X], **f)[ti]
        top = (ti + 1).float() * self.rise
        fz = foot[..., 2] - self.site_z0
        on_t = ((fz - top[:, None]).abs() < 0.03) & (sl[..., 0] >= x0[:, None] - 0.02) & (sl[..., 0] <= x1[:, None] + 0.02) \
            & (sl[..., 1].abs() <= gs.TREAD_HALF_Y + 0.02)
        on_floor = (fz.abs() < 0.03) & ((sl[..., 0] > gs.STAIR_FRONT + 0.02) | (sl[..., 1].abs() > gs.TREAD_HALF_Y + 0.02)
                                        | (sl[..., 0] < gs.TREAD_X[2][0] - 0.02))
        up = c["sign"] > 0
        cl_ok = torch.where(up, on_t.all(1), on_floor.all(1)) & upright
        self.cnt = torch.where(m & cl_ok, self.cnt + 1, torch.where(m, torch.zeros_like(self.cnt), self.cnt))
        done_now |= m & (self.cnt >= 50)
        h_feet = fz.mean(1)
        cprog = torch.where(up, 0.5 * (1 - cl((g["p1"][:, :2] - root[:, :2]).norm(dim=1) / 2.0)) + 0.5 * cl(h_feet / top.clamp(min=1e-3)),
                            0.5 * (1 - cl((g["p1"][:, :2] - root[:, :2]).norm(dim=1) / 2.0)) + 0.5 * (1 - cl(h_feet / top.clamp(min=1e-3))))
        prog = torch.where(m, torch.maximum(cprog, (self.cnt > 0).float() * (0.9 + 0.1 * self.cnt.float() / 50)), prog)
        # HOLD
        m = md == int(Mode.HOLD)
        hd = torch.where(torch.isnan(c["dist"]), torch.ones_like(c["dist"]), c["dist"])
        hneed = (hd / self.dt).long().clamp(min=1)
        hok = upright & (lin_xy < 0.15)
        self.cnt = torch.where(m & hok, self.cnt + 1, torch.where(m, torch.zeros_like(self.cnt), self.cnt))
        done_now |= m & (self.cnt >= hneed)
        prog = torch.where(m, cl(self.cnt.float() / hneed.float()), prog)
        # timeouts / falls
        tmo = (self.cmd_steps >= c["timeout"]) & ~done_now & (md != int(Mode.HOLD))
        fail_now |= tmo
        reason = torch.where(tmo & (reason == 0), R_TIMEOUT, reason)
        fail_now |= fell
        reason = torch.where(fell, R_FELL, reason)
        active = ~self.cmd_done & ~self.cmd_failed
        ev_done = active & done_now & ~fell
        ev_fail = active & fail_now & ~ev_done
        self.cmd_done |= ev_done
        self.cmd_failed |= ev_fail
        self.cmd_reason = torch.where(ev_fail, reason, self.cmd_reason)
        self.cmd_done_event, self.cmd_failed_event = ev_done, ev_fail
        self._recorded &= ~(self.cmd_steps <= 1)
        prog = torch.where(self.cmd_done, torch.ones_like(prog), prog)
        fresh_c = self.cmd_steps <= 1
        dphi = torch.where(fresh_c, torch.zeros_like(prog), prog - self.prog_prev)
        self.prog_prev = prog
        self.cmd_progress = prog
        # feet, torque, hands
        down = (foot[..., 2] - self.site_z0 - sup_feet) < CONTACT_HEIGHT
        fv = (foot[..., :2] - self.foot_xy).norm(dim=-1) / self.dt
        fv = torch.where(self.fresh[:, None], torch.zeros_like(fv), fv)
        self.foot_xy = foot[..., :2].clone()
        self.fresh[:] = False
        slip = (fv * down).sum(1) / down.sum(1).clamp(min=1)
        tq = (self.act_force[:, :NB].abs() / self.tau_max).amax(1)
        touch = self.sens[:, self.touch_adr]
        self.last_touch = touch
        hand_excess = (touch - self.hand_rated).clamp(min=0).sum(1)
        self.tilt, self.slip, self.upright_b, self.fell_b = tilt, slip, upright, fell
        return dict(phi=prog, dphi=dphi, success=self.cmd_done.clone(), success_event=ev_done, fell=fell,
                    upright=torso_up[:, 2], tilt=tilt, foot_slip=slip, torque_frac=tq, touch=touch, mode=md,
                    knee_contact=knee, sword_held=held_sw, hand_force_excess=hand_excess, collapse=low,
                    body_contact=touching, hits=hit, fell_topple=topple, collision_end=coll_end, push_touch=push_touch,
                    base_speed=lin_xy)

    def _register_hits(self, tpeak, held_sw, upright, fell):
        """Sword strike registration on [pig, opponent, log] (real_env rule with tip >= 3 m/s): rising-edge touch on the
        target's zone > HIT_PEAK_N, blade tip or mid within 25 cm of the target, tip >= 3 m/s and sword hand >= 0.8 m/s
        relative to the torso, root not sinking, right arm command changing >= 0.08/step, re-armed 15 cm clear, sword
        held, upright, not fallen. Returns (hit (n, 3) bool, blade gap (n, 3) m)."""
        n, f = self.n, self.f
        grasp = self.site[:, self.grasp_site]

        tip, gp = self.site[:, self.s_sword_tip], self.site[:, self.s_sword_grip]
        mid = 0.5 * (tip + gp)
        fresh = self.steps <= 1
        torso_p = self.xpos[:, self.torso]
        rt, rh = tip - torso_p, grasp[:, 1] - torso_p
        spd = torch.where(fresh, torch.zeros(n, **f), (rt - self.last_tip).norm(dim=1) / self.dt)
        hspd = torch.where(fresh, torch.zeros(n, **f), (rh - self.last_hand).norm(dim=1) / self.dt)
        fast = ((torch.maximum(spd, self.last_spd) >= STRIKE_SPEED_GEN) & (torch.maximum(hspd, self.last_hspd) >= STRIKE_HAND_SPEED)
                & (self.qvel[:, 2] > STRIKE_SINK))
        self.last_tip, self.last_spd, self.last_hand, self.last_hspd = rt.clone(), spd, rh.clone(), hspd
        rarm = getattr(self, "rarm", None)
        if rarm is None:
            self.rarm = torch.tensor([i for i, j in enumerate(self.robot.joint_names) if j.startswith("right_") and
                                      ("shoulder" in j or "elbow" in j or "wrist" in j)] + [12], device=self.dev)
        arm_rate = (self.a1 - self.a2)[:, self.rarm].abs().amax(1)
        fast &= torch.maximum(arm_rate, self.last_arm_rate) >= STRIKE_CMD_RATE
        self.last_arm_rate = torch.where(fresh, torch.zeros_like(arm_rate), arm_rate)
        gaps = []
        for j in range(2):   # movers
            mp = self.mv_pos[:, j]
            if j == 0:
                def g_(p):
                    loc = _rotz(-self.mv_yaw[:, 0], torch.cat([p[:, :2] - mp, p[:, 2:] - gs.PIG_Z], 1))
                    return torch.maximum(torch.maximum(loc[:, 0].abs() - (gs.PIG_BODY[0] + 0.1), loc[:, 1].abs() - gs.PIG_BODY[1]),
                                         loc[:, 2].abs() - gs.PIG_BODY[2] - 0.06)
            else:
                def g_(p):
                    return torch.maximum((p[:, :2] - mp).norm(dim=1) - 0.17, (0.55 - p[:, 2]).clamp(min=0))
            gaps.append(torch.minimum(g_(tip), g_(mid)))
        lc = self.entity_pos("log")

        def log_gap(p):
            return torch.maximum((p[:, :2] - lc[:, :2]).norm(dim=1) - gs.LOG_HALF, (p[:, 2] - lc[:, 2]).abs() - gs.LOG_HALF)
        gaps.append(torch.minimum(log_gap(tip), log_gap(mid)))
        gap = torch.stack(gaps, 1)                                        # (n, 3)
        self.tgt_armed |= gap > STRIKE_REARM
        tnow = tpeak > CONTACT_N
        hit = (tnow & ~self.tgt_touching & fast[:, None] & self.tgt_armed & (tpeak > HIT_PEAK_N) & (gap < 0.25)
               & held_sw[:, None] & upright[:, None] & ~fell[:, None])
        self.strike_dbg = dict(spd=spd, hspd=hspd, arm_rate=arm_rate, fast=fast, armed=self.tgt_armed.clone(),
                               rise=tnow & ~self.tgt_touching, peak=tpeak, gap=gap)
        self.tgt_touching = tnow
        self.tgt_armed &= ~hit
        return hit, gap


    def _info(self, done, ctx=None, timed_out=None, ids_reset=None):
        n = self.n
        z = torch.zeros(n, device=self.dev)
        touch = self.sens[:, self.touch_adr]
        fing = torch.cat([touch[:, 0:5], touch[:, 6:11]], 1).amax(1)
        palm = torch.stack([touch[:, 5], touch[:, 11]], 1).amax(1)
        info = dict(cmd_progress=self.cmd_progress.clone(), cmd_done=self.cmd_done.clone(),
                    cmd_done_event=self.cmd_done_event.clone(), cmd_failed=self.cmd_failed.clone(),
                    cmd_fail_reason=self.cmd_reason.clone(), cmd_mode=self.c["mode"].clone(), cmd_id=self.cmd_id.clone(),
                    cmd_steps=self.cmd_steps.clone(),
                    act_rms=(self.ep_act_sq / self.ep_len.clamp(min=1)).sqrt(),
                    filter_sat_frac=self.ep_sat / self.ep_len.clamp(min=1),
                    touch_finger_max=fing, touch_palm_max=palm, sword_held=self.sword_held(),
                    reset=done.clone() if ids_reset is None else torch.ones(n, dtype=torch.bool, device=self.dev),
                    hits=self.hits.clone(), pick_hand=self.c["hand"].clone(), leaf_touch=self.leaf_touch.clone(),
                    speed_cmd=self.c["speed"].clone())
        if ctx is not None:
            info.update(act_rate=ctx["act_rate"], foot_slip=ctx["foot_slip"], tilt=ctx["tilt"],
                        body_contact=ctx["body_contact"], fell=ctx["fell"], timed_out=timed_out,
                        filter_sat=ctx["filter_sat"], knee_contact=ctx["knee_contact"],
                        fell_topple=ctx["fell_topple"], collision_end=ctx["collision_end"], push_touch=ctx["push_touch"],
                        base_speed=ctx["base_speed"])
        else:
            info.update(act_rate=z, foot_slip=z, tilt=z, body_contact=torch.zeros(n, dtype=torch.bool, device=self.dev),
                        fell=torch.zeros(n, dtype=torch.bool, device=self.dev), timed_out=torch.zeros(n, dtype=torch.bool, device=self.dev),
                        filter_sat=torch.zeros(n, dtype=torch.bool, device=self.dev),
                        knee_contact=torch.zeros(n, dtype=torch.bool, device=self.dev),
                        fell_topple=torch.zeros(n, dtype=torch.bool, device=self.dev),
                        collision_end=torch.zeros(n, dtype=torch.bool, device=self.dev),
                        push_touch=torch.zeros(n, dtype=torch.bool, device=self.dev), base_speed=z)
        return info

    # ------------------------------------------------------------------------------------------------ observe
    def _observe_g(self):
        n, f, nz = self.n, self.f, self.noise
        if getattr(self, "_pending_first", None) is not None:
            ids = self._pending_first
            self._pending_first = None
            self._apply(ids, [self.cmd_spec[i] for i in ids.tolist()])
        quat = self.qpos[:, 3:7]
        R = lambda v: quat_rotate_inverse(quat, v)
        root = self.qpos[:, 0:3]
        ryaw = yaw_of(quat)
        Hf = lambda v: _rotz(-ryaw, v)                                # heading frame (vectors)
        g = torch.tensor([0.0, 0.0, -1.0], **f).expand(n, 3)
        noisy, gen = self.obs_noise, self.gen
        N = (lambda x, sd: sf.add_noise(x, sd, gen)) if noisy else (lambda x, sd: x)
        ang, grav = N(self.qvel[:, 3:6], nz.ang_vel), N(R(g), nz.gravity)
        jq, jv = N(self.qpos[:, self.qadr] - self.default_q, nz.joint_pos), N(self.qvel[:, self.vadr], nz.joint_vel)
        hq = N(self.qpos[:, self.hand_qadr], nz.joint_pos) / self.hand_closed
        last = torch.cat([self.filter.body, self.filter.hand * 2 - 1], 1)
        touch = self.sens[:, self.touch_adr]
        if noisy:
            touch = (touch * (1 + 0.05 * torch.randn(touch.shape, device=self.dev, generator=gen))
                     + nz.touch * torch.randn(touch.shape, device=self.dev, generator=gen)).clamp(min=0)
        touch_o = touch / (touch + 10.0)
        # command grounded on (noisy) perceived entity positions
        # the command grounded on the current state; perception noise on its entity positions (p0, p1) for the obs
        if not getattr(self, "_g_valid", False):         # a reset / command switch since the evaluation re-grounds
            self.G = self._ground(self.c, self.E)
        self._g_valid = False
        gq = self.G
        self.cmd_vec_clean = self._encode(self.c, gq)
        vec = self.cmd_vec_clean
        pn = None
        if noisy and nz.object_pos > 0:
            pn = nz.object_pos * torch.randn(n, 6, device=self.dev, generator=gen)
            vec = vec.clone()
            vec[:, 6:12] = torch.where(vec[:, 6:12] != 0, vec[:, 6:12] + pn, vec[:, 6:12])
        self.cmd_vec = vec
        grasp = self.site[:, self.grasp_site]
        p0, p1 = gq["p0"], gq["p1"]
        if pn is not None:
            p0, p1 = p0 + pn[:, :3], p1 + pn[:, 3:]
        hasp = (self.c["mode"] != int(Mode.HOLD))[:, None]
        hands = torch.cat([Hf(p0 - grasp[:, 0]), Hf(p0 - grasp[:, 1]), torch.where(gq["has_p1"][:, None], Hf(p1 - p0), 0.0)], 1)
        hands = torch.where(hasp, hands, 0.0).clamp(-3, 3)
        sw_grip, sw_tip = self.site[:, self.s_sword_grip], self.site[:, self.s_sword_tip]
        blade = sw_tip - sw_grip
        blade = blade / blade.norm(dim=1, keepdim=True).clamp(min=1e-6)
        sword = torch.cat([Hf(sw_grip - grasp[:, 1]), Hf(blade), Hf(sw_tip - root)], 1).clamp(-3, 3)
        # 4 nearest fixtures (oriented boxes)
        Rc = self.rects[:, :N_OBST]
        d = Rc[:, :, :2] - root[:, None, :2]
        loc = _rotz(-Rc[:, :, 2], -d)
        outside = torch.stack([(loc[..., 0].abs() - Rc[:, :, 3]).clamp(min=0), (loc[..., 1].abs() - Rc[:, :, 4]).clamp(min=0)], -1).norm(dim=-1)
        nearest = outside.topk(4, dim=1, largest=False).indices
        sel = Rc.gather(1, nearest[..., None].expand(n, 4, 6))
        rel = _rotz(-ryaw[:, None], sel[:, :, :2] - root[:, None, :2])
        ry = sel[:, :, 2] - ryaw[:, None]
        fx = torch.cat([rel, torch.cos(ry)[..., None], torch.sin(ry)[..., None], sel[:, :, 3:5], sel[:, :, 5:6]], -1)
        fx = N(fx, nz.object_pos).clamp(-6, 6).reshape(n, 28)
        # nearest mover
        mv = torch.cat([self.mv_pos, torch.tensor(MOVER_HIT_Z, **f).expand(n, 2)[..., None]], -1)  # (n, 2, 3)
        dm = (mv[..., :2] - root[:, None, :2]).norm(dim=-1)
        j = dm.argmin(1)
        ar = torch.arange(n, device=self.dev)
        mrel = Hf(N(mv[ar, j], nz.object_pos) - root)
        mvel = _rotz(-ryaw, self.mv_vel[ar, j])
        mover = torch.cat([mrel, mvel], 1).clamp(-6, 6)
        foot = self.site[:, self.feet]
        fz = foot[..., 2] - self.site_z0
        sup = self.support_height(foot[..., :2], fz)
        support = torch.cat([fz, sup], 1)
        tmo = self.c["timeout"].float().clamp(min=1)
        mech = torch.stack([self.door_angle() / 1.5, self.lid_angle() / 1.5, self.cmd_progress, (self.cmd_steps.float() / tmo).clamp(max=2.0)], 1)
        o = torch.cat([ang * 0.25, grav, jq, jv * 0.05, last, hq, touch_o, hands, sword, fx, mover, support, mech, vec], 1)
        self.obs_slices = dict(ang=(0, 3), grav=(3, 6), jq=(6, 35), jv=(35, 64), last_action=(64, 105), hand_q=(105, 127),
                               touch=(127, 139), hands=(139, 148), sword=(148, 157), fixtures=(157, 185), mover=(185, 190),
                               support=(190, 194), mech=(194, 198), cmd=(198, 230))
        return o

    def _priv_g(self, o):
        lat = self.lat_sub.float() * float(self.robot.physics.timestep) / 0.02
        quat = self.qpos[:, 3:7]
        lin = quat_rotate_inverse(quat, self.qvel[:, 0:3])
        return torch.cat([o, lin, self.qpos[:, 2:3], self.fric_s[:, None], self.mass_s[:, None], self.str_s[:, None],
                          lat[:, None], (self.held_idx >= 0).float()[:, None], self.sword_held().float()[:, None]], 1)

    # ------------------------------------------------------------------------------------------------ stats
    _METRICS = ("act_rms", "jerk", "foot_slip", "knee_contact", "torso_tilt_deg", "peak_torque_frac", "touch_max_N",
                 "hand_force_excess_N", "collapse", "body_contact", "filter_sat")

    def _accumulate_g(self, c):
        """GPU-side running sums (no host sync per step); pop_stats() reads them."""
        v = torch.stack([c["act_rate"].square(), c["jerk"].square(), c["foot_slip"], c["knee_contact"].float(),
                         c["tilt"] * (180 / math.pi), c["torque_frac"], c["touch"].amax(1), c["hand_force_excess"],
                         c["collapse"].float(), c["body_contact"].float(), c["filter_sat"].float()], 0)   # (11, n)
        if getattr(self, "_acc", None) is None:
            self._acc = [torch.zeros(len(self._METRICS), **self.f), torch.zeros(len(self._METRICS), **self.f), 0]
        self._acc[0] += v.sum(1)
        self._acc[1] = torch.maximum(self._acc[1], v.amax(1))
        self._acc[2] += self.n

    def pop_stats(self) -> dict:
        """{MODE: (success rate, fall rate)} of commands finished since the last call, plus gate metrics (mean, max)."""
        out = {}
        cnt = self.mode_stats.cpu().tolist()          # (6, 5): finished, ok, fell, topple, collision_end
        for md in Mode:
            k, ok, fl, tp, ce = cnt[int(md)]
            if k > 0:
                out[md.name] = (ok / k, fl / k)
                out["fall_split:" + md.name] = (tp / k, ce / k)     # (topple rate, collision-end rate); sum = fall rate
        self.mode_stats.zero_()
        if getattr(self, "_acc", None) is not None:
            sm, mx, k = self._acc[0].cpu().tolist(), self._acc[1].cpu().tolist(), max(self._acc[2], 1)
            for i, nm in enumerate(self._METRICS):
                out[nm] = (math.sqrt(sm[i] / k), math.sqrt(mx[i])) if nm in ("act_rms", "jerk") else (sm[i] / k, mx[i])
            self._acc = None
        out["neq"] = (float(self.robot.model.neq),) * 2
        return out


def rng_choice(rng, seq):
    return rng.choice(seq)


def dataclasses_replace(s: CommandSpec) -> CommandSpec:
    import dataclasses
    return dataclasses.replace(s)
