"""The one definition of a robot and its physics.

Training (batched, GPU) and the game (one world, CPU) both build their simulation from `build()`.
Nothing about timestep, solver, friction model, gains, action scale, target limits or control rate
is set anywhere else, so the two cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


@dataclass(frozen=True)
class Physics:
    timestep: float = 0.005
    decimation: int = 4  # physics steps per control step: 50 Hz control
    integrator: str = "implicitfast"
    # Friction cone and solver budget as mjlab trains with. With an elliptic cone at 20 iterations the two
    # backends had not converged on this model (28 foot contacts) and stepped apart by 0.01 rad in one control
    # step; with these they agree to float precision (scripts/diag_parity.py).
    cone: str = "pyramidal"
    impratio: float = 1.0
    iterations: int = 10
    ls_iterations: int = 20
    tolerance: float = 0.0  # 0 = always run every iteration, on both backends

    @property
    def control_dt(self) -> float:
        return self.timestep * self.decimation


@dataclass(frozen=True)
class Box:
    """A static axis-aligned block of world: centre and half-size, metres."""

    center: tuple[float, float, float]
    half: tuple[float, float, float]
    friction: float = 1.0
    rgba: tuple[float, float, float, float] = (0.55, 0.55, 0.55, 1.0)
    bar: bool = False  # a hold (monkey bar): the body bumps into it, the hands do not (only gripping holds on)
    solref: tuple[float, float] | None = None
    quat: tuple[float, float, float, float] | None = None


# One Minecraft block in metres. The G1 (1.32 m) is as tall as a player (1.8 blocks); the robot itself is never
# scaled, the world is.
BLOCK_METRES = 0.7323


# The G1 exactly as mjlab's velocity task sets it up (mjlab 1.6.1, Apache-2.0; `asset_zoo/robots/unitree_g1`): that
# setup is known to train a real stride in this simulator, and our own guesses at gains, foot contacts and stance
# trained skaters. Model file: mjlab's g1.xml (foot soles of seven capsules each, where MuJoCo Menagerie's file has
# four 5 mm spheres).
def _reflected(rotor, gear):
    """Rotor inertia seen at the joint through a two-stage planetary gearbox."""
    return rotor[0] * (gear[1] * gear[2]) ** 2 + rotor[1] * gear[2] ** 2 + rotor[2]


_ARM = {"5020": _reflected((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + 46 / 18, 1 + 56 / 16)),
        "7520_14": _reflected((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + 48 / 22)),
        "7520_22": _reflected((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5)),
        "4010": _reflected((0.068e-4, 0.0, 0.0), (1, 5, 5))}
_W = 10 * 2.0 * 3.1415926535  # the servos' natural frequency: 10 Hz; damping ratio 2
# (joint-name fragments, armature [kg m^2], peak torque [N m]); first match wins. kp = armature * w^2, kd = 4 *
# armature * w, action scale = 0.25 * torque / kp.
G1_MOTORS: tuple[tuple[tuple[str, ...], float, float], ...] = (
    (("waist_pitch", "waist_roll", "ankle_pitch", "ankle_roll"), 2 * _ARM["5020"], 50.0),
    (("wrist_pitch", "wrist_yaw"), _ARM["4010"], 5.0),
    (("elbow", "shoulder", "wrist_roll"), _ARM["5020"], 25.0),
    (("hip_pitch", "hip_yaw", "waist_yaw"), _ARM["7520_14"], 88.0),
    (("hip_roll", "knee"), _ARM["7520_22"], 139.0),
)
# mjlab's KNEES_BENT stance: what actions are measured from and where every episode starts.
G1_STAND = (("hip_pitch", -0.312), ("knee", 0.669), ("ankle_pitch", -0.363), ("elbow", 0.6),
            ("left_shoulder_roll", 0.2), ("left_shoulder_pitch", 0.2), ("right_shoulder_roll", -0.2),
            ("right_shoulder_pitch", 0.2))
FOOT_SITES = ("left_foot", "right_foot")


@dataclass(frozen=True)
class Robot:
    name: str
    model: mujoco.MjModel
    physics: Physics
    joint_names: tuple[str, ...]
    default_q: np.ndarray  # (nu,) joint angles of the stand pose
    init_qpos: np.ndarray  # (nq,) full stand state
    kp: np.ndarray
    kd: np.ndarray
    action_scale: np.ndarray
    target_lo: np.ndarray  # position targets are clipped to the joint range, everywhere
    target_hi: np.ndarray
    qadr: np.ndarray = field(repr=False, default=None)  # qpos address of each actuated joint
    grip_eq: tuple = ()  # the two hands' connect equalities (hands.py), off until a hand grips
    grip_mocap: tuple = ()  # the two anchors' mocap indices
    placed_mocap: tuple = ()  # mocap indices of the placeable blocks (building.py)
    vadr: np.ndarray = field(repr=False, default=None)  # qvel address of each actuated joint

    @property
    def nu(self) -> int:
        return len(self.joint_names)

    def targets(self, action):
        """Action (nu,) or (n, nu) in [-1, 1]-ish units -> clipped joint position targets.
        Works on numpy arrays; the torch twin lives in gpu.py and uses the same arrays."""
        return np.clip(self.default_q + self.action_scale * action, self.target_lo, self.target_hi)


def _motor(joint: str) -> tuple[float, float]:
    for frags, arm, torque in G1_MOTORS:
        if any(f in joint for f in frags):
            return arm, torque
    raise KeyError(f"no motor for joint {joint!r}")


def _real_g1_pd_gains(joint_name: str) -> tuple[float, float]:
    """Real Unitree G1 29-DOF SDK / HoST (RSS 2025) PD gains (exact real motor forcerange preserved!)."""
    if "knee" in joint_name:
        return 150.0, 4.0
    if "hip" in joint_name:
        return 100.0, 2.5
    if "ankle" in joint_name:
        return 40.0, 2.0
    if "waist" in joint_name:
        return 100.0, 3.0
    if "shoulder" in joint_name or "elbow" in joint_name:
        return 50.0, 1.5
    if "wrist_roll" in joint_name:
        return 40.0, 1.5
    return 20.0, 1.0  # wrist_pitch / wrist_yaw


def build(name: str = "g1", physics: Physics = Physics(), boxes: tuple[Box, ...] = (), add: tuple = (),
          floor: bool = True, spawn: tuple[float, float, float] | None = None, placeable: int = 0,
          real_g1_pd: bool = False) -> Robot:
    """boxes: static world. add: functions called with the MjSpec before compiling (loose items, tools...).
    spawn: where the robot's feet stand (x, y, ground height). placeable: blocks the robot can place during an
    episode (building.py), parked out of the way until then."""
    if name != "g1":
        raise ValueError(f"unknown robot {name!r}")
    path = ASSETS / "robots" / "g1_mjlab" / "g1.xml"
    spec = mujoco.MjSpec.from_file(str(path))

    o = spec.option
    o.timestep = physics.timestep
    o.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + physics.integrator.upper())
    o.cone = getattr(mujoco.mjtCone, "mjCONE_" + physics.cone.upper())
    o.impratio = physics.impratio
    o.iterations = physics.iterations
    o.ls_iterations = physics.ls_iterations
    o.tolerance = physics.tolerance
    o.ls_tolerance = 0.0 if physics.tolerance == 0.0 else o.ls_tolerance

    # which parts of the robot touch things: its collision shapes, with real friction only under the feet
    for g in spec.geoms:
        if not g.name.endswith("_collision"):
            g.contype, g.conaffinity = 0, 0
            continue
        foot = "_foot" in g.name
        if real_g1_pd:
            # Real rubber/composite 3D friction on ALL limbs (hands, elbows, knees, shins, torso, feet)!
            g.contype, g.conaffinity, g.condim, g.priority = 1, (1 | 4), 3, (1 if foot else 0)
            g.friction = [0.65, 0.005, 0.0001] if foot else [0.90, 0.005, 0.0001]
        else:
            g.contype, g.conaffinity, g.condim, g.priority = 1, 1, (3 if foot else 1), (1 if foot else 0)
            if "_hand" not in g.name:  # bars (contype 4) collide with everything of the robot but its hands; a rubber hand
                g.conaffinity = 1 | 4  # resting on a bar would hold the robot up without gripping (hands.py)
            if foot:
                g.friction = [0.6, 0.005, 0.0001]

    # motors: position servos with gains from the gearboxes' reflected inertia
    joints = [j for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    names = tuple(j.name for j in joints)
    kp, kd, scale = [], [], []
    for j in joints:
        arm, torque = _motor(j.name)
        if real_g1_pd:
            p, d = _real_g1_pd_gains(j.name)
            sc = 0.50
        else:
            p, d = arm * _W**2, 4.0 * arm * _W
            sc = 0.25 * torque / p
        j.armature = arm
        act = spec.add_actuator(name=j.name, target=j.name)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        gain, bias = np.zeros(10), np.zeros(10)
        gain[0], bias[1], bias[2] = p, -p, -d
        act.gainprm, act.biasprm = gain, bias
        act.forcelimited, act.forcerange = True, [-torque, torque]
        act.ctrllimited = False  # targets are clipped by us, in one place, identically everywhere
        kp.append(p), kd.append(d), scale.append(sc)
    kp, kd, scale = np.array(kp), np.array(kd), np.array(scale)

    world = spec.worldbody
    if floor:
        world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[1.0, 0.005, 0.0001],
                       priority=2, contype=9, conaffinity=9)
    for i, b in enumerate(boxes):
        g = world.add_geom(name=f"box{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(b.center), size=list(b.half),
                           friction=[b.friction, 0.005, 0.0001], rgba=list(b.rgba), priority=2,
                           contype=4 if b.bar else 9, conaffinity=0 if b.bar else 9)
        if b.solref is not None:
            g.solref = list(b.solref)
        if b.quat is not None:
            g.quat = list(b.quat)  # the ground decides the grip. MuJoCo takes the friction of the higher-priority
        #                             surface, or the larger of the two at equal priority; the feet have priority 1,
        #                             so the ground needs 2 or ice is as grippy as the foot on it
    # grip anchors: an invisible body per hand that the program moves; a gripping hand's palm is tied to it (hands.py)
    palm_in_wrist = [0.08, 0.0, 0.0]  # the palm site's place on the wrist body
    for side in ("left", "right"):
        world.add_body(name=f"{side}_grip", mocap=True, pos=[0.0, 0.0, -50.0])
        spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"{side}_wrist_yaw_link",
                          name2=f"{side}_grip", active=False, data=palm_in_wrist + [0.0] * 8, name=f"{side}_grip",
                          solref=[0.04, 1.0])  # a little softer than the default 0.02 s: it stretches rather than explodes
    for i in range(placeable):  # blocks to place: kinematic, so they stay where they are put and can be stood on
        b = world.add_body(name=f"placed{i}", mocap=True, pos=[3.0 * i, 0.0, -60.0])
        b.add_geom(name=f"placed{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_METRES / 2] * 3, friction=[1.0, 0.005, 0.0001],
                   rgba=[0.62, 0.45, 0.28, 1.0], priority=2)
    for fn in add:
        fn(spec)
    for k in list(spec.keys):
        spec.delete(k) if hasattr(spec, "delete") else k.delete()

    model = spec.compile()
    grip_eq = tuple(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{s}_grip") for s in ("left", "right"))
    grip_mocap = tuple(int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_grip")]) for s in ("left", "right"))
    for e in grip_eq:  # the palm point goes to the anchor's origin (the compiler would keep their offset at qpos0)
        if e >= 0:
            model.eq_data[e, 3:6] = 0.0
    jid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
    qadr, vadr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
    init_qpos = model.qpos0.copy()
    rootj = int(model.body_jntadr[model.body_rootid[model.jnt_bodyid[jid[0]]]])
    root = int(model.jnt_qposadr[rootj])
    init_qpos[root:root + 7] = (0, 0, 0.76, 1, 0, 0, 0)
    for n, adr in zip(names, qadr):
        for frag, angle in G1_STAND:
            if frag in n:
                init_qpos[adr] = angle
    # stand the pose on the ground: the lowest point of the soles at height 0
    probe = mujoco.MjData(model)
    probe.qpos[:] = init_qpos
    mujoco.mj_forward(model, probe)
    soles = [g for g in range(model.ngeom) if "_foot" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    init_qpos[root + 2] -= min(probe.geom_xpos[g, 2] - model.geom_size[g, 0] for g in soles)
    if spawn is not None:
        init_qpos[root:root + 2] = spawn[:2]
        init_qpos[root + 2] += spawn[2]
    lo, hi = model.jnt_range[jid, 0].copy(), model.jnt_range[jid, 1].copy()
    if real_g1_pd:
        # Allow PD target margin past joint stops so full real motor torque (+-25/50/88/139 Nm) is reachable!
        lo, hi = lo - 0.55, hi + 0.55
    return Robot(name=name, model=model, physics=physics, joint_names=names, default_q=init_qpos[qadr].copy(),
                 init_qpos=init_qpos, kp=kp, kd=kd, action_scale=scale, target_lo=lo, target_hi=hi, qadr=qadr, vadr=vadr,
                 grip_eq=grip_eq, grip_mocap=grip_mocap,
                 placed_mocap=tuple(int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"placed{i}")]) for i in range(placeable)))
