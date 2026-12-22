"""BrainCo Revo2 Touch hands on the G1, built procedurally with MjSpec, held on by nothing but contact.

Each hand hangs off `{side}_wrist_yaw_link` in place of the G1's rubber mitten:

* a palm (90 x 76 x 32 mm box, the wrist adapter and the six linear actuators live in it),
* four fingers (index, middle, ring, pinky) of two phalanges each, MCP and PIP hinges,
* a thumb with a rotation hinge (swings it from beside the palm to in front of it) and two flexion hinges.

Real-ish numbers (BrainCo publishes ~383 g, 6 active DoF, 11 joints, 160 x 76 x 32 mm and fingertip forces in the
10-20 N range for the Revo2): the hand here weighs `HAND_MASS` and its servos are force-limited so a fingertip pushes
`~10-15 N` at most (see `JOINTS`). The six commands per hand are [thumb_flex, thumb_rot, index, middle, ring, pinky],
each 0 (open) .. 1 (closed). Phalanges of one finger are coupled WITHOUT any equality constraint: every hinge has its
own force-limited position servo, and one command drives all servos of its finger (`command_targets`). When the
proximal phalanx is stopped by an object the distal one keeps curling, as an underactuated hand does.

Contact: palm and phalanges are capsules/boxes with condim 4 (torsional friction) and friction 1.1. The hands collide
with the world, with loose items and with each other's thumb-vs-finger only (not finger-vs-finger, not with the robot's
own arm). Touch sensors (MuJoCo `touch`, supported by MuJoCo Warp) sit on every distal phalanx and on the palm:
`TOUCH_NAMES`, newtons of normal force.

`build_g1_revo2()` builds the robot through `spec.build` (so the Rule Zero physics, gains and stance are not
restated anywhere) and then removes the two grip-anchor CONNECT equalities that `spec.build` always adds: the model
it returns has `model.neq == 0`.
"""
from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from . import spec as gspec

SIDES = ("left", "right")
FINGERS = ("index", "middle", "ring", "pinky")
CMD_NAMES = ("thumb_flex", "thumb_rot", "index", "middle", "ring", "pinky")  # per hand, 0 open .. 1 closed
TOUCH_PARTS = ("thumb", "index", "middle", "ring", "pinky", "palm")
TOUCH_NAMES = tuple(f"{s}_{p}_touch" for s in SIDES for p in TOUCH_PARTS)  # 12 sensors, left then right
HAND_MASS = 0.383

# Collision bits (contype/conaffinity). spec.build uses 1 = robot body, 4 = bars, 9 = static world.
BIT_ROBOT, BIT_HAND, BIT_BAR, BIT_WORLD, BIT_ITEM, BIT_THUMB, BIT_FINGER = 1, 2, 4, 8, 16, 32, 64
HAND_FRICTION = [1.1, 0.005, 0.0001]
# Contact stiffness of hand, items and sword: 10 ms (2 physics steps, the stiffest MuJoCo allows at dt = 5 ms). With the
# default 20 ms a squeezing finger sinks ~6 mm into a 32 mm sword grip and the grip is pried out of the hand.
GRASP_SOLREF = [0.01, 1.0]

# Palm frame = wrist_yaw_link frame shifted to the wrist flange: +x along the fingers, +z toward the thumb,
# palm normal along n*y with n = -1 (left) / +1 (right), i.e. both palms face the body's midline in the stance.
PALM_ORIGIN = 0.045  # flange on wrist_yaw_link (+x), where the G1's rubber hand began
PALM_HALF = (0.045, 0.016, 0.038)
FINGER_R, THUMB_R = 0.0080, 0.0090
# finger: (z on the palm, proximal length, distal length incl. the rounded tip)
FINGER_GEOM = {"index": (0.0265, 0.044, 0.034), "middle": (0.0088, 0.047, 0.036),
               "ring": (-0.0088, 0.044, 0.034), "pinky": (-0.0265, 0.037, 0.029)}
THUMB_BASE = (0.004, 0.010, 0.018)  # rotation hinge, palm frame (y multiplied by n): wrist end, index side
THUMB_LEN = (0.034, 0.032, 0.028)
# where a held object's centre sits (palm frame, y times n): between the opposed thumb (x ~ 0.01) and the curled
# fingers (x ~ 0.085), in front of the palm face
GRASP_IN_PALM = (0.048, 0.046, 0.008)   # metacarpal, proximal, distal (along the thumb body's +z)
# masses (kg): palm carries the actuators; total == HAND_MASS
M_PROX, M_DIST, M_THUMB = 0.014, 0.010, (0.012, 0.012, 0.008)
M_PALM = HAND_MASS - 4 * (M_PROX + M_DIST) - sum(M_THUMB)

# joint -> (command index, closed angle rad, kp N m/rad, kd N m s/rad, torque limit N m, armature kg m^2)
# Torque limits give ~10-20 N at a fingertip (MCP: 0.9 N m / 0.05-0.08 m; PIP: 0.42 N m / 0.03 m; thumb 1.2 N m / 0.06 m).
# Revo2 fingers are driven through lead screws/worms: they are hard to backdrive, so the servos are stiff (kp 5-8 N m/rad)
# and the reflected rotor inertia (armature) is large; the TORQUE LIMITS (what the motors can push) stay realistic.
JOINTS: dict[str, tuple[int, float, float, float, float, float]] = {}
for _f in FINGERS:
    JOINTS[f"{_f}_mcp"] = (CMD_NAMES.index(_f), 1.75, 8.0, 0.25, 0.90 + 0.70, 2e-3)
    JOINTS[f"{_f}_pip"] = (CMD_NAMES.index(_f), 1.90, 5.0, 0.15, 0.42 + 0.33, 1.2e-3)
JOINTS["thumb_rot"] = (1, 1.57, 8.0, 0.25, 1.20 + 0.80, 2e-3)   # 1 = thumb standing out of the palm, facing the fingers
JOINTS["thumb_mcp"] = (0, 1.30, 8.0, 0.25, 1.20 + 0.80, 2e-3)   # thumb_flex: toward the fingers
JOINTS["thumb_ip"] = (0, 0.80, 5.0, 0.15, 0.50 + 0.40, 1.2e-3)
# Self-locking drive: the lead screw's friction, as joint dry friction (N m). The motor limit above is the net drive
# torque (0.9 / 0.42 / 1.2 / 1.2 / 0.5 N m, i.e. 10-20 N at a fingertip) PLUS this friction, so a finger closes with the
# rated force, but an external load must beat motor + friction (~2.5x the rating) to push it open, as on the real hand.
DRIVE_FRICTION = {"mcp": 0.70, "pip": 0.33, "thumb_rot": 0.80, "thumb_mcp": 0.80, "thumb_ip": 0.40}
JOINT_ORDER = tuple(JOINTS)  # per hand; the model's hand actuators are left JOINT_ORDER then right JOINT_ORDER


def _n(side: str) -> float:
    return -1.0 if side == "left" else 1.0


def _cap(body, name, a, b, r, mass, rgba, ct, ca, condim=4):
    return body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=list(a) + list(b), size=[r, 0, 0],
                         mass=mass, rgba=rgba, contype=ct, conaffinity=ca, condim=condim, friction=HAND_FRICTION,
                         solref=GRASP_SOLREF, group=1)


def _servo(spec, jname, kp, kd, tau):
    act = spec.add_actuator(name=jname, target=jname)
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    gain, bias = np.zeros(10), np.zeros(10)
    gain[0], bias[1], bias[2] = kp, -kp, -kd
    act.gainprm, act.biasprm = gain, bias
    act.forcelimited, act.forcerange = True, [-tau, tau]
    act.ctrllimited = False


def _strip_rubber_hand(spec, side):
    """The G1's rubber mitten (visual mesh + collision capsule) goes; the wrist link keeps its own mass only."""
    wrist = spec.body(f"{side}_wrist_yaw_link")
    for g in list(wrist.geoms):
        if g.name == f"{side}_hand_collision" or (g.type == mujoco.mjtGeom.mjGEOM_MESH and "rubber" in g.meshname):
            spec.delete(g)
    # The link's inertial included the rubber hand (0.255 kg, CoM 71 mm out). The bare yaw link + flange is about
    # 0.08 kg close to the joint; the Revo2 adds its own 0.383 kg below.
    wrist.mass = 0.08
    wrist.ipos = [0.02, 0.0, 0.0]
    wrist.iquat = [1.0, 0.0, 0.0, 0.0]
    wrist.inertia = [3e-5, 3e-5, 3e-5]


def add_revo2(spec: mujoco.MjSpec) -> None:
    """An `add` for spec.build: both Revo2 hands, their servos and touch sensors."""
    for side in SIDES:
        n = _n(side)
        _strip_rubber_hand(spec, side)
        wrist = spec.body(f"{side}_wrist_yaw_link")
        palm = wrist.add_body(name=f"{side}_revo2_palm", pos=[PALM_ORIGIN, 0.0, 0.0])
        hx, hy, hz = PALM_HALF
        dark, grey, pad = [0.16, 0.17, 0.19, 1.0], [0.55, 0.57, 0.60, 1.0], [0.12, 0.55, 0.75, 1.0]
        palm.add_geom(name=f"{side}_palm_geom", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hx, 0.0, 0.0], size=[hx, hy, hz],
                      mass=M_PALM, rgba=dark, contype=BIT_HAND, conaffinity=BIT_WORLD | BIT_ITEM | BIT_THUMB | BIT_FINGER,
                      condim=4, friction=HAND_FRICTION, solref=GRASP_SOLREF, group=1)
        palm.add_geom(name=f"{side}_palm_pad", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hx + 0.004, n * (hy + 0.0005), 0.0],
                      size=[hx - 0.008, 0.0005, hz - 0.006], rgba=pad, contype=0, conaffinity=0, density=0, group=1)
        palm.add_site(name=f"{side}_palm_touch_zone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hx, 0.0, 0.0],
                      size=[hx + 0.004, hy + 0.004, hz + 0.004], rgba=[0, 0, 0, 0])
        # grasp centre: where a held object sits, in front of the palm at the proximal phalanges
        palm.add_site(name=f"{side}_grasp", pos=[GRASP_IN_PALM[0], n * GRASP_IN_PALM[1], GRASP_IN_PALM[2]], size=[0.008],
                      rgba=[1, 0.3, 0.2, 0.5])
        axis = [0.0, 0.0, n]  # flexion: +x curls toward the palm normal n*y
        fct, fca = BIT_HAND | BIT_FINGER, BIT_WORLD | BIT_ITEM | BIT_THUMB
        for f in FINGERS:
            z, lp, ld = FINGER_GEOM[f]
            prox = palm.add_body(name=f"{side}_{f}_proximal", pos=[2 * hx, n * 0.004, z])
            prox.add_joint(name=f"{side}_{f}_mcp", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
                           range=[-0.05, JOINTS[f"{f}_mcp"][1]], armature=JOINTS[f"{f}_mcp"][5], damping=0.01, frictionloss=DRIVE_FRICTION["mcp"])
            _cap(prox, f"{side}_{f}_prox_geom", [0, 0, 0], [lp, 0, 0], FINGER_R, M_PROX, grey, fct, fca)
            dist = prox.add_body(name=f"{side}_{f}_distal", pos=[lp, 0.0, 0.0])
            dist.add_joint(name=f"{side}_{f}_pip", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
                           range=[-0.05, JOINTS[f"{f}_pip"][1]], armature=JOINTS[f"{f}_pip"][5], damping=0.01, frictionloss=DRIVE_FRICTION["pip"])
            _cap(dist, f"{side}_{f}_dist_geom", [0, 0, 0], [ld - FINGER_R, 0, 0], FINGER_R * 0.95, M_DIST, grey, fct, fca)
            dist.add_geom(name=f"{side}_{f}_tip_pad", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[ld - FINGER_R, n * 0.002, 0],
                          size=[FINGER_R * 0.8, 0, 0], rgba=pad, contype=0, conaffinity=0, density=0, group=1)
            dist.add_site(name=f"{side}_{f}_touch_zone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[ld / 2, 0, 0],
                          size=[ld / 2 + 0.004, FINGER_R + 0.004, FINGER_R + 0.004], rgba=[0, 0, 0, 0])
            dist.add_site(name=f"{side}_{f}_tip", pos=[ld - FINGER_R, 0, 0], size=[0.004], rgba=[0.2, 0.9, 1, 0.5])
        # thumb: an opposition thumb. Its base sits at the wrist end of the palm on the index side. thumb_rot swings it
        # about the palm's long axis from lying beside the palm (pointing +z) to standing out of the palm face (n*y);
        # thumb_flex then swings it toward the fingers (+x), so the thumb pad faces the finger pads across the object.
        tct, tca = BIT_HAND | BIT_THUMB, BIT_WORLD | BIT_ITEM | BIT_FINGER
        bx, by, bz = THUMB_BASE
        lm, lp, ld = THUMB_LEN
        rot = palm.add_body(name=f"{side}_thumb_base", pos=[bx, n * by, bz])
        rot.add_joint(name=f"{side}_thumb_rot", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-n, 0.0, 0.0],
                      range=[-0.05, JOINTS["thumb_rot"][1]], armature=JOINTS["thumb_rot"][5], damping=0.01, frictionloss=DRIVE_FRICTION["thumb_rot"])
        _cap(rot, f"{side}_thumb_meta_geom", [0, 0, 0], [0, 0, lm], THUMB_R, M_THUMB[0], grey, tct, tca)
        prox = rot.add_body(name=f"{side}_thumb_proximal", pos=[0, 0, lm])
        prox.add_joint(name=f"{side}_thumb_mcp", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                       range=[-0.05, JOINTS["thumb_mcp"][1]], armature=JOINTS["thumb_mcp"][5], damping=0.01, frictionloss=DRIVE_FRICTION["thumb_mcp"])
        _cap(prox, f"{side}_thumb_prox_geom", [0, 0, 0], [0, 0, lp], THUMB_R, M_THUMB[1], grey, tct, tca)
        dist = prox.add_body(name=f"{side}_thumb_distal", pos=[0, 0, lp])
        dist.add_joint(name=f"{side}_thumb_ip", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                       range=[-0.05, JOINTS["thumb_ip"][1]], armature=JOINTS["thumb_ip"][5], damping=0.01, frictionloss=DRIVE_FRICTION["thumb_ip"])
        _cap(dist, f"{side}_thumb_dist_geom", [0, 0, 0], [0, 0, ld - THUMB_R], THUMB_R * 0.95, M_THUMB[2], grey, tct, tca)
        dist.add_geom(name=f"{side}_thumb_tip_pad", type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0.002, 0, ld - THUMB_R],
                      size=[THUMB_R * 0.8, 0, 0], rgba=pad, contype=0, conaffinity=0, density=0, group=1)
        prox.add_site(name=f"{side}_thumb_touch_zone_p", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, lp / 2],
                      size=[THUMB_R + 0.005, THUMB_R + 0.005, lp / 2 + 0.005], rgba=[0, 0, 0, 0])
        dist.add_site(name=f"{side}_thumb_touch_zone", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, ld / 2],
                      size=[THUMB_R + 0.006, THUMB_R + 0.006, ld / 2 + 0.006], rgba=[0, 0, 0, 0])
        dist.add_site(name=f"{side}_thumb_tip", pos=[0, 0, ld - THUMB_R], size=[0.004], rgba=[0.2, 0.9, 1, 0.5])
    for side in SIDES:  # actuators after all bodies: left JOINT_ORDER, then right JOINT_ORDER
        for j in JOINT_ORDER:
            _, _, kp, kd, tau, _ = JOINTS[j]
            _servo(spec, f"{side}_{j}", kp, kd, tau)
    for side in SIDES:
        for p in TOUCH_PARTS:
            spec.add_sensor(name=f"{side}_{p}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_{p}_touch_zone")


def command_matrix() -> np.ndarray:
    """(22, 12) matrix: hand joint targets = command_matrix() @ commands, commands 0 (open) .. 1 (closed),
    ordered [left thumb_flex, thumb_rot, index, middle, ring, pinky, right ...]; joints in actuator order."""
    M = np.zeros((2 * len(JOINT_ORDER), 2 * len(CMD_NAMES)))
    for h in range(2):
        for i, j in enumerate(JOINT_ORDER):
            c, closed = JOINTS[j][0], JOINTS[j][1]
            M[h * len(JOINT_ORDER) + i, h * len(CMD_NAMES) + c] = closed
    return M


# Closing order inside one finger (as the Revo2's linkage does): the distal joint starts to curl only once the command
# is past ONSET, so the proximal phalanx reaches the object first and the finger WRAPS it (instead of the fingertip
# hooking the near corner and holding the object out of the palm).
ONSET = {"pip": 0.35, "thumb_ip": 0.35}


def command_onsets() -> np.ndarray:
    """(22,) onset of each hand joint's command, actuator order."""
    o = [ONSET.get("pip" if j.endswith("_pip") else j, 0.0) for j in JOINT_ORDER]
    return np.array(o + o)


def command_targets(cmd: np.ndarray) -> np.ndarray:
    """Hand commands (..., 12) in 0..1 -> servo targets (..., 22) rad: closed angle * clip((c - onset) / (1 - onset)).
    numpy; real_env.RealSystem1Env._hand_targets is the torch twin."""
    c = np.clip(cmd, 0.0, 1.0) @ (command_matrix() > 0).T.astype(float)  # each joint's command
    on = command_onsets()
    return command_matrix().sum(1) * np.clip((c - on) / (1.0 - on), 0.0, 1.0)


@dataclasses.dataclass(frozen=True)
class Revo2Robot:
    """A `spec.Robot` (the 29 G1 joints, unchanged) plus the hands' indices into the compiled model."""
    robot: gspec.Robot
    hand_act: np.ndarray    # (22,) actuator ids of the hand servos (== ctrl columns), left then right
    hand_qadr: np.ndarray   # (22,) qpos addresses of the hand joints
    hand_vadr: np.ndarray   # (22,) dof addresses
    touch_adr: np.ndarray   # (12,) sensordata addresses of TOUCH_NAMES
    grasp_site: np.ndarray  # (2,) site ids of {left,right}_grasp
    palm_body: np.ndarray   # (2,) body ids of {left,right}_revo2_palm
    tip_site: np.ndarray    # (2, 5) fingertip site ids, thumb..pinky

    @property
    def model(self) -> mujoco.MjModel:
        return self.robot.model

    def __getattr__(self, k):  # behave like the Robot for everything else (nu, default_q, init_qpos, ...)
        return getattr(self.robot, k)


def _remap(old: mujoco.MjModel, new: mujoco.MjModel, qpos_old: np.ndarray) -> np.ndarray:
    q = new.qpos0.copy()
    for j in range(new.njnt):
        name = mujoco.mj_id2name(new, mujoco.mjtObj.mjOBJ_JOINT, j)
        jo = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_JOINT, name)
        width = {0: 7, 1: 4}.get(int(new.jnt_type[j]), 1)
        q[new.jnt_qposadr[j]:new.jnt_qposadr[j] + width] = qpos_old[old.jnt_qposadr[jo]:old.jnt_qposadr[jo] + width]
    return q


# The real-contact robot's physics: the Rule Zero settings (spec.Physics) with an elliptic friction cone and
# impratio 5 (20 holds too but costs ~1.8x the GPU time; 5 is the cheapest setting that keeps every grasp test).
# With the pyramidal cone / impratio 1 that suits feet on the ground, a squeezed item creeps out of the
# hand at ~2 cm/s whatever the grip force (MuJoCo's soft friction); with these it holds (tests/test_real_contact.py,
# 12/12 items held 2 s with 11-17 N per fingertip). One definition, used by CPU MuJoCo and MuJoCo Warp alike.
REAL_CONTACT_PHYSICS = gspec.Physics(cone="elliptic", impratio=5.0)


def build_g1_revo2(add: tuple = (), boxes: tuple = (), spawn=None, physics: gspec.Physics = REAL_CONTACT_PHYSICS,
                   floor: bool = True, fixed_base: bool = False, rig: bool = False, rig_lift: float = 0.03, real_g1_pd: bool = False) -> Revo2Robot:
    """The G1 with two Revo2 hands, no equality constraints. `add`: further spec hooks (scenes, items), run after the
    hands. fixed_base: weld the pelvis to the world at its stance pose (unit tests / hand-only demos only).
    rig: TEST STAND ONLY. The pelvis rides a cart on two horizontal rails (slide joints `rig_x`, `rig_y`, 60 kg cart,
    driven by stiff position servos `rig_x`/`rig_y` appended after the hand servos) `rig_lift` above its stance height
    (feet just clear of the floor, so they do not drag) at its stance attitude:
    gravity and the inertia of a carried load act on the robot as they would on a WBC-held robot, without any qpos
    writes. Not an equality: `neq` stays 0."""
    held = {}

    def hands(s):
        held["spec"] = s
        add_revo2(s)

    base = gspec.build("g1", physics=physics, boxes=boxes, add=(hands,) + tuple(add), floor=floor, spawn=spawn, real_g1_pd=real_g1_pd)
    s = held["spec"]
    # spec.build always adds the old magic-grip anchors (two mocap bodies + two CONNECT equalities). Not here.
    for eq in list(s.equalities):
        s.delete(eq)
    for side in SIDES:
        b = s.body(f"{side}_grip")
        if b is not None:
            s.delete(b)
    qpos_old = base.init_qpos
    if rig:
        pelvis = s.body("pelvis")
        for j in list(pelvis.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                s.delete(j)
        pelvis.pos = list(qpos_old[0:3] + np.array([0.0, 0.0, rig_lift]))
        pelvis.quat = list(qpos_old[3:7])
        for ax, nm in (([1, 0, 0], "rig_x"), ([0, 1, 0], "rig_y")):
            pelvis.add_joint(name=nm, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, armature=60.0)
            a = s.add_actuator(name=nm, target=nm)
            a.trntype = mujoco.mjtTrn.mjTRN_JOINT
            a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
            g, b = np.zeros(10), np.zeros(10)
            g[0], b[1], b[2] = 4e5, -4e5, -1.2e4
            a.gainprm, a.biasprm = g, b
    if fixed_base:
        pelvis = s.body("pelvis")
        for j in list(pelvis.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                s.delete(j)
        pelvis.pos = list(qpos_old[0:3])
        pelvis.quat = list(qpos_old[3:7])
    model = s.compile()
    assert model.neq == 0, "the Revo2 robot must have no equality constraints"
    init_qpos = _remap(base.model, model, qpos_old)
    jid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in base.joint_names])
    robot = dataclasses.replace(base, model=model, init_qpos=init_qpos, qadr=model.jnt_qposadr[jid].copy(),
                                vadr=model.jnt_dofadr[jid].copy(), grip_eq=(), grip_mocap=(), placed_mocap=())
    hj = [f"{side}_{j}" for side in SIDES for j in JOINT_ORDER]
    hjid = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, nm) for nm in hj])
    hact = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, nm) for nm in hj])
    assert (hact == np.arange(robot.nu, robot.nu + len(hj))).all(), "hand servos must follow the 29 body motors"
    tid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, nm) for nm in TOUCH_NAMES]
    sid = lambda nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, nm)
    return Revo2Robot(
        robot=robot, hand_act=hact, hand_qadr=model.jnt_qposadr[hjid].copy(), hand_vadr=model.jnt_dofadr[hjid].copy(),
        touch_adr=model.sensor_adr[tid].copy(),
        grasp_site=np.array([sid(f"{s}_grasp") for s in SIDES]),
        palm_body=np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_revo2_palm") for s in SIDES]),
        tip_site=np.array([[sid(f"{s}_{p}_tip") for p in ("thumb",) + FINGERS] for s in SIDES]))


def hand_mass(model: mujoco.MjModel, side: str) -> float:
    """Mass of one hand: the palm body's subtree."""
    return float(model.body_subtreemass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_revo2_palm")])
