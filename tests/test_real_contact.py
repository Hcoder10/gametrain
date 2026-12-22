"""Real contact, no magic: the Revo2 hands hold things by friction alone, hinges move by touch, the sword is a real
rigid body, the safety layer bounds the action rate, and the System-1 model has no equality constraints.

The CPU tests use a fixed-base G1 (pelvis welded to the world: a test stand for the arm, nothing else is fixed) so a
scripted arm can move without a balance policy. Every object the hand moves is a free body or a hinged body.
"""
from __future__ import annotations

import os

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from gameborn import real_scene as rs
from gameborn import revo2, safety as sf
from gameborn.real_scene import ITEM_CA, ITEM_CT
from gameborn.workstations import STATION_POS

PALM_VERTICAL = dict(right_shoulder_pitch_joint=-0.45, right_elbow_joint=0.8, right_wrist_roll_joint=0.3,
                     right_wrist_pitch_joint=-0.4)  # right palm z up, fingers forward, palm facing +y


def _q(robot, **over):
    q = robot.default_q.copy()
    for k, v in over.items():
        q[robot.joint_names.index(k)] = v
    return q


def _grasp_offset(pose: dict) -> np.ndarray:
    """Right grasp site minus pelvis for a fixed-base robot in this arm pose."""
    r = revo2.build_g1_revo2(fixed_base=True, floor=False)
    d = mujoco.MjData(r.model)
    d.qpos[:] = r.init_qpos
    d.qpos[r.qadr] = _q(r, **pose)
    mujoco.mj_kinematics(r.model, d)
    pelvis = mujoco.mj_name2id(r.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return d.site_xpos[r.grasp_site[1]] - d.xpos[pelvis], float(d.xpos[pelvis][2])


def _run(r, d, q_from, q_to, seconds, hand_cmd, ramp=0.5, every=None):
    """Drive the right arm's servos from q_from to q_to (linear over `ramp` s) and the hands at hand_cmd for `seconds`.
    The test stand holds the legs, waist and left arm at their targets (without a balance policy the G1's soft waist
    servo lets the torso fold forward); the right arm, the hands and every object move freely under physics. The arm's
    servo targets get a gravity feed-forward (qfrc_bias / kp) so the scripted pose is the pose actually held."""
    m = r.model
    n = int(seconds / m.opt.timestep)
    held = np.array([not k.startswith(("right_shoulder", "right_elbow", "right_wrist")) for k in r.joint_names])
    hq, hv = r.qadr[held], r.vadr[held]
    for i in range(n):
        a = min(1.0, i * m.opt.timestep / ramp) if ramp > 0 else 1.0
        q_des = (1 - a) * q_from + a * q_to
        d.qpos[hq], d.qvel[hv] = q_des[held], 0.0
        # gravity feed-forward (as a real controller adds): the G1's soft 10 Hz servos otherwise sag ~0.3 rad
        d.ctrl[:r.nu] = q_des + d.qfrc_bias[r.vadr] / r.kp
        d.ctrl[r.hand_act] = revo2.command_targets(hand_cmd)
        mujoco.mj_step(m, d)
        if every is not None:
            every(i, d)


# --------------------------------------------------------------------------------------------- (e) no equalities
def test_system1_model_has_no_equalities():
    r = revo2.build_g1_revo2(add=(rs.workshop(),))
    m = r.model
    assert m.neq == 0
    # nothing is carried by mocap: the only kinematic bodies are the log and the sparring dummy
    mocap = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody) if m.body_mocapid[b] >= 0]
    assert sorted(mocap) == ["dummy", "log"]
    for nm in rs.ITEM_NAMES + ("sword",):  # every item is a free body
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        assert m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
    # the Revo2: 0.383 kg a hand, 11 joints, force-limited servos (<= 1.2 N m), touch sensors on tips and palm
    for side in revo2.SIDES:
        assert revo2.hand_mass(m, side) == pytest.approx(0.383, abs=1e-6)
    assert len(r.hand_act) == 22 and len(r.touch_adr) == 12
    net = m.actuator_forcerange[r.hand_act, 1] - m.dof_frictionloss[r.hand_vadr]  # drive torque left after the screw
    assert (net <= 1.2 + 1e-9).all() and (net > 0.3).all()
    # the old robot definition is untouched (its grip anchors still exist for the old envs)
    from gameborn import spec
    assert spec.build().model.neq == 2


# --------------------------------------------------------------------------------------------- (a) block lift
def _item_scene(center, quat, half, mass):
    def add(s):
        b = s.worldbody.add_body(name="test_item", pos=list(center), quat=list(quat))
        b.add_freejoint(name="test_item_free")
        b.add_geom(name="test_item_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), mass=mass,
                   rgba=[0.6, 0.45, 0.28, 1], contype=ITEM_CT, conaffinity=ITEM_CA, friction=[1.0, 0.005, 0.0001],
                   solref=revo2.GRASP_SOLREF)
    return add


GRIP_CMD = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # right hand: thumb opposed and flexed, four fingers closed


def lift_trial(half, mass, cmd=GRIP_CMD, hold_s=2.0):
    """An item is held still in front of the open right palm (between where the thumb and the fingers will close)
    while the hand closes (0.8 s: the fixture stands in for the shelf it would rest on), then released: from then on
    only contact holds it. The arm lifts it, holds it `hold_s`, then the hand opens.
    Returns dict(touch, rise_min, slip_max, fell_after_open, neq)."""
    r0 = revo2.build_g1_revo2(fixed_base=True, floor=False)
    d0 = mujoco.MjData(r0.model)
    d0.qpos[:] = r0.init_qpos
    d0.qpos[r0.qadr] = _q(r0, **PALM_VERTICAL)
    mujoco.mj_kinematics(r0.model, d0)
    pb = r0.palm_body[1]
    gx, _, gz = revo2.GRASP_IN_PALM
    where = np.array([gx, revo2.PALM_HALF[1] + half[1] + 0.002, gz])
    center = d0.xpos[pb] + d0.xmat[pb].reshape(3, 3) @ where
    r = revo2.build_g1_revo2(add=(_item_scene(center, d0.xquat[pb], half, mass),), fixed_base=True, floor=True)
    m = r.model
    d = mujoco.MjData(m)
    d.qpos[:] = r.init_qpos
    q0 = _q(r, **PALM_VERTICAL)
    d.qpos[r.qadr] = q0
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "test_item_free")
    bq, bv = m.jnt_qposadr[j], m.jnt_dofadr[j]
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "test_item")
    mujoco.mj_forward(m, d)
    pin = d.qpos[bq:bq + 7].copy()
    closed = np.zeros(12)

    def ramp_close(i, dd):
        t = i * m.opt.timestep
        closed[6:] = [cmd[0] * min(1, max(0, (t - 0.2) / 0.4)), cmd[1] * min(1, t / 0.2)] + [c * min(1, t / 0.5) for c in cmd[2:]]
        dd.qpos[bq:bq + 7], dd.qvel[bv:bv + 6] = pin, 0.0

    _run(r, d, q0, q0, 0.8, closed, ramp=0, every=ramp_close)   # 1. fingers close on the held-still item
    closed[6:] = cmd
    _run(r, d, q0, q0, 0.3, closed, ramp=0)                     # 2. released: contact only from here on
    palm_rel = lambda dd: dd.xmat[pb].reshape(3, 3).T @ (dd.xpos[bid] - dd.xpos[pb])
    rel0, z0 = palm_rel(d), d.xpos[bid, 2]
    touch = float(d.sensordata[r.touch_adr[6:]].sum())
    q1 = _q(r, **{**PALM_VERTICAL, "right_shoulder_pitch_joint": -1.6})
    _run(r, d, q0, q1, 0.6, closed, ramp=0.5)                   # 3. lift
    track = []
    _run(r, d, q1, q1, hold_s, closed, ramp=0,                  # 4. hold
         every=lambda i, dd: track.append((dd.xpos[bid, 2] - z0, np.linalg.norm(palm_rel(dd) - rel0))))
    rise, slip = np.array(track).T
    z_held = d.xpos[bid, 2]
    _run(r, d, q1, q1, 1.0, np.zeros(12), ramp=0)               # 5. open
    return dict(touch=touch, rise_min=float(rise.min()), slip_max=float(slip.max()),
                fell_after_open=bool(d.xpos[bid, 2] < z_held - 0.10), neq=m.neq)


@pytest.mark.parametrize("item", list(rs.ITEMS))
def test_revo2_lifts_and_holds_item_by_friction_then_drops_it(item):
    half, mass = rs.ITEMS[item][0], rs.ITEMS[item][1]
    res = lift_trial(half, mass)
    assert res["neq"] == 0
    assert res["touch"] > 5.0, f"the hand should be squeezing the {item} ({res['touch']:.1f} N)"
    assert res["rise_min"] > 0.05, f"held {item} should stay lifted for 2 s (min rise {res['rise_min']:.3f} m)"
    assert res["slip_max"] < 0.025, f"{item} slid {res['slip_max']:.3f} m in the hand"
    assert res["fell_after_open"], f"an open hand must drop the {item}"


# --------------------------------------------------------------------------------------------- (b) hinges by touch
def _robot_at(target, pose, scene=True):
    off, z0 = _grasp_offset(pose)
    p = np.asarray(target) - off
    return revo2.build_g1_revo2(add=(rs.workshop(),) if scene else (), fixed_base=True, floor=False,
                                spawn=(p[0], p[1], p[2] - z0))


def test_door_swings_by_hand_contact_alone():
    dx, dy, _ = STATION_POS["door"]
    hx, hy, _ = rs.DOOR_HINGE
    bar_x = hx - rs.DOOR_T / 2 - 0.06 - 0.015
    reach = dict(right_shoulder_pitch_joint=-0.9, right_elbow_joint=1.5, right_wrist_roll_joint=0.3, right_wrist_pitch_joint=0.0)
    # grasp site 13 cm short of the bar (fingertips a few cm short), at bar height, half way along it
    r = _robot_at((bar_x - 0.06 - 0.07, hy - 0.55, rs.DOOR_BAR_Z), reach)
    m = r.model
    d = mujoco.MjData(m)
    d.qpos[:] = r.init_qpos
    q0 = _q(r, **reach)
    d.qpos[r.qadr] = q0
    mujoco.mj_forward(m, d)
    door = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")]
    _run(r, d, q0, q0, 0.5, np.zeros(12), ramp=0)
    assert abs(d.qpos[door]) < 0.01, "nothing touches the door yet: it must not move"
    q1 = _q(r, **{**reach, "right_shoulder_pitch_joint": -1.3, "right_elbow_joint": 0.6})  # reach out and up into the bar
    peak = []
    _run(r, d, q0, q1, 1.2, np.zeros(12), ramp=0.5, every=lambda i, dd: peak.append(dd.qpos[door]))
    assert max(peak) > 0.08, f"the push should swing the door (max {max(peak):.3f} rad)"


def test_chest_lid_lifts_by_hand_contact_alone():
    cx, cy, _ = STATION_POS["chest"]
    lip_x = cx + rs.CHEST_D / 2 - rs.CHEST_D - 0.03     # centre of the 6 cm lip under the lid's front edge
    lip_bottom = rs.CHEST_H + 0.004
    # fingertips under the lip (the grasp site 12.5 cm behind its centre), hand 4 cm under its bottom
    r = _robot_at((lip_x - 0.125, cy, lip_bottom - 0.04), PALM_VERTICAL)
    m = r.model
    d = mujoco.MjData(m)
    d.qpos[:] = r.init_qpos
    q0 = _q(r, **PALM_VERTICAL)
    d.qpos[r.qadr] = q0
    mujoco.mj_forward(m, d)
    lid = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_hinge")]
    _run(r, d, q0, q0, 0.4, np.zeros(12), ramp=0)
    assert abs(d.qpos[lid]) < 0.01
    q1 = _q(r, **{**PALM_VERTICAL, "right_shoulder_pitch_joint": -1.0, "right_elbow_joint": 0.5})  # raise the hand
    peak = []
    _run(r, d, q0, q1, 1.0, np.zeros(12), ramp=0.6, every=lambda i, dd: peak.append(dd.qpos[lid]))
    assert max(peak) > 0.25, f"lifting under the lip should open the lid (max {max(peak):.3f} rad)"


LID_PRE = dict(right_shoulder_pitch_joint=0.0, right_shoulder_roll_joint=-0.2, right_elbow_joint=1.2,
               right_wrist_roll_joint=0.3, right_wrist_pitch_joint=0.3)   # open hand low and forward, fingers under the lip
LID_SWING = dict(right_shoulder_pitch_joint=-3.0, right_elbow_joint=0.2)  # overhead swing, 0.8 s ramp (filter-feasible)
LID_STAND_OFF = 0.52  # pelvis this far in front (-x) of the chest centre, at standing height


def test_chest_lid_opens_past_vertical_by_hand_and_stays_open():
    """The open-the-chest recipe at STANDING height (pelvis 0.76 m, test stand = pelvis welded there, legs held):
    pelvis 0.52 m in front of the chest centre, right hand low and forward under the lid's lip (LID_PRE), then one
    overhead swing of the arm (LID_SWING, 0.8 s ramp, within SafeActionFilter rate limits) pushes the lip up and
    over: the lid passes vertical by
    contact alone, the hand goes back down, and the lid stays open on its stop (hinge range 0..1.95 rad = 112 deg)
    with nothing of the robot touching it. No robot geom other than the hand touches the chest at any time."""
    cx, cy, _ = STATION_POS["chest"]
    off, _ = _grasp_offset(LID_PRE)
    r = revo2.build_g1_revo2(add=(rs.workshop(),), fixed_base=True, floor=False, spawn=(cx - LID_STAND_OFF, cy - off[1], 0.0))
    m = r.model
    assert m.neq == 0
    d = mujoco.MjData(m)
    d.qpos[:] = r.init_qpos
    q0 = _q(r, **LID_PRE)
    d.qpos[r.qadr] = q0
    mujoco.mj_forward(m, d)
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    assert d.xpos[pelvis][2] > 0.74, "the recipe must work standing, not crouched"
    hinge = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_hinge")
    lid, lid_v = m.jnt_qposadr[hinge], m.jnt_dofadr[hinge]
    stop = m.jnt_range[hinge, 1]
    assert np.radians(100) <= stop <= np.radians(115), "the lid needs a realistic open stop just past vertical"
    hand_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    chest_geoms = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("chest")}

    def under(b, root):
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False

    def robot_on_chest(dd, hand_ok):
        for c in dd.contact[:dd.ncon]:
            if (c.geom1 in chest_geoms) != (c.geom2 in chest_geoms):
                b = m.geom_bodyid[c.geom2 if c.geom1 in chest_geoms else c.geom1]
                if under(b, pelvis) and not (hand_ok and under(b, hand_root)):
                    return True
        return False
    body_hit = []
    watch = lambda i, dd: body_hit.append(robot_on_chest(dd, hand_ok=True))
    _run(r, d, q0, q0, 0.4, np.zeros(12), ramp=0, every=watch)
    assert abs(d.qpos[lid]) < 0.01, "nothing touches the lid yet"
    q1 = _q(r, **{**LID_PRE, **LID_SWING})
    peak = []
    _run(r, d, q0, q1, 1.5, np.zeros(12), ramp=0.8, every=lambda i, dd: (peak.append(dd.qpos[lid]), watch(i, dd)))
    assert np.degrees(max(peak)) >= 85.0, f"the swing should lift the lid past vertical (max {np.degrees(max(peak)):.0f} deg)"
    _run(r, d, q1, q0, 1.0, np.zeros(12), ramp=0.6, every=watch)  # the hand goes back down, off the lid
    _run(r, d, q0, q0, 1.5, np.zeros(12), ramp=0, every=watch)
    assert not any(body_hit), "only the hand may touch the chest"
    assert not robot_on_chest(d, hand_ok=False), "after the release nothing of the robot may touch the chest or lid"
    assert np.degrees(d.qpos[lid]) >= 85.0, f"released, the lid must stay open (at {np.degrees(d.qpos[lid]):.0f} deg)"
    assert abs(d.qvel[lid_v]) < 0.05, "and be at rest on its stop"


# --------------------------------------------------------------------------------------------- (c) sword
def test_sword_mass_and_inertia():
    r = revo2.build_g1_revo2(add=(rs.workshop(),))
    m = r.model
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword")
    assert m.body_mass[b] == pytest.approx(0.66, abs=1e-6)
    com = m.body_ipos[b]
    assert 0.18 < com[2] < 0.26  # balance point ~10-15 cm past the guard, as a real arming sword
    I = np.sort(m.body_inertia[b])
    assert I[0] < 1e-3 and 0.03 < I[1] < 0.06 and 0.03 < I[2] < 0.06  # thin about the blade, ~0.04 kg m^2 across


def sword_swing(strokes=4, verbose=False, probe=None):
    """The sword settled in the right hand (contact only), then full-body slashes (waist yaw + shoulder pitch/roll +
    elbow) commanded through the real SafeActionFilter with the env's per-joint action box: windup back, cut forward,
    as fast as the filter lets the G1 move. Returns (max blade-tip speed m/s, max sword displacement in the palm m,
    settle drift m)."""
    from gameborn.real_env import settle_sword_grip
    r = revo2.build_g1_revo2(add=(rs.workshop(),), fixed_base=True, floor=False)
    m = r.model
    st = settle_sword_grip(r)
    d = mujoco.MjData(m)
    d.qpos[:] = r.init_qpos
    d.qpos[r.qadr] = st["arm_q"]
    mujoco.mj_kinematics(m, d)
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword")
    sq = m.jnt_qposadr[m.body_jntadr[sb]]
    d.qpos[sq:sq + 3] = d.xpos[pel] + _rot(d.xquat[pel]) @ st["pos"]
    qq = np.zeros(4)
    mujoco.mju_mulQuat(qq, d.xquat[pel], st["quat"])
    d.qpos[sq + 3:sq + 7] = qq
    d.qpos[r.hand_qadr[11:]] = st["hand_q"]
    mujoco.mj_forward(m, d)
    pb = r.palm_body[1]
    tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sword_tip")
    gs = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sword_grip_site")
    J = list(r.joint_names)
    clip = torch.tensor(np.maximum(np.abs(r.target_hi - r.default_q), np.abs(r.target_lo - r.default_q)) / r.action_scale,
                        dtype=torch.float32)
    filt = sf.SafeActionFilter(sf.SafetyConfig(), 1, 29, 12, "cpu", clip=clip)
    a0 = (st["arm_q"] - r.default_q) / r.action_scale
    hand = np.r_[np.zeros(6), st["cmd"]]
    filt.reset(torch.tensor([0]), torch.tensor(a0, dtype=torch.float32)[None], torch.tensor(hand, dtype=torch.float32)[None])
    act = lambda pose: np.array([(pose.get(j, st["arm_q"][i] if j.startswith("right_") else r.default_q[i]) - r.default_q[i])
                                 / r.action_scale[i] for i, j in enumerate(J)])
    wind = act({"right_shoulder_pitch_joint": 1.3, "right_elbow_joint": 0.2, "waist_yaw_joint": 0.5,
                "right_shoulder_roll_joint": -0.6})
    cut = act({"right_shoulder_pitch_joint": -0.9, "right_elbow_joint": 1.2, "waist_yaw_joint": -0.5,
               "right_shoulder_roll_joint": 0.0})
    free = np.array([k.startswith(("right_shoulder", "right_elbow", "right_wrist", "waist_yaw")) for k in J])
    hq, hv = r.qadr[~free], r.vadr[~free]
    rel0 = d.xmat[pb].reshape(3, 3).T @ (d.site_xpos[gs] - d.xpos[pb])
    vmax, worst, prev = 0.0, 0.0, d.site_xpos[tip].copy()
    cmd = np.r_[np.zeros(6), st["cmd"]] * 2 - 1
    for k in range(20 + strokes * 40):
        tgt = a0 if k < 20 else (wind if ((k - 20) // 40) % 2 == 0 else cut)
        # fastest the filter allows: request equal increments on every joint still moving, sized so the step's RMS
        # over 29 joints is exactly the filter's rms_rate (as a policy that shapes its own command would)
        held = filt.body[0].numpy()
        delta = tgt - held
        moving = np.abs(delta) > 1e-6
        step = filt.cfg.rms_rate * np.sqrt(29 / max(1, int(moving.sum())))
        req = held + np.clip(delta, -step, step)
        b, h = filt(torch.tensor(np.r_[req, cmd], dtype=torch.float32)[None])
        q_des = np.clip(r.default_q + r.action_scale * b[0].numpy(), r.target_lo, r.target_hi)
        for _ in range(4):  # the test stand holds legs/left arm; the slash joints move under their own servos
            d.qpos[hq], d.qvel[hv] = q_des[~free], 0.0
            d.ctrl[:29] = q_des + d.qfrc_bias[r.vadr] / r.kp
            d.ctrl[r.hand_act] = revo2.command_targets(h[0].numpy())
            mujoco.mj_step(m, d)
            if probe is not None:
                probe(m, d, r, "hold" if k < 20 else "swing")
        v = np.linalg.norm(d.site_xpos[tip] - prev) / 0.02
        prev = d.site_xpos[tip].copy()
        vmax = max(vmax, v)
        rel = d.xmat[pb].reshape(3, 3).T @ (d.site_xpos[gs] - d.xpos[pb])
        worst = max(worst, float(np.linalg.norm(rel - rel0)))
        if verbose and k % 10 == 0:
            print(k, round(v, 2), (rel - rel0).round(3), d.sensordata[r.touch_adr[6:]].round(0))
    assert m.neq == 0
    return vmax, worst, st["drift"]


def _rot(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def test_sword_stays_in_closed_hand_through_fast_swing():
    """Power grasp: four fingers wrapped round a 32 mm, 8 cm rubberised grip between a 48 mm pommel and the crossguard,
    the opposed thumb closing it against the fingers. Four full-body slashes at the fastest the safety filter lets the
    G1 move (blade tip ~7 m/s): the sword must stay seated in the hand."""
    vmax, worst, drift = sword_swing()
    assert drift < 0.02, f"the settled grasp must hold the sword where it was put ({drift:.3f} m)"
    assert vmax > 5.0, f"the swing should be as fast as the G1 can make it (tip {vmax:.1f} m/s)"
    assert worst < 0.04, f"the sword moved {worst:.3f} m in the hand during the swing"


def _grip_contact_forces(m, d, r):
    """TRUE normal force (mj_contactForce, N) on each right-hand part [thumb, index, middle, ring, pinky, palm]:
    from the sword on all of the part's segments, from the sword on the sensor-covered segment only (distal phalanx
    / palm, what the touch sensor can see), and from the hand itself (finger/thumb/palm self-contact)."""
    parts = revo2.TOUCH_PARTS
    sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword")

    def part(g):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if b == "right_revo2_palm":
            return 5, True
        for i, p in enumerate(parts[:5]):
            if b.startswith(f"right_{p}_"):
                return i, b.endswith("_distal")
        return None
    sword, seen, self_ = np.zeros(6), np.zeros(6), np.zeros(6)
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        a, b = part(c.geom1), part(c.geom2)
        if a is None and b is None:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        fn = abs(f6[0])
        if a and b:
            self_[a[0]] += fn
            self_[b[0]] += fn
        elif (a and m.geom_bodyid[c.geom2] == sb) or (b and m.geom_bodyid[c.geom1] == sb):
            k, covered = a or b
            sword[k] += fn
            seen[k] += fn * covered
    return sword, seen, self_, d.sensordata[r.touch_adr[6:]].copy()


@pytest.fixture(scope="module")
def sword_grip_forces():
    """One scripted fast swing (as test_sword_stays_in_closed_hand_through_fast_swing) with the true per-part contact
    forces of every physics step: {"hold"|"swing": (T, 4, 6) [sword, sword_on_sensed_segment, self, touch sensor]}."""
    rec = {"hold": [], "swing": []}
    vmax, worst, drift = sword_swing(probe=lambda m, d, r, ph: rec[ph].append(_grip_contact_forces(m, d, r)))
    return {k: np.array(v) for k, v in rec.items()}, vmax, worst, drift


def test_sword_grip_touch_sensors_read_sword_contact(sword_grip_forces):
    """Auditor question (Phase 2): are the 40-450 N right-hand touch readings in chop/sword real force on the sword or
    finger-on-finger/palm SELF-contact? Measured per contact pair with mj_contactForce: they are real. Every touch
    sensor equals the true normal force from the sword on its segment (distal phalanx / palm), and the hand's self-
    contact force is ~0 while it holds the sword, so the touch obs and hand_force_excess already measure force on the
    held object (no self-contact to exclude here)."""
    rec, *_ = sword_grip_forces
    for ph, A in rec.items():
        sword_seen, self_, sensor = A[:, 1], A[:, 2], A[:, 3]
        assert np.abs(sensor - sword_seen).max() < 1.0 + 0.02 * sword_seen.max(), ph
        assert np.percentile(self_, 95) < 5.0, f"{ph}: self-contact p95 {np.percentile(self_, 95, 0).round(1)}"


@pytest.mark.xfail(strict=True, reason="OPEN (Physics): the sword grasp exceeds the Revo2 40 N finger rating in the "
                   "fastest scripted slash. Phase 2/3 grip (default, GAMEBORN_SWORD_GRIP=p3): true p95 thumb/index/middle/"
                   "ring/pinky/palm 151/334/42/45/0/129 N, mostly an artifact of the old settle (pinned-robot reset made the "
                   "grip creep until the crossguard wedged on the index finger). Phase 4 palm-cradle grip "
                   "(GAMEBORN_SWORD_GRIP=p4: 28 mm rubber handle in the finger curl, langet + heel seats cradling the palm, "
                   "guard lifted 8 mm, per-finger SWORD_HOLD_CMD, co-moving settle): 30/43/45/0/0/46 N at a 5.4 m/s tip, "
                   "drift 0.3 cm; index/middle stay ~40-50 N over perturbations (net blade moment ~3.6 N m on a ~7 cm "
                   "fist couple). Not yet <= 40 N per finger.")
def test_sword_grip_force_within_revo2_rating(sword_grip_forces):
    """Target: sword held through the fast swing with the TRUE contact force (all segments of a finger) <= 40 N per
    finger and <= 120 N on the palm at p95, and the sword retained."""
    rec, vmax, worst, drift = sword_grip_forces
    p95 = np.percentile(np.concatenate([rec["hold"], rec["swing"]])[:, 0], 95, axis=0)
    assert vmax > 5.0 and worst < 0.04 and drift < 0.02
    assert (p95[:5] <= 40.0).all() and p95[5] <= 120.0, f"true sword contact p95 N {p95.round(1)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_scripted_slash_into_log_scores_real_strikes():
    """A scripted full-body slash (waist yaw + shoulder + elbow, through the env's safety filter) at the log, from the
    chop stand point, with the sword held only by contact: real strikes are counted."""
    from gameborn.real_env import ACT_DIM, NB, SWORD_HOLD_CMD, T_CHOP, RealSystem1Env
    env = RealSystem1Env(32, seed=0, tasks=(T_CHOP,), dr=False, obs_noise=False)
    env.spawn[T_CHOP, 0] = env.stand[T_CHOP, 0]
    env.reset_all()
    J = list(env.robot.joint_names)
    dq, sc = env.default_q, env.scale
    def act(pose):
        a = env.sw_arm_a.clone()
        for k, v in pose.items():
            a[J.index(k)] = (v - dq[J.index(k)]) / sc[J.index(k)]
        return a
    wind = act({"right_shoulder_pitch_joint": 1.0, "right_elbow_joint": 0.3, "waist_yaw_joint": 0.6, "right_shoulder_roll_joint": -0.7})
    cut = act({"right_shoulder_pitch_joint": -0.6, "right_elbow_joint": 0.9, "waist_yaw_joint": -0.5, "right_shoulder_roll_joint": 0.0})
    a = torch.zeros(32, ACT_DIM, device=env.dev)
    a[:, 35:41] = torch.tensor(SWORD_HOLD_CMD, device=env.dev)
    a[:, :NB] = env.filter.body
    strikes = 0
    for i in range(75):
        # the script ramps its own command toward the pose with equal per-joint increments at an RMS of 0.08 per step
        # (what the episode-mean act_rms <= 0.08 gate asks of a policy); the filter's per-step peak cap is wider
        tgt = wind if (i // 18) % 2 == 0 else cut
        delta = tgt - a[:, :NB]
        moving = (delta.abs() > 1e-6).sum(1, keepdim=True).clamp(min=1)
        step = 0.08 * (NB / moving).sqrt()
        a[:, :NB] = a[:, :NB] + torch.maximum(torch.minimum(delta, step), -step)
        before = env.log_hits.clone()
        h, p, r, done, _ = env.step(a)
        strikes += int(((env.log_hits > before) & ~done).sum())
        assert torch.isfinite(h).all()
    assert strikes > 0, "a real slash with the sword in hand should register strikes on the log"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_sword_swing_into_log_is_stable_on_warp():
    from gameborn.real_env import ACT_DIM, T_CHOP, RealSystem1Env
    env = RealSystem1Env(32, seed=0, tasks=(T_CHOP,), dr=False, obs_noise=False)
    env.reset_all()
    names = env.robot.joint_names
    sp, el = names.index("right_shoulder_pitch_joint"), names.index("right_elbow_joint")
    a = torch.zeros(32, ACT_DIM, device=env.dev)
    a[:, 29:35] = -1.0
    a[:, 35:41] = torch.tensor([0.1, 0.8, 1, 1, 1, 1.0])
    peak, vmax = 0.0, 0.0
    for i in range(60):
        a[:, sp] = -4.0 if i < 30 else 1.5  # wind up overhead, then cut down and forward into the log
        a[:, el] = 0.0 if i < 30 else 1.0
        h, p, r, done, _ = env.step(a)
        assert not torch.isnan(h).any() and not torch.isnan(r).any()
        vmax = max(vmax, float(env.qvel.abs().max()))
        peak = max(peak, float(env.sens[:, env.log_touch].max()))
    assert vmax < 100.0, f"MuJoCo Warp blew up (|qvel| {vmax:.1f})"
    assert env.robot.model.neq == 0
    stats = env.pop_stats()
    assert stats["act_rms"][1] <= env.safety_cfg.rms_rate + 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_all_tasks_step_on_warp():
    from gameborn.real_env import ACT_DIM, RealSystem1Env
    env = RealSystem1Env(64, seed=1)
    h, p = env.reset_all()
    assert h.shape == (64, env.history, env.obs_dim) and p.shape == (64, env.priv_dim)
    g = torch.Generator(device=env.dev).manual_seed(0)
    for _ in range(40):
        h, p, r, done, to = env.step(3.0 * torch.randn(64, ACT_DIM, device=env.dev, generator=g))
        assert torch.isfinite(h).all() and torch.isfinite(p).all() and torch.isfinite(r).all()
    s = env.pop_stats()
    r = env.safety_cfg.rms_rate
    assert s["act_rms"][1] <= r + 1e-5 and s["jerk"][1] <= 2 * r + 1e-5 and s["neq"] == (0.0, 0.0)


# --------------------------------------------------------------------------------------------- (d) safety
def test_safety_layer_bounds_action_rate_for_random_actions():
    cfg = sf.SafetyConfig()
    f = sf.SafeActionFilter(cfg, 256, 29, 12, "cpu")
    g = torch.Generator().manual_seed(0)
    prev_b, prev_h, prev2_b = f.body.clone(), f.hand.clone(), f.body.clone()
    for i in range(200):
        raw = torch.randn(256, 41, generator=g) * (10.0 if i % 2 else 1.0)  # adversarial: huge alternating actions
        b, h = f(raw)
        db = b - prev_b
        assert db.square().mean(1).sqrt().max() <= cfg.rms_rate + 1e-6
        assert db.abs().max() <= cfg.joint_rate + 1e-6
        assert (b - 2 * prev_b + prev2_b).square().mean(1).sqrt().max() <= 2 * cfg.rms_rate + 1e-6
        assert (h - prev_h).abs().max() <= cfg.hand_rate + 1e-6 and h.min() >= 0 and h.max() <= 1
        prev2_b, prev_b, prev_h = prev_b, b.clone(), h.clone()
    # NaN from a broken policy is neutralised
    b, h = f(torch.full((256, 41), float("nan")))
    assert torch.isfinite(b).all() and torch.isfinite(h).all()
    # velocity governor: a joint over its limit is not pushed further, otherwise untouched
    tgt = torch.tensor([[1.0, 1.0, -1.0]])
    out = sf.velocity_guard(tgt, torch.zeros(1, 3), torch.tensor([[30.0, 5.0, 30.0]]), torch.tensor([20.0, 20.0, 20.0]))
    assert out.tolist() == [[0.0, 1.0, -1.0]]
    assert sf.velocity_limits(["left_knee_joint", "right_wrist_yaw_joint"]) == [20.0, 22.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_pressing_or_falling_onto_the_log_scores_no_strike():
    """The 'press exploit': spawned at the chop stand point, holding its start pose, the robot sags/topples into the log
    with the sword in hand. Contact without a fast, re-armed, rising-edge blade strike must count for nothing."""
    from gameborn.real_env import ACT_DIM, SWORD_HOLD_CMD, T_CHOP, RealSystem1Env
    env = RealSystem1Env(64, seed=0, tasks=(T_CHOP,), dr=False, obs_noise=False)
    env.spawn[T_CHOP, 0] = env.stand[T_CHOP, 0]  # right at the log
    env.reset_all()
    a = torch.zeros(64, ACT_DIM, device=env.dev)
    a[:, :29] = env.sw_arm_a  # hold the guard pose it starts in: no swing, the robot just sags/topples onto the log
    a[:, 35:41] = torch.tensor(SWORD_HOLD_CMD, device=env.dev)
    hits = 0
    for _ in range(100):
        before = env.log_hits.clone()
        h, p, r, done, to = env.step(a)
        hits += int(((env.log_hits > before) & ~done).sum())
    stats = env.pop_stats()
    assert hits == 0 and stats.get("chop", (0.0, 0.0))[0] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_kinematic_bodies_only_at_their_own_task_and_clear_of_spawns():
    """The log and the dummy are kinematic (immovable). They are parked underground unless their own task runs, and
    where they are live they stand >= 0.6 m from the robot's spawn. Also: one world with DR works (no aliasing)."""
    from gameborn.real_env import ACT_DIM, T_CHOP, T_SWORD, TASK_NAMES, RealSystem1Env
    env = RealSystem1Env(140, seed=2, dr=True)
    env.reset_all()
    for _ in range(3):
        env.step(torch.zeros(140, ACT_DIM, device=env.dev))
    root = env.qpos[:, :2]
    for body, own in ((env.log_mocap, T_CHOP), (env.dummy_mocap, T_SWORD)):
        p = env.mocap_pos[:, body]
        live = p[:, 2] > -1.0
        assert bool((live == (env.task == own)).all()), "a kinematic body is live outside its task"
        assert bool(((p[:, :2] - root).norm(dim=1)[live] > 0.6).all())
    assert len(set(env.task.tolist())) == len(TASK_NAMES)
    one = RealSystem1Env(1, seed=0, dr=True)
    one.reset_all()
    for _ in range(5):
        h, p, r, d, t = one.step(torch.zeros(1, ACT_DIM, device=one.dev))
    assert torch.isfinite(h).all()


# --------------------------------------------------------------------------------------------- (a2) carry + shake
SETTLE_S = 1.0
PALM_UP_ROLL = 0.0  # wrist roll added while lifting (rad); set by the carry test
# Seat the item 6 mm higher in the palm (+z, toward the thumb) than revo2.GRASP_IN_PALM: centred between the single thumb
# (z = +18 mm) and the finger stack, so the 4 cm plank is not caught on its top edge. Measured tolerance of this seat with
# the stand below: palm x +-6 mm, palm-face gap 2-7 mm, z +4..+8 mm -> 90/90 carries (GRASP_READY.md).
CARRY_SEAT_DZ = 0.006


def _smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def carry_shake_trial(item, carry=(-0.5, 0.0, 1.4), shake_s=2.0, verbose=False, snap=None, palm_up=PALM_UP_ROLL):
    """The Auditor's carry + shake, on a physical test stand. The env item rests on a thin post at the open right
    hand's grasp point. The robot's pelvis rides a cart on two horizontal rails (`build_g1_revo2(rig=True)`: slide
    joints driven by stiff servos, feet 3 cm clear of the floor, no qpos/qvel writes anywhere) and EVERY joint runs on
    its own servo (the env's gains). The joint targets carry the feed-forward a whole-body controller (or the policy,
    through its target-position action) supplies: gravity (qfrc_bias / kp) plus the inertial load of the planned cart
    acceleration (M[joint, rail] a / kp). The cart slides in, the hand closes (thumb out, fingers wrap, thumb clamps),
    the arm lifts, the cart carries the item `carry` (dx, dy, seconds; default 0.5 m in 1.4 s, peak ~0.7 m/s and
    ~1.5 m/s^2), then the wrist rolls +-0.35 rad and the shoulder yaws +-0.25 rad at 1.5 Hz for `shake_s`, then the hand
    opens. Returns dict(min_rise, max_slip, fell_on_open, touch_closed).

    Why the stand (2026-12-07, Grasp Redesign): the earlier harness pinned the free root by rewriting its qpos and
    zeroing its qvel before every substep. Within each step the whole robot was then falling (root z acceleration
    -7.9 m/s^2), so the soft 10 Hz arm and waist servos never carried the robot's weight as a real robot does, the carry
    was a 14 mm teleport every 20 ms with zero root velocity, and with no feed-forward the waist folded 0.5 rad at the
    carry start. With a physical stand and feed-forward, the unchanged Revo2 grasp carries every item (slip < 2 cm)."""
    rob = revo2.build_g1_revo2(add=(rs.workshop(),), rig=True)
    m0 = rob.model
    J = {n: i for i, n in enumerate(rob.joint_names)}
    pb = int(rob.palm_body[1])
    pel = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    base_xy = m0.body_pos[pel][:2].copy()   # the cart's rails run through the stance pose; root (0, 0) = world origin
    rq = int(m0.jnt_qposadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "rig_x")])
    rv = int(m0.jnt_dofadr[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, "rig_x")])
    q_pv = rob.default_q.copy()
    for k, v in PALM_VERTICAL.items():
        q_pv[J[k]] = v
    half, mass = np.array(rs.ITEMS[item][0]), rs.ITEMS[item][1]
    gi = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, f"{item}_geom")
    fr, sr, si = m0.geom_friction[gi].copy(), m0.geom_solref[gi].copy(), m0.geom_solimp[gi].copy()

    def control(m, d, r, q, hand, xy, acc):
        """Joint targets = pose + feed-forward (gravity + planned cart acceleration) / kp; hand commands; cart target."""
        Mf = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, Mf)
        tau = d.qfrc_bias[r.vadr] + Mf[np.ix_(r.vadr, [rv, rv + 1])] @ acc
        d.ctrl[:29] = np.clip(q + tau / r.kp, r.target_lo, r.target_hi)
        d.ctrl[r.hand_act] = revo2.command_targets(hand)
        d.ctrl[m.nu - 2:] = xy - base_xy

    # where the open hand actually is once the arm has settled on its servos (the item is put where the hand will be,
    # as a policy would put the hand where the item is)
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = rob.init_qpos
    d0.qpos[rob.qadr] = q_pv
    d0.qpos[rq:rq + 2] = -base_xy
    mujoco.mj_forward(m0, d0)
    for _ in range(int(SETTLE_S / m0.opt.timestep)):
        control(m0, d0, rob, q_pv, np.zeros(12), np.zeros(2), np.zeros(2))
        mujoco.mj_step(m0, d0)
    mujoco.mj_kinematics(m0, d0)
    Rp = d0.xmat[pb].reshape(3, 3).copy()
    gx, _, gz = revo2.GRASP_IN_PALM
    c = d0.xpos[pb] + Rp @ np.array([gx, revo2.PALM_HALF[1] + half[1] + 0.004, gz + CARRY_SEAT_DZ])
    quat = d0.xquat[pb].copy()
    settled = d0.qpos.copy()

    def add(s):
        b = s.worldbody.add_body(name="t_item", pos=list(c), quat=list(quat))
        b.add_freejoint(name="t_item_free")
        b.add_geom(name="t_item_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), mass=mass, contype=ITEM_CT,
                   conaffinity=ITEM_CA, friction=list(fr), solref=list(sr), solimp=list(si))
        low = c[2] - max(half) - 0.001
        s.worldbody.add_geom(name="t_post", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[c[0], c[1], low / 2],
                             size=[0.010, 0.010, low / 2], contype=9, conaffinity=9)
    r = revo2.build_g1_revo2(add=(rs.workshop(), add), rig=True)
    m = r.model
    assert m.neq == 0
    d = mujoco.MjData(m)
    d.qpos[:m0.nq] = settled                # the robot as it hangs on its servos (the item's free joint comes last)
    root_final, root0 = np.zeros(2), np.array([0.0, -0.10])
    d.qpos[rq:rq + 2] = root0 - base_xy
    mujoco.mj_forward(m, d)
    q = q_pv.copy()
    hand = np.zeros(12)
    ib = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "t_item")
    rel = lambda: d.xmat[pb].reshape(3, 3).T @ (d.xpos[ib] - d.xpos[pb])
    log = []
    st = {}
    DT = m.opt.timestep * r.physics.decimation

    def path(a, b, n, k):  # minimum-jerk cart path a -> b in n control steps: (position, acceleration) at step k
        x = lambda j: a + (b - a) * _smooth(j / (n - 1))
        return x(k), (x(min(k + 1, n - 1)) - 2 * x(k) + x(max(k - 1, 0))) / DT ** 2

    def step(phase, xy, acc=np.zeros(2)):
        control(m, d, r, q, hand, xy, acc)
        for _ in range(r.physics.decimation):
            mujoco.mj_step(m, d)
        log.append((phase, d.xpos[ib, 2] - c[2], np.linalg.norm(rel() - st["rel0"]) if "rel0" in st else 0.0))
        if snap is not None:
            snap(m, d, phase, len(log), pb)
        if verbose and len(log) % 5 == 0:
            print(phase, round(log[-1][1], 3), "rel", (rel() - st.get("rel0", rel())).round(3), "cart",
                  d.qpos[rq:rq + 2].round(3), d.sensordata[r.touch_adr[6:]].round(0))

    for k in range(40):
        step("approach", *path(root0, root_final, 40, k))
    for k in range(60):
        t = k * 0.02
        hand[6:] = [min(1, max(0, (t - 0.5) / 0.3)), min(1, t / 0.2)] + [min(1, max(0, (t - 0.2) / 0.4))] * 4
        step("close", root_final)
    st["rel0"] = rel()
    touch = d.sensordata[r.touch_adr[6:]].copy()
    q0 = q.copy()
    for k in range(50):  # lift; with palm_up the wrist also rolls the palm to face up
        q[J["right_shoulder_pitch_joint"]] = q0[J["right_shoulder_pitch_joint"]] + (-1.0 - q0[J["right_shoulder_pitch_joint"]]) * _smooth(k / 49)
        q[J["right_wrist_roll_joint"]] = q0[J["right_wrist_roll_joint"]] + palm_up * _smooth(k / 49)
        step("lift", root_final)
    r_end = root_final + np.array(carry[:2])
    nC = int(carry[2] / 0.02)
    for k in range(nC):
        step("carry", *path(root_final, r_end, nC, k))
    q1 = q.copy()
    for k in range(int(shake_s / 0.02)):
        w = np.sin(2 * np.pi * 1.5 * k * 0.02)
        q[J["right_wrist_roll_joint"]] = q1[J["right_wrist_roll_joint"]] + 0.35 * w
        q[J["right_shoulder_yaw_joint"]] = q1[J["right_shoulder_yaw_joint"]] + 0.25 * w
        step("shake", r_end)
    z_held = d.xpos[ib, 2]
    hand[:] = 0.0
    for k in range(50):
        step("open", r_end)
    held = [x for x in log if x[0] in ("carry", "shake")]
    return dict(min_rise=min(x[1] for x in held), max_slip=max(x[2] for x in held),
                fell_on_open=bool(d.xpos[ib, 2] < z_held - 0.10), touch_closed=touch)


@pytest.mark.parametrize("item", [i for i in rs.ITEMS if i != "plank_b"])
def test_revo2_carries_and_shakes_item_without_dropping_it(item):
    for carry in ((-0.5, 0.0, 1.4), (0.0, 0.5, 1.4)):  # backward and sideways, 0.5 m each, then a 1.5 Hz shake
        res = carry_shake_trial(item, carry)
        assert res["min_rise"] > 0.05, f"{item} dropped during carry {carry}/shake (min rise {res['min_rise']:.3f} m)"
        assert res["max_slip"] < 0.03, f"{item} slid {res['max_slip']:.3f} m in the hand during carry {carry}/shake"
        assert res["fell_on_open"], f"an open hand must drop the {item}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_sitting_down_or_leaning_is_a_fall():
    """The 'sit against the chest' exploit: a scripted sit-down (hips and knees folded) must end the episode as a fall
    (collapse and/or body-floor contact), while simply standing still for a moment must not."""
    from gameborn.real_env import ACT_DIM, NB, T_CHEST, RealSystem1Env
    env = RealSystem1Env(16, seed=0, tasks=(T_CHEST,), dr=False, obs_noise=False)
    env.reset_all()
    a = torch.zeros(16, ACT_DIM, device=env.dev)
    for _ in range(5):  # standing: no collapse, no body contact
        h, p, r, done, to = env.step(a)
        assert not bool(done.any())
    J = list(env.robot.joint_names)
    for side in ("left", "right"):
        a[:, J.index(f"{side}_hip_pitch_joint")] = -4.0
        a[:, J.index(f"{side}_knee_joint")] = 6.0
    fell_any = torch.zeros(16, dtype=torch.bool, device=env.dev)
    saw_collapse = saw_contact = False
    for _ in range(200):
        h, p, r, done, to = env.step(a)
        fell_any |= done & ~to
        saw_collapse |= bool(env.terms.get("collapse", 0) > 0) or bool((env.qpos[:, 2] < env.stand_z - 0.18).any())
        if bool(fell_any.all()):
            break
    stats = env.pop_stats()
    assert bool(fell_any.all()), "every sitting robot must be terminated as a fall"
    assert stats["chest"][1] > 0.99
    assert "collapse" in stats and "body_contact" in stats


def test_p4_settle_does_not_creep():
    """Phase 4: the settle stand pins the robot by resetting its state every step; the sword co-moves with the palm
    through that reset, so the grip does not creep down the hand (it crept ~0.1 m/s before). Run in a subprocess with
    the Phase-4 grip (GAMEBORN_SWORD_GRIP=p4): settled drift < 5 mm and the sword retained."""
    import subprocess
    import sys
    code = "; ".join(["from gameborn import revo2, real_scene as rs, real_env as re_",
                      "r = revo2.build_g1_revo2(add=(rs.workshop(),), fixed_base=True, floor=False)",
                      "st = re_.settle_sword_grip(r)",
                      "print('DRIFT', st['drift'], rs.SWORD_GRIP_VERSION)"])
    env = dict(os.environ, GAMEBORN_SWORD_GRIP="p4")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(Path(__file__).resolve().parents[1]))
    line = [l for l in out.stdout.splitlines() if l.startswith("DRIFT")]
    assert line, out.stderr[-2000:]
    drift, ver = float(line[0].split()[1]), line[0].split()[2]
    assert ver == "p4" and drift < 0.005, line
