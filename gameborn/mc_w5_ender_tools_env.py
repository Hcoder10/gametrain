"""Week 5 — Beat-Minecraft / Ender-Dragon Real-Tool Human-AMP Environment (`real_g1_pd=True`, `model.neq == 0`).

Four essential Nether -> Stronghold -> Ender-Dragon skills in ONE batched GPU MuJoCo-Warp environment
with strict sim-to-real physics (`model.neq == 0`, zero weld constraints, zero root assist, `real_g1_pd=True`):
  0. `bucket_pour`    — Real free-body iron_bucket (0.52 kg, Phase-4 Revo2 grip) -> squat & dip into glowing
                        water pool -> lift level -> reach over lava basin & tilt wrist to pour & cast real obsidian!
  1. `bow_shoot`      — Real free-body wooden_bow (0.42 kg, settled in LEFT Revo2 hand, neq=0) + right-hand
                        string draw & release -> launches real free-body arrow (`mjJNT_FREE`) ballistically
                        into an elevated glowing End Crystal atop an Obsidian Pillar!
  2. `pearl_throw`    — Real free-body glowing ender_pearl (0.14 kg, `mjJNT_FREE`, neq=0) cradled in bare right
                        Revo2 fingers -> athletic overhand wind-up & finger-open throw -> real ballistic flight
                        into a randomized distant Stronghold/End target ring!
  3. `hostile_combat` — Real free-body iron_sword (0.66 kg, Phase-4 Revo2 grip) vs actively orbiting & lunging
                        hostile Enderman/Blaze with telegraphed red lunge bursts -> strafe/dodge lunges AND
                        land 3 crisp physical blade counter-strikes!

Matches `MCToolsAMPEnv` observation (179-D) & action (32-D) layout exactly so policies can warm-start cleanly
from `gold_w4_amp_tools_6skill_20261214` and plug straight into `gameborn/mc_bridge_survival.py`!
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from . import mc_textures as mct
from . import revo2
from . import runner as R
from . import safety as sf
from .env import actor_obs, body_state, command_obs, foot_scan_obs, height_scan, quat_rotate_inverse, scan_grid, yaw_of
from .gpu import GpuSim
from .mc_amp_tools_env import (
    ARM_IDX,
    ITEM_CA,
    ITEM_CT,
    L_ARM_IDX,
    OBS_DIM,
    P4_GRIP_FRICTION,
    P4_GRIP_HALF,
    P4_GRIP_R,
    P4_GRIP_SOLREF,
    P4_GUARD_LIFT,
    P4_HEEL,
    P4_LANGET,
    P4_POMMEL_R,
    POLICY_ACT_DIM,
    R_ARM_IDX,
    SQUAT_ANKLE,
    SQUAT_HIP,
    TOOL_ARM_INIT,
    TOOL_GRIP_CANDIDATES,
    TOOL_HOLD_CMD,
    UPPER,
    WAIST_PITCH_IDX,
    WAIST_YAW_IDX,
    WORLD_CA,
    WORLD_CT,
    _add_p4_handle,
    add_iron_sword,
    quat_mul_t,
    quat_rotate_t,
)
from .spec import BLOCK_METRES, FOOT_SITES
from .wbc import NB, NH

wp.config.quiet = True

B = BLOCK_METRES  # 0.7323 m authentic Minecraft block scale

T_BUCKET_POUR = 0
T_BOW_SHOOT = 1
T_PEARL_THROW = 2
T_HOSTILE_COMBAT = 3
N_W5_TASKS = 4
W5_TASK_NAMES = ("bucket_pour", "bow_shoot", "pearl_throw", "hostile_combat")

W5_STATIONS = {
    T_BUCKET_POUR: (3.2, 3.2),
    T_BOW_SHOOT: (3.2, -3.2),
    T_PEARL_THROW: (-3.2, 3.2),
    T_HOSTILE_COMBAT: (0.0, 4.8),
}

PARK_Z = -4.8
PEARL_R = 0.036
PEARL_MASS = 0.14

# Left-hand bow ready pose (arm raised forward at shoulder height holding vertical bow!)
BOW_L_ARM_INIT = (
    ("left_shoulder_pitch_joint", -0.88),
    ("left_shoulder_roll_joint", 0.18),
    ("left_shoulder_yaw_joint", -0.15),
    ("left_elbow_joint", 0.42),
    ("left_wrist_roll_joint", -0.25),
)
# Right-hand bow ready pose (hand poised near left bow grip ready to draw back to cheek!)
BOW_R_ARM_READY_NP = np.array([-0.82, -0.22, 0.25, 0.95, 0.0, 0.05, 0.0], dtype=np.float32)
# Right-hand pearl carry ready pose
PEARL_R_ARM_READY_NP = np.array([-0.55, -0.18, -0.05, 0.95, 0.0, 0.06, -0.04], dtype=np.float32)


def _add_p4_handle_sided(body, name: str, side: str = "right", wood_rgba=(0.38, 0.24, 0.12, 1.0), steel_rgba=(0.82, 0.85, 0.90, 1.0)):
    """Phase-4 Revo2 palm-cradle handle (`neq == 0`) supporting both right (`n=+1`) and left (`n=-1`) hands."""
    if side == "right":
        return _add_p4_handle(body, name, wood_rgba=wood_rgba, steel_rgba=steel_rgba)
    kw = dict(contype=ITEM_CT, conaffinity=ITEM_CA, solref=list(revo2.GRASP_SOLREF))
    gkw = dict(contype=ITEM_CT, conaffinity=ITEM_CA, solref=list(P4_GRIP_SOLREF))
    body.add_geom(
        name=f"{name}_grip", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, -P4_GRIP_HALF, 0.0, 0.0, P4_GRIP_HALF],
        size=[P4_GRIP_R, 0.0, 0.0], mass=0.08, rgba=list(wood_rgba),
        friction=[P4_GRIP_FRICTION, 0.005, 0.0001], condim=4, **gkw,
    )
    hx, hy, hhx, hhy, hhz = P4_HEEL
    body.add_geom(
        name=f"{name}_heel", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-hx, hy, -P4_GRIP_HALF - hhz + 0.0005], size=[hhx, hhy, hhz],
        mass=0.01, rgba=list(steel_rgba), friction=[0.6, 0.005, 0.0001], **kw,
    )
    body.add_geom(
        name=f"{name}_pommel", type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, -P4_GRIP_HALF - P4_POMMEL_R + 0.004], size=[P4_POMMEL_R, 0.0, 0.0],
        mass=0.11, rgba=list(steel_rgba), friction=[0.6, 0.005, 0.0001], **kw,
    )
    gz = P4_GRIP_HALF + 0.010 + P4_GUARD_LIFT
    lx, ly, lhx, lhy = P4_LANGET
    lz = P4_GUARD_LIFT + 0.004
    body.add_geom(
        name=f"{name}_langet", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-lx, ly, gz - 0.010 - lz / 2 + 0.0005], size=[lhx, lhy, lz / 2],
        mass=0.01, rgba=list(steel_rgba), friction=[0.6, 0.005, 0.0001], **kw,
    )
    return gz, kw


def add_iron_bucket(parent, name="iron_bucket", pos=(0, 0, PARK_Z), quat=(1, 0, 0, 0)):
    """Real physical 0.52 kg Minecraft iron bucket (`mjJNT_FREE`, `neq == 0`) with Phase-4 Revo2 grip."""
    b = parent.add_body(name=name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=f"{name}_free")
    steel = [0.78, 0.81, 0.86, 1.0]
    dark = [0.46, 0.49, 0.54, 1.0]
    gz, kw = _add_p4_handle_sided(b, name, side="right", wood_rgba=dark, steel_rgba=steel)
    # Collar + bail arm extending forward (+y) to bucket rim
    b.add_geom(
        name=f"{name}_collar", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gz], size=[0.014, 0.036, 0.010],
        mass=0.04, rgba=dark, friction=[0.6, 0.005, 0.0001], **kw,
    )
    by = 0.145
    bz = gz + 0.02
    b.add_geom(
        name=f"{name}_bail", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.015, gz, 0.0, by - 0.065, bz], size=[0.011, 0.0, 0.0],
        mass=0.04, rgba=dark, friction=[0.6, 0.005, 0.0001], **kw,
    )
    # Open hollow cylindrical/box Minecraft bucket body (handle/collar use full ITEM_CA real Revo2 grip; outer bucket shell collides with world so it never clips forearm!)
    shell_kw = dict(contype=ITEM_CT, conaffinity=WORLD_CT, solref=list(revo2.GRASP_SOLREF))
    bh = 0.075
    br = 0.068
    wt = 0.008
    b.add_geom(name=f"{name}_bot", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, by, bz - bh], size=[br, br, wt], mass=0.08, rgba=steel, **shell_kw)
    b.add_geom(name=f"{name}_w1", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[br, by, bz], size=[wt, br, bh], mass=0.04, rgba=steel, **shell_kw)
    b.add_geom(name=f"{name}_w2", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-br, by, bz], size=[wt, br, bh], mass=0.04, rgba=steel, **shell_kw)
    b.add_geom(name=f"{name}_w3", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, by + br, bz], size=[br, wt, bh], mass=0.04, rgba=steel, **shell_kw)
    b.add_geom(name=f"{name}_w4", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, by - br, bz], size=[br, wt, bh], mass=0.04, rgba=steel, **shell_kw)
    # Mouth center site (+z is bucket upright axis!) + pour lip site
    b.add_site(name=f"{name}_tip", pos=[0.0, by, bz + bh], size=[0.012], rgba=[0.2, 0.7, 1.0, 0.0])
    b.add_site(name=f"{name}_bot_site", pos=[0.0, by, bz - bh], size=[0.008], rgba=[0.1, 0.4, 0.9, 0.0])
    b.add_site(name=f"{name}_grip_site", pos=[0.0, 0.0, 0.0], size=[0.006], rgba=[0, 0, 0, 0])
    return b


def add_wooden_bow(parent, name="wooden_bow", pos=(0, 0, PARK_Z), quat=(1, 0, 0, 0)):
    """Real physical 0.42 kg Minecraft recurved wooden bow (`mjJNT_FREE`, `neq == 0`) for LEFT Revo2 hand."""
    b = parent.add_body(name=name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=f"{name}_free")
    wood = [0.56, 0.36, 0.16, 1.0]
    dark_w = [0.36, 0.22, 0.10, 1.0]
    string_c = [0.88, 0.88, 0.84, 1.0]
    gz, kw = _add_p4_handle_sided(b, name, side="left", wood_rgba=dark_w, steel_rgba=[0.50, 0.35, 0.18, 1.0])
    b.add_geom(
        name=f"{name}_collar", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, gz], size=[0.014, 0.036, 0.010],
        mass=0.03, rgba=dark_w, **kw,
    )
    # Compact curved bow limbs (WORLD_CT collision only so handle stays 100% real Revo2 contact without limbs smacking shoulder/hip!)
    limb_kw = dict(contype=ITEM_CT, conaffinity=WORLD_CT, solref=list(revo2.GRASP_SOLREF))
    b.add_geom(name=f"{name}_ulimb1", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, gz, 0.0, -0.02, gz + 0.19], size=[0.011, 0, 0], mass=0.05, rgba=wood, **limb_kw)
    b.add_geom(name=f"{name}_ulimb2", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, -0.02, gz + 0.19, 0.0, -0.09, gz + 0.34], size=[0.009, 0, 0], mass=0.04, rgba=wood, **limb_kw)
    b.add_geom(name=f"{name}_llimb1", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, -P4_GRIP_HALF - 0.02, 0.0, -0.02, -0.22], size=[0.011, 0, 0], mass=0.05, rgba=wood, **limb_kw)
    b.add_geom(name=f"{name}_llimb2", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, -0.02, -0.22, 0.0, -0.09, -0.35], size=[0.009, 0, 0], mass=0.04, rgba=wood, **limb_kw)
    # Visual bowstring (non-colliding so right hand can cleanly pull through!)
    b.add_geom(
        name=f"{name}_string", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, -0.09, gz + 0.34, 0.0, -0.09, -0.35], size=[0.003, 0, 0],
        mass=0.005, rgba=string_c, contype=0, conaffinity=0,
    )
    # Forward sight site (+y is exact bow aiming axis!) & rear nock site (-y)
    b.add_site(name=f"{name}_tip", pos=[0.0, 0.20, 0.02], size=[0.010], rgba=[1.0, 0.2, 0.2, 0.0])
    b.add_site(name=f"{name}_nock", pos=[0.0, -0.16, 0.02], size=[0.010], rgba=[0.9, 0.9, 0.9, 0.0])
    b.add_site(name=f"{name}_grip_site", pos=[0.0, 0.0, 0.0], size=[0.006], rgba=[0, 0, 0, 0])
    return b


def add_mc_arrow(parent, name="mc_arrow", pos=(0, 0, PARK_Z)):
    """Real physical 0.06 kg Minecraft arrow (`mjJNT_FREE`, `neq == 0`) with iron arrowhead & feather fletching."""
    b = parent.add_body(name=name, pos=list(pos))
    b.add_freejoint(name=f"{name}_jnt")
    # Arrow points along local +x
    b.add_geom(
        name=f"{name}_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.28, 0.0, 0.0, 0.24, 0.0, 0.0], size=[0.006, 0, 0],
        mass=0.035, rgba=[0.62, 0.44, 0.22, 1.0], contype=0, conaffinity=0,
    )
    b.add_geom(
        name=f"{name}_head", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.27, 0.0, 0.0], size=[0.032, 0.012, 0.005],
        mass=0.020, rgba=[0.85, 0.88, 0.92, 1.0], contype=0, conaffinity=0,
    )
    b.add_geom(
        name=f"{name}_fletch", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.25, 0.0, 0.0], size=[0.045, 0.020, 0.004],
        mass=0.005, rgba=[0.95, 0.95, 0.98, 1.0], contype=0, conaffinity=0,
    )
    return b


def settle_tool_grip_sided(robot, tool_name: str, side: str = "right", seconds: float = 0.55) -> dict:
    """Settle a real free-body Phase-4 tool grip in EITHER left or right Revo2 hand (`model.neq == 0`)."""
    m = robot.model
    is_left = side == "left"
    palm = robot.palm_body[0 if is_left else 1]
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, tool_name)
    tq = int(m.jnt_qposadr[m.body_jntadr[tb]])
    tv = int(m.jnt_dofadr[m.body_jntadr[tb]])
    n_sgn = -1.0 if is_left else 1.0
    arm_init = BOW_L_ARM_INIT if is_left else TOOL_ARM_INIT
    hq_off = 0 if is_left else 11
    cmd_off = 0 if is_left else 6

    best = None
    for grip_r in TOOL_GRIP_CANDIDATES:
        grip = (grip_r[0], n_sgn * grip_r[1], grip_r[2])
        d = mujoco.MjData(m)
        d.qpos[:] = robot.init_qpos
        q_arm = robot.default_q.copy()
        for jn, v in arm_init:
            q_arm[robot.joint_names.index(jn)] = v
        if is_left:
            for k_i, j_i in enumerate(R_ARM_IDX):
                q_arm[j_i] = float(BOW_R_ARM_READY_NP[k_i])
        d.qpos[robot.qadr] = q_arm
        d.ctrl[:NB] = q_arm
        d.qpos[robot.hand_qadr[hq_off + revo2.JOINT_ORDER.index("thumb_rot")]] = revo2.JOINTS["thumb_rot"][1] * TOOL_HOLD_CMD[1]
        mujoco.mj_forward(m, d)

        R_palm = d.xmat[palm].reshape(3, 3)
        if is_left:
            # Left hand: tool +y (bow aim forward) along palm +x (out knuckles), tool +z along palm +z, det=+1!
            R_tool = R_palm @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        else:
            # Right hand: tool +y forward along palm -x (wait: right palm +x is fingers; match mc_amp_tools_env!)
            R_tool = R_palm @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        qt = np.zeros(4)
        mujoco.mju_mat2Quat(qt, R_tool.flatten())
        d.qpos[tq:tq + 3] = d.xpos[palm] + R_palm @ np.array(grip)
        d.qpos[tq + 3:tq + 7] = qt
        pin = d.qpos.copy()

        rq = np.r_[np.arange(7), robot.qadr]
        rv = np.r_[np.arange(6), robot.vadr]
        cmd = np.zeros(12)
        dt = m.opt.timestep
        close_steps = 180
        n_steps = close_steps + int(seconds / dt)
        p0, R0 = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()
        for i in range(n_steps):
            t = i * dt
            ff = min(1.0, max(0.0, (t - 0.08) / 0.35))
            tf = min(1.0, max(0.0, (t - 0.42) / 0.25))
            cmd[cmd_off:cmd_off + 6] = [TOOL_HOLD_CMD[0] * tf, TOOL_HOLD_CMD[1]] + [c * ff for c in TOOL_HOLD_CMD[2:]]
            d.ctrl[robot.hand_act] = revo2.command_targets(cmd)
            if i >= close_steps:
                mujoco.mj_kinematics(m, d)
                p1, R1 = d.xpos[palm].copy(), d.xmat[palm].reshape(3, 3).copy()
                dR = R0 @ R1.T
                vpalm = (p1 - p0) / dt
                d.qpos[tq:tq + 3] = p0 + dR @ (d.qpos[tq:tq + 3] - p1)
                qd, qn = np.zeros(4), np.zeros(4)
                mujoco.mju_mat2Quat(qd, dR.flatten())
                mujoco.mju_mulQuat(qn, qd, d.qpos[tq + 3:tq + 7].copy())
                d.qpos[tq + 3:tq + 7] = qn
                d.qvel[tv:tv + 3] = dR @ (d.qvel[tv:tv + 3] - vpalm)
            d.qpos[rq], d.qvel[rv] = pin[rq], 0.0
            if i < close_steps:
                d.qpos[tq:tq + 7], d.qvel[tv:tv + 6] = pin[tq:tq + 7], 0.0
            mujoco.mj_step(m, d)

        d.qpos[rq], d.qvel[rv] = pin[rq], 0.0
        mujoco.mj_forward(m, d)
        drift = float(np.linalg.norm(d.qpos[tq:tq + 3] - pin[tq:tq + 3]))
        root_p = d.qpos[:3].copy()
        root_q = d.qpos[3:7].copy()
        Rr = np.zeros(9)
        mujoco.mju_quat2Mat(Rr, root_q)
        Rr = Rr.reshape(3, 3)
        qinv, qrel = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(qinv, root_q)
        mujoco.mju_mulQuat(qrel, qinv, d.qpos[tq + 3:tq + 7])
        st = dict(
            tool_name=tool_name,
            side=side,
            arm_q=q_arm,
            hand_q=d.qpos[robot.hand_qadr[hq_off:hq_off + 11]].copy(),
            pos_rel=Rr.T @ (d.qpos[tq:tq + 3] - root_p),
            quat_rel=qrel,
            drift=drift,
            grip=np.array(grip, dtype=np.float32),
        )
        if best is None or drift < best["drift"]:
            best = st
        if best["drift"] < 0.010:
            break
    return best


def mc_w5_ender_scene(use_textures: bool = True):
    """Build the 4-station Beat-Minecraft / Ender-Dragon real-contact arena (`model.neq == 0`)."""

    def add(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.global_.offwidth = 960
        spec.visual.global_.offheight = 540
        spec.visual.headlight.ambient = [0.46, 0.48, 0.52]
        spec.visual.headlight.diffuse = [0.80, 0.78, 0.76]
        spec.visual.headlight.specular = [0.18, 0.18, 0.18]
        wb.add_light(pos=[0.0, 0.0, 9.0], dir=[0.0, 0.0, -1.0], diffuse=[0.85, 0.85, 0.80])
        wb.add_light(pos=[6.0, -5.0, 6.0], dir=[-0.5, 0.4, -0.7], diffuse=[0.45, 0.44, 0.48])

        mats = set()
        if use_textures:
            try:
                needed = ("cobblestone", "obsidian", "lava", "stone", "nether_bricks", "blackstone", "gold_block")
                mats = set(mct.register_mc_materials(spec, needed))
            except Exception:
                mats = set()

        def _mat(key: str, fallback_rgba):
            if key in mats:
                return {"material": f"mcmat_{key}", "rgba": [1.0, 1.0, 1.0, 1.0]}
            return {"rgba": list(fallback_rgba)}

        wb.add_geom(
            name="mc_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[26.0, 26.0, 0.1],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
            friction=[1.0, 0.005, 0.0001],
            rgba=[0.34, 0.54, 0.24, 1.0],
        )

        # ---- STATION 0: WATER CAULDRON / SOURCE + LAVA PORTAL CAST BASIN (BUCKET_POUR) ----
        sx0, sy0 = W5_STATIONS[T_BUCKET_POUR]
        # Water source trough (blue water surface at realistic knee/cauldron height z=0.46m!)
        wb.add_geom(
            name="water_pool_surf", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx0, sy0 - 0.34, 0.23], size=[0.34, 0.34, 0.23],
            contype=0, conaffinity=0, rgba=[0.12, 0.48, 0.96, 0.88],
        )
        # Lava portal cast mold beside water source (glowing orange lava at z=0.46m!)
        wb.add_geom(
            name="lava_basin_surf", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[sx0, sy0 + 0.38, 0.23], size=[0.34, 0.34, 0.23],
            contype=0, conaffinity=0, **_mat("lava", [1.0, 0.36, 0.06, 0.92]),
        )
        # Cast obsidian block (mocap: parked underground until water poured onto lava basin!)
        obs_b = wb.add_body(name="cast_obsidian_blk", pos=[sx0, sy0 + 0.38, PARK_Z], mocap=True)
        obs_b.add_geom(
            name="cast_obsidian_g", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.34, 0.34, 0.34], contype=0, conaffinity=0,
            **_mat("obsidian", [0.14, 0.07, 0.24, 1.0]),
        )
        # Visual water-fill indicator inside bucket (mocap orb synced when filled!)
        fill_b = wb.add_body(name="bucket_water_orb", pos=[sx0, sy0, PARK_Z], mocap=True)
        fill_b.add_geom(
            name="bucket_water_g", type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.048, 0, 0], contype=0, conaffinity=0, rgba=[0.15, 0.62, 1.0, 0.92],
        )

        # ---- STATION 1: OBSIDIAN PILLAR + GLOWING END CRYSTAL (BOW_SHOOT) ----
        sx1, sy1 = W5_STATIONS[T_BOW_SHOOT]
        pillar = wb.add_body(name="end_crystal_pillar", pos=[sx1 + 3.4, sy1, 0.0], mocap=True)
        pillar.add_geom(
            name="obs_pil_1", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0.5 * B], size=[0.42 * B, 0.42 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.06, 0.20, 1.0]),
        )
        pillar.add_geom(
            name="obs_pil_2", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 1.5 * B], size=[0.42 * B, 0.42 * B, 0.5 * B],
            contype=WORLD_CT, conaffinity=WORLD_CA, **_mat("obsidian", [0.12, 0.06, 0.20, 1.0]),
        )
        crystal = wb.add_body(name="end_crystal", pos=[sx1 + 3.4, sy1, 2.15], mocap=True)
        crystal.add_geom(
            name="crystal_outer", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.22, 0.22, 0.22], contype=0, conaffinity=0, rgba=[0.95, 0.22, 0.92, 0.72],
        )
        crystal.add_geom(
            name="crystal_core", type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.14, 0, 0], contype=0, conaffinity=0, rgba=[1.0, 0.80, 1.0, 1.0],
        )

        # ---- STATION 2: STRONGHOLD / END PEARL TARGET RING (PEARL_THROW) ----
        sx2, sy2 = W5_STATIONS[T_PEARL_THROW]
        ring = wb.add_body(name="pearl_target_ring", pos=[sx2 + 3.0, sy2, 0.04], mocap=True)
        ring.add_geom(
            name="pearl_ring_outer", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.65, 0.025, 0], contype=0, conaffinity=0, rgba=[0.08, 0.85, 0.68, 0.75],
        )
        ring.add_geom(
            name="pearl_ring_center", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.22, 0.035, 0], contype=0, conaffinity=0, rgba=[0.95, 0.92, 0.25, 0.95],
        )

        # ---- STATION 3: HOSTILE LUNGING ENDERMAN / BLAZE + RED TELEGRAPH RING (HOSTILE_COMBAT) ----
        sx3, sy3 = W5_STATIONS[T_HOSTILE_COMBAT]
        mob = wb.add_body(name="hostile_mob", pos=[sx3 + 1.15, sy3, 0.0], mocap=True)
        # Tall dark-obsidian Enderman body + glowing purple eyes!
        mob.add_geom(
            name="hmob_legs", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.0, 0.0, 0.06, 0.0, 0.0, 0.78], size=[0.11, 0, 0],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND,
            rgba=[0.10, 0.08, 0.14, 1.0],
        )
        mob.add_geom(
            name="hmob_torso", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 1.06], size=[0.16, 0.14, 0.28],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND,
            rgba=[0.14, 0.10, 0.20, 1.0],
        )
        mob.add_geom(
            name="hmob_head", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 1.50], size=[0.14, 0.14, 0.14],
            contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND,
            rgba=[0.10, 0.08, 0.14, 1.0],
        )
        mob.add_geom(
            name="hmob_eyes", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-0.135, 0.0, 1.51], size=[0.015, 0.10, 0.025],
            contype=0, conaffinity=0, rgba=[0.95, 0.20, 1.0, 1.0],
        )
        mob.add_site(name="hmob_touch_site", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 1.02], size=[0.24, 0.22, 0.56], rgba=[0, 0, 0, 0])
        spec.add_sensor(name="hmob_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="hmob_touch_site")

        # Red attack-telegraph danger ring (shown under hostile mob during active lunge!)
        danger = wb.add_body(name="lunge_danger_ring", pos=[sx3, sy3, PARK_Z], mocap=True)
        danger.add_geom(
            name="danger_ring_g", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.84, 0.018, 0], contype=0, conaffinity=0, rgba=[1.0, 0.15, 0.10, 0.55],
        )

        # ---- REAL FREE-BODY TOOLS & PROJECTILES (ALL mjJNT_FREE, model.neq == 0!) ----
        add_iron_bucket(wb, "iron_bucket", pos=(0.0, 0.0, PARK_Z))
        add_wooden_bow(wb, "wooden_bow", pos=(0.5, 0.0, PARK_Z))
        add_iron_sword(wb, "iron_sword", pos=(1.0, 0.0, PARK_Z))
        add_mc_arrow(wb, "mc_arrow", pos=(-0.5, 0.0, PARK_Z))

        # Glowing free-body Ender Pearl (0.14 kg sphere, real Revo2 contact!)
        pb = wb.add_body(name="ender_pearl", pos=(-1.0, 0.0, PARK_Z))
        pb.add_freejoint(name="ender_pearl_jnt")
        pb.add_geom(
            name="ender_pearl_g", type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[PEARL_R, 0, 0], mass=PEARL_MASS,
            contype=ITEM_CT, conaffinity=ITEM_CA,
            friction=[1.2, 0.005, 0.0001], condim=4, solref=list(revo2.GRASP_SOLREF),
            rgba=[0.06, 0.78, 0.62, 1.0],
        )

    return add


class MCW5EnderToolsEnv:
    """Batched GPU MuJoCo-Warp environment for Week 5 Ender-Dragon Real-Tool Human-AMP skills (`neq == 0`)."""

    def __init__(
        self,
        n: int = 1024,
        walker_ckpt: str = "checkpoints/gold_p28_astar_mountain_20261213/model_final.pt",
        device: str = "cuda:0",
        episode_s: float = 9.0,
        seed: int = 5101,
        use_textures: bool = False,
        tasks: tuple[int, ...] = (T_BUCKET_POUR, T_BOW_SHOOT, T_PEARL_THROW, T_HOSTILE_COMBAT),
        dr: bool = True,
        eval_hold_ticks: int = 0,
    ):
        self.n = n
        self.dev = torch.device(device)
        self.tasks_allowed = tuple(tasks)
        self.dr = dr
        self.eval_hold_ticks = int(eval_hold_ticks)
        self.history = 4
        self.obs_dim = OBS_DIM  # 179 (exact parity with gold_w4_amp_tools_6skill!)
        self.act_dim = POLICY_ACT_DIM  # 32
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

        self.robot = revo2.build_g1_revo2(
            add=(mc_w5_ender_scene(use_textures=use_textures),),
            physics=revo2.REAL_CONTACT_PHYSICS,
            floor=False,
            real_g1_pd=True,
        )
        m = self.robot.model
        assert m.neq == 0, "STRICT REAL-CONTACT VIOLATION: model.neq must be 0!"
        self.model = m
        self.dt = float(self.robot.physics.control_dt)
        self.decim = int(self.robot.physics.decimation)
        self.max_steps = int(round(episode_s / self.dt))

        # Settle real free-body Phase-4 grasps on CPU once at startup (iron_bucket R, wooden_bow L, iron_sword R!)
        self.tool_specs = (("iron_bucket", "right"), ("wooden_bow", "left"), ("iron_sword", "right"))
        self.tool_names = tuple(x[0] for x in self.tool_specs)
        self.tool_settled = {}
        for tnm, side in self.tool_specs:
            st = settle_tool_grip_sided(self.robot, tnm, side=side, seconds=0.50)
            self.tool_settled[tnm] = st
            print(f"  [W5 RealTool neq=0] Settled {tnm:12s} ({side:5s}): drift={st['drift']*1000:.2f} mm", flush=True)

        # Frozen GOLD P28 real-PD lower-body walker
        self.walker_ac, self.walker_args = R.load_policy(walker_ckpt, NB)
        self.walker_ac = self.walker_ac.to(self.dev).eval()
        for p in self.walker_ac.parameters():
            p.requires_grad_(False)
        self.w_hist_len = int(self.walker_args.get("history", 8))
        self.w_foot_scan = bool(self.walker_args.get("foot_scan", True))
        self.w_grid = scan_grid(self.dev)
        self.w_flat = torch.zeros(40, 40, device=self.dev)
        self.stand = float(self.robot.robot.init_qpos[2])

        self.sim = GpuSim(self.robot.robot, n, device, nconmax=220, njmax=1100)
        sd = self.sim.d
        self.qpos = wp.to_torch(sd.qpos)
        self.qvel = wp.to_torch(sd.qvel)
        self.ctrl = wp.to_torch(sd.ctrl)
        self.xpos = wp.to_torch(sd.xpos)
        self.xquat = wp.to_torch(sd.xquat)
        self.site = wp.to_torch(sd.site_xpos)
        self.sdata = wp.to_torch(sd.sensordata)
        self.mpos = wp.to_torch(sd.mocap_pos)
        self.mquat = wp.to_torch(sd.mocap_quat)

        L = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=self.dev)
        F = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

        self.qadr = L(self.robot.qadr)
        self.vadr = L(self.robot.vadr)
        self.hand_act = L(self.robot.hand_act)
        self.hand_qadr = L(self.robot.hand_qadr)
        self.hand_vadr = L(self.robot.hand_vadr)
        self.default_q = F(self.robot.robot.default_q[:NB])
        self.scale = F(self.robot.robot.action_scale[:NB])
        self.lo = F(self.robot.robot.target_lo[:NB])
        self.hi = F(self.robot.robot.target_hi[:NB])
        self.Mh = F(revo2.command_matrix())
        self.hand_closed = self.Mh.sum(1)
        self.Mh_sel = (self.Mh > 0).float()
        self.hand_onset = F(revo2.command_onsets())
        self.init_qpos = F(self.robot.robot.init_qpos)

        self.up_idx = L(UPPER)
        self.arm_idx = L(ARM_IDX)
        self.l_arm_idx = L(L_ARM_IDX)
        self.r_arm_idx = L(R_ARM_IDX)
        jnames = list(self.robot.robot.joint_names[:NB])
        self.hip_idx = L([jnames.index("left_hip_pitch_joint"), jnames.index("right_hip_pitch_joint")])
        self.knee_idx = L([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")])
        self.ankle_idx = L([jnames.index("left_ankle_pitch_joint"), jnames.index("right_ankle_pitch_joint")])
        self.foot_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES])
        self.grasp_sids = L(self.robot.grasp_site)
        self.touch_adr = L(self.robot.touch_adr)

        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.robot.robot.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.foot_sids[0].item()), 2])

        # Mocap IDs & sensors
        self.mid_obs_blk = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cast_obsidian_blk")])
        self.mid_water_orb = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bucket_water_orb")])
        self.mid_pillar = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "end_crystal_pillar")])
        self.mid_crystal = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "end_crystal")])
        self.mid_ring = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pearl_target_ring")])
        self.mid_hmob = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hostile_mob")])
        self.mid_danger = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lunge_danger_ring")])
        self.sadr_hmob = int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "hmob_touch")])

        # Free-body tools (0: iron_bucket, 1: wooden_bow, 2: iron_sword)
        self.tq = L([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")] for nm in self.tool_names])
        self.tv = L([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")] for nm in self.tool_names])
        self.tool_tip_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{nm}_tip") for nm in self.tool_names])
        self.tool_grip_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{nm}_grip_site") for nm in self.tool_names])
        self.bucket_bot_sid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "iron_bucket_bot_site"))
        self.bow_nock_sid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "wooden_bow_nock"))

        # Free-body projectiles (arrow + ender_pearl)
        self.aq = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "mc_arrow_jnt")])
        self.av = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "mc_arrow_jnt")])
        self.pq = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ender_pearl_jnt")])
        self.pv = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ender_pearl_jnt")])

        self.tool_arm_q = torch.stack([F(self.tool_settled[nm]["arm_q"]) for nm in self.tool_names], dim=0)
        self.tool_hand_q = torch.stack([F(self.tool_settled[nm]["hand_q"]) for nm in self.tool_names], dim=0)
        self.tool_pos_rel = torch.stack([F(self.tool_settled[nm]["pos_rel"]) for nm in self.tool_names], dim=0)
        self.tool_quat_rel = torch.stack([F(self.tool_settled[nm]["quat_rel"]) for nm in self.tool_names], dim=0)
        self.tool_hold_cmd = F(TOOL_HOLD_CMD)

        self.bucket_r_act = (self.tool_arm_q[0, self.r_arm_idx] - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.bow_l_act = (self.tool_arm_q[1, self.l_arm_idx] - self.default_q[self.l_arm_idx]) / self.scale[self.l_arm_idx]
        self.bow_r_act = (F(BOW_R_ARM_READY_NP) - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.pearl_r_act = (F(PEARL_R_ARM_READY_NP) - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.sword_r_act = (self.tool_arm_q[2, self.r_arm_idx] - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]

        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)
        self.scfg = sf.SafetyConfig(alpha=0.62, rms_rate=0.30, joint_rate=0.70, hand_rate=0.50)
        self.filt = sf.SafeActionFilter(self.scfg, n, NB, NH, self.dev, clip=clip_b)

        self.task = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.step_cnt = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.w_state = self.walker_ac.init_state(n, self.dev)
        self.w_last = torch.zeros(n, NB, device=self.dev)
        self.w_hist = torch.zeros(n, self.w_hist_len, 210 if self.w_foot_scan else 195, device=self.dev)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.last_pol_act = torch.zeros(n, self.act_dim, device=self.dev)
        self.squat_cur = torch.zeros(n, device=self.dev)
        self.pitch_cur = torch.zeros(n, device=self.dev)

        self.target_pos = torch.zeros(n, 3, device=self.dev)
        self.target_yaw = torch.zeros(n, device=self.dev)
        self.prev_tip = torch.zeros(n, 3, device=self.dev)
        self.prev_rpalm = torch.zeros(n, 3, device=self.dev)
        self.amp_jidx = L((12, 13, 14, 15, 16, 17, 18, 22, 23, 24, 25))
        self.prev_amp_feat = torch.zeros(n, 22, device=self.dev)

        # Task state buffers
        self.hits = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.armed = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.since_hit = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.phase_flag = torch.zeros(n, dtype=torch.bool, device=self.dev)   # bucket: filled | bow: drawn | pearl: thrown
        self.phase_cnt = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.arrow_flying = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.pearl_start_xy = torch.zeros(n, 2, device=self.dev)
        self.pearl_best_dist = torch.full((n,), 6.0, device=self.dev)
        self.success = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.succ_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.drop_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.mob_angle = torch.zeros(n, device=self.dev)
        self.mob_omega = torch.zeros(n, device=self.dev)
        self.lunge_active = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.lunge_hits_taken = torch.zeros(n, dtype=torch.long, device=self.dev)

    def _rand(self, k: int, lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(k, device=self.dev, generator=self.gen)

    def _hand_targets(self, cmd12: torch.Tensor) -> torch.Tensor:
        cmd12 = cmd12.clamp(0.0, 1.0)
        raw = cmd12 @ self.Mh.T
        c_sel = cmd12 @ self.Mh_sel.T
        lin = ((c_sel - self.hand_onset) / (1.0 - self.hand_onset).clamp(min=1e-4)).clamp(0.0, 1.0) * self.hand_closed
        return torch.where(self.hand_onset > 0, lin, raw)

    def amp_feat_now(self) -> torch.Tensor:
        jq = self.qpos[:, self.qadr[self.amp_jidx]]
        jv = self.qvel[:, self.vadr[self.amp_jidx]]
        return torch.cat([jq, 0.1 * jv], dim=-1)

    def reset_all(self, task_override: int | None = None) -> torch.Tensor:
        ids = torch.arange(self.n, device=self.dev)
        self._reset_ids(ids, task_override=task_override)
        obs = self._observe().nan_to_num(0.0, 10.0, -10.0)
        self.hist[:] = obs[:, None, :]
        self.prev_amp_feat[:] = self.amp_feat_now()
        return self.hist.clone()

    def _reset_ids(self, ids: torch.Tensor, task_override: int | None = None) -> None:
        k = int(ids.numel())
        if k == 0:
            return
        if task_override is not None:
            tk = torch.full((k,), int(task_override), dtype=torch.long, device=self.dev)
        else:
            allowed = torch.tensor(self.tasks_allowed, dtype=torch.long, device=self.dev)
            tk = allowed[torch.randint(0, len(allowed), (k,), device=self.dev, generator=self.gen)]
        self.task[ids] = tk

        q0 = self.init_qpos[None, :].expand(k, -1).clone()
        v0 = torch.zeros(k, self.model.nv, device=self.dev)
        mpos_k = self.mpos[ids].clone()
        mquat_k = self.mquat[ids].clone()
        mquat_k[:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)

        # Park dynamic mocap indicators & all free-body tools/projectiles
        mpos_k[:, self.mid_obs_blk] = torch.tensor([W5_STATIONS[0][0], W5_STATIONS[0][1] + 0.38, PARK_Z], device=self.dev)
        mpos_k[:, self.mid_water_orb] = torch.tensor([W5_STATIONS[0][0], W5_STATIONS[0][1], PARK_Z], device=self.dev)
        mpos_k[:, self.mid_danger] = torch.tensor([W5_STATIONS[3][0], W5_STATIONS[3][1], PARK_Z], device=self.dev)
        for ti in range(3):
            q0[:, self.tq[ti]:self.tq[ti] + 3] = torch.tensor([ti * 0.5, 0.0, PARK_Z], device=self.dev)
            q0[:, self.tq[ti] + 3:self.tq[ti] + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        q0[:, self.aq:self.aq + 3] = torch.tensor([-0.5, 0.0, PARK_Z], device=self.dev)
        q0[:, self.aq + 3:self.aq + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        q0[:, self.pq:self.pq + 3] = torch.tensor([-1.0, 0.0, PARK_Z], device=self.dev)
        q0[:, self.pq + 3:self.pq + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)

        sx = torch.zeros(k, device=self.dev)
        sy = torch.zeros(k, device=self.dev)
        syaw = torch.zeros(k, device=self.dev)
        tpos = torch.zeros(k, 3, device=self.dev)
        tyaw = torch.zeros(k, device=self.dev)

        # ---- Task 0: BUCKET_POUR ----
        m0 = tk == T_BUCKET_POUR
        if bool(m0.any()):
            stx, sty = W5_STATIONS[T_BUCKET_POUR]
            dx = self._rand(k, -0.08, 0.08) if self.dr else torch.zeros(k, device=self.dev)
            dy = self._rand(k, -0.10, 0.10) if self.dr else torch.zeros(k, device=self.dev)
            sx = torch.where(m0, stx - 0.56 + dx, sx)
            sy = torch.where(m0, sty - 0.14 + dy, sy)
            syaw = torch.where(m0, self._rand(k, -0.15, 0.15) if self.dr else torch.zeros(k, device=self.dev), syaw)
            tpos = torch.where(m0[:, None], torch.tensor([stx, sty - 0.34, 0.46], device=self.dev), tpos)
            tyaw = torch.where(m0, torch.zeros(k, device=self.dev), tyaw)

        # ---- Task 1: BOW_SHOOT ----
        m1 = tk == T_BOW_SHOOT
        if bool(m1.any()):
            stx, sty = W5_STATIONS[T_BOW_SHOOT]
            dist_c = self._rand(k, 3.2, 4.1) if self.dr else torch.full((k,), 3.55, device=self.dev)
            ang_c = self._rand(k, -0.35, 0.35) if self.dr else torch.zeros(k, device=self.dev)
            h_c = self._rand(k, 1.85, 2.40) if self.dr else torch.full((k,), 2.12, device=self.dev)
            cx1 = stx + dist_c * torch.cos(ang_c)
            cy1 = sty + dist_c * torch.sin(ang_c)
            mpos_k[:, self.mid_pillar, 0] = torch.where(m1, cx1, mpos_k[:, self.mid_pillar, 0])
            mpos_k[:, self.mid_pillar, 1] = torch.where(m1, cy1, mpos_k[:, self.mid_pillar, 1])
            mpos_k[:, self.mid_pillar, 2] = torch.where(m1, (h_c - 1.78).clamp(min=-0.25), mpos_k[:, self.mid_pillar, 2])
            mpos_k[:, self.mid_crystal, 0] = torch.where(m1, cx1, mpos_k[:, self.mid_crystal, 0])
            mpos_k[:, self.mid_crystal, 1] = torch.where(m1, cy1, mpos_k[:, self.mid_crystal, 1])
            mpos_k[:, self.mid_crystal, 2] = torch.where(m1, h_c, mpos_k[:, self.mid_crystal, 2])
            sx = torch.where(m1, torch.full((k,), stx, device=self.dev), sx)
            sy = torch.where(m1, torch.full((k,), sty, device=self.dev), sy)
            syaw = torch.where(m1, ang_c + (self._rand(k, -0.15, 0.15) if self.dr else 0.0), syaw)
            tpos = torch.where(m1[:, None], torch.stack([cx1, cy1, h_c], dim=1), tpos)
            tyaw = torch.where(m1, ang_c, tyaw)

        # ---- Task 2: PEARL_THROW ----
        m2 = tk == T_PEARL_THROW
        if bool(m2.any()):
            stx, sty = W5_STATIONS[T_PEARL_THROW]
            dist_p = self._rand(k, 2.5, 3.6) if self.dr else torch.full((k,), 3.0, device=self.dev)
            ang_p = self._rand(k, -0.35, 0.35) if self.dr else torch.zeros(k, device=self.dev)
            tx2 = stx + dist_p * torch.cos(ang_p)
            ty2 = sty + dist_p * torch.sin(ang_p)
            mpos_k[:, self.mid_ring, 0] = torch.where(m2, tx2, mpos_k[:, self.mid_ring, 0])
            mpos_k[:, self.mid_ring, 1] = torch.where(m2, ty2, mpos_k[:, self.mid_ring, 1])
            mpos_k[:, self.mid_ring, 2] = torch.where(m2, torch.full((k,), 0.04, device=self.dev), mpos_k[:, self.mid_ring, 2])
            sx = torch.where(m2, torch.full((k,), stx, device=self.dev), sx)
            sy = torch.where(m2, torch.full((k,), sty, device=self.dev), sy)
            syaw = torch.where(m2, ang_p + (self._rand(k, -0.15, 0.15) if self.dr else 0.0), syaw)
            tpos = torch.where(m2[:, None], torch.stack([tx2, ty2, torch.full((k,), 0.12, device=self.dev)], dim=1), tpos)
            tyaw = torch.where(m2, ang_p, tyaw)

        # ---- Task 3: HOSTILE_COMBAT ----
        m3 = tk == T_HOSTILE_COMBAT
        if bool(m3.any()):
            stx, sty = W5_STATIONS[T_HOSTILE_COMBAT]
            mob_ang = self._rand(k, -0.55, 0.55) if self.dr else torch.zeros(k, device=self.dev)
            mob_om = self._rand(k, -0.55, 0.55) if self.dr else torch.full((k,), 0.35, device=self.dev)
            self.mob_angle[ids] = torch.where(m3, mob_ang, self.mob_angle[ids])
            self.mob_omega[ids] = torch.where(m3, mob_om, self.mob_omega[ids])
            mx3 = stx + 1.18 * torch.cos(mob_ang)
            my3 = sty + 1.18 * torch.sin(mob_ang)
            mpos_k[:, self.mid_hmob, 0] = torch.where(m3, mx3, mpos_k[:, self.mid_hmob, 0])
            mpos_k[:, self.mid_hmob, 1] = torch.where(m3, my3, mpos_k[:, self.mid_hmob, 1])
            mpos_k[:, self.mid_hmob, 2] = torch.where(m3, torch.zeros(k, device=self.dev), mpos_k[:, self.mid_hmob, 2])
            sx = torch.where(m3, torch.full((k,), stx, device=self.dev), sx)
            sy = torch.where(m3, torch.full((k,), sty, device=self.dev), sy)
            syaw = torch.where(m3, mob_ang, syaw)
            tpos = torch.where(m3[:, None], torch.stack([mx3, my3, torch.full((k,), 1.06, device=self.dev)], dim=1), tpos)
            tyaw = torch.where(m3, mob_ang, tyaw)

        q0[:, 0] = sx
        q0[:, 1] = sy
        q0[:, 2] = self.stand
        q_root = torch.stack([torch.cos(0.5 * syaw), torch.zeros_like(syaw), torch.zeros_like(syaw), torch.sin(0.5 * syaw)], dim=-1)
        q0[:, 3:7] = q_root

        # Place settled real free-body tools cleanly in Revo2 hands (0=bucket R, 1=bow L, 2=sword R)!
        ctrl0 = torch.zeros(k, self.model.nu, device=self.dev)
        ctrl0[:, :NB] = self.default_q[None, :]
        # Map task -> tool index: 0->0 (bucket), 1->1 (bow), 3->2 (sword)
        for tid_t, ti, side_t in ((T_BUCKET_POUR, 0, "right"), (T_BOW_SHOOT, 1, "left"), (T_HOSTILE_COMBAT, 2, "right")):
            mt = tk == tid_t
            if bool(mt.any()):
                im = mt.nonzero(as_tuple=False).squeeze(-1)
                q0[im[:, None], self.qadr[None, :]] = self.tool_arm_q[ti][None, :]
                ctrl0[im, :NB] = self.tool_arm_q[ti][None, :]
                h_slice = self.hand_qadr[:11] if side_t == "left" else self.hand_qadr[11:]
                q0[im[:, None], h_slice[None, :]] = self.tool_hand_q[ti][None, :]
                c_hand = torch.zeros(len(im), 12, device=self.dev)
                if side_t == "left":
                    c_hand[:, :6] = self.tool_hold_cmd[None, :]
                    c_hand[:, 6:12] = torch.tensor([0.75, 1.00, 0.85, 0.85, 0.85, 0.85], device=self.dev)
                else:
                    c_hand[:, 6:12] = self.tool_hold_cmd[None, :]
                ctrl0[im[:, None], self.hand_act[None, :]] = self._hand_targets(c_hand)
                p_rel = self.tool_pos_rel[ti][None, :].expand(len(im), 3)
                q_rel = self.tool_quat_rel[ti][None, :].expand(len(im), 4)
                qr_m = q_root[im]
                q0[im, self.tq[ti]:self.tq[ti] + 3] = q0[im, :3] + quat_rotate_t(qr_m, p_rel)
                q0[im, self.tq[ti] + 3:self.tq[ti] + 7] = quat_mul_t(qr_m, q_rel)

        # Pearl throw: right arm ready pose + right hand curled around pearl
        if bool(m2.any()):
            im2 = m2.nonzero(as_tuple=False).squeeze(-1)
            q_r2 = torch.tensor(PEARL_R_ARM_READY_NP, dtype=torch.float32, device=self.dev)
            q0[im2[:, None], self.qadr[self.r_arm_idx][None, :]] = q_r2[None, :]
            ctrl0[im2[:, None], self.r_arm_idx[None, :]] = q_r2[None, :]
            c_h2 = torch.zeros(len(im2), 12, device=self.dev)
            c_h2[:, 6:12] = torch.tensor([0.80, 1.00, 0.92, 0.92, 0.92, 0.92], device=self.dev)
            h_tgt2 = self._hand_targets(c_h2)
            q0[im2[:, None], self.hand_qadr[11:][None, :]] = h_tgt2[:, 11:]
            ctrl0[im2[:, None], self.hand_act[None, :]] = h_tgt2

        self.qpos[ids] = q0
        self.qvel[ids] = v0
        self.ctrl[ids] = ctrl0
        self.mpos[ids] = mpos_k
        self.mquat[ids] = mquat_k
        self.sim.kinematics()

        # Snap Ender Pearl right into closed right Revo2 grasp center after forward kinematics!
        if bool(m2.any()):
            im2_g = ids[m2]
            gp2 = self.site[im2_g, self.grasp_sids[1]]
            self.qpos[im2_g, self.pq:self.pq + 3] = gp2
            self.qvel[im2_g, self.pv:self.pv + 6] = 0.0
            self.pearl_start_xy[im2_g] = gp2[:, :2]
            self.pearl_best_dist[im2_g] = (gp2[:, :2] - tpos[m2, :2]).norm(dim=1)
            self.sim.kinematics()

        self.target_pos[ids] = tpos
        self.target_yaw[ids] = tyaw
        self.step_cnt[ids] = 0
        self.squat_cur[ids] = 0.0
        self.pitch_cur[ids] = 0.0
        self.last_pol_act[ids] = 0.0
        self.w_state[ids] = 0.0
        self.w_last[ids] = 0.0
        self.hits[ids] = 0
        self.armed[ids] = False
        self.since_hit[ids] = 18
        self.phase_flag[ids] = False
        self.phase_cnt[ids] = 0
        self.arrow_flying[ids] = False
        self.success[ids] = False
        self.succ_ticks[ids] = 0
        self.drop_ticks[ids] = 0
        self.lunge_active[ids] = False
        self.lunge_hits_taken[ids] = 0

        tip_all, _ = self._active_tip_and_held()
        self.prev_tip[ids] = tip_all[ids]
        self.prev_rpalm[ids] = self.site[ids, self.grasp_sids[1]]

        # Reset action filter cleanly to spawned arm & hand presets (zero tick-1 jerk!)
        f_body = torch.zeros(k, NB, device=self.dev)
        f_hand = torch.zeros(k, NH, device=self.dev)
        if bool(m0.any()):
            im = m0.nonzero(as_tuple=False).squeeze(-1)
            f_body[im[:, None], self.r_arm_idx] = self.bucket_r_act[None, :]
            f_hand[im, 6:12] = self.tool_hold_cmd[None, :]
        if bool(m1.any()):
            im = m1.nonzero(as_tuple=False).squeeze(-1)
            f_body[im[:, None], self.l_arm_idx] = self.bow_l_act[None, :]
            f_body[im[:, None], self.r_arm_idx] = self.bow_r_act[None, :]
            f_hand[im, :6] = self.tool_hold_cmd[None, :]
            f_hand[im, 6:12] = torch.tensor([0.75, 1.00, 0.85, 0.85, 0.85, 0.85], device=self.dev)
        if bool(m2.any()):
            im = m2.nonzero(as_tuple=False).squeeze(-1)
            f_body[im[:, None], self.r_arm_idx] = self.pearl_r_act[None, :]
            f_hand[im, 6:12] = torch.tensor([0.80, 1.00, 0.92, 0.92, 0.92, 0.92], device=self.dev)
        if bool(m3.any()):
            im = m3.nonzero(as_tuple=False).squeeze(-1)
            f_body[im[:, None], self.r_arm_idx] = self.sword_r_act[None, :]
            f_hand[im, 6:12] = self.tool_hold_cmd[None, :]
        self.filt.reset(ids, body=f_body, hand=f_hand)

        wo = self._walker_obs(torch.zeros(self.n, 2, device=self.dev), syaw_all=self._cur_yaw())
        self.w_hist[ids] = wo[ids, None, :]

    def _cur_yaw(self) -> torch.Tensor:
        return yaw_of(self.qpos[:, 3:7])

    def _leg_offset(self) -> torch.Tensor:
        off = torch.zeros(self.n, NB, device=self.dev)
        k = self.squat_cur[:, None]
        off[:, self.knee_idx] = k
        off[:, self.hip_idx] = SQUAT_HIP * k
        off[:, self.ankle_idx] = SQUAT_ANKLE * k
        off[:, WAIST_PITCH_IDX] = self.pitch_cur
        return off / self.scale

    def _walker_obs(self, vel_w: torch.Tensor, syaw_all: torch.Tensor) -> torch.Tensor:
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        jq = s["jq"] - self._leg_offset() * self.scale
        jv = s["jv"].clone()
        jq[:, self.arm_idx] = self.w_last[:, self.arm_idx] * self.scale[self.arm_idx]
        jv[:, self.arm_idx] = 0.0
        s = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s, vel_w, syaw_all)
        scan = height_scan(self.w_flat, 0.5, s, self.w_grid, self.stand)
        ao = actor_obs(s, cmd, self.w_last, scan)
        if self.w_foot_scan:
            fpos = self.site[:, self.foot_sids]
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], lambda x, y: torch.zeros_like(x), self.site_z0)], dim=1)
        return ao

    def _active_tip_and_held(self) -> tuple[torch.Tensor, torch.Tensor]:
        lpalm = self.site[:, self.grasp_sids[0]]
        rpalm = self.site[:, self.grasp_sids[1]]
        b_tip = self.site[:, self.tool_tip_sids[0]]
        b_grip = self.site[:, self.tool_grip_sids[0]]
        bow_tip = self.site[:, self.tool_tip_sids[1]]
        bow_grip = self.site[:, self.tool_grip_sids[1]]
        sw_tip = self.site[:, self.tool_tip_sids[2]]
        sw_grip = self.site[:, self.tool_grip_sids[2]]
        pearl_p = self.qpos[:, self.pq:self.pq + 3]

        held_0 = (b_grip - rpalm).norm(dim=1) < 0.14
        held_1 = (bow_grip - lpalm).norm(dim=1) < 0.14
        held_2 = self.phase_flag | ((pearl_p - rpalm).norm(dim=1) < 0.12)
        held_3 = (sw_grip - rpalm).norm(dim=1) < 0.14

        m0 = self.task == T_BUCKET_POUR
        m1 = self.task == T_BOW_SHOOT
        m2 = self.task == T_PEARL_THROW
        tip = torch.where(m0[:, None], b_tip, torch.where(m1[:, None], bow_tip, torch.where(m2[:, None], pearl_p, sw_tip)))
        held = torch.where(m0, held_0, torch.where(m1, held_1, torch.where(m2, held_2, held_3)))
        return tip, held

    def _observe(self) -> torch.Tensor:
        q_root = self.qpos[:, 3:7]
        p_root = self.qpos[:, :3]
        ang = quat_rotate_inverse(q_root, self.qvel[:, 3:6]) * 0.25
        grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev).expand(self.n, 3))
        jq = self.qpos[:, self.qadr] - self.default_q
        jv = self.qvel[:, self.vadr] * 0.05
        hq = self.qpos[:, self.hand_qadr] / self.hand_closed.clamp(min=1e-4)
        hv = self.qvel[:, self.hand_vadr] * 0.1
        touch = torch.log1p(self.sdata[:, self.touch_adr].clamp(min=0.0)) * 0.25
        # Pad task one-hot to 6 slots to keep exact OBS_DIM == 179 compatibility with gold_w4_amp_tools_6skill!
        t_oh = torch.nn.functional.one_hot(self.task, 6).float()

        tip_w, held_b = self._active_tip_and_held()
        tgt_w = self.target_pos
        tgt_b = quat_rotate_inverse(q_root, tgt_w - p_root).clamp(-5.0, 5.0)
        lpalm_b = quat_rotate_inverse(q_root, tgt_w - self.site[:, self.grasp_sids[0]]).clamp(-4.0, 4.0)
        rpalm_b = quat_rotate_inverse(q_root, tgt_w - self.site[:, self.grasp_sids[1]]).clamp(-4.0, 4.0)
        tip_b = quat_rotate_inverse(q_root, tgt_w - tip_w).clamp(-4.0, 4.0)
        dy = self.target_yaw - self._cur_yaw()
        yc = torch.stack([torch.cos(dy), torch.sin(dy)], dim=1)

        prog = torch.stack([
            self.hits.float() / 3.0,
            self.armed.float(),
            self.phase_flag.float(),
            self.lunge_active.float(),
        ], dim=1)
        ph = (self.step_cnt.float() * self.dt) * (2.0 * math.pi / 1.04)
        ph_sc = torch.stack([torch.sin(ph), torch.cos(ph)], dim=1)

        obs = torch.cat([
            ang, grav, jq, jv, hq, hv, touch, self.last_pol_act, t_oh,
            tgt_b, lpalm_b, rpalm_b, tip_b, held_b.float()[:, None], yc, prog, ph_sc,
        ], dim=1)
        assert obs.shape[1] == self.obs_dim
        return obs

    def step(self, pol_act: torch.Tensor):
        pol_act = pol_act.clamp(-2.5, 2.5)
        prev_act = self.last_pol_act.clone()
        self.last_pol_act = pol_act.clone()
        cur_yaw = self._cur_yaw()
        amp_prev = self.amp_feat_now()

        # ---- Update dynamic Hostile Enderman/Blaze orbit + telegraphed lunge cycle (Task 3) ----
        m3 = self.task == T_HOSTILE_COMBAT
        if bool(m3.any()):
            self.mob_angle = torch.where(m3, self.mob_angle + self.mob_omega * self.dt, self.mob_angle)
            flip = m3 & (self.mob_angle.abs() > 1.15)
            self.mob_omega = torch.where(flip, -self.mob_omega, self.mob_omega)
            t_sec = self.step_cnt.float() * self.dt
            # Periodic 2.4s cycle: 1.5s circling at r=1.16m -> 0.9s RED-TELEGRAPH LUNGE to r=0.58m!
            cyc_t = t_sec % 2.4
            lunge_on = m3 & (t_sec > 1.0) & (cyc_t > 1.50) & (~self.success)
            self.lunge_active = lunge_on
            lunge_wave = torch.sin(math.pi * ((cyc_t - 1.50) / 0.90).clamp(0.0, 1.0))
            mob_r = torch.where(lunge_on, 1.24 - 0.62 * lunge_wave, 1.12 + 0.10 * torch.sin(t_sec * 1.4))
            sx3, sy3 = W5_STATIONS[T_HOSTILE_COMBAT]
            mx3 = sx3 + mob_r * torch.cos(self.mob_angle)
            my3 = sy3 + mob_r * torch.sin(self.mob_angle)
            self.mpos[:, self.mid_hmob, 0] = torch.where(m3, mx3, self.mpos[:, self.mid_hmob, 0])
            self.mpos[:, self.mid_hmob, 1] = torch.where(m3, my3, self.mpos[:, self.mid_hmob, 1])
            self.mpos[:, self.mid_danger, 0] = torch.where(lunge_on, mx3, self.mpos[:, self.mid_danger, 0])
            self.mpos[:, self.mid_danger, 1] = torch.where(lunge_on, my3, self.mpos[:, self.mid_danger, 1])
            self.mpos[:, self.mid_danger, 2] = torch.where(lunge_on, torch.full_like(mx3, 0.025), torch.full_like(mx3, PARK_Z))
            p_r = self.qpos[:, :2]
            self.target_pos[:, 0] = torch.where(m3, mx3, self.target_pos[:, 0])
            self.target_pos[:, 1] = torch.where(m3, my3, self.target_pos[:, 1])
            self.target_pos[:, 2] = torch.where(m3, torch.full_like(mx3, 1.06), self.target_pos[:, 2])
            self.target_yaw = torch.where(m3, torch.atan2(my3 - p_r[:, 1], mx3 - p_r[:, 0]), self.target_yaw)

        # 1. Decode locomotion & human squat/waist commands (generous lateral strafe for hostile dodge!)
        vx_b = (0.85 * torch.tanh(pol_act[:, 0])).clamp(-0.65, 0.85)
        vy_b = (0.65 * torch.tanh(pol_act[:, 1])).clamp(-0.65, 0.65)
        dyaw = (0.85 * torch.tanh(pol_act[:, 2])).clamp(-0.85, 0.85)
        speed_b = torch.hypot(vx_b, vy_b)
        move_m = speed_b > 0.14
        vx_b = torch.where(move_m, vx_b, torch.zeros_like(vx_b))
        vy_b = torch.where(move_m, vy_b, torch.zeros_like(vy_b))
        cy, sy = torch.cos(cur_yaw), torch.sin(cur_yaw)
        vel_w = torch.stack([cy * vx_b - sy * vy_b, sy * vx_b + cy * vy_b], dim=1)
        des_yaw = cur_yaw + dyaw

        max_sq = torch.where(self.task == T_BUCKET_POUR, 0.72, 0.35)
        allow_sq = (speed_b < 0.38) if True else (~move_m)
        sq_t = torch.where(allow_sq, max_sq * torch.tanh(pol_act[:, 3]).clamp(min=0.0), torch.zeros_like(pol_act[:, 3]))
        pt_t = torch.where(allow_sq, 0.30 * torch.tanh(pol_act[:, 4]), torch.zeros_like(pol_act[:, 4])).clamp(-0.14, 0.40)
        self.squat_cur = self.squat_cur + (sq_t - self.squat_cur).clamp(-0.025, 0.025)
        self.pitch_cur = self.pitch_cur + (pt_t - self.pitch_cur).clamp(-0.018, 0.018)

        with torch.no_grad():
            wo = self._walker_obs(vel_w, des_yaw)
            self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
            wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
            w_body = wd.mean.clamp(-10.0, 10.0)
            self.w_last = w_body.clone()

        body_act = w_body + self._leg_offset()
        up_cmd = pol_act[:, 5:20].clone()
        m0 = self.task == T_BUCKET_POUR
        m1 = self.task == T_BOW_SHOOT
        m2 = self.task == T_PEARL_THROW
        if bool(m0.any()):
            up_cmd[m0, 8:15] = up_cmd[m0, 8:15] + self.bucket_r_act[None, :]
        if bool(m1.any()):
            up_cmd[m1, 1:8] = up_cmd[m1, 1:8] + self.bow_l_act[None, :]
            up_cmd[m1, 8:15] = up_cmd[m1, 8:15] + self.bow_r_act[None, :]
        if bool(m2.any()):
            up_cmd[m2, 8:15] = up_cmd[m2, 8:15] + self.pearl_r_act[None, :]
        if bool(m3.any()):
            up_cmd[m3, 8:15] = up_cmd[m3, 8:15] + self.sword_r_act[None, :]
        body_act[:, self.up_idx] = up_cmd

        # Hand commands: Phase-4 centered grip on held tool hand; crisp open/close eigengrasp on release hand!
        l_tool_01 = (self.tool_hold_cmd[None, :] + 0.22 * torch.tanh(pol_act[:, 20:26])).clamp(0.0, 1.0)
        l_tool = (2.0 * l_tool_01 - 1.0).clamp(-1.0, 1.0)
        l_free = (0.75 * pol_act[:, 20:21] + 0.25 * pol_act[:, 20:26]).clamp(-1.0, 1.0)
        l_hand = torch.where(m1[:, None], l_tool, l_free)

        r_tool_01 = (self.tool_hold_cmd[None, :] + 0.22 * torch.tanh(pol_act[:, 26:32])).clamp(0.0, 1.0)
        r_tool = (2.0 * r_tool_01 - 1.0).clamp(-1.0, 1.0)
        r_raw = 0.75 * pol_act[:, 26:27] + 0.25 * pol_act[:, 26:32]
        r_bias = torch.where(m1[:, None], torch.zeros_like(r_raw), torch.full_like(r_raw, 0.52))
        r_item = torch.tanh(2.0 * r_raw + r_bias).clamp(-1.0, 1.0)
        r_is_tool = m0 | m3
        r_hand = torch.where(r_is_tool[:, None], r_tool, r_item)
        hand_cmd = torch.cat([l_hand, r_hand], dim=1)

        body_f, hand_f = self.filt(torch.cat([body_act, hand_cmd], dim=1))
        q_tgt = (self.default_q + body_f * self.scale).clamp(self.lo, self.hi)
        self.ctrl[:, :NB] = q_tgt
        self.ctrl[:, self.hand_act] = self._hand_targets(hand_f)

        hmob_peak = torch.zeros(self.n, device=self.dev)
        with wp.ScopedDevice(self.sim.device):
            for _ in range(self.decim):
                mjw.step(self.sim.m, self.sim.d)
                hmob_peak = torch.maximum(hmob_peak, self.sdata[:, self.sadr_hmob].nan_to_num(0.0, 1e4, 0.0))

        bad_sim = (
            (~torch.isfinite(self.qpos).all(dim=1))
            | (~torch.isfinite(self.qvel).all(dim=1))
            | (self.qpos[:, :3].abs().amax(dim=1) > 25.0)
            | (self.qvel[:, :6].abs().amax(dim=1) > 50.0)
        )
        if bool(bad_sim.any()):
            b_ids = bad_sim.nonzero(as_tuple=False).squeeze(-1)
            self.qpos[b_ids] = self.init_qpos[None, :]
            self.qvel[b_ids] = 0.0
            self.sim.kinematics()

        self.step_cnt += 1
        amp_next = self.amp_feat_now().nan_to_num(0.0, 10.0, -10.0)
        amp_trans = torch.cat([amp_prev.nan_to_num(0.0, 10.0, -10.0), amp_next], dim=-1)
        self.prev_amp_feat = amp_next

        p_root = self.qpos[:, :3]
        q_root = self.qpos[:, 3:7]
        grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev).expand(self.n, 3))
        upright = (-grav[:, 2]).clamp(-1.0, 1.0)
        min_z = torch.where(m0, 0.36, 0.48)
        fell = (p_root[:, 2] < min_z) | (upright < 0.65)

        tip_pos, held_now = self._active_tip_and_held()
        tip_spd = (tip_pos - self.prev_tip).norm(dim=1) / self.dt
        self.prev_tip = tip_pos.clone()
        rpalm = self.site[:, self.grasp_sids[1]]
        rpalm_v = (rpalm - self.prev_rpalm) / self.dt
        self.prev_rpalm = rpalm.clone()
        lpalm = self.site[:, self.grasp_sids[0]]

        act_rate = (pol_act - prev_act).square().mean(dim=1)
        is_held_tool = m0 | m1 | m3
        rew = (
            0.35 * upright * self.dt
            + 0.75 * is_held_tool.float() * held_now.float() * (~fell).float() * self.dt
            - 0.26 * act_rate * self.dt
            - 0.04 * pol_act[:, 5:20].square().mean(dim=1) * self.dt
        )
        dropped_now = is_held_tool & (~held_now)
        rew = rew - 2.2 * dropped_now.float() * self.dt

        self.since_hit += 1
        jq_all = self.qpos[:, self.qadr]
        waist_yaw_q = jq_all[:, WAIST_YAW_IDX]
        r_sh_pitch_q = jq_all[:, R_ARM_IDX[0]]
        r_open = (1.0 - hand_f[:, 8:12].mean(dim=1)).clamp(0.0, 1.0)
        r_close = hand_f[:, 8:12].mean(dim=1).clamp(0.0, 1.0)

        rem_bonus = 0.085 * (self.max_steps - self.step_cnt).clamp(min=0).float()

        # ---- TASK 0: BUCKET_POUR (SQUAT & DIP WATER -> LIFT -> POUR INTO LAVA BASIN TO CAST OBSIDIAN!) ----
        if bool(m0.any()):
            stx, sty = W5_STATIONS[T_BUCKET_POUR]
            w_xyz = torch.tensor([stx, sty - 0.34, 0.46], device=self.dev)
            l_xyz = torch.tensor([stx, sty + 0.38, 0.62], device=self.dev)
            # Update target dynamically: water source before filled -> lava cast basin after filled!
            self.target_pos = torch.where((m0 & self.phase_flag)[:, None], l_xyz[None, :], torch.where(m0[:, None], w_xyz[None, :], self.target_pos))

            b_mouth = self.site[:, self.tool_tip_sids[0]]
            b_bot = self.site[:, self.bucket_bot_sid]
            b_axis = b_mouth - b_bot
            b_up_z = b_axis[:, 2] / b_axis.norm(dim=1).clamp(min=1e-4)  # +1 upright, <0.62 tilted pour!

            d_water = (b_bot - w_xyz[None, :]).norm(dim=1)
            dipping = m0 & (~fell) & held_now & (~self.phase_flag) & ((b_bot[:, :2] - w_xyz[:2][None, :]).norm(dim=1) < 0.42) & (b_bot[:, 2] < 0.58) & (b_mouth[:, 2] < 0.72) & (b_up_z > 0.12)
            self.phase_cnt = torch.where(dipping, self.phase_cnt + 1, torch.where(m0 & (~self.phase_flag), torch.zeros_like(self.phase_cnt), self.phase_cnt))
            just_filled = m0 & (~self.phase_flag) & (self.phase_cnt >= 4)
            self.phase_flag |= just_filled
            self.phase_cnt = torch.where(just_filled, torch.zeros_like(self.phase_cnt), self.phase_cnt)
            self.hits = torch.where(just_filled, torch.ones_like(self.hits), self.hits)

            # Sync visual blue water orb inside bucket when filled and not yet cast!
            show_water = m0 & self.phase_flag & (~self.success)
            self.mpos[:, self.mid_water_orb] = torch.where(
                show_water[:, None], 0.5 * (b_mouth + b_bot),
                torch.where(m0[:, None], torch.tensor([stx, sty, PARK_Z], device=self.dev)[None, :], self.mpos[:, self.mid_water_orb]),
            )

            d_lava_xy = (b_mouth[:, :2] - l_xyz[:2][None, :]).norm(dim=1)
            d_lava_3d = (b_mouth - l_xyz[None, :]).norm(dim=1)
            pouring = m0 & (~fell) & held_now & self.phase_flag & (~self.success) & (d_lava_xy < 0.44) & (b_mouth[:, 2] > 0.30) & (b_mouth[:, 2] < 1.05) & (b_up_z < 0.62)
            self.phase_cnt = torch.where(pouring, self.phase_cnt + 1, torch.where(m0 & self.phase_flag & (~self.success), torch.zeros_like(self.phase_cnt), self.phase_cnt))
            just_cast = m0 & self.phase_flag & (~self.success) & (self.phase_cnt >= 4)
            self.success |= just_cast
            self.hits = torch.where(just_cast, torch.full_like(self.hits, 3), self.hits)
            if bool(just_cast.any()):
                jc = just_cast.nonzero(as_tuple=False).squeeze(-1)
                self.mpos[jc, self.mid_obs_blk, 2] = 0.44  # Real dark-purple Obsidian block cast!

            d_st0 = ((p_root[:, 0] - (stx - 0.56)) ** 2 + (p_root[:, 1] - sty) ** 2).sqrt()
            tilt_rew = (0.78 - b_up_z).clamp(0.0, 1.0)
            r0 = (
                1.2 * torch.exp(-2.0 * d_st0) * self.dt
                + 4.5 * (~self.phase_flag).float() * held_now.float() * torch.exp(-2.6 * d_water) * self.dt
                + 6.0 * dipping.float() * self.dt
                + 20.0 * just_filled.float()
                + 5.0 * self.phase_flag.float() * (~self.success).float() * held_now.float() * torch.exp(-2.4 * d_lava_3d) * self.dt
                + 4.0 * (self.phase_flag & (d_lava_xy < 0.48) & (~self.success)).float() * tilt_rew * self.dt
                + 7.0 * pouring.float() * self.dt
                + (34.0 + rem_bonus) * just_cast.float()
            )
            rew = torch.where(m0, rew + r0, rew)

        # ---- TASK 1: BOW_SHOOT (LEFT HAND AIMS REAL BOW -> RIGHT HAND DRAWS & RELEASES BALLISTIC ARROW INTO END CRYSTAL!) ----
        if bool(m1.any()):
            bow_grip = self.site[:, self.tool_grip_sids[1]]
            bow_tip = self.site[:, self.tool_tip_sids[1]]
            bow_nock = self.site[:, self.bow_nock_sid]
            bow_aim = bow_tip - bow_grip
            bow_aim = bow_aim / bow_aim.norm(dim=1, keepdim=True).clamp(min=1e-4)
            to_crys = self.target_pos - bow_grip
            to_crys_dir = to_crys / to_crys.norm(dim=1, keepdim=True).clamp(min=1e-4)
            aim_cos = (bow_aim * to_crys_dir).sum(dim=1).clamp(-1.0, 1.0)

            # Right-hand draw vector behind bow grip along -bow_aim!
            rel_r = rpalm - bow_grip
            draw_proj = -(rel_r * bow_aim).sum(dim=1)  # positive = right hand pulled back behind bow!
            draw_lat = (rel_r + draw_proj[:, None] * bow_aim).norm(dim=1)
            bow_raised = (bow_grip[:, 2] > 0.88) & (aim_cos > 0.68)

            # Show nocked arrow cleanly between bow grip & right hand before launch!
            nocked = m1 & (~self.arrow_flying) & held_now
            if bool(nocked.any()):
                ni = nocked.nonzero(as_tuple=False).squeeze(-1)
                a_dir = bow_aim[ni]
                a_pos = bow_grip[ni] + 0.06 * a_dir
                yaw_a = torch.atan2(a_dir[:, 1], a_dir[:, 0])
                pit_a = -torch.asin(a_dir[:, 2].clamp(-0.98, 0.98))
                cy_a, sy_a = torch.cos(0.5 * yaw_a), torch.sin(0.5 * yaw_a)
                cp_a, sp_a = torch.cos(0.5 * pit_a), torch.sin(0.5 * pit_a)
                q_a = torch.stack([cy_a * cp_a, -sy_a * sp_a, cy_a * sp_a, sy_a * cp_a], dim=-1)
                self.qpos[ni, self.aq:self.aq + 3] = a_pos
                self.qpos[ni, self.aq + 3:self.aq + 7] = q_a
                self.qvel[ni, self.av:self.av + 6] = 0.0

            drawing = m1 & (~fell) & held_now & (~self.arrow_flying) & bow_raised & (draw_proj > 0.20) & (draw_lat < 0.30) & (r_close > 0.45)
            self.phase_cnt = torch.where(drawing, self.phase_cnt + 1, torch.where(m1 & (~self.phase_flag), (self.phase_cnt - 1).clamp(min=0), self.phase_cnt))
            just_drawn = m1 & (~self.phase_flag) & (self.phase_cnt >= 4)
            self.phase_flag |= just_drawn
            self.hits = torch.where(just_drawn, torch.ones_like(self.hits), self.hits)

            # Release right fingers while drawn & aimed -> launch REAL ballistic free-body arrow!
            just_shot = m1 & (~fell) & held_now & self.phase_flag & (~self.arrow_flying) & (r_open > 0.34) & (aim_cos > 0.74)
            if bool(just_shot.any()):
                js = just_shot.nonzero(as_tuple=False).squeeze(-1)
                self.arrow_flying[js] = True
                self.hits[js] = 2
                # Real gravity-arc ballistic launch along bow aim direction with gravity elevation compensation!
                spd_a = (15.0 + 6.0 * (draw_proj[js] / 0.50).clamp(0.4, 1.2))
                dir_l = (0.72 * bow_aim[js] + 0.28 * to_crys_dir[js])
                dir_l[:, 2] = (dir_l[:, 2] + 0.08).clamp(-0.5, 0.95)
                dir_l = dir_l / dir_l.norm(dim=1, keepdim=True).clamp(min=1e-4)
                self.qvel[js, self.av:self.av + 3] = dir_l * spd_a[:, None]
                self.qvel[js, self.av + 3:self.av + 6] = 0.0

            # Check physical arrow impact with glowing End Crystal!
            arr_p = self.qpos[:, self.aq:self.aq + 3]
            d_arr_crys = (arr_p - self.target_pos).norm(dim=1)
            hit_crys = m1 & self.arrow_flying & (~self.success) & (d_arr_crys < 0.62)
            if bool(hit_crys.any()):
                hc = hit_crys.nonzero(as_tuple=False).squeeze(-1)
                self.success[hc] = True
                self.hits[hc] = 3
                self.mpos[hc, self.mid_crystal, 2] = PARK_Z  # End Crystal shattered!

            # Target draw anchor point 0.40m behind bow grip along -bow_aim
            draw_tgt = bow_grip - 0.40 * bow_aim
            d_r_draw = (rpalm - draw_tgt).norm(dim=1)
            r1 = (
                1.2 * held_now.float() * (bow_grip[:, 2] - 0.70).clamp(0.0, 0.45) * self.dt
                + 2.8 * held_now.float() * aim_cos.clamp(min=0.0).square() * self.dt
                + 3.0 * (~self.phase_flag).float() * held_now.float() * torch.exp(-3.0 * d_r_draw) * r_close * self.dt
                + 5.5 * drawing.float() * self.dt
                + 18.0 * just_drawn.float()
                + 6.5 * (self.phase_flag & (~self.arrow_flying)).float() * r_open * (aim_cos > 0.74).float() * self.dt
                + 18.0 * just_shot.float()
                + 3.5 * self.arrow_flying.float() * (~self.success).float() * torch.exp(-0.9 * d_arr_crys) * self.dt
                + (36.0 + rem_bonus) * hit_crys.float()
            )
            rew = torch.where(m1, rew + r1, rew)

        # ---- TASK 2: PEARL_THROW (REAL FREE-BODY ENDER PEARL OVERHAND THROW INTO TARGET RING!) ----
        if bool(m2.any()):
            pearl_p = self.qpos[:, self.pq:self.pq + 3]
            pearl_v = self.qvel[:, self.pv:self.pv + 3]
            d_palm_p = (rpalm - pearl_p).norm(dim=1)
            to_ring_xy = self.target_pos[:, :2] - p_root[:, :2]
            ring_dir = to_ring_xy / to_ring_xy.norm(dim=1, keepdim=True).clamp(min=1e-4)

            # Phase A: Wind-up holding pearl (arm raised!)
            holding_p = (~self.phase_flag) & (d_palm_p < 0.10)
            wound_p = m2 & holding_p & (~self.armed) & ((r_sh_pitch_q < -0.45) | (rpalm[:, 2] > 1.04))
            self.armed |= wound_p
            self.hits = torch.where(wound_p, torch.ones_like(self.hits), self.hits)

            # Phase B: Physical finger release while swinging arm forward/upward!
            r_fwd_v = (rpalm_v[:, 0] * ring_dir[:, 0] + rpalm_v[:, 1] * ring_dir[:, 1])
            released_now = m2 & (~self.phase_flag) & (d_palm_p > 0.085) & (r_open > 0.35)
            self.phase_flag |= released_now
            p_fwd_v = (pearl_v[:, 0] * ring_dir[:, 0] + pearl_v[:, 1] * ring_dir[:, 1])
            good_throw = released_now & (p_fwd_v > 1.6)
            self.hits = torch.where(good_throw, torch.full_like(self.hits, 2), self.hits)

            # Check real ballistic landing / pass inside glowing target ring!
            d_p_ring = (pearl_p[:, :2] - self.target_pos[:, :2]).norm(dim=1)
            p_travel = (pearl_p[:, :2] - self.pearl_start_xy).norm(dim=1)
            d_prog = (self.pearl_best_dist - d_p_ring).clamp(min=0.0) * (self.phase_flag & (p_travel > 0.45) & (pearl_p[:, 2] > 0.12)).float()
            self.pearl_best_dist = torch.where(m2 & self.phase_flag, torch.minimum(self.pearl_best_dist, d_p_ring), self.pearl_best_dist)
            in_ring = m2 & self.phase_flag & (~self.success) & (p_travel > 1.6) & (d_p_ring < 0.90) & (pearl_p[:, 2] < 0.55)
            self.success |= in_ring
            self.hits = torch.where(in_ring, torch.full_like(self.hits, 3), self.hits)
            dropped_at_feet = m2 & (pearl_p[:, 2] < 0.20) & (p_travel < 1.1)

            r2 = (
                1.5 * holding_p.float() * (~self.armed).float() * (rpalm[:, 2] - 0.72).clamp(0.0, 0.50) * self.dt
                + 8.0 * wound_p.float()
                + 2.8 * (holding_p & self.armed).float() * (r_fwd_v.clamp(0.0, 4.5) + rpalm_v[:, 2].clamp(0.0, 3.0)) * self.dt
                + 3.5 * (holding_p & self.armed & (r_fwd_v > 1.6)).float() * r_open * self.dt
                + 14.0 * good_throw.float()
                + 6.0 * d_prog
                + (34.0 + rem_bonus) * in_ring.float()
                - 3.5 * dropped_at_feet.float() * self.dt
            )
            rew = torch.where(m2, rew + r2, rew)

        # ---- TASK 3: HOSTILE_COMBAT (REAL IRON SWORD vs LUNGING ENDERMAN/BLAZE — STRAFE DODGE + 3 COUNTER-STRIKES!) ----
        if bool(m3.any()):
            mob_xy = self.mpos[:, self.mid_hmob, :2]
            d_mob = (p_root[:, :2] - mob_xy).norm(dim=1)
            yaw_to_mob = torch.atan2(mob_xy[:, 1] - p_root[:, 1], mob_xy[:, 0] - p_root[:, 0])
            yaw_err = torch.atan2(torch.sin(cur_yaw - yaw_to_mob), torch.cos(cur_yaw - yaw_to_mob)).abs()
            d_tip = (tip_pos - self.target_pos).norm(dim=1)

            # Lunge evasion: during active lunge, step cleanly outside d_mob >= 0.94m!
            got_hit = self.lunge_active & (d_mob < 0.86)
            dodged_ok = self.lunge_active & (d_mob >= 0.94)
            self.lunge_hits_taken = torch.where(got_hit, self.lunge_hits_taken + 1, self.lunge_hits_taken)

            des_sp = torch.where(self.lunge_active, torch.full_like(d_mob, 1.25), torch.full_like(d_mob, 1.04))
            d_spacing = (d_mob - des_sp).abs()
            wound_3 = (self.since_hit >= 18) & (d_tip > 0.45) & ((r_sh_pitch_q < -0.72) | (waist_yaw_q.abs() > 0.22) | (tip_pos[:, 2] > 1.22))
            just_arm3 = m3 & (~self.armed) & wound_3 & held_now & (~fell) & (self.hits < 3)
            self.armed = torch.where(m3 & wound_3, torch.ones_like(self.armed), self.armed)
            hit_now = m3 & (~fell) & held_now & self.armed & (hmob_peak > 20.0) & (tip_spd > 2.3) & (self.hits < 3)
            self.hits = torch.where(hit_now, self.hits + 1, self.hits)
            self.armed = torch.where(hit_now, torch.zeros_like(self.armed), self.armed)
            self.since_hit = torch.where(hit_now, torch.zeros_like(self.since_hit), self.since_hit)
            just_won3 = hit_now & (self.hits == 3)
            self.success |= just_won3

            in_range = (d_spacing < 0.42).float()
            wind_sh3 = 0.6 * d_tip.clamp(0.0, 0.55) + 0.6 * (tip_pos[:, 2] - 0.85).clamp(0.0, 0.50) + 0.6 * waist_yaw_q.abs().clamp(0.0, 0.55)
            r3 = (
                1.4 * torch.exp(-2.2 * d_spacing) * torch.exp(-2.0 * yaw_err) * self.dt
                + 2.5 * dodged_ok.float() * self.dt
                - 5.5 * got_hit.float() * self.dt
                + 0.7 * in_range * held_now.float() * (~self.armed).float() * wind_sh3 * self.dt
                + 2.8 * in_range * just_arm3.float()
                + 2.8 * in_range * held_now.float() * self.armed.float() * torch.exp(-2.4 * d_tip) * self.dt
                + 0.12 * in_range * held_now.float() * self.armed.float() * hmob_peak.clamp(max=60.0) * (tip_spd > 1.5).float() * self.dt
                + 11.0 * hit_now.float()
                + (30.0 + rem_bonus) * just_won3.float()
            )
            rew = torch.where(m3, rew + r3, rew)

        # Termination
        self.succ_ticks = torch.where(self.success, self.succ_ticks + 1, torch.zeros_like(self.succ_ticks))
        done_succ = self.success & (self.succ_ticks >= (self.eval_hold_ticks if self.eval_hold_ticks > 0 else 15))
        timeout = self.step_cnt >= self.max_steps
        self.drop_ticks = torch.where(dropped_now, self.drop_ticks + 1, torch.where(is_held_tool, torch.zeros_like(self.drop_ticks), self.drop_ticks))
        done_drop = is_held_tool & (self.drop_ticks >= 25)
        rew = torch.where(fell, rew - 6.0, rew)
        rew = torch.where(done_drop, rew - 4.0, rew)
        rew = torch.where(bad_sim, torch.full_like(rew, -2.0), rew).nan_to_num(0.0, 50.0, -50.0)
        done = fell | done_succ | timeout | done_drop | bad_sim

        info = {
            "task": self.task.clone(),
            "success": self.success.clone(),
            "fell": fell.clone(),
            "timeout": timeout.clone(),
            "hits": self.hits.clone(),
            "held": held_now.clone(),
            "amp_trans": amp_trans,
            "hmob_peak": hmob_peak,
            "tip_spd": tip_spd,
            "lunge_hits": self.lunge_hits_taken.clone(),
        }

        if bool(done.any()):
            d_ids = done.nonzero(as_tuple=False).squeeze(-1)
            self._reset_ids(d_ids)

        obs = self._observe().nan_to_num(0.0, 10.0, -10.0)
        if bool(done.any()):
            self.hist[d_ids] = obs[d_ids, None, :]
            self.prev_amp_feat[d_ids] = self.amp_feat_now()[d_ids]
        not_d = ~done
        if bool(not_d.any()):
            self.hist[not_d] = torch.cat([self.hist[not_d, 1:], obs[not_d, None, :]], dim=1)

        return self.hist.clone(), rew, done.float(), timeout.float(), info
