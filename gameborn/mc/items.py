"""Minecraft items as physical objects: tools with a handle and a head, and blocks that have come loose.

Each function returns an `add(spec)` callable for `spec.build(add=...)`. Sizes are in metres at the world scale
(`BLOCK_METRES` per block); masses come from real material densities.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..spec import BLOCK_METRES
from .data import McData

# tier -> (head material density kg/m^3, colour)
TIERS = {"plastic": (350.0, (0.25, 0.78, 0.85, 1)), "wooden": (600.0, (0.55, 0.40, 0.22, 1)), "stone": (2600.0, (0.5, 0.5, 0.5, 1)),
         "copper": (8960.0, (0.80, 0.45, 0.30, 1)), "iron": (7870.0, (0.85, 0.85, 0.85, 1)),
         "golden": (19300.0, (0.95, 0.80, 0.25, 1)), "diamond": (3500.0, (0.35, 0.90, 0.85, 1)),
         "netherite": (9000.0, (0.25, 0.22, 0.25, 1))}
WOOD = 600.0
# kind -> (handle length m, head boxes as (centre along handle from its far end, half sizes x y z) in metres)
# The handle runs along local z, grip end at z = 0; x is the swing direction.
TOOLS = {
    "pickaxe": (0.60, [((0.0, 0.0, 0.57), (0.20, 0.012, 0.022))]),
    "axe": (0.55, [((0.05, 0.0, 0.48), (0.06, 0.010, 0.07))]),
    "shovel": (0.70, [((0.0, 0.0, 0.78), (0.055, 0.006, 0.09))]),
    "hoe": (0.60, [((0.05, 0.0, 0.58), (0.07, 0.010, 0.02))]),
    "sword": (0.14, [((0.0, 0.0, 0.16), (0.07, 0.008, 0.012)), ((0.0, 0.0, 0.50), (0.025, 0.004, 0.33))]),
}
HANDLE_RADIUS = 0.016


def parse_tool(item: str) -> tuple[str, str] | None:
    """'iron_pickaxe' -> ('iron', 'pickaxe'); None if the item is not a tool we model."""
    tier, _, kind = item.removeprefix("minecraft:").partition("_")
    return (tier, kind) if tier in TIERS and kind in TOOLS else None


def tool(item: str, pos, quat=(1.0, 0.0, 0.0, 0.0), name: str | None = None):
    """A free-floating tool, e.g. tool('iron_pickaxe', (0.5, 0, 1.0))."""
    parsed = parse_tool(item)
    if parsed is None:
        raise ValueError(f"{item!r} is not a modelled tool")
    tier, kind = parsed
    density, colour = TIERS[tier]
    length, heads = TOOLS[kind]

    def add(spec: mujoco.MjSpec) -> None:
        b = spec.worldbody.add_body(name=name or f"item_{item}_{len(spec.bodies)}", pos=list(pos), quat=list(quat))
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, length], size=[HANDLE_RADIUS, 0, 0],
                   density=WOOD, rgba=[0.45, 0.32, 0.18, 1], friction=[1.0, 0.005, 0.0001])
        for centre, half in heads:
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(centre), size=list(half), density=density,
                       rgba=list(colour), friction=[0.8, 0.005, 0.0001])
    return add


# Swords held in the robot's right hand: the game's sword tiers, their damage (half-hearts, Java edition) and the
# head material's density (TIERS). All tiers are the same shape, so the blade's mass, balance and inertia differ only
# through the material: a netherite blade is heavy, a wooden one light, and a solid gold one is too heavy for the G1's
# 5 N m wrist to hold level (it has to carry it close and swing from the shoulder).
SWORD_DAMAGE = {"plastic": 4.0, "wooden": 4.0, "stone": 5.0, "iron": 6.0, "golden": 4.0, "diamond": 7.0, "netherite": 8.0}
SWORD_PALM = (0.08, 0.0, 0.0)  # the right palm site on the wrist body; the blade runs along the wrist's +x


def _sword_geoms(body, tier: str, blade: float) -> None:
    """Grip (wood, centred on the palm), crossguard and blade (the tier's material). The blade is modelled as a flat
    bar of half the thickness of items' tool sword: a real blade tapers to its edges and point, and a solid bar of
    iron that size would be twice a real sword's mass. Collision-free: the arena scores hits geometrically."""
    density = TIERS[tier][0]
    kw = dict(contype=0, conaffinity=0, group=5)  # its own render group (3 holds the robot's collision shapes)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.07, 0, 0, 0.07, 0, 0], size=[HANDLE_RADIUS, 0, 0],
                  density=WOOD, rgba=[0.45, 0.32, 0.18, 1], **kw)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.09, 0, 0], size=[0.012, 0.07, 0.008], density=density,
                  rgba=list(TIERS[tier][1]), **kw)
    half = (blade - 0.10) / 2  # from just past the guard to the tip
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.10 + half, 0, 0], size=[half, 0.025, 0.002], density=density,
                  rgba=list(TIERS[tier][1]), **kw)


def held_sword(tier: str = "iron", blade: float = 0.55):
    """An `add` for spec.build: a sword of this tier fixed in the right hand, `blade` metres from the palm to the tip
    (the arena's reach, arena.BLADE). Its own body ("sword"), so its mass and inertia can be swapped per world."""
    def add(spec: mujoco.MjSpec) -> None:
        wrist = spec.body("right_wrist_yaw_link")
        _sword_geoms(wrist.add_body(name="sword", pos=list(SWORD_PALM)), tier, blade)
    return add


def sword_inertials(tiers=tuple(SWORD_DAMAGE), blade: float = 0.55) -> dict[str, tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
    """tier -> (mass kg, centre of mass and principal-axes quaternion in the sword body's frame, principal inertia),
    as MuJoCo compiles them."""
    out = {}
    for tier in tiers:
        spec = mujoco.MjSpec()
        _sword_geoms(spec.worldbody.add_body(name="sword"), tier, blade)
        m = spec.compile()
        out[tier] = (float(m.body_mass[1]), m.body_ipos[1].copy(), m.body_iquat[1].copy(), m.body_inertia[1].copy())
    return out


def loose_block(block: str, pos, data: McData, side_blocks: float = 0.25, name: str | None = None):
    """A block that has been mined loose: a cube `side_blocks` of a block across, with the real material's density.
    (A full cubic block of stone at this scale would weigh about a tonne; the game's dropped item is a quarter-size
    cube, and that is what a robot carries.)"""
    side = side_blocks * BLOCK_METRES
    density = data.density(block)

    def add(spec: mujoco.MjSpec) -> None:
        b = spec.worldbody.add_body(name=name or f"loose_{block}_{len(spec.bodies)}", pos=list(pos))
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[side / 2] * 3, density=density,
                   friction=[data.friction(data.state_id(block)), 0.005, 0.0001], rgba=[0.6, 0.6, 0.6, 1])
    return add


def mass_of(item_or_block: str, data: McData, side_blocks: float = 0.25) -> float:
    """Mass in kg of a tool or of a loose block, without building a model."""
    parsed = parse_tool(item_or_block)
    if parsed is None:
        return data.density(item_or_block) * (side_blocks * BLOCK_METRES) ** 3
    tier, kind = parsed
    length, heads = TOOLS[kind]
    handle = WOOD * (np.pi * HANDLE_RADIUS**2 * length + 4 / 3 * np.pi * HANDLE_RADIUS**3)
    return float(handle + sum(TIERS[tier][0] * 8 * h[0] * h[1] * h[2] for _, h in heads))


# BrainCo Revo2 Touch 5-fingered dexterous hands (G1 EDU U8 hardware): 383 g per hand, 160 mm x 76 mm x 32 mm.
REVO2_MASS = 0.383


def revo2_hands(articulated: bool = False):
    """An `add` for spec.build: exact mass, CoM, and inertia of both BrainCo Revo2 Touch 5-fingered tactile hands
    mounted on left_wrist_yaw_link and right_wrist_yaw_link (383 g each, 160 x 76 x 32 mm).

    When `articulated=True`, adds actuated opposing thumb + 4 articulated fingers (with cyan tactile fingertip pads)
    driven by the policy's 2 grip commands (curling tightly around a sword hilt when grasping, splaying open on release).
    """
    kw = dict(contype=0, conaffinity=0, group=5)

    def _add_finger_act(spec: mujoco.MjSpec, jname: str) -> None:
        act = spec.add_actuator(name=jname, target=jname)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        gain, bias = np.zeros(10), np.zeros(10)
        gain[0], bias[1], bias[2] = 4.0, -4.0, -0.3
        act.gainprm, act.biasprm = gain, bias
        act.forcelimited, act.forcerange = True, [-3.0, 3.0]

    def add(spec: mujoco.MjSpec) -> None:
        for side, wrist_name, y_sgn in (("left", "left_wrist_yaw_link", -1.0), ("right", "right_wrist_yaw_link", 1.0)):
            wrist = spec.body(wrist_name)
            hb = wrist.add_body(name=f"revo2_{side}_hand", pos=[0.08, 0.0, 0.0])
            if not articulated:
                hb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, 0.0], size=[0.080, 0.016, 0.038],
                            mass=REVO2_MASS, rgba=[0.18, 0.20, 0.23, 1.0], **kw)
                continue
            # Palm shell (0.263 kg) + tactile inner palm pad
            hb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.015, 0.0, 0.0], size=[0.045, 0.014, 0.036],
                        mass=0.263, rgba=[0.17, 0.19, 0.22, 1.0], **kw)
            hb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.015, 0.014 * y_sgn, 0.0], size=[0.036, 0.003, 0.030],
                        mass=0.010, rgba=[0.10, 0.65, 0.80, 1.0], **kw)
            # 4 articulated fingers (index, middle, ring, pinky) curling inward around the sword hilt
            fb = hb.add_body(name=f"revo2_{side}_fingers", pos=[0.030, 0.0, 0.0])
            fj = fb.add_joint(name=f"revo2_{side}_fingers_jnt", type=mujoco.mjtJoint.mjJNT_HINGE,
                              axis=[0.0, 0.0, y_sgn], range=[0.0, 1.75], damping=0.05, armature=0.002)
            for z_off, flen in ((0.025, 0.068), (0.008, 0.074), (-0.009, 0.070), (-0.026, 0.058)):
                fb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, z_off, flen * 0.55, 0.004 * y_sgn, z_off],
                            size=[0.0065, 0, 0], mass=0.012, rgba=[0.22, 0.25, 0.29, 1.0], **kw)
                fb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[flen * 0.55, 0.004 * y_sgn, z_off, flen * 0.92, 0.022 * y_sgn, z_off],
                            size=[0.0055, 0, 0], mass=0.008, rgba=[0.18, 0.21, 0.25, 1.0], **kw)
                fb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[flen * 0.94, 0.024 * y_sgn, z_off],
                            size=[0.006, 0, 0], mass=0.002, rgba=[0.15, 0.82, 0.95, 1.0], **kw)
            _add_finger_act(spec, fj.name)
            # Opposing thumb on its own actuated hinge closing over the handle from the top side
            tb = hb.add_body(name=f"revo2_{side}_thumb", pos=[0.002, 0.014 * y_sgn, 0.032])
            tj = tb.add_joint(name=f"revo2_{side}_thumb_jnt", type=mujoco.mjtJoint.mjJNT_HINGE,
                              axis=[1.0, 0.0, 0.0], range=[0.0, 1.45], damping=0.05, armature=0.002)
            tb.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.0, 0.036, 0.016 * y_sgn, 0.010],
                        size=[0.0075, 0, 0], mass=0.018, rgba=[0.22, 0.25, 0.29, 1.0], **kw)
            tb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0.038, 0.018 * y_sgn, 0.010],
                        size=[0.007, 0, 0], mass=0.004, rgba=[0.15, 0.82, 0.95, 1.0], **kw)
            _add_finger_act(spec, tj.name)
    return add


# Two-hand-capable free-body sword geometry constants (along local +x axis)
FREE_SWORD_GRIP_R = (0.02, 0.0, 0.0)   # primary right BrainCo Revo2 hand grip site (just below guard)
FREE_SWORD_GRIP_L = (-0.11, 0.0, 0.0)  # secondary left BrainCo Revo2 hand pommel grip site (for 2-handed swings!)


def _free_sword_geoms(body, tier: str, blade: float) -> None:
    """Two-hand-capable sword with real ground collisions (contype=8, conaffinity=8) so it falls, bounces,
    and lies flat on Minecraft blocks whenever the robot fails to grasp it.
    Tapered blade geometry matches realistic arming/longsword mass (~1.15 kg iron, ~0.18 kg plastic, ~1.35 kg netherite)."""
    density = TIERS[tier][0]
    col_kw = dict(contype=8, conaffinity=8, friction=[0.8, 0.01, 0.001], group=5)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.16, 0, 0, 0.08, 0, 0], size=[0.015, 0, 0],
                  density=WOOD, rgba=[0.42, 0.28, 0.15, 1], **col_kw)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[-0.175, 0, 0], size=[0.017, 0, 0], density=density,
                  rgba=list(TIERS[tier][1]), **col_kw)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.10, 0, 0], size=[0.009, 0.068, 0.006], density=density,
                  rgba=list(TIERS[tier][1]), **col_kw)
    half = (blade - 0.11) / 2
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.11 + half, 0, 0], size=[half, 0.022, 0.0017], density=density,
                  rgba=list(TIERS[tier][1]), **col_kw)
    body.add_site(name="sword_grip_right", pos=list(FREE_SWORD_GRIP_R), size=[0.01])
    body.add_site(name="sword_grip_left", pos=list(FREE_SWORD_GRIP_L), size=[0.01])
    body.add_site(name="sword_base", pos=[0.11, 0.0, 0.0], size=[0.01])
    body.add_site(name="sword_tip", pos=[blade, 0.0, 0.0], size=[0.01])


def free_sword(tier: str = "iron", blade: float = 0.62):
    """An `add` for spec.build: an independent 6-DOF free-body sword that falls under gravity unless actively grasped
    by the robot's right and/or left BrainCo Revo2 Touch hands!"""
    def add(spec: mujoco.MjSpec) -> None:
        sb = spec.worldbody.add_body(name="sword", pos=[0.35, -0.22, 0.85])
        sb.add_freejoint(name="sword_free")
        _free_sword_geoms(sb, tier, blade)
        # Right hand primary grasp (WELD): relpose puts sword_grip_right at right palm [0.08, 0, 0] aligned with +x
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="right_wrist_yaw_link", name2="sword", active=False, name="sword_grasp_right",
            data=[0.0, 0.0, 0.0, SWORD_PALM[0] - FREE_SWORD_GRIP_R[0], 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            solref=[0.025, 1.0],
        )
        # Left hand secondary pommel grasp (CONNECT): left palm [0.08, 0, 0] <-> sword pommel FREE_SWORD_GRIP_L
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1="left_wrist_yaw_link", name2="sword", active=False, name="sword_grasp_left",
            data=[SWORD_PALM[0], SWORD_PALM[1], SWORD_PALM[2], FREE_SWORD_GRIP_L[0], FREE_SWORD_GRIP_L[1], FREE_SWORD_GRIP_L[2], 0, 0, 0, 0, 0],
            solref=[0.025, 1.0],
        )
    return add


def free_sword_inertials(tiers=tuple(SWORD_DAMAGE), blade: float = 0.62):
    out = {}
    for tier in tiers:
        spec = mujoco.MjSpec()
        _free_sword_geoms(spec.worldbody.add_body(name="sword"), tier, blade)
        m = spec.compile()
        out[tier] = (float(m.body_mass[1]), m.body_ipos[1].copy(), m.body_iquat[1].copy(), m.body_inertia[1].copy())
    return out


def free_bow():
    """An `add` for spec.build: a physical wooden recurve bow mounted in the left BrainCo Revo2 hand
    (left_wrist_yaw_link) with upper/lower curved limbs, bow_rest site, and bow_string_home site.
    Used by gameborn.ranged.BowPhysics, which applies real Hooke's-law spring tension forces onto BOTH
    left and right wrists as the right Revo2 hand draws the string back, then fires a ballistic arrow on release!"""
    def add(spec: mujoco.MjSpec) -> None:
        wrist = next((b for b in spec.bodies if b.name == "left_wrist_yaw_link"), None)
        assert wrist is not None, "free_bow requires left_wrist_yaw_link"
        bw = wrist.add_body(name="bow", pos=[0.08, 0.0, 0.0])
        kw = dict(contype=0, conaffinity=0, group=5)
        wood = [0.48, 0.31, 0.14, 1.0]
        # Riser handle held in left palm (vertical along local z)
        bw.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, -0.14, 0.0, 0.0, 0.14],
                    size=[0.015, 0, 0], mass=0.16, rgba=wood, **kw)
        # Upper curved bow limb (sweeping back toward -x)
        bw.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, 0.14, -0.06, 0.0, 0.34],
                    size=[0.012, 0, 0], mass=0.09, rgba=wood, **kw)
        bw.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.06, 0.0, 0.34, -0.15, 0.0, 0.50],
                    size=[0.009, 0, 0], mass=0.06, rgba=wood, **kw)
        # Lower curved bow limb
        bw.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0, 0.0, -0.14, -0.06, 0.0, -0.34],
                    size=[0.012, 0, 0], mass=0.09, rgba=wood, **kw)
        bw.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.06, 0.0, -0.34, -0.15, 0.0, -0.50],
                    size=[0.009, 0, 0], mass=0.06, rgba=wood, **kw)
        # Resting bowstring visual (taut line between limb tips; dynamic pulled string rendered in film!)
        bw.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.15, 0.0, -0.50, -0.15, 0.0, 0.50],
                    size=[0.003, 0, 0], mass=0.005, rgba=[0.90, 0.88, 0.82, 0.9], **kw)
        bw.add_site(name="bow_rest", pos=[0.02, 0.0, 0.02], size=[0.012])
        bw.add_site(name="bow_string_home", pos=[-0.15, 0.0, 0.0], size=[0.012])
        bw.add_site(name="bow_tip_top", pos=[-0.15, 0.0, 0.50], size=[0.008])
        bw.add_site(name="bow_tip_bot", pos=[-0.15, 0.0, -0.50], size=[0.008])
    return add
