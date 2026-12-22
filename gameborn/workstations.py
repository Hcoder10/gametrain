"""Real articulated MuJoCo workstations & physical graspable items for Unitree G1 EDU U8 + Revo2 Touch hands.

Every mechanism is simulated with real MuJoCo joints, hollow collision geometry, and free-body item physics
(compatible with both CPU MuJoCo and GPU MuJoCo-Warp):
  1. Hinged Oak Door      — 1.05m wide x 2.05m tall doorframe + articulated hinge-joint door leaf (0..105 deg) + handle
  2. Hinged Hollow Chest  — hollow wooden chest cavity + articulated hinge-joint lid (0..95 deg) + front latch
  3. 3x3 Crafting Table   — 0.732m workbench with painted 3x3 grid cells + side supply ledge + physical plank/stick items
  4. 2-Chamber Furnace    — hollow lower fuel firebox (0.14..0.36m) + stone shelf + hollow upper smelting hearth (0.44..0.66m)
  5. Breakable Tree/Ore   — physical mocap oak log / ore block that reacts to hits and shatters cleanly
  6. 4 Free-Body Items    — item_plank_a, item_plank_b, item_coal, item_ore (mjJNT_FREE, 0.12 kg, Revo2 graspable!)

All stations are laid out cleanly in a spacious workshop arena on flat ground (z = 0) with ergonomic G1 spacing.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .spec import BLOCK_METRES

B = BLOCK_METRES  # 0.7323 m (exact Minecraft block scale for 1.30m Unitree G1)

# Station centers in the workshop arena (metres, flat ground z = 0)
STATION_POS = {
    "door":      ( 2.4,  0.0, 0.0),  # Robot spawns at (1.3, 0.0) facing +x toward door at x=2.4
    "chest":     ( 0.0,  2.4, 0.0),  # Robot spawns at (-1.0, 2.4) facing +x toward chest at x=0.0
    "craft":     ( 0.0, -2.4, 0.0),  # Robot spawns at (-0.95, -2.4) facing +x toward crafting table at x=0.0
    "furnace":   (-2.6,  0.0, 0.0),  # Robot spawns at (-1.65, 0.0) facing -x toward furnace at x=-2.6
    "chop":      ( 2.4,  2.4, 0.0),  # Robot spawns at (1.45, 2.4) facing +x toward breakable oak log at x=2.4
    "build":     ( 2.4, -2.4, 0.0),  # Robot spawns at (1.3, -2.4) facing +x toward target build pad at x=2.4
    "sword":   (-2.4,  2.4, 0.0),
}

# Physical item names (4 free-body items grasped by articulated BrainCo Revo2 Touch hands!)
ITEM_NAMES = ("item_plank_a", "item_plank_b", "item_coal", "item_ore")


def workshop_arena():
    """Returns an `add(spec)` hook for `spec.build()` adding all 6 real articulated stations + 4 physical items
    + 2 Revo2 palm grasp-weld equalities."""

    def add(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        # Clean workshop floor (high visibility light slate grid + warm ambient lighting)
        spec.visual.headlight.ambient = [0.45, 0.45, 0.48]
        spec.visual.headlight.diffuse = [0.75, 0.75, 0.72]
        wb.add_light(pos=[0.0, 0.0, 6.0], dir=[0.0, 0.0, -1.0], diffuse=[0.85, 0.85, 0.82], specular=[0.2, 0.2, 0.2])
        wb.add_light(pos=[4.0, -4.0, 4.5], dir=[-0.5, 0.5, -0.7], diffuse=[0.5, 0.48, 0.45])
        wb.add_geom(
            name="workshop_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0, 0, 0], size=[20, 20, 0.1],
            rgba=[0.28, 0.30, 0.33, 1.0],
            friction=[1.0, 0.005, 0.0001], priority=2, contype=1, conaffinity=1, condim=3,
        )

        # ======================================================================
        # 1. HINGED OAK DOOR at (2.4, 0.0, 0.0) — opens along +x (push open!)
        # ======================================================================
        dx, dy, _ = STATION_POS["door"]
        door_w, door_h, door_t = 0.96, 1.96, 0.055
        post_w = 0.12
        # Left & right oak frame posts + high lintel (2.05m clearance)
        wb.add_geom(name="door_post_l", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[dx, dy + door_w / 2 + post_w / 2, door_h / 2],
                    size=[0.08, post_w / 2, door_h / 2],
                    rgba=[0.42, 0.28, 0.15, 1.0], contype=1, conaffinity=1)
        wb.add_geom(name="door_post_r", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[dx, dy - door_w / 2 - post_w / 2, door_h / 2],
                    size=[0.08, post_w / 2, door_h / 2],
                    rgba=[0.42, 0.28, 0.15, 1.0], contype=1, conaffinity=1)
        wb.add_geom(name="door_lintel", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[dx, dy, door_h + 0.07],
                    size=[0.09, door_w / 2 + post_w, 0.07],
                    rgba=[0.42, 0.28, 0.15, 1.0], contype=0, conaffinity=0)
        # Articulated door leaf hinged on the LEFT post (y = dy + door_w/2), swings open toward +x (angle > 0)!
        door_body = wb.add_body(name="oak_door_leaf", pos=[dx + 0.06, dy + door_w / 2 - 0.02, 0.02])
        door_body.add_joint(
            name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 0.0, 1.0], range=[-0.04, 1.85],
            damping=0.12, frictionloss=0.02, armature=0.01,
        )
        # Door panel extends from y=0 (hinge) to y=-door_w (latch side)
        door_body.add_geom(
            name="door_panel", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, -door_w / 2 - 0.01, door_h / 2 - 0.02],
            size=[door_t / 2, door_w / 2 - 0.055, door_h / 2 - 0.03],
            mass=1.0, rgba=[0.62, 0.44, 0.24, 1.0], contype=1, conaffinity=1,
        )
        # Decorative upper panel frame (visual contrast so swing motion is crystal clear!)
        door_body.add_geom(
            name="door_inset", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, -door_w / 2, 1.38],
            size=[door_t / 2 + 0.005, 0.28, 0.24],
            mass=0.05, rgba=[0.32, 0.22, 0.12, 1.0], contype=0, conaffinity=0,
        )
        # Metallic door handle protruding on the -x (approach) side at z=0.92m near the latch edge
        door_body.add_geom(
            name="door_handle_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.075, -door_w + 0.10, 0.90, -0.075, -door_w + 0.24, 0.90],
            size=[0.018, 0, 0], mass=0.15, rgba=[0.85, 0.75, 0.25, 1.0], contype=1, conaffinity=1,
        )
        door_body.add_site(name="door_handle", pos=[-0.075, -door_w + 0.17, 0.90], size=[0.025, 0.025, 0.025])

        # ======================================================================
        # 2. HINGED HOLLOW WOODEN CHEST at (0.0, 2.4, 0.0) — approached from -x
        # ======================================================================
        cx, cy, _ = STATION_POS["chest"]
        cw, cd, ch = 0.64, 0.54, 0.44  # width (y), depth (x), base height (z)
        wt = 0.045  # wall thickness
        # Hollow chest box: bottom + 4 walls (OPEN top cavity!)
        wb.add_geom(name="chest_bottom", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[cx, cy, 0.04], size=[cd / 2, cw / 2, 0.04],
                    rgba=[0.55, 0.36, 0.16, 1.0], contype=1, conaffinity=1)
        wb.add_geom(name="chest_wall_front", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[cx - cd / 2 + wt / 2, cy, ch / 2], size=[wt / 2, cw / 2, ch / 2],
                    rgba=[0.60, 0.40, 0.18, 1.0], contype=1, conaffinity=1)
        wb.add_geom(name="chest_wall_back", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[cx + cd / 2 - wt / 2, cy, ch / 2], size=[wt / 2, cw / 2, ch / 2],
                    rgba=[0.60, 0.40, 0.18, 1.0], contype=1, conaffinity=1)
        wb.add_geom(name="chest_wall_left", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[cx, cy + cw / 2 - wt / 2, ch / 2], size=[cd / 2, wt / 2, ch / 2],
                    rgba=[0.56, 0.37, 0.16, 1.0], contype=1, conaffinity=1)
        wb.add_geom(name="chest_wall_right", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[cx, cy - cw / 2 + wt / 2, ch / 2], size=[cd / 2, wt / 2, ch / 2],
                    rgba=[0.56, 0.37, 0.16, 1.0], contype=1, conaffinity=1)
        # Articulated chest lid hinged along the BACK (+x) top edge; lifts UP around y-axis (angle > 0 opens!)
        lid_body = wb.add_body(name="chest_lid", pos=[cx + cd / 2 + 0.01, cy, ch + 0.02])
        lid_body.add_joint(
            name="chest_lid_hinge", type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0], range=[-0.02, 1.70],
            damping=0.08, frictionloss=0.015, armature=0.005,
        )
        # Lid slab extends from x=0 (back hinge) to x=-cd (front edge)
        lid_body.add_geom(
            name="chest_lid_panel", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-cd / 2 - 0.02, 0.0, 0.05], size=[cd / 2 - 0.02, cw / 2 - 0.01, 0.045],
            mass=0.35, rgba=[0.66, 0.45, 0.21, 1.0], contype=1, conaffinity=1,
        )
        # Iron clasp/latch on front lip of lid
        lid_body.add_geom(
            name="chest_latch_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[-cd - 0.045, 0.0, 0.045], size=[0.020, 0.045, 0.035],
            mass=0.08, rgba=[0.82, 0.84, 0.88, 1.0], contype=1, conaffinity=1,
        )
        lid_body.add_site(name="chest_latch", pos=[-cd - 0.045, 0.0, 0.045], size=[0.025, 0.025, 0.025])
        # Small wooden side stand right next to chest holding a physical item to store inside!
        wb.add_geom(name="chest_side_tray", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[cx - 0.22, cy - cw / 2 - 0.16, 0.28], size=[0.14, 0.14, 0.28],
                    rgba=[0.42, 0.30, 0.18, 1.0], contype=1, conaffinity=1)

        # ======================================================================
        # 3. REAL 3x3 CRAFTING TABLE at (0.0, -2.4, 0.0) — approached from -x
        # ======================================================================
        tx, ty, _ = STATION_POS["craft"]
        tw, th = B, B  # 0.732m x 0.732m x 0.732m real Minecraft crafting table!
        wb.add_geom(name="craft_table_body", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[tx, ty, th / 2], size=[tw / 2, tw / 2, th / 2],
                    rgba=[0.62, 0.43, 0.23, 1.0], friction=[0.95, 0.005, 0.0001], contype=1, conaffinity=1)
        # Warm light tabletop inlay
        wb.add_geom(name="craft_table_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[tx, ty, th + 0.002], size=[tw / 2 - 0.04, tw / 2 - 0.04, 0.002],
                    rgba=[0.78, 0.60, 0.38, 1.0], contype=0, conaffinity=0)
        # High-contrast dark 3x3 crafting grid lines on tabletop (4 horizontal + 4 vertical bars!)
        grid_span = 0.54  # 3 cells x 0.18m each
        cell_sz = grid_span / 3.0
        for g_i in range(4):
            off = -grid_span / 2 + g_i * cell_sz
            wb.add_geom(name=f"craft_grid_x{g_i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[tx + off, ty, th + 0.005], size=[0.007, grid_span / 2, 0.003],
                        rgba=[0.20, 0.12, 0.06, 1.0], contype=0, conaffinity=0)
            wb.add_geom(name=f"craft_grid_y{g_i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[tx, ty + off, th + 0.005], size=[grid_span / 2, 0.007, 0.003],
                        rgba=[0.20, 0.12, 0.06, 1.0], contype=0, conaffinity=0)
        # Side supply shelf on right of crafting table (holds raw plank/stick items to pick up & place!)
        wb.add_geom(name="craft_supply_shelf", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[tx - 0.10, ty - tw / 2 - 0.16, th / 2 - 0.03], size=[0.24, 0.16, th / 2 - 0.03],
                    rgba=[0.46, 0.31, 0.17, 1.0], friction=[0.95, 0.005, 0.0001], contype=1, conaffinity=1)

        # ======================================================================
        # 4. HOLLOW 2-CHAMBER FURNACE at (-2.6, 0.0, 0.0) — approached from +x (front faces +x!)
        # ======================================================================
        fx, fy, _ = STATION_POS["furnace"]
        fw, fh = B, B  # 0.732m cube built from hollow stone walls!
        st = 0.08  # stone wall thickness
        # Bottom slab (0..0.14m), middle stone shelf (0.36..0.44m), top slab (0.66..0.732m), back + left + right walls
        # OPEN FRONT (+x face) exposes TWO real hollow chambers: lower fuel (0.14..0.36m) & upper ore (0.44..0.66m)!
        stone_col = [0.46, 0.47, 0.50, 1.0]
        dark_col  = [0.22, 0.22, 0.25, 1.0]
        wb.add_geom(name="furn_base", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx, fy, 0.07], size=[fw / 2, fw / 2, 0.07],
                    rgba=stone_col, friction=[0.95, 0.005, 0.0001], contype=1, conaffinity=1)
        wb.add_geom(name="furn_shelf", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx, fy, 0.40], size=[fw / 2, fw / 2 - st, 0.04],
                    rgba=stone_col, friction=[0.95, 0.005, 0.0001], contype=1, conaffinity=1)
        wb.add_geom(name="furn_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx, fy, 0.695], size=[fw / 2, fw / 2, 0.037],
                    rgba=stone_col, contype=1, conaffinity=1)
        wb.add_geom(name="furn_back", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx - fw / 2 + st / 2, fy, fh / 2], size=[st / 2 - 0.002, fw / 2 - st + 0.002, fh / 2 - 0.04],
                    rgba=dark_col, contype=1, conaffinity=1)
        wb.add_geom(name="furn_left", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx, fy + fw / 2 - st / 2, fh / 2], size=[fw / 2, st / 2, fh / 2],
                    rgba=stone_col, contype=1, conaffinity=1)
        wb.add_geom(name="furn_right", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx, fy - fw / 2 + st / 2, fh / 2], size=[fw / 2, st / 2, fh / 2],
                    rgba=stone_col, contype=1, conaffinity=1)
        # Warm glowing ember pad inside the lower fuel chamber (visual!)
        wb.add_geom(name="furn_ember_glow", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx + 0.05, fy, 0.142], size=[0.20, 0.22, 0.003],
                    rgba=[0.92, 0.34, 0.08, 1.0], contype=0, conaffinity=0)
        # Side stone stand beside furnace holding physical coal & raw iron ore items!
        wb.add_geom(name="furn_supply_stand", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[fx + 0.34, fy + fw / 2 + 0.14, 0.30], size=[0.12, 0.12, 0.30],
                    rgba=[0.38, 0.39, 0.42, 1.0], friction=[0.95, 0.005, 0.0001], contype=1, conaffinity=1)

        # ======================================================================
        # 5. BREAKABLE OAK TREE TRUNK at (2.4, 2.4, 0.0) — approached from -x
        # ======================================================================
        bx, by, _ = STATION_POS["chop"]
        # Solid wooden stump base (0..0.45m) + mocap breakable oak log block sitting on top (0.45..1.18m)
        wb.add_geom(name="chop_stump", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[bx, by, 0.225], size=[B / 2, B / 2, 0.225],
                    rgba=[0.36, 0.24, 0.13, 1.0], contype=1, conaffinity=1)
        log_body = wb.add_body(name="breakable_log", pos=[bx, by, 0.45 + B / 2], mocap=True)
        log_body.add_geom(
            name="breakable_log_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0], size=[B / 2, B / 2, B / 2],
            rgba=[0.48, 0.31, 0.16, 1.0], contype=1, conaffinity=1,
        )
        # Distinct lighter bark rings visual so hits/shatter are unmistakably clear
        log_body.add_geom(
            name="breakable_log_core", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0], size=[B / 2 - 0.06, B / 2 - 0.06, B / 2 + 0.004],
            rgba=[0.74, 0.56, 0.34, 1.0], contype=0, conaffinity=0,
        )

        # ======================================================================
        # 6. PHYSICAL BUILDING PAD at (2.4, -2.4, 0.0) — approached from -x
        # ======================================================================
        px, py, _ = STATION_POS["build"]
        # High-contrast build target marker pad on floor + placed solid block mocap
        wb.add_geom(name="build_target_pad", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[px, py, 0.015], size=[B / 2, B / 2, 0.015],
                    rgba=[0.22, 0.65, 0.35, 1.0], contype=0, conaffinity=0)
        wb.add_geom(name="build_supply_pedestal", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[px - 0.34, py - 0.36, 0.32], size=[0.14, 0.14, 0.32],
                    rgba=[0.42, 0.42, 0.45, 1.0], contype=1, conaffinity=1)

        # ======================================================================
        # 4 PHYSICAL FREE-BODY GRASPABLE ITEMS (Revo2 5-finger pick-and-place!)
        # ======================================================================
        item_specs = [
            # (name, size_half, mass, rgba, default_park_pos)
            ("item_plank_a", [0.055, 0.055, 0.028], 0.14, [0.86, 0.64, 0.30, 1.0], [tx - 0.28, ty - 0.22, th + 0.032]),
            ("item_plank_b", [0.055, 0.055, 0.028], 0.14, [0.80, 0.52, 0.22, 1.0], [tx - 0.28, ty - 0.04, th + 0.032]),
            ("item_coal",    [0.048, 0.048, 0.042], 0.16, [0.12, 0.12, 0.14, 1.0], [fx + 0.36, fy + fw / 2 + 0.08, 0.645]),
            ("item_ore",     [0.052, 0.052, 0.045], 0.22, [0.78, 0.62, 0.52, 1.0], [fx + 0.36, fy + fw / 2 + 0.19, 0.645]),
        ]
        for nm, sz, mass, rgba, pos in item_specs:
            ib = wb.add_body(name=nm, pos=pos)
            ib.add_joint(name=f"{nm}_free", type=mujoco.mjtJoint.mjJNT_FREE)
            ib.add_geom(
                name=f"{nm}_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, 0, 0], size=sz, mass=mass, rgba=rgba,
                friction=[1.1, 0.02, 0.002], contype=1, conaffinity=1, condim=3,
            )
            ib.add_site(name=f"{nm}_site", pos=[0, 0, 0], size=[0.015, 0.015, 0.015])

        # ======================================================================
        # 7. AGILE SWORDSMAN SPARRING ZONE at (-2.4, 2.4, 0.0): moving combat dummy + iron sword mocap
        # ======================================================================
        sx_sw, sy_sw, _ = STATION_POS["sword"]
        # Moving sparring opponent (armored zombie/duelist silhouette, contype=1 for realistic spacing)
        opp_b = wb.add_body(name="sword_dummy", pos=[sx_sw + 1.0, sy_sw, 0.0], mocap=True)
        opp_b.add_geom(name="dummy_legs", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.36],
                       size=[0.13, 0.16, 0.36], rgba=[0.22, 0.25, 0.35, 1.0], contype=1, conaffinity=1)
        opp_b.add_geom(name="dummy_torso", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.96],
                       size=[0.14, 0.21, 0.24], rgba=[0.72, 0.20, 0.18, 1.0], contype=1, conaffinity=1)
        opp_b.add_geom(name="dummy_head", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 1.34],
                       size=[0.13, 0.13, 0.13], rgba=[0.30, 0.56, 0.26, 1.0], contype=0, conaffinity=0)
        # Held iron sword visual/blade mocap (tracked to G1 right palm during T_SWORD, parked at z=-5 otherwise!)
        sw_b = wb.add_body(name="held_sword", pos=[0.0, 0.0, -5.0], mocap=True)
        sw_b.add_geom(name="sw_grip", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, 0.0],
                      size=[0.018, 0.018, 0.075], rgba=[0.36, 0.22, 0.10, 1.0], contype=0, conaffinity=0)
        sw_b.add_geom(name="sw_guard", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, 0.085],
                      size=[0.018, 0.085, 0.016], rgba=[0.78, 0.65, 0.22, 1.0], contype=0, conaffinity=0)
        sw_b.add_geom(name="sw_blade", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, 0.0, 0.44],
                      size=[0.008, 0.036, 0.35], rgba=[0.84, 0.87, 0.92, 1.0], contype=0, conaffinity=0)

        # ======================================================================
        # PHYSICAL REVO2 GRASP CONSTRAINTS using mjOBJ_SITE (ZERO qpos0 offset explosion!)
        # Connects left_palm/right_palm directly to item/handle/latch sites at exact 0.000m offset!
        # ======================================================================
        for side in ("left", "right"):
            palm_site = f"{side}_palm"
            for nm in ITEM_NAMES:
                eq = spec.add_equality(name=f"grasp_{side}_{nm}")
                eq.type = mujoco.mjtEq.mjEQ_CONNECT
                eq.objtype = mujoco.mjtObj.mjOBJ_SITE
                eq.name1 = palm_site
                eq.name2 = f"{nm}_site"
                eq.active = False
                eq.solref = [0.02, 1.0]
                eq.solimp = [0.9, 0.95, 0.002, 0.5, 2.0]
            for mech_nm, mech_site in (("oak_door_leaf", "door_handle"), ("chest_lid", "chest_latch")):
                eq = spec.add_equality(name=f"grasp_{side}_{mech_nm}")
                eq.type = mujoco.mjtEq.mjEQ_CONNECT
                eq.objtype = mujoco.mjtObj.mjOBJ_SITE
                eq.name1 = palm_site
                eq.name2 = mech_site
                eq.active = False
                eq.solref = [0.03, 1.0]
                eq.solimp = [0.85, 0.95, 0.005, 0.5, 2.0]

    return add


def craft_slot_pos(row: int, col: int) -> np.ndarray:
    """World (x, y, z) center of crafting table 3x3 slot (row in 0..2, col in 0..2).
    Robot stands on -x facing +x: row 0 = far (+x), row 2 = near (-x); col 0 = left (+y), col 2 = right (-y).
    """
    tx, ty, _ = STATION_POS["craft"]
    cell = 0.54 / 3.0  # 0.18m per cell
    x = tx + (1 - row) * cell
    y = ty + (1 - col) * cell
    return np.array([x, y, B + 0.032], dtype=np.float32)


def furnace_chamber_pos(chamber: str) -> np.ndarray:
    """World (x, y, z) target inside the hollow furnace lower ('fuel') or upper ('ore') chamber."""
    fx, fy, _ = STATION_POS["furnace"]
    if chamber == "fuel":
        return np.array([fx + 0.28, fy, 0.22], dtype=np.float32)
    return np.array([fx + 0.28, fy, 0.50], dtype=np.float32)
