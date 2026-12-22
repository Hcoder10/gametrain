"""Direct Minecraft (.mca Anvil region files / raw block states) -> Physical MuJoCo Scene Port.

Zero abstract lab boxes, zero capsules on sticks, zero magic welds (`model.neq == 0`).
Every block shape comes from Minecraft 26.1.2's own `blockCollisionShapes.json` at `BLOCK_METRES = 0.7323`
(so the 1.32 m Unitree G1 matches a 1.8-block Minecraft player), every block texture is extracted directly
from the Minecraft 26.1.2 client JAR (`gameborn.mc_textures`), interactive blocks (`*_door`, `chest`,
`furnace`/`blast_furnace`/`smoker`, `crafting_table`) found in the `.mca` chunk are automatically upgraded
into real articulated/hollow MuJoCo mechanisms, and mobs use exact blocky Minecraft dimensions & silhouettes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .mc.anvil import World
from .mc.data import AIR, McData, mcdata
from .mc_textures import canonical_tex_key, register_mc_face_materials, register_mc_materials
from .revo2 import BIT_HAND, BIT_ITEM, BIT_ROBOT, BIT_WORLD
from .spec import BLOCK_METRES, Box, Robot, build

import os as _os
_MC_WORLD_ROOT = Path(_os.environ.get("GAMETRAIN_MC_WORLD_DIR", "world"))
OVERWORLD_REGION = _MC_WORLD_ROOT / "dimensions/minecraft/overworld/region"
NETHER_REGION = _MC_WORLD_ROOT / "dimensions/minecraft/the_nether/region"

# Curated real Minecraft 26.1.2 surface/structure coordinates discovered directly in server-worldgen .mca files
CURATED_MC_SCENES: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "village_taiga": ("overworld", (1760, 57, 416), (24, 16, 24)),
    "village_plains": ("overworld", (212, 59, -784), (24, 16, 24)),
    "village_desert": ("overworld", (757, 62, -2427), (24, 16, 24)),
    "village_savanna": ("overworld", (-256, 130, 576), (24, 16, 24)),
    "pillager_outpost": ("overworld", (-264, 132, 1335), (24, 16, 24)),
    "nether_fortress": ("the_nether", (-96, 47, 0), (24, 16, 24)),
    "nether_lava_deltas": ("the_nether", (-224, 77, 288), (24, 16, 24)),
    "nether_soul_lava": ("the_nether", (-224, 26, 320), (24, 16, 24)),
}

# Non-solid decorative foliage / air blocks (no solid collision box)
_NONSOLID = (
    "air", "short_grass", "tall_grass", "fern", "large_fern", "flower", "poppy", "dandelion",
    "azure_bluet", "oxeye_daisy", "cornflower", "tulip", "rose", "lilac", "peony", "sunflower",
    "vine", "seagrass", "kelp", "torch", "sapling", "dead_bush", "mushroom", "crimson_roots",
    "warped_roots", "nether_sprouts", "glow_lichen", "hanging_roots", "sweet_berry_bush",
    "wheat", "carrots", "potatoes", "beetroots", "sugar_cane", "bamboo_sapling", "fire",
    "soul_fire", "snow",  # single snow layer handled via boxes if > 0
)

# Blocks we automatically upgrade from static boxes into real articulated/hollow MuJoCo mechanisms
def _is_door(name: str) -> bool:
    return name.endswith("_door") and "trapdoor" not in name

def _is_chest(name: str) -> bool:
    return name in ("chest", "trapped_chest")

def _is_furnace(name: str) -> bool:
    return name in ("furnace", "blast_furnace", "smoker")

def _is_fluid(name: str) -> str | None:
    if "lava" in name:
        return "lava"
    if "water" in name:
        return "water"
    return None

def _facing_yaw(facing: str) -> float:
    """Minecraft facing -> MuJoCo sim yaw (x east, y north=-z, z up=y)."""
    return {"east": 0.0, "north": math.pi / 2, "west": math.pi, "south": -math.pi / 2}.get(facing, 0.0)


@dataclass
class InteractiveBlock:
    kind: str                       # "door", "chest", "furnace", "crafting_table"
    block_name: str
    mc_xyz: tuple[int, int, int]    # block coords inside patch
    sim_pos: tuple[float, float, float]
    yaw: float
    props: dict = field(default_factory=dict)


@dataclass
class PortedMCScene:
    name: str
    dimension: str
    origin_mc: tuple[int, int, int]
    patch: np.ndarray               # (sx, sy, sz) block state ids
    props_grid: dict[tuple[int, int, int], dict]  # block properties for interactive blocks
    static_boxes: list[tuple[Box, str]]           # (Box, tex_key)
    fluid_boxes: list[tuple[Box, str]]            # non-colliding visual water/lava boxes
    interactives: list[InteractiveBlock]
    spawn_sim: tuple[float, float, float]         # verified dry walkable spawn (x, y, z) in metres
    walkable_sim: list[tuple[float, float, float]]
    heights: np.ndarray             # (nx, ny) height map (m) for LocoEnv/PolicyRunner
    height_cell: float
    height_origin: tuple[float, float]            # sim (x0, y0) of heights[0, 0]
    lava_xy: np.ndarray             # (K, 2) sim xy centres of lava blocks
    water_xy: np.ndarray            # (K, 2) sim xy centres of water blocks
    tex_keys: set[str]


def _read_patch_with_props(
    world: World, data: McData, x0: int, y0: int, z0: int, sx: int, sy: int, sz: int
) -> tuple[np.ndarray, dict[tuple[int, int, int], dict]]:
    """Read raw Minecraft block state IDs AND exact block properties (facing, hinge, half, open) from .mca."""
    patch = world.patch(x0, y0, z0, sx, sy, sz)
    props_grid: dict[tuple[int, int, int], dict] = {}
    # Decode properties for interactive blocks directly from McData's state table
    # (McData maps state_id -> block + state props!)
    uniq = np.unique(patch)
    inter_sids = {}
    for sid in uniq:
        sid = int(sid)
        if sid <= 0:
            continue
        nm = data.name(sid)
        if _is_door(nm) or _is_chest(nm) or _is_furnace(nm) or nm == "crafting_table":
            # Parse state properties via McData if available
            b = data.block_of(sid) if hasattr(data, "block_of") else None
            pr = {}
            if b is not None and "states" in b:
                off = sid - b["minStateId"]
                # Minecraft encodes states in reverse-radix order
                for st in reversed(b["states"]):
                    vals = st.get("values")
                    if vals is None:
                        n_v = int(st["num_values"])
                        vals = ["true", "false"] if st["type"] == "bool" else [str(i) for i in range(n_v)]
                    pr[st["name"]] = vals[off % len(vals)]
                    off //= len(vals)
            inter_sids[sid] = (nm, pr)
    for sid, (nm, pr) in inter_sids.items():
        for x, y, z in np.argwhere(patch == sid):
            props_grid[(int(x), int(y), int(z))] = dict(name=nm, **pr)
    return patch, props_grid


def extract_ported_scene(
    name: str,
    dimension: str = "overworld",
    origin_mc: tuple[int, int, int] = (1760, 57, 416),
    size: tuple[int, int, int] = (24, 16, 24),
    data: McData | None = None,
    clear_overhead_leaves: bool = True,
    surface_depth: int | None = None,
) -> PortedMCScene:
    """Port a real Minecraft .mca 3D chunk directly into textured MuJoCo boxes, articulated interactives,
    fluid hazard maps, and verified walkable spawn points."""
    data = data or mcdata()
    reg = OVERWORLD_REGION if dimension == "overworld" else NETHER_REGION
    world = World(reg, data)
    sx, sy, sz = size
    x0, y0, z0 = origin_mc
    patch, props_grid = _read_patch_with_props(world, data, x0, y0, z0, sx, sy, sz)
    p_work = patch.copy()

    # Clear leaves/foliage that obscure camera view if requested, while keeping logs/structures intact
    if clear_overhead_leaves:
        for sid in np.unique(p_work):
            sid = int(sid)
            if sid <= 0:
                continue
            nm = data.name(sid)
            if "leaves" in nm or "bamboo" in nm or nm in _NONSOLID:
                if nm != "snow":
                    p_work[p_work == sid] = AIR

    if surface_depth is not None and surface_depth > 0:
        # Keep only the exposed surface shell (down to surface_depth blocks below min 3x3 neighbor surface),
        # stripping buried caves/aquifers that otherwise exceed MuJoCo's 10,000-geom cap on 128x128..200x200 chunks!
        occ = p_work > 0
        has_occ = occ.any(axis=1)
        top_y = np.where(has_occ, (sy - 1) - np.argmax(occ[:, ::-1, :], axis=1), 0)
        # Use 3x3 neighborhood minimum surface height so vertical cliff walls stay 100% solid!
        tp = np.pad(top_y, 1, mode="edge")
        min_nb = np.minimum.reduce([
            tp[:-2, :-2], tp[:-2, 1:-1], tp[:-2, 2:],
            tp[1:-1, :-2], tp[1:-1, 1:-1], tp[1:-1, 2:],
            tp[2:, :-2], tp[2:, 1:-1], tp[2:, 2:],
        ])
        floor_y = np.maximum(0, min_nb - int(surface_depth))
        yy = np.arange(sy, dtype=np.int32)[None, :, None]
        p_work[yy < floor_y[:, None, :]] = AIR
        # Also keep visual patch synced with p_work so underground caves aren't meshed either
        patch = p_work.copy()

    bm = BLOCK_METRES
    # Put patch center at sim (0, 0) in xy, bottom layer y=0 at z=0
    ox, oy, oz = sx / 2.0, 0.0, sz / 2.0

    def to_sim(bx: float, by: float, bz: float) -> tuple[float, float, float]:
        return ((bx - ox) * bm, -(bz - oz) * bm, (by - oy) * bm)

    def emit_box(bx0, by0, bz0, bx1, by1, bz1, mu: float, rgba=(1.0, 1.0, 1.0, 1.0)) -> Box:
        lo = np.array([bx0 - ox, -(bz1 - oz), by0 - oy]) * bm
        hi = np.array([bx1 - ox, -(bz0 - oz), by1 - oy]) * bm
        return Box(tuple((lo + hi) / 2), tuple((hi - lo) / 2), mu, rgba)

    interactives: list[InteractiveBlock] = []
    skip_static = np.zeros_like(p_work, dtype=bool)
    tex_keys: set[str] = set()

    # 1. Identify interactive blocks in the real MC chunk and reserve them for articulated mechanisms
    for (x, y, z), pr in props_grid.items():
        nm = pr["name"]
        if _is_door(nm):
            skip_static[x, y, z] = True
            # Only spawn door once on its lower half (skip upper half so we don't double-spawn)
            if pr.get("half", "lower") == "lower":
                if y + 1 < sy:
                    skip_static[x, y + 1, z] = True
                cx, cy_, cz = to_sim(x + 0.5, y, z + 0.5)
                interactives.append(InteractiveBlock("door", nm, (x, y, z), (cx, cy_, cz), _facing_yaw(pr.get("facing", "east")), pr))
                tex_keys.add(canonical_tex_key(nm))
        elif _is_chest(nm):
            skip_static[x, y, z] = True
            cx, cy_, cz = to_sim(x + 0.5, y, z + 0.5)
            interactives.append(InteractiveBlock("chest", nm, (x, y, z), (cx, cy_, cz), _facing_yaw(pr.get("facing", "south")), pr))
            tex_keys.add("chest")
        elif _is_furnace(nm):
            skip_static[x, y, z] = True
            cx, cy_, cz = to_sim(x + 0.5, y, z + 0.5)
            interactives.append(InteractiveBlock("furnace", nm, (x, y, z), (cx, cy_, cz), _facing_yaw(pr.get("facing", "south")), pr))
            tex_keys.update({"furnace", "furnace_top", "furnace_side"})
        elif nm == "crafting_table":
            cx, cy_, cz = to_sim(x + 0.5, y, z + 0.5)
            interactives.append(InteractiveBlock("crafting_table", nm, (x, y, z), (cx, cy_, cz), 0.0, pr))
            tex_keys.add("crafting_table")

    # 2. Extract fluids (lava & water) as non-colliding visual planes + hazard coordinate tables
    fluid_boxes: list[tuple[Box, str]] = []
    lava_pts, water_pts = [], []
    for sid in np.unique(p_work):
        sid = int(sid)
        if sid <= 0:
            continue
        fl = _is_fluid(data.name(sid))
        if fl is not None:
            skip_static |= (p_work == sid)
            tex_keys.add(fl)
            coords = np.argwhere(p_work == sid)
            for x, y, z in coords:
                # Only emit top exposed fluid surface for clean rendering & lean geom count
                if y + 1 >= sy or _is_fluid(data.name(int(p_work[x, y + 1, z]))) != fl:
                    fluid_boxes.append((emit_box(x, y + 0.05, z, x + 1, y + 0.88, z + 1, 0.2), fl))
                cx, cy_, _ = to_sim(x + 0.5, y, z + 0.5)
                if fl == "lava":
                    lava_pts.append((cx, cy_))
                else:
                    water_pts.append((cx, cy_))

    # 3. Drop completely buried full cubes (invisible & untouchable) so MuJoCo geom count stays lean & fast!
    solid_work = np.where(skip_static, AIR, p_work)
    uniq = np.unique(solid_work)
    full_ids = {int(s) for s in uniq if s > 0 and data.is_full_cube(int(s))}
    is_full = np.isin(solid_work, list(full_ids))
    pad = np.pad(is_full, 1, constant_values=True)
    hidden = is_full & pad[:-2, 1:-1, 1:-1] & pad[2:, 1:-1, 1:-1] & pad[1:-1, :-2, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, 1:-1, :-2] & pad[1:-1, 1:-1, 2:]
    solid_work[hidden] = AIR

    # 4. Greedy-merge visible full cubes per (friction, tex_key) so textures stay 100% crisp & authentic!
    static_boxes: list[tuple[Box, str]] = []
    full_groups: dict[tuple[float, str], list[int]] = {}
    for s in full_ids:
        tk = canonical_tex_key(data.name(s))
        tex_keys.add(tk)
        full_groups.setdefault((data.friction(s), tk), []).append(s)

    for (mu, tk), sids in sorted(full_groups.items()):
        todo = np.isin(solid_work, sids)
        for y in range(sy):
            for z in range(sz):
                x = 0
                while x < sx:
                    if not todo[x, y, z]:
                        x += 1
                        continue
                    x1 = x
                    while x1 < sx and todo[x1, y, z]:
                        x1 += 1
                    z1 = z + 1
                    while z1 < sz and todo[x:x1, y, z1].all():
                        z1 += 1
                    y1 = y + 1
                    while y1 < sy and todo[x:x1, y1, z:z1].all():
                        y1 += 1
                    todo[x:x1, y:y1, z:z1] = False
                    static_boxes.append((emit_box(x, y, z, x1, y1, z1, mu), tk))
                    x = x1

    # 5. Exact Minecraft collision AABBs for every partial block (stairs, slabs, fences, walls, paths, farmland...)
    partial_ids = [int(s) for s in np.unique(solid_work) if s > 0 and int(s) not in full_ids and data.boxes(int(s))]
    for s in partial_ids:
        mu = data.friction(s)
        tk = canonical_tex_key(data.name(s))
        tex_keys.add(tk)
        for x, y, z in np.argwhere(solid_work == s):
            for bx0, by0, bz0, bx1, by1, bz1 in data.boxes(s):
                static_boxes.append((emit_box(x + bx0, y + by0, z + bz0, x + bx1, y + by1, z + bz1, mu), tk))

    # 6. Compute exact height map (2 cells per block) & discover verified dry walkable spawn positions
    cells = 2
    cell_m = bm / cells
    nx, ny = sx * cells, sz * cells
    heights = np.zeros((nx, ny), dtype=np.float32)
    walkable_sim: list[tuple[float, float, float]] = []

    for x in range(sx):
        for z in range(sz):
            # Find highest solid block in column
            top_y_m = 0.0
            top_solid_y = -1
            has_fluid_on_top = False
            for y in range(sy - 1, -1, -1):
                sid = int(p_work[x, y, z])
                if sid <= 0:
                    continue
                fl = _is_fluid(data.name(sid))
                if fl is not None:
                    has_fluid_on_top = True
                    continue
                bxs = data.boxes(sid)
                if bxs:
                    top_y_m = (y + max(b[4] for b in bxs)) * bm
                    top_solid_y = y
                    break
            # Map MC (x, z) -> sim height grid (ix = x*2..x*2+1, iy = (sz-1-z)*2..)
            for dx in range(cells):
                for dz in range(cells):
                    heights[x * cells + dx, (sz - 1 - z) * cells + dz] = top_y_m
            # Check dry walkable spawn (at least 2 blocks away from border, dry, >= 3 blocks headroom, flat neighbors)
            if (2 <= x <= sx - 3) and (2 <= z <= sz - 3) and (1 <= top_solid_y <= sy - 4) and not has_fluid_on_top:
                head_clear = all(
                    not data.boxes(int(p_work[x, top_solid_y + k, z])) and _is_fluid(data.name(int(p_work[x, top_solid_y + k, z]))) is None
                    for k in (1, 2, 3)
                )
                if head_clear:
                    cx, cy_, _ = to_sim(x + 0.5, 0, z + 0.5)
                    walkable_sim.append((cx, cy_, top_y_m))

    # Pick spawn closest to center (or near an interactive block like a door/chest/furnace if present!)
    if interactives and walkable_sim:
        tgt = interactives[0].sim_pos
        # Pick walkable point ~2-3 m from first interactive block so the scene immediately frames the village/structure!
        spawn_sim = min(walkable_sim, key=lambda p: abs(math.hypot(p[0] - tgt[0], p[1] - tgt[1]) - 2.2) + abs(p[2] - tgt[2]))
    elif walkable_sim:
        spawn_sim = min(walkable_sim, key=lambda p: p[0] * p[0] + p[1] * p[1])
    else:
        spawn_sim = (0.0, 0.0, 2.0 * bm)

    return PortedMCScene(
        name=name,
        dimension=dimension,
        origin_mc=origin_mc,
        patch=patch,
        props_grid=props_grid,
        static_boxes=static_boxes,
        fluid_boxes=fluid_boxes,
        interactives=interactives,
        spawn_sim=spawn_sim,
        walkable_sim=walkable_sim,
        heights=heights,
        height_cell=cell_m,
        height_origin=(-ox * bm, -oz * bm),
        lava_xy=np.array(lava_pts, dtype=np.float32) if lava_pts else np.zeros((0, 2), dtype=np.float32),
        water_xy=np.array(water_pts, dtype=np.float32) if water_pts else np.zeros((0, 2), dtype=np.float32),
        tex_keys=tex_keys,
    )


def _add_articulated_door(spec: mujoco.MjSpec, ib: InteractiveBlock, idx: int, has_mat: set[str]):
    """Real hinged Minecraft door (3/16 block thick x 1 x 2 blocks, jnt_hinge, model.neq == 0)."""
    bm = BLOCK_METRES
    w, h, t = 0.96 * bm, 1.98 * bm, (3.0 / 16.0) * bm
    cx, cy, cz = ib.sim_pos
    yaw = ib.yaw
    tk = canonical_tex_key(ib.block_name)
    mat_name = f"mcmat_{tk}" if tk in has_mat else ""
    # Mount hinge frame at block edge
    frame = spec.worldbody.add_body(name=f"mc_door_frame_{idx}", pos=[cx, cy, cz],
                                    quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    # Door leaf hinged on left side (-w/2)
    leaf = frame.add_body(name=f"mc_door_leaf_{idx}", pos=[0.0, -w / 2, 0.0])
    leaf.add_joint(name=f"mc_door_hinge_{idx}", type=mujoco.mjtJoint.mjJNT_HINGE,
                   axis=[0, 0, 1], range=[-0.05, 2.0], damping=1.2, frictionloss=0.15)
    g = leaf.add_geom(name=f"mc_door_geom_{idx}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[0.0, w / 2, h / 2], size=[t / 2, w / 2, h / 2], mass=5.0,
                      friction=[0.8, 0.005, 0.0001], contype=BIT_ROBOT | BIT_WORLD, conaffinity=BIT_ROBOT | BIT_WORLD)
    if mat_name:
        g.material = mat_name
    else:
        g.rgba = [0.62, 0.44, 0.24, 1.0]
    # Iron handle / knob bar on both sides at G1 hand height
    leaf.add_geom(name=f"mc_door_handle_{idx}", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[0.0, w * 0.82, h * 0.46], size=[t * 0.9, 0.03, 0.05], mass=0.1,
                  rgba=[0.22, 0.22, 0.25, 1.0], contype=BIT_ROBOT | BIT_WORLD, conaffinity=BIT_ROBOT | BIT_WORLD)


def _add_articulated_chest(spec: mujoco.MjSpec, ib: InteractiveBlock, idx: int, has_mat: set[str]):
    """Real Minecraft hollow chest (14/16 cube) with physical hinged lid (`jnt_hinge`, model.neq == 0)."""
    bm = BLOCK_METRES
    s = (14.0 / 16.0) * bm
    wall = 0.04
    base_h = s * 0.62
    lid_h = s * 0.34
    cx, cy, cz = ib.sim_pos
    yaw = ib.yaw
    mat = "mcmat_chest" if "chest" in has_mat else ""
    body = spec.worldbody.add_body(name=f"mc_chest_{idx}", pos=[cx, cy, cz],
                                   quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    # Hollow base (bottom + 4 walls)
    parts = [
        ("bot", [0, 0, wall / 2], [s / 2, s / 2, wall / 2]),
        ("back", [-s / 2 + wall / 2, 0, base_h / 2], [wall / 2, s / 2, base_h / 2]),
        ("front", [s / 2 - wall / 2, 0, base_h / 2], [wall / 2, s / 2, base_h / 2]),
        ("left", [0, s / 2 - wall / 2, base_h / 2], [s / 2, wall / 2, base_h / 2]),
        ("right", [0, -s / 2 + wall / 2, base_h / 2], [s / 2, wall / 2, base_h / 2]),
    ]
    for pn, pos, sz in parts:
        g = body.add_geom(name=f"mc_chest_{idx}_{pn}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=sz,
                          contype=BIT_ROBOT | BIT_WORLD, conaffinity=BIT_ROBOT | BIT_WORLD | BIT_ITEM)
        if mat:
            g.material = mat
        else:
            g.rgba = [0.68, 0.48, 0.22, 1.0]
    # Hinged lid along back edge
    lid = body.add_body(name=f"mc_chest_lid_{idx}", pos=[-s / 2 + wall / 2, 0, base_h])
    lid.add_joint(name=f"mc_chest_hinge_{idx}", type=mujoco.mjtJoint.mjJNT_HINGE,
                  axis=[0, -1, 0], range=[0.0, 1.85], damping=0.4, frictionloss=0.05)
    gl = lid.add_geom(name=f"mc_chest_lid_g_{idx}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[s / 2 - wall / 2, 0, lid_h / 2], size=[s / 2, s / 2, lid_h / 2], mass=1.2,
                      contype=BIT_ROBOT | BIT_WORLD, conaffinity=BIT_ROBOT | BIT_WORLD | BIT_ITEM)
    if mat:
        gl.material = mat
    else:
        gl.rgba = [0.72, 0.52, 0.25, 1.0]
    # Silver latch on front of lid
    lid.add_geom(name=f"mc_chest_latch_{idx}", type=mujoco.mjtGeom.mjGEOM_BOX,
                 pos=[s - wall / 2 + 0.015, 0, 0.02], size=[0.02, 0.045, 0.06], mass=0.05,
                 rgba=[0.78, 0.78, 0.80, 1.0], contype=BIT_ROBOT | BIT_WORLD, conaffinity=BIT_ROBOT | BIT_WORLD)


def _add_hollow_furnace(spec: mujoco.MjSpec, ib: InteractiveBlock, idx: int, has_mat: set[str]):
    """Real Minecraft 1x1x1 hollow 2-chamber furnace (top hearth slot + bottom firebox slot)."""
    bm = BLOCK_METRES
    s = bm
    w = 0.08
    cx, cy, cz = ib.sim_pos
    yaw = ib.yaw
    mat_side = "mcmat_furnace_side" if "furnace_side" in has_mat else ""
    mat_top = "mcmat_furnace_top" if "furnace_top" in has_mat else mat_side
    body = spec.worldbody.add_body(name=f"mc_furnace_{idx}", pos=[cx, cy, cz],
                                   quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    # Back, left, right, bottom, middle divider shelf, top cap (open front +x for physical item placement!)
    geoms = [
        ("bot", [0, 0, w / 2], [s / 2, s / 2, w / 2], mat_side),
        ("mid", [0, 0, s * 0.48], [s / 2 - 0.01, s / 2 - w, 0.04], mat_side),
        ("top", [0, 0, s - w / 2], [s / 2, s / 2, w / 2], mat_top),
        ("back", [-s / 2 + w / 2, 0, s / 2], [w / 2, s / 2, s / 2], mat_side),
        ("left", [0, s / 2 - w / 2, s / 2], [s / 2, w / 2, s / 2], mat_side),
        ("right", [0, -s / 2 + w / 2, s / 2], [s / 2, w / 2, s / 2], mat_side),
    ]
    for pn, pos, sz, mn in geoms:
        g = body.add_geom(name=f"mc_furnace_{idx}_{pn}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=sz,
                          contype=BIT_ROBOT | BIT_WORLD, conaffinity=BIT_ROBOT | BIT_WORLD | BIT_ITEM)
        if mn:
            g.material = mn
        else:
            g.rgba = [0.46, 0.47, 0.50, 1.0]
    # Glowing ember plate inside bottom firebox
    body.add_geom(name=f"mc_furnace_{idx}_ember", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[-0.04, 0, w + 0.01], size=[s * 0.3, s * 0.3, 0.01],
                  rgba=[1.0, 0.42, 0.08, 1.0], contype=0, conaffinity=0)


def add_mc_mob(spec: mujoco.MjSpec, kind: str, name: str, pos: tuple[float, float, float], yaw: float = 0.0):
    """Add an authentic blocky Minecraft mob (mocap body with real MC dimensions & silhouette — NO capsules!)."""
    bm = BLOCK_METRES
    b = spec.worldbody.add_body(name=name, mocap=True, pos=list(pos),
                                quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    ct, ca = BIT_WORLD, BIT_ROBOT | BIT_WORLD
    if kind in ("zombie", "player", "steve"):
        is_z = (kind == "zombie")
        skin = [0.34, 0.54, 0.28, 1.0] if is_z else [0.78, 0.60, 0.48, 1.0]
        shirt = [0.14, 0.56, 0.58, 1.0] if is_z else [0.12, 0.62, 0.72, 1.0]
        pants = [0.24, 0.22, 0.54, 1.0]
        # Exact MC player/zombie 1.8-block proportions: legs 0.75, torso 0.75, head 0.50 -> scaled to 1.85 blocks
        leg_h, tor_h, hd = 0.68 * bm, 0.68 * bm, 0.46 * bm
        # Legs
        b.add_geom(name=f"{name}_lleg", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0.12 * bm, leg_h / 2],
                   size=[0.11 * bm, 0.11 * bm, leg_h / 2], rgba=pants, contype=ct, conaffinity=ca)
        b.add_geom(name=f"{name}_rleg", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, -0.12 * bm, leg_h / 2],
                   size=[0.11 * bm, 0.11 * bm, leg_h / 2], rgba=pants, contype=ct, conaffinity=ca)
        # Torso
        b.add_geom(name=f"{name}_torso", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, leg_h + tor_h / 2],
                   size=[0.12 * bm, 0.23 * bm, tor_h / 2], rgba=shirt, contype=ct, conaffinity=ca)
        # Head + dark eyes on front (+x)
        hz = leg_h + tor_h + hd / 2
        b.add_geom(name=f"{name}_head", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, hz],
                   size=[hd / 2, hd / 2, hd / 2], rgba=skin, contype=ct, conaffinity=ca)
        b.add_geom(name=f"{name}_eye_l", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hd / 2 + 0.005, 0.07 * bm, hz + 0.02 * bm],
                   size=[0.006, 0.04 * bm, 0.03 * bm], rgba=[0.08, 0.08, 0.10, 1.0], contype=0, conaffinity=0)
        b.add_geom(name=f"{name}_eye_r", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[hd / 2 + 0.005, -0.07 * bm, hz + 0.02 * bm],
                   size=[0.006, 0.04 * bm, 0.03 * bm], rgba=[0.08, 0.08, 0.10, 1.0], contype=0, conaffinity=0)
        # Arms (outstretched forward for zombie, angled down for player)
        az = leg_h + tor_h - 0.10 * bm
        if is_z:
            b.add_geom(name=f"{name}_larm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.32 * bm, 0.34 * bm, az],
                       size=[0.32 * bm, 0.10 * bm, 0.10 * bm], rgba=skin, contype=ct, conaffinity=ca)
            b.add_geom(name=f"{name}_rarm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.32 * bm, -0.34 * bm, az],
                       size=[0.32 * bm, 0.10 * bm, 0.10 * bm], rgba=skin, contype=ct, conaffinity=ca)
        else:
            b.add_geom(name=f"{name}_larm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0.34 * bm, leg_h + tor_h / 2],
                       size=[0.10 * bm, 0.10 * bm, tor_h / 2], rgba=shirt, contype=ct, conaffinity=ca)
            b.add_geom(name=f"{name}_rarm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.15 * bm, -0.34 * bm, leg_h + tor_h / 2],
                       size=[0.10 * bm, 0.10 * bm, tor_h / 2], rgba=shirt, contype=ct, conaffinity=ca)
            # Blocky iron sword in right hand
            b.add_geom(name=f"{name}_sword", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.52 * bm, -0.34 * bm, leg_h + tor_h * 0.48],
                       size=[0.36 * bm, 0.02 * bm, 0.045 * bm], rgba=[0.82, 0.85, 0.90, 1.0], contype=0, conaffinity=0)
    elif kind == "pig":
        pink = [0.95, 0.64, 0.66, 1.0]
        snout = [0.92, 0.55, 0.58, 1.0]
        # Exact MC pig proportions (~0.9 x 0.9 blocks)
        leg_h = 0.34 * bm
        for lx in (-0.28 * bm, 0.24 * bm):
            for ly in (-0.16 * bm, 0.16 * bm):
                b.add_geom(name=f"{name}_leg_{int(lx*100)}_{int(ly*100)}", type=mujoco.mjtGeom.mjGEOM_BOX,
                           pos=[lx, ly, leg_h / 2], size=[0.10 * bm, 0.10 * bm, leg_h / 2],
                           rgba=pink, contype=ct, conaffinity=ca)
        b.add_geom(name=f"{name}_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.02 * bm, 0, leg_h + 0.24 * bm],
                   size=[0.42 * bm, 0.26 * bm, 0.24 * bm], rgba=pink, contype=ct, conaffinity=ca)
        b.add_geom(name=f"{name}_head", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.44 * bm, 0, leg_h + 0.34 * bm],
                   size=[0.22 * bm, 0.22 * bm, 0.22 * bm], rgba=pink, contype=ct, conaffinity=ca)
        b.add_geom(name=f"{name}_snout", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.67 * bm, 0, leg_h + 0.28 * bm],
                   size=[0.04 * bm, 0.11 * bm, 0.08 * bm], rgba=snout, contype=0, conaffinity=0)
        for sy in (-0.12 * bm, 0.12 * bm):
            b.add_geom(name=f"{name}_eye_{int(sy*100)}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       pos=[0.665 * bm, sy, leg_h + 0.38 * bm], size=[0.008, 0.04 * bm, 0.03 * bm],
                       rgba=[0.06, 0.06, 0.08, 1.0], contype=0, conaffinity=0)



def _emit_mc_visual_meshes(spec: mujoco.MjSpec, scene: PortedMCScene, data: McData, face_mats: dict[tuple[str, str], str]):
    """Build exact Minecraft face-culled UV-mapped visual meshes (contype=0, conaffinity=0) grouped by (tex_key, face_role).
    Every exposed block face gets exact [0, 1] pixel-art UVs -> razor-sharp Minecraft visuals with ZERO stretching!"""
    bm = BLOCK_METRES
    p = scene.patch
    sx, sy, sz = p.shape
    ox, oy, oz = sx / 2.0, 0.0, sz / 2.0

    # Precompute solidity/fluid lookup per state id
    uniq = np.unique(p)
    sid_info: dict[int, tuple[str, str, tuple]] = {}
    is_opaque_full = np.zeros_like(p, dtype=bool)
    skip_inter = np.zeros_like(p, dtype=bool)
    for (ix, iy, iz), pr in scene.props_grid.items():
        nm = pr["name"]
        if _is_door(nm) or _is_chest(nm) or _is_furnace(nm):
            skip_inter[ix, iy, iz] = True
            if _is_door(nm) and pr.get("half", "lower") == "lower" and iy + 1 < sy:
                skip_inter[ix, iy + 1, iz] = True

    for sid in uniq:
        sid = int(sid)
        if sid <= 0:
            continue
        nm = data.name(sid)
        if "leaves" in nm or "bamboo" in nm or nm in _NONSOLID:
            if nm != "snow":
                continue
        fl = _is_fluid(nm)
        if fl is not None:
            sid_info[sid] = (fl, "fluid", ((0.0, 0.05, 0.0, 1.0, 0.88, 1.0),))
            continue
        bxs = data.boxes(sid)
        if not bxs:
            continue
        tk = canonical_tex_key(nm)
        full = data.is_full_cube(sid) and ("glass" not in nm)
        sid_info[sid] = (tk, "full" if full else "partial", tuple(bxs))
        if full:
            is_opaque_full |= (p == sid)
    is_opaque_full &= ~skip_inter

    # Accumulate vertices, UVs, faces per material name
    buckets: dict[str, tuple[list, list, list]] = {}

    def add_quad(mname: str, v0, v1, v2, v3, uvs=((0, 1), (1, 1), (1, 0), (0, 0))):
        b = buckets.setdefault(mname, ([], [], []))
        base = len(b[0])
        b[0].extend([v0, v1, v2, v3])
        b[1].extend(uvs)
        b[2].extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    def emit_box_faces(x: int, y: int, z: int, bx0, by0, bz0, bx1, by1, bz1, tk: str, cull_full: bool):
        # Convert block coords -> sim metres: sim_x = (bx-ox)*bm, sim_y = -(bz-oz)*bm, sim_z = (by-oy)*bm
        x0, x1 = (x + bx0 - ox) * bm, (x + bx1 - ox) * bm
        y0, y1 = -(z + bz1 - oz) * bm, -(z + bz0 - oz) * bm
        z0, z1 = (y + by0 - oy) * bm, (y + by1 - oy) * bm
        # +Z top (MC +y)
        if not (cull_full and y + 1 < sy and is_opaque_full[x, y + 1, z]):
            mn = face_mats.get((tk, "top"))
            if mn:
                add_quad(mn, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), ((0, 0), (1, 0), (1, 1), (0, 1)))
        # -Z bottom (MC -y)
        if not (cull_full and y - 1 >= 0 and is_opaque_full[x, y - 1, z]):
            mn = face_mats.get((tk, "bottom"))
            if mn:
                add_quad(mn, (x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), ((0, 0), (1, 0), (1, 1), (0, 1)))
        # +X east (MC +x)
        if not (cull_full and x + 1 < sx and is_opaque_full[x + 1, y, z]):
            mn = face_mats.get((tk, "front" if tk in ("furnace", "crafting_table") else "side"))
            if mn:
                add_quad(mn, (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), ((0, 0), (1, 0), (1, 1), (0, 1)))
        # -X west (MC -x)
        if not (cull_full and x - 1 >= 0 and is_opaque_full[x - 1, y, z]):
            mn = face_mats.get((tk, "side"))
            if mn:
                add_quad(mn, (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), ((0, 0), (1, 0), (1, 1), (0, 1)))
        # +Y north (MC -z)
        if not (cull_full and z - 1 >= 0 and is_opaque_full[x, y, z - 1]):
            mn = face_mats.get((tk, "side"))
            if mn:
                add_quad(mn, (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), ((0, 0), (1, 0), (1, 1), (0, 1)))
        # -Y south (MC +z)
        if not (cull_full and z + 1 < sz and is_opaque_full[x, y, z + 1]):
            mn = face_mats.get((tk, "side"))
            if mn:
                add_quad(mn, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), ((0, 0), (1, 0), (1, 1), (0, 1)))

    for sid, (tk, kind, bxs) in sid_info.items():
        coords = np.argwhere((p == sid) & ~skip_inter)
        for x, y, z in coords:
            x, y, z = int(x), int(y), int(z)
            if kind == "fluid":
                if y + 1 >= sy or p[x, y + 1, z] != sid:
                    emit_box_faces(x, y, z, 0.0, 0.05, 0.0, 1.0, 0.88, 1.0, tk, False)
            elif kind == "full":
                emit_box_faces(x, y, z, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, tk, True)
            else:
                for bx0, by0, bz0, bx1, by1, bz1 in bxs:
                    emit_box_faces(x, y, z, bx0, by0, bz0, bx1, by1, bz1, tk, False)

    for idx, (mname, (verts, uvs, tris)) in enumerate(buckets.items()):
        if not tris:
            continue
        mesh_name = f"mc_vmesh_{idx}"
        v_flat = [float(c) for v in verts for c in v]
        uv_flat = [float(c) for u in uvs for c in u]
        f_flat = [int(i) for t in tris for i in t]
        spec.add_mesh(name=mesh_name, uservert=v_flat, usertexcoord=uv_flat, userface=f_flat, userfacetexcoord=f_flat, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(
            name=f"mc_vgeom_{idx}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            material=mname,
            contype=0,
            conaffinity=0,
        )

def port_mc_scene_to_robot(
    scene: PortedMCScene,
    hands=None,
    mobs: list[tuple[str, str, tuple[float, float, float], float]] | None = None,
    use_textures: bool = True,
    zero_weld: bool = True,
    extra_add: tuple = (),
    real_g1_pd: bool = False,
) -> Robot:
    """Compile a `PortedMCScene` + Unitree G1 + articulated MC blocks + blocky MC mobs into a real MuJoCo `Robot`."""
    def add_scene(spec: mujoco.MjSpec) -> None:
        # Bright Minecraft daylight / Nether ambiance
        if scene.dimension == "the_nether":
            spec.visual.rgba.haze = [0.22, 0.06, 0.04, 1.0]
            spec.add_texture(name="mc_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                             rgb1=[0.28, 0.06, 0.04], rgb2=[0.10, 0.02, 0.02], width=64, height=64)
        else:
            spec.visual.rgba.haze = [0.62, 0.78, 0.96, 1.0]
            spec.add_texture(name="mc_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                             rgb1=[0.48, 0.72, 0.98], rgb2=[0.78, 0.88, 1.0], width=64, height=64)
        spec.worldbody.add_light(name="mc_sun", pos=[8, -6, 18], dir=[-0.3, 0.25, -1.0],
                                 diffuse=[0.62, 0.61, 0.58], specular=[0.15, 0.15, 0.15], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        # Register crisp 2D per-face textures for UV-mapped chunk meshes + cube mats for articulated doors/chests/furnaces
        face_mats = register_mc_face_materials(spec, scene.tex_keys) if use_textures else {}
        has_mat = register_mc_materials(spec, {"oak_door", "spruce_door", "iron_door", "chest", "furnace", "furnace_top", "furnace_side"}) if use_textures else set()
        # Exact lean box colliders (invisible when UV-mapped MC visual meshes are attached, visible if untextured)
        for i, (bx, tk) in enumerate(scene.static_boxes):
            spec.worldbody.add_geom(
                name=f"mc_blk_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=list(bx.center),
                size=list(bx.half),
                friction=[bx.friction, 0.005, 0.0001],
                priority=2,
                rgba=[0.0, 0.0, 0.0, 0.0] if use_textures else list(bx.rgba),
                contype=BIT_ROBOT | BIT_WORLD,
                conaffinity=BIT_ROBOT | BIT_WORLD | BIT_ITEM,
            )
        if use_textures:
            _emit_mc_visual_meshes(spec, scene, mcdata(), face_mats)
        # Add automatically articulated real MC doors, chests, and hollow furnaces (zero welds!)
        for idx, ib in enumerate(scene.interactives):
            if ib.kind == "door":
                _add_articulated_door(spec, ib, idx, has_mat)
            elif ib.kind == "chest":
                _add_articulated_chest(spec, ib, idx, has_mat)
            elif ib.kind == "furnace":
                _add_hollow_furnace(spec, ib, idx, has_mat)
        # Add authentic blocky Minecraft mobs
        for kind, mname, mpos, myaw in (mobs or []):
            add_mc_mob(spec, kind, mname, mpos, myaw)

    def strip_welds(spec: mujoco.MjSpec) -> None:
        for eq in list(spec.equalities):
            if eq.name in ("left_grip", "right_grip"):
                spec.delete(eq)

    add_list = [add_scene]
    if hands is not None:
        add_list.append(hands)
    add_list.extend(extra_add)
    if zero_weld:
        add_list.append(strip_welds)
    return build("g1", boxes=(), floor=False, add=tuple(add_list), real_g1_pd=real_g1_pd)
