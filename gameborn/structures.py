"""Real Minecraft World & Structure Terrain Builder with Synchronized PBR Depth-Map Surfaces + Climbing Holds.

Combines:
  1) Real 3D patches mined directly from Minecraft 26.1.2 Overworld Anvil (.mca) region files
     (sand dunes, gravel shores, forest hills, rocky cliffs, snow slopes, real generated structures),
  2) Multi-elevation authentic Minecraft structures built from genuine block states (village courtyards,
     desert temples, climbable stone-brick watchtowers with ladders/ledges, chasm bridges),
  3) Per-block material tagging into `gameborn.pbr_terrain.apply_pbr_to_boxes` so every sand/gravel/dirt/
     cobble/brick/plank/snow/ice block carries its synchronized randomized PBR micro-heightfield, tilt,
     friction, and contact compliance!
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .mc.anvil import World
from .mc.data import McData
from .mc.world import to_boxes
from .pbr_terrain import apply_pbr_to_boxes, material_for_block
from .spec import BLOCK_METRES, Box
from .terrain import BASE, CELLS, HEIGHT, TILE, Terrain

DEFAULT_REGION = Path(os.path.expanduser("~/mujocraft-envs/out/server-worldgen/world/dimensions/minecraft/overworld/region"))
STRUCTURE_KINDS = ("real_world", "village_courtyard", "desert_temple", "watchtower_climb", "bridge_chasm")

_STRUCTURE_SIGNATURES = ("plank", "cobble", "brick", "stair", "fence", "door", "slab", "sandstone", "log", "hay", "ladder")
_WATER_BLOCKS = ("water", "lava", "kelp", "seagrass")


def _voxel_materials(v: np.ndarray, data: McData) -> list[str]:
    """Per-box dominant material names matching `to_boxes(v, data)` ordering (column-wise fallback)."""
    # Map each unique state id to its block name once
    uniq = np.unique(v)
    id2name = {}
    for sid in uniq:
        sid = int(sid)
        if sid <= 0:
            continue
        try:
            id2name[sid] = data.name(sid)
        except Exception:
            id2name[sid] = "stone"
    return id2name


def _boxes_with_materials(v: np.ndarray, data: McData, origin=(0.0, float(BASE), 0.0), colours: bool = True) -> tuple[list[Box], list[str]]:
    """Build MuJoCo Boxes from Minecraft voxel grid v[x, y, z] and infer each Box's PBR material name.
    Note: `origin = (ox_blk, oy_blk, oz_blk)` is in Minecraft voxel coordinates, identical to `to_boxes()`!"""
    raw = to_boxes(v, data, origin=origin, colours=colours)
    sx, sy, sz = v.shape
    ox_b, oy_b, oz_b = origin
    id2name = _voxel_materials(v, data)
    mats: list[str] = []
    for b in raw:
        # Invert to_boxes(): bx = (vx - ox_b)*BM, by = -(vz - oz_b)*BM, bz = (vy - oy_b)*BM
        vx = int(np.clip(round(b.center[0] / BLOCK_METRES + ox_b - 0.5), 0, sx - 1))
        vz = int(np.clip(round(-b.center[1] / BLOCK_METRES + oz_b - 0.5), 0, sz - 1))
        vy = int(np.clip(round(b.center[2] / BLOCK_METRES + oy_b - 0.5), 0, sy - 1))
        sid = int(v[vx, vy, vz])
        if sid <= 0:
            # Check surface block right beneath center
            col = v[vx, : min(vy + 2, sy), vz]
            nz = np.nonzero(col)[0]
            sid = int(col[nz[-1]]) if len(nz) else 0
        bname = id2name.get(sid, "stone")
        mats.append(material_for_block(bname).name)
    return list(raw), mats


def mine_real_world_patches(
    data: McData,
    region: str | Path = DEFAULT_REGION,
    count: int = 16,
    seed: int = 0,
    prefer_structures: bool = True,
) -> list[tuple[np.ndarray, str]]:
    """Mine real 16x24x16 patches from real Minecraft Overworld .mca files.
    Returns list of (voxels[TILE, HEIGHT, TILE], tag) with dry walkable centers and varied real terrain/structures."""
    region = Path(region)
    if not region.exists():
        return []
    files = sorted(region.glob("r.*.mca"), key=lambda q: -q.stat().st_size)[:12]
    if not files:
        return []
    world = World(region, data)
    rng = np.random.default_rng(seed)
    air = 0
    patches: list[tuple[np.ndarray, str]] = []
    tries = 0
    max_tries = count * 40

    while len(patches) < count and tries < max_tries:
        tries += 1
        f = files[int(rng.integers(0, len(files)))]
        parts = f.stem.split(".")
        rx, rz = int(parts[1]), int(parts[2])
        wx = rx * 512 + int(rng.integers(32, 480))
        wz = rz * 512 + int(rng.integers(32, 480))
        try:
            wy = world.surface_y(wx, wz)
            if wy < 40:
                continue
            raw = world.patch(wx - TILE // 2, wy + 1 - BASE, wz - TILE // 2, TILE, HEIGHT, TILE)
            if raw is None or raw.shape != (TILE, HEIGHT, TILE):
                continue
        except Exception:
            continue

        # Check center 4x4 isn't water/lava/empty void
        center_slice = raw[TILE // 2 - 1 : TILE // 2 + 2, BASE - 2 : BASE + 2, TILE // 2 - 1 : TILE // 2 + 2]
        bad = False
        struct_hits = 0
        mats_seen = set()
        for sid in np.unique(raw):
            sid = int(sid)
            if sid <= 0:
                continue
            try:
                nm = data.name(sid)
            except Exception:
                continue
            if any(w in nm for w in _WATER_BLOCKS):
                if sid in center_slice:
                    bad = True
                    break
            if any(k in nm for k in _STRUCTURE_SIGNATURES):
                struct_hits += 1
            mats_seen.add(material_for_block(nm).name)
        if bad:
            continue
        # Ensure center has solid ground right at BASE-1 and headroom above
        if not data.boxes(int(raw[TILE // 2, BASE - 1, TILE // 2])) or data.boxes(int(raw[TILE // 2, BASE, TILE // 2])):
            continue
        if data.boxes(int(raw[TILE // 2, BASE + 1, TILE // 2])):
            continue

        # Clear leaves/foliage overhead so camera & G1 head have clear visibility while keeping terrain & structures
        v = raw.copy()
        for sid in np.unique(v):
            sid = int(sid)
            if sid <= 0:
                continue
            try:
                nm = data.name(sid)
            except Exception:
                continue
            if any(k in nm for k in ("leaves", "short_grass", "tall_grass", "flower", "fern", "vine", "water")):
                v[v == sid] = air
        # Ensure solid foundation under patch so robot never falls through missing sub-surface cave chunks
        v[:, 0, :] = data.state_id("stone")
        tag = "real_structure" if struct_hits >= 2 else ("real_" + next(iter(mats_seen - {"stone_bricks"}), "terrain"))
        if prefer_structures and len(patches) < count // 2 and tries < max_tries // 2 and struct_hits == 0 and len(mats_seen) < 2:
            continue
        patches.append((v, tag))
    return patches


class StructureTiles:
    """Authentic Minecraft structure & climbable block tile builders (genuine block states)."""

    def __init__(self, data: McData, rng: np.random.Generator, real_patches: list[tuple[np.ndarray, str]] | None = None):
        self.d, self.rng = data, rng
        s = data.state_id
        self.grass = s("grass_block")
        self.dirt = s("dirt")
        self.sand = s("sand")
        self.sandstone = s("sandstone")
        self.gravel = s("gravel")
        self.cobble = s("cobblestone")
        self.bricks = s("stone_bricks")
        self.planks = s("oak_planks")
        self.slab_stone = s("stone_slab", {"type": "bottom"})
        self.slab_wood = s("oak_slab", {"type": "bottom"})
        self.real_patches = real_patches or []
        self._rp_idx = 0

    def _blank(self, block: int) -> np.ndarray:
        v = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
        v[:, :BASE, :] = block
        return v

    def real_world(self, d: float) -> tuple[np.ndarray, list[Box]]:
        if self.real_patches:
            v, _ = self.real_patches[self._rp_idx % len(self.real_patches)]
            self._rp_idx += 1
            return v.copy(), []
        return self.village_courtyard(d)

    def village_courtyard(self, d: float) -> tuple[np.ndarray, list[Box]]:
        """Cobblestone courtyard + dirt path + oak-plank village house with stepped roof & climbable ledges."""
        v = self._blank(self.grass)
        # Cobblestone central fighting courtyard + gravel border
        v[3:13, BASE - 1, 3:13] = self.cobble
        v[6:10, BASE - 1, 0:16] = self.dirt
        v[0:16, BASE - 1, 6:10] = self.gravel
        # Village house on one side (x=1..5, z=1..6) with stepped entrance + climbable wall
        h_wall = 2 + int(round(d * 2))
        v[1:5, BASE : BASE + h_wall, 1:5] = self.planks
        v[1:5, BASE, 1:5] = self.cobble
        v[5, BASE, 2:4] = self.slab_stone  # doorstep
        # Low cover wall & stepped parapet on opposite side
        v[11:14, BASE, 10:14] = self.cobble
        if d > 0.3:
            v[12:14, BASE + 1, 11:13] = self.bricks
        # Climbable ladder-rungs / handhold bars on house wall for Revo2 climbing!
        bars = self._wall_holds(5.02, 2.5, BASE, h_wall)
        return v, bars

    def desert_temple(self, d: float) -> tuple[np.ndarray, list[Box]]:
        """Sand floor + stepped sandstone pyramid tiers + corner pillars."""
        v = self._blank(self.sand)
        # Central stepped dais
        v[4:12, BASE - 1, 4:12] = self.sandstone
        # Four sandstone temple pillars (cover + climbable ledges)
        ph = 2 + int(round(d * 2))
        for px, pz in ((2, 2), (2, 12), (12, 2), (12, 12)):
            v[px : px + 2, BASE : BASE + ph, pz : pz + 2] = self.sandstone
        # Stepped altar wall on north edge
        v[5:11, BASE, 1:3] = self.sandstone
        v[6:10, BASE + 1, 1:2] = self.sandstone
        bars = self._wall_holds(3.98, 2.5, BASE, ph)
        return v, bars

    def watchtower_climb(self, d: float) -> tuple[np.ndarray, list[Box]]:
        """Stone-brick watchtower with explicit climbable vertical block face (ladders + ledges)."""
        v = self._blank(self.dirt)
        v[2:14, BASE - 1, 2:14] = self.cobble
        # Stone-brick tower platform (height 2..4 blocks)
        th = 2 + int(round(d * 2))
        v[10:14, BASE : BASE + th, 6:10] = self.bricks
        # Stepping stones leading up or around
        v[8:10, BASE, 7:9] = self.slab_stone
        # Climbable Revo2 handhold bars up the front face of the tower (x = 9.95, z = 7.5)
        bars = self._wall_holds(9.96, 7.5, BASE, th)
        return v, bars

    def bridge_chasm(self, d: float) -> tuple[np.ndarray, list[Box]]:
        """Elevated oak-plank & cobblestone bridge spanning a chasm (ideal for pearls, wind charges, knockback!)."""
        v = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
        v[:, : BASE - 3, :] = self.cobble  # chasm floor 3 blocks down
        # Two landing banks on west & east sides
        v[0:5, BASE - 3 : BASE, 2:14] = self.dirt
        v[0:5, BASE - 1, 2:14] = self.grass
        v[11:16, BASE - 3 : BASE, 2:14] = self.dirt
        v[11:16, BASE - 1, 2:14] = self.grass
        # Bridge deck (narrower at higher difficulty: 5 -> 3 blocks wide)
        w = max(3, 5 - int(round(d * 2)))
        z0 = (TILE - w) // 2
        v[4:12, BASE - 1, z0 : z0 + w] = self.planks
        # Bridge guard posts
        for bx in (5, 10):
            v[bx, BASE, z0] = self.cobble
            v[bx, BASE, z0 + w - 1] = self.cobble
        # Climbable escape rungs up chasm walls
        bars = self._wall_holds(5.02, 7.5, BASE - 3, 3) + self._wall_holds(10.98, 7.5, BASE - 3, 3)
        return v, bars

    def _wall_holds(self, bx: float, bz: float, y_start: int, n_blocks: int) -> list[Box]:
        """Generate Revo2-graspable ladder/climb handhold bars every 0.45 blocks up a structure face."""
        holds = []
        n_rungs = max(2, int(n_blocks * 2))
        for r in range(n_rungs):
            ry = (y_start - BASE + 0.35 + 0.48 * r) * BLOCK_METRES
            holds.append(Box(
                center=(bx * BLOCK_METRES, -bz * BLOCK_METRES, ry),
                half=(0.025, 0.24, 0.025),
                friction=1.0, rgba=(0.68, 0.48, 0.24, 1.0), bar=True,
            ))
        return holds


def build_structure_terrain(
    data: McData,
    levels: int = 3,
    kinds: tuple[str, ...] = STRUCTURE_KINDS,
    region: str | Path = DEFAULT_REGION,
    pbr: bool = True,
    pbr_subdivide: int = 2,
    pbr_amp: float = 1.0,
    seed: int = 0,
    colours: bool = True,
) -> Terrain:
    """Build a multi-row Terrain of real mined Minecraft world patches + structures + climbable holds,
    with optional synchronized PBR micro-depth maps applied to every walkable block surface!"""
    rng = np.random.default_rng(seed)
    real_patches = mine_real_world_patches(data, region=region, count=max(6, levels * 3), seed=seed) if "real_world" in kinds else []
    gen = StructureTiles(data, rng, real_patches=real_patches)
    tile_m = TILE * BLOCK_METRES
    cell = BLOCK_METRES / CELLS
    heights = np.zeros((len(kinds) * TILE * CELLS, levels * TILE * CELLS), dtype=np.float32)
    spawn = np.zeros((levels, len(kinds), 3), dtype=np.float32)
    all_boxes: list[Box] = []
    all_mats: list[str] = []

    for r in range(levels):
        diff = r / max(levels - 1, 1)
        for c, kind in enumerate(kinds):
            v, bars = getattr(gen, kind)(diff)
            ox = c * tile_m
            oy = -r * tile_m
            # to_boxes uses voxel-space origin: subtracted from (vx, vy, vz)!
            bx_list, mat_list = _boxes_with_materials(v, data, origin=(-float(c * TILE), float(BASE), -float(r * TILE)), colours=colours)
            all_boxes.extend(bx_list)
            all_mats.extend(mat_list)
            for bar in bars:
                all_boxes.append(Box(
                    center=(bar.center[0] + ox, bar.center[1] + oy, bar.center[2]),
                    half=bar.half, friction=bar.friction, rgba=bar.rgba, bar=True,
                ))
                all_mats.append("oak_planks")
            # Fill tile heightmap from solid blocks (z = 0.0 at y = BASE!)
            for x in range(TILE):
                for z in range(TILE):
                    col = v[x, :, z]
                    top = -BASE * BLOCK_METRES
                    for y in range(HEIGHT - 1, -1, -1):
                        if col[y] > 0:
                            bxs = data.boxes(int(col[y]))
                            if bxs:
                                top = (y + max(bx[4] for bx in bxs) - BASE) * BLOCK_METRES
                                break
                    ix0, iz0 = (c * TILE + x) * CELLS, (r * TILE + z) * CELLS
                    heights[ix0 : ix0 + CELLS, iz0 : iz0 + CELLS] = top
            # Spawn robot cleanly on center-ish walkable surface
            sx_b, sz_b = TILE // 2, TILE // 2
            top_c = float(heights[(c * TILE + sx_b) * CELLS, (r * TILE + sz_b) * CELLS])
            spawn[r, c] = (ox + (sx_b + 0.5) * BLOCK_METRES, oy - (sz_b + 0.5) * BLOCK_METRES, top_c)

    if pbr:
        boxes_final = apply_pbr_to_boxes(all_boxes, materials=all_mats, seed=seed + 7,
                                         subdivide=pbr_subdivide, amp_scale=pbr_amp, max_boxes=4500)
    else:
        boxes_final = tuple(all_boxes)

    return Terrain(boxes=boxes_final, heights=heights, spawn=spawn, kinds=kinds, levels=levels)
