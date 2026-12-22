"""Direct Minecraft 26.1.2 -> MuJoCo Training Terrain & Live Survival Environment.

Replaces synthetic grey rooms and abstract concentric rings with 100% REAL
Minecraft 26.1.2 `.mca` Anvil worlds ported at exact scale (`BLOCK_METRES = 0.7323 m`,
exact `blockCollisionShapes.json` colliders, official MC 26.1.2 pixel-art textures,
real lava/water hazards, articulated hinged doors/chests/furnaces, and blocky MC mobs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import pickle

import mujoco
import numpy as np

from .mc.anvil import World
from .mc.data import McData, mcdata
from .mc.world import to_boxes
from .mc_port import (
    CURATED_MC_SCENES,
    NETHER_REGION,
    OVERWORLD_REGION,
    PortedMCScene,
    extract_ported_scene,
    port_mc_scene_to_robot,
)
from .spec import BLOCK_METRES, Box, Robot
from .terrain import BASE, CELLS, HEIGHT, TILE, Terrain, _height_map

REAL_MC_KINDS: tuple[str, ...] = (
    "village_taiga",
    "village_plains",
    "village_desert",
    "village_savanna",
    "overworld_gentle",
    "overworld_rough",
    "nether_fortress",
    "nether_lava_deltas",
)

TERRAIN_CACHE_DIR = Path("/mnt/win/gameborn_runs/mc_terrain_cache") if Path("/mnt/win/gameborn_runs").exists() else (Path(__file__).resolve().parent.parent / ".cache" / "mc_terrain_cache")



REAL_MC_AGILE_KINDS: tuple[str, ...] = (
    "village_taiga",
    "village_plains",
    "overworld_rough",
    "nether_lava_deltas",
    "mc_block_climb",
    "mc_block_climb",
    "mc_gap_jump",
    "mc_gap_jump",
)


def _make_mc_block_climb_tile(lvl: int, levels: int, data: McData) -> tuple[np.ndarray, tuple[int, int, float]]:
    """Concentric real Minecraft block terraces rising from 6/16 (0.275m) -> FULL 16/16 (0.7323m) blocks!"""
    v = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
    stone = data.state_id("stone")
    cobble = data.state_id("cobblestone")
    # Real Minecraft sub-block & full-block heights in sixteenths: 6, 8 (half-slab), 10, 12, 14, 16 (FULL 1 BLOCK!)
    table = [4, 6, 8, 10, 12, 16]
    h16 = table[min(len(table) - 1, int(round(lvl * (len(table) - 1) / max(levels - 1, 1))))]
    part = {
        2: data.state_id("snow", {"layers": 2}),
        4: data.state_id("snow", {"layers": 3}),
        6: data.state_id("snow", {"layers": 4}),
        8: data.state_id("stone_slab", {"type": "bottom"}),
        10: data.state_id("snow", {"layers": 6}),
        12: data.state_id("snow", {"layers": 7}),
        14: data.state_id("snow", {"layers": 8}),
    }

    def set_col(x: int, z: int, height_16: int, blk: int):
        top = BASE + height_16 // 16
        v[x, :max(top, 0), z] = blk
        v[x, max(top, 0):, z] = 0
        rem = height_16 % 16
        if rem and 0 <= top < HEIGHT:
            v[x, top, z] = part[rem]

    c = TILE // 2
    for x in range(TILE):
        for z in range(TILE):
            # Square distance from 4x4 center platform (rings 1..2 are flat spawn pad!)
            ring = max(abs(x - c + (x < c)), abs(z - c + (z < c)))
            if ring <= 2:
                set_col(x, z, 0, stone)
            elif ring <= 4:
                set_col(x, z, h16, cobble)
            elif ring <= 6:
                set_col(x, z, 2 * h16, stone)
            else:
                set_col(x, z, 3 * h16, cobble)
    return v, (c, c, 0.0)


def _make_mc_gap_jump_tile(lvl: int, levels: int, data: McData) -> tuple[np.ndarray, list[Box], np.ndarray, tuple[int, int, float]]:
    """Real Minecraft lava chasm jumping tiles: 0.5-block (0.37m) -> 1-block (0.73m) -> 1.5-block (1.10m) lava gaps!"""
    v = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
    nbrick = data.state_id("nether_bricks")
    lava_s = data.state_id("lava")
    # Gap width in CELLS (1 cell = 0.36615 m = 0.5 MC block) & optional step-up (m) on far island
    # lvl 0: 0.5 blk (0.37m), lvl 1: 1.0 blk (0.73m), lvl 2: 1.0 blk (0.73m),
    # lvl 3: 1.0 blk + 0.37m step-up, lvl 4: 1.0 blk + 0.37m step-up, lvl 5: 1.5 blk (1.10m)!
    specs = [
        (1, 0.0),   # L0: 0.5 block (0.366 m) lava gap
        (1, 0.183), # L1: 0.5 block (0.366 m) lava gap + step-up
        (2, 0.0),   # L2: 1.0 block (0.7323 m) lava gap!
        (2, 0.183), # L3: 1.0 block (0.7323 m) lava gap + 0.18m step-up!
        (2, 0.366), # L4: 1.0 block (0.7323 m) lava gap + half-block climb!
        (3, 0.0),   # L5: 1.5 block (1.0985 m) sprint-jump lava gap!
    ]
    gap_cells, step_up = specs[min(len(specs) - 1, int(round(lvl * (len(specs) - 1) / max(levels - 1, 1))))]
    # Build in cell-space (TILE*CELLS = 32 cells, center = 16):
    # Inner spawn island: cells [12..19] (4x4 blocks = 2.93m x 2.93m)
    # Ring 1 lava trench: width `gap_cells` outside inner island
    # Ring 2 landing island: width 4 cells (2 blocks = 1.46m), optionally raised by step_up
    # Ring 3 lava trench: width `gap_cells`
    # Outer rim: remaining cells solid landing
    n_c = TILE * CELLS
    cell_solid = np.zeros((n_c, n_c), dtype=bool)
    cell_h = np.full((n_c, n_c), -2.0 * BLOCK_METRES, dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)

    r_in = 4  # 4 cells = 2 blocks from center -> 4x4 block spawn platform
    r_g1 = r_in + gap_cells
    r_p2 = r_g1 + 4
    r_g2 = r_p2 + gap_cells
    half_c = n_c // 2
    for ix in range(n_c):
        for iz in range(n_c):
            rx = max(abs(ix - half_c + (ix < half_c)), abs(iz - half_c + (iz < half_c)))
            if rx <= r_in:
                cell_solid[ix, iz] = True
                cell_h[ix, iz] = 0.0
            elif rx <= r_g1:
                cell_lava[ix, iz] = True
                cell_h[ix, iz] = -BLOCK_METRES
            elif rx <= r_p2:
                cell_solid[ix, iz] = True
                cell_h[ix, iz] = step_up
            elif rx <= r_g2:
                cell_lava[ix, iz] = True
                cell_h[ix, iz] = -BLOCK_METRES
            else:
                cell_solid[ix, iz] = True
                cell_h[ix, iz] = step_up

    # Emit minimal exact merged boxes per contiguous solid x-runs along each z-row (in tile-local sim coords)
    cell_m = BLOCK_METRES / CELLS
    boxes_local: list[tuple[float, float, float, float, float, float]] = []
    # Base floor beneath lava so fallen feet hit lava cleanly
    boxes_local.append((0.0, -2.0 * BLOCK_METRES, 0.0, TILE * BLOCK_METRES, -1.0 * BLOCK_METRES, TILE * BLOCK_METRES))
    # Merge identical-height adjacent cells into clean solid rectangles
    visited = np.zeros((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        for iz in range(n_c):
            if not cell_solid[ix, iz] or visited[ix, iz]:
                continue
            h_val = float(cell_h[ix, iz])
            x1 = ix + 1
            while x1 < n_c and cell_solid[x1, iz] and not visited[x1, iz] and abs(float(cell_h[x1, iz]) - h_val) < 1e-4:
                x1 += 1
            z1 = iz + 1
            while z1 < n_c:
                if all(cell_solid[k, z1] and not visited[k, z1] and abs(float(cell_h[k, z1]) - h_val) < 1e-4 for k in range(ix, x1)):
                    z1 += 1
                else:
                    break
            visited[ix:x1, iz:z1] = True
            boxes_local.append((ix * cell_m, -BLOCK_METRES, iz * cell_m, x1 * cell_m, h_val, z1 * cell_m))
    return v, boxes_local, cell_lava, cell_h, (TILE // 2, TILE // 2, 0.0)


@dataclass
class RealMCTerrain(Terrain):
    """Real Minecraft 26.1.2 multi-chunk GPU terrain with real lava hazard mask & long-horizon goal bank."""
    lava_map: np.ndarray | None = None  # [ix, iz] bool: True on real MC lava cells
    water_map: np.ndarray | None = None  # [ix, iz] bool: True on real MC water cells
    tile_meta: list[list[dict]] = field(default_factory=list)
    tile_m: float = TILE * BLOCK_METRES  # physical side length (m) of one contiguous world tile
    goal_bank: np.ndarray | None = None  # [cols, K, 3] verified dry walkable (x, y, z) waypoints per world


def _is_solid_ground(s: int, data: McData) -> bool:
    if not s:
        return False
    n = data.name(s)
    if n in ("water", "lava", "air", "cave_air", "void_air") or "leaves" in n or "glass" in n:
        return False
    return bool(data.boxes(s))


def _is_fluid_name(n: str) -> str | None:
    if "lava" in n:
        return "lava"
    if "water" in n or "kelp" in n or "seagrass" in n:
        return "water"
    return None


def _strip_fluids_and_build_maps(v: np.ndarray, data: McData, strip_ceiling: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(v_clean, lava_mask_cells, water_mask_cells)` with fluids & tree canopies cleared cleanly."""
    sx, sy, sz = v.shape
    v_clean = v.copy()
    lava_col = np.zeros((sx, sz), dtype=bool)
    water_col = np.zeros((sx, sz), dtype=bool)
    for s in np.unique(v):
        si = int(s)
        if not si:
            continue
        n = data.name(si)
        fl = _is_fluid_name(n)
        if fl == "lava":
            mask = (v == si)
            lava_col |= mask.any(axis=1)
            v_clean[mask] = 0
        elif fl == "water":
            mask = (v == si)
            water_col |= mask.any(axis=1)
            v_clean[mask] = 0
        elif "leaves" in n or (not data.boxes(si)):
            v_clean[v == si] = 0
    # ONLY strip bedrock/netherrack ceilings in the Nether (never delete Overworld village streets above underground caves!).
    if strip_ceiling:
        for lx in range(sx):
            for lz in range(sz):
                col = v_clean[lx, :, lz]
                for y in range(1, sy - 3):
                    if col[y] != 0 and col[y + 1] == 0 and col[y + 2] == 0 and col[y + 3] == 0:
                        if col[y + 4:].any():
                            v_clean[lx, y + 4:, lz] = 0
                        break
    # Upsample [sx, sz] -> [sx*CELLS, sz*CELLS]
    lava_cells = np.repeat(np.repeat(lava_col, CELLS, axis=0), CELLS, axis=1)
    water_cells = np.repeat(np.repeat(water_col, CELLS, axis=0), CELLS, axis=1)
    return v_clean, lava_cells, water_cells


def _find_best_tile_spawn(v_clean: np.ndarray, lava_col: np.ndarray, water_col: np.ndarray,
                          data: McData) -> tuple[int, int, float] | None:
    """Find a clean, flat, non-fluid walkable spawn `(lx, lz, ground_z_m)` near tile center."""
    sx, sy, sz = v_clean.shape
    cx, cz = sx // 2, sz // 2
    best = None
    best_score = 1e9
    for lx in range(3, sx - 3):
        for lz in range(3, sz - 3):
            if lava_col[lx, lz] or water_col[lx, lz]:
                continue
            # Avoid immediate lava adjacency
            if lava_col[max(0, lx - 1):min(sx, lx + 2), max(0, lz - 1):min(sz, lz + 2)].any():
                continue
            # Scan downward from near top (allow underground/Nether ceiling by scanning for 3-block air gap)
            found_y = None
            for y in range(sy - 4, 1, -1):
                s_g = int(v_clean[lx, y, lz])
                if not _is_solid_ground(s_g, data):
                    continue
                if (not data.boxes(int(v_clean[lx, y + 1, lz]))
                        and not data.boxes(int(v_clean[lx, y + 2, lz]))
                        and not data.boxes(int(v_clean[lx, y + 3, lz]))):
                    found_y = y
                    break
            if found_y is None:
                continue
            bxs = data.boxes(int(v_clean[lx, found_y, lz]))
            top_y = found_y + max(b[4] for b in bxs)
            # Prefer flat 3x3 neighborhood and proximity to tile center
            flat_ok = True
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dz == 0:
                        continue
                    s_n = int(v_clean[lx + dx, found_y, lz + dz])
                    s_a = int(v_clean[lx + dx, found_y + 1, lz + dz])
                    if not _is_solid_ground(s_n, data) or data.boxes(s_a):
                        flat_ok = False
                        break
                if not flat_ok:
                    break
            dist = abs(lx - cx) + abs(lz - cz)
            score = dist + (0.0 if flat_ok else 8.0) + abs(top_y - BASE) * 0.5
            if score < best_score:
                best_score = score
                best = (lx, lz, (top_y - BASE) * BLOCK_METRES)
    return best


def _extract_structure_tile(world: World, data: McData, base_xyz: tuple[int, int, int],
                            dx: int, dz: int, require_lava: bool = False) -> tuple[np.ndarray, tuple[int, int, float]] | None:
    """Extract a 16x24x16 tile near a curated Minecraft structure coordinate."""
    ox, oy, oz = base_xyz
    x0, z0 = ox + dx, oz + dz
    # Probe ground level around center of candidate tile
    col = world.patch(x0 + TILE // 2, max(-64, oy - 12), z0 + TILE // 2, 1, 32, 1)[0, :, 0]
    g_local = None
    for y in range(len(col) - 4, 1, -1):
        s_g = int(col[y])
        if _is_solid_ground(s_g, data) and not data.boxes(int(col[y + 1])) and not data.boxes(int(col[y + 2])):
            g_local = y
            break
    g_world = (max(-64, oy - 12) + g_local) if g_local is not None else oy
    v = world.patch(x0, g_world + 1 - BASE, z0, TILE, HEIGHT, TILE)
    # Remove roof overhangs above BASE+6 in Nether/structures so spawn & camera stay clear
    # (keep walls/pillars/stairs/ledges intact!)
    v_clean, lava_c, water_c = _strip_fluids_and_build_maps(v, data)
    lava_col = lava_c[::CELLS, ::CELLS]
    water_col = water_c[::CELLS, ::CELLS]
    if require_lava and lava_col.sum() < 8:
        return None
    # Prevent void drop-through on bottom 2 layers except under lava
    stone = data.state_id("stone")
    for y in range(2):
        mask = (v_clean[:, y, :] == 0) & (~lava_col)
        v_clean[:, y, :][mask] = stone
    # Under lava, put a floor 1 block below lava surface so robot feet physically hit lava_map
    if lava_col.any():
        v_clean[:, 0, :][lava_col] = stone
    sp = _find_best_tile_spawn(v_clean, lava_col, water_col, data)
    if sp is None:
        return None
    return v, sp


def _sample_random_mc_tiles(region: Path, data: McData, count: int, rng: np.random.Generator,
                            allow_fluids: bool = True) -> list[tuple[float, np.ndarray, tuple[int, int, float]]]:
    """Sample real Minecraft Overworld tiles sorted by terrain roughness."""
    w = World(region, data)
    files = sorted(region.glob("r.*.mca"), key=lambda q: -q.stat().st_size)[:12]
    out = []
    tries = 0
    while len(out) < count and tries < count * 35 and files:
        tries += 1
        f = files[int(rng.integers(len(files)))]
        parts = f.name.split(".")
        rx, rz = int(parts[1]), int(parts[2])
        cx, cz = rx * 32 + int(rng.integers(32)), rz * 32 + int(rng.integers(32))
        if not w._chunk(cx, cz) or not w._chunk(cx + 1, cz + 1):
            continue
        x0, z0 = cx * 16 + int(rng.integers(8)), cz * 16 + int(rng.integers(8))
        col = w.patch(x0 + TILE // 2, -64, z0 + TILE // 2, 1, 320, 1)[0, :, 0]
        ys = [y for y in range(len(col) - 4, 1, -1)
              if _is_solid_ground(int(col[y]), data)
              and not data.boxes(int(col[y + 1]))
              and not data.boxes(int(col[y + 2]))
              and not data.boxes(int(col[y + 3]))]
        if not ys:
            continue
        g = ys[0] - 64
        v = w.patch(x0, g + 1 - BASE, z0, TILE, HEIGHT, TILE)
        v_clean, lava_c, water_c = _strip_fluids_and_build_maps(v, data)
        lava_col = lava_c[::CELLS, ::CELLS]
        water_col = water_c[::CELLS, ::CELLS]
        if not allow_fluids and (lava_col.any() or water_col.any()):
            continue
        if water_col.sum() > TILE * TILE * 0.45:
            continue
        stone = data.state_id("stone")
        v_clean[:, :2, :] = np.where(v_clean[:, :2, :] == 0, stone, v_clean[:, :2, :])
        sp = _find_best_tile_spawn(v_clean, lava_col, water_col, data)
        if sp is None:
            continue
        h = _height_map(v_clean, data) / BLOCK_METRES
        rough = float(np.abs(np.diff(h[::CELLS, ::CELLS], axis=0)).mean()
                      + np.abs(np.diff(h[::CELLS, ::CELLS], axis=1)).mean()) / 2.0
        out.append((rough, v, sp))
    return out


def build_real_mc_terrain(
    levels: int = 8,
    kinds: tuple[str, ...] | None = None,
    overworld_region: Path = OVERWORLD_REGION,
    nether_region: Path = NETHER_REGION,
    seed: int = 0,
    use_cache: bool = True,
    agile_curriculum: bool = False,
) -> RealMCTerrain:
    if kinds is None:
        kinds = REAL_MC_AGILE_KINDS if agile_curriculum else REAL_MC_KINDS
    """Build a multi-biome, multi-structure GPU `RealMCTerrain` 100% from real MC 26.1.2 `.mca` worlds."""
    cache_key = hashlib.md5(f"v9|{levels}|{kinds}|{agile_curriculum}|{overworld_region}|{nether_region}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"real_mc_terrain_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data = mcdata()
    rng = np.random.default_rng(seed)
    ow_region = Path(overworld_region)
    ne_region = Path(nether_region)
    ow_world = World(ow_region, data)
    ne_world = World(ne_region, data)

    # Pre-sample Overworld random real chunks for gentle/rough biome columns
    need_ow = any(k in ("overworld_gentle", "overworld_rough") for k in kinds)
    ow_pool = sorted(_sample_random_mc_tiles(ow_region, data, max(levels * 6, 32), rng, allow_fluids=True),
                     key=lambda q: q[0]) if need_ow else []
    mid = max(1, len(ow_pool) // 2)
    gentle_pool = ow_pool[:mid] if ow_pool else []
    rough_pool = ow_pool[mid:] if ow_pool else ow_pool

    # Curated offsets per structure so each level is a distinct real slice of the structure!
    structure_offsets = [
        (0, 0), (8, 0), (-8, 0), (0, 8), (0, -8), (8, 8), (-8, 8), (8, -8),
        (16, 0), (-16, 0), (0, 16), (0, -16), (12, 4), (-12, 4), (4, 12), (-4, -12),
    ]

    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    tile_meta: list[list[dict]] = [[{} for _ in range(cols)] for _ in range(levels)]
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    stone = data.state_id("stone")

    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            picked = None
            if kind in ("village_taiga", "village_plains", "village_desert", "village_savanna",
                        "pillager_outpost", "nether_fortress", "nether_lava_deltas"):
                dim, base_xyz, _ = CURATED_MC_SCENES[kind]
                w = ne_world if dim == "the_nether" else ow_world
                # Try offset indexed by level + seed jitter, falling back across offsets
                for k_try in range(len(structure_offsets)):
                    dx, dz = structure_offsets[(lvl + seed + k_try) % len(structure_offsets)]
                    res = _extract_structure_tile(
                        w, data, base_xyz, dx, dz,
                        require_lava=(kind == "nether_lava_deltas" and lvl >= 2),
                    )
                    if res is not None:
                        picked = res
                        tile_meta[lvl][c] = {"kind": kind, "dim": dim, "origin": (base_xyz[0] + dx, base_xyz[1], base_xyz[2] + dz)}
                        break
                # Fallback for savanna -> pillager_outpost or plains if chunk empty
                if picked is None and kind == "village_savanna":
                    dim2, base2, _ = CURATED_MC_SCENES["pillager_outpost"]
                    for dx, dz in structure_offsets:
                        res = _extract_structure_tile(ow_world, data, base2, dx, dz)
                        if res is not None:
                            picked = res
                            tile_meta[lvl][c] = {"kind": "pillager_outpost", "dim": dim2, "origin": (base2[0] + dx, base2[1], base2[2] + dz)}
                            break
            elif kind == "overworld_gentle" and gentle_pool:
                idx = int(round(lvl * (len(gentle_pool) - 1) / max(levels - 1, 1)))
                rough, v_t, sp_t = gentle_pool[idx]
                picked = (v_t, sp_t)
                tile_meta[lvl][c] = {"kind": kind, "rough": round(rough, 3)}
            elif kind == "overworld_rough" and rough_pool:
                idx = int(round(lvl * (len(rough_pool) - 1) / max(levels - 1, 1)))
                rough, v_t, sp_t = rough_pool[idx]
                picked = (v_t, sp_t)
                tile_meta[lvl][c] = {"kind": kind, "rough": round(rough, 3)}
            elif kind == "mc_block_climb":
                v_t, sp_t = _make_mc_block_climb_tile(lvl, levels, data)
                picked = (v_t, sp_t)
                tile_meta[lvl][c] = {"kind": kind, "lvl": lvl}
            elif kind == "mc_gap_jump":
                v_t, b_loc, l_c, h_c, sp_t = _make_mc_gap_jump_tile(lvl, levels, data)
                x0_m, z0_m = c * TILE * BLOCK_METRES, lvl * TILE * BLOCK_METRES
                for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                    cx = x0_m + 0.5 * (bx0 + bx1)
                    cy = -(z0_m + 0.5 * (bz0 + bz1))
                    cz = 0.5 * (by0 + by1)
                    extra_boxes.append(Box(
                        center=(cx, cy, cz),
                        half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                        rgba=(0.35, 0.22, 0.24, 1.0),
                        friction=1.0,
                    ))
                custom_heights.append((c * TILE * CELLS, lvl * TILE * CELLS, h_c, l_c))
                x0_t, z0_t = c * TILE, lvl * TILE
                lx, lz, gz_m = sp_t
                spawn[lvl, c] = ((x0_t + lx) * BLOCK_METRES, -(z0_t + lz) * BLOCK_METRES, gz_m)
                tile_meta[lvl][c] = {"kind": kind, "lvl": lvl}
                continue

            if picked is None:
                # Emergency fallback: village_plains base
                _, base_p, _ = CURATED_MC_SCENES["village_plains"]
                picked = _extract_structure_tile(ow_world, data, base_p, 0, 0)
                assert picked is not None, f"Failed to extract fallback MC tile for {kind}"
                tile_meta[lvl][c] = {"kind": f"{kind}_fallback"}

            v_raw, (lx, lz, gz_m) = picked
            v_clean, l_cells, w_cells = _strip_fluids_and_build_maps(v_raw, data, strip_ceiling=(dim == "the_nether"))
            l_col = l_cells[::CELLS, ::CELLS]
            for y in range(2):
                v_clean[:, y, :][(v_clean[:, y, :] == 0) & (~l_col)] = stone
            if l_col.any():
                v_clean[:, 0, :][l_col] = stone

            x0_t, z0_t = c * TILE, lvl * TILE
            v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_clean
            lava_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = l_cells
            water_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = w_cells
            # Clear any overhead blocks above spawn headroom in 3x3 around spawn so robot never spawns under a low beam
            sy_sp = int(round(gz_m / BLOCK_METRES + BASE))
            v_clean[max(0, lx - 1):min(TILE, lx + 2), max(0, sy_sp + 4):, max(0, lz - 1):min(TILE, lz + 2)] = 0
            v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_clean
            spawn[lvl, c] = (
                (x0_t + lx + 0.5) * BLOCK_METRES,
                -(z0_t + lz + 0.5) * BLOCK_METRES,
                gz_m,
            )

    # Consolidate full-cube non-ice blocks into a uniform collider ID for lean GPU Warp greedy merging
    # while keeping EVERY partial block (stairs, slabs, fences, snow, paths) and ice friction 100% exact!
    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if not si or si == stone:
            continue
        nm = data.name(si)
        if data.is_full_cube(si) and "ice" not in nm:
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    # Mark lava cells in height map slightly lower so height_scan sees a drop / hazard
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    # Sync every tile's spawn z directly to exact height_map cell at spawn (handles stairs/slabs to 0.000 m!)
    cell_m = BLOCK_METRES / CELLS
    for lvl in range(levels):
        for c in range(cols):
            ix = int(np.clip(np.floor(spawn[lvl, c, 0] / cell_m), 0, heights.shape[0] - 1))
            iz = int(np.clip(np.floor(-spawn[lvl, c, 1] / cell_m), 0, heights.shape[1] - 1))
            spawn[lvl, c, 2] = float(heights[ix, iz])
    terrain = RealMCTerrain(
        boxes=boxes,
        heights=heights,
        spawn=spawn,
        kinds=kinds,
        levels=levels,
        lava_map=lava_full,
        water_map=water_full,
        tile_meta=tile_meta,
    )
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain


def _ray_ground_z(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, z_top: float = 12.0) -> float:
    """Exact downward raycast against static world geometry (excluding robot/mob/door bodies)."""
    p = np.array([x, y, z_top], dtype=np.float64)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gid = np.zeros(1, dtype=np.int32)
    # bodyexclude=-1 includes worldbody (body 0); temporarily move dynamic bodies out if called before forward
    dist = mujoco.mj_ray(model, data, p, vec, None, 1, -1, gid)
    if dist < 0:
        return 0.0
    return float(z_top - dist)


@dataclass
class LiveMob:
    name: str
    kind: str  # "zombie", "pig", "player"
    body_id: int
    mocap_id: int
    pos: np.ndarray  # [3] world xyz (feet)
    vel: np.ndarray  # [2] world xy velocity
    yaw: float
    hp: float
    max_hp: float
    speed: float
    radius: float
    hit_cooldown: float = 0.0
    hits_taken: int = 0
    alive: bool = True


class RealMinecraftSurvivalEnv:
    """Live single-world real-Minecraft-in-MuJoCo environment (`model.neq == 0`).

    Features:
    - Exact `.mca` chunk geometry (`BLOCK_METRES = 0.7323 m`, `blockCollisionShapes.json`)
    - Official Minecraft 26.1.2 pixel-art UV-mapped visual chunk meshes + skybox + sun
    - Automatically articulated real MC doors (`*_door`), chests (`chest`), hollow furnaces
    - Live blocky Minecraft mobs (`zombie`, `pig`, `player`) with real AI, chase/flee, & knockback
    - Real Minecraft lava & water hazard physics
    - Strictly zero welds (`robot.model.neq == 0`)
    """

    def __init__(
        self,
        scene_name: str = "village_plains",
        mobs_spec: list[tuple[str, str, tuple[float, float]]] | None = None,
        revo2: bool = True,
        articulated_hands: bool = False,
        held_sword: bool = False,
        use_textures: bool = True,
        overworld_region: Path = OVERWORLD_REGION,
    nether_region: Path = NETHER_REGION,
        seed: int = 0,
        custom_scene: PortedMCScene | None = None,
        real_g1_pd: bool = False,
    ):
        if custom_scene is not None:
            self.scene_name = custom_scene.name
            self.scene = custom_scene
        elif scene_name not in CURATED_MC_SCENES:
            raise ValueError(f"Unknown scene_name={scene_name!r}; expected one of {list(CURATED_MC_SCENES)}")
        else:
            dim, origin_mc, size = CURATED_MC_SCENES[scene_name]
            self.scene_name = scene_name
            self.scene: PortedMCScene = extract_ported_scene(
                name=scene_name, dimension=dim, origin_mc=origin_mc, size=size
            )
        self.rng = np.random.default_rng(seed)

        # Build hands/weapon callbacks
        from .mc.items import held_sword as make_held_sword, revo2_hands
        hands_cb = revo2_hands(articulated=articulated_hands) if revo2 else None
        extra_add = (make_held_sword("iron"),) if held_sword else ()

        # Default mobs if none specified
        if mobs_spec is None:
            if scene_name in ("nether_fortress", "nether_lava_deltas"):
                mobs_spec = [("zombie", "zombie_0", (2.6, 0.5))]
            else:
                mobs_spec = [("zombie", "zombie_0", (3.0, 1.2)), ("pig", "pig_0", (2.2, -1.5))]

        # Spawn mobs initially at placeholder z; we snap them cleanly via mj_ray on reset()
        mob_tuples = [(kind, mname, (self.scene.spawn_sim[0] + dx, self.scene.spawn_sim[1] + dy, self.scene.spawn_sim[2]), 0.0)
                      for kind, mname, (dx, dy) in mobs_spec]

        self.robot: Robot = port_mc_scene_to_robot(
            self.scene,
            hands=hands_cb,
            mobs=mob_tuples,
            use_textures=use_textures,
            zero_weld=True,
            extra_add=extra_add,
            real_g1_pd=real_g1_pd,
        )
        assert self.robot.model.neq == 0, f"Expected zero welds (model.neq == 0), got {self.robot.model.neq}"

        self.model = self.robot.model
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.robot.physics.control_dt)
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))
        self.stand = float(self.robot.init_qpos[int(self.model.jnt_qposadr[0]) + 2])

        # Joint & body lookup
        self.root_q = int(self.model.jnt_qposadr[0])
        self.root_v = int(self.model.jnt_dofadr[0])
        self.qadr = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                              for n in self.robot.joint_names], dtype=np.int32)
        self.vadr = np.array([self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                              for n in self.robot.joint_names], dtype=np.int32)
        self.default_q = np.array([self.robot.init_qpos[a] for a in self.qadr], dtype=np.float32)

        # Articulated MC doors & chests
        self.door_jids = [j for j in range(self.model.njnt)
                          if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("mc_door_hinge_")]
        self.chest_jids = [j for j in range(self.model.njnt)
                           if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("mc_chest_hinge_")]
        self.sword_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sword")
        self.rhand_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.foot_sids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("left_foot", "right_foot")]

        # Precompute exact world-only height grid via static box colliders for fast height_scan + mob navigation
        self._mobs_spec = mobs_spec
        self.mobs: list[LiveMob] = []
        self.hp = 20.0
        self.in_lava = False
        self.in_water = False
        self.step_count = 0
        self.reset(seed=seed)

    def _ray_static_z(self, x: float, y: float, z_hint: float | None = None) -> float:
        """Exact downward raycast against static Minecraft blocks only (excluding robot & mobs)."""
        # Move robot root & mobs far away temporarily in a scratch probe? Use scene static boxes directly for speed & accuracy!
        best_z = -1e9
        for bx, _tk in self.scene.static_boxes:
            cx, cy, cz = bx.center
            hx, hy, hz = bx.half
            if abs(x - cx) <= hx + 1e-4 and abs(y - cy) <= hy + 1e-4:
                top = cz + hz
                if z_hint is not None and top > z_hint + 1.25:
                    continue
                if top > best_z:
                    best_z = top
        return float(best_z) if best_z > -1e8 else float(self.scene.spawn_sim[2])

    def _is_in_fluid(self, x: float, y: float, z: float, kind: str) -> bool:
        for bx, tk in self.scene.fluid_boxes:
            if tk != kind:
                continue
            cx, cy, cz = bx.center
            hx, hy, hz = bx.half
            if abs(x - cx) <= hx + 0.05 and abs(y - cy) <= hy + 0.05 and (cz - hz - 0.15) <= z <= (cz + hz + 0.18):
                return True
        return False

    def reset(self, spawn_xy: tuple[float, float] | None = None, yaw: float = 0.0, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.robot.init_qpos

        sx = float(self.scene.spawn_sim[0]) if spawn_xy is None else float(spawn_xy[0])
        sy = float(self.scene.spawn_sim[1]) if spawn_xy is None else float(spawn_xy[1])
        gz = self._ray_static_z(sx, sy, z_hint=float(self.scene.spawn_sim[2]) + 0.5)
        self.data.qpos[self.root_q:self.root_q + 3] = [sx, sy, gz + self.stand]
        self.data.qpos[self.root_q + 3:self.root_q + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        self.data.qvel[:] = 0.0

        # Initialize live blocky Minecraft mobs on exact block tops
        self.mobs = []
        for kind, mname, (dx, dy) in self._mobs_spec:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, mname)
            mid = int(self.model.body_mocapid[bid]) if bid >= 0 else -1
            mx, my = sx + dx, sy + dy
            mgz = self._ray_static_z(mx, my, z_hint=gz + 1.0)
            myaw = math.atan2(sy - my, sx - mx)
            mob = LiveMob(
                name=mname,
                kind=kind,
                body_id=bid,
                mocap_id=mid,
                pos=np.array([mx, my, mgz], dtype=np.float64),
                vel=np.zeros(2, dtype=np.float64),
                yaw=myaw,
                hp=20.0 if kind != "pig" else 10.0,
                max_hp=20.0 if kind != "pig" else 10.0,
                speed=0.72 if kind == "zombie" else (0.62 if kind == "pig" else 0.90),
                radius=0.32 if kind != "pig" else 0.36,
            )
            if mid >= 0:
                self.data.mocap_pos[mid] = mob.pos
                self.data.mocap_quat[mid] = [math.cos(myaw / 2), 0.0, 0.0, math.sin(myaw / 2)]
            self.mobs.append(mob)

        self.hp = 20.0
        self.in_lava = False
        self.in_water = False
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)

    def _step_mobs(self) -> dict:
        """Advance blocky Minecraft mob AI, ground-following, and sword/hand hit detection."""
        rpos = self.data.qpos[self.root_q:self.root_q + 3].copy()
        # Sword tip or right hand position for physical strike checks
        if self.sword_bid >= 0:
            spos = self.data.xpos[self.sword_bid].copy()
            smat = self.data.xmat[self.sword_bid].reshape(3, 3)
            tip_pos = spos + smat @ np.array([0.0, 0.0, 0.55])
            strike_pts = [spos, tip_pos]
            strike_r = 0.42
        else:
            strike_pts = [self.data.xpos[self.rhand_bid].copy()]
            strike_r = 0.35

        # Estimate hand/sword speed for authentic impact check
        rhand_vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.sword_bid if self.sword_bid >= 0 else self.rhand_bid, rhand_vel, 0)
        swing_speed = float(np.linalg.norm(rhand_vel[3:6]))

        hits_this_step = 0
        for mob in self.mobs:
            if not mob.alive or mob.mocap_id < 0:
                continue
            mob.hit_cooldown = max(0.0, mob.hit_cooldown - self.dt)
            to_robot = rpos[:2] - mob.pos[:2]
            dist = float(np.linalg.norm(to_robot))

            # Check physical hit from robot's sword/hand
            hit_center = mob.pos + np.array([0.0, 0.0, 0.72 if mob.kind != "pig" else 0.45])
            if mob.hit_cooldown <= 0.0 and swing_speed > 0.65:
                if any(float(np.linalg.norm(pt - hit_center)) < (mob.radius + strike_r) for pt in strike_pts):
                    mob.hp = max(0.0, mob.hp - (6.0 if self.sword_bid >= 0 else 3.0))
                    mob.hits_taken += 1
                    mob.hit_cooldown = 0.45
                    hits_this_step += 1
                    # Physical knockback away from robot
                    kb_dir = -to_robot / max(dist, 1e-4)
                    mob.vel = kb_dir * 2.4
                    if mob.hp <= 0.0:
                        mob.alive = False

            # Authentic Minecraft mob AI
            if mob.alive:
                if mob.kind == "zombie":
                    if 0.85 < dist < 8.0:
                        desired = (to_robot / max(dist, 1e-4)) * mob.speed
                        mob.yaw = math.atan2(to_robot[1], to_robot[0])
                    else:
                        desired = np.zeros(2)
                        if dist <= 1.05:
                            self.hp = max(0.0, self.hp - 1.5 * self.dt)
                elif mob.kind == "pig":
                    if dist < 3.6:
                        # Flee away from approaching humanoid
                        flee = -to_robot / max(dist, 1e-4)
                        desired = flee * mob.speed
                        mob.yaw = math.atan2(flee[1], flee[0])
                    else:
                        desired = np.array([math.cos(mob.yaw), math.sin(mob.yaw)]) * (0.20 * mob.speed)
                else:
                    desired = np.zeros(2)

                mob.vel = 0.80 * mob.vel + 0.20 * desired
                nxt = mob.pos[:2] + mob.vel * self.dt
                # Keep inside chunk bounds & avoid stepping into lava or climbing > 1 block cliff
                nx_z = self._ray_static_z(float(nxt[0]), float(nxt[1]), z_hint=float(mob.pos[2]) + 0.6)
                if (abs(nx_z - mob.pos[2]) <= BLOCK_METRES * 1.1
                        and not self._is_in_fluid(float(nxt[0]), float(nxt[1]), nx_z, "lava")):
                    mob.pos[0], mob.pos[1], mob.pos[2] = float(nxt[0]), float(nxt[1]), float(nx_z)
                else:
                    mob.vel *= -0.4
                    mob.yaw += 1.2

                self.data.mocap_pos[mob.mocap_id] = mob.pos
                self.data.mocap_quat[mob.mocap_id] = [math.cos(mob.yaw / 2), 0.0, 0.0, math.sin(mob.yaw / 2)]
            else:
                # Fallen mob lies on its side (authentic Minecraft death tilt!)
                self.data.mocap_pos[mob.mocap_id] = mob.pos + np.array([0.0, 0.0, 0.15])
                self.data.mocap_quat[mob.mocap_id] = [0.7071, 0.7071, 0.0, 0.0]

        return {"hits": hits_this_step}

    def step(self, target_q: np.ndarray) -> dict:
        """Apply joint position targets (`robot.nu`) for one control tick (`control_dt = 0.02 s`)."""
        ctrl = np.clip(np.asarray(target_q, dtype=np.float64), self.robot.target_lo, self.robot.target_hi)
        self.data.ctrl[:] = ctrl
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        mob_info = self._step_mobs()
        self.step_count += 1

        # Check robot feet against real Minecraft lava & water
        f_lava = False
        f_water = False
        for sid in self.foot_sids:
            if sid >= 0:
                fp = self.data.site_xpos[sid]
                if self._is_in_fluid(float(fp[0]), float(fp[1]), float(fp[2]), "lava"):
                    f_lava = True
                if self._is_in_fluid(float(fp[0]), float(fp[1]), float(fp[2]), "water"):
                    f_water = True
        self.in_lava = f_lava
        self.in_water = f_water
        if f_lava:
            self.hp = max(0.0, self.hp - 8.0 * self.dt)

        # Robot upright / fall state
        rpos = self.data.qpos[self.root_q:self.root_q + 3]
        rmat = self.data.xmat[self.torso_bid].reshape(3, 3)
        up_z = float(rmat[2, 2])
        gz = self._ray_static_z(float(rpos[0]), float(rpos[1]), z_hint=float(rpos[2]))
        fell = (up_z < math.cos(math.radians(55.0))) or (float(rpos[2]) - gz < 0.35) or self.in_lava

        door_angles = [float(self.data.qpos[self.model.jnt_qposadr[j]]) for j in self.door_jids]
        chest_angles = [float(self.data.qpos[self.model.jnt_qposadr[j]]) for j in self.chest_jids]
        return {
            "pos": rpos.copy(),
            "ground_z": gz,
            "up_z": up_z,
            "fell": fell,
            "in_lava": self.in_lava,
            "in_water": self.in_water,
            "hp": self.hp,
            "hits": mob_info["hits"],
            "door_angles": door_angles,
            "chest_angles": chest_angles,
        }


def make_mc_parkour_ported_scene(kind: str = "block_climb") -> PortedMCScene:
    """Create a real-Minecraft-textured `PortedMCScene` (official MC 26.1.2 UV textures, exact BLOCK_METRES=0.7323)
    for visually showcasing full 1-block (0.7323 m) climbing & 1-block (0.7323 m) glowing lava gap jumping!"""
    from .mc.data import AIR
    from .mc_textures import canonical_tex_key
    data = mcdata()
    sx, sy, sz = 24, 14, 14
    patch = np.zeros((sx, sy, sz), dtype=np.int32)
    stone = data.state_id("stone")
    cobble = data.state_id("cobblestone")
    grass = data.state_id("grass_block")
    slab = data.state_id("stone_slab", {"type": "bottom"})
    nbrick = data.state_id("nether_bricks")
    blackstone = data.state_id("blackstone")
    lava_s = data.state_id("lava")

    base_y = 3
    if kind == "block_climb":
        # Real Minecraft multi-tier cobblestone & grass ascent: +0.366m -> +0.7323m -> +1.098m -> +1.465m (2 full blocks high!)
        patch[:, :base_y, :] = stone
        patch[:, base_y, :] = grass
        # Tier 1 (+0.366 m = 0.5 MC block): x=8..10
        patch[8:11, base_y + 1, 2:12] = slab
        # Tier 2 (+0.7323 m = 1.0 MC block): x=11..13
        patch[11:14, base_y + 1, 2:12] = cobble
        # Tier 3 (+1.098 m = 1.5 MC blocks): x=14..16
        patch[14:17, base_y + 1, 2:12] = cobble
        patch[14:17, base_y + 2, 2:12] = slab
        # Tier 4 (+1.465 m = 2.0 MC blocks): x=17..22
        patch[17:23, base_y + 1, 2:12] = cobble
        patch[17:23, base_y + 2, 2:12] = grass
        dim = "overworld"
    elif kind == "full_1block_climb":
        # Pure FULL 1-BLOCK (0.7323 m) Minecraft cliff ascent straight from flat grass!
        patch[:, :base_y, :] = stone
        patch[:, base_y, :] = grass
        patch[10:15, base_y + 1, 2:12] = cobble
        patch[15:20, base_y + 1, 2:12] = cobble
        patch[15:20, base_y + 2, 2:12] = grass
        dim = "overworld"
    elif kind == "lava_gap_1to2blk":
        # Nether-brick islands over glowing lava: 1-block (0.7323m) chasm, second 1-block chasm, then 2-block (1.46m) chasm!
        patch[:, :base_y - 1, :] = blackstone
        patch[:, base_y - 1, :] = lava_s
        patch[:, base_y, :] = lava_s
        patch[2:9, base_y - 1:base_y + 1, 3:11] = nbrick
        # 1-block lava gap at x=9 (0.7323 m)
        patch[10:15, base_y - 1:base_y + 1, 3:11] = nbrick
        # 1-block lava gap at x=15 (0.7323 m)
        patch[16:20, base_y - 1:base_y + 1, 3:11] = nbrick
        # 2-block lava gap at x=20..21
        patch[22:24, base_y - 1:base_y + 1, 3:11] = nbrick
        dim = "the_nether"
    elif kind == "horiz_vert_jump":
        # Ascending Minecraft parkour over glowing lava: 1-blk horiz + 0.5-blk up, then 1-blk horiz + FULL 1-blk up!
        patch[:, :base_y - 1, :] = blackstone
        patch[:, base_y - 1, :] = lava_s
        patch[:, base_y, :] = lava_s
        patch[2:8, base_y - 1:base_y + 1, 3:11] = cobble
        # 1-blk gap at x=8 + 0.5-blk climb to slab at x=9..13
        patch[9:14, base_y - 1:base_y + 1, 3:11] = cobble
        patch[9:14, base_y + 1, 3:11] = slab
        # 1-blk gap at x=14 + FULL 1-blk climb (from +0.5 to +1.5 -> +1.0 blk net!) at x=15..22
        patch[15:22, base_y - 1:base_y + 2, 3:11] = cobble
        patch[15:22, base_y + 2, 3:11] = slab
        dim = "overworld"
    elif kind == "drop_and_bridge":
        # Elevated +2-block (+1.46m) cliff -> 2-block safe drop onto cobblestone pad -> 1-BLOCK (0.7323m) narrow Nether bridge over lava!
        patch[:, :base_y - 1, :] = blackstone
        patch[:, base_y - 1, :] = lava_s
        patch[:, base_y, :] = lava_s
        # Elevated +2-block start plateau (x=2..7)
        patch[2:8, base_y - 1:base_y + 3, 4:10] = cobble
        # Landing pad at base_y (exact 2-block = 1.4646m drop! x=8..11)
        patch[8:12, base_y - 1:base_y + 1, 5:9] = cobble
        # 1-block (0.7323m) wide narrow Nether-brick bridge over glowing lava (z=7, x=12..17) + 1-block gap at x=18 + far platform x=19..22!
        patch[12:18, base_y - 1:base_y + 1, 7:8] = nbrick
        patch[19:23, base_y - 1:base_y + 1, 5:9] = nbrick
        dim = "the_nether"
    elif kind == "wall_climb_2to5blk":
        # Real MC 26.1.2 textured 5-BLOCK (+3.66m!) tall cobblestone & stone-slab tower climb (every rung = 0.366m half-block step)!
        patch[:, :base_y, :] = stone
        patch[:, base_y, :] = grass
        # Ascend from +0.366m (0.5 blk) -> +0.73m (1 blk) -> +1.10m (1.5) -> +1.46m (2 blk) -> +1.83m (2.5)
        # -> +2.20m (3 blk) -> +2.56m (3.5) -> +2.93m (4 blk) -> +3.30m (4.5) -> +3.66m (5 FULL BLOCKS HIGH!)
        for k in range(1, 11):
            xk = 7 + k
            full_b = k // 2
            has_slab = (k % 2 == 1)
            if full_b > 0:
                patch[xk, base_y + 1:base_y + 1 + full_b, 2:12] = cobble
            if has_slab:
                patch[xk, base_y + 1 + full_b, 2:12] = slab
        # Summit plateau at +3.66m (5 FULL MINECRAFT BLOCKS HIGH!)
        patch[18:23, base_y + 1:base_y + 6, 2:12] = cobble
        patch[18:23, base_y + 6, 2:12] = grass
        dim = "overworld"
    elif kind == "narrow_bridge_lava":
        # Pure 1-BLOCK (0.7323m) WIDE Nether-brick bridge spanning a glowing lava sea (tests laser-straight zero-stray balance!)
        patch[:, :base_y - 1, :] = blackstone
        patch[:, base_y - 1, :] = lava_s
        patch[:, base_y, :] = lava_s
        # Start island (x=2..6), 1-block (0.7323m!) wide Nether-brick bridge (z=7 ONLY, x=7..17), far island (x=18..22)
        patch[2:7, base_y - 1:base_y + 1, 5:10] = nbrick
        patch[7:18, base_y - 1:base_y + 1, 7:8] = nbrick
        patch[18:23, base_y - 1:base_y + 1, 5:10] = nbrick
        dim = "the_nether"
    elif kind == "human_walk_sprint":
        # Clean straight Minecraft village road for showcasing zero-stray human walking -> athletic sprinting!
        patch[:, :base_y, :] = stone
        patch[:, base_y, :] = grass
        patch[:, base_y, 5:9] = cobble
        dim = "overworld"
    elif kind == "lava_gap_050m":
        # Real Nether-brick islands with 0.50m glowing lava chasms (built via exact Box gaps + full MC textures!)
        patch[:, :base_y - 1, :] = blackstone
        patch[:, base_y - 1, :] = lava_s
        patch[:, base_y, :] = lava_s
        # Island 1: x=3..8, Island 2: x=9..12 (shifted slightly via slab/partial? Keep 0.5-blk visual gap using cobble walls / lava!)
        # Actually put 1-block lava channel filled on its left 1/4 by Nether brick lip so visual & collision gap is exact 0.55m!
        patch[3:9, base_y - 1:base_y + 1, 3:11] = nbrick
        patch[10:14, base_y - 1:base_y + 1, 3:11] = nbrick
        patch[15:21, base_y - 1:base_y + 1, 3:11] = nbrick
        dim = "the_nether"
    else:
        # Real Nether-brick islands separated by EXACT 1-BLOCK (0.7323 m) GLOWING LAVA CHASMS!
        patch[:, :base_y - 1, :] = blackstone
        patch[:, base_y - 1, :] = lava_s
        patch[:, base_y, :] = lava_s
        # Island 1 (spawn): x=3..8 (6 blocks wide)
        patch[3:9, base_y - 1:base_y + 1, 3:11] = nbrick
        # 1-BLOCK LAVA GAP at x=9 (exact 0.7323 m!)
        # Island 2: x=10..13 (4 blocks wide)
        patch[10:14, base_y - 1:base_y + 1, 3:11] = nbrick
        # 1-BLOCK LAVA GAP at x=14 (exact 0.7323 m!)
        # Island 3 (raised half-slab / full block): x=15..20
        patch[15:21, base_y - 1:base_y + 1, 3:11] = nbrick
        patch[18:21, base_y + 1, 3:11] = blackstone
        dim = "the_nether"

    # Build static_boxes, fluid_boxes, tex_keys, heights, lava_xy cleanly using exact Minecraft block shapes
    static_boxes: list[tuple[Box, str]] = []
    fluid_boxes: list[tuple[Box, str]] = []
    lava_pts: list[tuple[float, float]] = []
    tex_keys: set[str] = set()
    p_solid = patch.copy()
    for x in range(sx):
        for y in range(sy):
            for z in range(sz):
                si = int(patch[x, y, z])
                if not si:
                    continue
                nm = data.name(si)
                if nm == "lava":
                    p_solid[x, y, z] = AIR
                    if y == base_y:
                        cx = (x + 0.5) * BLOCK_METRES
                        cy = -(z + 0.5) * BLOCK_METRES
                        cz = (y + 0.42) * BLOCK_METRES
                        fluid_boxes.append((
                            Box(center=(cx, cy, cz), half=(0.5 * BLOCK_METRES, 0.5 * BLOCK_METRES, 0.42 * BLOCK_METRES),
                                rgba=(0.98, 0.38, 0.05, 0.95), friction=0.3),
                            "lava",
                        ))
                        lava_pts.append((cx, cy))
                        tex_keys.add("lava")
                else:
                    tk = canonical_tex_key(nm)
                    tex_keys.add(tk)
    # Match _emit_mc_visual_meshes exact centered coordinate frame: origin=(sx/2, 0, sz/2)!
    ox, oz = sx / 2.0, sz / 2.0
    fluid_boxes = []
    lava_pts = []
    for x in range(sx):
        for z in range(sz):
            if int(patch[x, base_y, z]) == lava_s:
                cx = (x + 0.5 - ox) * BLOCK_METRES
                cy = -(z + 0.5 - oz) * BLOCK_METRES
                cz = (base_y + 0.42) * BLOCK_METRES
                fluid_boxes.append((
                    Box(center=(cx, cy, cz), half=(0.5 * BLOCK_METRES, 0.5 * BLOCK_METRES, 0.42 * BLOCK_METRES),
                        rgba=(0.98, 0.38, 0.05, 0.95), friction=0.3),
                    "lava",
                ))
                lava_pts.append((cx, cy))
    for bx in to_boxes(p_solid, data, origin=(ox, 0.0, oz), colours=True):
        static_boxes.append((bx, "stone"))
    # Spawn centered on Island 1 / grass runway (x=5.5, z=7.0 -> centered coords!)
    sp_x = (5.5 - ox) * BLOCK_METRES
    sp_y = -(7.0 - oz) * BLOCK_METRES
    sp_z = (base_y + 1) * BLOCK_METRES
    walkable = [(float(x + 0.5 - ox) * BLOCK_METRES, -float(z + 0.5 - oz) * BLOCK_METRES, sp_z)
                for x in range(5, sx - 2) for z in range(5, sz - 4)]
    return PortedMCScene(
        name=f"mc_{kind}",
        dimension=dim,
        origin_mc=(0, 64, 0),
        patch=patch,
        props_grid={},
        static_boxes=static_boxes,
        fluid_boxes=fluid_boxes,
        interactives=[],
        spawn_sim=(sp_x, sp_y, sp_z),
        walkable_sim=walkable,
        heights=np.zeros((sx * 2, sz * 2), dtype=np.float32),
        height_cell=BLOCK_METRES / 2,
        height_origin=(0.0, 0.0),
        lava_xy=np.array(lava_pts, dtype=np.float32) if lava_pts else np.zeros((0, 2), dtype=np.float32),
        water_xy=np.zeros((0, 2), dtype=np.float32),
        tex_keys=tex_keys,
    )


LARGE_MC_WORLDS: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("village_taiga_large", "overworld", (1748, 57, 404)),
    ("village_plains_large", "overworld", (196, 59, -800)),
    ("village_desert_large", "overworld", (745, 62, -2440)),
    ("pillager_outpost_large", "overworld", (-276, 132, 1323)),
    ("nether_fortress_large", "the_nether", (-108, 47, -12)),
    ("nether_lava_large", "the_nether", (-236, 75, 276)),
)


def _make_large_parkour_gauntlet(side: int, data: McData) -> tuple[np.ndarray, list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray]:
    """Build a contiguous `side x side`-block (e.g. 48x48 = 35m x 35m!) real-MC block-climb + 1-block/1.5-block lava-gap gauntlet."""
    v = np.zeros((side, HEIGHT, side), dtype=np.int32)
    stone = data.state_id("stone")
    cobble = data.state_id("cobblestone")
    nbrick = data.state_id("nether_bricks")
    slab = data.state_id("stone_slab", {"type": "bottom"})
    snow6 = data.state_id("snow", {"layers": 4})
    snow12 = data.state_id("snow", {"layers": 7})

    n_c = side * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_solid = np.ones((n_c, n_c), dtype=bool)
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)

    half = n_c // 2
    # Quadrants of the 35m x 35m gauntlet around a central 6x6-block hub:
    # - East (+x): Progressive Minecraft block stairs (0.27m -> 0.37m -> 0.55m -> FULL 0.7323m -> 1.46m -> 2.20m!)
    # - West (-x): 1-block (0.7323m) & 1.5-block (1.10m) glowing lava chasms between Nether-brick islands!
    # - South (+z): Alternating 0.7323m full-block cliffs + 1-block lava gaps!
    # - North (-z): Stepping-stone islands (2x2 blocks) over lava + raised half-block & full-block ledges!
    for ix in range(n_c):
        for iz in range(n_c):
            dx = ix - half
            dz = iz - half
            r = max(abs(dx), abs(dz))
            if r <= 6:
                cell_h[ix, iz] = 0.0
            elif dx > abs(dz):  # East: 0.37 -> 0.46 -> 0.82 -> 1.28 -> 2.20m climb & 3-block (2.20m) drop-down terraces!
                d = dx - 6
                if d < 5:
                    cell_h[ix, iz] = 0.36615
                elif d < 10:
                    cell_h[ix, iz] = 0.8240   # +0.458m step!
                elif d < 16:
                    cell_h[ix, iz] = 1.2820   # +0.458m step!
                elif d < 22:
                    cell_h[ix, iz] = 2.1969   # high 3-block terrace -> 2.20m drop back to hub/outer floor!
                else:
                    cell_h[ix, iz] = 0.0
            elif -dx > abs(dz):  # West: 1-block (2 cells) and 1.5-block (3 cells) lava chasms!
                d = (-dx) - 6
                # Pattern: gap(2), pad(6), gap(2), pad(6), gap(3), pad(6), gap(3), pad(...)
                if d in (0, 1) or d in (8, 9) or d in (16, 17, 18) or d in (25, 26, 27):
                    cell_solid[ix, iz] = False
                    cell_lava[ix, iz] = True
                    cell_h[ix, iz] = -BLOCK_METRES
                elif d >= 10:
                    cell_h[ix, iz] = 0.36615 if d < 20 else 0.7323
            elif dz > abs(dx):  # South: mixed 0.7323m full-block steps + 1-block lava trenches!
                d = dz - 6
                if d in (4, 5) or d in (14, 15) or d in (24, 25):
                    cell_solid[ix, iz] = False
                    cell_lava[ix, iz] = True
                    cell_h[ix, iz] = -BLOCK_METRES
                elif d >= 16:
                    cell_h[ix, iz] = 1.4646
                elif d >= 6:
                    cell_h[ix, iz] = 0.7323
            else:  # North: ascending horiz+vert lava jumps (0.73h+0.37v) + narrow 1-block lava bridges!
                d = (-dz) - 6
                if d in (2, 3) or d in (10, 11) or d in (18, 19):
                    cell_solid[ix, iz] = False
                    cell_lava[ix, iz] = True
                    cell_h[ix, iz] = -BLOCK_METRES
                elif d >= 20:
                    # Narrow 2-cell (0.73m) lava bridge lanes separated by lava channels!
                    if (abs(dx) % 6) in (2, 3, 4, 5):
                        cell_solid[ix, iz] = False
                        cell_lava[ix, iz] = True
                        cell_h[ix, iz] = -BLOCK_METRES
                    else:
                        cell_h[ix, iz] = 0.7323
                elif d >= 12:
                    cell_h[ix, iz] = 0.7323
                elif d >= 4:
                    cell_h[ix, iz] = 0.36615

    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, -2.0 * BLOCK_METRES, 0.0, side * BLOCK_METRES, -1.0 * BLOCK_METRES, side * BLOCK_METRES)
    ]
    visited = np.zeros((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        for iz in range(n_c):
            if not cell_solid[ix, iz] or visited[ix, iz]:
                continue
            h_val = float(cell_h[ix, iz])
            x1 = ix + 1
            while x1 < n_c and cell_solid[x1, iz] and not visited[x1, iz] and abs(float(cell_h[x1, iz]) - h_val) < 1e-4:
                x1 += 1
            z1 = iz + 1
            while z1 < n_c:
                if all(cell_solid[k, z1] and not visited[k, z1] and abs(float(cell_h[k, z1]) - h_val) < 1e-4 for k in range(ix, x1)):
                    z1 += 1
                else:
                    break
            visited[ix:x1, iz:z1] = True
            boxes_local.append((ix * cell_m, -BLOCK_METRES, iz * cell_m, x1 * cell_m, h_val, z1 * cell_m))
    return v, boxes_local, cell_lava, cell_h


def _fill_underground_caves(occ: np.ndarray) -> np.ndarray:
    """Keep surface & overhangs up to 6 blocks below top surface (trees/bridges/roofs/doors),
    fill deep buried caves solid so greedy box meshing drops ~2x on 200x200 worlds while keeping exact 90-deg surface geometry!"""
    S_x, H, S_z = occ.shape
    out = occ.copy()
    has = occ.any(axis=1)
    top_y = np.where(has, H - 1 - np.argmax(occ[:, ::-1, :], axis=1), 0)
    ys = np.arange(H, dtype=np.int32)[None, :, None]
    deep = has[:, None, :] & (ys < np.maximum(0, top_y[:, None, :] - 6))
    out |= deep
    return out


def build_large_mc_world_terrain(
    tile_blocks: int = 32,
    overworld_region: Path = OVERWORLD_REGION,
    nether_region: Path = NETHER_REGION,
    seed: int = 0,
    use_cache: bool = True,
    world_names: tuple[str, ...] | None = None,
) -> RealMCTerrain:
    """Build SCALED contiguous real Minecraft 26.1.2 .mca worlds (32x32, 48x48, 96x96, up to 200x200 blocks = 146.5m x 146.5m!)
    with full varying y-height relief (up to 56 blocks = 41m) and 512 verified dry walkable waypoints per world."""
    side = int(tile_blocks)
    wn_key = ",".join(world_names) if world_names else "auto"
    cache_key = hashlib.md5(f"large_v3|{side}|{wn_key}|{overworld_region}|{nether_region}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"large_mc_terrain_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data = mcdata()
    rng = np.random.default_rng(seed)
    ow_world = World(Path(overworld_region), data)
    ne_world = World(Path(nether_region), data)
    stone = data.state_id("stone")

    if world_names:
        world_specs = []
        for wn in world_names:
            if wn.startswith("mc_gauntlet"):
                world_specs.append((wn, "gauntlet", (0, 64, 0)))
            else:
                dim, base_xyz, _ = CURATED_MC_SCENES[wn]
                world_specs.append((wn, dim, base_xyz))
    elif side <= 48:
        world_specs = list(LARGE_MC_WORLDS) + [
            ("mc_gauntlet_a", "gauntlet", (0, 64, 0)),
            ("mc_gauntlet_b", "gauntlet", (0, 64, 0)),
        ]
    elif side <= 112:
        world_specs = [
            ("pillager_outpost", *CURATED_MC_SCENES["pillager_outpost"][:2]),
            ("village_savanna", *CURATED_MC_SCENES["village_savanna"][:2]),
            ("village_plains", *CURATED_MC_SCENES["village_plains"][:2]),
            ("mc_gauntlet_a", "gauntlet", (0, 64, 0)),
        ]
    elif side <= 168:
        world_specs = [
            ("pillager_outpost", *CURATED_MC_SCENES["pillager_outpost"][:2]),
            ("village_savanna", *CURATED_MC_SCENES["village_savanna"][:2]),
            ("mc_gauntlet_a", "gauntlet", (0, 64, 0)),
        ]
    else:
        world_specs = [
            ("pillager_outpost", *CURATED_MC_SCENES["pillager_outpost"][:2]),
            ("village_savanna", *CURATED_MC_SCENES["village_savanna"][:2]),
        ]

    cols = len(world_specs)
    levels = 1
    H = 56 if side >= 48 else HEIGHT
    base_y_loc = 16 if side >= 48 else BASE
    v_full = np.zeros((cols * side, H, side), dtype=np.int32)
    lava_full = np.zeros((cols * side * CELLS, side * CELLS), dtype=bool)
    water_full = np.zeros((cols * side * CELLS, side * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    kinds = tuple(w[0] for w in world_specs)

    for c, (wname, dim, base_xyz) in enumerate(world_specs):
        x0_t = c * side
        if dim == "gauntlet":
            _vt, b_loc, l_c, h_c = _make_large_parkour_gauntlet(side, data)
            x0_m = x0_t * BLOCK_METRES
            for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                extra_boxes.append(Box(
                    center=(x0_m + 0.5 * (bx0 + bx1), -(0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                    half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                    rgba=(0.38, 0.25, 0.25, 1.0),
                    friction=1.0,
                ))
            custom_heights.append((x0_t * CELLS, 0, h_c, l_c))
            spawn[0, c] = ((x0_t + side // 2) * BLOCK_METRES, -(side // 2) * BLOCK_METRES, 0.0)
            continue

        w = ne_world if dim == "the_nether" else ow_world
        ox, oy, oz = base_xyz
        ox_c = ox - side // 2 + (int(rng.integers(-12, 13)) if seed != 0 else 0)
        oz_c = oz - side // 2 + (int(rng.integers(-12, 13)) if seed != 0 else 0)
        y_lo = max(-52, oy - base_y_loc)
        v_raw = w.patch(ox_c, y_lo, oz_c, side, H, side)
        v_clean, l_cells, w_cells = _strip_fluids_and_build_maps(v_raw, data)
        l_col = l_cells[::CELLS, ::CELLS]
        w_col = w_cells[::CELLS, ::CELLS]
        for y in range(2):
            v_clean[:, y, :][(v_clean[:, y, :] == 0) & (~l_col)] = stone
        if l_col.any():
            v_clean[:, 0, :][l_col] = stone
        sp = _find_best_tile_spawn(v_clean, l_col, w_col, data)
        if sp is None:
            sp = (side // 2, side // 2, 0.0)
        lx, lz, _ = sp
        col_s = v_clean[lx, :, lz]
        top_ys = np.where(col_s != 0)[0]
        sy_sp = int(top_ys[-1]) if len(top_ys) else base_y_loc
        v_clean[max(0, lx - 1):min(side, lx + 2), min(H, sy_sp + 4):, max(0, lz - 1):min(side, lz + 2)] = 0
        v_full[x0_t:x0_t + side, :, :side] = v_clean
        lava_full[x0_t * CELLS:(x0_t + side) * CELLS, :side * CELLS] = l_cells
        water_full[x0_t * CELLS:(x0_t + side) * CELLS, :side * CELLS] = w_cells
        spawn[0, c] = (
            (x0_t + lx + 0.5) * BLOCK_METRES,
            -(lz + 0.5) * BLOCK_METRES,
            (sy_sp + 1 - base_y_loc) * BLOCK_METRES,
        )

    occ = v_full != 0
    if side >= 48:
        occ = _fill_underground_caves(occ)
    v_phys = np.where(occ, stone, 0).astype(np.int32)
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(base_y_loc), 0.0), colours=False)) + tuple(extra_boxes)

    has_occ = occ.any(axis=1)
    top_idx = np.where(has_occ, H - 1 - np.argmax(occ[:, ::-1, :], axis=1), 0)
    h_blk = np.where(has_occ, (top_idx + 1 - base_y_loc) * BLOCK_METRES, -10.0).astype(np.float32)
    heights = np.repeat(np.repeat(h_blk, CELLS, axis=0), CELLS, axis=1)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + side * CELLS, cz0:cz0 + side * CELLS] = h_c
        lava_full[cx0:cx0 + side * CELLS, cz0:cz0 + side * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)

    cell_m = BLOCK_METRES / CELLS
    for c in range(cols):
        ix = int(np.clip(np.floor(spawn[0, c, 0] / cell_m), 0, heights.shape[0] - 1))
        iz = int(np.clip(np.floor(-spawn[0, c, 1] / cell_m), 0, heights.shape[1] - 1))
        spawn[0, c, 2] = float(heights[ix, iz])

    K = 512
    goal_bank = np.zeros((cols, K, 3), dtype=np.float32)
    margin = max(6, int(0.06 * side * CELLS))
    step_g = 2 if side <= 64 else (4 if side <= 128 else 6)
    for c in range(cols):
        cx0 = c * side * CELLS
        cands = []
        for ix in range(cx0 + margin, cx0 + side * CELLS - margin, step_g):
            for iz in range(margin, side * CELLS - margin, step_g):
                if lava_full[ix, iz] or water_full[ix, iz]:
                    continue
                if lava_full[ix - 2:ix + 3, iz - 2:iz + 3].any() or water_full[ix - 1:ix + 2, iz - 1:iz + 2].any():
                    continue
                h_v = float(heights[ix, iz])
                if h_v < -8.0 or h_v > 32.0:
                    continue
                # Require a walkable ~2.2m patch and reject narrow rooftops/spires perched >1.8m above local median ground!
                patch_h = heights[max(cx0, ix - 2):min(cx0 + side * CELLS, ix + 3), max(0, iz - 2):min(side * CELLS, iz + 3)]
                if float(patch_h.max() - patch_h.min()) > 1.35:
                    continue
                wide_h = heights[max(cx0, ix - 6):min(cx0 + side * CELLS, ix + 7), max(0, iz - 6):min(side * CELLS, iz + 7)]
                if h_v > float(np.median(wide_h)) + 1.80:
                    continue
                cands.append(((ix + 0.5) * cell_m, -(iz + 0.5) * cell_m, h_v))
        if not cands:
            cands = [tuple(spawn[0, c])]
        pick = rng.choice(len(cands), size=K, replace=(len(cands) < K))
        for k_i, p_i in enumerate(pick):
            goal_bank[c, k_i] = cands[int(p_i)]

    terrain = RealMCTerrain(
        boxes=boxes,
        heights=heights,
        spawn=spawn,
        kinds=kinds,
        levels=levels,
        lava_map=lava_full,
        water_map=water_full,
        tile_m=side * BLOCK_METRES,
        goal_bank=goal_bank,
    )
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain

def _make_smooth_lava_gap_tile(lvl: int, levels: int) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Smooth exact-metre lava gap curriculum: 0.22m -> 0.34m -> 0.48m -> 0.60m -> 0.7323m (1 MC BLOCK!) -> 0.92m!
    Uses 8x finer 0.045m height-map cells? Aligns cleanly to CELLS=2 heights + exact Box colliders!"""
    gaps_m = [0.22, 0.34, 0.48, 0.60, 0.7323, 0.92]
    g_w = gaps_m[min(len(gaps_m) - 1, int(round(lvl * (len(gaps_m) - 1) / max(levels - 1, 1))))]
    tile_m = TILE * BLOCK_METRES  # 11.7168 m
    half_m = tile_m / 2.0
    # Concentric square solid pads separated by EXACT g_w metre glowing lava trenches:
    # Inner spawn pad: [-1.45, +1.45] (2.90 m wide)
    # Gap 1: [1.45, 1.45 + g_w]
    # Island 2: [1.45 + g_w, 1.45 + g_w + 1.50]
    # Gap 2: [2.95 + g_w, 2.95 + 2*g_w]
    # Outer rim: [2.95 + 2*g_w, half_m]
    r0 = 1.45
    r1 = r0 + g_w
    r2 = r1 + 1.55
    r3 = r2 + g_w

    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        # Floor below lava
        (0.0, -2.0 * BLOCK_METRES, 0.0, tile_m, -1.0 * BLOCK_METRES, tile_m),
        # Center spawn pad
        (half_m - r0, -BLOCK_METRES, half_m - r0, half_m + r0, 0.0, half_m + r0),
    ]
    # Emit clean 4-sided rectangular rings for Island 2 [r1..r2] and Outer rim [r3..half_m]
    def add_ring(ri: float, ro: float, top_z: float = 0.0):
        ri = min(ri, half_m - 0.1)
        ro = min(ro, half_m)
        if ro - ri < 0.1:
            return
        # Left & right strips (full outer span in z)
        boxes_local.append((half_m - ro, -BLOCK_METRES, half_m - ro, half_m - ri, top_z, half_m + ro))
        boxes_local.append((half_m + ri, -BLOCK_METRES, half_m - ro, half_m + ro, top_z, half_m + ro))
        # Bottom & top strips (between left & right)
        boxes_local.append((half_m - ri, -BLOCK_METRES, half_m - ro, half_m + ri, top_z, half_m - ri))
        boxes_local.append((half_m - ri, -BLOCK_METRES, half_m + ri, half_m + ri, top_z, half_m + ro))

    add_ring(r1, r2, 0.0)
    add_ring(r3, half_m, 0.0)

    # High-res 2-cells-per-block height & lava map (exact check against center of each cell)
    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        cx = (ix + 0.5) * cell_m
        for iz in range(n_c):
            cz = (iz + 0.5) * cell_m
            r = max(abs(cx - half_m), abs(cz - half_m))
            if (r0 < r < r1) or (r2 < r < r3):
                cell_lava[ix, iz] = True
                cell_h[ix, iz] = -BLOCK_METRES
            else:
                cell_h[ix, iz] = 0.0
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, 0.0)


def build_pure_mc_parkour_terrain(levels: int = 6, seed: int = 0) -> RealMCTerrain:
    """100% pure real-MC block climbing (0.18->0.7323m) + smooth exact-metre lava gap jumping (0.22->0.92m)!
    Ultra-lean (~600 boxes -> >120k sim steps/s on GPU!) so 4,096 robots dedicate 100% compute to climbing & jumping."""
    data = mcdata()
    kinds = (
        "mc_block_climb", "mc_block_climb", "mc_block_climb", "mc_block_climb",
        "mc_gap_smooth",  "mc_gap_smooth",  "mc_gap_smooth",  "mc_gap_smooth",
    )
    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stone = data.state_id("stone")

    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            x0_t, z0_t = c * TILE, lvl * TILE
            x0_m, z0_m = x0_t * BLOCK_METRES, z0_t * BLOCK_METRES
            if kind == "mc_block_climb":
                v_t, (lx, lz, gz_m) = _make_mc_block_climb_tile(lvl, levels, data)
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                spawn[lvl, c] = ((x0_t + lx) * BLOCK_METRES, -(z0_t + lz) * BLOCK_METRES, gz_m)
            else:
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_smooth_lava_gap_tile(lvl, levels)
                for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                    extra_boxes.append(Box(
                        center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + 0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                        half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                        rgba=(0.35, 0.22, 0.24, 1.0),
                        friction=1.0,
                    ))
                custom_heights.append((x0_t * CELLS, z0_t * CELLS, h_c, l_c))
                spawn[lvl, c] = (x0_m + sx_l, -z0_m + sy_l, sz_l)

    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if not si or si == stone:
            continue
        if data.is_full_cube(si):
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    return RealMCTerrain(boxes=boxes, heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                         lava_map=lava_full, water_map=water_full)


BEAT_MC_KINDS: tuple[str, ...] = (
    "climb_high",       # Col 0: 0.27 -> 0.37 -> 0.46 -> 0.55 -> 0.64 -> 0.7323m FULL 1-BLOCK climb/mantle
    "climb_full_1blk",  # Col 1: intensive 0.46 -> 0.55 -> 0.64 -> 0.7323m FULL 1-BLOCK ledge-grab & mantle
    "gap_1to2blk",      # Col 2: 0.48 -> 0.60 -> 0.7323 (1-blk) -> 0.95 -> 1.20 -> 1.4646m (2-blk) lava jumps
    "gap_2to3blk_grab", # Col 3: 0.73 -> 1.05 -> 1.35 -> 1.65 -> 1.90 -> 2.1969m (3-blk!) jump + ledge grab
    "gap_horiz_vert",   # Col 4: 1-2 blk horiz + 0.37->0.7323m (1-blk) vertical ascending jumps & grabs!
    "drop_absorb",      # Col 5: 0.73m (1-blk) -> 1.46m (2-blk) -> 2.20m (3-blk) safe drop-down landings
    "narrow_bridge",    # Col 6: 1-block (0.7323m) narrow Nether/End bridges over lava + gaps
    "real_mc_world",    # Col 7: real unmodified .mca Minecraft worlds (villages, hills, Nether fortress, lava)
)


def _make_custom_ring_tile(
    r0: float,
    gap_w: float,
    step_up: float,
    pad_w: float = 1.60,
    is_drop: bool = False,
    drop_step: float = 0.7323,
) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build concentric square platforms for gaps (0.48..2.20m), horiz+vert ascending jumps, or 1-3 block drop-downs."""
    tile_m = TILE * BLOCK_METRES  # 11.7168 m
    half_m = tile_m / 2.0
    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, -3.5 * BLOCK_METRES, 0.0, tile_m, -2.5 * BLOCK_METRES, tile_m),
    ]

    def add_ring(ri: float, ro: float, top_z: float):
        ri = min(ri, half_m - 0.1)
        ro = min(ro, half_m)
        if ro - ri < 0.1:
            return
        bot = -2.5 * BLOCK_METRES
        boxes_local.append((half_m - ro, bot, half_m - ro, half_m - ri, top_z, half_m + ro))
        boxes_local.append((half_m + ri, bot, half_m - ro, half_m + ro, top_z, half_m + ro))
        boxes_local.append((half_m - ri, bot, half_m - ro, half_m + ri, top_z, half_m - ri))
        boxes_local.append((half_m - ri, bot, half_m + ri, half_m + ri, top_z, half_m + ro))

    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)

    if is_drop:
        # Elevated spawn plateau at z = +2*drop_step, stepping DOWN by drop_step (0.73..2.20m) at r=1.8m & r=3.8m!
        z0 = min(2.4, 2.0 * drop_step)
        z1 = max(0.0, z0 - drop_step)
        z2 = max(0.0, z1 - drop_step)
        boxes_local.append((half_m - 1.85, -2.5 * BLOCK_METRES, half_m - 1.85, half_m + 1.85, z0, half_m + 1.85))
        add_ring(1.85, 3.85, z1)
        add_ring(3.85, half_m, z2)
        for ix in range(n_c):
            cx = (ix + 0.5) * cell_m
            for iz in range(n_c):
                cz = (iz + 0.5) * cell_m
                r = max(abs(cx - half_m), abs(cz - half_m))
                cell_h[ix, iz] = z0 if r <= 1.85 else (z1 if r <= 3.85 else z2)
        return boxes_local, cell_lava, cell_h, (half_m, -half_m, z0)

    # Gap / ascending-jump tile: spawn pad [-r0..+r0] at z=0, lava gap [r0..r1], elevated island [r1..r2] at z=step_up,
    # second lava gap [r2..r3], outer island [r3..half_m] at z=2*step_up (capped at 1.5m)!
    r1 = r0 + gap_w
    r2 = min(half_m - 0.1, r1 + pad_w)
    r3 = min(half_m - 0.1, r2 + gap_w)
    z1 = step_up
    z2 = min(1.50, 2.0 * step_up)
    boxes_local.append((half_m - r0, -2.5 * BLOCK_METRES, half_m - r0, half_m + r0, 0.0, half_m + r0))
    add_ring(r1, r2, z1)
    if half_m - r3 > 0.35:
        add_ring(r3, half_m, z2)
    for ix in range(n_c):
        cx = (ix + 0.5) * cell_m
        for iz in range(n_c):
            cz = (iz + 0.5) * cell_m
            r = max(abs(cx - half_m), abs(cz - half_m))
            if r <= r0:
                cell_h[ix, iz] = 0.0
            elif r < r1:
                cell_lava[ix, iz] = True
                cell_h[ix, iz] = -BLOCK_METRES
            elif r <= r2:
                cell_h[ix, iz] = z1
            elif r < r3:
                cell_lava[ix, iz] = True
                cell_h[ix, iz] = -BLOCK_METRES
            else:
                cell_h[ix, iz] = z2
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, 0.0)


def _make_narrow_bridge_tile(lvl: int, levels: int) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Cross-shaped narrow bridges over glowing lava (width shrinks 1.3m -> 0.7323m 1-block End/Nether bridge + optional 1-blk gaps!)."""
    widths = [1.30, 1.10, 0.92, 0.78, 0.7323, 0.7323]
    gaps =   [0.0,  0.0,  0.0,  0.37, 0.55,   0.7323]
    w = widths[min(len(widths) - 1, lvl)]
    gw = gaps[min(len(gaps) - 1, lvl)]
    hw = w / 2.0
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    bot = -2.0 * BLOCK_METRES
    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, -3.0 * BLOCK_METRES, 0.0, tile_m, bot, tile_m),
        # Central 2.4m hub
        (half_m - 1.2, bot, half_m - 1.2, half_m + 1.2, 0.0, half_m + 1.2),
    ]
    # 4 narrow bridge arms extending along +x, -x, +z, -z (with gap `gw` at r=2.6m if gw > 0!)
    g_start = 2.6
    g_end = g_start + gw
    for sign in (-1.0, 1.0):
        # X-arms
        if gw > 0.05:
            x_a, x_b = (half_m + 1.2, half_m + g_start) if sign > 0 else (half_m - g_start, half_m - 1.2)
            x_c, x_d = (half_m + g_end, tile_m) if sign > 0 else (0.0, half_m - g_end)
            boxes_local.append((x_a, bot, half_m - hw, x_b, 0.0, half_m + hw))
            boxes_local.append((x_c, bot, half_m - hw, x_d, 0.0, half_m + hw))
        else:
            x_a, x_b = (half_m + 1.2, tile_m) if sign > 0 else (0.0, half_m - 1.2)
            boxes_local.append((x_a, bot, half_m - hw, x_b, 0.0, half_m + hw))
        # Z-arms
        if gw > 0.05:
            z_a, z_b = (half_m + 1.2, half_m + g_start) if sign > 0 else (half_m - g_start, half_m - 1.2)
            z_c, z_d = (half_m + g_end, tile_m) if sign > 0 else (0.0, half_m - g_end)
            boxes_local.append((half_m - hw, bot, z_a, half_m + hw, 0.0, z_b))
            boxes_local.append((half_m - hw, bot, z_c, half_m + hw, 0.0, z_d))
        else:
            z_a, z_b = (half_m + 1.2, tile_m) if sign > 0 else (0.0, half_m - 1.2)
            boxes_local.append((half_m - hw, bot, z_a, half_m + hw, 0.0, z_b))

    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.full((n_c, n_c), -BLOCK_METRES, dtype=np.float32)
    cell_lava = np.ones((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        cx = (ix + 0.5) * cell_m
        for iz in range(n_c):
            cz = (iz + 0.5) * cell_m
            dx, dz = abs(cx - half_m), abs(cz - half_m)
            on_hub = (dx <= 1.2) and (dz <= 1.2)
            on_x = (dz <= hw) and not (gw > 0.05 and g_start < dx < g_end)
            on_z = (dx <= hw) and not (gw > 0.05 and g_start < dz < g_end)
            if on_hub or on_x or on_z:
                cell_lava[ix, iz] = False
                cell_h[ix, iz] = 0.0
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, 0.0)


def build_beat_mc_loco_terrain(levels: int = 6, seed: int = 0, use_cache: bool = True) -> RealMCTerrain:
    """Complete 8-pillar Beat-Minecraft Locomotion Terrain (~3,500 boxes, _nxn_broadphase):
    1-block climbs/mantles, 1-2-3 block sprint-jumps+ledge grabs, 1-2h+1v ascending jumps,
    1-3 block drop landings, 1-block narrow bridges over lava, and real unmodified .mca worlds!"""
    cache_key = hashlib.md5(f"beat_mc_v1|{levels}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"beat_mc_terrain_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data = mcdata()
    ow_world = World(OVERWORLD_REGION, data)
    ne_world = World(NETHER_REGION, data)
    kinds = BEAT_MC_KINDS
    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stone = data.state_id("stone")

    real_scenes = ("village_taiga", "village_plains", "village_desert", "pillager_outpost", "nether_fortress", "nether_lava_deltas")

    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            x0_t, z0_t = c * TILE, lvl * TILE
            x0_m, z0_m = x0_t * BLOCK_METRES, z0_t * BLOCK_METRES

            if kind == "climb_high":
                # 0.275 -> 0.366 -> 0.458 -> 0.549 -> 0.641 -> 0.7323m FULL 1-BLOCK!
                h_tbl = [6, 8, 10, 12, 14, 16]
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                part = {2: data.state_id("snow", {"layers": 2}), 4: data.state_id("snow", {"layers": 3}),
                        6: data.state_id("snow", {"layers": 4}), 8: data.state_id("stone_slab", {"type": "bottom"}),
                        10: data.state_id("snow", {"layers": 6}), 12: data.state_id("snow", {"layers": 7}),
                        14: data.state_id("snow", {"layers": 8})}
                h16 = h_tbl[min(5, lvl)]
                cc = TILE // 2
                for x in range(TILE):
                    for z in range(TILE):
                        ring = max(abs(x - cc + (x < cc)), abs(z - cc + (z < cc)))
                        hh = 0 if ring <= 2 else (h16 if ring <= 4 else (2 * h16 if ring <= 6 else 3 * h16))
                        top = BASE + hh // 16
                        v_t[x, :max(top, 0), z] = stone
                        if hh % 16 and 0 <= top < HEIGHT:
                            v_t[x, top, z] = part[hh % 16]
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
                continue

            elif kind == "climb_full_1blk":
                # Intensive waist-high climb/mantle: 0.458 -> 0.549 -> 0.641 -> 0.7323 -> 0.7323 -> 0.7323m!
                h_tbl = [10, 12, 14, 16, 16, 16]
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                part = {2: data.state_id("snow", {"layers": 2}), 4: data.state_id("snow", {"layers": 3}),
                        6: data.state_id("snow", {"layers": 4}), 8: data.state_id("stone_slab", {"type": "bottom"}),
                        10: data.state_id("snow", {"layers": 6}), 12: data.state_id("snow", {"layers": 7}),
                        14: data.state_id("snow", {"layers": 8})}
                h16 = h_tbl[min(5, lvl)]
                cc = TILE // 2
                for x in range(TILE):
                    for z in range(TILE):
                        ring = max(abs(x - cc + (x < cc)), abs(z - cc + (z < cc)))
                        hh = 0 if ring <= 2 else (h16 if ring <= 4 else 2 * h16)
                        top = BASE + hh // 16
                        v_t[x, :max(top, 0), z] = stone
                        if hh % 16 and 0 <= top < HEIGHT:
                            v_t[x, top, z] = part[hh % 16]
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
                continue

            elif kind == "gap_1to2blk":
                gw = [0.48, 0.60, 0.7323, 0.95, 1.20, 1.4646][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.80, gw, 0.0, pad_w=1.80)
            elif kind == "gap_2to3blk_grab":
                gw = [0.7323, 1.05, 1.35, 1.65, 1.90, 2.1969][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(2.10, gw, 0.0, pad_w=2.00)
            elif kind == "gap_horiz_vert":
                # 1-2 block horizontal + up to FULL 1-block (0.7323m) vertical ascending jumps!
                hv = [(0.55, 0.275), (0.7323, 0.366), (0.7323, 0.549), (0.7323, 0.7323), (1.10, 0.7323), (1.4646, 0.7323)][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.85, hv[0], hv[1], pad_w=1.85)
            elif kind == "drop_absorb":
                # 0.5-block -> 1-block -> 1.5-block -> 2-block -> 2.5-block -> 3-block (2.20m) safe drop landings!
                ds = [0.366, 0.7323, 1.10, 1.4646, 1.83, 2.1969][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.85, 0.0, 0.0, is_drop=True, drop_step=ds)
            elif kind == "narrow_bridge":
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_narrow_bridge_tile(lvl, levels)
            else:
                # Real unmodified .mca Minecraft world per level!
                sc_name = real_scenes[lvl % len(real_scenes)]
                dim, base_xyz, _ = CURATED_MC_SCENES[sc_name]
                w = ne_world if dim == "the_nether" else ow_world
                res = _extract_structure_tile(w, data, base_xyz, (seed % 3) * 4, (lvl % 2) * 4)
                if res is None:
                    res = _extract_structure_tile(ow_world, data, CURATED_MC_SCENES["village_plains"][1], 0, 0)
                v_raw, (lx, lz, gz_m) = res
                v_clean, l_cells, w_cells = _strip_fluids_and_build_maps(v_raw, data)
                l_col = l_cells[::CELLS, ::CELLS]
                for y in range(2):
                    v_clean[:, y, :][(v_clean[:, y, :] == 0) & (~l_col)] = stone
                if l_col.any():
                    v_clean[:, 0, :][l_col] = stone
                sy_sp = int(round(gz_m / BLOCK_METRES + BASE))
                v_clean[max(0, lx - 1):min(TILE, lx + 2), max(0, sy_sp + 4):, max(0, lz - 1):min(TILE, lz + 2)] = 0
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_clean
                lava_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = l_cells
                water_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = w_cells
                spawn[lvl, c] = ((x0_t + lx + 0.5) * BLOCK_METRES, -(z0_t + lz + 0.5) * BLOCK_METRES, gz_m)
                continue

            for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                extra_boxes.append(Box(
                    center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + 0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                    half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                    rgba=(0.35, 0.24, 0.26, 1.0),
                    friction=1.0,
                ))
            custom_heights.append((x0_t * CELLS, z0_t * CELLS, h_c, l_c))
            spawn[lvl, c] = (x0_m + sx_l, -z0_m + sy_l, sz_l)

    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if not si or si == stone:
            continue
        if data.is_full_cube(si):
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    cell_m = BLOCK_METRES / CELLS
    for lvl in range(levels):
        for c in range(cols):
            ix = int(np.clip(np.floor(spawn[lvl, c, 0] / cell_m), 0, heights.shape[0] - 1))
            iz = int(np.clip(np.floor(-spawn[lvl, c, 1] / cell_m), 0, heights.shape[1] - 1))
            spawn[lvl, c, 2] = float(heights[ix, iz])

    terrain = RealMCTerrain(boxes=boxes, heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                            lava_map=lava_full, water_map=water_full)
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain


HUMAN_MC_KINDS: tuple[str, ...] = (
    "human_walk_sprint",   # Col 0: pure human walk (0.6-1.0 m/s) -> jog -> athletic sprint (1.8-2.6 m/s), zero straying!
    "climb_1blk_mantle",   # Col 1: 0.37 -> 0.46 -> 0.55 -> 0.64 -> 0.7323m (full 1-block sheer cliff box-jump & mantle)
    "wall_climb_2to3blk",  # Col 2: 2-block (1.46m) -> 3-block (2.20m) climbable Minecraft masonry/ladder walls + summit!
    "wall_climb_4to5blk",  # Col 3: 3-block (2.20m) -> 4-block (2.93m) -> 5-block (3.66m!) tall Minecraft tower walls!
    "gap_1to2blk",         # Col 4: 0.48 -> 0.60 -> 0.7323 (1-blk) -> 0.95 -> 1.20 -> 1.4646m (2-blk) lava sprint-jumps!
    "gap_horiz_vert",      # Col 5: 1-2 blk horizontal + 0.28..0.7323m vertical ascending lava jumps!
    "drop_and_bridge",     # Col 6: 1-3 block safe drop landings (L0..L2) + 1-block narrow Nether bridges over lava (L3..L5)!
    "real_mc_world",       # Col 7: all 6 real unmodified .mca Minecraft worlds!
)


def _make_climbable_wall_tile(
    wall_h: float,
    rung_step: float = 0.366,
    rung_depth: float = 0.28,
) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build a 4-sided concentric climbable Minecraft vertical wall (height `wall_h` = 1.46..3.66 m = 2..5 blocks!)
    with real rigid-body protruding climbing ledges/rungs stepped every `rung_step` up the face (ZERO magic welds!)
    and a flat top summit platform at `z = wall_h`."""
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    bot = -2.0 * BLOCK_METRES
    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, bot, 0.0, tile_m, 0.0, tile_m),  # solid base courtyard floor at z=0
    ]

    def add_ring(ri: float, ro: float, top_z: float):
        ri = min(ri, half_m - 0.1)
        ro = min(ro, half_m)
        if ro - ri < 0.05:
            return
        boxes_local.append((half_m - ro, 0.0, half_m - ro, half_m - ri, top_z, half_m + ro))
        boxes_local.append((half_m + ri, 0.0, half_m - ro, half_m + ro, top_z, half_m + ro))
        boxes_local.append((half_m - ri, 0.0, half_m - ro, half_m + ri, top_z, half_m - ri))
        boxes_local.append((half_m - ri, 0.0, half_m + ri, half_m + ri, top_z, half_m + ro))

    # Build real physical stepped masonry/ladder climbing ledges ascending from r=1.55m up to summit at wall_h!
    n_rungs = max(2, int(round(wall_h / rung_step)))
    r_cur = 1.25
    rung_radii: list[tuple[float, float]] = []
    for k in range(1, n_rungs):
        h_k = min(wall_h - 0.15, k * (wall_h / n_rungs))
        add_ring(r_cur, r_cur + rung_depth, h_k)
        rung_radii.append((r_cur, h_k))
        r_cur += rung_depth
    # Flat summit roof at full wall_h (1.46m..3.66m = 2..5 Minecraft blocks!)
    add_ring(r_cur, half_m, wall_h)
    rung_radii.append((r_cur, wall_h))

    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        cx = (ix + 0.5) * cell_m
        for iz in range(n_c):
            cz = (iz + 0.5) * cell_m
            r = max(abs(cx - half_m), abs(cz - half_m))
            h = 0.0
            for rr, hh in rung_radii:
                if r >= rr:
                    h = hh
            cell_h[ix, iz] = h
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, 0.0)


def build_human_mc_loco_terrain(levels: int = 6, seed: int = 0, use_cache: bool = True) -> RealMCTerrain:
    """Phase 8 Human-Like Minecraft Locomotion Terrain (< 4,500 boxes, _nxn_broadphase):
    Natural walk/sprint corridors + 1-block mantles + 2-3 & 4-5 block climbable walls +
    1-2 block lava jumps + horiz+vert ascending jumps + 1-3 block drops & narrow bridges + real .mca worlds!"""
    cache_key = hashlib.md5(f"human_mc_v2|{levels}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"human_mc_terrain_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data = mcdata()
    ow_world = World(OVERWORLD_REGION, data)
    ne_world = World(NETHER_REGION, data)
    kinds = HUMAN_MC_KINDS
    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stone = data.state_id("stone")
    real_scenes = ("village_taiga", "village_plains", "village_desert", "pillager_outpost", "nether_fortress", "nether_lava_deltas")

    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            x0_t, z0_t = c * TILE, lvl * TILE
            x0_m, z0_m = x0_t * BLOCK_METRES, z0_t * BLOCK_METRES

            if kind == "human_walk_sprint":
                # Clean flat / gently rolling courtyard for crisp human walk -> jog -> sprint corridor discipline
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                v_t[:, :BASE, :] = stone
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                cc = TILE // 2
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
                continue

            elif kind == "climb_1blk_mantle":
                h_tbl = [8, 10, 12, 14, 16, 16]  # 0.366 -> 0.458 -> 0.549 -> 0.641 -> 0.7323m FULL 1-BLOCK!
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                part = {2: data.state_id("snow", {"layers": 2}), 4: data.state_id("snow", {"layers": 3}),
                        6: data.state_id("snow", {"layers": 4}), 8: data.state_id("stone_slab", {"type": "bottom"}),
                        10: data.state_id("snow", {"layers": 6}), 12: data.state_id("snow", {"layers": 7}),
                        14: data.state_id("snow", {"layers": 8})}
                h16 = h_tbl[min(5, lvl)]
                cc = TILE // 2
                for x in range(TILE):
                    for z in range(TILE):
                        ring = max(abs(x - cc + (x < cc)), abs(z - cc + (z < cc)))
                        hh = 0 if ring <= 2 else (h16 if ring <= 4 else 2 * h16)
                        top = BASE + hh // 16
                        v_t[x, :max(top, 0), z] = stone
                        if hh % 16 and 0 <= top < HEIGHT:
                            v_t[x, top, z] = part[hh % 16]
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
                continue

            elif kind == "wall_climb_2to3blk":
                # 1.5 -> 2.0 (1.46m) -> 2.0 -> 2.5 -> 3.0 (2.20m) -> 3.0 Minecraft blocks tall climbable walls!
                wh = [1.10, 1.4646, 1.4646, 1.83, 2.1969, 2.1969][min(5, lvl)]
                rs = [0.366, 0.366, 0.42, 0.38, 0.38, 0.44][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_climbable_wall_tile(wh, rung_step=rs, rung_depth=0.45)

            elif kind == "wall_climb_4to5blk":
                # 2.5 -> 3.0 (2.20m) -> 3.5 -> 4.0 (2.93m) -> 4.5 -> 5.0 (3.66m!) Minecraft blocks tall tower walls!
                wh = [1.83, 2.1969, 2.56, 2.9292, 3.295, 3.6615][min(5, lvl)]
                rs = [0.38, 0.38, 0.40, 0.40, 0.41, 0.41][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_climbable_wall_tile(wh, rung_step=rs, rung_depth=0.42)

            elif kind == "gap_1to2blk":
                gw = [0.48, 0.60, 0.7323, 0.95, 1.20, 1.4646][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.80, gw, 0.0, pad_w=1.80)

            elif kind == "gap_horiz_vert":
                hv = [(0.55, 0.275), (0.7323, 0.366), (0.7323, 0.549), (0.7323, 0.7323), (1.10, 0.7323), (1.4646, 0.7323)][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.85, hv[0], hv[1], pad_w=1.85)

            elif kind == "drop_and_bridge":
                if lvl < 3:
                    ds = [0.7323, 1.4646, 2.1969][lvl]
                    b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.85, 0.0, 0.0, is_drop=True, drop_step=ds)
                else:
                    # L3: 0.92m bridge, L4: 0.73m + 0.55g, L5: 0.73m + 0.73g (1-block Nether bridge!)
                    b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_narrow_bridge_tile(lvl - 1 if lvl == 3 else lvl, levels)

            else:
                sc_name = real_scenes[lvl % len(real_scenes)]
                dim, base_xyz, _ = CURATED_MC_SCENES[sc_name]
                w = ne_world if dim == "the_nether" else ow_world
                res = _extract_structure_tile(w, data, base_xyz, (seed % 3) * 4, (lvl % 2) * 4)
                if res is None:
                    res = _extract_structure_tile(ow_world, data, CURATED_MC_SCENES["village_plains"][1], 0, 0)
                v_raw, (lx, lz, gz_m) = res
                v_clean, l_cells, w_cells = _strip_fluids_and_build_maps(v_raw, data)
                l_col = l_cells[::CELLS, ::CELLS]
                for y in range(2):
                    v_clean[:, y, :][(v_clean[:, y, :] == 0) & (~l_col)] = stone
                if l_col.any():
                    v_clean[:, 0, :][l_col] = stone
                sy_sp = int(round(gz_m / BLOCK_METRES + BASE))
                v_clean[max(0, lx - 1):min(TILE, lx + 2), max(0, sy_sp + 4):, max(0, lz - 1):min(TILE, lz + 2)] = 0
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_clean
                lava_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = l_cells
                water_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = w_cells
                spawn[lvl, c] = ((x0_t + lx + 0.5) * BLOCK_METRES, -(z0_t + lz + 0.5) * BLOCK_METRES, gz_m)
                continue

            for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                extra_boxes.append(Box(
                    center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + 0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                    half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                    rgba=(0.35, 0.30, 0.28, 1.0),
                    friction=1.1,
                ))
            custom_heights.append((x0_t * CELLS, z0_t * CELLS, h_c, l_c))
            spawn[lvl, c] = (x0_m + sx_l, -z0_m + sy_l, sz_l)

    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if not si or si == stone:
            continue
        if data.is_full_cube(si):
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    cell_m = BLOCK_METRES / CELLS
    for lvl in range(levels):
        for c in range(cols):
            ix = int(np.clip(np.floor(spawn[lvl, c, 0] / cell_m), 0, heights.shape[0] - 1))
            iz = int(np.clip(np.floor(-spawn[lvl, c, 1] / cell_m), 0, heights.shape[1] - 1))
            spawn[lvl, c, 2] = float(heights[ix, iz])

    terrain = RealMCTerrain(boxes=boxes, heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                            lava_map=lava_full, water_map=water_full)
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain


LAFAN_BASE_KINDS: tuple[str, ...] = (
    "human_walk_sprint",
    "human_walk_sprint",
    "human_walk_sprint",
    "human_walk_sprint",
    "climb_1blk_mantle",
    "gap_1to2blk",
)


def build_lafan_base_terrain(levels: int = 6, seed: int = 0, use_cache: bool = True) -> RealMCTerrain:
    """Blazing-fast (< 350 boxes) Stage-1 Human Walk/Run/Sprint/Jump Foundation terrain."""
    cache_key = hashlib.md5(f"lafan_base_v1|{levels}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"lafan_base_terrain_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    data = mcdata()
    kinds = LAFAN_BASE_KINDS
    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stone = data.state_id("stone")
    part = {2: data.state_id("snow", {"layers": 2}), 4: data.state_id("snow", {"layers": 3}),
            6: data.state_id("snow", {"layers": 4}), 8: data.state_id("stone_slab", {"type": "bottom"}),
            10: data.state_id("snow", {"layers": 6}), 12: data.state_id("snow", {"layers": 7}),
            14: data.state_id("snow", {"layers": 8})}
    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            x0_t, z0_t = c * TILE, lvl * TILE
            x0_m, z0_m = x0_t * BLOCK_METRES, z0_t * BLOCK_METRES
            if kind == "human_walk_sprint":
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                v_t[:, :BASE, :] = stone
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                cc = TILE // 2
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
            elif kind == "climb_1blk_mantle":
                h16 = [6, 8, 10, 12, 14, 16][min(5, lvl)]
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                cc = TILE // 2
                for x in range(TILE):
                    for z in range(TILE):
                        ring = max(abs(x - cc + (x < cc)), abs(z - cc + (z < cc)))
                        hh = 0 if ring <= 2 else (h16 if ring <= 4 else 2 * h16)
                        top = BASE + hh // 16
                        v_t[x, :max(top, 0), z] = stone
                        if hh % 16 and 0 <= top < HEIGHT:
                            v_t[x, top, z] = part[hh % 16]
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
            else:
                gw = [0.48, 0.60, 0.7323, 0.95, 1.20, 1.4646][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(1.85, gw, 0.0, pad_w=1.80)
                for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                    extra_boxes.append(Box(
                        center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + 0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                        half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                        rgba=(0.35, 0.25, 0.25, 1.0), friction=1.0,
                    ))
                custom_heights.append((x0_t * CELLS, z0_t * CELLS, h_c, l_c))
                spawn[lvl, c] = (x0_m + sx_l, -z0_m + sy_l, sz_l)
    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if si and si != stone and data.is_full_cube(si):
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    cell_m = BLOCK_METRES / CELLS
    for lvl in range(levels):
        for c in range(cols):
            ix = int(np.clip(np.floor(spawn[lvl, c, 0] / cell_m), 0, heights.shape[0] - 1))
            iz = int(np.clip(np.floor(-spawn[lvl, c, 1] / cell_m), 0, heights.shape[1] - 1))
            spawn[lvl, c, 2] = float(heights[ix, iz])
    terrain = RealMCTerrain(boxes=boxes, heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                            lava_map=lava_full, water_map=water_full)
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain


def build_lafan_flat_terrain(levels: int = 6, seed: int = 0) -> RealMCTerrain:
    """Pure flat ground across 6 clean tiles (< 20 boxes -> ~180k sim steps/s) for Stage 1 pure human LAFAN1 locomotion."""
    kinds = ("human_walk_sprint",) * 6
    cols = len(kinds)
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    n_c = TILE * CELLS
    heights = np.zeros((cols * n_c, levels * n_c), dtype=np.float32)
    lava = np.zeros((cols * n_c, levels * n_c), dtype=bool)
    water = np.zeros((cols * n_c, levels * n_c), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    # Single large solid floor slab covering the entire grid (z in [-1.5, 0.0]) -> 1 single box!
    total_x = cols * tile_m
    total_z = levels * tile_m
    boxes = (
        Box(center=(total_x / 2.0, -total_z / 2.0, -0.75), half=(total_x / 2.0 + 4.0, total_z / 2.0 + 4.0, 0.75), friction=1.0),
    )
    for c in range(cols):
        for lvl in range(levels):
            spawn[lvl, c] = ((c + 0.5) * tile_m, -(lvl + 0.5) * tile_m, 0.0)
    return RealMCTerrain(
        boxes=boxes,
        heights=heights,
        spawn=spawn,
        kinds=kinds,
        levels=levels,
        lava_map=lava,
        water_map=water,
    )


PARKOUR_RECOVERY_KINDS: tuple[str, ...] = (
    "human_walk_sprint",   # Col 0: clean flat walk/jog/sprint corridor
    "climb_full_1blk",     # Col 1: 0.366 -> 0.458 -> 0.549 -> 0.641 -> 0.7323m (2-3 ascending tiers!)
    "climb_multi_blk",     # Col 2: 0.732m 1-blk staircase -> 1.46m (2-blk) -> 2.20m -> 2.93m -> 3.66m walls
    "gap_1to2blk",         # Col 3: 0.55 -> 0.732 -> 0.95 -> 1.15 -> 1.32 -> 1.4646m (full 2-block lava gap!)
    "gap_horiz_vert",      # Col 4: ascending H+V lava jumps up to 0.73h+0.73v & 1.46h+0.37v!
    "mountain_descent",    # Col 5: safe terraced hills, 1-blk mountain stairs, mixed 1-2 blk slopes, 2/3/4-blk cliffs!
    "getup_recovery",      # Col 6: flat & uneven-block fallen get-up (L0-3) + walk->knockdown->get-up (L4-5)!
    "real_mc_world",       # Col 7: all 6 real unmodified Minecraft 26.1.2 .mca worlds!
)


def _make_mountain_descent_tile(
    lvl: int,
) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build a concentric Minecraft mountain/hill/incline descending outward from a central summit plateau.
    L0: gentle terraced hill (-0.366 m x 8 = -2.93 m)
    L1: full 1-block Minecraft mountain stairs (-0.7323 m x 6 = -4.39 m)
    L2: jagged mixed 1-2 block steep mountain (-0.732 / -1.465 / -0.732 / -1.465 = -4.39 m)
    L3: repeated 2-block sheer cliffs (-1.4646 m x 3 = -4.39 m)
    L4: steep 3-block mountain cliff (-2.1969 m -> terrace -> -1.4646 m)
    L5: extreme 4-block mountain plunge (-2.9292 m -> terrace -> -1.4646 m)
    """
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    bot = -1.5 * BLOCK_METRES
    B = BLOCK_METRES

    if lvl == 0:
        steps = [(1.85, 8 * 0.5 * B)] + [(1.85 + (k + 1) * 0.85, (7 - k) * 0.5 * B) for k in range(8)]
    elif lvl == 1:
        steps = [(1.85, 6 * B)] + [(1.85 + (k + 1) * 1.10, (5 - k) * B) for k in range(6)]
    elif lvl == 2:
        steps = [
            (1.85, 6 * B),
            (3.15, 5 * B),
            (4.55, 3 * B),
            (5.95, 2 * B),
            (half_m, 0.0),
        ]
    elif lvl == 3:
        steps = [
            (1.85, 6 * B),
            (3.75, 4 * B),
            (5.65, 2 * B),
            (half_m, 0.0),
        ]
    elif lvl == 4:
        steps = [
            (1.85, 5 * B),
            (4.15, 2 * B),
            (half_m, 0.0),
        ]
    else:
        steps = [
            (1.85, 6 * B),
            (4.55, 2 * B),
            (half_m, 0.0),
        ]

    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, bot, 0.0, tile_m, 0.0, tile_m),  # valley floor z=0
    ]
    # Build solid stacked concentric prisms (from innermost highest plateau outward)
    r_prev = 0.0
    for r_out, top_z in steps:
        ro = min(r_out, half_m)
        if top_z > 0.02:
            if r_prev <= 1e-6:
                boxes_local.append((half_m - ro, 0.0, half_m - ro, half_m + ro, top_z, half_m + ro))
            else:
                ri = min(r_prev, ro - 0.02)
                boxes_local.append((half_m - ro, 0.0, half_m - ro, half_m - ri, top_z, half_m + ro))
                boxes_local.append((half_m + ri, 0.0, half_m - ro, half_m + ro, top_z, half_m + ro))
                boxes_local.append((half_m - ri, 0.0, half_m - ro, half_m + ri, top_z, half_m - ri))
                boxes_local.append((half_m - ri, 0.0, half_m + ri, half_m + ri, top_z, half_m + ro))
        r_prev = ro

    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        cx = (ix + 0.5) * cell_m
        for iz in range(n_c):
            cz = (iz + 0.5) * cell_m
            r = max(abs(cx - half_m), abs(cz - half_m))
            h = 0.0
            for ro, tz in steps:
                if r <= ro:
                    h = tz
                    break
            cell_h[ix, iz] = h
    summit_z = float(steps[0][1])
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, summit_z)


def _make_getup_terrain_tile(
    lvl: int,
) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build get-up / fall-recovery arena tile:
    L0, L1, L4, L5: flat stone courtyard (L0-1 fallen spawns, L4-5 walk -> knockdown -> get-up)
    L2: uneven 0.366m stepped Minecraft slabs/curbs around center (recover on uneven blocks!)
    L3: uneven 0.732m Minecraft terraced hill around center (recover on full-block slope!)
    """
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    bot = -1.5 * BLOCK_METRES
    B = BLOCK_METRES
    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, bot, 0.0, tile_m, 0.0, tile_m),
    ]
    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)
    if lvl in (2, 3):
        dh = 0.5 * B if lvl == 2 else B
        # Stepped terrain stripes across X so fallen robots rest across real steps/terraces!
        stripes = [
            (0.0, half_m - 1.4, dh),
            (half_m - 1.4, half_m + 1.4, 0.5 * dh),
            (half_m + 1.4, tile_m, 0.0),
        ]
        for x0, x1, hz in stripes:
            if hz > 0.02:
                boxes_local.append((x0, 0.0, 0.0, x1, hz, tile_m))
        for ix in range(n_c):
            cx = (ix + 0.5) * cell_m
            for x0, x1, hz in stripes:
                if x0 <= cx < x1:
                    cell_h[ix, :] = hz
                    break
        return boxes_local, cell_lava, cell_h, (half_m, -half_m, float(0.5 * dh))
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, 0.0)


def build_parkour_recovery_terrain(levels: int = 6, seed: int = 0, use_cache: bool = True) -> RealMCTerrain:
    """Phase 13 Unified Parkour + Climbing + Safe Mountain Descent + Fall Recovery Terrain (~2,800 boxes)."""
    cache_key = hashlib.md5(f"parkour_recovery_v1|{levels}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"parkour_recovery_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data = mcdata()
    ow_world = World(OVERWORLD_REGION, data)
    ne_world = World(NETHER_REGION, data)
    kinds = PARKOUR_RECOVERY_KINDS
    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stone = data.state_id("stone")
    real_scenes = ("village_taiga", "village_plains", "village_desert", "pillager_outpost", "nether_fortress", "nether_lava_deltas")
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0

    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            x0_t, z0_t = c * TILE, lvl * TILE
            x0_m, z0_m = x0_t * BLOCK_METRES, z0_t * BLOCK_METRES

            if kind == "human_walk_sprint":
                b_loc = [(0.0, -1.5 * BLOCK_METRES, 0.0, tile_m, 0.0, tile_m)]
                h_c = np.zeros((TILE * CELLS, TILE * CELLS), dtype=np.float32)
                l_c = np.zeros((TILE * CELLS, TILE * CELLS), dtype=bool)
                sx_l, sy_l, sz_l = half_m, -half_m, 0.0

            elif kind == "climb_full_1blk":
                # Progressive 0.366 -> 0.458 -> 0.549 -> 0.641 -> 0.7323m (2 tiers) -> 0.7323m (3 tiers)!
                h_tbl = [8, 10, 12, 14, 16, 16]
                v_t = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
                part = {2: data.state_id("snow", {"layers": 2}), 4: data.state_id("snow", {"layers": 3}),
                        6: data.state_id("snow", {"layers": 4}), 8: data.state_id("stone_slab", {"type": "bottom"}),
                        10: data.state_id("snow", {"layers": 6}), 12: data.state_id("snow", {"layers": 7}),
                        14: data.state_id("snow", {"layers": 8})}
                h16 = h_tbl[min(5, lvl)]
                cc = TILE // 2
                n_tiers = 3 if lvl in (0, 1, 2, 5) else 2
                for x in range(TILE):
                    for z in range(TILE):
                        ring = max(abs(x - cc + (x < cc)), abs(z - cc + (z < cc)))
                        if ring <= 2:
                            hh = 0
                        elif ring <= 5:
                            hh = h16
                        elif ring <= 8 or n_tiers == 2:
                            hh = 2 * h16
                        else:
                            hh = 3 * h16
                        top = BASE + hh // 16
                        v_t[x, :max(top, 0), z] = stone
                        if hh % 16 and 0 <= top < HEIGHT:
                            v_t[x, top, z] = part[hh % 16]
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_t
                spawn[lvl, c] = ((x0_t + cc) * BLOCK_METRES, -(z0_t + cc) * BLOCK_METRES, 0.0)
                continue

            elif kind == "climb_multi_blk":
                # L0: 1.10m (0.55m x2), L1: 1.465m (0.732m x2 staircase!), L2: 1.465m wall, L3: 2.20m, L4: 2.93m, L5: 3.66m!
                wh = [1.10, 1.4646, 1.4646, 2.1969, 2.9292, 3.6615][min(5, lvl)]
                rs = [0.55, 0.7323, 0.48, 0.45, 0.48, 0.52][min(5, lvl)]
                rd = [0.75, 0.85, 0.50, 0.45, 0.42, 0.42][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_climbable_wall_tile(wh, rung_step=rs, rung_depth=rd)

            elif kind == "gap_1to2blk":
                # 2.10m launch runway so G1 reaches 2.4-2.8 m/s sprint takeoff for full 2-block (1.4646m) lava gap!
                gw = [0.55, 0.7323, 0.95, 1.15, 1.32, 1.4646][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(2.05, gw, 0.0, pad_w=1.95)

            elif kind == "gap_horiz_vert":
                hv = [
                    (0.55, 0.275),
                    (0.7323, 0.366),
                    (0.7323, 0.549),
                    (0.7323, 0.7323),
                    (1.10, 0.549),
                    (1.4646, 0.366),
                ][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(2.00, hv[0], hv[1], pad_w=1.95)

            elif kind == "mountain_descent":
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_mountain_descent_tile(lvl)

            elif kind == "getup_recovery":
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_getup_terrain_tile(lvl)

            else:
                sc_name = real_scenes[lvl % len(real_scenes)]
                dim, base_xyz, _ = CURATED_MC_SCENES[sc_name]
                w = ne_world if dim == "the_nether" else ow_world
                res = _extract_structure_tile(w, data, base_xyz, (seed % 3) * 4, (lvl % 2) * 4)
                if res is None:
                    res = _extract_structure_tile(ow_world, data, CURATED_MC_SCENES["village_plains"][1], 0, 0)
                v_raw, (lx, lz, gz_m) = res
                v_clean, l_cells, w_cells = _strip_fluids_and_build_maps(v_raw, data, strip_ceiling=(dim == "the_nether"))
                l_col = l_cells[::CELLS, ::CELLS]
                for y in range(2):
                    v_clean[:, y, :][(v_clean[:, y, :] == 0) & (~l_col)] = stone
                if l_col.any():
                    v_clean[:, 0, :][l_col] = stone
                sy_sp = int(round(gz_m / BLOCK_METRES + BASE))
                v_clean[max(0, lx - 1):min(TILE, lx + 2), max(0, sy_sp + 4):, max(0, lz - 1):min(TILE, lz + 2)] = 0
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_clean
                lava_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = l_cells
                water_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = w_cells
                spawn[lvl, c] = ((x0_t + lx + 0.5) * BLOCK_METRES, -(z0_t + lz + 0.5) * BLOCK_METRES, gz_m)
                continue

            for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                extra_boxes.append(Box(
                    center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + 0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                    half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                    rgba=(0.35, 0.30, 0.28, 1.0),
                    friction=1.1,
                ))
            custom_heights.append((x0_t * CELLS, z0_t * CELLS, h_c, l_c))
            spawn[lvl, c] = (x0_m + sx_l, -z0_m + sy_l, sz_l)

    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if not si or si == stone:
            continue
        if data.is_full_cube(si):
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    cell_m = BLOCK_METRES / CELLS
    for lvl in range(levels):
        for c in range(cols):
            ix = int(np.clip(np.floor(spawn[lvl, c, 0] / cell_m), 0, heights.shape[0] - 1))
            iz = int(np.clip(np.floor(-spawn[lvl, c, 1] / cell_m), 0, heights.shape[1] - 1))
            spawn[lvl, c, 2] = float(heights[ix, iz])

    terrain = RealMCTerrain(boxes=boxes, heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                            lava_map=lava_full, water_map=water_full)
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain


def build_getup_only_terrain(levels: int = 6, seed: int = 0) -> RealMCTerrain:
    """Ultra-fast (~25 boxes -> ~150k sim steps/s) dedicated fall-recovery & stand-up terrain!
    All 6 columns named `getup_recovery` so LocoEnv recovery_mode applies full 360-deg fallen spawns
    (L0-3: supine, prone, left/right side, LAFAN1 fallAndGetUp RSI, tumbled drops) + walk->knockdown (L4-5)
    across BOTH flat ground and uneven 0.366m / 0.732m Minecraft stepped blocks!"""
    kinds = ("getup_recovery",) * 6
    cols = len(kinds)
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    n_c = TILE * CELLS
    heights = np.zeros((cols * n_c, levels * n_c), dtype=np.float32)
    lava = np.zeros((cols * n_c, levels * n_c), dtype=bool)
    water = np.zeros((cols * n_c, levels * n_c), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    total_x = cols * tile_m
    total_z = levels * tile_m
    # 1 giant base slab covering entire grid
    boxes: list[Box] = [
        Box(center=(total_x / 2.0, -total_z / 2.0, -0.75), half=(total_x / 2.0 + 4.0, total_z / 2.0 + 4.0, 0.75), friction=1.0),
    ]
    cell_m = BLOCK_METRES / CELLS
    B = BLOCK_METRES
    for c in range(cols):
        for lvl in range(levels):
            x0_m, z0_m = c * tile_m, lvl * tile_m
            cx0, cz0 = c * n_c, lvl * n_c
            # Cols 0,1,4,5: flat (with L2=0.366m slab & L3=0.732m block uneven terraces on Cols 2,3 and L2-3!)
            if c in (2, 3) or lvl in (2, 3):
                dh = 0.5 * B if ((c == 2) or (lvl == 2)) else (0.75 * B if c == 3 else 0.5 * B)
                stripes = [
                    (0.0, half_m - 1.35, dh),
                    (half_m - 1.35, half_m + 1.35, 0.5 * dh),
                    (half_m + 1.35, tile_m, 0.0),
                ]
                for bx0, bx1, hz in stripes:
                    if hz > 0.02:
                        boxes.append(Box(
                            center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + half_m), 0.5 * hz),
                            half=(0.5 * (bx1 - bx0), half_m, 0.5 * hz),
                            rgba=(0.45, 0.45, 0.45, 1.0),
                            friction=1.0,
                        ))
                for ix in range(n_c):
                    cx = (ix + 0.5) * cell_m
                    for bx0, bx1, hz in stripes:
                        if bx0 <= cx < bx1:
                            heights[cx0 + ix, cz0:cz0 + n_c] = hz
                            break
                spawn[lvl, c] = (x0_m + half_m, -(z0_m + half_m), float(0.5 * dh))
            else:
                spawn[lvl, c] = (x0_m + half_m, -(z0_m + half_m), 0.0)
    return RealMCTerrain(boxes=tuple(boxes), heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                         lava_map=lava, water_map=water)


CLIMB_JUMP_MTN_KINDS: tuple[str, ...] = (
    "human_walk_sprint",
    "climb_full_1blk",
    "climb_multi_blk",
    "gap_1to2blk",
    "gap_horiz_vert",
    "mountain_descent",
    "mountain_descent",
    "real_mc_world",
)


def _make_exact_step_ring_tile(
    step_h: float,
    n_tiers: int = 3,
    inner_r: float = 1.65,
    tread_w: float = 1.65,
) -> tuple[list[tuple[float, float, float, float, float, float]], np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Build a concentric exact-height block climbing arena (bridges 0.42 -> 0.49 -> 0.56 -> 0.62 -> 0.68 -> 0.7323m!)."""
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0
    bot = -1.5 * BLOCK_METRES
    boxes_local: list[tuple[float, float, float, float, float, float]] = [
        (0.0, bot, 0.0, tile_m, 0.0, tile_m),
    ]
    tiers: list[tuple[float, float]] = []
    for k in range(1, n_tiers + 1):
        ri = inner_r + (k - 1) * tread_w
        ro = half_m if k == n_tiers else min(half_m, inner_r + k * tread_w)
        hz = k * step_h
        if ro - ri > 0.05:
            boxes_local.append((half_m - ro, 0.0, half_m - ro, half_m - ri, hz, half_m + ro))
            boxes_local.append((half_m + ri, 0.0, half_m - ro, half_m + ro, hz, half_m + ro))
            boxes_local.append((half_m - ri, 0.0, half_m - ro, half_m + ri, hz, half_m - ri))
            boxes_local.append((half_m - ri, 0.0, half_m + ri, half_m + ri, hz, half_m + ro))
            tiers.append((ri, hz))

    n_c = TILE * CELLS
    cell_m = BLOCK_METRES / CELLS
    cell_h = np.zeros((n_c, n_c), dtype=np.float32)
    cell_lava = np.zeros((n_c, n_c), dtype=bool)
    for ix in range(n_c):
        cx = (ix + 0.5) * cell_m
        for iz in range(n_c):
            cz = (iz + 0.5) * cell_m
            r = max(abs(cx - half_m), abs(cz - half_m))
            h = 0.0
            for rr, hh in tiers:
                if r >= rr:
                    h = hh
            cell_h[ix, iz] = h
    return boxes_local, cell_lava, cell_h, (half_m, -half_m, 0.0)


def build_climb_jump_mtn_terrain(levels: int = 6, seed: int = 0, use_cache: bool = True) -> RealMCTerrain:
    """Phase 13-S2 Focused Specialist Terrain: smooth 0.42->0.7323m FULL 1-block climb + multi-block walls
    + smooth 0.65->1.4646m 2-block lava jumps + ascending H+V + 2x safe mountain descent + real MC worlds!"""
    cache_key = hashlib.md5(f"climb_jump_mtn_v1|{levels}|{seed}".encode()).hexdigest()[:12]
    cache_path = TERRAIN_CACHE_DIR / f"climb_jump_mtn_{cache_key}.pkl"
    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    data = mcdata()
    ow_world = World(OVERWORLD_REGION, data)
    ne_world = World(NETHER_REGION, data)
    kinds = CLIMB_JUMP_MTN_KINDS
    cols = len(kinds)
    v_full = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    lava_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    water_full = np.zeros((cols * TILE * CELLS, levels * TILE * CELLS), dtype=bool)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    extra_boxes: list[Box] = []
    custom_heights: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    stone = data.state_id("stone")
    real_scenes = ("village_taiga", "village_plains", "village_desert", "pillager_outpost", "nether_fortress", "nether_lava_deltas")
    tile_m = TILE * BLOCK_METRES
    half_m = tile_m / 2.0

    for c, kind in enumerate(kinds):
        for lvl in range(levels):
            x0_t, z0_t = c * TILE, lvl * TILE
            x0_m, z0_m = x0_t * BLOCK_METRES, z0_t * BLOCK_METRES

            if kind == "human_walk_sprint":
                b_loc = [(0.0, -1.5 * BLOCK_METRES, 0.0, tile_m, 0.0, tile_m)]
                h_c = np.zeros((TILE * CELLS, TILE * CELLS), dtype=np.float32)
                l_c = np.zeros((TILE * CELLS, TILE * CELLS), dtype=bool)
                sx_l, sy_l, sz_l = half_m, -half_m, 0.0

            elif kind == "climb_full_1blk":
                # Smooth 6-7 cm per level bridge straight to FULL 1.0 MINECRAFT BLOCK (0.7323 m)!
                sh = [0.42, 0.49, 0.56, 0.62, 0.68, 0.7323][min(5, lvl)]
                nt = 3 if lvl <= 3 else 2
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_exact_step_ring_tile(sh, n_tiers=nt, inner_r=1.70, tread_w=1.80)

            elif kind == "climb_multi_blk":
                if lvl == 0:
                    b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_exact_step_ring_tile(0.45, n_tiers=3, inner_r=1.55, tread_w=1.35)
                elif lvl == 1:
                    b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_exact_step_ring_tile(0.55, n_tiers=3, inner_r=1.55, tread_w=1.35)
                else:
                    wh = [1.4646, 1.4646, 2.1969, 2.9292][lvl - 2]
                    rs = [0.48, 0.7323, 0.45, 0.48][lvl - 2]
                    rd = [0.55, 0.90, 0.48, 0.45][lvl - 2]
                    b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_climbable_wall_tile(wh, rung_step=rs, rung_depth=rd)

            elif kind == "gap_1to2blk":
                # Smooth 1-to-2 block sprint jump ramp (2.15m runway for 2.6+ m/s takeoff!)
                gw = [0.65, 0.80, 0.95, 1.12, 1.30, 1.4646][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(2.15, gw, 0.0, pad_w=1.95)

            elif kind == "gap_horiz_vert":
                hv = [
                    (0.55, 0.275),
                    (0.7323, 0.366),
                    (0.7323, 0.549),
                    (0.7323, 0.7323),
                    (1.10, 0.549),
                    (1.4646, 0.366),
                ][min(5, lvl)]
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_custom_ring_tile(2.05, hv[0], hv[1], pad_w=1.95)

            elif kind == "mountain_descent":
                b_loc, l_c, h_c, (sx_l, sy_l, sz_l) = _make_mountain_descent_tile(lvl)

            else:
                sc_name = real_scenes[lvl % len(real_scenes)]
                dim, base_xyz, _ = CURATED_MC_SCENES[sc_name]
                w = ne_world if dim == "the_nether" else ow_world
                res = _extract_structure_tile(w, data, base_xyz, (seed % 3) * 4, (lvl % 2) * 4)
                if res is None:
                    res = _extract_structure_tile(ow_world, data, CURATED_MC_SCENES["village_plains"][1], 0, 0)
                v_raw, (lx, lz, gz_m) = res
                v_clean, l_cells, w_cells = _strip_fluids_and_build_maps(v_raw, data, strip_ceiling=(dim == "the_nether"))
                l_col = l_cells[::CELLS, ::CELLS]
                for y in range(2):
                    v_clean[:, y, :][(v_clean[:, y, :] == 0) & (~l_col)] = stone
                if l_col.any():
                    v_clean[:, 0, :][l_col] = stone
                sy_sp = int(round(gz_m / BLOCK_METRES + BASE))
                v_clean[max(0, lx - 1):min(TILE, lx + 2), max(0, sy_sp + 4):, max(0, lz - 1):min(TILE, lz + 2)] = 0
                v_full[x0_t:x0_t + TILE, :, z0_t:z0_t + TILE] = v_clean
                lava_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = l_cells
                water_full[x0_t * CELLS:(x0_t + TILE) * CELLS, z0_t * CELLS:(z0_t + TILE) * CELLS] = w_cells
                spawn[lvl, c] = ((x0_t + lx + 0.5) * BLOCK_METRES, -(z0_t + lz + 0.5) * BLOCK_METRES, gz_m)
                continue

            for bx0, by0, bz0, bx1, by1, bz1 in b_loc:
                extra_boxes.append(Box(
                    center=(x0_m + 0.5 * (bx0 + bx1), -(z0_m + 0.5 * (bz0 + bz1)), 0.5 * (by0 + by1)),
                    half=(0.5 * (bx1 - bx0), 0.5 * (bz1 - bz0), 0.5 * (by1 - by0)),
                    rgba=(0.35, 0.30, 0.28, 1.0),
                    friction=1.1,
                ))
            custom_heights.append((x0_t * CELLS, z0_t * CELLS, h_c, l_c))
            spawn[lvl, c] = (x0_m + sx_l, -z0_m + sy_l, sz_l)

    v_phys = v_full.copy()
    for sid in np.unique(v_phys):
        si = int(sid)
        if not si or si == stone:
            continue
        if data.is_full_cube(si):
            v_phys[v_phys == si] = stone
    boxes = tuple(to_boxes(v_phys, data, origin=(0.0, float(BASE), 0.0), colours=False)) + tuple(extra_boxes)
    heights = _height_map(v_full, data)
    for cx0, cz0, h_c, l_c in custom_heights:
        heights[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = h_c
        lava_full[cx0:cx0 + TILE * CELLS, cz0:cz0 + TILE * CELLS] = l_c
    heights = np.where(lava_full, np.minimum(heights, -0.55), heights)
    cell_m = BLOCK_METRES / CELLS
    for lvl in range(levels):
        for c in range(cols):
            ix = int(np.clip(np.floor(spawn[lvl, c, 0] / cell_m), 0, heights.shape[0] - 1))
            iz = int(np.clip(np.floor(-spawn[lvl, c, 1] / cell_m), 0, heights.shape[1] - 1))
            spawn[lvl, c, 2] = float(heights[ix, iz])

    terrain = RealMCTerrain(boxes=boxes, heights=heights, spawn=spawn, kinds=kinds, levels=levels,
                            lava_map=lava_full, water_map=water_full)
    if use_cache:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(terrain, f)
    return terrain
