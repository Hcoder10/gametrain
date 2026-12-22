"""Training ground made of Minecraft blocks: a grid of tiles, harder from row to row, some cut out of real worlds.

All robots share one static world (their simulations are separate, so they never meet); each stands on its own
tile. A tile is TILE x TILE blocks. Everything is built as real block states and goes through the same
block-shape tables as any Minecraft world.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mc.data import McData
from .mc.world import to_boxes
from .spec import BLOCK_METRES, Box

TILE = 16  # blocks
BASE = 10  # y index of the first air layer above a tile's reference ground
HEIGHT = 24
CELLS = 2  # height-map cells per block (a slab or stair half is one cell)


def _ring(x: int, z: int) -> int:
    c = TILE // 2
    return max(abs(x - c + (x < c)), abs(z - c + (z < c)))  # 1 for the four centre cells


def _at(table, d: float):
    """Pick from an 8-entry difficulty table."""
    return table[int(round(d * (len(table) - 1)))]


class Tiles:
    """Tile generators. Each returns block states [x, y, z] for difficulty d in [0, 1].

    Heights are in sixteenths of a block. Minecraft has real blocks for every even sixteenth: a stack of snow
    layers collides at 2/16 per layer above the first, and a slab at 8/16. That gives a gentle ramp of step
    heights (4.6 cm, 9 cm, 14 cm ... up to the 37 cm slab) out of genuine block states.
    """

    def __init__(self, data: McData, rng: np.random.Generator):
        self.d, self.rng = data, rng
        s = data.state_id
        self.grass, self.stone, self.ice = s("grass_block"), s("stone"), s("packed_ice")
        self.extras: list[tuple[float, float, float, float, float, float]] = []  # sub-block boxes of the tile being made
        self.part = {1: s("white_carpet"), 8: s("stone_slab", {"type": "bottom"})}
        for h in (2, 4, 6, 10, 12, 14):
            self.part[h] = s("snow", {"layers": h // 2 + 1})
        for h, st in self.part.items():  # the tables must agree with the game's own collision boxes
            assert abs(max(bx[4] for bx in data.boxes(st)) - h / 16) < 1e-6, (h, data.boxes(st))

    def fill(self, v: np.ndarray, x: int, z: int, h16: int, full: int | None = None) -> None:
        """Set column (x, z) so its top is `h16` sixteenths of a block above the reference ground."""
        h16 = int(h16) if int(h16) % 16 == 1 and h16 > 0 else 2 * int(round(h16 / 2))  # a carpet is the one odd height
        top = BASE + h16 // 16  # floor division: works below the reference ground too
        v[x, :max(top, 0), z] = full or self.stone
        v[x, max(top, 0):, z] = 0
        if h16 % 16 and 0 <= top < HEIGHT:
            v[x, top, z] = self.part[h16 % 16]

    def blank(self, block=None) -> np.ndarray:
        v = np.zeros((TILE, HEIGHT, TILE), dtype=np.int32)
        v[:, :BASE, :] = block or self.grass
        return v

    def flat(self, d: float) -> np.ndarray:
        return self.blank()

    def scatter(self, d: float) -> np.ndarray:
        """Low bumps lying about: thin snow first, then slabs, then the odd full block to walk around."""
        v = self.blank()
        heights = _at([(1,), (1, 2), (2, 4), (2, 4, 6), (4, 6, 8), (6, 8), (8,), (8, 8, 16)], d)
        for x in range(TILE):
            for z in range(TILE):
                if _ring(x, z) > 1 and self.rng.random() < 0.10 + 0.25 * d:
                    self.fill(v, x, z, int(self.rng.choice(heights)), self.grass)
        return v

    # A walker that has only seen flat ground falls over a 9 cm edge, up or down (measured), and then learns to
    # stand still in front of every edge. So each of these kinds starts with the smallest edge the game has, a
    # carpet (1/16 block, 4.6 cm), then a single low step, and only then flights of steps.

    def steps_up(self, d: float) -> np.ndarray:
        """Up, away from the centre: a carpet strip to cross, one low step, then flights that get taller and
        shorter-treaded, ending slab-high with one-block treads."""
        v = self.blank(self.stone)
        lvl = int(round(d * 7))
        rise, tread = [(0, 0), (2, 0), (2, 3), (4, 3), (6, 3), (8, 3), (8, 2), (8, 1)][lvl]
        for x in range(TILE):
            for z in range(TILE):
                r = _ring(x, z)
                if lvl == 0:
                    h = 1 if r == 2 else 0
                elif tread == 0:
                    h = rise if r >= 2 else 0
                else:
                    h = rise * max(0, (r - 2 + tread) // tread)
                self.fill(v, x, z, h)
        return v

    def steps_down(self, d: float) -> np.ndarray:
        """Down, away from the centre: off a carpet, one low step, then flights, ending in two-block drops."""
        v = self.blank(self.stone)
        lvl = int(round(d * 7))
        drop, tread = [(0, 0), (2, 0), (2, 3), (4, 3), (8, 3), (8, 2), (16, 2), (32, 3)][lvl]
        for x in range(TILE):
            for z in range(TILE):
                r = _ring(x, z)
                if lvl == 0:
                    h = 1 if r <= 1 else 0
                elif tread == 0:
                    h = -drop if r >= 2 else 0
                else:
                    h = -drop * max(0, (r - 2 + tread) // tread)
                self.fill(v, x, z, h)
        return v

    def trench(self, d: float) -> np.ndarray:
        """A ring to cross: a carpet-deep dip, deepening to a slab; then a real gap, first half a block wide (a long
        stride), then the full block (a jump), then two of them.

        The half-block gap is the one shape here that is not a Minecraft block: it is the full gap with its outer
        half filled in, a training step between striding and jumping."""
        v = self.blank()
        lvl = int(round(d * 7))
        depth, rings, half = [(0, (4,), False), (2, (4,), False), (4, (4,), False), (8, (4,), False), (48, (4,), True),
                              (48, (4,), False), (48, (4, 7), True), (48, (4, 7), False)][lvl]
        c = TILE // 2
        for x in range(TILE):
            for z in range(TILE):
                r = _ring(x, z)
                if lvl == 0:
                    self.fill(v, x, z, 0 if r in rings else 1, self.grass)  # carpet everywhere but the ring
                elif r in rings:
                    self.fill(v, x, z, -depth, self.grass)
        if half:
            for r in rings:  # fill the outer half of the ring, as four strips
                a, b, y0, y1 = r + 0.5, r + 1.0, BASE - depth // 16, BASE
                self.extras += [(c - b, y0, c + a, c + b, y1, c + b), (c - b, y0, c - b, c + b, y1, c - a),
                                (c + a, y0, c - a, c + b, y1, c + a), (c - b, y0, c - a, c - a, y1, c + a)]
        return v

    def ice_patch(self, d: float) -> np.ndarray:
        v = self.blank()
        for x in range(TILE):
            for z in range(TILE):
                if _ring(x, z) > 2 and self.rng.random() < 0.15 + 0.7 * d:
                    v[x, BASE - 1, z] = self.ice
        return v


KINDS = ("flat", "scatter", "steps_up", "steps_down", "trench", "ice_patch", "real", "real")


@dataclass
class Terrain:
    boxes: tuple[Box, ...]
    heights: np.ndarray  # [ix, iz] top of the ground in metres, CELLS cells per block, Minecraft x and z
    spawn: np.ndarray  # [level, col, 3] where a robot stands on each tile (x, y, ground z), simulation axes
    kinds: tuple[str, ...]
    levels: int

    @property
    def cell(self) -> float:
        return BLOCK_METRES / CELLS


def _height_map(v: np.ndarray, data: McData) -> np.ndarray:
    sx, sy, sz = v.shape
    h = np.full((sx * CELLS, sz * CELLS), -BASE, dtype=np.float32)  # in blocks above the reference ground
    for s in np.unique(v):
        s = int(s)
        boxes = data.boxes(s) if s else []
        if not boxes:
            continue
        idx = np.argwhere(v == s)
        for bx0, by0, bz0, bx1, by1, bz1 in boxes:
            for cx in range(CELLS):
                for cz in range(CELLS):
                    px, pz = (cx + 0.5) / CELLS, (cz + 0.5) / CELLS
                    if bx0 <= px <= bx1 and bz0 <= pz <= bz1:
                        np.maximum.at(h, (idx[:, 0] * CELLS + cx, idx[:, 2] * CELLS + cz), idx[:, 1] + by1 - BASE)
    return h * BLOCK_METRES


def _real_tiles(region: Path, data: McData, count: int, rng: np.random.Generator) -> list[tuple[float, np.ndarray]]:
    """Cut `count` tiles out of a saved world, each with its roughness (mean height change between columns)."""
    from .mc.anvil import World
    w = World(region, data)
    files = sorted(region.glob("r.*.mca"), key=lambda q: -q.stat().st_size)[:12]
    out, tries = [], 0
    solid_cache: dict[int, bool] = {}

    def solid(s: int) -> bool:
        if s not in solid_cache:
            n = data.name(s) if s else "air"
            solid_cache[s] = bool(s) and data.is_full_cube(s) and "leaves" not in n
        return solid_cache[s]

    while len(out) < count and tries < count * 40 and files:
        tries += 1
        f = files[rng.integers(len(files))]
        rx, rz = int(f.name.split(".")[1]), int(f.name.split(".")[2])
        cx, cz = rx * 32 + int(rng.integers(32)), rz * 32 + int(rng.integers(32))
        if not w._chunk(cx, cz) or not w._chunk(cx + 1, cz + 1):
            continue
        x0, z0 = cx * 16 + int(rng.integers(8)), cz * 16 + int(rng.integers(8))
        col = w.patch(x0 + TILE // 2, -64, z0 + TILE // 2, 1, 384, 1)[0, :, 0]
        ys = [y for y in range(len(col) - 3, 1, -1) if solid(int(col[y])) and not data.boxes(int(col[y + 1])) and not data.boxes(int(col[y + 2]))]
        if not ys:
            continue
        g = ys[0] - 64  # ground under the tile centre
        v = w.patch(x0, g + 1 - BASE, z0, TILE, HEIGHT, TILE)
        names = {data.name(int(s)) for s in np.unique(v)}
        if names & {"water", "lava"}:
            continue
        v[:, :2, :] = np.where(v[:, :2, :] == 0, data.state_id("stone"), v[:, :2, :])  # no holes to the void
        h = _height_map(v, data) / BLOCK_METRES
        rough = float(np.abs(np.diff(h[::CELLS, ::CELLS], axis=0)).mean() + np.abs(np.diff(h[::CELLS, ::CELLS], axis=1)).mean()) / 2
        c = TILE // 2
        if np.abs(h[c * CELLS - 2:c * CELLS + 2, c * CELLS - 2:c * CELLS + 2]).max() > 0.01:
            continue  # the robot needs four level blocks to start on
        out.append((rough, v))
    return out


def build_terrain(data: McData, levels: int = 8, kinds: tuple[str, ...] = KINDS, region: Path | None = None,
                  seed: int = 0, colours: bool = False) -> Terrain:
    rng = np.random.default_rng(seed)
    t = Tiles(data, rng)
    n_real = sum(k == "real" for k in kinds)
    real = []
    if n_real and region is not None and Path(region).exists():
        real = sorted(_real_tiles(Path(region), data, n_real * levels * 3, rng), key=lambda q: q[0])
    if n_real and len(real) < n_real * levels:
        kinds = tuple(k if k != "real" else "scatter" for k in kinds)
        real = []
    cols = len(kinds)
    v = np.zeros((cols * TILE, HEIGHT, levels * TILE), dtype=np.int32)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    # real tiles sorted by roughness: easiest in the first row
    pick = np.linspace(0, len(real) - 1, n_real * levels).round().astype(int) if real else []
    r = 0
    extras = []
    for lvl in range(levels):
        d = lvl / max(levels - 1, 1)
        for c, kind in enumerate(kinds):
            if kind == "real":
                tile = real[pick[lvl * n_real + [i for i, k in enumerate(kinds) if k == "real"].index(c)]][1]
                r += 1
            else:
                tile = getattr(t, kind)(d)
                extras += [(x0 + c * TILE, y0, z0 + lvl * TILE, x1 + c * TILE, y1, z1 + lvl * TILE)
                           for x0, y0, z0, x1, y1, z1 in t.extras]
                t.extras = []
            v[c * TILE:(c + 1) * TILE, :, lvl * TILE:(lvl + 1) * TILE] = tile
            mx, mz = (c + 0.5) * TILE, (lvl + 0.5) * TILE
            spawn[lvl, c] = (mx * BLOCK_METRES, -mz * BLOCK_METRES, 0.0)
    boxes = to_boxes(v, data, origin=(0.0, float(BASE), 0.0), colours=colours)
    heights = _height_map(v, data)
    for x0, y0, z0, x1, y1, z1 in extras:  # sub-block boxes: same axes and origin as to_boxes
        lo = np.array([x0, -z1, y0 - BASE]) * BLOCK_METRES
        hi = np.array([x1, -z0, y1 - BASE]) * BLOCK_METRES
        boxes.append(Box(tuple((lo + hi) / 2), tuple((hi - lo) / 2), 1.0))
        ix = [i for i in range(int(x0 * CELLS), int(np.ceil(x1 * CELLS))) if x0 <= (i + 0.5) / CELLS <= x1]
        iz = [i for i in range(int(z0 * CELLS), int(np.ceil(z1 * CELLS))) if z0 <= (i + 0.5) / CELLS <= z1]
        if ix and iz:
            sub_h = heights[np.ix_(ix, iz)]
            heights[np.ix_(ix, iz)] = np.maximum(sub_h, (y1 - BASE) * BLOCK_METRES)
    for lvl in range(levels):
        for c in range(cols):
            cx, cz = int((c + 0.5) * TILE * CELLS), int((lvl + 0.5) * TILE * CELLS)
            spawn[lvl, c, 2] = heights[cx - 2:cx + 2, cz - 2:cz + 2].max()
    return Terrain(boxes=tuple(boxes), heights=heights, spawn=spawn, kinds=tuple(kinds), levels=levels)
