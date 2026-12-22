"""A patch of Minecraft blocks -> static collision boxes for MuJoCo.

Axes: Minecraft is (x east, y up, z south); the simulation is (x, y, z up). A Minecraft point (x, y, z) in blocks
becomes (x, -z, y) * block_metres, relative to the patch's origin.
"""
from __future__ import annotations

import numpy as np

from ..spec import BLOCK_METRES, Box
from .data import McData


def to_boxes(patch: np.ndarray, data: McData, block_m: float = BLOCK_METRES,
             origin: tuple[float, float, float] = (0.0, 0.0, 0.0), colours: bool = False) -> list[Box]:
    """patch: block state ids indexed [x, y, z] (Minecraft axes). `origin` is the Minecraft-space point, in blocks
    relative to the patch corner, that lands on the simulation's origin.

    Full cubes of the same friction are merged into as few boxes as possible; every other shape (slabs, stairs,
    fences, ladders, chains...) keeps its exact collision boxes. `colours=True` also keeps differently coloured
    blocks apart, for pictures; training does not need it and gets fewer boxes without.
    """
    sx, sy, sz = patch.shape
    states = np.unique(patch)
    grey = (0.55, 0.55, 0.55, 1.0)
    col = (lambda s: data.colour(s)) if colours else (lambda s: grey)
    full = {int(s): (data.friction(int(s)), col(int(s))) for s in states if s and data.is_full_cube(int(s))}
    out: list[Box] = []

    def emit(x0, y0, z0, x1, y1, z1, mu, rgba=grey):
        lo = np.array([x0 - origin[0], -(z1 - origin[2]), y0 - origin[1]]) * block_m
        hi = np.array([x1 - origin[0], -(z0 - origin[2]), y1 - origin[1]]) * block_m
        out.append(Box(tuple((lo + hi) / 2), tuple((hi - lo) / 2), mu, rgba))

    # full cubes, one friction class at a time: greedy merge along x, then z, then y
    for mu, rgba in sorted(set(full.values())):
        ids = [s for s, f in full.items() if f == (mu, rgba)]
        todo = np.isin(patch, ids)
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
                    emit(x, y, z, x1, y1, z1, mu, rgba)
                    x = x1

    # everything else, exactly
    partial = [int(s) for s in states if s and int(s) not in full and data.boxes(int(s))]
    for s in partial:
        mu, rgba = data.friction(s), col(s)
        for x, y, z in np.argwhere(patch == s):
            for bx0, by0, bz0, bx1, by1, bz1 in data.boxes(s):
                emit(x + bx0, y + by0, z + bz0, x + bx1, y + by1, z + bz1, mu, rgba)
    return out


def drop_hidden(patch: np.ndarray, data: McData) -> np.ndarray:
    """Full cubes surrounded by full cubes on all six sides can never be touched: turn them to air (a copy)."""
    states = np.unique(patch)
    full_ids = [int(s) for s in states if s and data.is_full_cube(int(s))]
    f = np.isin(patch, full_ids)
    p = np.pad(f, 1, constant_values=True)
    hidden = f & p[:-2, 1:-1, 1:-1] & p[2:, 1:-1, 1:-1] & p[1:-1, :-2, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, 1:-1, :-2] & p[1:-1, 1:-1, 2:]
    out = patch.copy()
    out[hidden] = 0
    return out
