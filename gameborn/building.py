"""Blocks placed during an episode: bridging over a gap, pillaring up, walling off an opponent.

Every robot built with `spec.build(..., placeable=P)` has P block-sized bodies of its own, parked far below the
world (mocap bodies: they do not fall, the robot can stand on them). Placing one moves it into its cell. The game
places a block where the player clicks, not where the hand is, so here too the hand only has to get to the spot:
a place token (sketch.py) is made when the hand is within reach of the cell's face, and the block appears.

The ground the policy senses (height scan, foot contacts, the fall check) is the static map plus the tops of the
blocks this robot has placed, so a placed block is ground as soon as it exists. Same code for the training sim
(many robots) and the game's sim (one).
"""
from __future__ import annotations

import torch

from .spec import BLOCK_METRES

HALF = BLOCK_METRES / 2


def cell_centre(point: torch.Tensor) -> torch.Tensor:
    """The centre of the block cell whose top face holds `point` [m, 3] (simulation metres): where a block placed by
    a hand at that point goes. Tiles sit at whole blocks, so the grid is the simulation's."""
    B = BLOCK_METRES
    x = (torch.floor(point[:, 0] / B) + 0.5) * B
    y = -(torch.floor(-point[:, 1] / B) + 0.5) * B
    return torch.stack([x, y, point[:, 2] - HALF], 1)


class Placed:
    def __init__(self, n: int, slots: int, device):
        self.slots = slots
        self.centre = torch.zeros(n, slots, 3, device=device)
        self.on = torch.zeros(n, slots, dtype=torch.bool, device=device)
        self.hits = torch.zeros(n, slots, dtype=torch.long, device=device)  # hits left to break it (0: one the robot placed)

    def reset(self, ids) -> None:
        self.on[ids] = False

    def place(self, who: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
        """Put a block at centre [m, 3] for robots who [m] (into each one's first free slot; a robot with none left
        places nothing). Returns the slot used [m] (-1 where none)."""
        free = ~self.on[who] & (self.hits[who] <= 0)  # a broken block's slot is free again
        has = free.any(1)
        slot = free.float().argmax(1)
        w, s = who[has], slot[has]
        self.centre[w, s] = centre[has]
        self.on[w, s] = True
        return torch.where(has, slot, torch.full_like(slot, -1))

    def preset(self, ids: torch.Tensor, centre: torch.Tensor, hits: torch.Tensor, count: torch.Tensor) -> None:
        """At reset: robots ids [m] start with count [m] blocks to break, at centre [m, B, 3] taking hits [m, B]
        each, in their first slots."""
        b = centre.shape[1]
        real = torch.arange(b, device=centre.device)[None] < count[:, None]
        self.centre[ids, :b] = centre
        self.on[ids, :b] = real
        self.hits[ids, :b] = hits * real.long()

    def strike(self, who: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        """A hit by robots who [m] at point [m, 3]: the breakable block nearest the point (within 0.6 m of its centre)
        loses a hit; at none left it is gone. Returns (robot, slot) pairs broken this call, [k, 2]."""
        d = (self.centre[who] - point[:, None]).norm(dim=-1)
        d = d.masked_fill(~self.on[who] | (self.hits[who] <= 0), float("inf"))
        best = d.argmin(1)
        hit = d.gather(1, best[:, None]).squeeze(1) < 0.6
        w, s = who[hit], best[hit]
        self.hits[w, s] -= 1
        gone = self.hits[w, s] <= 0
        self.on[w[gone], s[gone]] = False
        return torch.stack([w[gone], s[gone]], 1)

    def ground(self, x: torch.Tensor, y: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """The higher of the static ground `base` [n, k] and the top of any placed block over x, y [n, k]."""
        c = self.centre[:, None]  # [n, 1, P, 3]
        over = (x[..., None] - c[..., 0]).abs().le(HALF) & (y[..., None] - c[..., 1]).abs().le(HALF) & self.on[:, None]
        top = torch.where(over, c[..., 2] + HALF, torch.full_like(c[..., 2], -1e3))  # [n, k, P]
        return torch.maximum(base, top.max(-1).values)
