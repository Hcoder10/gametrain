"""A robot in an endless block world (the game-side simulation)."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from gameborn.live import PATCH, POOL, LiveRobot
from gameborn.mc.data import mcdata

D = mcdata()
POLICY = Path(os.environ.get("GAMEBORN_TEST_POLICY", Path.home() / "gameborn/runs/current.pt"))
pytestmark = pytest.mark.skipif(not POLICY.exists(), reason="no trained policy on this machine")


def flat_world(x0, y0, z0, sx, sy, sz):
    """Endless grass with its top at y = 64, and a packed-ice strip along x in [20, 24)."""
    v = np.zeros((sx, sy, sz), dtype=np.int32)
    top = min(max(64 - y0, 0), sy)
    v[:, :top, :] = D.state_id("grass_block")
    if 0 < top <= sy:
        xs = np.arange(x0, x0 + sx)
        v[(xs >= 20) & (xs < 24), top - 1, :] = D.state_id("packed_ice")
    return v


def test_walks_east_through_several_patches_and_stays_in_world_coordinates():
    torch.set_num_threads(1)
    bot = LiveRobot(flat_world, D, str(POLICY), (0.5, 64.0, 0.5))
    assert bot.overflow == 0 and np.allclose(bot.position, (0.5, 64.0, 0.5), atol=0.05)
    origins, last = {bot.origin}, bot.position
    for _ in range(500):  # 25 s at one block a second
        out = bot.tick((1.0, 0.0))
        assert not out["fallen"]
        assert abs(out["pos"][0] - last[0]) < 0.3, "the robot jumped in world coordinates when the patch moved"
        last = out["pos"]
        origins.add(bot.origin)
    assert last[0] > 15 and abs(last[2] - 0.5) < 2.0 and abs(last[1] - 64.0) < 0.1
    assert len(origins) >= 3, "the patch should have followed the robot"
    assert out["bodies"].shape[1] == 3 and out["quats"].shape[1] == 4


def test_a_placed_block_becomes_solid_after_refresh():
    torch.set_num_threads(1)
    extra = {}

    def world(x0, y0, z0, sx, sy, sz):
        v = flat_world(x0, y0, z0, sx, sy, sz)
        for (x, y, z), s in extra.items():
            if x0 <= x < x0 + sx and y0 <= y < y0 + sy and z0 <= z < z0 + sz:
                v[x - x0, y - y0, z - z0] = s
        return v

    bot = LiveRobot(world, D, str(POLICY), (0.5, 64.0, 0.5))
    m = bot.robot.model
    used = lambda: int((m.geom_pos[bot.pool, 2] > -900).sum())
    before = used()
    for z in range(-3, 4):  # a wall two blocks high, two blocks ahead
        for y in (64, 65):
            extra[(3, y, z)] = D.state_id("stone")
    bot.refresh()
    assert used() > before
    for _ in range(200):
        out = bot.tick((1.0, 0.0))
    assert out["pos"][0] < 3.0, "the robot walked through a wall that was placed in front of it"
    assert PATCH[0] * PATCH[2] > 0 and POOL >= used()
