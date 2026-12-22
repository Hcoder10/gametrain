"""Minecraft blocks and items in MuJoCo."""
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from gameborn.cpu import CpuSim
from gameborn.mc import items
from gameborn.mc.anvil import World
from gameborn.mc.data import mcdata
from gameborn.mc.world import to_boxes
from gameborn.spec import BLOCK_METRES, build

D = mcdata()
REGION = Path(os.environ.get("GAMEBORN_MC_REGION", Path.home() / "mujocraft-envs/out/server-worldgen/world/dimensions/minecraft/overworld/region"))


def test_every_block_state_has_a_shape_entry():
    assert len(D.blocks) > 1000 and len(D.items) > 1400
    assert D.boxes(D.state_id("stone")) == [(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)]
    assert D.boxes(D.state_id("air")) == []
    assert D.boxes(D.state_id("oak_slab", {"type": "bottom"})) == [(0.0, 0.0, 0.0, 1.0, 0.5, 1.0)]
    assert D.boxes(D.state_id("oak_slab", {"type": "top"})) == [(0.0, 0.5, 0.0, 1.0, 1.0, 1.0)]
    assert len(D.boxes(D.state_id("oak_stairs", {"facing": "north", "half": "bottom", "shape": "straight"}))) == 2
    fence = D.boxes(D.state_id("oak_fence"))
    assert max(b[4] for b in fence) == 1.5  # a fence is one and a half blocks tall to walk into


def test_state_ids_round_trip():
    for name in ("oak_stairs", "iron_bars", "oak_door", "chest", "ladder", "water"):
        b = D.block_by_name[name]
        assert D.state_id(name) == b["defaultState"]
        for s in (b["minStateId"], b["maxStateId"], b["defaultState"]):
            assert D.state_id(name, D.props(s)) == s


def test_physical_properties():
    assert D.friction(D.state_id("ice")) < 0.2 < D.friction(D.state_id("stone"))
    assert D.tool("stone") == "pickaxe" and D.tool("oak_log") == "axe" and D.tool("dirt") == "shovel"
    stone, wood = items.mass_of("stone", D), items.mass_of("oak_planks", D)
    assert 10 < stone < 25 and 1 < wood < 6, (stone, wood)  # quarter-block cubes
    assert 1.0 < items.mass_of("iron_pickaxe", D) < 4.0
    assert items.mass_of("wooden_sword", D) < items.mass_of("iron_sword", D) < items.mass_of("golden_sword", D)


def test_full_cubes_merge_and_shapes_are_exact():
    p = np.zeros((6, 3, 6), dtype=np.int32)
    p[:, 0, :] = D.state_id("stone")
    p[2, 1, 2] = D.state_id("oak_slab", {"type": "bottom"})
    p[4, 1, 4] = D.state_id("ice")
    boxes = to_boxes(p, D)
    assert len(boxes) == 3
    floor = max(boxes, key=lambda b: b.half[0])
    assert np.allclose(floor.half, np.array([3, 3, 0.5]) * BLOCK_METRES)
    slab = min(boxes, key=lambda b: b.half[2])
    assert np.isclose(slab.half[2], 0.25 * BLOCK_METRES) and np.isclose(slab.center[2], 1.25 * BLOCK_METRES)
    assert sorted(b.friction for b in boxes) == [0.1, 1.0, 1.0]


def test_g1_stands_on_blocks_with_a_tool_and_a_loose_block():
    p = np.zeros((7, 2, 7), dtype=np.int32)
    p[:, 0, :] = D.state_id("grass_block")
    boxes = to_boxes(p, D, origin=(3.5, 1.0, 3.5))  # top centre of the floor is the origin
    r = build("g1", boxes=tuple(boxes), floor=False, spawn=(0.0, 0.0, 0.0),
              add=(items.tool("iron_pickaxe", (0.6, 0.0, 0.3), quat=(0.707, 0.0, 0.707, 0.0)),
                   items.loose_block("stone", (0.6, 0.5, 0.3), D)))
    sim = CpuSim(r)
    for _ in range(20):
        sim.step(np.zeros(r.nu))
    assert sim.qpos[2] > 0.7, "the robot fell through or over"
    m, d = r.model, sim.d
    for body in ("item_iron_pickaxe", "loose_stone"):
        bid = next(i for i in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i).startswith(body))
        assert -0.01 < d.xpos[bid, 2] < 0.25, f"{body} is not resting on the blocks: z={d.xpos[bid, 2]:.3f}"


@pytest.mark.skipif(not REGION.exists(), reason="no saved world on this machine")
def test_reads_a_real_world():
    w = World(REGION, D)
    f = sorted(REGION.glob("r.*.mca"), key=lambda p: -p.stat().st_size)[0]
    rx, rz = int(f.name.split(".")[1]), int(f.name.split(".")[2])
    found = None
    for cx in range(rx * 32, rx * 32 + 32):
        for cz in range(rz * 32, rz * 32 + 32):
            if w._chunk(cx, cz):
                found = (cx * 16 + 8, cz * 16 + 8)
                break
        if found:
            break
    assert found, "no generated chunk in the largest region file"
    x, z = found
    y = w.surface_y(x, z)
    assert -64 <= y < 320
    patch = w.patch(x - 8, y - 6, z - 8, 16, 12, 16)
    names = {D.name(int(s)) for s in np.unique(patch)}
    print("\nsurface", (x, y, z), "blocks:", sorted(names)[:12])
    assert len(names) >= 2 and "air" in names
    boxes = to_boxes(patch, D)
    assert 0 < len(boxes) < 16 * 12 * 16


def test_ice_is_slippery():
    """A loose block shoved across ice slides much further than across stone."""
    def slide(block):
        p = np.zeros((40, 2, 5), dtype=np.int32)
        p[:, 0, :] = D.state_id(block)
        boxes = to_boxes(p, D, origin=(2.5, 1.0, 2.5))
        r = build("g1", boxes=tuple(boxes), floor=False, spawn=(0.0, 0.0, 0.0),
                  add=(items.loose_block("oak_planks", (1.5, 0.0, 0.1), D, name="puck"),))
        m = r.model
        sim = CpuSim(r)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "puck")
        adr = m.jnt_dofadr[m.body_jntadr[bid]]
        for _ in range(10):
            sim.step(np.zeros(r.nu))
        x0 = sim.d.xpos[bid, 0]
        sim.d.qvel[adr] = 3.0
        for _ in range(100):
            sim.step(np.zeros(r.nu))
        return sim.d.xpos[bid, 0] - x0
    stone, ice = slide("stone"), slide("packed_ice")
    assert 0.1 < stone < 1.5 and ice > 3 * stone, (stone, ice)


def test_ice_is_slippery_under_the_robots_feet_too():
    """The G1's feet have contact priority of their own; the ground must outrank them."""
    def shoved(block):
        p = np.zeros((40, 2, 5), dtype=np.int32)
        p[:, 0, :] = D.state_id(block)
        r = build("g1", boxes=tuple(to_boxes(p, D, origin=(2.5, 1.0, 2.5))), floor=False, spawn=(0.0, 0.0, 0.0))
        sim = CpuSim(r)
        for _ in range(5):
            sim.step(np.zeros(r.nu))
        x0 = sim.d.qpos[0]
        sim.d.qvel[0] = 1.5
        for _ in range(15):
            sim.step(np.zeros(r.nu))
        feet = [mujoco.mj_name2id(r.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        return float(np.mean([sim.d.xpos[b, 0] for b in feet]))
    stone, ice = shoved("stone"), shoved("packed_ice")
    assert ice > stone + 0.1, (stone, ice)  # on ice the feet go with the shove; on stone they stay planted
