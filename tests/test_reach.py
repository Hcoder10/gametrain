"""The reachability planner on hand-made patches where the answer is obvious."""
import numpy as np
import pytest

from gameborn.mc.data import mcdata
from gameborn.reach import G1, PLAYER, WALKER, Limits, Reach
from gameborn.scenarios import create_checked


@pytest.fixture(scope="module")
def data():
    return mcdata()


def world(data, length=12, height=12):
    v = np.zeros((length, height, 3), dtype=np.int32)
    return v, data.state_id("stone"), data.state_id("stone_slab", {"type": "bottom"})


def test_flat_ground_is_a_walk(data):
    v, stone, _ = world(data)
    v[:, :4] = stone
    p = Reach(v, data, WALKER).plan((0.5, 4, 1.5), (10.5, 4, 1.5))
    assert p and {m.kind for m in p.moves} == {"walk"} and len(p.moves) == 10 and p.difficulty < 0.1


def test_slab_then_block_needs_more_body(data):
    v, stone, slab = world(data)
    v[:, :4] = stone
    v[5, 4] = slab  # half a block up ...
    v[6:, 4] = stone  # ... then a full block
    args = ((0.5, 4, 1.5), (10.5, 5, 1.5))
    assert Reach(v, data, WALKER).plan(*args) is None, "a quarter-block stepper cannot take a slab"
    legs = Reach(v, data, Limits(step_up=0.5)).plan(*args)
    assert legs and [m.kind for m in legs.moves if m.kind != "walk"] == ["step", "step"]
    v[5, 4] = 0  # without the slab it is a full-block wall: hands, or a player's jump
    assert Reach(v, data, Limits(step_up=0.5)).plan(*args) is None
    hands = Reach(v, data, G1).plan(*args)
    assert hands and "climb" in [m.kind for m in hands.moves]
    assert ("hands", "grab") in [(c[0], c[2]) for c in hands.contacts()]
    assert "jump" in [m.kind for m in Reach(v, data, PLAYER).plan(*args).moves]


def test_gaps_follow_the_jump_arc(data):
    for gap, g1_ok, player_ok in ((1, True, True), (2, False, True), (4, False, True), (5, False, False)):
        v, stone, _ = world(data, length=14)
        v[:3, :4] = stone
        v[3 + gap:, :4] = stone
        args = ((0.5, 4, 1.5), (13.5, 4, 1.5))
        g1, pl = Reach(v, data, G1).plan(*args), Reach(v, data, PLAYER).plan(*args)
        assert (g1 is not None) == g1_ok and (pl is not None) == player_ok, f"gap {gap}"
        if pl and gap == 4:
            assert pl.difficulty > 0.9, "a four-block jump is at a player's limit"
            assert [m.kind for m in pl.moves].count("jump") == 1, "it never jumps where it could walk"
    # a low ceiling over the gap blocks the arc
    v, stone, _ = world(data, length=14)
    v[:3, :4] = stone
    v[4:, :4] = stone
    assert Reach(v, data, G1).plan((0.5, 4, 1.5), (13.5, 4, 1.5)) is not None
    v[3, 6] = stone  # two blocks of air over the gap: the hop's apex no longer fits
    assert Reach(v, data, G1).plan((0.5, 4, 1.5), (13.5, 4, 1.5)) is None


def test_drops_and_headroom(data):
    v, stone, _ = world(data)
    v[:5, :8] = stone
    v[5:, :4] = stone  # a four-block drop
    assert Reach(v, data, G1).plan((0.5, 8, 1.5), (10.5, 4, 1.5)) is None
    v[5:, :6] = stone  # two blocks
    p = Reach(v, data, G1).plan((0.5, 8, 1.5), (10.5, 6, 1.5))
    assert p and "drop" in [m.kind for m in p.moves]
    assert Reach(v, data, G1).plan((10.5, 6, 1.5), (0.5, 8, 1.5)).moves[-5].kind in ("climb", "walk")
    v[7, 7] = stone  # a one-block-high tunnel: nowhere to stand under it
    r = Reach(v, data, G1)
    assert all(abs(r.nodes[i][2] - 6) > 0.1 for i in r.at.get((7, 1), ())), "no standing place inside the tunnel"


def test_checked_parkour_is_solvable_and_carries_its_route(data):
    """The creator's own limits are a guess (some two-block gaps with a one-block drop are out of reach for G1), so
    courses are redrawn until the planner finds a route; the route comes back with the scenario."""
    redraws = 0
    for d in (0.1, 0.5, 0.9):
        for seed in range(6):
            sc = create_checked("parkour", d, seed, data)
            assert sc.plan is not None and sc.plan.moves[-1].b[0] == pytest.approx(int(sc.goal[0]) + 0.5)
            assert 0 < sc.knobs["crux"] <= 1 and sc.plan.contacts()
            redraws += sc.knobs["redraws"]
    assert redraws > 0, "at least one unsolvable draw was caught"
    with pytest.raises(ValueError):
        create_checked("parkour", 0.9, 0, data, limits=WALKER, tries=3)


def test_merging_boxes_keeps_the_same_solid(data):
    """Merged terrain boxes must cover exactly the points the unmerged ones did."""
    from gameborn.mc.world import to_boxes
    from gameborn.routes import merge_boxes
    from gameborn.terrain import BASE, Tiles
    rng = np.random.default_rng(0)
    tiles, v = Tiles(data, rng), np.zeros((12, 24, 12), dtype=np.int32)
    for x in range(12):
        for z in range(12):
            tiles.fill(v, x, z, 32 - 6 * (max(abs(x - 6), abs(z - 6)) // 2))
    before = to_boxes(v, data, origin=(0.0, float(BASE), 0.0))
    after = merge_boxes(before)
    assert len(after) < len(before) / 3
    inside = lambda boxes, p: any(all(abs(p[i] - b.center[i]) < b.half[i] for i in range(3)) for b in boxes)
    lo = np.min([np.array(b.center) - b.half for b in before], 0)
    hi = np.max([np.array(b.center) + b.half for b in before], 0)
    for p in rng.uniform(lo - 0.1, hi + 0.1, (3000, 3)):
        assert inside(before, p) == inside(after, p)


def test_sketch_tokens_and_scoring():
    """A jump gives a take-off and a landing token; the tracker pays for each only where and when it is made."""
    import torch
    from gameborn.routes import MOVES
    from gameborn.sketch import K, SketchTracker, pack, sketch_obs, tokens_from_route, AHEAD, TOKEN
    spawn = torch.tensor([0.0, 0.0, 0.0])
    wps = torch.tensor([[0.73, 0.0, 0.0], [2.19, 0.0, 0.0], [2.92, 0.0, -0.73]])
    toks = tokens_from_route(spawn, wps, torch.tensor([MOVES["walk"], MOVES["jump"], MOVES["drop"]]), 3, MOVES)
    assert [k for _, k, _, _ in toks] == [K["takeoff"], K["land"], K["land"]]
    tr = SketchTracker(*pack([toks], "cpu"), 1)
    tile, wi = torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.long)
    up, down = torch.zeros(1, 2, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    lift = toks[0][2][:2]
    assert float(tr.update(tile, wi, lift[None], torch.zeros(1), down, torch.zeros(1))) == 0  # still on the ground
    assert float(tr.update(tile, wi, lift[None], torch.zeros(1), up, torch.tensor([1.0]))) > 0.9  # off the ground at the edge
    land = toks[1][2][:2]
    assert float(tr.update(tile, wi, land[None], torch.tensor([0.3]), up, torch.tensor([-1.0]))) == 0  # still flying
    assert float(tr.update(tile, wi, land[None], torch.zeros(1), down, torch.tensor([-1.0]))) > 1.4  # down on the mark
    tr.update(tile, torch.tensor([3]), torch.zeros(1, 2), torch.zeros(1), down, torch.zeros(1))  # route moved past the drop
    assert int(tr.ti) == 3 and tr.pop_stats()["land"] == 0.5
    limb, kind, where, real = tr.ahead(tile)
    o = sketch_obs(torch.zeros(1, 2), torch.zeros(1), torch.zeros(1), torch.ones(1), limb, kind, where, real)
    assert o.shape == (1, AHEAD * TOKEN) and float(o.abs().sum()) == 0  # nothing left to do reads as zeros


def test_grip_engages_holds_and_slips():
    """A hand told to grip closes on a hold only within reach, at the nearest point of it, and slips off when it is
    asked to carry more than its strength for too long."""
    import torch
    from gameborn.hands import Grip
    holds = torch.tensor([[[[0.0, -1.0, 1.0], [0.0, 1.0, 1.0]]]])  # one bar along y at height 1
    g = Grip(holds, torch.tensor([1]), 1, strength=400.0, slip_s=0.1, dt=0.02)
    tile, none = torch.zeros(1, dtype=torch.long), torch.zeros(1, 2)
    far = torch.tensor([[[0.0, 0.3, 0.8], [0.5, 0.0, 1.0]]])  # left hand 20 cm under the bar, right hand 50 cm away
    on, _ = g.step(tile, far, torch.ones(1, 2), none)
    assert not on.any()
    near = torch.tensor([[[0.0, 0.3, 0.97], [0.5, 0.0, 1.0]]])
    on, anchor = g.step(tile, near, torch.tensor([[1.0, -1.0]]), none)
    assert on.tolist() == [[True, False]] and g.grabbed[0, 0] and torch.allclose(anchor[0, 0], torch.tensor([0.0, 0.3, 1.0]))
    for _ in range(3):  # carrying 300 N: holds
        on, _ = g.step(tile, near, torch.tensor([[1.0, -1.0]]), torch.tensor([[300.0, 0.0]]))
    assert on[0, 0]
    for _ in range(5):  # asked for 600 N: slips after 0.1 s
        on, _ = g.step(tile, near, torch.tensor([[1.0, -1.0]]), torch.tensor([[600.0, 0.0]]))
    assert not on.any() and g.released[0, 0]
    on, _ = g.step(tile, near, torch.tensor([[-1.0, -1.0]]), none)
    on, _ = g.step(tile, near, torch.tensor([[1.0, -1.0]]), none)
    assert on[0, 0], "opening and closing again regrips"


def test_placed_blocks_are_ground_for_their_robot_only():
    import torch
    from gameborn.building import HALF, Placed
    p = Placed(2, 2, "cpu")
    x, y, base = torch.zeros(2, 3), torch.tensor([[0.0, 0.5, 2.0]] * 2), torch.full((2, 3), -3.0)
    assert torch.equal(p.ground(x, y, base), base)
    slot = p.place(torch.tensor([1]), torch.tensor([[0.0, 0.0, -1.0]]))
    g = p.ground(x, y, base)
    assert int(slot) == 0 and torch.equal(g[0], base[0])
    assert torch.allclose(g[1], torch.tensor([-1.0 + HALF, -3.0, -3.0])), "only the cell under the block, only for robot 1"
    p.place(torch.tensor([1, 1, 1]), torch.tensor([[5.0, 0, 0]] * 3))
    assert int(p.on[1].sum()) == 2, "a robot places at most as many blocks as it has"
    p.reset(torch.tensor([1]))
    assert not p.on.any()


def test_monkey_bars_are_planned_hand_over_hand(data):
    """Bars over a pit: legs alone cannot cross; a body that can hang takes the first bar from the platform,
    swings bar to bar, and lets go over the far platform."""
    from gameborn.reach import G1, LEGS
    from gameborn.spec import BLOCK_METRES as B
    v = np.zeros((14, 12, 3), dtype=np.int32)
    stone = data.state_id("stone")
    v[:3, :4] = stone
    v[9:, :4] = stone  # a six-block pit between the platforms
    v[3:9, :1] = stone
    top = 4.0
    bars = [[[x, top + 1.45 / B, 0.0], [x, top + 1.45 / B, 3.0]] for x in np.arange(2.6, 9.6, 0.45 / B)]
    args = ((0.5, top, 1.5), (12.5, top, 1.5))
    assert Reach(v, data, LEGS, holds=bars).plan(*args) is None
    assert Reach(v, data, G1).plan(*args) is None, "without the bars"
    p = Reach(v, data, G1, holds=bars).plan(*args)
    kinds = [m.kind for m in p.moves]
    assert p is not None and kinds.count("grab") == 1 and kinds.count("letgo") == 1 and kinds.count("hang") >= 5, kinds
    assert all(m.hold is not None for m in p.moves if m.kind in ("grab", "hang"))
    assert [c[2] for c in p.contacts()].count("release") == 1


def test_a_block_placed_at_a_face_goes_into_its_cell():
    import torch
    from gameborn.building import HALF, cell_centre
    from gameborn.spec import BLOCK_METRES as B
    near_face_from_west = torch.tensor([[(5 + 0.05) * B, -(2 + 0.5) * B, 1.0]])  # cell x 5, z 2, approached going +x
    near_face_from_east = torch.tensor([[(5 + 0.95) * B, -(2 + 0.5) * B, 1.0]])
    for p in (near_face_from_west, near_face_from_east):
        assert torch.allclose(cell_centre(p), torch.tensor([[5.5 * B, -2.5 * B, 1.0 - HALF]]), atol=1e-5)
