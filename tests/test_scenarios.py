"""Environment creators and simulated players."""
import numpy as np
import pytest

from gameborn import players
from gameborn.cpu import CpuSim
from gameborn.mc import items
from gameborn.mc.data import mcdata
from gameborn.scenarios import G1, PLAYER, blueprint_score, create, mutate
from gameborn.spec import build

D = mcdata()


@pytest.mark.parametrize("kind", ["parkour", "building", "mining", "pvp"])
@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_every_creator_makes_a_world_a_robot_can_stand_in(kind, d):
    sc = create(kind, d, seed=3, data=D)
    assert sc.blocks.any() and sc.knobs["d"] == d
    boxes = sc.boxes(D)
    assert 0 < len(boxes) < 3000
    add = tuple(items.tool(n, tuple(np.add(sc.to_sim(p), (0, 0, 0.1)))) if items.parse_tool(n)
                else items.loose_block(n, tuple(np.add(sc.to_sim(p), (0, 0, 0.1))), D) for n, p in sc.supply[:4])
    r = build("g1", boxes=tuple(boxes), floor=False, spawn=(0.0, 0.0, 0.0), add=add)
    sim = CpuSim(r)
    for _ in range(20):
        sim.step(np.zeros(r.nu))
    assert sim.qpos[2] > 0.7, f"{kind} d={d}: the robot does not stand at its spawn (z={sim.qpos[2]:.2f})"


def test_parkour_respects_the_body():
    for seed in range(30):
        for cap in (G1, PLAYER):
            sc = create("parkour", 1.0, seed, D, cap=cap)
            cps = [sc.spawn] + sc.checkpoints
            for a, b in zip(cps, cps[1:]):
                assert b[1] - a[1] <= cap.step_up + 1e-6, "a step up beyond the body"
                assert a[1] - b[1] <= cap.drop + 1e-6, "a drop beyond the body"
    easy, hard = create("parkour", 0.0, 1, D), create("parkour", 1.0, 1, D)
    assert len(hard.checkpoints) > len(easy.checkpoints)


def test_building_blueprint_and_score():
    sc = create("building", 0.6, 5, D, build="wall")
    want = sc.blueprint != 0
    assert want.sum() == sc.knobs["blocks"] and len(sc.supply) >= want.sum()
    assert blueprint_score(sc.blueprint, sc.blocks) == 0.0
    done = sc.blocks.copy()
    done[want] = sc.blueprint[want]
    assert blueprint_score(sc.blueprint, done) == 1.0
    bridge = create("building", 0.5, 5, D, build="bridge")
    assert (bridge.blocks[7, 3:8, :] == 0).all(), "a bridge site needs a gap to cross"


def test_mining_targets_are_ore_in_the_face():
    sc = create("mining", 1.0, 2, D)
    assert sc.targets and all("ore" in D.name(int(sc.blocks[t])) for t in sc.targets)
    assert sc.supply[0][0] == "iron_pickaxe" and sc.knobs["hardness"] > create("mining", 0.0, 2, D).knobs["hardness"] - 1e-9


def test_mutate_stays_close():
    rng = np.random.default_rng(0)
    sc = create("pvp", 0.5, 0, D)
    ds = [mutate(sc, rng, D).knobs["d"] for _ in range(50)]
    assert 0.3 < np.mean(ds) < 0.7 and np.std(ds) > 0.02


def test_vanilla_damage_rules():
    assert players.attack_damage("iron_sword", 1.0) == 6
    assert players.attack_damage("iron_sword", 1.0, critical=True) == 9
    assert players.attack_damage("iron_sword", 0.0) == pytest.approx(1.2)
    assert players.attack_damage("diamond_sword", 0.5) < 7


def _fight(skill, seconds=20.0, seed=0):
    """A bot against a dummy that stands still and, like any Minecraft entity, cannot be hurt again for half a
    second after a hit: swings that landed, damage that counted, critical hits."""
    bot = players.PlayerBot(skill, "iron_sword", pos=(6.0, 0.0, 0.0), seed=seed)
    dummy = players.PlayerBot(0.0, "fist")
    dummy.health = 1e6
    landed = crits = 0
    for _ in range(int(seconds / players.TICK)):
        h = bot.step((0.0, 0.0, 0.0))
        dummy.hurt_ticks = max(0, dummy.hurt_ticks - 1)
        if h:
            before = dummy.health
            dummy.hurt(h["damage"], bot.pos[[0, 2]], knockback=0.0)
            landed, crits = landed + (dummy.health < before), crits + h["critical"]
    return landed, 1e6 - dummy.health, crits, bot


def test_player_bot_closes_in_and_hits_at_sword_speed():
    hits, dmg, crits, bot = _fight(1.0)
    assert np.linalg.norm(bot.pos[[0, 2]]) < players.REACH + 1.0
    assert 10 <= hits <= 33, hits  # 1.6 swings a second for 20 s is 32 at most; jump attacks take longer
    assert dmg / hits >= 5.5 and crits > 0


def test_skill_changes_how_well_it_fights():
    """A beginner spams weak, uncharged swings; an expert waits for the cooldown and crits."""
    novice = np.mean([_fight(0.0, seed=s)[1] for s in range(5)])
    expert = np.mean([_fight(1.0, seed=s)[1] for s in range(5)])
    assert expert > 1.5 * novice, (novice, expert)


def test_knockback_and_invulnerability():
    bot = players.PlayerBot(0.5, pos=(2.0, 0.0, 0.0))
    bot.hurt(6, (0.0, 0.0))
    bot.hurt(6, (0.0, 0.0))  # inside the invulnerability window: ignored
    assert bot.health == players.HEALTH - 6 and bot.vel[0] > 0
    x0 = bot.pos[0]
    for _ in range(10):
        bot.step((-50.0, 0.0, 0.0))
    assert bot.pos[0] > x0, "knockback should carry it away before it walks back"
