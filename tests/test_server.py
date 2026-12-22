"""The simulation server, driven the way a game plugin drives it."""
import json
import os
import socket
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from gameborn.mc.data import mcdata
from gameborn.server import VERSION, BlockCache, Sim, _Handler, entity_cues

D = mcdata()
POLICY = Path(os.environ.get("GAMEBORN_TEST_POLICY", Path.home() / "gameborn/runs/current.pt"))
needs_policy = pytest.mark.skipif(not POLICY.exists(), reason="no trained policy on this machine")


def game_blocks(r):
    """What a game would answer to a 'need': grass up to y = 63, air above, as palette + indices."""
    sx, sy, sz = r["sx"], r["sy"], r["sz"]
    ys = np.arange(r["y0"], r["y0"] + sy)
    layer = (ys < 64).astype(int)
    data = np.repeat(layer, sx * sz).tolist()
    return dict(op="blocks", palette=[{"name": "minecraft:air"}, {"name": "minecraft:grass_block", "props": {"snowy": "false"}}],
                data=data, **r)


def test_block_cache_round_trip_across_sections():
    c = BlockCache(D)
    arr = np.arange(20 * 9 * 20, dtype=np.int32).reshape(20, 9, 20) % 7
    c.put(-5, 60, 10, arr)
    assert (c.get(-5, 60, 10, 20, 9, 20) == arr).all()
    assert (c.get(-8, 58, 8, 3, 2, 2) == 0).all()
    assert c.missing(0, 16, 16, 8, 61, 68) == [(0, 1)] and c.known == {}  # no chunk column was covered completely
    c.put(0, 56, 16, np.ones((16, 20, 16), dtype=np.int32))
    assert c.missing(0, 16, 16, 16, 60, 70) == [] and c.missing(0, 16, 17, 16, 60, 70) == [(1, 1)]
    assert c.missing(0, 16, 16, 16, 50, 70) == [(0, 1)], "known, but not that far down"
    c.set(0, 64, 12, 3)
    assert c.get(0, 64, 12, 1, 1, 1)[0, 0, 0] == 3


@needs_policy
def test_a_game_can_spawn_command_and_follow_a_robot():
    torch.set_num_threads(1)
    sim = Sim(str(POLICY), D)
    w = sim.handle({"op": "hello", "version": 1})
    assert w["op"] == "welcome" and "pelvis" in w["bodies"] and len(w["bodies"]) == 30
    assert len(w["shapes"]) == 30 and all(len(s) == 6 and min(s[3:]) > 0 for s in w["shapes"])
    assert max(max(s[3:]) for s in w["shapes"]) < 0.5, "no body part is a block across"
    r = sim.handle({"op": "spawn", "id": 7, "pos": [0.5, 64.0, 0.5]})
    assert len(r["need"]) >= 4 and all(n["sx"] == 16 and n["x0"] % 16 == 0 for n in r["need"])
    assert sim.handle({"op": "tick"}) == {"op": "poses", "robots": [], "need": [], "hits": [], "moves": []}  # waiting, and it asks only once
    for n in r["need"]:
        sim.handle(game_blocks(n))
    sim.handle({"op": "cmd", "id": 7, "vel": [1.0, 0.0]})
    asked = 0
    for _ in range(400):  # 20 s
        out = sim.handle({"op": "tick"})
        assert out["op"] == "poses", out
        for need in out["need"]:
            asked += 1
            sim.handle(game_blocks(need))
    bot = out["robots"][0]
    assert bot["id"] == 7 and not bot["fallen"]
    assert bot["pos"][0] > 12 and abs(bot["pos"][1] - 64.0) < 0.1, bot["pos"]
    assert 1 <= asked <= 12, "walking 12+ blocks needs a few more chunks, each asked for once"
    pelvis = bot["bodies"][w["bodies"].index("pelvis")]
    assert abs(pelvis[0] - bot["pos"][0]) < 0.5 and 64.8 < pelvis[1] < 65.4  # in blocks, y up
    assert sim.handle({"op": "nonsense"})["op"] == "error"
    assert sim.handle({"op": "remove", "id": 7})["op"] == "ok" and sim.handle({"op": "tick"})["robots"] == []


@needs_policy
def test_over_a_socket():
    import socketserver

    class Server(socketserver.TCPServer):
        allow_reuse_address = True
    srv = Server(("127.0.0.1", 0), _Handler)
    srv.sim = Sim(str(POLICY), D)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = socket.create_connection(srv.server_address, timeout=20)
        f = s.makefile("rwb")

        def call(msg):
            f.write((json.dumps(msg) + "\n").encode()); f.flush()
            return json.loads(f.readline())
        assert call({"op": "hello", "version": 1})["block_metres"] == pytest.approx(0.7323)
        for need in call({"op": "spawn", "id": 1, "pos": [100.5, 64.0, -40.5]})["need"]:
            assert call(game_blocks(need))["op"] == "ok"
        out = [call({"op": "tick"}) for _ in range(20)][-1]
        assert len(out["robots"]) == 1 and not out["robots"][0]["fallen"]
        f.close()  # the server serves one game at a time: it returns to accepting once this side hangs up
        s.close()
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def v2_policy(tmp_path):
    """A small deterministic actor tests protocol/observation mechanics without a trained checkpoint."""
    from gameborn.env import OBS_VERSION, obs_dims
    from gameborn.models import ActorCritic
    from gameborn.runner import obs_parts
    torch.set_num_threads(1)
    torch.manual_seed(17)
    args = dict(actor="mlp", hidden="16", history=3, routes=True, sketch=True, hands=True)
    obs, priv = obs_dims(29)
    extra = sum(obs_parts(args))
    ac = ActorCritic(obs + extra, priv + extra, 31, 3, actor="mlp", hidden=(16,))
    path = tmp_path / "policy.pt"
    torch.save(dict(args=args, model=ac.state_dict(), obs_version=OBS_VERSION), path)
    return str(path)


def spawn_v2(policy, pos=(0.5, 64, 0.5), yaw=0):
    sim = Sim(parkour=policy, arena=policy, data=D)
    assert sim.handle(dict(op="hello"))["version"] == VERSION == 3
    for need in sim.handle(dict(op="spawn", id=1, pos=pos, yaw=yaw))["need"]:
        assert sim.handle(game_blocks(need))["op"] == "ok"
    return sim


@pytest.mark.parametrize("mode,stop", [("fight", "stop"), ("spar", None)])
def test_combat_pose_sword_tracks_right_palm_and_wrist(v2_policy, mode, stop):
    from gameborn.arena import BLADE
    from gameborn.spec import BLOCK_METRES

    sim = spawn_v2(v2_policy, pos=(105.5, 64, -40.5), yaw=0.8)
    target = dict(uuid="opponent", pos=[107, 64, -42], vel=[0, 0, 0])

    def tick(entities):
        result = sim.handle(dict(op="tick", entities=entities))
        assert result["op"] == "poses", result
        return result["robots"][0]

    assert "sword" not in tick([])
    assert sim.handle(dict(op=mode, id=1, target="opponent"))["op"] == "ok"
    bot = sim.robots[1]
    old_segment = None
    for _ in range(3):
        segment = np.asarray(tick([target])["sword"])
        model, data = bot.sim.m, bot.sim.d
        palm = data.site_xpos[model.site("right_palm").id]
        forward = data.xmat[model.body("right_wrist_yaw_link").id].reshape(3, 3)[:, 0]
        np.testing.assert_allclose(segment[0], np.asarray(bot.origin) + palm[[0, 2, 1]] * [1, 1, -1] / BLOCK_METRES,
                                   atol=5.1e-5, rtol=0)
        np.testing.assert_allclose(segment[1] - segment[0], forward[[0, 2, 1]] * [1, 1, -1] * BLADE / BLOCK_METRES,
                                   atol=1.01e-4, rtol=0)
        if old_segment is not None:
            assert not np.array_equal(segment, old_segment)
        old_segment = segment
    if stop:
        assert sim.handle(dict(op=stop, id=1))["op"] == "ok"
    assert "sword" not in tick([])


def test_v2_orders_pending_replan_follow_stop_and_death(v2_policy):
    sim = spawn_v2(v2_policy)
    assert sim.handle(dict(op="goto", id=1, target=[8.5, 64, 0.5]))["op"] == "ok"
    out = sim.handle(dict(op="tick"))
    assert out["op"] == "poses", out
    bot = sim.robots[1]
    assert bot.mode == "goto" and bot.route.count > 1 and bot.plan_error is None
    sim.handle(dict(op="set", x=3, y=64, z=0, name="stone_slab", props={"type": "bottom"}))
    assert bot.needs_plan
    assert sim.handle(dict(op="tick"))["op"] == "poses"
    assert not bot.needs_plan
    assert sim.handle(dict(op="follow", id=1, target="player"))["op"] == "ok"
    entity = dict(uuid="player", pos=[4.5, 64, 0.5], vel=[0, 0, 0], width=0.6, height=1.8)
    sim.handle(dict(op="tick", entities=[entity]))
    assert bot.target == tuple(entity["pos"])
    assert sim.handle(dict(op="fight", id=1, target="player"))["op"] == "ok"
    assert sim.handle(dict(op="tick", entities=[entity]))["op"] == "poses"
    assert bot.runner is bot.fighter
    sim.handle(dict(op="fight", id=1, target=None))
    assert bot.mode == "cmd" and 1 not in sim.orders
    before = bot.sim.qvel.copy()
    bot.sim.d.qvel[2] = -0.7  # an incoming hit still lifts a robot that was descending
    assert sim.handle(dict(op="hurt", id=1, damage=4, **{"from": [bot.position[0] - 1, bot.position[2]]}))["health"] == 16
    assert bot.sim.qvel[0] - before[0] == pytest.approx(1.5)
    assert bot.sim.qvel[2] == pytest.approx(0.5)
    sim.handle(dict(op="hurt", id=1, damage=16, **{"from": [0, 0]}))
    pose = sim.handle(dict(op="tick"))["robots"][0]
    assert pose["dead"] and pose["health"] == 0
    sim.handle(dict(op="remove", id=1))
    assert not sim.robots and not sim.orders


def test_v2_bad_orders_are_errors(v2_policy):
    sim = spawn_v2(v2_policy)
    for msg in (dict(op="goto", id=9, target=[0, 64, 0]), dict(op="goto", id=1, target=[float("nan"), 0, 0]),
                dict(op="hurt", id=1, damage=-1, **{"from": [0, 0]}), dict(op="cmd", id=1, vel=[float("inf"), 0]),
                dict(op="ready", pos=[0, 0, 0])):
        assert sim.handle(msg)["op"] == "error"
    legacy = Sim("unused", D)
    legacy.handle(dict(op="spawn", id=1, pos=[0, 64, 0]))
    assert legacy.handle(dict(op="goto", id=1, target=[1, 64, 0]))["op"] == "error"
    assert legacy.handle(dict(op="fight", id=1, target="player"))["op"] == "error"


def test_v2_tick_timing_and_arena_observation(v2_policy):
    from gameborn.arena import ArenaEnv, COOLDOWN_S
    from gameborn.spec import BLOCK_METRES
    sim = spawn_v2(v2_policy)
    sim.handle(dict(op="tick"))
    bot = sim.robots[1]
    assert bot.runner.ticks == 2
    sim.handle(dict(op="tick"))
    assert bot.runner.ticks == 5  # two game ticks are exactly five 20 ms control steps
    sim.handle(dict(op="fight", id=1, target="opponent"))
    target = dict(uuid="opponent", pos=[2, 64.5, 3], vel=[0, 0, 0], width=0.6, height=1.8)
    assert sim.handle(dict(op="tick", entities=[target]))["op"] == "poses"
    run = bot.fighter
    np.testing.assert_allclose(run.opp[0], bot.to_sim(target["pos"])[:2], atol=1e-6)
    assert run.spawn[0, 0, 2] == pytest.approx((64.5 - bot.origin[1]) * BLOCK_METRES)
    s = run.body()
    for charge in (0, 0.49, 0.5, 1):
        run.my_cd[:] = charge * COOLDOWN_S
        torch.testing.assert_close(run._extra_obs(s), ArenaEnv._extra_obs(run, s), rtol=0, atol=0)
        torch.testing.assert_close(run._extra_obs(s)[:, -4:], torch.tensor([run.target["cues"]]))
    sim.handle(dict(op="tick"))  # missing target: no stale entity or spurious swing
    assert bot.runner is bot.route.run
    assert run.target is None and torch.isnan(run.last_tip).all()


def test_finished_goto_stops_and_stray_route_replans(v2_policy):
    sim = spawn_v2(v2_policy)
    sim.handle(dict(op="goto", id=1, target=[0.5, 64, 0.5]))
    result = sim.handle(dict(op="tick"))
    assert result["robots"][0]["goal_reached"]
    bot = sim.robots[1]
    sim.handle(dict(op="goto", id=1, target=[8.5, 64, 0.5]))
    sim.handle(dict(op="tick"))
    bot.sim.d.qpos[1] += 3
    assert bot.stray()
    sim.ticks = 19
    sim.handle(dict(op="tick"))
    np.testing.assert_allclose(bot.route.spawn[:2], bot.sim.qpos[:2], atol=0.1)


def test_live_route_observations_match_route_runner_and_survive_recentre(v2_policy):
    import mujoco
    from gameborn.routes import RouteRunner, RouteTerrain
    sim = spawn_v2(v2_policy)
    sim.handle(dict(op="goto", id=1, target=[8.5, 64, 0.5]))
    assert sim.handle(dict(op="tick"))["op"] == "poses"
    bot = sim.robots[1]
    live = bot.route
    terrain = RouteTerrain(boxes=(), kinds=("live",), levels=1, heights=live.run.heights.numpy(),
                           spawn=np.array([[live.spawn]]), holds=np.zeros((1, 1, 1, 2, 3), np.float32), n_holds=np.zeros((1, 1), int))
    ref = RouteRunner(bot.robot, v2_policy, terrain, 0, 0, route=(live.wps.clone(), live.move.clone()))
    ref.run.sim.d.qpos[:] = bot.sim.qpos
    ref.run.sim.d.qvel[:] = bot.sim.qvel
    ref.run.sim.d.ctrl[:] = bot.sim.d.ctrl
    mujoco.mj_forward(bot.robot.model, ref.run.sim.d)
    ref.wi, ref.facing = live.wi, live.facing
    ref.run.last_action = live.run.last_action.clone()
    ref.run.hist = live.run.hist.clone()
    ref.run.state = live.run.state.clone()
    for _ in range(12):
        live.step(); ref.step()
        torch.testing.assert_close(live.run.hist, ref.run.hist, rtol=0, atol=1e-5)
        np.testing.assert_allclose(bot.sim.qpos, ref.run.sim.qpos, atol=1e-6)
    world = bot.position
    extra = live.run._extra_obs(live.run.body()).clone()
    bot._load((world[0] + 6, world[1], world[2] - 6))
    np.testing.assert_allclose(bot.position, world, atol=1e-8)
    torch.testing.assert_close(live.run._extra_obs(live.run.body()), extra, rtol=0, atol=5e-6)


@pytest.mark.parametrize("charge,speed,swing,offset,damage", [
    (1, 3, 0.3, 0, 6), (0.5, 3, 0.3, 0, 2.4), (0.49, 3, 0.3, 0, 0),
    (1, 1.99, 0.3, 0, 0), (1, 3, 0.24, 0, 0), (1, 3, 0.3, 2, 0)])
def test_sword_damage_requires_every_arena_gate(charge, speed, swing, offset, damage):
    from types import SimpleNamespace
    from gameborn.arena import COOLDOWN_S
    from gameborn.combat import ArenaRunner
    from gameborn.sketch import SWING_TICKS
    from gameborn.spec import BLOCK_METRES
    r = ArenaRunner.__new__(ArenaRunner)
    r.robot = SimpleNamespace(physics=SimpleNamespace(control_dt=0.02))
    r.palm = r.hand = 0
    palm = np.array([[0, 0, 0.8]])
    r.sim = SimpleNamespace(qpos=np.array([0, 0, 0.7]), qvel=np.zeros(3),
                            d=SimpleNamespace(site_xpos=palm, xmat=np.eye(3).reshape(1, 9)))
    r.last_tip = torch.tensor([[0.55 - speed * 0.02, 0, 0.8]], dtype=torch.float32)
    r.rel_hist = torch.tensor([[[0, swing, 0.1]] * SWING_TICKS], dtype=torch.float32)
    r.my_cd = torch.tensor([charge * COOLDOWN_S])
    r.opp = torch.tensor([[0.4, offset]])
    r.spawn = torch.zeros(1, 1, 3)
    hit = r.hit(dict(uuid="target", width=0.6, height=1.8))
    if damage:
        from gameborn.arena import swing_power  # a harder swing hits harder (damage and knockback)
        power = swing_power(float(speed))
        assert hit["damage"] == pytest.approx(damage * power, rel=1e-4)
        assert hit["target"] == "target"
        assert hit["knockback"] == pytest.approx([3 * power / BLOCK_METRES, 0], rel=1e-4)
        assert r.my_cd.item() == 0
    else:
        assert hit is None


@pytest.mark.parametrize("yaw,robot,aim", [(0, [0.5, 64, 3], 1), (180, [0.5, 64, 3], -1),
                                          (-90, [3, 64, 0.5], 1), (90, [-3, 64, 0.5], 1)])
def test_entity_cues_minecraft_yaw_and_equipment(yaw, robot, aim):
    cache = BlockCache(D)
    cache.set(0, 63, 0, D.state_id("stone"))
    entity = dict(pos=[0.5, 64, 0.5], yaw=yaw, on_ground=True, item=None, blocking=False, sprinting=True)
    assert entity_cues(cache, entity, robot) == pytest.approx([0, aim, 0, 0])
    entity.update(item="minecraft:iron_axe", blocking=True)
    assert entity_cues(cache, entity, robot) == pytest.approx([0, aim, 1, 1])
    entity.update(item="minecraft:diamond_pickaxe", blocking=False)
    assert entity_cues(cache, entity, robot)[2:] == [0, 0]


def test_cue_height_uses_collision_surfaces_and_unknown_ground_is_zero():
    from gameborn.spec import BLOCK_METRES
    cache = BlockCache(D)
    cache.set(-1, 63, 0, D.state_id("stone_slab", {"type": "bottom"}))
    entity = dict(pos=[-0.5, 63.5, 0.5], yaw=0, on_ground=True)
    assert entity_cues(cache, entity, [0, 64, 3]) == pytest.approx([0, 2.5 / np.hypot(0.5, 2.5), 0, 0])
    entity["pos"][1] += 1.25
    entity["on_ground"] = False
    assert entity_cues(cache, entity, [0, 64, 3])[0] == pytest.approx(1.25 * BLOCK_METRES)
    # An edge of the entity's footprint remains supported even when its centre is over air.
    entity["pos"] = [0.1, 63.5, 0.5]
    assert cache.ground_y(entity["pos"]) == 63.5
    assert entity_cues(BlockCache(D), dict(pos=[0, 64, 0]), [0, 64, 0]) == [0, 0, 0, 0]
    entity["pos"] = [-0.5, 63.5 - 1e-5, 0.5]
    assert entity_cues(cache, entity, [0, 64, 3])[0] == 0  # clamp tiny contact penetration


def spar_fixture(habit, skill=1.0):
    from types import SimpleNamespace
    sim = Sim(arena="unused", data=D)
    hurt = []
    bot = SimpleNamespace(position=[0, 64, 0], health=20, target=None,
                          hurt=lambda damage, source, **kw: hurt.append((damage, source, kw)))
    sim.robots[1] = bot
    sim.cache.put(-16, 63, -16, np.full((32, 1, 32), D.state_id("stone"), dtype=np.int32))
    assert sim.handle(dict(op="spar", id=1, target="partner", skill=skill, habit=habit))["op"] == "ok"
    return sim, bot, dict(uuid="partner", pos=[1.4, 64, 0], width=0.6, height=1.8), hurt


@pytest.mark.parametrize("habit", ["plain", "crit", "axe", "sprint", "strafe", "shield"])
def test_spar_habits_show_training_cues_before_their_attacks(habit):
    from gameborn.pvp import H
    from gameborn.spec import BLOCK_METRES
    sim, bot, entity, hurt = spar_fixture(habit)
    if habit == "sprint":
        entity["pos"][0] = 1.8  # charged, inside reach but far enough to rush for the opening hit
    seen = set()
    previous = None
    for _ in range(250):
        opponent, move = sim._spar_step(1, bot, entity)
        st = sim.spars[1]["state"]
        p = st["players"]
        assert p.habit.item() == H[habit]
        assert opponent["cues"] == p.cues(sim._spar_direction(bot, st))[0].tolist()
        assert move["pos"][1] == pytest.approx(64 + opponent["cues"][0] / BLOCK_METRES, abs=5e-5)
        assert abs(move["yaw"]) <= 180
        visible = dict(opponent, yaw=move["yaw"], item=move["item"], blocking=move["shield"])
        # Check the conversion back to Minecraft axes independently, including north/south strafes.
        assert entity_cues(sim.cache, visible, bot.position)[:2] == pytest.approx(opponent["cues"][:2], abs=1e-4)
        assert move["swing"] == bool(p.swung[0])
        assert not (move["shield"] and move["swing"])
        if p.crit[0]:
            seen.add("crit")
            assert previous["cues"][0] > 0, "the robot must see the jump before the critical swing"
        if p.heavy[0]:
            seen.add("axe")
            assert previous["cues"][2] == 1, "the robot must see the axe before its heavy swing"
            assert move["item"] == "minecraft:iron_axe"
        if move["shield"]:
            seen.add("shield")
        if abs(st["pos"][2]) > 0.1:
            seen.add("strafe")
        if np.dot(st["vel"], sim._spar_direction(bot, st)[0].numpy()) < -0.1:
            seen.add("backoff")
        previous = opponent
    assert hurt, f"{habit} must land aimed swings"
    if habit in ("crit", "axe", "shield"):
        assert habit in seen
    if habit == "sprint":
        assert "backoff" in seen
        assert any(h[2]["shove"] > 1.5 for h in hurt)
    if habit == "strafe":
        assert "strafe" in seen


def test_spar_random_habit_validation_stop_and_remove():
    from gameborn.pvp import HABITS
    sim, bot, entity, _ = spar_fixture(None)
    sim._spar_step(1, bot, entity)
    assert sim.spars[1]["state"]["players"].habit.item() in range(len(HABITS))
    before = sim.spars[1]
    for bad in (dict(habit="unknown"), dict(skill=float("nan"))):
        assert sim.handle(dict(op="spar", id=1, target="partner", **bad))["op"] == "error"
        assert sim.spars[1] is before
    assert sim.handle(dict(op="spar", id=1, target=None))["op"] == "ok"
    assert not sim.spars and not sim.orders
    sim.handle(dict(op="spar", id=1, target="partner"))
    sim.handle(dict(op="remove", id=1))
    assert not sim.spars


def test_spar_cannot_hit_while_looking_away():
    import math
    sim, bot, entity, hurt = spar_fixture("plain")
    sim._spar_step(1, bot, entity)
    p = sim.spars[1]["state"]["players"]
    p.yaw += math.pi
    p.aim_rate.zero_()
    hurt.clear()
    for _ in range(10):
        opponent, move = sim._spar_step(1, bot, entity)
        assert opponent["cues"][1] < 0
        assert not move["swing"]
    assert not hurt


@pytest.mark.parametrize("facing,blocked", [(True, True), (False, False)])
def test_spar_shield_stops_frontal_robot_damage_and_knockback(v2_policy, monkeypatch, facing, blocked):
    import math
    from gameborn.pvp import SHIELD_UP_S
    sim = spawn_v2(v2_policy)
    sim.handle(dict(op="tick"))
    sim.handle(dict(op="spar", id=1, target="partner", habit="shield", skill=1))
    entity = dict(uuid="partner", pos=[1.5, 64, 0.5], width=0.6, height=1.8)
    bot = sim.robots[1]
    sim._spar_step(1, bot, entity)
    st = sim.spars[1]["state"]
    p = st["players"]
    d = sim._spar_direction(bot, st)
    p.yaw[:] = torch.atan2(d[:, 1], d[:, 0]) + (0 if facing else math.pi)
    p.aim_rate.zero_()
    p.shield_t[:] = SHIELD_UP_S
    st["cd"].zero_()
    tick = bot.tick

    def blade_hit(*args):
        result = tick(*args)
        result["hits"] = [dict(target="partner", damage=6, knockback=[3, 0])]
        return result
    monkeypatch.setattr(bot, "tick", blade_hit)
    out = sim.handle(dict(op="tick", entities=[entity]))
    assert out["op"] == "poses", out
    assert (not out["hits"]) == blocked
    if blocked:
        assert np.linalg.norm(st["vel"]) < 1  # no 3 m/s impulse through the shield


def test_v3_player_cues_and_spar_moves_round_trip_over_socket(v2_policy):
    import socketserver
    sim = Sim(arena=v2_policy, data=D)
    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as srv:
        srv.sim = sim
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with socket.create_connection(srv.server_address, timeout=20) as sock, sock.makefile("rwb") as wire:
                def call(msg):
                    wire.write(json.dumps(msg).encode() + b"\n")
                    wire.flush()
                    result = json.loads(wire.readline())
                    assert result["op"] != "error", result
                    return result
                assert call(dict(op="hello", version=3))["version"] == 3
                for need in call(dict(op="spawn", id=1, pos=[0.5, 64, 0.5]))["need"]:
                    call(game_blocks(need))
                call(dict(op="tick"))
                entity = dict(uuid="partner", pos=[2, 64, 0.5], vel=[0, 0, 0], width=0.6, height=1.8,
                              yaw=90, on_ground=True, item="minecraft:iron_axe", blocking=True, sprinting=False)
                call(dict(op="fight", id=1, target="partner"))
                before = sim.robots[1].position
                call(dict(op="tick", entities=[entity]))
                assert sim.robots[1].fighter.target["cues"] == entity_cues(sim.cache, entity, before)
                assert sim.robots[1].fighter.target["cues"] == pytest.approx([0, 1, 1, 1], abs=0.01)
                call(dict(op="spar", id=1, target="partner", skill=1, habit="crit"))
                moves = [call(dict(op="tick", entities=[entity]))["moves"][0] for _ in range(12)]
                assert any(m["pos"][1] > 64.1 for m in moves)
                assert all(set(m) == {"uuid", "pos", "yaw", "item", "shield", "swing"} for m in moves)
                assert all(m["item"] == "minecraft:iron_sword" for m in moves)
        finally:
            srv.shutdown()
