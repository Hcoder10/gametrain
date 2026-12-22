"""Tests for --combat-v3: realistic free_sword masses, hard body separation, telegraphed dodge/riposte, and full-arc follow-through."""
import math
import torch
from gameborn.mc.data import mcdata
from gameborn.mc.items import free_sword, free_sword_inertials, revo2_hands
from gameborn.pvp import Players
from gameborn.spec import build
from gameborn.terrain import build_terrain
from gameborn.arena import ArenaEnv


def test_realistic_free_sword_masses():
    fi = free_sword_inertials(("plastic", "iron", "netherite"))
    assert 0.12 <= fi["plastic"][0] <= 0.25, fi["plastic"]
    assert 0.95 <= fi["iron"][0] <= 1.30, fi["iron"]
    assert 1.10 <= fi["netherite"][0] <= 1.45, fi["netherite"]


def test_telegraphed_sidestep_dodge_causes_whiff_and_recovery():
    pvp = Players(1, torch.device("cpu"), telegraph=True)
    pvp.reset(torch.tensor([0]), torch.tensor([0.8]), lambda k: torch.full((k,), 0.5), torch.tensor([0.0]))
    pvp.habit[:] = 0  # plain swordsman
    opp_cd = torch.tensor([1.0])
    d = torch.tensor([[1.1, 0.0]])  # robot directly ahead at x=+1.1m
    started = False
    whiffed = False
    for step in range(40):
        # Once windup starts, robot sidesteps laterally (+y) out of the locked strike cone!
        if started:
            d = torch.tensor([[1.0, 0.75]])  # > 0.42 rad offline from locked yaw=0!
        dist = d.norm(dim=1)
        _, swing, hit, dmg, _, opp_cd = pvp.step(
            0.02, d, dist, torch.tensor([1.4]), torch.tensor([1.5]), torch.tensor([0.5]),
            torch.zeros(1, 2), opp_cd, torch.tensor([0.8]), torch.tensor([True]), torch.tensor([0.04]),
            lambda k: torch.full((k,), 0.01),
        )
        if pvp.windup_started[0]:
            started = True
        if swing[0]:
            assert not hit[0], "Sidestepping offline during windup must dodge the strike!"
            assert dmg[0].item() == 0.0
            assert pvp.whiff[0]
            assert pvp.recov_t[0].item() > 0.30, "Whiffed opponent must enter riposte recovery window!"
            whiffed = True
            break
    assert started and whiffed


def test_combat_v3_arena_separation_and_step():
    terrain = build_terrain(mcdata(), levels=1, kinds=("flat",), seed=0)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=True), free_sword("iron")))
    env = ArenaEnv(robot, terrain, n=2, device="cpu", history=4, hands=True, swords=True, poise=True,
                   free=True, stage="fight", players=True, slash=True, combat_v3=True,
                   grasp_sword=True, loose_frac=0.0, opponents="robot", randomize=True,
                   sword_tiers=("plastic", "iron", "netherite"))
    env._reset(torch.arange(2))
    # Force opponent right on top of robot to verify hard physical separation (>= 0.78 m)
    env.opp[:] = env.sim.qpos[:, 0:2] + torch.tensor([[0.15, 0.0], [0.0, 0.10]])
    act = torch.zeros(2, env.act_dim)
    act[:, -1] = 2.0  # right Revo2 closed
    obs, _, rew, done, _ = env.step(act)
    dist = (env.opp - env.sim.qpos[:, 0:2]).norm(dim=1)
    assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
    assert (dist >= 0.76).all(), f"Hard separation failed: dist={dist.tolist()}"
    # Verify 3D opponent blade pose is finite
    oh, ot, ph = env.pvp.blade_pose(env.opp, torch.zeros(2))
    assert torch.isfinite(oh).all() and torch.isfinite(ot).all()
