"""Players' habits (pvp.py): each habit gives its cue before it acts, and the cues reach the robot's observation."""
import math

import torch

from gameborn.pvp import AXE, H, JUMP_V, GRAVITY, Players, SHIELD_UP_S, SWORD


def run(habit, steps=400, dist=1.6, seed=0):
    g = torch.Generator().manual_seed(seed)
    rand = lambda k: torch.rand(k, generator=g)
    p = Players(64, "cpu")
    p.reset(torch.arange(64), torch.full((64,), 1.0), rand, torch.zeros(64))
    p.habit[:] = H[habit]
    d = torch.tensor([[dist, 0.0]]).repeat(64, 1)
    cd = torch.full((64,), 1.0)
    log = []
    for _ in range(steps):
        cue_before = p.cues(d).clone()
        want, swing, hit, dmg, kb, cd = p.step(0.02, d, d.norm(dim=1), torch.full((64,), 2.2), torch.full((64,), 2.0),
                                               torch.full((64,), 1.0), torch.zeros(64, 2), cd + 0.02, torch.full((64,), 1.0),
                                               torch.ones(64, dtype=torch.bool), torch.full((64,), 0.1), rand)
        log.append((cue_before, swing.clone(), hit.clone(), dmg.clone(), p.crit.clone(), p.heavy.clone(), p.shield_t.clone()))
    return p, log


def test_crit_jumper_swings_on_the_way_down():
    p, log = run("crit")
    crits = sum(int(c.sum()) for _, _, _, _, c, _, _ in log)
    assert crits > 0
    for cue, swing, hit, dmg, crit, _, _ in log:
        if crit.any():
            assert (cue[crit, 0] > 0.0).all()  # it was off the ground (the cue was there) when it swung
    assert 0.7 < JUMP_V ** 2 / (2 * GRAVITY) < 1.0  # a jump peaks about 1.25 blocks (0.9 m) up


def test_axe_is_in_hand_before_its_heavy_swing():
    p, log = run("axe")
    heavy = [(cue, h) for cue, _, _, _, _, h, _ in log if h.any()]
    assert heavy
    for cue, h in heavy:
        assert (cue[h, 2] == 1.0).all()  # the axe was visible before the swing
    assert AXE[0] > SWORD[0] and AXE[1] > SWORD[1]


def test_shield_blocks_only_after_raise_and_never_swings_raised():
    p, log = run("shield", dist=1.0)
    assert any(bool((s > 0).any()) for *_, s in log)  # it does raise the shield
    for cue, swing, *_, shield_t in log:
        assert not (swing & (shield_t > 0)).any()  # never swings with it raised
    p2 = Players(1, "cpu")
    p2.shield_t[:] = SHIELD_UP_S
    assert bool(p2.blocks(torch.tensor([[1.0, 0.0]]))[0])  # in front
    assert not bool(p2.blocks(torch.tensor([[-1.0, 0.0]]))[0])  # behind


def test_strafing_across_its_view_makes_it_miss():
    p = Players(1, "cpu")
    p.aim_rate[:] = 3.0
    d = torch.tensor([[1.5, 0.0]])
    p.yaw[:] = 0.0
    errs = []
    for k in range(25):  # the robot circles it at 2.5 rad/s... faster than a slow aim can follow? (3 rad/s: no)
        ang = 4.0 * k * 0.02
        d = torch.tensor([[1.5 * math.cos(ang), 1.5 * math.sin(ang)]])
        p.step(0.02, d, d.norm(dim=1), torch.full((1,), 2.2), torch.full((1,), 2.0), torch.full((1,), 1.0),
               torch.zeros(1, 2), torch.zeros(1), torch.ones(1), torch.ones(1, dtype=torch.bool), torch.full((1,), 1.0),
               lambda k: torch.full((k,), 0.5))
        errs.append(float(p.aim_error(d).abs()[0]))
    assert errs[-1] > math.atan2(0.3, 1.5)  # circling at 4 rad/s outruns a 3 rad/s aim: it is off target
