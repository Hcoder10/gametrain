"""Opt-in turning / smoothness command mode of gameborn.env.LocoEnv (CPU, no simulator: the sampler and the facing
update are exercised on a bare LocoEnv carrying only the attributes they use)."""
import math

import torch

from gameborn.env import LocoEnv


def bare(n=4000, turn_cmds=0.0, max_speed=1.5):
    e = LocoEnv.__new__(LocoEnv)
    e.n, e.dev, e.dt, e.max_speed = n, torch.device("cpu"), 0.02, max_speed
    e.gen = torch.Generator().manual_seed(0)
    z = lambda *s: torch.zeros(*s)
    e.vel_w, e.facing, e.speed = z(n, 2), z(n), z(n)
    e.turn_cmds, e.turn_max = turn_cmds, 2.0
    e.turn_ep = torch.zeros(n, dtype=torch.bool)
    e.yaw_rate, e.jump_rate = z(n), z(n)
    e.turn_delay = 0.0
    e.turn_wait = torch.zeros(n, dtype=torch.long)
    e.turn_jump = torch.zeros(n, dtype=torch.bool)
    return e


def test_default_sampler_unchanged():
    """turn_cmds=0: same draws as the original sampler (speeds >= 0.3 or 0, spawn yaw within 0.5 of the facing)."""
    e = bare()
    ids = torch.arange(e.n)
    e._sample_commands(ids)
    assert not e.turn_ep.any() and (e.yaw_rate == 0).all() and (e.jump_rate == 0).all()
    moving = e.speed > 0
    assert (e.speed[moving] >= 0.15 - 1e-6).all()  # sideways draws are halved: 0.3 * 0.5
    d = e._spawn_yaw(ids) - e.facing
    assert d.abs().max() <= 0.5 + 1e-6
    # the update hook is not called with turn_cmds == 0; the facing never moves
    assert e.turn_cmds == 0


def test_turn_mode_mix():
    e = bare(turn_cmds=0.6)
    ids = torch.arange(e.n)
    e._sample_commands(ids)
    t = e.turn_ep
    assert 0.5 < t.float().mean() < 0.7
    piv = t & (e.speed == 0)
    slow = t & (e.speed > 0) & (e.speed <= 0.4)
    assert piv.float().mean() > 0.15 and slow.float().mean() > 0.12
    assert (e.speed[slow] >= 0.1 - 1e-6).all()
    rot = e.yaw_rate != 0
    assert (rot <= t).all() and rot.float().mean() > 0.2
    assert e.yaw_rate.abs().max() <= 2.0 and (e.yaw_rate > 0).any() and (e.yaw_rate < 0).any()
    assert (e.speed[rot] <= 0.8 + 1e-6).all()
    assert ((e.jump_rate > 0) <= (t & ~rot)).all() and (e.jump_rate > 0).any()
    # spawn yaw: far from the facing target in a large share of the turning episodes
    y = e._spawn_yaw(ids) - e.facing
    d = torch.atan2(torch.sin(y), torch.cos(y)).abs()
    assert (d[t] > 1.0).float().mean() > 0.3
    assert d[~t].max() <= 0.5 + 1e-6


def test_turn_update_rotates_facing_and_velocity():
    e = bare(n=3, turn_cmds=1.0)
    e.facing[:] = torch.tensor([0.0, 1.0, 3.1])
    e.vel_w[:] = torch.tensor([[0.3, 0.0], [0.0, 0.0], [0.0, 0.2]])
    e.yaw_rate[:] = torch.tensor([1.0, -2.0, 1.0])
    for _ in range(50):  # 1 s
        e._turn_update()
    want = torch.tensor([1.0, -1.0, 4.1])
    err = torch.atan2(torch.sin(e.facing - want), torch.cos(e.facing - want)).abs()
    assert err.max() < 1e-4
    assert e.facing.abs().max() <= math.pi + 1e-6
    assert torch.allclose(e.vel_w[0], torch.tensor([0.3 * math.cos(1.0), 0.3 * math.sin(1.0)]), atol=1e-4)
    assert torch.allclose(e.vel_w.norm(dim=1), torch.tensor([0.3, 0.0, 0.2]), atol=1e-5)


def test_jumps():
    e = bare(n=2000, turn_cmds=1.0)
    e.jump_rate[:] = 0.3
    f0 = e.facing.clone()
    for _ in range(50):
        e._turn_update()
    moved = (e.facing - f0).abs() > 1e-6
    assert 0.15 < moved.float().mean() < 0.4  # 1 - exp(-0.3) = 0.26


def test_upper_hold_overrides_only_held_joints():
    e = bare(n=3)
    idx = torch.tensor([12, 15, 22])
    e.upper_hold = dict(idx=idx, a=torch.zeros(3), b=torch.ones(3), ff=False)
    e.hold_target = torch.tensor([[0.1, 0.2, 0.3]]).repeat(3, 1)
    act = torch.randn(3, 29)
    out = e._hold_upper(act)
    keep = torch.ones(29, dtype=torch.bool)
    keep[idx] = False
    assert torch.equal(out[:, keep], act[:, keep])
    assert torch.allclose(out[:, idx], e.hold_target)
    assert not torch.equal(act[:, idx], out[:, idx])  # the raw action itself is not modified


def test_turn_delay_pauses_then_jumps():
    e = bare(n=2000, turn_cmds=1.0)
    e.turn_delay = 1.0
    ids = torch.arange(e.n)
    e._sample_commands(ids)
    waiting = e.turn_wait > 0
    assert waiting.all() and (e.speed[waiting] == 0).all()
    jumpers = e.turn_jump.clone()
    f0 = e.facing.clone()
    e._turn_update()
    assert torch.allclose(e.facing, f0)  # nothing moves during the pause
    for _ in range(200):
        e._turn_update()
    moved = (torch.atan2(torch.sin(e.facing - f0), torch.cos(e.facing - f0)).abs() > 0.4)
    assert moved[jumpers].float().mean() > 0.9
