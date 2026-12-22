"""Phase-4 stair walker (stair agent): the opt-in LocoEnv foot scan / random-rise flags are off by default, the foot scan
reads the ground relative to the sole, and climb_skill.StairWalker is a WalkerWBC-style drop-in whose arms are always
the caller's (GPU smoke skipped without CUDA)."""
import inspect
import math

import pytest
import torch

from gameborn import climb_skill as C
from gameborn.env import FOOT_SCAN_DIM, FOOT_SCAN_X, LocoEnv, foot_scan_obs


def test_stair_flags_default_off():
    sig = inspect.signature(LocoEnv.__init__)
    assert sig.parameters["foot_scan"].default is False and sig.parameters["climb_rand"].default == 0.0
    assert LocoEnv.foot_scan is False and LocoEnv.climb_rand == 0.0 and LocoEnv.EXTRA_OBS == 0
    src = open("scripts/train.py").read()
    assert 'p.add_argument("--foot-scan", action="store_true"' in src
    assert 'p.add_argument("--climb-rand", type=float, default=0.0' in src
    assert "if self.climb_rand > 0:" in inspect.getsource(LocoEnv._promote)
    assert "if self.foot_scan:" in inspect.getsource(LocoEnv._extra_obs)
    for k in ("air_time_w", "gait_clock", "stair_cmds", "overspeed_w", "stop_w"):
        assert sig.parameters[k].default == 0.0 and getattr(LocoEnv, k) == 0.0
    for f in ("--stair-cmds", "--overspeed-w", "--stop-w", "--air-time-w", "--gait-clock"):
        assert f'p.add_argument("{f}", type=float, default=0.0' in src


def test_foot_scan_reads_ground_relative_to_sole():
    z0 = 0.03
    step_x, rise = 0.12, 0.18                     # a riser 12 cm ahead of the left foot site (heading +x)
    ground = lambda x, y: torch.where(x >= step_x, torch.full_like(x, rise), torch.zeros_like(x))
    foot = torch.tensor([[[0.0, 0.1, z0], [-0.3, -0.1, z0 + 0.05]]])      # left planted, right 5 cm up
    fs = foot_scan_obs(foot, torch.zeros(1), ground, z0).reshape(2, -1)
    assert fs.shape == (2, len(FOOT_SCAN_X)) and FOOT_SCAN_DIM == 2 * len(FOOT_SCAN_X)
    for k, d in enumerate(FOOT_SCAN_X):
        assert math.isclose(float(fs[0, k]), rise if d >= step_x else 0.0, abs_tol=1e-6)
        assert math.isclose(float(fs[1, k]), (rise if d - 0.3 >= step_x else 0.0) - 0.05, abs_tol=1e-6)
    # turned 90 deg left: the scan runs along +y, so the riser along +x is never seen
    fs90 = foot_scan_obs(foot, torch.full((1,), math.pi / 2), ground, z0).reshape(2, -1)
    assert torch.allclose(fs90[0], torch.zeros_like(fs90[0]), atol=1e-6)


def _fake_stair_ckpt(path):
    from gameborn.env import obs_dims
    from gameborn.models import ActorCritic
    from gameborn.runner import actor_kwargs
    a = dict(actor="mlp", hidden="64,64", history=2, foot_scan=True)
    o, p = obs_dims(29)
    ac = ActorCritic(o + FOOT_SCAN_DIM, p + FOOT_SCAN_DIM, 29, 2, actor="mlp", **actor_kwargs(a, 29))
    torch.save({"model": ac.state_dict(), "args": a, "iter": 0}, path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stair_walker_drop_in(tmp_path):
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.wbc import UPPER
    ck = str(tmp_path / "stair.pt")
    _fake_stair_ckpt(ck)
    assert C.is_stair_walker(ck)
    env = GeneralSystem1Env(2, seed=5, split="train", scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=5)
    assert env.robot.model.neq == 0
    w = C.StairWalker(env, ck)
    m = torch.ones(2, dtype=torch.bool, device=env.dev)
    w.reset(m)
    up = torch.full((2, len(UPPER)), 0.1, device=env.dev)
    hand = -torch.ones(2, 12, device=env.dev)
    for _ in range(3):
        q0 = env.qpos.clone()
        a = w.act(torch.zeros(2, 2, device=env.dev), torch.zeros(2, device=env.dev), up, hand)
        assert torch.equal(q0, env.qpos) and a.shape == (2, 41) and torch.isfinite(a).all()
        assert torch.equal(a[:, torch.tensor(UPPER, device=env.dev)], up)        # arms: always the caller's
        env.step(a)
    # the teacher picks the stair walker from the checkpoint and stays read-only
    env.set_command(m, CommandSpec.climb("stair", 1))
    t = C.ClimbTeacher(env, ckpt=ck)
    assert t.stair and isinstance(t.walker, C.StairWalker)
    t.reset(m)
    t.sync_from_obs(env, m)
    for _ in range(3):
        q0 = env.qpos.clone()
        a = t.act(env)
        assert torch.equal(q0, env.qpos) and a.shape == (2, 41) and torch.isfinite(a).all()
        env.step(a)


def test_climb_cfg_from_env(monkeypatch):
    monkeypatch.setattr(C, "STAIR_CFG", {"v_slow": "0.2"})
    monkeypatch.setenv("GAMEBORN_CLIMB_CFG", "pd_k=1.0,slow_d=0.5")
    c = C.climb_cfg_from_env(True)
    assert c.v_slow == 0.2 and c.pd_k == 1.0 and c.slow_d == 0.5
    c0 = C.climb_cfg_from_env(False)
    assert c0.v_slow == C.ClimbCfg().v_slow and c0.pd_k == 1.0
    monkeypatch.delenv("GAMEBORN_CLIMB_CFG")
    assert C.climb_cfg_from_env(False) == C.ClimbCfg()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_dispatcher_uses_stair_walker_via_env(tmp_path, monkeypatch):
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.general_experts import GeneralTeacher
    ck = str(tmp_path / "stair.pt")
    _fake_stair_ckpt(ck)
    monkeypatch.setenv("GAMEBORN_WALKER_STAIR", ck)
    env = GeneralSystem1Env(2, seed=5, split="train", scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=5)
    t = GeneralTeacher(env, flank=False)
    assert t.climb_ext is not None and t.climb_ext.stair and isinstance(t.climb_ext.walker, C.StairWalker)
    monkeypatch.delenv("GAMEBORN_WALKER_STAIR")
    assert not C.ClimbTeacher(env).stair            # unset: the default walker (walker_v2), unchanged
