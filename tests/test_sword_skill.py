"""Swordsman skill: command / reward plumbing, dummy-speed knob and the teacher API (needs CUDA)."""
import glob
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def env():
    from gameborn import real_env as RE
    return RE.RealSystem1Env(n=4, device="cuda", tasks=(RE.T_SWORD,), seed=3)


def test_dummy_speed_knob_freezes_and_restores(env):
    from gameborn import sword_skill as SK
    SK.install_dummy_speed(env, 0.0)
    env.reset_all()
    a = torch.zeros(env.n, env.act_dim, device=env.dev)
    for _ in range(25):  # at reset the dummy first walks from its home onto its (random) circle angle, then stops
        env.step(SK.hand_override(a))
    p0 = env.mocap_pos[:, env.dummy_mocap].clone()
    for _ in range(10):
        env.step(SK.hand_override(a))
    moved = (env.mocap_pos[:, env.dummy_mocap] - p0)[:, :2].norm(dim=1)
    assert moved.max() < 1e-4
    SK.install_dummy_speed(env, 1.0)
    for _ in range(10):
        env.step(SK.hand_override(a))
    assert (env.mocap_pos[:, env.dummy_mocap] - p0)[:, :2].norm(dim=1).max() > 0.02
    assert env.robot.model.neq == 0


def test_footwork_command_obs(env):
    from gameborn import sword_skill as SK
    fw = SK.Footwork(env.n, env.dev, v_max=1.2)
    hist, priv = env.reset_all()
    fw.resample(torch.arange(env.n, device=env.dev))
    fw.mode[:] = SK.STRAFE
    fw.v[:] = 1.2
    hist, priv = SK.write_cmd(env, fw, hist, priv, torch.ones(env.n, dtype=torch.bool, device=env.dev))
    c = hist[:, -1, SK.CMD]
    assert c.shape == (env.n, 4)
    # strafe at 1.2 m/s: the commanded relative velocity (x0.5 s) has magnitude ~0.6 m (+ small radial correction)
    assert ((c[:, :2].norm(dim=1) - 0.6).abs() < 0.3).all()
    assert torch.allclose(c[:, 2].square() + c[:, 3].square(), torch.ones(env.n, device=env.dev), atol=1e-4)
    assert torch.equal(env.hist[:, :, SK.CMD], hist[:, :, SK.CMD])


def test_hand_override_keeps_sword_hand_closed():
    from gameborn import sword_skill as SK
    a = SK.hand_override(torch.randn(3, 41))
    assert (a[:, 35:41] == 1.0).all() and (a[:, 29:35] == -1.0).all()


def test_teacher_api(env):
    from gameborn import sword_skill as SK
    wk = "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker.pt"   # make_sword_teacher takes a WALKER checkpoint
    if not os.path.exists(wk):
        pytest.skip("no walker checkpoint")
    env.reset_all()
    teacher = SK.make_sword_teacher(env, wk)
    teacher.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev))
    for _ in range(5):
        act = teacher.act(env)
        assert act.shape == (env.n, 41) and torch.isfinite(act).all()
        assert (act[:, 35:41] == 1.0).all()
        env.step(act)
