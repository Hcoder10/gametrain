"""Tests for the whole-body controller helpers and the task experts (gameborn/wbc.py, gameborn/experts.py)."""
import numpy as np
import pytest
import torch

from gameborn import safety as sf
from gameborn import wbc as W


def test_feasible_never_saturates_the_filter():
    cfg = sf.SafetyConfig()
    g = torch.Generator().manual_seed(0)
    f = sf.SafeActionFilter(cfg, 512, 29, 12, "cpu")
    prio = torch.zeros(29, dtype=torch.bool)
    prio[W.WBC_JOINTS] = True
    for i in range(50):
        raw = torch.randn(512, 29, generator=g) * (5.0 if i % 2 else 0.5)
        for p in (None, prio):
            body = W.feasible(raw, f.body, p, cfg=cfg)
            req = cfg.alpha * (body - f.body)
            assert req.abs().max() <= cfg.joint_rate + 1e-6
            assert req.square().mean(1).sqrt().max() <= cfg.rms_rate + 1e-6
        before = f.body.clone()
        out, _ = f(torch.cat([body, torch.zeros(512, 12)], 1))
        # the filter applies exactly the feasible request (no clipping/scaling happened)
        assert torch.allclose(out, before + cfg.alpha * (body - before), atol=1e-5)


def test_feasible_shares_the_rate_budget():
    applied = torch.zeros(1, 29)
    prio = torch.zeros(29, dtype=torch.bool)
    prio[W.WBC_JOINTS] = True
    cfg = sf.SafetyConfig()
    cap2 = (cfg.rms_rate * W.MARGIN / cfg.alpha) ** 2 * 29
    raw = torch.zeros(1, 29)
    raw[0, W.WBC_JOINTS] = 0.38  # legs alone ask for more than the whole budget
    raw[0, W.UPPER[1:4]] = 0.38  # and the arm swings
    b = W.feasible(raw, applied, prio, cfg=cfg)
    assert b[0, ~prio].square().sum() >= 0.3 * cap2 * 0.999 or torch.allclose(b[0, ~prio], raw[0, ~prio])
    raw[0, W.UPPER] = 0.0         # arms idle: legs may use the whole budget
    b = W.feasible(raw, applied, prio, cfg=cfg)
    assert abs(float(b.square().sum()) - cap2) < 1e-4


def test_torch_fk_matches_mujoco():
    mujoco = pytest.importorskip("mujoco")
    from gameborn import real_scene as rs
    from gameborn import revo2
    from gameborn.experts import TorchFK
    r = revo2.build_g1_revo2(add=(rs.workshop(),))
    m, d = r.model, mujoco.MjData(r.model)
    fk = TorchFK(r, "cpu")
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = r.default_q + rng.normal(0, 0.4, 29)
        d.qpos[:] = r.init_qpos
        d.qpos[0:3] = 0
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[r.qadr] = q
        mujoco.mj_forward(m, d)
        for side in (0, 1):
            p, R = fk.fk(torch.tensor(q, dtype=torch.float32)[None], side)
            s = int(r.grasp_site[side])
            assert np.abs(p[0].numpy() - d.site_xpos[s]).max() < 1e-5
            assert np.abs(R[0].numpy() - d.site_xmat[s].reshape(3, 3)).max() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")
def test_teacher_acts_through_the_env_only():
    import os
    from gameborn.experts import DEFAULT_WALKER, make_teacher
    from gameborn.real_env import T_CHOP, T_DOOR, RealSystem1Env
    path = os.environ.get("GAMEBORN_WBC", DEFAULT_WALKER)
    if not os.path.exists(path):
        pytest.skip(f"no WBC checkpoint at {path}")
    try:
        base = torch.load(path, map_location="cpu", weights_only=False).get("walker_base")
    except Exception as ex:  # unreadable checkpoint
        pytest.skip(f"cannot read {path}: {ex}")
    if base is not None and not os.path.exists(base):
        pytest.skip(f"walker base checkpoint {base} missing")
    env = RealSystem1Env(8, seed=0, tasks=(T_DOOR, T_CHOP))
    assert env.robot.model.neq == 0
    t = make_teacher(env, ("door", "chop"), path)
    env.reset_all()
    q_before = env.qpos.clone()
    a = t.act(env)
    assert a.shape == (8, 41) and torch.isfinite(a).all()
    assert torch.equal(env.qpos, q_before)  # acting reads the state, never writes it
    h, p, r, done, to = env.step(a)
    t.reset(done)
    assert torch.isfinite(h).all()
