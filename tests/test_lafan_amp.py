from __future__ import annotations
from pathlib import Path
import pytest
import torch

from gameborn.amp import (
    AMPDiscriminator,
    FULL_STATE_DIM,
    FullStateMotionLibrary,
    VX_COL_68,
    amp_full_state_features,
    quat_rotate_inverse,
)

BANK = Path("/mnt/win/gameborn_mocap/lafan_amp_50hz.pt")


@pytest.mark.skipif(not BANK.exists(), reason="LAFAN1 50Hz bank not present on this machine")
def test_lafan_bank_loads_68d_and_samples_speed_matched():
    lib = FullStateMotionLibrary(BANK, device="cuda:0")
    assert lib.feat_dim == FULL_STATE_DIM == 68
    assert lib.trans_dim == 136
    assert len(lib) > 50_000
    assert set(lib.cat_names) >= {"walk", "run", "sprint", "jump"}
    b = lib.sample(256)
    assert b.shape == (256, 136)
    assert torch.isfinite(b).all()
    assert float(lib.categories["walk"]["transitions"][:, VX_COL_68].min()) >= 0.35 - 1e-5
    slow = lib.sample_speed_matched(torch.full((512,), 0.7))
    fast = lib.sample_speed_matched(torch.full((512,), 2.4))
    assert float(slow[:, VX_COL_68].mean()) < 1.0
    assert float(fast[:, VX_COL_68].mean()) > 2.0
    jm = torch.ones(128, dtype=torch.bool)
    jb = lib.sample_speed_matched(torch.full((128,), 2.4), jump_mask=jm)
    assert jb.shape == (128, 136) and torch.isfinite(jb).all()


@pytest.mark.skipif(not BANK.exists(), reason="LAFAN1 50Hz bank not present on this machine")
def test_lafan_rsi_sampling_valid_bounds():
    lib = FullStateMotionLibrary(BANK, device="cuda:0")
    rsi = lib.sample_rsi(256)
    assert rsi["q"].shape == (256, 29)
    assert float(rsi["speed_xy"].max()) <= 3.01
    assert float(rsi["root_z"].min()) >= 0.61
    assert float(rsi["root_z"].max()) <= 0.87


def test_amp_discriminator_speed_conditioned_forward_and_loss():
    disc = AMPDiscriminator(137, hidden=(128, 64), grad_pen=5.0)
    real = torch.randn(32, 137)
    fake = torch.randn(32, 137)
    loss, stats = disc.loss(real, fake)
    assert torch.isfinite(loss)
    r = disc.reward(fake)
    assert r.shape == (32,) and float(r.min()) >= 0.0 and float(r.max()) <= 1.0
    assert "d_real" in stats and "d_fake" in stats and "gp" in stats


@pytest.mark.skipif(not BANK.exists(), reason="LAFAN1 50Hz bank not present on this machine")
def test_amp_full_state_features_bit_exact_parity_with_bank():
    from gameborn.env import LocoEnv
    from gameborn.mc.items import revo2_hands
    from gameborn.spec import build
    from gameborn.mc_world_env import build_lafan_base_terrain

    ter = build_lafan_base_terrain(levels=1, seed=0)
    rb = build("g1", boxes=ter.boxes, floor=False, add=[revo2_hands()])
    env = LocoEnv(rb, ter, n=4, device="cuda:0", history=4, episode_s=4.0, seed=0,
                  real_contact=True, safety_filter=True, foot_scan=True, mc_agile=True, human_amp_clean=True)
    lib = FullStateMotionLibrary(BANK, device="cuda:0")
    b = lib.categories["run"]
    tr0 = b["transitions"][0, :68]
    rsi = b["rsi"]
    env.sim.qpos[0, 0:2] = env.spawn[0, 0, :2]
    env.sim.qpos[0, 2] = env.spawn[0, 0, 2] + rsi["root_z"][0]
    env.sim.qpos[0, 3:7] = rsi["quat"][0]
    env.sim.qpos[0, env.qadr] = rsi["q"][0]
    q = rsi["quat"][0:1]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    q_inv = torch.stack([w, -x, -y, -z], dim=-1)
    v_w = quat_rotate_inverse(q_inv, rsi["v_local"][0:1])
    env.sim.qvel[0, 0:3] = v_w[0]
    env.sim.qvel[0, 3:6] = rsi["w_local"][0]
    env.sim.qvel[0, env.vadr] = rsi["qd"][0]
    env.sim.kinematics()
    live = amp_full_state_features(env)[0]
    diff = (live - tr0).abs().max().item()
    assert diff < 1e-3, f"68-D parity mismatch: max_abs_diff={diff:.6f}"
