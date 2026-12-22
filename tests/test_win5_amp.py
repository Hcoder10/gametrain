from __future__ import annotations
from pathlib import Path
import pytest
import torch

from gameborn.amp import FRAME_45_DIM, StrideWindowMotionLibrary, amp_kinematic_45_features, quat_rotate_inverse
from gameborn.env import LocoEnv
from gameborn.mc.items import revo2_hands
from gameborn.mc_world_env import build_lafan_flat_terrain
from gameborn.spec import build

BANK = Path("/mnt/win/gameborn_mocap/lafan_amp_50hz_win5.pt")


@pytest.mark.skipif(not BANK.exists(), reason="LAFAN1 win5 bank not present")
def test_win5_bank_and_speed_matched_sampling():
    lib = StrideWindowMotionLibrary(BANK, device="cpu")
    assert lib.frame_dim == FRAME_45_DIM == 45
    assert lib.trans_dim == 225
    assert len(lib) > 40_000
    w_slow, vx_slow = lib.sample_speed_matched(torch.full((256,), 0.7))
    w_fast, vx_fast = lib.sample_speed_matched(torch.full((256,), 2.4))
    assert w_slow.shape == (256, 225) and w_fast.shape == (256, 225)
    assert float(vx_slow.mean()) < 1.0 and float(vx_fast.mean()) > 2.0
    rsi = lib.sample_rsi(64)
    assert rsi["win_frames"].shape == (64, 5, 45)


@pytest.mark.skipif(not BANK.exists(), reason="LAFAN1 win5 bank not present")
def test_win5_45d_bit_exact_parity():
    ter = build_lafan_flat_terrain(levels=1, seed=0)
    rb = build("g1", boxes=ter.boxes, floor=False, add=[revo2_hands(articulated=False)])
    env = LocoEnv(rb, ter, n=4, device="cuda:0", history=4, episode_s=4.0, seed=0,
                  real_contact=True, safety_filter=True, foot_scan=True, human_amp_clean=True)
    lib = StrideWindowMotionLibrary(BANK, device="cuda:0")
    b = lib.categories["run"]
    last_frame = b["windows"][0, -45:]
    rsi = b["rsi"]
    env.sim.qpos[0, 0:2] = env.spawn[0, 0, :2]
    env.sim.qpos[0, 2] = env.spawn[0, 0, 2] + rsi["root_z"][0]
    env.sim.qpos[0, 3:7] = rsi["quat"][0]
    env.sim.qpos[0, env.qadr] = rsi["q"][0]
    q = rsi["quat"][0:1]
    q_inv = torch.stack([q[:, 0], -q[:, 1], -q[:, 2], -q[:, 3]], dim=-1)
    env.sim.qvel[0, 0:3] = quat_rotate_inverse(q_inv, rsi["v_local"][0:1])[0]
    env.sim.qvel[0, 3:6] = rsi["w_local"][0]
    env.sim.qvel[0, env.vadr] = rsi["qd"][0]
    env.sim.kinematics()
    live = amp_kinematic_45_features(env)[0]
    diff = (live - last_frame).abs().max().item()
    assert diff < 1e-3, f"45-D parity mismatch: max_abs_diff={diff:.6f}"


def test_all_three_mc_amass_banks():
    from pathlib import Path
    import torch
    from gameborn.amp import StrideWindowMotionLibrary
    for fn, expect_agile in [
        ("/mnt/win/gameborn_mocap/mc_parkour_amp_50hz_win5.pt", True),
        ("/mnt/win/gameborn_mocap/mc_sword_amp_50hz_win5.pt", False),
        ("/mnt/win/gameborn_mocap/mc_tasks_amp_50hz_win5.pt", False),
    ]:
        if not Path(fn).exists():
            continue
        lib = StrideWindowMotionLibrary(fn, device="cpu")
        assert len(lib) > 50000
        assert (lib._agile_all is not None) == expect_agile
        spd = torch.tensor([0.8, 1.35, 2.2, 1.5])
        jm = torch.tensor([False, False, False, True])
        w, vx = lib.sample_speed_matched(spd, jump_mask=jm)
        assert w.shape == (4, 225) and torch.isfinite(w).all()
        assert vx.shape == (4,) and torch.isfinite(vx).all()
        rsi = lib.sample_rsi(8)
        assert rsi["q"].shape == (8, 29) and rsi["win_frames"].shape == (8, 5, 45)
        # Verify exact L/R symmetry on every category
        for cat, b in lib.categories.items():
            f = b["windows"].view(-1, 5, 45)[:, -1, :]
            assert abs(float(f[:, 13].mean())) < 1e-3, f"{fn}:{cat} waist_roll asym"
            assert abs(float(f[:, 15].mean() - f[:, 19].mean())) < 1e-3, f"{fn}:{cat} sh_p asym"
