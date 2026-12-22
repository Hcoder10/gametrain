"""Unit tests for Flow-Matching Motion Prior (FMP) and Multi-Critic ActorCritic."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from gameborn.fmp import (
    FMP_DIM,
    FMP_WINDOW,
    FlowMatchingPrior,
    body_part_feature_mask,
    canonicalize_window,
    clip_to_fmp_frames,
    load_fmp,
    save_fmp,
)
from gameborn.models import ActorCritic
from gameborn.spec import build


def test_canonicalize_invariance_xy_and_yaw():
    """Canonicalized 59-dim window must be exact-invariant to global horizontal translation and yaw rotation."""
    torch.manual_seed(0)
    B, H = 4, FMP_WINDOW
    pos = torch.randn(B, H, 3)
    pos[:, :, 2] = 0.78 + 0.05 * torch.randn(B, H)
    # Random yaw+small tilt quaternions
    quat = torch.randn(B, H, 4)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    q = torch.randn(B, H, 29) * 0.3
    keys = pos[:, :, None, :] + torch.randn(B, H, 5, 3) * 0.2
    lin = torch.randn(B, H, 3)
    ang = torch.randn(B, H, 3)

    w0 = canonicalize_window(pos, quat, q, keys, lin, ang)
    assert w0.shape == (B, H, FMP_DIM)

    # Apply arbitrary XY shift and Z-axis yaw rotation d_yaw to the entire world
    shift = torch.tensor([12.3, -7.8, 0.0])
    d_yaw = 1.37
    c, s = math.cos(d_yaw), math.sin(d_yaw)
    Rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    qz = torch.tensor([math.cos(d_yaw / 2), 0.0, 0.0, math.sin(d_yaw / 2)])

    def qmul(a, b):
        aw, ax, ay, az = a.unbind(-1)
        bw, bx, by, bz = b.unbind(-1)
        return torch.stack([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ], dim=-1)

    pos2 = pos @ Rz.T + shift
    quat2 = qmul(qz.expand_as(quat), quat)
    keys2 = keys @ Rz.T + shift
    lin2 = lin @ Rz.T
    ang2 = ang @ Rz.T

    w1 = canonicalize_window(pos2, quat2, q, keys2, lin2, ang2)
    assert torch.allclose(w0, w1, atol=1e-4), f"max diff {(w0 - w1).abs().max().item()}"


def test_fmp_prior_forward_project_sample_and_save_load(tmp_path: Path):
    """~0.7M FlowMatchingPrior forward, L1 FM loss, SDEdit projection, sampling, and roundtrip checkpoint."""
    prior = FlowMatchingPrior(window=FMP_WINDOW, feat_dim=FMP_DIM, cond_dim=7, dim=128, blocks=2, heads=4, ffn=512)
    n_params = sum(p.numel() for p in prior.parameters())
    assert 500_000 <= n_params <= 1_000_000, f"unexpected param count {n_params}"

    x = torch.randn(16, FMP_WINDOW, FMP_DIM)
    c = torch.randn(16, 7)
    prior.fit_normalizers(x, c)
    xn = prior.normalize(x)
    cn = prior.norm_cond(c)

    loss = prior.fm_loss(xn, cn)
    assert torch.isfinite(loss) and loss.item() > 0

    eps = torch.randn_like(xn)
    proj = prior.project(xn, eps, cn, tau_s=0.6, steps=4)
    assert proj.shape == xn.shape and torch.isfinite(proj).all()

    gen = prior.sample(4, c[:4], steps=5)
    assert gen.shape == (4, FMP_WINDOW, FMP_DIM) and torch.isfinite(gen).all()

    ckpt = tmp_path / "fmp.pt"
    save_fmp(ckpt, prior, meta={"test": True})
    loaded, meta = load_fmp(ckpt, device="cpu")
    assert meta["test"] is True
    proj2 = loaded.project(xn, eps, cn, tau_s=0.6, steps=4)
    assert torch.allclose(proj, proj2, atol=1e-6)


def test_body_part_masks_are_disjoint_on_limbs():
    m_full = body_part_feature_mask("full")
    m_up = body_part_feature_mask("upper")
    m_lo = body_part_feature_mask("lower")
    assert m_full.sum().item() == FMP_DIM
    # Lower joints [9..20] are off in upper mask and on in lower mask
    assert m_up[9:21].sum().item() == 0 and m_lo[9:21].sum().item() == 12
    # Upper joints [21..37] are on in upper mask and off in lower mask
    assert m_up[21:38].sum().item() == 17 and m_lo[21:38].sum().item() == 0
    # Feet [38..43] vs torso+palms [44..52]
    assert m_up[38:44].sum().item() == 0 and m_lo[38:44].sum().item() == 6
    assert m_up[44:53].sum().item() == 9 and m_lo[44:53].sum().item() == 0


def test_multi_critic_warmstart_from_single_critic():
    """Multi-critic ActorCritic must warm-start cleanly from a 1-critic checkpoint."""
    ac1 = ActorCritic(obs_dim=99, priv_dim=110, action_dim=29, history=4, actor="looped_moe", dim=64, loops=2, experts=4)
    ac2 = ActorCritic(obs_dim=99, priv_dim=110, action_dim=29, history=4, actor="looped_moe", dim=64, loops=2, experts=4, multi_critic=True)
    missing, unexpected = ac2.load_state_dict(ac1.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith("style_critic.") for k in missing)
    priv = torch.randn(8, 110)
    assert ac2.value(priv).shape == (8,)
    assert ac2.style_value(priv).shape == (8,)


def test_clip_to_fmp_frames_real_motion_bank():
    sample = Path("data/amp_motions/slash/forehand_slash.npz")
    if not sample.exists():
        return
    robot = build("g1")
    clip = clip_to_fmp_frames(sample, robot)
    assert clip["q"].shape[1] == 29
    assert clip["key_pos"].shape[1:] == (5, 3)
    assert len(clip["q"]) >= FMP_WINDOW
