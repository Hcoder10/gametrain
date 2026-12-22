"""The windowed act_rms budget of SafeActionFilter: every rolling W-step window keeps act_rms <= rms_rate."""
import torch

from gameborn.safety import SafeActionFilter, SafetyConfig


def _run(cfg, steps=600, n=64, nu=29, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = SafeActionFilter(cfg, n, nu, 12, "cpu")
    prev = f.body.clone()
    ms = []
    for t in range(steps):
        # adversarial policy: bursts of large random jumps, then gait-like sinusoids
        if (t // 37) % 2 == 0:
            raw = 3.0 * torch.randn(n, nu + 12, generator=g)
        else:
            raw = torch.cat([torch.sin(torch.tensor(t * 0.3)) * torch.ones(n, nu), torch.zeros(n, 12)], 1)
        body, _ = f(raw)
        ms.append((body - prev).square().mean(1))
        prev = body.clone()
        if t == 300:
            f.reset(torch.arange(0, n, 2))  # resets mid-episode must not break the bound
            prev[0::2] = f.body[0::2]
            ms[-1][0::2] = 0.0
    return torch.stack(ms)  # (steps, n)


def test_default_is_per_step():
    cfg = SafetyConfig(alpha=1.0)
    ms = _run(cfg)
    assert ms.sqrt().max() <= cfg.rms_rate + 1e-5


def test_window_bounds_every_window_and_episode():
    cfg = SafetyConfig(alpha=1.0, rms_rate=0.08, joint_rate=0.8, window=25, burst_rms=0.25)
    ms = _run(cfg)
    W = cfg.window
    win = ms.unfold(0, W, 1).mean(-1)                   # (steps-W+1, n): every rolling window
    # worlds never reset: every window; reset worlds (even): windows entirely before or after the reset (new episode)
    assert win[:, 1::2].max().sqrt() <= cfg.rms_rate + 1e-5
    assert win[:300 - W + 1, 0::2].max().sqrt() <= cfg.rms_rate + 1e-5
    assert win[301:, 0::2].max().sqrt() <= cfg.rms_rate + 1e-5
    assert ms[:, 1::2].mean(0).sqrt().max() <= cfg.rms_rate + 1e-5  # 600 = 24 * 25 steps: episode act_rms <= rms_rate
    assert ms.sqrt().max() <= cfg.burst_rms + 1e-5
    assert ms.sqrt().max() > cfg.rms_rate                 # bursts above the per-step cap do happen
