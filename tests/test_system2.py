"""Unit tests for Phase 5 reactive System-2 planner (CPU latency, option mapping, masking, zero state writes)."""
import inspect
import torch
from gameborn import system2 as S2
from gameborn.commands import Mode


def test_system2_options_and_mask():
    for i in range(S2.N_OPTIONS):
        spec = S2.option_to_spec(i)
        if i == 0:
            assert spec is None
        else:
            assert spec is not None and isinstance(spec.mode, Mode)


def test_system2_planner_forward_and_speed():
    net = S2.System2Planner()
    h = net.init_state(4, "cpu")
    x = torch.randn(4, S2.S2_OBS_DIM)
    mask = torch.ones(4, S2.N_OPTIONS, dtype=torch.bool)
    mask[:, 12] = False
    logits, val, nh = net(x, h, mask=mask)
    assert logits.shape == (4, S2.N_OPTIONS) and val.shape == (4,) and nh.shape == h.shape
    assert (logits[:, 12] < -1e8).all()
    a, _, _ = net.act(x, h, mask=mask, deterministic=True)
    assert (a != 12).all()
    b = S2.benchmark_system2(iters=200)
    print("S2_BENCH", b)
    assert b["p95_ms"] < 2.0, f"System 2 too slow: {b}"


def test_system2_no_physics_cheats():
    src = inspect.getsource(S2)
    for bad in ("xfrc_applied", "qfrc_applied", "mjEQ_WELD", "mjEQ_CONNECT"):
        assert bad not in src
