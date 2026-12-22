"""Fast CPU tests for the general command-conditioned System 1 (gameborn/general_system1.py), its DAgger trainer pieces
(scripts/distill_general.py) and the System-2 facing executor (gameborn/s1_executor.py). No simulator needed."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from gameborn import general_system1 as G  # noqa: E402

NB = 29


def _layout(scene: bool):
    """Proprio layout shared by the stand-in and GeneralSystem1Env (obs 0:139), + scene tokens (139:198) if scene."""
    sl = dict(ang=(0, 3), grav=(3, 6), jq=(6, 35), jv=(35, 64), last_action=(64, 105), hand_q=(105, 127), touch=(127, 139))
    r = lambda k: list(range(*sl[k]))
    jq, jv, la, hq, tc = 6, 35, 64, 105, 127
    limb = lambda js: [jq + j for j in js] + [jv + j for j in js] + [la + j for j in js]
    og = dict(root=r("ang") + r("grav"), lleg=limb(range(0, 6)), rleg=limb(range(6, 12)), waist=limb(range(12, 15)),
              larm=limb(range(15, 22)), rarm=limb(range(22, 29)),
              lhand=[la + 29 + i for i in range(6)] + [hq + i for i in range(11)] + [tc + i for i in range(6)],
              rhand=[la + 35 + i for i in range(6)] + [hq + 11 + i for i in range(11)] + [tc + 6 + i for i in range(6)])
    if scene:
        og.update(reach=list(range(139, 148)), sword=list(range(148, 157)), fixtures=list(range(157, 185)),
                  mover=list(range(185, 190)), support=list(range(190, 198)))
        cmd = (198, 230)
    else:
        cmd = (139, 171)
    ag = dict(lleg=list(range(0, 6)), rleg=list(range(6, 12)), waist=list(range(12, 15)), larm=list(range(15, 22)),
              rarm=list(range(22, 29)), lhand=list(range(29, 35)), rhand=list(range(35, 41)))
    return og, ag, cmd


def _model(scene=False, dim=32, experts=4, H=2):
    og, ag, cmd = _layout(scene)
    ac = G.build_general_system1(cmd[1], H, og, ag, cmd, dim=dim, heads=4, loops=2, core_layers=2, experts=experts, topk=2)
    ac.amp = False
    return ac


def _cmd(mode, n=1, p0=(1.0, 0.5, 0.0)):
    v = torch.zeros(n, G.CMD_DIM)
    v[:, mode] = 1.0
    v[:, 6:9] = torch.tensor(p0)
    v[:, 14] = 1.0
    v[:, 27] = 1.0
    return v


def _obs(ac, n, cmd, seed=0):
    g = torch.Generator().manual_seed(seed)
    o = torch.randn(n, ac.cfg["history"], ac.cfg["obs_dim"], generator=g) * 0.3
    lo, hi = ac.cmd_slice
    o[:, -1, lo:hi] = cmd
    return o


def test_cmd_mode_and_scale():
    v = torch.zeros(3, 32)
    v[0, 2] = 1.0
    v[1, 0] = 1.0
    assert G.cmd_mode(v).tolist() == [2, 0, G.HOLD]          # all-zero one-hot = HOLD
    v[0, 6] = 10.0
    assert float(G.cmd_scale(v)[0, 6]) == 4.0               # positions / 2 m, clamped
    # the three command tokens cover every index of the vector exactly once
    idx = sorted(G.CMD_META + G.CMD_TARGET + G.CMD_GOAL)
    assert idx == list(range(32))


@pytest.mark.parametrize("scene", [False, True])
def test_forward_shapes_and_carry(scene):
    ac = _model(scene)
    n = 5
    st = ac.init_state(n, "cpu")
    d, st2 = ac.dist(_obs(ac, n, _cmd(0, n)), st)
    assert d.mean.shape == (n, 41) and st2.shape == st.shape and torch.isfinite(d.mean).all()
    assert st2.abs().sum() > 0
    prog, pdone = ac.feedback()
    assert prog.shape == (n,) and ((prog >= 0) & (prog <= 1)).all() and pdone.shape == (n,)


def test_command_conditions_action_and_router():
    torch.manual_seed(0)
    ac = _model()
    for h in list(ac.actor.heads.values()) + list(ac.actor.router_bias):
        torch.nn.init.normal_(h.weight, std=0.3)
    n = 4
    o = _obs(ac, n, _cmd(0, n))
    st = ac.init_state(n, "cpu")
    a_move, _ = ac.act_mean(o, st)
    u_move = ac.actor.usage.clone()
    o2 = o.clone()
    lo, hi = ac.cmd_slice
    o2[:, -1, lo:hi] = _cmd(1, n)
    a_pick, _ = ac.act_mean(o2, st)
    assert (a_move - a_pick).abs().max() > 1e-3           # same body state, different command -> different action
    assert (u_move - ac.actor.usage).abs().max() > 1e-4    # command-conditioned routing
    # a different goal of the same mode changes the action too
    o3 = o.clone()
    o3[:, -1, lo + 6] = -1.0
    a_move2, _ = ac.act_mean(o3, st)
    assert (a_move - a_move2).abs().max() > 1e-4


def test_cmd_tokens_ignore_obs_norm():
    """The command is read RAW from the newest frame (fixed scaling), not through the running obs normaliser."""
    ac = _model()
    lo, hi = ac.cmd_slice
    ac.obs_norm.mean[lo:hi] = 100.0
    o = _obs(ac, 2, _cmd(0, 2))
    assert torch.equal(ac.command(o), _cmd(0, 2))
    with pytest.raises(AssertionError):    # an obs group may not overlap the command slice
        og, ag, cmd = _layout(False)
        og["root"] = og["root"] + [cmd[0]]
        G.build_general_system1(cmd[1], 2, og, ag, cmd, dim=32, heads=4, experts=4)


def test_sparse_batch1_path_matches_dense():
    """Batch-1 CPU inference takes SparseSwiGLUMoE's exact top-k path; it must equal the dense path."""
    torch.manual_seed(1)
    ac = _model(experts=4).eval()
    o = _obs(ac, 3, _cmd(2, 3))
    st = ac.init_state(3, "cpu")
    with torch.no_grad():
        a3, s3 = ac.act_mean(o, st)          # batch 3: dense path
        a1, s1 = ac.act_mean(o[:1], st[:1])  # batch 1: sparse fast path
    assert torch.allclose(a3[:1], a1, atol=1e-5) and torch.allclose(s3[:1], s1, atol=1e-5)


def test_bptt_through_carry_reaches_earlier_steps():
    ac = _model()
    n = 3
    st = ac.init_state(n, "cpu")
    o0 = _obs(ac, n, _cmd(0, n), seed=1).requires_grad_(True)
    _, st = ac.dist(o0, st)
    for t in range(3):
        d, st = ac.dist(_obs(ac, n, _cmd(0, n), seed=2 + t), st)
    d.mean.square().sum().backward()
    assert o0.grad is not None and o0.grad.abs().sum() > 0


def test_warm_start_across_obs_layouts():
    torch.manual_seed(2)
    src = _model(scene=False)
    src.obs_norm.mean[:139] = torch.arange(139).float()
    src.obs_norm.count.fill_(1e3)
    dst = _model(scene=True)
    info = G.warm_start(dst, src.state_dict(), src.cfg, verbose=False)
    assert torch.equal(dst.actor.enc["lleg"].weight, src.actor.enc["lleg"].weight)          # shared proprio token
    assert torch.equal(dst.actor.mode_emb.weight, src.actor.mode_emb.weight)                # command path
    assert torch.equal(dst.actor.core[0].moe.w12, src.actor.core[0].moe.w12)               # experts
    assert torch.equal(dst.obs_norm.mean[:139], src.obs_norm.mean[:139])                    # norm by group index
    assert float(dst.obs_norm.mean[150]) == 0.0                                             # new scene dims fresh
    assert "actor.slot_emb" in info["skipped"]                                              # token count changed
    assert torch.equal(dst.actor.slot_emb[1], src.actor.slot_emb[1])                        # ... copied by token name
    assert torch.equal(dst.actor.slot_emb[-1], src.actor.slot_emb[-1])                      # (command tokens last)


def test_ring_and_per_mode_loss():
    D = pytest.importorskip("distill_general")
    T, N, H, Dm, A, S = 4, 5, 2, 7, 41, (3, 2)
    ring = D.SeqRing(2, T, N, H, Dm, A, S, "cpu")
    for c in range(3):
        ring.add(torch.full((T, N, H, Dm), float(c)), torch.full((T, N), c % 6, dtype=torch.long),
                 torch.full((T, N, A), float(c)), torch.ones(T, N, dtype=torch.bool), torch.zeros(T, N, dtype=torch.bool),
                 torch.zeros(T, N, 3), torch.full((N, *S), float(c)))
    b = ring.sample(8, gen=torch.Generator().manual_seed(0))
    assert b["obs"].shape == (T, 8, H, Dm) and b["aux"].shape == (T, 8, 3) and set(b["obs"][0, :, 0, 0].tolist()) <= {1.0, 2.0}
    x = torch.tensor([1.0, 1.0, 1.0, 9.0])
    loss, per = D.per_mode_mean(x, torch.ones(4), torch.tensor([0, 0, 0, 2]))
    assert abs(float(loss) - 5.0) < 1e-6 and float(per[0]) == 1.0 and float(per[2]) == 9.0   # modes weigh equally


def test_filter_project_reproduces_teacher_applied():
    D = pytest.importorskip("distill_general")
    from gameborn.safety import SafeActionFilter, SafetyConfig
    cfg = SafetyConfig()
    n = 6
    f = SafeActionFilter(cfg, n, NB, 12, "cpu", clip=torch.full((NB,), 3.0))
    f.body[:] = torch.randn(n, NB) * 0.2

    class E:
        filter, safety_cfg = f, cfg
    raw = f.body + torch.randn(n, NB) * 0.8          # big jumps: the filter would saturate
    proj = D.filter_project(E, raw)
    f2 = SafeActionFilter(cfg, n, NB, 12, "cpu", clip=torch.full((NB,), 3.0))
    f2.body[:] = f.body
    f3 = SafeActionFilter(cfg, n, NB, 12, "cpu", clip=torch.full((NB,), 3.0))
    f3.body[:] = f.body
    hand = torch.zeros(n, 12)
    ap_t, _ = f2(torch.cat([raw, hand], 1))
    ap_p, _ = f3(torch.cat([proj, hand], 1))
    # equal up to the projection's 0.999 safety margin on the RMS cap (it stays strictly inside the limiter)
    assert torch.allclose(ap_t, ap_p, atol=2e-3)
    # the projected label passes the filter unchanged (zero saturation)
    assert torch.allclose(ap_p - f.body, cfg.alpha * (proj - f.body), atol=1e-5)


def test_executor_no_env(tmp_path):
    from gameborn.s1_executor import System1Executor, benchmark
    ac = _model(scene=True)
    p = tmp_path / "ck.pt"
    torch.save(dict(model=ac.state_dict(), cfg=ac.cfg), p)
    ex = System1Executor(str(p), device="cpu", n=2)
    obs = torch.zeros(2, ac.cfg["obs_dim"])
    obs[:, 5] = -1.0                                                   # upright: projected gravity (0, 0, -1)
    a = ex.step(obs, cmd=_cmd(0, 2))
    assert a.shape == (2, 41) and torch.isfinite(a).all()
    assert torch.equal(ex.hist[:, -1, 198:230], _cmd(0, 2))          # command written into the obs slice
    fb = ex.fb
    assert set(fb) >= {"progress", "done", "failed", "reason", "stable", "mode"}
    assert fb["mode"].tolist() == [0, 0] and fb["stable"].all()
    # timeout -> failed with reason; a new command clears it, keeps the recurrent bank (safe interrupt, no reset)
    ex.cmd_timeout[:] = 0.01
    ex.step(obs)
    assert fb["failed"].all() and (fb["reason"] == 1).all()
    st = ex.state.clone()
    ex.set_command(torch.tensor([True, False]), _cmd(5, 1))
    assert not ex.fb["failed"][0] and ex.fb["failed"][1] and torch.equal(ex.state, st)
    r = benchmark(str(p), "cpu", iters=10)
    assert r["p50_ms"] > 0


def test_general_layout_matches_command_api():
    """The general-env token layout covers obs 0:198 exactly once (COMMAND_API.md section 5), leaves the command slice
    198:230 to the command tokens, and shares every proprio / hand token with the stand-in layout (warm start)."""
    D = pytest.importorskip("distill_general")
    og, ag, cmd = D.general_layout()
    idx = sorted(i for g in og.values() for i in g)
    assert idx == list(range(198)) and cmd == (198, 230)
    og_s, _, _ = _layout(False)
    for g, v in og_s.items():
        assert og[g] == v
    assert set(ag) <= set(og)


def test_lastact_jq_replaces_last_action_inputs():
    """Anti-copycat option: the last-applied-action inputs of the chosen joints are replaced by the measured pose
    (jq / scale) in every history frame; other inputs untouched; persists through the checkpoint cfg."""
    og, ag, cmd = _layout(True)
    lj = dict(joints=[12, 22], scale=[0.5, 2.0], la0=64, jq0=6)
    ac = G.build_general_system1(cmd[1], 2, og, ag, cmd, dim=32, heads=4, experts=4, lastact_jq=lj)
    ac.amp = False
    o = _obs(ac, 2, _cmd(2, 2))
    o2 = o.clone()
    o2[:, :, 64 + 12] += 5.0                 # changing the replaced last-action input has no effect ...
    st = ac.init_state(2, "cpu")
    a1, _ = ac.act_mean(o, st)
    a2, _ = ac.act_mean(o2, st)
    assert torch.allclose(a1, a2)
    o3 = o.clone()
    o3[:, :, 64 + 13] += 5.0                 # ... a non-replaced one does
    a3, _ = ac.act_mean(o3, st)
    assert not torch.allclose(a1, a3)
    ac2 = G.GeneralSystem1(**ac.cfg)
    assert ac2.lastact and torch.equal(ac2._la_dst, torch.tensor([76, 86]))


def test_strike_phase_sync_makes_wind_label_observable():
    """Finisher fix: a near, facing, UNLATCHED STRIKE world whose applied waist is already wound past thr gets the
    teacher's wind latch (smode 1); everything else is left alone (latched / guard / not near / not facing / other mode /
    waist on the cut side). Same observable state -> same label."""
    D = pytest.importorskip("distill_general")
    from types import SimpleNamespace as NS
    n = 8
    body = torch.zeros(n, NB)
    body[:, 12] = torch.tensor([-0.3, -0.3, -0.05, -0.3, -0.3, -0.3, 0.4, -0.3])
    hist = torch.zeros(n, 2, 230)
    hist[:, -1, 198 + 2] = 1.0                       # STRIKE_TARGET
    hist[5, -1, 198 + 2] = 0.0
    hist[5, -1, 198 + 0] = 1.0                       # world 5: MOVE_FLANK
    genv = NS(n=n, dev="cpu", hist=hist, filter=NS(body=body))
    near = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1], dtype=torch.bool)
    yerr = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.1])
    fl = NS(strike_dbg=dict(near=near, yerr=yerr), smode=torch.tensor([0, 2, 0, 0, 0, 0, 0, 1]),
            ff_prev=torch.zeros(n, 15), guard=torch.zeros(15), cfg=NS(face_tol=0.25))
    sm0 = fl.smode.clone()
    rows = D.strike_phase_sync(NS(t=NS(flank=fl)), NS(genv=genv), thr=0.12, face=True)
    assert rows.tolist() == [True, False, False, False, False, False, False, False]
    # 0: wound + near + facing + unlatched -> wind; 1: already cutting (kept 2); 2: waist at guard (onset untouched);
    # 3: not near; 4: not facing; 5: not STRIKE; 6: waist on the cut side; 7: already latched (kept 1)
    assert fl.smode.tolist() == [1, 2, 0, 0, 0, 0, 0, 1]
    # default (face=False, thr 0.06): the not-facing wound world 4 is synced too (the teacher latch ignores facing)
    fl.smode = sm0.clone()
    rows = D.strike_phase_sync(NS(t=NS(flank=fl)), NS(genv=genv))
    assert rows.tolist() == [True, False, False, False, True, False, False, False]
    assert fl.smode.tolist() == [1, 2, 0, 0, 1, 0, 0, 1]
    # no strike_dbg yet (first step): nothing to do
    fl2 = NS(strike_dbg={}, smode=torch.zeros(n, dtype=torch.long))
    assert not D.strike_phase_sync(NS(t=NS(flank=fl2)), NS(genv=genv)).any()


def test_strike_phase_sync_cut_tolerance():
    """--strike-cut-tol: a LATCHED wind world whose 15 upper joints are all within cut_tol of the wind pose and that is
    inside the cut distance gets the cut latch (smode 2); outside the tolerance / too far / unlatched it does not."""
    D = pytest.importorskip("distill_general")
    from types import SimpleNamespace as NS
    n = 4
    wind = torch.full((15,), -0.5)
    up_idx = torch.tensor([12] + list(range(15, 29)))
    body = torch.zeros(n, NB)
    body[:, up_idx] = wind + torch.tensor([0.2, 0.2, 0.3, 0.2])[:, None]     # world 2 is 0.3 off the wind pose
    hist = torch.zeros(n, 2, 230)
    hist[:, -1, 198 + 2] = 1.0
    genv = NS(n=n, dev="cpu", hist=hist, filter=NS(body=body))
    sd = dict(near=torch.ones(n, dtype=torch.bool), yerr=torch.zeros(n), cls=torch.zeros(n, dtype=torch.long),
              arc=torch.zeros(n, dtype=torch.long), dist=torch.tensor([0.8, 1.2, 0.8, 0.8]))
    fl = NS(strike_dbg=sd, smode=torch.tensor([1, 1, 1, 0]), ff_prev=torch.zeros(n, 15), guard=torch.zeros(15),
            up_idx=up_idx, cfg=NS(face_tol=0.25, cut_low=0.8, cut_mid=0.9, cut_high=0.8),
            strike_targets=lambda cls, arc: (wind.expand(len(cls), -1), wind.expand(len(cls), -1)))
    D.strike_phase_sync(NS(t=NS(flank=fl)), NS(genv=genv), thr=10.0, cut_tol=0.25)    # thr 10: no wind sync here
    # 0: within 0.25 and at cut distance -> cut; 1: too far (1.2 > 0.8 + 0.12); 2: 0.3 off the pose; 3: unlatched
    assert fl.smode.tolist() == [2, 1, 1, 0]
    fl.smode = torch.tensor([1, 1, 1, 0])
    D.strike_phase_sync(NS(t=NS(flank=fl)), NS(genv=genv), thr=10.0)                  # cut_tol 0 = off (default)
    assert fl.smode.tolist() == [1, 1, 1, 0]
