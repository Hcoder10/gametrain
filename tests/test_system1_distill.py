"""Fast CPU tests for the System-1 DAgger distillation pipeline (scripts/distill_system1.py): ring buffer, losses,
teacher routing / label filter, and that BPTT through the recurrent bank actually reaches earlier steps."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import distill_system1 as D  # noqa: E402
from gameborn.system1 import System1ActorCritic  # noqa: E402

SL = dict(ang=(0, 3), grav=(3, 6), jq=(6, 35), jv=(35, 64), last_action=(64, 105), hand_q=(105, 127), task=(127, 134),
          walk_cmd=(134, 138), slots=(138, 168), sword=(168, 177), opponent=(177, 180), mech=(180, 184), touch=(184, 196))


def _groups():
    r = lambda k: list(range(*SL[k]))
    jq, jv, la, hq, tc = SL["jq"][0], SL["jv"][0], SL["last_action"][0], SL["hand_q"][0], SL["touch"][0]
    limb = lambda js: [jq + j for j in js] + [jv + j for j in js] + [la + j for j in js]
    s0 = SL["slots"][0]
    og = dict(root=r("ang") + r("grav") + r("walk_cmd"), lleg=limb(range(0, 6)), rleg=limb(range(6, 12)),
              waist=limb(range(12, 15)), larm=limb(range(15, 22)), rarm=limb(range(22, 29)),
              lhand=[la + 29 + i for i in range(6)] + [hq + i for i in range(11)] + [tc + i for i in range(6)],
              rhand=[la + 35 + i for i in range(6)] + [hq + 11 + i for i in range(11)] + [tc + 6 + i for i in range(6)],
              slot1=list(range(s0, s0 + 15)), slot2=list(range(s0 + 15, s0 + 30)), sword=r("sword") + r("opponent"),
              taskstate=r("task") + r("mech"))
    ag = dict(lleg=list(range(0, 6)), rleg=list(range(6, 12)), waist=list(range(12, 15)), larm=list(range(15, 22)),
              rarm=list(range(22, 29)), lhand=list(range(29, 35)), rhand=list(range(35, 41)))
    return og, ag


def _student(dim=32):
    og, ag = _groups()
    ac = System1ActorCritic(196, 206, 41, 2, 7, og, ag, dim=dim, heads=4, mlp=2 * dim, loops=2, core_layers=2,
                            experts=4, topk=2)
    ac.amp = False
    return ac


def test_ring_add_sample_wrap():
    T, N, H, Dm, A, S = 5, 6, 2, 7, 41, (4, 3)
    ring = D.SeqRing(3, T, N, H, Dm, A, S, "cpu")
    for c in range(5):  # wraps: keeps the last 3 chunks
        obs = torch.full((T, N, H, Dm), float(c))
        ring.add(obs, torch.full((T, N), c % 7, dtype=torch.long), torch.full((T, N, A), float(c)),
                 torch.ones(T, N, dtype=torch.bool), torch.zeros(T, N, dtype=torch.bool), torch.full((N, *S), float(c)))
    assert ring.size == 3 and ring.ptr == 2
    b = ring.sample(16, gen=torch.Generator().manual_seed(0))
    assert b["obs"].shape == (T, 16, H, Dm) and b["label"].shape == (T, 16, A) and b["state0"].shape == (16, *S)
    assert b["task"].shape == (T, 16) and b["first"].dtype == torch.bool
    vals = set(b["obs"][0, :, 0, 0].tolist())
    assert vals <= {2.0, 3.0, 4.0}  # oldest chunks evicted
    # sequences are consistent: same chunk for obs, label, state0 and task along the whole sequence
    assert torch.equal(b["obs"][:, :, 0, 0], b["label"][:, :, 0]) and torch.equal(b["obs"][0, :, 0, 0], b["state0"][:, 0, 0])
    assert ring.nbytes() > 0


def test_per_task_balance_equal_weight():
    x = torch.tensor([1.0, 1.0, 1.0, 1.0, 5.0])
    task = torch.tensor([0, 0, 0, 0, 3])
    loss, per = D.per_task_mean(x, torch.ones(5), task)
    assert loss.item() == pytest.approx(3.0)  # (1 + 5) / 2, not the sample mean 1.8
    assert per[0].item() == pytest.approx(1.0) and per[3].item() == pytest.approx(5.0) and per[1].isnan()
    loss_m, _ = D.per_task_mean(x, torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]), task)  # label mask drops the task
    assert loss_m.item() == pytest.approx(1.0)


def test_bc_loss_mse_mean_grad_independent_of_std():
    torch.manual_seed(0)
    lab = torch.randn(8, 41)
    task = torch.randint(0, 7, (8,))
    grads = []
    for ls in (-3.0, 0.0):
        mean = torch.zeros(8, 41, requires_grad=True)
        log_std = torch.full((41,), ls, requires_grad=True)
        loss, per = D.bc_loss(mean, log_std, lab, torch.ones(8), task, "mse")
        loss.backward()
        grads.append(mean.grad.clone())
        assert log_std.grad.abs().sum() > 0  # std is fitted by the detached NLL
    assert torch.allclose(grads[0], grads[1])  # MSE mode: mean gradient does not depend on sigma
    mean = torch.zeros(8, 41, requires_grad=True)
    loss, _ = D.bc_loss(mean, torch.full((41,), -3.0), lab, torch.ones(8), task, "nll")
    loss.backward()
    assert mean.grad.abs().max() > grads[0].abs().max() * 10  # NLL mode: 1/sigma^2 weighting


class _FakeEnv:
    def __init__(self, n):
        self.n, self.dev = n, torch.device("cpu")
        self.task = torch.arange(n) % 7


class _ConstTeacher:
    def __init__(self, v, valid=None):
        self.v, self.resets, self._valid = v, [], valid

    def reset(self, mask):
        self.resets.append(mask.clone())

    def act(self, env):
        return torch.full((env.n, 41), self.v)


class _ValidTeacher(_ConstTeacher):
    def valid(self, env):
        return self._valid


def test_teacher_set_routing_mask_and_valid():
    env = _FakeEnv(14)
    valid = torch.ones(14, dtype=torch.bool)
    valid[4] = False  # chop row 4: teacher says it would not succeed from here
    a, b = _ConstTeacher(1.0), _ValidTeacher(2.0, valid)
    ts = D.TeacherSet(env, [(a, [0, 1]), (b, [4, 6])])
    lab, ok = ts.act(env)
    t = env.task
    assert torch.all(lab[(t == 0) | (t == 1)] == 1.0) and torch.all(lab[(t == 4) | (t == 6)] == 2.0)
    assert not ok[(t == 2) | (t == 3) | (t == 5)].any()  # tasks without a teacher: no labels
    assert not ok[4] and ok[11] and ok[0] and ok[6]
    m = torch.zeros(14, dtype=torch.bool)
    m[3] = True
    ts.reset(m)
    assert torch.equal(a.resets[-1], m) and torch.equal(b.resets[-1], m)
    assert ts.covered == ["door", "chest", "chop", "sword"]


def test_mock_schedule_has_hidden_hold_phase():
    s, close = D.MockReachTeacher._schedule(None, torch.arange(0, 900))
    assert s[:25].abs().max() == 0 and s[175:275].min() == 1.0 and s[375:425].max() == 0
    assert close[175] == 0 and close[274] == 99 and close[275] == -1 and close[24] == -1
    assert torch.allclose(s[25:425], s[425:825])  # 8 s cycle


def test_bptt_reaches_earlier_steps_through_bank():
    """A loss on the LAST step must produce gradient on the FIRST step's input: the bank is trainable memory."""
    torch.manual_seed(0)
    ac = _student()
    T, B = 4, 3
    obs = torch.randn(T, B, 2, 196, requires_grad=True)
    task = torch.randint(0, 7, (T, B))
    st = ac.init_state(B, "cpu")
    for t in range(T):
        mu, st, bl, al = torch.utils.checkpoint.checkpoint(D._student_step, ac, obs[t], st, task[t], use_reentrant=False)
    mu.square().sum().backward()
    assert obs.grad[0].abs().sum() > 0
    assert obs.grad[-1].abs().sum() > 0


def test_checkpointed_step_matches_plain():
    torch.manual_seed(1)
    ac = _student()
    obs = torch.randn(3, 2, 196)
    task = torch.tensor([0, 4, 6])
    st = torch.randn(3, *ac.actor.state_shape) * 0.1
    m1, s1, _, _ = D._student_step(ac, obs, st, task)
    m2, s2, _, _ = torch.utils.checkpoint.checkpoint(D._student_step, ac, obs, st, task, use_reentrant=False)
    assert torch.allclose(m1, m2, atol=1e-6) and torch.allclose(s1, s2, atol=1e-6)


def test_parse_args_and_teacher_spec_errors():
    a = D.parse(["--teachers", "experts:door,chop sword:/x.pt", "--resume", "/y.pt"])
    assert a.resume == "/y.pt" and a.loss == "mse" and a.ckpt_steps == 1
    with pytest.raises(ValueError):
        D.parse_teachers("bogus:door", _FakeEnv(7))


def test_moe_impl_switch_same_outputs_and_state_dict():
    from gameborn.system1 import set_moe_impl
    torch.manual_seed(2)
    ac = _student()
    obs = torch.randn(5, 2, 196)
    task = torch.tensor([0, 1, 4, 5, 6])
    st = torch.randn(5, *ac.actor.state_shape) * 0.1
    sd = {k: v.clone() for k, v in ac.state_dict().items()}
    m1, s1, _, _ = D._student_step(ac, obs, st, task)
    set_moe_impl(ac, "dense")
    m2, s2, _, _ = D._student_step(ac, obs, st, task)
    assert torch.allclose(m1, m2, atol=1e-5) and torch.allclose(s1, s2, atol=1e-5)
    assert ac.state_dict().keys() == sd.keys()
    set_moe_impl(ac, "sparse")
    with pytest.raises(ValueError):
        set_moe_impl(ac, "bogus")


def test_safety_flag_presets():
    from gameborn.safety import SafetyConfig
    assert D.safety_from_flag("default") == SafetyConfig()
    w = D.safety_from_flag("window25")
    assert w.window == 25 and w.rms_rate == 0.08 and w.burst_rms == 0.25 and w.alpha == 1.0
    w2 = D.safety_from_flag("window25:alpha=0.7,window=10")
    assert w2.alpha == 0.7 and w2.window == 10 and w2.joint_rate == 0.8
    with pytest.raises(KeyError):
        D.safety_from_flag("nope")


def test_filter_project_is_fixed_point_of_filter():
    from gameborn.safety import SafeActionFilter, SafetyConfig
    cfg = SafetyConfig()
    torch.manual_seed(3)
    f = SafeActionFilter(cfg, 6, 29, 12, "cpu")
    f.body = torch.randn(6, 29) * 0.3
    env = type("E", (), {})()
    env.filter, env.safety_cfg = f, cfg
    raw = f.body + torch.randn(6, 29)  # big jumps: the filter would clip these
    lab = D.filter_project(env, raw)
    b0 = f.body.clone()
    body_raw, _ = f(torch.cat([raw, -torch.ones(6, 12)], 1))
    applied_teacher = body_raw.clone()
    f.body = b0.clone()
    body_lab, _ = f(torch.cat([lab, -torch.ones(6, 12)], 1))
    assert torch.allclose(body_lab, applied_teacher, atol=1e-3)   # same applied command as the teacher
    req = cfg.alpha * (lab - b0)
    assert req.square().mean(1).sqrt().max() <= cfg.rms_rate + 1e-6 and req.abs().max() <= cfg.joint_rate + 1e-6  # no saturation
