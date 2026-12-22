"""The controllers: shapes, loop behaviour, memory across ticks, experts."""
import torch

from gameborn.models import ActorCritic, Experts

OBS, PRIV, ACT, HIST = 188, 194, 29, 8


def make(actor, **kw):
    torch.manual_seed(0)
    return ActorCritic(OBS, PRIV, ACT, HIST, actor=actor, **kw).eval()


def test_every_actor_has_one_interface():
    o = torch.randn(5, HIST, OBS)
    for actor, kw in (("mlp", dict(hidden=(256, 256, 128))), ("loop", dict(dim=128, mlp=256, loops=4)),
                      ("inkling", dict(dim=128, mlp=256, loops=3)), ("inkling", dict(dim=128, mlp=256, loops=3, experts=8))):
        ac = make(actor, **kw)
        d, s = ac.dist(o, ac.init_state(5, "cpu"))
        assert d.mean.shape == (5, ACT) and torch.isfinite(d.mean).all()
        assert s.shape[0] == 5


def test_loop_count_changes_the_answer_but_not_the_parameters():
    ac = make("inkling", dim=128, mlp=256, loops=3)
    for p in ac.actor.head.parameters():  # the head starts near zero; give it weight so differences show
        torch.nn.init.normal_(p, std=0.5)
    o, s = torch.randn(4, HIST, OBS), ac.init_state(4, "cpu")
    out = [ac.dist(o, s, loops=k)[0].mean for k in (1, 2, 3, 6)]
    assert all(not torch.allclose(out[0], x) for x in out[1:])
    assert ac.actor_params() == make("inkling", dim=128, mlp=256, loops=9).actor_params()


def test_state_carries_across_ticks_and_zero_means_fresh():
    ac = make("inkling", dim=128, mlp=256, loops=2)
    for p in list(ac.actor.head.parameters()) + [ac.actor.msg.gate.weight]:
        torch.nn.init.normal_(p, std=0.5)
    o = torch.randn(3, HIST, OBS)
    fresh = ac.init_state(3, "cpu")
    d1, s1 = ac.dist(o, fresh)
    d2, _ = ac.dist(o, s1)
    assert s1.shape == (3, HIST, 128) and s1.abs().sum() > 0
    assert not torch.allclose(d1.mean, d2.mean), "the same observation with memory should not act like a fresh start"
    mixed = s1.clone()
    mixed[1] = 0.0  # robot 1 was just reset
    d3, _ = ac.dist(o, mixed)
    assert torch.allclose(d3.mean[1], d1.mean[1], atol=1e-5) and torch.allclose(d3.mean[0], d2.mean[0], atol=1e-5)
    nocarry = make("inkling", dim=128, mlp=256, loops=2, carry=False)
    assert nocarry.actor.state_shape == (1, 1)


def test_experts_route_topk_and_balance_loss_sees_collapse():
    torch.manual_seed(0)
    e = Experts(32, 16, n=8, k=2)
    x = torch.randn(64, 8, 32)
    y = e(x)
    assert y.shape == x.shape
    assert abs(e.usage.sum().item() - 1.0) < 1e-5
    even = e.balance_loss().item()
    with torch.no_grad():  # force every token onto experts 0 and 1
        e.router.weight.zero_()
        e.router.bias.copy_(torch.tensor([9.0, 8.0] + [-9.0] * 6))
    e(x)
    assert (e.usage[2:] == 0).all() and e.balance_loss().item() > 5 * even + 1.0


def test_expert_controller_reports_usage_per_pass_and_trains():
    ac = make("inkling", dim=64, mlp=128, loops=3, experts=8, topk=2)
    o = torch.randn(16, HIST, OBS)
    d, _ = ac.dist(o, ac.init_state(16, "cpu"), loops=3)
    assert ac.actor.usage.shape == (3, 8)
    loss = d.mean.square().mean() + ac.balance_loss()
    loss.backward()
    assert ac.actor.core.moe.router.weight.grad.abs().sum() > 0
    plain = make("inkling", dim=64, mlp=128, loops=3)
    assert plain.balance_loss().item() == 0.0


def test_refine_controller_reads_out_every_pass_and_can_stop_early():
    ac = make("refine", dim=64, mlp=128, loops=4)
    for p in list(ac.actor.head.parameters()) + [ac.actor.feedback.weight]:
        torch.nn.init.normal_(p, std=0.3)
    o, s = torch.randn(6, HIST, OBS), ac.init_state(6, "cpu")
    d, s2 = ac.dist(o, s)
    assert len(ac.actor.passes) == 4 and torch.allclose(ac.actor.passes[-1], d.mean)
    assert not torch.allclose(ac.actor.passes[0], ac.actor.passes[-1]), "later passes must change the proposal"
    assert s2.shape == (6, HIST, 64)
    # fewer passes is a prefix of more passes: the proposal after k passes does not depend on how many follow
    d2, _ = ac.dist(o, s, loops=2)
    assert torch.allclose(d2.mean, ac.actor.passes[1], atol=1e-5)
    # the anytime loss teaches the early passes and leaves the final one alone
    ac.zero_grad()
    d, _ = ac.dist(o, s)
    ac.anytime_loss().backward()
    assert ac.actor.head.weight.grad.abs().sum() > 0
    target = torch.randn(6, ACT)
    d, _ = ac.dist(o, s)
    assert ac.anytime_loss(target).item() > 0
    # an early stop: with a huge tolerance it stops after the second pass
    ac.actor.tol = 1e9
    ac.dist(o, s)
    assert ac.actor.used == 2
    ac.actor.tol = None
    assert make("mlp", hidden=(64, 64)).anytime_loss().item() == 0.0


def test_memory_controllers_one_observation_at_a_time():
    """With one observation per tick the carried state is the only memory: refine over the parts of the
    observation, and the GRU rival."""
    from gameborn.env import obs_dims, token_groups
    obs_dim, priv_dim = obs_dims(ACT)
    groups = token_groups(ACT)
    assert sorted(i for g in groups for i in g) == list(range(obs_dim)), "every observation entry is in exactly one part"
    o = torch.randn(5, 1, obs_dim)
    for actor, kw, shape in (("refine", dict(dim=64, mlp=128, loops=3, groups=groups), (len(groups), 64)), ("gru", dict(hidden=96), (1, 96))):
        torch.manual_seed(0)
        ac = ActorCritic(obs_dim, priv_dim, ACT, 1, actor=actor, **kw)
        for p in ac.actor.head.parameters():
            torch.nn.init.normal_(p, std=0.3)
        if actor == "refine":
            torch.nn.init.normal_(ac.actor.msg.gate.weight, std=0.5)
        s0 = ac.init_state(5, "cpu")
        d1, s1 = ac.dist(o, s0)
        d2, s2 = ac.dist(o, s1)
        assert s1.shape == (5, *shape) and not torch.allclose(d1.mean, d2.mean), f"{actor}: the same sight with memory must differ"
        (d2.mean.square().mean()).backward()  # learning reaches back through the carried state
        first = ac.actor.parts[0].weight if actor == "refine" else ac.actor.enc[0].weight
        assert first.grad is not None and first.grad.abs().sum() > 0


def test_refine_with_a_deeper_core_and_experts():
    from gameborn.env import obs_dims, token_groups
    obs_dim, priv_dim = obs_dims(ACT)
    groups = token_groups(ACT)
    torch.manual_seed(0)
    ac = ActorCritic(obs_dim, priv_dim, ACT, 1, actor="refine", dim=64, mlp=128, loops=3, groups=groups, core_layers=3,
                     experts=8, topk=2)
    for p in ac.actor.head.parameters():
        torch.nn.init.normal_(p, std=0.3)
    o = torch.randn(7, 1, obs_dim)
    d, s1 = ac.dist(o, ac.init_state(7, "cpu"))
    assert s1.shape == (7, 3 * len(groups), 64), "one chunk of memory per core layer"
    assert ac.actor.usage.shape == (3, 8) and abs(ac.actor.usage.sum(1) - 1).max() < 1e-4
    d2, _ = ac.dist(o, s1)
    assert not torch.allclose(d.mean, d2.mean)
    (d2.mean.square().mean() + ac.balance_loss()).backward()
    assert ac.actor.more[1].moe.router.weight.grad.abs().sum() > 0 and ac.actor.more_msg[0].gate.bias.grad is not None
    one = ActorCritic(obs_dim, priv_dim, ACT, 1, actor="refine", dim=64, mlp=128, loops=3, groups=groups)
    assert len(one.actor.more) == 0 and one.actor.state_shape == (len(groups), 64)
    print("parameters:", {k: ActorCritic(obs_dim, priv_dim, ACT, 1, actor="refine", dim=128, mlp=256, loops=3, groups=groups, **kw).actor_params()
                          for k, kw in (("1 layer", {}), ("3 layers", dict(core_layers=3)), ("3 layers, 8 experts", dict(core_layers=3, experts=8)))})


def test_refine_over_every_part_with_a_memory_token():
    """Tokens for the base parts plus the route, each sketch token and the grips; a gated memory carried across
    ticks changes what the same sight produces, and learning reaches back through it."""
    from gameborn.env import obs_dims, token_groups
    from gameborn.runner import obs_parts
    parts = obs_parts({"routes": "x", "sketch": True, "hands": True})
    obs_dim = obs_dims(ACT)[0] + sum(parts)
    groups = token_groups(ACT, parts)
    assert sorted(i for g in groups for i in g) == list(range(obs_dim)) and len(groups) == 4 + len(parts)
    torch.manual_seed(0)
    ac = ActorCritic(obs_dim, 10, ACT + 2, 1, actor="refine", dim=32, mlp=64, loops=2, groups=groups, memory=True, carry=True)
    for p in ac.actor.head.parameters():
        torch.nn.init.normal_(p, std=0.3)
    o = torch.randn(3, 1, obs_dim)
    s0 = ac.init_state(3, "cpu")
    d1, s1 = ac.dist(o, s0)
    d2, s2 = ac.dist(o, s1)
    assert s1.shape == s0.shape and d1.mean.shape == (3, ACT + 2) and not torch.allclose(d1.mean, d2.mean)
    d2.mean.square().mean().backward()
    # the memory written on tick 1 (from a zero memory: only the input weights act) shapes the action on tick 2
    assert ac.actor.cell.weight_ih.grad is not None and ac.actor.cell.weight_ih.grad.abs().sum() > 0
    mem_only = ActorCritic(obs_dim, 10, ACT, 1, actor="refine", dim=32, mlp=64, loops=2, groups=groups, memory=True, carry=False)
    assert mem_only.actor.state_shape == (1, 32)


def test_looped_moe_interface_loops_carry_sparse_parity_and_losses():
    torch.manual_seed(0)
    ac = ActorCritic(OBS, PRIV, ACT, HIST, actor="looped_moe", dim=64, mlp=128, loops=3, core_layers=2, experts=6, topk=2, predict=3)
    for par in list(ac.actor.head.parameters()) + list(ac.actor.any_head.parameters()):
        torch.nn.init.normal_(par, std=0.3)
    o = torch.randn(4, HIST, OBS)
    s0 = ac.init_state(4, "cpu")
    d1, s1 = ac.dist(o, s0)
    assert d1.mean.shape == (4, ACT) and torch.isfinite(d1.mean).all()
    assert s1.shape == (4, 2 * HIST, 64) and s1.abs().sum() > 0
    assert ac.actor.usage.shape == (3, 6) and abs(ac.actor.usage.sum(1) - 1.0).max() < 1e-4
    assert ac.predict().shape == (4, 3)

    # Loop count changes output without changing parameter count
    out1 = ac.dist(o, s0, loops=1)[0].mean
    out3 = ac.dist(o, s0, loops=3)[0].mean
    assert not torch.allclose(out1, out3)

    # State carries across ticks and zero row resets cleanly
    d2, _ = ac.dist(o, s1)
    assert not torch.allclose(d1.mean, d2.mean)
    mixed = s1.clone()
    mixed[1] = 0.0
    d3, _ = ac.dist(o, mixed)
    assert torch.allclose(d3.mean[1], d1.mean[1], atol=1e-5) and torch.allclose(d3.mean[0], d2.mean[0], atol=1e-5)

    # CPU sparse batch=1 fast path matches batched dense einsum
    ac.eval()
    with torch.no_grad():
        y_batch = ac.dist(o, s0)[0].mean[0]
        y_single = ac.dist(o[:1], s0[:1])[0].mean[0]
        assert torch.allclose(y_batch, y_single, atol=1e-5), (y_batch - y_single).abs().max()

    # Gradients flow through policy, balance_loss, anytime_loss, and predict head
    ac.train()
    d_tr, _ = ac.dist(o, s1.detach())
    loss = d_tr.mean.square().mean() + ac.balance_loss() + ac.anytime_loss() + ac.predict().square().mean()
    loss.backward()
    assert ac.actor.embed.weight.grad.abs().sum() > 0
    assert ac.actor.core[0].moe.router.weight.grad.abs().sum() > 0
    assert ac.actor.gates[0].up.weight.grad.abs().sum() > 0
