"""Fast checks of the interact teachers (gameborn/interact_skill.py) and the general dispatcher (general_experts.py)."""
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")


def test_squat_table_monotone_and_inverse():
    from gameborn.interact_skill import SQUAT_DROP, SQUAT_K, SQUAT_USE_MAX, squat_k_for_drop
    assert all(b > a for a, b in zip(SQUAT_DROP, SQUAT_DROP[1:])) and all(b > a for a, b in zip(SQUAT_K, SQUAT_K[1:]))
    d = torch.tensor([0.0, 0.05, 0.10, 0.17, 0.5])
    k = squat_k_for_drop(d)
    assert float(k[0]) == 0.0 and bool((k[1:] >= k[:-1]).all()) and abs(float(k[-1]) - SQUAT_USE_MAX) < 1e-5
    assert SQUAT_DROP[-1] < 0.32, "a PICK squat must stay inside the env's squat collapse floor (FURNACE_DROP 0.32 m)"


@cuda
def test_teacher_reads_never_writes_and_dispatches_every_mode():
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.general_experts import make_general_teacher
    env = GeneralSystem1Env(6, seed=5, scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=5)
    assert env.robot.model.neq == 0
    specs = [CommandSpec.pick("pork", "furnace_top"), CommandSpec.pick("coal", None, phase="GRASP_ONLY"),
             CommandSpec.push("door"), CommandSpec.push("chest_lid"), CommandSpec.climb("stair", 1), CommandSpec.hold()]
    env.set_command(torch.ones(6, dtype=torch.bool, device=env.dev), specs)
    t = make_general_teacher(env, flank=False)
    for _ in range(3):
        before = [x.clone() for x in (env.qpos, env.qvel, env.mocap_pos, env.mocap_quat, env.ctrl)]
        a = t.act(env)
        for b, x in zip(before, (env.qpos, env.qvel, env.mocap_pos, env.mocap_quat, env.ctrl)):
            assert torch.equal(b, x), "the teacher must not write env state"
        assert a.shape == (6, 41) and torch.isfinite(a).all()
        env.step(a)
    assert env.c["mode"].tolist() == [1, 1, 3, 3, 4, 5]


@cuda
def test_ik_jacobian_matches_finite_differences():
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.interact_skill import ArmKin
    env = GeneralSystem1Env(4, seed=1, scheduler=None, sword_in_hand=0.0)
    k = ArmKin(env)
    g = torch.Generator(device=env.dev).manual_seed(0)
    q = k.q_pv.expand(4, -1).clone() + 0.2 * torch.randn(4, 29, device=env.dev, generator=g)
    p0, R0 = k.fk.fk(q, 1)
    p1, R1, Jp, Jr = k.fk_jac(q, 1)
    assert float((p0 - p1).abs().max()) < 1e-5 and float((R0 - R1).abs().max()) < 1e-5
    for c, j in enumerate(k.fk.arm[1]):
        qq = q.clone()
        qq[:, j] += 1e-3
        pp, _ = k.fk.fk(qq, 1)
        assert float(((pp - p0) / 1e-3 - Jp[:, :, c]).abs().max()) < 2e-3


@cuda
def test_mode_switch_out_of_a_squat_releases_it_gradually():
    """PICK (squatting at the support) -> HOLD mid-episode: the squat ramps down at the bounded rate, no jump."""
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.general_experts import make_general_teacher
    env = GeneralSystem1Env(2, seed=2, scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=2)
    t = make_general_teacher(env, flank=False)
    t.walker.squat[:] = 0.6                     # as if the PICK reach had squatted
    env.set_command(torch.ones(2, dtype=torch.bool, device=env.dev), CommandSpec.hold())
    prev = t.walker.squat.clone()
    for _ in range(10):
        a = t.act(env)
        env.step(a)
        d = (t.walker.squat - prev).abs().max()
        assert float(d) <= 0.0121
        prev = t.walker.squat.clone()
    assert float(t.walker.squat.max()) < 0.6


def test_v3_grasp_gate_closes_only_in_the_seat_window(monkeypatch):
    """The v3 PICK close is gated on the palm-frame seat error (GRASP_READY window, asymmetric in z: a hand a little
    high still lifts, a low hand puts the wrist / pinky on the support); a close without the item backs off and opens.
    Checked with the side-grip window (the top-down default uses its own window: test below)."""
    import gameborn.interact_skill as ia
    for k_, v_ in dict(P_TOP=False, P_WX=0.008, P_ZLO=-0.010, P_ZHI=0.005, P_YLO=-0.005, P_YHI=0.010).items():
        monkeypatch.setattr(ia, k_, v_)
    from gameborn.interact_skill import grasp_gate
    se = torch.tensor([[0.0, 0.0, 0.0],        # on the seat
                       [0.004, 0.006, -0.008],  # hand slightly high, gap a bit wide: inside
                       [0.0, 0.0, 0.009],       # hand 9 mm LOW: outside the start window
                       [0.015, 0.0, 0.0],       # 15 mm along the fingers: outside
                       [0.0, 0.03, 0.0],        # palm 3 cm off the face: outside both windows
                       [0.0, 0.0, 0.0]])        # on the seat, but the close ended without a grip
    closing = torch.tensor([False, False, False, False, True, True])
    full = torch.tensor([False, False, False, False, False, True])
    gripped = torch.tensor([False, False, False, False, False, False])
    held = torch.zeros(6, dtype=torch.bool)
    win_t, win_l, miss, far = grasp_gate(se, closing, full, gripped, held)
    assert win_t.tolist() == [True, True, False, False, False, True]
    assert win_l[:4].all() and not bool(win_l[4])
    assert miss.tolist() == [False] * 5 + [True]           # closed on nothing -> back off (stay closed)
    assert far.tolist() == [False] * 4 + [True, False]      # partly closed away from the seat -> open
    # a held item never counts as 'far' (no opening of a carrying hand)
    _, _, _, far2 = grasp_gate(se, closing, full, gripped, torch.ones(6, dtype=torch.bool))
    assert not bool(far2.any())


def test_pick_scheduler_knobs_are_opt_in():
    """general_env PICK knobs (pick specialist): default off; pick_timeout_s sets PICK timeouts that the spec leaves
    open; pick_max_dist draws (item, slot) pairs within the distance."""
    import inspect
    from gameborn.general_env import GeneralSystem1Env
    sig = inspect.signature(GeneralSystem1Env.__init__)
    assert sig.parameters["pick_max_dist"].default is None and sig.parameters["pick_timeout_s"].default is None


@cuda
def test_pick_scheduler_distance_and_timeout_knobs():
    from gameborn.commands import CommandSpec, Mode
    from gameborn.general_env import GeneralSystem1Env, NI
    env = GeneralSystem1Env(4, seed=3, scheduler="single", sched_mode_w={Mode.PICK_AND_PLACE: 1.0}, episode_s=10.0,
                            sword_in_hand=0.0, pick_max_dist=2.5, pick_timeout_s={"FULL": 60.0, "GRASP_ONLY": 30.0})
    env.reset(seed=3)
    for i in range(4):
        for _ in range(8):
            s = env._random_spec(i)
            assert s.mode == Mode.PICK_AND_PLACE
            if s.phase == "FULL":
                ip = env.item_pos(s.src)[i, :2]
                sc = env._slot_box_compute(s.dst)[0][i, :2]
                assert float((ip - sc).norm()) <= 2.5 + 1e-4
    c = env._compile([CommandSpec.pick("coal", "furnace_top"), CommandSpec.pick("coal", None, phase="GRASP_ONLY"),
                      CommandSpec.pick("coal", "furnace_top", timeout_s=12.0)])
    assert c["timeout"].tolist() == [3000, 1500, 600]


@cuda
def test_cradle_pick_opt_in_reads_never_writes(monkeypatch):
    """GB_PICK_MODE=bi routes PICK to the two-hand CradlePickSkill (round 2, opt-in); it acts through the 41-dim action only."""
    monkeypatch.setenv("GB_PICK_MODE", "bi")
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.general_experts import make_general_teacher
    env = GeneralSystem1Env(2, seed=4, scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=4)
    env.set_command(torch.ones(2, dtype=torch.bool, device=env.dev),
                    [CommandSpec.pick("coal", "furnace_top"), CommandSpec.pick("ore", None, phase="GRASP_ONLY")])
    t = make_general_teacher(env, flank=False)
    assert getattr(t, "pick_bi", None) is not None
    for _ in range(3):
        before = [x.clone() for x in (env.qpos, env.qvel, env.mocap_pos, env.ctrl)]
        a = t.act(env)
        for b, x in zip(before, (env.qpos, env.qvel, env.mocap_pos, env.ctrl)):
            assert torch.equal(b, x)
        assert a.shape == (2, 41) and torch.isfinite(a).all()
        env.step(a)


def test_top_grip_gate_closes_before_the_palm_presses(monkeypatch):
    """Top-down grip window: the close starts with the palm still 8-21 mm above the item's top (gap excess +1..+14 mm),
    because a palm pressing down tipped items off their 2.4 cm risers; thumb axis +-15 mm, fingers +-12 mm."""
    import gameborn.interact_skill as ia
    for k_, v_ in dict(P_TOP=True, P_WX=0.012, P_ZLO=-0.015, P_ZHI=0.015, P_YLO=0.001, P_YHI=0.014).items():
        monkeypatch.setattr(ia, k_, v_)
    se = torch.tensor([[0.0, 0.006, 0.0], [0.0, -0.003, 0.0], [0.010, 0.010, -0.012], [0.0, 0.02, 0.0], [0.0, 0.006, 0.02]])
    z = torch.zeros(5, dtype=torch.bool)
    win_t, _, _, _ = ia.grasp_gate(se, z, z, z, z)
    assert win_t.tolist() == [True, False, True, False, False]
    # a close started anywhere in the start window keeps closing (keep-window contains the start window)
    closing = torch.ones(5, dtype=torch.bool)
    _, win_l, _, far = ia.grasp_gate(torch.tensor([[0.011, 0.013, 0.0149], [-0.011, 0.002, -0.0149]] + [[0.0, 0.0, 0.0]] * 3),
                                     closing, z, z, z)
    assert win_l.all() and not bool(far.any())
