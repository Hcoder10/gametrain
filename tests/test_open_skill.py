"""Fast checks of the PUSH_PULL_OPEN teacher (gameborn/open_skill.py, Open specialist)."""
import math

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")


@pytest.fixture(scope="module")
def env_t():
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.open_skill import OpenTeacher
    env = GeneralSystem1Env(4, seed=3, split="heldout", scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=3)
    env.set_command(torch.ones(4, dtype=torch.bool, device=env.dev),
                    [CommandSpec.push("door"), CommandSpec.push("door"), CommandSpec.push("chest_lid"), CommandSpec.hold()])
    t = OpenTeacher(env)
    t.reset(torch.ones(4, dtype=torch.bool, device=env.dev))
    return env, t


@cuda
def test_reads_never_writes_and_acts_through_41_dims(env_t):
    env, t = env_t
    assert env.robot.model.neq == 0
    for _ in range(5):
        before = [x.clone() for x in (env.qpos, env.qvel, env.mocap_pos, env.mocap_quat, env.ctrl)]
        a = t.act(env)
        for b, x in zip(before, (env.qpos, env.qvel, env.mocap_pos, env.mocap_quat, env.ctrl)):
            assert torch.equal(b, x), "the teacher must not write env state"
        assert a.shape == (4, 41) and torch.isfinite(a).all()
        assert float(a[:, 29:].abs().max()) <= 1.0 + 1e-6
        env.step(a)


@cuda
def test_door_poses_push_with_the_hinge_side_fist_only(env_t):
    from gameborn.interact_skill import UPPER
    _, t = env_t
    li = [i for i, j in enumerate(UPPER) if 15 <= j <= 21]
    ri = [i for i, j in enumerate(UPPER) if 22 <= j <= 28]
    # hinge on the robot's right (+y door-local): right arm raised, left arm at its default pose; mirrored for -y
    assert float(t.P_hR[li].abs().max()) == 0.0 and float(t.P_hR[ri].abs().max()) > 0.5
    assert float(t.P_hL[ri].abs().max()) == 0.0 and float(t.P_hL[li].abs().max()) > 0.5


@cuda
def test_door_path_is_on_the_free_edge_side_and_leaf_geometry_allows_target(env_t):
    _, t = env_t
    c = t.cfg
    for s in (1.0, -1.0):
        y0 = s * (0.45 - c["DF"] - c["WIDE"])
        assert s * y0 < 0.0, "the pelvis path is on the free-edge side of the doorway centre"
        # the hinge-side fist (DF from the hinge line) stays on the 0.90 m leaf up to past the 1.2 rad target
        assert math.acos(c["DF"] / 0.90) > 1.25
        # free-side shoulder (~0.17 m) and hinge-side shoulder keep clear of the posts (inner faces at +-0.49)
        assert abs(y0 - s * 0.17) < 0.49 - 0.10 and abs(y0 + s * 0.17) < 0.49


@cuda
def test_phase_is_state_derived_no_timers(env_t):
    """The plan is a function of the current state: two calls on the same state give the same command."""
    env, t = env_t
    g = t._geo()
    p1, p2 = t.door_plan(g), t.door_plan(g)
    for k in ("vel_w", "facing", "upper", "hand", "rate"):
        assert torch.equal(p1[k], p2[k]), k


@cuda
def test_dispatcher_routes_push_to_open_teacher():
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.general_experts import make_general_teacher
    from gameborn.open_skill import OpenTeacher
    env = GeneralSystem1Env(2, seed=1, scheduler=None, sword_in_hand=0.0)
    t = make_general_teacher(env, flank=False)
    assert isinstance(t.open_ext, OpenTeacher)
