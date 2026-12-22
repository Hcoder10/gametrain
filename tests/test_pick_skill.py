"""Phase-4 PICK teacher checks (pick agent): support geometry, mirrored LEFT-hand recipe, stateless resolved-rate palm
servo, observable-phase sync, sword kept in the right hand during a left-hand PICK."""
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")


def test_support_geometry_open_knee_space():
    from gameborn import general_scene as gs
    # one central table column: every table spot has >= 0.10 m of open space between it and any post
    for (x, y) in gs.TABLE_SPOTS:
        for (px, py) in gs.TABLE_POSTS:
            assert ((x - px) ** 2 + (y - py) ** 2) ** 0.5 - gs.TABLE_LEG / 2 >= 0.10
    # the pedestal top is narrower than the hip-capsule clearance needs (Phase 3 falls: hip~pedestal_plate)
    assert gs.PEDESTAL_HALF[0] <= 0.07 and gs.PED_COLUMN <= gs.PEDESTAL_HALF[0]


def test_compiled_scene_has_no_equalities_and_central_table_post():
    import mujoco
    from gameborn.general_scene import general_arena
    from gameborn.revo2 import build_g1_revo2
    r = build_g1_revo2(add=(general_arena(),))
    m = r.model
    assert m.neq == 0
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_leg0")
    assert g >= 0 and abs(m.geom_pos[g][0]) < 1e-6 and abs(m.geom_pos[g][1]) < 1e-6
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_leg1") < 0


@cuda
def test_left_recipe_is_the_mirror_of_the_right():
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.interact_skill import PickPlaceSkill
    env = GeneralSystem1Env(2, seed=3, scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=3)
    r = PickPlaceSkill(env)
    l = PickPlaceSkill(env, side=0, walker=r.walker, kin=r.kin)
    S = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=env.dev))
    assert torch.allclose(l.R_grip, S @ r.R_grip @ S)
    assert l.CARRY[1] == -r.CARRY[1] and l.REACH_Y == -r.REACH_Y
    # a mirrored right-arm pose puts the left site at the mirrored point with the mirrored orientation
    q = r.kin.q_pv.expand(2, -1).clone()
    pR, RR = r.kin.fk.fk(q, 1)
    pL, RL = r.kin.fk.fk(r.kin.mirror_arm(q), 0)
    assert torch.allclose(pL, pR * torch.tensor([1.0, -1.0, 1.0], device=env.dev), atol=2e-3)
    assert torch.allclose(RL, S @ RR @ S, atol=2e-3)


@cuda
def test_resolved_rate_step_reduces_the_site_error_and_is_stateless():
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.interact_skill import ArmKin, quat_to_mat
    env = GeneralSystem1Env(2, seed=4, scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=4)
    k = ArmKin(env)
    for side in (0, 1):
        site = env.site[:, env.grasp_site[side]]
        tgt = site + torch.tensor([0.02, -0.01, 0.015], device=env.dev)
        Rw = quat_to_mat(env.qpos[:, 3:7]) @ k.fk_jac(env.qpos[:, env.qadr], side)[1]
        inc1 = k.rr_step(tgt, Rw, side, 1.0)
        inc2 = k.rr_step(tgt, Rw, side, 1.0)
        assert torch.equal(inc1, inc2), "no hidden state"
        q = env.qpos[:, env.qadr].clone()
        arm = k.fk.arm[side]
        q2 = q.clone()
        q2[:, arm] = q[:, arm] + inc1 * k.sc[arm]
        p0, _, _, _ = k.fk_jac(q, side)
        p1, _, _, _ = k.fk_jac(q2, side)
        d_tgt = k.to_pelvis(tgt) - k.to_pelvis(site)
        moved = p1 - p0
        assert float(((moved - d_tgt).norm(dim=1) / d_tgt.norm(dim=1)).max()) < 0.5


@cuda
def test_left_hand_pick_keeps_the_sword_and_sync_never_writes():
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.general_experts import make_general_teacher
    env = GeneralSystem1Env(3, seed=6, scheduler=None, episode_s=10.0, sword_in_hand=1.0)
    env.reset(seed=6)
    for _ in range(5):
        env.step(torch.cat([torch.zeros(env.n, 29, device=env.dev), env.filter.hand * 2 - 1], 1))
    held0 = env.sword_held().clone()
    env.set_command(torch.ones(3, dtype=torch.bool, device=env.dev), [CommandSpec.pick("pork", None, phase="GRASP_ONLY")] * 3)
    assert env.c["hand"].tolist() == [0 if h else 1 for h in held0.tolist()]
    t = make_general_teacher(env, flank=False)
    for i in range(20):
        before = [x.clone() for x in (env.qpos, env.qvel, env.mocap_pos, env.ctrl)]
        bad = t.sync_from_obs(env)
        a = t.act(env)
        for b, x in zip(before, (env.qpos, env.qvel, env.mocap_pos, env.ctrl)):
            assert torch.equal(b, x), "teacher / sync must not write env state"
        lw = env.c["hand"] == 0
        # left-hand worlds: the right hand keeps its applied (sword) command
        assert torch.allclose(a[lw, 35:41], env.filter.hand[lw, 6:] * 2 - 1)
        env.step(a)
    assert bool((env.sword_held() | ~held0).all()), "the sword must stay in the right hand"


def test_place_v3_is_opt_in_and_frozen_v1_defaults_hold(monkeypatch):
    import importlib
    import gameborn.interact_skill as ia
    monkeypatch.delenv("GB_PICK_PLACE_V3", raising=False)
    monkeypatch.delenv("GB_PICK_SUPNOW", raising=False)
    ia = importlib.reload(ia)
    assert not ia.P_PLACE_V3 and not ia.P_SUPNOW and ia.P_GAP_X == ia.P_DROP_X and ia.P_INS_X == 0.28
    monkeypatch.setenv("GB_PICK_PLACE_V3", "1")
    ia = importlib.reload(ia)
    assert ia.P_PLACE_V3 and ia.P_SUPNOW and ia.P_GAP_X == 0.36 and ia.P_INS_X == 0.32
    monkeypatch.delenv("GB_PICK_PLACE_V3")
    importlib.reload(ia)


def test_v4_is_opt_in(monkeypatch):
    import importlib
    import gameborn.interact_skill as ia
    for k in ("GB_PICK_V4", "GB_PICK_PLACE_V3", "GB_PICK_SUPNOW", "GB_PICK_LIFT"):
        monkeypatch.delenv(k, raising=False)
    ia = importlib.reload(ia)
    assert not ia.P_V4 and ia.P_LIFT == 0.10 and ia.HOLD_FINGERS == 0.8 and ia.TOP_COL_CLEAR == 0.14
    monkeypatch.setenv("GB_PICK_V4", "1")
    ia = importlib.reload(ia)
    assert ia.P_V4 and ia.P_PLACE_V3 and ia.P_SUPNOW and ia.P_LIFT == 0.15 and ia.HOLD_FINGERS == 0.7
    assert ia.P_INS_X == 0.34 and ia.TOP_COL_CLEAR == 0.18
    monkeypatch.delenv("GB_PICK_V4")
    importlib.reload(ia)
