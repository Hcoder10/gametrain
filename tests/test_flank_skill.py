"""Fast tests for gameborn.flank_skill (MOVE_FLANK / STRIKE_TARGET teachers).

CPU tests check the pure geometry (going around an entity, flank point, command layout). The GPU smoke test builds a
small RealSystem1Env, checks the teacher's action shape / finiteness, that act() never writes env state, and that a
goal command actually moves the robot toward the goal."""
import math

import pytest
import torch

from gameborn import flank_skill as FS


def test_layout_matches_contract():
    assert FS.CMD_DIM == 32
    assert (FS.C_P0.start, FS.C_P1.start, FS.C_VEL.start, FS.C_HEAD.start) == (6, 9, 12, 14)
    assert (FS.C_VDES, FS.C_SIZE, FS.C_FLAG, FS.C_SIGN) == (16, 17, 30, 31)
    assert (FS.C_ARC.start, FS.C_APPR.start) == (22, 25)
    try:
        from gameborn import commands as C
    except Exception:
        return
    assert C.CMD_DIM == FS.CMD_DIM
    assert int(C.Mode.MOVE_FLANK) == FS.MOVE_FLANK and int(C.Mode.STRIKE_TARGET) == FS.STRIKE_TARGET


def test_walker_paths_env_override(monkeypatch):
    monkeypatch.delenv("GAMEBORN_WALKER_NOSWORD", raising=False)
    monkeypatch.delenv("GAMEBORN_WALKER_SWORD", raising=False)
    monkeypatch.delenv("FLANK_WALKER_V2", raising=False)
    monkeypatch.delenv("FLANK_WALKER_SWORD", raising=False)
    assert FS.walker_paths() == (FS.WALKER_V2, FS.WALKER_SWORD)
    monkeypatch.setenv("GAMEBORN_WALKER_NOSWORD", "/tmp/a.pt")
    monkeypatch.setenv("GAMEBORN_WALKER_SWORD", "/tmp/b.pt")
    assert FS.walker_paths() == ("/tmp/a.pt", "/tmp/b.pt")


def test_around_goes_around_not_through():
    cfg = FS.FlankCfg()
    p = torch.tensor([[-2.0, 0.0], [-2.0, 0.0], [0.0, 0.1]])
    ent = torch.zeros(3, 2)
    tgt = torch.tensor([[2.0, 0.0], [-2.0, 2.0], [1.0, 0.0]])     # through / clear / robot inside the keep-out
    r = torch.full((3,), 0.3)
    w = FS.around_waypoint(p, ent, tgt, r, cfg)
    Ra = 0.3 + cfg.avoid
    # blocked: the waypoint is on the keep-out circle (or outside), never the target itself
    assert (w[0] - tgt[0]).norm() > 1.0 and w[0].norm() >= Ra - 1e-4
    # clear: straight to the target
    assert torch.allclose(w[1], tgt[1])
    # inside: step radially out
    assert w[2].norm() > Ra and w[2][1] > 0


def test_around_follows_the_short_way():
    cfg = FS.FlankCfg()
    p = torch.tensor([[-1.5, 0.3]])                  # slightly left of the line: go around the left (+y) side
    w = FS.around_waypoint(p, torch.zeros(1, 2), torch.tensor([[1.5, 0.0]]), torch.full((1,), 0.3), cfg)
    assert w[0, 1] > 0


def test_flank_point_behind_moving_entity():
    cfg = FS.FlankCfg(lead_max=1.5)   # (P4 default 2.5 s leads a 0.5 m/s entity 1.25 m: the point is then ahead of x=0)
    ent = torch.zeros(1, 2)
    v = torch.tensor([[0.5, 0.0]])                   # moving +x: "behind" is -x
    appr = torch.tensor([[-1.0, 0.0]])
    head = torch.zeros(1)
    tgt, h = FS.flank_point(torch.tensor([[-3.0, 0.0]]), ent, v, torch.full((1,), 0.3), appr, head, cfg)
    assert abs(float(h[0])) < 1e-5
    assert tgt[0, 0] < 0 and abs(float(tgt[0, 1])) < 1e-4    # behind, on the line of travel (led forward)
    # a still entity keeps its last heading
    tgt2, h2 = FS.flank_point(torch.tensor([[-3.0, 0.0]]), ent, torch.zeros(1, 2), torch.full((1,), 0.3), appr,
                              torch.tensor([math.pi / 2]), cfg)
    assert abs(float(h2[0]) - math.pi / 2) < 1e-5 and tgt2[0, 1] < -0.5


def test_guard_velocity_slides_along_obstacles():
    obs = torch.tensor([[[1.0, 0.0, 0.5]]])                       # obstacle circle r 0.5 at (1, 0)
    p = torch.tensor([[0.2, 0.0]])                               # 0.3 m from its surface
    v = torch.tensor([[0.6, 0.3]])                               # heading into it
    v2 = FS.guard_velocity(p, v, obs)
    assert v2[0, 0] <= 1e-6 and abs(float(v2[0, 1]) - 0.3) < 1e-5  # the inward component is removed, the slide kept
    far = FS.guard_velocity(torch.tensor([[-2.0, 0.0]]), v, obs)
    assert torch.allclose(far, v)


def test_project_out_pushes_goal_out_of_fixture():
    obs = torch.tensor([[[0.0, 0.0, 0.4]]])
    g = FS.project_out(torch.tensor([[0.3, 0.0]]), obs, margin=0.4)
    assert abs(float(g[0, 0]) - 0.8) < 1e-5


def test_move_vec_roundtrip():
    yaw = torch.tensor([0.7])
    p = torch.tensor([[1.0, -1.0]])
    goal = torch.tensor([[2.0, 0.5]])
    v = FS.move_vec(p, yaw, goal=goal, face=torch.tensor([2.0]), v_des=0.6, sword=True)
    assert v.shape == (1, 32) and v[0, FS.MOVE_FLANK] == 1 and v[0, FS.C_FLAG] == 1
    back = p + FS.rot(v[:, FS.C_P0][:, :2], yaw)
    assert torch.allclose(back, goal, atol=1e-5)
    assert abs(math.atan2(float(v[0, 15]), float(v[0, 14])) - (2.0 - 0.7)) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Warp)")
def test_teacher_smoke_gpu():
    from gameborn import real_env as RE
    from gameborn.env import yaw_of
    torch.cuda.set_per_process_memory_fraction(4 / 95.59)
    n = 4
    e = RE.RealSystem1Env(n, "cuda", tasks=(RE.T_SWORD,), seed=3, episode_s=20.0, sword_in_hand=1.0)
    e.spawn[RE.T_SWORD] = torch.tensor([0.0, 0.0, 0.0], device=e.dev)
    e.reset_all()
    t = FS.FlankTeacher(e)
    t.reset(torch.ones(n, dtype=torch.bool, device=e.dev))
    p0 = e.qpos[:, :2].clone()
    goal = p0 + torch.tensor([1.2, 0.0], device=e.dev)
    sword = torch.ones(n, dtype=torch.bool, device=e.dev)
    for k in range(150):
        p, yaw = e.qpos[:, :2], yaw_of(e.qpos[:, 3:7])
        cmd = FS.move_vec(p, yaw, goal=goal, v_des=0.6, sword=sword)
        q_before = e.qpos.clone()
        a = t.act(e, cmd=cmd)
        assert torch.equal(q_before, e.qpos), "act() must not write env state"
        assert a.shape == (n, 41) and torch.isfinite(a).all()
        _, _, _, done, _ = e.step(a)
        assert not done.any()
    d0 = (p0 - goal).norm(dim=1)
    d1 = (e.qpos[:, :2] - goal).norm(dim=1)
    assert (d1 < d0 - 0.6).all(), (d0, d1)
    # sword worlds keep the right hand closed and the sword in hand
    assert (t.hands(sword)[:, 6:] == 1).all()
    held = (e.site[:, e.s_sword_grip] - e.site[:, e.grasp_site[1]]).norm(dim=1) < 0.07
    assert held.all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Warp)")
def test_strike_cycle_general_env_gpu():
    """STRIKE on the static log in GeneralSystem1Env: the teacher reads env.cmd_vec_clean, never writes env state,
    and runs its state-derived cut cycle (guard -> wind -> cut) with the sword kept in hand."""
    try:
        from gameborn.commands import CommandSpec
        from gameborn.general_env import GeneralSystem1Env
    except Exception as ex:  # pragma: no cover
        pytest.skip(f"general env unavailable: {ex!r}")
    torch.cuda.set_per_process_memory_fraction(4 / 95.59)
    n = 4
    env = GeneralSystem1Env(n, "cuda", seed=3, scheduler=None, sword_in_hand=1.0, episode_s=30.0)
    env.reset(seed=3)
    t = FS.FlankTeacher(env)
    t.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    env.set_command(torch.ones(n, dtype=torch.bool, device=env.dev), CommandSpec.strike("log", arc="diagonal", approach=None))
    seen = torch.zeros(n, 4, dtype=torch.bool, device=env.dev)
    for _ in range(400):
        q = env.qpos.clone()
        a = t.act(env)
        assert torch.equal(q, env.qpos) and torch.isfinite(a).all()
        seen[torch.arange(n), t.smode] = True
        env.step(a)
    assert seen[:, 2].any(), "no world ever reached the cut phase"
    assert env.sword_held().float().mean() >= 0.75


def test_box_clearance_oriented_boxes():
    """box_clearance: signed xy distance to the nearest fixture box (oriented), low boxes ignored."""
    R = torch.tensor([[[0.0, 0.0, 0.0, 0.5, 0.25, 0.8], [3.0, 0.0, math.pi / 4, 0.3, 0.3, 0.8],
                       [-3.0, 0.0, 0.0, 1.0, 1.0, 0.01]]])
    p = torch.tensor([[1.0, 0.0]])
    assert abs(float(FS.box_clearance(p, R)) - 0.5) < 1e-5
    p = torch.tensor([[0.0, 0.0]])
    assert float(FS.box_clearance(p, R)) < 0                                 # inside
    pk = torch.tensor([[[3.0 + 0.3 * math.sqrt(2) + 0.2, 0.0], [-3.0, 0.0]]])   # rotated box corner; low box ignored
    d = FS.box_clearance(pk, R)
    assert abs(float(d[0, 0]) - 0.2) < 1e-4 and float(d[0, 1]) > 2.0


class _E:   # minimal env for the latch rules (CPU)
    def __init__(self, n):
        self.dt = 0.02
        self.scale = torch.full((29,), 0.5)
        self.vadr = torch.arange(29)
        self.qvel = torch.zeros(n, 35)


def _latch_teacher(n):
    t = FS.FlankTeacher.__new__(FS.FlankTeacher)
    t.cfg, t.env, t.n, t.dev = FS.FlankCfg(), _E(n), n, torch.device("cpu")
    t.guard = torch.zeros(15)
    return t


def test_strike_latch_is_observable():
    """The cut-cycle latch is a function of the observable state: the same applied pose / waist speed gives the same
    phase whatever the latch said before (Phase 3: a hidden latch made the DAgger labels average to ~0)."""
    n = 6
    t = _latch_teacher(n)
    wind = torch.zeros(n, 15)
    wind[:, 0] = -1.0
    cur = torch.zeros(n, 15)
    cur[:, 0] = torch.tensor([-0.3, 0.6, 0.3, -0.95, -0.3, 0.0])
    t.env.qvel[[1, 4], 12] = 0.5 * 0.5 / 0.02       # waist moving toward the cut side at 0.5 units / step
    near = torch.ones(n, dtype=torch.bool)
    distc = torch.full((n,), 0.85)
    d_cut = torch.full((n,), 0.8)
    for m0 in (0, 1):
        m = t._sync_latch(torch.full((n,), m0), cur, wind, near, distc, d_cut)
        assert m.tolist()[:5] == [1, 2, 3, 2, 2], (m0, m.tolist())
        assert int(m[5]) == m0                       # guard pose: unchanged
    far = t._sync_latch(torch.zeros(n, dtype=torch.long), cur, wind, ~near, distc, d_cut)
    assert (far == 0).all()


def test_strike_phase_stateless():
    """obs_sync=2: the cut-cycle phase is a pure function of the observable state (no latch): wound -> wind, at the
    wind pose inside the cut window -> cut, waist driven toward the cut side -> cut until the measured waist reaches
    the cut pose, past the centre and not cutting -> recover, guard pose + ready -> wind, not near -> guard."""
    n = 7
    t = _latch_teacher(n)
    e = t.env
    e.a1, e.a2 = torch.zeros(n, 29), torch.zeros(n, 29)
    e.qpos = torch.zeros(n, 36)
    e.qadr = torch.arange(29) + 7
    e.default_q = torch.zeros(29)
    t.smode = torch.zeros(n, dtype=torch.long)
    from gameborn import wbc as W
    t.up_idx = torch.tensor(W.UPPER)
    t.cut_joints = torch.tensor([0] + list(range(8, 15)))
    wind = torch.zeros(n, 15)
    wind[:, 0] = -1.6
    cut = torch.zeros(n, 15)
    cut[:, 0] = 0.9
    cur = torch.zeros(n, 15)
    cur[:, 0] = torch.tensor([-0.5, -1.55, -0.2, 0.5, 0.5, 0.0, 0.0])
    e.a1[2, 12] = 0.6                                   # row 2: cut command running (applied waist step +0.6)
    e.qpos[4, 7 + 12] = 0.5 * 0.9                       # row 4: measured waist at the cut pose -> not cutting any more
    e.a1[4, 12] = 0.6
    ready = torch.tensor([False, False, False, False, False, True, False])
    near = torch.tensor([True] * 6 + [False])
    close_to = lambda T: (cur - T).abs().amax(1) < 0.12
    guard = torch.zeros(n, 15)
    distc, d_cut = torch.full((n,), 0.85), torch.full((n,), 0.8)
    m = t._stateless_phase(cur, guard, wind, cut, near, ready, distc, d_cut, close_to)
    assert m.tolist() == [1, 2, 2, 3, 3, 1, 0], m.tolist()
    t.smode = torch.full((n,), 3, dtype=torch.long)    # a different (hidden) history changes nothing
    assert t._stateless_phase(cur, guard, wind, cut, near, ready, distc, d_cut, close_to).tolist() == m.tolist()
