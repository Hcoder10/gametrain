"""CLIMB_STEP (climb agent): terrain builder, opt-in LocoEnv flags off by default, the teacher's state-derived phases
(CPU, fake env), and one tiny GeneralSystem1Env smoke (GPU; skipped without CUDA)."""
import inspect
import math
import types

import numpy as np
import pytest
import torch

from gameborn import climb_skill as C


# ---------------------------------------------------------------- terrain
def test_rise_schedule_covers_band():
    r = [C.rise_of_level(l, 8) for l in range(8)]
    assert r == sorted(r) and abs(r[0] - 0.05) < 1e-9 and abs(r[-1] - 0.26) < 1e-9
    assert any(0.10 <= x <= 0.15 for x in r) and any(0.20 <= x <= 0.25 for x in r)


def test_terrain_heights_match_boxes():
    t = C.build_climb_terrain(levels=3, seed=0)
    assert t.heights.shape[0] > 100 and abs(t.cell - C.FINE_CELL) < 1e-9
    rng = np.random.default_rng(0)
    xmax, ymin = t.heights.shape[0] * t.cell, -t.heights.shape[1] * t.cell
    boxes = [b for b in t.boxes if b.half[0] < 50]       # drop the floor slab (top z = 0)
    for _ in range(400):
        x, y = rng.uniform(0.2, xmax - 0.2), rng.uniform(ymin + 0.2, -0.2)
        top = 0.0
        for b in boxes:
            if abs(x - b.center[0]) <= b.half[0] and abs(y - b.center[1]) <= b.half[1]:
                top = max(top, b.center[2] + b.half[2])
        h = float(t.heights[int(x // t.cell), int(-y // t.cell)])
        # cell-centre sampling: a point within one cell of a riser edge may read the neighbour tread
        near_edge = any(abs(abs(x - b.center[0]) - b.half[0]) < t.cell or abs(abs(y - b.center[1]) - b.half[1]) < t.cell
                        for b in boxes)
        assert near_edge or abs(h - top) < 1e-4, (x, y, h, top)


def test_terrain_spawn_and_treads():
    t = C.build_climb_terrain(levels=8, seed=1)
    kinds = list(t.kinds)
    for lvl in range(8):
        rise = C.rise_of_level(lvl, 8)
        z_up = t.spawn[lvl, kinds.index("stairs_up"), 2]
        z_dn = t.spawn[lvl, kinds.index("stairs_down"), 2]
        assert abs(z_up) < 1e-6 and abs(z_dn - 3 * rise) < 0.031    # down tiles start on the 3-rise plateau (+-1 cm jitter)
    # a profile across a stairs_up tile: rises are single steps of ~rise, treads >= 0.28 m
    c = kinds.index("stairs_up")
    sx, sy, _ = t.spawn[6, c]
    xs = np.arange(0, 3.0, t.cell) + sx
    h = np.array([t.heights[int(x // t.cell), int(-sy // t.cell)] for x in xs])
    jumps = np.diff(h)
    big = np.abs(jumps) > 0.01
    assert np.all(np.abs(jumps[big]) < 0.26 + 0.011)
    run = np.diff(np.nonzero(big)[0]) * t.cell
    assert run.min() >= 0.28 - 2 * t.cell


# ---------------------------------------------------------------- opt-in flags are off by default
def test_locoenv_climb_flags_default_off():
    from gameborn.env import LocoEnv
    sig = inspect.signature(LocoEnv.__init__)
    for k in ("body_contact_w", "body_contact_fail", "climb_curr", "stumble_w", "clear_ahead", "apex_w", "stepup_w"):
        assert sig.parameters[k].default == 0.0
        assert getattr(LocoEnv, k) == 0.0
    src = inspect.getsource(LocoEnv._promote)
    assert "if self.climb_curr > 0:" in src           # the original travel rule runs unchanged when off


def test_train_flags_default_off():
    src = open("scripts/train.py").read()
    for flag in ("--climb-terrain", "--body-contact-w", "--body-contact-fail", "--climb-curriculum", "--stumble-w",
                 "--clear-ahead", "--apex-w", "--stepup-w", "--leg-std-init", "--leg-std-min", "--climb-kinds"):
        assert flag in src
    assert 'p.add_argument("--climb-curriculum", type=float, default=0.0' in src
    for f in ("--apex-w", "--stepup-w", "--leg-std-init", "--leg-std-min", "--stumble-w", "--clear-ahead"):
        assert f'p.add_argument("{f}", type=float, default=0.0' in src


# ---------------------------------------------------------------- teacher phases (CPU, fake env)
def _fake(n, root_xy_local, yaw_local, feet_local, rise=0.18, sign=1, ladder=False, stair_yaw=0.7):
    """A stair at (2, 1) with yaw stair_yaw; robot root / feet given in stair-local coordinates."""
    from gameborn.general_env import EID
    O = torch.tensor([2.0, 1.0, 0.0])
    Y = torch.tensor(stair_yaw)
    c, s = math.cos(stair_yaw), math.sin(stair_yaw)
    to_w = lambda x, y: (O[0] + c * x - s * y, O[1] + s * x + c * y)
    qpos = torch.zeros(n, 7)
    rx, ry = to_w(*root_xy_local)
    qpos[:, 0], qpos[:, 1], qpos[:, 2] = rx, ry, 0.75 + rise
    yaw = stair_yaw + yaw_local
    qpos[:, 3], qpos[:, 6] = math.cos(yaw / 2), math.sin(yaw / 2)
    site = torch.zeros(n, 2, 3)
    z0 = 0.03
    for i, (fx, fy, fz) in enumerate(feet_local):
        wx, wy = to_w(fx, fy)
        site[:, i] = torch.tensor([wx, wy, fz + z0])
    env = types.SimpleNamespace(n=n, dev=torch.device("cpu"), qpos=qpos, site=site, feet=torch.tensor([0, 1]), site_z0=z0,
                                fx_pos=O.expand(n, 8, 3).clone(), fx_yaw=Y.expand(n, 8).clone(), rise=torch.full((n,), rise),
                                c={"e0": torch.full((n,), EID["ladder"] if ladder else EID["stair"]),
                                   "sign": torch.full((n,), sign)})
    return env


def _teacher(env):
    from gameborn.general_env import EID, FXI
    from gameborn import general_scene as gs
    from gameborn.env import yaw_of
    t = C.ClimbTeacher.__new__(C.ClimbTeacher)
    t.env, t.dev, t.cfg = env, env.dev, C.ClimbCfg()
    t.EID, t.j = EID, FXI["stair"]
    t.tread_x = [tuple(x) for x in gs.TREAD_X]
    t.half_y, t.front = gs.TREAD_HALF_Y, gs.STAIR_FRONT
    base = types.SimpleNamespace()
    base.root = lambda: (env.qpos[:, :3], yaw_of(env.qpos[:, 3:7]))
    base.approach_cmd = lambda xy, f, back=0.5: (torch.full((env.n, 2), 9.0), f, None, None)   # marker: approach branch
    t.base = base
    t.walker = types.SimpleNamespace(lift=torch.zeros(env.n, 2))
    return t


def _local_v(env, vel):
    Y = float(env.fx_yaw[0, 0])
    c, s = math.cos(Y), math.sin(Y)
    return c * vel[:, 0] + s * vel[:, 1], -s * vel[:, 0] + c * vel[:, 1]


def test_up_far_away_uses_approach():
    env = _fake(1, (2.5, 1.0), 0.3, [(2.5, 1.1, 0.0), (2.5, 0.9, 0.0)])
    v, f = _teacher(env).plan()
    assert torch.allclose(v, torch.full_like(v, 9.0))


def test_up_in_lane_walks_into_the_stair():
    env = _fake(1, (0.75, 0.02), math.pi, [(0.75, 0.1, 0.0), (0.75, -0.08, 0.0)])
    t = _teacher(env)
    v, f = t.plan()
    vx, vy = _local_v(env, v)
    assert bool(t.dbg["lane"][0]) and float(vx[0]) < -0.3 and abs(float(vy[0])) < 0.05


def test_up_on_tread_both_feet_stops():
    r = 0.18
    env = _fake(1, (0.30, 0.0), math.pi, [(0.30, 0.1, r), (0.31, -0.1, r)], rise=r)
    t = _teacher(env)
    v, f = t.plan()
    assert bool(t.dbg["both_on"][0]) and float(v.norm()) < 1e-6


def test_up_one_foot_low_creeps():
    r = 0.18
    env = _fake(1, (0.30, 0.0), math.pi, [(0.30, 0.1, r), (0.55, -0.1, 0.0)], rise=r)
    t = _teacher(env)
    v, f = t.plan()
    vx, _ = _local_v(env, v)
    assert bool(t.dbg["creep"][0]) and -0.3 < float(vx[0]) < -0.1


def test_up_on_stair_never_backs_out_to_the_approach_point():
    r = 0.15   # on tread 1, badly yawed: still the lane branch (no walking back to the base point)
    env = _fake(1, (0.38, 0.05), math.pi + 0.9, [(0.40, 0.1, r), (0.37, -0.1, r)], rise=r)
    t = _teacher(env)
    v, f = t.plan()
    assert bool(t.dbg["lane"][0]) and float(v.norm()) < 5.0


def test_down_pivots_then_walks_off():
    r = 0.2
    env = _fake(1, (0.30, 0.0), math.pi, [(0.30, 0.1, r), (0.30, -0.1, r)], rise=r, sign=-1)
    t = _teacher(env)
    v, f = t.plan()
    assert float(v.norm()) < 1e-6 and abs(float(f[0]) - float(env.fx_yaw[0, 0])) < 1e-5   # facing out first
    env2 = _fake(1, (0.30, 0.0), 0.05, [(0.30, 0.1, r), (0.30, -0.1, r)], rise=r, sign=-1)
    v2, _ = _teacher(env2).plan()
    vx, _ = _local_v(env2, v2)
    assert float(vx[0]) > 0.2


def test_lift_reflex_arms_only_a_swinging_foot_before_an_edge():
    r = 0.20
    # left foot swinging 4 cm up, 0.12 m in front of tread 1's edge; right foot planted
    env = _fake(1, (0.62, 0.0), math.pi, [(0.57, 0.1, 0.04), (0.66, -0.1, 0.0)], rise=r)
    t = _teacher(env)
    t.cfg.lift_max = 0.8
    for _ in range(30):
        t.plan()
    lift = t.walker.lift[0]
    assert float(lift[0]) > 0.5 and float(lift[1]) == 0.0
    t.cfg.lift_max = 0.0
    t.plan()
    assert float(t.walker.lift.abs().max()) == 0.0


def test_down_on_floor_beyond_landing_stands():
    env = _fake(1, (0.95, 0.0), 0.0, [(0.95, 0.1, 0.0), (0.95, -0.1, 0.0)], sign=-1)
    v, _ = _teacher(env).plan()
    assert float(v.norm()) < 1e-6


# ---------------------------------------------------------------- tiny GeneralSystem1Env smoke (GPU)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_teacher_in_general_env_reads_never_writes():
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    env = GeneralSystem1Env(2, seed=5, split="train", scheduler=None, episode_s=10.0, sword_in_hand=0.0)
    env.reset(seed=5)
    assert env.robot.model.neq == 0
    m = torch.ones(2, dtype=torch.bool, device=env.dev)
    env.set_command(m, CommandSpec.climb("stair", 1))
    t = C.ClimbTeacher(env)
    t.reset(m)
    for _ in range(5):
        q0, v0 = env.qpos.clone(), env.qvel.clone()
        a = t.act(env)
        assert torch.equal(q0, env.qpos) and torch.equal(v0, env.qvel)   # act reads state, never writes it
        assert a.shape == (2, 41) and torch.isfinite(a).all()
        env.step(a)
