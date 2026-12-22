"""GeneralSystem1Env: hygiene, command encoding / re-grounding, randomization + held-out split, success checks."""
import inspect
import math
import os
import re
import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (MuJoCo Warp)")

WALKER = "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker_v2.pt"
WALKER_SWORD = "/mnt/win/gameborn_runs/opus55_p2/swordsman/walker_sword.pt"
N = 8


@pytest.fixture(scope="module")
def env():
    from gameborn.general_env import GeneralSystem1Env
    e = GeneralSystem1Env(N, seed=0, scheduler=None, dr=False, obs_noise=False, switch_p=0.0, sword_in_hand=0.0)
    e.reset(seed=0)
    return e


def _H(env, p):
    """World points (n, 3) -> heading frame of each world's pelvis."""
    from gameborn.env import yaw_of
    from gameborn.general_env import _rotz
    return _rotz(-yaw_of(env.qpos[:, 3:7]), p - env.qpos[:, :3])


def _zero(env):
    a = torch.zeros(env.n, 41, device=env.dev)
    a[:, :29] = env.filter.body
    a[:, 29:] = env.filter.hand * 2 - 1
    return a


def _fresh(env, seed=0):
    env.reset(seed=seed)
    return env


def test_model_has_no_equalities_and_env_never_writes_robot_or_item_state(env):
    from gameborn import general_env as G
    assert env.robot.model.neq == 0
    src = inspect.getsource(G.GeneralSystem1Env)
    # every qpos/qvel write in the env lives in _reset (episode start); xfrc_applied is never written
    methods = {nm: inspect.getsource(fn) for nm, fn in inspect.getmembers(G.GeneralSystem1Env, inspect.isfunction)
               if fn.__qualname__.startswith("GeneralSystem1Env.")}
    writers = [nm for nm, s in methods.items() if re.search(r"self\.(qpos|qvel)\[[^\]]*\]\s*(\+|-|\*)?=(?!=)", s)]
    assert writers == ["_reset"], writers
    assert "xfrc" not in src.replace("self.xfrc = wp.to_torch(sd.xfrc_applied)", "")
    _fresh(env, 1)
    for _ in range(10):
        env.step(_zero(env))
    assert float(env.xfrc.abs().max()) == 0.0


def test_encode_layout_and_heading_frame(env):
    from gameborn.commands import CommandSpec, Mode, encode_commands
    from gameborn import general_scene as gs
    from gameborn.general_env import _rotz
    from gameborn.env import yaw_of
    _fresh(env, 2)
    n, dev = env.n, env.dev
    root = env.qpos[:, :3].clone()
    yaw = yaw_of(env.qpos[:, 3:7])
    # MOVE to a raw point 1.2 m ahead-left in each robot's own heading frame
    off = torch.tensor([1.2, 0.5, 0.0], device=dev).expand(n, 3)
    pt = root + _rotz(yaw, off)
    pt[:, 2] = 0.0
    specs = [CommandSpec.move(point=tuple(pt[i].tolist())) for i in range(n)]
    v = encode_commands(env, specs)
    assert v.shape == (n, 32)
    assert torch.allclose(v[:, 0:6], torch.nn.functional.one_hot(torch.zeros(n, dtype=torch.long, device=dev), 6).float())
    assert torch.allclose(v[:, 6:8], off[:, :2], atol=1e-4)
    assert torch.allclose(v[:, 8], -root[:, 2], atol=1e-4)
    ang = math.atan2(0.5, 1.2)
    assert torch.allclose(v[:, 14], torch.full((n,), math.cos(ang), device=dev), atol=1e-4)
    assert torch.allclose(v[:, 15], torch.full((n,), math.sin(ang), device=dev), atol=1e-4)
    assert (v[:, 31] == 1).all() and (v[:, 27] == 1).all()
    # STRIKE the pig after MOVING it to a known spot in each robot's frame (the vector follows the entity)
    env.mv_speed[:] = 0.0
    want = torch.tensor([1.5, -0.3, 0.0], device=dev).expand(n, 3)
    env.mv_pos[:, 0] = (root + _rotz(yaw, want))[:, :2]
    env.mv_yaw[:, 0] = yaw + 0.3
    env.mv_vel[:, 0] = _rotz(yaw, torch.tensor([0.4, 0.1], device=dev).expand(n, 2))
    v = encode_commands(env, CommandSpec.strike("pig", arc="overhead"))
    assert torch.allclose(v[:, 6:8], want[:, :2], atol=1e-4)
    assert torch.allclose(v[:, 8], gs.PIG_Z - root[:, 2], atol=1e-4)
    assert torch.allclose(v[:, 12:14], torch.tensor([0.4, 0.1], device=dev).expand(n, 2), atol=1e-4)
    assert (v[:, 2] == 1).all() and (v[:, 24] == 1).all() and (v[:, 22:24] == 0).all()
    assert torch.allclose(v[:, 18:21], torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3))
    assert torch.allclose(v[:, 25], torch.full((n,), -1.0, device=dev), atol=1e-5)   # from behind
    # the desired standing point is behind the pig: pig + 0.85 m along (pig yaw + pi)
    behind = env.mv_pos[:, 0] + 0.85 * torch.stack([torch.cos(env.mv_yaw[:, 0] + math.pi), torch.sin(env.mv_yaw[:, 0] + math.pi)], 1)
    exp = _H(env, torch.cat([behind, torch.zeros(n, 1, device=dev)], 1))
    assert torch.allclose(v[:, 9:12], exp, atol=1e-4)
    # PICK pork -> furnace top: p0 item, p1 slot centre, n = into the furnace, size = item half extent, phase FULL
    v = encode_commands(env, CommandSpec.pick("pork", "furnace_top"))
    ctr, half, syaw = env.slot_box("furnace_top")
    assert torch.allclose(v[:, 6:9], _H(env, env.entity_pos("pork")), atol=1e-4)
    assert torch.allclose(v[:, 9:12], _H(env, ctr), atol=1e-4)
    into = torch.stack([-torch.cos(syaw), -torch.sin(syaw), torch.zeros_like(syaw)], 1)
    assert torch.allclose(v[:, 18:21], _rotz(-yaw, into), atol=1e-4)
    assert torch.allclose(v[:, 17], env.item_half("pork").amax(1), atol=1e-6)
    assert (v[:, 27] == 1).all() and (v[:, 1] == 1).all()
    v = encode_commands(env, CommandSpec.pick("pork"))
    assert (v[:, 28] == 1).all() and (v[:, 9:12] == 0).all()
    # PUSH door: contact = push bar of the active door, default angle 1.2
    v = encode_commands(env, CommandSpec.push("door"))
    bar = env.site[torch.arange(n, device=dev), env.s_door_bar[env.door_side]]
    assert torch.allclose(v[:, 6:9], _H(env, bar), atol=1e-4) and torch.allclose(v[:, 21], torch.full((n,), 1.2, device=dev))
    # CLIMB ladder up: p1 = top landing at 3 x rise; dist = rise; sign +1; down: sign -1
    v = encode_commands(env, CommandSpec.climb("ladder"))
    si = env.stair_info()
    assert torch.allclose(v[:, 9:12], _H(env, si["top3"]), atol=1e-4) and torch.allclose(v[:, 21], env.rise)
    assert torch.allclose(si["top3"][:, 2], 3 * env.rise)
    assert (encode_commands(env, CommandSpec.climb("stair", -1))[:, 31] == -1).all()
    # HOLD: only the mode and an identity heading
    v = encode_commands(env, CommandSpec.hold())
    assert (v[:, 5] == 1).all() and (v[:, 14] == 1).all() and v[:, 6:14].abs().max() == 0 and v[:, 31].abs().max() == 0
    # encode_commands with explicit specs does not change the env's own commands
    assert all(s.mode == Mode.HOLD for s in env.cmd_spec)


def test_regrounding_tracks_a_moving_entity_without_reissuing(env):
    from gameborn.commands import CommandSpec
    _fresh(env, 3)
    env.mv_beh[:, 0] = 2          # circle the robot
    env.mv_speed[:, 0] = 0.8
    env.set_command(torch.ones(env.n, dtype=torch.bool, device=env.dev), CommandSpec.strike("pig"))
    cid = env.cmd_id.clone()
    first = None
    for i in range(12):
        o, r, d, info = env.step(_zero(env))
        hit = torch.cat([env.mv_pos[:, 0], torch.full((env.n, 1), 0.36, device=env.dev)], 1)
        ok = ~info["reset"]
        assert torch.allclose(env.cmd_vec_clean[ok, 6:9], _H(env, hit)[ok], atol=1e-4)
        assert torch.allclose(o[ok, 198:230], env.cmd_vec[ok])
        first = env.cmd_vec_clean[:, 6:9].clone() if first is None else first
    assert (env.cmd_id == cid).all(), "no command was re-issued"
    assert (env.cmd_vec_clean[:, 6:9] - first).norm(dim=1).max() > 0.05, "the target moved and the vector followed"


def test_set_command_mid_episode_touches_no_state(env):
    from gameborn.commands import CommandSpec, parse_command
    _fresh(env, 4)
    for _ in range(5):
        env.step(_zero(env))
    snap = [t.clone() for t in (env.qpos, env.qvel, env.ctrl, env.mocap_pos, env.mocap_quat, env.filter.body, env.filter.hand)]
    mask = torch.zeros(env.n, dtype=torch.bool, device=env.dev)
    mask[::2] = True
    env.set_command(mask, CommandSpec.pick("coal", "furnace_bottom"))
    env.set_command([1, 3], [CommandSpec.move("door"), parse_command("swing your sword at the zombie")[0]])
    env.set_command(torch.tensor([5, 7], device=env.dev), CommandSpec.climb("ladder"))
    for a, b in zip(snap, (env.qpos, env.qvel, env.ctrl, env.mocap_pos, env.mocap_quat, env.filter.body, env.filter.hand)):
        assert torch.equal(a, b)
    assert env.cmd_spec[0].dst == "furnace_bottom" and env.cmd_spec[1].target == "door" and env.cmd_spec[3].target == "opponent"
    assert int(env.c["mode"][7]) == 4 and int(env.c["mode"][6]) == 1


def test_randomization_by_seed_and_disjoint_heldout_split(env):
    from gameborn.general_env import FXI, HELDOUT, HELDOUT_SEED0, ITEMS
    def params():
        return dict(fx=env.fx_pos.clone(), dz=env.fx_dz.clone(), rise=env.rise.clone(), half=env.item_halfs.clone(),
                    mass=env.item_mass.clone(), mv=env.mv_pos.clone(), door=env.door_side.clone(), q=env.qpos.clone())
    env.reset(seed=11)
    a = params()
    env.reset(seed=11)
    b = params()
    env.reset(seed=12)
    c = params()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    assert not torch.equal(a["fx"], c["fx"]) and not torch.equal(a["half"], c["half"])
    assert (a["fx"][:, :, :2] - a["fx"][:1, :, :2]).abs().max() > 0.1, "worlds differ from each other"

    def inband(x, key):
        lo, hi = HELDOUT[key]
        return (x >= lo - 1e-6) & (x <= hi + 1e-6)
    side = 2 * env.item_halfs[:, :, 0]
    for x, key in ((env.fx_dz[:, FXI["furnace"]], "furnace_dz"), (env.fx_dz[:, FXI["table"]], "support_h"),
                   (env.rise, "rise"), (side, "item_side"), (env.fx_dz[:, FXI["chest"]], "chest_dz")):
        assert not inband(x, key).any(), key
    with pytest.raises(AssertionError):
        env.reset(seed=HELDOUT_SEED0 + 5)
    env.heldout, env.split = True, "heldout"
    try:
        env.reset(seed=11)
        assert env.seed >= HELDOUT_SEED0
        side = 2 * env.item_halfs[:, :, 0]
        for x, key in ((env.fx_dz[:, FXI["furnace"]], "furnace_dz"), (env.fx_dz[:, FXI["table"]], "support_h"),
                       (env.fx_dz[:, FXI["pedestal"]], "support_h"), (env.rise, "rise"), (side, "item_side"),
                       (env.fx_dz[:, FXI["chest"]], "chest_dz"), (env.fx_dz[:, FXI["gap"]], "gap_dz")):
            assert inband(x, key).all(), key
        assert not torch.equal(env.fx_pos, a["fx"])
    finally:
        env.heldout, env.split = False, "train"
        env.reset(seed=0)


def _put_item_in_slot(env, item, slot):
    """TEST STATE CONSTRUCTION (as a reset would): the item resting on the slot floor, centred."""
    from gameborn.general_env import ITEMS
    ctr, half, yaw = env.slot_box(slot)
    i = ITEMS.index(item)
    a = env.item_qadr[i]
    h = env.item_halfs[:, i, 2]
    env.qpos[:, a:a + 2] = ctr[:, :2]
    env.qpos[:, a + 2] = ctr[:, 2] - half[:, 2] + h + 0.002
    env.qpos[:, a + 3:a + 7] = torch.tensor([1.0, 0, 0, 0], device=env.dev)
    env.qvel[:, env.item_vadr[i]:env.item_vadr[i] + 6] = 0.0
    env._kinematics()


@pytest.mark.parametrize("slot", ["furnace_top", "gap"])
def test_pick_done_only_when_resting_in_slot_and_released(env, slot):
    from gameborn.commands import CommandSpec
    _fresh(env, 5)
    _put_item_in_slot(env, "pork", slot)
    all_ = torch.ones(env.n, dtype=torch.bool, device=env.dev)
    env.set_command(all_, CommandSpec.pick("pork", slot))
    done = torch.zeros(env.n, dtype=torch.bool, device=env.dev)
    for i in range(35):
        o, r, d, info = env.step(_zero(env))
        done |= info["cmd_done"] & ~info["reset"]
        if i < 20:
            assert not info["cmd_done"].any(), "needs 0.5 s at rest, released"
    assert done.all(), done
    # same state but a hand is (reported) touching the item: never done (an item touching the slot while held)
    _fresh(env, 5)
    _put_item_in_slot(env, "pork", slot)
    real = env._contacts

    def held_contacts(self):
        real()
        self.hand_item[:, 1, 0] = True
    env._contacts = types.MethodType(held_contacts, env)
    try:
        env.set_command(all_, CommandSpec.pick("pork", slot))
        for _ in range(32):
            o, r, d, info = env.step(_zero(env))
            assert not info["cmd_done"].any()
    finally:
        del env._contacts
    # an item resting OUTSIDE the slot is not done either (it is where reset put it)
    _fresh(env, 5)
    env.set_command(all_, CommandSpec.pick("pork", slot))
    for _ in range(30):
        o, r, d, info = env.step(_zero(env))
        assert not info["cmd_done"].any()


def test_grasp_only_rule(env):
    """GRASP_ONLY = lifted >= 8 cm off its start support, in hand contact, touching nothing else, for 1 s. The lifted /
    contact state is injected (rule test); a resting item with hand contact but no lift is never done."""
    from gameborn.commands import CommandSpec
    _fresh(env, 6)
    all_ = torch.ones(env.n, dtype=torch.bool, device=env.dev)
    real = env._contacts

    def touching(self):
        real()
        self.hand_item[:, 0, 2] = True
        self.item_other[:, 2] = False
    env._contacts = types.MethodType(touching, env)
    try:
        env.set_command(all_, CommandSpec.pick("ore"))
        for _ in range(30):
            o, r, d, info = env.step(_zero(env))
            assert not info["cmd_done"].any(), "resting item (lift 0) is not grasped"
        _fresh(env, 6)
        env.set_command(all_, CommandSpec.pick("ore"))
        env.sup0[:] = env.entity_pos("ore")[:, 2] - env.item_halfs[:, 2, 2] - 0.10   # as if lifted 10 cm
        hits = []
        for i in range(55):
            o, r, d, info = env.step(_zero(env))
            hits.append(info["cmd_done"] & ~info["reset"])
        assert not torch.stack(hits[:45]).any(), "needs 1 s"
        assert torch.stack(hits).any(0).all()
    finally:
        del env._contacts


def test_strike_done_only_on_hit_registration(env):
    from gameborn.commands import CommandSpec
    _fresh(env, 7)
    real = env._register_hits
    all_ = torch.ones(env.n, dtype=torch.bool, device=env.dev)
    env.set_command(all_, CommandSpec.strike("pig"))
    for _ in range(30):                               # nobody swings: no hit, not done
        o, r, d, info = env.step(_zero(env))
        assert not info["cmd_done"].any() and int(env.hits.sum()) == 0

    def fake(self, *a):
        hit, gap = real(*a)
        hit = hit.clone()
        hit[0, 0] = True                              # a registered hit on the PIG in world 0
        return hit, gap
    env._register_hits = types.MethodType(fake, env)
    try:
        env.set_command(all_, CommandSpec.strike("pig"))
        env.set_command([1], CommandSpec.strike("opponent"))
        o, r, d, info = env.step(_zero(env))
        assert bool(info["cmd_done"][0]) and not info["cmd_done"][1:].any()
    finally:
        del env._register_hits


def test_scripted_real_slash_registers_a_strike_on_the_log(env):
    """Physical positive: sword closed in the right hand (reset state), the log placed 0.85 m in front of the robot
    (fixture pose, as at reset), a scripted full-body slash through the safety filter registers real hits."""
    from gameborn.commands import CommandSpec
    from gameborn.env import yaw_of
    from gameborn.general_env import FXI, NB
    from gameborn.real_env import SWORD_HOLD_CMD
    if not os.path.exists(WALKER_SWORD):
        pytest.skip("walker_sword checkpoint not on this machine")
    from gameborn.wbc import UPPER, WalkerWBC
    env.sword_in_hand = 1.0
    try:
        _fresh(env, 8)
    finally:
        env.sword_in_hand = 0.0
    assert env.sword_held().all()
    yaw = yaw_of(env.qpos[:, 3:7])
    lp = env.qpos[:, :3].clone()
    lp[:, 0] += 0.85 * torch.cos(yaw)
    lp[:, 1] += 0.85 * torch.sin(yaw)
    lp[:, 2] = 0.0
    env.fx_pos[:, FXI["log"]] = lp
    env.mocap_pos[:, env.mocap["log"]] = lp
    env._dirty = True
    env._kinematics()
    env._refresh()
    env.set_command(torch.ones(env.n, dtype=torch.bool, device=env.dev), CommandSpec.strike("log"))
    w = WalkerWBC(env, WALKER_SWORD)
    w.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev))
    UP = torch.tensor(UPPER, device=env.dev)
    J = list(env.robot.joint_names)
    dq, sc = env.default_q, env.scale

    def act(pose):
        a = env.sw_arm_a.clone()
        for k, v in pose.items():
            a[J.index(k)] = (v - dq[J.index(k)]) / sc[J.index(k)]
        return a
    # waist-led wind-up / cut, 12 steps each (measured 8/8 worlds register a real hit with this script)
    wind = act({"right_shoulder_pitch_joint": 1.0, "right_elbow_joint": 0.3, "waist_yaw_joint": 0.6, "right_shoulder_roll_joint": -0.7})
    cut = act({"right_shoulder_pitch_joint": -0.6, "right_elbow_joint": 0.9, "waist_yaw_joint": -0.5, "right_shoulder_roll_joint": 0.0})
    a = torch.zeros(env.n, 41, device=env.dev)
    a[:, 35:41] = torch.tensor(SWORD_HOLD_CMD, device=env.dev)
    a[:, :NB] = env.filter.body
    done = torch.zeros(env.n, dtype=torch.bool, device=env.dev)
    for i in range(60):
        tgt = wind if (i // 12) % 2 == 0 else cut
        delta = tgt - a[:, :NB]
        moving = (delta.abs() > 1e-6).sum(1, keepdim=True).clamp(min=1)
        step = 0.08 * (NB / moving).sqrt()
        a[:, :NB] = a[:, :NB] + torch.maximum(torch.minimum(delta, step), -step)
        aa = w.act(torch.zeros(env.n, 2, device=env.dev), yaw_of(env.qpos[:, 3:7]), a[:, UP], a[:, 29:])
        o, r, d, info = env.step(aa)
        done |= info["cmd_done_event"] & ~info["reset"]
    assert int(done.sum()) >= env.n // 2, f"a real slash should register a strike (STRIKE done): {done.tolist()}"
    assert int(env.hits[:, :2].sum()) == 0, "no phantom hits on the movers"


def test_push_done_by_hinge_angle(env):
    from gameborn.commands import CommandSpec
    _fresh(env, 9)
    ar = torch.arange(env.n, device=env.dev)
    q = env.door_q[env.door_side]
    env.qpos[ar[:4], q[:4]] = 1.3                      # TEST STATE: doors 0-3 already swung open, 4-7 closed
    env.qpos[ar[4:], q[4:]] = 0.3
    env._kinematics()
    env.set_command(torch.ones(env.n, dtype=torch.bool, device=env.dev), CommandSpec.push("door"))
    o, r, d, info = env.step(_zero(env))
    # Phase 4: an open leaf alone is not enough -- the robot's arm never touched it since the command started
    assert not info["cmd_done"].any() and not info["push_touch"].any()
    env.push_credit[:] = True                           # TEST STATE: as if a hand had pushed the (closed) leaf
    o, r, d, info = env.step(_zero(env))
    assert info["cmd_done"][:4].all() and not info["cmd_done"][4:].any()
    _fresh(env, 9)
    env.qpos[:4, env.lid_q] = 1.9
    env.qpos[4:, env.lid_q] = 0.0
    env._kinematics()
    env.set_command(torch.ones(env.n, dtype=torch.bool, device=env.dev), CommandSpec.push("chest_lid"))
    o, r, d, info = env.step(_zero(env))
    assert not info["cmd_done"].any()
    env.push_credit[:] = True
    o, r, d, info = env.step(_zero(env))
    assert info["cmd_done"][:4].all() and not info["cmd_done"][4:].any()
    # a new command clears the touch flag
    env.set_command(torch.ones(env.n, dtype=torch.bool, device=env.dev), CommandSpec.push("chest_lid"))
    assert not env.leaf_touch.any() and not env.push_credit.any()


def test_move_done_position_and_flank_bearing(env):
    from gameborn.commands import CommandSpec
    from gameborn.env import yaw_of
    _fresh(env, 10)
    n, dev = env.n, env.dev
    root = env.qpos[:, :3]
    near = [CommandSpec.move(point=(float(root[i, 0]) + 0.1, float(root[i, 1]), 0.0)) for i in range(n)]
    env.set_command(torch.ones(n, dtype=torch.bool, device=dev), near)
    o, r, d, info = env.step(_zero(env))
    assert info["cmd_done"].all()
    far = [CommandSpec.move(point=(float(root[i, 0]) + 2.0, float(root[i, 1]), 0.0)) for i in range(n)]
    env.set_command(torch.ones(n, dtype=torch.bool, device=dev), far)
    o, r, d, info = env.step(_zero(env))
    assert not info["cmd_done"].any()
    # flank: the robot stands exactly BEHIND a still pig -> "approach from behind" done, "from the front" not
    env.mv_speed[:] = 0.0
    py = env.mv_yaw[:, 0]
    env.mv_pos[:, 0] = env.qpos[:, :2] + 0.9 * torch.stack([torch.cos(py), torch.sin(py)], 1)
    env.set_command(torch.ones(n, dtype=torch.bool, device=dev), CommandSpec.move("pig", approach=math.pi))
    o, r, d, info = env.step(_zero(env))
    assert info["cmd_done"].all()
    env.set_command(torch.ones(n, dtype=torch.bool, device=dev), CommandSpec.move("pig", approach=0.0))
    o, r, d, info = env.step(_zero(env))
    assert not info["cmd_done"].any()


def _walker(env):
    if not os.path.exists(WALKER):
        pytest.skip("walker_v2 checkpoint not on this machine")
    from gameborn.wbc import WalkerWBC
    return WalkerWBC(env, WALKER)


def test_climb_and_hold_done_when_standing_on_the_tread(env):
    """Robots reset STANDING on tread 1 (state construction) and balanced by walker_v2 at zero velocity: CLIMB(stair, up)
    is done after 1 s on the tread, CLIMB(ladder) is not; HOLD is done after 1 s upright and still."""
    from gameborn.commands import CommandSpec
    from gameborn.env import yaw_of
    w = _walker(env)
    _fresh(env, 12)
    si = env.stair_info()
    t1 = si["top1"]
    yaw = si["yaw"] + math.pi
    env.qpos[:, 0:2] = t1[:, :2]
    env.qpos[:, 2] += env.rise + 0.01
    env.qpos[:, 3], env.qpos[:, 4], env.qpos[:, 5], env.qpos[:, 6] = torch.cos(yaw / 2), 0.0, 0.0, torch.sin(yaw / 2)
    env._kinematics()
    w.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev))
    w.stand = w.stand + env.rise[:, None]           # its flat-ground height scan, referenced to the tread it stands on
    half = env.n // 2
    env.set_command(torch.arange(half), CommandSpec.climb("stair"))
    env.set_command(torch.arange(half, env.n), CommandSpec.climb("ladder"))
    done = torch.zeros(env.n, dtype=torch.bool, device=env.dev)
    fell = torch.zeros_like(done)
    for _ in range(60):
        a = w.act(torch.zeros(env.n, 2, device=env.dev), yaw_of(env.qpos[:, 3:7]), None, -torch.ones(env.n, 12, device=env.dev))
        o, r, d, info = env.step(a)
        done |= info["cmd_done"] & ~info["reset"]
        fell |= info["fell"]
    ok = ~fell
    assert ok[:half].sum() >= half // 2, "walker should stand on the tread"
    assert done[:half][ok[:half]].all() and not done[half:].any()
    env.set_command(torch.ones(env.n, dtype=torch.bool, device=env.dev), CommandSpec.hold())
    done[:] = False
    for _ in range(55):
        a = w.act(torch.zeros(env.n, 2, device=env.dev), yaw_of(env.qpos[:, 3:7]), None, -torch.ones(env.n, 12, device=env.dev))
        o, r, d, info = env.step(a)
        done |= info["cmd_done"] & ~info["reset"]
        fell |= info["fell"]
    assert done[~fell].all()


def test_scheduler_switches_on_done_without_state_writes(env):
    from gameborn.commands import Mode
    env.scheduler, env.chain_names = "chain", ("E_store",)
    try:
        _fresh(env, 13)
        assert all(s.mode == Mode.PUSH_PULL_OPEN for s in env.cmd_spec)
        env.qpos[:, env.lid_q] = 1.9                     # TEST STATE: the lids already open -> PUSH done at once
        env._kinematics()
        env.push_credit[:] = True                        # TEST STATE: ... and the hand pushed the lid (Phase-4 rule)
        cid = env.cmd_id.clone()
        o, r, d, info = env.step(_zero(env))
        assert info["cmd_done"].all() and (info["cmd_mode"] == int(Mode.PUSH_PULL_OPEN)).all()
        assert (env.cmd_id == cid + 1).all()
        assert all(s.mode == Mode.PICK_AND_PLACE and s.src == "plank" and s.dst == "chest_interior" for s in env.cmd_spec)
        assert (o[:, 198 + 1] == 1).all(), "the next obs carries the new mode"
        # the scheduler itself never writes state
        snap = [t.clone() for t in (env.qpos, env.qvel, env.mocap_pos)]
        env.cmd_done[:] = True
        env._schedule(torch.zeros(env.n, dtype=torch.bool, device=env.dev))
        for a, b in zip(snap, (env.qpos, env.qvel, env.mocap_pos)):
            assert torch.equal(a, b)
    finally:
        env.scheduler, env.chain_names = None, tuple(env.chain_lib)
        env.reset(seed=0)


def test_obs_layout(env):
    _fresh(env, 14)
    o, r, d, info = env.step(_zero(env))
    assert o.shape == (env.n, env.obs_dim) and env.obs_dim == 230 and env.priv.shape == (env.n, 240)
    assert env.obs_slices["cmd"] == (198, 230) and env.hist.shape == (env.n, env.history, 230)
    assert torch.isfinite(o).all()
    for k in ("cmd_progress", "cmd_done", "cmd_failed", "cmd_fail_reason", "act_rms", "foot_slip", "tilt",
              "touch_finger_max", "touch_palm_max", "body_contact", "fell", "filter_sat", "cmd_id", "cmd_mode"):
        assert k in info and info[k].shape[0] == env.n, k


def test_per_world_item_sizes_and_masses_are_physical(env):
    """Item sizes vary per world through batched geom_size/aabb/rbound: each item comes to rest at its OWN half height
    above its support (floor or riser cap); masses are the sampled ones (x DR scale = 1 here)."""
    from gameborn.general_env import ITEM_MASS, NI
    _fresh(env, 15)
    for _ in range(15):
        env.step(_zero(env))
    ip = env.item_pos_i()
    err = ip[..., 2] - env.support_height(ip[..., :2]) - env.item_halfs[..., 2]
    ok = ~((env.steps < 15)[:, None].expand_as(err))          # skip worlds that fell and reset meanwhile
    assert err[ok].abs().max() < 0.003, err
    assert float(env.item_halfs[..., 2].max() - env.item_halfs[..., 2].min()) > 0.005
    m = env.sim.body_mass[:, env.item_body[:NI]]
    assert torch.allclose(m, env.item_mass, atol=1e-6)
    assert float(m.min()) >= ITEM_MASS[0] - 1e-6 and float(m.max()) <= ITEM_MASS[1] + 1e-6


# ================================================================================================ Phase 4 (D4) env fixes
def test_mover_opening_the_door_never_credits_push(env):
    """Regression (Phase-3 false positive): a kinematic mover (the pig) walks through the door and swings the leaf open
    while the robot stands >= 1.8 m away (walker_v2, zero velocity): PUSH door must NOT be done."""
    from gameborn.commands import CommandSpec
    from gameborn.env import yaw_of
    from gameborn.general_env import FXI, _rotz
    w = _walker(env)
    _fresh(env, 21)
    n, dev = env.n, env.dev
    w.reset(torch.ones(n, dtype=torch.bool, device=dev))
    dpos, dyaw = env.fx_pos[:, FXI["door"]], env.fx_yaw[:, FXI["door"]]
    far = (env.qpos[:, :2] - dpos[:, :2]).norm(dim=1) > 1.8
    assert int(far.sum()) >= 2, "need worlds with the robot far from the door"
    env.set_command(torch.ones(n, dtype=torch.bool, device=dev), CommandSpec.push("door"))
    env.mv_speed[:] = 0.0
    env.mv_yaw[:, 0] = dyaw + math.pi                   # walking along the door's -x axis (the opening direction)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    touched = torch.zeros_like(done)
    amax = torch.zeros(n, device=dev)
    fell = torch.zeros_like(done)
    T = 150
    for t in range(T):
        xl = 0.9 - 2.4 * t / T                          # door-local x: front (+0.9) -> through -> behind (-1.5)
        loc = torch.stack([torch.full((n,), xl, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)], 1)
        env.mv_pos[:, 0] = dpos[:, :2] + _rotz(dyaw, loc)[:, :2]      # TEST STATE: scripted kinematic mover path
        a = w.act(torch.zeros(n, 2, device=dev), yaw_of(env.qpos[:, 3:7]), None, -torch.ones(n, 12, device=dev))
        o, r, d, info = env.step(a)
        fell |= info["fell"]
        done |= info["cmd_done"] & ~info["reset"]
        touched |= info["push_touch"]
        amax = torch.maximum(amax, env.door_angle())
    ok = far & ~fell
    print(f"mover-door: worlds far+upright {int(ok.sum())}/{n}, max leaf angle {[round(x, 2) for x in amax[ok].tolist()]}, "
          f"robot-door dist {[round(x, 2) for x in (env.qpos[:, :2] - dpos[:, :2]).norm(dim=1)[ok].tolist()]}")
    assert int(ok.sum()) >= 2
    assert (amax[ok] >= 1.2).all(), f"the mover should really swing the door open: {amax[ok].tolist()}"
    assert not done[ok].any(), "a mover-opened door must never credit PUSH"
    assert not touched[ok].any()


def test_fall_split_topple_vs_collision_end(env):
    """fell = fell_topple | collision_end; a tilted robot is a topple, sustained upright body contact a collision-end."""
    import types
    from gameborn.general_env import FALL_KINDS
    _fresh(env, 22)
    n, dev = env.n, env.dev
    half = n // 2
    orig = env._contacts

    def forced(self):
        orig()
        self.body_touch[half:] = True                    # TEST STATE: sustained (upright) body contact, worlds half..n
    env._contacts = types.MethodType(forced, env)
    try:
        ang = 1.2                                          # TEST STATE: worlds 0..half-1 pitched 69 deg
        env.qpos[:half, 3], env.qpos[:half, 4], env.qpos[:half, 5], env.qpos[:half, 6] = math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0
        env._kinematics()
        top = torch.zeros(n, dtype=torch.bool, device=dev)
        col = torch.zeros_like(top)
        fell = torch.zeros_like(top)
        for _ in range(20):
            o, r, d, info = env.step(_zero(env))
            top |= info["fell_topple"]
            col |= info["collision_end"]
            fell |= info["fell"]
            assert (info["fell"] == (info["fell_topple"] | info["collision_end"])).all()
            assert not (info["fell_topple"] & info["collision_end"]).any()
        assert top[:half].all() and not col[:half].any()
        assert col[half:].all() and not top[half:].any()
        assert fell.all()
        st = env.pop_stats()
        assert FALL_KINDS == ("none", "topple", "collision_end")
        assert "fall_split:HOLD" in st and abs(sum(st["fall_split:HOLD"]) - st["HOLD"][1]) < 1e-6
    finally:
        env._contacts = orig


def test_pick_hand_selection_and_sword_in_hand(env):
    """PICK hand: auto = LEFT while the sword is held, else RIGHT; slot 31 of a PICK row = +1 right / -1 left;
    hand='right' with the sword in hand is invalid (sword_in_hand) unless release_sword=True."""
    from gameborn import general_env as G
    from gameborn.commands import CommandSpec
    n, dev = env.n, env.dev
    _fresh(env, 23)
    allm = torch.ones(n, dtype=torch.bool, device=dev)
    sw = env.sword_held()
    env.set_command(allm, CommandSpec.pick("pork", "furnace_top"))
    v = env.encode_current()
    assert (env.c["hand"] == torch.where(sw, 0, 1)).all()
    assert (v[:, 31] == torch.where(sw, -1.0, 1.0)).all()
    assert not env.cmd_failed.any()
    env.set_command(allm, CommandSpec.pick("pork", "furnace_top", hand="left"))
    assert (env.encode_current()[:, 31] == -1.0).all() and not env.cmd_failed.any()
    env.set_command(allm, CommandSpec.pick("pork", "furnace_top", hand="right"))
    assert (env.cmd_failed == sw).all() and (env.cmd_reason[sw] == G.R_SWORD_IN_HAND).all()
    env.set_command(allm, CommandSpec.pick("pork", "furnace_top", hand="right", release_sword=True))
    assert not env.cmd_failed.any()
    # non-PICK rows keep the Phase-3 slot-31 values
    env.set_command(allm, CommandSpec.push("door"))
    assert (env.encode_current()[:, 31] == 1.0).all()
    # the sword-holding fixture variant
    old = G.PICK_LEFT_WITH_SWORD
    try:
        G.PICK_LEFT_WITH_SWORD = False
        env.set_command(allm, CommandSpec.pick("pork", "furnace_top"))
        assert (env.cmd_failed == sw).all()
    finally:
        G.PICK_LEFT_WITH_SWORD = old


G12P = "/mnt/win/gameborn_runs/opus55_s1_general/finisher/g12p/last.pt"


def test_executor_sword_lock_never_opens_the_right_hand():
    """System1Executor pins the right hand to the sword-hold grip while the sword is held (any command, incl. PICK);
    only a command with release_sword=True (System 2's explicit stow / drop) lifts the lock."""
    if not os.path.exists(G12P):
        pytest.skip("g12p checkpoint not on this machine")
    from gameborn.commands import CommandSpec
    from gameborn.general_env import GeneralSystem1Env
    from gameborn.s1_executor import RIGHT_HAND, System1Executor
    e = GeneralSystem1Env(4, seed=3, scheduler=None, dr=False, obs_noise=False, switch_p=0.0, sword_in_hand=1.0)
    e.reset(seed=3)
    assert e.sword_held().all()
    ex = System1Executor(G12P, device="cuda", n=e.n, env=e)
    allm = torch.ones(e.n, dtype=torch.bool, device=e.dev)
    ex.set_command(allm, CommandSpec.pick("pork", "furnace_top"))
    assert (e.c["hand"] == 0).all(), "auto PICK with the sword in hand -> left hand"
    for _ in range(60):
        a = ex.step(e.hist)
        assert torch.allclose(a[:, RIGHT_HAND], ex.sword_hold_raw.expand(e.n, -1))
        o, r, d, info = e.step(a)
        ex.observe(info, d)
    assert e.sword_held().all(), "the sword must stay in the right hand during a PICK"
    ex.set_command(allm, CommandSpec.pick("pork", "furnace_top", hand="right", release_sword=True))
    assert ex._release.all() and not e.cmd_failed.any()
    ex.set_command(allm, CommandSpec.hold())
    assert not ex._release.any()
