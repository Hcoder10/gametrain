import torch
from gameborn.mc.data import mcdata
from gameborn.mc.items import free_sword, revo2_hands
from gameborn.spec import build
from gameborn.structures import build_structure_terrain
from gameborn.tactical import TacticalArenaEnv, TM


def test_scaled_hp_and_health_reactive_retreat_vs_advance():
    terrain = build_structure_terrain(
        mcdata(), levels=1,
        kinds=("village_courtyard", "watchtower_climb", "bridge_chasm"),
        pbr=True, pbr_subdivide=2, pbr_amp=0.45, seed=0,
    )
    # Pure climb_pvp: NO free_bow(), NO throwables — left hand 100% free for 2h sword & climbing!
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=True), free_sword("iron")))
    env = TacticalArenaEnv(robot, terrain, n=12, device="cpu", history=4, seed=0, climb_pvp=True, scale_hp=True)
    assert env.bow is None and env.throw is None
    # Verify only sword (0) and climb (6) modes are sampled
    assert set(env.mode.tolist()).issubset({TM["sword"], TM["climb"]})
    # Verify enemy max HP varies across the scaled range [12, 44]
    assert env.opp_max_hp.min().item() >= 12.0 and env.opp_max_hp.max().item() <= 44.0
    assert (env.opp_max_hp.max() - env.opp_max_hp.min()).item() > 5.0

    # Force sword fighter mode: env 0..5 healthy (90% HP -> should ADVANCE), env 6..11 wounded (20% HP -> should RETREAT!)
    env.mode[:] = TM["sword"]
    env.behaviour[:] = 0
    env.opp_hp[:6] = 0.90 * env.opp_max_hp[:6]
    env.opp_hp[6:] = 0.20 * env.opp_max_hp[6:]
    env.my_hp[:] = 18.0
    act = torch.zeros(12, env.act_dim)
    act[:, -1] = 1.0
    obs, priv, rew, done, to = env.step(act)
    assert torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(rew).all()
    assert env.pvp.advancing[:6].all(), "Healthy enemies must press/advance!"
    assert env.pvp.retreating[6:].all(), "Wounded low-HP enemies must retreat/kite!"


def test_progressive_climb_mode_targets_next_higher_rung():
    terrain = build_structure_terrain(mcdata(), levels=1, kinds=("watchtower_climb",), pbr=True, pbr_subdivide=2, seed=1)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=True), free_sword("iron")))
    env = TacticalArenaEnv(robot, terrain, n=2, device="cpu", history=4, seed=1, climb_pvp=True, scale_hp=True, fixed_mode=TM["climb"])
    tgt_low, top_z = env._next_climb_target()
    # Raise pelvis past lowest rung -> target must advance to a higher rung!
    env.sim.qpos[:, 2] += 0.75
    tgt_hi, _ = env._next_climb_target()
    assert (tgt_hi[:, 2] > tgt_low[:, 2]).all(), f"Expected higher rung target: {tgt_low[:,2]} -> {tgt_hi[:,2]}"
