import torch
from gameborn.mc.data import mcdata
from gameborn.mc.items import free_bow, free_sword, revo2_hands
from gameborn.spec import build
from gameborn.structures import build_structure_terrain
from gameborn.tactical import TacticalArenaEnv, TACTICAL_MODES, TACTICAL_OBS


def test_tactical_arena_structures_pbr_arsenal_cpu_rollout():
    terrain = build_structure_terrain(
        mcdata(),
        levels=1,
        kinds=("village_courtyard", "watchtower_climb", "bridge_chasm"),
        pbr=True,
        pbr_subdivide=2,
        seed=0,
    )
    robot = build(
        "g1",
        boxes=terrain.boxes,
        floor=False,
        add=(revo2_hands(articulated=True), free_sword("iron"), free_bow()),
    )
    env = TacticalArenaEnv(robot, terrain, n=7, device="cpu", history=4, seed=0)
    # Assign all 7 tactical modes explicitly (1 env per mode!)
    env.mode[:] = torch.arange(len(TACTICAL_MODES))
    o, _ = env._observe()
    assert o.shape == (7, env.obs_dim)
    assert torch.isfinite(o).all()

    for step_i in range(20):
        act = torch.zeros(7, env.act_dim)
        # Close right grip first 10 ticks, open next 10 ticks (exercises sword grasp, bow draw/release, throw, climb!)
        act[:, -2] = 1.0 if step_i < 10 else -1.0
        act[:, -1] = 1.0 if step_i < 10 else -1.0
        obs, priv, rew, done, timeout = env.step(act)
        assert torch.isfinite(obs).all(), f"NaN/Inf in obs at step {step_i}"
        assert torch.isfinite(priv).all() and torch.isfinite(rew).all(), f"NaN/Inf in rew at step {step_i}"
