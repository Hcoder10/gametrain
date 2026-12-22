

def test_grip_set_from_outside_survives_stale_palms():
    """A hanging start sets a grip while the palm positions are still the last episode's: it must not tear on the
    first tick (it did from x20 on, so every hanging start began as a fall)."""
    import torch
    from gameborn.hands import Grip
    holds = torch.tensor([[[[0.0, -0.3, 1.5], [0.0, 0.3, 1.5]]]])
    g = Grip(holds, torch.tensor([1]), 1)
    g.on[0, 0] = True
    g.anchor[0, 0] = torch.tensor([0.0, 0.0, 1.5])
    g.grace[0] = 2
    stale = torch.tensor([[[5.0, 5.0, 0.8], [5.0, 5.0, 0.8]]])
    cmd = torch.tensor([[1.0, -1.0]])
    on, _ = g.step(torch.tensor([0]), stale, cmd, torch.zeros(1, 2))
    assert bool(on[0, 0])
    here = torch.tensor([[[0.0, 0.0, 1.5], [5.0, 5.0, 0.8]]])
    for _ in range(3):
        on, _ = g.step(torch.tensor([0]), here, cmd, torch.zeros(1, 2))
    assert bool(on[0, 0])
    on, _ = g.step(torch.tensor([0]), stale, cmd, torch.zeros(1, 2))  # after the grace, a real tear still tears
    assert not bool(on[0, 0])


def test_truth_map_sees_a_step_behind_the_robot():
    """The ground-truth map covers what the scan does not: a step 2 m behind the robot shows up in the rear rows."""
    import torch
    from gameborn.env import TRUTH_CELLS, LocoEnv
    from gameborn.mc.data import mcdata
    from gameborn.spec import build
    from gameborn.terrain import build_terrain
    terrain = build_terrain(mcdata(), levels=1, kinds=("flat",), seed=0)
    env = LocoEnv(build("g1", boxes=terrain.boxes, floor=False), terrain, 2, "cpu")
    env.reset_all()
    t = env.truth()
    assert t["map"].shape == (2, TRUTH_CELLS, TRUTH_CELLS)
    flat = t["map"].clone()
    env._ground = lambda x, y, base=env._ground: base(x, y) + 0.3 * ((x - env.sim.qpos[:, 0:1]) * torch.cos(env._state()["yaw"])[:, None]
                                                                     + (y - env.sim.qpos[:, 1:2]) * torch.sin(env._state()["yaw"])[:, None] < -2.0).float()
    t = env.truth()
    rise = t["map"] - flat
    assert float(rise[:, :4].mean()) > 0.25 and float(rise[:, -4:].abs().max()) < 1e-4  # behind (rows 0..3) raised, ahead not


def test_per_world_friction_reaches_the_contacts():
    """Each world's contacts use its own ground friction (the ground's priority beats the feet's); strength scales
    the motor gains. (A shove test does not show it: a shoved standing robot tips rather than slides.)"""
    import torch
    import warp as wp
    from gameborn.gpu import GpuSim
    from gameborn.mc.data import mcdata
    from gameborn.spec import build
    from gameborn.terrain import build_terrain
    terrain = build_terrain(mcdata(), levels=1, kinds=("flat",), seed=0)
    sim = GpuSim(build("g1", boxes=terrain.boxes, floor=False), 2, "cpu", per_world=True)
    sim.randomise(torch.tensor([0, 1]), torch.tensor([0.05, 1.0]), torch.tensor([1.0, 0.8]))
    assert abs(float(sim.gain[1, 0, 0]) - 0.8 * float(sim.gain0[0, 0])) < 1e-4
    sp = torch.as_tensor(terrain.spawn.reshape(-1, 3)[0]).float()
    sim.qpos[:, 0:2] = sp[:2]
    sim.qpos[:, 2] = sp[2] + float(sim.robot.init_qpos[2])
    for _ in range(5):
        sim.step(torch.zeros(2, sim.robot.nu))
    n = int(wp.to_torch(sim.d.nacon)[0])
    fr, wid = wp.to_torch(sim.d.contact.friction)[:n, 0], wp.to_torch(sim.d.contact.worldid)[:n]
    assert (wid == 0).any() and (wid == 1).any()
    assert torch.allclose(fr[wid == 0], torch.tensor(0.05)) and torch.allclose(fr[wid == 1], torch.tensor(1.0))
