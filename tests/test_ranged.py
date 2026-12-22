import torch
import mujoco

from gameborn.spec import build
from gameborn.env import GpuSim
from gameborn.mc.data import mcdata
from gameborn.mc.items import free_bow, revo2_hands
from gameborn.terrain import build_terrain
from gameborn.ranged import BowPhysics, ThrowablePhysics, TK


def test_real_bow_draw_tension_and_ballistic_arrow_hit():
    terrain = build_terrain(mcdata(), levels=1, kinds=("flat",), seed=0)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=True), free_bow()))
    sim = GpuSim(robot, 1, "cpu")
    sim.qpos[:] = torch.as_tensor(robot.init_qpos)
    sim.qpos[:, :3] = torch.as_tensor(terrain.spawn[0, 0]) + torch.tensor([0.0, 0.0, 0.78])
    sim.qvel[:] = 0.0
    sim.step(torch.zeros(1, 29))

    m = robot.model
    def setj(name, val):
        adr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]
        sim.qpos[:, adr] = val

    bow = BowPhysics(sim, n=1, dt=0.02)
    # Level left bow arm horizontally and pull right arm back along draw axis
    setj("left_shoulder_pitch_joint", -0.80)
    setj("left_shoulder_roll_joint", 0.45)
    setj("left_elbow_joint", 0.10)
    setj("right_shoulder_pitch_joint", -1.55)
    setj("right_shoulder_roll_joint", -0.45)
    setj("right_elbow_joint", 1.35)
    sim.step(torch.zeros(1, 29))

    bow.nocked[0] = True
    bow.apply_draw_forces(torch.tensor([1.5]))  # right Revo2 closed -> drawing bowstring!
    assert bow.nocked[0].item() is True
    assert bow.draw[0].item() >= 0.18, f"Expected draw >= 0.18m, got {bow.draw[0].item():.3f}"
    assert bow.tension[0].item() >= 10.0, f"Expected real string tension >= 10N, got {bow.tension[0].item():.1f}"
    # Verify Newton's 3rd law: equal and opposite physical tension applied to left & right wrists!
    f_r = sim.d.xfrc_applied.numpy()[0, bow.b_rwrist, :3]
    f_l = sim.d.xfrc_applied.numpy()[0, bow.b_lwrist, :3]
    assert abs((f_r + f_l).sum()) < 1e-4

    # Open right Revo2 fingers -> LOOSE BALLISTIC ARROW!
    bow.apply_draw_forces(torch.tensor([-1.5]))
    assert bow.fired_step[0].item() is True
    assert bow.arrow_live[0].item() is True
    assert bow.arrow_vel[0].norm().item() >= 18.0

    # Place opponent at the ballistic intercept where arrow descends through chest height (z ~ 1.0 m)
    heights = torch.tensor(terrain.heights, dtype=torch.float32)
    p0 = bow.arrow_pos[0].clone()
    v0 = bow.arrow_vel[0].clone()
    # Predict trajectory analytically for t_hit where z(t) ~ 0.9 m (minimum 0.12 s downrange)
    t_best = 0.20
    p_sim = p0.clone()
    v_sim = v0.clone()
    for step_i in range(1, 150):
        v_sim[2] -= 9.81 * 0.02
        v_sim *= 0.992
        p_sim = p_sim + v_sim * 0.02
        if step_i >= 3 and 0.25 <= p_sim[2].item() <= 1.65:
            opp = p_sim[:2].unsqueeze(0)
            break
    else:
        raise AssertionError("Arrow never entered torso height band")

    got_hit = False
    for _ in range(160):
        bow.step_arrows(heights, terrain.cell, opp_xy=opp)
        if bow.arrow_hit[0]:
            got_hit = True
            assert bow.arrow_hit_dmg[0].item() >= 3.0
            break
    assert got_hit, "Ballistic arrow failed to hit target downrange!"


def test_throwables_ender_pearl_wind_charge_and_splash_potions():
    terrain = build_terrain(mcdata(), levels=1, kinds=("flat",), seed=0)
    robot = build("g1", boxes=terrain.boxes, floor=False, add=(revo2_hands(articulated=True),))
    sim = GpuSim(robot, 4, "cpu")
    sim.qpos[:] = torch.as_tensor(robot.init_qpos)
    sim.qpos[:, :3] = torch.as_tensor(terrain.spawn[0, 0]) + torch.tensor([0.0, 0.0, 0.78])
    sim.qvel[:] = 0.0
    sim.step(torch.zeros(4, 29))
    heights = torch.tensor(terrain.heights, dtype=torch.float32)
    th = ThrowablePhysics(sim, n=4, dt=0.02)
    th.reset(torch.arange(4), kinds=torch.tensor([TK["ender_pearl"], TK["wind_charge"], TK["splash_heal"], TK["splash_harm"]]))

    # Simulate physical wrist whip + finger release (grip_r <= 0)
    th.prev_palm[:] = th.site[:, th.s_rpalm] - torch.tensor([
        [0.06, 0.0, 0.02],   # env 0 (ender pearl): forward & upward arc (~4m)
        [0.0, 0.0, -0.10],   # env 1 (wind charge): thrown down at own feet for super-jump!
        [0.0, 0.0, -0.08],   # env 2 (splash heal): thrown down at own feet!
        [0.10, 0.0, 0.02],   # env 3 (splash harm): thrown forward at opponent!
    ])
    x0_pearl = sim.qpos[0, 0].item()
    vz0_wind = sim.qvel[1, 2].item()
    # Keep opponent away from self in envs 0-2, and 2.2m ahead of env 3
    opp_xy = sim.qpos[:, :2].clone()
    opp_xy[0:3, 0] += 8.0
    opp_xy[3, 0] += 2.2
    opp_v = torch.zeros(4, 2)

    saw_tp = saw_wind = saw_heal = saw_harm = False
    for step_i in range(120):
        th.step(torch.full((4,), -1.5), heights, terrain.cell, opp_xy=opp_xy, opp_v=opp_v)
        if step_i == 0:
            assert th.thrown_step.all(), "All 4 items should launch on fast wrist whip + finger release!"
        if th.teleported[0]:
            saw_tp = True
        if th.wind_boost[1]:
            saw_wind = True
        if th.healed[2] > 0:
            saw_heal = True
        if th.splash_dmg[3] > 0:
            saw_harm = True
    assert saw_tp and sim.qpos[0, 0].item() > x0_pearl + 1.5, f"Ender pearl teleport failed: saw_tp={saw_tp}, dx={sim.qpos[0,0].item()-x0_pearl:.2f}"
    assert saw_wind and sim.qvel[1, 2].item() > vz0_wind + 2.0, f"Wind charge super-jump failed: saw_wind={saw_wind}, dvz={sim.qvel[1,2].item()-vz0_wind:.2f}"
    assert saw_heal, "Splash heal at feet must restore health!"
    assert saw_harm, "Splash harm at opponent must deal splash damage!"
