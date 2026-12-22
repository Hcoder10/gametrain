"""The game's sim (CPU MuJoCo) and training's sim (MuJoCo Warp) are built from one spec and must move alike."""
import numpy as np
import pytest
import torch

from gameborn.cpu import CpuSim
from gameborn.gpu import GpuSim
from gameborn.spec import Box, build


def _actions(robot, steps, seed=0, amp=0.3):
    """Smooth random actions: enough to move every joint, small enough that a standing robot stays up."""
    rng = np.random.default_rng(seed)
    a = np.zeros((steps, robot.nu))
    x = np.zeros(robot.nu)
    for t in range(steps):
        x = 0.9 * x + 0.1 * rng.uniform(-1, 1, robot.nu)
        a[t] = amp * x * 3
    return a


def rollout(robot, steps, device="cpu", seed=0):
    acts = _actions(robot, steps, seed)
    cpu = CpuSim(robot)
    gpu = GpuSim(robot, nworld=1, device=device)
    dq, dz = [], []
    for t in range(steps):
        cpu.step(acts[t])
        gpu.step(torch.tensor(acts[t], dtype=torch.float32, device=gpu.qpos.device)[None])
        g = gpu.qpos[0].detach().cpu().numpy()
        dq.append(np.abs(g[robot.qadr] - cpu.qpos[robot.qadr]).max())
        dz.append(abs(g[2] - cpu.qpos[2]))
    return np.array(dq), np.array(dz), cpu


def test_one_spec_sets_everything():
    r = build("g1")
    m = r.model
    assert m.opt.timestep == r.physics.timestep and m.opt.iterations == r.physics.iterations
    assert np.allclose(m.actuator_gainprm[:, 0], r.kp) and np.allclose(m.actuator_biasprm[:, 1], -r.kp)
    assert np.allclose(m.actuator_biasprm[:, 2], -r.kd)
    knee = r.joint_names.index("left_knee_joint")
    assert 95 < r.kp[knee] < 105 and m.actuator_forcerange[knee, 1] == 139 and abs(r.action_scale[knee] - 0.25 * 139 / r.kp[knee]) < 1e-9
    assert m.dof_armature[r.vadr[knee]] > 0.02, "the gearbox inertia is part of the model"
    assert (r.target_lo < r.default_q).all() and (r.default_q < r.target_hi).all()
    assert np.all(r.targets(np.full(r.nu, 100.0)) == r.target_hi)  # targets never leave the joint range


def test_g1_stands_on_the_cpu():
    r = build("g1")
    sim = CpuSim(r)
    for _ in range(20):  # 0.4 s holding the stand pose; with bent knees and no policy it tips over after about a second
        sim.step(np.zeros(r.nu))
    assert sim.qpos[2] > 0.7, f"fell: root height {sim.qpos[2]:.3f}"


@pytest.mark.parametrize("friction", [1.0, 0.02], ids=["grass", "ice"])
def test_live_pool_matches_training_ground_contacts(friction):
    """Separate models catch live pool settings that a shared-model parity test cannot."""
    import mujoco
    from gameborn.live import _pool

    box = Box((0, 0, -0.5), (5, 5, 0.5), friction=friction)
    training = build("g1", boxes=(box,), floor=False)
    live = build("g1", floor=False, add=(_pool(2),))
    m, gid = live.model, live.model.geom("pool0").id
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE  # LiveRobot moves its static boxes after compilation
    m.geom_pos[gid], m.geom_size[gid], m.geom_friction[gid, 0] = box.center, box.half, friction
    m.geom_rbound[gid] = np.linalg.norm(box.half)
    m.geom_aabb[gid, 3:] = box.half
    reference, game = CpuSim(training), CpuSim(live)
    contacts = 0
    for action in _actions(training, 25):
        reference.step(action)
        game.step(action)
        np.testing.assert_allclose(game.qpos, reference.qpos, rtol=0, atol=1e-10)
        np.testing.assert_allclose(game.qvel, reference.qvel, rtol=0, atol=1e-10)
        for contact in game.d.contact:
            if gid in contact.geom:
                contacts += 1
                assert contact.dim == 3
                np.testing.assert_allclose(contact.friction[:2], friction, rtol=0, atol=1e-12)
    assert contacts > 0


@pytest.mark.parametrize("seed", [0, 1])
def test_cpu_and_warp_move_alike_for_one_second(seed):
    r = build("g1", boxes=(Box((0.6, 0.0, 0.1), (0.2, 0.5, 0.1)),))
    dq, dz, cpu = rollout(r, 50, seed=seed)
    print(f"\nseed {seed}: max joint diff {dq.max():.5f} rad (after 0.2 s: {dq[9]:.6f}), root height diff {dz.max()*1000:.2f} mm")
    assert dq[9] < 5e-3, "the two sims disagree within the first 10 control steps"
    assert dq.max() < 0.05 and dz.max() < 0.01
