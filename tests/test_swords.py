"""Held swords: the tier sets the sword's mass (its material) and the arena swaps it per world."""
import mujoco
import torch

from gameborn.gpu import GpuSim
from gameborn.mc.items import SWORD_DAMAGE, held_sword, sword_inertials
from gameborn.spec import build


def test_tiers_differ_only_by_material():
    inert = sword_inertials()
    mass = {t: v[0] for t, v in inert.items()}
    assert mass["wooden"] < mass["stone"] < mass["diamond"] < mass["iron"] < mass["netherite"] < mass["golden"]
    assert 1.0 < mass["iron"] < 1.5  # about a real one-handed sword
    q0 = inert["iron"][2]
    assert all(abs(abs(float((v[2] * q0).sum())) - 1.0) < 1e-6 for v in inert.values())  # same principal axes
    assert SWORD_DAMAGE["netherite"] > SWORD_DAMAGE["iron"] > SWORD_DAMAGE["wooden"]


def test_held_sword_adds_mass_not_joints():
    plain = build("g1", floor=False)
    armed = build("g1", floor=False, add=(held_sword("iron"),))
    assert armed.model.nq == plain.model.nq and armed.model.nu == plain.model.nu
    b = mujoco.mj_name2id(armed.model, mujoco.mjtObj.mjOBJ_BODY, "sword")
    assert abs(float(armed.model.body_mass[b]) - sword_inertials(("iron",))["iron"][0]) < 1e-6
    assert abs(armed.model.body_subtreemass[0] - plain.model.body_subtreemass[0] - armed.model.body_mass[b]) < 1e-6


def test_set_body_swaps_one_world():
    robot = build("g1", floor=False, add=(held_sword("iron"),))
    sim = GpuSim(robot, 2, "cpu", capture=False, per_world=True)
    b = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "sword")
    m, ip, _, inertia = sword_inertials(("golden",))["golden"]
    total = float(sim.subtree_mass[0, 0])
    sim.set_body(torch.tensor([1]), b, torch.tensor([m]), torch.tensor(ip[None], dtype=torch.float32),
                 torch.tensor(inertia[None], dtype=torch.float32))
    assert abs(float(sim.body_mass[1, b]) - m) < 1e-5 and abs(float(sim.body_mass[0, b]) - float(robot.model.body_mass[b])) < 1e-5
    assert abs(float(sim.subtree_mass[1, 0]) - (total + m - float(robot.model.body_mass[b]))) < 1e-4
    assert abs(float(sim.subtree_mass[0, 0]) - total) < 1e-5


def test_slash_rejects_axial_stab_and_accepts_perpendicular_sweep():
    fwd = torch.tensor([[1.0, 0.0, 0.0]])
    stab_v = torch.tensor([[5.0, 0.0, 0.0]])   # straight thrust along blade
    slash_v = torch.tensor([[0.0, 5.0, 0.0]])  # lateral sweeping slash
    chop_v = torch.tensor([[0.0, 0.0, -5.0]])  # overhead vertical chop
    perp = lambda v: (v - (v * fwd).sum(dim=1, keepdim=True) * fwd).norm(dim=1).item()
    assert perp(stab_v) < 1e-6
    assert abs(perp(slash_v) - 5.0) < 1e-5
    assert abs(perp(chop_v) - 5.0) < 1e-5


def test_revo2_hands_and_plastic_sword_masses():
    from gameborn.mc.items import REVO2_MASS, revo2_hands
    plain = build("g1", floor=False)
    revo = build("g1", floor=False, add=(revo2_hands(),))
    assert revo.model.nq == plain.model.nq and revo.model.nu == plain.model.nu
    added = revo.model.body_subtreemass[0] - plain.model.body_subtreemass[0]
    assert abs(added - 2.0 * REVO2_MASS) < 1e-5, added
    inert = sword_inertials(("plastic", "wooden", "iron"))
    assert inert["plastic"][0] < inert["wooden"][0] < inert["iron"][0]
