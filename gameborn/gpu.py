"""Many worlds at once (MuJoCo Warp): what training steps. Built from the same Robot as the CPU sim."""
from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from .spec import Robot

wp.config.quiet = True


class GpuSim:
    def __init__(self, robot: Robot, nworld: int, device: str = "cuda:0", nconmax: int | None = 100,
                 njmax: int | None = 300, capture: bool = True, per_world: bool = False):
        """per_world: give every world its own terrain friction and motor gains (randomise() sets them), for training
        robustness; off, all worlds share the model's values."""
        self.robot, self.nworld, self.device = robot, nworld, device
        mjm = robot.model
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = robot.init_qpos
        mjd.ctrl[:robot.nu] = robot.default_q
        mujoco.mj_forward(mjm, mjd)
        with wp.ScopedDevice(device):
            fields = ("geom_friction", "actuator_gainprm", "actuator_biasprm", "body_mass", "body_ipos", "body_inertia",
                      "body_subtreemass")
            batch = {k: nworld for k in fields} if per_world else None
            self.m = mjw.put_model(mjm, batch_sizes=batch)
            self.d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=nconmax, njmax=njmax)
        tdev = torch.device("cpu" if device == "cpu" else device)
        f = dict(dtype=torch.float32, device=tdev)
        self.default_q = torch.tensor(robot.default_q, **f)
        self.scale = torch.tensor(robot.action_scale, **f)
        self.lo, self.hi = torch.tensor(robot.target_lo, **f), torch.tensor(robot.target_hi, **f)
        self.qadr = torch.tensor(robot.qadr, dtype=torch.long, device=tdev)
        self.vadr = torch.tensor(robot.vadr, dtype=torch.long, device=tdev)
        # zero-copy torch views of the simulation state
        self.qpos, self.qvel, self.ctrl = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel), wp.to_torch(self.d.ctrl)
        self.per_world = per_world
        if per_world:  # views of the per-world fields, and their nominal values
            self.friction = wp.to_torch(self.m.geom_friction)  # [nworld, ngeom, 3]
            self.gain, self.bias = wp.to_torch(self.m.actuator_gainprm), wp.to_torch(self.m.actuator_biasprm)  # [nworld, nu, 10]
            self.friction0, self.gain0, self.bias0 = self.friction[0].clone(), self.gain[0].clone(), self.bias[0].clone()
            # bodies' mass properties: a held item's (a sword of another tier) are swapped per world (set_body)
            self.body_mass, self.body_ipos = wp.to_torch(self.m.body_mass), wp.to_torch(self.m.body_ipos)
            self.body_inertia = wp.to_torch(self.m.body_inertia)
            self.subtree_mass = wp.to_torch(self.m.body_subtreemass)
            self.parent = [int(p) for p in mjm.body_parentid]
            # the ground decides contact friction (its contact priority is higher than the robot's): the world body's geoms
            self.ground_geoms = torch.tensor([g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] == 0], dtype=torch.long, device=tdev)
        self._graph = None
        if capture and device != "cpu":
            keep = [a.clone() for a in (self.qpos, self.qvel, self.ctrl)]
            time0 = wp.to_torch(self.d.time).clone()
            with wp.ScopedCapture(device) as cap:
                self._substeps()
            self._graph = cap.graph
            for a, k in zip((self.qpos, self.qvel, self.ctrl), keep):  # capturing ran the steps once: undo
                a.copy_(k)
            wp.to_torch(self.d.time).copy_(time0)
            with wp.ScopedDevice(device):
                mjw.forward(self.m, self.d)

    def randomise(self, ids: torch.Tensor, friction: torch.Tensor, strength: torch.Tensor) -> None:
        """Scale worlds ids' ground friction (sliding) and motor strength (position and damping gains) by friction [k]
        and strength [k] times the model's values. Needs per_world. In place, so a captured graph stays valid."""
        g = self.ground_geoms
        self.friction[ids[:, None], g[None], 0] = self.friction0[g, 0][None] * friction[:, None]
        nu = self.robot.nu
        self.gain[ids, :nu, 0] = self.gain0[:nu, 0][None] * strength[:, None]
        self.bias[ids, :nu, 1] = self.bias0[:nu, 1][None] * strength[:, None]
        self.bias[ids, :nu, 2] = self.bias0[:nu, 2][None] * strength[:, None]

    def set_body(self, ids: torch.Tensor, body: int, mass: torch.Tensor, ipos: torch.Tensor, inertia: torch.Tensor) -> None:
        """Worlds ids' body gets mass [k], centre of mass ipos [k, 3] and principal inertia [k, 3] (its principal axes
        stay the model's). Needs per_world. In place, so a captured graph stays valid."""
        delta = mass - self.body_mass[ids, body]
        b = body
        while True:  # the body and every body above it carry the change in their subtree's mass
            self.subtree_mass[ids, b] += delta
            if b == 0:
                break
            b = self.parent[b]
        self.body_mass[ids, body] = mass
        self.body_ipos[ids, body] = ipos
        self.body_inertia[ids, body] = inertia

    def _substeps(self) -> None:
        for _ in range(self.robot.physics.decimation):
            mjw.step(self.m, self.d)

    def targets(self, action: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.default_q + self.scale * action, self.lo, self.hi)

    def step(self, action: torch.Tensor) -> None:
        """One control step for every world. action: (nworld, nu)."""
        self.ctrl[:, : self.robot.nu].copy_(self.targets(action))
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            with wp.ScopedDevice(self.device):
                self._substeps()

    def kinematics(self) -> None:
        with wp.ScopedDevice(self.device):
            mjw.kinematics(self.m, self.d)
