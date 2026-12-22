"""One world on the CPU: what a game server steps. Plain MuJoCo, the reference the GPU sim is checked against."""
from __future__ import annotations

import mujoco
import numpy as np

from .spec import Robot


class CpuSim:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.robot.init_qpos
        self.d.ctrl[:self.robot.nu] = self.robot.default_q
        mujoco.mj_forward(self.m, self.d)

    def step(self, action: np.ndarray) -> None:
        """One control step: clip the targets, hold them for `decimation` physics steps."""
        self.d.ctrl[:self.robot.nu] = self.robot.targets(action)
        for _ in range(self.robot.physics.decimation):
            mujoco.mj_step(self.m, self.d)

    @property
    def qpos(self) -> np.ndarray:
        return self.d.qpos

    @property
    def qvel(self) -> np.ndarray:
        return self.d.qvel
