"""Runs a trained policy in the game's sim (one world, CPU MuJoCo): the path a game server uses.

It builds the observation with the same functions as training (`env.body_state`, `command_obs`, `height_scan`,
`actor_obs`), so there is one definition of what the policy sees.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .cpu import CpuSim
from .env import (HIDDEN_DIM, OBS_VERSION, actor_obs, body_state, command_obs, ground_at, height_scan, obs_dims, scan_grid,
                  stand_height, token_groups)
from .models import ActorCritic
from .spec import Robot


def obs_parts(a: dict) -> tuple[int, ...]:
    """Sizes of the parts appended to the base observation for a run with these args: the route, each sketch
    token, the grip state."""
    from .routes import ROUTE_OBS
    from .sketch import AHEAD, HANDS_OBS, TOKEN
    out = (ROUTE_OBS,) if a.get("routes") else ()
    out += (TOKEN,) * AHEAD if a.get("sketch") else ()
    return out + ((HANDS_OBS,) if a.get("hands") else ())


def actor_kwargs(a: dict, nu: int) -> dict:
    """Constructor arguments of the actor a run's saved args describe (train.py, distill.py and the runner agree)."""
    kind = a["actor"]
    if kind == "mlp":
        return dict(hidden=tuple(int(h) for h in str(a.get("hidden", "512,256,128")).split(",")))
    if kind == "gru":
        return dict(hidden=int(a.get("gru_hidden", 256)))
    kw = dict(dim=a["dim"], loops=a["loops"], mlp=2 * a["dim"])
    if kind == "inkling":
        kw.update(carry=not a.get("no_carry", False), experts=a.get("experts", 0), topk=a.get("topk", 2))
    if kind == "refine":
        kw.update(carry=not a.get("no_carry", False), groups=token_groups(nu, obs_parts(a)) if a.get("groups") else None,
                  memory=bool(a.get("memory", False)),
                  core_layers=int(a.get("core_layers", 1)), experts=int(a.get("experts", 0)), topk=int(a.get("topk", 2)))
    if kind in ("looped_moe", "factorized_moe"):
        kw.update(carry=not a.get("no_carry", False), core_layers=int(a.get("core_layers", 2)),
                  experts=int(a.get("experts", 12 if kind == "factorized_moe" else 6)), topk=int(a.get("topk", 2)))
        if kind == "factorized_moe":
            kw["heads"] = int(a.get("heads", 8 if a["dim"] >= 192 else 4))
    return kw


def load_policy(checkpoint: str, nu: int) -> tuple[ActorCritic, dict]:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ck["args"]
    if ck.get("obs_version", 1) != OBS_VERSION:
        raise ValueError(f"{checkpoint} was trained on observation layout {ck.get('obs_version', 1)}; this code is at "
                         f"{OBS_VERSION} (check out the commit it was trained with to run it)")
    obs_dim, priv_dim = obs_dims(nu)
    if a.get("foot_scan"):
        from .env import FOOT_SCAN_DIM
        obs_dim, priv_dim = obs_dim + FOOT_SCAN_DIM, priv_dim + FOOT_SCAN_DIM
    if a.get("routes"):  # a route follower: the next places to stand are part of what it sees
        from .routes import ROUTE_OBS
        obs_dim, priv_dim = obs_dim + ROUTE_OBS, priv_dim + ROUTE_OBS
    if a.get("sketch"):  # ... and the key contacts ahead
        from .sketch import SKETCH_OBS
        obs_dim, priv_dim = obs_dim + SKETCH_OBS, priv_dim + SKETCH_OBS
    if a.get("teacher"):
        obs_dim += HIDDEN_DIM  # a privileged policy: it sees the hidden conditions, so it cannot run in the game
    if a.get("hands"):  # grip state seen; two grip actions
        from .sketch import HANDS_OBS
        obs_dim, priv_dim = obs_dim + HANDS_OBS, priv_dim + HANDS_OBS
    if a.get("arsenal") or a.get("climb_pvp"):
        from .tactical import TACTICAL_OBS
        obs_dim, priv_dim = obs_dim + TACTICAL_OBS, priv_dim + TACTICAL_OBS
    has_style_critic = any(k.startswith("style_critic.") for k in ck["model"])
    ac = ActorCritic(obs_dim, priv_dim, nu + (2 if a.get("hands") else 0), a["history"], actor=a["actor"],
                     predict=3 if a.get("predict") else 0, multi_critic=has_style_critic, **actor_kwargs(a, nu))
    ac.load_state_dict(ck["model"])
    a["obs_version"] = ck.get("obs_version", 1)
    return ac.eval(), a


class PolicyRunner:
    ROUTES = False  # a subclass that supplies the route observation sets this

    def __init__(self, robot: Robot, checkpoint: str, heights: np.ndarray, cell: float, loops: int | None = None,
                 load: tuple[float, float, float] = (0.0, 0.0, 0.0), blind: bool = False,
                 glimpse: tuple[float, float] | None = None):
        """load: a hidden force (newtons) on the torso. blind: the ground scan reads zero. glimpse: (seen, dark)
        seconds: after each reset the scan works for `seen`, reads zero for `dark`, and so on."""
        self.robot, self.loops, self.load, self.blind = robot, loops, load, blind
        dt = robot.physics.control_dt
        self.glimpse = None if glimpse is None else (max(1, round(glimpse[0] / dt)), max(1, round(glimpse[1] / dt)))
        self.ac, a = load_policy(checkpoint, robot.nu)
        self.args = a
        if a.get("teacher"):
            raise ValueError("a teacher policy needs the hidden conditions; only students run in the game sim")
        if bool(a.get("routes")) != self.ROUTES:
            raise ValueError("route followers run with routes.RouteRunner, everything else with PolicyRunner")
        self.history = a["history"]
        self.stand = stand_height(robot)
        self.sim = CpuSim(robot)
        f = dict(dtype=torch.float32)
        self.default_q = torch.tensor(robot.default_q, **f)
        self.qadr, self.vadr = torch.tensor(robot.qadr, dtype=torch.long), torch.tensor(robot.vadr, dtype=torch.long)
        self.heights, self.cell, self.grid = torch.tensor(heights, **f), cell, scan_grid("cpu")
        self.ground_fn = None  # x, y [1, k] -> ground height; set by a runner whose robot builds (building.py)
        self.reset()

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
        """Stand the robot at (x, y) on whatever ground is there, facing `yaw`."""
        self.sim.reset()
        g = ground_at(self.heights, self.cell, torch.tensor([x]), torch.tensor([y])).item()
        q = self.sim.d.qpos
        q[0], q[1], q[2] = x, y, self.stand + g + 0.01
        q[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        import mujoco
        torso = mujoco.mj_name2id(self.sim.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.sim.d.xfrc_applied[torso, :3] = self.load
        mujoco.mj_forward(self.sim.m, self.sim.d)
        self.last_action = torch.zeros(1, self.robot.nu)
        self.ticks = 0
        self.state = self.ac.init_state(1, "cpu")
        self.hist = None

    def _extra_obs(self, s):
        return None

    def _act(self, action):
        """The policy's action -> the joints' (a subclass may take some of it, as the grip)."""
        return action

    def body(self) -> dict:
        q = torch.tensor(self.sim.qpos, dtype=torch.float32)[None]
        v = torch.tensor(self.sim.qvel, dtype=torch.float32)[None]
        return body_state(q, v, self.default_q, self.qadr, self.vadr)

    def ground(self, s: dict) -> float:
        if self.ground_fn is not None:
            return self.ground_fn(s["pos"][:, 0:1], s["pos"][:, 1:2]).item()
        return ground_at(self.heights, self.cell, s["pos"][:, 0], s["pos"][:, 1]).item()

    @torch.no_grad()
    def step(self, vel_w: tuple[float, float], facing: float) -> dict:
        """One control tick toward a world-frame velocity while facing `facing` (radians). Returns the body state
        the policy saw."""
        s = self.body()
        cmd = command_obs(s, torch.tensor([vel_w], dtype=torch.float32), torch.tensor([facing], dtype=torch.float32))
        scan = height_scan(self.heights, self.cell, s, self.grid, self.stand, self.ground_fn)
        dark = self.blind or (self.glimpse is not None and self.ticks % sum(self.glimpse) >= self.glimpse[0])
        o = actor_obs(s, cmd, self.last_action, torch.zeros_like(scan) if dark else scan)
        extra = self._extra_obs(s)
        if extra is not None:
            o = torch.cat([o, extra], 1)
        self.hist = o[:, None].repeat(1, self.history, 1) if self.hist is None else torch.cat([self.hist[:, 1:], o[:, None]], 1)
        d, self.state = self.ac.dist(self.hist, self.state, self.loops)
        action = self._act(d.mean.clamp(-10.0, 10.0))
        self.sim.step(action[0].numpy().astype(np.float64))
        self.last_action = action
        self.ticks += 1
        return s
