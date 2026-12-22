"""A robot living in a Minecraft world: the game-side simulation.

The game (or a saved world) supplies raw block states; collision shapes, friction and the ground-height map all
come from the same tables training uses. A fixed pool of collision boxes is re-filled from the blocks around the
robot, and the patch follows the robot as it walks, so the world can be endless.

Frames: the world is in blocks, Minecraft axes (x east, y up, z south). Inside, the simulation is in metres with
its origin at the patch corner: sim (x, y, z) = ((X - x0), -(Z - z0), (Y - y0)) * BLOCK_METRES.
"""
from __future__ import annotations

import math
from typing import Callable

import mujoco
import numpy as np
import torch

from .env import stand_height
from .mc.data import McData
from .mc.world import to_boxes
from .runner import PolicyRunner
from .spec import BLOCK_METRES, build
from .terrain import BASE, CELLS, _height_map

PATCH = (24, 20, 24)  # blocks: x, y, z
RECENTRE = 5.0  # blocks from the patch centre before the patch moves
POOL = 600
GAME_TICK = 0.05


def _pool(n: int):
    def add(spec: mujoco.MjSpec) -> None:
        for i in range(n):
            # Match spec.build's terrain: ground (2) must override the feet's friction (priority 1).
            spec.worldbody.add_geom(name=f"pool{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, -1000 - i],
                                    size=[0.01, 0.01, 0.01], friction=[1.0, 0.005, 0.0001], priority=2)
    return add


class LiveRobot:
    def __init__(self, blocks: Callable[[int, int, int, int, int, int], np.ndarray], data: McData, checkpoint: str | None,
                 pos: tuple[float, float, float], yaw: float = 0.0, loops: int | None = None,
                 ready: Callable[[tuple], bool] | None = None, parkour: str | None = None, arena: str | None = None,
                 sword: str = "iron"):
        """blocks(x0, y0, z0, sx, sy, sz) -> block state ids [x, y, z]. pos: where the feet stand, in blocks.
        yaw: radians in the simulation frame (0 faces east, +pi/2 faces north). sword: the tier it holds
        (mc.items.SWORD_DAMAGE), in its hand with its real mass when the arena checkpoint was trained with swords."""
        self.blocks, self.data = blocks, data
        self.ready = ready  # ready(position) -> are the blocks around there known yet? (None: always)
        add = [_pool(POOL)]
        self.sword = None
        if any(p and torch.load(p, map_location="cpu", weights_only=False)["args"].get("revo2") for p in (checkpoint, parkour, arena)):
            from .mc.items import revo2_hands
            add.append(revo2_hands())
        if arena and torch.load(arena, map_location="cpu", weights_only=False)["args"].get("swords"):
            from .mc.items import held_sword
            add.append(held_sword(sword))
            self.sword = sword
        self.robot = build("g1", floor=False, add=tuple(add))
        m = self.robot.model
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE  # the static boxes move, so no cached tree over them
        self.pool = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"pool{i}") for i in range(POOL)])
        from .navigation import LiveRouteRunner
        from .combat import ArenaRunner
        self.route = LiveRouteRunner(self.robot, parkour) if parkour else None
        self.walker = PolicyRunner(self.robot, checkpoint, np.zeros((2, 2), np.float32), BLOCK_METRES / CELLS, loops) if checkpoint else None
        self.fighter = ArenaRunner(self.robot, arena, np.zeros((2, 2), np.float32), BLOCK_METRES / CELLS) if arena else None
        if self.fighter is not None and self.sword:
            from .mc.items import SWORD_DAMAGE
            self.fighter.damage = SWORD_DAMAGE[self.sword]
        self.runner = self.walker or (self.route.run if self.route else self.fighter)
        if self.runner is None:
            raise ValueError("supply a walking, parkour or arena checkpoint")
        self.sim = self.runner.sim
        self.runners = [r for r in (self.walker, self.route.run if self.route else None, self.fighter) if r is not None]
        for r in self.runners:
            r.sim = self.sim
        # a scripted wave (wave()): the right arm's targets are replaced, blended in and out, on whichever policy runs
        names = list(self.robot.joint_names)
        self._wave_idx = [names.index(f"right_{j}_joint") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
        self.wave_left, self.wave_t = 0, 0
        for r in self.runners:
            r._act = self._waving(r._act)
        self.health = 20.0
        self.target = None
        self.needs_plan = False
        self.plan_error = None
        self.goal_reached = False
        self.mode = "cmd"
        self.origin = None
        self.overflow = 0
        self._tick = 0
        self._load(pos)
        x, y, z = self.to_sim(pos)
        self.runner.reset(x, y, yaw)
        stand = stand_height(self.robot)
        if z + stand > self.sim.d.qpos[2] + 0.05:  # spawned in the air (above the ground there): it starts there, and falls
            self.sim.d.qpos[2] = z + stand
            mujoco.mj_forward(self.robot.model, self.sim.d)
        if self.route:
            self.route.set_route((x, y, z), [(x, y, z)], [0])

    # ------------------------------------------------------------------ frames
    def to_sim(self, p) -> tuple[float, float, float]:
        x0, y0, z0 = self.origin
        return (p[0] - x0) * BLOCK_METRES, -(p[2] - z0) * BLOCK_METRES, (p[1] - y0) * BLOCK_METRES

    def to_world(self, s) -> tuple[float, float, float]:
        x0, y0, z0 = self.origin
        return s[0] / BLOCK_METRES + x0, s[2] / BLOCK_METRES + y0, -s[1] / BLOCK_METRES + z0

    @property
    def position(self) -> tuple[float, float, float]:
        """Feet position in blocks."""
        q = self.sim.qpos
        return self.to_world((q[0], q[1], q[2] - stand_height(self.robot)))

    # ------------------------------------------------------------------ world
    def _load(self, centre) -> None:
        """Fill the box pool and the height map from the blocks around `centre` (blocks)."""
        sx, sy, sz = PATCH
        x0, z0 = int(math.floor(centre[0])) - sx // 2, int(math.floor(centre[2])) - sz // 2
        y0 = int(math.floor(centre[1])) - BASE  # the centre's ground is the height map's zero
        old = self.origin
        patch = self.blocks(x0, y0, z0, sx, sy, sz)
        # the simulation's z = 0 is the patch's layer BASE, as in training's terrain
        boxes = to_boxes(patch, self.data, origin=(0.0, float(BASE), 0.0))
        m = self.robot.model
        self.overflow = max(0, len(boxes) - POOL)
        near = sorted(boxes, key=lambda b: abs(b.center[0] - sx * BLOCK_METRES / 2) + abs(b.center[1] + sz * BLOCK_METRES / 2))[:POOL]
        for i, gid in enumerate(self.pool):
            if i < len(near):
                b = near[i]
                m.geom_pos[gid], m.geom_size[gid], m.geom_friction[gid, 0] = b.center, b.half, b.friction
            else:
                m.geom_pos[gid], m.geom_size[gid] = (0, 0, -1000 - i), (0.01, 0.01, 0.01)
        m.geom_rbound[self.pool] = np.linalg.norm(m.geom_size[self.pool], axis=1)
        m.geom_aabb[self.pool, 3:] = m.geom_size[self.pool]
        heights = torch.tensor(_height_map(patch, self.data), dtype=torch.float32)
        for runner in self.runners:
            runner.heights = heights
        self.origin = (x0, y0 + BASE, z0)
        if old is not None:  # keep the robot where it is in the world: shift it in the simulation frame
            q = self.sim.d.qpos
            q[0] += (old[0] - x0) * BLOCK_METRES
            q[1] -= (old[2] - z0) * BLOCK_METRES
            q[2] += (old[1] - (y0 + BASE)) * BLOCK_METRES
            delta = np.array([old[0] - x0, z0 - old[2], old[1] - (y0 + BASE)]) * BLOCK_METRES
            self.sim.d.mocap_pos[:] += delta
            if self.route:
                self.route.rebase(delta)
            if self.fighter:
                self.fighter.rebase(delta)
        mujoco.mj_forward(m, self.sim.d)

    def refresh(self) -> None:
        """Blocks changed (something was placed or broken): rebuild the collision boxes where the robot is."""
        self._load(self.position)
        self.needs_plan = self.target is not None

    def use(self, runner):
        if self.runner is not runner:
            if self.fighter:
                self.fighter.clear_swing()
            runner.last_action = self.runner.last_action.clone()
            runner.hist, runner.state = None, runner.ac.init_state(1, "cpu")
            self.sim.d.eq_active[list(self.robot.grip_eq)] = 0
            if self.route and self.route.grip:
                self.route.grip.reset(slice(None))
            self.runner = runner

    def do_sketch_task(self, wps, kinds, hands=(), holds=()):
        """Execute a direct physical manipulation sequence (mine/door/chest/build/craft/smelt) via LiveRouteRunner."""
        if self.route is None:
            raise ValueError("survival manipulation needs --parkour")
        x, y, z = self.to_sim(self.position)
        self.route.set_route((x, y, z), wps, kinds, hands, holds)
        self.target = None
        self.mode, self.needs_plan, self.plan_error, self.goal_reached = "goto", False, None, False

    def goto(self, target):
        if self.route is None:
            raise ValueError("goto needs --parkour")
        self.target = tuple(target)
        self.mode, self.needs_plan, self.goal_reached = "goto", True, False

    def plan(self):
        """Plan in block coordinates; RouteRunner does all steering and policy observation assembly."""
        from .reach import G1, Reach
        from .navigation import route_from_plan
        start, goal = np.array(self.position), np.array(self.target)
        lo = np.floor(np.minimum(start, goal)).astype(int) - [4, 8, 4]
        hi = np.ceil(np.maximum(start, goal)).astype(int) + [5, 12, 5]
        if np.any(hi - lo > [128, 64, 128]):
            self.plan_error = "goal is outside the 128-block planning window"
            self.needs_plan = False
            return
        blocks = self.blocks(*lo, *(hi - lo))
        plan = Reach(blocks, self.data, G1).plan(start - lo, goal - lo)
        self.needs_plan = False
        if plan is None:
            self.plan_error = "no route over known blocks"
            return
        self.plan_error = None
        wps, kinds, hands, holds = route_from_plan(plan, lo, self.to_sim)
        # Reach snaps to a standing cell; preserve the requested point within that cell.
        if not wps or np.linalg.norm(np.asarray(wps[-1]) - self.to_sim(goal)) > 0.01:
            wps.append(self.to_sim(goal)); kinds.append(0)
        self.route.set_route(self.to_sim(start), wps, kinds, hands, holds)

    def stray(self):
        if not self.route or self.route.finished:
            return False
        r = self.route
        pts = torch.cat([torch.tensor(r.spawn, dtype=torch.float32)[None], r.wps])
        # Only the current and adjacent segments count, so crossing an old route doesn't hide a deviation.
        pts = pts[max(0, r.wi - 1):min(len(pts), r.wi + 3), :2].numpy()
        if len(pts) < 2:
            return False
        a, b = pts[:-1], pts[1:]
        t = ((self.sim.qpos[:2] - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-6)
        dist = np.linalg.norm(a + np.clip(t, 0, 1)[:, None] * (b - a) - self.sim.qpos[:2], axis=1)
        return float(dist.min()) > 1.5 * BLOCK_METRES

    def wave(self, seconds: float = 2.5) -> None:
        """Wave the right hand for `seconds`: scripted (not a learned skill), elbow out at shoulder height and the forearm
        swinging about the upper arm at 1.8 Hz; the policy keeps balancing with everything else."""
        self.wave_left, self.wave_t = int(seconds / self.robot.physics.control_dt), 0

    def _waving(self, act):
        def f(action):
            action = act(action)
            if self.wave_left <= 0:
                return action
            dt = self.robot.physics.control_dt
            t = self.wave_t * dt
            q = torch.tensor([-0.8, -1.6, -0.8 + 0.35 * math.sin(2 * math.pi * 1.8 * t), 0.0])
            idx = self._wave_idx
            want = (q - torch.as_tensor(self.robot.default_q[idx], dtype=torch.float32)) / torch.as_tensor(
                self.robot.action_scale[idx], dtype=torch.float32)
            w = min(1.0, (self.wave_t + 1) / 15, self.wave_left / 15)  # 0.3 s in and out
            action = action.clone()
            action[0, idx] = (1 - w) * action[0, idx] + w * want
            self.wave_left -= 1
            self.wave_t += 1
            return action
        return f

    def hurt(self, damage, source, shove: float = 1.5, lift: float = 0.5):
        """shove, lift: m/s added away from source and up (a player's hit; the sparring partner passes training's)."""
        self.health = max(0.0, self.health - damage)
        d = np.array([self.position[0] - source[0], -(self.position[2] - source[1])])
        d /= max(float(np.linalg.norm(d)), 1e-6)
        self.sim.d.qvel[:2] += shove * d
        # A downward velocity must not swallow the lift when the player catches it landing or fallen.
        if lift > 0:
            self.sim.d.qvel[2] = max(0.0, self.sim.d.qvel[2]) + lift

    # ------------------------------------------------------------------ time
    def tick(self, vel_blocks: tuple[float, float] = (0.0, 0.0), facing: float | None = None, opponent=None) -> dict:
        """One game tick (50 ms). vel_blocks: velocity to hold, blocks/s along world +x (east) and +z (south).
        facing: radians, simulation frame; None keeps facing the direction of travel (or the current heading)."""
        vx, vy = vel_blocks[0] * BLOCK_METRES, -vel_blocks[1] * BLOCK_METRES
        if facing is None:
            facing = math.atan2(vy, vx) if abs(vx) + abs(vy) > 1e-6 else float(self.runner.body()["yaw"][0])
        steps = 3 if self._tick % 2 else 2  # 2.5 control steps of 20 ms per 50 ms tick
        self._tick += 1
        hits = []
        for _ in range(steps if self.health > 0 else 0):
            if self.fighter and not (self.mode == "fight" and opponent is not None):
                self.fighter.my_cd += self.robot.physics.control_dt
            if self.mode == "fight" and opponent is not None:
                self.use(self.fighter)
                if self.fighter.target is not None and self.fighter.target["uuid"] != opponent["uuid"]:
                    self.fighter.clear_swing()
                _, hit = self.fighter.advance(opponent, self.to_sim)
                if hit:
                    hits.append(hit)
            elif self.mode == "goto" and not self.plan_error and not self.needs_plan:
                self.use(self.route.run)
                if self.route.finished:
                    self.goal_reached = True
                    self.runner.step((0.0, 0.0), facing)
                else:
                    self.route.step()
            else:
                self.use(self.walker or (self.route.run if self.route else self.fighter))
                if self.fighter:
                    self.fighter.clear_swing()
                    if self.runner is self.fighter:
                        q = self.sim.qpos
                        self.fighter.opp[0] = torch.tensor([q[0] + vx, q[1] + vy])
                        self.fighter.spawn[0, 0, 2] = q[2] - self.runner.stand
                        self.fighter.speed[0] = math.hypot(vx, vy)
                if self.route and self.runner is self.route.run:
                    # Velocity orders still have valid route/sketch inputs; idle is a waypoint at the feet.
                    q = self.sim.qpos
                    p = [q[0] + vx, q[1] + vy, q[2] - self.runner.stand]
                    self.route.set_route([q[0], q[1], p[2]], [p], [0])
                    self.route.speed = math.hypot(vx, vy)
                self.runner.step((vx, vy), facing)
        s = self.runner.body()
        from .env import FALL_HEIGHT, FALL_TILT_DEG  # training's rule exactly
        fallen = bool(s["grav"][0, 2].item() > -math.cos(math.radians(FALL_TILT_DEG))
                      or s["z"].item() - self.runner.ground(s) < FALL_HEIGHT)
        px, py, pz = self.position
        sx, sy, sz = PATCH
        cx, cz = self.origin[0] + sx / 2, self.origin[2] + sz / 2
        moved = max(abs(px - cx), abs(pz - cz)) > RECENTRE or abs(py - self.origin[1]) > 4
        if moved and (self.ready is None or self.ready((px, py, pz))):
            self._load((px, py, pz))
        d = self.sim.d
        return dict(pos=self.position, yaw=float(s["yaw"][0]), fallen=fallen, bodies=d.xpos.copy(), quats=d.xquat.copy(),
                    hits=hits, dead=self.health <= 0, health=self.health, goal_reached=self.goal_reached)
