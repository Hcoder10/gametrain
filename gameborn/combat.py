"""CPU arena controller. Observations are ArenaEnv's, on the live robot's physics state."""
import math

import mujoco
import numpy as np
import torch

from .arena import ArenaEnv, BLADE, COOLDOWN_S, DAMAGE, _segment_to_vertical
from .runner import PolicyRunner
from .sketch import SWING_MIN, SWING_TICKS
from .spec import BLOCK_METRES


class ArenaRunner(PolicyRunner):
    ROUTES = True

    def __init__(self, robot, checkpoint, heights, cell):
        super().__init__(robot, checkpoint, heights, cell)
        if not self.args.get("sketch"):
            raise ValueError("arena checkpoint must include route and sketch observations")
        self.hands = bool(self.args.get("hands"))
        self.palm = mujoco.mj_name2id(self.sim.m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self.hand = mujoco.mj_name2id(self.sim.m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.my_cd = torch.tensor([COOLDOWN_S])
        self.last_tip = torch.full((1, 3), float("nan"))
        self.rel_hist = torch.full((1, SWING_TICKS, 3), float("nan"))
        self.opp = torch.zeros(1, 2)
        self.spawn = torch.zeros(1, 1, 3)
        self.level = self.col = torch.zeros(1, dtype=torch.long)
        self.speed = torch.zeros(1)
        self.target = None
        # the fighting rhythm (arena.spacing_command) for checkpoints trained with it; _extra_obs reads these
        self.spacing = bool(self.args.get("spacing"))
        self.free = bool(self.args.get("free"))
        self.slash = bool(self.args.get("slash"))
        self.strike_on = torch.zeros(1, dtype=torch.bool)
        self.circle_phase, self.t_fight = 0.0, 0.0
        self.damage = DAMAGE  # the held sword's (LiveRobot sets it from the tier); an iron sword's by default

    def _extra_obs(self, s):
        # This is the training method itself, including the chest strike, cooldown gate and zero hands.
        out = ArenaEnv._extra_obs(self, s)
        if self.target is None:
            # A fight-only server can still stop/walk without asking the actor to strike an old target.
            from .routes import ROUTE_OBS
            out[:, ROUTE_OBS:] = 0
        return out

    def _cues(self, me):
        """The opponent's four visible cues (pvp.CUES: height off the ground m, cos of its aim error, axe in hand, shield
        raised), as the server reads them from the entity (target["cues"]); zero when it sends none."""
        from .sketch import HANDS_OBS
        c = (self.target or {}).get("cues")
        return torch.zeros(1, HANDS_OBS) if c is None else torch.tensor([c], dtype=torch.float32)

    def _no_strike(self):
        """ArenaEnv._extra_obs asks whether this fight forbids striking (training stages): in the game it never does."""
        return torch.zeros(1, dtype=torch.bool)

    def _act(self, action):
        return action[:, :self.robot.nu]

    def rebase(self, delta):
        self.last_tip += torch.as_tensor(delta, dtype=torch.float32)

    def clear_swing(self):
        """A pause or target change must not turn a stale tip position into an apparent fast swing."""
        self.last_tip.fill_(float("nan"))
        self.rel_hist.fill_(float("nan"))
        self.target = None

    def advance(self, target, to_sim):
        """One 20 ms control step; target pos/size in blocks, velocity in blocks/s. Return a hit or None."""
        dt = self.robot.physics.control_dt
        self.target = target
        foot = torch.tensor(to_sim(target["pos"]), dtype=torch.float32)
        self.opp = foot[None, :2]
        self.spawn[0, 0] = foot
        self.my_cd += dt
        d = self.opp[0] - torch.tensor(self.sim.qpos[:2], dtype=torch.float32)
        dist = d.norm().clamp(min=1e-3)
        u = d / dist
        if self.args.get("free"):  # trained without commands: no velocity, heading held, the route points at the opponent
            self.speed = torch.zeros(1)
            hit = self.hit(target)
            yaw = float(self.body()["yaw"][0])
            state = self.step((0.0, 0.0), yaw)
            return state, hit
        if self.spacing:  # the rhythm it was trained with, the same function as training
            from .arena import spacing_command
            self.t_fight += dt
            me = torch.tensor(self.sim.qpos[:2], dtype=torch.float32)[None]
            vel, facing, speed, strike = spacing_command(me, self.opp, self.my_cd, torch.tensor([self.t_fight]),
                                                         torch.tensor([self.circle_phase]))
            self.speed, self.strike_on = speed, strike
            hit = self.hit(target)
            state = self.step(tuple(vel[0].tolist()), float(facing[0]))
            return state, hit
        speed = ((dist - 0.75) * 2).clamp(-0.6, 1.2)
        self.speed = speed.abs()[None]
        # ArenaEnv checks the previous physics step before constructing this step's observation.
        hit = self.hit(target)
        state = self.step(tuple((u * speed).tolist()), math.atan2(float(u[1]), float(u[0])))
        return state, hit

    def sword_segment(self):
        """Right palm and blade tip in simulation metres, from the current body pose."""
        palm = self.sim.d.site_xpos[self.palm]
        forward = self.sim.d.xmat[self.hand, ::3]
        return np.stack((palm, palm + BLADE * forward))

    def hit(self, target):
        dt = self.robot.physics.control_dt
        palm, tip = torch.tensor(self.sword_segment(), dtype=torch.float32).split(1)
        v_rel = (tip - self.last_tip) / dt - torch.tensor(self.sim.qvel[:3], dtype=torch.float32)
        if getattr(self, "slash", False):
            fwd = (tip - palm) / (tip - palm).norm(dim=1, keepdim=True).clamp(min=1e-6)
            v_rel = v_rel - (v_rel * fwd).sum(dim=1, keepdim=True) * fwd
        speed = v_rel.norm(dim=1).nan_to_num(0.0)
        self.last_tip = tip.clone()
        z = self.spawn[0, 0, 2:3]
        hit_d = _segment_to_vertical(palm, tip, self.opp, z, z + target.get("height", 1.8) * BLOCK_METRES)
        rel = palm - torch.tensor(self.sim.qpos[:3], dtype=torch.float32)
        rel_d = rel - self.rel_hist[:, 0]
        if getattr(self, "slash", False):
            d2 = torch.tensor(self.sim.qpos[:2], dtype=torch.float32)[None] - self.opp
            u2 = d2 / d2.norm(dim=1, keepdim=True).clamp(min=1e-3)
            to_opp = torch.cat([u2, torch.zeros_like(u2[:, :1])], dim=1)
            rel_d = rel_d - (rel_d * to_opp).sum(dim=1, keepdim=True) * to_opp
        swung = rel_d.norm(dim=1).nan_to_num(0.0)
        self.rel_hist = torch.cat([self.rel_hist[:, 1:], rel[:, None]], 1)
        radius = target.get("width", 0.6) * 0.5 * BLOCK_METRES
        mine = (hit_d < radius + 0.05) & (speed > 2.0) & (swung >= SWING_MIN) & (self.my_cd >= 0.5 * COOLDOWN_S)
        if not bool(mine[0]):
            return None
        charge = float((self.my_cd / COOLDOWN_S).clamp(max=1)[0])
        self.my_cd.zero_()
        away = self.opp[0].numpy() - self.sim.qpos[:2]
        away /= max(float(np.linalg.norm(away)), 1e-3)
        # ArenaEnv's 3 m/s impulse, converted to Minecraft axes and blocks/s.
        from .arena import swing_power  # as training: a harder swing hits harder
        power = swing_power(float(speed[0]))
        return dict(target=target["uuid"], damage=getattr(self, "damage", DAMAGE) * (0.2 + 0.8 * charge ** 2) * power,
                    knockback=[float(away[0] * 3 * power / BLOCK_METRES), float(-away[1] * 3 * power / BLOCK_METRES)])
