"""The simulation server a game connects to. One line of JSON per message, over TCP.

The game is a thin client: it sends raw block states and orders, and draws the body poses it gets back. All
physics, collision shapes and policies live here.

Game -> server
    {"op": "hello", "version": 3}
    {"op": "spawn", "id": 1, "pos": [x, y, z], "yaw": 0.0}            feet position in blocks; yaw in radians, 0 = east
    {"op": "blocks", "x0":, "y0":, "z0":, "sx":, "sy":, "sz":,         answer to a "need": palette of block states and
     "palette": [{"name": "minecraft:stone", "props": {}}, ...],       one palette index per block, x fastest, then z,
     "data": [0, 0, 1, ...]}                                           then y  (index = x + sx * (z + sz * y))
    {"op": "set", "x":, "y":, "z":, "name":, "props": {}}              one block changed
    {"op": "cmd", "id": 1, "vel": [vx, vz], "facing": null}            blocks per second east and south
    {"op": "goto", "id": 1, "target": [x, y, z]}                     feet goal in blocks; Reach G1 route + parkour policy
    {"op": "follow", "id": 1, "target": "uuid"}                      continuous goto, replanned each second; null stops
    {"op": "fight", "id": 1, "target": "uuid"}                       arena policy; null stops
    {"op": "spar", "id": 1, "target": "uuid", "skill": 0.5,
     "habit": "crit"}                                                Players opponent; null target stops; omitted habit is random
                                                                      habits: plain, crit, axe, sprint, strafe, shield
    {"op": "hurt", "id": 1, "damage": 4, "from": [x, z]}             health points; source in blocks, shove away
    {"op": "stop", "id": 1}                                          cancel navigation/combat and hold zero velocity
    {"op": "remove", "id": 1}
    {"op": "tick", "entities": [{"uuid": "...", "pos": [x,y,z],        advance 50 ms (alternating 2/3 control steps)
     "vel": [vx,vy,vz], "width": 0.6, "height": 1.8,
     "yaw": 90, "on_ground": true, "item": "minecraft:iron_sword",
     "blocking": false, "sprinting": false}]}                         feet/size in blocks, velocity in blocks/s
                                                                      yaw: Minecraft degrees (0 south, 90 west); item: main-hand
                                                                      material key or null; blocking/sprinting: false for nonplayers
                                                                      include all follow/fight targets each tick

Server -> game (one reply per message)
    {"op": "welcome", "version": 3, "block_metres": 0.7323, "robot": "g1", "bodies": [names...]}
    {"op": "poses", "robots": [{"id":, "pos":, "yaw":, "fallen":, "dead":, "health":, "goal_reached":,
     "navigation_error": null, "bodies": [[x, y, z, qw, qx, qy, qz], ...],
     "sword": [[x, y, z], [x, y, z]]}], "need": [{"x0":, ...}],          palm and tip in blocks, Minecraft axes; fight/spar only
     "hits": [{"robot": 1, "target": "uuid", "damage": 6, "knockback": [vx,vz]}],
     "moves": [{"uuid": "...", "pos": [x,y,z], "yaw": 90, "item": "minecraft:iron_axe",
                "shield": false, "swing": true}]}
                                                                      knockback impulse in blocks/s (east, south)
                                                                      moves: feet include jump height; yaw in Minecraft degrees;
                                                                      item is sword/axe; shield is raised; swing includes misses
    {"op": "ok"} | {"op": "error", "message": ...}

Body positions are in blocks, Minecraft axes. Quaternions are in the simulation's frame (x east, y north, z up).
Fight cues are [height above cached collision ground in metres, cos(horizontal aim error), axe, blocking].
Unknown ground gives height zero; missing yaw gives aim zero. Spar cues come directly from Players.cues.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import socketserver

import mujoco
import numpy as np
import torch

from .live import PATCH, LiveRobot
from .mc.data import McData, mcdata
from .spec import BLOCK_METRES

VERSION = 3
LOG = logging.getLogger(__name__)
REACH = 20  # blocks around a robot whose chunks the server wants to know (its patch is 12 each way)
BELOW, ABOVE = 16, 24  # blocks under and over a robot's feet that a chunk request covers


class BlockCache:
    """Blocks the game has told us about, as 16^3 sections of state ids. Unknown blocks read as air."""

    def __init__(self, data: McData):
        self.data, self.sections = data, {}
        self.known: dict[tuple[int, int], tuple[int, int]] = {}  # chunk column -> y range received

    def _sec(self, key):
        if key not in self.sections:
            self.sections[key] = np.zeros((16, 16, 16), dtype=np.int32)
        return self.sections[key]

    def put(self, x0, y0, z0, arr: np.ndarray) -> None:
        sx, sy, sz = arr.shape
        for cx in range((x0 + 15) >> 4, (x0 + sx) >> 4):  # chunk columns this array covers completely
            for cz in range((z0 + 15) >> 4, (z0 + sz) >> 4):
                lo, hi = self.known.get((cx, cz), (y0, y0 + sy))
                self.known[(cx, cz)] = (min(lo, y0), max(hi, y0 + sy))
        for cx in range(x0 >> 4, ((x0 + sx - 1) >> 4) + 1):
            for cy in range(y0 >> 4, ((y0 + sy - 1) >> 4) + 1):
                for cz in range(z0 >> 4, ((z0 + sz - 1) >> 4) + 1):
                    xa, xb = max(x0, cx * 16), min(x0 + sx, cx * 16 + 16)
                    ya, yb = max(y0, cy * 16), min(y0 + sy, cy * 16 + 16)
                    za, zb = max(z0, cz * 16), min(z0 + sz, cz * 16 + 16)
                    self._sec((cx, cy, cz))[xa - cx * 16:xb - cx * 16, ya - cy * 16:yb - cy * 16, za - cz * 16:zb - cz * 16] = \
                        arr[xa - x0:xb - x0, ya - y0:yb - y0, za - z0:zb - z0]

    def set(self, x, y, z, state: int) -> None:
        self._sec((x >> 4, y >> 4, z >> 4))[x & 15, y & 15, z & 15] = state

    def get(self, x0, y0, z0, sx, sy, sz) -> np.ndarray:
        out = np.zeros((sx, sy, sz), dtype=np.int32)
        for cx in range(x0 >> 4, ((x0 + sx - 1) >> 4) + 1):
            for cy in range(y0 >> 4, ((y0 + sy - 1) >> 4) + 1):
                for cz in range(z0 >> 4, ((z0 + sz - 1) >> 4) + 1):
                    sec = self.sections.get((cx, cy, cz))
                    if sec is None:
                        continue
                    xa, xb = max(x0, cx * 16), min(x0 + sx, cx * 16 + 16)
                    ya, yb = max(y0, cy * 16), min(y0 + sy, cy * 16 + 16)
                    za, zb = max(z0, cz * 16), min(z0 + sz, cz * 16 + 16)
                    out[xa - x0:xb - x0, ya - y0:yb - y0, za - z0:zb - z0] = \
                        sec[xa - cx * 16:xb - cx * 16, ya - cy * 16:yb - cy * 16, za - cz * 16:zb - cz * 16]
        return out

    def missing(self, x0, z0, sx, sz, ylo, yhi) -> list[tuple[int, int]]:
        """Chunk columns overlapping the area that have not been received for the whole of [ylo, yhi)."""
        out = []
        for cx in range(x0 >> 4, ((x0 + sx - 1) >> 4) + 1):
            for cz in range(z0 >> 4, ((z0 + sz - 1) >> 4) + 1):
                got = self.known.get((cx, cz))
                if got is None or got[0] > ylo or got[1] < yhi:
                    out.append((cx, cz))
        return out

    def ground_y(self, pos, width=0.6) -> float | None:
        """Highest cached collision surface under the feet, within BELOW blocks (including slabs/stairs).

        Test the footprint, so standing on a block edge still counts. Unknown/empty columns have no ground.
        """
        x, y, z = pos
        half = width / 2
        tops = []
        for bx in range(math.floor(x - half), math.ceil(x + half)):
            for bz in range(math.floor(z - half), math.ceil(z + half)):
                for by in range(math.floor(y), math.floor(y) - BELOW - 1, -1):
                    sec = self.sections.get((bx >> 4, by >> 4, bz >> 4))
                    if sec is None:
                        continue
                    for x0, y0, z0, x1, y1, z1 in self.data.boxes(int(sec[bx & 15, by & 15, bz & 15])):
                        top = by + y1
                        if (top <= y + 1e-4 and bx + x0 < x + half and bx + x1 > x - half
                                and bz + z0 < z + half and bz + z1 > z - half):
                            tops.append(top)
        return max(tops) if tops else None


def entity_cues(cache: BlockCache, entity: dict, robot_pos) -> list[float]:
    """The four observable player cues, in pvp.CUES order; positions use Minecraft blocks/axes."""
    x, y, z = entity["pos"]
    ground = cache.ground_y(entity["pos"], entity.get("width", 0.6))
    dx, dz = robot_pos[0] - x, robot_pos[2] - z
    aim = 0.0
    if entity.get("yaw") is not None and math.hypot(dx, dz) > 1e-9:
        yaw = math.radians(entity["yaw"])
        aim = (-math.sin(yaw) * dx + math.cos(yaw) * dz) / math.hypot(dx, dz)
    return [max(0.0, y - ground) * BLOCK_METRES if ground is not None else 0.0,
            aim, float((entity.get("item") or "").endswith("_axe")), float(bool(entity.get("blocking", False)))]


def chunks_needed(cache: BlockCache, pos, reach: int = REACH) -> list[dict]:
    """Whole-chunk regions around `pos` the game still has to send. Chunk-aligned, so each is asked for once."""
    y = int(math.floor(pos[1]))
    x0, z0 = int(math.floor(pos[0])) - reach, int(math.floor(pos[2])) - reach
    # ask for a taller band than is checked, so walking up or down a little does not ask again
    return [dict(x0=cx * 16, y0=y - BELOW, z0=cz * 16, sx=16, sy=BELOW + ABOVE, sz=16)
            for cx, cz in cache.missing(x0, z0, 2 * reach, 2 * reach, y - 8, y + 12)]


def robot_bodies(model) -> list[int]:
    """The robot's own bodies, in order: everything but the world and the grip anchors (mocap bodies, hands.py)."""
    return [b for b in range(1, model.nbody) if model.body_mocapid[b] < 0]


def body_boxes(model) -> list[list[float]]:
    """For drawing: each body's bounding box in its own frame, [cx, cy, cz, hx, hy, hz] in blocks (simulation
    axes), taken over its collision geoms."""
    out = []
    for b in robot_bodies(model):
        pts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != b or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
                continue
            c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, model.geom_quat[g])
            R = R.reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(model.geom_pos[g] + R @ (c + h * np.array([sx, sy, sz])))
        if pts:
            pts = np.array(pts)
            lo, hi = pts.min(0), pts.max(0)
        else:
            lo, hi = np.full(3, -0.03), np.full(3, 0.03)
        out.append(np.round(np.concatenate([(lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)]) / BLOCK_METRES, 4).tolist())
    return out


class Sim:
    """The server's state and message handling, independent of the socket (so tests can drive it directly)."""

    def __init__(self, checkpoint: str | None = None, data: McData | None = None, *, parkour=None, arena=None):
        self.data = data or mcdata()
        self.checkpoint = checkpoint
        self.parkour, self.arena = parkour, arena
        self.cache = BlockCache(self.data)
        self.robots: dict[int, LiveRobot] = {}
        self.pending: dict[int, dict] = {}  # spawned, waiting for their blocks
        self.cmd: dict[int, tuple] = {}
        self.asked: set[tuple[int, int, int]] = set()
        self.body_names = None
        self.orders = {}
        self.spars = {}  # robot id -> sparring partner's skill, style and state (_spar)
        self.rng = np.random.default_rng(0)
        self.ticks = 0

    def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        handler = getattr(self, "_" + str(op), None) if op in {"hello", "spawn", "remove", "blocks", "set", "cmd", "tick", "goto", "follow", "fight", "spar", "hurt", "stop", "wave", "duel", "mine", "interact", "place_block", "craft", "smelt"} else None
        if handler is None:
            return dict(op="error", message=f"unknown op {op!r}")
        try:
            return handler(msg)
        except Exception as e:  # a bad message must not take the server down
            return dict(op="error", message=f"{type(e).__name__}: {e}")

    def _hello(self, m):
        if self.body_names is None:
            from .spec import build
            model = build("g1", floor=False).model
            self.body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in robot_bodies(model)]
            self.shapes = body_boxes(model)
        ver = min(VERSION, int(m.get("version", VERSION)))
        return dict(op="welcome", version=ver, block_metres=BLOCK_METRES, robot="g1", bodies=self.body_names,
                    shapes=self.shapes)

    def _spawn(self, m):
        pos = self._vector(m["pos"], 3)
        yaw = self._vector([m.get("yaw", 0.0)], 1)[0]
        self._remove(m)
        self.pending[int(m["id"])] = dict(pos=tuple(pos), yaw=yaw)
        self.cmd[int(m["id"])] = ((0.0, 0.0), None)
        return dict(op="ok", need=self._ask(m["pos"]))

    def _remove(self, m):
        for d in (self.robots, self.pending, self.cmd, self.orders, self.spars):
            d.pop(int(m["id"]), None)
        return dict(op="ok")

    def _blocks(self, m):
        ids = np.array([self._state(p) for p in m["palette"]], dtype=np.int32)
        sx, sy, sz = m["sx"], m["sy"], m["sz"]
        arr = ids[np.asarray(m["data"], dtype=np.int64)].reshape(sy, sz, sx).transpose(2, 0, 1)
        self.cache.put(m["x0"], m["y0"], m["z0"], arr)
        for bot in self.robots.values():
            bot.refresh()
        return dict(op="ok")

    def _set(self, m):
        self.cache.set(m["x"], m["y"], m["z"], self._state(m))
        for bot in self.robots.values():
            bot.needs_plan = bot.target is not None
            ox, oy, oz = bot.origin
            if ox <= m["x"] < ox + PATCH[0] and oz <= m["z"] < oz + PATCH[2]:
                bot.refresh()
        return dict(op="ok")

    def _cmd(self, m):
        rid = self._id(m)
        f = m.get("facing")
        if f is not None:
            f = self._vector([f], 1)[0]
        vel = self._vector(m["vel"], 2)
        self.cmd[rid] = (tuple(vel), None if f is None else float(f))
        self.orders.pop(rid, None)
        self.spars.pop(rid, None)
        if rid in self.robots:
            self.robots[rid].mode = "cmd"
            self.robots[rid].target = None
            self.robots[rid].plan_error = None
            self.robots[rid].goal_reached = False
        return dict(op="ok")

    def _id(self, m):
        rid = int(m["id"])
        if rid not in self.robots and rid not in self.pending:
            raise ValueError(f"no robot {rid}")
        return rid

    @staticmethod
    def _vector(value, n):
        out = np.asarray(value, dtype=float)
        if out.shape != (n,) or not np.isfinite(out).all():
            raise ValueError(f"expected {n} finite coordinates")
        return out.tolist()

    def _goto(self, m):
        rid = self._id(m)
        if not self.parkour:
            raise ValueError("goto needs --parkour")
        target = self._vector(m["target"], 3)
        self.orders[rid] = ("goto", target)
        self.cmd[rid] = ((0.0, 0.0), None)
        if rid in self.robots:
            self.robots[rid].goto(target)
        return dict(op="ok", need=self._ask(target))

    def _survival_op(self, m, kind: str):
        from .survival import build_plan, craft_plan, interact_plan, mine_plan, smelt_plan
        rid = self._id(m)
        if not self.parkour:
            raise ValueError(f"{kind} needs --parkour")
        if rid not in self.robots:
            raise ValueError("robot is waiting for blocks")
        bot = self.robots[rid]
        if kind == "mine":
            blk = self._vector(m["block"], 3)
            wps, kinds, hands = mine_plan(bot.position, blk, bot.to_sim, hits=int(m.get("hits", 3)))
        elif kind == "interact":
            blk = self._vector(m["block"], 3)
            wps, kinds, hands = interact_plan(bot.position, blk, bot.to_sim, kind=str(m.get("kind", "chest")), deposit=bool(m.get("deposit", False)))
        elif kind == "place_block":
            blk = self._vector(m["block"], 3)
            wps, kinds, hands = build_plan(bot.position, blk, bot.to_sim)
        elif kind == "craft":
            blk = self._vector(m["table"], 3)
            wps, kinds, hands = craft_plan(bot.position, blk, str(m["recipe"]), bot.to_sim)
        elif kind == "smelt":
            blk = self._vector(m["furnace"], 3)
            wps, kinds, hands = smelt_plan(bot.position, blk, bot.to_sim, fuel_count=int(m.get("fuel", 1)), ore_count=int(m.get("ore", 1)), collect=bool(m.get("collect", True)))
        else:
            raise ValueError(f"unknown survival op {kind}")
        self.orders[rid] = ("survival", kind)
        self.cmd[rid] = ((0.0, 0.0), None)
        bot.do_sketch_task(wps, kinds, hands)
        return dict(op="ok", need=self._ask(blk))

    def _mine(self, m):
        return self._survival_op(m, "mine")

    def _interact(self, m):
        return self._survival_op(m, "interact")

    def _place_block(self, m):
        return self._survival_op(m, "place_block")

    def _craft(self, m):
        return self._survival_op(m, "craft")

    def _smelt(self, m):
        return self._survival_op(m, "smelt")

    def _follow(self, m):
        return self._target_order(m, "follow", self.parkour)

    def _fight(self, m):
        return self._target_order(m, "fight", self.arena)

    def _spar(self, m):
        """A single CPU Players instance drives each partner, just as in training; no habit means a random draw."""
        from .pvp import HABITS
        habit = m.get("habit")
        if habit is not None and habit not in HABITS:
            raise ValueError(f"habit must be one of {', '.join(HABITS)}")
        skill = float(m.get("skill", 0.5))
        if not math.isfinite(skill):
            raise ValueError("skill must be finite")
        out = self._target_order(m, "spar", self.arena)
        rid = self._id(m)
        if m.get("target") is not None:
            self.spars[rid] = dict(skill=min(1.0, max(0.0, skill)), style=str(m.get("style", "robot")),
                                   habit=habit, state=None)
        return out

    def _spar_rand(self, n):
        return torch.as_tensor(self.rng.random(n), dtype=torch.float32, device="cpu")

    @staticmethod
    def _spar_direction(bot, st):
        # Players uses training axes: x east, y north (Minecraft z is south).
        return torch.tensor([[(bot.position[0] - st["pos"][0]) * BLOCK_METRES,
                              (st["pos"][2] - bot.position[2]) * BLOCK_METRES]], dtype=torch.float32)

    def _spar_step(self, rid, bot, entity, dt=0.05):
        """Return the policy opponent and the visual move after one game tick of training's Players rules."""
        from .arena import COOLDOWN_S, ROBOT_REACH, ROBOT_SPEED
        from .players import REACH, SPRINT, WALK
        from .pvp import H, Players
        sp = self.spars[rid]
        sk = torch.tensor([sp["skill"]], dtype=torch.float32)
        if sp["state"] is None:
            p = Players(1, "cpu")
            ground = self.cache.ground_y(entity["pos"], entity.get("width", 0.6))
            st = dict(pos=np.array(entity["pos"], float), vel=np.zeros(2), cd=torch.tensor([COOLDOWN_S]),
                      ground=entity["pos"][1] if ground is None else ground, players=p)
            d = self._spar_direction(bot, st)
            p.reset(torch.tensor([0]), sk, self._spar_rand, torch.atan2(d[:, 1], d[:, 0]))
            if sp["habit"] is not None:
                p.habit[:] = H[sp["habit"]]
            sp["state"] = st
        st, p = sp["state"], sp["state"]["players"]
        robo = sp["style"] != "vanilla"
        d = self._spar_direction(bot, st)
        dist = d.norm(dim=1).clamp(min=1e-3)
        u = d / dist[:, None]
        reach = torch.full_like(sk, ROBOT_REACH if robo else REACH * BLOCK_METRES)
        run = ROBOT_SPEED * (0.5 + 0.5 * sk) if robo else (WALK + (SPRINT - WALK) * sk) * BLOCK_METRES * (0.4 + 0.6 * sk)
        strafe = 0.5 * ROBOT_SPEED * sk if robo else WALK * BLOCK_METRES * 0.5 * sk
        want = torch.where((dist > 0.85 * reach)[:, None], u * run[:, None],
                           torch.stack([-u[:, 1], u[:, 0]], 1) * strafe[:, None])
        want, swing, hit, damage, kb, st["cd"] = p.step(
            dt, d, dist, reach, run, strafe, want, st["cd"] + dt, sk,
            torch.tensor([bot.health > 0]), 2.5 - 2.45 * sk, self._spar_rand)
        st["vel"] = 0.6 * st["vel"] + 0.4 * want[0].numpy()
        st["pos"][[0, 2]] += st["vel"] * [1, -1] * dt / BLOCK_METRES
        # Keep a separate ground level: feeding the previous jumped feet back in would accumulate height.
        ground = self.cache.ground_y(st["pos"], entity.get("width", 0.6))
        if ground is not None:
            st["ground"] = ground
        st["pos"][1] = st["ground"] + float(p.z[0]) / BLOCK_METRES
        if bool(hit[0]):
            bot.hurt(float(damage[0]), (float(st["pos"][0]), float(st["pos"][2])),
                     shove=1.5 * (0.3 + 0.7 * sp["skill"]) * float(kb[0]), lift=0.0)
        yaw = math.degrees(math.atan2(-math.cos(float(p.yaw[0])), -math.sin(float(p.yaw[0]))))
        opponent = dict(uuid=entity["uuid"], pos=st["pos"].tolist(),
                        vel=[float(st["vel"][0] / BLOCK_METRES), float(p.vz[0] / BLOCK_METRES),
                             float(-st["vel"][1] / BLOCK_METRES)],
                        width=entity.get("width", 0.6), height=entity.get("height", 1.8),
                        cues=p.cues(self._spar_direction(bot, st))[0].tolist())
        # Players returns to the sword after an axe swing. Render that swing with the axe for this one tick;
        # policy cues above remain exactly Players.cues, including the reset charge/weapon after a heavy swing.
        item = "minecraft:iron_axe" if bool(p.axe[0] | p.heavy[0]) else "minecraft:iron_sword"
        return opponent, dict(uuid=entity["uuid"], pos=[round(float(v), 4) for v in st["pos"]], yaw=round(yaw, 2),
                              item=item, shield=bool(p.shield_t[0] > 0), swing=bool(swing[0]))

    def _wave(self, m):
        """{"op": "wave", "id": 1, "seconds": 2.5}: a scripted wave of the right arm (not a learned skill) while the
        policy keeps balancing with everything else."""
        rid = self._id(m)
        if rid not in self.robots:
            raise ValueError("robot is waiting for blocks")
        self.robots[rid].wave(float(m.get("seconds", 2.5)))
        return dict(op="ok")

    def _duel(self, m):
        """{"op": "duel", "id": 1, "other": 2}: two robots fight each other with the arena policy, each the other's
        opponent; a hit damages and shoves the other robot in the simulation. {"other": null} stops both."""
        rid = self._id(m)
        if m.get("other") is None:
            other = self.orders.get(rid, (None, None))[1] if self.orders.get(rid, ("",))[0] == "duel" else None
            for r in (rid, other):
                if r is not None:
                    self._stop(dict(id=r))
            return dict(op="ok")
        other = int(m["other"])
        self._id(dict(id=other))
        if not self.arena or other == rid:
            raise ValueError("duel needs --arena and two different robots")
        for a, b in ((rid, other), (other, rid)):
            self.orders[a] = ("duel", b)
            self.cmd[a] = ((0.0, 0.0), None)
            if a in self.robots:
                self.robots[a].target = None
                self.robots[a].mode = "fight"
        return dict(op="ok")

    def _target_order(self, m, mode, policy):
        rid = self._id(m)
        if m.get("target") is None:
            return self._stop(m)
        if not policy:
            raise ValueError(f"{mode} needs --{'parkour' if mode == 'follow' else 'arena'}")
        self.spars.pop(rid, None)
        self.orders[rid] = (mode, str(m["target"]))
        self.cmd[rid] = ((0.0, 0.0), None)
        if rid in self.robots:
            self.robots[rid].target = None
            self.robots[rid].mode = mode
        return dict(op="ok")

    def _stop(self, m):
        return self._cmd(dict(id=m["id"], vel=[0, 0]))

    def _hurt(self, m):
        rid = self._id(m)
        damage = float(m["damage"])
        if not math.isfinite(damage) or damage < 0:
            raise ValueError("damage must be finite and nonnegative")
        source = self._vector(m["from"], 2)
        if rid not in self.robots:
            raise ValueError("robot is waiting for blocks")
        self.robots[rid].hurt(damage, source)
        return dict(op="ok", health=self.robots[rid].health)

    def _ask(self, pos) -> list[dict]:
        """Chunk regions around `pos` not yet received and not yet asked for."""
        out = []
        for r in chunks_needed(self.cache, pos):
            key = (r["x0"], r["z0"], r["y0"])
            if key not in self.asked:
                self.asked.add(key)
                out.append(r)
        return out

    def _tick(self, m):
        self.ticks += 1
        entities = {str(e["uuid"]): e for e in m.get("entities", [])}
        need = []
        for rid, p in list(self.pending.items()):
            if self._ready(p["pos"]):
                self.robots[rid] = LiveRobot(self.cache.get, self.data, self.checkpoint, p["pos"], p["yaw"], ready=self._ready,
                                             parkour=self.parkour, arena=self.arena)
                order, target = self.orders.get(rid, ("cmd", None))
                if order == "goto":
                    self.robots[rid].goto(target)
                del self.pending[rid]
            else:
                need += self._ask(p["pos"])
        out, hits, moves = [], [], []
        last = getattr(self, "_last_pos", {})
        self._last_pos = {rid: np.array(bot.position) for rid, bot in self.robots.items()}
        for rid, bot in self.robots.items():
            vel, facing = self.cmd.get(rid, ((0.0, 0.0), None))
            need += self._ask(bot.position)
            order, target = self.orders.get(rid, ("cmd", None))
            opponent = entities.get(target) if order in ("follow", "fight", "spar") else None
            if order == "duel":  # the other robot is the opponent: where it stands and how fast it moves, in blocks
                other = self.robots.get(target)
                if other is None or other.health <= 0 or bot.health <= 0:
                    bot.mode = "cmd"
                else:
                    bot.mode = "fight"
                    p = np.array(other.position)
                    v = (p - last.get(target, p)) / 0.05
                    opponent = dict(uuid=f"g1:{target}", pos=p.tolist(), vel=v.tolist(), width=0.6, height=1.8)
            if order == "spar":
                if opponent is None or rid not in self.spars:  # the partner is gone (dead or removed)
                    self.orders.pop(rid, None)
                    self.spars.pop(rid, None)
                    bot.mode = "cmd"
                else:
                    bot.mode = "fight"
                    need += self._ask(opponent["pos"])
                    opponent, move = self._spar_step(rid, bot, opponent)
                    moves.append(move)
            if order == "follow":
                if opponent is None:
                    bot.mode = "cmd"
                elif bot.mode != "goto" or self.ticks % 20 == 0:
                    bot.goto(self._vector(opponent["pos"], 3))
            elif order == "fight":
                bot.mode = "fight"
                if opponent is not None:
                    need += self._ask(opponent["pos"])
                    opponent = dict(opponent, cues=entity_cues(self.cache, opponent, bot.position))
            if bot.mode == "goto" and bot.health > 0 and bot.target is not None:
                need += self._ask(bot.target)
                if bot.needs_plan or (self.ticks % 20 == 0 and (bot.plan_error or bot.stray())):
                    bot.plan()
            s = bot.tick(vel, facing, opponent if order in ("fight", "spar", "duel") and bot.mode == "fight" else None)
            if order == "duel":  # its hits land on the other robot here, as the arena's land on the robot: the damage, and
                # the shove a robot gets in training (ArenaEnv kb_max 1.5 m/s x (0.3 + 0.7 skill), at skill 0.5), horizontal
                for h in s["hits"]:
                    other = self.robots.get(target)
                    if other is not None:
                        other.hurt(h["damage"], (float(bot.position[0]), float(bot.position[2])), shove=1.5 * 0.65, lift=0.0)
                        LOG.info("robot %s sword hit robot %s: %.3f damage, %.1f health left", rid, target, h["damage"], other.health)
                s["hits"] = []
            if order == "spar" and rid in self.spars:
                st = self.spars[rid]["state"]
                if st is not None and bool(st["players"].blocks(self._spar_direction(bot, st))[0]):
                    s["hits"] = []  # the swing already spent the robot's charge, as in ArenaEnv
            hits.extend(dict(robot=rid, **h) for h in s["hits"])
            if order == "spar" and rid in self.spars and self.spars[rid]["state"] is not None:
                for h in s["hits"]:  # training's knockback on the opponent: 3 m/s away from the robot
                    st = self.spars[rid]["state"]
                    away = (st["pos"][[0, 2]] - np.array(bot.position)[[0, 2]]) * [1, -1] * BLOCK_METRES
                    st["vel"] += 3.0 * away / max(float(np.linalg.norm(away)), 1e-3)
            for hit in s["hits"]:
                LOG.info("robot %s sword hit %s: %.3f damage", rid, hit["target"], hit["damage"])
            ids = ([mujoco.mj_name2id(bot.sim.m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in self.body_names]
                   if self.body_names else robot_bodies(bot.sim.m))
            b, q = s["bodies"][ids], s["quats"][ids]
            world = np.column_stack(bot.to_world(b.T))
            n = len(ids)
            pose = dict(id=rid, pos=[round(float(v), 4) for v in s["pos"]], yaw=round(s["yaw"], 4), fallen=s["fallen"],
                        dead=s["dead"], health=s["health"], goal_reached=s["goal_reached"], navigation_error=bot.plan_error,
                        bodies=np.round(np.concatenate([world[:n], q[:n]], 1), 4).tolist())
            if bot.mode == "fight":  # spar also runs in fight mode while the partner is present
                segment = np.column_stack(bot.to_world(bot.fighter.sword_segment().T))
                pose["sword"] = np.round(segment, 4).tolist()
            out.append(pose)
        return dict(op="poses", robots=out, need=need, hits=hits, moves=moves)

    def _ready(self, pos) -> bool:
        sx, _, sz = PATCH
        y = int(math.floor(pos[1]))
        return not self.cache.missing(int(math.floor(pos[0])) - sx // 2, int(math.floor(pos[2])) - sz // 2, sx, sz, y - 8, y + 12)

    def _state(self, entry) -> int:
        try:
            return self.data.state_id(entry["name"], entry.get("props") or {})
        except (KeyError, ValueError):
            return 0


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        sim: Sim = self.server.sim
        for line in self.rfile:
            line = line.strip()
            if not line:
                continue
            try:
                # the game and a director (film scripts) may both be connected to serve()'s threaded server
                with getattr(self.server, "lock", None) or contextlib.nullcontext():
                    reply = sim.handle(json.loads(line))
            except json.JSONDecodeError as e:
                reply = dict(op="error", message=f"bad json: {e}")
            self.wfile.write((json.dumps(reply, separators=(",", ":")) + "\n").encode())
            self.wfile.flush()


def serve(checkpoint: str | None = None, host: str = "127.0.0.1", port: int = 25690, *, parkour=None, arena=None) -> None:
    import torch
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True
    with Server((host, port), _Handler) as srv:
        import threading
        srv.lock = threading.Lock()
        srv.sim = Sim(checkpoint, parkour=parkour, arena=arena)
        print(f"gameborn sim on {host}:{port}, protocol v{VERSION}, policy {checkpoint}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--parkour")
    p.add_argument("--arena")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=25690)
    a = p.parse_args()
    if not (a.checkpoint or a.parkour or a.arena):
        p.error("supply a checkpoint or --parkour/--arena")
    serve(a.checkpoint, a.host, a.port, parkour=a.parkour, arena=a.arena)
