"""Training on routes through mined patches: go from the start to a goal by the moves the planner found.

`build_route_terrain` lays mined patches (scripts/mine_patches.py) out as a grid, one task per tile, easy rows first.
`RouteEnv` is the walking environment with the command taken from the route instead of drawn at random: head for the
next place to stand, at the speed that move needs. The policy also sees where the next two places are and what
kind of move comes next, and is paid for each place it reaches.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import terrain as T
from .env import CONTACT_HEIGHT, LocoEnv
from .sketch import SKETCH_OBS
from .mc.data import McData
from .mc.world import to_boxes
from .spec import BLOCK_METRES, Box

MOVES = {"walk": 0, "step": 0, "drop": 1, "jump": 2, "hang": 3, "built": 0}  # the policy is told a hang as a drop (route_obs)
ROUTE_OBS = 9  # two places to stand ahead (x, y, z each, robot's frame) and the kind of the next move (one-hot)
MAX_WAYPOINTS = 16
MAX_HOLDS = 24
MARGIN = 4  # blocks of ground around a route map


@dataclass
class RouteTerrain(T.Terrain):
    tile: int = 24  # blocks per side
    waypoints: np.ndarray | None = None  # [level, col, MAX_WAYPOINTS, 3] places to stand, simulation metres
    move: np.ndarray | None = None  # [level, col, MAX_WAYPOINTS] kind of the move that reaches each (MOVES)
    count: np.ndarray | None = None  # [level, col] how many are real
    crux: np.ndarray | None = None  # [level, col] the planner's difficulty of each task
    speed: np.ndarray | None = None  # [level, col, MAX_WAYPOINTS] speed asked for on a jump (m/s; 0 on other moves)
    planned: np.ndarray | None = None  # [level, col] the route came from the learned planner
    pit: np.ndarray | None = None  # [level, col, MAX_WAYPOINTS] a fall into the gap under this move is a failure
    holds: np.ndarray | None = None  # [level, col, MAX_HOLDS, 2, 3] segments a hand can grip, metres
    n_holds: np.ndarray | None = None  # [level, col]
    hand_tokens: list | None = None  # [level][col] list of (limb, kind, (x, y, z) metres, waypoint)
    breakable: np.ndarray | None = None  # [level, col, MAX_BREAKABLE, 4] blocks to break: centre (metres), hits
    n_breakable: np.ndarray | None = None  # [level, col]
    names: list | None = None


def merge_boxes(boxes: list[Box]) -> list[Box]:
    """Join boxes that touch and share their other two extents (and friction) into one, along x, then y, then z.
    Sub-block shapes (snow layers, slabs) come out of the block converter one per column; terraces of them
    are thousands of boxes until merged."""
    r = lambda q: round(q, 4)
    for ax in (0, 1, 2):
        o = [i for i in range(3) if i != ax]
        groups: dict[tuple, list[Box]] = {}
        for b in boxes:
            groups.setdefault((r(b.center[o[0]]), r(b.half[o[0]]), r(b.center[o[1]]), r(b.half[o[1]]), b.friction, b.rgba), []).append(b)
        boxes = []
        for g in groups.values():
            g.sort(key=lambda b: b.center[ax])
            lo, hi, first = g[0].center[ax] - g[0].half[ax], g[0].center[ax] + g[0].half[ax], g[0]
            for b in g[1:] + [None]:
                if b is not None and abs(b.center[ax] - b.half[ax] - hi) < 1e-4:
                    hi = b.center[ax] + b.half[ax]
                    continue
                c, h = list(first.center), list(first.half)
                c[ax], h[ax] = (lo + hi) / 2, (hi - lo) / 2
                boxes.append(Box(tuple(c), tuple(h), first.friction, first.rgba))
                if b is not None:
                    lo, hi, first = b.center[ax] - b.half[ax], b.center[ax] + b.half[ax], b
    return boxes


JUMP_SPEED = {"halfgap": 1.2, "button": 1.2, "": 2.0}  # m/s asked for on a jump and its run-up, by family
HAND_FAMILIES = ("button", "bars", "mantle", "bridge", "mine", "ladder", "interact", "compose")  # need hands; routes written by their generator, not planned
FAMILIES_HANDS = ("real_walk", "terrace", "real_drop", "trench", "halfgap", "button", "bars", "mantle", "bridge", "mine", "gapdown", "real_jump", "neo",
                  "stairs", "ladder", "interact", "compose")
PLACEABLE = 8  # block slots a robot with hands has (building.py): those it places, and those it starts with to break
MAX_BREAKABLE = 4
FAMILIES = ("real_walk", "terrace", "real_drop", "trench", "halfgap", "gapdown", "real_jump", "terrace")
FAMILIES_SURVIVAL = ("chop_mine", "door_chest", "build", "craft", "smelt", "survival_chain", "real_walk", "terrace")
SURVIVAL_WORKSTATION_FAMILIES = ("craft", "smelt", "door_chest")
SURVIVAL_HOLD_FAMILIES = ("chop_mine", "door_chest", "build", "craft", "smelt", "survival_chain")


def robot_for(checkpoint: str, boxes, **kw):
    """The robot a saved policy runs: with hands, it also has its blocks to place."""
    from .spec import build
    a = torch.load(checkpoint, map_location="cpu", weights_only=False)["args"]
    if a.get("revo2"):
        from .mc.items import revo2_hands
        kw["add"] = tuple(kw.get("add", ())) + (revo2_hands(),)
    return build("g1", boxes=boxes, floor=False, placeable=PLACEABLE if a.get("hands") else 0, **kw)


def families_for(checkpoint: str) -> tuple | None:
    """The task families a saved policy was trained on: with hands, the hand families too."""
    a = torch.load(checkpoint, map_location="cpu", weights_only=False)["args"]
    return FAMILIES_HANDS if a.get("hands") else None


def family(entry: dict, task: dict) -> str:
    """Which ladder a task belongs to: the generated families by how they were made, real terrain by its hardest move."""
    for key, name in (("step16", "terrace"), ("trench16", "trench"), ("gapdown16", "gapdown"), ("halfgap", "halfgap"),
                      ("button16", "button"), ("bars16", "bars"), ("mantle16", "mantle"), ("bridge16", "bridge"), ("mine16", "mine"),
                      ("neo16", "neo"), ("stepup16", "stairs"), ("ladder16", "ladder"), ("interact16", "interact"), ("compose16", "compose"),
                      ("chop16", "chop_mine"), ("doorchest16", "door_chest"), ("build16", "build"), ("craft16", "craft"), ("smelt16", "smelt"), ("survchain16", "survival_chain")):
        if key in entry:
            return name
    return "real_jump" if "jump" in task["moves"] else "real_drop" if "drop" in task["moves"] else "real_walk"


def build_route_terrain(patches: Path, data: McData, levels: int = 6, cols: int = 8, seed: int = 0,
                        families: tuple[str, ...] | None = None, colours: bool = False, planner=None,
                        body=None) -> RouteTerrain:
    """One column per family of task (FAMILIES, cut or repeated to `cols`), each its own ladder: the family's tasks
    sorted by the planner's difficulty and one drawn for each of `levels` rows. A robot stays in its column, so
    being stuck on one kind of move (a tall step, say) does not keep it from practising another (a drop).
    planner: a trained plannet.Planner. Where it finds a route (for `body`, reach.LEGS by default) that route
    replaces the hand-planned one, so a motion policy is trained on, and tested with, the routes it will be given."""
    patches = Path(patches)
    index = json.loads((patches / "index.json").read_text())
    rng = np.random.default_rng(seed)
    def rung(e, t):
        """Where a task sits on its family's ladder: generated families by the knob that made them (a jump is
        easiest with the landing a block lower, hardest on the level), real terrain by difficulty, then by how
        many moves on the route are not walking."""
        if "gapdown16" in e:
            return -e["gapdown16"]
        hard = sum(n for k, n in t["moves"].items() if k != "walk")
        for key in ("step16", "trench16", "halfgap", "button16", "bars16", "mantle16", "bridge16", "mine16", "neo16", "stepup16", "ladder16", "interact16", "compose16",
                    "chop16", "doorchest16", "build16", "craft16", "smelt16", "survchain16"):
            if key in e:
                return e[key]
        return t["crux"] * 100 + hard

    tasks = [(t["crux"], rung(e, t), e["name"], k, family(e, t)) for e in index for k, t in enumerate(e["tasks"])
             if len(t["route"]) <= MAX_WAYPOINTS]
    tasks.sort(key=lambda t: (t[1], t[0]))
    have = {f for *_, f in tasks}
    families = tuple(f for f in (families or FAMILIES) if f in have)
    families = tuple(families[c % len(families)] for c in range(cols))
    grid = [[None] * cols for _ in range(levels)]
    for c, fam in enumerate(families):
        own = [i for i, t in enumerate(tasks) if t[4] == fam]
        for lvl, chunk in enumerate(np.array_split(np.array(own), levels)):
            grid[lvl][c] = int(rng.choice(chunk)) if len(chunk) else own[min(lvl * len(own) // levels, len(own) - 1)]
    rows = grid
    by_name = {e["name"]: e for e in index}
    first = np.load(patches / f"{index[0]['name']}.npz")["blocks"]
    tile, height = first.shape[0], first.shape[1]
    base = height // 2
    M = MARGIN  # blocks of ground around the whole map, continuing its edges: no tile's edge is the world's edge
    v = np.zeros((cols * tile + 2 * M, height, levels * tile + 2 * M), dtype=np.int32)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    wps = np.zeros((levels, cols, MAX_WAYPOINTS, 3), dtype=np.float32)
    move = np.zeros((levels, cols, MAX_WAYPOINTS), dtype=np.int64)
    count = np.zeros((levels, cols), dtype=np.int64)
    crux = np.zeros((levels, cols), dtype=np.float32)
    speed = np.zeros((levels, cols, MAX_WAYPOINTS), dtype=np.float32)
    names = [[None] * cols for _ in range(levels)]
    planned = np.zeros((levels, cols), dtype=bool)  # tiles whose route came from the learned planner
    pit = np.zeros((levels, cols, MAX_WAYPOINTS), dtype=bool)
    holds = np.zeros((levels, cols, MAX_HOLDS, 2, 3), dtype=np.float32)
    n_holds = np.zeros((levels, cols), dtype=np.int64)
    hand_tokens = [[[] for _ in range(cols)] for _ in range(levels)]
    breakable = np.zeros((levels, cols, MAX_BREAKABLE, 4), dtype=np.float32)
    n_breakable = np.zeros((levels, cols), dtype=np.int64)
    from .sketch import K as KIND, L as LIMB
    to_sim = lambda x, y, z: (x * BLOCK_METRES, -z * BLOCK_METRES, (y - base) * BLOCK_METRES)
    extras, bars = [], []
    for lvl, chunk in enumerate(rows):
        for c, i in enumerate(chunk):
            cx_i, _, name, k, _ = tasks[i]
            e, t = by_name[name], by_name[name]["tasks"][k]
            saved = np.load(patches / f"{name}.npz")
            ox, oz = c * tile + M, lvl * tile + M
            v[ox:ox + tile, :, oz:oz + tile] = saved["blocks"]
            if "bars" in saved:  # thin collision boxes that are not ground (monkey bars): boxes, not in the height map
                bars += [(x0 + ox, y0, z0 + oz, x1 + ox, y1, z1 + oz) for x0, y0, z0, x1, y1, z1 in saved["bars"].tolist()]
            if "extras" in saved and len(saved["extras"]):  # boxes that are not blocks (training scaffolding), block coordinates
                extras += [(x0 + ox, y0, z0 + oz, x1 + ox, y1, z1 + oz) for x0, y0, z0, x1, y1, z1 in saved["extras"].tolist()]
            spawn[lvl, c] = to_sim(e["start"][0] + ox, e["start"][1], e["start"][2] + oz)
            route = t["route"]
            if planner is not None and families[c] not in ("halfgap",) + HAND_FAMILIES:  # their routes are not plannable
                from . import reach
                from .plannet import plan_easy_route
                learned, _ = plan_easy_route(planner, reach.Reach(saved["blocks"], data, body or reach.LEGS), e["start"], t["goal"])
                if learned and len(learned) <= MAX_WAYPOINTS:
                    route, planned[lvl, c] = [(kind, list(pos)) for kind, pos in learned], True
            before = e["start"][1]
            for j, (kind, (x, y, z)) in enumerate(route):
                wps[lvl, c, j] = to_sim(x + ox, y, z + oz)
                # a step of more than a fifth of a block (15 cm) is not a walking move either: it is told to the
                # policy, and rewarded, as a drop, so the walking terms and the anchor to the walker let go of it
                move[lvl, c, j] = MOVES["drop"] if kind == "step" and abs(y - before) > 0.2 else MOVES[kind]
                pit[lvl, c, j] = kind in ("jump", "hang", "built")
                before = y
                if kind == "jump":  # a half-width gap is a long stride, not a sprint
                    speed[lvl, c, j] = JUMP_SPEED.get(families[c], JUMP_SPEED[""])
            n = len(route)
            for k, (a0, a1) in enumerate(e.get("holds", [])[:MAX_HOLDS]):  # block coordinates -> metres
                holds[lvl, c, k] = (to_sim(a0[0] + ox, a0[1], a0[2] + oz), to_sim(a1[0] + ox, a1[1], a1[2] + oz))
                n_holds[lvl, c] = k + 1
            if "breakable" in saved:
                for k, (x, y, z, hits) in enumerate(saved["breakable"].tolist()[:MAX_BREAKABLE]):
                    breakable[lvl, c, k] = (*to_sim(x + ox, y, z + oz), hits)
                    n_breakable[lvl, c] = k + 1
            for limb, kd, (x, y, z), w in t.get("hand", []):
                hand_tokens[lvl][c].append((LIMB[limb], KIND[kd], to_sim(x + ox, y, z + oz), w))
            wps[lvl, c, n:], count[lvl, c], crux[lvl, c], names[lvl][c] = wps[lvl, c, n - 1], n, cx_i, f"{name}#{k}"
    # the margin: the map's outermost block columns, continued outward
    v[:M], v[-M:] = v[M:M + 1], v[-M - 1:-M]
    v[:, :, :M], v[:, :, -M:] = v[:, :, M:M + 1], v[:, :, -M - 1:-M]
    boxes = merge_boxes(to_boxes(v, data, origin=(0.0, float(base), 0.0), colours=colours))
    heights = T._height_map(v, data) + (T.BASE - base) * BLOCK_METRES
    for x0, y0, z0, x1, y1, z1 in extras:  # same axes and origin as to_boxes
        lo, hi = np.array([x0, -z1, y0 - base]) * BLOCK_METRES, np.array([x1, -z0, y1 - base]) * BLOCK_METRES
        boxes.append(Box(tuple((lo + hi) / 2), tuple((hi - lo) / 2), 1.0))
        ix = [i for i in range(int(x0 * T.CELLS), int(np.ceil(x1 * T.CELLS))) if x0 <= (i + 0.5) / T.CELLS <= x1]
        iz = [i for i in range(int(z0 * T.CELLS), int(np.ceil(z1 * T.CELLS))) if z0 <= (i + 0.5) / T.CELLS <= z1]
        if ix and iz:
            heights[np.ix_(ix, iz)] = np.maximum(heights[np.ix_(ix, iz)], (y1 - base) * BLOCK_METRES)
    for x0, y0, z0, x1, y1, z1 in bars:
        lo, hi = np.array([x0, -z1, y0 - base]) * BLOCK_METRES, np.array([x1, -z0, y1 - base]) * BLOCK_METRES
        boxes.append(Box(tuple((lo + hi) / 2), tuple((hi - lo) / 2), 1.0, (0.35, 0.35, 0.38, 1.0), bar=True))
    return RouteTerrain(boxes=tuple(boxes), heights=heights, spawn=spawn, kinds=families, levels=levels,
                        tile=tile, waypoints=wps, move=move, count=count, crux=crux, names=names, speed=speed, planned=planned,
                        pit=pit, holds=holds, n_holds=n_holds, hand_tokens=hand_tokens, breakable=breakable, n_breakable=n_breakable)


def route_obs(pos: torch.Tensor, yaw: torch.Tensor, feet_z: torch.Tensor, here: torch.Tensor, after: torch.Tensor,
              kind: torch.Tensor) -> torch.Tensor:
    """What the policy is told about its route: the next two places to stand, in its own frame (forward, left, up
    from its feet), and the kind of move that reaches the first. Shared by training and anything that runs the policy."""
    c, s = torch.cos(yaw), torch.sin(yaw)

    def rel(p):
        dx, dy = p[:, 0] - pos[:, 0], p[:, 1] - pos[:, 1]
        return torch.stack([c * dx + s * dy, -s * dx + c * dy, p[:, 2] - feet_z], 1)

    kind = torch.where(kind == MOVES["hang"], torch.full_like(kind, MOVES["drop"]), kind)  # not a walk, the feet's business is elsewhere
    return torch.cat([rel(here), rel(after), torch.nn.functional.one_hot(kind, 3).float()], 1)


class RouteEnv(LocoEnv):
    EXTRA_OBS = ROUTE_OBS
    RESAMPLE = False

    def __init__(self, robot, terrain: RouteTerrain, n: int, device: str = "cuda:0", reach_m: float = 0.4,
                 jump_speed: float = 2.0, waypoint_bonus: float = 0.5, goal_bonus: float = 2.0, hard_landing: float = 0.5,
                 jump_bonus: float = 2.0, stall_s: float = 4.0, **kw):
        """reach_m: how close (horizontally) counts as standing on a waypoint; one that is not the last also counts
        once the robot has passed it and is nearer the next. jump_speed: the speed commanded on a jump move and
        on the move before it (the run-up); other moves use a walking speed drawn per episode. hard_landing:
        weight of the penalty for the body being stopped harder than 3 g with a foot on the ground. jump_bonus:
        extra pay for a waypoint reached by a jump. stall_s: going this long without reaching a waypoint ends the
        episode as a failure; without it, standing in front of a gap collecting the posture and balance terms
        pays better than trying to cross."""
        self.hard_landing, self.jump_bonus, self.stall_s = hard_landing, jump_bonus, stall_s
        self.reach_m, self.jump_speed, self.waypoint_bonus, self.goal_bonus = reach_m, jump_speed, waypoint_bonus, goal_bonus
        dev = torch.device(device)
        self.wps = torch.tensor(terrain.waypoints, dtype=torch.float32, device=dev)
        self.move = torch.tensor(terrain.move, device=dev)
        self.count = torch.tensor(terrain.count, device=dev)
        self.jspeed = torch.tensor(terrain.speed, dtype=torch.float32, device=dev)
        self.pit = torch.tensor(terrain.pit, device=dev)
        self.wi = torch.zeros(n, dtype=torch.long, device=dev)
        self.walk_speed = torch.ones(n, device=dev)
        self.got_jump = torch.zeros(n, device=dev)  # waypoints reached this step that were jumps
        self.since = torch.zeros(n, dtype=torch.long, device=dev)  # control ticks since the last waypoint
        self.prev_vz = torch.zeros(n, device=dev)
        self.got = torch.zeros(n, device=dev)  # waypoints reached this step
        self.success: list[float] = []
        self.progress: list[float] = []
        self.by_level: dict[int, list[float]] = {}
        self.by_family: dict[str, list[float]] = {}
        self.frozen = False  # testing: robots keep their row
        self.row_terms: dict[str, dict[int, list[float]]] = {}
        self.episodes = torch.zeros(n, dtype=torch.long, device=dev)
        self.first_ok = torch.zeros(n, device=dev)  # did each robot's first episode reach the goal
        self.first_frac = torch.zeros(n, device=dev)
        self.first_time = torch.zeros(n, device=dev)  # how long each robot's first episode took, seconds
        kw.setdefault("episode_s", 25.0)
        super().__init__(robot, terrain, n, device, **kw)
        self.tile_m, self.spawn_jitter = terrain.tile * BLOCK_METRES, 0.1
        # routes may end in a tile's outermost column, and a robot still settling from a step overshoots its last
        # waypoint a little: leaving is a whole block past the tile's edge. (Measured from the start, which is half a
        # block off the tile's centre: with half a block, one side fired at the edge itself and cut those routes off.)
        self.edge_margin = -1.0 * BLOCK_METRES

    # the route replaces the random command
    def _target(self, ids=slice(None), ahead: int = 0):
        lv, co = self.level[ids], self.col[ids]
        i = (self.wi[ids] + ahead).minimum(self.count[lv, co] - 1)
        return self.wps[lv, co, i], self.move[lv, co, i]

    def _steer(self, ids, pos) -> None:
        tgt, kind = self._target(ids)
        d = tgt[:, :2] - pos
        dist = d.norm(dim=1).clamp(min=1e-3)
        lv, co = self.level[ids], self.col[ids]
        last = self.count[lv, co] - 1
        here, ahead = self.jspeed[lv, co, self.wi[ids].minimum(last)], self.jspeed[lv, co, (self.wi[ids] + 1).minimum(last)]
        asked = torch.maximum(here, ahead)  # the jump's own speed, also on the move before it (the run-up)
        speed = torch.where(asked > 0, asked, self.walk_speed[ids])
        self.speed[ids] = speed
        self.vel_w[ids] = d / dist[:, None] * speed[:, None]
        # keep the heading while standing on the target, so the facing command does not spin
        self.facing[ids] = torch.where(dist > 0.15, torch.atan2(d[:, 1], d[:, 0]), self.facing[ids])

    def _sample_commands(self, ids: torch.Tensor) -> None:
        self.wi[ids] = 0
        self.since[ids] = 0
        self.walk_speed[ids] = self._rand(len(ids), lo=0.5, hi=min(self.max_speed, 1.0))
        self._steer(ids, self.spawn[self.level[ids], self.col[ids]][:, :2])

    def _update_commands(self) -> None:
        pos = self.sim.qpos[:, 0:2]
        feet_z = self.sim.qpos[:, 2] - self.stand
        tgt, _ = self._target()
        nxt, _ = self._target(ahead=1)
        dist = (tgt[:, :2] - pos).norm(dim=1)
        last = self.wi >= self.count[self.level, self.col] - 1
        passed = ~last & (dist < 0.75) & ((nxt[:, :2] - pos).norm(dim=1) < dist)  # went by it: do not turn back
        there = ((dist < self.reach_m) | passed) & ((tgt[:, 2] - feet_z).abs() < 0.35)
        there &= self.wi < self.count[self.level, self.col]
        there &= ~self._held()  # the route waits here until a key contact is made (SketchEnv: presses)
        _, kind_now = self._target()
        self.got = there.float()
        self.got_jump = (there & (kind_now == MOVES["jump"])).float()
        self.since = torch.where(there, torch.zeros_like(self.since), self.since + 1)
        self.wi = self.wi + there.long()
        self._steer(slice(None), pos)

    def _extra_obs(self, s):
        here, kind = self._target()
        after, _ = self._target(ahead=1)
        return route_obs(s["pos"][:, 0:2], s["yaw"], s["z"] - self.stand, here, after, kind)

    def _bonus(self, s):
        done = self.wi >= self.count[self.level, self.col]
        return self.waypoint_bonus * self.got + self.jump_bonus * self.got_jump + self.goal_bonus * (self.got * done.float())

    def _shape(self, t: dict, s, down) -> None:
        """A drop or a jump is not a walk: on those moves the walking terms that punish leaving the ground are
        dropped (vertical speed, the walking posture, the 10 cm swing height) and a hard landing is charged."""
        _, kind = self._target()
        aerial = kind != MOVES["walk"]
        t["track_lin"] = torch.where(aerial, 2.0 * torch.exp(-(self.vel_w - s["vel_w"]).square().sum(1) / 0.25), t["track_lin"])
        t["pose"] = torch.where(aerial, torch.exp(-(s["jq"].square() / self.pose_std[2].square()).mean(1)), t["pose"])
        for k in ("foot_clearance", "foot_swing"):
            t[k] = torch.where(aerial, torch.zeros_like(t[k]), t[k])
        vz = self.sim.qvel[:, 2]
        stop_g = ((vz - self.prev_vz) / self.dt / 9.81 - 3.0).clamp(0.0, 10.0)  # being stopped harder than 3 g
        t["hard_landing"] = -self.hard_landing * stop_g.square() * (down.any(1) & ~self.fresh).float()
        self.prev_vz = vz.clone()
        if int(self.steps[0]) % 8 == 0:  # a sample of the reward terms by row, so a gait going bad shows where
            for k in ("track_lin", "pose", "action_rate", "foot_slip", "hard_landing"):
                for lv in self.level.unique().tolist():
                    self.row_terms.setdefault(k, {}).setdefault(lv, []).append(float(t[k][self.level == lv].mean()))

    def _failed(self, s):
        """On a jump move, being well below both the take-off and the landing means the robot is in the gap."""
        tgt, kind = self._target()
        lv, co = self.level, self.col
        prev = torch.where((self.wi > 0)[:, None], self.wps[lv, co, (self.wi - 1).clamp(min=0)], self.spawn[lv, co])
        feet_z = self.sim.qpos[:, 2] - self.stand
        pit = self.pit[lv, co, self.wi.minimum(self.count[lv, co] - 1)]
        in_gap = pit & (feet_z < torch.minimum(tgt[:, 2], prev[:, 2]) - 0.45)
        return in_gap | (self.since * self.dt > self.stall_s)

    def walking(self) -> torch.Tensor:
        """Robots whose current move is plain walking: not a drop, a jump, or the run-up to a jump. Only these are
        held to the old policy's actions."""
        _, kind = self._target()
        _, after = self._target(ahead=1)
        return (kind == MOVES["walk"]) & (after != MOVES["jump"])

    def _finished(self, s):
        return self.wi >= self.count[self.level, self.col]

    def _promote(self, ids: torch.Tensor, fell: torch.Tensor) -> None:
        """Reaching the goal earns a harder row and anything else an easier one, so each robot settles on the rows
        it finishes about half the time. One reset in five goes back to a random easier row, so what was learned
        first keeps being practised."""
        n = self.count[self.level[ids], self.col[ids]]
        frac = self.wi[ids].float() / n
        ok = (self.wi[ids] >= n) & ~fell[ids] & self._task_ok(ids)
        self.success += ok.float().tolist()
        self.progress += frac.tolist()
        for lv, co, o in zip(self.level[ids].tolist(), self.col[ids].tolist(), ok.float().tolist()):
            self.by_level.setdefault(lv, []).append(o)
            self.by_family.setdefault(self.terrain.kinds[co], []).append(o)
        new = self.episodes[ids] == 0
        self.first_ok[ids] = torch.where(new, ok.float(), self.first_ok[ids])
        self.first_frac[ids] = torch.where(new, frac, self.first_frac[ids])
        self.first_time[ids] = torch.where(new, self.steps[ids].float() * self.dt, self.first_time[ids])
        self.episodes[ids] += 1
        if self.frozen:
            return
        lvl = self.level[ids] + ok.long() - (~ok).long()
        lvl = torch.where(lvl >= self.levels, torch.randint_like(lvl, 0, self.levels), lvl).clamp(min=0)
        easier = (self._rand(len(ids), lo=0.0, hi=1.0) * (lvl + 1).float()).long().clamp(max=self.levels - 1)
        lvl = torch.where(self._rand(len(ids), lo=0.0, hi=1.0) < 0.2, easier, lvl)
        self.level[ids] = lvl

    def _held(self) -> torch.Tensor:
        """Robots whose next waypoint must wait for a key contact: none here."""
        return torch.zeros(self.n, dtype=torch.bool, device=self.dev)

    def _task_ok(self, ids) -> torch.Tensor:
        """Besides reaching the goal, did it do what the task was for? (A subclass may ask more.)"""
        return torch.ones(len(ids), dtype=torch.bool, device=self.dev)

    def pop_row_terms(self) -> dict[str, dict[int, float]]:
        out = {k: {lv: sum(v) / len(v) for lv, v in sorted(rows.items())} for k, rows in self.row_terms.items()}
        self.row_terms = {}
        return out

    def pop_family_stats(self) -> dict[str, float]:
        """Share of finished episodes that reached the goal, by family of task, since the last call."""
        out = {k: sum(v) / len(v) for k, v in sorted(self.by_family.items())}
        self.by_family = {}
        return out

    def pop_route_stats(self) -> tuple[float, float, dict[int, float]]:
        """(share of finished episodes that reached the goal, mean share of the route covered, the first by row)."""
        m = lambda x: sum(x) / len(x) if x else float("nan")
        out = m(self.success), m(self.progress), {k: m(v) for k, v in sorted(self.by_level.items())}
        self.success, self.progress, self.by_level = [], [], {}
        return out


def press_holds(kind: torch.Tensor, pos: torch.Tensor, wp: torch.Tensor, wps: torch.Tensor, hold_tiles: torch.Tensor | None = None) -> torch.Tensor:
    """For each sketch token [tiles, T]: the route waypoint that does not count as reached until the token is made
    (-1: none). Only presses: a block to break, a gap to bridge or a bar to take stop the body by themselves, but a
    button beside the course can be walked past, and a policy that could walk past never learned to press from a
    tile's start (0 of 64 on every run to x25). The hold is at whichever of the two waypoints around the press is
    nearer it; on a tie (a press in mid-air over a slot) at the later one, so a missed press is a failed task, not a
    press from standing. wps [tiles, W, 3]."""
    from .sketch import K
    tiles, W = wps.shape[0], wps.shape[1]
    a, b = (wp - 1).clamp(0, W - 1), wp.clamp(0, W - 1)
    t = torch.arange(tiles, device=wps.device)[:, None]
    da, db = (wps[t, a] - pos).norm(dim=-1), (wps[t, b] - pos).norm(dim=-1)
    at = torch.where(da < db - 0.1, a, b)
    mask = kind == K["press"]
    if hold_tiles is not None:
        mask = mask | (hold_tiles[:, None] & ((kind == K["place"]) | (kind == K["strike"])))
    return torch.where(mask, at, torch.full_like(at, -1))


def grab_targets(limb, kind, where, real):
    """From the next sketch tokens [n, A]: for each hand, the point of its first grab token among them [n, 2, 3] and
    whether there is one [n, 2]. A hand may catch only there (hands.Grip)."""
    from .sketch import K, L
    n = limb.shape[0]
    target = torch.zeros(n, 2, 3, device=limb.device)
    aimed = torch.zeros(n, 2, dtype=torch.bool, device=limb.device)
    for k, name in enumerate(("left_hand", "right_hand")):
        mine = real & (kind == K["grab"]) & (limb == L[name])
        first = mine.float().argmax(1)
        aimed[:, k] = mine.any(1)
        target[:, k] = where[torch.arange(n, device=limb.device), first]
    return target, aimed


def route_tokens(terrain: RouteTerrain, device) -> tuple:
    """The key-contact tokens of every tile, packed (sketch.pack), tile index = level * cols + col."""
    from .sketch import pack, tokens_from_route
    levels, cols = terrain.spawn.shape[:2]
    toks = []
    for lvl in range(levels):
        for c in range(cols):
            feet = tokens_from_route(torch.tensor(terrain.spawn[lvl, c]), torch.tensor(terrain.waypoints[lvl, c]),
                                     torch.tensor(terrain.move[lvl, c]), int(terrain.count[lvl, c]), MOVES)
            hands = terrain.hand_tokens[lvl][c] if terrain.hand_tokens is not None else []
            # in waypoint order; within a waypoint the take-off first, then the hands, then the landing
            order = lambda tk, seq: (tk[3], {1: 0, 2: 2}.get(int(tk[1]), 1), seq)
            merged = sorted([(order(tk, i), tk) for i, tk in enumerate(feet)] + [(order(tk, i), tk) for i, tk in enumerate(hands)],
                            key=lambda x: x[0])
            toks.append([(tk[0], tk[1], torch.as_tensor(tk[2], dtype=torch.float32), tk[3]) for _, tk in merged])
    return pack(toks, device)


class SketchEnv(RouteEnv):
    """RouteEnv with the motion sketch: the policy also sees the next key contacts (sketch.py) and is paid for
    making them where they were asked."""
    EXTRA_OBS = ROUTE_OBS + SKETCH_OBS

    def __init__(self, robot, terrain: RouteTerrain, n: int, device: str = "cuda:0", hands: bool = False, hang_start: float = 0.5,
                 jump_start: float = 0.3, arm_table: str | None = "out/arm_table.pt", arm_weight: float = 1.0, **kw):
        """hands: the policy has two more actions (grip, left and right; gripping where > 0) and sees each hand's
        grip state; holds come from the terrain (hands.py). hang_start: share of monkey-bar episodes (over a pit)
        that start hanging partway along. jump_start: share of episodes on tiles with jumps that start at one.
        Starting in the middle of a skill is what makes a skill reached only at the end of a walk learnable."""
        from .sketch import HANDS_OBS, SketchTracker
        dev = torch.device(device)
        self.cols_ = terrain.spawn.shape[1]
        self.sketch = SketchTracker(*route_tokens(terrain, dev), n)
        self.sketch_pay = torch.zeros(n, device=dev)
        self.hands = hands
        self.act_dim = robot.nu + (2 if hands else 0)
        if hands:
            from .hands import Grip
            self.EXTRA_OBS = ROUTE_OBS + SKETCH_OBS + HANDS_OBS
            lv, co = terrain.spawn.shape[:2]
            self.grip = Grip(torch.tensor(terrain.holds, device=dev).reshape(lv * co, MAX_HOLDS, 2, 3),
                             torch.tensor(terrain.n_holds, device=dev).reshape(-1), n)
        self.hang_start, self.jump_start = hang_start, jump_start
        self.arm_prior, self.arm_weight = None, arm_weight
        if hands and arm_table and Path(arm_table).exists():
            from .armprior import ArmPrior
            self.arm_prior = ArmPrior(arm_table, robot.joint_names, dev)
        super().__init__(robot, terrain, n, device, **kw)
        lv_s, co_s = terrain.spawn.shape[:2]
        self.surv_hold_tile = torch.tensor([terrain.kinds[c] in SURVIVAL_HOLD_FAMILIES for l in range(lv_s) for c in range(co_s)], device=dev)
        self.workstation_tile = torch.tensor([terrain.kinds[c] in SURVIVAL_WORKSTATION_FAMILIES for l in range(lv_s) for c in range(co_s)], device=dev)
        self.surv_chain_tile = torch.tensor([terrain.kinds[c] == "survival_chain" for l in range(lv_s) for c in range(co_s)], device=dev)
        self.press_hold = press_holds(self.sketch.kind, self.sketch.pos, self.sketch.wp, self.wps.reshape(-1, self.wps.shape[2], 3), hold_tiles=self.surv_hold_tile)
        lv_, co_ = terrain.spawn.shape[:2]
        self.jump_tile = torch.tensor([bool((terrain.move[l, c, :terrain.count[l, c]] == MOVES["jump"]).any())
                                       for l in range(lv_) for c in range(co_)], device=dev)
        if hands:
            import mujoco
            import warp as wp
            from .hands import PALMS
            m = robot.model
            # the hanging pose: arms straight up (the highest reach), legs as in the stand
            q = torch.tensor(robot.init_qpos, dtype=torch.float32)
            for nm, adr in zip(robot.joint_names, robot.qadr):
                if "shoulder_pitch" in nm:
                    q[adr] = -3.09
                elif "elbow" in nm:
                    q[adr] = 1.49
                elif "shoulder_roll" in nm:
                    q[adr] = 0.3 if "left" in nm else -0.3
            d0 = mujoco.MjData(m)
            d0.qpos[:] = q.numpy()
            mujoco.mj_forward(m, d0)
            pal = torch.tensor(d0.site_xpos[[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, p) for p in PALMS]], dtype=torch.float32)
            self.hang_q = q.to(dev)
            self.hang_palms = (pal - q[:3]).to(dev)  # each palm relative to the root (the pose faces +x)
            self.hang_palm = self.hang_palms.mean(0)
            lv, co = terrain.spawn.shape[:2]
            self.holds_t = torch.tensor(terrain.holds, device=dev).reshape(lv * co, MAX_HOLDS, 2, 3)
            self.n_holds_t = torch.tensor(terrain.n_holds, device=dev).reshape(-1)
            # every bars rung, pit or not: on the bottom rungs hanging is optional, but a policy that never hangs there
            # is never promoted to the rungs that need it (x18: the grip outputs never moved from 0)
            self.bars_tile = torch.tensor([terrain.kinds[c] == "bars" for l in range(lv) for c in range(co)], device=dev)
            self.palm_ids = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, p) for p in PALMS], device=dev)
            self.grip_eq = torch.tensor(robot.grip_eq, device=dev)
            self.grip_mocap = torch.tensor(robot.grip_mocap, device=dev)
            d = self.sim.d  # zero-copy views: switching a hand's constraint, moving its anchor, reading its force
            self.eq_active, self.mocap_pos = wp.to_torch(d.eq_active), wp.to_torch(d.mocap_pos)
            if robot.placed_mocap:  # blocks to place
                from .building import Placed
                self.placed = Placed(n, len(robot.placed_mocap), dev)
                self.placed_mocap = torch.tensor(robot.placed_mocap, device=dev)
                self.parked = self.mocap_pos[0, self.placed_mocap].clone()
                self.break_at = torch.tensor(terrain.breakable, device=dev).reshape(-1, MAX_BREAKABLE, 4)
                self.n_break = torch.tensor(terrain.n_breakable, device=dev).reshape(-1)
                self._sample_commands(torch.arange(n, device=dev))  # the blocks of the first episodes
            self.efc = [wp.to_torch(x) for x in (d.efc.type, d.efc.id, d.efc.force, d.nefc)]

    def step(self, action):
        if not self.hands:
            return super().step(action)
        from .hands import grip_loads
        joints, grip = action[:, :self.nu], action[:, self.nu:]
        load = grip_loads(*self.efc, tuple(int(e) for e in self.grip_eq))
        target, aimed = grab_targets(*self.sketch.ahead(self._tile()))
        on, anchor = self.grip.step(self._tile(), self.site[:, self.palm_ids], grip, load, target=target, aimed=aimed)
        self.eq_active[:, self.grip_eq] = on
        self.mocap_pos[:, self.grip_mocap] = anchor
        return super().step(joints)

    def _tile(self, ids=slice(None)):
        return self.level[ids] * self.cols_ + self.col[ids]

    def _held(self):
        """A press not yet made (any token from the current one on, not only the current: a jump's takeoff token
        can still be current when the landing is reached) and the robot at its hold waypoint (press_holds)."""
        if not hasattr(self, "press_hold"):
            return super()._held()
        tile = self._tile()
        h = self.press_hold[tile]  # [n, T]
        j = torch.arange(h.shape[1], device=h.device)[None]
        pending = (j >= self.sketch.ti[:, None]) & (j < self.sketch.count[tile][:, None]) & (h >= 0)
        return (pending & (h <= self.wi[:, None])).any(1)

    def _task_ok(self, ids):
        """A hand task is done only if none of its hand tokens was left undone: walking under the monkey bars, or past
        the buttons, is not doing it. Tokens still pending when the route ends count as undone."""
        tile, sk = self._tile(ids), self.sketch
        t = torch.arange(sk.limb.shape[1], device=self.dev)[None]
        pending = (t >= sk.ti[ids][:, None]) & (t < sk.count[tile][:, None]) & (sk.limb[tile] >= 2)
        return (sk.missed_hand[ids] == 0) & ~pending.any(1)

    def _sample_commands(self, ids):
        super()._sample_commands(ids)
        self.sketch.reset(ids)
        if self.hands and hasattr(self, "grip_eq"):
            self.grip.reset(ids)
            self.eq_active[ids[:, None], self.grip_eq[None]] = False
        if hasattr(self, "placed"):
            self.placed.reset(ids)
            self.mocap_pos[ids[:, None], self.placed_mocap[None]] = self.parked[None]
            tile = self._tile(ids)
            nb = self.n_break[tile]
            if (nb > 0).any():  # a mining task: its blocks are there from the start
                self.placed.preset(ids, self.break_at[tile, :, :3], self.break_at[tile, :, 3].long(), nb)
                for k in range(self.break_at.shape[1]):
                    on = nb > k
                    self.mocap_pos[ids[on], self.placed_mocap[k]] = self.break_at[tile[on], k, :3]

    def _update_commands(self):
        super()._update_commands()
        lv = self.level.float() / max(self.levels - 1, 1)  # striking: near and fast enough, tightening rung by rung
        base_place_r = 0.75 - 0.05 * self.level.float()
        ws_place_r = 0.38 - 0.24 * lv  # crafting table 3x3 & furnace chambers: 38cm -> 14cm real-world precision
        tile_now = self._tile()
        self.sketch.place_r = torch.where(self.workstation_tile[tile_now] | self.surv_chain_tile[tile_now], ws_place_r, base_place_r)
        self.sketch.strike_r, self.sketch.strike_speed = 0.42 - 0.20 * lv, 0.65 + 0.85 * lv
        self.sketch.swing_min = 0.12 + 0.13 * lv  # 12cm smooth real-world chop on rung 0 -> 25cm full swing on rung 7
        self.sketch.press_r = 0.25 - 0.13 * lv  # pressing: 25 cm on the bottom rung (a held robot got to 17 cm), 12 cm at the top
        if self.hands:
            self.grip.reach = 0.12 - 0.06 * lv  # catching: 12 cm from the bar on the bottom rung, 6 cm at the top
        foot, h = self._feet()
        kw = {}
        if self.hands:
            kw = dict(palm=self.site[:, self.palm_ids], grabbed=self.grip.grabbed, released=self.grip.released, anchor=self.grip.anchor,
                      body=self.sim.qpos[:, 0:3], opened=self.grip.opened)
        self.sketch_pay = self.sketch.update(self._tile(), self.wi, foot[..., :2].mean(1), foot[..., 2].mean(1) - self.site_z0,
                                             h < CONTACT_HEIGHT, self.sim.qvel[:, 2], **kw)
        # a key contact made is progress too: breaking a block takes longer than the stall rule's 4 s between waypoints
        self.since = torch.where(self.sketch.made_now, torch.zeros_like(self.since), self.since)
        if hasattr(self, "placed") and self.sketch.placing.any():  # solid block builds spawn a block; crafting/furnace item placements do not
            from .building import cell_centre
            who = self.sketch.placing.nonzero().squeeze(-1)
            pt = self.sketch.place_at[who]
            t_who = self._tile(who)
            # On craft/smelt/door_chest tiles, place tokens place items on workstations; on survival_chain, check static ground height
            static_g = super()._ground(pt[:, 0:1], pt[:, 1:2])[:, 0]
            spawn_z = self.spawn[self.level[who], self.col[who], 2]
            is_item_place = self.workstation_tile[t_who] | (self.surv_chain_tile[t_who] & (static_g > spawn_z + 0.25))
            who_blk = who[~is_item_place]
            if len(who_blk):
                centre = cell_centre(self.sketch.place_at[who_blk])
                slot = self.placed.place(who_blk, centre)
                ok = slot >= 0
                self.mocap_pos[who_blk[ok], self.placed_mocap[slot[ok]]] = centre[ok]

        if hasattr(self, "placed") and self.sketch.striking.any():  # a strike token made: that block takes a hit
            who = self.sketch.striking.nonzero().squeeze(-1)
            gone = self.placed.strike(who, self.sketch.strike_at[who])
            if len(gone):
                self.mocap_pos[gone[:, 0], self.placed_mocap[gone[:, 1]]] = self.parked[gone[:, 1]]

    def _ground(self, x, y):
        base = super()._ground(x, y)
        return self.placed.ground(x, y, base) if hasattr(self, "placed") else base

    def _extra_obs(self, s):
        from .sketch import sketch_obs
        limb, kind, where, real = self.sketch.ahead(self._tile())
        parts = [super()._extra_obs(s), sketch_obs(s["pos"][:, 0:2], s["yaw"], s["z"] - self.stand, self.speed, limb, kind, where, real)]
        if self.hands:
            parts.append(torch.cat([self.grip.on.float(), self.grip.load / self.grip.strength], 1))
        return torch.nan_to_num(torch.cat(parts, 1), nan=0.0)  # a blown-up world must not poison the batch

    def _shape(self, t, s, down):
        super()._shape(t, s, down)
        if self.hands:  # while a hand holds on, or a hand's token is next, the arms are free: posture is the legs' only
            limb, kind, where, real = self.sketch.ahead(self._tile())
            busy = self.grip.on.any(1) | ((limb[:, 0] >= 2) & real[:, 0])
            legs = torch.exp(-(s["jq"][:, :12].square() / self.pose_std[2, :12].square()).mean(1))
            t["pose"] = torch.where(busy, legs, t["pose"])
            if self.arm_prior is not None:  # the reach prior: the arm paid for being near a pose that reaches the target
                from .sketch import K as KD
                target = where[:, 0]
                reaching = real[:, 0] & (limb[:, 0] >= 2) & ((kind[:, 0] == KD["grab"]) | (kind[:, 0] == KD["press"]) |
                                                            (kind[:, 0] == KD["place"]) | (kind[:, 0] == KD["strike"]))
                reaching &= (target[:, :2] - self.sim.qpos[:, 0:2]).norm(dim=1) < 1.5
                q = self.sim.qpos[:, self.qadr]
                sc = self.arm_prior.score(q, (limb[:, 0] - 2).clamp(0, 1), target, self.sim.qpos[:, 0:3], s["yaw"])
                t["arm_reach"] = self.arm_weight * sc * reaching.float()

    def walking(self):
        """Not while a hand holds on, nor when a hand's token is next and within reach of the course: then the arms
        have work to do, and holding them to the walker's swing would stop it."""
        w = super().walking()
        if self.hands:
            limb, _, where, real = self.sketch.ahead(self._tile())
            soon = real[:, 0] & (limb[:, 0] >= 2) & ((where[:, 0, :2] - self.sim.qpos[:, 0:2]).norm(dim=1) < 2.5)
            w = w & ~self.grip.on.any(1) & ~soon
        return w

    def _reset(self, ids):
        super()._reset(ids)
        if hasattr(self, "jump_tile") and len(ids):
            self._start_at_jump(ids)
        if self.hands and hasattr(self, "hang_q") and len(ids):
            self._start_hanging(ids)

    def _start_at_jump(self, ids):
        """Some episodes on tiles with jumps start at a jump's take-off edge, already moving at its speed, facing
        the gap: the moment that decides it. From the tile's start, one attempt at a jump costs a whole walk."""
        tile = self._tile(ids)
        pick = self.jump_tile[tile] & (self._rand(len(ids), lo=0.0, hi=1.0) < self.jump_start)
        if not pick.any():
            return
        ids, tile = ids[pick], tile[pick]
        lv, co = self.level[ids], self.col[ids]
        is_jump = (self.move[lv, co] == MOVES["jump"]) & (torch.arange(self.move.shape[2], device=self.dev)[None] < self.count[lv, co][:, None])
        j = torch.multinomial(is_jump.float(), 1, generator=self.gen).squeeze(1)  # one of the route's jumps
        before = torch.where((j > 0)[:, None], self.wps[lv, co, (j - 1).clamp(min=0)], self.spawn[lv, co])
        after = self.wps[lv, co, j]
        d = after[:, :2] - before[:, :2]
        u = d / d.norm(dim=1, keepdim=True).clamp(min=1e-6)
        speed = torch.maximum(self.jspeed[lv, co, j], torch.full_like(u[:, 0], 1.0))
        q = self.sim.qpos[ids].clone()
        q[:, 0:2] = before[:, :2] + 0.15 * BLOCK_METRES * u  # a step short of the edge
        q[:, 2] = self.stand + before[:, 2] + 0.02
        yaw = torch.atan2(u[:, 1], u[:, 0])
        q[:, 3], q[:, 4:6], q[:, 6] = torch.cos(yaw / 2), 0.0, torch.sin(yaw / 2)
        self.sim.qpos[ids] = q
        v = torch.zeros_like(self.sim.qvel[ids])
        v[:, 0:2] = u * speed[:, None] * 0.8
        self.sim.qvel[ids] = v
        self.wi[ids] = j
        self.sketch.ti[ids] = (self.sketch.wp[tile] < j[:, None]).sum(1)
        self.start[ids] = q[:, 0:2]
        self.facing[ids] = yaw
        self._steer(ids, q[:, 0:2])

    def _start_hanging(self, ids):
        """Some monkey-bar episodes start partway along, hanging from a bar with both hands: the state a good policy
        would be in by then. Learning to hang from standing alone means discovering hanging by chance first."""
        tile = self._tile(ids)
        nb = self.n_holds_t[tile]
        pick = (self.bars_tile[tile] & (nb >= 2) & (self._rand(len(ids), lo=0.0, hi=1.0) < self.hang_start))
        if not pick.any():
            return
        ids, tile, nb = ids[pick], tile[pick], nb[pick]
        # bar 0 .. nb-2: from the second-to-last bar one grab, two releases and a landing are left, so a whole course
        # is within reach of a policy that makes one grab in a few (x26: 15% of grabs, 0% of courses)
        k = (self._rand(len(ids), lo=0.0, hi=1.0) * (nb - 1).float()).long().clamp(max=nb - 2)
        seg = self.holds_t[tile, k]  # [m, 2, 3]
        bar = seg.mean(1)
        path_y = self.spawn[self.level[ids], self.col[ids]][:, 1]
        yaw = torch.atan2(self.wps[self.level[ids], self.col[ids], -1, 1] - path_y, self.wps[self.level[ids], self.col[ids], -1, 0] - bar[:, 0])
        yaw = torch.where((self.wps[self.level[ids], self.col[ids], -1, 0] - bar[:, 0]) >= 0, torch.zeros_like(yaw), torch.full_like(yaw, math.pi))
        q = self.hang_q.repeat(len(ids), 1)
        c, s_ = torch.cos(yaw), torch.sin(yaw)
        off = self.hang_palm  # mean palm position relative to the root, robot frame, arms up
        q[:, 0] = bar[:, 0] - (c * off[0] - s_ * off[1])
        q[:, 1] = path_y - (s_ * off[0] + c * off[1])
        q[:, 2] = bar[:, 2] - off[2]
        q[:, 3], q[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        q[:, 4:6] = 0.0
        self.sim.qpos[ids] = q
        self.sim.qvel[ids] = 0.0
        self.sim.ctrl[ids] = q[:, self.qadr].clamp(self.sim.lo, self.sim.hi)
        # both hands on the bar, where the palms are
        for h in range(2):
            ph = self.hang_palms[h]
            px = q[:, 0] + c * ph[0] - s_ * ph[1]
            py = q[:, 1] + s_ * ph[0] + c * ph[1]
            self.grip.anchor[ids, h] = torch.stack([px, py, bar[:, 2]], 1)
        # the route and the sketch carry on from bar k: its waypoint (bar 0 is waypoint 0, bar j waypoint j) and the
        # first token not yet done (grabs of bar k carry waypoint k + 1)
        self.wi[ids] = k
        t = self.sketch.wp[tile]  # [m, T]
        ti = (t <= (k + 1)[:, None]).sum(1)
        self.sketch.ti[ids] = ti
        # only the hand that holds on through the next move grips: the one the next token asks to grab is free
        nxt = ti.clamp(max=self.sketch.limb.shape[1] - 1)
        lead = (self.sketch.limb[tile, nxt] - 2).clamp(0, 1)
        on = torch.ones(len(ids), 2, dtype=torch.bool, device=self.dev)
        on[torch.arange(len(ids), device=self.dev), lead] = False
        self.grip.on[ids] = on
        self.grip.grace[ids] = 2  # the palms the tear check reads are stale until the next physics step
        self.eq_active[ids[:, None], self.grip_eq[None]] = on
        self.mocap_pos[ids[:, None], self.grip_mocap[None]] = self.grip.anchor[ids]
        self.start[ids] = q[:, 0:2]
        self._steer(ids, q[:, 0:2])

    def _bonus(self, s):
        return super()._bonus(s) + self.sketch_pay


class RouteRunner:
    """A route follower in the game's own sim (CPU MuJoCo, one robot): the same steering, waypoint rule and route
    observation as RouteEnv, so what was trained is what runs."""

    def __init__(self, robot, checkpoint: str, terrain: RouteTerrain, level: int, col: int, walk_speed: float = 0.8,
                 jump_speed: float = 2.0, reach_m: float = 0.4, route: tuple | None = None):
        """route: (waypoints [K, 3] in simulation metres, move kinds [K]) to follow instead of the tile's own, for
        example one worked out by the learned planner."""
        from .runner import PolicyRunner

        outer = self

        class _Runner(PolicyRunner):
            ROUTES = True

            def _act(self, action):
                if outer.grip is None:
                    return action
                from .hands import grip_loads
                d, eq = self.sim.d, list(self.robot.grip_eq)
                load = grip_loads(torch.tensor(d.efc_type)[None], torch.tensor(d.efc_id)[None],
                                  torch.tensor(d.efc_force, dtype=torch.float32)[None], torch.tensor([d.nefc]), eq)
                palm = torch.tensor(d.site_xpos[outer._palm_ids], dtype=torch.float32)[None]
                target, aimed = grab_targets(*outer.sketch.ahead(outer._tile))
                on, anchor = outer.grip.step(torch.zeros(1, dtype=torch.long), palm, action[:, self.robot.nu:], load, target=target, aimed=aimed)
                d.eq_active[eq] = on[0].numpy()
                d.mocap_pos[list(self.robot.grip_mocap)] = anchor[0].numpy()
                return action[:, :self.robot.nu]

            def _extra_obs(self, s):
                here, kind = outer._target(0)
                after, _ = outer._target(1)
                o = route_obs(s["pos"][:, 0:2], s["yaw"], s["z"] - self.stand, here, after, kind)
                if outer.sketch is None:
                    return o
                from .sketch import sketch_obs
                limb, kd, where, real = outer.sketch.ahead(outer._tile)
                o = torch.cat([o, sketch_obs(s["pos"][:, 0:2], s["yaw"], s["z"] - self.stand, torch.tensor([outer.speed]),
                                             limb, kd, where, real)], 1)
                if outer.grip is not None:
                    o = torch.cat([o, outer.grip.on.float(), outer.grip.load / outer.grip.strength], 1)
                return o

        if route is None:
            self.wps, self.move = torch.tensor(terrain.waypoints[level, col]), torch.tensor(terrain.move[level, col])
            self.jspeed = torch.tensor(terrain.speed[level, col])
            self.count = int(terrain.count[level, col])
        else:
            self.wps, self.move = torch.as_tensor(route[0], dtype=torch.float32), torch.as_tensor(route[1], dtype=torch.long)
            self.jspeed = torch.where(self.move == MOVES["jump"], jump_speed, 0.0)
            self.count = len(self.wps)
        self.spawn = terrain.spawn[level, col]
        self.walk_speed, self.jump_speed, self.reach_m = walk_speed, jump_speed, reach_m
        self.wi, self.speed, self.sketch, self.grip, self.placed = 0, walk_speed, None, None, None
        self.level, self.col, self._terrain = level, col, terrain
        self.run = _Runner(robot, checkpoint, terrain.heights, terrain.cell)
        if self.run.args.get("sketch"):  # the key contacts of this route, scored as in training
            from .sketch import SketchTracker, pack, tokens_from_route
            spawn = torch.tensor(self.spawn, dtype=torch.float32)
            self.sketch = SketchTracker(*pack([tokens_from_route(spawn, self.wps, self.move, self.count, MOVES)], "cpu"), 1)
            self._tile = torch.zeros(1, dtype=torch.long)
            import mujoco
            m = self.run.sim.m
            self._feet_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("left_foot", "right_foot")]
            d0 = mujoco.MjData(m)
            d0.qpos[:] = robot.init_qpos
            mujoco.mj_forward(m, d0)
            self._site_z0 = float(d0.site_xpos[self._feet_ids[0], 2])
            if self.run.args.get("hands"):
                from .hands import PALMS, Grip
                hand = [tk for tk in (terrain.hand_tokens[level][col] if terrain.hand_tokens is not None else [])]
                feet = tokens_from_route(spawn, self.wps, self.move, self.count, MOVES)
                order = lambda tk, seq: (tk[3], {1: 0, 2: 2}.get(int(tk[1]), 1), seq)
                merged = sorted([(order(tk, i), tk) for i, tk in enumerate(feet)] + [(order(tk, i), tk) for i, tk in enumerate(hand)],
                                key=lambda x: x[0])
                self.sketch = SketchTracker(*pack([[(tk[0], tk[1], torch.as_tensor(tk[2], dtype=torch.float32), tk[3])
                                                    for _, tk in merged]], "cpu"), 1)
                self.grip = Grip(torch.tensor(terrain.holds[level, col])[None], torch.tensor([int(terrain.n_holds[level, col])]), 1)
                self.sketch.place_r = 0.75 - 0.05 * level  # as SketchEnv: placing lenient on the bottom rungs
                self.sketch.strike_r, self.sketch.strike_speed = 0.35 - 0.15 * level / 7, 1.0 + 0.5 * level / 7
                self.grip.reach = 0.12 - 0.06 * level / 7  # as SketchEnv: catching lenient on the bottom rungs
                self.sketch.press_r = 0.25 - 0.13 * level / 7
                self.press_hold = press_holds(self.sketch.kind, self.sketch.pos, self.sketch.wp, self.wps[None].float())
                self._palm_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, p) for p in PALMS]
            if robot.placed_mocap:  # blocks to place, and a ground that includes them
                from .building import Placed
                from .env import ground_at as _ga
                self.placed = Placed(1, len(robot.placed_mocap), "cpu")
                self._parked = self.run.sim.d.mocap_pos[list(robot.placed_mocap)].copy()
                self.run.ground_fn = lambda x, y: self.placed.ground(x, y, _ga(self.run.heights, self.run.cell, x, y))
        self.reset()

    def _target(self, ahead: int):
        i = min(self.wi + ahead, self.count - 1)
        return self.wps[i][None], self.move[i][None]

    def reset(self) -> None:
        self.wi, self.facing = 0, None
        first = self.wps[0]
        yaw = math.atan2(float(first[1] - self.spawn[1]), float(first[0] - self.spawn[0]))
        self.run.reset(float(self.spawn[0]), float(self.spawn[1]), yaw)
        self.facing = yaw
        if self.sketch is not None:
            self.sketch.reset(slice(None))
        if getattr(self, "placed", None) is not None:
            self.placed.reset(slice(None))
            self.run.sim.d.mocap_pos[list(self.run.robot.placed_mocap)] = self._parked
            nb = int(self._terrain.n_breakable[self.level, self.col]) if self._terrain.n_breakable is not None else 0
            if nb:  # a mining task: its blocks are there from the start
                at = torch.tensor(self._terrain.breakable[self.level, self.col])[None]
                self.placed.preset(torch.zeros(1, dtype=torch.long), at[:, :, :3], at[:, :, 3].long(), torch.tensor([nb]))
                for k in range(nb):
                    self.run.sim.d.mocap_pos[self.run.robot.placed_mocap[k]] = at[0, k, :3].numpy()
            import mujoco
            mujoco.mj_forward(self.run.sim.m, self.run.sim.d)
        if self.grip is not None:
            self.grip.reset(slice(None))
            self.run.sim.d.eq_active[list(self.run.robot.grip_eq)] = 0

    @property
    def finished(self) -> bool:
        return self.wi >= self.count

    @property
    def task_done(self) -> bool:
        """Finished, and (a hand task) every hand token made: the same rule as SketchEnv._task_ok."""
        if not self.finished:
            return False
        if self.sketch is None:
            return True
        sk = self.sketch
        t = torch.arange(sk.limb.shape[1])
        pending = (t >= sk.ti[0]) & (t < sk.count[0]) & (sk.limb[0] >= 2)
        return int(sk.missed_hand[0]) == 0 and not bool(pending.any())

    def _held(self) -> bool:
        """As SketchEnv._held: the route waits at a press's hold waypoint until the press is made."""
        hold = getattr(self, "press_hold", None)
        if self.sketch is None or hold is None:
            return False
        h = hold[0, int(self.sketch.ti[0]):int(self.sketch.count[0])]
        return bool(((h >= 0) & (h <= self.wi)).any())

    def step(self) -> dict:
        """One control tick along the route. Returns the body state the policy saw."""
        q = self.run.sim.qpos
        pos, feet_z = torch.tensor([float(q[0]), float(q[1])]), float(q[2]) - self.run.stand
        if not self.finished:  # the waypoint rule of RouteEnv._update_commands
            tgt, nxt = self.wps[min(self.wi, self.count - 1)], self.wps[min(self.wi + 1, self.count - 1)]
            dist = float((tgt[:2] - pos).norm())
            last = self.wi >= self.count - 1
            passed = (not last) and dist < 0.75 and float((nxt[:2] - pos).norm()) < dist
            if (dist < self.reach_m or passed) and abs(float(tgt[2]) - feet_z) < 0.35 and not self._held():
                self.wi += 1
        if self.sketch is not None:  # score the key contacts as RouteEnv does
            from .env import ground_at
            sx = torch.tensor(self.run.sim.d.site_xpos[self._feet_ids], dtype=torch.float32)
            g = (self.run.ground_fn(sx[None, :, 0], sx[None, :, 1])[0] if self.run.ground_fn is not None
                 else ground_at(self.run.heights, self.run.cell, sx[:, 0], sx[:, 1]))
            down = ((sx[:, 2] - g - self._site_z0) < CONTACT_HEIGHT)[None]
            kw = {}
            if self.grip is not None:
                kw = dict(palm=torch.tensor(self.run.sim.d.site_xpos[self._palm_ids], dtype=torch.float32)[None],
                          grabbed=self.grip.grabbed, released=self.grip.released, anchor=self.grip.anchor,
                          body=torch.tensor(self.run.sim.qpos[0:3], dtype=torch.float32)[None], opened=self.grip.opened)
            self.sketch.update(self._tile, torch.tensor([self.wi]), sx[:, :2].mean(0)[None], (sx[:, 2].mean() - self._site_z0)[None],
                               down, torch.tensor([float(self.run.sim.qvel[2])]), **kw)
            if getattr(self, "placed", None) is not None and bool(self.sketch.placing[0]):
                from .building import cell_centre
                pt = self.sketch.place_at
                static_g = float(ground_at(self.run.heights, self.run.cell, pt[:, 0], pt[:, 1])[0])
                is_item_place = static_g > float(self.spawn[2]) + 0.25
                if not is_item_place:
                    centre = cell_centre(pt)
                    slot = int(self.placed.place(torch.zeros(1, dtype=torch.long), centre)[0])
                    if slot >= 0:
                        self.run.sim.d.mocap_pos[self.run.robot.placed_mocap[slot]] = centre[0].numpy()
            if getattr(self, "placed", None) is not None and bool(self.sketch.striking[0]):
                gone = self.placed.strike(torch.zeros(1, dtype=torch.long), self.sketch.strike_at)
                for _, slot in gone.tolist():
                    self.run.sim.d.mocap_pos[self.run.robot.placed_mocap[slot]] = self._parked[slot]
        tgt, kind = self._target(0)
        _, after = self._target(1)
        d = tgt[0, :2] - pos
        dist = max(float(d.norm()), 1e-3)
        asked = max(float(self.jspeed[min(self.wi, self.count - 1)]), float(self.jspeed[min(self.wi + 1, self.count - 1)]))
        speed = asked if asked > 0 else self.walk_speed
        self.speed = speed
        if dist > 0.15:
            self.facing = math.atan2(float(d[1]), float(d[0]))
        return self.run.step((float(d[0]) / dist * speed, float(d[1]) / dist * speed), self.facing)
