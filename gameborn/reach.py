"""What a body can reach in a patch of blocks, how hard that is, and by which contacts.

A patch (block states, Minecraft axes) becomes a graph: nodes are places to stand, edges are moves the body can make
between them (walk, step, drop, jump, climb with the hands). From it:

    is the goal reachable?      -> filters levels a generator made but nobody could solve
    how hard is the best route? -> a difficulty label for curricula and for training generators
    which contacts, in order?   -> a plan a reward can follow (feet here, hands on that edge, land there)

The body is a few numbers (`Limits`), so the same patch can be judged for today's walker, the robot we are aiming
for, or a vanilla player; raising the numbers as a policy improves is how the curriculum grows.
Units are blocks; jumps are ballistic (run speed, take-off speed, gravity), so limits are physical.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .mc.data import McData
from .spec import BLOCK_METRES

G = 9.81 / BLOCK_METRES  # gravity, blocks / s^2


@dataclass(frozen=True)
class Limits:
    """What a body can do. Speeds in metres per second, the rest in blocks."""
    step_up: float = 0.5  # highest step taken with the legs alone
    drop: float = 3.0  # deepest drop it can land
    run: float = 0.0  # horizontal speed at take-off (0 = cannot jump)
    hop: float = 0.0  # vertical speed at take-off
    climb_up: float = 0.0  # highest ledge it can pull itself onto with its hands (0 = no hands)
    height: float = 1.8  # headroom it needs
    reach_up: float = 0.0  # how far above its soles its hands reach, standing (0 = cannot hang)
    span: float = 0.0  # the longest swing from one hold to the next, hand over hand
    name: str = "g1"

    def vector(self) -> list[float]:
        """The body as a planner is told it: step, drop, run, hop, climb, each scaled to about 0..1."""
        return [self.step_up, self.drop / 3, self.run / 5, self.hop / 5, self.climb_up / 2]  # (reach_up, span: not yet)

    def jump_range(self, dh: float) -> float:
        """How far the feet travel in a jump that lands `dh` blocks higher (negative = lower); 0 if it cannot."""
        vz, vx = self.hop / BLOCK_METRES, self.run / BLOCK_METRES
        if vx <= 0 or vz * vz < 2 * G * dh:
            return 0.0
        return vx * (vz + math.sqrt(vz * vz - 2 * G * dh)) / G


def random_limits(rng) -> Limits:
    """A body drawn at random, from a careful walker to beyond a player: what a planner for any body trains on."""
    jumps, climbs = rng.random() < 0.7, rng.random() < 0.5
    return Limits(step_up=float(rng.choice([0.25, 0.5, 0.5, 0.6])), drop=float(rng.uniform(0.5, 3.0)),
                  run=float(rng.uniform(1.5, 5.0)) if jumps else 0.0, hop=float(rng.uniform(1.5, 5.0)) if jumps else 0.0,
                  climb_up=float(rng.uniform(1.0, 2.0)) if climbs else 0.0, name="random")


# Roughly what today's walker does (carpet and quarter-block steps, small drops, no jumps). Not yet measured with
# this planner: tighten it from test results.
WALKER = Limits(step_up=0.25, drop=0.5, name="walker")
# The robot we are training toward: a 0.32 m hop at a 2.5 m/s run clears a one-block gap; hands reach a ledge
# two blocks up (shoulder height plus an arm).
G1 = Limits(step_up=0.5, drop=3.0, run=2.5, hop=2.5, climb_up=2.0, reach_up=1.51 / BLOCK_METRES, span=0.6 / BLOCK_METRES, name="g1")
# Legs only, as a first step beyond the walker: a one-block (0.73 m) drop, and the target robot's hop (0.32 m at a
# 2.5 m/s run), which just clears a one-block gap on the level.
LEGS = Limits(step_up=0.5, drop=1.0, run=2.5, hop=2.5, name="legs")
# A vanilla player: jumps 1.25 blocks high and clears a four-block gap at a sprint, no climbing. Minecraft's gravity
# and air drag are not Earth's, so `run` is set to give the game's jump length under real gravity, not its sprint speed.
PLAYER = Limits(step_up=0.6, drop=3.0, run=4.1, hop=math.sqrt(2 * 9.81 * 1.25 * BLOCK_METRES), name="player")


@dataclass(frozen=True)
class Move:
    kind: str  # walk | step | drop | jump | climb | grab (stand -> hang) | hang (hold to hold) | letgo (hang -> stand)
    a: tuple[float, float, float]  # where the feet are before: block coordinates (x, y, z), centre of the standing cell
    b: tuple[float, float, float]  # ... and after
    difficulty: float  # 0 (trivial) .. 1 (at the body's limit)
    hold: tuple[float, float, float] | None = None  # grab, hang: the hold point the hand goes to


@dataclass
class Plan:
    moves: list[Move] = field(default_factory=list)

    @property
    def difficulty(self) -> float:
        """The hardest move on the route: a route is as hard as its crux."""
        return max((m.difficulty for m in self.moves), default=0.0)

    def contacts(self) -> list[tuple[str, tuple[float, float, float], str]]:
        """The route as contacts to make, in order: (limb, point in block coordinates, kind)."""
        out = []
        for m in self.moves:
            ax, ay, az = m.a
            bx, by, bz = m.b
            d = math.hypot(bx - ax, bz - az) or 1.0
            ux, uz = (bx - ax) / d, (bz - az) / d
            if m.kind == "jump":  # leave from the near edge, land just past the far one
                out.append(("feet", (ax + 0.4 * ux, ay, az + 0.4 * uz), "takeoff"))
                out.append(("feet", (bx - 0.25 * ux, by, bz - 0.25 * uz), "land"))
            elif m.kind == "climb":  # hands on the lip, then feet on top
                out.append(("hands", (bx - 0.45 * ux, by, bz - 0.45 * uz), "grab"))
                out.append(("feet", m.b, "stand"))
            elif m.kind in ("grab", "hang"):  # a hand on the next hold (the hold point is above the feet)
                out.append(("hands" if m.kind == "grab" else "hand", m.hold, "grab"))
            elif m.kind == "letgo":
                out.append(("hands", m.a, "release"))
                out.append(("feet", m.b, "land"))
            else:
                out.append(("feet", m.b, "land" if m.kind == "drop" else "stand"))
        return out


class Reach:
    """The move graph of one patch for one body."""

    def __init__(self, blocks: np.ndarray, data: McData, limits: Limits = G1, holds=()):
        """holds: segments a hand can grip, [[(x, y, z), (x, y, z)], ...] in block coordinates (bars, rungs). A body
        with reach_up > 0 can hang from them: each hold gives hanging places, one per block column it crosses."""
        self.limits, self.shape = limits, blocks.shape
        sx, sy, sz = blocks.shape
        # solid vertical intervals of every column, from the blocks' real collision boxes
        ext: dict[int, tuple[float, float] | None] = {}
        for s in np.unique(blocks):
            bx = data.boxes(int(s)) if s else []
            ext[int(s)] = (min(b[1] for b in bx), max(b[4] for b in bx)) if bx else None
        self.solid: dict[tuple[int, int], list[tuple[float, float]]] = {}
        self.nodes: list[tuple[int, int, float]] = []  # (x, z, height of the surface)
        self.ceiling: list[float] = []
        self.at: dict[tuple[int, int], list[int]] = {}
        for x in range(sx):
            for z in range(sz):
                col = [(y + ext[int(s)][0], y + ext[int(s)][1]) for y, s in enumerate(blocks[x, :, z]) if ext[int(s)]]
                merged: list[list[float]] = []
                for lo, hi in col:
                    if merged and lo <= merged[-1][1] + 1e-6:
                        merged[-1][1] = max(merged[-1][1], hi)
                    else:
                        merged.append([lo, hi])
                self.solid[(x, z)] = [(lo, hi) for lo, hi in merged]
                for i, (_, top) in enumerate(merged):
                    roof = merged[i + 1][0] if i + 1 < len(merged) else math.inf
                    if roof - top >= limits.height:
                        self.at.setdefault((x, z), []).append(len(self.nodes))
                        self.nodes.append((x, z, top))
                        self.ceiling.append(roof)
        self._edges: dict[int, list[tuple[int, str, float]]] = {}
        self._exposed: dict[int, int] = {}
        # hanging places: a node whose 'surface' is where the feet hang (the hold, less the body's reach)
        self.hang: dict[int, tuple[float, float, float]] = {}  # node -> hold point
        self.stand_nodes = len(self.nodes)
        if limits.reach_up > 0:
            for a, b in holds:
                a, b = np.asarray(a, float), np.asarray(b, float)
                n = max(1, int(np.ceil(np.abs(b - a)[[0, 2]].max())))
                for t in (np.arange(n) + 0.5) / n:
                    q = a + t * (b - a)
                    self.hang[len(self.nodes)] = (float(q[0]), float(q[1]), float(q[2]))
                    self.nodes.append((int(np.floor(q[0])), int(np.floor(q[2])), float(q[1]) - limits.reach_up))
                    self.ceiling.append(math.inf)

    def exposure(self, i: int) -> int:
        """How many of a standing place's four sides fall away by more than a step (0 to 4). Walking a ledge is
        harder than walking a field: a body that drifts a little is off it."""
        if i not in self._exposed:
            x, z, h = self.nodes[i]
            n = 0
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if not (0 <= x + dx < self.shape[0] and 0 <= z + dz < self.shape[2]):
                    continue  # the patch ends here; that is not a cliff
                tops = [hi for _, hi in self.solid.get((x + dx, z + dz), ())]
                n += not any(t >= h - self.limits.step_up for t in tops)
            self._exposed[i] = n
        return self._exposed[i]

    # -------------------------------------------------------------------------------------------- the graph
    def _free(self, x: float, z: float, lo: float, hi: float) -> bool:
        """Is the column under (x, z) empty between heights lo and hi?"""
        for a, b in self.solid.get((int(math.floor(x)), int(math.floor(z))), ()):
            if a < hi and b > lo:
                return False
        return True

    def _arc_clear(self, a, b, need: float) -> bool:
        """Does a body flying from node a to node b on the jump arc miss everything in between?"""
        L = self.limits
        vz, vx = L.hop / BLOCK_METRES, L.run / BLOCK_METRES
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        ux, uz = (b[0] - a[0]) / d, (b[1] - a[1]) / d
        x0, z0 = a[0] + 0.5 + 0.4 * ux, a[1] + 0.5 + 0.4 * uz  # the take-off edge
        for i in range(1, 12):
            run = need * i / 12
            t = run / vx
            y = a[2] + vz * t - 0.5 * G * t * t
            px, pz = x0 + run * ux, z0 + run * uz
            if (int(math.floor(px)), int(math.floor(pz))) in ((a[0], a[1]), (b[0], b[1])):
                continue
            if not self._free(px, pz, y + 0.05, y + L.height - 0.1):
                return False
        return True

    def _hang_edges(self, i: int) -> list[tuple[int, str, float]]:
        """Moves that involve hanging: standing -> taking a hold above; hold -> the next hold within a swing;
        hanging -> dropping onto ground below."""
        L, out = self.limits, []
        dist = lambda p, q: math.hypot(p[0] - q[0], p[2] - q[2])
        if i in self.hang:
            p = self.hang[i]
            for j, q in self.hang.items():
                if j != i and dist(p, q) <= L.span + 1e-6 and abs(p[1] - q[1]) <= 0.3:
                    out.append((j, "hang", 0.6 + 0.3 * dist(p, q) / L.span))
            feet = p[1] - L.reach_up
            for (x, z), ids in self.at.items():
                if math.hypot(x + 0.5 - p[0], z + 0.5 - p[2]) <= 0.75:
                    for j in ids:
                        h = self.nodes[j][2]
                        if feet - L.drop <= h <= feet + 0.3:
                            out.append((j, "letgo", 0.3 + 0.5 * max(0.0, feet - h) / L.drop))
        elif i < self.stand_nodes:
            x, z, h = self.nodes[i]
            for j, q in self.hang.items():
                above = q[1] - h
                if math.hypot(x + 0.5 - q[0], z + 0.5 - q[2]) <= 0.6 and L.reach_up - 0.3 <= above <= L.reach_up + 0.05:
                    out.append((j, "grab", 0.5))
        return out

    def edges(self, i: int) -> list[tuple[int, str, float]]:
        """Moves out of node i: (node, kind, difficulty)."""
        if i in self._edges:
            return self._edges[i]
        if i in self.hang:
            self._edges[i] = self._hang_edges(i)
            return self._edges[i]
        L, out = self.limits, []
        x, z, h = self.nodes[i]
        reach = int(math.ceil(L.jump_range(-L.drop) + 1)) if L.run > 0 else 1
        for dx in range(-reach, reach + 1):
            for dz in range(-reach, reach + 1):
                if not (dx or dz):
                    continue
                for j in self.at.get((x + dx, z + dz), ()):
                    hb = self.nodes[j][2]
                    dh = hb - h
                    near = abs(dx) + abs(dz) == 1
                    fits = self.ceiling[i] - max(h, hb) >= L.height  # room to move across at the higher level
                    if near and fits and -L.step_up <= dh <= L.step_up:
                        out.append((j, "walk" if abs(dh) < 0.01 else "step",
                                    min(0.5, 0.05 + 0.45 * abs(dh) / max(L.step_up, 1e-6) + 0.08 * self.exposure(j))))
                        continue
                    if near and fits and dh < 0 and -dh <= L.drop:
                        out.append((j, "drop", 0.2 + 0.6 * -dh / L.drop))
                        continue
                    if -dh > L.drop:
                        continue
                    d = math.hypot(dx, dz)
                    need = d - 0.5  # edge to a foothold just past the far edge
                    far = L.jump_range(dh)
                    if far >= need and self._arc_clear(self.nodes[i], self.nodes[j], need):
                        landing = 0.25 + 0.6 * -dh / L.drop if dh < 0 else 0.0  # never easier than stepping off
                        out.append((j, "jump", min(1.0, max(0.3 + 0.7 * need / far, landing))))
                    elif near and L.step_up < dh <= L.climb_up and self.ceiling[i] - hb >= 0.5:
                        out.append((j, "climb", 0.5 + 0.5 * dh / L.climb_up))
        self._edges[i] = out + (self._hang_edges(i) if self.hang else [])
        return self._edges[i]

    # -------------------------------------------------------------------------------------------- queries
    def node_at(self, x: float, y: float, z: float) -> int | None:
        """The standing place in column (x, z) nearest height y."""
        ids = self.at.get((int(math.floor(x)), int(math.floor(z))), ())
        return min(ids, key=lambda i: abs(self.nodes[i][2] - y)) if ids else None

    def _pos(self, i: int) -> tuple[float, float, float]:
        if i in self.hang:  # hanging: the feet under the hold
            q = self.hang[i]
            return (q[0], self.nodes[i][2], q[2])
        x, z, h = self.nodes[i]
        return (x + 0.5, h, z + 0.5)

    def explore(self, start: int) -> tuple[dict[int, tuple[float, float, int]], dict[int, tuple[int, str, float]]]:
        """Every node reachable from `start`, each with its easiest route's (crux difficulty, total effort, moves).
        Easiest means the lowest crux, then the least effort: it never jumps where it could walk."""
        best = {start: (0.0, 0.0, 0)}
        back: dict[int, tuple[int, str, float]] = {}
        heap = [(0.0, 0.0, 0, start)]
        while heap:
            crux, effort, n, i = heapq.heappop(heap)
            if best[i] < (crux, effort, n):
                continue
            for j, kind, diff in self.edges(i):
                cand = (max(crux, round(diff, 3)), round(effort + diff, 3), n + 1)
                if j not in best or cand < best[j]:
                    best[j] = cand
                    back[j] = (i, kind, diff)
                    heapq.heappush(heap, (*cand, j))
        return best, back

    def plan(self, start, goal) -> Plan | None:
        """The easiest route between two points (block coordinates of the feet), or None if there is none."""
        a, b = self.node_at(*start), self.node_at(*goal)
        if a is None or b is None:
            return None
        best, back = self.explore(a)
        if b not in best:
            return None
        moves = []
        while b != a:
            p, kind, diff = back[b]
            moves.append(Move(kind, self._pos(p), self._pos(b), diff, self.hang.get(b)))
            b = p
        return Plan(moves[::-1])

    def goal(self, start, lo: float = 0.0, hi: float = 1.0, min_moves: int = 4,
             max_moves: int = 10**6) -> tuple[tuple[float, float, float], Plan] | None:
        """A goal for this patch whose easiest route has its crux in (lo, hi]: the one farthest away in moves.
        None if there is none at least `min_moves` away. Asking band by band gives one patch a ladder of tasks."""
        a = self.node_at(*start)
        if a is None:
            return None
        best, _ = self.explore(a)
        ok = [(n, c, i) for i, (c, _, n) in best.items() if lo < c <= hi and min_moves <= n <= max_moves and i < self.stand_nodes]
        if not ok:
            return None
        _, _, i = max(ok)
        return self._pos(i), self.plan(start, self._pos(i))
