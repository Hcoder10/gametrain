"""Environment creators: parkour courses, building sites, mining faces and PvP arenas, made of real block states.

Every creator is a function of (difficulty in [0, 1], rng, capability) -> Scenario. Difficulty and the other
knobs are plain numbers, so a curriculum, an adversarial level designer or a learned generator can drive the
same creators; `mutate` nudges a scenario's knobs for level-evolution methods (ACCEL-style).

Units are blocks, Minecraft axes (x east, y up, z south), until `Scenario.boxes()` converts to the simulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .mc.data import McData
from .mc.world import to_boxes
from .spec import BLOCK_METRES, Box

GROUND = 8  # y index of the first air layer above a scenario's reference floor


@dataclass(frozen=True)
class Capability:
    """What the body can do, in blocks. Creators never ask for more than this."""
    gap: float = 1.0  # widest gap it can jump on the level
    gap_down: float = 2.0  # widest gap when landing a block lower
    step_up: float = 0.5  # highest step it can take
    drop: float = 3.0  # deepest drop it can land
    name: str = "g1"


G1 = Capability()  # measured on the previous prototype: 1-block gaps 20/20, 3-block drops 20/20, slab steps
# A vanilla player: 4-block sprint jump, 1.25-block jump height, any drop it survives.
PLAYER = Capability(gap=4.0, gap_down=5.0, step_up=1.0, drop=3.0, name="player")


@dataclass
class Scenario:
    kind: str
    blocks: np.ndarray  # block state ids [x, y, z]
    spawn: tuple[float, float, float]  # block coordinates of the robot's feet
    yaw: float = 0.0  # radians, 0 = facing +x (east)
    goal: tuple[float, float, float] | None = None
    checkpoints: list[tuple[float, float, float]] = field(default_factory=list)
    blueprint: np.ndarray | None = None  # building: desired block states, same shape as blocks (0 = don't care)
    supply: list[tuple[str, tuple[float, float, float]]] = field(default_factory=list)  # loose blocks / tools to add
    targets: list[tuple[int, int, int]] = field(default_factory=list)  # mining: block cells to break
    opponents: list[dict] = field(default_factory=list)  # pvp: player-bot configs
    knobs: dict = field(default_factory=dict)  # the numbers that made it (for curricula and mutation)
    plan: object | None = None  # reach.Plan from spawn to goal, when a planner has checked the scenario

    def boxes(self, data: McData, colours: bool = False) -> list[Box]:
        """Static collision boxes in the simulation frame, robot spawn at the origin."""
        return to_boxes(self.blocks, data, origin=self.spawn, colours=colours)

    def to_sim(self, p) -> tuple[float, float, float]:
        """Block coordinates -> simulation metres (spawn at the origin)."""
        return ((p[0] - self.spawn[0]) * BLOCK_METRES, -(p[2] - self.spawn[2]) * BLOCK_METRES,
                (p[1] - self.spawn[1]) * BLOCK_METRES)


# ------------------------------------------------------------------------------------------------ parkour
def parkour(d: float, rng: np.random.Generator, data: McData, cap: Capability = G1, jumps: int | None = None) -> Scenario:
    """A course of platforms along +x: gaps, steps up, drops, sidesteps and narrow beams, never beyond `cap`.
    Falling off means the floor far below. Difficulty widens gaps toward the body's limit and shrinks platforms."""
    s = data.state_id
    stone, slab, ice = s("stone_bricks"), s("stone_brick_slab", {"type": "bottom"}), s("packed_ice")
    jumps = jumps or int(4 + round(6 * d))
    moves = []
    for _ in range(jumps):
        u = rng.random()
        if u < 0.45:  # level gap
            gap = int(np.clip(round(rng.uniform(0.3, 1.0) * d * cap.gap + 0.49), 1 if d > 0.15 else 0, int(cap.gap)))
            moves.append(("gap", gap, 0))
        elif u < 0.65:  # drop, possibly across a gap
            depth = int(np.clip(round(rng.uniform(0.4, 1.0) * (0.3 + d) * cap.drop), 1, int(cap.drop)))
            gap = int(rng.integers(0, int(min(cap.gap_down, 1 + 2 * d)) + 1)) if d > 0.4 else 0
            moves.append(("drop", gap, -2 * depth))
        elif u < 0.85:  # step up (in half-blocks), with a gap only for bodies that can jump up
            up = int(np.clip(round(rng.uniform(0.5, 1.0) * 2 * cap.step_up), 1, int(2 * cap.step_up)))
            moves.append(("up", 0, up))
        else:
            moves.append(("beam", 0, 0))
    length = lambda: int(rng.integers(max(1, round(3 - 2 * d)), 4))
    width = lambda: 1 if rng.random() < 0.6 * d else int(rng.integers(2, 4))
    # lay the course out, then allocate the array around it
    x, h, zc = 3, 0, 0  # h in half-blocks relative to the start
    plats = [(0, 3, 0, 0, 3, stone)]  # (x0, len, zc, h, width, block)
    for kind, gap, dh in moves:
        x += gap
        h += dh
        if rng.random() < 0.3 * d:
            zc += int(rng.choice([-1, 1]))
        ln, w = (int(rng.integers(3, 6)), 1) if kind == "beam" else (length(), width())
        plats.append((x, ln, zc, h, w, ice if rng.random() < 0.1 * d else stone))
        x += ln
    lo = min(p[3] for p in plats)
    hi = max(p[3] for p in plats)
    zmin, zmax = min(p[2] - p[4] // 2 for p in plats), max(p[2] + (p[4] - 1) // 2 for p in plats)
    pad, base = 3, GROUND + (-lo + 1) // 2 + 1
    v = np.zeros((x + 2, base + hi // 2 + 6, zmax - zmin + 1 + 2 * pad), dtype=np.int32)
    v[:, 0, :] = s("obsidian")  # the floor you land on when you miss
    cps = []
    for x0, ln, zc_, h_, w, block in plats:
        top = base + h_ // 2  # first air layer if h_ is even
        z0 = zc_ - w // 2 - zmin + pad
        for xx in range(x0, x0 + ln):
            for zz in range(z0, z0 + w):
                v[xx, max(top - 2, 1):top, zz] = block
                if h_ % 2:
                    v[xx, top, zz] = slab
        cps.append((x0 + ln / 2, top + (0.5 if h_ % 2 else 0.0), z0 + w / 2))
    spawn = (1.5, float(base), -zmin + pad + 0.5)
    return Scenario("parkour", v, spawn, 0.0, goal=cps[-1], checkpoints=cps[1:],
                    knobs=dict(d=d, jumps=jumps, moves=[m[0] for m in moves]))


# ------------------------------------------------------------------------------------------------ building
def _blueprint(kind: str, n: int, rng) -> np.ndarray:
    """Target shape as booleans [x, y, z], y up."""
    if kind == "pillar":
        b = np.ones((1, n, 1), bool)
    elif kind == "wall":
        b = np.ones((n, max(1, n // 2), 1), bool)
    elif kind == "stairs":
        b = np.zeros((n, n, 1), bool)
        for i in range(n):
            b[i, :i + 1, 0] = True
    elif kind == "bridge":
        b = np.ones((n, 1, 1), bool)
    elif kind == "hut":
        w = max(3, n)
        b = np.zeros((w, 3, w), bool)
        b[[0, -1], :, :] = True
        b[:, :, [0, -1]] = True
        b[w // 2, :2, 0] = False  # doorway
    else:
        raise ValueError(kind)
    return b


BUILDS = ("pillar", "wall", "bridge", "stairs", "hut")


def building(d: float, rng: np.random.Generator, data: McData, build: str | None = None, block: str = "oak_planks") -> Scenario:
    """A flat site, a blueprint to fill and a pile of loose blocks to fill it with. A bridge site has a real gap."""
    s = data.state_id
    kind = build or BUILDS[min(len(BUILDS) - 1, int(d * len(BUILDS) + rng.uniform(-0.5, 0.5)))]
    n = int(np.clip(round(1 + 4 * d + rng.uniform(-0.5, 0.5)), 1, 6))
    bp = _blueprint(kind, n, rng)
    sx, sz = max(14, bp.shape[0] + 10), max(12, bp.shape[2] + 8)
    v = np.zeros((sx, GROUND + 8, sz), dtype=np.int32)
    v[:, :GROUND, :] = s("grass_block")
    x0, z0 = 7, (sz - bp.shape[2]) // 2
    if kind == "bridge":
        v[x0:x0 + n, 2:GROUND, :] = 0  # the ravine the bridge crosses
    target = np.zeros_like(v)
    y0 = GROUND - 1 if kind == "bridge" else GROUND
    target[x0:x0 + bp.shape[0], y0:y0 + bp.shape[1], z0:z0 + bp.shape[2]][bp] = s(block)
    need = int(bp.sum())
    supply = [(block, (2.5 + 0.4 * (i % 4), GROUND + 0.2 + 0.3 * (i // 16), sz / 2 - 1.5 + 0.4 * ((i // 4) % 4)))
              for i in range(need + 2)]
    return Scenario("building", v, (4.5, float(GROUND), sz / 2), 0.0, blueprint=target, supply=supply,
                    goal=(x0 + bp.shape[0] / 2, float(y0), z0 + bp.shape[2] / 2),
                    knobs=dict(d=d, build=kind, size=n, blocks=need))


def blueprint_score(blueprint: np.ndarray, placed: np.ndarray) -> float:
    """Fraction of the blueprint's cells that hold the right block."""
    want = blueprint != 0
    return float((placed[want] == blueprint[want]).mean()) if want.any() else 1.0


# ------------------------------------------------------------------------------------------------ mining
ORES = ("coal_ore", "iron_ore", "copper_ore", "gold_ore", "redstone_ore", "diamond_ore")


def mining(d: float, rng: np.random.Generator, data: McData) -> Scenario:
    """A rock face with a vein in it and the right tool on the ground. Harder: harder rock, a deeper and higher vein,
    a narrower tunnel to work in."""
    s = data.state_id
    host = "stone" if d < 0.6 else "deepslate"
    ore = ORES[min(len(ORES) - 1, int(d * len(ORES)))]
    ore_name = ore if host == "stone" else "deepslate_" + ore
    width = int(round(7 - 4 * d))
    v = np.zeros((14, GROUND + 6, 9), dtype=np.int32)
    v[:, :GROUND, :] = s(host)
    v[8:, GROUND:, :] = s(host)  # the face starts at x = 8
    zc = v.shape[2] // 2
    v[:, GROUND:, :max(0, zc - width // 2)] = s(host)  # tunnel walls
    v[:, GROUND:, zc + (width + 1) // 2:] = s(host)
    v[:8, GROUND + 3:, :] = s(host)  # ceiling
    depth = int(round(2 * d))
    targets = []
    for _ in range(int(1 + round(3 * d))):
        t = (8 + depth + int(rng.integers(0, 2)), GROUND + int(rng.integers(0, 1 + round(2 * d))),
             zc + int(rng.integers(-(width // 2), (width + 1) // 2)))
        if t not in targets:
            v[t] = s(ore_name)
            targets.append(t)
    tool = {"pickaxe": "iron_pickaxe", "axe": "iron_axe", "shovel": "iron_shovel"}.get(data.tool(ore_name), "iron_pickaxe")
    return Scenario("mining", v, (3.5, float(GROUND), zc + 0.5), 0.0, targets=targets,
                    supply=[(tool, (4.5, GROUND + 0.3, zc + 0.5))], goal=tuple(float(c) + 0.5 for c in targets[0]),
                    knobs=dict(d=d, host=host, ore=ore_name, hardness=data.hardness(ore_name), depth=depth, tunnel=width))


# ------------------------------------------------------------------------------------------------ PvP
def pvp(d: float, rng: np.random.Generator, data: McData, opponents: int = 1) -> Scenario:
    """An arena and one or more simulated players (see players.py). Harder: better players, better gear, cover and
    uneven ground, and at the top end an arena with edges to be knocked off."""
    s = data.state_id
    r = int(round(9 - 3 * d))
    size = 2 * r + 5
    v = np.zeros((size, GROUND + 6, size), dtype=np.int32)
    c = size // 2
    floor = s("smooth_stone") if d < 0.8 else s("stone_bricks")
    for x in range(size):
        for z in range(size):
            if max(abs(x - c), abs(z - c)) <= r:
                v[x, :GROUND, z] = floor
            elif d < 0.8:
                v[x, :GROUND + 3, z] = s("stone_bricks")  # walls; above 0.8 the arena is a platform with a drop
    for _ in range(int(round(6 * d))):  # cover and steps
        x, z = c + int(rng.integers(-r + 1, r)), c + int(rng.integers(-r + 1, r))
        if max(abs(x - c), abs(z - c)) < 3:
            continue
        v[x, GROUND, z] = s("stone_brick_slab", {"type": "bottom"}) if rng.random() < 0.5 else s("stone_bricks")
    skill = float(np.clip(d + rng.uniform(-0.1, 0.1), 0, 1))
    tiers = ("wooden", "stone", "iron", "diamond", "netherite")
    foes = [dict(skill=skill, weapon=tiers[min(4, int(skill * 5))] + "_sword", shield=skill > 0.6,
                 pos=(c + 4.0 + i, float(GROUND), c + 1.5 * (i - (opponents - 1) / 2))) for i in range(opponents)]
    return Scenario("pvp", v, (c - 3.5, float(GROUND), c + 0.5), 0.0, opponents=foes,
                    supply=[("iron_sword", (c - 3.0, GROUND + 0.3, c + 0.9))],
                    knobs=dict(d=d, radius=r, skill=skill, opponents=opponents))


CREATORS = {"parkour": parkour, "building": building, "mining": mining, "pvp": pvp}


def create(kind: str, d: float, seed: int, data: McData, **kw) -> Scenario:
    return CREATORS[kind](float(np.clip(d, 0, 1)), np.random.default_rng(seed), data, **kw)


def create_checked(kind: str, d: float, seed: int, data: McData, limits=None, tries: int = 30, **kw) -> Scenario:
    """`create`, but only scenarios the reachability planner can solve for `limits` (reach.G1 by default) come back,
    with the route attached as `plan` and its crux in `knobs`. The creators' own idea of what a body can do is a
    guess; the planner's is physics, so unsolvable draws are thrown away and redrawn."""
    from .reach import G1 as body, Reach
    limits = limits or body
    for k in range(tries):
        sc = create(kind, d, seed + 7919 * k, data, **kw)
        if sc.goal is None:
            return sc
        plan = Reach(sc.blocks, data, limits).plan(sc.spawn, sc.goal)
        if plan is not None:
            sc.plan = plan
            sc.knobs.update(crux=plan.difficulty, redraws=k)
            return sc
    raise ValueError(f"no solvable {kind} at difficulty {d} for {limits.name} in {tries} tries")


def mutate(sc: Scenario, rng: np.random.Generator, data: McData, step: float = 0.1) -> Scenario:
    """A nearby scenario: same kind, difficulty nudged, new details. The edit operator for evolving levels at the
    edge of what the agent can do."""
    d = float(np.clip(sc.knobs.get("d", 0.5) + rng.normal(0, step), 0, 1))
    return CREATORS[sc.kind](d, rng, data)
