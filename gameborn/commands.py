"""CommandSpec: the System-2 -> System-1 contract (GameBorn Phase 3). Frozen 32-dim layout: PHASE3_PLAN.md §3.

A CommandSpec is ENTITY-GROUNDED: it names scene entities and parameters. The env re-grounds it every control step
from the CURRENT state into a fixed 32-dim vector in the robot's heading frame (yaw-only frame at the pelvis, x forward,
y left, z up, metres), so a moving target is tracked without System 2 re-issuing the command.

    from gameborn.commands import CommandSpec, Mode, encode_commands, parse_command
    cmd = CommandSpec(mode=Mode.PICK_AND_PLACE, src="pork", dst="furnace_top", phase="FULL")
    vec = encode_commands(env, [cmd] * env.n)                 # (n, 32) torch, from CURRENT env state
    cmds = parse_command("pick up the pork and put it in the top slot of the furnace", env)

Layout (idx: meaning), see COMMAND_API.md for the per-mode table:
  0:6 mode one-hot | 6:9 p0 | 9:12 p1 | 12:14 v | 14:16 heading (cos, sin) rel. current facing | 16 v_des | 17 size |
  18:21 n | 21 dist | 22:25 arc one-hot | 25:27 approach (cos, sin) | 27:30 phase one-hot | 30 sword_held | 31 sign
  (slot 31 of a PICK row = hand: +1 right (the only Phase-3 value), -1 left; Phase-4 addition, layout unchanged)
"""
from __future__ import annotations

import dataclasses
import enum
import math
import re


class Mode(enum.IntEnum):
    MOVE_FLANK = 0
    PICK_AND_PLACE = 1
    STRIKE_TARGET = 2
    PUSH_PULL_OPEN = 3
    CLIMB_STEP = 4
    HOLD = 5


CMD_DIM = 32
N_MODES = 6
PHASES = ("FULL", "GRASP_ONLY", "PLACE_HELD")
ARCS = ("horizontal", "diagonal", "overhead")
HANDS = ("auto", "left", "right")    # PICK hand selection (Phase 4); encoded in slot 31 of a PICK row: +1 right, -1 left
# cut direction (unit, heading frame) per arc: right-to-left sweep, down-diagonal, top-down
ARC_DIR = {"horizontal": (0.0, 1.0, 0.0), "diagonal": (0.0, 0.7071, -0.7071), "overhead": (0.0, 0.0, -1.0)}
SLICES = dict(mode=(0, 6), p0=(6, 9), p1=(9, 12), v=(12, 14), heading=(14, 16), v_des=(16, 17), size=(17, 18),
              n=(18, 21), dist=(21, 22), arc=(22, 25), approach=(25, 27), phase=(27, 30), flags=(30, 31), sign=(31, 32))
POS_CLAMP = 6.0
DEFAULT_TIMEOUT_S = {Mode.MOVE_FLANK: 12.0, Mode.PICK_AND_PLACE: 25.0, Mode.STRIKE_TARGET: 15.0,
                     Mode.PUSH_PULL_OPEN: 15.0, Mode.CLIMB_STEP: 12.0, Mode.HOLD: 2.0}

# ---------------------------------------------------------------------------------------------------- entity names
ITEMS = ("pork", "coal", "ore", "plank", "stone")
SLOTS = ("furnace_top", "furnace_bottom", "chest_interior", "gap")
FIXTURES = ("furnace", "chest", "chest_lid", "door", "stair", "ladder", "table", "pedestal", "log", "gap_ledge")
MOVERS = ("pig", "opponent")
SPECIAL = ("held", "robot")
ENTITY_NAMES = ITEMS + SLOTS + FIXTURES + MOVERS + SPECIAL
ALIASES = {
    "block": "stone", "cobblestone": "stone", "cobble": "stone", "stone_block": "stone", "rock": "stone",
    "food": "pork", "meat": "pork", "porkchop": "pork", "pork_chop": "pork", "fuel": "coal", "charcoal": "coal",
    "iron": "ore", "iron_ore": "ore", "wood": "plank", "planks": "plank", "board": "plank",
    "hearth": "furnace_top", "furnace_top_slot": "furnace_top", "firebox": "furnace_bottom",
    "furnace_bottom_slot": "furnace_bottom", "chest_slot": "chest_interior", "bridge_gap": "gap", "lava_gap": "gap",
    "lava": "gap", "steps": "stair", "stairs": "stair", "step": "stair", "staircase": "stair", "ledge": "gap_ledge",
    "lid": "chest_lid", "animal": "pig", "mob": "pig", "hog": "pig", "zombie": "opponent", "enemy": "opponent",
    "person": "opponent", "player": "opponent", "dummy": "opponent", "foe": "opponent", "it": "held",
}


def canonical(name: str | None, role: str = "any") -> str | None:
    """Canonical entity name. role 'dst': 'chest'/'gap' are the slots; otherwise 'chest' is the fixture."""
    if name is None:
        return None
    k = name.strip().lower().replace(" ", "_").replace("-", "_")
    k = ALIASES.get(k, k)
    if role == "dst" and k == "chest":
        k = "chest_interior"
    if role != "dst" and k == "chest_interior":
        k = "chest"
    if k not in ENTITY_NAMES:
        raise ValueError(f"unknown entity {name!r}; known: {', '.join(ENTITY_NAMES)} (+ aliases)")
    return k


@dataclasses.dataclass
class CommandSpec:
    """One short-horizon physical command. Entities by name (see ENTITY_NAMES / ALIASES); env re-grounds per step."""
    mode: Mode
    target: str | None = None       # MOVE goal entity | STRIKE target | PUSH "door"/"chest_lid" | CLIMB "stair"/"ladder"
    src: str | None = None          # PICK item name or "held"
    dst: str | None = None          # PICK slot (None for GRASP_ONLY)
    rel: str | None = None          # MOVE: entity to flank / evade / circle relative to (defaults to target)
    phase: str = "FULL"             # PICK: FULL | GRASP_ONLY | PLACE_HELD
    speed: float = 0.45             # v_des, m/s (0 .. 1.0)
    approach: float | None = None   # bearing of the robot rel. to the target's own heading (rad): pi = behind
    standoff: float | None = None   # MOVE / STRIKE: distance to keep from the target (m); None = per-entity default
    arc: str = "horizontal"         # STRIKE: horizontal | diagonal | overhead
    sign: int = 1                   # MOVE: +1 approach, -1 evade | CLIMB: +1 up, -1 down
    dist: float | None = None       # PUSH hinge angle (rad) | CLIMB rise (filled by the env) | evade distance | circle sweep
    orbit: int = 0                  # MOVE: +1 circle CCW, -1 CW around `rel` (0: no circling)
    heading: float | None = None    # optional absolute final facing (world yaw, rad)
    point: tuple | None = None      # MOVE: raw world goal (x, y, z)
    timeout_s: float | None = None  # None = DEFAULT_TIMEOUT_S[mode]
    hand: str = "auto"              # PICK: "auto" (LEFT while the right hand holds the sword, else RIGHT) | "left" | "right"
    release_sword: bool = False     # PICK with hand="right" while the sword is held: explicitly drop the sword first

    def __post_init__(self):
        self.mode = Mode(int(self.mode))
        self.phase = str(self.phase).upper()
        if self.phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {self.phase!r}")
        self.hand = str(self.hand).lower()
        if self.hand not in HANDS:
            raise ValueError(f"hand must be one of {HANDS}, got {self.hand!r}")
        self.release_sword = bool(self.release_sword)
        self.arc = str(self.arc).lower()
        if self.arc not in ARCS:
            raise ValueError(f"arc must be one of {ARCS}, got {self.arc!r}")
        self.target = canonical(self.target)
        self.rel = canonical(self.rel)
        self.src = canonical(self.src)
        self.dst = canonical(self.dst, "dst")
        self.sign = 1 if self.sign >= 0 else -1
        self.speed = float(min(max(self.speed, 0.0), 1.0))
        m = self.mode
        if m == Mode.PICK_AND_PLACE:
            if self.src is None:
                self.src = "held" if self.phase == "PLACE_HELD" else None
            if self.src is None:
                raise ValueError("PICK_AND_PLACE needs src")
            if self.src not in ITEMS + ("held",):
                raise ValueError(f"PICK src must be an item or 'held', got {self.src!r}")
            if self.phase != "GRASP_ONLY":
                if self.dst is None:
                    raise ValueError("PICK_AND_PLACE FULL/PLACE_HELD needs dst")
                if self.dst not in SLOTS:
                    raise ValueError(f"PICK dst must be a slot {SLOTS}, got {self.dst!r}")
        elif m == Mode.STRIKE_TARGET:
            if self.target not in MOVERS + ("log",):
                raise ValueError(f"STRIKE target must be pig/opponent/log, got {self.target!r}")
        elif m == Mode.PUSH_PULL_OPEN:
            if self.target not in ("door", "chest_lid", "chest"):
                raise ValueError(f"PUSH target must be door or chest_lid, got {self.target!r}")
            if self.target == "chest":
                self.target = "chest_lid"
        elif m == Mode.CLIMB_STEP:
            self.target = self.target or "stair"
            if self.target not in ("stair", "ladder"):
                raise ValueError(f"CLIMB target must be stair or ladder, got {self.target!r}")
        elif m == Mode.MOVE_FLANK:
            if self.target is None and self.point is None and self.rel is None:
                raise ValueError("MOVE needs target, rel or point")
            if self.rel is None and self.target in MOVERS and (self.sign < 0 or self.orbit):
                self.rel = self.target

    @property
    def timeout(self) -> float:
        return float(self.timeout_s if self.timeout_s is not None else DEFAULT_TIMEOUT_S[self.mode])

    # convenience constructors
    @classmethod
    def move(cls, target=None, **kw):
        return cls(Mode.MOVE_FLANK, target=target, **kw)

    @classmethod
    def pick(cls, src, dst=None, phase=None, **kw):
        phase = phase or ("GRASP_ONLY" if dst is None else ("PLACE_HELD" if src == "held" else "FULL"))
        return cls(Mode.PICK_AND_PLACE, src=src, dst=dst, phase=phase, **kw)

    @classmethod
    def strike(cls, target, arc="horizontal", approach=math.pi, **kw):
        return cls(Mode.STRIKE_TARGET, target=target, arc=arc, approach=approach, **kw)

    @classmethod
    def push(cls, target="door", **kw):
        return cls(Mode.PUSH_PULL_OPEN, target=target, **kw)

    @classmethod
    def climb(cls, target="stair", sign=1, **kw):
        return cls(Mode.CLIMB_STEP, target=target, sign=sign, **kw)

    @classmethod
    def hold(cls, **kw):
        return cls(Mode.HOLD, **kw)


def encode_commands(env, cmds=None):
    """(n, 32) torch tensor: each world's command re-grounded from the env's CURRENT state (noise-free).
    cmds: list of n CommandSpec (None entries = HOLD) or a single CommandSpec for all worlds; None = the env's current."""
    if cmds is None:
        return env.encode_current()
    if isinstance(cmds, CommandSpec):
        cmds = [cmds] * env.n
    if len(cmds) != env.n:
        raise ValueError(f"need {env.n} commands, got {len(cmds)}")
    return env.encode_specs(cmds)


# ---------------------------------------------------------------------------------------------------- parser
_ART = r"(?:the |a |an |that |this |your |my )?"
_ENT = r"([a-z][a-z _-]*?)"
_SPEED_FAST = re.compile(r"\b(faster|fast|quickly|quick|sprint|run|hurry|rush)\b")
_SPEED_SLOW = re.compile(r"\b(slowly|slow|carefully|gently|creep)\b")
_SIDE = [(re.compile(r"\bfrom (?:the )?(?:behind|back|rear)\b|\b(?:behind|the back of)\b"), math.pi),
         (re.compile(r"\bfrom (?:the )?front\b|\bhead[- ]on\b"), 0.0),
         (re.compile(r"\bfrom (?:the |its )?left( side)?\b"), math.pi / 2),
         (re.compile(r"\bfrom (?:the |its )?right( side)?\b"), -math.pi / 2),
         (re.compile(r"\bfrom (?:the |its )?side\b|\bflank\b"), math.pi / 2)]
_SLOT_PHRASES = [
    (re.compile(r"\b(?:top|upper)(?: slot| chamber| part)?(?: of| in)? " + _ART + r"furnace\b|\bfurnace(?:'s)? (?:top|upper)( slot)?\b|\bhearth\b"), "furnace_top"),
    (re.compile(r"\b(?:bottom|lower)(?: slot| chamber| part)?(?: of| in)? " + _ART + r"furnace\b|\bfurnace(?:'s)? (?:bottom|lower)( slot)?\b|\bfirebox\b"), "furnace_bottom"),
    (re.compile(r"\bfurnace\b"), "furnace_top"),
    (re.compile(r"\bchest\b"), "chest_interior"),
    (re.compile(r"\b(?:gap|lava|bridge|hole|trench)\b"), "gap"),
]
_FILLER = re.compile(r"\b(please|now|then|and|quickly|immediately|first|next|okay|ok|robot|go ahead and|try to|"
                     r"i want you to|can you|could you)\b")


def _norm(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[!?.;:]+", ",", t)          # sentence punctuation separates clauses
    return re.sub(r"\s+", " ", t).strip()


def _speed(clause: str, default: float) -> float:
    if _SPEED_FAST.search(clause):
        return 0.8
    if _SPEED_SLOW.search(clause):
        return 0.3
    return default


def _approach(clause: str):
    for rx, ang in _SIDE:
        if rx.search(clause):
            return ang
    return None


def _find_entity(clause: str, kinds, scene=None, world: int = 0):
    """First entity mentioned in the clause among `kinds` (tuple of canonical names), by name or alias. Returns
    (canonical name, (start, end) span) or (None, None)."""
    best = None
    words = {**{k: k for k in ENTITY_NAMES}, **ALIASES}
    for word, canon in words.items():
        if canon not in kinds:
            continue
        pat = r"\b" + re.escape(word.replace("_", " ")) + r"s?\b"
        m = re.search(pat, clause)
        if m and (best is None or m.start() < best[1][0] or (m.start() == best[1][0] and m.end() > best[1][1])):
            best = (canon, (m.start(), m.end()))
    if best is None:
        # generic type words -> nearest of that type in the scene
        for rx, pool in ((r"\b(item|object|thing|cube)\b", ITEMS), (r"\b(target|creature)\b", MOVERS)):
            m = re.search(rx, clause)
            if m:
                pool = tuple(p for p in pool if p in kinds)
                if pool:
                    return _nearest(pool, scene, world), (m.start(), m.end())
        return None, None
    return best


def _nearest(pool, scene, world):
    if scene is None or not hasattr(scene, "entity_pos"):
        return pool[0]
    root = scene.qpos[world, :2]
    d = [float((scene.entity_pos(p)[world, :2] - root).norm()) for p in pool]
    return pool[min(range(len(pool)), key=lambda i: d[i])]


class _Clause:
    def __init__(self, text):
        self.text = text
        self.used = [False] * len(text)

    def take(self, span):
        if span:
            for i in range(span[0], min(span[1], len(self.text))):
                self.used[i] = True

    def take_rx(self, rx):
        for m in re.finditer(rx, self.text):
            self.take((m.start(), m.end()))

    def leftover(self) -> str:
        s = "".join(c if not u else " " for c, u in zip(self.text, self.used))
        s = _FILLER.sub(" ", s)
        s = re.sub(r"\b(the|a|an|it|its|to|at|of|in|into|on|onto|from|with|up|your|my|this|that|there|here|over|"
                   r"around|across|away|toward|towards|inside|within|slot|chamber|part|side|s)\b", " ", s)
        return re.sub(r"\s+", " ", s).strip()


_V_MOVE = r"\b(walk|go|move|head|get|come|run|navigate|travel|approach|chase|sneak|flank)\b"
_V_EVADE = r"\b(retreat|flee|escape|evade|back off|back away|run away|get away|move away|avoid)\b"
_V_CIRCLE = r"\b(strafe|circle|orbit)\b"
_V_PICK = r"\b(pick up|pick|grab|take|lift|collect|get)\b"
_V_PLACE = r"\b(put|place|drop|insert|deposit|store|set|throw)\b"
_V_STRIKE = r"\b(slash|swing|strike|hit|attack|kill|stab|cut|chop|slice)\b"
_V_PUSH = r"\b(open|push|pull)\b"
_V_CLIMB = r"\b(climb|step up|go up|ascend|get up|walk up|step onto|step on)\b"
_V_DOWN = r"\b(go down|step down|climb down|descend|get down|come down|walk down)\b"
_V_HOLD = r"\b(stop|hold|wait|freeze|stand still|stay|halt|pause)\b"


def _split(text: str) -> list[str]:
    parts = re.split(r",|;|\bthen\b|\band then\b|\band\b(?= (?:put|place|drop|insert|deposit|store|set|throw|walk|go|move|"
                     r"open|push|climb|slash|swing|strike|hit|attack|kill|chop|pick|grab|take|retreat|run|flee|strafe|"
                     r"circle|approach|step|stop|hold|wait|lift|carry))", text)
    return [p.strip() for p in parts if p and p.strip()]


def parse_command(text: str, scene=None, world: int = 0) -> list[CommandSpec]:
    """Deterministic rule-based parser: text -> list of CommandSpec (in execution order). scene: a GeneralSystem1Env
    (nearest-of-type resolution) or None. Raises ValueError naming the unparsed span."""
    t = _norm(text)
    if not t:
        raise ValueError("cannot parse an empty command")
    out: list[CommandSpec] = []
    last_item = None
    last_target = None
    for raw in _split(t):
        c = _Clause(raw)
        s = raw
        cmd = None
        if re.search(_V_HOLD, s) and not re.search(_V_PICK + "|" + _V_PLACE, s):
            c.take_rx(_V_HOLD)
            c.take_rx(r"\b(still|there|right there|in place|position|moving|everything)\b")
            cmd = CommandSpec.hold()
        elif re.search(_V_DOWN, s):
            c.take_rx(_V_DOWN)
            ent, sp = _find_entity(s, ("stair", "ladder"), scene, world)
            c.take(sp)
            cmd = CommandSpec.climb(ent or "stair", sign=-1)
        elif re.search(_V_CLIMB, s) or (re.search(r"\b(ladder|stairs?|steps?)\b", s) and re.search(r"\b(up|climb|onto|on)\b", s)):
            c.take_rx(_V_CLIMB)
            c.take_rx(r"\bup\b")
            ent, sp = _find_entity(s, ("stair", "ladder"), scene, world)
            c.take(sp)
            m = re.search(r"\b(block|stone|box|platform)s?\b", s)   # "step up onto the block" = the first tread
            if m:
                c.take(m.span())
                ent = ent or "stair"
            cmd = CommandSpec.climb(ent or "stair", sign=1)
        elif re.search(_V_STRIKE, s) and not re.search(r"\b(open)\b", s):
            c.take_rx(_V_STRIKE)
            c.take_rx(r"\b(sword|blade|with|at)\b")
            ent, sp = _find_entity(s, MOVERS + ("log",), scene, world)
            pm = re.search(r"\b(them|him|her|it)\b", s)
            if ent is None and pm and last_target is not None:
                ent, sp = last_target, pm.span()
            if ent is None and re.search(r"\b(tree|trunk|wood|log)\b", s):
                ent, sp = "log", re.search(r"\b(tree|trunk|wood|log)\b", s).span()
            if ent is None:
                raise ValueError(f"cannot parse {text!r}: no strike target in {raw!r}; unparsed span: {raw!r}")
            c.take(sp)
            arc = "horizontal"
            if re.search(r"\b(overhead|downward|down|from above|vertical)\b", s):
                arc = "overhead"
                c.take_rx(r"\b(overhead|downward|down|from above|vertical)\b")
            elif re.search(r"\b(diagonal|diagonally)\b", s):
                arc = "diagonal"
                c.take_rx(r"\b(diagonal|diagonally)\b")
            elif re.search(r"\b(horizontal|horizontally|sideways|across)\b", s):
                c.take_rx(r"\b(horizontal|horizontally|sideways|across)\b")
            app = _approach(s)
            for rx, _ in _SIDE:
                c.take_rx(rx)
            c.take_rx(r"\b(swing|it)\b")
            if ent == "log":
                app = None
            elif app is None:
                app = math.pi
            cmd = CommandSpec.strike(ent, arc=arc, approach=app, speed=_speed(s, 0.6))
            c.take_rx(_SPEED_FAST)
            c.take_rx(_SPEED_SLOW)
        elif re.search(_V_PUSH, s) and re.search(r"\b(door|chest|lid|gate)\b", s):
            c.take_rx(_V_PUSH)
            ent, sp = _find_entity(s, ("door", "chest", "chest_lid"), scene, world)
            if ent is None and re.search(r"\bgate\b", s):
                ent, sp = "door", re.search(r"\bgate\b", s).span()
            c.take(sp)
            c.take_rx(r"\b(open|lid|of|wide|all the way)\b")
            cmd = CommandSpec.push("chest_lid" if ent in ("chest", "chest_lid") else "door")
        elif re.search(_V_EVADE, s):
            c.take_rx(_V_EVADE)
            ent, sp = _find_entity(s, MOVERS + FIXTURES, scene, world)
            c.take(sp)
            cmd = CommandSpec.move(ent if ent in MOVERS else None, rel=ent or _nearest(MOVERS, scene, world), sign=-1,
                                   speed=_speed(s, 0.6))
            c.take_rx(_SPEED_FAST)
            c.take_rx(_SPEED_SLOW)
        elif re.search(_V_CIRCLE, s):
            c.take_rx(_V_CIRCLE)
            ent, sp = _find_entity(s, MOVERS + FIXTURES, scene, world)
            if ent is None:
                raise ValueError(f"cannot parse {text!r}: no entity to circle in {raw!r}; unparsed span: {raw!r}")
            c.take(sp)
            d = -1 if re.search(r"\b(clockwise|right)\b", s) and not re.search(r"\bcounter", s) else 1
            c.take_rx(r"\b(counter[- ]?clockwise|clockwise|left|right)\b")
            cmd = CommandSpec.move(ent, rel=ent, orbit=d, speed=_speed(s, 0.45))
            c.take_rx(_SPEED_FAST)
            c.take_rx(_SPEED_SLOW)
        elif re.search(_V_PLACE, s) and not re.search(_V_PICK + r"(?! up\b)", s.split(re.search(_V_PLACE, s).group(0))[0]):
            # "put it in the top slot of the furnace" / "place the block across the gap"
            c.take_rx(_V_PLACE)
            dst = None
            for rx, slot in _SLOT_PHRASES:
                m = rx.search(s)
                if m:
                    dst = slot
                    c.take(m.span())
                    break
            if dst is None:
                raise ValueError(f"cannot parse {text!r}: no destination slot in {raw!r}; unparsed span: {raw!r}")
            ent, sp = _find_entity(s, ITEMS + ("held",), scene, world)
            c.take(sp)
            c.take_rx(r"\b(it|them|down|back)\b")
            hand = _hand(s, c)
            src = ent if ent and ent != "held" else ("held" if last_item is None else last_item)
            if out and out[-1].mode == Mode.PICK_AND_PLACE and out[-1].phase == "GRASP_ONLY" and src in (out[-1].src, "held"):
                hand = out[-1].hand if hand == "auto" else hand
                out[-1] = CommandSpec.pick(out[-1].src, dst, phase="FULL", hand=hand)   # "pick up X and place it in Y" = one FULL
                last_item = out[-1].src
                _check_leftover(c, text)
                continue
            cmd = CommandSpec.pick("held" if src == last_item or src == "held" else src, dst,
                                   phase="PLACE_HELD" if (src == "held" or src == last_item) else "FULL", hand=hand)
        elif re.search(_V_PICK, s) and not re.search(_V_MOVE + r" (?:to|toward|towards)\b", s):
            c.take_rx(_V_PICK)
            c.take_rx(r"\bup\b")
            ent, sp = _find_entity(s, ITEMS, scene, world)
            if ent is None:
                raise ValueError(f"cannot parse {text!r}: no item to pick in {raw!r}; unparsed span: {raw!r}")
            c.take(sp)
            last_item = ent
            cmd = CommandSpec.pick(ent, None, phase="GRASP_ONLY", hand=_hand(s, c))
        elif re.search(_V_MOVE, s) or re.search(r"^(to|toward|towards) ", s):
            c.take_rx(_V_MOVE)
            c.take_rx(r"\b(to|toward|towards|over|up to|near|next to)\b")
            ent, sp = _find_entity(s, MOVERS + FIXTURES + ITEMS + SLOTS, scene, world)
            if ent is None:
                raise ValueError(f"cannot parse {text!r}: no destination in {raw!r}; unparsed span: {raw!r}")
            c.take(sp)
            app = _approach(s)
            for rx, _ in _SIDE:
                c.take_rx(rx)
            if ent in SLOTS:
                ent = {"furnace_top": "furnace", "furnace_bottom": "furnace", "chest_interior": "chest"}.get(ent, ent)
            cmd = CommandSpec.move(ent, approach=app, rel=ent if ent in MOVERS else None, speed=_speed(s, 0.45))
            c.take_rx(_SPEED_FAST)
            c.take_rx(_SPEED_SLOW)
        else:
            raise ValueError(f"cannot parse {text!r}: no known action; unparsed span: {raw!r}")
        _check_leftover(c, text)
        if cmd.target in MOVERS + ("log",):
            last_target = cmd.target
        out.append(cmd)
    return out


_HAND_RX = re.compile(r"\b(?:with |using )?(?:the |your |my |its )?(left|right) hand\b")


def _hand(clause: str, c: "_Clause") -> str:
    """PICK hand from 'with your left hand' / 'using the right hand' (else 'auto')."""
    m = _HAND_RX.search(clause)
    if not m:
        return "auto"
    c.take(m.span())
    return m.group(1)


def _check_leftover(c: _Clause, text: str):
    left = c.leftover()
    if left:
        raise ValueError(f"cannot parse {text!r}: unparsed span: {left!r}")
