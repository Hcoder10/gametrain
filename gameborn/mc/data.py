"""Minecraft's own block and item tables (from PrismarineJS/minecraft-data, MIT): every block, every block state's
exact collision boxes, hardness, the tool that mines it; every item.

Physical properties the game does not have (density, friction coefficient) are our choices, kept in the tables
at the bottom of this file and nowhere else.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..spec import ASSETS

VERSION = "26.1"
FILES = ("blocks", "blockCollisionShapes", "items", "materials", "recipes", "entities")
URL = "https://raw.githubusercontent.com/PrismarineJS/minecraft-data/master/data/pc/{version}/{name}.json"

AIR = 0


class McData:
    def __init__(self, version: str = VERSION, root: Path | None = None):
        self.dir = (root or ASSETS / "mcdata") / version
        if not (self.dir / "blocks.json").exists():
            raise FileNotFoundError(f"{self.dir} is empty: run scripts/fetch_mcdata.py")
        load = lambda n: json.loads((self.dir / f"{n}.json").read_text())
        self.blocks = load("blocks")
        shapes = load("blockCollisionShapes")
        self.items = load("items")
        self.block_by_name = {b["name"]: b for b in self.blocks}
        self.item_by_name = {i["name"]: i for i in self.items}
        self._shape = {int(k): [tuple(box) for box in v] for k, v in shapes["shapes"].items()}
        self._block_shapes = shapes["blocks"]
        n = max(b["maxStateId"] for b in self.blocks) + 1
        self.n_states = n
        self.state_block = [None] * n  # state id -> block record
        for b in self.blocks:
            for s in range(b["minStateId"], b["maxStateId"] + 1):
                self.state_block[s] = b

    # ------------------------------------------------------------------ states
    def state_id(self, name: str, props: dict | None = None) -> int:
        """Block name (with or without 'minecraft:') and properties -> state id. Missing properties take the
        block's default."""
        b = self.block_by_name[name.removeprefix("minecraft:")]
        states = b.get("states", [])
        if not states:
            return b["minStateId"]
        default = self.props(b["defaultState"])
        idx = 0
        for s in states:
            want = str((props or {}).get(s["name"], default[s["name"]])).lower()
            idx = idx * s["num_values"] + _values(s).index(want)
        return b["minStateId"] + idx

    def props(self, state: int) -> dict:
        b = self.state_block[state]
        idx, out = state - b["minStateId"], {}
        for s in reversed(b.get("states", [])):
            out[s["name"]] = _values(s)[idx % s["num_values"]]
            idx //= s["num_values"]
        return out

    def name(self, state: int) -> str:
        return self.state_block[state]["name"]

    # ------------------------------------------------------------------ shape
    def boxes(self, state: int) -> list[tuple[float, float, float, float, float, float]]:
        """Collision boxes of a block state as (x0, y0, z0, x1, y1, z1) in block units, Minecraft axes (y up)."""
        b = self.state_block[state]
        sh = self._block_shapes.get(b["name"], 0)
        if isinstance(sh, list):
            sh = sh[state - b["minStateId"]]
        return self._shape.get(sh, [])

    def is_full_cube(self, state: int) -> bool:
        return self.boxes(state) == [(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)]

    # ------------------------------------------------------------------ physics we add
    def friction(self, state: int) -> float:
        return _lookup(self.name(state), FRICTION, 1.0)

    def density(self, name: str) -> float:
        """kg/m^3 of the material, for blocks that have come loose."""
        b = self.block_by_name[name.removeprefix("minecraft:")]
        d = _lookup(b["name"], DENSITY, None)
        if d is not None:
            return d
        mat = b.get("material", "default")
        for key, val in MATERIAL_DENSITY:
            if key in mat:
                return val
        return 1500.0

    def colour(self, state: int) -> tuple[float, float, float, float]:
        """A flat colour for drawing the block; has no effect on physics."""
        return _lookup(self.name(state), COLOUR, (0.55, 0.55, 0.55, 1.0))

    def hardness(self, name: str) -> float:
        return self.block_by_name[name.removeprefix("minecraft:")].get("hardness") or 0.0

    def tool(self, name: str) -> str | None:
        """Which tool mines this block fastest: pickaxe, axe, shovel, hoe, or None."""
        mat = self.block_by_name[name.removeprefix("minecraft:")].get("material", "")
        for t in ("pickaxe", "axe", "shovel", "hoe"):
            if "mineable/" + t in mat:
                return t
        return None


def _values(s: dict) -> list[str]:
    if s["type"] == "bool":
        return ["true", "false"]
    return [str(v).lower() for v in s["values"]]


def _lookup(name: str, table, default):
    for frag, val in table:
        if frag in name:
            return val
    return default


@lru_cache(maxsize=2)
def mcdata(version: str = VERSION) -> McData:
    return McData(version)


# --- our physical choices; first matching name fragment wins -----------------------------------------------------
# Sliding friction coefficient against a rubber-soled foot. Minecraft's own "slipperiness" only singles out ice
# and slime; everything else is ordinary ground.
FRICTION = (
    ("blue_ice", 0.05),
    ("ice", 0.1),
    ("slime_block", 0.6),
    ("honey_block", 1.5),
    ("soul_sand", 1.2),
    ("mud", 0.8),
    ("snow", 0.6),
)

# Densities of real materials, kg/m^3.
DENSITY = (
    ("netherite_block", 9000.0), ("gold_block", 19300.0), ("iron_block", 7870.0), ("copper", 8960.0),
    ("diamond_block", 3500.0), ("emerald_block", 2750.0), ("lapis_block", 2800.0), ("redstone_block", 3000.0),
    ("obsidian", 2400.0), ("glass", 2500.0), ("ice", 917.0), ("snow", 300.0), ("sand", 1600.0), ("gravel", 1700.0),
    ("clay", 1750.0), ("dirt", 1300.0), ("grass_block", 1300.0), ("mud", 1700.0), ("netherrack", 2000.0),
    ("end_stone", 2500.0), ("wool", 130.0), ("carpet", 130.0), ("leaves", 100.0), ("hay_block", 150.0),
    ("sponge", 60.0), ("bookshelf", 500.0), ("pumpkin", 600.0), ("melon", 950.0), ("log", 650.0), ("planks", 500.0),
    ("wood", 650.0), ("bamboo", 400.0), ("concrete_powder", 1500.0), ("concrete", 2400.0), ("terracotta", 1900.0),
    ("brick", 1900.0), ("ore", 3000.0),
)
MATERIAL_DENSITY = (("mineable/pickaxe", 2600.0), ("mineable/axe", 600.0), ("mineable/shovel", 1400.0),
                    ("wool", 130.0), ("leaves", 100.0), ("plant", 300.0))

# Drawing colours only.
COLOUR = (
    ("grass_block", (0.36, 0.62, 0.25, 1)), ("leaves", (0.20, 0.45, 0.16, 1)), ("log", (0.40, 0.28, 0.15, 1)),
    ("planks", (0.70, 0.55, 0.33, 1)), ("dirt", (0.47, 0.33, 0.22, 1)), ("sandstone", (0.85, 0.80, 0.60, 1)),
    ("sand", (0.87, 0.82, 0.62, 1)), ("gravel", (0.52, 0.50, 0.49, 1)), ("snow", (0.95, 0.97, 0.98, 1)),
    ("blue_ice", (0.45, 0.65, 0.95, 1)), ("ice", (0.62, 0.78, 0.98, 1)), ("deepslate", (0.30, 0.30, 0.32, 1)),
    ("cobblestone", (0.48, 0.48, 0.48, 1)), ("stone", (0.50, 0.50, 0.50, 1)), ("netherrack", (0.45, 0.18, 0.18, 1)),
    ("obsidian", (0.10, 0.07, 0.15, 1)), ("clay", (0.62, 0.65, 0.70, 1)), ("terracotta", (0.60, 0.37, 0.27, 1)),
    ("iron_bars", (0.60, 0.62, 0.62, 1)), ("chain", (0.30, 0.32, 0.36, 1)), ("ladder", (0.62, 0.48, 0.28, 1)),
    ("fence", (0.62, 0.48, 0.28, 1)), ("chest", (0.60, 0.42, 0.16, 1)), ("glass", (0.75, 0.90, 0.95, 0.5)),
    ("moss", (0.35, 0.50, 0.18, 1)), ("mud", (0.25, 0.22, 0.24, 1)), ("ore", (0.55, 0.52, 0.50, 1)),
    ("wool", (0.92, 0.92, 0.92, 1)), ("brick", (0.60, 0.33, 0.27, 1)), ("slab", (0.66, 0.60, 0.50, 1)),
    ("stairs", (0.66, 0.60, 0.50, 1)),
)
