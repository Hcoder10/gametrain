"""Unit tests for physical survival manipulation primitives (break/door/chest/build/craft/smelt) and dataset."""
import json
from pathlib import Path

import numpy as np
import torch

from gameborn.routes import FAMILIES_SURVIVAL, build_route_terrain
from gameborn.sketch import K, L
from gameborn.survival import RECIPES, build_plan, craft_plan, interact_plan, mine_plan, smelt_plan


def _id_to_sim(p):
    return (float(p[0]), -float(p[2]), float(p[1]))


def test_craft_pickaxe_generates_bimanual_3x3_slots_and_collect():
    wps, kinds, hands = craft_plan((0.5, 64.0, 0.5), (2, 64, 0), "wooden_pickaxe", _id_to_sim)
    assert len(wps) == 1 and len(kinds) == 1
    assert len(hands) == 6  # 5 pickaxe slots + 1 output collect
    assert all(h[1] == K["place"] for h in hands[:5])
    assert hands[5][1] == K["press"]
    limbs = {h[0] for h in hands[:5]}
    assert L["left_hand"] in limbs and L["right_hand"] in limbs


def test_smelt_generates_low_fuel_and_high_ore_chambers():
    wps, kinds, hands = smelt_plan((0.5, 64.0, 0.5), (2, 64, 0), _id_to_sim, fuel_count=1, ore_count=1)
    assert len(hands) == 3
    fuel_z, ore_z = hands[0][2][2], hands[1][2][2]
    assert fuel_z < ore_z - 0.35  # lower fuel chamber vs upper smelting chamber
    assert hands[0][1] == K["place"] and hands[1][1] == K["place"] and hands[2][1] == K["press"]


def test_mine_interact_build_plans():
    _, _, mh = mine_plan((0.5, 64.0, 0.5), (2, 64, 0), _id_to_sim, hits=3)
    assert len(mh) == 3 and all(h[1] == K["strike"] for h in mh)
    dwps, _, dh = interact_plan((0.5, 64.0, 0.5), (2, 64, 0), _id_to_sim, kind="door")
    assert len(dwps) == 2 and dh[0][1] == K["press"]
    _, _, ch = interact_plan((0.5, 64.0, 0.5), (2, 64, 0), _id_to_sim, kind="chest", deposit=True)
    assert len(ch) == 2 and ch[0][1] == K["press"] and ch[1][1] == K["place"]
    _, _, bh = build_plan((0.5, 64.0, 0.5), (2, 64, 0), _id_to_sim)
    assert len(bh) == 1 and bh[0][1] == K["place"]


def test_survival_patch_dataset_loads_all_8_families():
    p = Path("out/patches_survival")
    if not (p / "index.json").exists():
        return
    from gameborn.mc.data import mcdata
    t = build_route_terrain(p, mcdata(), levels=4, cols=8, seed=0, families=FAMILIES_SURVIVAL)
    assert tuple(t.kinds) == FAMILIES_SURVIVAL
    assert t.hand_tokens is not None
