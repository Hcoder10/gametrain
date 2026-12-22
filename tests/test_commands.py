"""CommandSpec + parse_command (CPU only, fast)."""
import math

import pytest

from gameborn.commands import (ARC_DIR, CMD_DIM, ENTITY_NAMES, SLICES, CommandSpec, Mode, canonical, parse_command)


def one(text):
    out = parse_command(text)
    assert len(out) == 1, out
    return out[0]


def test_slices_cover_the_frozen_32_dims():
    covered = sorted((a, b) for a, b in SLICES.values())
    assert covered[0][0] == 0 and covered[-1][1] == CMD_DIM == 32
    for (a0, b0), (a1, b1) in zip(covered, covered[1:]):
        assert b0 == a1, "slices must be contiguous"
    assert SLICES["mode"] == (0, 6) and SLICES["p0"] == (6, 9) and SLICES["p1"] == (9, 12) and SLICES["v"] == (12, 14)
    assert SLICES["heading"] == (14, 16) and SLICES["v_des"] == (16, 17) and SLICES["size"] == (17, 18)
    assert SLICES["n"] == (18, 21) and SLICES["dist"] == (21, 22) and SLICES["arc"] == (22, 25)
    assert SLICES["approach"] == (25, 27) and SLICES["phase"] == (27, 30) and SLICES["flags"] == (30, 31)
    assert SLICES["sign"] == (31, 32)
    assert [int(m) for m in Mode] == [0, 1, 2, 3, 4, 5]


def test_aliases_and_validation():
    assert canonical("block") == "stone" and canonical("zombie") == "opponent" and canonical("Chest", "dst") == "chest_interior"
    with pytest.raises(ValueError):
        CommandSpec(Mode.PICK_AND_PLACE, src="pork", dst="table")          # table is not a slot
    with pytest.raises(ValueError):
        CommandSpec(Mode.STRIKE_TARGET, target="furnace")
    with pytest.raises(ValueError):
        CommandSpec(Mode.MOVE_FLANK)
    with pytest.raises(ValueError):
        CommandSpec(Mode.MOVE_FLANK, target="unicorn")
    assert CommandSpec.pick("held", "furnace_top").phase == "PLACE_HELD"
    assert CommandSpec.pick("pork").phase == "GRASP_ONLY"
    assert all(n in ENTITY_NAMES for n in ("pork", "furnace_top", "gap", "door", "ladder", "pig", "opponent", "held"))
    assert ARC_DIR["overhead"] == (0.0, 0.0, -1.0)


@pytest.mark.parametrize("text,mode,check", [
    ("walk to the furnace", Mode.MOVE_FLANK, lambda c: c.target == "furnace" and c.sign == 1),
    ("approach the pig from behind", Mode.MOVE_FLANK, lambda c: c.target == "pig" and abs(c.approach - math.pi) < 1e-6),
    ("approach the pig from behind faster", Mode.MOVE_FLANK, lambda c: c.speed >= 0.8 and abs(c.approach - math.pi) < 1e-6),
    ("retreat from the zombie", Mode.MOVE_FLANK, lambda c: c.sign == -1 and c.rel == "opponent"),
    ("run away from the zombie", Mode.MOVE_FLANK, lambda c: c.sign == -1 and c.rel == "opponent"),
    ("strafe around the opponent", Mode.MOVE_FLANK, lambda c: c.orbit != 0 and c.rel == "opponent"),
    ("circle around the opponent clockwise", Mode.MOVE_FLANK, lambda c: c.orbit == -1),
    ("pick up the pork", Mode.PICK_AND_PLACE, lambda c: c.src == "pork" and c.phase == "GRASP_ONLY" and c.dst is None),
    ("put it in the top slot of the furnace", Mode.PICK_AND_PLACE, lambda c: c.src == "held" and c.dst == "furnace_top" and c.phase == "PLACE_HELD"),
    ("put it in the bottom slot of the furnace", Mode.PICK_AND_PLACE, lambda c: c.dst == "furnace_bottom"),
    ("pick up the pork and place it in the top slot of the furnace", Mode.PICK_AND_PLACE,
     lambda c: c.src == "pork" and c.dst == "furnace_top" and c.phase == "FULL"),
    ("place the block across the gap", Mode.PICK_AND_PLACE, lambda c: c.src == "stone" and c.dst == "gap" and c.phase == "FULL"),
    ("put the coal in the chest", Mode.PICK_AND_PLACE, lambda c: c.src == "coal" and c.dst == "chest_interior"),
    ("slash your sword at the pig", Mode.STRIKE_TARGET, lambda c: c.target == "pig" and c.arc == "horizontal"),
    ("swing your sword at the pig from behind", Mode.STRIKE_TARGET, lambda c: abs(c.approach - math.pi) < 1e-6),
    ("swing your sword at the pig overhead", Mode.STRIKE_TARGET, lambda c: c.arc == "overhead"),
    ("hit the zombie diagonally", Mode.STRIKE_TARGET, lambda c: c.target == "opponent" and c.arc == "diagonal"),
    ("chop the log", Mode.STRIKE_TARGET, lambda c: c.target == "log" and c.approach is None),
    ("open the door", Mode.PUSH_PULL_OPEN, lambda c: c.target == "door"),
    ("push the door", Mode.PUSH_PULL_OPEN, lambda c: c.target == "door"),
    ("open the chest", Mode.PUSH_PULL_OPEN, lambda c: c.target == "chest_lid"),
    ("climb the ladder", Mode.CLIMB_STEP, lambda c: c.target == "ladder" and c.sign == 1),
    ("step up onto the block", Mode.CLIMB_STEP, lambda c: c.target == "stair" and c.sign == 1),
    ("go down", Mode.CLIMB_STEP, lambda c: c.sign == -1),
    ("stop", Mode.HOLD, lambda c: True),
    ("hold", Mode.HOLD, lambda c: True),
])
def test_parse_single(text, mode, check):
    c = one(text)
    assert c.mode == mode, (text, c)
    assert check(c), (text, c)


def test_parse_chains():
    a = parse_command("approach the back of the person and swing your sword at them")
    assert [c.mode for c in a] == [Mode.MOVE_FLANK, Mode.STRIKE_TARGET]
    assert a[1].target == "opponent" and abs(a[0].approach - math.pi) < 1e-6
    b = parse_command("retreat from the zombie, open the door, then climb the ladder, then place the block across the gap")
    assert [c.mode for c in b] == [Mode.MOVE_FLANK, Mode.PUSH_PULL_OPEN, Mode.CLIMB_STEP, Mode.PICK_AND_PLACE]
    c = parse_command("pick up the pork. put it in the top slot of the furnace")
    assert [(x.phase, x.dst) for x in c] == [("FULL", "furnace_top")] or [(x.phase, x.dst) for x in c] == [
        ("GRASP_ONLY", None), ("PLACE_HELD", "furnace_top")]


@pytest.mark.parametrize("text,span", [("dance the macarena", "dance the macarena"), ("walk to the moon", "walk to the moon"),
                                       ("open the door wiggly", "wiggly")])
def test_parse_unknown_names_the_span(text, span):
    with pytest.raises(ValueError) as e:
        parse_command(text)
    assert "unparsed span" in str(e.value) and span in str(e.value)


def test_pick_hand_field_and_parser():
    from gameborn.commands import CommandSpec
    assert CommandSpec.pick("pork", "furnace_top").hand == "auto"
    assert CommandSpec.pick("pork", "furnace_top", hand="LEFT").hand == "left"
    with pytest.raises(ValueError):
        CommandSpec.pick("pork", "furnace_top", hand="both")
    a = parse_command("pick up the pork with your left hand")
    assert a[0].mode == Mode.PICK_AND_PLACE and a[0].hand == "left"
    b = parse_command("grab the stone with the right hand and put it across the gap")
    assert b[-1].hand == "right" and b[-1].dst == "gap"
