"""Tests for real Minecraft world .mca patch mining, structure tiles, climbable holds, and PBR terrain integration."""
from gameborn.mc.data import mcdata
from gameborn.spec import build
from gameborn.structures import DEFAULT_REGION, build_structure_terrain, mine_real_world_patches


def test_mine_real_minecraft_world_patches():
    data = mcdata()
    if not DEFAULT_REGION.exists():
        return
    patches = mine_real_world_patches(data, region=DEFAULT_REGION, count=4, seed=0)
    assert len(patches) >= 3, f"Expected real world patches from {DEFAULT_REGION}, got {len(patches)}"
    for v, tag in patches:
        assert v.shape == (16, 24, 16)
        assert tag.startswith("real_")


def test_build_structure_terrain_with_pbr_and_climbing_holds():
    data = mcdata()
    t = build_structure_terrain(data, levels=2, kinds=("real_world", "village_courtyard", "desert_temple", "watchtower_climb", "bridge_chasm"), pbr=True, seed=1)
    assert len(t.boxes) > 100
    assert any(b.bar for b in t.boxes), "Expected climbable Revo2 handhold bars on structures!"
    assert any(b.solref is not None for b in t.boxes), "Expected PBR contact compliance (solref) on terrain!"
    robot = build("g1", boxes=t.boxes, floor=False)
    assert robot.model.ngeom > len(t.boxes)
