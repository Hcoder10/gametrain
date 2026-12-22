"""Unit tests for synchronized procedural PBR depth-map terrain + LabPBR 1.3 pack."""
import zipfile
import numpy as np
import mujoco
from gameborn.pbr_terrain import (
    PBR_MATERIALS, apply_pbr_to_boxes, build_labpbr_resource_pack,
    generate_heightfield, heightfield_to_labpbr, pbr_hfield_add,
)
from gameborn.spec import Box, build


def test_heightfield_and_labpbr_maps():
    for name, mat in PBR_MATERIALS.items():
        hf = generate_heightfield(mat, res=32, seed=7)
        assert hf.shape == (32, 32) and hf.min() >= 0.0 and hf.max() <= 1.0
        diff, nmap, smap = heightfield_to_labpbr(mat, hf, seed=7)
        assert diff.shape == (32, 32, 4) and nmap.shape == (32, 32, 4) and smap.shape == (32, 32, 4)
        # LabPBR POM height alpha channel must never be 0 and must correlate with hf
        assert nmap[:, :, 3].min() >= 1
        corr = np.corrcoef(hf.ravel(), nmap[:, :, 3].ravel())[0, 1]
        assert corr > 0.99, (name, corr)


def test_pbr_boxes_and_hfield_in_mujoco():
    base = (Box((0.0, 0.0, -0.36), (0.36, 0.36, 0.36), friction=1.0),
            Box((0.73, 0.0, -0.36), (0.36, 0.36, 0.36), friction=1.0))
    pbr_boxes = apply_pbr_to_boxes(base, materials=("sand", "cobblestone"), seed=3, subdivide=2)
    assert len(pbr_boxes) == 8
    # Sand boxes must have softer solref and lower friction than cobblestone
    assert pbr_boxes[0].solref[0] > pbr_boxes[4].solref[0]
    assert pbr_boxes[0].friction < pbr_boxes[4].friction
    # Both PBR subdivided boxes and continuous MuJoCo hfield compile cleanly with Unitree G1!
    r1 = build("g1", boxes=pbr_boxes, floor=False)
    assert r1.model.ngeom > 10
    r2 = build("g1", floor=False, add=(pbr_hfield_add("sand", size_xy=4.0, res=32, seed=5),))
    assert r2.model.nhfield == 1


def test_build_labpbr_resource_pack(tmp_path):
    zp = tmp_path / "pbr.zip"
    pp = tmp_path / "preview.png"
    build_labpbr_resource_pack(zp, seed=11, res=32, preview_png=pp)
    assert zp.exists() and pp.exists()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
        assert "pack.mcmeta" in names
        for tex in ("sand", "gravel", "dirt", "cobblestone", "oak_planks", "ice"):
            assert f"assets/minecraft/textures/block/{tex}.png" in names
            assert f"assets/minecraft/textures/block/{tex}_n.png" in names
            assert f"assets/minecraft/textures/block/{tex}_s.png" in names
