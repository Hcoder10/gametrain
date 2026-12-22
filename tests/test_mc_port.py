"""Tests for the direct Minecraft 26.1.2 (.mca) -> MuJoCo port and real-MC environments."""
from __future__ import annotations

import numpy as np
import pytest

from gameborn.mc_port import (
    CURATED_MC_SCENES,
    NETHER_REGION,
    OVERWORLD_REGION,
    extract_ported_scene,
    port_mc_scene_to_robot,
)
from gameborn.mc_world_env import (
    REAL_MC_KINDS,
    RealMinecraftSurvivalEnv,
    build_real_mc_terrain,
)
from gameborn.spec import BLOCK_METRES

_HAS_WORLDS = OVERWORLD_REGION.exists() and NETHER_REGION.exists()
pytestmark = pytest.mark.skipif(not _HAS_WORLDS, reason="Minecraft 26.1.2 .mca worldgen files not present")


def test_extract_curated_overworld_and_nether_scenes():
    vp = extract_ported_scene("village_plains", *CURATED_MC_SCENES["village_plains"])
    assert len(vp.static_boxes) > 50
    assert any(ib.kind == "door" for ib in vp.interactives), "Expected real oak door in village_plains"
    assert any(ib.kind == "chest" for ib in vp.interactives), "Expected real chest in village_plains"
    assert abs(BLOCK_METRES - 0.7323) < 1e-3

    nl = extract_ported_scene("nether_lava_deltas", *CURATED_MC_SCENES["nether_lava_deltas"])
    assert any(tk == "lava" for _, tk in nl.fluid_boxes), "Expected real glowing lava in nether_lava_deltas"
    assert len(nl.lava_xy) > 0


def test_port_scene_zero_weld_and_articulated_blocks():
    vp = extract_ported_scene("village_plains", *CURATED_MC_SCENES["village_plains"])
    robot = port_mc_scene_to_robot(
        vp,
        mobs=[("zombie", "zombie_0", (vp.spawn_sim[0] + 2.0, vp.spawn_sim[1], vp.spawn_sim[2]), 0.0)],
        use_textures=False,
        zero_weld=True,
    )
    assert robot.model.neq == 0, f"Ported MC scene must have zero welds (model.neq == 0), got {robot.model.neq}"


def test_real_mc_survival_env_steps_cleanly():
    env = RealMinecraftSurvivalEnv(
        scene_name="village_plains",
        revo2=True,
        held_sword=True,
        use_textures=False,
        seed=0,
    )
    assert env.model.neq == 0
    assert len(env.door_jids) >= 1
    assert len(env.chest_jids) >= 1
    assert len(env.mobs) == 2

    z0 = float(env.data.qpos[env.root_q + 2])
    mob0_xy0 = env.mobs[0].pos[:2].copy()
    for _ in range(25):
        info = env.step(env.default_q)
    assert not np.isnan(env.data.qpos).any()
    assert not info["fell"]
    assert abs(float(info["pos"][2]) - z0) < 0.25
    # Zombie AI should move toward robot
    assert float(np.linalg.norm(env.mobs[0].pos[:2] - mob0_xy0)) > 0.02


def test_build_real_mc_terrain_all_biomes_and_lava_map():
    terrain = build_real_mc_terrain(levels=2, seed=0, use_cache=False)
    assert terrain.kinds == REAL_MC_KINDS
    assert terrain.levels == 2
    assert terrain.spawn.shape == (2, len(REAL_MC_KINDS), 3)
    assert len(terrain.boxes) > 200
    assert terrain.lava_map is not None
    assert terrain.lava_map.shape == terrain.heights.shape
    assert int(terrain.lava_map.sum()) > 0, "Expected real Minecraft lava cells in Nether lava deltas column"


def test_agile_and_large_contiguous_mc_terrains():
    from gameborn.mc_world_env import build_large_mc_world_terrain
    t_ag = build_real_mc_terrain(levels=6, seed=0, agile_curriculum=True, use_cache=True)
    assert "mc_block_climb" in t_ag.kinds and "mc_gap_jump" in t_ag.kinds
    # Verify full 1-block (0.7323 m) step height exists in mc_block_climb level 5
    c_idx = t_ag.kinds.index('mc_block_climb')
    c6 = t_ag.heights[c_idx * 32:(c_idx + 1) * 32, 5 * 32:6 * 32]
    assert any(abs(v - 0.7323) < 0.01 for v in np.unique(c6))

    t_lg = build_large_mc_world_terrain(tile_blocks=32, seed=0, use_cache=True)
    assert t_lg.tile_m > 22.0
    assert t_lg.goal_bank is not None and t_lg.goal_bank.shape[0] == len(t_lg.kinds) and t_lg.goal_bank.shape[1] >= 128 and t_lg.goal_bank.shape[2] == 3
    assert int(t_lg.lava_map.sum()) > 500


def test_zero_float_visual_collider_and_soles():
    """Regression test: visual MC blocks, collision boxes, and G1 soles must align to < 1 cm (zero floating!)."""
    import mujoco
    env = RealMinecraftSurvivalEnv("village_plains", revo2=True, use_textures=True, seed=0)
    m, d = env.model, env.data
    rx, ry = float(d.qpos[env.root_q]), float(d.qpos[env.root_q + 1])
    col_top = env._ray_static_z(rx, ry, z_hint=float(d.qpos[env.root_q + 2]))
    cmin = min(d.geom_xpos[g, 2] - m.geom_size[g, 0] for g in range(m.ngeom)
               if "foot" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""))
    vis_z = []
    for g in range(m.ngeom):
        gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gn.startswith("mc_vgeom_"):
            mi = m.geom_dataid[g]
            adr, cnt = m.mesh_vertadr[mi], m.mesh_vertnum[mi]
            verts = m.mesh_vert[adr:adr+cnt] @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]
            near = (np.abs(verts[:, 0] - rx) < 0.75) & (np.abs(verts[:, 1] - ry) < 0.75) & (verts[:, 2] <= col_top + 0.1)
            if near.any():
                vis_z.append(float(verts[near, 2].max()))
    assert vis_z, "No visual mesh vertices found under robot"
    vis_top = max(vis_z)
    assert abs(vis_top - col_top) < 0.01, f"Visual ({vis_top:.4f}) != collider ({col_top:.4f})"
    assert abs(cmin - vis_top) < 0.02, f"Robot floating: sole ({cmin:.4f}) vs visual ground ({vis_top:.4f})"
