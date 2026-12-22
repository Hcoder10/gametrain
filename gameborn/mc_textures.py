"""Direct Minecraft 26.1.2 client JAR -> MuJoCo 6-face CUBE texture & material port.

Extracts official 16x16 Minecraft block textures directly from the Minecraft 26.1.2 JAR,
applies authentic biome tinting (grass top/side, leaves, water), nearest-neighbor upscales
to crisp 64x64 pixel-art PNGs, and registers real 6-face MuJoCo CUBE textures (`mjTEXTURE_CUBE`)
so EVERY face (top, bottom, north, south, east, west) renders sharp, unstretched Minecraft blocks!
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import os as _os
DEFAULT_JAR = Path(_os.environ.get("GAMETRAIN_MC_JAR", "minecraft-client.jar"))
DEFAULT_CACHE = Path("/mnt/win/gameborn_runs/mc_textures_cube") if Path("/mnt/win/gameborn_runs").exists() else (Path(__file__).resolve().parent.parent / ".cache" / "mc_textures_cube")

# Each entry: (top_tex, side_tex, bottom_tex, front_tex_or_None, top_tint, side_tint, emission, alpha)
BLOCK_CUBE_MAP: dict[str, tuple] = {
    "grass_block": ("grass_block_top", "grass_block_side", "dirt", None, (0.50, 0.78, 0.32), None, 0.0, 1.0),
    "dirt": ("dirt", "dirt", "dirt", None, None, None, 0.0, 1.0),
    "coarse_dirt": ("coarse_dirt", "coarse_dirt", "coarse_dirt", None, None, None, 0.0, 1.0),
    "podzol": ("podzol_top", "podzol_side", "dirt", None, None, None, 0.0, 1.0),
    "dirt_path": ("dirt_path_top", "dirt_path_side", "dirt", None, None, None, 0.0, 1.0),
    "farmland": ("farmland", "dirt", "dirt", None, None, None, 0.0, 1.0),
    "stone": ("stone", "stone", "stone", None, None, None, 0.0, 1.0),
    "cobblestone": ("cobblestone", "cobblestone", "cobblestone", None, None, None, 0.0, 1.0),
    "mossy_cobblestone": ("mossy_cobblestone", "mossy_cobblestone", "mossy_cobblestone", None, None, None, 0.0, 1.0),
    "stone_bricks": ("stone_bricks", "stone_bricks", "stone_bricks", None, None, None, 0.0, 1.0),
    "mossy_stone_bricks": ("mossy_stone_bricks", "mossy_stone_bricks", "mossy_stone_bricks", None, None, None, 0.0, 1.0),
    "cracked_stone_bricks": ("cracked_stone_bricks", "cracked_stone_bricks", "cracked_stone_bricks", None, None, None, 0.0, 1.0),
    "smooth_stone": ("smooth_stone", "smooth_stone", "smooth_stone", None, None, None, 0.0, 1.0),
    "deepslate": ("deepslate_top", "deepslate", "deepslate_top", None, None, None, 0.0, 1.0),
    "andesite": ("andesite", "andesite", "andesite", None, None, None, 0.0, 1.0),
    "diorite": ("diorite", "diorite", "diorite", None, None, None, 0.0, 1.0),
    "granite": ("granite", "granite", "granite", None, None, None, 0.0, 1.0),
    "gravel": ("gravel", "gravel", "gravel", None, None, None, 0.0, 1.0),
    "sand": ("sand", "sand", "sand", None, (0.90, 0.87, 0.78), (0.90, 0.87, 0.78), 0.0, 1.0),
    "red_sand": ("red_sand", "red_sand", "red_sand", None, None, None, 0.0, 1.0),
    "sandstone": ("sandstone_top", "sandstone", "sandstone_bottom", None, (0.92, 0.89, 0.80), (0.92, 0.89, 0.80), 0.0, 1.0),
    "cut_sandstone": ("sandstone_top", "cut_sandstone", "sandstone_bottom", None, (0.92, 0.89, 0.80), (0.92, 0.89, 0.80), 0.0, 1.0),
    "smooth_sandstone": ("sandstone_top", "sandstone_top", "sandstone_top", None, (0.92, 0.89, 0.80), (0.92, 0.89, 0.80), 0.0, 1.0),
    "terracotta": ("terracotta", "terracotta", "terracotta", None, None, None, 0.0, 1.0),
    "clay": ("clay", "clay", "clay", None, None, None, 0.0, 1.0),
    "oak_planks": ("oak_planks", "oak_planks", "oak_planks", None, None, None, 0.0, 1.0),
    "spruce_planks": ("spruce_planks", "spruce_planks", "spruce_planks", None, None, None, 0.0, 1.0),
    "birch_planks": ("birch_planks", "birch_planks", "birch_planks", None, None, None, 0.0, 1.0),
    "dark_oak_planks": ("dark_oak_planks", "dark_oak_planks", "dark_oak_planks", None, None, None, 0.0, 1.0),
    "acacia_planks": ("acacia_planks", "acacia_planks", "acacia_planks", None, None, None, 0.0, 1.0),
    "jungle_planks": ("jungle_planks", "jungle_planks", "jungle_planks", None, None, None, 0.0, 1.0),
    "oak_log": ("oak_log_top", "oak_log", "oak_log_top", None, None, None, 0.0, 1.0),
    "spruce_log": ("spruce_log_top", "spruce_log", "spruce_log_top", None, None, None, 0.0, 1.0),
    "birch_log": ("birch_log_top", "birch_log", "birch_log_top", None, None, None, 0.0, 1.0),
    "dark_oak_log": ("dark_oak_log_top", "dark_oak_log", "dark_oak_log_top", None, None, None, 0.0, 1.0),
    "acacia_log": ("acacia_log_top", "acacia_log", "acacia_log_top", None, None, None, 0.0, 1.0),
    "stripped_oak_log": ("stripped_oak_log_top", "stripped_oak_log", "stripped_oak_log_top", None, None, None, 0.0, 1.0),
    "oak_leaves": ("oak_leaves", "oak_leaves", "oak_leaves", None, (0.36, 0.65, 0.24), (0.36, 0.65, 0.24), 0.0, 1.0),
    "spruce_leaves": ("spruce_leaves", "spruce_leaves", "spruce_leaves", None, (0.28, 0.48, 0.28), (0.28, 0.48, 0.28), 0.0, 1.0),
    "birch_leaves": ("birch_leaves", "birch_leaves", "birch_leaves", None, (0.45, 0.68, 0.30), (0.45, 0.68, 0.30), 0.0, 1.0),
    "hay_block": ("hay_block_top", "hay_block_side", "hay_block_top", None, None, None, 0.0, 1.0),
    "bookshelf": ("oak_planks", "bookshelf", "oak_planks", None, None, None, 0.0, 1.0),
    "bricks": ("bricks", "bricks", "bricks", None, None, None, 0.0, 1.0),
    "glass": ("glass", "glass", "glass", None, None, None, 0.0, 0.35),
    "snow_block": ("snow", "snow", "snow", None, None, None, 0.0, 1.0),
    "ice": ("ice", "ice", "ice", None, None, None, 0.0, 0.78),
    "packed_ice": ("packed_ice", "packed_ice", "packed_ice", None, None, None, 0.0, 1.0),
    "coal_ore": ("coal_ore", "coal_ore", "coal_ore", None, None, None, 0.0, 1.0),
    "iron_ore": ("iron_ore", "iron_ore", "iron_ore", None, None, None, 0.0, 1.0),
    "gold_ore": ("gold_ore", "gold_ore", "gold_ore", None, None, None, 0.0, 1.0),
    "diamond_ore": ("diamond_ore", "diamond_ore", "diamond_ore", None, None, None, 0.0, 1.0),
    "copper_ore": ("copper_ore", "copper_ore", "copper_ore", None, None, None, 0.0, 1.0),
    "netherrack": ("netherrack", "netherrack", "netherrack", None, None, None, 0.0, 1.0),
    "nether_bricks": ("nether_bricks", "nether_bricks", "nether_bricks", None, None, None, 0.0, 1.0),
    "blackstone": ("blackstone_top", "blackstone", "blackstone_top", None, None, None, 0.0, 1.0),
    "polished_blackstone_bricks": ("polished_blackstone_bricks", "polished_blackstone_bricks", "polished_blackstone_bricks", None, None, None, 0.0, 1.0),
    "basalt": ("basalt_top", "basalt_side", "basalt_top", None, None, None, 0.0, 1.0),
    "soul_sand": ("soul_sand", "soul_sand", "soul_sand", None, None, None, 0.0, 1.0),
    "soul_soil": ("soul_soil", "soul_soil", "soul_soil", None, None, None, 0.0, 1.0),
    "obsidian": ("obsidian", "obsidian", "obsidian", None, None, None, 0.0, 1.0),
    "crying_obsidian": ("crying_obsidian", "crying_obsidian", "crying_obsidian", None, None, None, 0.15, 1.0),
    "glowstone": ("glowstone", "glowstone", "glowstone", None, None, None, 0.60, 1.0),
    "shroomlight": ("shroomlight", "shroomlight", "shroomlight", None, None, None, 0.55, 1.0),
    "magma_block": ("magma", "magma", "magma", None, None, None, 0.45, 1.0),
    "warped_nylium": ("warped_nylium", "warped_nylium_side", "netherrack", None, None, None, 0.0, 1.0),
    "crimson_nylium": ("crimson_nylium", "crimson_nylium_side", "netherrack", None, None, None, 0.0, 1.0),
    "warped_stem": ("warped_stem_top", "warped_stem", "warped_stem_top", None, None, None, 0.0, 1.0),
    "warped_wart_block": ("warped_wart_block", "warped_wart_block", "warped_wart_block", None, None, None, 0.0, 1.0),
    "lava": ("lava_still", "lava_still", "lava_still", None, None, None, 0.85, 1.0),
    "water": ("water_still", "water_still", "water_still", None, (0.20, 0.48, 0.92), (0.20, 0.48, 0.92), 0.0, 0.65),
    "oak_door": ("oak_planks", "oak_door_top", "oak_planks", None, None, None, 0.0, 1.0),
    "spruce_door": ("spruce_planks", "spruce_door_top", "spruce_planks", None, None, None, 0.0, 1.0),
    "iron_door": ("iron_block", "iron_door_top", "iron_block", None, None, None, 0.0, 1.0),
    "furnace": ("furnace_top", "furnace_side", "furnace_top", "furnace_front", None, None, 0.0, 1.0),
    "furnace_top": ("furnace_top", "furnace_top", "furnace_top", None, None, None, 0.0, 1.0),
    "furnace_side": ("furnace_top", "furnace_side", "furnace_top", None, None, None, 0.0, 1.0),
    "crafting_table": ("crafting_table_top", "crafting_table_side", "oak_planks", "crafting_table_front", None, None, 0.0, 1.0),
    "chest": ("oak_planks", "oak_planks", "oak_planks", None, (0.85, 0.65, 0.34), (0.80, 0.58, 0.28), 0.0, 1.0),
    "ladder": ("ladder", "ladder", "ladder", None, None, None, 0.0, 1.0),
    "white_wool": ("white_wool", "white_wool", "white_wool", None, None, None, 0.0, 1.0),
    "yellow_wool": ("yellow_wool", "yellow_wool", "yellow_wool", None, None, None, 0.0, 1.0),
    "red_wool": ("red_wool", "red_wool", "red_wool", None, None, None, 0.0, 1.0),
    "blue_wool": ("blue_wool", "blue_wool", "blue_wool", None, None, None, 0.0, 1.0),
    "green_wool": ("green_wool", "green_wool", "green_wool", None, None, None, 0.0, 1.0),
    "iron_block": ("iron_block", "iron_block", "iron_block", None, None, None, 0.0, 1.0),
    "gold_block": ("gold_block", "gold_block", "gold_block", None, None, None, 0.0, 1.0),
}


def canonical_tex_key(block_name: str) -> str:
    bn = block_name.replace("minecraft:", "").strip()
    if bn in BLOCK_CUBE_MAP:
        return bn
    for wood in ("oak", "spruce", "birch", "dark_oak", "acacia", "jungle"):
        if bn.startswith(wood + "_"):
            if "door" in bn:
                return f"{wood}_door" if f"{wood}_door" in BLOCK_CUBE_MAP else "oak_door"
            if "log" in bn or "wood" in bn:
                return f"{wood}_log" if f"{wood}_log" in BLOCK_CUBE_MAP else "oak_log"
            if "leaves" in bn:
                return f"{wood}_leaves" if f"{wood}_leaves" in BLOCK_CUBE_MAP else "oak_leaves"
            return f"{wood}_planks"
    if "nether_brick" in bn: return "nether_bricks"
    if "blackstone" in bn: return "polished_blackstone_bricks" if "brick" in bn else "blackstone"
    if "sandstone" in bn: return "sandstone"
    if "stone_brick" in bn: return "stone_bricks"
    if "cobble" in bn: return "cobblestone"
    if "deepslate" in bn: return "deepslate"
    if "smooth_stone" in bn: return "smooth_stone"
    if "stone" in bn: return "stone"
    if "brick" in bn: return "bricks"
    if "sand" in bn: return "sand"
    if "dirt" in bn or "mud" in bn: return "dirt"
    if "grass" in bn: return "grass_block"
    if "lava" in bn: return "lava"
    if "water" in bn: return "water"
    if "ice" in bn: return "packed_ice"
    if "snow" in bn: return "snow_block"
    if "chest" in bn or "barrel" in bn: return "chest"
    if "furnace" in bn or "smoker" in bn: return "furnace"
    if "crafting" in bn: return "crafting_table"
    if "glass" in bn: return "glass"
    if "wool" in bn or "carpet" in bn or "bed" in bn:
        for c in ("white", "yellow", "red", "blue", "green"):
            if c in bn:
                return f"{c}_wool"
        return "white_wool"
    if "terracotta" in bn: return "terracotta"
    if "iron" in bn: return "iron_block"
    if "gold" in bn: return "gold_block"
    if "ore" in bn: return "iron_ore"
    if "nether" in bn or "crimson" in bn: return "netherrack"
    if "warped" in bn: return "warped_nylium"
    if "leaves" in bn: return "oak_leaves"
    if "planks" in bn or "fence" in bn or "gate" in bn or "sign" in bn: return "oak_planks"
    return "stone"


def _load_face_png(zf: zipfile.ZipFile, names: set[str], base: str, tint, size: int = 64) -> Image.Image:
    entry = f"assets/minecraft/textures/block/{base}.png"
    if entry not in names:
        entry = "assets/minecraft/textures/block/stone.png"
    im = Image.open(io.BytesIO(zf.read(entry))).convert("RGBA")
    w, h = im.size
    if h > w:
        im = im.crop((0, 0, w, w))
    # Special case: grass_block_side has an overlay png (`grass_block_side_overlay.png`) tinted green!
    if base == "grass_block_side" and "assets/minecraft/textures/block/grass_block_side_overlay.png" in names:
        ov = Image.open(io.BytesIO(zf.read("assets/minecraft/textures/block/grass_block_side_overlay.png"))).convert("RGBA")
        arr = np.asarray(ov, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * 0.50, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 0.78, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 0.32, 0, 255)
        ov_t = Image.fromarray(arr.astype(np.uint8), "RGBA")
        im.alpha_composite(ov_t)
    elif tint is not None:
        arr = np.asarray(im, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * tint[0], 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * tint[1], 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * tint[2], 0, 255)
        im = Image.fromarray(arr.astype(np.uint8), "RGBA")
    bg = Image.new("RGBA", im.size, (38, 42, 48, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB").resize((size, size), Image.Resampling.NEAREST)


def extract_mc_cube_textures(
    keys: set[str] | list[str] | None = None,
    jar_path: Path = DEFAULT_JAR,
    cache_dir: Path = DEFAULT_CACHE,
    size: int = 64,
) -> dict[str, dict[str, Path]]:
    """Extract & cache per-face PNGs (top, side, bottom, front) for crisp 6-face MuJoCo CUBE textures."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    want = list(BLOCK_CUBE_MAP.keys()) if keys is None else sorted(set(keys))
    out: dict[str, dict[str, Path]] = {}
    need_jar = any(not (cache_dir / f"{k}_top.png").exists() for k in want)
    zf = zipfile.ZipFile(jar_path, "r") if (need_jar and jar_path.exists()) else None
    names = set(zf.namelist()) if zf is not None else set()
    try:
        for k in want:
            top_b, side_b, bot_b, front_b, top_t, side_t, _, _ = BLOCK_CUBE_MAP.get(
                k, ("stone", "stone", "stone", None, None, None, 0.0, 1.0)
            )
            paths = {}
            for role, base, tint in [
                ("top", top_b, top_t),
                ("side", side_b, side_t),
                ("bottom", bot_b, side_t),
                ("front", front_b or side_b, side_t),
            ]:
                dst = cache_dir / f"{k}_{role}.png"
                if not dst.exists() and zf is not None:
                    _load_face_png(zf, names, base, tint, size=size).save(dst)
                if dst.exists():
                    paths[role] = dst
            if len(paths) == 4:
                out[k] = paths
    finally:
        if zf is not None:
            zf.close()
    return out


def register_mc_materials(
    spec: mujoco.MjSpec,
    tex_keys: set[str] | list[str],
    jar_path: Path = DEFAULT_JAR,
    cache_dir: Path = DEFAULT_CACHE,
) -> set[str]:
    """Register crisp 6-face MuJoCo CUBE textures (`mjTEXTURE_CUBE`) + materials (`mcmat_<key>`) on MjSpec."""
    faces = extract_mc_cube_textures(tex_keys, jar_path=jar_path, cache_dir=cache_dir)
    registered: set[str] = set()
    for k, fp in faces.items():
        _, _, _, _, _, _, emission, alpha = BLOCK_CUBE_MAP.get(
            k, ("stone", "stone", "stone", None, None, None, 0.0, 1.0)
        )
        tname = f"mctex_{k}"
        mname = f"mcmat_{k}"
        tex = spec.add_texture(name=tname, type=mujoco.mjtTexture.mjTEXTURE_CUBE)
        # MuJoCo CUBE mapping: up=+z (top), down=-z (bottom), right=+x (front), left=-x, front=+y, back=-y
        # MuJoCo cubefiles order: [right(+x), left(-x), up(+z), down(-z), front(+y), back(-y)]
        tex.cubefiles = [str(fp["front"]), str(fp["side"]), str(fp["top"]), str(fp["bottom"]), str(fp["side"]), str(fp["side"])]
        mat = spec.add_material(name=mname)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tname
        mat.texuniform = True
        mat.texrepeat = [1.365, 1.365]  # 1 Minecraft block = 0.7323 m -> 1/0.7323 = 1.365 repeats/m
        mat.rgba = [1.0, 1.0, 1.0, float(alpha)]
        mat.specular = 0.05
        mat.shininess = 0.08
        mat.emission = float(emission)
        registered.add(k)
    return registered


def register_mc_face_materials(
    spec: mujoco.MjSpec,
    tex_keys: set[str] | list[str],
    jar_path: Path = DEFAULT_JAR,
    cache_dir: Path = DEFAULT_CACHE,
) -> dict[tuple[str, str], str]:
    """Register crisp 2D per-face PNG materials `(tex_key, role) -> mat_name` for exact [0,1] UV-mapped chunk meshes."""
    faces = extract_mc_cube_textures(tex_keys, jar_path=jar_path, cache_dir=cache_dir)
    out: dict[tuple[str, str], str] = {}
    for k, fp in faces.items():
        _, _, _, _, _, _, emission, alpha = BLOCK_CUBE_MAP.get(
            k, ("stone", "stone", "stone", None, None, None, 0.0, 1.0)
        )
        for role in ("top", "side", "bottom", "front"):
            png = fp[role]
            tname = f"mcf_{k}_{role}"
            mname = f"mcfm_{k}_{role}"
            spec.add_texture(name=tname, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(png))
            mat = spec.add_material(name=mname)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tname
            mat.texuniform = False
            mat.rgba = [1.0, 1.0, 1.0, float(alpha)]
            mat.specular = 0.04
            mat.shininess = 0.06
            mat.emission = float(emission)
            out[(k, role)] = mname
    return out
