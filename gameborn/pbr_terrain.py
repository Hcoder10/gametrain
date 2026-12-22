"""Synchronized Photorealistic Cross-Block-Diffused LabPBR 1.3 + Continuous MuJoCo Sim2Real Terrain.

Core Sim2Real Breakthrough:
  Instead of repeating an identical flat block texture on every cube (which looks like a block game and
  creates artificial grid seams in physics), we synthesize continuous toroidal 4x4-block macro-world PBR
  sheets (512x512 -> 16 edge-matched 128x128 variants per material) with:
    - Multi-octave domain-warped fBm (organic macro weathering, soil moisture, grass/moss/clover bleed)
    - Multi-scale Worley/Voronoi pebbles, fractured cobbles, stone-brick mortar, and wood-grain knots
    - Wind-sculpted aeolian sand ripples, mineral speckles, and cross-block organic color diffusion
    - Full LabPBR 1.3 compliance:
        * diffuse (.png): physically-shaded high-res albedo with crevice AO & organic cross-block drift
        * normal  (_n.png): R,G = Scharr tangent-space normal, B = multi-radius AO, A = POM height (1..255)
        * specular(_s.png): R = perceptual smoothness, G = dielectric F0, B = porosity/SSS, A = emissive(0)
    - BOTH vanilla Minecraft randomized blockstate variants (16 tiles x 4 rotations = 64 looks/block)
      AND OptiFine/Continuity `ctm` 4x4 `method=repeat` connected tiles for true seamless world diffusion!
    - Synchronized Continuous World-Space Diffused MuJoCo physics (`apply_pbr_to_boxes`) where adjacent
      blocks of different materials smoothly diffuse their micro-height, surface tilt, friction, contact
      compliance (`solref`), and visual albedo+AO across block boundaries!
"""
from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spec import Box


@dataclass(frozen=True)
class PBRMaterial:
    name: str
    pattern: str                     # ripples, pebbles, clods, grass, cobble, bricks, planks, snow, ice, slate, sandstone, volcanic
    amp_m: float                     # realistic physical height relief in metres (e.g. 0.010..0.026 m)
    friction: tuple[float, float]    # (min, max) Coulomb sliding friction
    solref: tuple[float, float]      # MuJoCo (timeconst, dampratio): yielding sand/mud/snow vs stiff stone/wood
    roughness: tuple[float, float]   # PBR roughness (0=mirror, 1=matte)
    f0_byte: int                     # LabPBR 1.3 specular G channel (dielectric F0 0..229)
    porosity_sss: int                # LabPBR 1.3 specular B channel: 0..64 porosity, 65..255 SSS
    rgb_low: tuple[int, int, int]    # crevice / damp / deep shadow albedo
    rgb_mid: tuple[int, int, int]    # mid-tone organic base albedo
    rgb_high: tuple[int, int, int]   # sunlit crest / dry grain albedo
    rgb_accent: tuple[int, int, int] # organic cross-diffused accent (moss, clover, shell, clay, quartz, lichen)
    accent_frac: float               # how strongly accent diffuses across 4x4 macro patches
    mc_textures: tuple[str, ...]     # Minecraft block texture names (without .png)
    mc_blocks: tuple[str, ...]       # Minecraft blockstate IDs for randomized multi-variant JSON
    rotate_variants: bool = True     # True for isotropic terrain (4 rotations x 16 tiles = 64 variants!)


PBR_MATERIALS: dict[str, PBRMaterial] = {
    "sand": PBRMaterial(
        name="sand", pattern="ripples", amp_m=0.018, friction=(0.56, 0.80), solref=(0.036, 1.35),
        roughness=(0.76, 0.94), f0_byte=16, porosity_sss=54,
        rgb_low=(168, 143, 98), rgb_mid=(210, 188, 138), rgb_high=(236, 220, 174), rgb_accent=(188, 162, 118),
        accent_frac=0.22, mc_textures=("sand",), mc_blocks=("sand",), rotate_variants=True,
    ),
    "red_sand": PBRMaterial(
        name="red_sand", pattern="ripples", amp_m=0.018, friction=(0.56, 0.80), solref=(0.036, 1.35),
        roughness=(0.76, 0.94), f0_byte=16, porosity_sss=52,
        rgb_low=(146, 68, 36), rgb_mid=(192, 98, 52), rgb_high=(222, 132, 78), rgb_accent=(168, 82, 46),
        accent_frac=0.26, mc_textures=("red_sand",), mc_blocks=("red_sand",), rotate_variants=True,
    ),
    "gravel": PBRMaterial(
        name="gravel", pattern="pebbles", amp_m=0.026, friction=(0.64, 0.96), solref=(0.022, 1.12),
        roughness=(0.68, 0.92), f0_byte=14, porosity_sss=44,
        rgb_low=(64, 62, 58), rgb_mid=(118, 114, 108), rgb_high=(168, 162, 152), rgb_accent=(146, 128, 102),
        accent_frac=0.35, mc_textures=("gravel",), mc_blocks=("gravel",), rotate_variants=True,
    ),
    "dirt": PBRMaterial(
        name="dirt", pattern="clods", amp_m=0.022, friction=(0.76, 1.06), solref=(0.028, 1.22),
        roughness=(0.82, 0.97), f0_byte=10, porosity_sss=58,
        rgb_low=(62, 43, 28), rgb_mid=(104, 74, 48), rgb_high=(136, 102, 68), rgb_accent=(84, 92, 52),
        accent_frac=0.24, mc_textures=("dirt", "coarse_dirt", "rooted_dirt"),
        mc_blocks=("dirt", "coarse_dirt", "rooted_dirt"), rotate_variants=True,
    ),
    "grass_block": PBRMaterial(
        name="grass_block", pattern="grass", amp_m=0.020, friction=(0.78, 1.08), solref=(0.030, 1.24),
        roughness=(0.74, 0.93), f0_byte=11, porosity_sss=108,
        rgb_low=(48, 72, 30), rgb_mid=(84, 118, 46), rgb_high=(128, 156, 68), rgb_accent=(106, 82, 50),
        accent_frac=0.28, mc_textures=("grass_block_top", "moss_block"),
        mc_blocks=("grass_block", "moss_block"), rotate_variants=True,
    ),
    "mud": PBRMaterial(
        name="mud", pattern="clods", amp_m=0.024, friction=(0.38, 0.62), solref=(0.044, 1.48),
        roughness=(0.24, 0.62), f0_byte=22, porosity_sss=64,
        rgb_low=(36, 30, 26), rgb_mid=(58, 49, 44), rgb_high=(82, 71, 62), rgb_accent=(48, 56, 38),
        accent_frac=0.18, mc_textures=("mud", "packed_mud"), mc_blocks=("mud", "packed_mud"), rotate_variants=True,
    ),
    "stone": PBRMaterial(
        name="stone", pattern="slate", amp_m=0.018, friction=(0.86, 1.15), solref=(0.010, 1.0),
        roughness=(0.60, 0.88), f0_byte=14, porosity_sss=26,
        rgb_low=(76, 78, 80), rgb_mid=(124, 126, 128), rgb_high=(164, 166, 168), rgb_accent=(106, 102, 92),
        accent_frac=0.24, mc_textures=("stone", "andesite", "diorite", "granite"),
        mc_blocks=("stone", "andesite"), rotate_variants=True,
    ),
    "cobblestone": PBRMaterial(
        name="cobblestone", pattern="cobble", amp_m=0.024, friction=(0.86, 1.18), solref=(0.011, 1.0),
        roughness=(0.58, 0.88), f0_byte=14, porosity_sss=32,
        rgb_low=(56, 56, 54), rgb_mid=(112, 112, 108), rgb_high=(164, 162, 156), rgb_accent=(76, 98, 56),
        accent_frac=0.25, mc_textures=("cobblestone", "mossy_cobblestone"),
        mc_blocks=("cobblestone", "mossy_cobblestone"), rotate_variants=True,
    ),
    "stone_bricks": PBRMaterial(
        name="stone_bricks", pattern="bricks", amp_m=0.018, friction=(0.88, 1.15), solref=(0.010, 1.0),
        roughness=(0.56, 0.84), f0_byte=14, porosity_sss=26,
        rgb_low=(60, 62, 60), rgb_mid=(118, 120, 116), rgb_high=(162, 164, 158), rgb_accent=(82, 98, 62),
        accent_frac=0.20, mc_textures=("stone_bricks", "cracked_stone_bricks", "mossy_stone_bricks"),
        mc_blocks=("stone_bricks", "cracked_stone_bricks", "mossy_stone_bricks"), rotate_variants=False,
    ),
    "sandstone": PBRMaterial(
        name="sandstone", pattern="sandstone", amp_m=0.016, friction=(0.82, 1.10), solref=(0.012, 1.0),
        roughness=(0.72, 0.92), f0_byte=14, porosity_sss=40,
        rgb_low=(154, 132, 92), rgb_mid=(202, 180, 132), rgb_high=(232, 214, 168), rgb_accent=(176, 146, 100),
        accent_frac=0.22, mc_textures=("sandstone", "sandstone_top", "smooth_sandstone", "cut_sandstone"),
        mc_blocks=("sandstone", "smooth_sandstone", "cut_sandstone"), rotate_variants=False,
    ),
    "deepslate": PBRMaterial(
        name="deepslate", pattern="slate", amp_m=0.022, friction=(0.85, 1.15), solref=(0.010, 1.0),
        roughness=(0.48, 0.80), f0_byte=16, porosity_sss=20,
        rgb_low=(34, 36, 42), rgb_mid=(66, 70, 78), rgb_high=(106, 110, 120), rgb_accent=(84, 88, 96),
        accent_frac=0.18, mc_textures=("deepslate", "deepslate_top", "cobbled_deepslate"),
        mc_blocks=("deepslate", "cobbled_deepslate"), rotate_variants=True,
    ),
    "oak_planks": PBRMaterial(
        name="oak_planks", pattern="planks", amp_m=0.012, friction=(0.76, 1.02), solref=(0.015, 1.05),
        roughness=(0.56, 0.82), f0_byte=12, porosity_sss=36,
        rgb_low=(94, 66, 36), rgb_mid=(146, 108, 64), rgb_high=(186, 146, 94), rgb_accent=(122, 86, 48),
        accent_frac=0.20, mc_textures=("oak_planks",), mc_blocks=("oak_planks",), rotate_variants=False,
    ),
    "spruce_planks": PBRMaterial(
        name="spruce_planks", pattern="planks", amp_m=0.012, friction=(0.76, 1.02), solref=(0.015, 1.05),
        roughness=(0.54, 0.80), f0_byte=12, porosity_sss=36,
        rgb_low=(58, 38, 22), rgb_mid=(96, 66, 38), rgb_high=(128, 92, 56), rgb_accent=(76, 52, 28),
        accent_frac=0.22, mc_textures=("spruce_planks",), mc_blocks=("spruce_planks",), rotate_variants=False,
    ),
    "birch_planks": PBRMaterial(
        name="birch_planks", pattern="planks", amp_m=0.012, friction=(0.76, 1.02), solref=(0.015, 1.05),
        roughness=(0.56, 0.80), f0_byte=12, porosity_sss=34,
        rgb_low=(154, 134, 96), rgb_mid=(198, 178, 136), rgb_high=(226, 208, 168), rgb_accent=(176, 152, 112),
        accent_frac=0.18, mc_textures=("birch_planks",), mc_blocks=("birch_planks",), rotate_variants=False,
    ),
    "oak_log": PBRMaterial(
        name="oak_log", pattern="bark", amp_m=0.022, friction=(0.82, 1.12), solref=(0.016, 1.06),
        roughness=(0.76, 0.96), f0_byte=10, porosity_sss=48,
        rgb_low=(42, 32, 22), rgb_mid=(82, 64, 44), rgb_high=(118, 94, 66), rgb_accent=(68, 80, 44),
        accent_frac=0.24, mc_textures=("oak_log", "spruce_log"), mc_blocks=(), rotate_variants=False,
    ),
    "snow": PBRMaterial(
        name="snow", pattern="snow", amp_m=0.020, friction=(0.30, 0.56), solref=(0.042, 1.42),
        roughness=(0.52, 0.82), f0_byte=18, porosity_sss=165,
        rgb_low=(192, 206, 224), rgb_mid=(230, 238, 246), rgb_high=(250, 252, 255), rgb_accent=(208, 220, 236),
        accent_frac=0.18, mc_textures=("snow",), mc_blocks=("snow_block",), rotate_variants=True,
    ),
    "ice": PBRMaterial(
        name="ice", pattern="ice", amp_m=0.008, friction=(0.08, 0.22), solref=(0.010, 1.0),
        roughness=(0.08, 0.30), f0_byte=28, porosity_sss=140,
        rgb_low=(112, 158, 208), rgb_mid=(156, 198, 236), rgb_high=(212, 236, 252), rgb_accent=(188, 222, 246),
        accent_frac=0.22, mc_textures=("ice", "packed_ice", "blue_ice"),
        mc_blocks=("ice", "packed_ice", "blue_ice"), rotate_variants=True,
    ),
    "netherrack": PBRMaterial(
        name="netherrack", pattern="volcanic", amp_m=0.024, friction=(0.82, 1.12), solref=(0.014, 1.02),
        roughness=(0.74, 0.94), f0_byte=14, porosity_sss=46,
        rgb_low=(58, 22, 22), rgb_mid=(106, 44, 42), rgb_high=(148, 72, 64), rgb_accent=(82, 34, 28),
        accent_frac=0.24, mc_textures=("netherrack", "crimson_nylium"),
        mc_blocks=("netherrack",), rotate_variants=True,
    ),
}


def material_for_block(block_name: str) -> PBRMaterial:
    bn = block_name.lower()
    if "red_sand" in bn:
        return PBR_MATERIALS["red_sand"]
    if "sandstone" in bn:
        return PBR_MATERIALS["sandstone"]
    if "sand" in bn:
        return PBR_MATERIALS["sand"]
    if "gravel" in bn:
        return PBR_MATERIALS["gravel"]
    if "mud" in bn or "clay" in bn:
        return PBR_MATERIALS["mud"]
    if "grass" in bn or "moss" in bn or "podzol" in bn:
        return PBR_MATERIALS["grass_block"]
    if "dirt" in bn or "farmland" in bn or "path" in bn:
        return PBR_MATERIALS["dirt"]
    if "brick" in bn:
        return PBR_MATERIALS["stone_bricks"]
    if "deepslate" in bn or "basalt" in bn or "blackstone" in bn:
        return PBR_MATERIALS["deepslate"]
    if "log" in bn or "bark" in bn:
        return PBR_MATERIALS["oak_log"]
    if "spruce" in bn:
        return PBR_MATERIALS["spruce_planks"]
    if "birch" in bn:
        return PBR_MATERIALS["birch_planks"]
    if "plank" in bn or "wood" in bn or "oak" in bn:
        return PBR_MATERIALS["oak_planks"]
    if "snow" in bn:
        return PBR_MATERIALS["snow"]
    if "ice" in bn:
        return PBR_MATERIALS["ice"]
    if "nether" in bn or "magma" in bn:
        return PBR_MATERIALS["netherrack"]
    if "cobble" in bn:
        return PBR_MATERIALS["cobblestone"]
    return PBR_MATERIALS["stone"]


# ---------------------------------------------------------------------------
# Fast Toroidal (Seamless) Photorealistic Procedural Noise Primitives
# ---------------------------------------------------------------------------

def _tile_noise(res: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth quintic-interpolated periodic value noise on a [res x res] torus."""
    freq = max(2, int(freq))
    g = rng.random((freq, freq), dtype=np.float32)
    u = (np.arange(res, dtype=np.float32) / res) * freq
    i0 = np.floor(u).astype(np.int32) % freq
    i1 = (i0 + 1) % freq
    f = u - np.floor(u)
    t = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    a = g[np.ix_(i0, i0)]
    b = g[np.ix_(i0, i1)]
    c = g[np.ix_(i1, i0)]
    d = g[np.ix_(i1, i1)]
    return ((a * (1.0 - t)[None, :] + b * t[None, :]) * (1.0 - t)[:, None]
            + (c * (1.0 - t)[None, :] + d * t[None, :]) * t[:, None])


def _fbm(res: int, octaves: tuple[tuple[int, float], ...], rng: np.random.Generator) -> np.ndarray:
    out = np.zeros((res, res), dtype=np.float32)
    wsum = 0.0
    for freq, amp in octaves:
        out += amp * _tile_noise(res, freq, rng)
        wsum += amp
    return out / max(wsum, 1e-6)


def _warp_field(arr: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Domain-warp a periodic 2D array smoothly (bilinear toroidal wrap)."""
    res = arr.shape[0]
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32)
    wx = (xx + dx) % res
    wy = (yy + dy) % res
    x0 = np.floor(wx).astype(np.int32) % res
    y0 = np.floor(wy).astype(np.int32) % res
    x1 = (x0 + 1) % res
    y1 = (y0 + 1) % res
    fx = wx - np.floor(wx)
    fy = wy - np.floor(wy)
    return ((arr[y0, x0] * (1.0 - fx) + arr[y0, x1] * fx) * (1.0 - fy)
            + (arr[y1, x0] * (1.0 - fx) + arr[y1, x1] * fx) * fy)


def _worley(res: int, grid: int, rng: np.random.Generator, jitter: float = 0.82) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized toroidal Worley/Voronoi cellular noise: returns (F1, F2-F1 edge distance, cell_id [0..1])."""
    grid = max(2, int(grid))
    pts_y = (np.arange(grid)[:, None] + 0.5 + (rng.random((grid, grid)) - 0.5) * jitter).astype(np.float32)
    pts_x = (np.arange(grid)[None, :] + 0.5 + (rng.random((grid, grid)) - 0.5) * jitter).astype(np.float32)
    cell_val = rng.random((grid, grid), dtype=np.float32)

    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) * (grid / float(res))
    gy = np.floor(yy).astype(np.int32) % grid
    gx = np.floor(xx).astype(np.int32) % grid

    f1 = np.full((res, res), 1e6, dtype=np.float32)
    f2 = np.full((res, res), 1e6, dtype=np.float32)
    cid = np.zeros((res, res), dtype=np.float32)

    for dy in (-1, 0, 1):
        ny = (gy + dy) % grid
        for dx in (-1, 0, 1):
            nx = (gx + dx) % grid
            ddx = pts_x[ny, nx] - xx
            ddx = ddx - grid * np.round(ddx / grid)
            ddy = pts_y[ny, nx] - yy
            ddy = ddy - grid * np.round(ddy / grid)
            d = np.sqrt(ddx * ddx + ddy * ddy)
            better1 = d < f1
            better2 = (~better1) & (d < f2)
            f2 = np.where(better1, f1, np.where(better2, d, f2))
            f1 = np.where(better1, d, f1)
            cid = np.where(better1, cell_val[ny, nx], cid)
    return f1, (f2 - f1), cid


def _box_blur_periodic(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast periodic separable box blur via roll-sum (for true multi-scale LabPBR Ambient Occlusion)."""
    if radius <= 0:
        return arr
    out = arr.copy()
    acc = np.zeros_like(out)
    for k in range(-radius, radius + 1):
        acc += np.roll(out, k, axis=1)
    out = acc / (2 * radius + 1)
    acc.fill(0.0)
    for k in range(-radius, radius + 1):
        acc += np.roll(out, k, axis=0)
    return acc / (2 * radius + 1)


def _norm01(a: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    lo = float(np.percentile(a, lo_pct))
    hi = float(np.percentile(a, hi_pct))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def generate_heightfield(mat: PBRMaterial, res: int = 128, seed: int = 0, macro_tiles: int = 1) -> np.ndarray:
    """Generate a physically-structured toroidal heightfield in [0, 1] for `mat`.
    When `macro_tiles > 1` (e.g. 4 for a 4x4 seamless macro-atlas), fine structure scales with `macro_tiles`
    while low-frequency macro variation spans the ENTIRE multi-block sheet so blocks diffuse organically!"""
    rng = np.random.default_rng(seed)
    t = max(1, int(macro_tiles))
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)

    macro = _fbm(res, ((max(2, t), 0.55), (max(3, 2 * t), 0.30), (max(4, 3 * t), 0.15)), rng)
    fine = _fbm(res, ((8 * t, 0.45), (16 * t, 0.35), (32 * t, 0.20)), rng)
    wx = (_fbm(res, ((2 * t, 0.6), (5 * t, 0.4)), rng) - 0.5) * (res * 0.045 / t)
    wy = (_fbm(res, ((2 * t, 0.6), (5 * t, 0.4)), rng) - 0.5) * (res * 0.045 / t)

    if mat.pattern == "ripples":
        # Asymmetric wind-sculpted sand dunes flowing continuously across 4x4 blocks + quartz micro-grains
        phase = 2.0 * math.pi * (4 * t * xx + 1.0 * t * yy) + 2.6 * _fbm(res, ((2 * t, 0.65), (4 * t, 0.35)), rng)
        ripple = 0.55 * np.sin(phase) + 0.18 * np.sin(2.0 * phase - 0.6)
        grains = rng.normal(0.0, 0.055, (res, res)).astype(np.float32)
        h = 0.44 * (0.5 + 0.5 * ripple) + 0.32 * macro + 0.18 * fine + grains
    elif mat.pattern == "pebbles":
        # Multi-scale overlapping river/quarry pebbles in sandy matrix
        f1_big, _, c_big = _worley(res, 5 * t, rng, jitter=0.88)
        f1_med, _, c_med = _worley(res, 11 * t, rng, jitter=0.90)
        p_big = np.clip(1.0 - 1.35 * f1_big, 0.0, 1.0) ** 0.55 * (0.72 + 0.28 * c_big)
        p_med = np.clip(1.0 - 1.30 * f1_med, 0.0, 1.0) ** 0.55 * (0.68 + 0.32 * c_med)
        p_big = _warp_field(p_big, wx * 0.4, wy * 0.4)
        h = np.maximum(p_big * 0.92, p_med * 0.68) * 0.72 + 0.16 * macro + 0.12 * fine
    elif mat.pattern == "clods":
        # Real crumbly organic soil/mud: multi-scale domain-warped fBm + fine root/grit crumbles (NO Voronoi grid!)
        w_soil_x = (_fbm(res, ((3 * t, 0.6), (8 * t, 0.4)), rng) - 0.5) * (res * 0.08 / t)
        w_soil_y = (_fbm(res, ((3 * t, 0.6), (8 * t, 0.4)), rng) - 0.5) * (res * 0.08 / t)
        humus = _fbm(res, ((4 * t, 0.40), (10 * t, 0.30), (22 * t, 0.18), (44 * t, 0.12)), rng)
        humus = _warp_field(humus, w_soil_x, w_soil_y)
        # Scattered organic soil clumps & tiny pebbles embedded irregularly (not a regular cell grid!)
        clumps = np.clip(_fbm(res, ((12 * t, 0.5), (26 * t, 0.5)), rng) * 1.4 - 0.25, 0.0, 1.0) ** 1.3
        grit = rng.normal(0.0, 0.045, (res, res)).astype(np.float32)
        h = 0.42 * humus + 0.28 * macro + 0.20 * clumps + 0.10 * fine + grit
    elif mat.pattern == "grass":
        # Real meadow turf: uneven earthy sub-soil + directional tufted grass blades + clover patches
        soil = 0.46 * macro + 0.24 * fine
        blade_dir = _fbm(res, ((16 * t, 0.35), (32 * t, 0.40), (56 * t, 0.25)), rng)
        blade_dir = _warp_field(blade_dir, wx * 1.2, wy * 2.0)
        tufts = np.clip(_fbm(res, ((8 * t, 0.5), (20 * t, 0.5)), rng) * 1.35 - 0.18, 0.0, 1.0)
        h = 0.40 * soil + 0.38 * blade_dir + 0.22 * tufts
    elif mat.pattern == "cobble":
        # Organic weathered fieldstone / river cobbles: heavily domain-warped rounded stones + gritty mortar bed!
        wcx = (_fbm(res, ((3 * t, 0.55), (7 * t, 0.45)), rng) - 0.5) * (res * 0.11 / t)
        wcy = (_fbm(res, ((3 * t, 0.55), (7 * t, 0.45)), rng) - 0.5) * (res * 0.11 / t)
        f1, ed, cid = _worley(res, 4 * t, rng, jitter=0.92)
        ed_w = _warp_field(ed, wcx, wcy)
        f1_w = _warp_field(f1, wcx, wcy)
        cid_w = _warp_field(cid, wcx, wcy)
        # Rounded pillowy dome top on each stone + natural chipped rock surface + recessed sandy mortar
        dome = np.clip(1.0 - 1.15 * f1_w, 0.0, 1.0) ** 0.42
        edge_bevel = np.clip((ed_w - 0.045) / 0.16, 0.0, 1.0) ** 0.55
        rock_chip = _fbm(res, ((12 * t, 0.5), (28 * t, 0.35), (52 * t, 0.15)), rng)
        stone_h = edge_bevel * (0.48 * dome + 0.26 * cid_w + 0.26 * rock_chip)
        mortar_bed = (1.0 - edge_bevel) * (0.14 + 0.12 * fine)
        h = stone_h * 0.84 + mortar_bed + 0.10 * macro + 0.06 * fine
    elif mat.pattern == "bricks":
        # Staggered weathered stone ashlar masonry with chipped edges & varied stone heights
        rows = 4 * t
        cols = 2 * t
        ry = (yy * rows) % 1.0
        row_id = np.floor(yy * rows).astype(np.int32)
        rx = (xx * cols + 0.5 * (row_id % 2)) % 1.0
        col_id = np.floor(xx * cols + 0.5 * (row_id % 2)).astype(np.int32) % cols
        wob = (_fbm(res, ((8 * t, 0.6), (16 * t, 0.4)), rng) - 0.5) * 0.035
        gy = np.minimum(ry, 1.0 - ry) + wob
        gx = np.minimum(rx, 1.0 - rx) + wob
        groove = np.minimum(np.clip((gy - 0.035) / 0.055, 0.0, 1.0), np.clip((gx - 0.025) / 0.045, 0.0, 1.0))
        block_var = rng.uniform(0.76, 1.0, (rows, cols)).astype(np.float32)
        bh = block_var[row_id % rows, col_id % cols]
        h = groove * (0.68 * bh + 0.24 * fine + 0.12 * macro)
    elif mat.pattern == "sandstone":
        # Stratified desert sedimentary layers + wind-pitted cavities
        strata = _fbm(res, ((3 * t, 0.5), (9 * t, 0.35), (20 * t, 0.15)), rng)
        bands = 0.5 + 0.5 * np.sin(2.0 * math.pi * (3 * t * yy) + 2.2 * strata)
        pits = np.clip(_fbm(res, ((12 * t, 0.6), (26 * t, 0.4)), rng) * 1.4 - 0.2, 0.0, 1.0)
        h = 0.40 * bands + 0.32 * macro + 0.28 * pits
    elif mat.pattern == "planks":
        # Realistic oak planks with subtle plank seams, continuous fiber grain, and plank-to-plank variation
        n_planks = 4 * t
        py = (yy * n_planks) % 1.0
        pid = np.floor(yy * n_planks).astype(np.int32) % n_planks
        seam = np.clip((np.minimum(py, 1.0 - py) - 0.022) / 0.04, 0.0, 1.0)
        grain_n = _fbm(res, ((3 * t, 0.45), (8 * t, 0.35), (20 * t, 0.20)), rng)
        fiber = 0.5 + 0.5 * np.sin(2.0 * math.pi * (12 * t * yy + 1.8 * grain_n))
        plank_h = rng.uniform(0.80, 1.0, n_planks).astype(np.float32)[pid]
        h = seam * (0.58 * plank_h + 0.26 * fiber + 0.16 * fine)
    elif mat.pattern == "snow":
        # Smooth wind-drifted snow sastrugi + fine crystalline micro-relief
        drift = _fbm(res, ((max(2, t), 0.55), (3 * t, 0.30), (6 * t, 0.15)), rng)
        drift = _warp_field(drift, wx * 1.3, wy * 0.7)
        h = 0.68 * drift + 0.22 * macro + 0.10 * fine
    elif mat.pattern == "ice":
        # Smooth glacial ice sheets with subtle organic thermal fractures & frost-dusted ridges (not Voronoi tiles!)
        wix = (_fbm(res, ((2 * t, 0.6), (6 * t, 0.4)), rng) - 0.5) * (res * 0.14 / t)
        wiy = (_fbm(res, ((2 * t, 0.6), (6 * t, 0.4)), rng) - 0.5) * (res * 0.14 / t)
        _, ed, _ = _worley(res, 2 * t, rng, jitter=0.92)
        ed_w = _warp_field(ed, wix, wiy)
        crack = np.clip(ed_w / 0.045, 0.0, 1.0) ** 0.25
        frost = _warp_field(_fbm(res, ((3 * t, 0.5), (9 * t, 0.35), (20 * t, 0.15)), rng), wix * 0.5, wiy * 0.5)
        h = 0.28 * crack + 0.52 * frost + 0.20 * fine
    elif mat.pattern == "bark":
        # Deep vertical oak/spruce tree bark fissures with organic meandering ridges & lichen flecks
        wbx = (_fbm(res, ((3 * t, 0.6), (8 * t, 0.4)), rng) - 0.5) * (res * 0.05 / t)
        wby = (_fbm(res, ((2 * t, 0.6), (6 * t, 0.4)), rng) - 0.5) * (res * 0.09 / t)
        ridges = 0.5 + 0.5 * np.sin(2.0 * math.pi * (9 * t * xx) + 3.2 * _fbm(res, ((3 * t, 0.55), (8 * t, 0.45)), rng))
        ridges = _warp_field(ridges ** 0.75, wbx, wby)
        flakes = _fbm(res, ((10 * t, 0.5), (24 * t, 0.35), (48 * t, 0.15)), rng)
        h = 0.52 * ridges + 0.28 * flakes + 0.20 * macro
    elif mat.pattern == "slate":
        # Layered fractured metamorphic deepslate
        _, ed, _ = _worley(res, 5 * t, rng, jitter=0.86)
        ed_w = _warp_field(ed, wx * 1.1, wy * 0.6)
        layers = 0.5 + 0.5 * np.sin(2.0 * math.pi * (5 * t * yy + 1.5 * macro))
        h = 0.42 * np.clip(ed_w * 3.5, 0.0, 1.0) + 0.34 * layers + 0.24 * fine
    else:  # volcanic / netherrack
        f1, _, _ = _worley(res, 7 * t, rng, jitter=0.9)
        porous = _warp_field(np.clip(1.0 - f1 * 1.25, 0.0, 1.0), wx, wy)
        h = 0.45 * porous + 0.30 * macro + 0.25 * fine

    return _norm01(h, 0.8, 99.2)


def heightfield_to_labpbr(
    mat: PBRMaterial, hf: np.ndarray, seed: int = 0, macro_tiles: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a heightfield [res, res] in [0, 1] into photorealistic LabPBR 1.3 RGBA maps:
      - diffuse:  RGB physically-shaded multi-band albedo with crevice AO & organic cross-block accent diffusion
      - normal:   R=nx, G=ny (Scharr tangent-space), B=multi-radius LabPBR AO, A=POM height (1..255)
      - specular: R=perceptual smoothness (1-rough)^2, G=dielectric F0, B=porosity/SSS, A=emissive(0)
    """
    rng = np.random.default_rng(seed + 101)
    res = hf.shape[0]
    t = max(1, int(macro_tiles))

    # 1) Accurate Scharr periodic gradient for crisp tangent-space normals
    gx = (3.0 * (np.roll(hf, -1, axis=1) - np.roll(hf, 1, axis=1))
          + 10.0 * (np.roll(np.roll(hf, -1, axis=0), -1, axis=1) - np.roll(np.roll(hf, -1, axis=0), 1, axis=1))
          + 3.0 * (np.roll(np.roll(hf, 1, axis=0), -1, axis=1) - np.roll(np.roll(hf, 1, axis=0), 1, axis=1))) / 32.0
    gy = (3.0 * (np.roll(hf, -1, axis=0) - np.roll(hf, 1, axis=0))
          + 10.0 * (np.roll(np.roll(hf, -1, axis=1), -1, axis=0) - np.roll(np.roll(hf, -1, axis=1), 1, axis=0))
          + 3.0 * (np.roll(np.roll(hf, 1, axis=1), -1, axis=0) - np.roll(np.roll(hf, 1, axis=1), 1, axis=0))) / 32.0
    strength = float(np.clip(mat.amp_m * (res / max(t, 1)) * 1.45, 2.2, 10.5))
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(hf)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len

    # 2) Multi-radius LabPBR 1.3 Ambient Occlusion (concavity in crevices!)
    r1 = max(1, res // (64 * t))
    r2 = max(2, res // (24 * t))
    local_avg = 0.55 * _box_blur_periodic(hf, r1) + 0.45 * _box_blur_periodic(hf, r2)
    concavity = np.clip((local_avg - hf) * 3.8, 0.0, 1.0)
    ao = np.clip(1.0 - 0.72 * concavity - 0.18 * (1.0 - hf), 0.18, 1.0)

    # 3) Photorealistic multi-band diffuse albedo with organic cross-block macro diffusion!
    lo = np.array(mat.rgb_low, dtype=np.float32)
    md = np.array(mat.rgb_mid, dtype=np.float32)
    hi = np.array(mat.rgb_high, dtype=np.float32)
    ac = np.array(mat.rgb_accent, dtype=np.float32)

    t_lo = np.clip(hf * 2.0, 0.0, 1.0)[..., None]
    t_hi = np.clip((hf - 0.5) * 2.0, 0.0, 1.0)[..., None]
    base_rgb = np.where(hf[..., None] < 0.5, lo + (md - lo) * t_lo, md + (hi - md) * t_hi)

    macro_drift = _fbm(res, ((max(2, t), 0.55), (max(3, 2 * t), 0.30), (max(5, 4 * t), 0.15)), rng)
    accent_mask = np.clip((macro_drift - (0.55 - 0.35 * mat.accent_frac)) * 3.2, 0.0, 1.0)
    if mat.pattern in ("cobble", "bricks", "slate"):
        accent_mask = np.clip(accent_mask * (0.45 + 1.35 * concavity), 0.0, 0.85)
    elif mat.pattern == "pebbles":
        _, _, cid = _worley(res, 6 * t, rng, jitter=0.88)
        accent_mask = np.clip(cid * 0.85, 0.0, 0.75)
    else:
        accent_mask = np.clip(accent_mask * (0.4 + 0.9 * mat.accent_frac), 0.0, 0.72)

    rgb = base_rgb * (1.0 - accent_mask[..., None]) + ac * accent_mask[..., None]

    # Subtle micro-mineral speckles & organic moisture/warmth drift across blocks
    speckle = rng.normal(0.0, 6.5, (res, res, 1)).astype(np.float32)
    warm_shift = ((_fbm(res, ((max(2, t), 0.7), (max(4, 2 * t), 0.3)), rng) - 0.5) * 14.0)[..., None]
    rgb = rgb + speckle + warm_shift * np.array([1.0, 0.6, -0.4], dtype=np.float32)
    rgb = rgb * (0.76 + 0.24 * ao[..., None])
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    diffuse = np.concatenate([rgb, np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)

    # 4) LabPBR 1.3 Normal Map (_n.png): R=nx, G=ny, B=AO, A=POM height (1..255)
    nmap = np.zeros((res, res, 4), dtype=np.uint8)
    nmap[:, :, 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nmap[:, :, 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    nmap[:, :, 2] = np.clip(ao * 255.0, 1, 255).astype(np.uint8)
    nmap[:, :, 3] = np.clip(1.0 + hf * 254.0, 1, 255).astype(np.uint8)

    # 5) LabPBR 1.3 Specular Map (_s.png): R=smoothness, G=F0, B=porosity/SSS, A=0
    r_lo, r_hi = mat.roughness
    rough = r_lo + (r_hi - r_lo) * np.clip(0.55 * hf + 0.45 * macro_drift, 0.0, 1.0)
    if mat.pattern in ("clods", "cobble", "pebbles"):
        rough = np.clip(rough - 0.14 * concavity, r_lo * 0.75, 0.99)
    smooth = np.clip((1.0 - rough) ** 2, 0.0, 1.0)
    smap = np.zeros((res, res, 4), dtype=np.uint8)
    smap[:, :, 0] = np.clip(smooth * 255.0, 0, 255).astype(np.uint8)
    f0_var = np.full((res, res), float(mat.f0_byte), dtype=np.float32)
    if mat.pattern in ("ripples", "snow", "ice"):
        sparkle = (rng.random((res, res)) > 0.965).astype(np.float32) * 18.0
        f0_var = np.clip(f0_var + sparkle, 4, 220)
    smap[:, :, 1] = f0_var.astype(np.uint8)
    smap[:, :, 2] = int(np.clip(mat.porosity_sss, 0, 255))
    smap[:, :, 3] = 0
    return diffuse, nmap, smap


def _tilt_quat(sx: float, sy: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) tilting world +Z to surface normal (-sx, -sy, 1)/norm."""
    nx, ny, nz = -sx, -sy, 1.0
    nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nrm, ny / nrm, nz / nrm
    w = 1.0 + nz
    qx, qy, qz = -ny, nx, 0.0
    qnorm = math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    return (w / qnorm, qx / qnorm, qy / qnorm, qz / qnorm)


def _world_sample_bilinear(field: np.ndarray, wx: float, wy: float, period_m: float = 2.9292) -> float:
    """Sample a continuous periodic 2D world-space field smoothly at metric coordinates (wx, wy)."""
    res = field.shape[0]
    u = ((wx % period_m) / period_m) * res
    v = ((wy % period_m) / period_m) * res
    x0 = int(math.floor(u)) % res
    y0 = int(math.floor(v)) % res
    x1 = (x0 + 1) % res
    y1 = (y0 + 1) % res
    fx = u - math.floor(u)
    fy = v - math.floor(v)
    return float((field[y0, x0] * (1.0 - fx) + field[y0, x1] * fx) * (1.0 - fy)
                 + (field[y1, x0] * (1.0 - fx) + field[y1, x1] * fx) * fy)


def apply_pbr_to_boxes(
    boxes: tuple[Box, ...] | list[Box],
    materials: list[str] | None = None,
    seed: int = 0,
    subdivide: int = 2,
    amp_scale: float = 1.0,
    max_boxes: int = 4500,
    diffuse_blend_m: float = 0.45,
) -> tuple[Box, ...]:
    """Apply synchronized CONTINUOUS WORLD-SPACE DIFFUSED PBR micro-height, tilt, friction, contact
    compliance (`solref`), and photorealistic LabPBR albedo+AO shading to walkable MuJoCo Boxes!

    Adjacent blocks of different materials smoothly diffuse their heightfield, friction, compliance,
    and visual albedo across block boundaries (radius `diffuse_blend_m`), bridging the sim2real gap!
    """
    sub = max(1, int(subdivide))
    mat_fields: dict[str, tuple[PBRMaterial, np.ndarray, np.ndarray]] = {}
    for idx, (mname, mat) in enumerate(PBR_MATERIALS.items()):
        hf = generate_heightfield(mat, res=128, seed=seed + idx * 37, macro_tiles=4)
        diff, _, _ = heightfield_to_labpbr(mat, hf, seed=seed + idx * 37, macro_tiles=4)
        mat_fields[mname] = (mat, hf, diff[:, :, :3].astype(np.float32) / 255.0)

    box_mats: list[str] = []
    walkable_info: list[tuple[float, float, float, str]] = []
    for bi, b in enumerate(boxes):
        mname = materials[bi] if (materials is not None and bi < len(materials)) else (
            "ice" if b.friction < 0.25 else ("sand" if b.rgba[0] > 0.75 and b.rgba[1] > 0.65 and b.rgba[2] < 0.55 else "cobblestone")
        )
        mname = material_for_block(mname).name
        box_mats.append(mname)
        if (not b.bar) and b.half[0] >= 0.14 and b.half[1] >= 0.14 and b.half[2] <= 0.65:
            walkable_info.append((b.center[0], b.center[1], b.center[2] + b.half[2], mname))

    w_xy = np.array([[w[0], w[1]] for w in walkable_info], dtype=np.float32) if walkable_info else np.zeros((0, 2), np.float32)
    w_z = np.array([w[2] for w in walkable_info], dtype=np.float32) if walkable_info else np.zeros((0,), np.float32)
    w_m = [w[3] for w in walkable_info]

    est = len(boxes) * (sub * sub)
    if est > max_boxes:
        sub = 1

    out: list[Box] = []
    period_m = 4.0 * 0.7323  # exact 4-block macro-world wrap period (~2.93 m)
    eps_m = 0.06
    inv_2s2 = 1.0 / max(2.0 * diffuse_blend_m * diffuse_blend_m, 1e-4)

    for bi, b in enumerate(boxes):
        if b.bar or b.half[0] < 0.14 or b.half[1] < 0.14 or b.half[2] > 0.65:
            out.append(b)
            continue

        own_mat_name = box_mats[bi]
        # Subdivide elongated merged slabs proportionally so no single PBR patch exceeds ~0.85m wide
        sub_x = max(sub, min(6, int(math.ceil(b.half[0] / 0.45))))
        sub_y = max(sub, min(6, int(math.ceil(b.half[1] / 0.45))))
        if len(out) + sub_x * sub_y > max_boxes:
            sub_x, sub_y = 1, 1
        sub_hx = b.half[0] / sub_x
        sub_hy = b.half[1] / sub_y
        top_z = b.center[2] + b.half[2]

        if len(w_xy) > 0:
            dx_all = w_xy[:, 0] - b.center[0]
            dy_all = w_xy[:, 1] - b.center[1]
            near_mask = (dx_all * dx_all + dy_all * dy_all < (b.half[0] + b.half[1] + 1.2) ** 2) & (np.abs(w_z - top_z) < 0.25)
            near_idx = np.nonzero(near_mask)[0]
        else:
            near_idx = np.zeros((0,), dtype=np.int64)

        for ix in range(sub_x):
            cx = b.center[0] - b.half[0] + (ix + 0.5) * (2.0 * sub_hx)
            for iy in range(sub_y):
                cy = b.center[1] - b.half[1] + (iy + 0.5) * (2.0 * sub_hy)

                weights: dict[str, float] = {own_mat_name: 1.0}
                if len(near_idx) > 0:
                    d2 = (w_xy[near_idx, 0] - cx) ** 2 + (w_xy[near_idx, 1] - cy) ** 2
                    for k_i, dist2 in zip(near_idx, d2):
                        w_val = math.exp(-float(dist2) * inv_2s2)
                        if w_val > 0.05:
                            mn = w_m[int(k_i)]
                            weights[mn] = weights.get(mn, 0.0) + w_val
                w_tot = sum(weights.values())

                dz = sx = sy = f_blend = sr0 = sr1 = 0.0
                rgb_blend = np.zeros(3, dtype=np.float32)
                for mn, wv in weights.items():
                    wn = wv / w_tot
                    mat, hf, rgb_map = mat_fields[mn]
                    amp = mat.amp_m * amp_scale
                    h0 = _world_sample_bilinear(hf, cx, cy, period_m)
                    hx_p = _world_sample_bilinear(hf, cx + eps_m, cy, period_m)
                    hx_m = _world_sample_bilinear(hf, cx - eps_m, cy, period_m)
                    hy_p = _world_sample_bilinear(hf, cx, cy + eps_m, period_m)
                    hy_m = _world_sample_bilinear(hf, cx, cy - eps_m, period_m)
                    dz += wn * (h0 - 0.5) * amp
                    sx += wn * (hx_p - hx_m) * amp / (2.0 * eps_m)
                    sy += wn * (hy_p - hy_m) * amp / (2.0 * eps_m)
                    f_blend += wn * (mat.friction[0] + (mat.friction[1] - mat.friction[0]) * h0)
                    sr0 += wn * mat.solref[0]
                    sr1 += wn * mat.solref[1]
                    for ch in range(3):
                        rgb_blend[ch] += wn * _world_sample_bilinear(rgb_map[:, :, ch], cx, cy, period_m)

                # Guarantee NO corner of any slab ever lifts/sinks by more than 10mm (kills giant seesaw lips!)
                max_sx = min(0.065, 0.010 / max(sub_hx, 0.15))
                max_sy = min(0.065, 0.010 / max(sub_hy, 0.15))
                sx = float(np.clip(sx, -max_sx, max_sx))
                sy = float(np.clip(sy, -max_sy, max_sy))
                rgba = (
                    float(np.clip(0.78 * rgb_blend[0] + 0.22 * b.rgba[0], 0.04, 0.98)),
                    float(np.clip(0.78 * rgb_blend[1] + 0.22 * b.rgba[1], 0.04, 0.98)),
                    float(np.clip(0.78 * rgb_blend[2] + 0.22 * b.rgba[2], 0.04, 0.98)),
                    b.rgba[3],
                )
                out.append(Box(
                    center=(cx, cy, b.center[2] + dz),
                    half=(sub_hx, sub_hy, b.half[2]),
                    friction=float(f_blend),
                    rgba=rgba,
                    bar=False,
                    solref=(float(sr0), float(sr1)),
                    quat=_tilt_quat(sx, sy),
                ))
    return tuple(out)


def pbr_hfield_add(material: str = "sand", size_xy: float = 6.0, res: int = 96, seed: int = 0,
                   pos: tuple[float, float, float] = (0.0, 0.0, 0.0), amp_scale: float = 1.0):
    """Attach a continuous high-res MuJoCo `hfield` matching the material's procedural 4x4 LabPBR heightfield."""
    mat = material_for_block(material)
    hf = generate_heightfield(mat, res=res, seed=seed, macro_tiles=2)
    amp = mat.amp_m * amp_scale

    def add(spec) -> None:
        import mujoco
        hname = f"pbr_hf_{mat.name}_{seed}"
        h = spec.add_hfield(name=hname, nrow=res, ncol=res,
                            size=[size_xy / 2.0, size_xy / 2.0, max(amp, 0.002), 0.15])
        h.userdata = hf.ravel().tolist()
        rgb = [c / 255.0 for c in mat.rgb_mid] + [1.0]
        g = spec.worldbody.add_geom(
            name=f"{hname}_geom", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hname,
            pos=[pos[0], pos[1], pos[2] - 0.5 * amp],
            friction=[float(np.mean(mat.friction)), 0.005, 0.0001],
            rgba=rgb, priority=2, contype=9, conaffinity=9,
        )
        g.solref = list(mat.solref)
    return add


def _save_png_bytes(arr: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def build_labpbr_resource_pack(
    out_zip: str | Path,
    seed: int = 0,
    res: int = 128,
    macro_tiles: int = 4,
    preview_png: str | Path | None = None,
    biome_preview_png: str | Path | None = None,
) -> Path:
    """Generate a photorealistic, cross-block-diffused Minecraft Java LabPBR 1.3 Resource Pack (.zip).

    For every terrain material:
      1. Synthesizes a continuous `(res*macro_tiles) x (res*macro_tiles)` (512x512) toroidal macro-world
         heightfield + LabPBR 1.3 diffuse, normal+AO+POM (_n.png), and specular+porosity/SSS (_s.png).
      2. Slices it into `macro_tiles**2` (16) seamless `res x res` (128x128) tiles.
      3. Writes BOTH:
         - Vanilla Minecraft randomized blockstates (`assets/minecraft/blockstates/<block>.json`) with
           16 unique tiles x 4 rotations (64 looks/block) so EVERY shader user gets non-repeating organic
           terrain immediately!
         - OptiFine / Continuity Connected Textures (`assets/minecraft/optifine/ctm/gameborn_<tex>/`)
           with `method=repeat width=4 height=4` so adjacent blocks literally flow seamlessly across 4x4
           block patches with ZERO block grid boundaries!
    """
    from PIL import Image, ImageDraw
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    mt = max(1, int(macro_tiles))
    full_res = res * mt

    meta = {
        "pack": {
            "pack_format": 46,
            "supported_formats": {"min_inclusive": 15, "max_inclusive": 99},
            "description": f"Gameborn Realistic Diffused LabPBR 1.3 Sim2Real Pack ({res}px, {mt}x{mt} CTM+Variants, seed={seed})",
        }
    }

    previews = []
    macro_sheets: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pack.mcmeta", json.dumps(meta, indent=2))
        for i, (mname, mat) in enumerate(PBR_MATERIALS.items()):
            hf = generate_heightfield(mat, res=full_res, seed=seed + i * 37, macro_tiles=mt)
            diff, nmap, smap = heightfield_to_labpbr(mat, hf, seed=seed + i * 37, macro_tiles=mt)
            macro_sheets[mname] = (diff, nmap, smap, hf)
            depth_vis = np.stack([np.clip(hf * 255, 0, 255).astype(np.uint8)] * 3, axis=-1)
            previews.append((mname, diff[:, :, :3], depth_vis, nmap[:, :, :3]))

            tiles_d, tiles_n, tiles_s = [], [], []
            for ty in range(mt):
                for tx in range(mt):
                    y0, y1 = ty * res, (ty + 1) * res
                    x0, x1 = tx * res, (tx + 1) * res
                    tiles_d.append(_save_png_bytes(diff[y0:y1, x0:x1]))
                    tiles_n.append(_save_png_bytes(nmap[y0:y1, x0:x1]))
                    tiles_s.append(_save_png_bytes(smap[y0:y1, x0:x1]))

            for tex_name in mat.mc_textures:
                zf.writestr(f"assets/minecraft/textures/block/{tex_name}.png", tiles_d[0])
                zf.writestr(f"assets/minecraft/textures/block/{tex_name}_n.png", tiles_n[0])
                zf.writestr(f"assets/minecraft/textures/block/{tex_name}_s.png", tiles_s[0])

                for k in range(mt * mt):
                    zf.writestr(f"assets/minecraft/textures/block/gameborn/{tex_name}_{k}.png", tiles_d[k])
                    zf.writestr(f"assets/minecraft/textures/block/gameborn/{tex_name}_{k}_n.png", tiles_n[k])
                    zf.writestr(f"assets/minecraft/textures/block/gameborn/{tex_name}_{k}_s.png", tiles_s[k])
                    zf.writestr(f"assets/minecraft/optifine/ctm/gameborn_{tex_name}/{k}.png", tiles_d[k])
                    zf.writestr(f"assets/minecraft/optifine/ctm/gameborn_{tex_name}/{k}_n.png", tiles_n[k])
                    zf.writestr(f"assets/minecraft/optifine/ctm/gameborn_{tex_name}/{k}_s.png", tiles_s[k])

                ctm_props = (
                    f"matchTiles={tex_name}\n"
                    f"method=repeat\n"
                    f"width={mt}\n"
                    f"height={mt}\n"
                    f"tiles=0-{mt * mt - 1}\n"
                )
                zf.writestr(f"assets/minecraft/optifine/ctm/gameborn_{tex_name}/{tex_name}.properties", ctm_props)

            rots = (0, 90, 180, 270) if mat.rotate_variants else (0,)
            for blk_name in mat.mc_blocks:
                tex_ref = blk_name if blk_name in mat.mc_textures else mat.mc_textures[0]
                variants_list = []
                for k in range(mt * mt):
                    model_id = f"minecraft:block/gameborn/{blk_name}_{k}"
                    if blk_name == "grass_block":
                        model_json = {
                            "parent": "minecraft:block/cube_bottom_top",
                            "textures": {
                                "top": f"minecraft:block/gameborn/grass_block_top_{k}",
                                "side": f"minecraft:block/gameborn/grass_block_side_{k}",
                                "bottom": f"minecraft:block/gameborn/dirt_{k}",
                            },
                        }
                    else:
                        model_json = {"parent": "minecraft:block/cube_all", "textures": {"all": f"minecraft:block/gameborn/{tex_ref}_{k}"}}
                    zf.writestr(f"assets/minecraft/models/block/gameborn/{blk_name}_{k}.json", json.dumps(model_json))
                    for y_rot in rots:
                        entry = {"model": model_id}
                        if y_rot:
                            entry["y"] = y_rot
                        variants_list.append(entry)
                if blk_name == "grass_block":
                    bs_json = {"variants": {"snowy=false": variants_list, "snowy=true": {"model": "minecraft:block/grass_block_snow"}}}
                else:
                    bs_json = {"variants": {"": variants_list}}
                zf.writestr(f"assets/minecraft/blockstates/{blk_name}.json", json.dumps(bs_json))

    # Also generate organic hanging-turf `grass_block_side` + `grass_block_side_overlay` from the
    # synchronized grass + dirt macro sheets so grass edges organically overhang dirt on hills!
    if "grass_block" in macro_sheets and "dirt" in macro_sheets:
        gd, gn, gs, gh = macro_sheets["grass_block"]
        dd, dn, ds, dh = macro_sheets["dirt"]
        with zipfile.ZipFile(out_zip, "a", compression=zipfile.ZIP_DEFLATED) as zf:
            yy_s, xx_s = np.mgrid[0:res, 0:res].astype(np.float32) / float(res)
            rng_s = np.random.default_rng(seed + 777)
            for k in range(mt * mt):
                ty, tx = divmod(k, mt)
                y0, y1, x0, x1 = ty * res, (ty + 1) * res, tx * res, (tx + 1) * res
                # Organic irregular turf overhang edge (top 18%..38% of block side hangs like real sod!)
                edge = 0.24 + 0.14 * (_fbm(res, ((4, 0.5), (10, 0.35), (22, 0.15)), rng_s)[0:1, :] - 0.5)
                blade_mask = np.clip((edge - yy_s) * 28.0, 0.0, 1.0)[..., None]
                side_d = np.clip(dd[y0:y1, x0:x1] * (1.0 - blade_mask) + gd[y0:y1, x0:x1] * blade_mask, 0, 255).astype(np.uint8)
                side_n = np.clip(dn[y0:y1, x0:x1] * (1.0 - blade_mask) + gn[y0:y1, x0:x1] * blade_mask, 0, 255).astype(np.uint8)
                side_s = np.clip(ds[y0:y1, x0:x1] * (1.0 - blade_mask) + gs[y0:y1, x0:x1] * blade_mask, 0, 255).astype(np.uint8)
                if k == 0:
                    zf.writestr("assets/minecraft/textures/block/grass_block_side.png", _save_png_bytes(side_d))
                    zf.writestr("assets/minecraft/textures/block/grass_block_side_n.png", _save_png_bytes(side_n))
                    zf.writestr("assets/minecraft/textures/block/grass_block_side_s.png", _save_png_bytes(side_s))
                zf.writestr(f"assets/minecraft/textures/block/gameborn/grass_block_side_{k}.png", _save_png_bytes(side_d))
                zf.writestr(f"assets/minecraft/textures/block/gameborn/grass_block_side_{k}_n.png", _save_png_bytes(side_n))
                zf.writestr(f"assets/minecraft/textures/block/gameborn/grass_block_side_{k}_s.png", _save_png_bytes(side_s))

    if preview_png is not None:
        cols = 3
        rows = (len(previews) + cols - 1) // cols
        cell_w, cell_h = 372, 146
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (14, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for idx, (mname, diff, dep, nrm) in enumerate(previews):
            r, c = idx // cols, idx % cols
            x0, y0 = c * cell_w + 8, r * cell_h + 22
            draw.text((x0, y0 - 17), f"{mname} (4x4 diffused: albedo+AO | POM depth | normal)", fill=(232, 236, 242))
            for k, arr in enumerate((diff, dep, nrm)):
                im = Image.fromarray(arr).resize((114, 114), Image.LANCZOS)
                sheet.paste(im, (x0 + k * 119, y0))
        Path(preview_png).parent.mkdir(parents=True, exist_ok=True)
        sheet.save(preview_png)

    if biome_preview_png is not None and all(k in macro_sheets for k in ("grass_block", "dirt", "gravel", "cobblestone", "sand")):
        W = 512
        yy, xx = np.mgrid[0:W, 0:W].astype(np.float32) / float(W)
        rng_b = np.random.default_rng(seed + 999)
        warp = (_fbm(W, ((3, 0.6), (7, 0.4)), rng_b) - 0.5) * 0.16
        u = np.clip(0.65 * xx + 0.35 * yy + warp, 0.0, 1.0)
        mats_order = ("grass_block", "dirt", "cobblestone", "gravel", "sand")
        # Height-weighted PBR terrain splatting (like Unreal/CryEngine): dirt & sand naturally fill
        # crevices between cobblestones/pebbles BEFORE burying the raised stone crowns!
        centers = np.linspace(0.08, 0.92, len(mats_order))
        w_raw = np.stack([np.exp(-((u - c) / 0.145) ** 2) for c in centers], axis=0)
        h_stack = np.stack([
            (np.array(Image.fromarray((macro_sheets[mn][3] * 255).astype(np.uint8)).resize((W, W), Image.BILINEAR)).astype(np.float32) / 255.0)
            for mn in mats_order
        ], axis=0)
        # Softmax height-splat weighting: raised cobbles poke out through encroaching dirt/sand!
        score = np.log(np.maximum(w_raw, 1e-5)) + 3.2 * h_stack
        score -= score.max(axis=0, keepdims=True)
        w_stack = np.exp(score)
        w_stack /= np.maximum(w_stack.sum(axis=0, keepdims=True), 1e-6)

        diff_b = np.zeros((W, W, 3), dtype=np.float32)
        norm_b = np.zeros((W, W, 3), dtype=np.float32)
        ao_b = np.zeros((W, W), dtype=np.float32)
        for mi, mn in enumerate(mats_order):
            d_m, n_m, _, _ = macro_sheets[mn]
            if d_m.shape[0] != W:
                d_m = np.array(Image.fromarray(d_m).resize((W, W), Image.LANCZOS))
                n_m = np.array(Image.fromarray(n_m).resize((W, W), Image.LANCZOS))
            wm = w_stack[mi][..., None]
            diff_b += wm * (d_m[:, :, :3].astype(np.float32) / 255.0)
            nx = (n_m[:, :, 0].astype(np.float32) / 255.0) * 2.0 - 1.0
            ny = (n_m[:, :, 1].astype(np.float32) / 255.0) * 2.0 - 1.0
            nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
            norm_b += wm * np.stack([nx, ny, nz], axis=-1)
            ao_b += w_stack[mi] * (n_m[:, :, 2].astype(np.float32) / 255.0)

        norm_b /= np.maximum(np.linalg.norm(norm_b, axis=-1, keepdims=True), 1e-6)
        sun = np.array([0.55, 0.42, 0.72], dtype=np.float32)
        sun /= np.linalg.norm(sun)
        ndotl = np.clip((norm_b * sun[None, None, :]).sum(axis=-1), 0.0, 1.0)
        lit = diff_b * (0.32 * ao_b[..., None] + 0.88 * ndotl[..., None] * (0.45 + 0.55 * ao_b[..., None]))
        lit_u8 = np.clip(lit * 255.0, 0, 255).astype(np.uint8)
        Path(biome_preview_png).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lit_u8, mode="RGB").save(biome_preview_png)

    return out_zip
