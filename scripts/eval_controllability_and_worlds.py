"""Comprehensive Verification Suite for Controllable Multi-Speed + Random 48x48->200x200 Real MC World Navigation!

Verifies and films (30 FPS MP4 + >= 15.0 FPS contact sheets):
  1. Hard 50 Hz Human-Gait Gate (`check_human_gait.py --stage s2`)
  2. Speed Controllability (`Stand 0.0 -> Walk 0.65 -> Jog 1.30 -> Run 2.15 -> Walk 0.65 -> Stand 0.0`) with live CMD vs ACT HUD
  3. 360° Slalom / Sharp-Turn Controllability (`+90° -> -90° -> +180° -> stop`)
  4. Parkour & Strict 0.000 N Dead-Limp Get-Up Retention (sheer 0.73m walls, 4-tier stairs, 1H+1V lava jump, supine/prone 0N)
  5. Real 48x48, 96x96, 128x128, and 200x200 Minecraft (.mca) World Navigation (including HELD-OUT unseen regions!)
     using our Skill-Aware A* Navigator (`plan_skill_path`) + multi-speed Walk/Jog/Run/Stand commands!
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from gameborn.mc_port import CURATED_MC_SCENES, extract_ported_scene
from gameborn.mc_world_env import RealMinecraftSurvivalEnv, make_mc_parkour_ported_scene
from scripts.make_15fps_sheets import make_15fps_sheets
from scripts.mc_world_chunk_pool import (
    MCChunkGrid,
    RandomMCWorldSampler,
    plan_skill_path,
    simplify_waypoints,
)
from scripts.render_mc_showcase import RealMCWalkerController, render_clip
from scripts.verify_5exp_full import render_student_getup


def _load_real_pd_flag(ckpt: str) -> bool:
    return bool(torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {}).get("real_g1_pd", True))


def render_speed_controllability(ckpt: str, out_dir: Path, fps: int = 30, width: int = 640, height: int = 368) -> dict:
    """Test exact Stand / Walk / Jog / Run / Walk / Stand speed tracking with live CMD vs ACT HUD!"""
    from gameborn.mc_port import PortedMCScene, BLOCK_METRES, mcdata as _mcdata
    from gameborn.mc_port import Box as _Box
    _d = _mcdata(); _sx, _sy, _sz = 56, 4, 14
    _pt = np.zeros((_sx, _sy, _sz), dtype=np.int32)
    _gr = _d.state_id("grass_block") or 9; _cb = _d.state_id("cobblestone") or 14; _st = _d.state_id("stone") or 1
    _pt[:, 0, :] = _st; _pt[:, 1, :] = _gr; _pt[:, 1, 5:9] = _cb
    _bm = BLOCK_METRES; _ox, _oz = _sx / 2.0, _sz / 2.0
    _sbox = [(_Box(center=(0.0, 0.0, _bm), half=(_sx * 0.5 * _bm, _sz * 0.5 * _bm, _bm), friction=1.0, rgba=(0.5,0.5,0.5,1)), "cobblestone")]
    _sp_x = (6.0 - _ox) * _bm; _sp_z = 2.0 * _bm
    sc_flat = PortedMCScene(
        name="mc_speed_runway_40m", dimension="overworld", origin_mc=(0, 64, 0),
        patch=_pt, props_grid={}, static_boxes=_sbox, fluid_boxes=[], interactives=[],
        spawn_sim=(_sp_x, 0.0, _sp_z), walkable_sim=[(_sp_x, 0.0, _sp_z)],
        heights=np.full((_sx * 2, _sz * 2), _sp_z, dtype=np.float32), height_cell=_bm / 2.0,
        height_origin=(0.0, 0.0), lava_xy=np.zeros((0, 2), np.float32), water_xy=np.zeros((0, 2), np.float32),
        tex_keys={"grass_block", "cobblestone", "stone"},
    )
    env = RealMinecraftSurvivalEnv(
        scene_name=sc_flat.name, custom_scene=sc_flat,
        mobs_spec=[], revo2=True, articulated_hands=False,
        use_textures=True, seed=11, real_g1_pd=_load_real_pd_flag(ckpt),
    )
    ctrl = RealMCWalkerController(ckpt, env, device="cpu")
    env.reset()
    ctrl.reset()

    # Schedule: (t_end_s, label, cmd_spd)
    schedule = [
        (2.0, "STAND", 0.00),
        (5.5, "WALK",  0.65),
        (9.0, "JOG",   1.30),
        (12.5, "RUN",  2.15),
        (14.5, "WALK", 0.65),
        (16.0, "STAND", 0.00),
    ]
    total_s = schedule[-1][0]
    n_steps = int(round(total_s / env.dt))
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.model.body("pelvis").id
    cam.azimuth = 128.0
    cam.elevation = -18.0
    cam.distance = 4.6

    frames = []
    stats: dict[str, list[float]] = {"STAND": [], "WALK": [], "JOG": [], "RUN": []}
    fell_at = None

    for step in range(n_steps):
        t = step * env.dt
        lbl, cmd_v = schedule[-1][1], schedule[-1][2]
        for t_end, lb, sp in schedule:
            if t < t_end:
                lbl, cmd_v = lb, sp
                break
        rpos = env.data.qpos[env.root_q:env.root_q + 3].copy()
        vy_corr = float(np.clip(-rpos[1] * 0.4, -0.25, 0.25)) if cmd_v > 0.05 else 0.0
        tgt = ctrl.act((cmd_v, vy_corr), 0.0)
        info = env.step(tgt)
        v_act = float(math.hypot(env.data.qvel[0], env.data.qvel[1]))
        # Measure steady-state tracking (skip first 0.5s of each phase transition)
        phase_start = 0.0
        for t_end, lb, _ in schedule:
            if t < t_end:
                break
            phase_start = t_end
        if t >= phase_start + 0.6:
            stats[lbl].append(v_act)
        if info["fell"] and fell_at is None:
            fell_at = round(t, 2)

        if t + 1e-6 >= len(frames) / float(fps):
            renderer.update_scene(env.data, camera=cam)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, width, 26], fill=(12, 16, 22))
            dr.text(
                (8, 6),
                f"SPEED CONTROL [{lbl:5s}] | CMD={cmd_v:.2f} m/s | ACT={v_act:.2f} m/s | t={t:4.1f}s | neq={env.model.neq}",
                fill=(120, 255, 160) if abs(v_act - cmd_v) < 0.35 else (255, 220, 110),
            )
            frames.append(np.array(im))

    mp4 = out_dir / "01_speed_control_walk_jog_run_stop.mp4"
    imageio.mimsave(mp4, frames, fps=fps)
    sheets = make_15fps_sheets(mp4, out_dir, windows_s=[("walk", 3.0, 5.0), ("jog", 6.5, 8.5), ("run", 10.0, 12.0)], target_fps=15.0)
    summary = {
        "name": "01_speed_control_walk_jog_run_stop",
        "fell_at_s": fell_at,
        "stand_act_mps": round(float(np.mean(stats["STAND"])), 3) if stats["STAND"] else 0.0,
        "walk_0.65_act_mps": round(float(np.mean(stats["WALK"])), 3) if stats["WALK"] else 0.0,
        "jog_1.30_act_mps": round(float(np.mean(stats["JOG"])), 3) if stats["JOG"] else 0.0,
        "run_2.15_act_mps": round(float(np.mean(stats["RUN"])), 3) if stats["RUN"] else 0.0,
        "mp4": str(mp4),
        "sheets": [str(s) for s in sheets],
    }
    print("  ->", json.dumps(summary), flush=True)
    return summary


def render_slalom_turns(ckpt: str, out_dir: Path, fps: int = 30, width: int = 640, height: int = 368) -> dict:
    """Test sharp 360-degree heading controllability + Walk/Jog/Stop transitions on textured MC ground!"""
    sc_flat = make_mc_parkour_ported_scene("human_walk_sprint")
    env = RealMinecraftSurvivalEnv(
        scene_name=sc_flat.name, custom_scene=sc_flat,
        mobs_spec=[], revo2=True, articulated_hands=False,
        use_textures=True, seed=22, real_g1_pd=_load_real_pd_flag(ckpt),
    )
    ctrl = RealMCWalkerController(ckpt, env, device="cpu")
    env.reset()
    ctrl.reset()

    total_s = 12.0
    n_steps = int(round(total_s / env.dt))
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.model.body("pelvis").id
    cam.elevation = -24.0
    cam.distance = 5.2

    frames = []
    fell_at = None
    cmd_yaw = 0.0
    yaw_errs = []

    for step in range(n_steps):
        t = step * env.dt
        if t < 2.5:
            lbl, spd, tgt_yaw = "WALK +0", 0.70, 0.0
        elif t < 5.5:
            lbl, spd, tgt_yaw = "TURN +90", 0.90, math.pi / 2.0
        elif t < 8.5:
            lbl, spd, tgt_yaw = "JOG -90", 1.35, -math.pi / 2.0
        elif t < 10.5:
            lbl, spd, tgt_yaw = "WALK +0", 0.75, 0.0
        else:
            lbl, spd, tgt_yaw = "STOP", 0.0, 0.0

        da = math.atan2(math.sin(tgt_yaw - cmd_yaw), math.cos(tgt_yaw - cmd_yaw))
        cmd_yaw += max(-1.8 * env.dt, min(1.8 * env.dt, da))
        tgt = ctrl.act((spd * math.cos(cmd_yaw), spd * math.sin(cmd_yaw)), cmd_yaw)
        info = env.step(tgt)
        q = env.data.qpos[env.root_q + 3:env.root_q + 7]
        act_yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
        ye = abs(math.atan2(math.sin(cmd_yaw - act_yaw), math.cos(cmd_yaw - act_yaw)))
        yaw_errs.append(math.degrees(ye))
        if info["fell"] and fell_at is None:
            fell_at = round(t, 2)

        if t + 1e-6 >= len(frames) / float(fps):
            cam.azimuth = math.degrees(cmd_yaw) + 145.0
            renderer.update_scene(env.data, camera=cam)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, width, 26], fill=(12, 16, 22))
            v_act = float(math.hypot(env.data.qvel[0], env.data.qvel[1]))
            dr.text(
                (8, 6),
                f"360 TURN CTRL [{lbl:8s}] | CMD={spd:.2f} ACT={v_act:.2f} m/s | yaw_err={math.degrees(ye):4.1f}deg | t={t:4.1f}s",
                fill=(235, 245, 255),
            )
            frames.append(np.array(im))

    mp4 = out_dir / "02_slalom_360_turns_stop_go.mp4"
    imageio.mimsave(mp4, frames, fps=fps)
    sheets = make_15fps_sheets(mp4, out_dir, windows_s=[("turn", 2.5, 4.5), ("rev", 6.0, 8.0)], target_fps=15.0)
    summary = {
        "name": "02_slalom_360_turns_stop_go",
        "fell_at_s": fell_at,
        "mean_yaw_err_deg": round(float(np.mean(yaw_errs)), 1),
        "mp4": str(mp4),
        "sheets": [str(s) for s in sheets],
    }
    print("  ->", json.dumps(summary), flush=True)
    return summary


def render_astar_mc_world(
    name: str,
    ckpt: str,
    out_dir: Path,
    sampler: RandomMCWorldSampler,
    side: int = 64,
    seconds: float = 30.0,
    scene_key: str | None = None,
    seed: int = 700,
    fps: int = 30,
    width: int = 640,
    height: int = 368,
) -> dict:
    """Navigate a real 48x48..200x200 .mca Minecraft world (held-out unseen region or curated village!)
    using our Skill-Aware A* Navigator + randomized Walk/Jog/Run/Stand speeds!"""
    rng = np.random.default_rng(seed)
    if scene_key is not None and scene_key in CURATED_MC_SCENES:
        dim, (bx, by, bz), _ = CURATED_MC_SCENES[scene_key]
        ox = bx - side // 2
        oz = bz - side // 2
        oy = max(-48, by - 16)
        ch = sampler.extract_chunk(ox, oz, side, y_span=64, name=f"{scene_key}_{side}", oy_override=oy)
        label = f"{scene_key} {side}x{side}"
    else:
        ch = sampler.sample_random_chunk(side=side, rng=rng, split="eval", prefer_hilly=True)
        ox, oy, oz = ch.origin_mc
        dim = "overworld"
        label = f"UNSEEN {ch.region} {side}x{side}"

    # Extract full official-textured MuJoCo scene for realistic rendering & contact physics!
    # Cap height_blocks to 40 around the active surface band so even 160x160..200x200 builds fast!
    sc = extract_ported_scene(
        name=f"{name}_{side}",
        dimension=dim,
        origin_mc=(ox, oy, oz),
        size=(side, 64, side),
        clear_overhead_leaves=True,
        surface_depth=6,
    )
    env = RealMinecraftSurvivalEnv(
        scene_name=sc.name, custom_scene=sc, mobs_spec=[],
        revo2=True, articulated_hands=False, use_textures=True, seed=seed,
        real_g1_pd=_load_real_pd_flag(ckpt),
    )
    ctrl = RealMCWalkerController(ckpt, env, device="cpu")
    env.reset()
    ctrl.reset()

    # Plan a long multi-leg Skill-Aware A* route directly on `ch`!
    dc = ch.dry_cells
    start_cell = tuple(int(v) for v in dc[int(rng.integers(0, len(dc)))])
    route_cells: list[tuple[int, int]] = []
    cur = start_cell
    for _ in range(5):
        cand = dc[rng.integers(0, len(dc), size=32)]
        ds = np.hypot(cand[:, 0] - cur[0], cand[:, 1] - cur[1])
        ok = np.flatnonzero((ds >= min(14.0, 0.30 * side)) & (ds <= min(55.0, 0.72 * side)))
        if len(ok) == 0:
            continue
        g_cell = tuple(int(v) for v in cand[ok[int(rng.integers(0, len(ok)))]])
        p = plan_skill_path(ch.h_sim, ch.is_fluid, cur, g_cell)
        if p is not None and len(p) >= 6:
            route_cells.extend(p if not route_cells else p[1:])
            cur = g_cell

    wps = simplify_waypoints(ch, route_cells, min_spacing_blocks=2.5) if len(route_cells) >= 4 else np.array([[0.0, 0.0, 0.0]])
    sx0, sy0 = wps[0, 0], wps[0, 1]
    gz_sp = env._ray_static_z(float(sx0), float(sy0), z_hint=float(wps[0, 2]) + 3.0)
    if gz_sp is None or gz_sp < -50.0:
        gz_sp = float(wps[0, 2])
    env.data.qpos[env.root_q:env.root_q + 3] = [sx0, sy0, gz_sp + 0.793]
    ang0 = math.atan2(wps[min(1, len(wps) - 1), 1] - sy0, wps[min(1, len(wps) - 1), 0] - sx0)
    env.data.qpos[env.root_q + 3:env.root_q + 7] = [math.cos(0.5 * ang0), 0.0, 0.0, math.sin(0.5 * ang0)]
    mujoco.mj_forward(env.model, env.data)

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.model.body("pelvis").id
    cam.elevation = -23.0
    cam.distance = 5.4
    cam_az = math.degrees(ang0) + 145.0

    # Vary speed regimes across the real MC world (Walk -> Jog -> Run -> Walk -> Jog) to prove controllability!
    speed_cycle = [("WALK", 0.72), ("JOG", 1.32), ("RUN", 2.05), ("WALK", 0.75), ("JOG", 1.35)]
    wp_i = min(1, len(wps) - 1)
    wp_reached = 0
    cmd_ang = ang0
    tot_dist = 0.0
    tot_climb = 0.0
    z_min, z_max = float(env.data.qpos[env.root_q + 2]), float(env.data.qpos[env.root_q + 2])
    prev_xy = env.data.qpos[env.root_q:env.root_q + 2].copy()
    prev_z = float(env.data.qpos[env.root_q + 2])
    fell_at = None
    recoveries = 0
    was_down = False
    frames = []

    n_steps = int(round(seconds / env.dt))
    for step in range(n_steps):
        t = step * env.dt
        rpos = env.data.qpos[env.root_q:env.root_q + 3].copy()
        goal = wps[wp_i]
        dg = math.hypot(goal[0] - rpos[0], goal[1] - rpos[1])
        if dg < 1.05:
            wp_reached += 1
            wp_i = (wp_i + 1) % len(wps)
            goal = wps[wp_i]

        # Cycle Walk -> Jog -> Run every 5.5s across the real Minecraft terrain!
        cyc_lbl, cmd_spd = speed_cycle[int(t // 5.5) % len(speed_cycle)]
        des_ang = math.atan2(goal[1] - rpos[1], goal[0] - rpos[0])
        da = math.atan2(math.sin(des_ang - cmd_ang), math.cos(des_ang - cmd_ang))
        cmd_ang += max(-2.4 * env.dt, min(2.4 * env.dt, da))
        ux, uy = math.cos(cmd_ang), math.sin(cmd_ang)

        tgt = ctrl.act((ux * cmd_spd, uy * cmd_spd), cmd_ang)
        env.step(tgt)

        rpos2 = env.data.qpos[env.root_q:env.root_q + 3].copy()
        gz_now = env._ray_static_z(float(rpos2[0]), float(rpos2[1]), z_hint=float(rpos2[2]) + 1.2)
        if gz_now is None or gz_now < -50.0:
            gz_now = prev_z - 0.8
        is_down = (rpos2[2] - gz_now) < 0.35
        if is_down and fell_at is None:
            fell_at = round(t, 2)
        if was_down and (rpos2[2] - gz_now) > 0.62:
            recoveries += 1
            was_down = False
        elif is_down:
            was_down = True

        tot_dist += min(0.25, float(np.linalg.norm(rpos2[:2] - prev_xy)))
        dz = float(rpos2[2] - prev_z)
        if 0.0 < dz < 0.35:
            tot_climb += dz
        z_min = min(z_min, float(rpos2[2]))
        z_max = max(z_max, float(rpos2[2]))
        prev_xy = rpos2[:2].copy()
        prev_z = float(rpos2[2])

        if t + 1e-6 >= len(frames) / float(fps):
            tgt_az = math.degrees(cmd_ang) + 145.0
            d_az = (tgt_az - cam_az + 180.0) % 360.0 - 180.0
            cam_az += 0.08 * d_az
            cam.azimuth = cam_az
            renderer.update_scene(env.data, camera=cam)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, width, 26], fill=(12, 16, 22))
            v_act = float(math.hypot(env.data.qvel[0], env.data.qvel[1]))
            dr.text(
                (6, 6),
                f"{label} [{cyc_lbl} {cmd_spd:.1f}->{v_act:.1f}] | t={t:4.1f}s | dist={tot_dist:4.1f}m | clb={tot_climb:3.1f}m | wp={wp_reached}",
                fill=(235, 245, 255),
            )
            frames.append(np.array(im))

    mp4 = out_dir / f"{name}.mp4"
    imageio.mimsave(mp4, frames, fps=fps)
    dur = len(frames) / float(fps)
    sheets = make_15fps_sheets(
        mp4, out_dir,
        windows_s=[
            ("early", min(2.0, max(0.0, dur - 2.0)), min(dur, 4.0)),
            ("mid", max(0.0, dur * 0.45), min(dur, dur * 0.45 + 2.0)),
            ("late", max(0.0, dur - 2.2), dur),
        ],
        target_fps=15.0,
    )
    summary = {
        "name": name,
        "label": label,
        "side": side,
        "seconds": seconds,
        "dist_m": round(tot_dist, 1),
        "climb_m": round(tot_climb, 1),
        "z_span_m": round(z_max - z_min, 2),
        "wp_reached": wp_reached,
        "fell_at_s": fell_at,
        "recoveries": recoveries,
        "mp4": str(mp4),
        "sheets": [str(s) for s in sheets],
    }
    print("  ->", json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. HARD 50Hz HUMAN-GAIT GATE (check_human_gait.py --stage s2) ===", flush=True)
    out = subprocess.check_output([sys.executable, "scripts/check_human_gait.py", a.ckpt, "--stage", "s2"], text=True)
    print(out, flush=True)
    gait_res = json.loads(out[out.find("{"):])

    print("=== 2. SPECIFIC SPEED & 360-DEG TURN CONTROLLABILITY SHOWCASE ===", flush=True)
    ctrl_res = [
        render_speed_controllability(a.ckpt, out_dir),
        render_slalom_turns(a.ckpt, out_dir),
    ]

    print("=== 3. PARKOUR & STRICT 0.000 N GET-UP RETENTION ===", flush=True)
    park_res = []
    for nm, sc_n, mode, secs, az, el, dist in [
        ("03_full_1block_wall_climb", "course:full_1block_climb", "block_climb", 8.0, 128.0, -22.0, 5.2),
        ("04_multi_tier_block_climb", "course:block_climb", "block_climb", 9.0, 128.0, -22.0, 5.6),
        ("05_horiz_vert_jump", "course:horiz_vert_jump", "horiz_vert", 8.0, 118.0, -22.0, 5.6),
    ]:
        r = render_clip(nm, sc_n, a.ckpt, out_dir, mode=mode, seconds=secs, cam_az=az, cam_el=el, cam_dist=dist)
        print("  ->", json.dumps(r), flush=True)
        park_res.append(r)

    getups = [
        render_student_getup(a.ckpt, out_dir, pose="supine", secs=4.5),
        render_student_getup(a.ckpt, out_dir, pose="prone", secs=4.5),
    ]
    for g in getups:
        print("  ->", json.dumps(g), flush=True)

    print("=== 4. REAL 48x48 -> 200x200 MINECRAFT (.mca) WORLD NAVIGATION (HELD-OUT UNSEEN + VILLAGE!) ===", flush=True)
    sampler = RandomMCWorldSampler(seed=4101)
    worlds = [
        render_astar_mc_world("08_unseen_mc_48x48_nav", a.ckpt, out_dir, sampler, side=48, seconds=25.0, seed=701),
        render_astar_mc_world("09_unseen_mc_96x96_nav", a.ckpt, out_dir, sampler, side=96, seconds=30.0, seed=702),
        render_astar_mc_world("10_real_mc_128x128_village_taiga", a.ckpt, out_dir, sampler, side=128, seconds=35.0, scene_key="village_taiga", seed=703),
        render_astar_mc_world("11_unseen_mc_200x200_epic_nav", a.ckpt, out_dir, sampler, side=200, seconds=40.0, seed=704),
    ]

    summary = {"ckpt": a.ckpt, "gait": gait_res, "controllability": ctrl_res, "parkour": park_res, "getups": getups, "mc_worlds": worlds}
    (out_dir / "p17_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== P17_ALL_EVAL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
