"""Synchronized 3-Panel Side-by-Side Comparison Renderer (Solid A1 Base | Arm C Proc | Arm E MC+Fail).

Runs identical frozen scenarios from `build_frozen_benchmark_suites()` through 2 or 3 checkpoints
strictly via `actor.act_deploy()` on `SvmBoxSim24V3` solid physics, rendering crisp side-by-side
25 FPS H.264 MP4s (<15 MB) + >=15 FPS dense contact sheets with translucent walls & HUD labels!
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from PIL import Image, ImageDraw

from experiments.supervisualmimic.kinematics import DiffFK, quat_apply_inverse
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe.voxel3d import MAX_BOXES, floor_height_under
from experiments.svm_moe_v3.depth_cam_v3 import AnalyticDepthCameraV3, DEPTH_H, DEPTH_W, DepthEgoMap, MAP_SIDE
from experiments.svm_moe_v3.eval_v3 import build_frozen_benchmark_suites
from experiments.svm_moe_v3.models_v3 import CMD_V3_DIM, SVMLoopedMoEActorV3
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v3.train_a3_ppo import compute_free_planar_cmd_v3

wp.config.quiet = True


@torch.no_grad()
def rollout_frames(
    sim: SvmBoxSim24V3,
    actor: SVMLoopedMoEActorV3,
    rep: GenCoordRep,
    fk: DiffFK,
    cam: AnalyticDepthCameraV3,
    suite: dict,
    idx: int,
    label: str,
    use_map: bool,
    hist_len: int,
    steps: int,
) -> list[np.ndarray]:
    dev = next(actor.parameters()).device
    m = sim.robot.model
    d_vis = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=320, width=400)
    cat_i = int(suite["cats"][idx])
    haz_i = int(suite["haz_idx"][idx])
    will_drop = bool(suite["haz_drop"][idx])

    mcam = mujoco.MjvCamera()
    mcam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    mcam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if cat_i == 6:
        mcam.distance = 2.6; mcam.elevation = -45.0; mcam.azimuth = 130.0
    elif cat_i in (1, 2):
        mcam.distance = 3.2; mcam.elevation = -32.0; mcam.azimuth = 120.0
    else:
        mcam.distance = 3.3; mcam.elevation = -26.0; mcam.azimuth = 128.0

    boxes_np = suite["boxes"][idx].copy()
    qpos_np = suite["qpos"][idx].copy()
    qvel_np = suite["qvel"][idx].copy()
    goal_np = suite["goals"][idx].copy()

    boxes_t = torch.from_numpy(boxes_np[None]).float().to(dev)
    goals_t = torch.from_numpy(goal_np[None]).float().to(dev)
    cats_t = torch.tensor([cat_i], dtype=torch.long, device=dev)
    ids = torch.zeros(1, dtype=torch.long, device=dev)

    sim.set_world_boxes(ids, boxes_t)
    sim.randomise_dr(ids, torch.ones(1, device=dev), torch.ones(1, device=dev))
    q_t = torch.from_numpy(qpos_np[None]).float().to(dev)
    v_t = torch.from_numpy(qvel_np[None]).float().to(dev)
    v_t[:, 3:6] = quat_apply_inverse(q_t[:, 3:7], v_t[:, 3:6])
    sim.qpos[0, :36] = q_t[0]; sim.qvel[0, :35] = v_t[0]; sim.ctrl[0, : sim.robot.nu] = q_t[0, 7:36]
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
        mjw.kinematics(sim.m, sim.d)

    box_gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{i}") for i in range(MAX_BOXES)]

    def _sync_vis(b_arr):
        for k, gid in enumerate(box_gids):
            m.geom_pos[gid] = b_arr[k, 0:3]
            m.geom_quat[gid] = b_arr[k, 3:7]
            m.geom_size[gid] = 0.5 * b_arr[k, 7:10]
            z_bot = b_arr[k, 2] - 0.5 * b_arr[k, 9]
            z_top = b_arr[k, 2] + 0.5 * b_arr[k, 9]
            is_wall = (z_bot > 0.9) or (cat_i in (1, 2, 6) and (z_top > 1.3 or abs(b_arr[k, 1]) > 0.45))
            if k == haz_i:
                m.geom_rgba[gid] = [0.95, 0.22, 0.16, 0.95]
            elif is_wall:
                m.geom_rgba[gid] = [0.48, 0.58, 0.72, 0.22]
            else:
                m.geom_rgba[gid] = [0.56, 0.64, 0.72, 1.0]

    _sync_vis(boxes_np)

    rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
    _, rep0 = rep.represent(rpos[:1], rquat[:1], rlv[:1], rav[:1], qj[:1], vj[:1])
    prev_a = torch.zeros(1, sim.robot.nu, device=dev)
    hist = rep.proprio(rep0, prev_a, noisy=False)[:, None, :].expand(1, hist_len, -1).clone()
    emap = DepthEgoMap(1, device=dev, side=MAP_SIDE) if use_map else None
    if emap is not None:
        emap.reset(ids, rpos[:1, :2])

    cur_haz = haz_i
    frames = []
    for si in range(steps):
        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        aux, rep_s = rep.represent(rpos[:1], rquat[:1], rlv[:1], rav[:1], qj[:1], vj[:1])
        bpos_w, _, _, _ = fk(rpos[:1], rquat[:1], qj[:1])

        if si == 45 and cur_haz >= 0:
            if will_drop:
                boxes_np[cur_haz, 2] = -1e4
                boxes_t[0, cur_haz, 2] = -1e4
                sim.set_world_boxes(ids, boxes_t)
                _sync_vis(boxes_np)
            cur_haz = -1
            if emap is not None:
                emap.reset(ids, rpos[:1, :2])

        dep2, zm, venv, cpos, rdir = cam.render_with_geometry(rpos[:1], rquat[:1], boxes_t, body_pos_w=bpos_w, noisy=False)
        if emap is not None:
            emap.update(rpos[:1], cpos, rdir, zm, venv, cam.ray_z_factor)
            emap.hazard.zero_()
            if cur_haz >= 0 and si >= 10 and si < 45:
                bh = boxes_t[0, cur_haz]
                S = emap.side
                oxy = (emap.center_ij[0].float() - emap.half) * emap.res_m
                cx = oxy[0] + (torch.arange(S, device=dev, dtype=torch.float32)[None, :] + 0.5) * emap.res_m
                cy = oxy[1] + (torch.arange(S, device=dev, dtype=torch.float32)[:, None] + 0.5) * emap.res_m
                emap.hazard[0] = (((cx - bh[0]).abs() <= 0.5 * bh[7] + 0.08) & ((cy - bh[1]).abs() <= 0.5 * bh[8] + 0.08)).float()
            emap5 = emap.query_ego(rpos[:1], rquat[:1])
        else:
            emap5 = torch.zeros((1, 5, MAP_SIDE, MAP_SIDE), device=dev)

        cmd = compute_free_planar_cmd_v3(aux, goals_t, cats_t, torch.zeros(1, device=dev))
        h_n = actor.obs_norm(hist)
        c_n = actor.cmd_norm(cmd)
        z_v, t_v, _, _ = actor.e_vis(dep2.half().float(), emap5.half().float(), c_n, h_n[:, -1], use_map=use_map)
        act, _, _ = actor.motor(h_n, c_n, z_v, t_v, deploy=True)
        act = act.float().clamp(-4.0, 4.0)

        full_a = torch.zeros((sim.nworld, sim.robot.nu), device=dev)
        full_a[0] = act[0]
        sim.step(full_a)

        if si % 2 == 0:
            d_vis.qpos[:36] = sim.qpos[0, :36].cpu().numpy()
            mujoco.mj_forward(m, d_vis)
            renderer.update_scene(d_vis, camera=mcam)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            z_cur = float(sim.qpos[0, 2].item())
            d_xy = float(np.linalg.norm(sim.qpos[0, :2].cpu().numpy() - goal_np[:2]))
            dr.rectangle([0, 0, 400, 24], fill=(16, 18, 24))
            dr.text((8, 5), f"{label} | t={si*0.02:.2f}s z={z_cur:.2f}m d={d_xy:.2f}m", fill=(255, 240, 120))
            frames.append(np.asarray(im))

        nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
        _, nrep = rep.represent(nrpos[:1], nrquat[:1], nrlv[:1], nrav[:1], nqj[:1], nvj[:1])
        prev_a.copy_(act)
        hist[:, :-1].copy_(hist[:, 1:].clone())
        hist[:, -1].copy_(rep.proprio(nrep, prev_a, noisy=False))

    renderer.close()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of label=path pairs (e.g. A1_Solid=... ArmC_Proc=... ArmE_MC=...)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vram-frac", type=float, default=0.502)
    args = ap.parse_args()

    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    dev = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim = SvmBoxSim24V3(16, device="cuda:0")
    m = sim.robot.model
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}; body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid); body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + sim.robot.nu)]
    fk = DiffFK(m, body_names, joint_names).to(dev)
    cam = AnalyticDepthCameraV3(body_names).to(dev)
    rep = GenCoordRep(sim.robot.nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(dev)
    mg_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 9)

    models = []
    for item in args.ckpts:
        lbl, pth = item.split("=", 1)
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        s1_args = ck.get("s1_args", ck.get("args", {}))
        use_map = bool(s1_args.get("use_map", 1))
        hist_len = int(s1_args.get("history_len", 8))
        actor = SVMLoopedMoEActorV3(
            rep.proprio_dim, hist_len, mg_dim, DEPTH_H, DEPTH_W, MAP_SIDE, CMD_V3_DIM, sim.robot.nu,
            dim=int(s1_args.get("dim", 192)), num_experts=int(s1_args.get("experts", 8)), loops=int(s1_args.get("loops", 3)),
        ).to(dev)
        actor.load_state_dict(ck["actor"], strict=True)
        actor.eval()
        models.append((lbl, actor, use_map, hist_len))

    suites = build_frozen_benchmark_suites(ROOT, sim.robot.init_qpos)
    picks = [
        ("unseen_non_mc_chains", 5, 260),
        ("unseen_non_mc_chains", 35, 340),
        ("standstill_climb", 5, 220),
        ("stairs_up_down", 0, 280),
        ("changing_support", 0, 220),
        ("heldout_live_failures", 0, 240),
    ]
    for sname, sidx, steps in picks:
        if sname not in suites or sidx >= suites[sname]["boxes"].shape[0]:
            continue
        panels = [rollout_frames(sim, ac, rep, fk, cam, suites[sname], sidx, lbl, um, hl, steps) for (lbl, ac, um, hl) in models]
        n_fr = min(len(p) for p in panels)
        combined = [np.concatenate([p[i] for p in panels], axis=1) for i in range(n_fr)]
        h, w, _ = combined[0].shape
        mp4 = out_dir / f"cmp_{sname}_{sidx}.mp4"
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", str(mp4)],
            stdin=subprocess.PIPE,
        )
        for fr in combined:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close(); proc.wait()

        # Dense contact sheet (16 frames spanning key action)
        stride = max(1, n_fr // 16)
        pick_i = list(range(0, n_fr, stride))[:16]
        cols, rows = 2, max(1, (len(pick_i) + 1) // 2)
        tw, th = w // 2, h // 2
        sheet = Image.new("RGB", (cols * tw, rows * th), (16, 16, 20))
        for pi, fi in enumerate(pick_i):
            r, c = divmod(pi, cols)
            sheet.paste(Image.fromarray(combined[fi]).resize((tw, th), Image.BILINEAR), (c * tw, r * th))
        sheet.save(str(out_dir / f"cmp_{sname}_{sidx}_sheet.jpg"), quality=88)
        print(f"Rendered side-by-side -> {mp4} ({mp4.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
