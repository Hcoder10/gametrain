"""Evaluate & render side-by-side 30 FPS MP4s for `SVM-LoopedMoE v4` (Zero-Shot vs MC-RL) on solid Minecraft tasks.

Also benchmarks end-to-end batch-1 CPU deploy latency (select_nearest_pool_boxes + TorsoDepthCameraV4 +
CausalDepthEgoMapV4 + UnifiedSVMActorV4.act_vision) vs the 20 ms 50 Hz Unitree G1 control budget.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from gameborn import spec as gspec
from experiments.supervisualmimic.kinematics import DiffFK
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v4.camera_v4 import (
    CausalDepthEgoMapV4,
    EPISODE_NOISE_DIM,
    LagSensorFeedV4,
    TorsoDepthCameraV4,
)
from experiments.svm_moe_v4.dataset_v4 import DIRECTION_DIM, heading_of
from experiments.svm_moe_v4.eval_v4 import load_v4_actor
from experiments.svm_moe_v4.mc_cmd_v4 import (
    CAT_NAMES_V4,
    MAX_BOXES_V4,
    analytical_height_at_xy,
    build_mc_scenario_bank,
    goal_to_php_cmd_batch,
    select_nearest_pool_boxes,
)
from experiments.svm_moe_v4.train_mc_ppo_v4 import (
    HAZARD_DROP_TICK,
    evaluate_mc_bank,
    extract_robot_names,
    up_z_from_quat,
)


def _save_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 25) -> None:
    if not frames:
        return
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()


def _save_sheet(frames: list[np.ndarray], out_jpg: Path, n_cols: int = 3, n_rows: int = 4) -> None:
    if not frames:
        return
    n_tot = n_cols * n_rows
    idxs = np.linspace(0, len(frames) - 1, min(n_tot, len(frames))).astype(int)
    fh, fw, _ = frames[0].shape
    tw = 560
    th = int(round(tw * fh / fw))
    canvas = Image.new("RGB", (tw * n_cols, th * n_rows), (10, 12, 16))
    for k, fi in enumerate(idxs):
        r, c = divmod(k, n_cols)
        canvas.paste(Image.fromarray(frames[fi]).resize((tw, th), Image.BILINEAR), (c * tw, r * th))
    canvas.save(out_jpg, quality=88)


@torch.no_grad()
def render_h2h_pair(
    actor_a,
    actor_b,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    bank,
    trial_idx: int,
    label_a: str,
    label_b: str,
    title: str,
    out_mp4: Path,
    device: torch.device,
) -> tuple[bool, bool]:
    """Roll out both actors on identical `trial_idx` inside `SvmBoxSim24V3` and render via MuJoCo EGL."""
    boxes0 = bank.boxes[trial_idx : trial_idx + 1].clone()
    q0 = bank.qpos0[trial_idx : trial_idx + 1].clone()
    goal = bank.goal_xyz[trial_idx : trial_idx + 1]
    spd = bank.des_speed[trial_idx : trial_idx + 1]
    max_st = int(bank.max_steps[trial_idx].item())
    cat = int(bank.cats[trial_idx].item())
    haz_idx = int(bank.haz_idx[trial_idx].item())
    haz_drop = bool(bank.haz_drop[trial_idx].item())

    def _run_one(actor):
        ids = torch.zeros(1, dtype=torch.long, device=device)
        bx = boxes0.clone()
        sim.set_world_boxes(ids, bx)
        sim.randomise_dr(ids, torch.ones(1, device=device), torch.ones(1, device=device))
        sim.qpos[0, :36] = q0[0]
        sim.qvel[0, :35] = 0.0
        sim.ctrl[0, : sim.robot.nu] = q0[0, 7:36]
        import warp as wp, mujoco_warp as mjw
        with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            mjw.kinematics(sim.m, sim.d)
        rpos, rquat, rlv, rav, qj, vj = [t[:1] for t in sim.get_state_parts()]
        aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
        pa = torch.zeros(1, sim.robot.nu, device=device)
        hist = rep.proprio(rs, pa, noisy=False)[:, None, :].expand(1, actor.history_len, -1).clone()
        feed = LagSensorFeedV4(lag=(3, 3))
        feed.begin(aux[:, None, :].expand(1, 4, -1), qj[:, None, :].expand(1, 4, -1))
        emap = CausalDepthEgoMapV4(1, device=device) if actor.use_egomap else None
        if emap is not None:
            emap.reset(ids, aux[:, :2])
        eye_cmd = torch.eye(DIRECTION_DIM, device=device)
        full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)
        traj_q, traj_dep, traj_drop = [], [], []
        ok = False
        fallen = False
        fstreak = 0
        for st in range(max_st):
            if st == HAZARD_DROP_TICK and haz_idx >= 0 and haz_drop:
                bx[0, haz_idx, 2] = -1.0e4
                sim.set_world_boxes(ids, bx)
                if emap is not None:
                    emap.reset(ids, rpos[:, :2])
            cmd_i = goal_to_php_cmd_batch(rpos[:, :2], heading_of(rquat), goal[:, :2], spd)
            ae, qe, _ = feed.read(fixed_lag=3)
            dep1, zm, ve, cp, rd = cam.render(ae, qe, bx, noisy=False)
            em5 = None
            if emap is not None:
                emap.update(rpos, cp, rd, zm, ve, cam.ray_cos)
                em5 = emap.query_ego(rpos, rquat)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_vision(hist, dep1, eye_cmd[cmd_i], em5).float().clamp(-4.0, 4.0)
            if st % 2 == 0:  # 25 fps
                traj_q.append(sim.qpos[0, :36].detach().cpu().numpy().copy())
                traj_dep.append(dep1[0, 0].detach().cpu().numpy().copy())
                traj_drop.append(st >= HAZARD_DROP_TICK and haz_idx >= 0 and haz_drop)
            full_act[0] = act[0]
            sim.step(full_act)
            rpos, rquat, rlv, rav, qj, vj = [t[:1] for t in sim.get_state_parts()]
            aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
            hz = float(analytical_height_at_xy(bx, rpos[:, None, :2])[0, 0].item())
            up = float(up_z_from_quat(rquat)[0].item())
            hr = float(rpos[0, 2].item()) - hz
            is_low = (up < 0.12) or (hr < 0.24 and up < 0.42)
            fstreak = (fstreak + 1) if is_low else 0
            if fstreak >= 20 or up < -0.25 or (hz < 0.05 and float(rpos[0, 2].item()) < 0.16) or (cat == 4 and float(rpos[0, 2].item()) < float(goal[0, 2].item()) - 0.25):
                fallen = True
            dxy = float((goal[0, :2] - rpos[0, :2]).norm().item())
            if (not fallen) and up > 0.72 and dxy < 0.60 and abs(hz - float(goal[0, 2].item())) < 0.25 and (cat != 4 or st >= HAZARD_DROP_TICK + 15) and hr > 0.48:
                ok = True
            pa.copy_(act)
            feed.advance(aux, qj)
            hist = torch.cat([hist[:, 1:], rep.proprio(rs, pa, noisy=False)[:, None, :]], dim=1)
        return traj_q, traj_dep, traj_drop, ok

    qa, da, dra, oka = _run_one(actor_a)
    qb, db, drb, okb = _run_one(actor_b)

    m = sim.robot.model
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 560)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 372)
    bn = boxes0[0].detach().cpu().numpy()
    bgids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{i}") for i in range(MAX_BOXES_V4)]
    for i, gid in enumerate(bgids):
        if gid >= 0:
            m.geom_pos[gid] = bn[i, 0:3]
            m.geom_size[gid] = 0.5 * bn[i, 7:10]
            if i == haz_idx and haz_drop:
                m.geom_rgba[gid] = [0.88, 0.22, 0.22, 1.0]
            else:
                m.geom_rgba[gid] = [0.22, 0.50, 0.72, 1.0]

    renderer = mujoco.Renderer(m, height=372, width=560)
    rcam = mujoco.MjvCamera()
    rcam.distance = 3.8
    rcam.elevation = -24.0
    rcam.azimuth = 128.0
    frames = []
    T = min(len(qa), len(qb))
    for k in range(T):
        canvas = Image.new("RGB", (1120, 400), (10, 14, 20))
        drw = ImageDraw.Draw(canvas)
        for pi, (qp, dp, is_dr, lbl, ok, x0) in enumerate([
            (qa[k], da[k], dra[k], label_a, oka, 0),
            (qb[k], db[k], drb[k], label_b, okb, 560),
        ]):
            if haz_idx >= 0 and haz_drop and bgids[haz_idx] >= 0:
                m.geom_pos[bgids[haz_idx], 2] = -100.0 if is_dr else bn[haz_idx, 2]
            d.qpos[:36] = qp
            mujoco.mj_forward(m, d)
            rcam.lookat[:] = [qp[0] + 0.4, qp[1], max(0.55, qp[2] - 0.1)]
            renderer.update_scene(d, camera=rcam)
            rgb = renderer.render().copy()
            # Paste crisp 148x98 depth inset at top-right
            dv = np.clip((0.5 - dp) * 255.0, 0, 255).astype(np.uint8)
            dim = Image.fromarray(dv).resize((148, 98), Image.NEAREST).convert("RGB")
            pim = Image.fromarray(rgb)
            pim.paste(dim, (560 - 156, 8))
            canvas.paste(pim, (x0, 28))
            col = (100, 240, 165) if ok else (245, 115, 125)
            drw.text((x0 + 10, 7), f"{lbl} ({title}) | {'PASS' if ok else 'FAIL'} | z={qp[2]:.2f}m", fill=col)
        frames.append(np.asarray(canvas))
    renderer.close()
    _save_mp4(frames, out_mp4, fps=25)
    _save_sheet(frames, out_mp4.with_name(out_mp4.stem + "_sheet.jpg"))
    return oka, okb


def bench_cpu_latency(ckpt_path: str) -> dict:
    dev = torch.device("cpu")
    torch.set_num_threads(4)
    # Build tiny GPU-free model reference via mujoco spec from SvmBoxSim24V3 on cuda briefly or gameborn.robot
    sim_g = SvmBoxSim24V3(1, device="cuda:0")
    nu = sim_g.robot.nu
    body_names, joint_names, _ = extract_robot_names(sim_g.robot.model, nu)
    fk = DiffFK(sim_g.robot.model, body_names, joint_names).to(dev)
    cam = TorsoDepthCameraV4(body_names, fk).to(dev)
    rep = GenCoordRep(nu, sim_g.default_q.cpu(), sim_g.lo.cpu(), sim_g.hi.cpu(), fk, dt=0.02, decimation=sim_g.robot.physics.decimation).to(dev)
    mg_dim = NUM_GOAL_FRAMES * (2 * nu + 9)
    actor, _ = load_v4_actor(ckpt_path, rep.proprio_dim, mg_dim, nu, dev)
    emap = CausalDepthEgoMapV4(1, device=dev)
    emap.reset(torch.zeros(1, dtype=torch.long), torch.zeros(1, 2))

    rpos = torch.tensor([[0.0, 0.0, 0.78]])
    rquat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    rlv = torch.zeros(1, 3); rav = torch.zeros(1, 3)
    qj = sim_g.default_q.cpu()[None].clone(); vj = torch.zeros(1, nu)
    aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
    hist = rep.proprio(rs, torch.zeros(1, nu), noisy=False)[:, None, :].expand(1, actor.history_len, -1).clone()
    cmd = torch.zeros(1, DIRECTION_DIM); cmd[0, 6] = 1.0
    pool_pos = np.random.uniform(-4, 4, (200, 3)).astype(np.float32); pool_pos[:, 2] = 0.36
    pool_half = np.full((200, 3), 0.366, dtype=np.float32)

    t_cam, t_map, t_act, t_box = [], [], [], []
    with torch.no_grad():
        for i in range(60):
            t0 = time.perf_counter()
            bx_np, _ = select_nearest_pool_boxes(pool_pos, pool_half, 0.0, 0.0, 0.78, 0.0, 0.0, MAX_BOXES_V4)
            bx = torch.from_numpy(bx_np)[None]
            t1 = time.perf_counter()
            dep1, zm, ve, cp, rd = cam.render(aux, qj, bx, noisy=False)
            t2 = time.perf_counter()
            emap.update(rpos, cp, rd, zm, ve, cam.ray_cos)
            em5 = emap.query_ego(rpos, rquat)
            t3 = time.perf_counter()
            _ = actor.act_vision(hist, dep1, cmd, em5)
            t4 = time.perf_counter()
            if i >= 10:
                t_box.append((t1 - t0) * 1000)
                t_cam.append((t2 - t1) * 1000)
                t_map.append((t3 - t2) * 1000)
                t_act.append((t4 - t3) * 1000)
    res = {
        "box_ms": round(float(np.mean(t_box)), 2),
        "cam_ms": round(float(np.mean(t_cam)), 2),
        "emap_ms": round(float(np.mean(t_map)), 2),
        "actor_ms": round(float(np.mean(t_act)), 2),
        "total_ms": round(float(np.mean(t_box) + np.mean(t_cam) + np.mean(t_map) + np.mean(t_act)), 2),
    }
    print(f"[CPU b=1 4-thread] {res} (vs 20.0 ms 50 Hz budget)", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zs-ckpt", default="experiments/svm_moe_v4/runs/v4_looped_moe_s42/best_actor.pt")
    ap.add_argument("--mc-ckpt", required=True)
    ap.add_argument("--out-dir", default="/dev/shm/svm_v4_mc/eval_out")
    ap.add_argument("--vram-frac", type=float, default=0.55)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    sim = SvmBoxSim24V3(128, device="cuda:0")
    nu = sim.robot.nu
    body_names, joint_names, _ = extract_robot_names(sim.robot.model, nu)
    fk = DiffFK(sim.robot.model, body_names, joint_names).to(device)
    cam = TorsoDepthCameraV4(body_names, fk).to(device)
    rep = GenCoordRep(nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(device)
    mg_dim = NUM_GOAL_FRAMES * (2 * nu + 9)

    act_zs, _ = load_v4_actor(args.zs_ckpt, rep.proprio_dim, mg_dim, nu, device)
    act_mc, _ = load_v4_actor(args.mc_ckpt, rep.proprio_dim, mg_dim, nu, device)
    bank = build_mc_scenario_bank(np.asarray(sim.robot.init_qpos[:36], dtype=np.float32), num_per_cat=24, seed=20261216, device=device)

    ev_zs = evaluate_mc_bank(act_zs, sim, rep, cam, bank, device, cam_lag=3, noisy_cam=False)
    ev_mc = evaluate_mc_bank(act_mc, sim, rep, cam, bank, device, cam_lag=3, noisy_cam=False)
    ev_zs_n = evaluate_mc_bank(act_zs, sim, rep, cam, bank, device, cam_lag=4, noisy_cam=True)
    ev_mc_n = evaluate_mc_bank(act_mc, sim, rep, cam, bank, device, cam_lag=4, noisy_cam=True)

    print("\n=== FROZEN 120-TRIAL MINECRAFT EVAL (nominal lag=3 clean / lag=4 noisy) ===", flush=True)
    for cname in CAT_NAMES_V4:
        a, b = ev_zs["by_cat"][cname], ev_mc["by_cat"][cname]
        an, bn = ev_zs_n["by_cat"][cname], ev_mc_n["by_cat"][cname]
        print(f"  {cname:16s}: nom {a['succ_pct']:5.1f}% -> {b['succ_pct']:5.1f}% ({b['succ_pct']-a['succ_pct']:+5.1f}pp) | noisy4 {an['succ_pct']:5.1f}% -> {bn['succ_pct']:5.1f}%", flush=True)
    print(f"  {'MEAN':16s}: nom {ev_zs['mean_succ_pct']:5.2f}% -> {ev_mc['mean_succ_pct']:5.2f}% ({ev_mc['mean_succ_pct']-ev_zs['mean_succ_pct']:+5.2f}pp) | noisy4 {ev_zs_n['mean_succ_pct']:5.2f}% -> {ev_mc_n['mean_succ_pct']:5.2f}%", flush=True)

    lat = bench_cpu_latency(args.mc_ckpt)
    if not args.no_render:
        # Render 1 representative trial per hard category
        picks = [(1, 24), (2, 48), (3, 72), (4, 96)]
        for ci, tidx in picks:
            cname = CAT_NAMES_V4[ci]
            # Try up to 4 trials in that category to pick an informative MC-win if one exists
            for cand in range(tidx, tidx + 6):
                mp4 = out_dir / f"cmp_{cname}_{cand}.mp4"
                oka, okb = render_h2h_pair(act_zs, act_mc, sim, rep, cam, bank, cand, "v4 ZeroShot", "v4 MC-RL", cname, mp4, device)
                print(f"  rendered {mp4.name}: zs={oka} mc={okb}", flush=True)
                if (not oka) and okb:
                    break
                if cand > tidx:
                    break

    report = {"zs_nom": ev_zs, "mc_nom": ev_mc, "zs_noisy4": ev_zs_n, "mc_noisy4": ev_mc_n, "cpu_latency": lat}
    (out_dir / "mc_eval_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved -> {out_dir / 'mc_eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
