"""Apples-to-apples evaluator & EGL side-by-side renderer for SVM-LoopedMoE v5 Constrained Parkour.

Evaluates candidates on:
  1. Frozen strict Constrained-6 bank (144 trials, width_scale=1.00 = 0.7323 m, cam_lag=3, nom & noisy)
  2. Frozen original MC-5 bank (120 trials, cam_lag=3 nom & cam_lag=4 noisy)
  3. Official PHP-5 held-out test (primary_clock, primary_commander, hide_boxes_gate)
  4. Optional 5-suite PHP-5 OOD (blackout10, shift_m025, height_085, push_050, irl_combined)
  5. Optional batch-1 CPU latency check (< 20 ms 50 Hz budget)
  6. Optional EGL side-by-side 25 FPS MP4 + 3x4 contact sheet renderer (`--render-a`, `--render-b`)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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

from experiments.supervisualmimic.kinematics import DiffFK
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v4.camera_v4 import (
    CausalDepthEgoMapV4,
    LagSensorFeedV4,
    TorsoDepthCameraV4,
)
from experiments.svm_moe_v4.dataset_v4 import (
    DIRECTION_DIM,
    OfficialPHP5SplitDataset,
    heading_of,
)
from experiments.svm_moe_v4.eval_mc_v4 import _save_mp4, _save_sheet, bench_cpu_latency
from experiments.svm_moe_v4.eval_v4 import load_v4_actor, run_condition
from experiments.svm_moe_v4.mc_cmd_v4 import (
    MAX_BOXES_V4,
    MC_BLOCK_M,
    analytical_height_at_xy,
    build_mc_scenario_bank,
)
from experiments.svm_moe_v4.mc_constrained_v5 import (
    CONSTRAINED_CAT_NAMES_V5,
    MAX_WPS_V5,
    Z_BASE_V5,
    ConstrainedBankV5,
    build_constrained_bank_v5,
    goal_to_php_cmd_v5,
)
from experiments.svm_moe_v4.train_mc_constrained_v5 import (
    WP_ADVANCE_R,
    evaluate_constrained_bank,
)
from experiments.svm_moe_v4.train_mc_ppo_v4 import (
    evaluate_mc_bank,
    extract_robot_names,
    up_z_from_quat,
)

wp.config.quiet = True

SUITES_FAST = [
    ("primary_clock", dict(mode="clock", cam_lag=3)),
    ("primary_commander", dict(mode="commander", cam_lag=3)),
    ("hide_boxes_gate", dict(mode="hide_boxes", cam_lag=3)),
]
SUITES_OOD = [
    ("ood_blackout10", dict(mode="commander", cam_lag=3, blackout_ticks=10)),
    ("ood_shift_m025", dict(mode="commander", cam_lag=3, box_shift=-0.25)),
    ("ood_height_085", dict(mode="commander", cam_lag=3, box_height_scale=0.85)),
    ("ood_push_050", dict(mode="commander", cam_lag=3, push_speed=0.50)),
    (
        "ood_irl_combined",
        dict(mode="commander", cam_lag=4, action_lag=1, push_speed=0.50, fric=0.60, strength=0.85, noisy_cam=True),
    ),
]


@torch.no_grad()
def rollout_constrained_single(
    actor,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    bank: ConstrainedBankV5,
    trial_idx: int,
    device: torch.device,
    cam_lag: int = 3,
    record: bool = False,
) -> tuple[bool, bool, list[np.ndarray], list[np.ndarray]]:
    """Run one deterministic strict constrained-parkour trial. Returns (ok, cliff, traj_q, traj_dep)."""
    ids = torch.zeros(1, dtype=torch.long, device=device)
    bx = bank.boxes[trial_idx : trial_idx + 1].clone()
    q0 = bank.qpos0[trial_idx : trial_idx + 1].clone()
    wps = bank.wp_xyz[trial_idx]  # (4, 3)
    n_wps = int(bank.n_wps[trial_idx].item())
    min_sz = float(bank.min_safe_z[trial_idx].item())
    spd = bank.des_speed[trial_idx : trial_idx + 1]
    max_st = int(bank.max_steps[trial_idx].item())
    goal_r = float(bank.goal_r[trial_idx].item())
    hold_req = int(bank.hold_req[trial_idx].item())
    fin = wps[n_wps - 1]

    sim.set_world_boxes(ids, bx)
    sim.randomise_dr(ids, torch.ones(1, device=device), torch.ones(1, device=device))
    sim.qpos[0, :36] = q0[0]
    sim.qvel[0, :35] = 0.0
    sim.ctrl[0, : sim.robot.nu] = q0[0, 7:36]
    with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
        mjw.kinematics(sim.m, sim.d)

    rpos, rquat, rlv, rav, qj, vj = [t[:1] for t in sim.get_state_parts()]
    aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
    pa = torch.zeros(1, sim.robot.nu, device=device)
    hist = rep.proprio(rs, pa, noisy=False)[:, None, :].expand(1, actor.history_len, -1).clone()
    feed = LagSensorFeedV4(lag=(cam_lag, cam_lag))
    feed.begin(aux[:, None, :].expand(1, cam_lag + 1, -1), qj[:, None, :].expand(1, cam_lag + 1, -1))
    emap = CausalDepthEgoMapV4(1, device=device) if actor.use_egomap else None
    if emap is not None:
        emap.reset(ids, aux[:, :2])

    eye_cmd = torch.eye(DIRECTION_DIM, device=device)
    full_act = torch.zeros(sim.nworld, sim.robot.nu, device=device)
    wp_i = 0
    hold_cnt = 0
    fstreak = 0
    ok = False
    cliff = False
    bad = False
    post_bad = 0
    traj_q: list[np.ndarray] = []
    traj_dep: list[np.ndarray] = []

    for st in range(max_st):
        cur_wp = wps[wp_i : wp_i + 1]
        is_last = torch.tensor([wp_i >= n_wps - 1], device=device)
        hz_pre = analytical_height_at_xy(bx, rpos[:, None, :2])[:, 0]
        cmd_i = goal_to_php_cmd_v5(rpos[:, :2], hz_pre, heading_of(rquat), cur_wp, spd, arrive_r=0.34, is_last_wp=is_last)

        ae, qe, _ = feed.read(fixed_lag=cam_lag)
        dep1, zm, ve, cp, rd = cam.render(ae, qe, bx, noisy=False)
        em5 = None
        if emap is not None:
            emap.update(rpos, cp, rd, zm, ve, cam.ray_cos)
            em5 = emap.query_ego(rpos, rquat)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act = actor.act_vision(hist, dep1, eye_cmd[cmd_i], em5).float().clamp(-4.0, 4.0)

        if record and st % 2 == 0:
            traj_q.append(sim.qpos[0, :36].detach().cpu().numpy().copy())
            traj_dep.append(dep1[0, 0].detach().cpu().numpy().copy())

        full_act[0] = act[0]
        sim.step(full_act)
        rpos, rquat, rlv, rav, qj, vj = [t[:1] for t in sim.get_state_parts()]
        aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
        hz = float(analytical_height_at_xy(bx, rpos[:, None, :2])[0, 0].item())
        up = float(up_z_from_quat(rquat)[0].item())
        rz = float(rpos[0, 2].item())
        hr = rz - hz

        if not bad and not ok:
            is_low = (up < 0.12) or (hr < 0.24 and up < 0.42)
            fstreak = (fstreak + 1) if is_low else 0
            if fstreak >= 16 or up < -0.25:
                bad = True
            if rz < min_sz - 0.12:
                bad = True
                cliff = True

            d_wp = float((cur_wp[0, :2] - rpos[0, :2]).norm().item())
            if (not bad) and (wp_i < n_wps - 1) and d_wp < WP_ADVANCE_R and abs(hz - float(cur_wp[0, 2].item())) < 0.30:
                wp_i = min(wp_i + 1, MAX_WPS_V5 - 1)

            d_fin = float((fin[:2] - rpos[0, :2]).norm().item())
            if (
                (not bad)
                and (wp_i >= n_wps - 1)
                and up > 0.72
                and hr > 0.46
                and d_fin < goal_r
                and abs(hz - float(fin[2].item())) < 0.25
            ):
                hold_cnt += 1
            else:
                hold_cnt = 0
            if hold_cnt >= hold_req:
                ok = True
        elif bad:
            post_bad += 1
            if (not record) or post_bad >= 16:
                break
        elif ok:
            post_bad += 1
            if (not record) or post_bad >= 12:
                break

        pa.copy_(act)
        feed.advance(aux, qj)
        hist = torch.cat([hist[:, 1:], rep.proprio(rs, pa, noisy=False)[:, None, :]], dim=1)

    return ok, cliff, traj_q, traj_dep


def render_h2h_constrained(
    actor_a,
    actor_b,
    sim: SvmBoxSim24V3,
    rep: GenCoordRep,
    cam: TorsoDepthCameraV4,
    bank: ConstrainedBankV5,
    trial_idx: int,
    label_a: str,
    label_b: str,
    title: str,
    out_mp4: Path,
    device: torch.device,
) -> tuple[bool, bool]:
    oka, cla, qa, da = rollout_constrained_single(actor_a, sim, rep, cam, bank, trial_idx, device, record=True)
    okb, clb, qb, db = rollout_constrained_single(actor_b, sim, rep, cam, bank, trial_idx, device, record=True)

    cat = int(bank.cats[trial_idx].item())
    bn = bank.boxes[trial_idx].detach().cpu().numpy()
    n_wps = int(bank.n_wps[trial_idx].item())
    fin = bank.wp_xyz[trial_idx, n_wps - 1].detach().cpu().numpy()

    m = sim.robot.model
    d = mujoco.MjData(m)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 560)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), 372)
    bgids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{i}") for i in range(MAX_BOXES_V4)]
    for i, gid in enumerate(bgids):
        if gid >= 0:
            m.geom_pos[gid] = bn[i, 0:3]
            m.geom_size[gid] = 0.5 * bn[i, 7:10]
            top_z = bn[i, 2] + 0.5 * bn[i, 9]
            if bn[i, 2] < -100:
                m.geom_rgba[gid] = [0.2, 0.2, 0.2, 0.0]
            elif cat == 5 and top_z > Z_BASE_V5 + 1.8 * MC_BLOCK_M:
                # Cliffside solid wall
                m.geom_rgba[gid] = [0.58, 0.44, 0.34, 1.0]
            elif abs(bn[i, 0] - fin[0]) <= 0.5 * bn[i, 7] + 0.05 and abs(bn[i, 1] - fin[1]) <= 0.5 * bn[i, 8] + 0.05 and abs(top_z - fin[2]) < 0.08:
                # Goal pad tint
                m.geom_rgba[gid] = [0.20, 0.64, 0.56, 1.0]
            else:
                m.geom_rgba[gid] = [0.24, 0.50, 0.74, 1.0]

    renderer = mujoco.Renderer(m, height=372, width=560)
    rcam = mujoco.MjvCamera()
    rcam.distance = 5.4 if cat == 4 else 4.6
    rcam.elevation = -32.0 if cat == 4 else -26.0
    rcam.azimuth = 138.0 if cat == 4 else 130.0

    T = max(len(qa), len(qb), 1)
    frames = []
    for k in range(T):
        canvas = Image.new("RGB", (1120, 400), (10, 14, 20))
        drw = ImageDraw.Draw(canvas)
        for q_seq, d_seq, lbl, ok, cl, x0 in [
            (qa, da, label_a, oka, cla, 0),
            (qb, db, label_b, okb, clb, 560),
        ]:
            ki = min(k, len(q_seq) - 1)
            qp = q_seq[ki]
            dp = d_seq[ki]
            done_now = k >= len(q_seq) - 1
            d.qpos[:36] = qp
            mujoco.mj_forward(m, d)
            rcam.lookat[:] = [qp[0] + 0.35, qp[1], max(0.90, qp[2] - 0.15)]
            renderer.update_scene(d, camera=rcam)
            # Draw small bright goal beacon ring on final waypoint
            scn = renderer.scene
            if scn.ngeom < scn.maxgeom:
                mujoco.mjv_initGeom(
                    scn.geoms[scn.ngeom],
                    mujoco.mjtGeom.mjGEOM_CYLINDER,
                    np.array([0.22, 0.02, 0.0], dtype=np.float64),
                    np.array([float(fin[0]), float(fin[1]), float(fin[2]) + 0.02], dtype=np.float64),
                    np.eye(3, dtype=np.float64).ravel(),
                    np.array([0.20, 0.96, 0.52, 0.85], dtype=np.float32),
                )
                scn.ngeom += 1
            rgb = renderer.render().copy()
            dv = np.clip((0.5 - dp) * 255.0, 0, 255).astype(np.uint8)
            dim = Image.fromarray(dv).resize((148, 98), Image.NEAREST).convert("RGB")
            pim = Image.fromarray(rgb)
            pim.paste(dim, (560 - 156, 8))
            canvas.paste(pim, (x0, 28))
            status = "PASS" if ok else ("CLIFF" if cl else "FAIL")
            col = (100, 240, 165) if ok else (245, 115, 125)
            tag = " [END]" if (done_now and k > len(q_seq)) else ""
            drw.text((x0 + 10, 7), f"{lbl} | {title} | {status}{tag} | z={qp[2]:.2f}m", fill=col)
        frames.append(np.asarray(canvas))
    renderer.close()
    _save_mp4(frames, out_mp4, fps=25)
    _save_sheet(frames, out_mp4.with_name(out_mp4.stem + "_sheet.jpg"), n_cols=3, n_rows=4)
    return oka, okb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default="/dev/shm/svm_v5_constrained/eval_final_v5.json")
    ap.add_argument("--cand", action="append", default=[], help="name=path pairs")
    ap.add_argument("--ood-names", default="ZS,T400_GOLD", help="comma-separated names + auto top-2")
    ap.add_argument("--skip-php", action="store_true")
    ap.add_argument("--skip-ood", action="store_true")
    ap.add_argument("--bench-cpu", default="", help="ckpt path to benchmark CPU latency")
    ap.add_argument("--render-a", default="", help="baseline ckpt path")
    ap.add_argument("--render-b", default="", help="candidate ckpt path")
    ap.add_argument("--render-label-b", default="V5_CON")
    ap.add_argument("--render-dir", default="/dev/shm/svm_v5_constrained/renders")
    ap.add_argument("--vram-frac", type=float, default=0.48)
    ap.add_argument("--nworld", type=int, default=256)
    ap.add_argument("--revo2-hands", action="store_true")
    args = ap.parse_args()

    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    dev = torch.device("cuda:0")
    sim = SvmBoxSim24V3(args.nworld, device="cuda:0", revo2_hands=args.revo2_hands)
    sim_php = sim if args.nworld <= 128 else SvmBoxSim24V3(128, device="cuda:0", revo2_hands=args.revo2_hands)
    assert not bool(sim.robot.model.eq_active0.any()), f"Active eq: {sim.robot.model.eq_active0}"
    nu = sim.robot.nu
    body_names, joint_names, _ = extract_robot_names(sim.robot.model, nu)
    fk = DiffFK(sim.robot.model, body_names, joint_names).to(dev)
    cam = TorsoDepthCameraV4(body_names, fk).to(dev)
    rep = GenCoordRep(nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(dev)
    mg_dim = NUM_GOAL_FRAMES * (2 * nu + 9)
    init_qpos_np = np.asarray(sim.robot.init_qpos[:36], dtype=np.float32)

    eval_con = build_constrained_bank_v5(init_qpos_np, num_per_cat=24, seed=20261218, device=dev, width_scale=1.0, gap_scale=1.0, hard_tread_prob=0.30)
    eval_mc5 = build_mc_scenario_bank(init_qpos_np, num_per_cat=24, seed=20261216, device=dev)

    if args.cand:
        ds_test = None if args.skip_php else OfficialPHP5SplitDataset(ROOT, body_names, "test", device=dev)
        report: dict = {"nworld": args.nworld, "candidates": {}, "ood_detail": {}}
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for spec in args.cand:
            name, path = spec.split("=", 1)
            p = Path(path)
            if not p.is_file():
                print(f"[SKIP] {name}: missing {path}", flush=True)
                continue
            actor, ck = load_v4_actor(str(p), rep.proprio_dim, mg_dim, nu, dev)
            actor.eval()
            mc_it = int(ck.get("mc_iter", -1))

            torch.manual_seed(101)
            c_nom = evaluate_constrained_bank(actor, sim, rep, cam, eval_con, dev, cam_lag=3, noisy_cam=False, seed_noise=999)
            torch.manual_seed(202)
            c_n3 = evaluate_constrained_bank(actor, sim, rep, cam, eval_con, dev, cam_lag=3, noisy_cam=True, seed_noise=1001)
            torch.manual_seed(123)
            m_nom = evaluate_mc_bank(actor, sim_php, rep, cam, eval_mc5, dev, cam_lag=3, noisy_cam=False)
            torch.manual_seed(456)
            m_n4 = evaluate_mc_bank(actor, sim_php, rep, cam, eval_mc5, dev, cam_lag=4, noisy_cam=True)

            php = {}
            if ds_test is not None:
                for sname, kw in SUITES_FAST:
                    r = run_condition(actor, sim_php, rep, cam, ds_test, dev, **kw)
                    php[sname] = round(float(r["pct"]), 2)

            report["candidates"][name] = {
                "path": str(p),
                "mc_iter": mc_it,
                "con6_nom": c_nom,
                "con6_noisy": c_n3,
                "mc5_nom": m_nom,
                "mc5_noisy4": m_n4,
                "php_fast": php,
            }
            cats = " ".join(f"{k.replace('c_','').replace('_1blk','')[:5]}={v['succ_pct']:.0f}" for k, v in c_nom["by_cat"].items())
            pstr = f" | PHP clk={php['primary_clock']:5.1f}% cmd={php['primary_commander']:5.1f}% hide={php['hide_boxes_gate']:4.1f}%" if php else ""
            print(
                f"[{time.time()-t0:5.1f}s] {name:12s} (it={mc_it:3d}) | "
                f"CON6 nom={c_nom['mean_succ_pct']:5.2f}% n3={c_n3['mean_succ_pct']:5.2f}% ({cats}) | "
                f"MC5 nom={m_nom['mean_succ_pct']:5.2f}% n4={m_n4['mean_succ_pct']:5.2f}%{pstr}",
                flush=True,
            )
            out_p.write_text(json.dumps(report, indent=2))
            del actor
            torch.cuda.empty_cache()

        if (not args.skip_php) and (not args.skip_ood) and ds_test is not None:
            want = [x.strip() for x in args.ood_names.split(",") if x.strip()]
            scored = []
            for nm, e in report["candidates"].items():
                if nm not in ("ZS", "T400_GOLD"):
                    cavg = 0.5 * (e["con6_nom"]["mean_succ_pct"] + e["con6_noisy"]["mean_succ_pct"])
                    mavg = 0.5 * (e["mc5_nom"]["mean_succ_pct"] + e["mc5_noisy4"]["mean_succ_pct"])
                    scored.append((0.75 * cavg + 0.25 * mavg, nm))
            scored.sort(reverse=True)
            for _, nm in scored[:2]:
                if nm not in want:
                    want.append(nm)
            print(f"[EVAL] Running 5-suite PHP-5 OOD on: {want}", flush=True)
            for nm in want:
                if nm not in report["candidates"]:
                    continue
                path = report["candidates"][nm]["path"]
                actor, _ = load_v4_actor(path, rep.proprio_dim, mg_dim, nu, dev)
                actor.eval()
                od = {}
                for sname, kw in SUITES_OOD:
                    r = run_condition(actor, sim_php, rep, cam, ds_test, dev, **kw)
                    od[sname] = round(float(r["pct"]), 2)
                od["ood5_mean"] = round(float(np.mean(list(od.values()))), 2)
                report["ood_detail"][nm] = od
                print(
                    f"[{time.time()-t0:5.1f}s] OOD {nm:12s}: mean={od['ood5_mean']:5.2f}% | "
                    + " ".join(f"{k[4:]}={v:.1f}" for k, v in od.items() if k != "ood5_mean"),
                    flush=True,
                )
                out_p.write_text(json.dumps(report, indent=2))
                del actor
                torch.cuda.empty_cache()

        if args.bench_cpu:
            report["cpu_latency"] = bench_cpu_latency(args.bench_cpu)
            print(f"[CPU_LAT] {report['cpu_latency']}", flush=True)
            out_p.write_text(json.dumps(report, indent=2))

    if args.render_a and args.render_b:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        actor_a, _ = load_v4_actor(args.render_a, rep.proprio_dim, mg_dim, nu, dev)
        actor_b, _ = load_v4_actor(args.render_b, rep.proprio_dim, mg_dim, nu, dev)
        actor_a.eval()
        actor_b.eval()

        # Fast batched per-trial pass/fail scan (avoids 288 sequential rollouts!)
        @torch.no_grad()
        def _batched_pass(actor_x):
            M = int(eval_con.boxes.shape[0])
            ids = torch.arange(M, device=dev)
            boxes = eval_con.boxes.clone()
            sim.set_world_boxes(ids, boxes)
            sim.randomise_dr(ids, torch.ones(M, device=dev), torch.ones(M, device=dev))
            sim.qpos[ids, :36] = eval_con.qpos0
            sim.qvel[ids, :35] = 0.0
            sim.ctrl[ids, :nu] = eval_con.qpos0[:, 7:36]
            with wp.ScopedDevice(sim.device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
                mjw.kinematics(sim.m, sim.d)
            rpos, rquat, rlv, rav, qj, vj = [t[:M] for t in sim.get_state_parts()]
            aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
            pa = torch.zeros(M, nu, device=dev)
            hist = rep.proprio(rs, pa, noisy=False)[:, None, :].expand(M, actor_x.history_len, -1).clone()
            feed = LagSensorFeedV4(lag=(3, 3))
            feed.begin(aux[:, None, :].expand(M, 4, -1), qj[:, None, :].expand(M, 4, -1))
            emap = CausalDepthEgoMapV4(M, device=dev) if actor_x.use_egomap else None
            if emap is not None:
                emap.reset(ids, aux[:, :2])
            eye = torch.eye(DIRECTION_DIM, device=dev)
            wp_i = torch.zeros(M, dtype=torch.long, device=dev)
            hc = torch.zeros(M, dtype=torch.long, device=dev)
            fs = torch.zeros(M, dtype=torch.long, device=dev)
            actv = torch.ones(M, dtype=torch.bool, device=dev)
            succ = torch.zeros(M, dtype=torch.bool, device=dev)
            fin = eval_con.wp_xyz[ids, eval_con.n_wps - 1]
            fa = torch.zeros(sim.nworld, nu, device=dev)
            for st in range(int(eval_con.max_steps.max().item())):
                if not bool(actv.any()):
                    break
                cw = eval_con.wp_xyz[ids, wp_i]
                il = wp_i >= (eval_con.n_wps - 1)
                hzp = analytical_height_at_xy(boxes, rpos[:, None, :2])[:, 0]
                ci = goal_to_php_cmd_v5(rpos[:, :2], hzp, heading_of(rquat), cw, eval_con.des_speed, arrive_r=0.34, is_last_wp=il)
                ae, qe, _ = feed.read(fixed_lag=3)
                dep, zm, ve, cp, rd = cam.render(ae, qe, boxes, noisy=False)
                em = None
                if emap is not None:
                    emap.update(rpos, cp, rd, zm, ve, cam.ray_cos)
                    em = emap.query_ego(rpos, rquat)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a = actor_x.act_vision(hist, dep, eye[ci], em).float().clamp(-4.0, 4.0)
                fa[:M] = a
                sim.step(fa)
                rpos, rquat, rlv, rav, qj, vj = [t[:M] for t in sim.get_state_parts()]
                aux, rs = rep.represent(rpos, rquat, rlv, rav, qj, vj)
                hz = analytical_height_at_xy(boxes, rpos[:, None, :2])[:, 0]
                up = up_z_from_quat(rquat)
                hr = rpos[:, 2] - hz
                fs = torch.where((up < 0.12) | ((hr < 0.24) & (up < 0.42)), fs + 1, torch.zeros_like(fs))
                bad = (fs >= 16) | (up < -0.25) | (rpos[:, 2] < (eval_con.min_safe_z - 0.12))
                adv = actv & (~il) & ((cw[:, :2] - rpos[:, :2]).norm(dim=-1) < WP_ADVANCE_R) & ((hz - cw[:, 2]).abs() < 0.30)
                wp_i = torch.where(adv, (wp_i + 1).clamp(max=MAX_WPS_V5 - 1), wp_i)
                og = actv & (~bad) & (wp_i >= (eval_con.n_wps - 1)) & (up > 0.72) & (hr > 0.46) & ((fin[:, :2] - rpos[:, :2]).norm(dim=-1) < eval_con.goal_r) & ((hz - fin[:, 2]).abs() < 0.25)
                hc = torch.where(og, hc + 1, torch.zeros_like(hc))
                ok = actv & (~bad) & (hc >= eval_con.hold_req)
                succ |= ok
                actv &= ~(bad | ok | (st + 1 >= eval_con.max_steps))
                pa.copy_(a)
                feed.advance(aux, qj)
                hist = torch.cat([hist[:, 1:], rep.proprio(rs, pa, noisy=False)[:, None, :]], dim=1)
            return succ.cpu().numpy()

        pa_mask = _batched_pass(actor_a)
        pb_mask = _batched_pass(actor_b)
        manifest = []
        for ci, cname in enumerate(CONSTRAINED_CAT_NAMES_V5):
            base_idx = ci * 24
            best_idx = base_idx
            best_rank = -1
            for off in range(24):
                ti = base_idx + off
                oka, okb = bool(pa_mask[ti]), bool(pb_mask[ti])
                rank = 3 if (okb and not oka) else (2 if (okb and oka) else (1 if (not okb and not oka) else 0))
                if rank > best_rank:
                    best_rank = rank
                    best_idx = ti
                if rank == 3:
                    break
            mp4 = rdir / f"h2h_{ci}_{cname}_t{best_idx}.mp4"
            oka, okb = render_h2h_constrained(
                actor_a, actor_b, sim, rep, cam, eval_con, best_idx,
                "T400_GOLD", args.render_label_b, f"{cname} #{best_idx}", mp4, dev,
            )
            print(f"[RENDER] {mp4.name}: T400={'PASS' if oka else 'FAIL'} vs {args.render_label_b}={'PASS' if okb else 'FAIL'}", flush=True)
            manifest.append({"cat": cname, "trial": best_idx, "t400_pass": oka, "cand_pass": okb, "mp4": str(mp4), "sheet": str(mp4.with_name(mp4.stem + '_sheet.jpg'))})
        (rdir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("=== EVAL_V5_DONE ===", flush=True)


if __name__ == "__main__":
    main()
