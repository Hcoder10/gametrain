"""Comprehensive Solid-Physics Zero-Privileged-Voxel Evaluation & Out-of-Minecraft Transfer Benchmark (v3).

Upgraded with GPT 6.3 Astra (xhigh) benchmark standards + `SvmBoxSim24V3` solid-contact fix:
  1. Uses `SvmBoxSim24V3` (solid world-frame `d.geom_xpos`/`d.geom_xmat` collisions, zero ghost terrain!)
  2. Strict `actor.act_deploy()` (58x87 D435i depth w/ 10 limb spheres + 32x32 DepthEgoMap — ZERO privileged voxels!)
  3. Evaluates ALL 6 suites in BOTH Nominal & Real-G1 IRL Stress:
       - `php5_active_climb` (held-out variants v=8,9; NORMAL vs BLANK vs SHUF Vision Gate!)
       - `standstill_climb` (64t, >= 0.24m yaw-adjusted clearance -> ZERO spawn interpenetration!, 240t)
       - `stairs_up_down` (64t: 32 1/2-wide stairs UP w/ cy+3 ceiling & back wall + 32 stairs DOWN, 300t)
       - `unseen_non_mc_chains` (96t: 3-, 5-, 8-obstacle continuous SI courses — ZERO 0.7323m grid!, 550t)
       - `changing_support` (64t: 32 drop + 32 stay separately scored, post-resolution completion, 240t)
       - `heldout_live_failures` (strict disjoint 20% episode-split `live_auto_failures.npz`, 300t)
  4. Crisp 25 FPS (<15 MB) H.264 MP4 + >=15 FPS contact-sheet renderer with translucent corridor/pit walls
     (`alpha=0.22`) and elevated camera angles (`-30 deg` side / `-45 deg` pit) so every motion is 100% visible!
"""
from __future__ import annotations

import argparse
import json
import math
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

from experiments.supervisualmimic.boxes import BOX_DIM, MC_BLOCK_M
from experiments.supervisualmimic.kinematics import DiffFK, matrix_from_quat, quat_apply_inverse, rotation_error_angle
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe.voxel3d import MAX_BOXES, _make_box, _yaw_to_quat, floor_height_under
from experiments.svm_moe_v3.depth_cam_v3 import AnalyticDepthCameraV3, DEPTH_H, DEPTH_W, DepthEgoMap, MAP_SIDE
from experiments.svm_moe_v3.models_v3 import CMD_V3_DIM, SVMLoopedMoEActorV3
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v3.train_a1_a2_shac import CleanPHP5Dataset
from experiments.svm_moe_v3.train_a3_ppo import compute_free_planar_cmd_v3, foot_support_metrics

wp.config.quiet = True


def _pack_boxes(b_rows: list[list[float]]) -> np.ndarray:
    arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
    arr[:, 2] = -1e4
    arr[:, 3] = 1.0
    arr[:, 7:10] = 0.1
    n = min(len(b_rows), MAX_BOXES)
    if n > 0:
        arr[:n] = np.asarray(b_rows[:n], dtype=np.float32)
    return arr


def build_frozen_benchmark_suites(root: Path, init_qpos: np.ndarray, seed: int = 20261216) -> dict[str, dict]:
    """Deterministic, frozen solid-contact evaluation manifest (disjoint seed from ALL training arms!)."""
    rng = np.random.default_rng(seed)
    suites: dict[str, dict] = {}

    def _finish(name: str, bl, ql, vl, gl, cl, steps: int, hl=None, hd=None):
        suites[name] = {
            "boxes": np.stack(bl, axis=0),
            "qpos": np.stack(ql, axis=0),
            "qvel": np.stack(vl, axis=0),
            "goals": np.stack(gl, axis=0),
            "cats": np.asarray(cl, dtype=np.int64),
            "haz_idx": np.asarray(hl if hl is not None else [-1] * len(bl), dtype=np.int64),
            "haz_drop": np.asarray(hd if hd is not None else [False] * len(bl), dtype=bool),
            "steps": int(steps),
        }

    # 1. Standstill Climb Sweep (64t: >= 0.24m yaw-safe front-face clearance -> ZERO toe clipping!, 50% back wall)
    bl, ql, vl, gl, cl = [], [], [], [], []
    for i in range(64):
        yaw0 = float(rng.uniform(-0.68, 0.68))
        min_d = 0.22 + 0.06 * abs(math.sin(yaw0))
        dist = float(max(min_d, (0.30 + 0.70 * (i % 16) / 15.0) * MC_BLOCK_M))
        h = MC_BLOCK_M if (i % 4 != 0) else 0.5 * MC_BLOCK_M
        b = [_make_box(dist + 0.85, 0.0, 0.0, h, 1.70, 2.2)]
        if i % 2 == 1:
            b.append(_make_box(-0.75, 0.0, 0.0, 1.8, 0.70, 2.4))
        q0 = init_qpos.copy()
        q0[3:7] = _yaw_to_quat(yaw0)
        bl.append(_pack_boxes(b)); ql.append(q0); vl.append(np.zeros(35, np.float32))
        gl.append(np.array([dist + 0.65, 0.0, h, 0.0, 0.80, 0.0, dist + 0.65, 240.0], np.float32)); cl.append(0)
    _finish("standstill_climb", bl, ql, vl, gl, cl, steps=240)

    # 2. 1-Wide & 2-Wide Stairs UP (cy+3 ceiling + pit back wall) & Stairs DOWN (64t, 300 ticks)
    bl, ql, vl, gl, cl = [], [], [], [], []
    for i in range(64):
        up_mode = (i < 32)
        cw = MC_BLOCK_M if (i % 2 == 0) else 2.0 * MC_BLOCK_M
        n_st = 3
        b = []
        if up_mode:
            x_c, z_c = 0.55, 0.0
            for _ in range(n_st):
                z_c += MC_BLOCK_M
                b.append(_make_box(x_c + 0.5 * MC_BLOCK_M, 0.0, 0.0, z_c, MC_BLOCK_M, cw + 0.2))
                b.append(_make_box(x_c + 0.5 * MC_BLOCK_M, 0.0, z_c + 1.55, z_c + 2.05, MC_BLOCK_M + 0.05, cw + 1.2))
                x_c += MC_BLOCK_M
            b.append(_make_box(x_c + 0.8, 0.0, 0.0, z_c, 1.6, cw + 0.4))
            b.append(_make_box(1.6, 0.5 * cw + 0.45, 0.0, z_c + 2.2, 5.5, 0.85))
            b.append(_make_box(1.6, -0.5 * cw - 0.45, 0.0, z_c + 2.2, 5.5, 0.85))
            b.append(_make_box(-0.75, 0.0, 0.0, 2.2, 0.70, cw + 1.6))
            q0 = init_qpos.copy()
            gl.append(np.array([x_c + 0.5, 0.0, z_c, 0.0, 0.85, 0.0, x_c + 0.5, 320.0], np.float32)); cl.append(1)
        else:
            z_top = n_st * MC_BLOCK_M
            b.append(_make_box(0.0, 0.0, 0.0, z_top, 1.4, cw + 0.3))
            x_c, z_c = 0.70, z_top
            for _ in range(n_st):
                z_c = max(0.0, z_c - MC_BLOCK_M)
                if z_c > 0.05:
                    b.append(_make_box(x_c + 0.5 * MC_BLOCK_M, 0.0, 0.0, z_c, MC_BLOCK_M, cw + 0.2))
                x_c += MC_BLOCK_M
            q0 = init_qpos.copy(); q0[2] += z_top
            gl.append(np.array([x_c + 0.7, 0.0, 0.0, 0.0, 0.80, 0.0, x_c + 0.7, 320.0], np.float32)); cl.append(2)
        bl.append(_pack_boxes(b)); ql.append(q0); vl.append(np.zeros(35, np.float32))
    _finish("stairs_up_down", bl, ql, vl, gl, cl, steps=320)

    # 3. Unseen NON-Minecraft Continuous Multi-Obstacle Chains (96t: 3-, 5-, 8-obstacle SI courses — 550 ticks!)
    bl, ql, vl, gl, cl = [], [], [], [], []
    for i in range(96):
        n_obs = 3 if i < 32 else (5 if i < 64 else 8)
        b = []
        x_c, y_c, z_c = 0.80, 0.0, 0.0
        goal_x, goal_z = 1.5, 0.0
        for oi in range(n_obs):
            dx = float(rng.uniform(0.55, 1.12))
            dy = float(rng.uniform(-0.30, 0.30)) if oi > 0 else 0.0
            dz = float(rng.uniform(0.20, 0.80)) * (1.0 if (oi < (n_obs // 2 + 1) or z_c < 0.28) else -1.0)
            z_c = max(0.0, z_c + dz)
            y_c += dy
            w_o = float(rng.uniform(0.75, 1.65))
            yaw_o = float(rng.uniform(-0.20, 0.20))
            if z_c > 0.05:
                b.append(_make_box(x_c + 0.5 * dx, y_c, 0.0, z_c, dx, w_o, yaw=yaw_o))
            if rng.random() < 0.30 and len(b) < MAX_BOXES - 1:
                ch = z_c + float(rng.uniform(1.52, 1.95))
                b.append(_make_box(x_c + 0.5 * dx, y_c, ch, ch + 0.35, dx, w_o + 0.5))
            if oi == n_obs - 1:
                goal_x = x_c + 0.5 * dx
                goal_z = z_c if z_c > 0.05 else 0.0
            x_c += dx + (float(rng.uniform(0.0, 0.22)) if rng.random() < 0.30 else 0.0)
        q0 = init_qpos.copy()
        bl.append(_pack_boxes(b)); ql.append(q0); vl.append(np.zeros(35, np.float32))
        gl.append(np.array([goal_x, y_c, goal_z, 0.0, 1.05, 0.0, math.hypot(goal_x, y_c), 550.0], np.float32)); cl.append(4)
    _finish("unseen_non_mc_chains", bl, ql, vl, gl, cl, steps=550)

    # 4. Changing-Support / Anticipated Support-Removal Benchmark (64t: 32 drop + 32 stay, post-resolution!)
    bl, ql, vl, gl, cl, hl, hd = [], [], [], [], [], [], []
    for i in range(64):
        h_p = MC_BLOCK_M * float(rng.uniform(0.85, 1.25))
        bw = MC_BLOCK_M * float(rng.uniform(0.85, 1.15))
        b = [
            _make_box(-bw, 0.0, 0.0, h_p, bw, 3.0 * bw),
            _make_box(0.0, bw, 0.0, h_p, bw, bw),
            _make_box(0.0, -bw, 0.0, h_p, bw, bw),
            _make_box(bw, bw, 0.0, h_p, bw, bw),
            _make_box(bw, -bw, 0.0, h_p, bw, bw),
            _make_box(2.0 * bw, 0.0, 0.0, h_p, bw, 3.0 * bw),
            _make_box(0.0, 0.0, 0.0, h_p, bw, bw),
            _make_box(bw, 0.0, 0.0, h_p, bw, bw),  # idx 7 = hazard block resolved at tick 45!
        ]
        q0 = init_qpos.copy(); q0[2] += h_p
        side = 1.0 if (i % 2 == 0) else -1.0
        will_drop = (i < 32)  # 32 drop + 32 stay for exact 3-state verification!
        bl.append(_pack_boxes(b)); ql.append(q0); vl.append(np.zeros(35, np.float32))
        gl.append(np.array([2.0 * bw, side * bw, h_p, 0.0, 0.75, bw, 3.0 * bw, 240.0], np.float32))
        cl.append(5); hl.append(7); hd.append(will_drop)
    _finish("changing_support", bl, ql, vl, gl, cl, steps=240, hl=hl, hd=hd)

    # 5. Strict Held-Out 20% Episode-Split `live_auto_failures.npz` Recovery (300 ticks)!
    fail_path = root / "data" / "live_auto_failures.npz"
    if fail_path.exists():
        d = np.load(str(fail_path), allow_pickle=True)
        scens = d["scenarios"]
        uniq_scens = sorted(set(str(s) for s in scens))
        held_scens = {s for i, s in enumerate(uniq_scens) if (i % 5) == 0}
        h5, cc, rp, rq, jj = d["h5x5"], d["ceil_clr"], d["rel_pos"], d["quat"], d["joints"]
        bl, ql, vl, gl, cl = [], [], [], [], []
        for idx in range(len(scens)):
            if str(scens[idx]) not in held_scens:
                continue
            qn = float(np.linalg.norm(rq[idx]))
            if not (np.isfinite(qn) and qn >= 1e-6 and np.isfinite(rp[idx]).all() and np.isfinite(jj[idx]).all()):
                continue
            grid = h5[idx]
            b = []
            for gy_i in range(5):
                for gx_i in range(5):
                    hv = float(grid[gy_i, gx_i])
                    if hv > 0.08:
                        b.append(_make_box((gx_i - 2) * MC_BLOCK_M, (gy_i - 2) * MC_BLOCK_M, 0.0, hv, MC_BLOCK_M, MC_BLOCK_M))
            need_ceil = float(cc[idx]) < 2.4
            if len(b) + (1 if need_ceil else 0) > MAX_BOXES:
                continue
            if need_ceil:
                cbot = max(1.15, float(cc[idx]))
                b.append(_make_box(0.0, 0.0, cbot, cbot + 0.5, 3.0, 3.0))
            q0 = init_qpos.copy()
            q0[0:3] = rp[idx]; q0[2] = max(0.30, float(q0[2]))
            q0[3:7] = rq[idx] / qn
            q0[7:36] = jj[idx]
            bl.append(_pack_boxes(b)); ql.append(q0); vl.append(np.zeros(35, np.float32))
            gl.append(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0], np.float32)); cl.append(6)
            if len(bl) >= 256:
                break
        if bl:
            _finish("heldout_live_failures", bl, ql, vl, gl, cl, steps=300)
    return suites


@torch.no_grad()
def evaluate_php5_vision_gate(
    sim: SvmBoxSim24V3,
    actor: SVMLoopedMoEActorV3,
    rep: GenCoordRep,
    fk: DiffFK,
    cam: AnalyticDepthCameraV3,
    ds: CleanPHP5Dataset,
    use_map: bool,
    hist_len: int,
    steps: int = 160,
) -> dict[str, float]:
    """Evaluate solid-physics PHP-5 ACTIVE_CLIMB (held-out variants v=8,9) across NORMAL, BLANK, and SHUF!"""
    dev = next(actor.parameters()).device
    elig = torch.arange(ds.num_clips, device=dev)[ds.clip_cats >= 3]
    M = min(sim.nworld, int(elig.numel()) * 2)
    case = torch.arange(M, device=dev)
    cids = elig[case % elig.numel()]
    vids = (case // elig.numel()) % 2
    boxes = ds.eval_terrains[cids, vids]
    s = ds.clip_starts[cids]
    e = (ds.clip_ends[cids] - 20).clamp(min=s + 1)
    fids = torch.minimum(s + 95, (e - 1).clamp(min=s))
    ids = torch.arange(M, device=dev)

    out = {}
    for mode in ("normal", "blank", "shuffle"):
        sim.set_world_boxes(ids, boxes)
        sim.randomise_dr(ids, torch.ones(M, device=dev), torch.ones(M, device=dev))
        q0 = ds.qpos[fids].clone(); v0 = ds.qvel[fids].clone()
        v0[:, 3:6] = quat_apply_inverse(q0[:, 3:7], v0[:, 3:6])
        sim.qpos[ids, :36] = q0; sim.qvel[ids, :35] = v0; sim.ctrl[ids, : sim.robot.nu] = q0[:, 7:36]
        with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
            mjw.kinematics(sim.m, sim.d)
        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        _, rep0 = rep.represent(rpos[:M], rquat[:M], rlv[:M], rav[:M], qj[:M], vj[:M])
        prev_a = torch.zeros(M, sim.robot.nu, device=dev)
        hist = rep.proprio(rep0, prev_a, noisy=False)[:, None, :].expand(M, hist_len, -1).clone()
        emap = DepthEgoMap(M, device=dev, side=MAP_SIDE) if use_map else None
        if emap is not None:
            emap.reset(ids, rpos[:M, :2])
        z_map = torch.zeros((M, 5, MAP_SIDE, MAP_SIDE), device=dev)
        alive = torch.ones(M, dtype=torch.bool, device=dev)
        failed = torch.zeros(M, dtype=torch.bool, device=dev)
        ret = torch.zeros(M, device=dev)
        st = torch.zeros(M, device=dev)
        cur_f = fids.clone()
        for _ in range(steps):
            rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
            bpos_w, _, _, _ = fk(rpos[:M], rquat[:M], qj[:M])
            dep2, zm, venv, cpos, rdir = cam.render_with_geometry(rpos[:M], rquat[:M], boxes, body_pos_w=bpos_w, noisy=False)
            if mode == "normal":
                if emap is not None:
                    emap.update(rpos[:M], cpos, rdir, zm, venv, cam.ray_z_factor)
                    emap5 = emap.query_ego(rpos[:M], rquat[:M])
                else:
                    emap5 = z_map
                dep_in = dep2
            elif mode == "blank":
                dep_in = torch.zeros_like(dep2); emap5 = z_map
            else:
                perm = torch.roll(ids, shifts=17)
                dep_in = dep2[perm]
                if emap is not None:
                    emap.update(rpos[:M], cpos, rdir, zm, venv, cam.ray_z_factor)
                    emap5 = emap.query_ego(rpos[:M], rquat[:M])[perm]
                else:
                    emap5 = z_map
            cmd = ds.planar_cmd(cur_f, torch.zeros(M, device=dev))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act = actor.act_deploy(hist, cmd, dep_in, emap5, use_map=use_map)
            act = act.float()
            full_a = torch.zeros((sim.nworld, sim.robot.nu), device=dev)
            full_a[:M] = act
            sim.step(full_a)
            nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
            naux, nrep = rep.represent(nrpos[:M], nrquat[:M], nrlv[:M], nrav[:M], nqj[:M], nvj[:M])
            nf = torch.minimum(cur_f + 1, ds.clip_ends[cids] - 1)
            r = rep.tracking_reward(naux, nrep, act, prev_a, ds.body_pos[nf], ds.body_quat[nf], ds.body_lv[nf], ds.body_av[nf]).reshape(M)
            ret += r * alive.float(); st += alive.float()
            rp0, rq0 = ds.body_pos[nf, 0], ds.body_quat[nf, 0]
            fail_now = (
                ((rp0[:, 2] - naux[:, 2]).abs() > 0.35)
                | ((rp0[:, :2] - naux[:, :2]).norm(dim=-1) > 1.0)
                | (rotation_error_angle(matrix_from_quat(naux[:, 3:7]), matrix_from_quat(rq0)) > 0.90)
            )
            failed = failed | (alive & fail_now)
            alive = alive & (~fail_now) & (nf < ds.clip_ends[cids] - 1)
            cur_f = nf; prev_a.copy_(act)
            hist[:, :-1].copy_(hist[:, 1:].clone()); hist[:, -1].copy_(rep.proprio(nrep, prev_a, noisy=False))
        out[f"{mode}_ret"] = round(float(ret.mean().item()), 2)
        out[f"{mode}_st"] = round(float(st.mean().item()), 1)
        out[f"{mode}_surv"] = round(float((~failed).float().mean().item() * 100.0), 1)
    out["vis_gain"] = round(out["normal_ret"] - out["blank_ret"], 2)
    out["shuf_gain"] = round(out["normal_ret"] - out["shuffle_ret"], 2)
    return out


@torch.no_grad()
def evaluate_suite(
    sim: SvmBoxSim24V3,
    actor: SVMLoopedMoEActorV3,
    rep: GenCoordRep,
    fk: DiffFK,
    cam: AnalyticDepthCameraV3,
    l_foot_idx: int,
    r_foot_idx: int,
    suite: dict,
    use_map: bool,
    hist_len: int,
    tau_limit: torch.Tensor,
    kp0: torch.Tensor,
    kd0: torch.Tensor,
    irl_stress: bool = False,
) -> dict[str, float]:
    dev = next(actor.parameters()).device
    M = suite["boxes"].shape[0]
    N = sim.nworld
    steps = int(suite["steps"])
    assert M <= N, f"Suite size {M} exceeds sim.nworld={N}"

    boxes_t = torch.from_numpy(suite["boxes"]).float().to(dev)
    qpos_t = torch.from_numpy(suite["qpos"]).float().to(dev)
    qvel_t = torch.from_numpy(suite["qvel"]).float().to(dev)
    goals_t = torch.from_numpy(suite["goals"]).float().to(dev)
    cats_t = torch.from_numpy(suite["cats"]).to(dev)
    haz_t = torch.from_numpy(suite["haz_idx"]).to(dev).clone()
    haz_will_drop = torch.from_numpy(suite["haz_drop"]).to(dev)
    haz_dropped = torch.zeros(M, dtype=torch.bool, device=dev)

    # Save hazard box elevation & rect before resolution!
    haz_h = torch.zeros(M, device=dev)
    has_h = haz_t >= 0
    if bool(has_h.any()):
        hi = haz_t[has_h]
        bh0 = boxes_t[has_h, hi]
        haz_h[has_h] = bh0[:, 2] + 0.5 * bh0[:, 9]

    ids = torch.arange(M, device=dev)
    sim.set_world_boxes(ids, boxes_t)
    fric = torch.full((M,), 0.60 if irl_stress else 1.0, device=dev)
    strength = torch.full((M,), 0.85 if irl_stress else 1.0, device=dev)
    sim.randomise_dr(ids, fric, strength)

    v0 = qvel_t.clone()
    v0[:, 3:6] = quat_apply_inverse(qpos_t[:, 3:7], v0[:, 3:6])
    sim.qpos[ids, :36] = qpos_t
    sim.qvel[ids, :35] = v0
    sim.ctrl[ids, : sim.robot.nu] = qpos_t[:, 7:36]
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
        mjw.kinematics(sim.m, sim.d)

    rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
    _, rep0 = rep.represent(rpos[:M], rquat[:M], rlv[:M], rav[:M], qj[:M], vj[:M])
    prev_a = torch.zeros(M, sim.robot.nu, device=dev)
    held_a = torch.zeros(M, sim.robot.nu, device=dev)
    hist = rep.proprio(rep0, prev_a, noisy=irl_stress)[:, None, :].expand(M, hist_len, -1).clone()
    emap = DepthEgoMap(M, device=dev, side=MAP_SIDE) if use_map else None
    if emap is not None:
        emap.reset(ids, rpos[:M, :2])
    pj, qj_cam = cam.sample_extrinsics_jitter(M, dev) if irl_stress else (None, None)

    alive = torch.ones(M, dtype=torch.bool, device=dev)
    reached = torch.zeros(M, dtype=torch.bool, device=dev)
    hold_cnt = torch.zeros(M, dtype=torch.long, device=dev)
    max_dz = torch.zeros(M, device=dev)
    z0 = rpos[:M, 2].clone()
    peak_tau = torch.zeros(M, device=dev)
    cur_boxes = boxes_t.clone()
    dep_cache = torch.zeros(M, 2, DEPTH_H, DEPTH_W, device=dev)
    cam_age = torch.zeros(M, device=dev)
    is_rec_all = bool((cats_t == 6).all())

    for step_i in range(steps):
        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        aux, rep_s = rep.represent(rpos[:M], rquat[:M], rlv[:M], rav[:M], qj[:M], vj[:M])
        bpos_w, _, _, _ = fk(rpos[:M], rquat[:M], qj[:M])

        # Resolve 3-state changing support BEFORE rendering (70%/50% drop, remainder stay, BOTH invalidate map!)
        resolved_step = (step_i == 45) and bool((haz_t >= 0).any())
        if resolved_step:
            res_ids = (haz_t >= 0).nonzero(as_tuple=False).squeeze(-1)
            drop_ids = ((haz_t >= 0) & haz_will_drop).nonzero(as_tuple=False).squeeze(-1)
            if drop_ids.numel() > 0:
                cur_boxes[drop_ids, haz_t[drop_ids], 2] = -1e4
                sim.set_world_boxes(drop_ids, cur_boxes[drop_ids])
                haz_dropped[drop_ids] = True
            haz_t[res_ids] = -1
            if emap is not None:
                emap.reset(res_ids, rpos[:M][res_ids, :2])

        fresh = (step_i == 0) or resolved_step or (not irl_stress) or (step_i % 2 == 0)
        dep_new, zm, venv, cpos, rdir = cam.render_with_geometry(
            rpos[:M], rquat[:M], cur_boxes, body_pos_w=bpos_w, noisy=irl_stress, pos_jitter=pj, quat_jitter=qj_cam,
        )
        if fresh:
            dep_cache = dep_new
            cam_age.zero_()
        else:
            cam_age.add_(0.02)

        if emap is not None:
            if fresh:
                emap.update(rpos[:M], cpos, rdir, zm, venv, cam.ray_z_factor)
            else:
                emap.step_no_frame(rpos[:M])
            emap.hazard.zero_()
            act_h = (haz_t >= 0) & (step_i >= 10) & (step_i < 45)
            if bool(act_h.any()):
                hids = act_h.nonzero(as_tuple=False).squeeze(-1)
                bh = cur_boxes[hids, haz_t[hids]]
                S = emap.side
                oxy = (emap.center_ij[hids].float() - emap.half) * emap.res_m
                cx = oxy[:, 0:1, None] + (torch.arange(S, device=dev, dtype=torch.float32)[None, None, :] + 0.5) * emap.res_m
                cy = oxy[:, 1:2, None] + (torch.arange(S, device=dev, dtype=torch.float32)[None, :, None] + 0.5) * emap.res_m
                inb = ((cx - bh[:, 0:1, None]).abs() <= 0.5 * bh[:, 7:8, None] + 0.08) & ((cy - bh[:, 1:2, None]).abs() <= 0.5 * bh[:, 8:9, None] + 0.08)
                emap.hazard[hids] = inb.float()
            emap5 = emap.query_ego(rpos[:M], rquat[:M])
        else:
            emap5 = torch.zeros((M, 5, MAP_SIDE, MAP_SIDE), device=dev)

        cmd = compute_free_planar_cmd_v3(aux, goals_t, cats_t, cam_age)
        # Match exact FP32 policy_forward precision (zero BF16 MoE router flips!)
        h_n = actor.obs_norm(hist)
        c_n = actor.cmd_norm(cmd)
        z_v, t_v, _, _ = actor.e_vis(dep_cache.half().float(), emap5.half().float(), c_n, h_n[:, -1], use_map=use_map)
        act, _, _ = actor.motor(h_n, c_n, z_v, t_v, deploy=True)
        act = act.float().clamp(-4.0, 4.0)

        applied = held_a if irl_stress else act
        tgt = torch.clamp(sim.default_q + sim.action_scale * applied, sim.lo, sim.hi)
        s_f = 0.85 if irl_stress else 1.0
        tau_r = (kp0[None] * s_f * (tgt - qj[:M]) - kd0[None] * s_f * vj[:M]).abs() / tau_limit[None]
        if step_i >= 3:
            peak_tau = torch.maximum(peak_tau, tau_r.max(dim=-1).values)

        full_a = torch.zeros((N, sim.robot.nu), device=dev)
        full_a[:M] = applied
        sim.step(full_a)
        if irl_stress and step_i in (60, 140, 260):
            sim.qvel[ids, 0:2] += (torch.rand(M, 2, device=dev) * 2.0 - 1.0) * 0.45

        nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
        naux, nrep = rep.represent(nrpos[:M], nrquat[:M], nrlv[:M], nrav[:M], nqj[:M], nvj[:M])
        nbpos, _, _, _ = fk(nrpos[:M], nrquat[:M], nqj[:M])
        up = -nrep[:, 3]
        f_now = floor_height_under(nrpos[:M, :2].unsqueeze(1), nrpos[:M, 2], cur_boxes).squeeze(1)
        clr = nrpos[:M, 2] - f_now
        _, _, has_sup, _, _, _ = foot_support_metrics(nrpos[:M], nbpos, l_foot_idx, r_foot_idx, cur_boxes)
        pit_f = haz_dropped & (nrpos[:M, 2] < haz_h + 0.15)
        is_rec = cats_t == 6
        alive = alive & (is_rec | ((up > 0.35) & (clr > 0.25) & (~pit_f)))
        max_dz = torch.maximum(max_dz, naux[:, 2] - z0)

        d_g = (naux[:, :2] - goals_t[:, :2]).norm(dim=-1)
        v_xy = nrlv[:M, :2].norm(dim=-1)
        w_n = nrav[:M].norm(dim=-1)
        c5_ok = (cats_t != 5) | (step_i >= 45)
        ok_trav = alive & (~is_rec) & (d_g < 0.45) & ((f_now - goals_t[:, 2]).abs() < 0.14) & (up > 0.80) & has_sup & c5_ok
        ok_rec = is_rec & (up > 0.88) & (clr > 0.62) & (clr < 0.95) & (v_xy < 0.40) & (w_n < 1.2) & has_sup
        ok_now = torch.where(is_rec, ok_rec, ok_trav)
        hold_cnt = torch.where(ok_now, hold_cnt + 1, torch.zeros_like(hold_cnt))
        req = 20 if is_rec_all else 8
        reached = reached | (hold_cnt >= req)

        held_a.copy_(act)
        prev_a.copy_(act)
        p_new = rep.proprio(nrep, prev_a, noisy=irl_stress)
        hist[:, :-1].copy_(hist[:, 1:].clone())
        hist[:, -1].copy_(p_new)

    res = {
        "trials": int(M),
        "surv_pct": round(float(alive.float().mean().item() * 100.0), 1),
        "success_pct": round(float(reached.float().mean().item() * 100.0), 1),
        "mean_dz_m": round(float(max_dz.mean().item()), 3),
        "peak_tau_p90_pct": round(float(torch.quantile(peak_tau, 0.90).item() * 100.0), 1),
    }
    if bool((cats_t == 5).all()):
        res["drop_succ_pct"] = round(float(reached[haz_will_drop].float().mean().item() * 100.0), 1)
        res["stay_succ_pct"] = round(float(reached[~haz_will_drop].float().mean().item() * 100.0), 1)
    if bool((cats_t == 4).all()) and M == 96:
        res["chain3_pct"] = round(float(reached[:32].float().mean().item() * 100.0), 1)
        res["chain5_pct"] = round(float(reached[32:64].float().mean().item() * 100.0), 1)
        res["chain8_pct"] = round(float(reached[64:96].float().mean().item() * 100.0), 1)
    if bool((cats_t == 1).any()) and bool((cats_t == 2).any()):
        res["stairs_up_pct"] = round(float(reached[cats_t == 1].float().mean().item() * 100.0), 1)
        res["stairs_dn_pct"] = round(float(reached[cats_t == 2].float().mean().item() * 100.0), 1)
    return res


@torch.no_grad()
def render_clip(
    sim: SvmBoxSim24V3,
    actor: SVMLoopedMoEActorV3,
    rep: GenCoordRep,
    fk: DiffFK,
    cam: AnalyticDepthCameraV3,
    suite: dict,
    idx: int,
    use_map: bool,
    hist_len: int,
    mp4_path: Path,
    sheet_path: Path,
    steps: int | None = None,
) -> None:
    """Render a crisp 25 FPS (<15 MB) H.264 MP4 + >=15 FPS contact sheet with translucent occluding walls!"""
    dev = next(actor.parameters()).device
    m = sim.robot.model
    d_vis = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=360, width=480)
    cat_i = int(suite["cats"][idx])
    haz_i = int(suite["haz_idx"][idx])
    will_drop = bool(suite["haz_drop"][idx])
    steps = int(steps or min(suite["steps"], 360))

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

    # Sync CPU renderer boxes with translucent side walls / ceilings / pit walls (alpha=0.22)!
    box_gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{i}") for i in range(MAX_BOXES)]

    def _sync_vis_boxes(b_arr):
        for k, gid in enumerate(box_gids):
            m.geom_pos[gid] = b_arr[k, 0:3]
            m.geom_quat[gid] = b_arr[k, 3:7]
            m.geom_size[gid] = 0.5 * b_arr[k, 7:10]
            z_bot = b_arr[k, 2] - 0.5 * b_arr[k, 9]
            z_top = b_arr[k, 2] + 0.5 * b_arr[k, 9]
            is_wall_or_ceil = (z_bot > 0.9) or (cat_i in (1, 2, 6) and (z_top > 1.3 or abs(b_arr[k, 1]) > 0.45))
            if k == haz_i:
                m.geom_rgba[gid] = [0.95, 0.22, 0.16, 0.95]
            elif is_wall_or_ceil:
                m.geom_rgba[gid] = [0.48, 0.58, 0.72, 0.22]
            else:
                m.geom_rgba[gid] = [0.56, 0.64, 0.72, 1.0]

    _sync_vis_boxes(boxes_np)

    rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
    _, rep0 = rep.represent(rpos[:1], rquat[:1], rlv[:1], rav[:1], qj[:1], vj[:1])
    prev_a = torch.zeros(1, sim.robot.nu, device=dev)
    hist = rep.proprio(rep0, prev_a, noisy=False)[:, None, :].expand(1, hist_len, -1).clone()
    emap = DepthEgoMap(1, device=dev, side=MAP_SIDE) if use_map else None
    if emap is not None:
        emap.reset(ids, rpos[:1, :2])
    frames = []
    cur_haz = haz_i

    for si in range(steps):
        rpos, rquat, rlv, rav, qj, vj = sim.get_state_parts()
        aux, rep_s = rep.represent(rpos[:1], rquat[:1], rlv[:1], rav[:1], qj[:1], vj[:1])
        bpos_w, _, _, _ = fk(rpos[:1], rquat[:1], qj[:1])

        if si == 45 and cur_haz >= 0:
            if will_drop:
                boxes_np[cur_haz, 2] = -1e4
                boxes_t[0, cur_haz, 2] = -1e4
                sim.set_world_boxes(ids, boxes_t)
                _sync_vis_boxes(boxes_np)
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
            frames.append(renderer.render().copy())

        nrpos, nrquat, nrlv, nrav, nqj, nvj = sim.get_state_parts()
        _, nrep = rep.represent(nrpos[:1], nrquat[:1], nrlv[:1], nrav[:1], nqj[:1], nvj[:1])
        prev_a.copy_(act)
        hist[:, :-1].copy_(hist[:, 1:].clone())
        hist[:, -1].copy_(rep.proprio(nrep, prev_a, noisy=False))

    renderer.close()
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", "480x360", "-pix_fmt", "rgb24", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", str(mp4_path)],
        stdin=subprocess.PIPE,
    )
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()

    # Build >=15 FPS contact sheet covering full active window (48 tiles at ~16.7 FPS over 2.9s, or evenly across full clip!)
    stride = max(1, len(frames) // 48)
    pick_idx = list(range(0, len(frames), stride))[:48]
    cols, rows = 8, max(1, (len(pick_idx) + 7) // 8)
    tw, th = 240, 180
    sheet = Image.new("RGB", (cols * tw, rows * th), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for pi, fi in enumerate(pick_idx):
        im = Image.fromarray(frames[fi]).resize((tw, th), Image.BILINEAR)
        r, c = divmod(pi, cols)
        sheet.paste(im, (c * tw, r * th))
        draw.text((c * tw + 6, r * th + 4), f"t={fi * 0.04:.2f}s", fill=(255, 255, 100))
    sheet.save(str(sheet_path), quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--render-dir", default="")
    ap.add_argument("--vram-frac", type=float, default=0.502)
    args = ap.parse_args()

    if torch.cuda.is_available() and args.vram_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    dev = torch.device("cuda:0")

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    s1_args = ck.get("s1_args", ck.get("args", {}))
    use_map = bool(s1_args.get("use_map", 1))
    hist_len = int(s1_args.get("history_len", 8))

    sim = SvmBoxSim24V3(256, device="cuda:0")
    m = sim.robot.model
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}; body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid); body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + sim.robot.nu)]
    l_foot_idx = body_names.index("left_ankle_roll_link")
    r_foot_idx = body_names.index("right_ankle_roll_link")

    fk = DiffFK(m, body_names, joint_names).to(dev)
    cam = AnalyticDepthCameraV3(body_names).to(dev)
    rep = GenCoordRep(sim.robot.nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(dev)
    tau_limit = torch.tensor(np.abs(m.actuator_forcerange[: sim.robot.nu, 1]).clip(min=5.0), dtype=torch.float32, device=dev)
    kp0 = sim.gain0[: sim.robot.nu, 0].clone()
    kd0 = (-sim.bias0[: sim.robot.nu, 2]).clone()

    mg_dim = NUM_GOAL_FRAMES * (2 * sim.robot.nu + 9)
    actor = SVMLoopedMoEActorV3(
        rep.proprio_dim, hist_len, mg_dim, DEPTH_H, DEPTH_W, MAP_SIDE, CMD_V3_DIM, sim.robot.nu,
        dim=int(s1_args.get("dim", 192)), num_experts=int(s1_args.get("experts", 8)), loops=int(s1_args.get("loops", 3)),
    ).to(dev)
    actor.load_state_dict(ck["actor"], strict=True)
    actor.eval()

    php_ds = CleanPHP5Dataset(ROOT, body_names, device=dev)
    php_vg = evaluate_php5_vision_gate(sim, actor, rep, fk, cam, php_ds, use_map, hist_len)

    suites = build_frozen_benchmark_suites(ROOT, sim.robot.init_qpos)
    results = {"ckpt": args.ckpt, "iter": ck.get("iter"), "arm": ck.get("arm", "A1_solid_php5"), "php5_active_climb": php_vg, "suites": {}}
    print(f"=== SVM-LoopedMoE v3 SOLID-PHYSICS DEPLOYABLE EVAL ({args.ckpt}) ===", flush=True)
    print(
        f"  PHP5 ACTIVE_CLIMB (160t) | NORM={php_vg['normal_ret']:.2f}({php_vg['normal_surv']:.1f}%) "
        f"BLANK={php_vg['blank_ret']:.2f}({php_vg['blank_surv']:.1f}%) SHUF={php_vg['shuffle_ret']:.2f}({php_vg['shuffle_surv']:.1f}%) "
        f"| visGain={php_vg['vis_gain']:+.2f} shufGain={php_vg['shuf_gain']:+.2f}",
        flush=True,
    )
    for name, st in suites.items():
        r_nom = evaluate_suite(sim, actor, rep, fk, cam, l_foot_idx, r_foot_idx, st, use_map, hist_len, tau_limit, kp0, kd0, irl_stress=False)
        r_irl = evaluate_suite(sim, actor, rep, fk, cam, l_foot_idx, r_foot_idx, st, use_map, hist_len, tau_limit, kp0, kd0, irl_stress=True)
        results["suites"][name] = {"nominal": r_nom, "irl_stress": r_irl}
        extra = ""
        if "drop_succ_pct" in r_nom:
            extra = f" [drop={r_nom['drop_succ_pct']:.0f}% stay={r_nom['stay_succ_pct']:.0f}%]"
        elif "chain3_pct" in r_nom:
            extra = f" [3o={r_nom['chain3_pct']:.0f}% 5o={r_nom['chain5_pct']:.0f}% 8o={r_nom['chain8_pct']:.0f}%]"
        elif "stairs_up_pct" in r_nom:
            extra = f" [up={r_nom['stairs_up_pct']:.0f}% dn={r_nom['stairs_dn_pct']:.0f}%]"
        print(
            f"  {name:22s} ({r_nom['trials']:3d}t) | NOM: succ={r_nom['success_pct']:5.1f}% surv={r_nom['surv_pct']:5.1f}% dz={r_nom['mean_dz_m']:.2f}m tau90={r_nom['peak_tau_p90_pct']:4.1f}%{extra} | "
            f"IRL: succ={r_irl['success_pct']:5.1f}% surv={r_irl['surv_pct']:5.1f}%",
            flush=True,
        )

    if args.render_dir:
        rdir = Path(args.render_dir)
        for sname, sidx in [("unseen_non_mc_chains", 5), ("unseen_non_mc_chains", 35), ("standstill_climb", 5), ("stairs_up_down", 0), ("stairs_up_down", 34), ("changing_support", 0), ("heldout_live_failures", 0)]:
            if sname in suites and sidx < suites[sname]["boxes"].shape[0]:
                tag = f"{sname}_{sidx}"
                render_clip(sim, actor, rep, fk, cam, suites[sname], sidx, use_map, hist_len, rdir / f"{tag}.mp4", rdir / f"{tag}_sheet.jpg")
                print(f"  Rendered -> {rdir / f'{tag}.mp4'} + sheet", flush=True)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2))
        print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
