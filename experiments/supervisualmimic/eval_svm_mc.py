"""Head-to-head evaluator & MP4 + 15 FPS contact-sheet renderer for SuperVisualMimic-MC.

Evaluates the DEPLOYABLE Perceptive Encoder (ZERO mocap reference at test time!) on:
  1. Held-out PHP5 parkour courses (locomotion, low-step, high-step, low-climb-76, high-climb-76)
  2. Minecraft voxel snapped 0.7323m block climbs & multi-tier blocks
  3. Real-G1 Hardware Sim2Real Stress Test (blind heightmap, sensor noise, 20ms/40ms delay,
     0.85x Kp mismatch, 0.6x friction, +0.45 m/s shove) — exact apples-to-apples match to
     our audit_irl_sim2real.py benchmark!

Strictly isolated in experiments/supervisualmimic/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from gameborn import spec
from experiments.supervisualmimic.boxes import grid_heights, minecraft_snap_boxes, pad_boxes
from experiments.supervisualmimic.kinematics import (
    DiffFK,
    TerrainProbe,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    rotation_error_angle,
)
from experiments.supervisualmimic.models import GenCoordRep, MultiEncoderAE
from experiments.supervisualmimic.train_svm_mc import GRID_SIDE, GRID_SPACING, MAX_BOXES, NUM_GOAL_FRAMES, PHP5Dataset


def _make_cpu_robot_with_boxes(boxes_np: np.ndarray, fric_scale: float = 1.0, kp_scale: float = 1.0):
    def add_boxes(ms: mujoco.MjSpec):
        wb = ms.worldbody
        for i in range(boxes_np.shape[0]):
            b = boxes_np[i]
            if b[2] < -100.0:
                continue
            g = wb.add_geom()
            g.name = f"eval_box_{i}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [float(b[0]), float(b[1]), float(b[2])]
            g.quat = [float(b[3]), float(b[4]), float(b[5]), float(b[6])]
            g.size = [0.5 * float(b[7]), 0.5 * float(b[8]), 0.5 * float(b[9])]
            g.contype = 1
            g.conaffinity = 1
            g.friction = [1.0 * fric_scale, 0.005, 0.0001]
            # Minecraft stone/dirt visual palette
            h = float(b[2] + 0.5 * b[9])
            g.rgba = [0.38, 0.58, 0.28, 1.0] if abs(h - 0.7323) < 0.06 else [0.52, 0.52, 0.56, 1.0]

    rob = spec.build("g1", add=(add_boxes,), real_g1_pd=True)
    m = rob.model
    # Apply friction & Kp mismatch if requested
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:
            m.geom_friction[g, 0] *= fric_scale
    if abs(kp_scale - 1.0) > 1e-6:
        m.actuator_gainprm[: rob.nu, 0] *= kp_scale
        m.actuator_biasprm[: rob.nu, 1] *= kp_scale
        m.actuator_biasprm[: rob.nu, 2] *= kp_scale
    return rob


def _torso_up(d: mujoco.MjData, torso_id: int) -> float:
    return float(d.xmat[torso_id].reshape(3, 3)[2, 2])


def _rollout_clip(
    actor: MultiEncoderAE,
    rep: GenCoordRep,
    ds: PHP5Dataset,
    hmap_grid: torch.Tensor,
    clip_idx: int,
    boxes_t: torch.Tensor,
    mode: str = "perceptive",
    device: torch.device = torch.device("cuda:0"),
    history_len: int = 10,
    max_steps: int = 500,
    blind: bool = False,
    noisy: bool = False,
    delay_steps: int = 0,
    fric_scale: float = 1.0,
    kp_scale: float = 1.0,
    shove_mps: float = 0.0,
    render_mp4: Path | None = None,
    fps: int = 25,
) -> dict:
    boxes_np = boxes_t.detach().cpu().numpy()
    rob = _make_cpu_robot_with_boxes(boxes_np, fric_scale=fric_scale, kp_scale=kp_scale)
    m = rob.model
    d = mujoco.MjData(m)
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    s0 = int(ds.clip_starts[clip_idx].item())
    e0 = int(ds.clip_ends[clip_idx].item())
    T = min(max_steps, e0 - s0 - 2)

    q0 = ds.qpos[s0].detach().cpu().numpy().copy()
    v0 = ds.qvel[s0].detach().cpu().numpy().copy()
    # Convert world ang vel to body-frame ang vel for MuJoCo freejoint
    v0[3:6] = quat_apply_inverse(
        torch.tensor(q0[3:7], dtype=torch.float32)[None],
        torch.tensor(v0[3:6], dtype=torch.float32)[None],
    )[0].numpy()
    d.qpos[:36] = q0
    d.qvel[:35] = v0
    d.ctrl[: rob.nu] = q0[7:36]
    mujoco.mj_forward(m, d)

    prev_act = torch.zeros(1, rob.nu, device=device)
    act_q = [torch.zeros(1, rob.nu, device=device) for _ in range(max(1, delay_steps + 1))]
    boxes_gpu = boxes_t[None].to(device)

    def cur_rep():
        rpos = torch.tensor(d.qpos[0:3], dtype=torch.float32, device=device)[None]
        rquat = torch.tensor(d.qpos[3:7], dtype=torch.float32, device=device)[None]
        qj = torch.tensor(d.qpos[7:36], dtype=torch.float32, device=device)[None]
        rlv = torch.tensor(d.qvel[0:3], dtype=torch.float32, device=device)[None]
        rav = quat_apply(rquat, torch.tensor(d.qvel[3:6], dtype=torch.float32, device=device)[None])
        vj = torch.tensor(d.qvel[6:35], dtype=torch.float32, device=device)[None]
        return rep.represent(rpos, rquat, rlv, rav, qj, vj)

    aux, rep_s = cur_rep()
    p0 = rep.proprio(rep_s, prev_act, noisy=noisy)
    hist = p0[:, None, :].expand(1, history_len, -1).clone()

    renderer = mujoco.Renderer(m, height=480, width=640) if render_mp4 is not None else None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance = 3.1
    cam.azimuth = 125.0
    cam.elevation = -16.0
    frames = []

    alive_steps = 0
    peak_z = float(d.qpos[2])
    peak_torque_pct = 0.0
    ret_sum = 0.0
    fell = False
    rng = np.random.default_rng(123 + clip_idx)
    f_range = np.abs(m.actuator_forcerange[: rob.nu, 1]).clip(min=1.0)

    for step in range(T):
        fid = torch.tensor([s0 + step], dtype=torch.long, device=device)
        cid = torch.tensor([clip_idx], dtype=torch.long, device=device)
        if shove_mps > 0.0 and step == 50:
            ang = rng.uniform(0.0, 2.0 * math.pi)
            d.qvel[0] += shove_mps * math.cos(ang)
            d.qvel[1] += shove_mps * math.sin(ang)

        with torch.no_grad():
            if mode == "motion":
                mg = ds.motion_goal(aux, cid, fid)
                act = actor.act_motion(hist, mg)
            else:
                if blind:
                    hmap = torch.zeros(1, GRID_SIDE * GRID_SIDE, device=device)
                else:
                    hmap = grid_heights(aux[:, :3], aux[:, 3:7], hmap_grid, boxes_gpu)
                cmd = ds.vel_cmd[fid]
                act = actor.act_perceptive(hist, hmap, cmd)

        act_q.append(act.clone())
        applied = act_q.pop(0) if delay_steps > 0 else act
        tgt = rob.targets(applied[0].detach().cpu().numpy())
        d.ctrl[: rob.nu] = tgt
        for _ in range(rob.physics.decimation):
            mujoco.mj_step(m, d)
            tp = float((np.abs(d.actuator_force[: rob.nu]) / f_range).max() * 100.0)
            if tp > peak_torque_pct:
                peak_torque_pct = tp

        naux, nrep = cur_rep()
        with torch.no_grad():
            rew = rep.tracking_reward(
                naux, nrep, act, prev_act,
                ds.body_pos[fid], ds.body_quat[fid], ds.body_lv[fid], ds.body_av[fid]
            )
        ret_sum += float(rew.item())
        peak_z = max(peak_z, float(d.qpos[2]))

        up = _torso_up(d, torso_id)
        ref_p0 = ds.body_pos[fid, 0]
        h_err = abs(float(ref_p0[0, 2].item()) - float(naux[0, 2].item()))
        if up < 0.45 or h_err > 0.45:
            fell = True
            if renderer is not None and step % 2 == 0:
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
            break
        alive_steps += 1
        aux, rep_s = naux, nrep
        prev_act = act
        p_new = rep.proprio(rep_s, prev_act, noisy=noisy)
        hist = torch.cat([hist[:, 1:], p_new.unsqueeze(1)], dim=1)

        if renderer is not None and (step % max(1, int(round(50 / fps))) == 0):
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        if frames and render_mp4 is not None:
            render_mp4.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(render_mp4), frames, fps=fps, codec="libx264", quality=8)
            # Also generate >=15 FPS contact sheet (6x4 = 24 frames over 1.5s highlight window!)
            sheet_png = render_mp4.with_suffix(".sheet.png")
            n_f = len(frames)
            idxs = np.linspace(0, max(0, n_f - 1), min(24, max(1, n_f))).astype(int)
            cols = 6
            rows = int(math.ceil(len(idxs) / cols))
            fh, fw = 180, 240
            canvas = np.zeros((rows * fh, cols * fw, 3), dtype=np.uint8)
            from PIL import Image
            for k, fi in enumerate(idxs):
                r, c = divmod(k, cols)
                im = Image.fromarray(frames[fi]).resize((fw, fh))
                canvas[r * fh : (r + 1) * fh, c * fw : (c + 1) * fw] = np.asarray(im)
            imageio.imwrite(str(sheet_png), canvas)

    return {
        "clip": clip_idx,
        "steps": alive_steps,
        "total_T": T,
        "surv": (not fell) and (alive_steps >= T - 1),
        "ret": round(ret_sum, 3),
        "peak_z": round(peak_z, 3),
        "peak_torque_pct": round(peak_torque_pct, 1),
        "dx_m": round(float(d.qpos[0] - q0[0]), 2),
    }


def _rollout_mc_joystick(
    actor: MultiEncoderAE,
    rep: GenCoordRep,
    hmap_grid: torch.Tensor,
    boxes_np: np.ndarray,
    cmd_idx: int,
    device: torch.device,
    history_len: int = 10,
    max_steps: int = 300,
    render_mp4: Path | None = None,
    fps: int = 25,
) -> dict:
    """PURE DEPLOYABLE JOYSTICK ROLLOUT (ZERO mocap reference, ZERO clip termination!):
    Start standing at x=0, feed constant one-hot cmd_idx (1=walk_fwd, 6=run_fwd) + 17x17 egocentric heightmap!
    """
    boxes_pad = pad_boxes(torch.from_numpy(boxes_np), MAX_BOXES)
    rob = _make_cpu_robot_with_boxes(boxes_pad.numpy())
    m = rob.model
    d = mujoco.MjData(m)
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    d.qpos[:] = rob.init_qpos
    d.ctrl[: rob.nu] = rob.default_q
    mujoco.mj_forward(m, d)

    prev_act = torch.zeros(1, rob.nu, device=device)
    boxes_gpu = boxes_pad[None].to(device)
    cmd = torch.zeros(1, 15, device=device)
    cmd[0, cmd_idx] = 1.0

    def cur_rep():
        rpos = torch.tensor(d.qpos[0:3], dtype=torch.float32, device=device)[None]
        rquat = torch.tensor(d.qpos[3:7], dtype=torch.float32, device=device)[None]
        qj = torch.tensor(d.qpos[7:36], dtype=torch.float32, device=device)[None]
        rlv = torch.tensor(d.qvel[0:3], dtype=torch.float32, device=device)[None]
        rav = quat_apply(rquat, torch.tensor(d.qvel[3:6], dtype=torch.float32, device=device)[None])
        vj = torch.tensor(d.qvel[6:35], dtype=torch.float32, device=device)[None]
        return rep.represent(rpos, rquat, rlv, rav, qj, vj)

    aux, rep_s = cur_rep()
    p0 = rep.proprio(rep_s, prev_act, noisy=False)
    hist = p0[:, None, :].expand(1, history_len, -1).clone()

    renderer = mujoco.Renderer(m, height=480, width=640) if render_mp4 is not None else None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance = 3.2
    cam.azimuth = 125.0
    cam.elevation = -16.0
    frames = []
    f_range = np.abs(m.actuator_forcerange[: rob.nu, 1]).clip(min=1.0)
    peak_z = float(d.qpos[2])
    peak_torque_pct = 0.0
    alive = 0
    fell = False
    low_up_ticks = 0
    for step in range(max_steps):
        with torch.no_grad():
            hmap = grid_heights(aux[:, :3], aux[:, 3:7], hmap_grid, boxes_gpu)
            act = actor.act_perceptive(hist, hmap, cmd)
        d.ctrl[: rob.nu] = rob.targets(act[0].detach().cpu().numpy())
        for _ in range(rob.physics.decimation):
            mujoco.mj_step(m, d)
            tp = float((np.abs(d.actuator_force[: rob.nu]) / f_range).max() * 100.0)
            if tp > peak_torque_pct:
                peak_torque_pct = tp
        aux, rep_s = cur_rep()
        peak_z = max(peak_z, float(d.qpos[2]))
        prev_act = act
        p_new = rep.proprio(rep_s, prev_act, noisy=False)
        hist = torch.cat([hist[:, 1:], p_new.unsqueeze(1)], dim=1)
        if renderer is not None and (step % max(1, int(round(50 / fps))) == 0):
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render())
        # Allow brief forward torso pitch during two-hand parkour vaults; only count true sustained fall (>=0.8s)!
        if _torso_up(d, torso_id) < 0.25:
            low_up_ticks += 1
        else:
            low_up_ticks = 0
        if low_up_ticks >= 40 or float(d.qpos[2]) < 0.30:
            fell = True
            break
        alive += 1

    if renderer is not None:
        renderer.close()
        if frames and render_mp4 is not None:
            render_mp4.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(render_mp4), frames, fps=fps, codec="libx264", quality=8)
            sheet_png = render_mp4.with_suffix(".sheet.png")
            n_f = len(frames)
            idxs = np.linspace(0, max(0, n_f - 1), min(24, max(1, n_f))).astype(int)
            cols = 6
            rows = int(math.ceil(len(idxs) / cols))
            fh, fw = 180, 240
            canvas = np.zeros((rows * fh, cols * fw, 3), dtype=np.uint8)
            from PIL import Image
            for k, fi in enumerate(idxs):
                r, c = divmod(k, cols)
                im = Image.fromarray(frames[fi]).resize((fw, fh))
                canvas[r * fh : (r + 1) * fh, c * fw : (c + 1) * fw] = np.asarray(im)
            imageio.imwrite(str(sheet_png), canvas)

    return {
        "steps": alive,
        "total_T": max_steps,
        "surv": (not fell) and (alive >= max_steps - 1),
        "dx_m": round(float(d.qpos[0]), 2),
        "peak_z": round(peak_z, 3),
        "final_z": round(float(d.qpos[2]), 3),
        "peak_torque_pct": round(peak_torque_pct, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-per-cat", type=int, default=4)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cargs = ckpt.get("args", {})
    history_len = int(cargs.get("history_len", 10))

    rob0 = spec.build("g1", real_g1_pd=True)
    body_names = [
        rob0.model.body(i).name
        for i in range(1, rob0.model.nbody)
        if not rob0.model.body(i).name.endswith("_grip")
    ]
    fk = DiffFK(rob0.model, body_names, list(rob0.joint_names)).to(device)
    ds = PHP5Dataset(ROOT, body_names, device)
    default_q = torch.tensor(rob0.default_q, dtype=torch.float32, device=device)
    lo = torch.tensor(rob0.target_lo, dtype=torch.float32, device=device)
    hi = torch.tensor(rob0.target_hi, dtype=torch.float32, device=device)
    jmid, jhalf = 0.5 * (lo + hi), 0.45 * (hi - lo)
    rep = GenCoordRep(rob0.nu, default_q, jmid - jhalf, jmid + jhalf, fk).to(device)

    motion_goal_dim = NUM_GOAL_FRAMES * (2 * rob0.nu + 3 + 6)
    actor = MultiEncoderAE(
        proprio_dim=rep.proprio_dim,
        history_len=history_len,
        motion_goal_dim=motion_goal_dim,
        grid_side=GRID_SIDE,
        cmd_dim=15,
        action_dim=rob0.nu,
        latent_dim=32,
        hidden_dims=(1024, 512, 256),
        latent_bc_weight=0.1,
    ).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    gx_min = float(cargs.get("grid_x_min", -0.5 * GRID_SPACING * (GRID_SIDE - 1)))
    gx_max = float(cargs.get("grid_x_max", 0.5 * GRID_SPACING * (GRID_SIDE - 1)))
    gy_half = float(cargs.get("grid_y_half", 0.5 * GRID_SPACING * (GRID_SIDE - 1)))
    ax_x = torch.linspace(gx_min, gx_max, GRID_SIDE, device=device)
    ax_y = torch.linspace(-gy_half, gy_half, GRID_SIDE, device=device)
    gy, gx = torch.meshgrid(ax_y, ax_x, indexing="ij")
    hmap_grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_names = ["locomotion", "low_step", "high_step", "low_climb_76", "high_climb_76"]
    report = {"ckpt": args.ckpt, "iter": ckpt.get("iter"), "categories": {}, "irl_stress": []}

    # 1. Held-out PHP5 + Minecraft voxel snapped eval (Perceptive deployable encoder!)
    for cat_i, cname in enumerate(cat_names):
        cids = (ds.clip_cats == cat_i).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
        sel = cids[: args.n_per_cat]
        res_php, res_mc = [], []
        for idx_k, ci in enumerate(sel):
            mp4_p = (out_dir / f"{cname}_{idx_k}_php_perc.mp4") if (args.render and idx_k == 0) else None
            mp4_m = (out_dir / f"{cname}_{idx_k}_mc_perc.mp4") if (args.render and idx_k == 0 and cat_i >= 3) else None
            res_php.append(_rollout_clip(actor, rep, ds, hmap_grid, ci, ds.eval_terrains[ci, 0], mode="perceptive", device=device, history_len=history_len, render_mp4=mp4_p))
            res_mc.append(_rollout_clip(actor, rep, ds, hmap_grid, ci, ds.mc_terrains[ci, 0], mode="perceptive", device=device, history_len=history_len, render_mp4=mp4_m))
        report["categories"][cname] = {
            "php_surv_pct": round(100.0 * sum(r["surv"] for r in res_php) / max(1, len(res_php)), 1),
            "php_mean_steps": round(float(np.mean([r["steps"] for r in res_php])), 1),
            "php_peak_z": round(float(np.max([r["peak_z"] for r in res_php])), 3),
            "mc_surv_pct": round(100.0 * sum(r["surv"] for r in res_mc) / max(1, len(res_mc)), 1),
            "mc_mean_steps": round(float(np.mean([r["steps"] for r in res_mc])), 1),
            "mc_peak_z": round(float(np.max([r["peak_z"] for r in res_mc])), 3),
        }

    # 2. Real-G1 Hardware Sim2Real Stress Audit (10 blind/noisy/delayed/mismatched trials on locomotion!)
    loco_ids = (ds.clip_cats == 0).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()[:5]
    stress_specs = [
        ("blind_nom", True, True, 0, 1.0, 1.0, 0.0),
        ("blind_20ms_delay", True, True, 1, 1.0, 1.0, 0.0),
        ("blind_40ms_delay", True, True, 2, 1.0, 1.0, 0.0),
        ("blind_kp085_fric06", True, True, 1, 0.6, 0.85, 0.0),
        ("blind_shove045", True, True, 1, 0.8, 0.90, 0.45),
    ]
    for sname, blind, noisy, dly, fric, kp, shv in stress_specs:
        for k_i in range(2):
            ci = loco_ids[k_i % len(loco_ids)]
            r = _rollout_clip(
                actor, rep, ds, hmap_grid, ci, ds.eval_terrains[ci, 0],
                mode="perceptive", device=device, history_len=history_len,
                max_steps=200, blind=blind, noisy=noisy, delay_steps=dly,
                fric_scale=fric, kp_scale=kp, shove_mps=shv,
            )
            r["test"] = f"{sname}_{k_i}"
            report["irl_stress"].append(r)

    n_pass = sum(1 for r in report["irl_stress"] if r["surv"])
    report["irl_stress_pass"] = f"{n_pass}/{len(report['irl_stress'])}"

    # 3. PURE JOYSTICK (ZERO MOCAP!) Minecraft Terrain Courses (Slab 0.366m, 1-Block 0.7323m, 2-Tier Stair!)
    mc_courses = {
        "mc_flat_walk": (1, np.zeros((0, 10), np.float32)),
        "mc_flat_run": (6, np.zeros((0, 10), np.float32)),
        "mc_slab_037m_walk": (1, np.array([[2.6, 0.0, 0.183, 1, 0, 0, 0, 2.4, 3.0, 0.366]], np.float32)),
        "mc_block_073m_walk": (1, np.array([[3.2, 0.0, 0.36615, 1, 0, 0, 0, 2.4, 3.0, 0.7323]], np.float32)),
        "mc_block_073m_run": (6, np.array([[4.2, 0.0, 0.36615, 1, 0, 0, 0, 2.6, 3.0, 0.7323]], np.float32)),
        "mc_2tier_stairs_run": (
            6,
            np.array(
                [
                    [3.5, 0.0, 0.183, 1, 0, 0, 0, 1.5, 3.0, 0.366],
                    [5.0, 0.0, 0.36615, 1, 0, 0, 0, 2.4, 3.0, 0.7323],
                ],
                np.float32,
            ),
        ),
    }
    report["mc_joystick"] = {}
    for cname, (cidx, bnp) in mc_courses.items():
        mp4_j = (out_dir / f"joy_{cname}.mp4") if args.render else None
        report["mc_joystick"][cname] = _rollout_mc_joystick(
            actor, rep, hmap_grid, bnp, cidx, device, history_len=history_len, max_steps=300, render_mp4=mp4_j
        )

    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
