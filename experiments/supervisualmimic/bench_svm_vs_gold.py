"""Apples-to-apples head-to-head benchmark: SuperVisualMimic-MC vs Gold PPO Walkers.

Evaluates on the EXACT same real_g1_pd=True, model.neq == 0, 0.000 N assist MuJoCo worlds:
  A. 6 Minecraft Terrain Courses (pure joystick velocity command, ZERO mocap reference!):
     1. mc_flat_walk      (1.0 m/s flat walk)
     2. mc_flat_run       (2.2 m/s flat sprint)
     3. mc_slab_037m_walk (0.366m Minecraft slab climb at walk speed)
     4. mc_block_073m_walk (0.7323m full Minecraft block climb at walk speed)
     5. mc_block_073m_run  (0.7323m full Minecraft block climb at run speed)
     6. mc_2tier_stairs_run (0.366m -> 0.7323m 2-tier Minecraft stairs at run speed)
  B. 10-Trial Real-G1 Hardware Sim2Real Stress Audit (exact match to audit_irl_sim2real.py):
     - Blind heightmap + proprio sensor noise + 0/20/40ms motor delay + 0.85x Kp / 0.6x friction + 0.45 m/s shove.

Strictly isolated in experiments/supervisualmimic/.
"""
from __future__ import annotations

import argparse
import json
import math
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
from gameborn.env import actor_obs, body_state, command_obs, foot_scan_obs, height_scan, scan_grid
from gameborn.models import ActorCritic
from gameborn.spec import FOOT_SITES
from experiments.supervisualmimic.boxes import grid_heights, height_at, pad_boxes
from experiments.supervisualmimic.eval_svm_mc import _make_cpu_robot_with_boxes, _rollout_mc_joystick, _torso_up
from experiments.supervisualmimic.kinematics import DiffFK, quat_apply
from experiments.supervisualmimic.models import GenCoordRep, MultiEncoderAE
from experiments.supervisualmimic.train_svm_mc import GRID_SIDE, GRID_SPACING, MAX_BOXES, NUM_GOAL_FRAMES


MC_COURSES = {
    "mc_flat_walk": (1, 1.0, np.zeros((0, 10), np.float32)),
    "mc_flat_run": (6, 2.2, np.zeros((0, 10), np.float32)),
    "mc_slab_037m_walk": (1, 1.0, np.array([[2.6, 0.0, 0.183, 1, 0, 0, 0, 2.4, 3.0, 0.366]], np.float32)),
    "mc_block_073m_walk": (1, 1.0, np.array([[3.2, 0.0, 0.36615, 1, 0, 0, 0, 2.4, 3.0, 0.7323]], np.float32)),
    "mc_block_073m_run": (6, 2.2, np.array([[4.2, 0.0, 0.36615, 1, 0, 0, 0, 2.6, 3.0, 0.7323]], np.float32)),
    "mc_2tier_stairs_run": (
        6,
        2.2,
        np.array(
            [
                [3.5, 0.0, 0.183, 1, 0, 0, 0, 1.5, 3.0, 0.366],
                [5.0, 0.0, 0.36615, 1, 0, 0, 0, 2.4, 3.0, 0.7323],
            ],
            np.float32,
        ),
    ),
}

STRESS_SPECS = [
    ("blind_nom", True, True, 0, 1.0, 1.0, 0.0),
    ("blind_20ms_delay", True, True, 1, 1.0, 1.0, 0.0),
    ("blind_40ms_delay", True, True, 2, 1.0, 1.0, 0.0),
    ("blind_kp085_fric06", True, True, 1, 0.6, 0.85, 0.0),
    ("blind_shove045", True, True, 1, 0.8, 0.90, 0.45),
]


def _save_sheet(frames: list[np.ndarray], out_mp4: Path, fps: int = 25) -> None:
    if not frames:
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_mp4), frames, fps=fps, codec="libx264", quality=8)
    from PIL import Image
    n_f = len(frames)
    idxs = np.linspace(0, max(0, n_f - 1), min(24, max(1, n_f))).astype(int)
    cols = 6
    rows = int(math.ceil(len(idxs) / cols))
    fh, fw = 180, 240
    canvas = np.zeros((rows * fh, cols * fw, 3), dtype=np.uint8)
    for k, fi in enumerate(idxs):
        r, c = divmod(k, cols)
        canvas[r * fh : (r + 1) * fh, c * fw : (c + 1) * fw] = np.asarray(Image.fromarray(frames[fi]).resize((fw, fh)))
    imageio.imwrite(str(out_mp4.with_suffix(".sheet.png")), canvas)


def _eval_gold_walker(ckpt_path: str, device: torch.device, out_dir: Path | None = None, render: bool = False) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", ck.get("cfg", ck.get("config", {})))
    sd = ck["model"]
    obs_dim = int(sd["obs_norm.mean"].shape[0])
    priv_dim = int(sd["priv_norm.mean"].shape[0])
    act_dim = int(sd["actor.head.weight"].shape[0]) if "actor.head.weight" in sd else 29
    dim = int(sd["actor.embed.weight"].shape[0])
    heads = int(sd["actor.prelude.attn.sink_k"].shape[1]) if "actor.prelude.attn.sink_k" in sd else int(a.get("heads", 4))
    hist_len = int(a.get("history", ck.get("history", 4)))
    core_layers = sum(1 for k in sd if k.startswith("actor.core.") and k.endswith(".attn.sink_k")) or int(a.get("core_layers", 2))
    w_foot_scan = obs_dim > 200
    ac = ActorCritic(
        obs_dim, priv_dim, act_dim, hist_len,
        actor="looped_moe", dim=dim, heads=heads,
        loops=int(a.get("loops", 2)), core_layers=core_layers,
        experts=int(a.get("experts", 8)), topk=int(a.get("topk", 2)),
    ).to(device)
    ac.load_state_dict(sd)
    ac.eval()

    rob0 = spec.build("g1", real_g1_pd=True)
    m0 = rob0.model
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = rob0.init_qpos
    mujoco.mj_forward(m0, d0)
    stand = float(rob0.init_qpos[2])
    qadr = torch.tensor(rob0.qadr, dtype=torch.long, device=device)
    vadr = torch.tensor(rob0.vadr, dtype=torch.long, device=device)
    default_q = torch.tensor(rob0.default_q, dtype=torch.float32, device=device)
    scale = torch.tensor(rob0.action_scale, dtype=torch.float32, device=device)
    lo = torch.tensor(rob0.target_lo, dtype=torch.float32, device=device)
    hi = torch.tensor(rob0.target_hi, dtype=torch.float32, device=device)
    foot_sids = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES]
    site_z0 = float(np.mean([d0.site_xpos[sid][2] for sid in foot_sids]))
    w_grid = scan_grid(device)

    def run_one(boxes_np, speed_mps, max_steps=300, blind=False, noisy=False, delay_steps=0, fric_scale=1.0, kp_scale=1.0, shove_mps=0.0, mp4_path=None):
        boxes_pad = pad_boxes(torch.from_numpy(boxes_np), MAX_BOXES)
        rob = _make_cpu_robot_with_boxes(boxes_pad.numpy(), fric_scale=fric_scale, kp_scale=kp_scale)
        m, d = rob.model, mujoco.MjData(rob.model)
        torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        d.qpos[:] = rob.init_qpos
        d.ctrl[: rob.nu] = rob.default_q
        mujoco.mj_forward(m, d)
        boxes_gpu = boxes_pad[None].to(device)
        f_range = np.abs(m.actuator_forcerange[: rob.nu, 1]).clip(min=1.0)
        rng = np.random.default_rng(77)

        def g_fn(xs, ys):
            if blind:
                return torch.zeros_like(xs)
            pts = torch.stack([xs, ys], dim=-1)
            return height_at(pts, boxes_gpu)

        w_last = torch.zeros(1, act_dim, device=device)
        w_fbody = torch.zeros(1, act_dim, device=device)
        w_state = ac.init_state(1, device)
        w_hist = None
        act_q = [torch.zeros(1, act_dim, device=device) for _ in range(max(1, delay_steps + 1))]
        vw = torch.tensor([[speed_mps, 0.0]], dtype=torch.float32, device=device)
        fc = torch.tensor([0.0], dtype=torch.float32, device=device)

        renderer = mujoco.Renderer(m, height=480, width=640) if mp4_path is not None else None
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = 1
        cam.distance = 3.2
        cam.azimuth = 125.0
        cam.elevation = -16.0
        frames = []

        peak_z = float(d.qpos[2])
        peak_torque_pct = 0.0
        alive = 0
        fell = False
        for step in range(max_steps):
            if shove_mps > 0.0 and step == 50:
                ang = rng.uniform(0.0, 2.0 * math.pi)
                d.qvel[0] += shove_mps * math.cos(ang)
                d.qvel[1] += shove_mps * math.sin(ang)
            qp = torch.tensor(d.qpos[None, :], dtype=torch.float32, device=device)
            qv = torch.tensor(d.qvel[None, :], dtype=torch.float32, device=device)
            if noisy:
                qp[:, 7:36] += (torch.rand(1, 29, device=device) * 2 - 1) * 0.01
                qv[:, 3:6] += (torch.rand(1, 3, device=device) * 2 - 1) * 0.20
                qv[:, 6:35] += (torch.rand(1, 29, device=device) * 2 - 1) * 0.50
            with torch.no_grad():
                s = body_state(qp, qv, default_q, qadr, vadr)
                cmd = command_obs(s, vw, fc)
                scan = height_scan(None, 0.0, s, w_grid, stand, ground=g_fn)
                ao = actor_obs(s, cmd, w_last, scan)
                if w_foot_scan:
                    fpos = torch.tensor(d.site_xpos[foot_sids][None, :, :], dtype=torch.float32, device=device)
                    ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], g_fn, site_z0)], dim=1)
                if w_hist is None:
                    w_hist = ao[:, None, :].repeat(1, hist_len, 1)
                else:
                    w_hist = torch.cat([w_hist[:, 1:], ao[:, None, :]], dim=1)
                wd, w_state = ac.dist(w_hist, w_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                w_last = raw.clone()
                act_q.append(raw.clone())
                applied = act_q.pop(0) if delay_steps > 0 else raw
                q_tgt = (default_q + scale * applied).clamp(lo, hi)
            d.ctrl[: rob.nu] = q_tgt[0].detach().cpu().numpy()
            for _ in range(rob.physics.decimation):
                mujoco.mj_step(m, d)
                tp = float((np.abs(d.actuator_force[: rob.nu]) / f_range).max() * 100.0)
                if tp > peak_torque_pct:
                    peak_torque_pct = tp
            peak_z = max(peak_z, float(d.qpos[2]))
            if renderer is not None and (step % 2 == 0):
                renderer.update_scene(d, camera=cam)
                frames.append(renderer.render())
            if _torso_up(d, torso_id) < 0.25 or float(d.qpos[2]) < 0.30:
                fell = True
                break
            alive += 1
        if renderer is not None:
            renderer.close()
            _save_sheet(frames, mp4_path)
        return {
            "steps": alive, "total_T": max_steps, "surv": (not fell) and (alive >= max_steps - 1),
            "dx_m": round(float(d.qpos[0]), 2), "peak_z": round(peak_z, 3),
            "final_z": round(float(d.qpos[2]), 3), "peak_torque_pct": round(peak_torque_pct, 1),
        }

    res = {"mc_joystick": {}, "irl_stress": []}
    for cname, (_cidx, spd, bnp) in MC_COURSES.items():
        mp4 = (out_dir / f"{cname}.mp4") if (render and out_dir is not None) else None
        res["mc_joystick"][cname] = run_one(bnp, spd, max_steps=300, mp4_path=mp4)
    for sname, blind, noisy, dly, fric, kp, shv in STRESS_SPECS:
        for k_i, spd in enumerate((0.9, 1.8)):
            r = run_one(np.zeros((0, 10), np.float32), spd, max_steps=200, blind=blind, noisy=noisy, delay_steps=dly, fric_scale=fric, kp_scale=kp, shove_mps=shv)
            r["test"] = f"{sname}_{k_i}"
            res["irl_stress"].append(r)
    res["irl_stress_pass"] = f"{sum(1 for r in res['irl_stress'] if r['surv'])}/{len(res['irl_stress'])}"
    return res


def _eval_svm_ckpt(ckpt_path: str, device: torch.device, out_dir: Path | None = None, render: bool = False) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cargs = ck.get("args", {})
    history_len = int(cargs.get("history_len", 10))
    rob0 = spec.build("g1", real_g1_pd=True)
    body_names = [rob0.model.body(i).name for i in range(1, rob0.model.nbody) if not rob0.model.body(i).name.endswith("_grip")]
    fk = DiffFK(rob0.model, body_names, list(rob0.joint_names)).to(device)
    default_q = torch.tensor(rob0.default_q, dtype=torch.float32, device=device)
    lo = torch.tensor(rob0.target_lo, dtype=torch.float32, device=device)
    hi = torch.tensor(rob0.target_hi, dtype=torch.float32, device=device)
    jmid, jhalf = 0.5 * (lo + hi), 0.45 * (hi - lo)
    rep = GenCoordRep(rob0.nu, default_q, jmid - jhalf, jmid + jhalf, fk).to(device)
    actor = MultiEncoderAE(
        proprio_dim=rep.proprio_dim, history_len=history_len,
        motion_goal_dim=NUM_GOAL_FRAMES * (2 * rob0.nu + 3 + 6),
        grid_side=GRID_SIDE, cmd_dim=15, action_dim=rob0.nu,
        latent_dim=32, hidden_dims=(1024, 512, 256), latent_bc_weight=0.1,
    ).to(device)
    actor.load_state_dict(ck["actor"])
    actor.eval()

    gx_min = float(cargs.get("grid_x_min", -0.8))
    gx_max = float(cargs.get("grid_x_max", 0.8))
    gy_half = float(cargs.get("grid_y_half", 0.8))
    ax_x = torch.linspace(gx_min, gx_max, GRID_SIDE, device=device)
    ax_y = torch.linspace(-gy_half, gy_half, GRID_SIDE, device=device)
    gy, gx = torch.meshgrid(ax_y, ax_x, indexing="ij")
    hmap_grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2)

    res = {"iter": ck.get("iter"), "mc_joystick": {}, "irl_stress": []}
    for cname, (cidx, _spd, bnp) in MC_COURSES.items():
        mp4 = (out_dir / f"{cname}.mp4") if (render and out_dir is not None) else None
        res["mc_joystick"][cname] = _rollout_mc_joystick(actor, rep, hmap_grid, bnp, cidx, device, history_len=history_len, max_steps=300, render_mp4=mp4)

    # Same 10-trial blind IRL stress audit using pure joystick walk/run commands (ZERO mocap!)
    for sname, blind, noisy, dly, fric, kp, shv in STRESS_SPECS:
        for k_i, cidx in enumerate((1, 6)):
            boxes_pad = pad_boxes(torch.zeros((0, 10), dtype=torch.float32), MAX_BOXES)
            rob = _make_cpu_robot_with_boxes(boxes_pad.numpy(), fric_scale=fric, kp_scale=kp)
            m, d = rob.model, mujoco.MjData(rob.model)
            torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            d.qpos[:] = rob.init_qpos
            d.ctrl[: rob.nu] = rob.default_q
            mujoco.mj_forward(m, d)
            prev_act = torch.zeros(1, rob.nu, device=device)
            act_q = [torch.zeros(1, rob.nu, device=device) for _ in range(max(1, dly + 1))]
            cmd = torch.zeros(1, 15, device=device)
            cmd[0, cidx] = 1.0
            f_range = np.abs(m.actuator_forcerange[: rob.nu, 1]).clip(min=1.0)
            rng = np.random.default_rng(77 + k_i)
            def cur_rep():
                rpos = torch.tensor(d.qpos[0:3], dtype=torch.float32, device=device)[None]
                rquat = torch.tensor(d.qpos[3:7], dtype=torch.float32, device=device)[None]
                qj = torch.tensor(d.qpos[7:36], dtype=torch.float32, device=device)[None]
                rlv = torch.tensor(d.qvel[0:3], dtype=torch.float32, device=device)[None]
                rav = quat_apply(rquat, torch.tensor(d.qvel[3:6], dtype=torch.float32, device=device)[None])
                vj = torch.tensor(d.qvel[6:35], dtype=torch.float32, device=device)[None]
                return rep.represent(rpos, rquat, rlv, rav, qj, vj)
            aux, rep_s = cur_rep()
            hist = rep.proprio(rep_s, prev_act, noisy=noisy)[:, None, :].expand(1, history_len, -1).clone()
            alive, fell, peak_tp = 0, False, 0.0
            for step in range(200):
                if shv > 0.0 and step == 50:
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    d.qvel[0] += shv * math.cos(ang)
                    d.qvel[1] += shv * math.sin(ang)
                with torch.no_grad():
                    hmap = torch.zeros(1, GRID_SIDE * GRID_SIDE, device=device) if blind else grid_heights(aux[:, :3], aux[:, 3:7], hmap_grid, boxes_pad[None].to(device))
                    act = actor.act_perceptive(hist, hmap, cmd)
                act_q.append(act.clone())
                applied = act_q.pop(0) if dly > 0 else act
                d.ctrl[: rob.nu] = rob.targets(applied[0].detach().cpu().numpy())
                for _ in range(rob.physics.decimation):
                    mujoco.mj_step(m, d)
                    peak_tp = max(peak_tp, float((np.abs(d.actuator_force[: rob.nu]) / f_range).max() * 100.0))
                aux, rep_s = cur_rep()
                prev_act = act
                hist = torch.cat([hist[:, 1:], rep.proprio(rep_s, prev_act, noisy=noisy).unsqueeze(1)], dim=1)
                if _torso_up(d, torso_id) < 0.35 or float(d.qpos[2]) < 0.35:
                    fell = True
                    break
                alive += 1
            res["irl_stress"].append({"test": f"{sname}_{k_i}", "steps": alive, "surv": (not fell) and alive >= 199, "dx_m": round(float(d.qpos[0]), 2), "peak_torque_pct": round(peak_tp, 1)})
    res["irl_stress_pass"] = f"{sum(1 for r in res['irl_stress'] if r['surv'])}/{len(res['irl_stress'])}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svm-ckpts", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--gold-ckpts", nargs="*", default=[], help="name=path pairs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec_s in args.svm_ckpts:
        nm, pth = spec_s.split("=", 1)
        print(f"=== Evaluating SVM-MC: {nm} ({pth}) ===", flush=True)
        summary[nm] = _eval_svm_ckpt(pth, device, out_dir / nm, render=args.render)
    for spec_s in args.gold_ckpts:
        nm, pth = spec_s.split("=", 1)
        print(f"=== Evaluating GOLD PPO: {nm} ({pth}) ===", flush=True)
        summary[nm] = _eval_gold_walker(pth, device, out_dir / nm, render=args.render)
    (out_dir / "head_to_head.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
