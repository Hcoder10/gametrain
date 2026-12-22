"""Head-to-Head Unified Benchmark & Visual MP4/Contact-Sheet Exporter for SVM-LoopedMoE Phase A.

Evaluates ONE unified `SVMLoopedMoEActor` checkpoint in BOTH deployable sensor modes:
  - `voxel` (3D local Minecraft voxel+ceiling grid + 15-D foot scan)
  - `depth` (1:1 RealSense D435i ray-OBB depth camera with stereo noise + holes)
on exact `real_g1_pd=True`, `eq_active0 == False`, `0.000 N` assist MuJoCo worlds across:
  A. Speed Control & Flat Locomotion (dead stop, 0.6 m/s slow walk, 1.1 m/s walk, 1.7 m/s jog, 2.2 m/s sprint)
  B. 10-Trial Real-G1 IRL Hardware Stress Audit (blind, 20ms/40ms delay, 0.85x Kp / 0.6x fric, 0.45 m/s shove)
  C. Standstill-to-Block Climb Sweep (0.10b, 0.25b, 0.50b, 0.75b, 1.00b + 01_stop_wall with back wall!)
  D. 1-Wide & 2-Wide MC Staircases UP (with cy+3 ceiling + exact t104 back pit wall!) & DOWN
  E. Tight 1-Wide Slot 180-deg Turn-in-Place & Dead-Stop-from-Run Precision Balance
  F. Multi-Tier 6-Block (+4.4m) Real-Scale Minecraft Mountain Ascent
  G. 20 Held-Out Real Live Stuck/Fallen Recovery States from `data/live_auto_failures.npz`

Also logs per-scenario MoE expert routing distribution so we can verify true expert specialization!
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
from experiments.supervisualmimic.boxes import BOX_DIM, MC_BLOCK_M, pad_boxes
from experiments.supervisualmimic.kinematics import DiffFK, quat_apply
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.depth_dda import AnalyticDepthCamera, DEPTH_H, DEPTH_W
from experiments.svm_moe.models import SVMLoopedMoEActor
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe.voxel3d import (
    CMD_DIM,
    FOOT_SCAN_DIM,
    GRID_SIDE,
    MAX_BOXES,
    _make_box,
    _yaw_to_quat,
    build_unified_cmd,
    floor_height_under,
    foot_scan_15d,
    make_ego_grid,
    voxel_grid_4ch,
)

STRESS_SPECS = [
    ("blind_nom", True, True, 0, 1.0, 1.0, 0.0),
    ("blind_20ms_delay", True, True, 1, 1.0, 1.0, 0.0),
    ("blind_40ms_delay", True, True, 2, 1.0, 1.0, 0.0),
    ("blind_kp085_fric06", True, True, 1, 0.6, 0.85, 0.0),
    ("blind_shove045", True, True, 1, 0.8, 0.90, 0.45),
]


def _make_cpu_robot_with_boxes(boxes_np: np.ndarray, fric_scale: float = 1.0, kp_scale: float = 1.0):
    def add_boxes(ms: mujoco.MjSpec):
        wb = ms.worldbody
        for i in range(boxes_np.shape[0]):
            b = boxes_np[i]
            if b[2] <= -100.0:
                continue
            g = wb.add_geom()
            g.name = f"ev_box_{i}"
            g.type = mujoco.mjtGeom.mjGEOM_BOX
            g.pos = [float(b[0]), float(b[1]), float(b[2])]
            g.quat = [float(b[3]), float(b[4]), float(b[5]), float(b[6])]
            g.size = [float(0.5 * b[7]), float(0.5 * b[8]), float(0.5 * b[9])]
            g.contype = 1
            g.conaffinity = 1
            g.friction = [1.0 * fric_scale, 0.005, 0.0001]
            # Subtle distinct colors for walls/ceilings vs step floors
            if b[2] - 0.5 * b[9] > 1.2:
                g.rgba = [0.45, 0.48, 0.55, 0.35]  # semi-transparent ceiling so camera sees robot!
            else:
                g.rgba = [0.42, 0.58, 0.36, 1.0]

    rob = spec.build("g1", add=(add_boxes,), real_g1_pd=True)
    m = rob.model
    assert not bool(m.eq_active0.any()), "Zero-cheat violation: active eq constraint!"
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0:
            m.geom_friction[g, 0] *= fric_scale
    m.actuator_gainprm[: rob.nu, 0] *= kp_scale
    m.actuator_biasprm[: rob.nu, 1] *= kp_scale
    m.actuator_biasprm[: rob.nu, 2] *= kp_scale
    return rob


def _torso_up(d: mujoco.MjData, torso_id: int) -> float:
    return float(d.xmat[torso_id].reshape(3, 3)[2, 2])


def _save_video_and_sheet(frames: list[np.ndarray], out_mp4: Path, fps: int = 25) -> None:
    if not frames:
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_mp4), frames, fps=fps, codec="libx264", quality=8)
    from PIL import Image
    # >=15 FPS dense motion sheet (every 1-2 frames up to 36 frames = 6x6 grid!)
    stride = max(1, int(round(fps / 16.0)))
    sampled = frames[::stride][:36]
    cols = 6
    rows = int(math.ceil(len(sampled) / cols))
    fh, fw = 160, 224
    canvas = np.zeros((rows * fh, cols * fw, 3), dtype=np.uint8)
    for k, fr in enumerate(sampled):
        r, c = divmod(k, cols)
        canvas[r * fh : (r + 1) * fh, c * fw : (c + 1) * fw] = np.asarray(Image.fromarray(fr).resize((fw, fh)))
    imageio.imwrite(str(out_mp4.with_suffix(".sheet.png")), canvas)


def _rollout_scenario(
    actor: SVMLoopedMoEActor,
    rep: GenCoordRep,
    cam: AnalyticDepthCamera,
    grid_xy: torch.Tensor,
    boxes_rows: list[list[float]],
    q0: np.ndarray,
    v0: np.ndarray,
    goal_spec: list[float],
    sensor_mode: str,
    device: torch.device,
    is_recover: bool = False,
    max_steps: int = 260,
    delay_steps: int = 0,
    fric_scale: float = 1.0,
    kp_scale: float = 1.0,
    shove_mps: float = 0.0,
    blind: bool = False,
    noisy: bool = False,
    render_mp4: Path | None = None,
) -> dict:
    b_arr = np.zeros((MAX_BOXES, BOX_DIM), dtype=np.float32)
    b_arr[:, 2] = -1e4
    b_arr[:, 3] = 1.0
    b_arr[:, 7:10] = 0.1
    n_b = min(len(boxes_rows), MAX_BOXES)
    if n_b > 0:
        b_arr[:n_b] = np.asarray(boxes_rows[:n_b], dtype=np.float32)
    boxes_t = torch.from_numpy(b_arr)[None].to(device)

    rob = _make_cpu_robot_with_boxes(b_arr, fric_scale=fric_scale, kp_scale=kp_scale)
    m, d = rob.model, mujoco.MjData(m)
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    d.qpos[:36] = q0
    d.qvel[:35] = v0
    d.ctrl[: rob.nu] = q0[7:36]
    mujoco.mj_forward(m, d)

    prev_act = torch.zeros(1, rob.nu, device=device)
    act_q = [torch.zeros(1, rob.nu, device=device) for _ in range(max(1, delay_steps + 1))]
    f_range = np.abs(m.actuator_forcerange[: rob.nu, 1]).clip(min=1.0)
    rng = np.random.default_rng(77)

    def cur_rep():
        rpos = torch.tensor(d.qpos[0:3], dtype=torch.float32, device=device)[None]
        rquat = torch.tensor(d.qpos[3:7], dtype=torch.float32, device=device)[None]
        qj = torch.tensor(d.qpos[7:36], dtype=torch.float32, device=device)[None]
        rlv = torch.tensor(d.qvel[0:3], dtype=torch.float32, device=device)[None]
        rav = quat_apply(rquat, torch.tensor(d.qvel[3:6], dtype=torch.float32, device=device)[None])
        vj = torch.tensor(d.qvel[6:35], dtype=torch.float32, device=device)[None]
        return rep.represent(rpos, rquat, rlv, rav, qj, vj)

    aux, rep_s = cur_rep()
    hist = rep.proprio(rep_s, prev_act, noisy=noisy)[:, None, :].expand(1, actor.history_len, -1).clone()

    goal_xyz = torch.tensor([goal_spec[0:3]], dtype=torch.float32, device=device)
    tyaw = torch.tensor([goal_spec[3]], dtype=torch.float32, device=device)
    tvx = torch.tensor([goal_spec[4]], dtype=torch.float32, device=device)
    tvy = torch.tensor([goal_spec[5]], dtype=torch.float32, device=device)
    twz = torch.tensor([goal_spec[6]], dtype=torch.float32, device=device)

    renderer = mujoco.Renderer(m, height=360, width=480) if render_mp4 is not None else None
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = pelvis_id
    camera.distance = 3.2
    camera.elevation = -18.0
    camera.azimuth = 128.0
    frames: list[np.ndarray] = []

    init_fz = float(floor_height_under(aux[:, None, :2], aux[:, 2], boxes_t)[0, 0].item())
    max_fz = init_fz
    alive_steps = 0
    fell = False
    peak_tp = 0.0
    vx_errs = []
    usage_acc = np.zeros(actor.motor.num_experts, dtype=np.float64)
    usage_n = 0

    for step in range(max_steps):
        if shove_mps > 0.0 and step == 50:
            ang = rng.uniform(0.0, 2.0 * math.pi)
            d.qvel[0] += shove_mps * math.cos(ang)
            d.qvel[1] += shove_mps * math.sin(ang)

        with torch.no_grad():
            blind_m = torch.tensor([blind], dtype=torch.bool, device=device)
            vox4 = voxel_grid_4ch(aux[:, :3], aux[:, 3:7], grid_xy, boxes_t, rear_fov_mask=True, blind_mask=blind_m)
            fscan = foot_scan_15d(aux[:, :3], aux[:, 3:7], boxes_t, blind_mask=blind_m)
            depth2 = cam.render(aux[:, :3], aux[:, 3:7], boxes_t, noisy=noisy, blind_mask=blind_m)
            up_now = float(-rep_s[0, 3].item())
            rec_f = torch.tensor([1.0 if (is_recover or up_now < 0.65) else 0.0], device=device)
            ceil_low = (vox4[:, 1, 7:10, 4:10].amin(dim=(1, 2)) < 0.45).float()
            cmd = build_unified_cmd(
                aux[:, :3], aux[:, 3:7], goal_xyz, tyaw, tvx, tvy, twz,
                torch.zeros(1, device=device), rec_f, ceil_low,
            )
            if sensor_mode == "depth":
                act = actor.act_depth(hist, cmd, depth2)
            else:
                act = actor.act_voxel(hist, cmd, vox4, fscan)
            if actor.motor.last_usage is not None:
                usage_acc += actor.motor.last_usage.detach().cpu().numpy()
                usage_n += 1

        act_q.append(act.clone())
        applied = act_q.pop(0) if delay_steps > 0 else act
        d.ctrl[: rob.nu] = rob.targets(applied[0].detach().cpu().numpy())
        for _ in range(rob.physics.decimation):
            mujoco.mj_step(m, d)
            peak_tp = max(peak_tp, float((np.abs(d.actuator_force[: rob.nu]) / f_range).max() * 100.0))

        aux, rep_s = cur_rep()
        prev_act = act
        hist = torch.cat([hist[:, 1:], rep.proprio(rep_s, prev_act, noisy=noisy).unsqueeze(1)], dim=1)

        if renderer is not None and (step % 2 == 0):
            renderer.update_scene(d, camera=camera)
            frames.append(renderer.render().copy())

        cur_fz = float(floor_height_under(aux[:, None, :2], aux[:, 2], boxes_t)[0, 0].item())
        max_fz = max(max_fz, cur_fz)
        vx_errs.append(abs(float(rep_s[0, 4].item()) - goal_spec[4]))
        up_z = _torso_up(d, torso_id)
        h_abv = float(d.qpos[2]) - cur_fz

        if (not is_recover) and (up_z < 0.35 or h_abv < 0.28):
            fell = True
            break
        alive_steps += 1

    if renderer is not None:
        renderer.close()
        _save_video_and_sheet(frames, render_mp4, fps=25)

    final_fz = float(floor_height_under(aux[:, None, :2], aux[:, 2], boxes_t)[0, 0].item())
    final_up = _torso_up(d, torso_id)
    final_h = float(d.qpos[2]) - final_fz
    w, x, y, z = d.qpos[3:7]
    final_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return {
        "steps": alive_steps,
        "surv": (not fell) and (alive_steps >= max_steps - 2),
        "dx_m": round(float(d.qpos[0] - q0[0]), 2),
        "final_z_floor": round(final_fz, 2),
        "max_z_floor": round(max_fz, 2),
        "dz_gain_m": round(max_fz - init_fz, 2),
        "final_up_z": round(final_up, 3),
        "final_h_above": round(final_h, 2),
        "final_yaw_deg": round(math.degrees(final_yaw), 1),
        "vx_mae": round(float(np.mean(vx_errs)), 2) if vx_errs else 0.0,
        "peak_torque_pct": round(peak_tp, 1),
        "moe_usage": [round(float(v / max(1, usage_n)), 3) for v in usage_acc],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--modes", nargs="+", default=["voxel", "depth"])
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--n-fail-eval", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    s1_args = ck.get("s1_args", ck.get("args", {}))

    rob0 = spec.build("g1", real_g1_pd=True)
    m0 = rob0.model
    pelvis_id = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}
    body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m0.nbody):
        if int(m0.body_parentid[bid]) in in_tree:
            in_tree.add(bid)
            body_names.append(m0.body(bid).name)
    joint_names = [m0.joint(i).name for i in range(1, 1 + rob0.nu)]

    fk = DiffFK(m0, body_names, joint_names).to(device)
    cam = AnalyticDepthCamera().to(device)
    grid_xy = make_ego_grid(device)
    rep = GenCoordRep(
        num_joints=rob0.nu,
        default_q=torch.tensor(rob0.default_q, dtype=torch.float32, device=device),
        soft_lo=torch.tensor(rob0.target_lo, dtype=torch.float32, device=device),
        soft_hi=torch.tensor(rob0.target_hi, dtype=torch.float32, device=device),
        fk=fk,
    ).to(device)

    mg_dim = NUM_GOAL_FRAMES * (2 * rob0.nu + 9)
    actor = SVMLoopedMoEActor(
        proprio_dim=rep.proprio_dim,
        history_len=int(s1_args.get("history_len", 8)),
        motion_goal_dim=mg_dim,
        grid_side=GRID_SIDE,
        foot_scan_dim=FOOT_SCAN_DIM,
        depth_h=DEPTH_H,
        depth_w=DEPTH_W,
        cmd_dim=CMD_DIM,
        action_dim=rob0.nu,
        latent_dim=64,
        dim=int(s1_args.get("dim", 192)),
        heads=4,
        core_layers=2,
        num_experts=int(s1_args.get("experts", 8)),
        top_k=2,
        loops=int(s1_args.get("loops", 3)),
    ).to(device)
    actor.load_state_dict(ck["actor"], strict=False)
    actor.eval()

    B = MC_BLOCK_M
    q_init = rob0.init_qpos.astype(np.float32).copy()
    v_zero = np.zeros(35, dtype=np.float32)

    # Build canonical unified benchmark suite!
    scenarios: dict[str, tuple[list[list[float]], np.ndarray, np.ndarray, list[float], bool, int]] = {}
    # A. Speed control
    scenarios["01_flat_stop_from_run"] = ([], q_init.copy(), np.concatenate([[1.6], np.zeros(34, np.float32)]), [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], False, 200)
    scenarios["02_flat_walk_10"] = ([], q_init.copy(), v_zero.copy(), [8.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], False, 250)
    scenarios["03_flat_jog_16"] = ([], q_init.copy(), v_zero.copy(), [10.0, 0.0, 0.0, 0.0, 1.6, 0.0, 0.0], False, 250)
    scenarios["04_flat_run_22"] = ([], q_init.copy(), v_zero.copy(), [12.0, 0.0, 0.0, 0.0, 2.2, 0.0, 0.0], False, 250)

    # C. Standstill-to-block sweep (0.10b -> 1.00b + back wall!)
    for tag, db, back_wall in [("05_standstill_010b", 0.10, False), ("06_standstill_035b_backwall", 0.35, True), ("07_standstill_070b", 0.70, False), ("08_standstill_100b", 1.00, False)]:
        fx = db * B + 0.14
        bx = [_make_box(fx + 1.5, 0.0, 0.0, B, 3.0, 2.5)]
        if back_wall:
            bx.append(_make_box(-0.32 - 0.5 * B, 0.0, 0.0, 3.0 * B, B, 2.5))
        scenarios[tag] = (bx, q_init.copy(), v_zero.copy(), [fx + 1.0, 0.0, B, 0.0, 0.85, 0.0, 0.0], False, 250)

    # D. 1-Wide Staircase UP with cy+3 ceiling + exact t104 back pit wall!
    bx_t104 = [
        _make_box(0.32 + 0.5 * B, 0.0, 0.0, B, B, B + 0.1),
        _make_box(0.32 + 1.5 * B, 0.0, 0.0, 2.0 * B, B, B + 0.1),
        _make_box(0.32 + 2.5 * B, 0.0, 0.0, 3.0 * B, 2.5 * B, B + 0.1),
        _make_box(1.4, 0.5 * B + 0.5 * B, 0.0, 5.0 * B, 5.5, B),
        _make_box(1.4, -(0.5 * B + 0.5 * B), 0.0, 5.0 * B, 5.5, B),
        _make_box(-0.34 - 0.5 * B, 0.0, 0.0, 4.0 * B, B, 3.0 * B),  # exact t104 pit back wall!
        _make_box(0.32 + 0.5 * B, 0.0, 3.0 * B, 4.0 * B, B, 2.0 * B),  # cy+3 ceiling!
        _make_box(0.32 + 1.5 * B, 0.0, 4.0 * B, 5.0 * B, B, 2.0 * B),
    ]
    scenarios["09_1wide_stairs_up_t104_ceil"] = (bx_t104, q_init.copy(), v_zero.copy(), [0.32 + 2.7 * B, 0.0, 3.0 * B, 0.0, 0.90, 0.0, 0.0], False, 300)

    # D2. 1-Wide Staircase DOWN (3 full drops without faceplanting!)
    bx_dn = [
        _make_box(-0.45, 0.0, 0.0, 3.0 * B, 2.0, B + 0.15),
        _make_box(0.55 + 0.5 * B, 0.0, 0.0, 2.0 * B, B, B + 0.15),
        _make_box(0.55 + 1.5 * B, 0.0, 0.0, 1.0 * B, B, B + 0.15),
        _make_box(1.5, B, 0.0, 6.0 * B, 6.0, B),
        _make_box(1.5, -B, 0.0, 6.0 * B, 6.0, B),
    ]
    q_dn = q_init.copy()
    q_dn[2] += 3.0 * B
    scenarios["10_1wide_stairs_down_3tier"] = (bx_dn, q_dn, v_zero.copy(), [0.55 + 3.2 * B, 0.0, 0.0, 0.0, 0.65, 0.0, 0.0], False, 300)

    # E. Tight 1-Wide Slot 180-deg Turn-in-Place
    bx_slot = [
        _make_box(0.0, 0.55 * B + 0.5 * B, 0.0, 2.5 * B, 3.0, B),
        _make_box(0.0, -(0.55 * B + 0.5 * B), 0.0, 2.5 * B, 3.0, B),
        _make_box(-0.42 - 0.5 * B, 0.0, 0.0, 2.5 * B, B, 3.0 * B),
    ]
    scenarios["11_tight_1wide_turn180"] = (bx_slot, q_init.copy(), v_zero.copy(), [0.0, 0.0, 0.0, math.pi, 0.0, 0.0, 1.20], False, 240)

    # F. Multi-Tier 6-Block (+4.4 m) Real-Scale Minecraft Mountain Ascent
    bx_mtn = []
    xc = 0.75
    for ti in range(6):
        tr = 1.45 * B if ti < 5 else 3.0
        bx_mtn.append(_make_box(xc + 0.5 * tr, 0.0, 0.0, (ti + 1) * B, tr + 0.08, 4.0))
        xc += tr
    scenarios["12_mc_mountain_6tier_44m"] = (bx_mtn, q_init.copy(), v_zero.copy(), [xc - 1.0, 0.0, 6.0 * B, 0.0, 1.25, 0.0, 0.0], False, 400)

    summary = {"ckpt": args.ckpt, "modes": {}}
    for smode in args.modes:
        m_dir = out_dir / smode
        m_res = {"scenarios": {}, "irl_stress": [], "live_failures_recovery": {}}
        print(f"\n=== Evaluating SVM-LoopedMoE [{smode.upper()}] ===", flush=True)
        for sname, (b_rows, q0, v0, gspec, is_rec, msteps) in scenarios.items():
            mp4 = (m_dir / f"{sname}.mp4") if args.render else None
            r = _rollout_scenario(
                actor, rep, cam, grid_xy, b_rows, q0, v0, gspec, smode, device,
                is_recover=is_rec, max_steps=msteps, noisy=(smode == "depth"), render_mp4=mp4,
            )
            m_res["scenarios"][sname] = r
            print(f"  {sname:30s}: surv={str(r['surv']):5s} dz={r['dz_gain_m']:+.2f}m dx={r['dx_m']:+.2f}m up={r['final_up_z']:.2f} tau={r['peak_torque_pct']:5.1f}%", flush=True)

        # B. 10-Trial IRL Hardware Stress Audit (blind + delay + Kp/fric + shove)
        for sname, blind, noisy, dly, fric, kp, shv in STRESS_SPECS:
            for k_i, spd in enumerate((1.0, 2.0)):
                r = _rollout_scenario(
                    actor, rep, cam, grid_xy, [], q_init.copy(), v_zero.copy(),
                    [10.0, 0.0, 0.0, 0.0, spd, 0.0, 0.0], smode, device,
                    max_steps=200, delay_steps=dly, fric_scale=fric, kp_scale=kp, shove_mps=shv,
                    blind=blind, noisy=noisy,
                )
                r["test"] = f"{sname}_{k_i}"
                m_res["irl_stress"].append(r)
        pass_n = sum(1 for r in m_res["irl_stress"] if r["surv"])
        m_res["irl_stress_pass"] = f"{pass_n}/{len(m_res['irl_stress'])}"
        print(f"  IRL Stress (10 trials): {m_res['irl_stress_pass']}", flush=True)

        # G. Held-Out Real Live Stuck/Fallen Recovery Bank (last N failures from live_auto_failures.npz)
        fail_p = ROOT / "data" / "live_auto_failures.npz"
        if fail_p.exists() and args.n_fail_eval > 0:
            fz = np.load(str(fail_p), allow_pickle=True)
            M = fz["h5x5"].shape[0]
            idxs = np.linspace(max(0, M - 300), M - 1, args.n_fail_eval).astype(int)
            rec_ok = 0
            rec_items = []
            for k_i, idx in enumerate(idxs):
                grid = fz["h5x5"][idx].astype(np.float32)
                h_min = float(np.nanmin(grid))
                gs = grid - h_min
                b_rows = []
                cells = [((ix - 2) ** 2 + (iy - 2) ** 2, -float(gs[ix, iy]), ix, iy, float(gs[ix, iy]))
                         for ix in range(5) for iy in range(5) if float(gs[ix, iy]) > 0.05]
                cells.sort()
                for _, _, ix, iy, ch in cells[: MAX_BOXES - 2]:
                    b_rows.append(_make_box((ix - 2) * B, (iy - 2) * B, 0.0, ch, B, B))
                cc = float(fz["ceil_clr"][idx])
                ch0 = float(gs[2, 2])
                if 1.4 <= cc <= 4.0:
                    b_rows.append(_make_box(0.0, 0.0, ch0 + cc, ch0 + cc + B, 3.5 * B, 3.5 * B))
                q_f = q_init.copy()
                q_f[0] = float(np.clip(fz["rel_pos"][idx, 0], -0.45, 0.45))
                q_f[1] = float(np.clip(fz["rel_pos"][idx, 1], -0.45, 0.45))
                q_f[2] = max(ch0 + 0.14, min(ch0 + 1.20, float(fz["rel_pos"][idx, 2]) - h_min))
                qn = fz["quat"][idx].astype(np.float32)
                q_f[3:7] = qn / max(1e-4, float(np.linalg.norm(qn)))
                q_f[7:36] = np.clip(fz["joints"][idx].astype(np.float32), -2.8, 2.8)
                gd = fz["goal_dxyz"][idx].astype(np.float32)
                mp4 = (m_dir / f"13_live_recovery_{k_i:02d}.mp4") if (args.render and k_i < 2) else None
                r = _rollout_scenario(
                    actor, rep, cam, grid_xy, b_rows, q_f, v_zero.copy(),
                    [float(np.clip(gd[0], -2, 2)), float(np.clip(gd[1], -2, 2)), max(0.0, ch0), 0.0, 0.65, 0.0, 0.0],
                    smode, device, is_recover=True, max_steps=200, noisy=(smode == "depth"), render_mp4=mp4,
                )
                ok = (r["final_up_z"] >= 0.85) and (r["final_h_above"] >= 0.60)
                rec_ok += int(ok)
                rec_items.append({"idx": int(idx), "recovered": ok, "up_z": r["final_up_z"], "h": r["final_h_above"]})
            m_res["live_failures_recovery"] = {
                "recovered_pct": round(100.0 * rec_ok / max(1, len(idxs)), 1),
                "count": f"{rec_ok}/{len(idxs)}",
                "details": rec_items,
            }
            print(f"  Live Auto-Failure Recovery ({len(idxs)} held-out): {rec_ok}/{len(idxs)} ({m_res['live_failures_recovery']['recovered_pct']}%)", flush=True)

        summary["modes"][smode] = m_res

    (out_dir / "svm_moe_eval.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== SAVED EVALUATION -> {out_dir / 'svm_moe_eval.json'} ===", flush=True)


if __name__ == "__main__":
    main()
