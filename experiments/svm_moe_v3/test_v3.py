"""Unit, coordinate-parity, self-occlusion, speed, and visual verification for SVM-LoopedMoE v3."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from experiments.supervisualmimic.boxes import BOX_DIM
from experiments.supervisualmimic.kinematics import DiffFK, quat_from_axis_angle
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe.voxel3d import MAX_BOXES, TerrainProbe3D
from experiments.svm_moe_v3.depth_cam_v3 import AnalyticDepthCameraV3, DEPTH_H, DEPTH_W, DepthEgoMap, MAP_HALF_M, MAP_RES_M, MAP_SIDE
from experiments.svm_moe_v3.models_v3 import CMD_V3_DIM, DynamicsMoEV3, INTER_DIM, N_INTER_TOK, SVMLoopedMoEActorV3


def main():
    torch.cuda.set_per_process_memory_fraction(0.502)
    dev = torch.device("cuda:0")
    sim = SvmBoxSim24V3(16, device="cuda:0")
    m = sim.robot.model
    assert not bool(m.eq_active0.any()), "Equality constraints must be inactive!"

    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}
    body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid)
            body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + sim.robot.nu)]
    print(f"Bodies={len(body_names)}, Joints={len(joint_names)}")

    fk_gpu = DiffFK(m, body_names, joint_names).to(dev)
    fk_cpu = DiffFK(m, body_names, joint_names).to("cpu")
    cam_gpu = AnalyticDepthCameraV3(body_names).to(dev)
    cam_cpu = AnalyticDepthCameraV3(body_names).to("cpu")
    print(f"Self-occlusion spheres: {int(cam_gpu.self_occ_idx.numel())}")

    # 0. Solid-box physics regression check (P0: d.geom_xpos & d.geom_xmat MUST update!)
    b_solid = torch.zeros((16, MAX_BOXES, BOX_DIM), device=dev)
    b_solid[:, :, 2] = -1e4; b_solid[:, :, 3] = 1.0; b_solid[:, :, 7:10] = 0.1
    b_solid[0, 0] = torch.tensor([0.0, 0.0, 0.375, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.75], device=dev)
    sim.set_world_boxes(torch.arange(16, device=dev), b_solid)
    q_s = torch.tensor(sim.robot.init_qpos, dtype=torch.float32, device=dev)[None].expand(16, -1).clone()
    q_s[0, 2] += 0.75
    sim.qpos[:, :36] = q_s; sim.qvel[:, :35] = 0.0; sim.ctrl[:, :sim.robot.nu] = q_s[:, 7:36]
    for _ in range(30):
        sim.step(torch.zeros((16, sim.robot.nu), device=dev))
    z_top = float(sim.qpos[0, 2].item())
    assert z_top > 1.35, f"SOLID BOX COLLISION REGRESSION! Robot fell through 0.75m box to z={z_top:.3f}"
    print(f"[PASS/CHECK] SvmBoxSim24V3 solid elevated box stand z={z_top:.3f}m (>1.35m)")

    # 1. Exact CPU vs Warp depth + self-occlusion parity (raise right arm into camera FOV!)
    B = 4
    q = torch.tensor(sim.robot.init_qpos, dtype=torch.float32)[None].expand(B, -1).clone()
    yaws = torch.tensor([0.0, 0.7854, 1.5708, -2.3562], dtype=torch.float32)
    z_ax = torch.tensor([[0.0, 0.0, 1.0]]).expand(B, 3)
    q[:, 3:7] = quat_from_axis_angle(z_ax, yaws)
    q[:, 0] = torch.tensor([0.0, 0.37, -0.53, 1.14])
    q[:, 1] = torch.tensor([0.0, -0.22, 0.48, -0.81])
    # Raise both arms forward so forearms/wrists enter the 58x87 RealSense FOV!
    for jnm, val in [("left_shoulder_pitch_joint", -0.85), ("right_shoulder_pitch_joint", -0.85),
                     ("left_elbow_joint", 0.35), ("right_elbow_joint", 0.35)]:
        if jnm in joint_names:
            q[:, 7 + joint_names.index(jnm)] = val

    # Place a 0.7323m block strictly at (+0.95m forward, +0.40m left) in EACH robot's yaw frame!
    boxes = torch.zeros((B, MAX_BOXES, BOX_DIM), dtype=torch.float32)
    boxes[:, :, 2] = -1e4; boxes[:, :, 3] = 1.0; boxes[:, :, 7:10] = 0.1
    fwd_d, left_d = 0.95, 0.40
    for b in range(B):
        cy, sy = math.cos(float(yaws[b])), math.sin(float(yaws[b]))
        bx = float(q[b, 0]) + fwd_d * cy - left_d * sy
        by = float(q[b, 1]) + fwd_d * sy + left_d * cy
        qw, qz = math.cos(0.5 * float(yaws[b])), math.sin(0.5 * float(yaws[b]))
        boxes[b, 0] = torch.tensor([bx, by, 0.36615, qw, 0.0, 0.0, qz, 0.55, 0.55, 0.7323])

    bpos_c, _, _, _ = fk_cpu(q[:, :3], q[:, 3:7], q[:, 7:36])
    d_c, zm_c, ve_c, cp_c, rd_c = cam_cpu.render_with_geometry(q[:, :3], q[:, 3:7], boxes, body_pos_w=bpos_c, noisy=False)

    q_g, boxes_g = q.to(dev), boxes.to(dev)
    bpos_g, _, _, _ = fk_gpu(q_g[:, :3], q_g[:, 3:7], q_g[:, 7:36])
    d_g, zm_g, ve_g, cp_g, rd_g = cam_gpu.render_with_geometry(q_g[:, :3], q_g[:, 3:7], boxes_g, body_pos_w=bpos_g, noisy=False)
    torch.cuda.synchronize()

    dep_diff = (d_g.cpu() - d_c).abs().max().item()
    ve_diff = (ve_g.cpu() - ve_c).abs().max().item()
    self_hits = ((d_g[:, 1].reshape(B, -1) > 0.5) & (ve_g < 0.5)).float().sum(dim=-1)
    print(f"[PASS/CHECK] Depth CPU vs Warp max_diff={dep_diff:.2e}, valid_env diff={ve_diff:.2e}, self_occ_px={self_hits.tolist()}")
    assert dep_diff < 1e-3, f"Depth parity failed: {dep_diff}"
    assert ve_diff < 1e-3, f"Valid-env parity failed: {ve_diff}"
    assert float(self_hits.min().item()) > 10, f"Expected raised limbs to self-occlude camera pixels! Got {self_hits.tolist()}"

    # 1b. Sky-miss check (P0.1): on open flat ground with no boxes, upper corner rays MUST be invalid (zero phantom dome!)
    empty_boxes = torch.zeros((1, MAX_BOXES, BOX_DIM), device=dev)
    empty_boxes[:, :, 2] = -1e4; empty_boxes[:, :, 3] = 1.0; empty_boxes[:, :, 7:10] = 0.1
    d_sky, _, _, _, _ = cam_gpu.render_with_geometry(q_g[:1, :3], q_g[:1, 3:7], empty_boxes, body_pos_w=bpos_g[:1], noisy=False)
    top_corner_val = float(d_sky[0, 1, 0, 0].item() + d_sky[0, 1, 0, -1].item())
    print(f"[PASS/CHECK] Sky-miss top-corner validity={top_corner_val:.1f} (must be 0.0!)")
    assert top_corner_val == 0.0, f"P0.1 regression! Phantom sky hit in corners: {top_corner_val}"

    # 1c. Overhead cy+3 ceiling check + independent ceil_conf (P0.6): slab z_bot=1.46m at x=+1.4m MUST set ceil_conf without fabricating floor!
    ceil_boxes = empty_boxes.clone()
    ceil_boxes[0, 0] = torch.tensor([float(q_g[0, 0]) + 1.4, float(q_g[0, 1]), 1.83, 1, 0, 0, 0, 1.4, 2.0, 0.73], device=dev)
    d_cl, zm_cl, ve_cl, cp_cl, rd_cl = cam_gpu.render_with_geometry(q_g[:1, :3], q_g[:1, 3:7], ceil_boxes, body_pos_w=bpos_g[:1], noisy=False)
    em_cl = DepthEgoMap(1, device=dev, side=MAP_SIDE)
    em_cl.reset(torch.arange(1, device=dev), q_g[:1, :2])
    em_cl.update(q_g[:1, :3], cp_cl, rd_cl, zm_cl, ve_cl, cam_gpu.ray_z_factor)
    ceil_hits = int((em_cl.ceil_conf > 0.5).sum().item())
    eg_cl = em_cl.query_ego(q_g[:1, :3], q_g[:1, 3:7])
    max_ch1 = float(eg_cl[0, 1].max().item())
    print(f"[PASS/CHECK] Overhead ceiling visibility: ceil_cells={ceil_hits}, max_ch1={max_ch1:.3f}")
    assert ceil_hits > 0 and max_ch1 > 0.05, f"Camera missed overhead ceiling! hits={ceil_hits}, ch1={max_ch1}"

    # 2. DepthEgoMap alignment test across ALL 4 yaws + roll + export/load state parity!
    emap_g = DepthEgoMap(B, device=dev, side=MAP_SIDE)
    emap_c = DepthEgoMap(B, device=torch.device("cpu"), side=MAP_SIDE)
    emap_g.reset(torch.arange(B, device=dev), q_g[:, :2])
    emap_c.reset(torch.arange(B), q[:, :2])
    emap_g.update(q_g[:, :3], cp_g, rd_g, zm_g, ve_g, cam_gpu.ray_z_factor)
    emap_c.update(q[:, :3], cp_c, rd_c, zm_c, ve_c, cam_cpu.ray_z_factor)
    eg_g = emap_g.query_ego(q_g[:, :3], q_g[:, 3:7]).cpu()
    eg_c = emap_c.query_ego(q[:, :3], q[:, 3:7])
    map_diff = (eg_g - eg_c).abs().max().item()
    print(f"[PASS/CHECK] EgoMap CPU vs Warp max_diff={map_diff:.2e}")
    assert map_diff < 1e-3, f"EgoMap CPU vs Warp mismatch: {map_diff}"

    # Verify export_state / load_state exact round-trip + 1-cell roll!
    cij_s, g5_s = emap_g.export_state()
    emap_r = DepthEgoMap(B, device=dev, side=MAP_SIDE)
    emap_r.load_state(cij_s, g5_s)
    rt_diff = (emap_r.query_ego(q_g[:, :3], q_g[:, 3:7]).cpu() - eg_g).abs().max().item()
    assert rt_diff < 2e-3, f"Native map export/load roundtrip diff too large: {rt_diff}"
    print(f"[PASS/CHECK] Native map export/load fp16 roundtrip max_diff={rt_diff:.2e}")

    # Verify box top (+0.7323m -> ch0 ~ +0.48) lands at exact (fwd=+0.95, left=+0.40) for ALL 4 yaws!
    for b in range(B):
        ch0 = eg_g[b, 0]  # (S, S): row=ego_y (+left), col=ego_x (+fwd)
        ch3 = eg_g[b, 3]
        masked = torch.where(ch3 > 0.5, ch0, torch.full_like(ch0, -9.0))
        peak_val = float(masked.max().item())
        flat_idx = int(masked.argmax().item())
        iy, ix = divmod(flat_idx, MAP_SIDE)
        px_m = -MAP_HALF_M + (ix + 0.5) * MAP_RES_M
        py_m = -MAP_HALF_M + (iy + 0.5) * MAP_RES_M
        err_x = abs(px_m - fwd_d)
        err_y = abs(py_m - left_d)
        print(f"  Yaw={math.degrees(float(yaws[b])):6.1f} deg: peak_ch0={peak_val:+.3f} at cell ({iy:2d},{ix:2d}) -> ego=({px_m:+.2f}m fwd, {py_m:+.2f}m left) [box center ({fwd_d:+.2f}, {left_d:+.2f}), half=0.275]")
        assert peak_val > 0.25 and err_x <= 0.38 and err_y <= 0.38, f"Box misaligned in EgoMap for yaw {b}: val={peak_val}, ({px_m}, {py_m})"

    # Save visual verification figure
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    dep0 = d_g[0, 0].cpu().numpy()
    val0 = d_g[0, 1].cpu().numpy()
    self0 = ((val0 > 0.5) & (ve_g[0].cpu().numpy().reshape(DEPTH_H, DEPTH_W) < 0.5)).astype(np.float32)
    axes[0].imshow(dep0, cmap="turbo", vmin=0, vmax=1)
    axes[0].set_title(f"58x87 D435i Depth (w/ limb occ)")
    axes[1].imshow(self0, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title(f"Self-Occ Mask ({int(self0.sum())} px)")
    im2 = axes[2].imshow(eg_g[0, 0].numpy(), origin="lower", cmap="coolwarm", vmin=-0.6, vmax=0.6,
                         extent=[-MAP_HALF_M, MAP_HALF_M, -MAP_HALF_M, MAP_HALF_M])
    rect = plt.Rectangle((fwd_d - 0.275, left_d - 0.275), 0.55, 0.55, fill=False, edgecolor="lime", lw=2)
    axes[2].add_patch(rect)
    axes[2].plot(0, 0, "ko", ms=6)
    axes[2].set_xlabel("Ego +X Forward (m)"); axes[2].set_ylabel("Ego +Y Left (m)")
    axes[2].set_title("EgoMap Ch0 floor_z_rel + GT box")
    axes[3].imshow(eg_g[0, 3].numpy(), origin="lower", cmap="viridis", vmin=0, vmax=1,
                   extent=[-MAP_HALF_M, MAP_HALF_M, -MAP_HALF_M, MAP_HALF_M])
    rect2 = plt.Rectangle((fwd_d - 0.275, left_d - 0.275), 0.55, 0.55, fill=False, edgecolor="red", lw=2)
    axes[3].add_patch(rect2)
    axes[3].set_xlabel("Ego +X Forward (m)"); axes[3].set_title("EgoMap Ch3 obs_conf")
    plt.tight_layout()
    plt.savefig("/tmp/v3_vis_verify.png", dpi=130)
    plt.close(fig)

    # 3. GPU Speed benchmark at B=1024, K=24
    B_sp = 1024
    rp = q_g[:1, :3].expand(B_sp, 3).contiguous()
    rq = q_g[:1, 3:7].expand(B_sp, 4).contiguous()
    bx = boxes_g[:1].expand(B_sp, MAX_BOXES, BOX_DIM).contiguous()
    bp = bpos_g[:1].expand(B_sp, len(body_names), 3).contiguous()
    em_sp = DepthEgoMap(B_sp, device=dev, side=MAP_SIDE)
    em_sp.reset(torch.arange(B_sp, device=dev), rp[:, :2])
    for _ in range(5):
        d2, zm, ve, cp, rd = cam_gpu.render_with_geometry(rp, rq, bx, body_pos_w=bp, noisy=True)
        em_sp.update(rp, cp, rd, zm, ve, cam_gpu.ray_z_factor)
        _ = em_sp.query_ego(rp, rq)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        d2, zm, ve, cp, rd = cam_gpu.render_with_geometry(rp, rq, bx, body_pos_w=bp, noisy=True)
        em_sp.update(rp, cp, rd, zm, ve, cam_gpu.ray_z_factor)
        _ = em_sp.query_ego(rp, rq)
    torch.cuda.synchronize()
    ms_vis = (time.perf_counter() - t0) * 1000.0 / 30.0
    print(f"[SPEED] B=1024 Depth(58x87+10sph) + EgoMap(32x32) = {ms_vis:.3f} ms/tick")

    # 4. Model forward/backward + Phase-B W_o=0 exact identity + CPU batch=1 latency
    rep = GenCoordRep(sim.robot.nu, sim.default_q, sim.lo, sim.hi, fk_gpu, dt=0.02, decimation=sim.robot.physics.decimation).to(dev)
    probe = TerrainProbe3D(m, fk_gpu).to(dev)
    actor = SVMLoopedMoEActorV3(rep.proprio_dim, 8, 670, DEPTH_H, DEPTH_W, MAP_SIDE, CMD_V3_DIM, sim.robot.nu).to(dev)
    dyn = DynamicsMoEV3(rep, sim.robot.nu, 3, probe.dim, sim.action_scale, sim.default_q).to(dev)

    hist = torch.randn(4, 8, rep.proprio_dim, device=dev)
    cmd = torch.randn(4, CMD_V3_DIM, device=dev)
    inter = torch.randn(4, N_INTER_TOK, INTER_DIM, device=dev)
    actor.eval()
    with torch.no_grad():
        a_no_inter = actor.act_deploy(hist, cmd, d_g, eg_g.to(dev), use_map=True, inter_raw=None)
        a_with_inter = actor.act_deploy(hist, cmd, d_g, eg_g.to(dev), use_map=True, inter_raw=inter)
        id_diff = (a_no_inter - a_with_inter).abs().max().item()
    print(f"[PASS/CHECK] Phase-B W_o=0 exact identity diff={id_diff:.2e}")
    assert id_diff < 1e-6, f"W_o=0 identity violated: {id_diff}"

    # Verify gradient flows through inter_encoder + inter_cross on step 0 of Phase B!
    actor.train()
    a_b = actor.act_deploy(hist, cmd, d_g, eg_g.to(dev), use_map=True, inter_raw=inter)
    a_b.pow(2).sum().backward()
    wo_grad = float(actor.motor.inter_cross.w_o.weight.grad.abs().max().item())
    print(f"[PASS/CHECK] Phase-B step-0 W_o grad max={wo_grad:.2e}")
    assert wo_grad > 1e-6, "W_o gradient vanished at step 0!"

    # 4b. Delayed-action zero-Jacobian + torch.compile parity check on DynamicsMoEV3 (P0.9 & P1.4)!
    aux_d, rep_d = rep.represent(q_g[:, :3], q_g[:, 3:7], torch.zeros(B, 3, device=dev), torch.zeros(B, 3, device=dev), q_g[:, 7:36], torch.zeros(B, 29, device=dev))
    tf_d = probe(aux_d, q_g[:, 7:36], boxes_g)
    a_cur = torch.randn(B, 29, device=dev, requires_grad=True)
    a_hld = torch.randn(B, 29, device=dev, requires_grad=True)
    ctx_del = torch.tensor([[1.0, 1.0, 1.0]], device=dev).expand(B, 3).clone()
    _, nr_del, bal_del, areg_del = dyn(rep_d, a_cur, a_hld, aux_d, ctx_del, tf_d)
    (nr_del.pow(2).sum() + bal_del + areg_del).backward()
    g_cur_del = float(a_cur.grad.abs().max().item())
    g_hld_del = float(a_hld.grad.abs().max().item())
    print(f"[PASS/CHECK] DynamicsMoEV3 delay=1 grad: |d/d_act|={g_cur_del:.2e} (must be 0!), |d/d_held|={g_hld_del:.2e}")
    assert g_cur_del == 0.0 and g_hld_del > 1e-6, f"Delayed Jacobian leak! cur={g_cur_del}, held={g_hld_del}"

    dyn_c = torch.compile(dyn)
    dyn.zero_grad(set_to_none=True)
    ctx_nodel = torch.tensor([[1.0, 1.0, 0.0]], device=dev).expand(B, 3).clone()
    na_e, nr_e, b_e, r_e = dyn(rep_d, a_cur.detach(), a_hld.detach(), aux_d, ctx_nodel, tf_d)
    na_c, nr_c, b_c, r_c = dyn_c(rep_d, a_cur.detach(), a_hld.detach(), aux_d, ctx_nodel, tf_d)
    c_diff = float((nr_e - nr_c).abs().max().item() + (b_e - b_c).abs().item() + (r_e - r_c).abs().item())
    print(f"[PASS/CHECK] DynamicsMoEV3 eager vs torch.compile max_diff={c_diff:.2e}")
    assert c_diff < 1e-4, f"Compiled dynamics mismatch: {c_diff}"

    # CPU batch-1 latency (real G1 onboard budget <= 20ms!)
    actor_cpu = actor.to("cpu").eval()
    h1, c1, d1, e1 = hist[:1].cpu(), cmd[:1].cpu(), d_g[:1].cpu(), eg_g[:1].cpu()
    with torch.no_grad():
        for _ in range(10):
            _ = actor_cpu.act_deploy(h1, c1, d1, e1, use_map=True)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = actor_cpu.act_deploy(h1, c1, d1, e1, use_map=True)
        ms_cpu = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(f"[SPEED] Batch-1 CPU deploy latency (58x87 CNN + 32x32 MapCNN + 3-loop 8E MoE) = {ms_cpu:.2f} ms/tick")
    print("ALL V3 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
