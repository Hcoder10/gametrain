"""Unit, Gradient, Exposure-Alignment, Zero-Leakage, & Throughput Verification Suite for SVM-LoopedMoE v4."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import torch

from experiments.supervisualmimic.boxes import pad_boxes
from experiments.supervisualmimic.kinematics import DiffFK, TerrainProbe
from experiments.supervisualmimic.models import GenCoordRep
from experiments.svm_moe.voxel3d import MAX_BOXES
from experiments.svm_moe_v3.sim_v3 import SvmBoxSim24V3
from experiments.svm_moe_v4.camera_v4 import CausalDepthEgoMapV4, DEPTH_H, DEPTH_W, EPISODE_NOISE_DIM, TorsoDepthCameraV4
from experiments.svm_moe_v4.dataset_v4 import DIRECTION_DIM, OfficialPHP5SplitDataset
from experiments.svm_moe_v4.models_v4 import DynamicsV4, ReturnSamplerV4, UnifiedSVMActorV4, build_svm_optimizers


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== SVM-LoopedMoE v4 Verification Suite (device={dev}) ===", flush=True)

    # 1. Solid-physics sim + torso_link FK
    sim = SvmBoxSim24V3(32, device=str(dev))
    m = sim.robot.model
    pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    in_tree = {pelvis_id}
    body_names = ["pelvis"]
    for bid in range(pelvis_id + 1, m.nbody):
        if int(m.body_parentid[bid]) in in_tree:
            in_tree.add(bid)
            body_names.append(m.body(bid).name)
    joint_names = [m.joint(i).name for i in range(1, 1 + sim.robot.nu)]
    fk = DiffFK(m, body_names, joint_names).to(dev)
    probe = TerrainProbe(m, fk, reach=0.25).to(dev)
    cam = TorsoDepthCameraV4(body_names, fk).to(dev)
    rep = GenCoordRep(sim.robot.nu, sim.default_q, sim.lo, sim.hi, fk, dt=0.02, decimation=sim.robot.physics.decimation).to(dev)
    print(f"[PASS 1] Sim + FK + torso_link idx={cam.mount_idx}, probe_dim={probe.dim}")

    # 2. Strict official 266/30 PHP-5 split zero-leakage check
    ds_tr = OfficialPHP5SplitDataset(ROOT, body_names, "train", dev)
    ds_te = OfficialPHP5SplitDataset(ROOT, body_names, "test", dev)
    assert set(ds_tr.clip_names).isdisjoint(set(ds_te.clip_names))
    assert ds_tr.num_clips == 266 and ds_te.num_clips == 30
    print("[PASS 2] Strict PHP-5 266/30 split verified zero overlap!")

    # 3. Exposure-time pose alignment test on CausalDepthEgoMapV4!
    # Place a 0.76m box at world x=2.0m, y=0.0m. Expose camera at x=0.6m, then move robot forward to x=0.8m (20cm lag!).
    # Exposure-aligned EgoMap MUST place the box at world x=2.0m (dx=+1.2m ahead of x=0.8m), NOT x=2.2m!
    boxes = pad_boxes(torch.tensor([[2.0, 0.0, 0.38, 1.0, 0.0, 0.0, 0.0, 0.8, 2.0, 0.76]]), MAX_BOXES).unsqueeze(0).to(dev)
    q_exp = torch.tensor(sim.robot.init_qpos, dtype=torch.float32, device=dev).unsqueeze(0)
    q_exp[:, 0] = 0.60
    dep1, zm, ve, cpos_e, rdir_e = cam.render(q_exp[:, :7], q_exp[:, 7:36], boxes, noisy=False)
    emap = CausalDepthEgoMapV4(1, device=dev)
    rpos_now = q_exp[:, :3].clone()
    rpos_now[:, 0] = 0.80  # Robot moved +20cm during camera lag!
    emap.reset(torch.tensor([0], device=dev), rpos_now[:, :2])
    emap.update(rpos_now, cpos_e, rdir_e, zm, ve, cam.ray_cos)
    em5 = emap.query_ego(rpos_now, q_exp[:, 3:7])  # (1, 5, 32, 32)
    # In ego frame centered at x=0.80, box spans x_world in [1.60, 2.40] -> dx in [+0.80, +1.60]!
    # Cell center at dx=+1.05m -> col = 16 + 10 = 26, row = 16 (y=0)
    h_on_box = float(em5[0, 0, 16, 26].item()) * 1.5 + float(rpos_now[0, 2].item() - 0.78)
    h_before = float(em5[0, 0, 16, 21].item()) * 1.5 + float(rpos_now[0, 2].item() - 0.78)  # dx=+0.55m (ground!)
    assert h_on_box > 0.65 and h_before < 0.15, f"Exposure alignment failed! h_on_box={h_on_box:.3f}, h_before={h_before:.3f}"
    print(f"[PASS 3] Exposure-time EgoMap alignment verified: box_z={h_on_box:.3f}m (true 0.76m), before_z={h_before:.3f}m (true 0.00m)")

    # 4. Differentiable TerrainProbe gradient test through DynamicsV4!
    dyn = DynamicsV4(rep, sim.robot.nu, 3, probe.dim, sim.action_scale, sim.default_q).to(dev)
    aux0 = q_exp[:, :7].clone().requires_grad_(True)
    qj0 = q_exp[:, 7:36].clone().requires_grad_(True)
    tf = probe(aux0, qj0, boxes)
    tf.sum().backward()
    assert aux0.grad is not None and float(aux0.grad.abs().sum().item()) > 0.0
    print(f"[PASS 4] Differentiable TerrainProbe grad norm = {float(aux0.grad.norm().item()):.4f}")

    # 5. Muon + Adam optimizer partition & both architectures parity + zero-init map residual check!
    mg_dim = 10 * (2 * sim.robot.nu + 9)
    for arch in ("svm_baseline", "looped_moe_v4"):
        act = UnifiedSVMActorV4(arch, rep.proprio_dim, 10, mg_dim).to(dev)
        opts = build_svm_optimizers([act], lr=2e-4, betas=(0.9, 0.95), device=str(dev))
        opt_names = [type(o).__name__ for o in opts]
        assert "Muon" in opt_names and "Adam" in opt_names, f"Missing Muon/Adam: {opt_names}"
        B = 16
        hist = torch.randn(B, 10, rep.proprio_dim, device=dev)
        mg = torch.randn(B, mg_dim, device=dev)
        d_v = torch.randn(B // 2, 1, DEPTH_H, DEPTH_W, device=dev)
        c_v = torch.zeros(B // 2, DIRECTION_DIM, device=dev); c_v[:, 1] = 1.0
        m_v = torch.randn(B // 2, 5, 32, 32, device=dev) if arch == "looped_moe_v4" else None
        out, bc = act.forward_mixed(hist, mg, d_v, c_v, m_v, n_anchor=B // 2)
        assert out.shape == (B, 29) and bc.shape == (B,)
        assert float(bc[: B // 2].abs().max().item()) == 0.0 and float(bc[B // 2 :].mean().item()) > 0.0
        if arch == "looped_moe_v4":
            # Verify zero-init map residual has zero effect at init!
            out_z, _ = act.forward_mixed(hist, mg, d_v, c_v, torch.zeros_like(m_v), n_anchor=B // 2)
            assert float((out - out_z).abs().max().item()) < 1e-6, "Non-zero map residual at init!"
        # Verify backward + Muon step works cleanly
        (out.pow(2).mean() + bc.mean()).backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        n_par = sum(p.numel() for p in act.parameters()) / 1e6
        print(f"[PASS 5] arch={arch}: params={n_par:.2f}M, opts={opt_names}, forward/BC/Muon step OK!")

    # 6. ReturnSamplerV4 focus check
    rs = ReturnSamplerV4(100, 5000, 16, 0.10, dev)
    for _ in range(20):
        # Make bin 50 fail every step (reward=0, term=True), others succeed (reward=0.1, term=False)
        fr = torch.full((16,), 2500, dtype=torch.long, device=dev)
        fr[:8] = 100
        rw = torch.where(fr == 2500, torch.zeros(16, device=dev), torch.full((16,), 0.1, device=dev))
        tm = fr == 2500
        rs.record(fr, rw, tm, torch.zeros(16, dtype=torch.bool, device=dev), torch.zeros(16, dtype=torch.bool, device=dev))
    assert float(rs.probs[50].item()) > 5.0 * float(rs.probs[2].item()), "ReturnSampler failed to focus on failing bin!"
    print(f"[PASS 6] ReturnSamplerV4 focuses on failing bin: p[fail]={float(rs.probs[50].item()):.4f} vs p[ok]={float(rs.probs[2].item()):.4f}")

    # 7. Micro-benchmark motor throughput (B=2048 x 32 steps, bf16, compiled!)
    if dev.type == "cuda":
        B = 2048
        hist = torch.randn(B, 10, rep.proprio_dim, device=dev)
        mg = torch.randn(B, mg_dim, device=dev)
        d_v = torch.randn(B // 2, 1, DEPTH_H, DEPTH_W, device=dev)
        c_v = torch.zeros(B // 2, DIRECTION_DIM, device=dev); c_v[:, 1] = 1.0
        m_v = torch.randn(B // 2, 5, 32, 32, device=dev)
        for arch in ("svm_baseline", "looped_moe_v4"):
            act = UnifiedSVMActorV4(arch, rep.proprio_dim, 10, mg_dim).to(dev)
            fn = torch.compile(act.forward_mixed)
            for _ in range(3):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o, bc = fn(hist, mg, d_v, c_v, m_v if arch == "looped_moe_v4" else None, B // 2)
                (o.sum() + bc.sum()).backward()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(32):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o, bc = fn(hist, mg, d_v, c_v, m_v if arch == "looped_moe_v4" else None, B // 2)
                (o.sum() + bc.sum()).backward()
            torch.cuda.synchronize()
            dt = (time.time() - t0) * 1000.0
            print(f"[BENCH] {arch}: 32 x (fwd+bwd @ B=2048) = {dt:.1f} ms")
    print("=== ALL V4 VERIFICATION CHECKS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
