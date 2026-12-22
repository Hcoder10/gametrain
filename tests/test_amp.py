"""Tests for Adversarial Motion Priors (gameborn/amp.py) and video_to_g1 retargeting."""
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import torch

from gameborn.amp import AMPDiscriminator, MotionLibrary, amp_features, amp_joint_indices


def test_motion_library_and_discriminator_learn_real_vs_fake():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as td:
        t = np.linspace(0, 2 * np.pi, 60)
        q = np.zeros((60, 29), dtype=np.float32)
        q[:, 22] = 0.8 * np.sin(t)
        q[:, 25] = 0.5 * np.cos(t)
        qd = np.gradient(q, 0.02, axis=0).astype(np.float32)
        np.savez(Path(td) / "slash.npz", q=q, qd=qd, fps=50.0)

        lib = MotionLibrary(td, mode="upper", device="cpu")
        assert len(lib) == 59 and lib.trans_dim == 68
        disc = AMPDiscriminator(lib.trans_dim, hidden=(64, 32), grad_pen=2.0)
        disc.set_norm(lib.mean, lib.std)
        opt = torch.optim.Adam(disc.parameters(), lr=3e-3)

        real = lib.sample(128)
        fake = real + 2.0 * torch.randn_like(real)
        r0 = disc.reward(real)
        assert (r0 >= 0.0).all() and (r0 <= 1.0).all()
        for _ in range(40):
            loss, stats = disc.loss(real, fake)
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert disc.reward(real).mean() > disc.reward(fake).mean() + 0.35
        assert stats["gp"] >= 0.0


def test_video_retarget_from_coco_keypoints_json():
    import json
    with tempfile.TemporaryDirectory() as td:
        kps = []
        for i in range(15):
            # 17 COCO keypoints: shoulders at (100,100) & (200,100), right wrist sweeping left-to-right
            frame = [[150.0, 150.0, 0.9]] * 17
            frame[5] = [100.0, 100.0, 0.99]
            frame[6] = [200.0, 100.0, 0.99]
            frame[9] = [90.0, 130.0, 0.99]
            frame[10] = [240.0 - 12.0 * i, 110.0 - 2.0 * i, 0.99]
            kps.append(frame)
        kp_path = Path(td) / "demo.json"
        out_npz = Path(td) / "demo.npz"
        json.dump({"fps": 30.0, "keypoints": kps}, open(kp_path, "w"))
        subprocess.run([".venv/bin/python", "scripts/video_to_g1.py", "--keypoints", str(kp_path), "--out", str(out_npz)], check=True)
        d = np.load(out_npz)
        assert d["q"].shape[1] == 29 and d["qd"].shape == d["q"].shape and len(d["q"]) >= 20
        assert np.isfinite(d["q"]).all() and np.isfinite(d["qd"]).all()
