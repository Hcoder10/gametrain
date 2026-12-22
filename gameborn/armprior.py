"""The reach prior: which arm pose puts a palm on a point (a table from scripts/make_arm_table.py).

Looked up by trilinear interpolation for points given in the robot's own frame (forward, left, up from the pelvis,
yaw only). SketchEnv pays an arm for being near the table's pose while that hand has a target to reach: shaping
that exploration alone would almost never discover, and that does not change what the policy sees.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


class ArmPrior:
    def __init__(self, path: str | Path, joint_names, device):
        t = torch.load(path, map_location="cpu", weights_only=False)
        self.lo = torch.tensor([float(t["x"][0]), float(t["y"][0]), float(t["z"][0])], device=device)
        self.hi = torch.tensor([float(t["x"][-1]), float(t["y"][-1]), float(t["z"][-1])], device=device)
        # grid_sample wants [N, C, D, H, W] with the sample's (x, y, z) -> (W, H, D): ours is [X, Y, Z, 7]
        self.table = {s: t[s].permute(3, 2, 1, 0)[None].float().to(device) for s in ("left", "right")}
        names = list(joint_names)
        self.idx = {s: torch.tensor([names.index(f"{s}_{j}_joint") for j in ARM], device=device) for s in ("left", "right")}

    def pose(self, side: str, rel: torch.Tensor) -> torch.Tensor:
        """Arm joints [n, 7] that put that side's palm at rel [n, 3] (robot frame, from the pelvis)."""
        g = (2 * (rel - self.lo) / (self.hi - self.lo) - 1).clamp(-1, 1)
        out = F.grid_sample(self.table[side], g.view(1, -1, 1, 1, 3), mode="bilinear", align_corners=True)
        return out.view(7, -1).T

    def score(self, q: torch.Tensor, hand: torch.Tensor, target: torch.Tensor, root: torch.Tensor, yaw: torch.Tensor,
              width: float = 0.3) -> torch.Tensor:
        """How close each robot's arm (hand [n]: 0 left, 1 right) is to the pose that reaches target [n, 3]: 1 there,
        falling off with the mean squared joint error over `width` (rad^2). q [n, nu] joint angles; root [n, 3]."""
        d = target - root
        c, s = torch.cos(yaw), torch.sin(yaw)
        rel = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)
        out = torch.zeros(len(q), device=q.device)
        for k, side in enumerate(("left", "right")):
            sel = hand == k
            if sel.any():
                want = self.pose(side, rel[sel])
                have = q[sel][:, self.idx[side]]
                out[sel] = torch.exp(-(have - want).square().mean(1) / width)
        return out
