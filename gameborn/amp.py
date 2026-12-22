"""Adversarial Motion Priors (AMP) for natural human-style upper-body, full-body, and 68-D wrist-free full-state locomotion."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = q[:, 0:1], q[:, 1:4]
    return v * (2.0 * w * w - 1.0) - torch.cross(u, v, dim=1) * (2.0 * w) + u * (u * v).sum(1, keepdim=True) * 2.0


def yaw_of(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


UPPER_BODY_IDX = tuple(range(12, 29))
FULL_BODY_IDX = tuple(range(0, 29))
# 23 locomotion joints: 12 legs (0..11) + 3 waist (12..14) + 8 shoulder/elbow (15..18, 22..25).
# Excludes the 6 wrist DOFs (19..21, 26..28) whose LAFAN1 retargeting has a static +-0.75 rad pronation offset.
LOCO_23_IDX = tuple(range(0, 19)) + tuple(range(22, 26))
# Slice indices into the 80-D bank [q(29), 0.1*qd(29), v(3), 0.25*w(3), grav(3), rz(1), key_pos(12)] -> 68-D
FULL_STATE_68_SLICE = list(LOCO_23_IDX) + [29 + i for i in LOCO_23_IDX] + list(range(58, 80))
VX_COL_68 = 46  # 23 + 23 = index of v_local.x in 68-D vector
VEL_SCALE = 0.1
FULL_STATE_DIM = 68  # 23 + 23 + 3 + 3 + 3 + 1 + 12


def amp_joint_indices(mode: str = "upper") -> tuple[int, ...]:
    if mode == "upper":
        return UPPER_BODY_IDX
    if mode == "full":
        return FULL_BODY_IDX
    raise ValueError(f"unknown amp mode {mode!r}; expected 'upper', 'full', or 'full_state'")


def amp_features(jq: torch.Tensor, jv: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.cat([jq[:, idx], VEL_SCALE * jv[:, idx]], dim=-1)


def amp_full_state_features(env) -> torch.Tensor:
    """68-D wrist-free Full-State AMP descriptor matching sliced `lafan_amp_50hz.pt` bit-for-bit."""
    qpos = env.sim.qpos
    qvel = env.sim.qvel
    pos = qpos[:, 0:3]
    quat = qpos[:, 3:7]
    j_idx = getattr(env, "_amp_loco_idx", None)
    if j_idx is None:
        j_idx = torch.tensor(LOCO_23_IDX, dtype=torch.long, device=qpos.device)
        env._amp_loco_idx = j_idx
    q = qpos[:, env.qadr][:, j_idx]
    qd = qvel[:, env.vadr][:, j_idx]
    v_local = quat_rotate_inverse(quat, qvel[:, 0:3])
    w_local = qvel[:, 3:6]
    grav_local = quat_rotate_inverse(env.xquat[:, env.torso], env.down)
    gz = env._ground(pos[:, 0:1], pos[:, 1:2])[:, 0]
    root_z = (pos[:, 2] - gz).clamp(0.0, 2.0)[:, None]
    yaw = yaw_of(quat)
    cy = torch.cos(-yaw)[:, None]
    sy = torch.sin(-yaw)[:, None]
    pts = torch.cat([env.site[:, env.feet], env.xpos[:, env.hand_bodies]], dim=1) - pos[:, None, :]
    rx = cy * pts[..., 0] - sy * pts[..., 1]
    ry = sy * pts[..., 0] + cy * pts[..., 1]
    key_pos = torch.stack([rx, ry, pts[..., 2]], dim=-1).reshape(pos.shape[0], 12)
    return torch.cat([q, VEL_SCALE * qd, v_local, 0.25 * w_local, grav_local, root_z, key_pos], dim=-1)


class MotionLibrary:
    def __init__(self, folder: str | Path, mode: str = "upper", device: str | torch.device = "cuda:0"):
        self.folder = Path(folder)
        self.mode = mode
        self.device = torch.device(device)
        self.idx = torch.tensor(amp_joint_indices(mode), dtype=torch.long, device=self.device)
        files = sorted(self.folder.glob("*.npz")) if self.folder.is_dir() else [self.folder]
        if not files:
            raise FileNotFoundError(f"no .npz motion clips found in {self.folder}")
        pairs, self.clip_names = [], []
        for f in files:
            d = np.load(f, allow_pickle=True)
            q = torch.as_tensor(d["q"], dtype=torch.float32, device=self.device)
            qd = torch.as_tensor(d["qd"], dtype=torch.float32, device=self.device)
            phi = amp_features(q, qd, self.idx)
            if len(phi) >= 2:
                pairs.append(torch.cat([phi[:-1], phi[1:]], dim=-1))
                self.clip_names.append(f.stem)
        self.transitions = torch.cat(pairs, dim=0)
        self.feat_dim = self.transitions.shape[1] // 2
        self.trans_dim = self.transitions.shape[1]
        self.mean = self.transitions.mean(dim=0)
        self.std = self.transitions.std(dim=0).clamp(min=0.05)

    def __len__(self) -> int:
        return int(self.transitions.shape[0])

    def sample(self, batch_size: int) -> torch.Tensor:
        return self.transitions[torch.randint(0, len(self), (batch_size,), device=self.device)]


class FullStateMotionLibrary:
    """50 Hz LAFAN1 68-D Wrist-Free Full-State AMP + Speed-Matched + RSI bank (`lafan_amp_50hz.pt`)."""

    def __init__(self, pt_path: str | Path, device: str | torch.device = "cuda:0", cat_weights: dict[str, float] | None = None):
        self.pt_path = Path(pt_path)
        self.mode = "full_state"
        self.device = torch.device(device)
        data = torch.load(self.pt_path, map_location="cpu", weights_only=False)
        raw_fd = int(data["feat_dim"])
        if raw_fd == 80:
            sl = FULL_STATE_68_SLICE
            sl2 = sl + [80 + i for i in sl]
        elif raw_fd == FULL_STATE_DIM:
            sl2 = list(range(2 * FULL_STATE_DIM))
        else:
            raise ValueError(f"Unexpected feat_dim={raw_fd} in {pt_path}")
        self.feat_dim = FULL_STATE_DIM
        self.trans_dim = 2 * FULL_STATE_DIM
        self.categories: dict[str, dict] = {}
        self.clip_names: list[str] = []
        all_tr = []
        for cat, b in data["categories"].items():
            tr = b["transitions"][:, sl2].to(self.device)
            # Filter out standing/fidgeting frames from walk so walk prior is active human walking (>= 0.35 m/s)
            if cat == "walk":
                active = tr[:, VX_COL_68] >= 0.35
                if int(active.sum()) >= 1000:
                    tr = tr[active]
            self.categories[cat] = {
                "transitions": tr,
                "rsi": {k: v.to(self.device) for k, v in b["rsi"].items()},
            }
            all_tr.append(tr)
            self.clip_names.append(f"{cat}({len(tr)})")
        cat_all = torch.cat(all_tr, dim=0)
        self.mean = cat_all.mean(dim=0)
        self.std = cat_all.std(dim=0).clamp(min=0.05)
        self.cat_names = list(self.categories.keys())
        w_map = cat_weights or {"walk": 0.30, "run": 0.35, "sprint": 0.25, "jump": 0.10}
        ws = [float(w_map.get(c, 0.25)) for c in self.cat_names]
        s = sum(ws)
        self.cat_probs = [w / s for w in ws]

        # Build speed-binned index pools across walk+run+sprint for exact speed-conditioned AMP!
        loco_parts = [self.categories[c]["transitions"] for c in ("walk", "run", "sprint") if c in self.categories]
        self._loco_all = torch.cat(loco_parts, dim=0) if loco_parts else cat_all
        vx = self._loco_all[:, VX_COL_68]
        # 5 clean speed bins: [0.35..0.95], [0.95..1.45], [1.45..1.95], [1.95..2.55], [2.55..3.60]
        edges = [(0.35, 0.95), (0.95, 1.45), (1.45, 1.95), (1.95, 2.55), (2.55, 3.60)]
        self._speed_bins: list[torch.Tensor] = []
        for lo, hi in edges:
            idx = torch.nonzero((vx >= lo) & (vx < hi), as_tuple=False).squeeze(-1)
            if len(idx) == 0:
                idx = torch.arange(len(self._loco_all), device=self.device)
            self._speed_bins.append(idx)
        self._bin_edges = torch.tensor([0.95, 1.45, 1.95, 2.55], device=self.device)

    def __len__(self) -> int:
        return sum(len(b["transitions"]) for b in self.categories.values())

    def sample(self, batch_size: int) -> torch.Tensor:
        parts, rem = [], batch_size
        for i, cat in enumerate(self.cat_names):
            k = rem if i == len(self.cat_names) - 1 else int(round(batch_size * self.cat_probs[i]))
            if k <= 0:
                continue
            rem -= k
            tr = self.categories[cat]["transitions"]
            parts.append(tr[torch.randint(0, len(tr), (k,), device=self.device)])
        return torch.cat(parts, dim=0)

    def sample_speed_matched(self, cmd_speeds: torch.Tensor, jump_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Sample real LAFAN1 transitions matched to each policy sample's commanded speed (and jump regime)."""
        k = int(cmd_speeds.shape[0])
        out = torch.empty((k, self.trans_dim), dtype=torch.float32, device=self.device)
        cmd_speeds = cmd_speeds.to(self.device)
        if jump_mask is not None:
            jump_mask = jump_mask.to(self.device)
        bins = torch.bucketize(cmd_speeds.clamp(0.35, 3.50), self._bin_edges)
        for bi in range(len(self._speed_bins)):
            m = (bins == bi)
            if jump_mask is not None:
                m = m & (~jump_mask)
            n_m = int(m.sum())
            if n_m > 0:
                pool = self._speed_bins[bi]
                pick = pool[torch.randint(0, len(pool), (n_m,), device=self.device)]
                out[m] = self._loco_all[pick]
        if jump_mask is not None and bool(jump_mask.any()) and "jump" in self.categories:
            n_j = int(jump_mask.sum())
            jtr = self.categories["jump"]["transitions"]
            out[jump_mask] = jtr[torch.randint(0, len(jtr), (n_j,), device=self.device)]
        return out

    def sample_rsi(self, k: int, cat_probs: list[float] | None = None) -> dict[str, torch.Tensor]:
        probs = cat_probs or self.cat_probs
        keys = ("root_z", "quat", "q", "v_local", "w_local", "qd", "speed_xy", "yaw")
        out: dict[str, list[torch.Tensor]] = {key: [] for key in keys}
        rem = k
        for i, cat in enumerate(self.cat_names):
            nk = rem if i == len(self.cat_names) - 1 else int(round(k * probs[i]))
            if nk <= 0:
                continue
            rem -= nk
            rsi = self.categories[cat]["rsi"]
            valid = getattr(self, "_rsi_valid", {}).get(cat)
            if valid is None:
                if not hasattr(self, "_rsi_valid"):
                    self._rsi_valid = {}
                vmask = (rsi["speed_xy"] <= 3.0) & (rsi["root_z"] >= 0.62) & (rsi["root_z"] <= 0.86)
                if cat == "walk":
                    vmask = vmask & (rsi["speed_xy"] >= 0.35)
                valid = torch.nonzero(vmask, as_tuple=False).squeeze(-1)
                if len(valid) == 0:
                    valid = torch.arange(len(rsi["root_z"]), device=self.device)
                self._rsi_valid[cat] = valid
            idx = valid[torch.randint(0, len(valid), (nk,), device=self.device)]
            for key in keys:
                out[key].append(rsi[key][idx])
        merged = {key: torch.cat(out[key], dim=0) for key in keys}
        perm = torch.randperm(k, device=self.device)
        return {key: v[perm] for key, v in merged.items()}


class AMPDiscriminator(nn.Module):
    def __init__(self, trans_dim: int, hidden: tuple[int, ...] = (512, 256), grad_pen: float = 5.0):
        super().__init__()
        self.grad_pen = grad_pen
        self.register_buffer("mean", torch.zeros(trans_dim))
        self.register_buffer("std", torch.ones(trans_dim))
        layers: list[nn.Module] = []
        d = trans_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)
        nn.init.uniform_(self.head.weight, -0.05, 0.05)
        nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def set_norm(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp(min=0.05))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).clamp(-10.0, 10.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(self._norm(x))).squeeze(-1)

    @torch.no_grad()
    def reward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return (1.0 - 0.25 * (logits - 1.0).square()).clamp(0.0, 1.0)

    def loss(self, real: torch.Tensor, fake: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        real_n = self._norm(real).detach().requires_grad_(True)
        fake_n = self._norm(fake).detach()
        d_real = self.head(self.trunk(real_n)).squeeze(-1)
        d_fake = self.head(self.trunk(fake_n)).squeeze(-1)
        loss_real = 0.5 * (d_real - 1.0).square().mean()
        loss_fake = 0.5 * (d_fake + 1.0).square().mean()
        grads = torch.autograd.grad(d_real.sum(), real_n, create_graph=True)[0]
        gp = 0.5 * self.grad_pen * grads.square().sum(dim=-1).mean()
        total = loss_real + loss_fake + gp
        return total, dict(loss=float(total.detach()), d_real=float(d_real.detach().mean()), d_fake=float(d_fake.detach().mean()), gp=float(gp.detach()))


FRAME_45_DIM = 45
VX_COL_45 = 23  # 23 q_loco -> index 23 is v_local.x


def amp_kinematic_45_features(env) -> torch.Tensor:
    """45-D clean kinematic frame (NO raw qd chatter, NO 6 wrist DOFs) matching `lafan_amp_50hz_win5.pt` bit-for-bit."""
    qpos = env.sim.qpos
    qvel = env.sim.qvel
    pos = qpos[:, 0:3]
    quat = qpos[:, 3:7]
    j_idx = getattr(env, "_amp_loco_idx", None)
    if j_idx is None:
        j_idx = torch.tensor(LOCO_23_IDX, dtype=torch.long, device=qpos.device)
        env._amp_loco_idx = j_idx
    q = qpos[:, env.qadr][:, j_idx]
    v_local = quat_rotate_inverse(quat, qvel[:, 0:3])
    w_local = qvel[:, 3:6]
    grav_local = quat_rotate_inverse(env.xquat[:, env.torso], env.down)
    gz = env._ground(pos[:, 0:1], pos[:, 1:2])[:, 0]
    root_z = (pos[:, 2] - gz).clamp(0.0, 2.0)[:, None]
    yaw = yaw_of(quat)
    cy = torch.cos(-yaw)[:, None]
    sy = torch.sin(-yaw)[:, None]
    pts = torch.cat([env.site[:, env.feet], env.xpos[:, env.hand_bodies]], dim=1) - pos[:, None, :]
    rx = cy * pts[..., 0] - sy * pts[..., 1]
    ry = sy * pts[..., 0] + cy * pts[..., 1]
    key_pos = torch.stack([rx, ry, pts[..., 2]], dim=-1).reshape(pos.shape[0], 12)
    return torch.cat([q, v_local, 0.25 * w_local, grav_local, root_z, key_pos], dim=-1)


class StrideWindowMotionLibrary:
    """50 Hz CubicSpline LAFAN1 5-frame (0.40 s) Stride-Window AMP + Speed-Matched + RSI bank."""

    def __init__(self, pt_path: str | Path, device: str | torch.device = "cuda:0", cat_weights: dict[str, float] | None = None):
        self.pt_path = Path(pt_path)
        self.mode = "win5"
        self.device = torch.device(device)
        data = torch.load(self.pt_path, map_location="cpu", weights_only=False)
        self.frame_dim = int(data["frame_dim"])
        self.n_win = int(data["n_win"])
        self.stride_ticks = int(data["stride_ticks"])
        self.feat_dim = self.frame_dim
        self.trans_dim = int(data["win_dim"])
        self.mean = data["mean"].to(self.device)
        self.std = data["std"].to(self.device).clamp(min=0.05)
        self.categories: dict[str, dict] = {}
        self.clip_names: list[str] = []
        for cat, b in data["categories"].items():
            self.categories[cat] = {
                "windows": b["windows"].to(self.device),
                "rsi": {k: v.to(self.device) for k, v in b["rsi"].items()},
            }
            self.clip_names.append(f"{cat}({len(b['windows'])})")
        self.cat_names = list(self.categories.keys())
        w_map = cat_weights or {"walk": 0.35, "run": 0.35, "sprint": 0.25, "jump": 0.05}
        ws = [float(w_map.get(c, 0.25)) for c in self.cat_names]
        s = sum(ws)
        self.cat_probs = [w / s for w in ws]

        # Build speed-binned index pools across walk+run+sprint (or all categories for sword/task banks!)
        loco_w, loco_vx = [], []
        for c in ("walk", "run", "sprint"):
            if c in self.categories:
                loco_w.append(self.categories[c]["windows"])
                loco_vx.append(self.categories[c]["rsi"]["win_vx"])
        if not loco_w:
            for c in self.cat_names:
                loco_w.append(self.categories[c]["windows"])
                loco_vx.append(self.categories[c]["rsi"]["win_vx"])
        self._loco_all = torch.cat(loco_w, dim=0)
        self._loco_vx = torch.cat(loco_vx, dim=0)
        ag_w, ag_vx = [], []
        for c in ("jump", "parkour", "climb_stairs"):
            if c in self.categories:
                ag_w.append(self.categories[c]["windows"])
                ag_vx.append(self.categories[c]["rsi"]["win_vx"])
        self._agile_all = torch.cat(ag_w, dim=0) if ag_w else None
        self._agile_vx = torch.cat(ag_vx, dim=0) if ag_vx else None
        if "getup_fall" in self.categories:
            _gu_w = self.categories["getup_fall"]["windows"]
            _gu_vx = self.categories["getup_fall"]["rsi"]["win_vx"]
            # Filter strictly to RISING or upright-transitioning windows (col 32 = root_z in 45-D frame!)
            # so AMP NEVER rewards falling back down to the floor!
            _wf_gu = _gu_w.reshape(-1, self.n_win, self.frame_dim)
            _rising_gu = (_wf_gu[:, -1, 32] >= _wf_gu[:, 0, 32] + 0.015) | ((_wf_gu[:, -1, 32] > 0.55) & (_wf_gu[:, -1, 32] >= _wf_gu[:, 0, 32] - 0.01))
            if int(_rising_gu.sum()) >= 512:
                self._getup_all = _gu_w[_rising_gu]
                self._getup_vx = _gu_vx[_rising_gu]
            else:
                self._getup_all = _gu_w
                self._getup_vx = _gu_vx
        else:
            self._getup_all = None
            self._getup_vx = None
        edges = [(0.40, 0.90), (0.90, 1.35), (1.35, 1.85), (1.85, 2.45), (2.45, 3.60)]
        self._speed_bins: list[torch.Tensor] = []
        for lo, hi in edges:
            idx = torch.nonzero((self._loco_vx >= lo) & (self._loco_vx < hi), as_tuple=False).squeeze(-1)
            if len(idx) == 0:
                idx = torch.arange(len(self._loco_all), device=self.device)
            self._speed_bins.append(idx)
        self._bin_edges = torch.tensor([0.90, 1.35, 1.85, 2.45], device=self.device)

    def __len__(self) -> int:
        return sum(len(b["windows"]) for b in self.categories.values())

    def sample(self, batch_size: int) -> torch.Tensor:
        parts, rem = [], batch_size
        for i, cat in enumerate(self.cat_names):
            k = rem if i == len(self.cat_names) - 1 else int(round(batch_size * self.cat_probs[i]))
            if k <= 0:
                continue
            rem -= k
            w = self.categories[cat]["windows"]
            parts.append(w[torch.randint(0, len(w), (k,), device=self.device)])
        return torch.cat(parts, dim=0)

    def sample_speed_matched(
        self,
        cmd_speeds: torch.Tensor,
        jump_mask: torch.Tensor | None = None,
        getup_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (windows [k, 225], real_win_vx [k]) matched to commanded speeds (+ optional jump_mask & getup_mask)."""
        cmd_speeds = cmd_speeds.to(self.device)
        if jump_mask is not None:
            jump_mask = jump_mask.to(self.device)
        if getup_mask is not None:
            getup_mask = getup_mask.to(self.device)
        k = int(cmd_speeds.shape[0])
        out = torch.empty((k, self.trans_dim), dtype=torch.float32, device=self.device)
        out_vx = torch.empty((k,), dtype=torch.float32, device=self.device)
        bins = torch.bucketize(cmd_speeds.clamp(0.40, 3.50), self._bin_edges)
        _use_gu = (getup_mask is not None) and bool(getup_mask.any()) and (self._getup_all is not None)
        _eff_jump = jump_mask & (~getup_mask) if (_use_gu and jump_mask is not None) else jump_mask
        for bi in range(len(self._speed_bins)):
            m = (bins == bi)
            if _eff_jump is not None:
                m = m & (~_eff_jump)
            if _use_gu:
                m = m & (~getup_mask)
            n_m = int(m.sum())
            if n_m > 0:
                pool = self._speed_bins[bi]
                pick = pool[torch.randint(0, len(pool), (n_m,), device=self.device)]
                out[m] = self._loco_all[pick]
                out_vx[m] = self._loco_vx[pick]
        if _eff_jump is not None and bool(_eff_jump.any()) and self._agile_all is not None:
            n_j = int(_eff_jump.sum())
            jp = torch.randint(0, len(self._agile_all), (n_j,), device=self.device)
            out[_eff_jump] = self._agile_all[jp]
            out_vx[_eff_jump] = self._agile_vx[jp]
        if _use_gu:
            n_g = int(getup_mask.sum())
            gp = torch.randint(0, len(self._getup_all), (n_g,), device=self.device)
            out[getup_mask] = self._getup_all[gp]
            out_vx[getup_mask] = self._getup_vx[gp]
        return out, out_vx

    def sample_getup_rsi(self, k: int, rz_lo: float = 0.04, rz_hi: float = 0.58) -> dict[str, torch.Tensor] | None:
        """Sample fallen / kneeling / crouching RSI poses from `getup_fall` within height band [rz_lo, rz_hi]."""
        if "getup_fall" not in self.categories or k <= 0:
            return None
        rsi = self.categories["getup_fall"]["rsi"]
        wins = self.categories["getup_fall"]["windows"]
        cache = getattr(self, "_getup_band_cache", None)
        if cache is None:
            cache = {}
            self._getup_band_cache = cache
        ck = (round(rz_lo, 2), round(rz_hi, 2))
        valid = cache.get(ck)
        if valid is None:
            rz = rsi["root_z"]
            vmask = (rz >= rz_lo) & (rz <= rz_hi)
            valid = torch.nonzero(vmask, as_tuple=False).squeeze(-1)
            if len(valid) < 32:
                valid = torch.nonzero((rz >= 0.04) & (rz <= 0.62), as_tuple=False).squeeze(-1)
            if len(valid) == 0:
                valid = torch.arange(len(rz), device=self.device)
            cache[ck] = valid
        idx = valid[torch.randint(0, len(valid), (k,), device=self.device)]
        keys = ("root_z", "quat", "q", "v_local", "w_local", "qd", "speed_xy", "yaw")
        out = {key: rsi[key][idx] for key in keys}
        out["win_frames"] = wins[idx].reshape(k, self.n_win, self.frame_dim)
        return out

    def sample_rsi(self, k: int, cat_probs: list[float] | None = None) -> dict[str, torch.Tensor]:
        probs = cat_probs or self.cat_probs
        keys = ("root_z", "quat", "q", "v_local", "w_local", "qd", "speed_xy", "yaw")
        out: dict[str, list[torch.Tensor]] = {key: [] for key in keys}
        wins_out: list[torch.Tensor] = []
        rem = k
        for i, cat in enumerate(self.cat_names):
            nk = rem if i == len(self.cat_names) - 1 else int(round(k * probs[i]))
            if nk <= 0:
                continue
            rem -= nk
            rsi = self.categories[cat]["rsi"]
            wins = self.categories[cat]["windows"]
            valid = getattr(self, "_rsi_valid", {}).get(cat)
            if valid is None:
                if not hasattr(self, "_rsi_valid"):
                    self._rsi_valid = {}
                vmask = (rsi["speed_xy"] <= 2.9) & (rsi["root_z"] >= 0.64) & (rsi["root_z"] <= 0.85)
                valid = torch.nonzero(vmask, as_tuple=False).squeeze(-1)
                if len(valid) == 0:
                    valid = torch.arange(len(rsi["root_z"]), device=self.device)
                self._rsi_valid[cat] = valid
            idx = valid[torch.randint(0, len(valid), (nk,), device=self.device)]
            for key in keys:
                out[key].append(rsi[key][idx])
            wins_out.append(wins[idx].reshape(nk, self.n_win, self.frame_dim))
        merged = {key: torch.cat(out[key], dim=0) for key in keys}
        merged["win_frames"] = torch.cat(wins_out, dim=0)  # [k, 5, 45]
        perm = torch.randperm(k, device=self.device)
        return {key: v[perm] for key, v in merged.items()}
