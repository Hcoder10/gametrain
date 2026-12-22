"""Official PHP-5 Strict 266/30 Split Dataset + Official SVM Crossings & Closed-Loop Commander.

Exact official `SuperVisualMimic/SuperVisualMimic` conventions:
  - Within each of the 5 PHP groups (sorted by filename), every 10th clip starting at offset 4
    (`index % 10 == 4`) is strictly held out -> 266 train clips, 30 held-out test clips!
  - Training uses terrain variants 0..7 ONLY; test uses unseen variants 8 & 9 ONLY!
  - Exact official `displace_boxes` (OOD box_shift & box_height_scale)!
  - Exact official `find_obstacles` & `Crossings` (`crossed_all_on_feet` metric)!
  - Exact official closed-loop `Commander` (steers robot back to route with PHP 15-dim commands)!
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from experiments.supervisualmimic.boxes import pad_boxes
from experiments.supervisualmimic.kinematics import quat_apply_inverse, quat_inv, quat_mul, quat_to_rot6d
from experiments.svm_moe.train_stage1_shac import NUM_GOAL_FRAMES
from experiments.svm_moe.voxel3d import MAX_BOXES

GOAL_STRIDE = 5
DIRECTION_DIM = 15

# Exact official PHP direction command tables (from supervisualmimic/terrain/command.py)
DIRECTION_TURN_RATE = (0, 0, 45, 90, -45, -90, 0, 45, 90, -45, -90, 0, 0, 0, 0)
DIRECTION_LEFT_OF = (0, 2, 3, 3, 1, 4, 7, 8, 8, 6, 9, 11, 12, 13, 14)
DIRECTION_RIGHT_OF = (0, 4, 1, 2, 5, 5, 9, 6, 7, 10, 10, 11, 12, 13, 14)

PHP5_SUBDIRS = [
    ("locomotion", "data/php_official/php-motions-locomotion-v1"),
    ("low_step", "data/php_official/php-motions-low-step-v1"),
    ("high_step", "data/php_official/php-motions-high-step-v1"),
    ("low_climb", "data/php_official/php-motions-low-climb-76-v1"),
    ("high_climb", "data/php_official/php-motions-high-climb-76-v1"),
]


def heading_of(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def footprint(points_xy: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Whether XY points `(B, T, 2)` lie inside the horizontal footprint of oriented boxes `(B, K, 10)`."""
    rel = points_xy[:, :, None, :] - boxes[:, None, :, 0:2]
    w, z = boxes[:, None, :, 3], boxes[:, None, :, 6]
    c, s = w * w - z * z, 2.0 * w * z
    lx = c * rel[..., 0] + s * rel[..., 1]
    ly = -s * rel[..., 0] + c * rel[..., 1]
    valid = boxes[:, None, :, 2] > -1.0
    hx, hy = 0.5 * boxes[:, None, :, 7], 0.5 * boxes[:, None, :, 8]
    return valid & (lx.abs() <= hx) & (ly.abs() <= hy)


def displace_boxes(
    table: torch.Tensor,
    root_pos: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    shift: float = 0.0,
    height_scale: float = 1.0,
) -> torch.Tensor:
    """Exact official SVM OOD perturbation: shift boxes along reference travel tangent & scale height."""
    out = table.clone()
    real = out[..., 2] > -1.0
    if height_scale != 1.0:
        for col in (2, 9):
            out[..., col] = torch.where(real, out[..., col] * height_scale, out[..., col])
    if shift != 0.0:
        for clip in range(starts.shape[0]):
            lo, hi = int(starts[clip].item()), int(ends[clip].item())
            path = root_pos[lo:hi, :2]
            centers = out[clip, :, :, :2]
            nearest = torch.cdist(centers.reshape(-1, 2), path).argmin(dim=-1)
            ahead = (nearest + 25).clamp(max=path.shape[0] - 1)
            behind = (nearest - 25).clamp(min=0)
            tangent = path[ahead] - path[behind]
            tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            move = (shift * tangent).view_as(centers)
            out[clip, :, :, :2] += torch.where(real[clip][..., None], move, torch.zeros_like(move))
    return out


class OfficialPHP5SplitDataset:
    """Strict 266-train / 30-test official PHP-5 split (`index % 10 == 4 -> test`)."""

    def __init__(
        self,
        root: Path,
        body_names: list[str],
        split: str,
        device: torch.device,
        manifest_out: Path | None = None,
    ):
        assert split in ("train", "test"), f"split must be 'train' or 'test', got {split}"
        self.split = split
        self.device = device

        qpos_all, qvel_all = [], []
        bpos_all, bquat_all, blv_all, bav_all = [], [], [], []
        vcmd_all = []
        starts, ends, clip_cats = [], [], []
        clip_names: list[str] = []
        terrains = []  # train: (C, 8, MAX_BOXES, 10) | test: (C, 2, MAX_BOXES, 10)
        frame_to_clip = []
        manifest: dict[str, list[str]] = {"train": [], "test": []}
        offset = 0

        for cat_idx, (cat_name, rel) in enumerate(PHP5_SUBDIRS):
            files = sorted(glob.glob(str(root / rel / "*_motion.npz")))
            assert len(files) > 0, f"No clips in {root / rel}"
            for idx_in_cat, f in enumerate(files):
                clip_split = "test" if (idx_in_cat % 10 == 4) else "train"
                cname = f"{cat_name}__{Path(f).stem.replace('_motion', '')}"
                manifest[clip_split].append(cname)
                if clip_split != split:
                    continue

                z = np.load(f, allow_pickle=True)
                pb = [str(b) for b in z["body_names"]]
                b_idx = [pb.index(b) for b in body_names]
                jp = z["joint_pos"].astype(np.float32)
                jv = z["joint_vel"].astype(np.float32)
                T = jp.shape[0]
                assert T >= 40 and jp.shape == (T, 36) and jv.shape == (T, 35)
                vc = z["vel_cmd"].astype(np.float32)
                assert vc.shape == (T, DIRECTION_DIM)

                qpos_all.append(jp)
                qvel_all.append(jv)
                bpos_all.append(z["body_pos_w"][:, b_idx, :].astype(np.float32))
                bquat_all.append(z["body_quat_w"][:, b_idx, :].astype(np.float32))
                blv_all.append(z["body_lin_vel_w"][:, b_idx, :].astype(np.float32))
                bav_all.append(z["body_ang_vel_w"][:, b_idx, :].astype(np.float32))
                vcmd_all.append(vc)

                cid = len(starts)
                starts.append(offset)
                ends.append(offset + T)
                clip_cats.append(cat_idx)
                clip_names.append(cname)
                frame_to_clip.append(np.full(T, cid, dtype=np.int64))
                offset += T

                tf = f.replace("_motion.npz", "_terrain.npy")
                t_raw = np.load(tf).astype(np.float32) if os.path.exists(tf) else np.zeros((0, 10, 10), np.float32)
                var_range = range(0, 8) if split == "train" else range(8, 10)
                tv = []
                for v in var_range:
                    bv = t_raw[:, v, :] if t_raw.shape[0] > 0 else np.zeros((0, 10), np.float32)
                    tv.append(pad_boxes(torch.from_numpy(bv), MAX_BOXES))
                terrains.append(torch.stack(tv, dim=0))

        # Hard zero-leakage assertion!
        assert set(manifest["train"]).isdisjoint(set(manifest["test"])), "Train/test clip leakage!"
        assert len(manifest["train"]) == 266 and len(manifest["test"]) == 30, (
            f"Expected 266/30 official PHP-5 split, got {len(manifest['train'])}/{len(manifest['test'])}"
        )
        if manifest_out is not None:
            manifest_out.parent.mkdir(parents=True, exist_ok=True)
            manifest_out.write_text(json.dumps(manifest, indent=2))

        self.manifest = manifest
        self.clip_names = clip_names
        self.num_clips = len(starts)
        self.total_frames = offset
        self.qpos = torch.from_numpy(np.concatenate(qpos_all, axis=0)).to(device)
        self.qvel = torch.from_numpy(np.concatenate(qvel_all, axis=0)).to(device)
        self.body_pos = torch.from_numpy(np.concatenate(bpos_all, axis=0)).to(device)
        self.body_quat = torch.from_numpy(np.concatenate(bquat_all, axis=0)).to(device)
        self.body_lv = torch.from_numpy(np.concatenate(blv_all, axis=0)).to(device)
        self.body_av = torch.from_numpy(np.concatenate(bav_all, axis=0)).to(device)
        self.vel_cmd = torch.from_numpy(np.concatenate(vcmd_all, axis=0)).to(device)
        self.vel_idx = self.vel_cmd.argmax(dim=-1)
        self.clip_starts = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_ends = torch.tensor(ends, dtype=torch.long, device=device)
        self.clip_lens = self.clip_ends - self.clip_starts
        self.clip_cats = torch.tensor(clip_cats, dtype=torch.long, device=device)
        self.frame_to_clip = torch.from_numpy(np.concatenate(frame_to_clip, axis=0)).to(device)
        self.terrains = torch.stack(terrains, dim=0).to(device)  # (C, V, MAX_BOXES, 10)
        self.num_variants = self.terrains.shape[1]
        cat_counts = torch.bincount(self.clip_cats, minlength=5).tolist()
        print(f"[PHP5-{split.upper()}] {self.num_clips} clips, {self.total_frames} frames, variants={self.num_variants}, cats={cat_counts}", flush=True)

    def motion_goal(self, aux: torch.Tensor, clip_ids: torch.Tensor, frame_ids: torch.Tensor) -> torch.Tensor:
        B = frame_ids.shape[0]
        last_valid = self.clip_ends[clip_ids] - 1
        offs = torch.arange(NUM_GOAL_FRAMES, device=self.device) * GOAL_STRIDE
        idx = torch.minimum(frame_ids[:, None] + offs[None, :], last_valid[:, None])
        qj = self.qpos[idx, 7:36]
        vj = self.qvel[idx, 6:35]
        tpos = self.qpos[idx, 0:3]
        tquat = self.qpos[idx, 3:7]
        rpos = aux[:, None, :3].expand(B, NUM_GOAL_FRAMES, 3)
        rquat = aux[:, None, 3:7].expand(B, NUM_GOAL_FRAMES, 4)
        rel_pos = quat_apply_inverse(rquat, tpos - rpos)
        rel_ori = quat_to_rot6d(quat_mul(quat_inv(rquat), tquat))
        return torch.cat([qj, vj, rel_pos, rel_ori], dim=-1).reshape(B, -1)


# ==============================================================================
# Exact Official SuperVisualMimic Crossings & Closed-Loop Commander
# ==============================================================================

class Obstacles(NamedTuple):
    exists: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    boxes: torch.Tensor
    exit_point: torch.Tensor
    exit_heading: torch.Tensor


@torch.no_grad()
def find_obstacles(path: torch.Tensor, lengths: torch.Tensor, boxes: torch.Tensor, gap: int = 25) -> Obstacles:
    num_clips, num_frames = path.shape[:2]
    dev = path.device
    frames = torch.arange(num_frames, device=dev)
    above = footprint(path, boxes) & (frames < lengths[:, None])[..., None]
    spans: list[list[tuple[int, int]]] = []
    for clip_above in above.any(dim=-1).cpu():
        on = clip_above.nonzero().flatten()
        cuts = ((on[1:] - on[:-1]) > gap + 1).nonzero().flatten() + 1
        groups = torch.tensor_split(on, cuts.tolist()) if on.numel() > 0 else ()
        spans.append([(int(g[0]), int(g[-1])) for g in groups])

    most = max(1, max((len(s) for s in spans), default=0))
    shape = (num_clips, most)
    obs = Obstacles(
        exists=torch.zeros(shape, dtype=torch.bool, device=dev),
        first=torch.zeros(shape, dtype=torch.long, device=dev),
        last=torch.zeros(shape, dtype=torch.long, device=dev),
        boxes=torch.zeros(*shape, boxes.shape[1], dtype=torch.bool, device=dev),
        exit_point=torch.zeros(*shape, 2, device=dev),
        exit_heading=torch.zeros(*shape, 2, device=dev),
    )
    half = max(gap // 2, 1)
    for clip, clip_spans in enumerate(spans):
        final = int(lengths[clip].item()) - 1
        for slot, (first, last) in enumerate(clip_spans):
            after = min(last + 1, final)
            heading = path[clip, min(after + half, final)] - path[clip, max(after - half, 0)]
            if float(heading.norm().item()) < 1e-3:
                heading = path[clip, after] - path[clip, first]
            obs.exists[clip, slot] = True
            obs.first[clip, slot] = first
            obs.last[clip, slot] = last
            obs.boxes[clip, slot] = above[clip, first : last + 1].any(dim=0)
            obs.exit_point[clip, slot] = path[clip, after]
            obs.exit_heading[clip, slot] = heading / heading.norm().clamp(min=1e-6)
    return obs


class Crossings:
    def __init__(self, obstacles: Obstacles, boxes: torch.Tensor, beyond: float = 0.5):
        self._obstacles = obstacles
        self._boxes = boxes
        self._beyond = float(beyond)
        self._entered = torch.zeros_like(obstacles.exists)
        self._crossed = torch.zeros_like(obstacles.exists)

    @torch.no_grad()
    def update(self, robot_xy: torch.Tensor, active: torch.Tensor) -> None:
        obs = self._obstacles
        above = footprint(robot_xy[:, None], self._boxes)[:, 0]
        on = (above[:, None, :] & obs.boxes).any(dim=-1)
        past = ((robot_xy[:, None] - obs.exit_point) * obs.exit_heading).sum(dim=-1) >= self._beyond
        live = active[:, None] & obs.exists
        self._entered |= live & on
        self._crossed |= live & self._entered & ~on & past

    @property
    def count(self) -> torch.Tensor:
        return self._obstacles.exists.sum(dim=-1)

    @property
    def crossed(self) -> torch.Tensor:
        return self._crossed.sum(dim=-1)


def _settles(low: torch.Tensor, below: torch.Tensor) -> torch.Tensor:
    def after(lo: torch.Tensor, be: torch.Tensor) -> torch.Tensor:
        frames = torch.arange(lo.shape[1], device=lo.device).expand_as(lo)
        never = torch.full_like(frames, -1)
        last_lo = torch.where(lo, frames, never).cummax(dim=1).values
        last_br = torch.where(be, never, frames).cummax(dim=1).values
        return be & (last_lo > last_br)

    return after(low, below) | after(low.flip(1), below.flip(1)).flip(1)


@dataclass(frozen=True)
class CommanderCfg:
    window: float = 0.5
    reach: int = 2
    slow: float = 0.25
    moving: float = 0.5
    stride: float = 0.2
    turned: float = math.radians(10.0)
    gain: float = 1.0
    approach: float = math.radians(30.0)
    engage: float = math.radians(15.0)
    release: float = math.radians(5.0)
    smooth: float = 0.2
    lead: float = 0.75
    trail: float = 0.75
    time_limit: float = 1.5


class OfficialCommander:
    """Exact port of `supervisualmimic/terrain/commander.py`."""

    def __init__(self, device: torch.device, step_dt: float = 0.02, cfg: CommanderCfg | None = None):
        self.cfg = cfg or CommanderCfg()
        self.step_dt = float(step_dt)
        self._turn_sign = torch.tensor(DIRECTION_TURN_RATE, device=device).sign()
        self._left_of = torch.tensor(DIRECTION_LEFT_OF, device=device)
        self._right_of = torch.tensor(DIRECTION_RIGHT_OF, device=device)
        self._window = torch.arange(round(self.cfg.window / self.step_dt) + 1, device=device)

    @torch.no_grad()
    def reset(
        self,
        path: torch.Tensor,
        heading: torch.Tensor,
        commands: torch.Tensor,
        lengths: torch.Tensor,
        obstacles: Obstacles,
    ) -> None:
        cfg = self.cfg
        B, T = commands.shape
        dev = path.device
        frames = torch.arange(T, device=dev).expand(B, -1)
        self.last = lengths - 1
        self._path = path
        self._heading = heading
        self._commands = commands
        self._rows = torch.arange(B, device=dev)

        stride = max(round(cfg.stride / self.step_dt), 1)
        ahead = torch.minimum(frames + stride, self.last[:, None])
        behind = (frames - stride).clamp(min=0)
        travel = self._at(path, ahead) - self._at(path, behind)
        seconds = (ahead - behind).clamp(min=1) * self.step_dt
        self._speed = travel.norm(dim=-1) / seconds
        self._tangent = torch.atan2(travel[..., 1], travel[..., 0])
        self._timed = _settles(self._speed < cfg.slow, self._speed < cfg.moving) | (commands == 0)
        self._turn = self._turn_sign[commands] * ~self._timed

        step = (path[:, 1:] - path[:, :-1]).norm(dim=-1)
        travelled = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(dim=1)], dim=1)
        near = torch.zeros_like(self._timed)
        for slot in range(obstacles.exists.shape[1]):
            first = travelled.gather(1, obstacles.first[:, slot : slot + 1])
            last = travelled.gather(1, obstacles.last[:, slot : slot + 1])
            within = (travelled >= first - cfg.lead) & (travelled <= last + cfg.trail)
            near |= obstacles.exists[:, slot : slot + 1] & within
        straight = (commands == 1) | (commands == 6)
        self._steers = straight & ~self._timed & ~near

        self.frame = torch.zeros_like(lengths)
        self._error = torch.zeros(B, device=dev)
        self._swap = torch.zeros_like(lengths)

    @staticmethod
    def _at(table: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(table.shape[0], device=table.device)[:, None]
        return table[rows, frames]

    @torch.no_grad()
    def __call__(self, robot_xy: torch.Tensor, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg, rows = self.cfg, self._rows
        here = self.frame
        ahead = torch.minimum(here[:, None] + self._window, self.last[:, None])
        offset = self._at(self._path, ahead) - robot_xy[:, None]
        nearest = ahead[rows, offset.norm(dim=-1).argmin(dim=-1)]
        nearest = torch.minimum(nearest, here + cfg.reach)
        onward = torch.maximum(nearest, here + self._timed[rows, here].long())

        turn = self._turn[rows, here]
        short = self._heading[rows, here] - yaw
        short = turn * torch.atan2(short.sin(), short.cos())
        through = torch.where(short > cfg.turned, here, torch.maximum(nearest, here + 1))
        frame = torch.where(turn != 0, through, onward).clamp(max=self.last)
        self.frame = frame

        tangent = self._tangent[rows, frame]
        off = robot_xy - self._path[rows, frame]
        left = tangent.cos() * off[:, 1] - tangent.sin() * off[:, 0]
        speed = self._speed[rows, frame].clamp(min=cfg.slow)
        back = torch.atan(cfg.gain * left / speed).clamp(-cfg.approach, cfg.approach)
        error = self._heading[rows, frame] - back - yaw
        error = torch.atan2(error.sin(), error.cos())
        steers = self._steers[rows, frame]
        blend = 1.0 if cfg.smooth <= 0.0 else min(self.step_dt / cfg.smooth, 1.0)
        error = self._error + blend * (error - self._error)
        self._error = error = torch.where(steers, error, torch.zeros_like(error))

        swap = self._swap
        swap = torch.where(error > cfg.engage, torch.ones_like(swap), swap)
        swap = torch.where(error < -cfg.engage, -torch.ones_like(swap), swap)
        swap = torch.where(swap * error < cfg.release, torch.zeros_like(swap), swap)
        self._swap = swap = torch.where(steers, swap, torch.zeros_like(swap))

        cmd = self._commands[rows, frame]
        cmd = torch.where(swap > 0, self._left_of[cmd], cmd)
        cmd = torch.where(swap < 0, self._right_of[cmd], cmd)
        return frame, cmd
