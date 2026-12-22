"""A hardware-safe action layer for the G1 + Revo2 (torch, batched over worlds).

What reaches the motors is never the policy's raw output. Every control step (20 ms):

1. body actions (29, in spec.Robot action units: target = default_q + action_scale * a) are clipped per joint to the
   box that reaches exactly the joint's range (or +-`body_clip` if set); hand commands (12, policy units -1 open .. +1 closed) are mapped to 0..1;
2. a first-order low-pass filter moves the held command a fraction `alpha` of the way to the new one;
3. a rate limiter caps the change of every body action element at `joint_rate` and then scales the whole change so
   its RMS over the 29 joints is at most `rms_rate`. So `act_rms = sqrt(mean((a_t - a_{t-1})^2)) <= rms_rate` and the
   2nd-order jerk RMS <= 2 * rms_rate hold BY CONSTRUCTION, whatever the policy outputs. Hand commands move at most
   `hand_rate` per step (a full close takes >= 1 / hand_rate steps).
   Windowed mode (`window` = W > 0): the same act_rms bound is enforced over every rolling window of W steps instead of
   every single step: sum over the last W steps of mean((a_t - a_{t-1})^2) <= W * rms_rate^2, and one step is capped
   at `burst_rms`. Every W-step window then has act_rms <= rms_rate, so an episode of k*W steps has
   act_rms <= rms_rate BY CONSTRUCTION, and any episode of T steps has act_rms <= rms_rate * sqrt(ceil(T/W)*W/T).
   Short knee/hip bursts of a gait fit inside the budget; sustained fast motion does not;
4. (env) a velocity governor: a joint already moving faster than its G1 EDU U8 limit (`G1_VEL_LIMITS`) is not driven
   further in that direction (its target is held at its position);
5. (env) torque limits are the actuators' force ranges from spec.G1_MOTORS (MuJoCo clamps every servo's torque);
6. (env) DDS latency: each world gets a latency in `latency_s` at reset; for that long into each control step the
   motors keep tracking the previous target (applied per 5 ms physics sub-step).

Observation noise and domain randomisation (friction, mass, motor strength) are sampled here and applied by the env.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# Joint speed limits of the G1 EDU (Unitree's URDF, rad/s), first match wins.
G1_VEL_LIMITS: tuple[tuple[str, float], ...] = (
    ("hip_roll", 20.0), ("knee", 20.0), ("hip_pitch", 32.0), ("hip_yaw", 32.0), ("waist_yaw", 32.0),
    ("ankle", 37.0), ("waist_roll", 37.0), ("waist_pitch", 37.0), ("shoulder", 37.0), ("elbow", 37.0),
    ("wrist_roll", 37.0), ("wrist_pitch", 22.0), ("wrist_yaw", 22.0),
)


def velocity_limits(joint_names) -> list[float]:
    out = []
    for n in joint_names:
        out.append(next(v for frag, v in G1_VEL_LIMITS if frag in n))
    return out


@dataclass(frozen=True)
class SafetyConfig:
    # Phase-2 defaults. The smoothness GATE is the EPISODE-MEAN act_rms <= 0.08 (measured: env stats act_rms[0];
    # trained for with a raw-rate penalty), as authorized by the user on 2026-12-07. The filter bounds the per-step
    # PEAK at 0.25, because bipedal foot-swing transients need 0.14-0.25 per step. The proven h1_refine G1 walker
    # walks at 0.46 m/s with 0% falls at an episode mean of ~0.08 under this filter (runs/opus55_p2/experts/
    # filter_ablation.log). A hard per-step 0.08 cap made walking impossible: 69-100% falls. Joint speed stays
    # bounded by the G1 velocity governor and torque limits.
    # History: Phase 1 alpha 0.5 / rms 0.07 / joint 0.2; Phase 2a alpha 1.0 / rms 0.08 / joint 0.8.
    alpha: float = 1.0          # low-pass: share of the new command taken per 20 ms step (1.0 = no low-pass lag)
    rms_rate: float = 0.25      # max RMS change of the 29 body actions in ONE step (peak cap; the gate is the mean)
    joint_rate: float = 1.50    # max change of one body action per step (spike limiter; speed bounded by the governor)
    hand_rate: float = 0.08     # max change of a 0..1 hand command per step (full close >= 0.25 s)
    hand_alpha: float = 0.5
    body_clip: float | None = None  # |body action| cap (action units); None = per joint, wide enough to reach the
    #                                 whole joint range (the env passes it; targets are clipped to the joint limits)
    latency_s: tuple[float, float] = (0.0, 0.02)
    vel_guard: bool = True
    window: int = 0             # 0: rms_rate caps every step; W > 0: rms_rate holds over every rolling W-step window
    burst_rms: float = 0.25     # windowed mode: max RMS change of a single step


@dataclass(frozen=True)
class NoiseConfig:
    ang_vel: float = 0.05       # rad/s (gyro)
    gravity: float = 0.02       # projected gravity (IMU attitude)
    joint_pos: float = 0.01     # rad (encoder)
    joint_vel: float = 0.15     # rad/s
    touch: float = 0.3          # N, plus 5% multiplicative
    object_pos: float = 0.01    # m, egocentric object/goal positions (perception)


@dataclass(frozen=True)
class DRConfig:
    friction: tuple[float, float] = (0.7, 1.3)     # every geom's sliding friction x this
    item_mass: tuple[float, float] = (0.8, 1.25)   # loose items and the sword
    strength: tuple[float, float] = (0.85, 1.10)   # body motors' kp/kd and hand servos' gains
    push_interval_s: tuple[float, float] = (4.0, 8.0)


class SafeActionFilter:
    """Batched low-pass + rate limiter. State is the command actually being applied (body action units, hand 0..1)."""

    def __init__(self, cfg: SafetyConfig, n: int, nu: int, nh: int, device, clip: torch.Tensor | None = None):
        """clip: per-joint |action| cap (nu,), used when cfg.body_clip is None (default 2.5 if neither is given)."""
        self.cfg, self.nu, self.nh = cfg, nu, nh
        f = dict(device=device, dtype=torch.float32)
        c = cfg.body_clip if cfg.body_clip is not None else (clip if clip is not None else 2.5)
        self.clip = torch.as_tensor(c, **f).expand(nu).clone()
        self.body = torch.zeros(n, nu, **f)
        self.hand = torch.zeros(n, nh, **f)
        # windowed mode: ring of the last W per-step mean-square body-action changes, per world
        self.ring = torch.zeros(n, max(int(cfg.window), 1), **f)
        self.slot = 0

    def reset(self, ids: torch.Tensor, body: torch.Tensor | None = None, hand: torch.Tensor | None = None) -> None:
        self.body[ids] = 0.0 if body is None else body
        self.hand[ids] = 0.0 if hand is None else hand
        self.ring[ids] = 0.0

    def __call__(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """raw (n, nu + nh) policy output -> (body action (n, nu), hand command 0..1 (n, nh)), both rate-limited."""
        c = self.cfg
        body = raw[:, :self.nu].nan_to_num(0.0).clamp(-self.clip, self.clip)
        hand = (0.5 * (raw[:, self.nu:self.nu + self.nh].nan_to_num(-1.0) + 1.0)).clamp(0.0, 1.0)
        d = (c.alpha * (body - self.body)).clamp(-c.joint_rate, c.joint_rate)
        ms = d.square().mean(1, keepdim=True)
        if c.window > 0:
            W = int(c.window)
            # budget left for this step so that the W-step window ending now has mean-square <= rms_rate^2
            others = self.ring.sum(1, keepdim=True) - self.ring[:, self.slot:self.slot + 1]
            allow = (W * c.rms_rate ** 2 - others).clamp(min=0.0, max=c.burst_rms ** 2)
            d = d * (allow / ms.clamp(min=1e-12)).sqrt().clamp(max=1.0)
            self.ring[:, self.slot] = d.square().mean(1)
            self.slot = (self.slot + 1) % W
        else:
            d = d * (c.rms_rate / ms.sqrt().clamp(min=1e-9)).clamp(max=1.0)
        self.body = self.body + d
        dh = (c.hand_alpha * (hand - self.hand)).clamp(-c.hand_rate, c.hand_rate)
        self.hand = (self.hand + dh).clamp(0.0, 1.0)
        return self.body, self.hand


def velocity_guard(target: torch.Tensor, q: torch.Tensor, qd: torch.Tensor, vmax: torch.Tensor) -> torch.Tensor:
    """Hold a joint's target at its position while it is over its speed limit and the target would push it faster."""
    over = (qd.abs() > vmax) & (torch.sign(target - q) == torch.sign(qd))
    return torch.where(over, q, target)


def add_noise(x: torch.Tensor, std: float, gen: torch.Generator | None = None) -> torch.Tensor:
    if std <= 0:
        return x
    return x + std * torch.randn(x.shape, device=x.device, generator=gen)


def uniform(lo_hi: tuple[float, float], k: int, device, gen: torch.Generator | None = None) -> torch.Tensor:
    lo, hi = lo_hi
    return lo + (hi - lo) * torch.rand(k, device=device, generator=gen)
