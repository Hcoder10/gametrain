"""CLIMB_STEP (Phase 3, climb agent): a step-capable walker + a state-derived stair teacher.

Two parts:

1. `build_climb_terrain` - a training ground of stairs for LocoEnv (opt-in `scripts/train.py --climb-terrain`): square
   rings of 0.28-0.34 m treads (the general scene's stair has 0.30 m treads and a 0.60 m landing), rise growing with the
   curriculum row (0.05 .. 0.26 m), at a fine (4 cm) height-map resolution so the walker's height scan sees each tread.
   The walker `climb_walker.pt` is walker_v2 fine-tuned on it (real contact, safety filter, obs noise, CAPS, an opt-in
   body-contact penalty: shins/knees must not touch a riser).

2. `ClimbTeacher` - CLIMB_STEP in GeneralSystem1Env through that walker (PostureWalker with the TRUE terrain scan).
   Phase is re-derived each step from observable state (pose relative to the stair, support height under the feet):
     up:   line up on the stair axis in front of tread 1, walk straight in, stop once the pelvis is over the target
           tread's centre and both feet are on it (or keep walking while one foot is still low);
     down: face out of the stair and walk off onto the floor landing point, stop when both feet are on the floor.
   It acts only through the 41-dim action inside the env's SafeActionFilter; it never writes env state.

API (same as the other teachers):
    t = ClimbTeacher(env)            # GeneralSystem1Env (any n)
    t.reset(mask)                    # (n,) bool: worlds the env just reset (or switched into CLIMB)
    a = t.act(env)                   # (n, 41) raw action; uses each world's current CLIMB command (env.c)
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import torch

CLIMB_DIR = "/mnt/win/gameborn_runs/opus55_s1_general/climb"
WALKER_V2 = "/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker_v2.pt"


CLIMB_WALKER = CLIMB_DIR + "/climb_walker.pt"
# The teacher's default walker. It is switched to CLIMB_WALKER only once that walker passes the orchestrator's bar
# (held-out CLIMB up >= 30 % with falls <= 5 %); until then walker_v2.
DEFAULT_WALKER = WALKER_V2


# Phase 4 (stair agent): the stair-native walker trained FROM SCRATCH on LocoEnv stairs (scripts/stair_*.sh, opt-in
# foot_scan observation, arms held by the caller). Selected by $GAMEBORN_WALKER_STAIR (or the ClimbTeacher ckpt arg).
STAIR_WALKER = os.environ.get("GAMEBORN_WALKER_STAIR", "")


def climb_walker_path() -> str:
    """$GAMEBORN_WALKER_STAIR, else $GAMEBORN_CLIMB_WALKER, else DEFAULT_WALKER."""
    return os.environ.get("GAMEBORN_WALKER_STAIR") or os.environ.get("GAMEBORN_CLIMB_WALKER") or DEFAULT_WALKER


def is_stair_walker(path: str) -> bool:
    """True for a checkpoint of the Phase-4 stair-native walker (train.py --foot-scan)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return bool(ck.get("args", {}).get("foot_scan", False))


class StairWalker:
    """Drop-in WalkerWBC-style lower-body controller for the stair-native walker (Phase 4, train.py --foot-scan).

        w = StairWalker(env, ckpt)                    # GeneralSystem1Env / RealSystem1Env-like env (qpos, qvel, site, feet)
        w.reset(mask)
        a = w.act(vel_w, facing, upper, hand)        # same call as wbc.WalkerWBC: world-velocity (n,2) + facing (n,)
                                                     # -> (n, 41) action (29 body + 12 hand)

    It sees what it was trained on: body state (+ obs noise as in training), the command in its own frame, its last raw
    action, the 13 x 7 height scan and the foot scan (env.foot_scan_obs) read from env.support_height (true terrain;
    flat ground when the env has none). Its arm / waist-yaw outputs are NEVER used: it was trained with the upper body
    held by someone else, so `upper` (n, 15, wbc.UPPER order, action units) is always applied; None = the default
    (rest) pose. Memory: the last `history` observations and its last raw action (a function of the observed history;
    reset on done). No other state."""

    def __init__(self, env, ckpt: str, noise: bool = True, seed: int = 0):
        from .env import FOOT_SCAN_DIM, HIDDEN_DIM, obs_dims, scan_grid
        from .models import ActorCritic
        from .runner import actor_kwargs
        from .wbc import NB, UPPER
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        assert a.get("foot_scan"), f"{ckpt} is not a stair walker (no foot_scan)"
        self.env, self.dev, self.args, self.ckpt = env, env.dev, a, ckpt
        obs, priv = obs_dims(NB)
        self.clock = float(a.get("gait_clock") or 0.0)      # gait clock period (s); 0 = no clock
        extra = FOOT_SCAN_DIM + (4 if self.clock > 0 else 0)
        self.ac = ActorCritic(obs + extra, priv + extra, NB, a["history"], actor=a["actor"],
                              **actor_kwargs(a, NB))
        self.ac.load_state_dict(ck["model"])
        self.ac = self.ac.to(env.dev).eval()
        n, dev = env.n, env.dev
        self.H = int(a["history"])
        self.state = self.ac.init_state(n, dev)
        self.last = torch.zeros(n, NB, device=dev)
        self.hist = None
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.grid = scan_grid(dev)
        self.flat = torch.zeros(40, 40, device=dev)
        self.stand = float(env.robot.robot.init_qpos[2]) if hasattr(env.robot, "robot") else float(env.robot.init_qpos[2])
        self.up_idx = torch.tensor(UPPER, device=dev)
        self.noise = bool(noise)
        self.gen = torch.Generator(device=dev).manual_seed(int(seed) + 7919)
        J = list(env.robot.joint_names)
        self.hip = torch.tensor([J.index(f"{x}_hip_pitch_joint") for x in ("left", "right")], device=dev)
        self.knee = torch.tensor([J.index(f"{x}_knee_joint") for x in ("left", "right")], device=dev)
        self.ankle = torch.tensor([J.index(f"{x}_ankle_pitch_joint") for x in ("left", "right")], device=dev)
        self.NB = NB
        self.phase = torch.zeros(n, device=dev)        # gait clock phase (left leg; right = +0.5), runs freely
        self.squat = torch.zeros(n, device=dev)        # SkillBase helpers read these (always 0: no posture offsets)
        self.pitch = torch.zeros(n, device=dev)

    def reset(self, mask: torch.Tensor):
        self.state[mask] = 0.0
        self.last[mask] = 0.0
        self.phase[mask] = 0.0
        self.fresh |= mask

    def ground(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        e = self.env
        if hasattr(e, "support_height"):
            return e.support_height(torch.stack([x, y], -1))
        return torch.zeros_like(x)

    def obs(self, vel_w: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
        from .env import actor_obs, body_state, command_obs, foot_scan_obs, height_scan
        e = self.env
        s = body_state(e.qpos, e.qvel, e.default_q, e.qadr, e.vadr)
        if self.noise:   # the observation noise it was trained with (LocoEnv obs_noise = RealSystem1Env's)
            rn = lambda x, sd: x + sd * torch.randn(x.shape, device=self.dev, generator=self.gen)
            s = dict(s, ang=rn(s["ang"], 0.05), grav=rn(s["grav"], 0.02), jq=rn(s["jq"], 0.01), jv=rn(s["jv"], 0.15))
        cmd = command_obs(s, vel_w, facing)
        scan = height_scan(self.flat, 0.5, s, self.grid, self.stand, ground=self.ground)
        fs = foot_scan_obs(e.site[:, e.feet], s["yaw"], self.ground, float(e.site_z0))
        if self.noise:
            fs = fs + 0.01 * torch.randn(fs.shape, device=self.dev, generator=self.gen)
        if self.clock > 0:
            from .env import clock_obs
            err = torch.atan2(torch.sin(facing - s["yaw"]), torch.cos(facing - s["yaw"]))
            moving = (vel_w.norm(dim=1) > 0.05) | (err.abs() > 0.2)
            fs = torch.cat([fs, clock_obs(self.phase, moving)], 1)
        return torch.cat([actor_obs(s, cmd, self.last, scan), fs], 1)

    @torch.no_grad()
    def act(self, vel_w: torch.Tensor, facing: torch.Tensor, upper: torch.Tensor | None, hand: torch.Tensor,
            upper_mask: torch.Tensor | None = None) -> torch.Tensor:
        """upper_mask is accepted for WalkerWBC API symmetry and ignored (the upper body is always the caller's)."""
        o = self.obs(vel_w, facing)
        if self.hist is None:
            self.hist = o[:, None].repeat(1, self.H, 1)
        else:
            self.hist = torch.cat([self.hist[:, 1:], o[:, None]], 1)
            f = self.fresh[:, None, None]
            self.hist = torch.where(f, o[:, None].expand_as(self.hist), self.hist)
        self.fresh[:] = False
        d, self.state = self.ac.dist(self.hist, self.state, None)
        a = d.mean.clamp(-10.0, 10.0)
        self.last = a.clone()
        if self.clock > 0:   # as LocoEnv: the clock advances once per control tick
            self.phase = (self.phase + self.env.dt / self.clock) % 1.0
        body = a.clone()
        body[:, self.up_idx] = upper if upper is not None else torch.zeros_like(body[:, self.up_idx])
        return torch.cat([body, hand], 1)


# ==================================================================================================== terrain
CLIMB_KINDS = ("stairs_up", "stairs_down", "steps_mix", "stairs_up", "stairs_down", "flat")
TREADS = (0.30, 0.32, 0.30, 0.28, 0.34, 0.30)       # tread depth per column (m)
RISE_LO, RISE_HI = 0.05, 0.26                       # rise of the first / last curriculum row (m)
FINE_CELL = 0.04                                    # height-map cell (m)


def _segments(kind: str, t: float, lvl_frac: float = 0.5) -> list[tuple[float, float]]:
    """(width m, height_m or rise-units; negative height = fixed absolute height |z| m) from tile centre outward."""
    up = [(t, 1), (t, 2), (0.6, 3), (t, 2), (t, 1), (0.9, 0)]
    if kind == "stairs_up":
        return [(0.75, 0)] + up * 3
    if kind == "stairs_down":
        return [(0.75, 3), (t, 2), (t, 1), (0.9, 0)] + up * 3
    if kind == "gstair":        # Phase 4: the GeneralSystem1Env stair (0.30 m treads, 0.60 m landing), flat run-ups between
        g = [(0.30, 1), (0.30, 2), (0.60, 3), (0.30, 2), (0.30, 1)]
        return [(0.9, 0)] + (g + [(1.2, 0)]) * 3
    if kind == "gsingle":       # Phase 4: single 0.30 m treads (step up onto one tread, step down off it)
        return [(0.9, 0)] + [(0.30, 1), (0.8, 0), (0.30, 1), (0.30, 2), (0.30, 1), (0.8, 0)] * 3
    if kind == "steps_mix":     # single blocks and two-tread flights with short landings
        mix = [(t, 1), (0.7, 0), (t, 1), (t, 2), (0.6, 1), (0.6, 0), (0.45, 1), (0.45, 0), (t, 1), (t, 2), (t, 3), (0.6, 0)]
        return [(0.75, 0)] + mix * 2
    if kind == "parkour_gaps":  # Phase 5: elevated 0.36 m deck with real 0.14-0.44 m lava trenches (z=0)
        gw = 0.14 + 0.30 * lvl_frac
        return [(0.95, -0.36)] + [(gw, 0.0), (0.78, -0.36), (gw * 0.90, 0.0), (0.72, -0.36)] * 3
    if kind == "stepping_stones":  # Phase 5: elevated 0.36 m deck + narrow 0.46 m stepping stones over 0.14-0.38 m trenches
        gw = 0.14 + 0.24 * lvl_frac
        return [(0.95, -0.36)] + [(gw, 0.0), (0.48, -0.36), (gw, 0.0), (0.46, -0.42), (gw, 0.0), (0.52, -0.36)] * 3
    if kind == "hurdles":       # Phase 5: low 0.22 m hurdles + 1.5x drop ledges on flat ground
        return [(0.85, 0)] + [(0.22, 1), (0.95, 0), (0.32, 1), (0.65, 2), (0.95, 0)] * 3
    return [(10.0, 0)]


@dataclass
class FineTerrain:
    """Duck-typed gameborn.terrain.Terrain with its own height-map cell size."""
    boxes: tuple
    heights: np.ndarray
    spawn: np.ndarray
    kinds: tuple
    levels: int
    cell: float = FINE_CELL


def rise_of_level(lvl: int, levels: int, lo: float = RISE_LO, hi: float = RISE_HI) -> float:
    return lo + (hi - lo) * lvl / max(levels - 1, 1)


def build_climb_terrain(levels: int = 8, kinds: tuple = CLIMB_KINDS, seed: int = 0, rise_lo: float = RISE_LO,
                        rise_hi: float = RISE_HI) -> FineTerrain:
    """Tiles of TILE x TILE blocks (same size as the block terrain, so LocoEnv's tile bookkeeping holds). Row = level
    (rise rise_of_level +- 1 cm jitter per tile), column = kind (tread depth TREADS[col])."""
    from .spec import BLOCK_METRES, Box
    from .terrain import TILE
    rng = np.random.default_rng(seed)
    tm = TILE * BLOCK_METRES
    cols = len(kinds)
    cell = FINE_CELL
    nx, ny = int(math.ceil(cols * tm / cell)), int(math.ceil(levels * tm / cell))
    heights = np.zeros((nx, ny), dtype=np.float32)
    spawn = np.zeros((levels, cols, 3), dtype=np.float32)
    boxes: list = []
    base_col = (0.50, 0.50, 0.52, 1.0)
    shades = ((0.62, 0.50, 0.36, 1.0), (0.55, 0.44, 0.31, 1.0), (0.48, 0.39, 0.28, 1.0))
    # one floor slab under everything (top at z = 0)
    boxes.append(Box((cols * tm / 2, -levels * tm / 2, -0.2), (cols * tm / 2, levels * tm / 2, 0.2), 1.0, base_col))
    xs = (np.arange(nx) + 0.5) * cell
    ys = -(np.arange(ny) + 0.5) * cell
    for lvl in range(levels):
        for c, kind in enumerate(kinds):
            h = max(0.0, rise_of_level(lvl, levels, rise_lo, rise_hi) + float(rng.uniform(-0.01, 0.01)))
            t = TREADS[c % len(TREADS)]
            cx, cy = (c + 0.5) * tm, -(lvl + 0.5) * tm
            lf = lvl / max(levels - 1, 1)
            # rings (k < 0 encodes a fixed absolute height |k| m for elevated parkour decks)
            r0, rings = 0.0, []
            for w, k in _segments(kind, t, lf):
                r1 = min(r0 + w, tm / 2)
                if r1 > r0:
                    z_ = (-k) if k < 0 else (k * h)
                    rings.append((r0, r1, z_))
                r0 = r1
                if r0 >= tm / 2:
                    break
            spawn[lvl, c] = (cx, cy, rings[0][2] if rings else 0.0)
            # height map of this tile
            ix = np.nonzero(np.abs(xs - cx) <= tm / 2)[0]
            iy = np.nonzero(np.abs(ys - cy) <= tm / 2)[0]
            dx, dy = np.abs(xs[ix] - cx)[:, None], np.abs(ys[iy] - cy)[None, :]
            r = np.maximum(dx, dy)
            hh = np.zeros_like(r, dtype=np.float32)
            for a, b, z in rings:
                hh = np.where((r >= a) & (r < b), z, hh)
            heights[np.ix_(ix, iy)] = hh
            # boxes: a centre square or 4 strips per raised ring
            for a, b, z in rings:
                if z <= 1e-6:
                    continue
                zc, zh = z / 2, z / 2
                col = shades[int(round(z / max(h, 1e-6))) % 3]
                if a <= 1e-6:
                    boxes.append(Box((cx, cy, zc), (b, b, zh), 1.0, col))
                    continue
                m, hw = (a + b) / 2, (b - a) / 2
                boxes.append(Box((cx, cy + m, zc), (b, hw, zh), 1.0, col))
                boxes.append(Box((cx, cy - m, zc), (b, hw, zh), 1.0, col))
                boxes.append(Box((cx + m, cy, zc), (hw, a, zh), 1.0, col))
                boxes.append(Box((cx - m, cy, zc), (hw, a, zh), 1.0, col))
            spawn[lvl, c, 2] = rings[0][2]
    return FineTerrain(boxes=tuple(boxes), heights=heights, spawn=spawn, kinds=tuple(kinds), levels=levels, cell=cell)


# ==================================================================================================== teacher
@dataclass
class ClimbCfg:
    v_climb: float = 0.40        # walking speed on the stair axis (m/s)
    v_slow: float = 0.25         # creep speed close to the target / to bring a trailing foot up
    slow_d: float = 0.25         # start slowing this far (m) before the stop point
    lead: float = 0.04           # stop once the pelvis is this far past (beyond) the target tread centre ... (local x)
    lane_y: float = 0.15         # |lateral offset| to enter the lane in front of the stair
    lane_yaw: float = 0.35       # |facing error| to enter the lane
    k_lat: float = 0.6           # lateral correction gain (1/s)
    turn_tol: float = 0.30       # down: facing error under which it walks off
    land_x: float = 0.85         # down: stop once the pelvis is past this local x
    base_x: float = 0.80         # up: line-up point in front of tread 1 (local x)
    lift_max: float = 0.0        # swing-lift reflex: knee flexion (rad) added to a swinging leg for a 0.25 m rise (0 = off)
    lift_up: float = 0.06        # rad/step the lift grows
    lift_dn: float = 0.04        # rad/step it is released
    lift_ahead: float = 0.45     # a tread edge within this distance (m) ahead of the foot site arms the reflex
    lift_past: float = 0.06      # ... until the foot site is this far past the edge
    swing_h: float = 0.012       # foot site this far above its support = swinging
    lift_hip: float = -0.55      # hip pitch per unit lift (negative = flexion)
    lift_knee: float = 1.0       # knee per unit lift
    flat_scan: int = 0           # 1: the walker's height scan reads flat ground (blind) in the climb lane, 0: true terrain
    pd_k: float = 0.0            # >0 (stair walker): in the lane, speed = pd_k * distance to go, clipped to [-v_back, v_climb]
    v_back: float = 0.3          # ... so an overshoot past the stop point is commanded back (state-derived braking)
    simple: int = 0              # 1 (stair walker): state-derived approach (walk facing the travel direction to the line-up
                                 # point, face the stair within 0.4 m) and lane profile (normal, creep within riser_d of the
                                 # riser, proportional stop / back-up at the stop point), no SkillBase.approach_cmd
    riser_d: float = 0.4         # simple: creep (v_slow) once the pelvis is within this distance (m) of the first riser


# Phase 4 (stair agent): the ClimbTeacher settings used with a stair walker unless $GAMEBORN_CLIMB_CFG ("k=v,k=v") says
# otherwise (set from the round-3 in-loop evals).
STAIR_CFG: dict = {}


def climb_cfg_from_env(stair: bool) -> ClimbCfg:
    """ClimbCfg for a teacher built without an explicit cfg (e.g. by general_experts): STAIR_CFG for a stair walker, then
    $GAMEBORN_CLIMB_CFG overrides."""
    cfg = ClimbCfg()
    kv = dict(STAIR_CFG) if stair else {}
    for item in filter(None, os.environ.get("GAMEBORN_CLIMB_CFG", "").split(",")):
        k, v = item.split("=")
        kv[k.strip()] = v.strip()
    for k, v in kv.items():
        setattr(cfg, k, type(getattr(cfg, k))(v))
    return cfg


def _lift_walker_cls():
    from .interact_skill import PostureWalker

    class LiftWalker(PostureWalker):
        """PostureWalker + a per-leg 'lift' (n, 2) [left, right]: the leg is shortened like a one-leg squat (knee +L, hip
        pitch -0.55 L, ankle pitch -0.45 L, sole kept level). Added to the walker's output and subtracted from its
        observation (as the squat), so the walker keeps its own gait while the swinging foot clears a riser."""

        def __init__(self, env, ckpt=None):
            super().__init__(env, ckpt)
            self.lift = torch.zeros(env.n, 2, device=env.dev)

        def reset(self, mask):
            super().reset(mask)
            self.lift[mask] = 0.0

        def leg_offset(self):
            off = super().leg_offset()
            e = self.env
            add = torch.zeros_like(off)
            hk, kk = getattr(self, "lift_hip", -0.55), getattr(self, "lift_knee", 1.0)
            for i in range(2):
                L = self.lift[:, i]
                add[:, self.knee[i]] = kk * L
                add[:, self.hip[i]] = hk * L
                add[:, self.ankle[i]] = -(hk + kk) * L          # sole kept level
            return off + add / e.scale

    return LiftWalker


class ClimbTeacher:
    """CLIMB_STEP teacher (see the module doc). Owns its own walker (the climb walker), true terrain scan."""
    stair = False    # True when the walker is a Phase-4 stair walker (StairWalker)

    def __init__(self, env, ckpt: str | None = None, cfg: ClimbCfg | None = None):
        from .interact_skill import SkillBase, UPPER
        from .general_env import EID, FXI
        from . import general_scene as gs
        self.env, self.dev = env, env.dev
        self.ckpt = ckpt or climb_walker_path()
        self.stair = is_stair_walker(self.ckpt)
        self.cfg = cfg or climb_cfg_from_env(self.stair)
        if self.stair:   # Phase 4 stair-native walker: true terrain + foot scan, arms always the teacher's
            self.walker = StairWalker(env, self.ckpt)
        else:
            self.walker = _lift_walker_cls()(env, self.ckpt)
            self.walker.terrain[:] = True
        self.base = SkillBase(env, walker=self.walker, kin=object())   # goto/avoid/approach helpers only
        self.up_idx = torch.tensor(UPPER, device=self.dev)
        self.EID, self.j = EID, FXI["stair"]
        self.tread_x = [tuple(t) for t in gs.TREAD_X]
        self.half_y = gs.TREAD_HALF_Y
        self.front = gs.STAIR_FRONT
        self.dbg: dict = {}

    def reset(self, mask: torch.Tensor):
        self.walker.reset(mask)
        if not self.stair:
            self.walker.terrain[:] = True

    def sync_from_obs(self, env=None, mask: torch.Tensor | None = None):
        """Observable-phase hook for distillation. The teacher's plan is re-derived every step from the current state (pose
        relative to the stair, foot heights / positions); the only memory is the walker's observation history and last
        raw action, which act() keeps in step with the real trajectory when called every step for every world (also
        while another policy drives). Nothing to resync; kept for API symmetry with the other teachers."""
        return None

    # ------------------------------------------------------------------ observable state
    def _local(self):
        e = self.env
        O, Y = e.fx_pos[:, self.j], e.fx_yaw[:, self.j]
        c, s = torch.cos(Y), torch.sin(Y)
        p = e.qpos[:, :3]
        d = p[:, :2] - O[:, :2]
        xl, yl = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        foot = e.site[:, e.feet]                                  # (n, 2, 3)
        fd = foot[..., :2] - O[:, None, :2]
        fx, fy = c[:, None] * fd[..., 0] + s[:, None] * fd[..., 1], -s[:, None] * fd[..., 0] + c[:, None] * fd[..., 1]
        fz = foot[..., 2] - e.site_z0
        return O, Y, c, s, xl, yl, fx, fy, fz

    @torch.no_grad()
    def plan(self):
        e, cfg = self.env, self.cfg
        n, dev = e.n, self.dev
        O, Y, c, s, xl, yl, fx, fy, fz = self._local()
        to_w = lambda lx, ly: torch.stack([c * lx - s * ly, s * lx + c * ly], 1)
        _, yaw = self.base.root()
        wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
        rise = e.rise
        ladder = e.c["e0"] == self.EID["ladder"]
        ti = torch.where(ladder, 2, 0)
        tx0 = torch.tensor([t[0] for t in self.tread_x], device=dev)[ti]
        tx1 = torch.tensor([t[1] for t in self.tread_x], device=dev)[ti]
        tgt_x = 0.5 * (tx0 + tx1)
        top = (ti + 1).float() * rise
        up = e.c["sign"] > 0
        z2 = torch.zeros(n, 2, device=dev)
        # feet on the stair footprint, above the floor (observable: foot heights + pose)
        in_fp = (fx <= self.front + 0.03) & (fx >= self.tread_x[2][0] - 0.03) & (fy.abs() <= self.half_y + 0.03)
        on_stair = (in_fp & (fz > 0.03)).any(1)
        feet_on_tgt = ((fz - top[:, None]).abs() < 0.03) & (fx >= tx0[:, None] - 0.02) & (fx <= tx1[:, None] + 0.02) & \
                      (fy.abs() <= self.half_y + 0.02)
        both_on = feet_on_tgt.all(1)
        # ---------------- up
        f_up = wrap(Y + math.pi)
        base = O[:, :2] + to_w(torch.full_like(xl, cfg.base_x), torch.zeros_like(xl))
        v_a, f_a, _, _ = self.base.approach_cmd(base, f_up, back=0.5)
        yerr_u = wrap(f_up - yaw)
        near = xl < cfg.base_x + 0.10
        lane = ((yl.abs() < cfg.lane_y) & (yerr_u.abs() < cfg.lane_yaw) & near) | \
               (on_stair & (yl.abs() < self.half_y)) | ((xl < 0.62) & (yl.abs() < 0.25) & (yerr_u.abs() < 0.6))
        rem = xl - (tgt_x + cfg.lead)                             # distance still to go along -x
        sp = (cfg.v_slow + (cfg.v_climb - cfg.v_slow) * (rem / cfg.slow_d).clamp(0, 1))
        arrived = rem <= 0
        creep = arrived & ~both_on & (xl > tgt_x - 0.10) & (fz.amin(1) < top - 0.05)   # a foot still low: one more step
        sp = torch.where(arrived, torch.where(creep, torch.full_like(sp, cfg.v_slow), torch.zeros_like(sp)), sp)
        if cfg.pd_k > 0:   # proportional approach to the stop point, backwards after an overshoot
            sp = (cfg.pd_k * rem).clamp(-cfg.v_back, cfg.v_climb)
            sp = torch.where(creep, torch.full_like(sp, cfg.v_slow), sp)
            sp = torch.where(sp.abs() < 0.05, torch.zeros_like(sp), sp)
        v_go = to_w(-sp, (-cfg.k_lat * yl).clamp(-0.12, 0.12) * (sp > 0).float())
        if cfg.simple:   # Phase 4 stair walker: a state-derived profile the walker follows (see ClimbCfg.simple)
            dx, dy = cfg.base_x - xl, -yl
            dist = torch.sqrt(dx * dx + dy * dy).clamp(min=1e-6)
            dw = to_w(dx / dist, dy / dist)
            sp_a = (0.8 * dist).clamp(0.15, cfg.v_climb) * (dist > 0.08).float()
            far = dist > 0.4
            f_travel = torch.atan2(dw[:, 1], dw[:, 0])
            v_a = dw * sp_a[:, None]
            if cfg.simple >= 3:   # forward walking only (the walker follows forward commands, not sideways / pivots):
                # pure pursuit of a carrot on the stair axis 0.5 m ahead (toward the stair); from beside / behind the stair
                # first to a point 1.6 m out on the axis. Facing = travel direction.
                out = (xl < cfg.base_x + 0.25) & (yl.abs() > 0.30)
                cx = torch.where(out, torch.full_like(xl, 1.6), (xl - 0.5).clamp(min=cfg.base_x - 0.4))
                ddx, ddy = cx - xl, -yl
                dd = torch.sqrt(ddx * ddx + ddy * ddy).clamp(min=1e-6)
                dw3 = to_w(ddx / dd, ddy / dd)
                v_a = dw3 * cfg.v_climb
                f_a = torch.atan2(dw3[:, 1], dw3[:, 0])
            elif cfg.simple >= 2:   # face the stair all the way and walk (sideways / backwards) to the line-up point:
                f_a = f_up        # the walker turns while stepping, it barely pivots in place
                v_a = dw * torch.where(dist > 0.08, sp_a.clamp(min=cfg.v_slow), torch.zeros_like(sp_a))[:, None]
            else:
                f_a = torch.where(far, f_travel, f_up)
                v_a = torch.where((~far & (yerr_u.abs() > 0.6))[:, None], torch.zeros_like(v_a), v_a)   # turn to the stair first
            sp_l = torch.where(xl > self.front + cfg.riser_d, torch.full_like(xl, cfg.v_climb), torch.full_like(xl, cfg.v_slow))
            sp_l = torch.minimum(sp_l, (max(cfg.pd_k, 1.0) * rem)).clamp(min=-cfg.v_back)
            sp_l = torch.where(creep, torch.full_like(sp_l, cfg.v_slow), sp_l)
            sp_l = torch.where(sp_l.abs() < 0.05, torch.zeros_like(sp_l), sp_l)
            v_go = to_w(-sp_l, (-cfg.k_lat * yl).clamp(-0.12, 0.12) * (sp_l > 0).float())
            lane = lane | ((xl < cfg.base_x + 0.15) & (yl.abs() < 0.25) & (yerr_u.abs() < 0.6))
        v_up = torch.where(lane[:, None], v_go, v_a)
        face_up = torch.where(lane, f_up, f_a)
        # ---------------- down: face out of the stair, walk to the landing point, stop
        f_dn = Y.clone()
        yerr_d = wrap(f_dn - yaw)
        facing_out = yerr_d.abs() < cfg.turn_tol
        off_fp = ~(in_fp.any(1)) & (fz.abs() < 0.04).all(1)
        go_dn = facing_out & (xl < cfg.land_x)
        sp_d = cfg.v_slow + (cfg.v_climb - cfg.v_slow) * ((cfg.land_x - xl) / cfg.slow_d).clamp(0, 1)
        v_off = to_w(sp_d, (-cfg.k_lat * yl).clamp(-0.12, 0.12))
        v_dn = torch.where(go_dn[:, None], v_off, z2)
        v_dn = torch.where((off_fp & (xl > self.front + 0.25))[:, None], z2, v_dn)
        vel = torch.where(up[:, None], v_up, v_dn)
        face = torch.where(up, face_up, f_dn)
        # ---------------- swing-lift reflex (up only): a swinging foot with a tread edge ahead gets its leg shortened
        if cfg.lift_max > 0 and not self.stair:
            edges = torch.tensor([t[1] for t in self.tread_x], device=dev)            # tread fronts (0.45, 0.15, -0.15)
            tops = torch.stack([rise, 2 * rise, 3 * rise], 1)                         # (n, 3)
            inside_y = fy.abs() <= self.half_y + 0.02
            # support under each foot (stair-local geometry): tread k if inside its x range
            x0s = torch.tensor([t[0] for t in self.tread_x], device=dev)
            on_k = (fx[..., None] >= x0s) & (fx[..., None] <= edges) & inside_y[..., None]      # (n, 2, 3)
            sup = torch.where(on_k, tops[:, None, :], torch.zeros_like(on_k, dtype=tops.dtype)).amax(-1)
            # next edge ahead (toward -x): the largest front edge left of the foot site (+ lift_past)
            ahead = edges[None, None, :] < (fx[..., None] + cfg.lift_past)
            xe = torch.where(ahead, edges.expand_as(ahead), torch.full_like(ahead, -9.0, dtype=edges.dtype)).amax(-1)
            ke = (edges[None, None, :] == xe[..., None]).float()
            top_e = (ke * tops[:, None, :]).sum(-1)
            need = (top_e - sup).clamp(min=0.0) * (xe > -5).float() * (top_e <= top[:, None] + 1e-4).float()
            dist = fx - xe
            swing = (fz - sup) > cfg.swing_h
            arm = up[:, None] & lane[:, None] & swing & (dist < cfg.lift_ahead) & (dist > -cfg.lift_past) & (need > 0.02) & inside_y
            tgt = torch.where(arm, (need / 0.25).clamp(0, 1.2) * cfg.lift_max, torch.zeros_like(need))
            self.walker.lift_hip, self.walker.lift_knee = cfg.lift_hip, cfg.lift_knee
            cur = self.walker.lift
            self.walker.lift = cur + (tgt - cur).clamp(-cfg.lift_dn, cfg.lift_up)
        elif not self.stair:
            self.walker.lift.zero_()
        self.dbg = dict(xl=xl, yl=yl, lane=lane, on_stair=on_stair, both_on=both_on, creep=creep, arrived=arrived,
                        fz=fz, fx=fx, yerr_d=yerr_d, lift=self.walker.lift.clone() if not self.stair else torch.zeros_like(fz))
        return vel, face

    @torch.no_grad()
    def act(self, env=None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """(n, 41). Call every step for every world (the walker's memory follows the observed history); `mask` is
        accepted for API symmetry with FlankTeacher and ignored."""
        e = self.env
        vel, face = self.plan()
        sword = e.sword_held() if hasattr(e, "sword_held") else torch.zeros(e.n, dtype=torch.bool, device=self.dev)
        if self.stair:   # the stair walker: arms + waist yaw held where they are (the teacher drives them), true terrain
            upper = e.filter.body[:, self.up_idx].clone()
            hand = e.filter.hand * 2 - 1
            return self.walker.act(vel, face, upper, hand)
        # arms: the walker's own swing (its training distribution); with the sword in hand keep the applied arm pose
        self.walker.mask_arms[:] = sword
        self.walker.squat[:] = 0.0
        if self.cfg.flat_scan:
            self.walker.terrain[:] = ~self.dbg["lane"] | ~(e.c["sign"] > 0)
        else:
            self.walker.terrain[:] = True
        upper = e.filter.body[:, self.up_idx].clone()
        hand = e.filter.hand * 2 - 1
        return self.walker.act(vel, face, upper, hand, upper_mask=sword)
