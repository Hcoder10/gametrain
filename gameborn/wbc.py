"""Whole-body controller (WBC) for RealSystem1Env: legs + waist roll/pitch from a locomotion command, while the arms,
waist yaw and hands follow an externally given upper-body command (task FSM / IK / sword swings).

The WBC acts only through env.step(action) with the 41-dim action, inside the env's SafeActionFilter. Its raw output is
made FEASIBLE for the filter before it is sent (`feasible`): the change it asks for is scaled so that the filter's low-pass
request alpha*(raw - applied) never exceeds the per-joint (0.2) or RMS (0.07) rate limits. The filter then applies exactly
what was asked (saturation 0 by construction) and the raw action itself is smooth (raw rate ~ applied rate / alpha).

  from gameborn.wbc import WBC, load_wbc
  wbc = load_wbc(path, device)                      # WBCPolicy (actor only)
  ctl = WBC(env, wbc)                                # stateful per-world gait phase
  a = ctl.act(cmd, upper, hand)                      # cmd (n,4) [vx, vy, yaw_rate, dz]; upper (n,15) arm+waist-yaw
                                                     # action units; hand (n,12) -1..1  -> (n,41) env action
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

NB, NH = 29, 12
LEG = list(range(12))
WAIST_YAW = 12
WBC_JOINTS = LEG + [13, 14]                       # 14 joints the WBC drives: legs + waist roll/pitch
UPPER = [12] + list(range(15, 29))               # 15 joints commanded from above: waist yaw + 14 arm joints
PROP = 93                                        # env obs[:, :93] = ang*0.25, grav, jq, jv*0.05, applied body action
CMD_DIM, UP_DIM = 4, len(UPPER)
OBS_DIM = PROP + CMD_DIM + UP_DIM + 2            # + gait phase sin/cos
PRIV_EXTRA = 10                                  # priv[:, 196:206]
GAIT_T = 0.8                                     # gait period (s)
STANCE = 0.55                                    # stance share of the gait cycle
ALPHA, J_RATE, RMS_RATE = 0.5, 0.20, 0.07
MARGIN = 0.96


def feasible(raw: torch.Tensor, applied: torch.Tensor, prio: torch.Tensor | None = None, share: float = 0.7,
             cfg=None) -> torch.Tensor:
    """Scale the requested change of the 29 body actions so the safety filter's request alpha*(raw-applied) stays inside
    its per-joint and RMS rate limits (with a small margin). `cfg`: the env's SafetyConfig (default: safety.SafetyConfig()).
    `prio` (29,) bool marks the WBC joints (legs, waist roll/pitch). When both groups ask for more than the RMS budget,
    each is guaranteed `share` / (1 - share) of it and either may use what the other leaves. Returns the feasible raw body
    action (n, 29)."""
    if cfg is None:
        from .safety import SafetyConfig
        cfg = SafetyConfig()
    ALPHA, J_RATE, RMS_RATE = float(cfg.alpha), float(cfg.joint_rate), float(cfg.rms_rate)
    d = (raw - applied).clamp(-J_RATE * MARGIN / ALPHA, J_RATE * MARGIN / ALPHA)
    cap2 = (RMS_RATE * MARGIN / ALPHA) ** 2 * d.shape[1]          # max sum of squares of d
    if prio is None:
        ss = d.square().sum(1, keepdim=True)
        d = d * (cap2 / ss.clamp(min=1e-12)).sqrt().clamp(max=1.0)
        return applied + d
    p = prio.to(d.device)
    dp, do = d * p, d * ~p
    ssp, sso = dp.square().sum(1, keepdim=True), do.square().sum(1, keepdim=True)
    alloc_o = torch.minimum(sso, torch.maximum(torch.full_like(sso, (1 - share) * cap2), cap2 - ssp))
    alloc_p = torch.minimum(ssp, cap2 - alloc_o)
    alloc_o = torch.minimum(sso, cap2 - alloc_p)
    dp = dp * (alloc_p / ssp.clamp(min=1e-12)).sqrt().clamp(max=1.0)
    do = do * (alloc_o / sso.clamp(min=1e-12)).sqrt().clamp(max=1.0)
    return applied + dp + do


class WBCPolicy(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, priv_dim: int = OBS_DIM + PRIV_EXTRA + 6, act_dim: int = len(WBC_JOINTS),
                 hid=(512, 256, 128), init_std: float = 0.6):
        super().__init__()

        def mlp(i, o):
            layers, d = [], i
            for h in hid:
                layers += [nn.Linear(d, h), nn.ELU()]
                d = h
            layers.append(nn.Linear(d, o))
            return nn.Sequential(*layers)
        self.actor = mlp(obs_dim, act_dim)
        self.critic = mlp(priv_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))
        self.register_buffer("obs_mu", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("priv_mu", torch.zeros(priv_dim))
        self.register_buffer("priv_var", torch.ones(priv_dim))
        self.register_buffer("count", torch.tensor(1e-4))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()

    def norm(self, x, mu, var):
        return ((x - mu) / (var.sqrt() + 1e-5)).clamp(-8, 8)

    @torch.no_grad()
    def update_norm(self, obs, priv):
        b = obs.shape[0]
        tot = self.count + b
        for x, mu, var in ((obs, self.obs_mu, self.obs_var), (priv, self.priv_mu, self.priv_var)):
            m, v = x.mean(0), x.var(0, unbiased=False)
            delta = m - mu
            new_mu = mu + delta * b / tot
            new_var = (var * self.count + v * b + delta.square() * self.count * b / tot) / tot
            mu.copy_(new_mu)
            var.copy_(new_var)
        self.count.copy_(tot)

    def mean(self, obs):
        return self.actor(self.norm(obs, self.obs_mu, self.obs_var))

    def dist(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp().expand(obs.shape[0], -1))

    def value(self, priv):
        return self.critic(self.norm(priv, self.priv_mu, self.priv_var)).squeeze(-1)


def load_wbc(path: str, device="cuda") -> WBCPolicy:
    ck = torch.load(path, map_location=device, weights_only=False)
    pol = WBCPolicy(**ck.get("arch", {})).to(device)
    pol.load_state_dict(ck["model"])
    pol.eval()
    return pol


GAIT_CLIP = os.environ.get("GAMEBORN_GAIT_CLIP", str(Path(__file__).resolve().parent.parent / "data/amp_motions/loco/walk_straight.npz"))


def gait_table(scale: torch.Tensor, device, bins: int = 64) -> tuple[torch.Tensor, float]:
    """One gait cycle of the reference walk (data/amp_motions/loco/walk_straight.npz, 0.88 m/s, 0.56 s cycle), time-
    stretched to GAIT_T, as leg action-unit offsets around the cycle mean: (bins, 12). Phase convention of the WBC:
    left foot in stance for phase < STANCE, so the left knee's mid-swing peak is placed at phase (1 + STANCE) / 2."""
    d = np.load(GAIT_CLIP)
    q = d["q"][:, :12].astype(np.float64)
    k = q[:, 3]
    pk = [i for i in range(1, len(k) - 1) if k[i] > k[i - 1] and k[i] >= k[i + 1] and k[i] > k.mean() + 0.1]
    a, b = pk[len(pk) // 2 - 1], pk[len(pk) // 2]          # one left-knee peak to the next
    cyc = q[a:b + 1]
    mean = cyc[:-1].mean(0)
    peak_phase = (1 + STANCE) / 2
    tab = np.zeros((bins, 12))
    for i in range(bins):
        f = ((i / bins - peak_phase) % 1.0) * (b - a)
        lo = int(np.floor(f))
        w = f - lo
        tab[i] = (1 - w) * cyc[lo] + w * cyc[min(lo + 1, b - a)] - mean
    v = float(np.linalg.norm(d["root_pos"][-1, :2] - d["root_pos"][0, :2]) / (len(d["root_pos"]) / float(d["fps"])))
    t = torch.tensor(tab, dtype=torch.float32, device=device) / scale[:12].to(device)
    return t, v


class WBC:
    """Runtime wrapper: builds the WBC observation from the env, keeps the per-world gait phase, assembles the 41-dim
    feasible action. Stateless apart from the gait clock (any phase is a valid start state)."""

    def __init__(self, env, policy: WBCPolicy | None):
        self.env, self.pol = env, policy
        n, dev = env.n, env.dev
        self.phase = torch.zeros(n, device=dev)
        self.leg_prev = torch.zeros(n, len(WBC_JOINTS), device=dev)
        self.wbc_idx = torch.tensor(WBC_JOINTS, device=dev)
        self.up_idx = torch.tensor(UPPER, device=dev)
        self.prio = torch.zeros(NB, dtype=torch.bool, device=dev)
        self.prio[self.wbc_idx] = True
        self.gait, self.gait_v = gait_table(env.scale, dev)
        self.cmd = torch.zeros(n, CMD_DIM, device=dev)

    def reset(self, mask: torch.Tensor):
        self.phase[mask] = 0.0

    def moving(self, cmd):
        return (cmd[:, :2].norm(dim=1) > 0.05) | (cmd[:, 2].abs() > 0.1)

    def obs(self, cmd: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
        o = self.env.hist[:, -1, :PROP]
        ph = 2 * math.pi * self.phase
        mv = self.moving(cmd).float()
        return torch.cat([o, cmd, upper, torch.sin(ph)[:, None] * mv[:, None], torch.cos(ph)[:, None] * mv[:, None]], 1)

    def gait_ff(self, cmd: torch.Tensor) -> torch.Tensor:
        """Feed-forward leg offsets (n, 12) from the reference gait at the current phase, scaled with the commanded speed;
        zero when the command is to stand."""
        bins = self.gait.shape[0]
        i = (self.phase * bins).long().clamp(0, bins - 1)
        sp = torch.maximum(cmd[:, :2].norm(dim=1), 0.3 * cmd[:, 2].abs())
        amp = (0.3 + sp / self.gait_v).clamp(0.4, 1.0) * self.moving(cmd).float()
        return self.gait[i] * amp[:, None]

    def assemble(self, leg_raw: torch.Tensor, upper: torch.Tensor, hand: torch.Tensor, cmd: torch.Tensor | None = None) -> torch.Tensor:
        e = self.env
        raw = e.filter.body.clone()
        leg_raw = leg_raw.clone()
        if cmd is not None:
            leg_raw[:, :12] = leg_raw[:, :12] + self.gait_ff(cmd)
        raw[:, self.wbc_idx] = leg_raw
        raw[:, self.up_idx] = upper
        body = feasible(raw, e.filter.body, self.prio, cfg=e.safety_cfg)
        return torch.cat([body, hand], 1)

    def advance(self, cmd):
        self.phase = (self.phase + self.env.dt / GAIT_T) % 1.0

    @torch.no_grad()
    def act(self, cmd: torch.Tensor, upper: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
        ob = self.obs(cmd, upper)
        leg = self.pol.mean(ob)
        a = self.assemble(leg, upper, hand, cmd)
        self.advance(cmd)
        return a


# ==================================================================================================== walker-based WBC
WALKER_CKPT = os.environ.get("GAMEBORN_WALKER", str(Path(__file__).resolve().parent.parent / "runs/current.pt"))


class WalkerWBC:
    """Whole-body controller built on the proven G1 velocity walker (runs/current.pt = h1_refine model_670, or a
    PPO fine-tune of it saved by scripts/train_wbc.py --mode walker). The walker sees exactly the observation it was
    trained on (body state, world-velocity command and facing in its own body frame, its last action, a flat-floor
    height scan); its waist-yaw + arm outputs are replaced by the upper-body command, hands come from the caller.
    Memory: the walker's recurrent carry state (a function of the observed history; reset on done)."""

    def __init__(self, env, ckpt: str | None = None, last_mode: str | None = None):
        from . import runner as R
        from .env import scan_grid
        self.env, self.R = env, R
        path = ckpt or WALKER_CKPT
        ck = torch.load(path, map_location="cpu", weights_only=False)
        base = ck.get("walker_base", path)
        self.ac, self.args = R.load_policy(base, NB)
        if "walker_model" in ck:
            self.ac.load_state_dict(ck["walker_model"])
        self.ac = self.ac.to(env.dev).eval()
        n, dev = env.n, env.dev
        self.state = self.ac.init_state(n, dev)
        self.last = torch.zeros(n, NB, device=dev)
        self.hist = None
        self.grid = scan_grid(dev)
        self.flat = torch.zeros(40, 40, device=dev)
        self.stand = float(env.robot.robot.init_qpos[2])
        self.up_idx = torch.tensor(UPPER, device=dev)
        self.last_mode = last_mode or os.environ.get("GAMEBORN_WALKER_LAST", "raw")
        self.foot_scan = bool(self.args.get("foot_scan", False))
        if self.foot_scan:
            import mujoco
            from .spec import FOOT_SITES
            m0 = env.robot.model
            d0 = mujoco.MjData(m0)
            d0.qpos[:] = env.robot.robot.init_qpos
            mujoco.mj_forward(m0, d0)
            self.foot_sids = torch.tensor([mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, nm) for nm in FOOT_SITES], dtype=torch.long, device=dev)
            self.site_z0 = float(d0.site_xpos[int(self.foot_sids[0].item()), 2])

    def reset(self, mask: torch.Tensor):
        self.state[mask] = 0.0
        self.last[mask] = 0.0
        if self.hist is not None:
            self.hist[mask] = 0.0

    def obs(self, vel_w: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
        from .env import actor_obs, body_state, command_obs, height_scan
        e = self.env
        s = body_state(e.qpos, e.qvel, e.default_q, e.qadr, e.vadr)
        cmd = command_obs(s, vel_w, facing)
        scan = height_scan(self.flat, 0.5, s, self.grid, self.stand)
        ao = actor_obs(s, cmd, self.last, scan)
        if self.foot_scan:
            from .env import foot_scan_obs
            g_flat = lambda x, y: torch.zeros_like(x)
            fpos = e.site[:, self.foot_sids]
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], g_flat, self.site_z0)], dim=1)
        return ao

    def hist_of(self, o):
        H = self.args["history"]
        if self.hist is None or H == 1:
            return o[:, None].repeat(1, H, 1)
        return torch.cat([self.hist[:, 1:], o[:, None]], 1)

    def assemble(self, body: torch.Tensor, upper: torch.Tensor | None, hand: torch.Tensor,
                 upper_mask: torch.Tensor | None = None) -> torch.Tensor:
        body = body.clone()
        if upper is not None:
            if upper_mask is None:
                body[:, self.up_idx] = upper
            else:   # override only these rows; the others keep the walker's own arm swing
                body[:, self.up_idx] = torch.where(upper_mask[:, None], upper, body[:, self.up_idx])
        if self.last_mode == "sent":
            self.last = body.clone()
        return torch.cat([body, hand], 1)

    @torch.no_grad()
    def act(self, vel_w: torch.Tensor, facing: torch.Tensor, upper: torch.Tensor | None, hand: torch.Tensor,
            upper_mask: torch.Tensor | None = None) -> torch.Tensor:
        o = self.obs(vel_w, facing)
        h = self.hist_of(o)
        self.hist = h
        d, self.state = self.ac.dist(h, self.state, None)
        a = d.mean.clamp(-10.0, 10.0)
        if self.last_mode == "raw":
            self.last = a.clone()
        return self.assemble(a, upper, hand, upper_mask)
