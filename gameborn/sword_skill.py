"""Sword skill (task 6) for `gameborn.real_env.RealSystem1Env`: steerable footwork commands, stage-A / stage-B
rewards, a dummy-speed curriculum knob and the teacher API used by the Scientist's DAgger.

Owned by the Swordsman agent. Nothing here edits the env: the command is written into the walk-command slice of the
observation (obs[134:138], the same slot the env uses for "where to stand / which way to face"), rewards are added
through `env.reward_fn`, and the dummy speed is scaled by wrapping `env._move_opponent` on the instance.

Command (per env, sampled per episode and switched mid-episode):
    mode 0 guard      hold ~1.05 m from the dummy, face it
    mode 1 strafe     circle the dummy at `v` m/s tangential ground speed (robot's own velocity), direction +-1, face it
    mode 2 lunge      close in to striking range (0.80 m) fast, face it
    mode 3 disengage  crisp step back out to 1.40 m, face it
    mode 4 cut        (stage B) close to striking range and cut through the dummy
The policy sees cmd = [desired ground velocity, body frame, x0.5 s (m), sin, cos of facing error] in obs[134:138] and a
gait clock (sin, cos; zeros when holding still) in obs[180:182] (the door / lid slots, always 0 on the sword task).

Teacher API (privileged obs allowed; acts only through env.step's 41-dim action):
    teacher = make_sword_teacher(env, ckpt)
    teacher.reset(mask)          # (n,) bool rows whose episode restarted
    a = teacher.act(env)         # (n, 41)
"""
from __future__ import annotations

import math

import torch

from . import real_env as RE
from .env import CONTACT_HEIGHT, yaw_of

CMD = slice(134, 138)
CLK = slice(180, 182)   # door / lid angle slots (always 0 on the sword task) carry the gait clock for this skill
GAIT_T = 0.6            # gait period (s)
GUARD, STRAFE, LUNGE, DISENGAGE, CUT = range(5)
D_STAR = torch.tensor([1.05, 1.05, 0.80, 1.40, 0.85])
VR_MAX = torch.tensor([0.5, 0.5, 1.0, 0.8, 0.8])
R_WRIST = [26, 27, 28]                 # right wrist roll / pitch / yaw
R_CHAIN = [12, 22, 23, 24, 25]         # waist yaw + right shoulder pitch / roll / yaw + elbow
WAIST_YAW, R_SH_PITCH = 12, 22
HAND_R = slice(35, 41)
HAND_L = slice(29, 35)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def install_dummy_speed(env, scale: float = 1.0):
    """Scale the dummy's circling speed per env (env.opp_scale, (n,)) by wrapping the env's own _move_opponent on this
    instance: the env's logic (circle, direction flips, 0.72 m keep-out, 1.5 m/s cap) is unchanged, only the angular
    step is scaled. scale 0 = a static dummy, 1 = the env default (0.45 m/s), up to ~3 (the 1.5 m/s cap)."""
    if getattr(env, "_sword_dummy_wrapped", False):
        env.opp_scale.fill_(scale)
        return
    orig = env._move_opponent
    env.opp_scale = torch.full((env.n,), float(scale), device=env.dev)

    def _move():
        sgn = torch.where(env.opp_dir >= 0, 1.0, -1.0)
        env.opp_dir = sgn * env.opp_scale
        orig()
        flipped = torch.where(env.opp_dir >= 0, 1.0, -1.0)
        env.opp_dir = torch.where(env.opp_scale > 0, flipped, sgn)
    env._move_opponent = _move
    env._sword_dummy_wrapped = True


class Footwork:
    """Per-env footwork command, its observation and the geometry the rewards need."""

    def __init__(self, n, dev, v_max=0.3, switch_s=2.5, probs=(0.2, 0.5, 0.15, 0.15, 0.0), seed=0):
        self.n, self.dev = n, dev
        self.gen = torch.Generator(device=dev).manual_seed(seed + 77)
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)
        self.mode = z(n, dt=torch.long)
        self.dir = torch.ones(n, device=dev)
        self.v = z(n)
        self.v_max, self.switch_s = v_max, switch_s
        self.probs = torch.tensor(probs, device=dev, dtype=torch.float32)
        self.fixed = None  # (mode, v, dir) for evaluation: no random switching
        self.d_star, self.vr_max = D_STAR.to(dev), VR_MAX.to(dev)
        self.prev_dmy = z(n, 2)
        self.dmy_v = z(n, 2)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        # feet: air time for a stepping reward
        self.phase = z(n)
        self.air = z(n, 2)
        self.was_down = torch.ones(n, 2, dtype=torch.bool, device=dev)

    def _rand(self, k):
        return torch.rand(k, device=self.dev, generator=self.gen)

    def resample(self, ids, fresh_episode=True):
        k = len(ids)
        if k == 0:
            return
        if self.fixed is not None:
            m, v, d = self.fixed
            self.mode[ids], self.v[ids], self.dir[ids] = m, v, d
        else:
            self.mode[ids] = torch.multinomial(self.probs, k, replacement=True, generator=self.gen)
            u = self._rand(k)
            # half the strafes at the curriculum's top speed, half spread below it
            self.v[ids] = torch.where(u < 0.5, torch.full_like(u, self.v_max), self.v_max * (0.25 + 0.75 * self._rand(k)))
            self.dir[ids] = torch.where(self._rand(k) < 0.5, -1.0, 1.0)
        if fresh_episode:
            self.fresh[ids] = True
            self.phase[ids] = self._rand(k)
            self.air[ids] = 0.0
            self.was_down[ids] = True

    def maybe_switch(self, active):
        if self.fixed is not None:
            return
        sw = active & (self._rand(self.n) < 0.02 / self.switch_s)
        ids = sw.nonzero().squeeze(-1)
        self.resample(ids, fresh_episode=False)

    def geometry(self, env):
        """(dist, radial unit robot->dummy, tangential unit, face_err, robot vel rel. dummy, root yaw)"""
        root = env.qpos[:, :2]
        dmy = env.mocap_pos[:, env.dummy_mocap, :2]
        to_o = dmy - root
        dist = to_o.norm(dim=1).clamp(min=1e-3)
        u = to_o / dist[:, None]
        tang = torch.stack([-u[:, 1], u[:, 0]], 1)
        yaw = yaw_of(env.qpos[:, 3:7])
        face_err = wrap(torch.atan2(u[:, 1], u[:, 0]) - yaw)
        # the robot's own ground velocity (footwork speed). NOT relative to the dummy: the dummy's own motion around
        # the station would otherwise count as "strafing" for a robot standing still.
        v_rel = env.qvel[:, 0:2]
        return dist, u, tang, face_err, v_rel, yaw

    def track_dummy(self, env):
        """call once per control step after env.step: finite-difference dummy velocity"""
        dmy = env.mocap_pos[:, env.dummy_mocap, :2]
        v = (dmy - self.prev_dmy) / env.dt
        self.dmy_v = torch.where(self.fresh[:, None], torch.zeros_like(v), v)
        self.prev_dmy = dmy.clone()

    def desired(self, env):
        dist, u, tang, face_err, v_rel, yaw = self.geometry(env)
        m = self.mode
        ds, vr = self.d_star[m], self.vr_max[m]
        v_r = (2.0 * (dist - ds)).clamp(-1.0, 1.0) * vr
        v_t = torch.where(m == STRAFE, self.v * self.dir, torch.zeros_like(self.v))
        v_des = v_r[:, None] * u + v_t[:, None] * tang
        return v_des, dist, u, tang, face_err, v_rel, yaw, ds

    def advance(self, dt):
        self.phase = (self.phase + dt / GAIT_T) % 1.0

    def moving(self, v_des):
        return (v_des.norm(dim=1) > 0.15).float()

    def clock(self, v_des):
        """gait clock (sin, cos) while a move is commanded, zeros when holding still"""
        a = 2 * math.pi * self.phase
        mv = self.moving(v_des)
        return torch.stack([torch.sin(a) * mv, torch.cos(a) * mv], 1)

    def obs(self, env):
        v_des, _, _, _, face_err, _, yaw, _ = self.desired(env)
        c, s = torch.cos(yaw), torch.sin(yaw)
        bx = c * v_des[:, 0] + s * v_des[:, 1]
        by = -s * v_des[:, 0] + c * v_des[:, 1]
        return torch.stack([0.5 * bx, 0.5 * by, torch.sin(face_err), torch.cos(face_err)], 1), self.clock(v_des)


def write_cmd(env, fw: Footwork, hist, priv, done=None):
    """Overwrite the walk-command slice with the footwork command (all frames of restarted rows)."""
    c, k = fw.obs(env)
    hist[:, -1, CMD] = c
    hist[:, -1, CLK] = k
    if done is not None and done.any():
        hist[done, :, CMD] = c[done, None]
        hist[done, :, CLK] = k[done, None]
    env.hist[:, :, CMD] = hist[:, :, CMD]
    env.hist[:, :, CLK] = hist[:, :, CLK]
    priv[:, CMD] = c
    priv[:, CLK] = k
    return hist, priv


def hand_override(act):
    """Right hand stays commanded closed on the sword (contact-only grip); left hand open."""
    a = act.clone()
    a[:, HAND_R] = 1.0
    a[:, HAND_L] = -1.0
    return a


class SwordReward:
    """Stage-A footwork/balance reward (+ stage-B cut terms when stage == 'B'). Added on top of the System-1 adapter's
    safety terms (raw-rate / saturation, body contact, low root, tilt, slip, torque, fall, hand force)."""

    def __init__(self, env, fw: Footwork, stage="A", w=None):
        self.e, self.fw, self.stage = env, fw, stage
        self.w = dict(vel=5.0, gait=1.5, double=0.5, face=1.0, alive=1.5, dist=0.5, arm=0.6, air=1.5, tilt=4.0, angvel=0.05, drop=10.0,
                      cut_tip=1.0, cut_hit=8.0, waist_lead=0.5, wrist=1.0, cut_reach=0.5, guard_return=0.3)
        self.w.update(w or {})
        dev = env.dev
        self.guard = env.sw_arm_a.clone()
        self.prev_tip = torch.zeros(env.n, 3, device=dev)
        self.prev_hits = torch.zeros(env.n, dtype=torch.long, device=dev)
        self.terms = {}
        self.acc = {}
        # per-step measurements other code reads (eval)
        self.last = {}

    def __call__(self, e, c):
        w, fw, dt = self.w, self.fw, c["dt"]
        sw = (c["task"] == RE.T_SWORD).float()
        v_des, dist, u, tang, face_err, v_rel, yaw, ds = fw.desired(e)
        err = (v_rel - v_des).norm(dim=1)
        sig = 0.25 + 0.15 * v_des.norm(dim=1)
        r_vel = torch.exp(-(err / sig).square())
        r_face = torch.exp(-(face_err / 0.3).square())
        r_alive = c["upright"].clamp(min=0)
        r_dist = torch.exp(-((dist - ds) / 0.25).square())
        body = e.filter.body
        arm_err = (body[:, 22:29] - self.guard[22:29]).square().mean(1)
        cutting = fw.mode == CUT
        r_arm = torch.exp(-arm_err / 0.5) * (~cutting).float()
        # feet: reward steps (air time at touchdown) while a move is commanded; penalise foot travel when holding
        foot = e.site[:, e.feet]
        down = (foot[..., 2] - e.site_z0) < CONTACT_HEIGHT
        fw.air = torch.where(fw.fresh[:, None], torch.zeros_like(fw.air), fw.air)
        touch = down & ~fw.was_down
        moving = (v_des.norm(dim=1) > 0.15).float()
        r_air = ((fw.air - 0.15).clamp(max=0.2) * touch.float()).sum(1) * moving
        ang = 2 * math.pi * fw.phase
        want_down = torch.stack([torch.sin(ang) >= 0, torch.sin(ang) < 0], 1)  # left stance first half, right second
        r_gait = (down == want_down).float().mean(1) * moving
        r_double = down.all(1).float() * (1 - moving)  # holding still: both feet planted
        fw.air = torch.where(down, torch.zeros_like(fw.air), fw.air + dt)
        fw.was_down = down
        tilt_deg = c["tilt"] * (180 / math.pi)
        p_tilt = ((tilt_deg - 8.0).clamp(min=0) / 10.0).square()
        av = e.qvel[:, 3:5].square().sum(1)
        p_drop = (~c["sword_held"]).float()
        r = dt * (w["vel"] * r_vel + w["gait"] * r_gait + w["double"] * r_double + w["face"] * r_face + w["alive"] * r_alive + w["dist"] * r_dist + w["arm"] * r_arm
                  - w["tilt"] * p_tilt - w["angvel"] * av - w["drop"] * p_drop) + w["air"] * r_air

        # stage B: decisive kinetic-chain cuts
        tip = e.site[:, e.s_sword_tip]
        torso = e.xpos[:, e.torso]
        rt = tip - torso
        fresh = fw.fresh
        tip_v = torch.where(fresh[:, None], torch.zeros_like(rt), (rt - self.prev_tip) / dt)
        self.prev_tip = rt.clone()
        tip_s = tip_v.norm(dim=1)
        jv = e.qvel[:, e.vadr]
        wrist = jv[:, R_WRIST].abs().sum(1)
        chain = jv[:, R_CHAIN].abs().sum(1)
        wshare = wrist / (wrist + chain + 1e-3)
        new_hit = e.hits > self.prev_hits
        self.prev_hits = e.hits.clone()
        if self.stage == "B":
            dmy = e.mocap_pos[:, e.dummy_mocap] + torch.tensor([0.0, 0.0, 1.0], device=e.dev)
            near = ((tip - dmy).norm(dim=1) < 0.6).float()
            chain_ok = (wshare < 0.35).float()
            waist_lead = (jv[:, WAIST_YAW].abs() > 0.5 * jv[:, R_SH_PITCH].abs().clamp(max=4.0)).float() * (jv[:, WAIST_YAW].abs() > 1.0).float()
            cut = cutting.float()
            r = r + dt * cut * (w["cut_tip"] * (tip_s / 4.0).clamp(max=1.0) * near * chain_ok
                                + w["waist_lead"] * waist_lead * near
                                + w["cut_reach"] * torch.exp(-((tip - dmy).norm(dim=1) / 0.3).square()))
            r = r - dt * w["wrist"] * (tip_s > 2.0).float() * (wshare > 0.4).float() * (tip_s / 4.0).clamp(max=2.0)
            r = r + w["cut_hit"] * new_hit.float() * chain_ok * (tip_s / 3.0).clamp(max=1.5) * (c["tilt"] < math.radians(20)).float()
        # measurements for eval / logs (pre-reset)
        self.last = dict(v_rel=v_rel, v_des=v_des, tang=tang, u=u, dist=dist, face_err=face_err, tip_s=tip_s, wshare=wshare,
                         new_hit=new_hit, r_vel=r_vel, waist_v=jv[:, WAIST_YAW], sh_v=jv[:, R_SH_PITCH],
                         tilt=c["tilt"], held=c["sword_held"], slip=c["foot_slip"], act_rate=c.get("act_rate", torch.zeros_like(dist)),
                         fell=c["fell"], success=c["success"])
        return r * sw


def teacher_command(env, fw: Footwork, stage="B", strafe_v=1.2, phase_s=1.5):
    """Deterministic footwork command from env state only (episode step counter + the dummy's circling direction):
    strafe (in the dummy's direction of travel) -> lunge (stage A) / cut (stage B) -> disengage, phase_s each, repeat.
    Gait clock phase = steps * dt / GAIT_T."""
    k = (env.steps // int(phase_s / env.dt)) % 3
    second = LUNGE if stage == "A" else CUT
    fw.mode = torch.where(k == 0, STRAFE, torch.where(k == 1, second, DISENGAGE)).long()
    fw.v = torch.full((env.n,), float(strafe_v), device=env.dev)
    fw.dir = torch.where(env.opp_dir >= 0, 1.0, -1.0)
    fw.phase = (env.steps.float() * env.dt / GAIT_T) % 1.0


def student_obs(env, hist, stage="B", strafe_v=1.2, fw: Footwork | None = None):
    """Write the teacher's footwork command + gait clock into an obs history (n, H, 196) for sword rows (other rows
    untouched). Frame j of the history gets the clock of step (steps - (H-1-j)); the command is the current one.
    The sword teacher builds its own input with exactly this function, so student and teacher see the same values."""
    fw = fw or Footwork(env.n, env.dev)
    teacher_command(env, fw, stage, strafe_v)
    c, _ = fw.obs(env)
    v_des = fw.desired(env)[0]
    mv = fw.moving(v_des)
    H = hist.shape[1]
    sw = (env.task == RE.T_SWORD)[:, None]
    out = hist.clone()
    for j in range(H):
        st = (env.steps - (H - 1 - j)).clamp(min=0).float()
        a = 2 * math.pi * ((st * env.dt / GAIT_T) % 1.0)
        clk = torch.stack([torch.sin(a) * mv, torch.cos(a) * mv], 1)
        out[:, j, CMD] = torch.where(sw, c, hist[:, j, CMD])
        out[:, j, CLK] = torch.where(sw, clk, hist[:, j, CLK])
    return out


class SwordTeacher:
    """Deterministic sword policy for DAgger. Its footwork command and gait clock are deterministic functions of the
    env state (`teacher_command`), written into the obs with `student_obs`; acts only through the 41-dim action
    (right hand commanded closed, left open). Rows whose task is not sword get zeros. Never writes env state and never
    draws from env.gen."""

    def __init__(self, env, ckpt, device=None, stage="B", strafe_v=1.2):
        from .system1 import load_system1
        self.e = env
        self.dev = device or env.dev
        self.ac, self.ck = load_system1(ckpt, self.dev)
        self.state = self.ac.init_state(env.n, self.dev)
        self.fw = Footwork(env.n, env.dev)
        self.stage, self.strafe_v = stage, strafe_v
        self.task = torch.full((env.n,), RE.T_SWORD, dtype=torch.long, device=env.dev)

    def reset(self, mask):
        self.state[mask.to(self.dev)] = 0.0

    def valid(self, env):
        grasp = env.site[:, env.grasp_site[1]]
        return (env.site[:, env.s_sword_grip] - grasp).norm(dim=1) < 0.07

    @torch.no_grad()
    def act(self, env):
        obs = student_obs(env, env.hist, self.stage, self.strafe_v, self.fw)
        d, self.state = self.ac.dist(obs, self.state, self.task)
        a = hand_override(d.mean)
        return torch.where((env.task == RE.T_SWORD)[:, None], a, torch.zeros_like(a))


def make_sword_teacher(env, ckpt, **kw):
    return SwordTeacher(env, ckpt, **kw)


# ================================================================================================ clip tracking
# DeepMimic-style tracking of the Phase-1 sword footwork clips (time-stretched to fit the safety filter), with
# reference-state init along the clip and a residual on the reference joint targets. The reference's velocity /
# heading / gait phase / progress are an explicit command in the obs (no hidden timer):
#   obs[134:138] = ref root ground velocity in body frame x0.5 s, sin/cos(ref yaw - yaw)
#   obs[180:182] = sin/cos of the gait phase (2 pi t / cycle), obs[182] = clip progress 0..1
LEGS_WAIST = list(range(15))
R_ARM = list(range(22, 29))
PROG = 182
MOTION = "/mnt/win/gameborn_runs/opus55/motion"
TRACK_LEVELS = ([10], [10, 6, 7], [10, 6, 7, 2, 3], [10, 6, 7, 2, 3, 0, 1], list(range(11)))  # idle, shuffles, 0.6, 0.8, all
TRACK_CLIPS = (  # (clip, time stretch, sampling weight): stretches that fit the windowed filter (feasibility_window.txt)
    ("clips_v2/sword_strafe_right_1p2", 1.5, 2.0), ("clips_v2/sword_strafe_left_1p2", 1.5, 2.0),     # 0.80 m/s cruise
    ("clips_v2/sword_strafe_right_1p2", 2.0, 1.0), ("clips_v2/sword_strafe_left_1p2", 2.0, 1.0),     # 0.60 m/s
    ("clips_v2/sword_strafe_right_1p2", 1.25, 1.0), ("clips_v2/sword_strafe_left_1p2", 1.25, 1.0),   # 0.96 m/s
    ("clips_v2/sword_shuffle_left", 1.0, 0.7), ("clips_v2/sword_shuffle_right", 1.0, 0.7),
    ("clips/sword_lunge_diag_back", 1.0, 0.5), ("clips/sword_lunge_horiz", 1.0, 0.5),
    ("clips/sword_guard_idle", 1.0, 0.6),
)


def _qmul(a, b):
    return RE.quat_mul(a, b)


def _qconj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


class ClipBank:
    def __init__(self, env, clips=TRACK_CLIPS):
        import json as _json
        import numpy as np
        dev, f = env.dev, dict(device=env.dev, dtype=torch.float32)
        self.names, data = [], []
        guard_q = env.sw_arm_q.cpu().numpy()
        for rel, k, wgt in clips:
            z = np.load(f"{MOTION}/{rel}.npz", allow_pickle=True)
            meta = _json.load(open(f"{MOTION}/{rel}.json"))
            F = len(z["q"])
            t = np.arange(0, F - 1 + 1e-9, 1.0 / k)
            i0 = np.floor(t).astype(int).clip(0, F - 1)
            i1 = np.minimum(i0 + 1, F - 1)
            w = (t - i0)[:, None]
            lerp = lambda x: x[i0] * (1 - w) + x[i1] * w
            q = lerp(z["q"])
            q[:, R_ARM] = guard_q[R_ARM]  # the sword arm holds the env's settled guard (the sword is seated for it)
            rq = lerp(z["root_quat"])
            rq /= np.linalg.norm(rq, axis=1, keepdims=True)
            per = [p.get("cruise_step_period") for p in meta.get("phases", []) if p.get("cruise_step_period")]
            cyc = 2 * per[0] * k if per else 0.8
            spd = [p.get("speed") for p in meta.get("phases", []) if p.get("speed")]
            data.append(dict(q=q, qd=lerp(z["qd"]) / k, root=lerp(z["root_pos"]), quat=rq, rv6=lerp(z["root_qvel6"]) / k,
                             cyc=cyc, w=wgt, speed=(spd[0] / k if spd else 0.0)))
            data[-1]["qd"][:, R_ARM] = 0.0
            self.names.append(f"{rel.split('/')[-1]}_x{k:g}")
        Fm = max(len(d["q"]) for d in data)
        self.F = torch.tensor([len(d["q"]) for d in data], device=dev)

        def stack(key):
            out = []
            for d in data:
                x = torch.tensor(np.asarray(d[key], dtype=np.float32), **f)
                pad = x[-1:].expand(Fm - len(x), *x.shape[1:])
                out.append(torch.cat([x, pad], 0))
            return torch.stack(out)
        self.q, self.qd, self.root, self.quat, self.rv6 = (stack(k) for k in ("q", "qd", "root", "quat", "rv6"))
        self.a = (self.q - env.default_q) / env.scale  # reference targets in action units
        self.cyc = torch.tensor([d["cyc"] for d in data], **f)
        self.speed = torch.tensor([d["speed"] for d in data], **f)
        self.w = torch.tensor([d["w"] for d in data], **f)
        self.n_clips = len(data)


class Tracker:
    """Per-env clip/frame state, RSI, command obs, tracking reward and the reference (residual base) action."""

    def __init__(self, env, bank: ClipBank, rsi=True, seed=0, w=None):
        self.e, self.b, self.rsi = env, bank, rsi
        n, dev = env.n, env.dev
        self.gen = torch.Generator(device=dev).manual_seed(seed + 99)
        self.clip = torch.zeros(n, dtype=torch.long, device=dev)
        self.f0 = torch.zeros(n, dtype=torch.long, device=dev)
        self.fixed_clip = None  # eval: one clip for all envs, start frame 0
        self.jitter = 0.03
        self.w = dict(q=3.0, root=1.5, vel=1.0, yaw=0.5, arm=0.5, alive=1.0, drop=10.0)
        self.w.update(w or {})
        self.last = {}
        # gravity / stance feed-forward on the reference targets: target += qfrc_bias / kp (action units: / action_scale)
        import warp as _wp
        self.ff = True
        self.ff_max = 1.5
        self.kp = torch.tensor(env.robot.robot.kp, device=dev, dtype=torch.float32)
        self.bias = _wp.to_torch(env.sim.d.qfrc_bias)
        self.level_mask = torch.ones(bank.n_clips, device=dev)
        # sword pose relative to the right palm body, from the env's settled reset state
        m = env.robot.model
        self.palm = int(m.site_bodyid[int(env.grasp_site[1])])
        self.sa = env.item_qadr[env.I["sword"]]
        self.sv = env.item_vadr[env.I["sword"]]
        env.reset_all()
        env._kinematics()
        pp, pq = env.xpos[0, self.palm], env.xquat[0, self.palm]
        sp, sq = env.qpos[0, self.sa:self.sa + 3], env.qpos[0, self.sa + 3:self.sa + 7]
        self.rel_p = RE.quat_rotate(_qconj(pq)[None], (sp - pp)[None])[0].clone()
        self.rel_q = _qmul(_qconj(pq)[None], sq[None])[0].clone()
        orig = env._reset

        def _reset(ids):
            orig(ids)
            self.after_reset(ids)
        env._reset = _reset

    def frame(self):
        return torch.minimum(self.f0 + self.e.steps, self.b.F[self.clip] - 1)

    def after_reset(self, ids):
        e, b = self.e, self.b
        k = len(ids)
        if k == 0:
            return
        if self.fixed_clip is not None:
            c = torch.full((k,), self.fixed_clip, dtype=torch.long, device=e.dev)
            f0 = torch.zeros(k, dtype=torch.long, device=e.dev)
        else:
            c = torch.multinomial(b.w * self.level_mask, k, replacement=True, generator=self.gen)
            hi = (b.F[c] - 60).clamp(min=1).float()
            f0 = (torch.rand(k, device=e.dev, generator=self.gen) * hi).long() if self.rsi else torch.zeros_like(c)
        self.clip[ids], self.f0[ids] = c, f0
        # reference state init: root, joints, joint and root velocities; the sword re-seated in the right palm
        q = e.qpos[ids].clone()
        q[:, 0:3] = b.root[c, f0]
        q[:, 0:2] += self.jitter * (2 * torch.rand(k, 2, device=e.dev, generator=self.gen) - 1)
        q[:, 3:7] = b.quat[c, f0]
        q[:, e.qadr] = b.q[c, f0]
        e.qpos[ids] = q
        v = e.qvel[ids].clone()
        v[:, 0:6] = b.rv6[c, f0]
        v[:, e.vadr] = b.qd[c, f0]
        e.qpos[ids, 2] += 0.0
        e.qvel[ids] = v
        # dummy: static at its home (where the clips' opponent stands)
        e.opp_ang[ids] = 0.0
        e.mocap_pos[ids, e.dummy_mocap, :2] = e.dummy_home[:2]
        e._kinematics()
        pp, pq = e.xpos[ids, self.palm], e.xquat[ids, self.palm]
        e.qpos[ids, self.sa:self.sa + 3] = pp + RE.quat_rotate(pq, self.rel_p.expand(k, 3))
        e.qpos[ids, self.sa + 3:self.sa + 7] = _qmul(pq, self.rel_q.expand(k, 4))
        e.qvel[ids, self.sv:self.sv + 3] = v[:, 0:3]
        e.qvel[ids, self.sv + 3:self.sv + 6] = 0.0
        a = b.a[c, f0]
        e.filter.body[ids] = a
        e.a1[ids], e.a2[ids] = a, a
        ctl = e.ctrl[ids].clone()
        ctl[:, :RE.NB] = torch.clamp(e.default_q + e.scale * a, e.lo, e.hi)
        e.ctrl[ids] = ctl
        e.prev_ctrl[ids] = ctl
        e.foot_xy[ids] = e.site[ids][:, e.feet, :2]

    def ref_action(self):
        """reference body targets for the next step (residual base), action units"""
        fr = torch.minimum(self.frame() + 1, self.b.F[self.clip] - 1)
        a = self.b.a[self.clip, fr]
        if self.ff:
            e = self.e
            a = a + (self.bias[:, e.vadr] / (self.kp * e.scale)).clamp(-self.ff_max, self.ff_max)
        return a

    def command(self, env=None, clip=None, frame=None):
        e, b = self.e, self.b
        c = self.clip if clip is None else clip
        fr = self.frame() if frame is None else frame
        yaw = yaw_of(e.qpos[:, 3:7])
        rv = b.rv6[c, fr, 0:2]
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        bx, by = cs * rv[:, 0] + sn * rv[:, 1], -sn * rv[:, 0] + cs * rv[:, 1]
        ryaw = yaw_of(b.quat[c, fr])
        err = wrap(ryaw - yaw)
        ph = 2 * math.pi * (fr.float() * e.dt / b.cyc[c])
        prog = fr.float() / (b.F[c] - 1).float()
        return torch.stack([0.5 * bx, 0.5 * by, torch.sin(err), torch.cos(err)], 1), torch.stack([torch.sin(ph), torch.cos(ph)], 1), prog

    def write(self, hist, priv, done=None):
        cmd, clk, prog = self.command()
        for buf, frames in ((hist, True), (priv, False)):
            if frames:
                buf[:, -1, CMD], buf[:, -1, CLK], buf[:, -1, PROG] = cmd, clk, prog
                if done is not None and done.any():
                    buf[done, :, CMD], buf[done, :, CLK], buf[done, :, PROG] = cmd[done, None], clk[done, None], prog[done, None]
            else:
                buf[:, CMD], buf[:, CLK], buf[:, PROG] = cmd, clk, prog
        self.e.hist[:, :, CMD], self.e.hist[:, :, CLK], self.e.hist[:, :, PROG] = hist[:, :, CMD], hist[:, :, CLK], hist[:, :, PROG]
        return hist, priv

    def __call__(self, e, c):
        b, w, dt = self.b, self.w, c["dt"]
        fr = self.frame()
        cl = self.clip
        jq = e.qpos[:, e.qadr]
        qerr = (jq[:, LEGS_WAIST] - b.q[cl, fr][:, LEGS_WAIST]).square().mean(1)
        aerr = (jq[:, R_ARM] - b.q[cl, fr][:, R_ARM]).square().mean(1)
        perr = (e.qpos[:, 0:2] - b.root[cl, fr, 0:2]).square().sum(1)
        verr = (e.qvel[:, 0:2] - b.rv6[cl, fr, 0:2]).square().sum(1)
        yerr = wrap(yaw_of(e.qpos[:, 3:7]) - yaw_of(b.quat[cl, fr]))
        r = dt * (w["q"] * torch.exp(-qerr / 0.03) + w["root"] * torch.exp(-perr / 0.05) + w["vel"] * torch.exp(-verr / 0.1)
                  + w["yaw"] * torch.exp(-yerr.square() / 0.1) + w["arm"] * torch.exp(-aerr / 0.05)
                  + w["alive"] * c["upright"].clamp(min=0) - w["drop"] * (~c["sword_held"]).float())
        root = e.qpos[:, :2]
        dmy = e.mocap_pos[:, e.dummy_mocap, :2]
        u = dmy - root
        u = u / u.norm(dim=1, keepdim=True).clamp(min=1e-3)
        tang = torch.stack([-u[:, 1], u[:, 0]], 1)
        self.last = dict(qerr=qerr.sqrt(), perr=perr.sqrt(), v=e.qvel[:, 0:2].norm(dim=1), vt=(e.qvel[:, 0:2] * tang).sum(1).abs(),
                         vref=b.rv6[cl, fr, 0:2].norm(dim=1), tilt=c["tilt"], held=c["sword_held"], slip=c["foot_slip"],
                         act_rate=c.get("act_rate", torch.zeros_like(qerr)), fell=c["fell"], frame=fr, yerr=yerr.abs())
        return r


def residual_action(ref_a, head):
    """policy head = residual on the reference body targets; hands overridden (right closed, left open)"""
    a = head.clone()
    a[:, :RE.NB] = ref_a + head[:, :RE.NB]
    return hand_override(a)


# ================================================================================================ stage B on the WBC
def make_sword_fsm(env, wbc_path=None, variant="full", reach=(0.70, 1.25), face_tol=0.45):
    """Scripted stage-B swordsman on the Experts' WBC (legs + waist roll/pitch from gameborn.wbc.WBC). It faces the
    dummy with waist yaw plus WBC turning commands, holds the guard and, when the dummy is in range and in front,
    alternates a wind-up and a full-body cut (waist yaw leads: wind waist +0.6 rad / cut -0.5 rad, shoulder + elbow
    follow, wrists fixed: zero wrist flick). Privileged env state only; acts only through the 41-dim action.
    Same API as the experts teacher: .reset(mask), .act(env) -> (n, 41)."""
    import os as _os
    _os.environ.setdefault("GAMEBORN_WBC_KIND", "wbc")
    _os.environ["GAMEBORN_CHOP"] = variant
    from . import experts as X

    class SwordFSM(X.Teacher):
        def __init__(self, e):
            super().__init__(e, tasks=("sword",), wbc_path=wbc_path)
            self.reach, self.face_tol = reach, face_tol
            self.wy = self.J.index("waist_yaw_joint")
            self.wy_up = 0  # waist yaw is UPPER[0]

        def plan_sword(self):
            e = self.env
            n = e.n
            p, yaw = self.root()
            dmy = e.mocap_pos[:, e.dummy_mocap, :2]
            d = dmy - p[:, :2]
            dist = d.norm(dim=1)
            face = torch.atan2(d[:, 1], d[:, 0])
            # turn the body toward the dummy (WBC yaw command); stay on the spot
            cmd, _, yerr = self.goto(p[:, :2], face, vmax=0.0, tol=1.0)
            cmd[:, :2] = 0.0
            # the remaining facing error goes to the waist (in action units), within +-0.8 rad
            off = (yerr.clamp(-0.8, 0.8) / self.sc[self.wy])
            in_range = (dist > self.reach[0]) & (dist < self.reach[1]) & (yerr.abs() < self.face_tol)
            cur = e.filter.body[:, self.up_idx]
            seg = self.P_cut - self.P_wind
            prog = ((cur - self.P_wind) * seg).sum(1) / seg.square().sum()
            self.swing_to_cut = torch.where(prog < 0.08, torch.ones_like(self.swing_to_cut),
                                            torch.where(prog > 0.92, torch.zeros_like(self.swing_to_cut), self.swing_to_cut))
            tgt = torch.where(self.swing_to_cut[:, None], self.P_cut, self.P_wind)
            swinging = (cur - self.P_guard).abs().amax(1) > 0.3
            go = in_range | (swinging & (dist < self.reach[1] + 0.2))
            up = torch.where(go[:, None], tgt, self.P_guard.expand(n, -1)).clone()
            up[:, self.wy_up] = up[:, self.wy_up] + off
            hand = -torch.ones(n, 12, device=self.dev)
            hand[:, 6:] = 1.0
            rate = torch.where(go & self.swing_to_cut, torch.full((n,), float(_os.environ.get("SWORD_CUT_RATE", 0.3)), device=self.dev), torch.full((n,), 0.12, device=self.dev))
            self.last_go, self.last_dist, self.last_yerr, self.last_up = go, dist, yerr, up
            return cmd, up, hand, rate

        @torch.no_grad()
        def act(self, env=None, res=None):
            """res (n, 16): learned residual on the FSM's upper-body target (15, x0.5 action units) and turn rate (x0.4)"""
            e = self.env
            cmd, up, hand, rate = self.plan_sword()
            if res is not None:
                up = up + 0.5 * res[:, :15]
                cmd = cmd.clone()
                cmd[:, 2] = cmd[:, 2] + 0.4 * res[:, 15]
                rate = torch.full_like(rate, float(_os.environ.get("SWORD_CUT_RATE", 0.3)))
            cur = e.filter.body[:, self.up_idx]
            a_ = float(e.safety_cfg.alpha)
            step = (up - cur).clamp(-rate[:, None] / a_, rate[:, None] / a_)
            if self.kind == "walker":
                yaw = yaw_of(e.qpos[:, 3:7])
                c, s_ = torch.cos(yaw), torch.sin(yaw)
                vel_w = torch.stack([c * cmd[:, 0] - s_ * cmd[:, 1], s_ * cmd[:, 0] + c * cmd[:, 1]], 1)
                return self.wbc.act(vel_w, self._face, cur + step, hand)
            return self.wbc.act(cmd, cur + step, hand)

    return SwordFSM(env)


# ================================================================================================ stage B v2 (walker WBC)
FSM2_POSES = dict(
    guard=dict(right_shoulder_pitch_joint=-0.8, right_shoulder_roll_joint=-0.15, right_elbow_joint=0.9, right_wrist_roll_joint=0.3),
    wind=dict(waist_yaw_joint=-0.5, right_shoulder_pitch_joint=-0.9, right_shoulder_roll_joint=-0.6, right_elbow_joint=0.7),
    cut=dict(waist_yaw_joint=0.5, right_shoulder_pitch_joint=-0.7, right_shoulder_roll_joint=0.1, right_elbow_joint=0.4),
)


def make_sword_fsm2(env, walker_path=None, poses=None, reach=(0.75, 1.15), lead_s=0.3, face_tol=0.35,
                    rates=(0.12, 0.15, 0.35, 0.15), ff=True, cut=True, face_gain=None, strafe_v=0.0, d_star=None,
                    vr_max=0.6, vmin=0.0, tune=None):
    """Stage-B swordsman v2 on the Experts' in-filter walker WBC (WalkerWBC, facing command toward the dummy: turns in
    place). Raised guard (blade up in front, hand at chest height, elbow bent) with gravity feed-forward
    qfrc_bias / (kp * action_scale) on both arms so it does not sag. Anticipation: the wind-up starts when the dummy's
    position predicted lead_s ahead is in range and in front. Cut cycle guard -> wind -> cut -> recover -> guard (still);
    the next wind-up starts only from a settled guard, so balance gets the rate budget back between cuts.
    Memory: the cut-cycle mode (reset on done; advances only on reaching poses, so it re-derives from the applied pose)
    and the previous dummy position (one-step velocity estimate). Acts only through the 41-dim action.
    Same API: .reset(mask), .act(env, res=None) -> (n, 41)."""
    import json as _json
    import os as _os
    import warp as _wp
    _tune = dict(tune or {})

    def _cfg(k, d=None):  # env var > tune dict > argument default
        return _os.environ.get(k, _tune.get(k, d))
    _os.environ["GAMEBORN_WBC_KIND"] = "walker"
    from . import experts as X
    lead_s = float(_cfg("SWORD_LEAD", lead_s))
    face_tol = float(_cfg("SWORD_FACE_TOL", face_tol))
    P = dict(FSM2_POSES)
    if poses is None and _cfg("SWORD_POSES"):
        poses = _json.loads(_cfg("SWORD_POSES"))
    P.update(poses or {})

    class SwordFSM2(X.Teacher):
        def __init__(self, e):
            super().__init__(e, tasks=("sword",), wbc_path=walker_path)
            n, dev = e.n, e.dev
            self.G = self.pose(P["guard"], self.P_guard)
            self.Wd = self.pose(P["wind"], self.G)
            self.C = self.pose(P["cut"], self.G)
            self.mode = torch.zeros(n, dtype=torch.long, device=dev)
            self.prev_dmy = e.mocap_pos[:, e.dummy_mocap, :2].clone()
            self.ff_prev = torch.zeros(n, len(self.up_idx), device=dev)
            self.kp = torch.tensor(e.robot.robot.kp, device=dev, dtype=torch.float32)
            self.bias = _wp.to_torch(e.sim.d.qfrc_bias)
            self.arm_mask = torch.zeros(len(self.up_idx), device=dev)
            self.arm_mask[1:] = 1.0  # arms (UPPER[0] is waist yaw)
            self.swing_to_cut = torch.zeros(n, dtype=torch.bool, device=dev)
            self.last_go = torch.zeros(n, dtype=torch.bool, device=dev)
            self.last_dist = torch.ones(n, device=dev)
            self.last_yerr = torch.zeros(n, device=dev)
            self._waist_off = torch.zeros(n, device=dev)
            self.dwell = torch.zeros(n, device=dev)        # seconds spent settled in guard since the last cut
            self.face_hold = torch.zeros(n, device=dev)    # facing command frozen during wind/cut (SWORD_CUT_FREEZE)

        def reset(self, mask):
            super().reset(mask)
            self.mode[mask] = 0
            self.dwell[mask] = 0.0
            self.ff_prev[mask] = 0.0
            self.prev_dmy[mask] = self.env.mocap_pos[mask, self.env.dummy_mocap, :2]

        def plan_sword(self):
            e = self.env
            n = e.n
            p, yaw = self.root()
            dmy = e.mocap_pos[:, e.dummy_mocap, :2]
            vd = (dmy - self.prev_dmy) / e.dt
            self.prev_dmy = dmy.clone()
            pred = dmy + vd * lead_s
            d, dp = dmy - p[:, :2], pred - p[:, :2]
            dist, distp = d.norm(dim=1), dp.norm(dim=1)
            face = torch.atan2(dp[:, 1], dp[:, 0])  # face where the dummy will be
            yerr = X.wrap(face - yaw)
            # the walker under-turns toward a facing target: over-command the heading (gain) so it keeps up with the dummy
            g_ = float(face_gain if face_gain is not None else _cfg("SWORD_FACE_GAIN", 1.0))
            fcl = float(_cfg("SWORD_FACE_CLAMP", 1.5))
            db = float(_cfg("SWORD_FACE_DB", 0.0))
            # deadband: inside it command the true bearing (no over-command) so the walker settles instead of hunting
            gg = torch.where(yerr.abs() < db, torch.ones_like(yerr), torch.full_like(yerr, g_))
            self._face = yaw + (gg * yerr).clamp(-fcl, fcl)
            if _cfg("SWORD_CUT_FREEZE"):  # wind/cut: hold the heading taken at the wind-up start (no turning mid-cut)
                swing = (self.mode == 1) | (self.mode == 2)
                self._face = torch.where(swing, self.face_hold, self._face)
                self.face_hold = torch.where(swing, self.face_hold, yaw + yerr)
            self._waist_off = (float(_cfg("SWORD_WAIST_ASSIST", 0.0)) * yerr).clamp(-0.6, 0.6)
            ready = (distp > reach[0]) & (distp < reach[1]) & (yerr.abs() < face_tol)
            # settled: low base speed and yaw rate, and a minimum stillness (dwell) in guard since the last cut
            sv, sw = float(_cfg("SWORD_SETTLE_V", 1e9)), float(_cfg("SWORD_SETTLE_W", 1e9))
            settled = (e.qvel[:, :2].norm(dim=1) < sv) & (e.qvel[:, 5].abs() < sw)
            ready = ready & settled & (self.dwell >= float(_cfg("SWORD_DWELL", 0.0)))
            if _cfg("SWORD_NOCUT") or not cut:
                ready = torch.zeros_like(ready)
            cur = e.filter.body[:, self.up_idx] - self.ff_prev
            near = lambda T: (cur - T).abs().amax(1) < 0.12
            m = self.mode
            m = torch.where((m == 0) & near(self.G) & ready, 1, m)
            lunge = _cfg("SWORD_LUNGE")
            close = dist < float(_cfg("SWORD_CUT_DIST", 0.92))
            m = torch.where((m == 1) & near(self.Wd) & (close if lunge else torch.ones_like(close)), 2, m)
            m = torch.where((m == 2) & (near(self.C) | e.dmy_touching), 3, m)  # a cut ends at its pose or on blade contact
            m = torch.where((m == 3) & near(self.G), 0, m)
            self.dwell = torch.where((m == 0) & near(self.G), self.dwell + e.dt, torch.zeros_like(self.dwell))
            self.mode = m
            tgt = torch.stack([self.G, self.Wd, self.C, self.G])[m].clone()
            tgt[:, 0] = tgt[:, 0] + self._waist_off / e.scale[self.up_idx[0]]
            rr = [float(x) for x in _cfg("SWORD_RATES").split(",")] if _cfg("SWORD_RATES") else rates
            rt = torch.tensor(rr, device=self.dev)[m]
            self.swing_to_cut = m == 2
            self.last_go, self.last_dist, self.last_yerr = m > 0, dist, yerr
            cmd = torch.zeros(n, 4, device=self.dev)
            if d_star is not None or strafe_v > 0:
                # footwork (world-frame velocity for the walker): radial hold at d_star + tangential strafe in the dummy's
                # direction of travel (env.opp_dir), always facing the dummy (the facing command above)
                u = d / dist.clamp(min=1e-3)[:, None]
                tang = torch.stack([-u[:, 1], u[:, 0]], 1)
                ds = float(_cfg("SWORD_DSTAR", d_star if d_star is not None else 1.0))
                if _cfg("SWORD_LUNGE"):  # guard / recover out at ds, wind-up + cut lunge in to the cut distance
                    dl = float(_cfg("SWORD_LUNGE_D", 0.80))
                    ds = torch.where((self.mode == 1) | (self.mode == 2), torch.full_like(dist, dl), torch.full_like(dist, ds))
                vt = float(_cfg("SWORD_STRAFE_V", strafe_v))
                vrm = float(_cfg("SWORD_VR_MAX", vr_max))
                vr = (float(_cfg("SWORD_VR_GAIN", 2.0)) * (dist - ds)).clamp(-vrm, vrm)
                sgn = torch.where(e.opp_dir >= 0, 1.0, -1.0)
                v = vr[:, None] * u + (vt * sgn)[:, None] * tang
                sp = v.norm(dim=1, keepdim=True)
                v = torch.where((sp > 0.05) & (sp < vmin), v / sp.clamp(min=1e-6) * vmin, v)
                cmd[:, :2] = v
            self.last_v_cmd = cmd[:, :2]
            return cmd, tgt, rt

        @torch.no_grad()
        def act(self, env=None, res=None):
            e = self.env
            cmd, tgt, rate = self.plan_sword()
            if res is not None:
                tgt = tgt + 0.5 * res[:, :len(self.up_idx)]
            cur = e.filter.body[:, self.up_idx] - self.ff_prev
            a_ = float(e.safety_cfg.alpha)
            step = (tgt - cur).clamp(-rate[:, None] / a_, rate[:, None] / a_)
            ffv = torch.zeros_like(cur)
            if ff and not _cfg("SWORD_NOFF"):
                vi = e.vadr[self.up_idx]
                ffv = (self.bias[:, vi] / (self.kp[self.up_idx] * e.scale[self.up_idx])).clamp(-1.0, 1.0) * self.arm_mask
            self.ff_prev = ffv
            hand = -torch.ones(e.n, 12, device=self.dev)
            hand[:, 6:] = 1.0
            return self.wbc.act(cmd[:, :2], self._face, cur + step + ffv, hand)

    return SwordFSM2(env)


def make_sword_guard_teacher(env, walker_path=None):
    """The sword teacher frozen at 16:10 (stage B did not reach its gate): hold the raised guard (blade up in front,
    gravity feed-forward on the arms, right hand closed) and keep facing the dummy through the in-filter walker WBC.
    It makes no cuts. Deterministic and env-state driven; acts only through the 41-dim action; .reset(mask), .act(env)."""
    return make_sword_fsm2(env, walker_path=walker_path, cut=False, face_gain=2.5)


IMPACT = dict(right_shoulder_pitch_joint=-0.6, right_shoulder_roll_joint=0.3, right_elbow_joint=1.5, right_wrist_roll_joint=0.0)
FSM3_POSES = dict(
    guard=FSM2_POSES["guard"],
    wind=dict(FSM2_POSES["guard"], waist_yaw_joint=-0.5),                         # blade up in guard, torso wound up
    cut=dict(IMPACT, waist_yaw_joint=0.4, right_shoulder_roll_joint=0.35),     # waist-led diagonal cut down through the torso
)


# Tuned FSM settings for the sword walker (swordsman/walker_sword.pt), sweep of 19:20-20:20 remote (swordsman/tune/).
# Each key can still be overridden by the env var of the same name. SWORD_TEACHER_LEGACY=1 restores the 17:30 defaults.
SWORD_TUNED_WALKER = dict(
    SWORD_RATES="0.15,0.12,0.6,0.08",  # guard, wind, cut, recover (action units / step before alpha): slow wind + slow recover
    SWORD_FACE_GAIN="1.5",             # facing over-command gain (legacy 2.5): fewer, calmer turns
    SWORD_FACE_TOL="0.25",             # start a wind-up only when the predicted dummy is within 14 deg of the heading (legacy 0.35)
    SWORD_DWELL="0.3",                 # stillness: >= 0.3 s settled in guard between cuts (legacy 0)
)


def make_sword_teacher(env, walker_path="/mnt/win/gameborn_runs/opus55_p2/experts/wbc/walker.pt", strafe_v=0.0, d_star=1.05,
                       cut=True, tuned=None):
    """The sword teacher (frozen 17:30): Experts' in-filter WalkerWBC driven by a world-velocity + facing command toward the
    dummy, raised guard (blade up in front) with gravity feed-forward on the arms, and a lunge-cut cycle: hold the guard
    at d_star (blade clear of the dummy, so the strike re-arms), and when the dummy (predicted 0.3 s ahead) is 0.9-1.2 m
    away and in front: wind up (torso turned, blade up) while lunging in to 0.80 m, cut (waist-yaw-led diagonal cut down
    through the torso; the blade reaches only ~0.77 m from the root at torso height), recover to guard and step back out.
    tuned: None = automatic (SWORD_TUNED_WALKER when walker_path is walker_sword.pt and SWORD_TEACHER_LEGACY is unset).
    Every knob is also an env var (env > tuned dict > legacy default); SWORD_POSES3 = JSON {pose: {joint: value}} merged
    into FSM3_POSES (e.g. the guard height).
    Commands are deterministic functions of env state; acts only through the 41-dim action. .reset(mask), .act(env)."""
    import json as _json
    import os as _os
    if tuned is None:
        tuned = _os.path.basename(str(walker_path or "")) == "walker_sword.pt" and not _os.environ.get("SWORD_TEACHER_LEGACY")
    tune = dict(SWORD_LUNGE="1", SWORD_LUNGE_D="0.80", SWORD_CUT_DIST="0.92")
    if tuned:
        tune.update(SWORD_TUNED_WALKER)
    g = lambda k, d: _os.environ.get(k, tune.get(k, d))
    rch = tuple(float(x) for x in g("SWORD_REACH", "0.90,1.20").split(","))
    poses = {k: dict(v) for k, v in FSM3_POSES.items()}
    for k, v in _json.loads(g("SWORD_POSES3", "{}")).items():
        poses[k].update(v)
    return make_sword_fsm2(env, walker_path=walker_path, poses=poses, reach=rch, face_tol=0.35,
                           rates=(0.15, 0.3, 0.6, 0.25), cut=cut, face_gain=float(g("SWORD_FACE_GAIN", 2.5)),
                           strafe_v=strafe_v, d_star=d_star, vmin=float(g("SWORD_VMIN", 0.35)), tune=tune)
