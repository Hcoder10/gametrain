"""System1Executor: the frozen general System 1 behind the 50 Hz control loop that a 5-20 Hz System 2 drives.

    from gameborn.s1_executor import System1Executor
    ex = System1Executor(ckpt, device="cuda", n=env.n, env=env)   # env optional (sim: re-grounding + true feedback)
    obs, info = env.reset(); ex.reset()
    while True:                                  # 50 Hz
        if replan_due:                           # System 2, 5-20 Hz
            ex.set_command(mask, CommandSpec.move(target="pig", approach=math.pi, speed=0.8))
        a = ex.step(obs)                         # (n, 41) action
        obs, rew, done, info = env.step(a)
        fb = ex.observe(info, done)              # progress / done / failed + reason / stable, per world

See SYSTEM2_API.md (repo root) for the full contract. Without an env (real robot / custom sim) pass the 230-dim obs
frame built per the GeneralSystem1Env layout and the re-grounded (n, 32) command vector: `ex.step(obs, cmd=vec)`.
"""
from __future__ import annotations

import math
import time

import torch

from .general_system1 import HOLD, MODE_NAMES, cmd_mode, load_general_system1, set_moe_impl

FAIL_NONE, FAIL_TIMEOUT, FAIL_FELL, FAIL_DROPPED, FAIL_SWORD_LOST, FAIL_INVALID, FAIL_UNSTABLE = 0, 1, 2, 3, 4, 5, 6
FAIL_SWORD_IN_HAND = 7       # PICK asked for the right hand while it holds the sword (re-plan: left hand / explicit stow)
FAIL_NAMES = {0: "none", 1: "timeout", 2: "fell", 3: "item_dropped", 4: "sword_lost", 5: "invalid", 6: "unstable",
              7: "sword_in_hand"}
RIGHT_HAND = slice(35, 41)   # action columns of the right Revo2 hand (policy units: -1 open .. +1 closed)
DEFAULT_TIMEOUT_S = {0: 12.0, 1: 25.0, 2: 15.0, 3: 15.0, 4: 12.0, 5: 2.0}


class System1Executor:
    def __init__(self, ckpt: str, device="cpu", n: int = 1, env=None, moe: str = "auto", threads: int | None = None,
                 supported: tuple | None = None, sword_lock: bool = True):
        """moe: 'auto' = exact top-k dispatch on CPU ('sparse': only the routed experts run; at batch 1 the stock
        weight-gather path copies ~16 MB of expert weights per call), sync-free 'dense' on CUDA. Same weights/outputs."""
        if threads and str(device) == "cpu":
            torch.set_num_threads(threads)
        self.dev = torch.device(device)
        self.ac, ck = load_general_system1(ckpt, self.dev)
        # modes the checkpoint was verified on (CKPT_READY.md). A command of any other mode is replaced by HOLD and
        # reported failed with reason 'invalid' (an undistilled mode made the robot fall in the chain evals).
        self.supported = None if supported is None else {int(m) for m in supported}
        if moe == "auto":
            moe = "dense" if self.dev.type == "cuda" else "sparse"
        set_moe_impl(self.ac, moe)
        self.moe = moe
        for p in self.ac.parameters():
            p.requires_grad_(False)
        cfg = ck["cfg"]
        self.H, self.obs_dim, self.cmd_slice = cfg["history"], cfg["obs_dim"], tuple(cfg["cmd_slice"])
        self.n, self.env = n, env
        self.dt = float(env.dt) if env is not None else 0.02
        self.ckpt = ckpt
        # sword lock (Phase 4): while the right hand holds the sword its command is pinned to the sword-hold grip, so a
        # PICK (or any other command) can never open it; only a command with release_sword=True (System 2's explicit
        # stow / drop) lifts the lock for that command.
        self.sword_lock = sword_lock
        self._release = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if env is not None and hasattr(env, "sw_cmd"):
            hold = env.sw_cmd.to(self.dev, torch.float32)
        else:
            from .real_env import SWORD_HOLD_CMD
            hold = torch.tensor(SWORD_HOLD_CMD, dtype=torch.float32, device=self.dev)
        self.sword_hold_raw = 2.0 * hold - 1.0           # 0..1 hand command -> policy units
        self.reset()

    # ---------------------------------------------------------------------------------------------- lifecycle
    def reset(self, mask: torch.Tensor | None = None):
        """Episode start only (fresh robot state). Command switches do NOT need a reset: the recurrent bank carries."""
        n, dev = self.n, self.dev
        if mask is None:
            self.state = self.ac.init_state(n, dev)
            self.hist = None
            self.cmd_vec = torch.zeros(n, 32, device=dev)
            self.cmd_vec[:, HOLD] = 1.0
            self.cmd_vec[:, 14] = 1.0
            self.cmd_t = torch.zeros(n, device=dev)
            self.cmd_timeout = torch.full((n,), DEFAULT_TIMEOUT_S[HOLD], device=dev)
            self.fb = self._empty_fb()
            self._blk = torch.zeros(n, dtype=torch.bool, device=dev)
        else:
            m = mask.to(dev)
            self.state[m] = 0.0
            if self.hist is not None:
                self.hist[m] = 0.0
                self._fresh = m.clone() if not hasattr(self, "_fresh") else (self._fresh | m)
            self.cmd_t[m] = 0.0

    def _empty_fb(self):
        z = lambda dt=torch.float32: torch.zeros(self.n, dtype=dt, device=self.dev)
        return dict(progress=z(), done=z(torch.bool), failed=z(torch.bool), reason=z(torch.long), stable=z(torch.bool),
                    p_done=z(), mode=torch.full((self.n,), HOLD, dtype=torch.long, device=self.dev))

    def set_command(self, mask, cmd):
        """mask: (n,) bool / index tensor / None (all). cmd: CommandSpec, list of CommandSpec (one per masked world), or a
        (k, 32) re-grounded vector (no env). With an env, the env grounds and re-grounds it every step (moving targets
        are tracked without re-issuing). Safe at any time: no reset, the robot continues from its current state."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        if torch.is_tensor(cmd):
            idx = mask.nonzero().squeeze(-1) if mask.dtype == torch.bool else mask
            self.cmd_vec[idx.to(self.dev)] = cmd.to(self.dev, torch.float32)
            self._release[idx.to(self.dev)] = False
            m = cmd_mode(cmd.to(self.dev))
            self.cmd_timeout[idx] = torch.tensor([DEFAULT_TIMEOUT_S[int(k)] for k in m.tolist()], device=self.dev)
        else:
            assert self.env is not None, "CommandSpec needs an env (or pass a re-grounded (k, 32) vector)"
            blocked = []
            if self.supported is not None:
                from .commands import CommandSpec
                specs_in = list(cmd) if isinstance(cmd, (list, tuple)) else None
                ids_ = (mask.nonzero().squeeze(-1) if mask.dtype == torch.bool else mask).tolist()
                out = []
                for j, w in enumerate(ids_):
                    s_ = specs_in[j] if specs_in is not None else cmd
                    if int(s_.mode) not in self.supported:
                        blocked.append(w)
                        s_ = CommandSpec.hold()
                    out.append(s_)
                cmd = out
            self.env.set_command(mask, cmd)
            m_ = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            m_[mask.to(self.dev) if mask.dtype == torch.bool else mask.to(self.dev).long()] = True
            self._pending = m_ if getattr(self, "_pending", None) is None else (self._pending | m_)
            specs = cmd if isinstance(cmd, (list, tuple)) else None
            idx = (mask.nonzero().squeeze(-1) if mask.dtype == torch.bool else mask).tolist()
            for j, w in enumerate(idx):
                s = specs[j] if specs is not None else cmd
                to = getattr(s, "timeout_s", None)
                if to is None:
                    to = s.timeout() if callable(getattr(s, "timeout", None)) else DEFAULT_TIMEOUT_S[int(s.mode)]
                self.cmd_timeout[w] = float(to)
                self._release[w] = bool(getattr(s, "release_sword", False))
            idx = torch.tensor(idx, dtype=torch.long, device=self.dev)
        self.cmd_t[idx] = 0.0
        for k in ("done", "failed"):
            self.fb[k][idx] = False
        self.fb["reason"][idx] = FAIL_NONE
        self.fb["progress"][idx] = 0.0
        self._blk[idx] = False
        if not torch.is_tensor(cmd) and blocked:
            b = torch.tensor(blocked, dtype=torch.long, device=self.dev)
            self.fb["failed"][b] = True
            self.fb["reason"][b] = FAIL_INVALID
            self._blk[b] = True

    # ---------------------------------------------------------------------------------------------- control
    @torch.no_grad()
    def step(self, obs: torch.Tensor, cmd=None) -> torch.Tensor:
        """obs: (n, obs_dim) newest frame (or (n, H, obs_dim) history). cmd: None (keep), CommandSpec/list (needs env; all
        worlds), or (n, 32) re-grounded vector written into the obs command slice. Returns the (n, 41) action."""
        if cmd is not None:
            if torch.is_tensor(cmd):
                self.cmd_vec = cmd.to(self.dev, torch.float32).clone()
            else:
                self.set_command(None, cmd)
        obs = obs.to(self.dev, torch.float32)
        lo, hi = self.cmd_slice
        if obs.dim() == 2:
            o = obs.clone()
            if self.env is None:
                o[:, lo:hi] = self.cmd_vec
            elif getattr(self, "_pending", None) is not None and self._pending.any():
                # a command set after env.step(): the obs in hand still carries the old one -> re-ground it now
                o[self._pending, lo:hi] = self.env.encode_current().to(self.dev)[self._pending]
                self._pending = None
            if self.hist is None:
                self.hist = o[:, None].repeat(1, self.H, 1)
            else:
                self.hist = torch.cat([self.hist[:, 1:], o[:, None]], 1)
                f = getattr(self, "_fresh", None)
                if f is not None and f.any():
                    self.hist[f] = o[f, None]
                    self._fresh = torch.zeros_like(f)
            h = self.hist
        else:
            h = obs.clone()
            if self.env is None:
                h[:, -1, lo:hi] = self.cmd_vec
            self.hist = h
        d, self.state = self.ac.dist(h, self.state)
        a = d.mean
        if self.sword_lock:
            held = self.env.sword_held().to(self.dev) if self.env is not None else (h[:, -1, lo + 30] > 0.5)
            lock = held & ~self._release
            a = torch.where(lock[:, None] & (torch.arange(a.shape[1], device=self.dev) >= RIGHT_HAND.start)
                            & (torch.arange(a.shape[1], device=self.dev) < RIGHT_HAND.stop),
                            torch.nn.functional.pad(self.sword_hold_raw, (RIGHT_HAND.start, a.shape[1] - RIGHT_HAND.stop)), a)
        prog, pdone = self.ac.feedback()
        self.cmd_t += self.dt
        grav = h[:, -1, 3:6]
        tilt = torch.rad2deg(torch.acos((-grav[:, 2]).clamp(-1, 1)))
        angv = h[:, -1, 0:3].norm(dim=1) / 0.25
        fb = self.fb
        fb["mode"] = cmd_mode(h[:, -1, lo:hi])
        fb["progress"] = torch.maximum(fb["progress"], prog) if self.env is None else fb["progress"]
        fb["p_done"] = pdone
        fb["stable"] = (tilt < 20.0) & (angv < 1.5)
        if self.env is None:   # model-estimated feedback (no privileged env info)
            fb["done"] = fb["done"] | (pdone > 0.5)
            unstable = tilt > 35.0
            to = (self.cmd_t > self.cmd_timeout) & ~fb["done"]
            newf = (unstable | to) & ~fb["failed"]
            fb["reason"] = torch.where(newf, torch.where(unstable, FAIL_UNSTABLE, FAIL_TIMEOUT), fb["reason"])
            fb["failed"] = fb["failed"] | newf
        return a

    def observe(self, info: dict, done: torch.Tensor | None = None) -> dict:
        """Absorb the env's physical feedback after env.step (sim): progress, done, failed + reason. Worlds the env reset
        (done) get a fresh executor state."""
        fb = self.fb
        if "cmd_progress" in info:
            fb["progress"] = info["cmd_progress"].to(self.dev).float()
        if "cmd_done" in info:
            fb["done"] = info["cmd_done"].to(self.dev).bool()
        if "cmd_failed" in info:
            fb["failed"] = info["cmd_failed"].to(self.dev).bool()
        if "cmd_fail_reason" in info:
            fb["reason"] = info["cmd_fail_reason"].to(self.dev).long()
        b = self._blk           # unsupported command replaced by HOLD: keep reporting it as failed / invalid
        if b.any():
            fb["failed"][b], fb["reason"][b], fb["done"][b] = True, FAIL_INVALID, False
        if done is not None and done.any():
            self.reset(done.to(self.dev))
        return fb


@torch.no_grad()
def benchmark(ckpt: str, device: str = "cpu", iters: int = 300, threads: int | None = None, moe: str = "auto") -> dict:
    """Batch-1 inference latency of one control step (ms): p50 / p95 / max."""
    ex = System1Executor(ckpt, device=device, n=1, threads=threads, moe=moe)
    obs = torch.zeros(1, ex.obs_dim, device=ex.dev)
    v = torch.zeros(1, 32, device=ex.dev)
    v[0, 0] = 1.0
    v[0, 6] = 1.0
    for _ in range(20):
        ex.step(obs, cmd=v)
    ts = []
    for _ in range(iters):
        if ex.dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ex.step(obs, cmd=v)
        if ex.dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(device=device, moe=ex.moe, threads=torch.get_num_threads() if device == "cpu" else None, p50_ms=ts[len(ts) // 2],
                p95_ms=ts[int(len(ts) * 0.95)], max_ms=ts[-1], hz_p95=1e3 / ts[int(len(ts) * 0.95)],
                params=ex.ac.actor_params())
