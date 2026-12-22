"""Unified System-1 controller: ONE Factorized Looped MoE policy for (scene obs, task cmd) -> whole-body + hand action.

Built for `RealSystem1Env` (real-contact G1 + articulated Revo2, no equality constraints). The observation layout
is not hard-coded: the env (or the trainer) supplies `obs_groups` (token name -> per-frame obs indices) and
`act_groups` (token name -> action indices that token decodes). Every token carries its full `history` window.

Interference control (what makes one checkpoint serve 7 tasks without one task eating another):
  * a dedicated task token plus task-conditioned AdaLN in every looped core block (cond = loop-step + task), so
    the sparse top-k router sees which skill is being asked for and can specialise experts per skill,
  * per-task critic heads (value scale of a sword duel and a chest deposit differ by 10x),
  * per-task advantage normalisation and task-balanced sampling (in `scripts/train_system1.py`),
  * a Switch-style load-balancing loss on the routers (no expert collapse).

Uses only building blocks from `gameborn.models`; that file is not modified.
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import AttnResidualGate, LoopedMoEBlock, RMSNorm, RunningNorm, MLP, _sinusoidal_step


def _route(self, x: torch.Tensor):
    logits = self.router(x)
    probs = torch.softmax(logits.float(), dim=-1)
    top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
    top_w = torch.softmax(top_vals.float(), dim=-1)
    E = self.num_experts
    # scatter instead of F.one_hot / bincount: both validate / size on the host (GPU sync)
    oh = torch.zeros(*top_idx.shape[:-1], E, device=x.device).scatter_(-1, top_idx, 1.0)
    self.last_probs = probs.mean(dim=(0, 1))
    self.last_usage = oh.mean(dim=(0, 1))
    self.usage = torch.zeros_like(oh).scatter(-1, top_idx, top_w).mean(dim=(0, 1))
    return top_idx, top_w, oh


def _sparse_moe_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Exact top-k dispatch for `models.SparseSwiGLUMoE` (same weights and outputs as its dense GPU path, which
    evaluates every expert): only the routed experts run.

    One host sync per call (expert sizes). For sync-free execution use `set_moe_impl(model, "dense")`."""
    top_idx, top_w, oh = _route(self, x)
    E, k = self.num_experts, self.top_k
    b, t, d = x.shape
    xf = x.reshape(-1, d)
    e_flat = top_idx.reshape(-1)
    order = torch.argsort(e_flat, stable=True)
    tok = torch.div(order, k, rounding_mode="floor")
    wv = top_w.reshape(-1)[order]
    counts = oh.reshape(-1, E).sum(0).long().tolist()
    out = torch.zeros_like(xf)
    w12, w3 = self.w12.to(x.dtype), self.w3.to(x.dtype)
    s = 0
    for e, c in enumerate(counts):
        if c == 0:
            continue
        ti = tok[s:s + c]
        a_, b_ = (xf[ti] @ w12[e]).chunk(2, -1)
        out = out.index_add(0, ti, ((F.silu(a_) * b_) @ w3[e]) * wv[s:s + c, None].to(x.dtype))
        s += c
    return out.view(b, t, d)


def set_moe_impl(model: nn.Module, impl: str = "sparse") -> None:
    """Switch every SparseSwiGLUMoE in `model` between execution paths with IDENTICAL parameters (checkpoints load
    either way; outputs equal up to bf16 rounding):
      sparse: exact top-k dispatch, only routed experts run, one host sync per MoE call (best at large batch / memory).
      dense:  `models.SparseSwiGLUMoE.forward` GPU path, all experts in one fused GEMM + bmm, weights zero outside the
              top-k: no host sync, ~E/k x expert FLOPs and activation memory (faster when launch/sync bound)."""
    from .models import SparseSwiGLUMoE
    for m in model.modules():
        if isinstance(m, SparseSwiGLUMoE):
            if impl == "dense":
                m.forward = types.MethodType(SparseSwiGLUMoE.forward, m)
            elif impl == "sparse":
                m.forward = types.MethodType(_sparse_moe_forward, m)
            else:
                raise ValueError(impl)


class System1Controller(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, history: int, obs_groups: dict[str, list[int]],
                 act_groups: dict[str, list[int]], n_tasks: int, dim: int = 256, heads: int = 8, mlp: int = 512,
                 loops: int = 3, core_layers: int = 2, experts: int = 8, topk: int = 2, rank: int = 32,
                 carry: bool = True, sparse_moe: bool = True):
        super().__init__()
        self.obs_dim, self.action_dim, self.history = obs_dim, action_dim, history
        self.dim, self.loops, self.core_layers, self.carry = dim, loops, core_layers, carry
        self.n_tasks = n_tasks
        self.group_names = list(obs_groups)
        for g in act_groups:
            assert g in obs_groups, f"action group {g} must decode from an obs token of the same name"
        self.n_tokens = len(self.group_names) + 1  # + task token
        self.state_shape = (core_layers * self.n_tokens, dim) if carry else (1, 1)

        for g, idx in obs_groups.items():
            self.register_buffer(f"_oi_{g}", torch.tensor(idx, dtype=torch.long), persistent=False)
        self.enc = nn.ModuleDict({g: nn.Linear(history * len(idx), dim) for g, idx in obs_groups.items()})
        self.task_emb = nn.Embedding(n_tasks, dim)
        self.slot_emb = nn.Parameter(torch.randn(self.n_tokens, dim) * 0.02)

        self.prelude = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=True)
        self.core = nn.ModuleList(LoopedMoEBlock(dim, heads, mlp, experts=experts, topk=topk, loop_cond=True)
                                  for _ in range(core_layers))
        if sparse_moe:
            for blk in self.core:
                if blk.moe is not None:
                    blk.moe.forward = types.MethodType(_sparse_moe_forward, blk.moe)
        self.gates = nn.ModuleList(AttnResidualGate(dim, rank=rank) for _ in range(core_layers))
        self.step_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.task_cond = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.coda_gate = AttnResidualGate(dim, rank=rank)
        self.coda = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=True)

        self.act_names = list(act_groups)
        self.act_tok = [self.group_names.index(g) for g in self.act_names]
        for g, idx in act_groups.items():
            self.register_buffer(f"_ai_{g}", torch.tensor(idx, dtype=torch.long), persistent=False)

        def _heads():
            h = nn.ModuleDict({g: nn.Linear(dim, len(idx)) for g, idx in act_groups.items()})
            for lin in h.values():
                nn.init.orthogonal_(lin.weight, gain=0.01)
                nn.init.zeros_(lin.bias)
            return h

        self.any_norm, self.any_heads = RMSNorm(dim), _heads()
        self.out_norm, self.heads = RMSNorm(dim), _heads()
        self.tol: float | None = None
        self.passes: list[torch.Tensor] = []
        self.usage: torch.Tensor | None = None
        self.last_balance: torch.Tensor | None = None
        self.latent: torch.Tensor | None = None
        self.used = 0

    def _tokens(self, obs: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        toks = [self.enc[g](obs.index_select(2, getattr(self, f"_oi_{g}")).reshape(b, -1)) for g in self.group_names]
        toks.append(self.task_emb(task).to(toks[0].dtype))
        return torch.stack(toks, 1) + self.slot_emb.to(toks[0].dtype).unsqueeze(0)

    def _decode(self, x: torch.Tensor, norm: nn.Module, heads: nn.ModuleDict) -> torch.Tensor:
        xn = norm(x)
        out = x.new_zeros(x.shape[0], self.action_dim)
        for g, ti in zip(self.act_names, self.act_tok):
            out = out.index_copy(1, getattr(self, f"_ai_{g}"), heads[g](xn[:, ti]).to(out.dtype))
        return out

    def forward(self, obs: torch.Tensor, state: torch.Tensor, task: torch.Tensor, loops: int | None = None):
        b = obs.shape[0]
        tc = self.task_cond(self.task_emb(task).to(obs.dtype))
        e = self.prelude(self._tokens(obs, task), tc)
        has_prev = (state.abs().sum((1, 2), keepdim=True) > 0).to(e.dtype) if self.carry else None
        prev_bank = state.to(e.dtype).view(b, self.core_layers, self.n_tokens, self.dim) if self.carry else None
        n = self.loops if loops is None else loops
        last, passes, usage_rows, bal = [], [], [], []
        prev_probe = None
        for k in range(n):
            cond = self.step_proj(_sinusoidal_step(k + 1, self.dim, e.device, e.dtype)).expand(b, -1) + tc
            x, outs, lu = e, [], []
            for li, (blk, gate) in enumerate(zip(self.core, self.gates)):
                if k == 0:
                    if prev_bank is not None:
                        bank = torch.cat([prev_bank, *(o.unsqueeze(1) for o in outs)], 1) if outs else prev_bank
                        x = gate(x, bank, has_bank=has_prev if li == 0 else None)
                    elif outs:
                        x = gate(x, torch.stack([e, *outs], 1))
                else:
                    x = gate(x, torch.stack([e, *last, *outs], 1))
                x = blk(x, cond)
                outs.append(x)
                if blk.moe is not None:
                    bal.append(blk.moe.balance_loss())
                    if blk.moe.usage is not None:
                        lu.append(blk.moe.usage)
            last = outs
            if lu:
                usage_rows.append(torch.stack(lu).mean(0))
            probe = self._decode(x, self.any_norm, self.any_heads)
            passes.append(probe)
            self.used = k + 1
            if self.tol is not None and prev_probe is not None and (probe - prev_probe).detach().abs().max() < self.tol:
                break
            prev_probe = probe
        coda = self.coda(self.coda_gate(last[-1], torch.stack([e, *last], 1)), tc)
        self.latent = self.out_norm(coda[:, -1])
        action = self._decode(coda, self.out_norm, self.heads)
        passes.append(action)
        self.passes = passes
        self.usage = torch.stack(usage_rows) if usage_rows else None
        self.last_balance = torch.stack(bal).mean() if bal else e.new_zeros(())
        nxt = torch.stack(last, 1).reshape(b, self.core_layers * self.n_tokens, self.dim) if self.carry else state
        return action, nxt

    def balance_loss(self) -> torch.Tensor:
        return self.last_balance if self.last_balance is not None else self.slot_emb.new_zeros(())

    def anytime_loss(self) -> torch.Tensor:
        if len(self.passes) < 2:
            return self.slot_emb.new_zeros(())
        tgt = self.passes[-1].detach()
        n = len(self.passes) - 1
        return sum(((k + 1) / n) * (p - tgt).square().mean() for k, p in enumerate(self.passes[:-1])) / n


class System1ActorCritic(nn.Module):
    """Actor (System1Controller) + per-task critic heads + learned per-action log-std."""

    def __init__(self, obs_dim: int, priv_dim: int, action_dim: int, history: int, n_tasks: int,
                 obs_groups: dict[str, list[int]], act_groups: dict[str, list[int]], init_std: float = 0.3,
                 smooth_beta: float | None = None, last_body: tuple[int, int] | None = None, **actor_kw):
        """smooth_beta: output parameterization that lives inside the hardware rate limiter. The body command is
        last_applied + beta * (head - last_applied), where last_applied is the env's applied body target (the
        noise-free `last_action` slice `last_body` of the newest obs frame). This is a delta-on-previous-target
        parameterization (delta = beta * (head - last)), and with beta = 1 it equals the absolute one, so absolute
        checkpoints warm-start it."""
        super().__init__()
        self.cfg = dict(obs_dim=obs_dim, priv_dim=priv_dim, action_dim=action_dim, history=history, n_tasks=n_tasks,
                        obs_groups=obs_groups, act_groups=act_groups, init_std=init_std, smooth_beta=smooth_beta,
                        last_body=last_body, **actor_kw)
        self.smooth_beta, self.last_body = smooth_beta, last_body
        self.n_tasks = n_tasks
        self.obs_norm, self.priv_norm = RunningNorm(obs_dim), RunningNorm(priv_dim)
        self.actor = System1Controller(obs_dim, action_dim, history, obs_groups, act_groups, n_tasks, **actor_kw)
        self.critic = MLP(priv_dim + n_tasks, n_tasks, hidden=(512, 512, 256))
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std)))
        self.amp = True

    def actor_params(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def init_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, *self.actor.state_shape, device=device)

    def dist(self, obs: torch.Tensor, state: torch.Tensor, task: torch.Tensor):
        on = self.obs_norm(obs).clamp(-8.0, 8.0)
        if self.amp and obs.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mean, state = self.actor(on, state, task)
            mean, state = mean.float(), state.float()
            self.actor.passes = [p.float() for p in self.actor.passes]
        else:
            mean, state = self.actor(on, state, task)
        if self.smooth_beta is not None:
            lo, hi = self.last_body
            last = obs[:, -1, lo:hi]
            body = last + self.smooth_beta * (mean[:, :hi - lo] - last)
            mean = torch.cat([body, mean[:, hi - lo:]], 1)
        # validate_args=False: the default check is a host sync every call
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean), validate_args=False), state

    def act_mean(self, obs, state, task):
        d, s = self.dist(obs, state, task)
        return d.mean, s

    def value(self, priv: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        oh = torch.nn.functional.one_hot(task, self.n_tasks).to(priv.dtype)
        v = self.critic(torch.cat([self.priv_norm(priv).clamp(-8.0, 8.0), oh], -1))
        return v.gather(1, task[:, None]).squeeze(1)

    def balance_loss(self):
        return self.actor.balance_loss()

    def anytime_loss(self):
        return self.actor.anytime_loss()


def load_system1(path: str, device="cpu") -> tuple[System1ActorCritic, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["cfg"])
    ac = System1ActorCritic(**cfg).to(device)
    ac.load_state_dict(ck["model"])
    ac.eval()
    return ac, ck
