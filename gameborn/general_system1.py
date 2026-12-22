"""General command-conditioned System 1: ONE Factorized Looped MoE for (proprio + tactile + local scene, CommandSpec) ->
41-dim whole-body + Revo2 hand action.

The observation layout comes from the env (`obs_groups`: token name -> per-frame obs indices, every token sees its full
`history` window). The 32-dim CommandSpec vector (layout frozen in PHASE3_PLAN.md section 3) is read from the NEWEST
obs frame at `cmd_slice` and enters the network three ways:

  * command tokens: three tokens built from disjoint slices of the vector (meta = mode/phase/flags/sign/v_des, target =
    p0/v/size, goal = p1/heading/n/dist/arc/approach), each plus a learned mode embedding, so attention can bind the
    command geometry to the proprio/scene tokens;
  * FiLM / AdaLN: cond = MLP(cmd) + mode embedding, added to the loop-step embedding of every looped core block (and the
    prelude / coda), so every block's normalisation is modulated by the command;
  * router conditioning: every MoE router gets an additive per-expert bias computed from cond (zero-initialised), so
    experts can specialise per primitive while the shared trunk keeps balance.

Recurrence: the looped core's outputs are carried across control ticks (the "bank", as in `gameborn.system1`), so the
policy can track a task phase from the observation stream; plus the `history` frames per token.

Aux heads (feedback for System 2, trained when the env provides labels): `progress` in [0, 1] and a `done` logit.

Only building blocks from `gameborn.models` / `gameborn.system1` are used; neither file is modified.
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn

from .models import AttnResidualGate, LoopedMoEBlock, RMSNorm, RunningNorm, SparseSwiGLUMoE, _sinusoidal_step
from .system1 import _sparse_moe_forward, set_moe_impl  # noqa: F401  (re-exported for callers)

CMD_DIM = 32
N_MODES = 6
MODE_NAMES = ("MOVE_FLANK", "PICK_AND_PLACE", "STRIKE_TARGET", "PUSH_PULL_OPEN", "CLIMB_STEP", "HOLD")
HOLD = 5
# command sub-slices (frozen layout, PHASE3_PLAN.md section 3)
CMD_META = list(range(0, 6)) + [16] + list(range(27, 32))            # mode, v_des, phase, flags, sign
CMD_TARGET = list(range(6, 9)) + [12, 13, 17]                          # p0, v, size
CMD_GOAL = list(range(9, 12)) + [14, 15] + list(range(18, 27))         # p1, heading, n, dist, arc, approach
POS_IDX = list(range(6, 12))                                           # positions (m, clamped to +-6 m by the env)


def cmd_scale(cmd: torch.Tensor) -> torch.Tensor:
    """Fixed (not running) normalisation of the 32-dim command: positions / 2 m, velocities / 1 m/s, dist / 1, rest
    as-is (one-hots, unit vectors, cos/sin). Fixed so that modes never seen during an earlier stage do not get a
    degenerate running variance when they first appear."""
    c = cmd.clone()
    c[..., POS_IDX] = c[..., POS_IDX] / 2.0
    return c.clamp(-4.0, 4.0)


def cmd_mode(cmd: torch.Tensor) -> torch.Tensor:
    """(.., 32) -> (..,) long mode index; an all-zero one-hot (no command) is HOLD."""
    oh = cmd[..., :N_MODES]
    m = oh.argmax(-1)
    return torch.where(oh.amax(-1) > 0.5, m, torch.full_like(m, HOLD))


class CondRouter(nn.Module):
    """Router whose logits get an additive per-sample bias set by the controller before each block call."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.lin = lin
        self.bias: torch.Tensor | None = None   # (B, E) or None

    def forward(self, x):
        y = self.lin(x)
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)[:, None, :]
        return y


class GeneralSystem1Controller(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, history: int, obs_groups: dict[str, list[int]],
                 act_groups: dict[str, list[int]], cmd_slice: tuple[int, int], dim: int = 256, heads: int = 8,
                 mlp: int = 512, loops: int = 2, core_layers: int = 2, experts: int = 8, topk: int = 2,
                 rank: int = 32, carry: bool = True, router_cond: bool = True):
        super().__init__()
        self.obs_dim, self.action_dim, self.history = obs_dim, action_dim, history
        self.dim, self.loops, self.core_layers, self.carry = dim, loops, core_layers, carry
        self.cmd_slice = tuple(cmd_slice)
        assert cmd_slice[1] - cmd_slice[0] == CMD_DIM
        cmd_idx = set(range(*cmd_slice))
        for g, idx in obs_groups.items():
            assert not (set(idx) & cmd_idx), f"obs group {g} overlaps the command slice (commands get their own tokens)"
        for g in act_groups:
            assert g in obs_groups, f"action group {g} must decode from an obs token of the same name"
        self.group_names = list(obs_groups)
        self.cmd_parts = dict(cmd_meta=CMD_META, cmd_target=CMD_TARGET, cmd_goal=CMD_GOAL)
        self.n_tokens = len(self.group_names) + len(self.cmd_parts)
        self.state_shape = (core_layers * self.n_tokens, dim) if carry else (1, 1)

        for g, idx in obs_groups.items():
            self.register_buffer(f"_oi_{g}", torch.tensor(idx, dtype=torch.long), persistent=False)
        for g, idx in self.cmd_parts.items():
            self.register_buffer(f"_ci_{g}", torch.tensor(idx, dtype=torch.long), persistent=False)
        self.enc = nn.ModuleDict({g: nn.Linear(history * len(idx), dim) for g, idx in obs_groups.items()})
        self.cmd_enc = nn.ModuleDict({g: nn.Linear(len(idx), dim) for g, idx in self.cmd_parts.items()})
        self.mode_emb = nn.Embedding(N_MODES, dim)
        self.slot_emb = nn.Parameter(torch.randn(self.n_tokens, dim) * 0.02)
        self.cmd_cond = nn.Sequential(nn.Linear(CMD_DIM, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.prelude = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=True)
        self.core = nn.ModuleList(LoopedMoEBlock(dim, heads, mlp, experts=experts, topk=topk, loop_cond=True)
                                  for _ in range(core_layers))
        self.router_cond = router_cond and experts > 0
        self.router_bias = nn.ModuleList()
        for blk in self.core:
            if blk.moe is not None:
                blk.moe.forward = types.MethodType(SparseSwiGLUMoE.forward, blk.moe)   # dense, sync-free default
                if self.router_cond:
                    blk.moe.router = CondRouter(blk.moe.router)
                    rb = nn.Linear(dim, experts)
                    nn.init.zeros_(rb.weight)
                    nn.init.zeros_(rb.bias)
                    self.router_bias.append(rb)
        self.gates = nn.ModuleList(AttnResidualGate(dim, rank=rank) for _ in range(core_layers))
        self.step_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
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
        self.aux_norm = RMSNorm(dim)
        self.aux = nn.Linear(dim, 2)   # progress logit, done logit (pooled over the command tokens)
        with torch.no_grad():
            self.aux.bias.copy_(torch.tensor([0.0, -3.0]))   # P(done) starts ~0.05, not a coin flip
        self.passes: list[torch.Tensor] = []
        self.usage: torch.Tensor | None = None
        self.last_balance: torch.Tensor | None = None
        self.last_aux: torch.Tensor | None = None
        self.latent: torch.Tensor | None = None

    # -------------------------------------------------------------------------------------------------- pieces
    def _cond(self, cmd_raw: torch.Tensor, dtype):
        c = cmd_scale(cmd_raw).to(dtype)
        me = self.mode_emb(cmd_mode(cmd_raw)).to(dtype)
        return c, me, self.cmd_cond(c) + me

    def _tokens(self, obs: torch.Tensor, c: torch.Tensor, me: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        toks = [self.enc[g](obs.index_select(2, getattr(self, f"_oi_{g}")).reshape(b, -1)) for g in self.group_names]
        dt = toks[0].dtype
        for g in self.cmd_parts:
            toks.append((self.cmd_enc[g](c.index_select(1, getattr(self, f"_ci_{g}"))) + me).to(dt))
        return torch.stack(toks, 1) + self.slot_emb.to(dt).unsqueeze(0)

    def _decode(self, x: torch.Tensor, norm: nn.Module, heads: nn.ModuleDict) -> torch.Tensor:
        xn = norm(x)
        out = x.new_zeros(x.shape[0], self.action_dim)
        for g, ti in zip(self.act_names, self.act_tok):
            out = out.index_copy(1, getattr(self, f"_ai_{g}"), heads[g](xn[:, ti]).to(out.dtype))
        return out

    def _set_router_bias(self, tc):
        if not self.router_cond:
            return
        i = 0
        for blk in self.core:
            if blk.moe is not None:
                blk.moe.router.bias = self.router_bias[i](tc)
                i += 1

    # -------------------------------------------------------------------------------------------------- forward
    def forward(self, obs: torch.Tensor, cmd_raw: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        """obs: (B, H, D) normalised obs history; cmd_raw: (B, 32) raw command of the newest frame; state: carry."""
        b = obs.shape[0]
        c, me, tc = self._cond(cmd_raw, obs.dtype)
        self._set_router_bias(tc)
        e = self.prelude(self._tokens(obs, c, me), tc)
        has_prev = (state.abs().sum((1, 2), keepdim=True) > 0).to(e.dtype) if self.carry else None
        prev_bank = state.to(e.dtype).view(b, self.core_layers, self.n_tokens, self.dim) if self.carry else None
        n = self.loops if loops is None else loops
        last, passes, usage_rows, bal = [], [], [], []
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
            passes.append(self._decode(x, self.any_norm, self.any_heads))
        coda = self.coda(self.coda_gate(last[-1], torch.stack([e, *last], 1)), tc)
        self.latent = self.out_norm(coda[:, -1])
        action = self._decode(coda, self.out_norm, self.heads)
        nc = len(self.cmd_parts)
        self.last_aux = self.aux(self.aux_norm(coda[:, -nc:].mean(1)))
        passes.append(action)
        self.passes = passes
        self.usage = torch.stack(usage_rows) if usage_rows else None
        self.last_balance = torch.stack(bal).mean() if bal else e.new_zeros(())
        nxt = torch.stack(last, 1).reshape(b, self.core_layers * self.n_tokens, self.dim) if self.carry else state
        return action, nxt


class GeneralSystem1(nn.Module):
    """Actor (GeneralSystem1Controller) + running obs normalisation + learned per-action log-std.

    `dist(obs_hist, state)` reads the command from `obs_hist[:, -1, cmd_slice]` (raw, never noise-normalised)."""

    def __init__(self, obs_dim: int, action_dim: int, history: int, obs_groups: dict[str, list[int]],
                 act_groups: dict[str, list[int]], cmd_slice: tuple[int, int], init_std: float = 0.3,
                 smooth_beta: float | None = None, last_body: tuple[int, int] | None = None,
                 lastact_jq: dict | None = None, **actor_kw):
        """lastact_jq: {"joints": [...], "scale": [...], "la0": 64, "jq0": 6} -> the last-applied-action inputs of these
        body joints are REPLACED by the measured joint pose in action units (jq / scale), in every history frame, at
        training and inference. Removes the copycat shortcut (output = last action) for joints whose teacher labels are
        small rate-limited steps (STRIKE wind-up / cut)."""
        super().__init__()
        self.cfg = dict(obs_dim=obs_dim, action_dim=action_dim, history=history, obs_groups=obs_groups,
                        act_groups=act_groups, cmd_slice=tuple(cmd_slice), init_std=init_std, smooth_beta=smooth_beta,
                        last_body=last_body, lastact_jq=lastact_jq, **actor_kw)
        self.smooth_beta, self.last_body = smooth_beta, last_body
        self.lastact = None
        if lastact_jq:
            j = torch.tensor(lastact_jq["joints"], dtype=torch.long)
            self.register_buffer("_la_dst", j + int(lastact_jq.get("la0", 64)), persistent=False)
            self.register_buffer("_la_src", j + int(lastact_jq.get("jq0", 6)), persistent=False)
            self.register_buffer("_la_scale", torch.tensor(lastact_jq["scale"], dtype=torch.float32), persistent=False)
            self.lastact = True
        self.cmd_slice = tuple(cmd_slice)
        self.obs_norm = RunningNorm(obs_dim)
        self.actor = GeneralSystem1Controller(obs_dim, action_dim, history, obs_groups, act_groups, cmd_slice, **actor_kw)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std)))
        self.amp = True

    def actor_params(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def init_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, *self.actor.state_shape, device=device)

    def command(self, obs: torch.Tensor) -> torch.Tensor:
        lo, hi = self.cmd_slice
        return obs[:, -1, lo:hi]

    def dist(self, obs: torch.Tensor, state: torch.Tensor):
        cmd = self.command(obs).float()
        if self.lastact:
            obs = obs.clone()
            obs[..., self._la_dst] = obs[..., self._la_src] / self._la_scale
        on = self.obs_norm(obs).clamp(-8.0, 8.0)
        if self.amp and obs.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mean, state = self.actor(on, cmd, state)
            mean, state = mean.float(), state.float()
            self.actor.passes = [p.float() for p in self.actor.passes]
            self.actor.last_aux = self.actor.last_aux.float()
        else:
            mean, state = self.actor(on, cmd, state)
        if self.smooth_beta is not None:
            lo, hi = self.last_body
            last = obs[:, -1, lo:hi]
            body = last + self.smooth_beta * (mean[:, :hi - lo] - last)
            mean = torch.cat([body, mean[:, hi - lo:]], 1)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean), validate_args=False), state

    def act_mean(self, obs, state):
        d, s = self.dist(obs, state)
        return d.mean, s

    def feedback(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(progress in [0,1], P(done)) of the last forward call (aux heads)."""
        a = self.actor.last_aux
        return torch.sigmoid(a[:, 0]), torch.sigmoid(a[:, 1])

    def balance_loss(self):
        return self.actor.last_balance if self.actor.last_balance is not None else self.log_std.new_zeros(())

    def anytime_loss(self):
        ps = self.actor.passes
        if len(ps) < 2:
            return self.log_std.new_zeros(())
        tgt = ps[-1].detach()
        n = len(ps) - 1
        return sum(((k + 1) / n) * (p - tgt).square().mean() for k, p in enumerate(ps[:-1])) / n


def build_general_system1(obs_dim, history, obs_groups, act_groups, cmd_slice, action_dim=41, dim=256, loops=2,
                          core_layers=2, experts=8, topk=2, heads=8, **kw) -> GeneralSystem1:
    return GeneralSystem1(obs_dim, action_dim, history, obs_groups, act_groups, cmd_slice, dim=dim, heads=heads,
                          mlp=2 * dim, loops=loops, core_layers=core_layers, experts=experts, topk=topk, **kw)


def load_general_system1(path: str, device="cpu") -> tuple[GeneralSystem1, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    ac = GeneralSystem1(**dict(ck["cfg"])).to(device)
    ac.load_state_dict(ck["model"])
    ac.eval()
    return ac, ck


def warm_start(dst: GeneralSystem1, src_state: dict, src_cfg: dict | None = None, verbose: bool = True) -> dict:
    """Copy every parameter / buffer of `src_state` whose name and shape match `dst`: a new obs layout keeps the shared
    proprio / hand / command tokens, trunk, routers and heads; new scene tokens start fresh. If the obs layout changed,
    the running obs normaliser is copied index-by-index for every obs group present in both layouts with the same size
    (new dims keep mean 0 / var 1). Returns {'copied': [...], 'skipped': [...]}."""
    own = dst.state_dict()
    copied, skipped = [], []
    for k, v in src_state.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v.clone()
            copied.append(k)
        else:
            skipped.append(k)
    if src_cfg is not None and "actor.slot_emb" in skipped:   # token set changed: copy slot embeddings by token name
        cmdp = list(dst.actor.cmd_parts)
        st = list(src_cfg["obs_groups"]) + cmdp
        dt_ = list(dst.cfg["obs_groups"]) + cmdp
        for i, nm in enumerate(dt_):
            if nm in st:
                own["actor.slot_emb"][i] = src_state["actor.slot_emb"][st.index(nm)].to(own["actor.slot_emb"].device)
        copied.append("actor.slot_emb[by token name]")
    if src_cfg is not None and "obs_norm.mean" in skipped:
        sg, dg = src_cfg["obs_groups"], dst.cfg["obs_groups"]
        si, di = [], []
        for g, idx in dg.items():
            if g in sg and len(sg[g]) == len(idx):
                si += list(sg[g])
                di += list(idx)
        if si:
            for nm in ("mean", "var"):
                own[f"obs_norm.{nm}"][di] = src_state[f"obs_norm.{nm}"][si].to(own[f"obs_norm.{nm}"].device)
            own["obs_norm.count"] = src_state["obs_norm.count"].clamp(max=2e6)
            copied.append(f"obs_norm[{len(di)} dims by group]")
    dst.load_state_dict(own)
    if verbose:
        print(f"warm start: copied {len(copied)} tensors, skipped {len(skipped)}: {skipped[:12]}", flush=True)
    return dict(copied=copied, skipped=skipped)
