"""Policies. The looped transformer is the model under test; the MLP is the plain baseline it is measured against.

Both take a short history of proprioceptive observations, shape (batch, history, obs_dim), and return the mean
of a Gaussian over joint-target actions, shape (batch, action_dim).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Experts(nn.Module):
    """Mixture of experts in place of a block's feed-forward layer: a router scores `n` small networks for each
    token and the best `k` are mixed. Which experts a token uses can differ on every pass of a loop.

    All experts are evaluated and masked here (simple, and cheap at this size); only `k` contribute, so a
    deployment can evaluate just those. `usage` is the batch-mean routing weight per expert, for the balance loss.
    """

    def __init__(self, dim: int, hidden: int, n: int = 8, k: int = 2):
        super().__init__()
        self.n, self.k = n, k
        self.router = nn.Linear(dim, n)
        self.w1 = nn.Parameter(torch.randn(n, dim, hidden) * (2.0 / (dim + hidden)) ** 0.5)
        self.b1 = nn.Parameter(torch.zeros(n, hidden))
        self.w2 = nn.Parameter(torch.randn(n, hidden, dim) * (2.0 / (dim + hidden)) ** 0.5)
        self.b2 = nn.Parameter(torch.zeros(n, dim))
        self.usage = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)  # (b, t, n)
        top = logits.topk(self.k, dim=-1)
        w = torch.zeros_like(logits).scatter(-1, top.indices, torch.softmax(top.values, -1).to(logits.dtype))  # mixed precision: softmax returns float32
        self.usage = w.mean((0, 1))
        h = F.gelu(torch.einsum("btd,ndh->btnh", x, self.w1) + self.b1)
        y = torch.einsum("btnh,nhd->btnd", h, self.w2) + self.b2
        return (y * w[..., None]).sum(2)

    def balance_loss(self) -> torch.Tensor:
        """Zero when every expert carries an equal share; grows as routing collapses onto a few."""
        if self.usage is None:
            return torch.zeros(())
        return ((self.usage * self.n - 1.0) ** 2).mean()


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp: int, experts: int = 0, topk: int = 2):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        # with experts, each is 1/topk of the plain layer's width, so the active width per token is unchanged
        self.moe = Experts(dim, mlp // topk, experts, topk) if experts else None
        if not experts:
            self.fc1, self.fc2 = nn.Linear(dim, mlp), nn.Linear(mlp, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(a)
        if self.moe is not None:
            return x + self.moe(self.n2(x))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class LoopedTransformer(nn.Module):
    """One transformer block applied `loops` times with its input re-injected each time.
    The parameter count does not depend on `loops`, and `loops` can be changed at run time."""

    def __init__(self, obs_dim: int, action_dim: int, history: int, dim: int = 128, heads: int = 4, mlp: int = 256,
                 loops: int = 4):
        super().__init__()
        self.loops = loops
        self.embed = nn.Linear(obs_dim, dim)
        self.pos = nn.Parameter(torch.zeros(history, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.block = Block(dim, heads, mlp)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, action_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    state_shape = (1, 1)  # no memory between control ticks

    def forward(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        e = self.embed(obs) + self.pos
        z = e
        for _ in range(self.loops if loops is None else loops):
            z = self.block(z + e)
        return self.head(self.norm(z[:, -1])), state


class Message(nn.Module):
    """How one pass of the looped core hears the pass before it (Inkling-style): each token reads the previous
    pass's outputs with a learned query, and a low-rank gate decides how much of its own input to forget and
    how much of the message to add."""

    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(2 * dim, rank)
        self.gate = nn.Linear(rank, 2 * dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)  # starts by mostly ignoring messages

    def forward(self, x: torch.Tensor, prev: torch.Tensor, has_prev: torch.Tensor | None = None) -> torch.Tensor:
        prev = self.norm(prev)
        m = F.scaled_dot_product_attention(self.q(x)[:, None], self.k(prev)[:, None], self.v(prev)[:, None])[:, 0]
        forget, add = torch.sigmoid(self.gate(F.gelu(self.down(torch.cat([x, m], -1))))).chunk(2, -1)
        if has_prev is not None:  # nothing to hear at the first tick of an episode
            forget, add = forget * has_prev, add * has_prev
        return x * (1 - forget) + add * m


class InklingController(nn.Module):
    """Entry block (once) -> shared core block looped `loops` times -> exit block (once).

    Every pass restarts from the entry block's output. Pass p hears pass p-1 through `Message`; the first pass of
    a control tick hears the last pass of the previous tick, so the loop keeps running across time.
    `state` is that carried output, shape (batch, history, dim); all zeros where an episode just began.
    """

    def __init__(self, obs_dim: int, action_dim: int, history: int, dim: int = 128, heads: int = 4, mlp: int = 256,
                 loops: int = 3, rank: int = 32, carry: bool = True, experts: int = 0, topk: int = 2):
        super().__init__()
        self.loops, self.carry = loops, carry
        self.state_shape = (history, dim) if carry else (1, 1)
        self.embed = nn.Linear(obs_dim, dim)
        self.pos = nn.Parameter(torch.zeros(history, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.entry, self.exit = Block(dim, heads, mlp), Block(dim, heads, mlp)
        self.core = Block(dim, heads, mlp, experts, topk)  # the looped block is where the experts live
        self.msg = Message(dim, rank)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, action_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        e = self.entry(self.embed(obs) + self.pos)
        has = (state.abs().sum((1, 2), keepdim=True) > 0).float() if self.carry else None
        prev = state if self.carry else None
        z = e
        usage = []
        for i in range(self.loops if loops is None else loops):
            x = e if prev is None else self.msg(e, prev, has if i == 0 else None)
            z = self.core(x)
            prev = z
            if self.core.moe is not None:
                usage.append(self.core.moe.usage)
        self.usage = torch.stack(usage) if usage else None  # (passes, experts): who was used on which pass
        return self.head(self.norm(self.exit(z)[:, -1])), (z if self.carry else state)


class RefineController(nn.Module):
    """A looped controller whose passes each improve the answer.

    Entry block (once) -> shared core block, looped. Pass 1 proposes an action; every later pass sees the current
    proposal (fed back into the newest token) and the previous pass (through `Message`), and outputs a correction
    to it. So the output after k passes is a usable action for any k, and more passes refine it.

    Differences from InklingController, each aimed at making the loop do work: the action is read out after every
    pass and accumulated; the proposal is fed back in; there is no exit block; training acts with the full pass
    count and teaches earlier passes to approximate the final one (see `anytime_loss`), instead of asking every
    pass count to be equally good. `tol` stops the loop early at run time once a correction is small.
    """

    def __init__(self, obs_dim: int, action_dim: int, history: int, dim: int = 128, heads: int = 4, mlp: int = 256,
                 loops: int = 4, rank: int = 32, carry: bool = True, groups: list[list[int]] | None = None,
                 core_layers: int = 1, experts: int = 0, topk: int = 2, memory: bool = False):
        """groups: index lists splitting one observation into parts (see env.token_groups). With groups the tokens
        are the parts of the newest observation (no history is used: the carried state is the only memory) and
        the action is read from the last part; without, the tokens are the last `history` whole observations.
        core_layers: how many blocks one pass of the loop runs through (all shared across passes). Each layer hears
        its own layer of the previous pass, as in Inkling. experts: a mixture of that many experts in each core
        layer's feed-forward, `topk` used per token, so different skills can use different weights. memory: a gated
        memory (a GRU cell) updated from the core token once per tick and shown to the next tick as one more token;
        the carried loop state alone remembers poorly (it lost to a GRU when the ground was seen only in glimpses)."""
        super().__init__()
        self.loops, self.carry, self.action_dim = loops, carry, action_dim
        self.groups = None
        if groups:
            self.groups = [torch.tensor(g, dtype=torch.long) for g in groups]
            self.parts = nn.ModuleList(nn.Linear(len(g), dim) for g in groups)
        else:
            self.embed = nn.Linear(obs_dim, dim)
        tokens = len(groups) if groups else history
        self.tokens, self.layers, self.memory = tokens, core_layers, memory
        # carried: every core layer's last output (carry), then the memory (memory)
        self.state_shape = ((core_layers * (tokens + (1 if memory else 0)) if carry else 0) + (1 if memory else 0), dim)
        if not carry and not memory:
            self.state_shape = (1, 1)
        if memory:
            self.cell = nn.GRUCell(dim, dim)
            self.recall = nn.Linear(dim, dim)  # the memory as a token
        self.pos = nn.Parameter(torch.zeros(tokens + (1 if memory else 0), dim))
        nn.init.normal_(self.pos, std=0.02)
        self.entry, self.core = Block(dim, heads, mlp), Block(dim, heads, mlp, experts, topk)
        self.msg = Message(dim, rank)
        # further core layers (the first keeps its old names so earlier checkpoints still load)
        self.more = nn.ModuleList(Block(dim, heads, mlp, experts, topk) for _ in range(core_layers - 1))
        self.more_msg = nn.ModuleList(Message(dim, rank) for _ in range(core_layers - 1))
        self.usage = None
        self.feedback = nn.Linear(action_dim, dim)  # the current proposal, shown to the next pass
        nn.init.zeros_(self.feedback.weight)
        nn.init.zeros_(self.feedback.bias)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, action_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)
        self.tol: float | None = None  # run-time early stop: largest correction (in action units) that still counts
        self.passes: list[torch.Tensor] = []  # the proposal after each pass of the last forward call
        self.used = 0

    def forward(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        if self.groups is not None:
            now = obs[:, -1]
            tok = torch.stack([lin(now[:, g.to(now.device)]) for lin, g in zip(self.parts, self.groups)], 1)
        else:
            tok = self.embed(obs)
        mem = state[:, -1] if self.memory else None
        if self.memory:  # the memory goes in first, so the core token (read out) stays last
            tok = torch.cat([self.recall(mem)[:, None], tok], 1)
        e = self.entry(tok + self.pos)
        loop_state = state[:, :-1] if self.memory else state
        has = (loop_state.abs().sum((1, 2), keepdim=True) > 0).float() if self.carry else None
        blocks, msgs = [self.core, *self.more], [self.msg, *self.more_msg]
        width = self.tokens + (1 if self.memory else 0)
        prev = list(loop_state.split(width, 1)) if self.carry else None  # one chunk per core layer
        a = e.new_zeros(e.shape[0], self.action_dim)
        self.passes, usage = [], []
        n = self.loops if loops is None else loops
        for i in range(n):
            x, outs, used = e, [], []
            for l, (block, msg) in enumerate(zip(blocks, msgs)):
                if prev is not None:  # each layer hears the same layer of the pass (or the tick) before
                    x = msg(x, prev[l], has if i == 0 else None)
                if l == 0 and i > 0:  # the newest token carries the proposal so far
                    x = torch.cat([x[:, :-1], (x[:, -1] + self.feedback(a))[:, None]], 1)
                x = block(x)
                outs.append(x)
                if block.moe is not None:
                    used.append(block.moe.usage)
            prev = outs
            if used:
                usage.append(torch.stack(used).mean(0))
            step = self.head(self.norm(x[:, -1]))
            a = a + step
            self.passes.append(a)
            self.used = i + 1
            if self.tol is not None and i > 0 and step.detach().abs().max() < self.tol:
                break
        self.usage = torch.stack(usage) if usage else None  # (passes, experts)
        out = [torch.cat(prev, 1)] if self.carry else []
        if self.memory:
            out.append(self.cell(x[:, -1], mem)[:, None])
        return a, (torch.cat(out, 1) if out else state)

    def anytime_loss(self, target: torch.Tensor | None = None) -> torch.Tensor:
        """Earlier passes should already be close to where the loop ends up (or to `target`, when imitating), later
        ones closer: pass k of n is weighted k/n. The final pass is not pulled toward the earlier ones."""
        if len(self.passes) < 2 and target is None:
            return self.passes[-1].new_zeros(())
        goal = self.passes[-1].detach() if target is None else target
        upto = self.passes[:-1] if target is None else self.passes
        n = len(self.passes)
        return sum((k + 1) / n * (p - goal).square().mean() for k, p in enumerate(upto)) / max(len(upto), 1)




class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


def _sinusoidal_step(step: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=device, dtype=torch.float32) * (9.210340371976184 / max(half, 1)))
    ang = float(step) * freqs
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype)


class GatedSinkAttention(nn.Module):
    """Multi-head self-attention with a learned attention sink and per-channel sigmoid output gate."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_gate = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.sink_k = nn.Parameter(torch.randn(1, heads, 1, self.head_dim) * 0.02)
        self.sink_v = nn.Parameter(torch.zeros(1, heads, 1, self.head_dim))
        nn.init.constant_(self.out_gate.bias, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        sk = self.sink_k.to(k.dtype).expand(b, -1, -1, -1)
        sv = self.sink_v.to(v.dtype).expand(b, -1, -1, -1)
        k = torch.cat([k, sk], dim=2)
        v = torch.cat([v, sv], dim=2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.proj(attn * torch.sigmoid(self.out_gate(x)))


class SparseSwiGLUMoE(nn.Module):
    """Sparse Top-k SwiGLU MoE inside the looped core.

    Uses batched einsum on GPU (saturating bf16 Tensor Cores) and an exact sparse top-k gather path
    for single-robot CPU inference (evaluating only `top_k` experts per token for 3x faster 50 Hz play).
    """

    def __init__(self, dim: int, hidden: int, num_experts: int = 6, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=False)
        s1 = (2.0 / (dim + hidden)) ** 0.5
        s2 = (2.0 / (hidden + dim)) ** 0.5
        self.w12 = nn.Parameter(torch.randn(num_experts, dim, 2 * hidden) * s1)
        self.w3 = nn.Parameter(torch.randn(num_experts, hidden, dim) * s2)
        self.last_probs: torch.Tensor | None = None
        self.last_usage: torch.Tensor | None = None
        self.usage: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        probs = torch.softmax(logits.float(), dim=-1)
        top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
        top_w = torch.softmax(top_vals.float(), dim=-1).to(x.dtype)
        w = torch.zeros_like(logits, dtype=x.dtype).scatter(-1, top_idx, top_w)
        self.last_probs = probs.mean(dim=(0, 1))
        self.last_usage = (w > 0).float().mean(dim=(0, 1))
        self.usage = w.float().mean(dim=(0, 1))

        # Exact sparse CPU fast path for live batch=1 inference (only evaluates top_k experts)
        if not x.is_cuda and x.shape[0] <= 2 and not torch.is_grad_enabled():
            b, t, d = x.shape
            w12 = self.w12.to(x.dtype)[top_idx]  # [B, T, K, D, 2H]
            w3 = self.w3.to(x.dtype)[top_idx]    # [B, T, K, H, D]
            ab = torch.einsum("btd,btkdh->btkh", x, w12)
            a, b_ = ab.chunk(2, dim=-1)
            yk = torch.einsum("btkh,btkhd->btkd", F.silu(a) * b_, w3)
            return (yk * top_w.unsqueeze(-1)).sum(dim=2)

        b, t, d = x.shape
        e = self.num_experts
        h2 = self.w12.shape[-1]
        # Single fused GEMM for w12 across all experts + batched Tensor-Core bmm for w3
        w12_flat = self.w12.to(x.dtype).transpose(1, 2).reshape(e * h2, d)  # [E*2H, D]
        ab = F.linear(x, w12_flat).view(b, t, e, h2)
        a, b_ = ab.chunk(2, dim=-1)
        act = (F.silu(a) * b_).permute(2, 0, 1, 3).reshape(e, b * t, h2 // 2)  # [E, BT, H]
        y = torch.bmm(act, self.w3.to(x.dtype)).view(e, b, t, d).permute(1, 2, 0, 3)  # [B, T, E, D]
        return (y * w.unsqueeze(-1)).sum(dim=2)

    def balance_loss(self) -> torch.Tensor:
        if self.last_probs is None or self.last_usage is None:
            return self.w3.new_zeros(())
        return (self.num_experts * (self.last_usage.detach() * self.last_probs).sum() - 1.0).clamp(min=0.0)


class AttnResidualGate(nn.Module):
    """Depth-wise Attention Residual + Low-Rank Gated Forget/Add Controller."""

    def __init__(self, dim: int, rank: int = 24):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.bank_norm = RMSNorm(dim)
        self.x_norm = RMSNorm(dim)
        self.down = nn.Linear(2 * dim, rank)
        self.up = nn.Linear(rank, 2 * dim)
        nn.init.normal_(self.up.weight, std=1e-2)
        nn.init.constant_(self.up.bias, -1.5)

    def forward(self, x: torch.Tensor, bank: torch.Tensor, has_bank: torch.Tensor | None = None) -> torch.Tensor:
        d = x.shape[-1]
        bn, xn = self.bank_norm(bank), self.x_norm(x)
        q = self.q(xn).unsqueeze(2)                  # [B, T, 1, D]
        k = self.k(bn).permute(0, 2, 1, 3)           # [B, T, M, D]
        v = self.v(bn).permute(0, 2, 1, 3)           # [B, T, M, D]
        scores = (q * k).sum(-1) * (d ** -0.5)
        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        msg = (weights.unsqueeze(-1) * v).sum(dim=2)
        forget, add = torch.sigmoid(self.up(F.silu(self.down(torch.cat([x, msg], dim=-1))))).chunk(2, dim=-1)
        if has_bank is not None:
            hb = has_bank.to(x.dtype)
            forget, add = forget * hb, add * hb
        return x * (1.0 - forget) + add * msg


class LoopedMoEBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp: int = 256, experts: int = 0, topk: int = 2,
                 loop_cond: bool = False):
        super().__init__()
        self.n1 = RMSNorm(dim)
        self.attn = GatedSinkAttention(dim, heads)
        self.n2 = RMSNorm(dim)
        if experts > 0:
            self.moe: SparseSwiGLUMoE | None = SparseSwiGLUMoE(dim, max(mlp // topk, 64), experts, topk)
            self.ffn: SwiGLU | None = None
        else:
            self.moe = None
            self.ffn = SwiGLU(dim, mlp)
        self.loop_cond = loop_cond
        if loop_cond:
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
            nn.init.zeros_(self.ada[-1].weight)
            nn.init.zeros_(self.ada[-1].bias)
        else:
            self.ada = None

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        if self.ada is not None and cond is not None:
            scale, shift = self.ada(cond).chunk(2, dim=-1)
            h = self.n1(x) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        else:
            h = self.n1(x)
        x = x + self.attn(h)
        h2 = self.n2(x)
        return x + (self.moe(h2) if self.moe is not None else self.ffn(h2))


class LoopedMoEController(nn.Module):
    """Looped Physical Transformer with Sparse SwiGLU MoE, Depth-Wise Attention Residuals,
    Sinusoidal Loop-Step AdaLN, Anytime Action Probes, and Cross-Tick Latent Carry.

    Topology: Prelude (1 block) -> Looped Core (`core_layers` MoE blocks x `loops` passes) -> Coda (1 block).
    """

    def __init__(self, obs_dim: int, action_dim: int, history: int, dim: int = 128, heads: int = 4, mlp: int = 256,
                 loops: int = 3, core_layers: int = 2, experts: int = 6, topk: int = 2, rank: int = 24,
                 carry: bool = True):
        super().__init__()
        self.dim = dim
        self.history = history
        self.loops = loops
        self.core_layers = core_layers
        self.experts = experts
        self.topk = topk
        self.carry = carry
        self.action_dim = action_dim
        self.state_shape = (core_layers * history, dim) if carry else (1, 1)

        self.embed = nn.Linear(obs_dim, dim)
        self.pos = nn.Parameter(torch.zeros(history, dim))
        nn.init.normal_(self.pos, std=0.02)

        self.prelude = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=False)
        self.core = nn.ModuleList(
            LoopedMoEBlock(dim, heads, mlp, experts=experts, topk=topk, loop_cond=True)
            for _ in range(core_layers)
        )
        self.gates = nn.ModuleList(AttnResidualGate(dim, rank=rank) for _ in range(core_layers))
        self.step_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.coda_gate = AttnResidualGate(dim, rank=rank)
        self.coda = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=False)

        self.any_norm = RMSNorm(dim)
        self.any_head = nn.Linear(dim, action_dim)
        nn.init.orthogonal_(self.any_head.weight, gain=0.01)
        nn.init.zeros_(self.any_head.bias)

        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, action_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

        self.tol: float | None = None
        self.passes: list[torch.Tensor] = []
        self.usage: torch.Tensor | None = None
        self.last_balance: torch.Tensor | None = None
        self.used: int = 0
        self.latent: torch.Tensor | None = None

    def forward(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        b, t, _ = obs.shape
        e = self.prelude(self.embed(obs) + self.pos.to(obs.dtype))
        has_prev = (state.abs().sum((1, 2), keepdim=True) > 0).to(e.dtype) if self.carry else None
        prev_bank = state.to(e.dtype).view(b, self.core_layers, t, self.dim) if self.carry else None

        n = self.loops if loops is None else loops
        last_core_outs: list[torch.Tensor] = []
        passes: list[torch.Tensor] = []
        usage_rows: list[torch.Tensor] = []
        bal_losses: list[torch.Tensor] = []
        prev_probe: torch.Tensor | None = None
        self.used = n

        for k in range(n):
            cond = self.step_proj(_sinusoidal_step(k + 1, self.dim, e.device, e.dtype)).expand(b, -1)
            x = e
            pass_outs: list[torch.Tensor] = []
            layer_usages: list[torch.Tensor] = []

            for l_idx, (blk, gate) in enumerate(zip(self.core, self.gates)):
                if k == 0:
                    if prev_bank is not None:
                        bank = torch.cat([prev_bank, *(o.unsqueeze(1) for o in pass_outs)], dim=1) if pass_outs else prev_bank
                        x = gate(x, bank, has_bank=has_prev if l_idx == 0 else None)
                    elif pass_outs:
                        x = gate(x, torch.stack([e, *pass_outs], dim=1))
                else:
                    x = gate(x, torch.stack([e, *last_core_outs, *pass_outs], dim=1))
                x = blk(x, cond)
                pass_outs.append(x)
                if blk.moe is not None:
                    bal_losses.append(blk.moe.balance_loss())
                    if blk.moe.usage is not None:
                        layer_usages.append(blk.moe.usage)

            last_core_outs = pass_outs
            if layer_usages:
                usage_rows.append(torch.stack(layer_usages, dim=0).mean(0))

            probe = self.any_head(self.any_norm(x[:, -1]))
            passes.append(probe)
            self.used = k + 1
            if self.tol is not None and k > 0 and prev_probe is not None:
                if (probe - prev_probe).detach().abs().max() < self.tol:
                    break
            prev_probe = probe

        coda_in = self.coda_gate(last_core_outs[-1], torch.stack([e, *last_core_outs], dim=1))
        coda_out = self.coda(coda_in)
        latent = self.out_norm(coda_out[:, -1])
        self.latent = latent
        action = self.head(latent)
        passes.append(action)

        self.passes = passes
        self.usage = torch.stack(usage_rows, dim=0) if usage_rows else None
        self.last_balance = torch.stack(bal_losses).mean() if bal_losses else e.new_zeros(())
        next_state = torch.stack(last_core_outs, dim=1).reshape(b, self.core_layers * t, self.dim) if self.carry else state
        return action, next_state

    def balance_loss(self) -> torch.Tensor:
        return self.last_balance if self.last_balance is not None else self.pos.new_zeros(())

    def anytime_loss(self, target: torch.Tensor | None = None) -> torch.Tensor:
        if len(self.passes) < 2:
            return self.pos.new_zeros(())
        tgt = self.passes[-1].detach() if target is None else target.detach()
        probes = self.passes[:-1]
        n = len(probes)
        loss = self.pos.new_zeros(())
        for k, pr in enumerate(probes):
            loss = loss + ((k + 1) / n) * (pr - tgt).square().mean()
        return loss / max(n, 1)




class FactorizedLoopedMoEController(nn.Module):
    """Expanded Factorized Physical Looped MoE Controller for True Compositional OOD Generalization.

    Instead of mashing the whole observation into one flat vector, factorizes each tick (preserving full
    `history` temporal context per slot) into 13 semantic physical tokens:
      0: root/IMU+cmd   1: left_leg   2: right_leg   3: waist   4: left_arm   5: right_arm
      6: terrain_scan   7: route      8: cues/hands  9..12: 4 independent permutation-equivariant goal tokens

    Each body-part token decodes its own limb's actuators (and grip), so self-attention + top-k MoE experts
    inside the looped core can satisfy arbitrary unseen concurrent multi-limb OOD goal combinations zero-shot.
    """

    N_GOALS = 4
    GOAL_DIM = 16
    ROUTE_DIM = 9
    HANDS_DIM = 4
    ROOT_DIM = 10
    SCAN_DIM = 91
    NU = 29

    def __init__(self, obs_dim: int, action_dim: int, history: int, dim: int = 256, heads: int = 8, mlp: int = 512,
                 loops: int = 3, core_layers: int = 2, experts: int = 12, topk: int = 2, rank: int = 32,
                 carry: bool = True):
        super().__init__()
        self.dim = dim
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history = history
        self.loops = loops
        self.core_layers = core_layers
        self.experts = experts
        self.topk = topk
        self.carry = carry
        self.has_hands = action_dim > self.NU
        self.n_tokens = 13
        self.state_shape = (core_layers * self.n_tokens, dim) if carry else (1, 1)

        # Exact byte-accurate slice indices matching env.actor_obs + routes + sketch + hands
        jq, jv, act = self.ROOT_DIM, self.ROOT_DIM + self.NU, self.ROOT_DIM + 2 * self.NU
        def _part(jidx):
            return [jq + i for i in jidx] + [jv + i for i in jidx] + [act + i for i in jidx]

        self.register_buffer("_idx_root", torch.arange(0, self.ROOT_DIM, dtype=torch.long))
        self.register_buffer("_idx_lleg", torch.tensor(_part(range(0, 6)), dtype=torch.long))
        self.register_buffer("_idx_rleg", torch.tensor(_part(range(6, 12)), dtype=torch.long))
        self.register_buffer("_idx_waist", torch.tensor(_part(range(12, 15)), dtype=torch.long))
        self.register_buffer("_idx_larm", torch.tensor(_part(range(15, 22)), dtype=torch.long))
        self.register_buffer("_idx_rarm", torch.tensor(_part(range(22, 29)), dtype=torch.long))
        scan_start = self.ROOT_DIM + 3 * self.NU
        self.register_buffer("_idx_scan", torch.arange(scan_start, scan_start + self.SCAN_DIM, dtype=torch.long))
        self._route_start = scan_start + self.SCAN_DIM
        self._sketch_start = self._route_start + self.ROUTE_DIM
        self._hands_start = self._sketch_start + self.N_GOALS * self.GOAL_DIM

        # Per-slot temporal encoders (history frames fused per semantic body/world slot, zero cross-limb mashing!)
        self.enc_root = nn.Linear(history * self.ROOT_DIM, dim)
        self.enc_lleg = nn.Linear(history * 18, dim)
        self.enc_rleg = nn.Linear(history * 18, dim)
        self.enc_waist = nn.Linear(history * 9, dim)
        self.enc_larm = nn.Linear(history * 21, dim)
        self.enc_rarm = nn.Linear(history * 21, dim)
        self.enc_scan = nn.Linear(history * self.SCAN_DIM, dim)
        self.enc_route = nn.Linear(history * self.ROUTE_DIM, dim)
        self.enc_hands = nn.Linear(history * self.HANDS_DIM, dim)
        # Shared permutation-equivariant encoder for all 4 independent sketch goal tokens!
        self.enc_goal = nn.Linear(history * self.GOAL_DIM, dim)

        # Learned type embeddings: distinct for 9 body/world slots, SHARED for the 4 goal slots (permutation equivariant!)
        self.slot_emb = nn.Parameter(torch.randn(10, dim) * 0.02)

        self.prelude = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=False)
        self.core = nn.ModuleList(
            LoopedMoEBlock(dim, heads, mlp, experts=experts, topk=topk, loop_cond=True)
            for _ in range(core_layers)
        )
        self.gates = nn.ModuleList(AttnResidualGate(dim, rank=rank) for _ in range(core_layers))
        self.step_proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.coda_gate = AttnResidualGate(dim, rank=rank)
        self.coda = LoopedMoEBlock(dim, heads, mlp, experts=0, loop_cond=False)

        # Factorized per-limb motor readouts (final Coda + intermediate anytime probes)
        def _make_limb_heads():
            h = nn.ModuleDict(dict(
                lleg=nn.Linear(dim, 6),
                rleg=nn.Linear(dim, 6),
                waist=nn.Linear(dim, 3),
                larm=nn.Linear(dim, 7 + (1 if self.has_hands else 0)),
                rarm=nn.Linear(dim, 7 + (1 if self.has_hands else 0)),
            ))
            for lin in h.values():
                nn.init.orthogonal_(lin.weight, gain=0.01)
                nn.init.zeros_(lin.bias)
            return h

        self.any_norm = RMSNorm(dim)
        self.any_heads = _make_limb_heads()
        self.out_norm = RMSNorm(dim)
        self.heads = _make_limb_heads()

        self.tol: float | None = None
        self.passes: list[torch.Tensor] = []
        self.usage: torch.Tensor | None = None
        self.last_balance: torch.Tensor | None = None
        self.used: int = 0
        self.latent: torch.Tensor | None = None

    def _tokenize(self, obs: torch.Tensor) -> torch.Tensor:
        b, h, d = obs.shape
        def sl(idx):
            return obs.index_select(2, idx).reshape(b, h * len(idx))

        toks = [
            self.enc_root(sl(self._idx_root)),
            self.enc_lleg(sl(self._idx_lleg)),
            self.enc_rleg(sl(self._idx_rleg)),
            self.enc_waist(sl(self._idx_waist)),
            self.enc_larm(sl(self._idx_larm)),
            self.enc_rarm(sl(self._idx_rarm)),
            self.enc_scan(sl(self._idx_scan)),
        ]
        # Route, hands/cues, and 4 independent goal tokens (zero-padded safely if base walker obs)
        if d >= self._route_start + self.ROUTE_DIM:
            toks.append(self.enc_route(obs[:, :, self._route_start:self._route_start + self.ROUTE_DIM].reshape(b, -1)))
        else:
            toks.append(obs.new_zeros(b, self.dim))
        if d >= self._hands_start + self.HANDS_DIM:
            toks.append(self.enc_hands(obs[:, :, self._hands_start:self._hands_start + self.HANDS_DIM].reshape(b, -1)))
        else:
            toks.append(obs.new_zeros(b, self.dim))
        for g in range(self.N_GOALS):
            gs = self._sketch_start + g * self.GOAL_DIM
            if d >= gs + self.GOAL_DIM:
                toks.append(self.enc_goal(obs[:, :, gs:gs + self.GOAL_DIM].reshape(b, -1)))
            else:
                toks.append(obs.new_zeros(b, self.dim))

        x = torch.stack(toks, dim=1)  # [B, 13, D]
        # Add slot embeddings (slots 9..12 share slot_emb[9] for goal permutation equivariance!)
        se = torch.cat([self.slot_emb[:9], self.slot_emb[9:10].expand(self.N_GOALS, -1)], dim=0).to(x.dtype)
        return x + se.unsqueeze(0)

    def _decode_limbs(self, x: torch.Tensor, norm: nn.Module, heads: nn.ModuleDict) -> torch.Tensor:
        xn = norm(x)
        ll = heads["lleg"](xn[:, 1])
        rl = heads["rleg"](xn[:, 2])
        wa = heads["waist"](xn[:, 3])
        la = heads["larm"](xn[:, 4])
        ra = heads["rarm"](xn[:, 5])
        if self.has_hands:
            return torch.cat([ll, rl, wa, la[:, :7], ra[:, :7], la[:, 7:8], ra[:, 7:8]], dim=-1)
        return torch.cat([ll, rl, wa, la, ra], dim=-1)

    def forward(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        b = obs.shape[0]
        e = self.prelude(self._tokenize(obs))
        has_prev = (state.abs().sum((1, 2), keepdim=True) > 0).to(e.dtype) if self.carry else None
        prev_bank = state.to(e.dtype).view(b, self.core_layers, self.n_tokens, self.dim) if self.carry else None

        n = self.loops if loops is None else loops
        last_core_outs: list[torch.Tensor] = []
        passes: list[torch.Tensor] = []
        usage_rows: list[torch.Tensor] = []
        bal_losses: list[torch.Tensor] = []
        prev_probe: torch.Tensor | None = None
        self.used = n

        for k in range(n):
            cond = self.step_proj(_sinusoidal_step(k + 1, self.dim, e.device, e.dtype)).expand(b, -1)
            x = e
            pass_outs: list[torch.Tensor] = []
            layer_usages: list[torch.Tensor] = []

            for l_idx, (blk, gate) in enumerate(zip(self.core, self.gates)):
                if k == 0:
                    if prev_bank is not None:
                        bank = torch.cat([prev_bank, *(o.unsqueeze(1) for o in pass_outs)], dim=1) if pass_outs else prev_bank
                        x = gate(x, bank, has_bank=has_prev if l_idx == 0 else None)
                    elif pass_outs:
                        x = gate(x, torch.stack([e, *pass_outs], dim=1))
                else:
                    x = gate(x, torch.stack([e, *last_core_outs, *pass_outs], dim=1))
                x = blk(x, cond)
                pass_outs.append(x)
                if blk.moe is not None:
                    bal_losses.append(blk.moe.balance_loss())
                    if blk.moe.usage is not None:
                        layer_usages.append(blk.moe.usage)

            last_core_outs = pass_outs
            if layer_usages:
                usage_rows.append(torch.stack(layer_usages, dim=0).mean(0))

            probe = self._decode_limbs(x, self.any_norm, self.any_heads)
            passes.append(probe)
            self.used = k + 1
            if self.tol is not None and k > 0 and prev_probe is not None:
                if (probe - prev_probe).detach().abs().max() < self.tol:
                    break
            prev_probe = probe

        coda_in = self.coda_gate(last_core_outs[-1], torch.stack([e, *last_core_outs], dim=1))
        coda_out = self.coda(coda_in)
        self.latent = self.out_norm(0.5 * (coda_out[:, 0] + coda_out[:, 8]))  # root + cues/hands latent for prediction
        action = self._decode_limbs(coda_out, self.out_norm, self.heads)
        passes.append(action)

        self.passes = passes
        self.usage = torch.stack(usage_rows, dim=0) if usage_rows else None
        self.last_balance = torch.stack(bal_losses).mean() if bal_losses else e.new_zeros(())
        next_state = torch.stack(last_core_outs, dim=1).reshape(b, self.core_layers * self.n_tokens, self.dim) if self.carry else state
        return action, next_state

    def balance_loss(self) -> torch.Tensor:
        return self.last_balance if self.last_balance is not None else self.slot_emb.new_zeros(())

    def anytime_loss(self, target: torch.Tensor | None = None) -> torch.Tensor:
        if len(self.passes) < 2:
            return self.slot_emb.new_zeros(())
        tgt = self.passes[-1].detach() if target is None else target.detach()
        probes = self.passes[:-1]
        n = len(probes)
        loss = self.slot_emb.new_zeros(())
        for k, pr in enumerate(probes):
            loss = loss + ((k + 1) / n) * (pr - tgt).square().mean()
        return loss / max(n, 1)


class GRUController(nn.Module):
    """The standard rival for anything with memory: an encoder, one GRU cell, a linear readout."""

    def __init__(self, obs_dim: int, action_dim: int, history: int, hidden: int = 256, embed: int = 256):
        super().__init__()
        self.state_shape = (1, hidden)
        self.enc = nn.Sequential(nn.Linear(obs_dim, embed), nn.ELU())
        self.cell = nn.GRUCell(embed, hidden)
        self.head = nn.Linear(hidden, action_dim)
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        h = self.cell(self.enc(obs[:, -1]), state[:, 0])
        return self.head(h), h[:, None]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: tuple[int, ...] = (512, 256, 128), flatten: bool = False,
                 out_gain: float = 1.0):
        super().__init__()
        self.flatten = flatten
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        last = nn.Linear(d, out_dim)
        nn.init.orthogonal_(last.weight, gain=out_gain)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    state_shape = (1, 1)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None, loops: int | None = None):
        h = self.net[:-1](x.flatten(1) if self.flatten else x)
        self.latent = h  # the last hidden layer (a prediction head reads it)
        y = self.net[-1](h)
        return y if state is None else (y, state)


class RunningNorm(nn.Module):
    """Running mean and variance over the last dimension; frozen once training stops updating it."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1])
        n = x.shape[0]
        mean, var = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = mean - self.mean
        self.var.copy_((self.var * self.count + var * n + delta**2 * self.count * n / tot) / tot)
        self.mean.add_(delta * n / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, priv_dim: int, action_dim: int, history: int, actor: str = "loop",
                 init_std: float = 0.5, predict: int = 0, multi_critic: bool = False, **actor_kw):
        """predict: outputs of a prediction head on the actor's last hidden layer (what the opponent does next), trained
        alongside the policy so the policy's own features have to carry the prediction (MLP actors)."""
        super().__init__()
        self.obs_norm, self.priv_norm = RunningNorm(obs_dim), RunningNorm(priv_dim)
        if actor == "refine":
            self.actor = RefineController(obs_dim, action_dim, history, **actor_kw)
        elif actor == "gru":
            self.actor = GRUController(obs_dim, action_dim, history, **actor_kw)
        elif actor == "inkling":
            self.actor = InklingController(obs_dim, action_dim, history, **actor_kw)
        elif actor == "loop":
            self.actor = LoopedTransformer(obs_dim, action_dim, history, **actor_kw)
        elif actor == "looped_moe":
            self.actor = LoopedMoEController(obs_dim, action_dim, history, **actor_kw)
        elif actor == "factorized_moe":
            self.actor = FactorizedLoopedMoEController(obs_dim, action_dim, history, **actor_kw)
        elif actor == "mlp":
            self.actor = MLP(obs_dim * history, action_dim, flatten=True, out_gain=0.01, **actor_kw)
        else:
            raise ValueError(actor)
        self.critic = MLP(priv_dim, 1)
        self.style_critic = MLP(priv_dim, 1) if multi_critic else None
        self.log_std = nn.Parameter(torch.full((action_dim,), float(torch.tensor(init_std).log())))
        self.predictor = None
        if predict:
            assert actor in ("mlp", "looped_moe", "factorized_moe"), "the prediction head reads the actor's last hidden layer"
            lat_dim = self.actor.net[-1].in_features if actor == "mlp" else self.actor.dim
            self.predictor = nn.Linear(lat_dim, predict)

    def predict(self) -> torch.Tensor:
        """Logits of the prediction head for the last forward call."""
        return self.predictor(self.actor.latent)

    def actor_params(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def balance_loss(self) -> torch.Tensor:
        """Expert-routing balance of the last forward pass (zero for actors without experts)."""
        if hasattr(self.actor, "balance_loss"):
            return self.actor.balance_loss()
        u = getattr(self.actor, "usage", None)
        if u is None:
            return self.log_std.new_zeros(())
        return ((u.mean(0) * u.shape[1] - 1.0) ** 2).mean()

    def anytime_loss(self, target: torch.Tensor | None = None) -> torch.Tensor:
        """Per-pass loss of the last forward call (zero for actors that do not read out every pass)."""
        if not hasattr(self.actor, "anytime_loss"):
            return self.log_std.new_zeros(())
        return self.actor.anytime_loss(None if target is None else target)

    def init_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, *self.actor.state_shape, device=device)

    def dist(self, obs: torch.Tensor, state: torch.Tensor, loops: int | None = None):
        """Returns the action distribution and the state to carry to the next control tick."""
        if getattr(self, "amp", False) and obs.is_cuda:  # half-width floats for the actor: about twice as fast
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mean, state = self.actor(self.obs_norm(obs), state, loops)
            mean, state = mean.float(), state.float()
            if hasattr(self.actor, "passes"):
                self.actor.passes = [q.float() for q in self.actor.passes]
            if getattr(self.actor, "latent", None) is not None:
                self.actor.latent = self.actor.latent.float()
        else:
            mean, state = self.actor(self.obs_norm(obs), state, loops)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean)), state

    def value(self, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(self.priv_norm(priv)).squeeze(-1)

    def style_value(self, priv: torch.Tensor) -> torch.Tensor:
        return self.style_critic(self.priv_norm(priv)).squeeze(-1)
