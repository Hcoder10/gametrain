"""A looped planner: a transformer core, applied again and again, that works a route out by itself.

Tokens are the block columns of a patch (standing height, headroom, exposure, which one is the goal). Each token
attends only to the columns a single move could reach, with the offset and height difference to each as part of
the attention. The model has three parts, as in other looped models:

    entry   one pass of ordinary blocks that looks at the terrain and decides which moves the body can make
            (a head trained against the planner's own move table);
    core    one or more blocks with shared weights, looped. One pass carries "I know how to get to the goal" one
            move outward, so a route of n moves needs about n passes: the number of passes is the planning depth,
            and it is chosen at run time;
    readout after any pass, each token says whether it knows a way yet and which neighbour to move to. The second
            is a pointer over its neighbours, so nothing in the output depends on how long routes were in training.

`shared=False` is the usual alternative: the same core blocks with separate weights, a fixed number deep.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

RADIUS = 5  # blocks: the longest move (a jump down) spans this many columns
REL = 6  # numbers describing a neighbour: offset (2), height difference, its headroom, my headroom, and how far
# the ground between us rises above me (what a jump has to clear)


def between(height: torch.Tensor, valid: torch.Tensor, sx: int, sz: int, radius: int = RADIUS) -> torch.Tensor:
    """For every token and neighbour slot: the highest ground on the straight line between the two columns, minus
    the token's own height (blocks; -6 where nothing is in between). height, valid: [..., N]. Returns [..., N, W]."""
    h = torch.where(valid > 0, height, torch.full_like(height, -1e3)).reshape(*height.shape[:-1], sx, sz)
    pad = torch.nn.functional.pad(h, (radius, radius, radius, radius), value=-1e3)
    out = []
    for dx in range(-radius, radius + 1):
        for dz in range(-radius, radius + 1):
            steps = max(abs(dx), abs(dz))
            top = torch.full_like(h, -1e3)
            for k in range(1, steps):  # the columns strictly between
                ox, oz = round(dx * k / steps), round(dz * k / steps)
                top = torch.maximum(top, pad[..., radius + ox:radius + ox + sx, radius + oz:radius + oz + sz])
            out.append((top - h).clamp(-6, 6).reshape(*height.shape[:-1], sx * sz))
    return torch.stack(out, -1)


def neighbours(sx: int, sz: int, radius: int = RADIUS) -> tuple[torch.Tensor, torch.Tensor]:
    """For a grid of sx * sz tokens: every token's neighbours within `radius` columns, as indices [N, W] (-1 where
    the grid ends), and the offsets [W, 2] in blocks."""
    off = torch.tensor([(dx, dz) for dx in range(-radius, radius + 1) for dz in range(-radius, radius + 1)])
    x, z = torch.arange(sx * sz) // sz, torch.arange(sx * sz) % sz
    nx, nz = x[:, None] + off[None, :, 0], z[:, None] + off[None, :, 1]
    ok = (nx >= 0) & (nx < sx) & (nz >= 0) & (nz < sz)
    return torch.where(ok, nx * sz + nz, torch.full_like(nx, -1)), off


class LocalBlock(nn.Module):
    """Attention over each token's neighbours, biased by where the neighbour is (and, in the core, by whether moving
    there is possible), then a feed-forward layer."""

    def __init__(self, dim: int, heads: int, edge: int = 32):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.o = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.bias = nn.Sequential(nn.Linear(REL + 1, edge), nn.GELU(), nn.Linear(edge, heads))
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, nbr, rel, mask):
        """x [B, N, D]; nbr [N, W] neighbour indices (clamped); rel [B, N, W, REL + 1]; mask [B, N, W] true where
        a neighbour exists."""
        B, N, D = x.shape
        h = self.n1(x)
        q = self.q(h).view(B, N, 1, self.heads, -1)
        k = self.k(h)[:, nbr].view(B, N, nbr.shape[1], self.heads, -1)
        v = self.v(h)[:, nbr].view(B, N, nbr.shape[1], self.heads, -1)
        s = (q * k).sum(-1) / k.shape[-1] ** 0.5 + self.bias(rel)
        s = s.masked_fill(~mask[..., None], -1e4)
        a = torch.softmax(s, 2)
        x = x + self.o((a[..., None] * v).sum(2).reshape(B, N, D))
        return x + self.ff(self.n2(x))


class Planner(nn.Module):
    """shared=True: the core is looped (`passes` may be anything at run time). shared=False: `depth` separate cores."""

    def __init__(self, dim: int = 64, heads: int = 4, shared: bool = True, depth: int = 8, entry: int = 1, core: int = 1):
        super().__init__()
        self.shared, self.depth, self.core = shared, depth, core
        self.embed = nn.Linear(5, dim)
        self.body = nn.Linear(5, dim)  # what the body can do (reach.Limits.vector)
        self.entry = nn.ModuleList(LocalBlock(dim, heads) for _ in range(entry))
        self.enorm = nn.LayerNorm(dim)
        self.mq, self.mk = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.mbias = nn.Sequential(nn.Linear(REL + 5, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 1))
        self.blocks = nn.ModuleList(LocalBlock(dim, heads) for _ in range(core * (1 if shared else depth)))
        self.norm = nn.LayerNorm(dim)
        self.state = nn.LayerNorm(dim) if shared else nn.Identity()
        self.known = nn.Linear(dim, 1)
        self.pq, self.pk = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.pbias = nn.Sequential(nn.Linear(REL + 1, 32), nn.GELU(), nn.Linear(32, 1))

    def _core(self, x, e, i, idx, rel, there):
        for j in range(self.core):
            block = self.blocks[j if self.shared else i * self.core + j]
            x = block(x + e if self.shared and j == 0 else x, idx, rel, there)  # a looped core is shown the problem every pass
        return self.state(x)  # ... and its state is normalised, so it cannot grow without end

    def forward(self, feats, goal, nbr, off, passes: int, every: bool = True, warm: int = 0, shape: tuple[int, int] | None = None,
                body: torch.Tensor | None = None, given: torch.Tensor | None = None):
        """feats [B, N, 4] (height, headroom, exposure, valid); goal [B] token index. Returns (moves, outs): move
        logits [B, N, W] (can the body go from each token to each neighbour), and for each pass (or only the
        last) the known logits [B, N] and pointer log-probabilities over neighbours [B, N, W]. warm: looped only,
        that many passes are run first without gradients or outputs, so deep pass counts can be trained at the
        cost of a few."""
        B, N, _ = feats.shape
        idx = nbr.clamp(min=0)
        there = (nbr >= 0)[None] & (feats[:, idx, 3] > 0) & (feats[..., 3] > 0)[..., None]
        dh = (feats[:, idx, 0] - feats[..., 0:1]).clamp(-6, 6)
        o = off.to(feats.device).float()[None, None].expand(B, N, -1, -1)
        mine = feats[..., 1, None, None].expand(B, N, o.shape[2], 1)
        sx = shape[0] if shape else int(round(N ** 0.5))
        rise = between(feats[..., 0], feats[..., 3], sx, N // sx)
        rel = torch.cat([o / RADIUS, dh[..., None] / 3, feats[:, idx, 1, None] / 6, mine / 6, rise[..., None] / 3], -1)
        h0 = feats[..., 0] - (feats[..., 0] * feats[..., 3]).sum(1, keepdim=True) / feats[..., 3].sum(1, keepdim=True).clamp(min=1)
        blank = torch.zeros_like(h0)
        body = feats.new_zeros(B, 5) if body is None else body.to(feats.dtype)
        # entry: look at the terrain (the goal is not shown yet), decide which moves are possible
        t = self.embed(torch.stack([h0 / 3, feats[..., 1] / 6, feats[..., 2], feats[..., 3], blank], -1)) + self.body(body)[:, None]
        rel0 = torch.cat([rel, torch.zeros_like(rel[..., :1])], -1)
        for block in self.entry:
            t = block(t, idx, rel0, there)
        hn = self.enorm(t)
        moves = (self.mq(hn)[:, :, None] * self.mk(hn)[:, idx]).sum(-1) / hn.shape[-1] ** 0.5 + self.mbias(torch.cat([rel, body[:, None, None].expand(B, N, rel.shape[2], 5)], -1)).squeeze(-1)
        moves = moves.masked_fill(~there, -1e4)
        # core: everything it attends with knows how likely each move is
        likely = moves.detach().float().clamp(-8, 8)
        if given is not None:  # the moves are supplied (by a planner's move table, or measured from what the body
            likely = torch.where(given, 8.0, -8.0)  # really manages): the core only has to find the way
        relm = torch.cat([rel, torch.tanh(likely / 4)[..., None].to(rel.dtype)], -1)
        e = t + self.embed(torch.stack([blank, blank, blank, blank, F.one_hot(goal.long(), N).float()], -1))
        x, outs = e, []
        n = passes if self.shared else self.depth
        if self.shared and warm:
            with torch.no_grad():
                for _ in range(warm):
                    x = self._core(x, e, 0, idx, relm, there)
        for i in range(n):
            x = self._core(x, e, i, idx, relm, there)
            if every or i == n - 1:
                h = self.norm(x)
                s = (self.pq(h)[:, :, None] * self.pk(h)[:, idx]).sum(-1) / h.shape[-1] ** 0.5 + self.pbias(relm).squeeze(-1)
                s = s.float() + F.logsigmoid(likely)  # only point at what can be reached
                if given is not None:  # a supplied move table is binding
                    s = s.masked_fill(~given, -1e4)
                outs.append((self.known(h).squeeze(-1), torch.log_softmax(s.masked_fill(~there, -1e4), -1)))
        return moves, outs


# ---------------------------------------------------------------------------------------- using a trained planner
def patch_tokens(r) -> tuple["np.ndarray", dict[int, int]]:
    """A patch as the planner sees it. r: reach.Reach of the patch (only its standing places are used, not its
    moves). Returns features [N, 4] (height, headroom, exposure, is there a place to stand) for the sx * sz block
    columns, and which standing place each token is (the highest one of its column)."""
    import numpy as np
    sx, _, sz = r.shape
    tok: dict[tuple[int, int], int] = {}
    for i, (x, z, h) in enumerate(r.nodes[:r.stand_nodes]):  # standing places only (hanging ones are not columns)
        if (x, z) not in tok or h > r.nodes[tok[(x, z)]][2]:
            tok[(x, z)] = i
    feats = np.zeros((sx * sz, 4), dtype=np.float32)
    node_of = {}
    for (x, z), i in tok.items():
        feats[x * sz + z] = (r.nodes[i][2], min(r.ceiling[i] - r.nodes[i][2], 6.0), r.exposure(i) / 4, 1.0)
        node_of[x * sz + z] = i
    return feats, node_of


def load_planner(checkpoint: str, device: str = "cpu") -> Planner:
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    a = ck["args"]
    model = Planner(a["dim"], shared=a["model"] == "loop", depth=a["depth"], entry=a.get("entry", 1), core=a.get("core", 1))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def plan_route(model: Planner, r, start, goal, passes: int = 64, max_moves: int = 200, given_moves: bool = False,
               hardest: float = 1.0, jumps: bool = True, ledge: float = 1.0):
    """A route worked out by the learned planner alone. r: reach.Reach of the patch for the body in question (its
    limits are what the planner is told; its move table is not used). start, goal: block coordinates of the
    feet. Returns [(kind, (x, y, z)), ...] like a hand-planned route, or None if the planner's pointers do not
    lead to the goal. The kind of each move is read off the geometry: next door and level is a walk, next door
    and not level is a step, drop or climb ("drop" to the motion policy: not a walking move), further is a jump."""
    feats, node_of = patch_tokens(r)
    sx, _, sz = r.shape
    a, b = r.node_at(*start), r.node_at(*goal)
    tok_of = {i: t for t, i in node_of.items()}
    if a not in tok_of or b not in tok_of:
        return None
    dev = next(model.parameters()).device
    nbr, off = neighbours(sx, sz)
    f = torch.tensor(feats, device=dev)[None]
    body = torch.tensor([r.limits.vector()], device=dev)
    given, cost = None, {}
    if given_moves:  # hand the planner the body's move table (moves no harder than `hardest`) and let it find the way
        side = 2 * RADIUS + 1
        given = torch.zeros(1, sx * sz, side * side, dtype=torch.bool, device=dev)
        for t, i in node_of.items():
            for j, kind, diff in r.edges(i):
                if j in tok_of and diff <= hardest + 1e-6 and (jumps or kind != "jump") and (kind != "walk" or diff <= ledge + 1e-6):
                    dx, dz = r.nodes[j][0] - r.nodes[i][0], r.nodes[j][1] - r.nodes[i][1]
                    if abs(dx) <= RADIUS and abs(dz) <= RADIUS:
                        given[0, t, (dx + RADIUS) * side + dz + RADIUS] = True
                        cost[(t, (dx + RADIUS) * side + dz + RADIUS)] = diff
    _, outs = model(f, torch.tensor([tok_of[b]], device=dev), nbr.to(dev), off, passes, every=False, shape=(sx, sz), body=body, given=given)
    logp = outs[-1][1][0].float().cpu()
    cur, route, seen, last = tok_of[a], [], set(), -1
    while cur != tok_of[b]:
        if cur in seen or len(route) >= max_moves:
            return None
        seen.add(cur)
        # where several next moves are about as good (within a factor of two), keep going the way we were going:
        # a straight route is easier to walk than a zigzag of the same length
        slot = int(logp[cur].argmax())
        if cost:  # ... and before that, take the easier move: sidestep on open ground, not along a ledge
            close = [w for w in (logp[cur] >= logp[cur, slot] - 0.7).nonzero().squeeze(-1).tolist() if (cur, w) in cost]
            if close:
                easy = min(cost[(cur, w)] for w in close)
                close = [w for w in close if cost[(cur, w)] <= easy + 0.02]
                slot = last if last in close else max(close, key=lambda w: float(logp[cur, w]))
        elif last >= 0 and logp[cur, last] >= logp[cur, slot] - 0.7:
            slot = last
        last = slot
        nxt = int(nbr[cur, slot])
        if nxt < 0 or nxt not in node_of:
            return None
        (x0, z0, h0), (x1, z1, h1) = r.nodes[node_of[cur]], r.nodes[node_of[nxt]]
        near = abs(x1 - x0) + abs(z1 - z0) == 1
        kind = "jump" if not near else "walk" if abs(h1 - h0) <= 0.2 else "drop"
        route.append((kind, (x1 + 0.5, h1, z1 + 0.5)))
        cur = nxt
    return route


def plan_easy_route(model: Planner, r, start, goal, passes: int = 64, rungs=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
                    jumps_last: bool = True):
    """The easiest route the planner can find: it is handed only the moves up to a difficulty, starting with the
    easy ones, and the set is widened until its fewest-moves search reaches the goal. The result has the lowest
    crux of the rungs tried and, for that crux, the fewest moves. (The move table is the planner's; the plan is
    for it to be replaced by how often the motion policy really manages each kind of move.) Returns (route,
    difficulty rung) or (None, None)."""
    for jumps in ((False, True) if jumps_last else (True,)):  # a body that jumps badly gets jumps only when nothing else works
        for ledge in (0.13, 0.21, 1.0):  # walking with a drop on one side, on two, anywhere: open ground first
            for hardest in rungs:
                route = plan_route(model, r, start, goal, passes=passes, given_moves=True, hardest=hardest, jumps=jumps, ledge=ledge)
                if route is not None:
                    return route, hardest
    return None, None
