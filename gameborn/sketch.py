"""The motion sketch: what system 2 tells system 1 to do, as a short list of key contacts.

A token is one contact the body should make: which limb, what kind of contact, where (simulation metres), and
which route waypoint it belongs to. Walking between places needs no tokens (the route says where to go); tokens
mark the moments that matter: where to take off, where to land, what to grab, what to press, what to hit, where
to put a block. The policy sees the next few tokens relative to itself, and is paid for making each one where it
was asked. The same code runs in the training sim (many robots, torch on the GPU) and the game's sim (one robot).

Kinds and how they are scored (`SketchTracker.update`):
    takeoff  both feet leave the ground, going up, within reach of the point
    land     the first touchdown after being in the air, near the point
    grab     a hand closes on a hold near the point (stage 2: hanging, climbing)
    release  that hand lets go
    press    a hand touches the point (a button, in the air if need be)
    strike   a hand (or what it holds) reaches the point fast (fighting)
    place    a hand reaches the point and uses what it holds (building)
"""
from __future__ import annotations

import torch

from .spec import BLOCK_METRES

LIMBS = ("body", "feet", "left_hand", "right_hand")
KINDS = ("pass", "takeoff", "land", "grab", "release", "press", "strike", "place")
SWING_MIN, SWING_TICKS = 0.25, 12  # a strike's hand travels 25 cm relative to the body within 0.24 s
TOKEN = len(LIMBS) + len(KINDS) + 4  # one-hots, position relative to the robot (3), seconds until it is due
AHEAD = 4  # tokens the policy sees
SKETCH_OBS = AHEAD * TOKEN
MAX_TOKENS = 40
HANDS_OBS = 4  # each hand: gripping, and how much of its strength it is using

L, K = {n: i for i, n in enumerate(LIMBS)}, {n: i for i, n in enumerate(KINDS)}


def tokens_from_route(spawn: torch.Tensor, wps: torch.Tensor, move: torch.Tensor, count: int, moves: dict) -> list:
    """Key contacts of a route: (limb, kind, (x, y, z), waypoint index) in order. spawn [3], wps [W, 3] metres,
    move [W] kinds (routes.MOVES). A jump is a take-off just before the edge and a landing just past the far
    one; a drop (or a step too tall to walk) is a landing just past the edge."""
    out, prev = [], spawn
    for j in range(count):
        b, kind = wps[j], int(move[j])
        d = b[:2] - prev[:2]
        u = d / d.norm().clamp(min=1e-6)
        if kind == moves["jump"]:
            lift = torch.cat([prev[:2] + 0.4 * BLOCK_METRES * u, prev[2:3]])
            land = torch.cat([b[:2] - 0.25 * BLOCK_METRES * u, b[2:3]])
            out += [(L["feet"], K["takeoff"], lift, j), (L["feet"], K["land"], land, j)]
        elif kind == moves["drop"]:
            out.append((L["feet"], K["land"], torch.cat([b[:2] - 0.2 * BLOCK_METRES * u, b[2:3]]), j))
        prev = b
    return out[:MAX_TOKENS]


def pack(tokens_per_tile: list[list], device) -> tuple[torch.Tensor, ...]:
    """Lists of tokens (one list per tile) -> padded tensors: limb [N, T], kind [N, T], pos [N, T, 3], wp [N, T],
    count [N]."""
    n = len(tokens_per_tile)
    limb = torch.zeros(n, MAX_TOKENS, dtype=torch.long)
    kind = torch.zeros(n, MAX_TOKENS, dtype=torch.long)
    pos = torch.zeros(n, MAX_TOKENS, 3)
    wp = torch.full((n, MAX_TOKENS), 10**6, dtype=torch.long)
    count = torch.zeros(n, dtype=torch.long)
    for i, toks in enumerate(tokens_per_tile):
        count[i] = len(toks)
        for t, (lb, kd, p, w) in enumerate(toks):
            limb[i, t], kind[i, t], pos[i, t], wp[i, t] = lb, kd, torch.as_tensor(p, dtype=torch.float32), w
    return tuple(x.to(device) for x in (limb, kind, pos, wp, count))


def sketch_obs(pos: torch.Tensor, yaw: torch.Tensor, feet_z: torch.Tensor, speed: torch.Tensor, limb: torch.Tensor,
               kind: torch.Tensor, where: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """The next AHEAD tokens as the policy sees them. pos [n, 2] root, yaw [n], feet_z [n] height of the feet,
    speed [n] commanded speed; limb, kind [n, A], where [n, A, 3], real [n, A] (false past the last token, which
    reads as all zeros). Position is forward, left, up from the feet in the robot's own frame; due is the distance
    over the commanded speed, in seconds, capped at 3."""
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    dx, dy = where[..., 0] - pos[:, None, 0], where[..., 1] - pos[:, None, 1]
    rel = torch.stack([c * dx + s * dy, -s * dx + c * dy, where[..., 2] - feet_z[:, None]], -1)
    due = (torch.stack([dx, dy], -1).norm(dim=-1) / speed[:, None].clamp(min=0.3)).clamp(max=3.0)
    out = torch.cat([torch.nn.functional.one_hot(limb, len(LIMBS)).float(), torch.nn.functional.one_hot(kind, len(KINDS)).float(),
                     rel, due[..., None]], -1)
    return (out * real[..., None].float()).flatten(1)


class SketchTracker:
    """Which token each robot is on, and the pay for making it. All tiles' tokens are held padded; `tile` picks a
    robot's tile (a flat index into them)."""

    def __init__(self, limb, kind, pos, wp, count, n: int, takeoff: float = 1.0, land: float = 1.5, sigma: float = 0.25,
                 grab: float = 1.5, release: float = 0.3, press: float = 2.0, reach: float = 3.0, place: float = 2.0,
                 strike: float = 1.5, strike_speed: float = 1.5):
        self.limb, self.kind, self.pos, self.wp, self.count = limb, kind, pos, wp, count
        dev = limb.device
        self.ti = torch.zeros(n, dtype=torch.long, device=dev)
        self.missed_hand = torch.zeros(n, dtype=torch.long, device=dev)  # hand tokens the route moved past this episode
        self.cur_kind = torch.full((n,), -1, dtype=torch.long, device=dev)  # kind of the token being worked on (-1: none)
        self.was_air = torch.zeros(n, dtype=torch.bool, device=dev)
        self.takeoff, self.land, self.sigma, self.grab, self.release, self.press = takeoff, land, sigma, grab, release, press
        # shaping toward a hand's target: pay for every metre the hand gets closer beyond what the body's own movement
        # brings (and charge for the reverse), so walking past a button earns nothing and reaching for it does. A
        # walker never lifts its hand to a bar by chance; this is what gets it started
        self.reach, self.place = reach, place
        # how near the face the hand must get: a number, or a tensor [n] per robot (a ladder: SketchEnv sets 0.75 m on the
        # bottom rung, where a standing arm reaches, down to 0.4 m on the top, which needs a crouch)
        self.place_r = 0.45
        self.placing = torch.zeros(n, dtype=torch.bool, device=dev)  # this tick's place tokens made, for the builder
        self.striking = torch.zeros(n, dtype=torch.bool, device=dev)  # this tick's strike tokens made, for the breaker
        self.strike, self.strike_speed = strike, strike_speed
        self.strike_r = 0.2  # a number or a tensor [n] (SketchEnv: a ladder by rung)
        self.press_r = 0.15  # likewise
        self.strike_at = torch.zeros(n, 3, device=dev)
        self.last_palm = torch.full((n, 2, 3), float("nan"), device=dev)
        self.last_body = torch.full((n, 3), float("nan"), device=dev)
        # a strike is a deliberate swing: the hand itself (relative to the body) must have travelled SWING_MIN within
        # the last SWING_TICKS, as a real swing does; a wrist flick moves the palm under 10 cm
        self.swing_min = SWING_MIN
        self.rel_hist = torch.full((n, SWING_TICKS, 2, 3), float("nan"), device=dev)
        self.place_at = torch.zeros(n, 3, device=dev)
        self.last_d = torch.full((n,), float("nan"), device=dev)
        self.last_b = torch.full((n,), float("nan"), device=dev)
        names = ("takeoff", "land", "grab", "release", "press", "place", "strike")
        self.made = {k: 0.0 for k in names}  # tokens made since the last pop, for the log
        self.asked = {k: 0.0 for k in names}

    def reset(self, ids) -> None:
        # the token an episode ended on was asked and not made (a route held at a button never skips its press)
        ck = self.cur_kind[ids]
        for name in self.asked:
            self.asked[name] += float((ck == K[name]).sum())
        self.cur_kind[ids] = -1
        self.ti[ids] = 0
        self.missed_hand[ids] = 0
        self.was_air[ids] = False
        self.last_d[ids] = float("nan")
        self.last_b[ids] = float("nan")
        self.last_palm[ids] = float("nan")
        self.last_body[ids] = float("nan")
        self.rel_hist[ids] = float("nan")

    def ahead(self, tile: torch.Tensor):
        """limb, kind, pos, real of the next AHEAD tokens of each robot."""
        idx = self.ti[:, None] + torch.arange(AHEAD, device=self.ti.device)[None]
        real = idx < self.count[tile][:, None]
        idx = idx.clamp(max=self.limb.shape[1] - 1)
        t = tile[:, None]
        return self.limb[t, idx], self.kind[t, idx], self.pos[t, idx], real

    def update(self, tile: torch.Tensor, wi: torch.Tensor, feet_xy: torch.Tensor, feet_z: torch.Tensor,
               down: torch.Tensor, vz: torch.Tensor, palm=None, grabbed=None, released=None, anchor=None, body=None,
               opened=None) -> torch.Tensor:
        """One control tick. tile, wi [n]: each robot's tile and route waypoint; feet_xy [n, 2] midpoint of the feet,
        feet_z [n] their height; down [n, 2] which feet are on the ground; vz [n] the body's vertical speed.
        With hands: palm, anchor [n, 2, 3] (where each hand is, where it holds); grabbed, released [n, 2] this tick's
        grip events; opened [n, 2]: hands commanded open this tick (whatever they were near). A place is made by
        opening the hand within reach of the cell (letting go of the block there), a strike by the hand moving at the
        target faster than the body carries it: an arm hanging by the edge, or walked into a block, does neither.
        Returns the pay [n] for tokens made this tick."""
        n = len(tile)
        have = self.ti < self.count[tile]
        cur = self.ti.clamp(max=self.limb.shape[1] - 1)
        kind, where, its_wp = self.kind[tile, cur], self.pos[tile, cur], self.wp[tile, cur]
        d = (feet_xy - where[:, :2]).norm(dim=1)
        near = torch.exp(-(d / self.sigma).square())
        air = ~down.any(1)
        took = have & (kind == K["takeoff"]) & air & (vz > 0.2) & (d < 0.45)
        landed = have & (kind == K["land"]) & self.was_air & down.any(1) & (d < 0.6) & ((feet_z - where[:, 2]).abs() < 0.3)
        pay = self.takeoff * near * took.float() + self.land * near * landed.float()
        made = [("takeoff", took), ("land", landed)]
        if palm is not None:  # the hand's tokens: grab, release, press
            hand = (self.limb[tile, cur] - L["left_hand"]).clamp(0, 1)
            i = torch.arange(n, device=tile.device)
            is_hand = self.limb[tile, cur] >= L["left_hand"]
            reach = (palm[i, hand] - where).norm(dim=-1)
            grab = have & is_hand & (kind == K["grab"]) & grabbed[i, hand] & ((anchor[i, hand] - where).norm(dim=-1) < 0.3)
            rel = have & is_hand & (kind == K["release"]) & released[i, hand]
            press = have & is_hand & (kind == K["press"]) & (reach < self.press_r)
            place = have & is_hand & (kind == K["place"]) & (reach < self.place_r)  # the game places where the hand points
            if opened is not None:
                place &= opened[i, hand]
            vel = (palm[i, hand] - self.last_palm[i, hand]) / 0.02
            if body is not None:  # the hand's own swing: its velocity less the body's
                vel = vel - (body - self.last_body) / 0.02
                self.last_body = body.clone()
            aim = (where - palm[i, hand]) / (where - palm[i, hand]).norm(dim=-1, keepdim=True).clamp(min=1e-6)
            speed = (vel * aim).sum(-1).nan_to_num(0.0)  # toward the target
            if body is not None:
                rel_now = palm - body[:, None]
                swung = (rel_now[i, hand] - self.rel_hist[i, 0, hand]).norm(dim=-1).nan_to_num(0.0)  # over the window
                self.rel_hist = torch.cat([self.rel_hist[:, 1:], rel_now[:, None]], 1)
            else:
                swung = torch.full_like(speed, float("inf"))
            self.last_palm = palm.clone()
            strike = (have & is_hand & (kind == K["strike"]) & (reach < self.strike_r) & (speed > self.strike_speed)
                      & (swung >= self.swing_min))
            self.striking, self.strike_at = strike, where
            self.placing, self.place_at = place, where
            pay = pay + self.grab * grab.float() + self.release * rel.float() + self.press * press.float() + self.place * place.float()
            pay = pay + self.strike * strike.float()
            # strike_vel_shape: gentle shaping toward active chopping/mining swing once in reach (avoids motionless hand parking)
            swing_near = have & is_hand & (kind == K["strike"]) & (reach < 0.55)
            pay = pay + 0.08 * speed.clamp(0.0, 1.8) * swing_near.float()
            reaching = have & is_hand & ((kind == K["grab"]) | (kind == K["press"]) | (kind == K["place"]) | (kind == K["strike"])) & (reach < 1.5)
            b = (body - where).norm(dim=-1) if body is not None else reach
            closer = torch.nan_to_num((self.last_d - reach) - (self.last_b - b), nan=0.0).clamp(-0.1, 0.1)  # none across a switch
            pay = pay + self.reach * closer * reaching.float()
            nan = torch.full_like(reach, float("nan"))
            self.last_d, self.last_b = torch.where(reaching, reach, nan), torch.where(reaching, b, nan)
            made += [("grab", grab), ("release", rel), ("press", press), ("place", place), ("strike", strike)]
        done_now = torch.zeros_like(have)
        for _, ok in made:
            done_now |= ok
        skipped = have & ~done_now & (wi > its_wp)  # the route moved on without it
        self.missed_hand += (skipped & (self.limb[tile, cur] >= L["left_hand"])).long()
        self.ti = self.ti + (done_now | skipped).long()
        nxt = self.ti.clamp(max=self.limb.shape[1] - 1)
        self.cur_kind = torch.where(self.ti < self.count[tile], self.kind[tile, nxt], torch.full_like(self.ti, -1))
        self.made_now = done_now  # for the stall rule: a contact made is progress
        if palm is not None:
            self.last_d = torch.where(done_now | skipped, torch.full_like(self.last_d, float("nan")), self.last_d)
            self.last_b = torch.where(done_now | skipped, torch.full_like(self.last_b, float("nan")), self.last_b)
        self.was_air = air
        for name, ok in made:
            k = K[name]
            self.made[name] += float(ok.sum())
            self.asked[name] += float((have & (kind == k) & (ok | skipped)).sum())
        return pay

    def pop_stats(self) -> dict[str, float]:
        """Share of the tokens of each kind that were made, of those made, skipped or pending when an episode ended,
        since the last call."""
        out = {k: self.made[k] / self.asked[k] for k in self.made if self.asked[k] > 0}
        self.made, self.asked = {k: 0.0 for k in self.made}, {k: 0.0 for k in self.asked}
        return out
