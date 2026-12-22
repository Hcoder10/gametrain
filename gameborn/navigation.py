"""Live routes in a moving world frame, using RouteRunner's control and observation paths."""
import numpy as np
import torch

from .routes import MOVES, RouteRunner, RouteTerrain, press_holds
from .sketch import K, L, MAX_TOKENS, SketchTracker, pack, tokens_from_route


class LiveRouteRunner(RouteRunner):
    def __init__(self, robot, checkpoint):
        terrain = RouteTerrain(boxes=(), kinds=("live",), levels=1, heights=np.zeros((2, 2), np.float32),
                               spawn=np.zeros((1, 1, 3), np.float32),
                               holds=np.zeros((1, 1, 1, 2, 3), np.float32), n_holds=np.zeros((1, 1), int))
        super().__init__(robot, checkpoint, terrain, 0, 0, route=(np.zeros((1, 3)), [0]))

    def set_route(self, spawn, waypoints, kinds, hand_tokens=(), holds=()):
        """Replace a plan without resetting physics, the actor history or recurrent memory."""
        self.spawn = np.asarray(spawn, dtype=np.float32)
        self.wps = torch.as_tensor(waypoints, dtype=torch.float32)
        self.move = torch.as_tensor(kinds, dtype=torch.long)
        self.count, self.wi = len(self.wps), 0
        self.jspeed = torch.where(self.move == MOVES["jump"], self.jump_speed, 0.0)
        if self.sketch is not None:
            tokens = tokens_from_route(torch.tensor(self.spawn), self.wps, self.move, self.count, MOVES)
            tokens = sorted(tokens + list(hand_tokens), key=lambda t: (t[3], {K["takeoff"]: 0, K["land"]: 2}.get(t[1], 1)))
            self.sketch = SketchTracker(*pack([tokens[:MAX_TOKENS]], "cpu"), 1)
            self.press_hold = press_holds(self.sketch.kind, self.sketch.pos, self.sketch.wp, self.wps[None], hold_tiles=torch.tensor([True]))
        if self.grip is not None:
            self.grip.holds = torch.as_tensor(holds, dtype=torch.float32).reshape(1, -1, 2, 3) if len(holds) else torch.zeros(1, 1, 2, 3)
            self.grip.n_holds = torch.tensor([len(holds)])

    def rebase(self, delta):
        """Translate all absolute controller state together with the collision patch."""
        d = torch.as_tensor(delta, dtype=torch.float32)
        self.spawn = self.spawn + np.asarray(delta)
        self.wps += d
        if self.sketch is not None:
            for name in ("pos", "last_palm", "last_body", "place_at", "strike_at"):
                getattr(self.sketch, name).add_(d)
        if self.grip is not None:
            self.grip.holds += d
            self.grip.anchor += d


def route_from_plan(plan, offset, to_sim):
    """Reach's block coordinates -> RouteTerrain's move labels and hand contacts."""
    world = lambda p: np.asarray(p) + offset
    wps, kinds, hands, holds = [], [], [], []
    for i, move in enumerate(plan.moves):
        wps.append(to_sim(world(move.b)))
        kind = move.kind
        # Same tall-step encoding as build_route_terrain: release the walking posture prior.
        kinds.append(MOVES["drop"] if kind == "step" and abs(move.b[1] - move.a[1]) > 0.2
                     else MOVES.get(kind, MOVES["hang"] if kind in ("climb", "grab") else MOVES["drop"]))
        if kind in ("climb", "grab", "hang"):
            if move.hold is None:
                a, b = np.asarray(move.a), np.asarray(move.b)
                u = (b - a)[[0, 2]]
                u /= max(np.linalg.norm(u), 1e-6)
                hold = b.copy()
                hold[[0, 2]] -= 0.45 * u
            else:
                hold = move.hold
            at = to_sim(world(hold))
            holds.append([at, at])
            for limb in (L["left_hand"], L["right_hand"]):
                hands.append((limb, K["grab"], at, i))
                if kind == "climb":
                    hands.append((limb, K["release"], wps[-1], i + 1))
        elif kind == "letgo":
            for limb in (L["left_hand"], L["right_hand"]):
                hands.append((limb, K["release"], to_sim(world(move.a)), i))
    return wps, kinds, hands, holds
