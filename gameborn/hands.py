"""Gripping, for a robot whose hands have no fingers in simulation.

The G1 model's hands are rubber paddles; the real robot's are three-fingered and close around a bar. Closing is
modelled as what it does to the body, not finger by finger: when a hand is told to grip (an action the policy
controls, one per hand) and its palm is within reach of a hold (a bar, a ledge's edge), the palm is tied to the
nearest point of the hold by a connect constraint, which the physics solver enforces at every substep like any
other joint. The force the solver needs to hold it is measured each tick; a hand asked to carry more than its
grip strength for long enough slips off, as a real hand would. Letting go is opening the hand.

Mechanically: every robot built by spec.build has one invisible anchor body per hand (a mocap body) and a connect
equality between that hand's palm point and its anchor, switched off. Gripping moves the anchor to the hold point
and switches the equality on (per world, so the training sim's robots grip independently). Holds are segments
(a point is a segment of zero length), in simulation metres; the bar itself is an ordinary collision box.
"""
from __future__ import annotations

import torch

PALMS = ("left_palm", "right_palm")
WRISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
ANCHORS = ("left_grip", "right_grip")
EQ_CONSTRAINT = 0  # mjCNSTR_EQUALITY: the constraint rows that belong to equalities


def nearest_on_segments(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor):
    """p [n, 3]; a, b [n, H, 3] segment ends; valid [n, H]. Returns the nearest point [n, 3] and its distance [n]
    (inf where a robot has no holds)."""
    ab = b - a
    t = ((p[:, None] - a) * ab).sum(-1) / ab.square().sum(-1).clamp(min=1e-9)
    q = a + t.clamp(0, 1)[..., None] * ab
    d = (q - p[:, None]).norm(dim=-1).masked_fill(~valid, float("inf"))
    best = d.argmin(1)
    i = torch.arange(len(p), device=p.device)
    return q[i, best], d[i, best]


def grip_loads(efc_type: torch.Tensor, efc_id: torch.Tensor, efc_force: torch.Tensor, nefc: torch.Tensor, eq_ids) -> torch.Tensor:
    """The force (newtons) each hand's connect constraint carried in the last physics step. efc_* [n, rows], nefc
    [n]; eq_ids: the two equalities. Returns [n, 2]."""
    live = torch.arange(efc_type.shape[1], device=efc_type.device)[None] < nefc[:, None]
    out = []
    for e in eq_ids:
        rows = live & (efc_type == EQ_CONSTRAINT) & (efc_id == e)
        out.append((efc_force.square() * rows).sum(1).sqrt())
    return torch.nan_to_num(torch.stack(out, 1), nan=0.0, posinf=0.0)  # a world whose physics blew up reads as no load


class Grip:
    def __init__(self, holds: torch.Tensor, n_holds: torch.Tensor, n: int, reach: float = 0.06, strength: float = 600.0,
                 slip_s: float = 0.1, dt: float = 0.02):
        """holds [tiles, H, 2, 3]: every tile's hold segments; n_holds [tiles]. strength: the most a hand can carry,
        newtons (the robot weighs 327 N; 600 N is an assumption, about 1.8 times its weight: a one-handed hang with the
        body swinging pulls past 400 N). slip_s: how long it can be asked for more before it slips."""
        self.holds, self.n_holds = holds, n_holds
        dev = holds.device
        self.reach, self.strength, self.slip_ticks = reach, strength, max(1, round(slip_s / dt))
        self.on = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.anchor = torch.zeros(n, 2, 3, device=dev)
        self.over = torch.zeros(n, 2, dtype=torch.long, device=dev)  # ticks spent carrying more than the grip can
        self.grabbed = torch.zeros(n, 2, dtype=torch.bool, device=dev)  # this tick's events, for scoring
        self.released = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.load = torch.zeros(n, 2, device=dev)  # newtons each hand carried in the last physics step
        # ticks before a grip set from outside (a hanging start) can tear: the palm positions the tear check reads
        # are the last physics step's, from before the robot was put on the bar
        self.grace = torch.zeros(n, dtype=torch.long, device=dev)
        # the raw command, whatever the hand is near: a hand that opens lets go of what it carries (placing a block)
        self.commanded = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.opened = torch.zeros(n, 2, dtype=torch.bool, device=dev)

    def reset(self, ids) -> None:
        self.on[ids], self.over[ids], self.load[ids], self.grace[ids] = False, 0, 0.0, 0
        self.commanded[ids], self.opened[ids] = False, False

    def step(self, tile: torch.Tensor, palm: torch.Tensor, command: torch.Tensor, load: torch.Tensor, tear: float = 0.15,
             target: torch.Tensor | None = None, aimed: torch.Tensor | None = None):
        """tile [n]; palm [n, 2, 3] world positions; command [n, 2] (grip where > 0); load [n, 2] newtons carried in
        the last physics step (grip_loads). tear: a hand dragged further than this from its hold (metres) is torn
        off it. target [n, 2, 3], aimed [n, 2]: where each hand has been asked to grab (sketch.py), and whether it has
        been; a hand catches only near its target (within 0.3 m), so a hand closed by default does not catch again
        the bar it has just let go of. Without them any hold in reach is caught. Returns (on [n, 2], anchor
        [n, 2, 3]): which equalities to switch on and where to put the anchors, until the next tick."""
        self.load = torch.nan_to_num(load, nan=0.0, posinf=0.0) * self.on.float()
        want = command > 0
        self.opened, self.commanded = self.commanded & ~want, want
        h = self.holds[tile]  # [n, H, 2, 3]
        valid = torch.arange(h.shape[1], device=h.device)[None] < self.n_holds[tile][:, None]
        was = self.on.clone()
        self.over = torch.where(self.on & (self.load > self.strength), self.over + 1, torch.zeros_like(self.over))
        torn = self.on & ((palm - self.anchor).norm(dim=-1) > tear) & (self.grace == 0)[:, None]
        self.grace = (self.grace - 1).clamp(min=0)
        slipped = (self.over >= self.slip_ticks) | torn
        for k in range(2):
            q, d = nearest_on_segments(palm[:, k], h[:, :, 0], h[:, :, 1], valid)
            close = want[:, k] & ~self.on[:, k] & ~slipped[:, k] & (d < self.reach)
            if target is not None:
                close &= aimed[:, k] & ((q - target[:, k]).norm(dim=-1) < 0.3)
            self.anchor[:, k] = torch.where(close[:, None], q, self.anchor[:, k])
            self.on[:, k] = (self.on[:, k] | close) & want[:, k] & ~slipped[:, k]
        self.over = self.over * self.on.long()
        self.grabbed, self.released = self.on & ~was, was & ~self.on
        return self.on, self.anchor


class SwordGrasp:
    """Physical 1- or 2-handed BrainCo Revo2 Touch grasping for a free-body droppable sword (`free_sword()`).

    - Drives the 4 articulated Revo2 finger actuators (`revo2_{left,right}_{fingers,thumb}_jnt`) from `grip_cmd [n, 2]`.
    - Activates `sword_grasp_right` (WELD) and/or `sword_grasp_left` (CONNECT on lower pommel) ONLY when the
      corresponding Revo2 hand is physically within reach of its hilt site AND actively closing (`grip_cmd > 0`).
    - Releases immediately whenever the hand opens (`grip_cmd <= 0`), gets torn away, or exceeds the physical
      grip force limit (75 N single-handed, 160 N two-handed), letting MuJoCo gravity drop the sword to the floor!
    """

    def __init__(self, sim, n: int, dt: float = 0.02, reach_r: float = 0.14, reach_l: float = 0.18,
                 strength_1h: float = 160.0, strength_2h: float = 400.0, slip_s: float = 0.14):
        import mujoco
        import warp as wp
        self.sim, self.n, self.dt = sim, n, dt
        self.dev = sim.qpos.device
        m = sim.robot.model
        self.reach_r, self.reach_l = reach_r, reach_l
        self.strength_1h, self.strength_2h = strength_1h, strength_2h
        self.slip_ticks = max(1, round(slip_s / dt))

        self.body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword")
        jnt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "sword_free")
        assert self.body_id >= 0 and jnt_id >= 0, "SwordGrasp requires free_sword() in spec.build(add=...)"
        self.qadr = int(m.jnt_qposadr[jnt_id])
        self.vadr = int(m.jnt_dofadr[jnt_id])

        self.eq_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "sword_grasp_left")
        self.eq_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "sword_grasp_right")
        self.eq_ids = (self.eq_l, self.eq_r)
        assert self.eq_l >= 0 and self.eq_r >= 0

        self.s_lpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self.s_rpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self.s_grip_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sword_grip_left")
        self.s_grip_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sword_grip_right")
        self.s_base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sword_base")
        self.s_tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "sword_tip")

        # Articulated BrainCo Revo2 finger actuators (optional: present when revo2_hands(articulated=True))
        self.finger_acts = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
                            for nm in ("revo2_left_fingers_jnt", "revo2_left_thumb_jnt",
                                       "revo2_right_fingers_jnt", "revo2_right_thumb_jnt")]
        self.has_fingers = all(a >= 0 for a in self.finger_acts)

        self.eq_active = wp.to_torch(sim.d.eq_active)
        self.efc_type = wp.to_torch(sim.d.efc.type)
        self.efc_id = wp.to_torch(sim.d.efc.id)
        self.efc_force = wp.to_torch(sim.d.efc.force)
        self.nefc = wp.to_torch(sim.d.nefc)
        self.site = wp.to_torch(sim.d.site_xpos)
        self.xmat = wp.to_torch(sim.d.xmat)
        self.rwrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        self.on = torch.zeros(n, 2, dtype=torch.bool, device=self.dev)       # [left, right]
        self.over = torch.zeros(n, 2, dtype=torch.long, device=self.dev)
        self.load = torch.zeros(n, 2, device=self.dev)
        self.grace = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.dropped = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.grabbed = torch.zeros(n, 2, dtype=torch.bool, device=self.dev)

    def place_in_hand(self, ids: torch.Tensor, loose_frac: float = 0.0, gen=None) -> None:
        """Reset free-body sword into right palm (eq_active stays OFF so the policy MUST grasp or it falls!).
        A fraction `loose_frac` spawns slightly forward/in-front of the robot to practice active pickup."""
        if len(ids) == 0:
            return
        from .mc.items import FREE_SWORD_GRIP_R, SWORD_PALM
        # Compute right wrist world pose from current sim state (after reset forward)
        pos_w = self.site[ids, self.s_rpalm]  # [k, 3]
        R = self.xmat[ids, self.rwrist].reshape(-1, 3, 3)  # [k, 3, 3]
        # Place sword body origin so sword_grip_right lands right on right_palm
        offset_local = torch.tensor([-FREE_SWORD_GRIP_R[0], 0.0, 0.0], device=self.dev)
        sword_pos = pos_w + (R @ offset_local)
        # Convert R [k, 3, 3] to wxyz quaternion (Shepperd / trace formula)
        tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
        qw = torch.sqrt((1.0 + tr).clamp(min=1e-6)) * 0.5
        qx = (R[:, 2, 1] - R[:, 1, 2]) / (4.0 * qw).clamp(min=1e-5)
        qy = (R[:, 0, 2] - R[:, 2, 0]) / (4.0 * qw).clamp(min=1e-5)
        qz = (R[:, 1, 0] - R[:, 0, 1]) / (4.0 * qw).clamp(min=1e-5)
        quat = torch.stack([qw, qx, qy, qz], dim=-1)
        quat = quat / quat.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        if loose_frac > 0.0:
            u = torch.rand(len(ids), device=self.dev, generator=gen) < loose_frac
            if u.any():
                # Spawn 0.14 m forward of palm so robot must reach out and close fingers to catch/grasp it
                fwd = R[u, :, 0]
                sword_pos[u] = sword_pos[u] + 0.14 * fwd

        self.sim.qpos[ids, self.qadr : self.qadr + 3] = sword_pos
        self.sim.qpos[ids, self.qadr + 3 : self.qadr + 7] = quat
        self.sim.qvel[ids, self.vadr : self.vadr + 6] = 0.0
        self.on[ids] = False
        self.over[ids] = 0
        self.load[ids] = 0.0
        self.grace[ids] = 3
        self.dropped[ids] = False
        self.grabbed[ids] = False
        self.eq_active[ids, self.eq_l] = 0
        self.eq_active[ids, self.eq_r] = 0

    def step(self, grip_cmd: torch.Tensor, enabled: torch.Tensor | None = None) -> None:
        """Apply BrainCo Revo2 finger curl commands [n, 2] (left, right) and update physical grasp equalities."""
        # 1) Drive physical 5-finger BrainCo Revo2 joints
        if self.has_fingers:
            curl_l = torch.sigmoid(2.5 * grip_cmd[:, 0])
            curl_r = torch.sigmoid(2.5 * grip_cmd[:, 1])
            self.sim.ctrl[:, self.finger_acts[0]] = 1.65 * curl_l
            self.sim.ctrl[:, self.finger_acts[1]] = 1.35 * curl_l
            self.sim.ctrl[:, self.finger_acts[2]] = 1.65 * curl_r
            self.sim.ctrl[:, self.finger_acts[3]] = 1.35 * curl_r

        # 2) Read physical constraint loads & palm-to-hilt distances
        raw_load = grip_loads(self.efc_type, self.efc_id, self.efc_force, self.nefc, self.eq_ids)
        self.load = torch.nan_to_num(raw_load, nan=0.0, posinf=0.0) * self.on.float()

        was_on = self.on.clone()
        was_held = was_on.any(dim=1)
        want = grip_cmd > 0.0  # [n, 2]: left, right
        if enabled is not None:
            want = want & enabled[:, None]

        d_l = (self.site[:, self.s_lpalm] - self.site[:, self.s_grip_l]).norm(dim=-1)
        d_r = (self.site[:, self.s_rpalm] - self.site[:, self.s_grip_r]).norm(dim=-1)

        two_h = self.on[:, 0] & self.on[:, 1]
        limit = torch.where(two_h, torch.full((self.n,), self.strength_2h, device=self.dev),
                            torch.full((self.n,), self.strength_1h, device=self.dev))
        self.over = torch.where(self.on & (self.load > limit[:, None]), self.over + 1, torch.zeros_like(self.over))
        no_grace = (self.grace == 0)
        torn_l = self.on[:, 0] & (d_l > 0.18) & no_grace
        torn_r = self.on[:, 1] & (d_r > 0.16) & no_grace
        torn = torch.stack([torn_l, torn_r], dim=1)
        slipped = (self.over >= self.slip_ticks) | torn

        # Engage if closing fingers within reach of respective hilt site
        catch_l = want[:, 0] & (~self.on[:, 0]) & (~slipped[:, 0]) & (d_l < self.reach_l)
        catch_r = want[:, 1] & (~self.on[:, 1]) & (~slipped[:, 1]) & (d_r < self.reach_r)
        catch = torch.stack([catch_l, catch_r], dim=1)

        self.on = (self.on | catch) & want & (~slipped)
        self.over = self.over * self.on.long()
        self.grace = (self.grace - 1).clamp(min=0)

        self.grabbed = self.on & (~was_on)
        now_held = self.on.any(dim=1)
        self.dropped = was_held & (~now_held)

        # Write live eq_active bits into MuJoCo Warp
        self.eq_active[:, self.eq_l] = self.on[:, 0].to(self.eq_active.dtype)
        self.eq_active[:, self.eq_r] = self.on[:, 1].to(self.eq_active.dtype)

    @property
    def held(self) -> torch.Tensor:
        return self.on.any(dim=1)

    @property
    def two_handed(self) -> torch.Tensor:
        return self.on[:, 0] & self.on[:, 1]
