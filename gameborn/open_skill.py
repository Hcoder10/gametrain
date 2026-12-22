"""PUSH_PULL_OPEN teacher (Phase 3, Open specialist): door push-through and chest-lid lift by real hand contact.

    from gameborn.open_skill import OpenTeacher
    t = OpenTeacher(env)          # GeneralSystem1Env (privileged reads only; never writes env state)
    t.reset(mask)                 # (n,) bool: worlds the env just reset
    a = t.act(env)                # (n, 41) raw action; meaningful for worlds whose command is PUSH_PULL_OPEN

Legs: walker_v2 (`interact_skill.PostureWalker`: arm-masked walker observation + squat leg offset). Arms: fixed IK poses
(door) / damped-least-squares IK on the grasp site (lid) + gravity feed-forward, moved toward their target at a bounded
rate from the APPLIED action (observable). Hands: closed fists for the door (knuckles / palm take the push, fingers
curled), open hand for the lid (palm and finger pads under the lip).

Every decision is a function of the CURRENT observable state (hinge angle, pelvis pose relative to the fixture, pelvis
speed, hand touch, applied arm pose, squat depth); there are no timers, so a DAgger student can be handed any state and
a command switched mid-episode is picked up from wherever the robot is. The only memories are the walker's recurrent
state and the commanded squat depth (part of the applied leg action), as in interact_skill.

DOOR (door local frame: x = the door's front normal, the robot comes from +x; s = +1 hinge at +y, -1 at -y):
  1. approach (arms down, fixture avoidance): to a pre point XS+BACK m in front on the push line, then on to the line
     start XS m in front, walking while it turns (walker_v2 barely pivots in place for facing errors < ~1 rad);
  2. push line y = s*(0.45 - DF - WIDE): only the HINGE-side arm is raised (fist WIDE m to the hinge side of the
     pelvis, closed, at FZ); it meets the leaf DF = 0.17 m from the hinge line, so it stays on the 0.90 m leaf up to
     acos(0.17/0.90) = 1.38 rad (the old symmetric pose slid off the free edge at ~1.0-1.1 rad = the reported stall);
     the free-side arm stays down (it hit the free-side post when the leaf pushed the robot sideways);
  3. walk at V = 0.46 m/s (walker_v2 creeps below ~0.44 m/s with an arm up and will not START with it raised): the arm
     rises only while the pelvis moves (> 0.22 m/s) and comes down if it stalls;
  4. leaf tracking, from the hinge angle theta each step: a hinge-ward lateral feed-forward FFY*sin(theta) cancels the
     leaf's sideways reaction on the fist; past TH_DROP = 1.35 rad (beyond the 1.2 target, the leaf swings on to its
     stop) the arm comes down so the fist never jams against the open leaf; past the frame plane the robot keeps
     walking through whatever its facing (the leaf can twist the pelvis);
  5. stall recovery: stalled against the leaf (pelvis still, arm down) -> step back until the hinge-side hand is GAPB m
     clear of the leaf's front face (computed from theta), then walk on (each retry adds angle; no timers);
  6. force cap: forward command HOT_V while a finger > 30 N or a palm > 60 N;
  7. through: XT m past the frame plane, stop.
CHEST LID: see `lid_plan`.
"""
from __future__ import annotations

import math
import os

import torch

from gameborn.interact_skill import (UPPER, ArmKin, PostureWalker, SkillBase, rotz, smoothstep, squat_k_for_drop, wrap)

MOVE_FLANK, PICK_AND_PLACE, STRIKE_TARGET, PUSH_PULL_OPEN, CLIMB_STEP, HOLD = range(6)


def _g(name, default):
    return float(os.environ.get(f"OPEN_{name}", default))


class OpenTeacher(SkillBase):
    def __init__(self, env, walker: PostureWalker | None = None, walker_path: str | None = None):
        walker = walker or PostureWalker(env, walker_path)
        super().__init__(env, walker=walker, kin=ArmKin(env))
        from gameborn.experts import ArmIK
        e = env
        n, dev = e.n, self.dev
        ik = ArmIK(e.robot)
        self.cfg = dict(YP=_g("YP", 0.12), WIDE=_g("WIDE", 0.33), NARROW=_g("NARROW", 0.20), FZ=_g("FZ", 0.92),
                        FX=_g("FX", 0.42), V=_g("V", 0.46), HOT_V=_g("HOT_V", 0.30), KY=_g("KY", 0.8),
                        XS=_g("XS", 1.1), XT=_g("XT", -0.75), RUP=_g("RUP", 0.02), RDN=_g("RDN", 0.02),
                        LATMAX=_g("LATMAX", 0.25),
                        AV_M=_g("AV_M", 0.45), AV_P=_g("AV_P", 0.30), MASK=_g("MASK", 1.0),
                        FF=_g("FF", 1.0), BACK=_g("BACK", 0.35), FREEDOWN=_g("FREEDOWN", 1.0),
                        DF=_g("DF", 0.17), FFY=_g("FFY", 0.1), TH_DROP=_g("TH_DROP", 1.35),
                        CONTACT_UP=_g("CONTACT_UP", 0.0), STALL=_g("STALL", 1.0),
                        GAPB=_g("GAPB", 0.25), VB=_g("VB", 0.40), VA=_g("VA", 0.38))

        def pose(yl, yr):
            q = e.robot.default_q.copy()
            q, _ = ik.solve("left", (self.cfg["FX"], yl, self.cfg["FZ"]), q)
            q, _ = ik.solve("right", (self.cfg["FX"], yr, self.cfg["FZ"]), q)
            qt = torch.as_tensor(q, dtype=torch.float32, device=dev)
            return ((qt - self.dq) / self.sc)[self.up_idx]
        W, N = self.cfg["WIDE"], self.cfg["NARROW"]
        self.P_hR = pose(N, -W)        # hinge on the robot's right (robot faces -x local: its right is +y local)
        self.P_hL = pose(W, -N)
        if self.cfg["FREEDOWN"] > 0:   # only the hinge-side fist pushes; the free-side arm stays down (post clearance)
            li = [i for i, j in enumerate(UPPER) if 15 <= j <= 21]
            ri = [i for i, j in enumerate(UPPER) if 22 <= j <= 28]
            self.P_hR[li] = 0.0
            self.P_hL[ri] = 0.0
        self.P_zero = torch.zeros(len(UPPER), device=dev)
        self.dbg = {}
        # chest lid: the interact agent's PushOpenSkill lid recipe (same walker); see lid_plan / TEACHERS_READY ## OPEN
        from gameborn.interact_skill import PushOpenSkill
        self._lid_fallback = PushOpenSkill(env, walker=self.walker, kin=self.kin)

    # ------------------------------------------------------------------------------------------------ helpers
    def avoid(self, v, target_xy, margin=None, push=None):
        return super().avoid(v, target_xy, self.cfg["AV_M"] if margin is None else margin,
                             self.cfg["AV_P"] if push is None else push)

    def reset(self, mask: torch.Tensor):
        self.walker.reset(mask)

    def _geo(self):
        from gameborn.general_env import EID, FXI
        e = self.env
        door = e.c["e0"] == EID["door"]
        push = e.c["mode"] == PUSH_PULL_OPEN
        jd, jc = FXI["door"], FXI["chest"]
        return dict(door=door & push, lid=~door & push, Od=e.fx_pos[:, jd], Yd=e.fx_yaw[:, jd],
                    s=torch.where(e.door_side == 0, 1.0, -1.0), theta=e.door_angle(), Oc=e.fx_pos[:, jc],
                    Yc=e.fx_yaw[:, jc], lid_ang=e.lid_angle())

    # ------------------------------------------------------------------------------------------------ door
    def door_plan(self, g):
        e, cfg = self.env, self.cfg
        n, dev = e.n, self.dev
        p, yaw = self.root()
        O, Y, s, th = g["Od"], g["Yd"], g["s"], g["theta"]
        c, sn = torch.cos(Y), torch.sin(Y)
        d = p[:, :2] - O[:, :2]
        xl, yl = c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]
        to_w = lambda lx, ly: torch.stack([c * lx - sn * ly, sn * lx + c * ly], 1)
        face = wrap(Y + math.pi)
        yerr = wrap(face - yaw)
        # ---- push line: the hinge-side fist (WIDE m to the hinge side of the pelvis) meets the leaf DF m from the hinge
        y0 = s * (0.45 - cfg["DF"] - cfg["WIDE"]) if cfg["DF"] > 0 else -s * cfg["YP"]
        yc = y0
        # ---- approach / line
        # approach: to a pre point BACK m behind the line start, then to the start itself (walking while it turns:
        # walker_v2 barely pivots in place for facing errors < ~1 rad, so it is never asked to stop and turn)
        start = O[:, :2] + to_w(torch.full_like(xl, cfg["XS"]), y0)
        pre = O[:, :2] + to_w(torch.full_like(xl, cfg["XS"] + cfg["BACK"]), y0)
        d_pre = (pre - p[:, :2]).norm(dim=1)
        lat_l = (yl - y0).abs()
        behind_line = (xl > cfg["XS"] - 0.05) & (lat_l < 0.10 + 0.6 * (xl - cfg["XS"]).clamp(min=0.0))
        tgt = torch.where(((d_pre < 0.30) | behind_line)[:, None], start, pre)
        v_a, f_a, dist_t, _ = self.goto_cmd(tgt, face, vmax=cfg["VA"], vmin=min(cfg["VA"], 0.42))
        dist_a = (start - p[:, :2]).norm(dim=1)
        on_line = ((yl - yc).abs() < 0.18) & (yerr.abs() < 0.8) & (xl < cfg["XS"] + 0.25) & (xl > cfg["XT"] - 0.5)
        # inside the doorway zone the line is kept even if the leaf pushes the robot sideways (never walk back out)
        # (past the frame plane the leaf's reaction can twist the pelvis: keep walking through whatever the facing)
        in_zone = (xl < 1.0) & (xl > cfg["XT"] - 0.6) & ((yl - yc).abs() < 0.40) & ((yerr.abs() < 0.8) | (xl < 0.3))
        on_line = on_line | in_zone
        through = xl < cfg["XT"]
        touch = self.touch()
        fing = touch[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]].amax(1)
        palm = touch[:, [5, 11]].amax(1)
        hot = (fing > 30.0) | (palm > 60.0)
        fwd = torch.where(hot, torch.full_like(xl, cfg["HOT_V"]), torch.full_like(xl, cfg["V"]))
        # the leaf's reaction on the hinge-side fist pushes the robot toward the free side as the leaf turns:
        # feed-forward a hinge-ward lateral command proportional to sin(theta) (observable hinge angle)
        lat = (cfg["KY"] * (yc - yl) + s * cfg["FFY"] * torch.sin(th.clamp(0.0, 1.57)) * (xl < 0.9).float())
        lat = lat.clamp(-cfg["LATMAX"], cfg["LATMAX"])
        v_push = to_w(-fwd, lat)
        vel = torch.where(on_line[:, None], v_push, v_a)
        vel = torch.where((on_line & through)[:, None], torch.zeros_like(vel), vel)
        facing = torch.where(on_line, face, f_a)
        # ---- arms: up only while moving (walker_v2 will not start with the arms raised); drop if stalled
        speed = e.qvel[:, :2].norm(dim=1)
        vxl = c * e.qvel[:, 0] + sn * e.qvel[:, 1]                     # pelvis velocity along the door normal
        # gap between the hinge-side hand and the leaf's front face (door frame), from the hinge angle
        hs = torch.where(s > 0, torch.ones_like(s), torch.zeros_like(s)).long()
        site = e.site[torch.arange(n, device=dev), e.grasp_site[hs]]
        dh = site[:, :2] - O[:, :2]
        hx, hy = c * dh[:, 0] + sn * dh[:, 1], -sn * dh[:, 0] + c * dh[:, 1]
        gap = hx * torch.cos(th) - s * (hy - s * 0.45) * torch.sin(th) - 0.025
        P = torch.where((s > 0)[:, None], self.P_hR.expand(n, -1), self.P_hL.expand(n, -1))
        cur = e.filter.body[:, self.up_idx]
        up_frac = 1.0 - (cur - P).norm(dim=1) / P.norm(dim=1).clamp(min=1e-3)
        contact = (fing > 2.0) | (palm > 2.0)
        moving = (speed > 0.22) | ((up_frac > 0.3) & (speed > 0.10)) | (contact & (cfg["CONTACT_UP"] > 0))
        near = on_line | (dist_a < 1.0)
        # the leaf is open past TH_DROP: nothing left to push (it swings on to its stop); a fist kept up would jam
        # against the open leaf and stall the walker, so the arm comes down and the robot walks through
        arms_up = near & ~through & moving & (th < cfg["TH_DROP"])
        # stall recovery (walker_v2 does not restart from a stall against the leaf): with the arms down and the pelvis
        # still, step back from the leaf; keep backing while moving away until the hand is GAPB m clear; then walk on
        cur_up = up_frac.clamp(min=0.0)
        stalled = on_line & ~through & (th < cfg["TH_DROP"]) & (speed < 0.06) & (cur_up < 0.2) & (xl < 0.8)
        backing = stalled | (on_line & ~through & (vxl > 0.06) & (gap < cfg["GAPB"]) & (xl < 0.8))
        if cfg["STALL"] == 1:
            vel = torch.where(backing[:, None], to_w(torch.full_like(xl, cfg["VB"]), lat), vel)
        elif cfg["STALL"] == 2:
            vel = torch.where(stalled[:, None], to_w(torch.full_like(xl, -0.65), lat), vel)
        up = torch.where(arms_up[:, None], P, self.P_zero.expand(n, -1))
        rate = torch.where(arms_up, torch.full((n,), cfg["RUP"], device=dev), torch.full((n,), cfg["RDN"], device=dev))
        hand = torch.ones(n, 12, device=dev)
        hand[:, [1, 7]] = -1.0                   # closed fists, thumbs along the palm
        hand = torch.where((near & ~through)[:, None], hand, -torch.ones_like(hand))
        self.dbg.update(gap=gap, vxl=vxl, xl=xl, yl=yl, yc=yc, yerr=yerr, on_line=on_line.float(), through=through.float(), up_frac=up_frac,
                        speed=speed, arms_up=arms_up.float())
        return dict(vel_w=vel, facing=facing, upper=up, hand=hand, rate=rate, squat=torch.zeros(n, device=dev))

    # ------------------------------------------------------------------------------------------------ lid
    def lid_plan(self, g):
        """Chest lid: the interact agent's recipe (GRASP_READY A: stand 0.52 m in front of the chest, open hand under the
        lip by IK, one overhead shoulder swing throws the lid). Measured held-out 0/83 (lid peaks 0.2-1.1 rad, the
        throw does not carry the lid past ~63 deg at the held-out chest heights); kept so PUSH chest_lid worlds act
        safely. Not a verified teacher (TEACHERS_READY ## OPEN)."""
        from gameborn.interact_skill import push_geo_general
        pl = self._lid_fallback.plan(push_geo_general(self.env))
        for k_, v_ in self._lid_fallback.dbg.items():
            if torch.is_tensor(v_) and v_.dim() == 1:
                self.dbg["lid_" + k_] = v_.float()
        pl["upper"] = pl["upper"] - self.kin.gravity_ff()[:, self.up_idx] * self.cfg["FF"]   # re-added in act()
        return pl

    # ------------------------------------------------------------------------------------------------ act
    @torch.no_grad()
    def act(self, env=None) -> torch.Tensor:
        e = self.env
        n, dev = e.n, self.dev
        g = self._geo()
        pd = self.door_plan(g)
        pl = self.lid_plan(g) if bool(g["lid"].any()) else pd
        m = g["lid"]
        plan = {}
        for k in ("vel_w", "facing", "upper", "hand", "rate", "squat"):
            a, b = pd[k], pl[k]
            mm = m.view(-1, *([1] * (a.dim() - 1)))
            plan[k] = torch.where(mm, b, a)
        lin = pl.get("lin", torch.zeros(n, dtype=torch.bool, device=dev)) & m
        walking = plan["vel_w"].norm(dim=1) > 0.05
        vel = plan["vel_w"]
        squatted = self.walker.squat > 0.03
        hold = walking & squatted                       # never walk out of a squat
        vel = torch.where(hold[:, None], torch.zeros_like(vel), vel)
        walking = walking & ~hold
        self.walker.squat = self.squat_cmd(torch.where(hold, torch.zeros_like(plan["squat"]), plan["squat"]), walking)
        self.walker.mask_arms[:] = self.cfg["MASK"] > 0
        self.walker.terrain[:] = False
        ff = self.kin.gravity_ff()[:, self.up_idx] * self.cfg["FF"]
        upper = self.arm_step(plan["upper"] + ff, plan["rate"], lin)
        return self.walker.act(vel, plan["facing"], upper, plan["hand"])
