"""General Phase-3 teacher: ONE object that dispatches per world on its CURRENT command mode (GeneralSystem1Env).

    from gameborn.general_experts import make_general_teacher
    t = make_general_teacher(env)          # env: GeneralSystem1Env (or anything with the same accessors)
    t.reset(mask)                          # (n,) bool: worlds the env just reset (info["reset"] / done)
    a = t.act(env)                         # (n, 41) raw action for the current state; reads env state, never writes it

Dispatch (env.c["mode"], re-read every step, so a command switched mid-episode is picked up from wherever the robot is):
  PICK_AND_PLACE (1) -> interact_skill.PickPlaceSkill   (FULL / GRASP_ONLY / PLACE_HELD by env.c["phase"])
  PUSH_PULL_OPEN (3) -> open_skill.OpenTeacher (Open specialist) when importable, else
                        interact_skill.PushOpenSkill    (door push + walk-through, chest lid lift)
  CLIMB_STEP     (4) -> climb_skill.ClimbTeacher (Climb specialist) when importable, else interact_skill.ClimbSkill
  MOVE_FLANK (0), STRIKE_TARGET (2) -> flank_skill.FlankTeacher (Sword agent), called EVERY step for all worlds so its
                     walkers' recurrent state stays warm; its rows are used only where the mode is 0/2
  HOLD (5)           -> stand balanced at the current facing, keep the hands' applied command (keeps whatever is held)
Switch handling: the interact skills share ONE PostureWalker (walker_v2), run every step for every world (warm
recurrent state). A world that is squatting (reach posture) when its mode switches to MOVE/STRIKE stays under the
interact runner until it has stood up (<= ~1.5 s), so the leg posture never jumps. All phase logic is derived from
the current state (see interact_skill), so GRASP_ONLY -> PLACE_HELD continues from the carried state, and a command
changed mid-reach falls back to the new mode's stance from wherever the arm is (rate-limited).
"""
from __future__ import annotations

import warnings

import torch

from .interact_skill import PickPlaceSkill, PostureWalker, SkillRunner

MOVE_FLANK, PICK_AND_PLACE, STRIKE_TARGET, PUSH_PULL_OPEN, CLIMB_STEP, HOLD = range(6)


# ==================================================================================================== geometry adapters
def pick_geo_general(env) -> dict:
    """Privileged PICK geometry from GeneralSystem1Env's per-world command record (env.c) and state accessors."""
    from . import commands as C
    from .general_env import EID, NI
    n, dev = env.n, env.dev
    ar = torch.arange(n, device=dev)
    c = env.c
    item = c["e0"].clamp(0, NI - 1)
    P = env.item_pos_i()
    V = env.item_vel_i()
    Q = env.qpos[:, env.iq[:, None] + 3 + torch.arange(4, device=dev)]          # (n, NI, 4)
    ip, iv, iq = P[ar, item], V[ar, item], Q[ar, item]
    half = env.item_halfs[ar, item]
    e1 = c["e1"]
    dpos = ip + torch.tensor([0.0, 0.0, -100.0], device=dev)    # no slot (GRASP_ONLY): never 'near the slot'
    dhalf = torch.full((n, 3), 0.05, device=dev)
    dyaw = torch.zeros(n, device=dev)
    dn = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3).clone()
    for nm in C.SLOTS:
        m = e1 == EID[nm]
        if not bool(m.any()):
            continue
        ctr, hal, sy = env.slot_box(nm)
        dpos = torch.where(m[:, None], ctr, dpos)
        dhalf = torch.where(m[:, None], hal, dhalf)
        dyaw = torch.where(m, sy, dyaw)
        if nm.startswith("furnace"):
            ins = torch.stack([-torch.cos(sy), -torch.sin(sy), torch.zeros_like(sy)], 1)
            dn = torch.where(m[:, None], ins, dn)
    phase = c["phase"].clone()
    phase = torch.where(e1 < 0, torch.ones_like(phase), phase)       # no slot: GRASP_ONLY behaviour
    sup = getattr(env, "sup0", None)
    if sup is None:
        sup = env.item_support_now()[ar, item]

    def clear(xy):  # (n, k, 2) -> (n, k) bool: floor under the point (no fixture footprint)
        return env.support_height(xy) < 0.02
    return dict(item_pos=ip, item_quat=iq, item_vel=iv, item_half=half, support_z=sup, dst_pos=dpos, dst_n=dn,
                dst_half=dhalf, dst_yaw=dyaw, phase=phase, clear_fn=clear, height_fn=env.support_height)


# ==================================================================================================== teacher
class GeneralTeacher:
    def __init__(self, env, flank: bool = True, walker_path: str | None = None):
        self.env = env
        self.dev = env.dev
        self.walker = PostureWalker(env, walker_path)
        self.pick = PickPlaceSkill(env, walker=self.walker)
        # Phase 4: the LEFT-hand PICK teacher (mirror image of the right-hand recipe), used where env.c["hand"] == 0
        # (CommandSpec.hand: auto = left while the sword is held in the right hand); the right hand then keeps the sword
        self.pick_l = PickPlaceSkill(env, side=0, walker=self.walker, kin=self.pick.kin)
        self.runner = SkillRunner(env, self.walker)
        self.skills = {PICK_AND_PLACE: (self.pick, pick_geo_general)}
        # GB_PICK_MODE=bi: two-hand palm-cradle PICK (round 2); default "single" = PickPlaceSkill v3
        import os as _os
        if _os.environ.get("GB_PICK_MODE", "single") == "bi":
            from .interact_skill import CradlePickSkill
            self.pick_bi = CradlePickSkill(env, walker=self.walker, kin=self.pick.kin)
            self.skills[PICK_AND_PLACE] = (self.pick_bi, pick_geo_general)
        try:
            from .interact_skill import PushOpenSkill, push_geo_general
            self.push = PushOpenSkill(env, walker=self.walker, kin=self.pick.kin)
            self.skills[PUSH_PULL_OPEN] = (self.push, push_geo_general)
        except ImportError:
            self.push = None
        try:
            from .interact_skill import ClimbSkill, climb_geo_general
            self.climb = ClimbSkill(env, walker=self.walker, kin=self.pick.kin)
            self.skills[CLIMB_STEP] = (self.climb, climb_geo_general)
        except ImportError:
            self.climb = None
        # CLIMB_STEP: the Climb specialist's ClimbTeacher (gameborn/climb_skill.py, step-capable walker) when present;
        # interact_skill.ClimbSkill (walker_v2, measured to stall at the riser) is the fallback
        self.climb_ext = None
        try:
            from .climb_skill import ClimbTeacher
            self.climb_ext = ClimbTeacher(env)
        except Exception as ex:
            warnings.warn(f"general_experts: ClimbTeacher unavailable ({ex!r}); CLIMB uses interact_skill.ClimbSkill")
        # PUSH_PULL_OPEN: the Open specialist's OpenTeacher (gameborn/open_skill.py) when importable, else PushOpenSkill
        self.open_ext = None
        try:
            from .open_skill import OpenTeacher
            self.open_ext = OpenTeacher(env)
        except Exception as ex:
            warnings.warn(f"general_experts: OpenTeacher unavailable ({ex!r}); PUSH uses interact_skill.PushOpenSkill")
        self.flank = None
        if flank:
            try:
                from .flank_skill import FlankTeacher
                self.flank = FlankTeacher(env)
            except Exception as ex:   # the Sword agent's module is optional for the interact primitives
                warnings.warn(f"general_experts: FlankTeacher unavailable ({ex!r}); MOVE/STRIKE worlds will HOLD")
        self.last_mode = torch.full((env.n,), HOLD, dtype=torch.long, device=self.dev)
        # observable-phase sync every act() (GB_PICK_SYNC=1, default): the evaluated teacher == the labelling teacher
        import os as _os2
        self.sync = _os2.environ.get("GB_PICK_SYNC", "1") == "1"

    def pick_hand(self) -> torch.Tensor:
        """(n,) long: the hand each world's PICK uses (0 left, 1 right) = the command's hand (env.c["hand"], observable
        in the command encoding); envs without the field: right."""
        e = self.env
        h = e.c.get("hand") if hasattr(e, "c") and isinstance(e.c, dict) else None
        if h is None:
            return torch.ones(e.n, dtype=torch.long, device=self.dev)
        return h.long()

    def sync_from_obs(self, env=None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Observable-phase sync for DAgger labelling (Phase 4, pick). Re-derives the interact teachers' only
        integrated state from the measured robot state in the masked worlds (default: worlds in PICK / PUSH / CLIMB
        mode), so a label never depends on a history the student did not produce:
          walker.squat (knee offset the teacher believes it commands) <- the offset that explains the measured pelvis drop
          whenever the two disagree by more than 0.30 rad (in teacher-executed rollouts they agree to the PD sag, so
          the sync is a no-op there); walker.pitch <- 0 (PICK does not use it).
        Every other PICK phase flag (approach, squat, reach, close, lift, carry, insert, release) is recomputed from
        state at every call of act(); the palm servo integrates in the APPLIED action (the student's last action).
        Returns the (n,) bool mask of worlds whose squat was corrected. Never writes env state."""
        e = self.env
        if mask is None:
            md = self.mode()
            mask = (md == PICK_AND_PLACE) | (md == PUSH_PULL_OPEN) | (md == CLIMB_STEP)
        from .interact_skill import SQUAT_DROP, SQUAT_K
        # squat estimate from the measured pelvis drop below the standing height (inverse of the measured squat table;
        # the walker's own standing knee angle varies, the pelvis height is what the squat offset changes)
        drop = (e.stand_z - (e.qpos[:, 2] - e.support_height(e.qpos[:, :2], e.qpos[:, 2]))).clamp(0.0, SQUAT_DROP[-1])
        est = torch.zeros_like(drop)
        for i in range(1, len(SQUAT_K)):
            d0, d1, k0, k1 = SQUAT_DROP[i - 1], SQUAT_DROP[i], SQUAT_K[i - 1], SQUAT_K[i]
            est = torch.where((drop > d0) & (drop <= d1), k0 + (drop - d0) / (d1 - d0) * (k1 - k0), est)
        bad = mask & ((self.walker.squat - est).abs() > 0.30)
        self.walker.squat = torch.where(bad, est, self.walker.squat)
        self.walker.pitch = torch.where(mask & (self.walker.pitch.abs() > 0.12), torch.zeros_like(self.walker.pitch),
                                        self.walker.pitch)
        return bad

    def reset(self, mask: torch.Tensor):
        self.runner.reset(mask)
        self.pick.reset(mask)
        self.pick_l.reset(mask)
        if getattr(self, "pick_bi", None) is not None:
            self.pick_bi.reset(mask)
        if self.climb_ext is not None:
            self.climb_ext.reset(mask)
        if self.open_ext is not None:
            self.open_ext.reset(mask)
        if self.flank is not None:
            self.flank.reset(mask)

    def mode(self) -> torch.Tensor:
        e = self.env
        if hasattr(e, "c"):
            return e.c["mode"]
        return torch.full((e.n,), HOLD, dtype=torch.long, device=self.dev)

    def hold_plan(self) -> dict:
        """Stand balanced at the current facing; arms and hands keep their applied command (keeps a held item)."""
        e = self.env
        n = e.n
        _, yaw = self.pick.root()
        return dict(vel_w=torch.zeros(n, 2, device=self.dev), facing=yaw,
                    upper=e.filter.body[:, self.pick.up_idx].clone(), hand=e.filter.hand * 2 - 1,
                    rate=torch.full((n,), 0.05, device=self.dev), squat=torch.zeros(n, device=self.dev),
                    pitch=torch.zeros(n, device=self.dev),
                    walking=torch.zeros(n, dtype=torch.bool, device=self.dev),
                    lin=torch.zeros(n, dtype=torch.bool, device=self.dev),
                    terrain=torch.zeros(n, dtype=torch.bool, device=self.dev))

    @staticmethod
    def _merge(base: dict, new: dict, m: torch.Tensor) -> dict:
        out = {}
        for k, v in base.items():
            w = new.get(k, v)
            if not torch.is_tensor(w):
                w = torch.full_like(v, w)
            mm = m.view(-1, *([1] * (v.dim() - 1)))
            out[k] = torch.where(mm, w, v)
        return out

    @torch.no_grad()
    def act(self, env=None) -> torch.Tensor:
        e = self.env
        mode = self.mode()
        plan = self.hold_plan()
        if self.sync:
            self.sync_n = getattr(self, "sync_n", 0) + int(self.sync_from_obs(e).sum())
        for md, (skill, geo_fn) in self.skills.items():
            m = mode == md
            if bool(m.any()):
                if md == PICK_AND_PLACE and skill is self.pick:
                    hd = self.pick_hand()
                    geo = geo_fn(e)
                    sw = e.sword_held() if hasattr(e, "sword_held") else torch.zeros_like(m)
                    if bool((m & (hd == 1)).any()):
                        self.pick.keep_other = torch.zeros_like(m)
                        plan = self._merge(plan, self.pick.plan(geo), m & (hd == 1))
                    if bool((m & (hd == 0)).any()):
                        dr = dict(self.pick.dbg) if bool((m & (hd == 1)).any()) else {}
                        self.pick_l.keep_other = sw          # the sword stays in the right hand (arm + hand applied)
                        plan = self._merge(plan, self.pick_l.plan(geo), m & (hd == 0))
                        # debug view (eval funnels / traces read pick.dbg): per world from the hand it uses
                        dl = self.pick_l.dbg
                        self.pick.dbg = {k: (torch.where((hd == 0).view(-1, *([1] * (v.dim() - 1))), v, dr[k])
                                             if k in dr and torch.is_tensor(v) and dr[k].shape == v.shape else v)
                                         for k, v in dl.items()}
                    continue
                plan = self._merge(plan, skill.plan(geo_fn(e)), m)
        a = self.runner.act(plan, self.pick)
        if self.climb_ext is not None:          # called every step (warm recurrent state), used where mode == CLIMB
            cm = (mode == CLIMB_STEP) & (self.walker.squat < 0.03) & (self.walker.pitch < 0.03)
            ac = self.climb_ext.act(e)
            a = torch.where(cm[:, None], ac, a)
        if self.open_ext is not None:          # called every step (warm state), used where mode == PUSH
            om = (mode == PUSH_PULL_OPEN) & (self.walker.squat < 0.03) & (self.walker.pitch < 0.03)
            ao = self.open_ext.act(e)
            a = torch.where(om[:, None], ao, a)
        if self.flank is not None:
            fm = ((mode == MOVE_FLANK) | (mode == STRIKE_TARGET)) & (self.walker.squat < 0.03) & (self.walker.pitch < 0.03)
            af = self.flank.act(e, mask=fm)
            a = torch.where(fm[:, None], af, a)
        self.last_mode = mode.clone()
        return a


def make_general_teacher(env, flank: bool = True, walker_path: str | None = None) -> GeneralTeacher:
    return GeneralTeacher(env, flank=flank, walker_path=walker_path)
