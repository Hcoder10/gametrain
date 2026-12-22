"""Players' habits and the cues they give away: the arena's opponents, vectorized (one per robot).

A Minecraft attack lands the instant the button is pressed, so a fighter reads what comes before it:
  crit    jumps while looking at you, to land a x1.5 critical hit on the way down (out of reach as it lands, it has
          wasted the jump and its charge);
  axe     swaps to an axe for a slow, heavy hit (9 half-hearts; swapping restarts the attack charge, 1.0 s for an axe),
          then swaps back;
  sprint  sprints in for a hit with extra knockback, then backs off to rush again;
  strafe  circles hard and changes direction, so it is hard to hit;
  shield  holds a shield up (frontal hits are blocked once it has been up 0.25 s) and must lower it to swing.
Every player must also be aiming at you to hit: its look turns toward you at a skill-dependent rate, so moving across
its view makes it miss. Each fight's opponent has one main habit, drawn per fight (four in five players have one; skill
sets how well they use it).

The robot sees four cues (CUES), all of which the game can read from a real player: its height off the ground (m),
how directly it aims at the robot (cosine of the aim error), an axe in hand (0/1), a shield raised (0/1).
"""
from __future__ import annotations

import math

import torch

from .spec import BLOCK_METRES

HABITS = ("plain", "crit", "axe", "sprint", "strafe", "shield")
H = {n: i for i, n in enumerate(HABITS)}
CUES = 4
JUMP_V = 0.42 * 20 * BLOCK_METRES  # m/s: a jump's take-off (1.25 blocks high)
GRAVITY = 32.0 * BLOCK_METRES  # m/s^2
SWORD, AXE = (6.0, 0.625), (9.0, 1.0)  # (half-hearts at full charge, seconds to charge)
SHIELD_UP_S = 0.25  # a raised shield blocks only after this long (vanilla: 5 ticks)
BODY_HALF = 0.3  # m: half the robot's width, for whether an aim is on target


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class Players:
    """State of n players. Positions and velocities stay in ArenaEnv (opp, opp_v); this holds the rest."""

    def __init__(self, n: int, dev, telegraph: bool = False):
        z = lambda: torch.zeros(n, device=dev)
        self.telegraph = telegraph
        self.habit = torch.zeros(n, dtype=torch.long, device=dev)
        self.z, self.vz, self.yaw, self.aim_rate = z(), z(), z(), z()
        self.axe = torch.zeros(n, dtype=torch.bool, device=dev)
        self.shield_t = z()  # seconds the shield has been up (0: down)
        self.strafe_dir = torch.ones(n, device=dev)
        # telegraphed duel state (combat_v3): windup -> committed strike -> recovery
        self.windup_t = z()
        self.windup_dur = torch.full((n,), 0.32, device=dev)
        self.strike_t = z()
        self.recov_t = z()
        self.strike_yaw = z()
        self.strike_side = torch.ones(n, device=dev)
        self.windup_started = torch.zeros(n, dtype=torch.bool, device=dev)
        # what happened this tick (for stats, the truth and the prediction targets)
        self.swung = torch.zeros(n, dtype=torch.bool, device=dev)
        self.crit = torch.zeros_like(self.swung)
        self.heavy = torch.zeros_like(self.swung)
        self.whiff = torch.zeros_like(self.swung)
        self.retreating = torch.zeros(n, dtype=torch.bool, device=dev)
        self.advancing = torch.zeros(n, dtype=torch.bool, device=dev)

    def reset(self, ids, skill, rand, to_robot_yaw):
        """A new fight: draw the habit (skill sets how likely a real one is) and the aim speed; stand, sword in hand,
        looking at the robot."""
        k = len(ids)
        sk = skill
        real = rand(k) < 0.8  # most players have a habit; skill sets how well they use it (aim, rhythm, charge)
        pick = 1 + (rand(k) * (len(HABITS) - 1)).long().clamp(max=len(HABITS) - 2)
        self.habit[ids] = torch.where(real, pick, torch.zeros_like(pick))
        self.aim_rate[ids] = (3.0 + 9.0 * sk) * (0.8 + 0.4 * rand(k))  # rad/s: 170 to 700 degrees a second
        self.z[ids], self.vz[ids], self.shield_t[ids] = 0.0, 0.0, 0.0
        self.axe[ids] = False
        self.yaw[ids] = to_robot_yaw
        self.strafe_dir[ids] = torch.where(rand(k) < 0.5, -1.0, 1.0)
        self.windup_t[ids] = 0.0
        self.strike_t[ids] = 0.0
        self.recov_t[ids] = 0.0
        self.strike_yaw[ids] = to_robot_yaw
        self.strike_side[ids] = torch.where(rand(k) < 0.5, -1.0, 1.0) if self.telegraph else 1.0
        self.windup_started[ids] = False

    def weapon(self):
        """(damage at full charge, seconds to charge) of what each holds."""
        dmg = torch.where(self.axe, torch.full_like(self.z, AXE[0]), torch.full_like(self.z, SWORD[0]))
        cd = torch.where(self.axe, torch.full_like(self.z, AXE[1]), torch.full_like(self.z, SWORD[1]))
        return dmg, cd

    def aim_error(self, d_to_robot: torch.Tensor) -> torch.Tensor:
        return wrap(torch.atan2(d_to_robot[:, 1], d_to_robot[:, 0]) - self.yaw)

    def cues(self, d_to_robot: torch.Tensor) -> torch.Tensor:
        """[n, CUES]: height off the ground, cos(aim error), axe in hand, shield raised."""
        return torch.stack([self.z, torch.cos(self.aim_error(d_to_robot)), self.axe.float(),
                            (self.shield_t > 0).float()], 1)

    def blocks(self, d_to_robot: torch.Tensor) -> torch.Tensor:
        """Whether a hit from the robot now lands on a raised shield (up long enough, the robot in front of it)."""
        return (self.shield_t >= SHIELD_UP_S) & (self.aim_error(d_to_robot).abs() < math.pi / 2)

    def step(self, dt, d_to_robot, dist, reach, run, strafe, want, opp_cd, sk, fighter, wait, rand,
             opp_hp_frac: torch.Tensor | None = None, my_hp_frac: torch.Tensor | None = None):
        """One control tick. d_to_robot [n, 2] (opponent -> robot, m), dist [n], reach [n] (m), run and strafe [n]
        (m/s), want [n, 2] (the movement the plain rules chose), opp_cd [n] (s since it last swung or swapped).
        Returns the new want, whether it swings, whether that hits, damage at full outcome, knockback multiplier, and
        opp_cd (swapping restarts the charge)."""
        n = len(dist)
        u = d_to_robot / dist[:, None]
        hab = self.habit
        ground = self.z <= 0.0
        # aim: the look turns toward the robot at its aim speed, with a little hand jitter
        err = self.aim_error(d_to_robot)
        turn = torch.maximum(torch.minimum(err, self.aim_rate * dt), -self.aim_rate * dt)
        self.yaw = wrap(self.yaw + turn + 0.02 * (rand(n) - 0.5))
        err = self.aim_error(d_to_robot)
        tol = torch.atan2(torch.full_like(dist, BODY_HALF), dist)
        dmg_full, charge_s = self.weapon()
        charged = opp_cd >= charge_s * (0.35 + 0.65 * sk)  # beginners swing before the charge is full
        full = opp_cd >= charge_s
        # movement habits
        side = torch.stack([-u[:, 1], u[:, 0]], 1)
        flip = (hab == H["strafe"]) & (rand(n) < dt / (0.5 + 0.7 * rand(n)))
        self.strafe_dir = torch.where(flip, -self.strafe_dir, self.strafe_dir)
        circle = side * (self.strafe_dir * 2.0 * strafe.clamp(min=0.4))[:, None]
        want = torch.where(((hab == H["strafe"]) & (dist < reach + 0.5))[:, None], 0.5 * want + circle, want)
        back = (hab == H["sprint"]) & (opp_cd < 0.6 * charge_s)  # after a hit it backs off, to rush in again
        want = torch.where(back[:, None], -u * (0.7 * run)[:, None], want)
        rush = (hab == H["sprint"]) & ~back & (dist > 0.8 * reach)
        want = torch.where(rush[:, None], u * (1.35 * run)[:, None], want)
        # Health-reactive PvP movement: advance aggressively when healthy/ahead; retreat & weave when wounded!
        if opp_hp_frac is not None and my_hp_frac is not None:
            low_retreat = fighter & (opp_hp_frac < 0.38) & (my_hp_frac > opp_hp_frac + 0.08)
            high_press = fighter & (~low_retreat) & ((opp_hp_frac > 0.58) | (opp_hp_frac > my_hp_frac + 0.18))
            self.retreating = low_retreat
            self.advancing = high_press
            # Wounded enemy flees & laterally weaves away to survive (forces G1 sprint-chase & cut-offs!)
            flee_v = -u * (0.92 * run)[:, None] + side * (self.strafe_dir * 0.45 * strafe.clamp(min=0.35))[:, None]
            want = torch.where(low_retreat[:, None], flee_v, want)
            # Healthy/advantaged enemy presses forward harder to keep pressure on the G1!
            press_v = u * (1.20 * run)[:, None] + side * (self.strafe_dir * 0.30 * strafe)[:, None]
            want = torch.where((high_press & (dist > 0.85 * reach))[:, None], press_v, want)
        else:
            self.retreating[:] = False
            self.advancing[:] = False
        # weapon swap: an axe user takes out its axe when close and charged (the charge starts again), swings it once
        swap = fighter & (hab == H["axe"]) & ~self.axe & full & (dist < reach + 1.0) & (rand(n) < dt / 0.4)
        self.axe = self.axe | swap
        opp_cd = torch.where(swap, torch.zeros_like(opp_cd), opp_cd)
        dmg_full, charge_s = self.weapon()  # what it holds now: a fresh axe has no charge (no swap-and-swing in one tick)
        charged = opp_cd >= charge_s * (0.35 + 0.65 * sk)
        full = opp_cd >= charge_s
        # jump for a critical hit: on the ground, charged, near reach, looking at the robot
        jump = fighter & (hab == H["crit"]) & ground & full & (dist < reach + 0.6) & (err.abs() < 0.5) & (rand(n) < dt / 0.25)
        self.vz = torch.where(jump, torch.full_like(self.vz, JUMP_V), self.vz)
        airborne = (self.z > 0.0) | jump
        rising = airborne & (self.vz > 0)
        # shield: up while it cannot swing yet and the robot is close; it must lower it to swing
        shielder = fighter & (hab == H["shield"]) & (dist < reach + 0.6)
        raise_ = shielder & ~charged
        self.shield_t = torch.where(raise_, self.shield_t + dt, torch.zeros_like(self.shield_t))
        # the swing: charged, roughly in reach and roughly aimed, when its rhythm says so; a crit jumper swings only
        # on the way down, and then at once; a raised shield is lowered this tick (no swing)
        rhythm = rand(n) < dt / wait
        falling = airborne & ~rising
        if self.telegraph:
            # Real telegraphed duel cadence: windup (0.28-0.36s, aim locked!) -> committed strike -> 0.42s recovery
            self.strike_t = (self.strike_t - dt).clamp(min=0.0)
            self.recov_t = (self.recov_t - dt).clamp(min=0.0)
            in_windup = self.windup_t > 0.0
            in_recov = self.recov_t > 0.0
            # During windup or recovery, opponent commits its momentum (slower footwork so sidesteps/counters work!)
            want = torch.where(in_windup[:, None], 0.35 * want, want)
            want = torch.where(in_recov[:, None], 0.45 * want, want)
            try_ = fighter & charged & (~in_windup) & (~in_recov) & (dist < 1.15 * reach) & (err.abs() < 2.2 * tol) & (self.shield_t == 0)
            start_wu = try_ & torch.where(hab == H["crit"], falling | (ground & ~jump & rhythm & (rand(n) < 0.3)), rhythm)
            dur = (0.36 - 0.08 * sk) + 0.04 * (rand(n) - 0.5)  # 0.28..0.38s physical windup window
            dur = torch.where(self.axe, dur + 0.08, dur)
            self.windup_dur = torch.where(start_wu, dur, self.windup_dur)
            self.windup_t = torch.where(start_wu, dur, (self.windup_t - dt).clamp(min=0.0))
            self.strike_yaw = torch.where(start_wu, self.yaw, self.strike_yaw)
            self.strike_side = torch.where(start_wu, -self.strike_side, self.strike_side)
            self.windup_started = start_wu
            swing = in_windup & (self.windup_t <= 0.0)
            # Hit tests against LOCKED strike_yaw (stepping offline > 0.42 rad or stepping back > reach dodges cleanly!)
            s_err = wrap(torch.atan2(d_to_robot[:, 1], d_to_robot[:, 0]) - self.strike_yaw).abs()
            hit = swing & (dist < reach) & (s_err < 0.42)
            self.strike_t = torch.where(swing, torch.full_like(self.strike_t, 0.14), self.strike_t)
            self.recov_t = torch.where(swing, torch.where(hit, torch.full_like(self.recov_t, 0.28), torch.full_like(self.recov_t, 0.46)), self.recov_t)
        else:
            self.windup_started[:] = False
            try_ = fighter & charged & (dist < 1.1 * reach) & (err.abs() < 2.5 * tol) & (self.shield_t == 0)
            swing = try_ & torch.where(hab == H["crit"], falling | (ground & ~jump & rhythm & (rand(n) < 0.3)), rhythm)
            hit = swing & (dist < reach) & (err.abs() < tol)
        self.crit = swing & falling & full  # a critical swing (it does x1.5 if it lands)
        self.heavy = swing & self.axe
        self.whiff = swing & ~hit
        frac = (opp_cd / charge_s).clamp(max=1.0)
        dmg = dmg_full * (0.2 + 0.8 * frac.square()) * torch.where(self.crit, 1.5, 1.0) * hit.float()
        kb = torch.where((hab == H["sprint"]) & rush, 1.6, 1.0)
        self.axe = self.axe & ~swing  # back to the sword after the axe hit (its charge starts again: opp_cd -> 0)
        opp_cd = torch.where(swing, torch.zeros_like(opp_cd), opp_cd)
        self.swung = swing
        # the jump's arc
        self.vz = torch.where(airborne, self.vz - GRAVITY * dt, self.vz)
        self.z = torch.where(airborne, (self.z + self.vz * dt).clamp(min=0.0), self.z)
        landed = airborne & (self.z <= 0.0) & (self.vz < 0)
        self.vz = torch.where(landed, torch.zeros_like(self.vz), self.vz)
        return want, swing, hit, dmg, kb, opp_cd

    def blade_pose(self, opp_xy: torch.Tensor, foot_z: torch.Tensor):
        """3D world (hilt [n,3], tip [n,3], phase [n] int: 0=guard, 1=windup, 2=strike, 3=recovery)
        of the opponent's sword for both realistic delayed-vision observation (Token 3) and video rendering."""
        yaw = torch.where((self.windup_t > 0.0) | (self.strike_t > 0.0), self.strike_yaw, self.yaw)
        c, s = torch.cos(yaw), torch.sin(yaw)
        fwd = torch.stack([c, s, torch.zeros_like(c)], 1)
        side_v = torch.stack([-s, c, torch.zeros_like(c)], 1)
        up = torch.zeros_like(fwd); up[:, 2] = 1.0
        sgn = self.strike_side[:, None]

        # Base shoulder/hand anchor on opponent capsule
        base = torch.stack([opp_xy[:, 0], opp_xy[:, 1], foot_z + self.z + 1.05], 1)
        # Neutral guard: right side, blade angled forward-up
        hilt = base + 0.28 * fwd - 0.26 * side_v
        dir_g = 0.72 * fwd + 0.15 * side_v + 0.67 * up

        # Windup: draw hilt back & high on strike_side so the telegraph is visually unmistakable
        wu_f = (1.0 - self.windup_t / self.windup_dur.clamp(min=0.05)).clamp(0.0, 1.0)
        in_wu = (self.windup_t > 0.0)[:, None]
        hilt_wu = base + (0.15 - 0.25 * wu_f[:, None]) * fwd + (0.42 * sgn) * side_v + (0.32 * wu_f[:, None]) * up
        dir_wu = (-0.25 * fwd + 0.55 * sgn * side_v + 0.80 * up)

        # Strike: fast sweeping arc across the front from +sgn to -sgn
        st_f = (1.0 - self.strike_t / 0.14).clamp(0.0, 1.0)
        in_st = (self.strike_t > 0.0)[:, None]
        sweep = (1.0 - 2.0 * st_f[:, None]) * sgn
        hilt_st = base + 0.42 * fwd + (0.35 * sweep) * side_v - 0.05 * up
        dir_st = 0.85 * fwd + (0.50 * sweep) * side_v - 0.10 * up

        # Recovery: blade low on follow-through side
        in_rc = ((self.recov_t > 0.0) & (~in_st.squeeze(1)) & (~in_wu.squeeze(1)))[:, None]
        hilt_rc = base + 0.30 * fwd - (0.35 * sgn) * side_v - 0.18 * up
        dir_rc = 0.55 * fwd - (0.55 * sgn) * side_v - 0.55 * up

        hilt = torch.where(in_rc, hilt_rc, hilt)
        hilt = torch.where(in_st, hilt_st, hilt)
        hilt = torch.where(in_wu, hilt_wu, hilt)
        bdir = torch.where(in_rc, dir_rc, dir_g)
        bdir = torch.where(in_st, dir_st, bdir)
        bdir = torch.where(in_wu, dir_wu, bdir)
        bdir = bdir / bdir.norm(dim=1, keepdim=True).clamp(min=1e-4)
        tip = hilt + 0.68 * bdir
        phase = torch.zeros(len(opp_xy), dtype=torch.long, device=opp_xy.device)
        phase = torch.where(in_rc.squeeze(1), torch.full_like(phase, 3), phase)
        phase = torch.where(in_st.squeeze(1), torch.full_like(phase, 2), phase)
        phase = torch.where(in_wu.squeeze(1), torch.full_like(phase, 1), phase)
        return hilt, tip, phase
