"""Physical Ranged Weapons & Throwables for Unitree G1 + BrainCo Revo2 Touch Hands (GPU-vectorized).

1) BowPhysics:
   - Left BrainCo Revo2 hand holds the bow riser (`bow_rest`).
   - Right BrainCo Revo2 hand grabs the bowstring (`bow_string_home`, grip_r > 0) and pulls it physically back.
   - Real Hooke's-law elastic string tension F = k_bow * draw_dist (up to ~38 N) is applied directly to BOTH
     `left_wrist_yaw_link` and `right_wrist_yaw_link` via `xfrc_applied`, so the humanoid must brace its core/legs!
   - Opening the right Revo2 fingers (grip_r <= 0) looses a ballistic arrow along `normalize(bow_rest - right_palm)`
     with speed proportional to draw length (12..54 m/s), real gravity, drag, and 3D capsule hit detection!

2) ThrowablePhysics (ender_pearl, wind_charge, splash_heal, splash_harm):
   - Held physically in right Revo2 hand while grip_r > 0.
   - Accelerating the right arm and opening right Revo2 fingers (grip_r <= 0) launches the item with TRUE physical
     wrist 3D velocity + release angle along a real ballistic parabola!
   - Impacts trigger authentic Minecraft physics:
       * ender_pearl: teleports robot cleanly above landing surface (crosses chasms / scales towers / flanks!)
       * wind_charge: radial blast impulse (+vertical super-jump boost on self, knockback on opponent!)
       * splash_heal: restores +6 HP when splashed near self
       * splash_harm: deals 6 splash damage when splashed near opponent
"""
from __future__ import annotations

import mujoco
import torch

from .arena import HITBOX_H, HITBOX_R, _segment_to_vertical
from .env import ground_at

GRAV = 9.81
THROW_KINDS = ("ender_pearl", "wind_charge", "splash_heal", "splash_harm")
TK = {name: i for i, name in enumerate(THROW_KINDS)}


class BowPhysics:
    """Vectorized 2-handed physical draw-back bow + ballistic arrow simulation."""

    def __init__(self, sim, n: int, dt: float = 0.02, k_bow: float = 65.0, max_draw: float = 0.56,
                 min_draw: float = 0.16, nock_reach: float = 0.30):
        import warp as wp
        self.sim, self.n, self.dt = sim, n, dt
        self.dev = sim.qpos.device
        self.k_bow, self.max_draw, self.min_draw, self.nock_reach = k_bow, max_draw, min_draw, nock_reach
        m = sim.robot.model

        self.s_rpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self.s_lpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self.s_rest = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "bow_rest")
        self.s_home = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "bow_string_home")
        assert self.s_rest >= 0 and self.s_home >= 0, "BowPhysics requires free_bow() in spec.build(add=...)"

        self.b_lwrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self.b_rwrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.site = wp.to_torch(sim.d.site_xpos)
        self.xfrc = wp.to_torch(sim.d.xfrc_applied)

        z = lambda *sh: torch.zeros(*sh, device=self.dev)
        self.nocked = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.draw = z(n)                # current physical draw length (m)
        self.max_draw_seen = z(n)       # peak draw achieved during current pull
        self.tension = z(n)             # current physical bowstring tension (N)
        self.fired_step = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.last_draw_fired = z(n)
        # Active ballistic arrow state (1 in-flight arrow per env)
        self.arrow_live = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.arrow_pos = z(n, 3)
        self.arrow_vel = z(n, 3)
        self.arrow_dmg = z(n)
        self.arrow_t = z(n)
        self.arrow_hit = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.arrow_hit_dmg = z(n)

    def reset(self, ids: torch.Tensor) -> None:
        if len(ids) == 0:
            return
        self.nocked[ids] = False
        self.draw[ids] = 0.0
        self.max_draw_seen[ids] = 0.0
        self.tension[ids] = 0.0
        self.fired_step[ids] = False
        self.arrow_live[ids] = False
        self.arrow_hit[ids] = False
        self.arrow_hit_dmg[ids] = 0.0

    def apply_draw_forces(self, grip_r: torch.Tensor, enabled: torch.Tensor | None = None) -> None:
        """Called BEFORE sim.step: latch bowstring when right Revo2 hand closes near bow_string_home,
        compute real draw length, apply physical Hooke's-law tension onto both wrists, and fire arrow on release!"""
        en = torch.ones(self.n, dtype=torch.bool, device=self.dev) if enabled is None else enabled
        want_r = (grip_r > 0.0) & en
        rpalm = self.site[:, self.s_rpalm]
        rest = self.site[:, self.s_rest]
        home = self.site[:, self.s_home]

        d_home = (rpalm - home).norm(dim=-1)
        # Catch string when closing fingers near home position
        catch = want_r & (~self.nocked) & (d_home < self.nock_reach)
        was_nocked = self.nocked.clone()
        # Draw vector from right hand (nock) toward left bow rest (aim axis!)
        aim_vec = rest - rpalm
        span = aim_vec.norm(dim=-1).clamp(min=1e-4)
        aim_dir = aim_vec / span[:, None]
        draw_now = (span - 0.14).clamp(0.0, self.max_draw)

        # Release: was nocked and right fingers opened -> LOOSE ARROW!
        release = was_nocked & (~want_r) & en
        fire = release & (self.draw >= self.min_draw)
        self.fired_step = fire
        self.last_draw_fired = torch.where(fire, self.draw, self.last_draw_fired)

        if fire.any():
            frac = (self.draw / self.max_draw).clamp(0.0, 1.0)
            spd = 12.0 + 42.0 * frac  # 12..54 m/s real recurve arrow speed
            dmg = 2.0 + 8.0 * frac + torch.where(frac >= 0.88, 2.0, 0.0)
            self.arrow_live = torch.where(fire, torch.ones_like(self.arrow_live), self.arrow_live)
            self.arrow_pos = torch.where(fire[:, None], rest + 0.05 * aim_dir, self.arrow_pos)
            self.arrow_vel = torch.where(fire[:, None], aim_dir * spd[:, None], self.arrow_vel)
            self.arrow_dmg = torch.where(fire, dmg, self.arrow_dmg)
            self.arrow_t = torch.where(fire, torch.zeros_like(self.arrow_t), self.arrow_t)

        # Tear if right hand moves impossibly far (> max_draw + 0.25)
        torn = was_nocked & (span > self.max_draw + 0.35)
        self.nocked = (was_nocked | catch) & want_r & (~torn) & en
        self.draw = torch.where(self.nocked, draw_now, torch.zeros_like(self.draw))
        self.max_draw_seen = torch.where(self.nocked, torch.maximum(self.max_draw_seen, self.draw), torch.zeros_like(self.max_draw_seen))
        self.tension = self.k_bow * self.draw * self.nocked.float()

        # Apply real Newton's-3rd-law bowstring tension forces to BOTH wrists (world frame, first 3 of xfrc[6])
        f_r = aim_dir * self.tension[:, None]     # pulls right hand forward toward bow rest
        f_l = -f_r                                 # pushes left bow hand back toward shooter
        self.xfrc[:, self.b_rwrist, :3] = f_r
        self.xfrc[:, self.b_lwrist, :3] = f_l

    def step_arrows(self, heights: torch.Tensor, cell: float, opp_xy: torch.Tensor | None = None) -> None:
        """Advance ballistic arrows 1 control tick and test 3D segment hits against opponent & terrain."""
        self.arrow_hit[:] = False
        self.arrow_hit_dmg[:] = 0.0
        if not self.arrow_live.any():
            return
        p0 = self.arrow_pos.clone()
        self.arrow_vel[:, 2] -= GRAV * self.dt
        self.arrow_vel *= 0.992  # realistic aerodynamic arrow drag
        p1 = p0 + self.arrow_vel * self.dt
        self.arrow_pos = torch.where(self.arrow_live[:, None], p1, self.arrow_pos)
        self.arrow_t = torch.where(self.arrow_live, self.arrow_t + self.dt, self.arrow_t)

        # Opponent 3D capsule hit test (segment p0 -> p1 against opponent cylinder)
        if opp_xy is not None:
            foot_z = ground_at(heights, cell, opp_xy[:, 0], opp_xy[:, 1])
            d_hit = _segment_to_vertical(p0, p1, opp_xy, foot_z, foot_z + HITBOX_H)
            hit = self.arrow_live & (d_hit < HITBOX_R + 0.08)
            self.arrow_hit = hit
            self.arrow_hit_dmg = torch.where(hit, self.arrow_dmg, torch.zeros_like(self.arrow_dmg))
            self.arrow_live = self.arrow_live & (~hit)

        # Ground collision or timeout (3.0 s)
        gz = ground_at(heights, cell, self.arrow_pos[:, 0], self.arrow_pos[:, 1])
        landed = self.arrow_live & ((self.arrow_pos[:, 2] <= gz + 0.02) | (self.arrow_t >= 3.0))
        self.arrow_live = self.arrow_live & (~landed)


class ThrowablePhysics:
    """Physical arm-thrown Minecraft projectiles: ender_pearl, wind_charge, splash_heal, splash_harm.

    The robot physically holds the item in its right Revo2 hand (grip_r > 0), accelerates its hand
    in a real throwing arc, and opens its right fingers (grip_r <= 0) to release it with TRUE wrist velocity!
    """

    def __init__(self, sim, n: int, dt: float = 0.02, min_release_speed: float = 0.85):
        import warp as wp
        self.sim, self.n, self.dt = sim, n, dt
        self.dev = sim.qpos.device
        self.min_speed = min_release_speed
        m = sim.robot.model
        self.s_rpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self.b_rwrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.site = wp.to_torch(sim.d.site_xpos)
        self.xmat = wp.to_torch(sim.d.xmat)

        z = lambda *sh: torch.zeros(*sh, device=self.dev)
        self.kind = torch.zeros(n, dtype=torch.long, device=self.dev)  # TK index
        self.holding = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.prev_palm = z(n, 3)
        self.live = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.pos = z(n, 3)
        self.vel = z(n, 3)
        self.t = z(n)
        # Per-tick impact outcomes
        self.thrown_step = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.impact_step = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.impact_pos = z(n, 3)
        self.teleported = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.wind_boost = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.healed = z(n)
        self.splash_dmg = z(n)

    def reset(self, ids: torch.Tensor, kinds: torch.Tensor | None = None) -> None:
        if len(ids) == 0:
            return
        if kinds is not None:
            self.kind[ids] = kinds
        self.holding[ids] = True
        self.live[ids] = False
        self.prev_palm[ids] = self.site[ids, self.s_rpalm]
        self.thrown_step[ids] = False
        self.impact_step[ids] = False
        self.teleported[ids] = False
        self.wind_boost[ids] = False
        self.healed[ids] = 0.0
        self.splash_dmg[ids] = 0.0

    def step(
        self,
        grip_r: torch.Tensor,
        heights: torch.Tensor,
        cell: float,
        opp_xy: torch.Tensor | None = None,
        opp_v: torch.Tensor | None = None,
        enabled: torch.Tensor | None = None,
    ) -> None:
        en = torch.ones(self.n, dtype=torch.bool, device=self.dev) if enabled is None else enabled
        palm = self.site[:, self.s_rpalm]
        v_palm = ((palm - self.prev_palm) / self.dt).nan_to_num(0.0)
        self.prev_palm = palm.clone()

        self.thrown_step[:] = False
        self.impact_step[:] = False
        self.teleported[:] = False
        self.wind_boost[:] = False
        self.healed[:] = 0.0
        self.splash_dmg[:] = 0.0

        # Physical release: holding in Revo2 hand + opens right fingers + meaningful arm throw velocity!
        want_release = self.holding & (~self.live) & en & (grip_r <= 0.0)
        spd = v_palm.norm(dim=-1)
        throw = want_release & (spd >= self.min_speed)
        if throw.any():
            fwd = self.xmat[:, self.b_rwrist].reshape(-1, 3, 3)[:, :, 0]
            # Launch velocity directly from physical arm whip + finger-tip forward snap!
            v_launch = 2.2 * v_palm + 2.2 * fwd
            self.live = torch.where(throw, torch.ones_like(self.live), self.live)
            self.holding = torch.where(throw, torch.zeros_like(self.holding), self.holding)
            self.pos = torch.where(throw[:, None], palm + 0.08 * fwd, self.pos)
            self.vel = torch.where(throw[:, None], v_launch, self.vel)
            self.t = torch.where(throw, torch.zeros_like(self.t), self.t)
            self.thrown_step = throw

        if not self.live.any():
            return

        # Advance ballistic trajectory (wind charges have low gravity like Minecraft!)
        is_wind = self.kind == TK["wind_charge"]
        g_vec = torch.where(is_wind, torch.full((self.n,), 1.5, device=self.dev), torch.full((self.n,), GRAV, device=self.dev))
        self.vel[:, 2] -= g_vec * self.dt
        self.vel *= 0.995
        p_next = self.pos + self.vel * self.dt
        self.pos = torch.where(self.live[:, None], p_next, self.pos)
        self.t = torch.where(self.live, self.t + self.dt, self.t)

        # Check terrain or opponent impact
        gz = ground_at(heights, cell, self.pos[:, 0], self.pos[:, 1])
        hit_ground = self.live & (self.pos[:, 2] <= gz + 0.06)
        hit_opp = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        if opp_xy is not None:
            opp_z = ground_at(heights, cell, opp_xy[:, 0], opp_xy[:, 1]) + 0.9
            d_opp = torch.sqrt((self.pos[:, 0] - opp_xy[:, 0]).square() + (self.pos[:, 1] - opp_xy[:, 1]).square()
                               + (self.pos[:, 2] - opp_z).square())
            hit_opp = self.live & (d_opp < 0.65)
        timeout = self.live & (self.t >= 3.5)
        imp = hit_ground | hit_opp | timeout
        if not imp.any():
            return

        self.impact_step = imp
        self.impact_pos = torch.where(imp[:, None], self.pos, self.impact_pos)
        self.live = self.live & (~imp)

        # 1) Ender Pearl: teleport robot cleanly above impact point (stick the landing!)
        ep = imp & (self.kind == TK["ender_pearl"]) & (~timeout)
        if ep.any():
            eids = ep.nonzero(as_tuple=False).squeeze(-1)
            iz = ground_at(heights, cell, self.pos[eids, 0], self.pos[eids, 1])
            self.sim.qpos[eids, 0] = self.pos[eids, 0]
            self.sim.qpos[eids, 1] = self.pos[eids, 1]
            self.sim.qpos[eids, 2] = iz + 0.80
            self.sim.qvel[eids, 0:3] = 0.25 * self.vel[eids].clamp(-4.0, 4.0)
            self.teleported[eids] = True

        # 2) Wind Charge: radial blast impulse on robot (enables real 3-4 block wind-charge super-jump!) + opponent KB
        wc = imp & (self.kind == TK["wind_charge"]) & (~timeout)
        if wc.any():
            me = self.sim.qpos[:, 0:3]
            dv = me - self.pos
            r = dv.norm(dim=-1).clamp(min=0.25)
            near_me = wc & (r < 3.6)
            if near_me.any():
                u = dv / r[:, None]
                strength = (3.8 / (r + 0.45)).clamp(max=5.2)
                imp_v = u * strength[:, None]
                imp_v[:, :2] = imp_v[:, :2].clamp(-2.2, 2.2)
                imp_v[:, 2] = (imp_v[:, 2] + 3.0).clamp(min=2.4, max=4.4)  # crisp landable Minecraft wind-charge super-jump!
                self.sim.qvel[:, 0:3] = torch.where(near_me[:, None], self.sim.qvel[:, 0:3] + imp_v, self.sim.qvel[:, 0:3])
                self.wind_boost = near_me
            if opp_xy is not None and opp_v is not None:
                do = opp_xy - self.pos[:, :2]
                ro = do.norm(dim=-1).clamp(min=0.25)
                near_o = wc & (ro < 3.8)
                if near_o.any():
                    opp_v[:] = torch.where(near_o[:, None], opp_v + (do / ro[:, None]) * 5.5, opp_v)

        # 3) Splash Heal Potion: heals robot if splashed within 3.2m of self
        sh = imp & (self.kind == TK["splash_heal"]) & (~timeout)
        if sh.any():
            r_self = (self.sim.qpos[:, 0:3] - self.pos).norm(dim=-1)
            self.healed = torch.where(sh & (r_self < 3.2), 6.0 * (1.0 - r_self / 3.5).clamp(min=0.3), self.healed)

        # 4) Splash Harm Potion: damages opponent if splashed within 3.2m of opponent
        sd = imp & (self.kind == TK["splash_harm"]) & (~timeout)
        if sd.any() and opp_xy is not None:
            r_opp = (opp_xy - self.pos[:, :2]).norm(dim=-1)
            self.splash_dmg = torch.where(sd & (r_opp < 3.2), 6.0 * (1.0 - r_opp / 3.5).clamp(min=0.3), self.splash_dmg)
