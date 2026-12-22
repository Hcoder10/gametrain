"""TacticalArenaEnv: Unified Minecraft World + Structures + PBR Depth-Map Terrain + Full Tactical Arsenal.

Combines:
  1. Real mined Minecraft Overworld patches + multi-elevation structures (villages, desert temples,
     watchtowers, chasm bridges) with climbable Revo2 handhold rungs (`bar=True`).
  2. Synchronized Procedural PBR Depth-Map Terrain (granular sand, gravel pebbles, dirt/grass/mud clods,
     cobblestone/stone-brick mortar grooves, oak planks, snow, ice, netherrack) matching the LabPBR 1.3 pack.
  3. Full Physical Tactical Arsenal using the SAME 31-dim G1 + BrainCo Revo2 action space (29 joints + 2 grips):
       - mode 0: sword        (Revo2 1h/2h physical sword duel, combat_v3)
       - mode 1: bow          (Real 2-handed physical draw-back recurve bow, Hooke's-law tension, ballistic arrows)
       - mode 2: ender_pearl  (Arm-thrown ender pearl -> teleportation across chasms / high ground / flanking!)
       - mode 3: wind_charge  (Arm-thrown wind charge -> vertical super-jump boost & radial knockback blast!)
       - mode 4: splash_heal  (Arm-thrown healing splash potion -> +6 HP self-recovery when low HP!)
       - mode 5: splash_harm  (Arm-thrown harming splash potion -> -6 HP splash damage on opponent!)
       - mode 6: climb        (Revo2 physical climbing on `bar=True` watchtower/house rungs via `Grip`!)
"""
from __future__ import annotations

import math
import numpy as np
import torch

from .arena import ArenaEnv, HEALTH, HITBOX_H, HITBOX_R
from .env import ground_at
from .fmp import heading_yaw_from_quat, rot_z_inv
from .hands import Grip, grip_loads, nearest_on_segments
from .ranged import BowPhysics, ThrowablePhysics, TK
from .spec import BLOCK_METRES
from .terrain import TILE

TACTICAL_MODES = ("sword", "bow", "ender_pearl", "wind_charge", "splash_heal", "splash_harm", "climb")
TM = {name: i for i, name in enumerate(TACTICAL_MODES)}
TACTICAL_OBS = 16  # 7 mode one-hot + 5 bow/throwable state + 3 climb hold rel + 1 elev diff


def extract_tile_holds(terrain) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-tile climbable bar segments `[tiles, H, 2, 3]` and counts `[tiles]` from `terrain.boxes`."""
    tile_m = TILE * BLOCK_METRES
    n_cols = len(terrain.kinds)
    n_tiles = terrain.levels * n_cols
    per_tile: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_tiles)]
    for b in terrain.boxes:
        if not getattr(b, "bar", False):
            continue
        cx, cy, cz = b.center
        hx, hy, hz = b.half
        c = max(0, min(n_cols - 1, int(cx // tile_m)))
        r = max(0, min(terrain.levels - 1, int((-cy) // tile_m)))
        tid = r * n_cols + c
        # Segment runs along the box's longest horizontal axis
        if hx >= hy:
            a = np.array([cx - hx, cy, cz], dtype=np.float32)
            e = np.array([cx + hx, cy, cz], dtype=np.float32)
        else:
            a = np.array([cx, cy - hy, cz], dtype=np.float32)
            e = np.array([cx, cy + hy, cz], dtype=np.float32)
        per_tile[tid].append((a, e))
    max_h = max(1, max(len(h) for h in per_tile))
    holds = np.zeros((n_tiles, max_h, 2, 3), dtype=np.float32)
    n_holds = np.zeros(n_tiles, dtype=np.int64)
    for tid, segs in enumerate(per_tile):
        n_holds[tid] = len(segs)
        for j, (a, e) in enumerate(segs):
            holds[tid, j, 0] = a
            holds[tid, j, 1] = e
    return holds, n_holds


class TacticalArenaEnv(ArenaEnv):
    """Full-arsenal Minecraft combat & traversal environment (sword + bow + throwables + climbing + PBR structures)."""

    def __init__(
        self,
        robot,
        terrain,
        n: int,
        device: str = "cuda:0",
        *,
        mode_probs: tuple[float, ...] = (0.34, 0.20, 0.12, 0.10, 0.06, 0.08, 0.10),
        fixed_mode: int | None = None,
        climb_pvp: bool = False,
        **kw,
    ):
        self.climb_pvp = climb_pvp
        if climb_pvp:
            mode_probs = (0.62, 0.0, 0.0, 0.0, 0.0, 0.0, 0.38)
        self._tactical_mode_probs = mode_probs
        self._fixed_mode = fixed_mode
        self._terrain_ref = terrain
        self._n_cols = len(terrain.kinds)
        # Ensure hands & grasp_sword are active for unified 31-dim Revo2 control
        kw.setdefault("hands", True)
        kw.setdefault("free", True)
        kw.setdefault("players", True)
        kw.setdefault("poise", True)
        kw.setdefault("slash", True)
        kw.setdefault("combat_v2", True)
        kw.setdefault("combat_v3", True)
        kw.setdefault("grasp_sword", True)
        super().__init__(robot, terrain, n, device, **kw)
        self.EXTRA_OBS = self.EXTRA_OBS + TACTICAL_OBS
        self.obs_dim = self.obs_dim + TACTICAL_OBS
        self.priv_dim = self.priv_dim + TACTICAL_OBS
        self.tobs_dim = self.tobs_dim + TACTICAL_OBS
        # Rebuild history buffer to match expanded obs_dim
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.thist = torch.zeros(n, self.history, self.tobs_dim, device=self.dev)

        import mujoco
        import warp as wp

        # 1-2) Bow & Throwable physics (disabled cleanly in pure climb_pvp mode!)
        self.bow = None if climb_pvp else BowPhysics(self.sim, n=n, dt=self.dt)
        self.throw = None if climb_pvp else ThrowablePhysics(self.sim, n=n, dt=self.dt)
        self._summit_done = torch.zeros(n, dtype=torch.bool, device=self.dev)

        # 3) Climbing Grip physics on `bar=True` rungs extracted from terrain structures!
        holds_np, n_holds_np = extract_tile_holds(terrain)
        self.tile_holds = torch.tensor(holds_np, dtype=torch.float32, device=self.dev)
        self.tile_n_holds = torch.tensor(n_holds_np, dtype=torch.long, device=self.dev)
        self.climb_grip = Grip(self.tile_holds, self.tile_n_holds, n=n, reach=0.14, strength=650.0, slip_s=0.14, dt=self.dt)
        self._grip_eq = robot.grip_eq
        self._grip_mocap = robot.grip_mocap
        self._eq_active = wp.to_torch(self.sim.d.eq_active)
        self._mocap_pos = wp.to_torch(self.sim.d.mocap_pos)
        self._efc_type = wp.to_torch(self.sim.d.efc.type)
        self._efc_id = wp.to_torch(self.sim.d.efc.id)
        self._efc_force = wp.to_torch(self.sim.d.efc.force)
        self._nefc = wp.to_torch(self.sim.d.nefc)
        m = robot.model
        self._s_lpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self._s_rpalm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

        # Per-env tactical mode state & telemetry
        self.mode = torch.zeros(n, dtype=torch.long, device=self.dev)
        self._mode_p = torch.tensor(mode_probs, dtype=torch.float32, device=self.dev)
        self._mode_p = self._mode_p / self._mode_p.sum()
        self.rearm_t = torch.zeros(n, device=self.dev)
        self._prev_climb_z = torch.zeros(n, device=self.dev)
        self._climb_peak_z = torch.zeros(n, device=self.dev)
        self._prev_dist_tact = torch.zeros(n, device=self.dev)
        self._last_grip_cmd = torch.zeros(n, 2, device=self.dev)
        self._tact_rew = torch.zeros(n, device=self.dev)
        self.tact_sum = {
            "arrows_fired": 0.0, "arrows_hit": 0.0, "bow_draw_sum": 0.0, "bow_n": 0.0,
            "throws": 0.0, "teleports": 0.0, "wind_boosts": 0.0, "heals": 0.0, "harms": 0.0,
            "climb_latches": 0.0, "climb_gain_sum": 0.0, "climb_n": 0.0, "summits": 0.0,
            "retreat_hits": 0.0, "opp_retreat_frac": 0.0, "opp_adv_frac": 0.0,
        }

        # Re-reset cleanly so mode, bow, throwables, climb_grip, and hist are initialized
        self._reset(torch.arange(n, device=self.dev))
        o, _ = self._observe()
        self.hist[:] = o[:, None]
        self.thist[:] = self._tobs[:, None]

    def _tile_id(self) -> torch.Tensor:
        return self.level * self._n_cols + self.col

    def _reset(self, ids: torch.Tensor) -> None:
        super()._reset(ids)
        if len(ids) == 0 or not hasattr(self, "mode"):
            return
        k = len(ids)
        if self._fixed_mode is not None:
            self.mode[ids] = int(self._fixed_mode)
        else:
            self.mode[ids] = torch.multinomial(self._mode_p.expand(k, -1), 1, generator=self.gen).squeeze(1)

        # If climb mode was sampled on a tile with zero climbing bars, switch to a tile that HAS bars (or fall back to bow)
        tid = self.level[ids] * self._n_cols + self.col[ids]
        has_bars = self.tile_n_holds[tid] > 0
        no_bars_climb = (self.mode[ids] == TM["climb"]) & (~has_bars)
        if no_bars_climb.any():
            bar_tiles = (self.tile_n_holds > 0).nonzero(as_tuple=False).squeeze(-1)
            if len(bar_tiles) > 0:
                fix_idx = ids[no_bars_climb]
                pick = bar_tiles[torch.randint(len(bar_tiles), (len(fix_idx),), generator=self.gen, device=self.dev)]
                self.level[fix_idx] = pick // self._n_cols
                self.col[fix_idx] = pick % self._n_cols
                sp = self.spawn[self.level[fix_idx], self.col[fix_idx]]
                self.sim.qpos[fix_idx, 0:2] = sp[:, 0:2]
                self.sim.qpos[fix_idx, 2] = sp[:, 2] + self.stand
                self.sim.qvel[fix_idx] = 0.0
            else:
                self.mode[ids[no_bars_climb]] = TM["sword"] if self.climb_pvp else TM["bow"]

        # Place opponent at tactical distance matching the active mode!
        m_ids = self.mode[ids]
        base = self.spawn[self.level[ids], self.col[ids]][:, :2]
        ang = self._rand(k, lo=-math.pi, hi=math.pi)
        ranged_mask = (m_ids == TM["bow"]) | (m_ids == TM["ender_pearl"])
        med_mask = (m_ids == TM["splash_harm"]) | (m_ids == TM["wind_charge"])
        d_lo = torch.where(ranged_mask, torch.full((k,), 3.4, device=self.dev),
                           torch.where(med_mask, torch.full((k,), 3.0, device=self.dev), torch.full((k,), 2.4, device=self.dev)))
        d_hi = torch.where(ranged_mask, torch.full((k,), 5.5, device=self.dev),
                           torch.where(med_mask, torch.full((k,), 5.2, device=self.dev), torch.full((k,), 4.2, device=self.dev)))
        dist = d_lo + self._rand(k, lo=0.0, hi=1.0) * (d_hi - d_lo)
        self.opp[ids] = base + torch.stack([torch.cos(ang), torch.sin(ang)], 1) * dist[:, None]
        if self.players:
            self._pvp_reset(ids)

        # In climb mode, spawn robot cleanly 0.75m in front of the tile's climbable rungs & put target behind/above wall!
        climb_mask = m_ids == TM["climb"]
        if climb_mask.any():
            cids = ids[climb_mask]
            ctid = self.level[cids] * self._n_cols + self.col[cids]
            # Lowest bar midpoint for each climb env
            bar0 = 0.5 * (self.tile_holds[ctid, 0, 0] + self.tile_holds[ctid, 0, 1])  # [kc, 3]
            # Step 0.75m toward tile center from the wall face so robot spawns on solid ground right in front of ladder
            t_ctr = self.spawn[self.level[cids], self.col[cids], :2]
            away = t_ctr - bar0[:, :2]
            away_u = away / away.norm(dim=1, keepdim=True).clamp(min=1e-3)
            sp_xy = bar0[:, :2] + 0.75 * away_u
            sp_z = ground_at(self.heights, self.cell, sp_xy[:, 0], sp_xy[:, 1])
            self.sim.qpos[cids, 0:2] = sp_xy
            self.sim.qpos[cids, 2] = sp_z + self.stand
            # Face straight toward the climbable ladder rungs!
            yaw_c = torch.atan2(-away_u[:, 1], -away_u[:, 0])
            self.sim.qpos[cids, 3] = torch.cos(0.5 * yaw_c)
            self.sim.qpos[cids, 4] = 0.0
            self.sim.qpos[cids, 5] = 0.0
            self.sim.qpos[cids, 6] = torch.sin(0.5 * yaw_c)
            self.sim.qvel[cids] = 0.0
            # Place target atop the climbable structure (passive dummy so robot focuses on climbing!)
            self.opp[cids] = bar0[:, :2] - 0.8 * away_u
            self.behaviour[cids] = 1  # dummy on high ground!

        # In splash_heal mode, start robot wounded (12/20 HP) so healing is genuinely valuable!
        heal_mask = m_ids == TM["splash_heal"]
        if heal_mask.any():
            self.my_hp[ids[heal_mask]] = 0.60 * HEALTH

        # Reset bow, throwable, and climb grip states
        if self.bow is not None:
            self.bow.reset(ids)
        if self.throw is not None:
            th_kind = torch.zeros(k, dtype=torch.long, device=self.dev)
            th_kind = torch.where(m_ids == TM["ender_pearl"], torch.full_like(th_kind, TK["ender_pearl"]), th_kind)
            th_kind = torch.where(m_ids == TM["wind_charge"], torch.full_like(th_kind, TK["wind_charge"]), th_kind)
            th_kind = torch.where(m_ids == TM["splash_heal"], torch.full_like(th_kind, TK["splash_heal"]), th_kind)
            th_kind = torch.where(m_ids == TM["splash_harm"], torch.full_like(th_kind, TK["splash_harm"]), th_kind)
            self.throw.reset(ids, kinds=th_kind)
        self._summit_done[ids] = False
        self.climb_grip.reset(ids)
        if len(self._grip_eq) == 2:
            self._eq_active[ids, self._grip_eq[0]] = 0
            self._eq_active[ids, self._grip_eq[1]] = 0

        self.rearm_t[ids] = 0.0
        base_z = self.spawn[self.level[ids], self.col[ids]][:, 2]
        self._prev_climb_z[ids] = self.sim.qpos[ids, 2] - base_z
        self._climb_peak_z[ids] = self._prev_climb_z[ids]
        self._prev_dist_tact[ids] = (self.opp[ids] - self.sim.qpos[ids, 0:2]).norm(dim=1)
        self._tact_rew[ids] = 0.0

    def _holster_non_sword(self) -> None:
        """Keep the free sword cleanly holstered at the left hip when using bow / throwables / climbing."""
        if self.sword_grasp is None:
            return
        non_sw = self.mode != TM["sword"]
        if not non_sw.any():
            return
        ids = non_sw.nonzero(as_tuple=False).squeeze(-1)
        sg = self.sword_grasp
        p = self.sim.qpos[ids, 0:3]
        yaw = heading_yaw_from_quat(self.sim.qpos[ids, 3:7])
        c, s = torch.cos(yaw), torch.sin(yaw)
        # Park free sword cleanly out of limb collision while using bow / throwables / climbing
        hx = p[:, 0]
        hy = p[:, 1]
        hz = p[:, 2] - 40.0
        self.sim.qpos[ids, sg.qadr : sg.qadr + 3] = torch.stack([hx, hy, hz], dim=1)
        self.sim.qpos[ids, sg.qadr + 3 : sg.qadr + 7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.dev)
        self.sim.qvel[ids, sg.vadr : sg.vadr + 6] = 0.0

    def step(self, action: torch.Tensor):
        grip_cmd = action[:, self.nu : self.nu + 2]
        self._last_grip_cmd = grip_cmd

        is_sword = self.mode == TM["sword"]
        is_bow = self.mode == TM["bow"]
        is_climb = self.mode == TM["climb"]

        # 1) SwordGrasp: active in sword mode; Revo2 fingers still driven in ALL modes!
        if self.sword_grasp is not None:
            self.sword_grasp.step(grip_cmd, enabled=is_sword)
            self._holster_non_sword()

        # 2) BowPhysics: apply real Hooke's-law tension onto both wrists BEFORE sim.step!
        if self.bow is not None:
            self.bow.apply_draw_forces(grip_cmd[:, 1], enabled=is_bow)

        # 3) Climb Grip: latch Revo2 hands onto `bar=True` structure rungs in climb mode!
        if len(self._grip_eq) == 2:
            palms = torch.stack([self.site[:, self._s_lpalm], self.site[:, self._s_rpalm]], dim=1)
            load = grip_loads(self._efc_type, self._efc_id, self._efc_force, self._nefc, self._grip_eq)
            climb_cmd = torch.where(is_climb[:, None], grip_cmd, torch.full_like(grip_cmd, -2.0))
            on, anchor = self.climb_grip.step(self._tile_id(), palms, climb_cmd, load)
            self._eq_active[:, self._grip_eq[0]] = on[:, 0].to(self._eq_active.dtype)
            self._eq_active[:, self._grip_eq[1]] = on[:, 1].to(self._eq_active.dtype)
            self._mocap_pos[:, self._grip_mocap[0]] = anchor[:, 0]
            self._mocap_pos[:, self._grip_mocap[1]] = anchor[:, 1]

        # Run ArenaEnv -> LocoEnv physics step (skipping ArenaEnv's direct sword_grasp call since we handled it cleanly)
        return super(ArenaEnv, self).step(action[:, :self.nu])

    def _update_commands(self) -> None:
        super()._update_commands()
        if not hasattr(self, "mode"):
            return

        is_bow = self.mode == TM["bow"]
        is_throw = (self.mode >= TM["ender_pearl"]) & (self.mode <= TM["splash_harm"])
        is_climb = self.mode == TM["climb"]
        grip_r = self._last_grip_cmd[:, 1]

        if self.bow is not None:
            self.bow.step_arrows(self.heights, self.cell, opp_xy=self.opp)
        if self.throw is not None:
            self.throw.step(grip_r, self.heights, self.cell, opp_xy=self.opp, opp_v=self.opp_v, enabled=is_throw)

        # Compute tactical dense rates (per-sec, fed into _shape) and event bonuses (fed into _bonus)!
        tact_rate = torch.zeros(self.n, device=self.dev)
        tact_bonus = torch.zeros(self.n, device=self.dev)

        # --- BOW REWARDS & DAMAGE ---
        if self.bow is not None and is_bow.any():
            draw_frac = (self.bow.draw / self.bow.max_draw).clamp(0.0, 1.0)
            rest = self.site[:, self.bow.s_rest]
            rpalm = self.site[:, self.bow.s_rpalm]
            aim_xy = rest[:, :2] - rpalm[:, :2]
            aim_u = aim_xy / aim_xy.norm(dim=1, keepdim=True).clamp(min=1e-4)
            to_opp = self.opp - self.sim.qpos[:, 0:2]
            opp_u = to_opp / to_opp.norm(dim=1, keepdim=True).clamp(min=1e-4)
            aim_align = (aim_u * opp_u).sum(dim=1).clamp(0.0, 1.0)
            d_home = (rpalm - self.site[:, self.bow.s_home]).norm(dim=-1)
            nock_approach = (~self.bow.nocked).float() * 1.2 * torch.exp(-3.0 * d_home)
            tact_rate += is_bow.float() * (
                nock_approach
                + 1.5 * self.bow.nocked.float()
                + 5.5 * (draw_frac.pow(1.35)) * (0.4 + 0.6 * aim_align)
            )
            good_shot = is_bow & self.bow.fired_step & (self.bow.last_draw_fired >= 0.18)
            tact_bonus += good_shot.float() * (2.0 + 1.5 * aim_align)
            if self.bow.arrow_hit.any():
                dmg = self.bow.arrow_hit_dmg
                self.opp_hp -= dmg
                self.dealt += dmg
                self.got_dealt = self.got_dealt + dmg
                tact_bonus += self.bow.arrow_hit.float() * (6.0 + 0.6 * dmg)
                self.tact_sum["arrows_hit"] += float(self.bow.arrow_hit.sum())
            self.tact_sum["arrows_fired"] += float(self.bow.fired_step.sum())
            if self.bow.nocked.any():
                self.tact_sum["bow_draw_sum"] += float(self.bow.draw[self.bow.nocked].sum())
                self.tact_sum["bow_n"] += float(self.bow.nocked.sum())

        # --- THROWABLES REWARDS & EFFECTS ---
        if self.throw is not None and is_throw.any():
            palm_now = self.site[:, self.throw.s_rpalm]
            # Dense arm-whip speed cue while holding so policy learns to throw cleanly!
            tact_rate += (is_throw & self.throw.holding).float() * 0.4
            tact_bonus += (is_throw & self.throw.thrown_step).float() * 2.2
            self.tact_sum["throws"] += float((is_throw & self.throw.thrown_step).sum())

            if self.throw.teleported.any():
                new_dist = (self.opp - self.sim.qpos[:, 0:2]).norm(dim=1)
                gap_closed = (self._prev_dist_tact - new_dist).clamp(-1.0, 6.0)
                tact_bonus += self.throw.teleported.float() * (4.5 + 0.8 * gap_closed)
                self.tact_sum["teleports"] += float(self.throw.teleported.sum())
                in_melee = self.throw.teleported & (new_dist < 3.6)
                if in_melee.any():
                    mids = in_melee.nonzero(as_tuple=False).squeeze(-1)
                    self.mode[mids] = TM["sword"]
                    if self.sword_grasp is not None:
                        self.sword_grasp.place_in_hand(mids, loose_frac=0.0)
                        # Draw sword cleanly from hotbar into right Revo2 hand on teleport arrival!
                        self.sword_grasp.on[mids, 1] = True
                        self.sword_grasp.eq_active[mids, self.sword_grasp.eq_r] = 1
                        self.sword_grasp.grace[mids] = 10

            if self.throw.wind_boost.any():
                tact_bonus += self.throw.wind_boost.float() * 4.5
                self.tact_sum["wind_boosts"] += float(self.throw.wind_boost.sum())

            healed = self.throw.healed
            if (healed > 0).any():
                self.my_hp = (self.my_hp + healed).clamp(max=HEALTH)
                tact_bonus += (healed > 0).float() * 5.0
                self.tact_sum["heals"] += float((healed > 0).sum())

            sdmg = self.throw.splash_dmg
            if (sdmg > 0).any():
                self.opp_hp -= sdmg
                self.dealt += sdmg
                self.got_dealt = self.got_dealt + sdmg
                tact_bonus += (sdmg > 0).float() * (4.5 + 0.6 * sdmg)
                self.tact_sum["harms"] += float((sdmg > 0).sum())

            spent = is_throw & (~self.throw.holding) & (~self.throw.live)
            self.rearm_t = torch.where(spent, self.rearm_t + self.dt, torch.zeros_like(self.rearm_t))
            rearm = spent & (self.rearm_t >= 1.5)
            if rearm.any():
                rids = rearm.nonzero(as_tuple=False).squeeze(-1)
                self.throw.holding[rids] = True
                self.rearm_t[rids] = 0.0

        # --- PROGRESSIVE BLOCK / STRUCTURE CLIMBING -> HIGH-GROUND PvP ---
        if is_climb.any():
            base_z = self.spawn[self.level, self.col][:, 2]
            rel_z = (self.sim.qpos[:, 2] - base_z).clamp(-1.0, 4.5)
            new_peak = torch.maximum(self._climb_peak_z, rel_z)
            climb_gain = (new_peak - self._climb_peak_z).clamp(min=0.0)
            self._climb_peak_z = new_peak
            latched = self.climb_grip.on.float().sum(dim=1)
            # Progressive next-higher-rung target (pulls hands UPWARD instead of camping on rung 0!)
            tgt_pt, top_z = self._next_climb_target()
            d_l = (self.site[:, self._s_lpalm] - tgt_pt).norm(dim=-1).clamp(max=10.0)
            d_r = (self.site[:, self._s_rpalm] - tgt_pt).norm(dim=-1).clamp(max=10.0)
            reach_r = 1.6 * torch.exp(-2.0 * d_l) + 1.6 * torch.exp(-2.0 * d_r)
            # Reward active upward ascent & pulling OVER the top ledge (never camp statically on a rung!)
            elev_above_stand = (rel_z - self.stand).clamp(0.0, 3.5)
            up_vel = self.sim.qvel[:, 2].clamp(0.0, 1.8)
            near_top = self.sim.qpos[:, 2] >= (top_z - 0.35)
            d_over = (self.sim.qpos[:, :2] - self.opp).norm(dim=1)
            over_pull = near_top.float() * 3.0 * torch.exp(-1.2 * d_over)
            # Modest rung-hold shaping while climbing; big reward for upward velocity, height gained, and pulling onto roof!
            tact_rate += is_climb.float() * (reach_r + 1.0 * latched * (~near_top).float() + 2.2 * up_vel + 4.5 * elev_above_stand + over_pull)
            tact_bonus += is_climb.float() * (22.0 * climb_gain)
            # Top-ledge summit bonus -> draw sword and fight high-ground defender!
            reached_top = is_climb & (~self._summit_done) & (self.sim.qpos[:, 2] >= top_z + 0.12)
            if reached_top.any():
                sids = reached_top.nonzero(as_tuple=False).squeeze(-1)
                self._summit_done[sids] = True
                tact_bonus[sids] += 10.0
                self.tact_sum["summits"] += float(len(sids))
                if self.climb_pvp:
                    self.mode[sids] = TM["sword"]
                    self.behaviour[sids] = 0  # activate defender for high-ground PvP duel!
                    if self.sword_grasp is not None:
                        self.sword_grasp.place_in_hand(sids, loose_frac=0.0)
                        self.sword_grasp.on[sids, 1] = True
                        self.sword_grasp.eq_active[sids, self.sword_grasp.eq_r] = 1
                        self.sword_grasp.grace[sids] = 10
            self.tact_sum["climb_latches"] += float(self.climb_grip.grabbed[is_climb].sum())
            self.tact_sum["climb_gain_sum"] += float(climb_gain[is_climb].sum())
            self.tact_sum["climb_n"] += float(is_climb.sum())
        if self.players:
            self.tact_sum["opp_retreat_frac"] += float(self.pvp.retreating.float().mean())
            self.tact_sum["opp_adv_frac"] += float(self.pvp.advancing.float().mean())
            self.tact_sum["retreat_hits"] += float(((self.got_dealt > 0) & self.pvp.retreating).sum())

        self._prev_dist_tact = (self.opp - self.sim.qpos[:, 0:2]).norm(dim=1)
        self._tact_rate = tact_rate
        self._tact_bonus = tact_bonus

    def _shape(self, t, s, down):
        super()._shape(t, s, down)
        if not hasattr(self, "mode"):
            return
        is_sw = (self.mode == TM["sword"]).float()
        # Sword-specific poise/grasp penalties must ONLY apply in sword mode (never punish drawing a bow, throwing, or climbing!)
        for k in ("idle_swing", "free_hand", "drop_pen", "hold", "reach_sword", "two_hand", "reach_pommel", "high_guard"):
            if k in t:
                t[k] = t[k] * is_sw
        # In climb/bow modes, don't force charging straight into melee!
        if "approach" in t:
            no_charge = ((self.mode == TM["bow"]) | (self.mode == TM["climb"])).float()
            t["approach"] = t["approach"] * (1.0 - no_charge)
        if hasattr(self, "_tact_rate"):
            t["tactical"] = self._tact_rate

    def _bonus(self, s):
        b = super()._bonus(s)
        if hasattr(self, "_tact_bonus"):
            b = b + self._tact_bonus
        return b

    def _next_climb_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (target_point [n, 3], top_rung_z [n]) targeting the NEXT UNCLIMBED HIGHER RUNG (or top ledge)."""
        tid = self._tile_id()
        h = self.tile_holds[tid]  # [n, H, 2, 3]
        valid = torch.arange(h.shape[1], device=self.dev)[None] < self.tile_n_holds[tid][:, None]
        mids = 0.5 * (h[:, :, 0] + h[:, :, 1])  # [n, H, 3]
        rz = mids[:, :, 2]  # [n, H]
        top_z = rz.masked_fill(~valid, -1e3).amax(dim=1)
        pelv_z = self.sim.qpos[:, 2]
        # Prefer the lowest valid rung that is still above chest/shoulder height (pelv_z + 0.12 m)
        above = valid & (rz > (pelv_z[:, None] + 0.12))
        score = torch.where(above, rz, torch.full_like(rz, 1e6))
        best_idx = score.argmin(dim=1)
        has_above = above.any(dim=1)
        # If already past all rungs, target the highest rung shifted slightly over the ledge
        top_idx = rz.masked_fill(~valid, -1e6).argmax(dim=1)
        pick = torch.where(has_above, best_idx, top_idx)
        ar = torch.arange(self.n, device=self.dev)
        tgt = mids[ar, pick].clone()
        # Once past top rung, pull slightly upward & toward opponent on the top platform
        past_top = (~has_above) & valid.any(dim=1)
        if past_top.any():
            to_o = self.opp - tgt[:, :2]
            to_u = to_o / to_o.norm(dim=1, keepdim=True).clamp(min=1e-3)
            tgt[:, :2] = torch.where(past_top[:, None], tgt[:, :2] + 0.45 * to_u, tgt[:, :2])
            tgt[:, 2] = torch.where(past_top, tgt[:, 2] + 0.30, tgt[:, 2])
        has_any = valid.any(dim=1)
        tgt = torch.where(has_any[:, None], tgt, self.sim.qpos[:, 0:3])
        top_z = torch.where(has_any, top_z, self.sim.qpos[:, 2] + 2.0)
        return tgt, top_z

    def _extra_obs(self, s):
        base_extra = super()._extra_obs(s)
        n = len(s["pos"])
        if not hasattr(self, "mode"):
            return base_extra

        mode_oh = torch.zeros(n, len(TACTICAL_MODES), device=self.dev)
        mode_oh.scatter_(1, self.mode[:, None], 1.0)

        tgt_pt, top_z = self._next_climb_target()
        base_z = self.spawn[self.level, self.col][:, 2]
        climb_prog = ((s["z"] - self.stand - base_z) / (top_z - base_z).clamp(min=0.4)).clamp(0.0, 1.2)

        if self.climb_pvp:
            ohf = (self.opp_hp / self.opp_max_hp.clamp(min=1.0)).clamp(0.0, 1.0)
            ret = self.pvp.retreating.float() if self.players else torch.zeros(n, device=self.dev)
            adv = self.pvp.advancing.float() if self.players else torch.zeros(n, device=self.dev)
            slot5 = torch.stack([ohf, (self.opp_max_hp / 40.0).clamp(0.0, 1.5), ret, adv, climb_prog], dim=1)
        else:
            slot5 = torch.stack([
                self.bow.nocked.float(),
                (self.bow.draw / self.bow.max_draw).clamp(0.0, 1.0),
                self.bow.arrow_live.float(),
                self.throw.holding.float(),
                self.throw.live.float(),
            ], dim=1)

        rel_w = tgt_pt - s["pos"]
        rel_body = (rot_z_inv(s["yaw"], rel_w) / 3.0).clamp(-1.5, 1.5)
        opp_z = ground_at(self.heights, self.cell, self.opp[:, 0], self.opp[:, 1])
        elev_diff = ((s["z"] - self.stand - opp_z) / 3.0).clamp(-1.0, 1.0)[:, None]

        tact_obs = torch.cat([mode_oh, slot5, rel_body, elev_diff], dim=1)
        return torch.cat([base_extra, tact_obs], dim=1)
