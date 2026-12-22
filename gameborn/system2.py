"""Phase 5 - Ultra-Fast Reactive System-2 Planner (`System2Planner` + `SurvivalSystem2Env`).

Architecture:
  - System 2 runs at 5-10 Hz (every `decision_stride` = 10 System-1 50 Hz ticks = 0.20 s) on top of the frozen
    unified System-1 Factorized Looped MoE (`System1Executor`). It NEVER outputs joint targets - only short-horizon
    `CommandSpec` directives via `System1Executor.set_command`.
  - Compact recurrent GRU policy (`~240K` params, `< 0.5 ms` batch-1 CPU latency) reading scene-grounded entity
    features, survival vitals (health, hunger, scenario/goal), and live System-1 feedback (mode, progress, done,
    failed, fail_reason, elapsed time).
  - Supports mid-episode emergency interrupts (e.g. sudden low-health ambush while foraging -> immediately abort
    foraging, evade opponent, open door, climb stairs/parkour to safety; fleeing pig -> escalate flank speed;
    failed/unsupported command -> dynamically re-route without resetting physics).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributions import Categorical

from .commands import CommandSpec, Mode
from .general_env import EID, ITEMS, yaw_of, _rotz

S2_OBS_DIM = 72
N_OPTIONS = 16
OPTION_NAMES = (
    "KEEP",                    # 0: hold current System-1 command (no thrashing)
    "FLANK_PIG",               # 1: approach pig from behind @0.55 m/s
    "FLANK_PIG_FAST",          # 2: fast flank pig from behind @0.85 m/s (when pig bolts)
    "STRIKE_PIG",              # 3: horizontal slash pig from behind
    "FLANK_OPP",               # 4: approach opponent from behind @0.80 m/s
    "STRIKE_OPP",              # 5: horizontal slash opponent from behind
    "EVADE_OPP",               # 6: urgent retreat away from opponent @0.85 m/s
    "OPEN_DOOR",               # 7: physically push hinged door open
    "CLIMB_STAIR_UP",          # 8: step up onto stair tread 1
    "CLIMB_LANDING_UP",        # 9: climb 3-step flight to top landing
    "CLIMB_DOWN",              # 10: step down off stair to floor
    "PICK_PORK_GRASP",         # 11: grasp pork (auto hand = left when sword held)
    "PLACE_HELD_FURNACE",      # 12: place held item into furnace top slot
    "PICK_PORK_FURNACE_FULL",  # 13: full pick pork -> furnace top slot
    "PICK_STONE_GAP",          # 14: pick stone -> bridge lava gap
    "HOLD_SAFE",               # 15: defensive hold / stabilize
)

SCENARIOS = (
    "forage_smelt",      # 0: hungry -> kill fleeing pig -> pick pork -> furnace top
    "low_hp_escape",     # 1: low health -> evade opp -> push door -> climb/high ground
    "ambush_interrupt",  # 2: starts foraging, sudden mid-episode ambush drops HP -> abort & escape!
    "combat_duel",       # 3: duel opponent (flank -> slash; evade if HP dips)
    "bridge_lava",       # 4: evade threat + bridge lava gap with stone
)
N_SCENARIOS = len(SCENARIOS)


def option_to_spec(opt: int, has_sword: bool = True) -> CommandSpec | None:
    """Map discrete System-2 tactical option -> CommandSpec (None = KEEP current command)."""
    if opt == 0:
        return None
    if opt == 1:
        return CommandSpec.move(target="pig", approach=math.pi, speed=0.55)
    if opt == 2:
        return CommandSpec.move(target="pig", approach=math.pi, speed=0.85)
    if opt == 3:
        return CommandSpec.strike("pig", approach=math.pi, speed=0.65)
    if opt == 4:
        return CommandSpec.move(target="opponent", approach=math.pi, speed=0.80)
    if opt == 5:
        return CommandSpec.strike("opponent", approach=math.pi, speed=0.65)
    if opt == 6:
        return CommandSpec.move(target=None, rel="opponent", sign=-1, speed=0.85, dist=3.2)
    if opt == 7:
        return CommandSpec.push("door")
    if opt == 8:
        return CommandSpec.climb("stair", +1)
    if opt == 9:
        return CommandSpec.climb("ladder", +1)
    if opt == 10:
        return CommandSpec.climb("stair", -1)
    if opt == 11:
        return CommandSpec.pick("pork", phase="GRASP_ONLY", hand="auto")
    if opt == 12:
        return CommandSpec.pick("held", dst="furnace_top", phase="PLACE_HELD", hand="auto")
    if opt == 13:
        return CommandSpec.pick("pork", dst="furnace_top", phase="FULL", hand="auto")
    if opt == 14:
        return CommandSpec.pick("stone", dst="gap", phase="FULL", hand="auto")
    if opt == 15:
        return CommandSpec.hold(dist=2.0)
    raise ValueError(f"unknown option {opt}")


class System2Planner(nn.Module):
    """Compact recurrent GRU actor-critic for 5-20 Hz tactical command planning (< 0.5 ms CPU batch-1)."""

    def __init__(self, obs_dim: int = S2_OBS_DIM, n_options: int = N_OPTIONS, hidden: int = 192):
        super().__init__()
        self.obs_dim, self.n_options, self.hidden = obs_dim, n_options, hidden
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden, hidden)
        self.actor = nn.Linear(hidden, n_options)
        self.critic = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor.weight, gain=0.05)
        nn.init.zeros_(self.actor.bias)

    def init_state(self, n: int, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(n, self.hidden, device=device)

    def forward(self, obs: torch.Tensor, h: torch.Tensor, mask: torch.Tensor | None = None):
        x = self.enc(obs)
        nh = self.gru(x, h)
        logits = self.actor(nh)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        val = self.critic(nh).squeeze(-1)
        return logits, val, nh

    @torch.no_grad()
    def act(self, obs: torch.Tensor, h: torch.Tensor, mask: torch.Tensor | None = None,
            deterministic: bool = True):
        logits, val, nh = self.forward(obs, h, mask=mask)
        if deterministic:
            a = logits.argmax(-1)
        else:
            a = Categorical(logits=logits).sample()
        return a, val, nh


@dataclass
class SurvivalConfig:
    decision_stride: int = 10      # 5 Hz System-2 clock (10 x 20ms System-1 steps)
    max_decisions: int = 250       # 50 s survival episode
    ambush_hp: float = 0.25        # HP dropped to during ambush_interrupt
    opp_dmg_dist: float = 1.15     # opponent deals contact threat damage within this radius
    opp_dmg_per_s: float = 0.14
    hunger_drain_per_s: float = 0.008
    safe_evade_dist: float = 3.0


class SurvivalSystem2Env:
    """Vectorized reactive survival arena wrapping `GeneralSystem1Env` + frozen System-1 executor."""

    def __init__(self, env, executor, cfg: SurvivalConfig | None = None,
                 scenarios: tuple[str, ...] = SCENARIOS, seed: int = 0,
                 supported_modes: tuple[Mode, ...] | None = None):
        self.env = env
        self.ex = executor
        self.cfg = cfg or SurvivalConfig()
        self.dev = env.dev
        self.n = env.n
        self.scenarios = tuple(scenarios)
        self.sc_ids = [SCENARIOS.index(s) for s in self.scenarios]
        self.gen = torch.Generator(device=self.dev).manual_seed(seed + 1337)
        self.supported = set(supported_modes or (Mode.MOVE_FLANK, Mode.STRIKE_TARGET, Mode.PUSH_PULL_OPEN,
                                                 Mode.PICK_AND_PLACE, Mode.CLIMB_STEP, Mode.HOLD))

        n, dev = self.n, self.dev
        self.scenario = torch.zeros(n, dtype=torch.long, device=dev)
        self.health = torch.ones(n, device=dev)
        self.hunger = torch.ones(n, device=dev)
        self.ambush_t = torch.full((n,), 10**9, dtype=torch.long, device=dev)
        self.ambushed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pig_killed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.opp_killed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.door_opened = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pork_smelted = torch.zeros(n, dtype=torch.bool, device=dev)
        self.gap_bridged = torch.zeros(n, dtype=torch.bool, device=dev)
        self.escaped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.climbed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.step_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.cur_opt = torch.zeros(n, dtype=torch.long, device=dev)
        self.opt_age = torch.zeros(n, dtype=torch.long, device=dev)
        self.prev_cmd_done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.prev_cmd_fail = torch.zeros(n, dtype=torch.bool, device=dev)
        self.prev_fail_reason = torch.zeros(n, dtype=torch.long, device=dev)
        self.prev_prog = torch.zeros(n, device=dev)
        self.prev_mode = torch.full((n,), int(Mode.HOLD), dtype=torch.long, device=dev)
        self.s1_obs = None
        self._opt_mask_base = self._build_option_mask()

    def _build_option_mask(self) -> torch.Tensor:
        m = torch.ones(N_OPTIONS, dtype=torch.bool, device=self.dev)
        opt_mode = {
            1: Mode.MOVE_FLANK, 2: Mode.MOVE_FLANK, 3: Mode.STRIKE_TARGET,
            4: Mode.MOVE_FLANK, 5: Mode.STRIKE_TARGET, 6: Mode.MOVE_FLANK,
            7: Mode.PUSH_PULL_OPEN, 8: Mode.CLIMB_STEP, 9: Mode.CLIMB_STEP, 10: Mode.CLIMB_STEP,
            11: Mode.PICK_AND_PLACE, 12: Mode.PICK_AND_PLACE, 13: Mode.PICK_AND_PLACE, 14: Mode.PICK_AND_PLACE,
            15: Mode.HOLD,
        }
        for i, md in opt_mode.items():
            if md not in self.supported:
                m[i] = False
        return m

    def action_mask(self) -> torch.Tensor:
        m = self._opt_mask_base[None].expand(self.n, -1).clone()
        held = self.env.held_item() >= 0
        sword = self.env.sword_held()
        m[:, 12] &= held
        m[:, 3] &= sword
        m[:, 5] &= sword
        m[:, 0] &= (self.step_count > 0) & (self.cur_opt > 0) & ~self.prev_cmd_done & ~self.prev_cmd_fail
        return m

    def _reset_worlds(self, ids: torch.Tensor):
        k = len(ids)
        if k == 0:
            return
        idx = torch.randint(0, len(self.sc_ids), (k,), device=self.dev, generator=self.gen)
        sc = torch.tensor(self.sc_ids, dtype=torch.long, device=self.dev)[idx]
        self.scenario[ids] = sc
        self.health[ids] = torch.where(sc == 1, torch.full((k,), 0.22, device=self.dev), torch.ones(k, device=self.dev))
        self.hunger[ids] = torch.where((sc == 0) | (sc == 2), torch.full((k,), 0.18, device=self.dev),
                                       torch.full((k,), 0.85, device=self.dev))
        amb = torch.randint(35, 80, (k,), device=self.dev, generator=self.gen)
        self.ambush_t[ids] = torch.where(sc == 2, amb, torch.full((k,), 10**9, device=self.dev))
        self.ambushed[ids] = False
        self.pig_killed[ids] = False
        self.opp_killed[ids] = False
        self.door_opened[ids] = False
        self.pork_smelted[ids] = False
        self.gap_bridged[ids] = False
        self.escaped[ids] = False
        self.climbed[ids] = False
        self.step_count[ids] = 0
        self.cur_opt[ids] = 15
        self.opt_age[ids] = 0
        self.prev_cmd_done[ids] = False
        self.prev_cmd_fail[ids] = False
        self.prev_fail_reason[ids] = 0
        self.prev_prog[ids] = 0.0
        self.prev_mode[ids] = int(Mode.HOLD)

    def reset(self, seed: int | None = None, scenario: str | None = None) -> torch.Tensor:
        if seed is not None:
            self.s1_obs, _ = self.env.reset(seed=seed)
        else:
            self.s1_obs, _ = self.env.reset()
        self.ex.reset()
        all_ids = torch.arange(self.n, device=self.dev)
        self._reset_worlds(all_ids)
        if scenario is not None:
            sc_i = SCENARIOS.index(scenario)
            self.scenario[:] = sc_i
            if sc_i == 1:
                self.health[:] = 0.22
                self.hunger[:] = 0.85
            elif sc_i in (0, 2):
                self.health[:] = 1.0
                self.hunger[:] = 0.18
                if sc_i == 2:
                    self.ambush_t[:] = torch.randint(35, 70, (self.n,), device=self.dev, generator=self.gen)
            else:
                self.health[:] = 1.0
                self.hunger[:] = 0.85
        self.ex.set_command(None, CommandSpec.hold(dist=1.0))
        return self.observe()

    def observe(self) -> torch.Tensor:
        e = self.env
        n, dev = self.n, self.dev
        e._entities()
        P, V = e.E["pos"], e.E["vel"]
        root = e.qpos[:, :3]
        ryaw = yaw_of(e.qpos[:, 3:7])
        H = lambda p: (_rotz(-ryaw, p - root) / 3.0).clamp(-3.0, 3.0)
        HV = lambda v: (_rotz(-ryaw, torch.cat([v, torch.zeros(n, 1, device=dev)], 1))[:, :2]).clamp(-2.0, 2.0)

        out = torch.zeros(n, S2_OBS_DIM, device=dev)
        out[:, 0:N_SCENARIOS] = torch.nn.functional.one_hot(self.scenario, N_SCENARIOS).float()
        out[:, 5] = self.health.clamp(0, 1)
        out[:, 6] = self.hunger.clamp(0, 1)
        out[:, 7] = self.ambushed.float()
        out[:, 8] = self.pig_killed.float()
        out[:, 9] = self.opp_killed.float()
        out[:, 10] = self.door_opened.float()
        out[:, 11] = self.pork_smelted.float()
        out[:, 12] = self.gap_bridged.float()
        held = e.held_item()
        out[:, 13] = (root[:, 2] - 0.75).clamp(-1.0, 1.5)
        out[:, 14] = e.qvel[:, :2].norm(dim=1).clamp(0, 2.0)
        out[:, 15] = e.sword_held().float()
        out[:, 16] = (held >= 0).float()
        out[:, 17] = (held == ITEMS.index("pork")).float()
        out[:, 18] = (held == ITEMS.index("stone")).float()
        out[:, 19:22] = H(P[:, EID["pig"]])
        out[:, 22:24] = HV(V[:, EID["pig"]])
        out[:, 24:27] = H(P[:, EID["opponent"]])
        out[:, 27:29] = HV(V[:, EID["opponent"]])
        out[:, 29:32] = H(P[:, EID["door"]])
        out[:, 32] = (e.door_angle().abs() / 1.5).clamp(0, 1.5)
        out[:, 33:36] = H(P[:, EID["stair"]])
        out[:, 36:39] = H(P[:, EID["ladder"]])
        out[:, 39:42] = H(P[:, EID["gap"]])
        out[:, 42:45] = H(P[:, EID["furnace_top"]])
        out[:, 45:48] = H(P[:, EID["pork"]])
        out[:, 48:51] = H(P[:, EID["stone"]])
        out[:, 51] = ((P[:, EID["pig"], :2] - root[:, :2]).norm(dim=1) / 4.0).clamp(0, 2.5)
        out[:, 52] = ((P[:, EID["opponent"], :2] - root[:, :2]).norm(dim=1) / 4.0).clamp(0, 2.5)
        out[:, 53] = ((P[:, EID["pork"], :2] - root[:, :2]).norm(dim=1) / 4.0).clamp(0, 2.5)
        out[:, 54:60] = torch.nn.functional.one_hot(self.prev_mode.clamp(0, 5), 6).float()
        out[:, 60] = self.prev_prog.clamp(0, 1)
        out[:, 61] = self.prev_cmd_done.float()
        out[:, 62] = self.prev_cmd_fail.float()
        out[:, 63] = (self.prev_fail_reason.float() / 5.0).clamp(0, 1)
        out[:, 64] = (self.opt_age.float() / 25.0).clamp(0, 2.0)
        out[:, 65] = (self.cur_opt.float() / float(N_OPTIONS))
        out[:, 66] = float(Mode.PICK_AND_PLACE in self.supported)
        out[:, 67] = float(Mode.CLIMB_STEP in self.supported)
        out[:, 68] = self.escaped.float()
        out[:, 69] = self.climbed.float()
        out[:, 70] = (self.step_count.float() / float(self.cfg.max_decisions)).clamp(0, 1)
        out[:, 71] = (e.rise / 0.25).clamp(0, 1.5)
        return out

    def oracle_action(self) -> torch.Tensor:
        e = self.env
        e._entities()
        P, V = e.E["pos"], e.E["vel"]
        root = e.qpos[:, :3]
        held = e.held_item()
        sword = e.sword_held()
        d_opp = (P[:, EID["opponent"], :2] - root[:, :2]).norm(dim=1)
        v_pig = V[:, EID["pig"]].norm(dim=1)
        d_pig = (P[:, EID["pig"], :2] - root[:, :2]).norm(dim=1)
        pick_ok = Mode.PICK_AND_PLACE in self.supported
        climb_ok = Mode.CLIMB_STEP in self.supported

        acts = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        for i in range(self.n):
            sc = int(self.scenario[i])
            hp = float(self.health[i])
            cur = int(self.cur_opt[i])
            age = int(self.opt_age[i])
            c_done = bool(self.prev_cmd_done[i])
            c_fail = bool(self.prev_cmd_fail[i])
            must_pick = (self.step_count[i] == 0) or c_done or c_fail or age >= 45

            if hp < 0.35 or sc == 1:
                if float(d_opp[i]) < 2.2 and cur != 6:
                    acts[i] = 6
                elif not bool(self.door_opened[i]):
                    acts[i] = 0 if (cur == 7 and not must_pick) else 7
                elif climb_ok and not bool(self.climbed[i]):
                    acts[i] = 0 if (cur == 8 and not must_pick) else 8
                elif float(d_opp[i]) < self.cfg.safe_evade_dist:
                    acts[i] = 0 if (cur == 6 and not must_pick) else 6
                else:
                    acts[i] = 15
                continue

            if sc in (0, 2):
                if not bool(self.pig_killed[i]):
                    if float(d_pig[i]) < 1.05 and bool(sword[i]):
                        acts[i] = 0 if (cur == 3 and not must_pick) else 3
                    elif float(v_pig[i]) > 0.35 or float(d_pig[i]) > 2.2:
                        acts[i] = 0 if (cur == 2 and not must_pick) else 2
                    else:
                        acts[i] = 0 if (cur == 1 and not must_pick) else 1
                elif pick_ok and not bool(self.pork_smelted[i]):
                    if int(held[i]) >= 0:
                        acts[i] = 0 if (cur == 12 and not must_pick) else 12
                    else:
                        acts[i] = 0 if (cur == 13 and not must_pick) else 13
                else:
                    acts[i] = 15
                continue

            if sc == 3:
                if not bool(self.opp_killed[i]):
                    if float(d_opp[i]) < 1.25 and bool(sword[i]):
                        acts[i] = 0 if (cur == 5 and not must_pick) else 5
                    else:
                        acts[i] = 0 if (cur == 4 and not must_pick) else 4
                else:
                    acts[i] = 15
                continue

            if sc == 4:
                if float(d_opp[i]) < 1.6:
                    acts[i] = 6
                elif pick_ok and not bool(self.gap_bridged[i]):
                    acts[i] = 0 if (cur == 14 and not must_pick) else 14
                else:
                    acts[i] = 15
        return acts

    def step(self, options: torch.Tensor, on_substep=None):
        options = options.to(self.dev).long()
        n, dev = self.n, self.dev
        e = self.env

        change = (options != 0) & ((options != self.cur_opt) | self.prev_cmd_done | self.prev_cmd_fail | (self.step_count == 0))
        if change.any():
            sw = e.sword_held()
            ids = change.nonzero().squeeze(-1).tolist()
            specs = [option_to_spec(int(options[i]), bool(sw[i])) for i in ids]
            mask = torch.zeros(n, dtype=torch.bool, device=dev)
            mask[ids] = True
            self.ex.set_command(mask, specs)
            self.cur_opt[ids] = options[ids]
            self.opt_age[ids] = 0
        self.opt_age += 1
        self.step_count += 1

        fell_any = torch.zeros(n, dtype=torch.bool, device=dev)
        done_s1 = torch.zeros(n, dtype=torch.bool, device=dev)
        cmd_done_ev = torch.zeros(n, dtype=torch.bool, device=dev)
        cmd_fail_ev = torch.zeros(n, dtype=torch.bool, device=dev)
        fb = None
        for _sub in range(self.cfg.decision_stride):
            a = self.ex.step(self.s1_obs)
            self.s1_obs, _, d, info = e.step(a.to(dev))
            if on_substep is not None:
                on_substep(_sub)
            fb = self.ex.observe(info, d)
            fell_any |= info["fell"].bool() & d
            done_s1 |= d
            cmd_done_ev |= info.get("cmd_done_event", info["cmd_done"]).bool()
            cmd_fail_ev |= info.get("cmd_failed_event", info["cmd_failed"]).bool()

        dt_s2 = self.cfg.decision_stride * e.dt
        e._entities()
        P = e.E["pos"]
        root = e.qpos[:, :3]
        d_opp = (P[:, EID["opponent"], :2] - root[:, :2]).norm(dim=1)
        trig = (self.scenario == 2) & ~self.ambushed & (self.step_count >= self.ambush_t)
        self.ambushed |= trig
        self.health = torch.where(trig, torch.minimum(self.health, torch.full_like(self.health, self.cfg.ambush_hp)), self.health)
        threat = (~self.opp_killed) & (d_opp < self.cfg.opp_dmg_dist)
        self.health = (self.health - threat.float() * self.cfg.opp_dmg_per_s * dt_s2).clamp(0.0, 1.0)
        self.hunger = (self.hunger - self.cfg.hunger_drain_per_s * dt_s2).clamp(0.0, 1.0)

        mode_now = fb["mode"].to(dev)
        new_pig = (~self.pig_killed) & cmd_done_ev & (self.cur_opt == 3)
        new_opp = (~self.opp_killed) & cmd_done_ev & (self.cur_opt == 5)
        new_door = (~self.door_opened) & cmd_done_ev & (self.cur_opt == 7)
        new_climb = (~self.climbed) & cmd_done_ev & ((self.cur_opt == 8) | (self.cur_opt == 9))
        new_smelt = (~self.pork_smelted) & cmd_done_ev & ((self.cur_opt == 12) | (self.cur_opt == 13))
        new_bridge = (~self.gap_bridged) & cmd_done_ev & (self.cur_opt == 14)

        self.pig_killed |= new_pig
        self.opp_killed |= new_opp
        self.door_opened |= new_door
        self.climbed |= new_climb
        self.pork_smelted |= new_smelt
        self.gap_bridged |= new_bridge
        self.hunger = torch.where(new_smelt, torch.ones_like(self.hunger), self.hunger)

        low_hp_sc = (self.scenario == 1) | self.ambushed
        safe_now = low_hp_sc & ((self.door_opened & (d_opp >= self.cfg.safe_evade_dist)) | self.climbed)
        new_esc = (~self.escaped) & safe_now
        self.escaped |= new_esc

        rew = torch.zeros(n, device=dev)
        forage_sc = (self.scenario == 0) | ((self.scenario == 2) & ~self.ambushed)
        duel_sc = self.scenario == 3
        esc_or_br = low_hp_sc | (self.scenario == 4)
        rew += 5.0 * (new_pig & forage_sc).float()
        rew += 6.0 * (new_opp & duel_sc).float()
        rew += 2.5 * (new_door & esc_or_br).float()
        rew += 3.5 * (new_climb & low_hp_sc).float()
        rew += 5.0 * (new_smelt & (self.scenario == 0)).float()
        rew += 4.0 * (new_bridge & (self.scenario == 4)).float()
        rew += 6.0 * new_esc.float()
        rew -= 0.04 * change.float()
        rew -= 0.10 * threat.float()
        rew -= 2.0 * fell_any.float()

        pick_ok = Mode.PICK_AND_PLACE in self.supported
        goal_done = (
            ((self.scenario == 0) & (self.pork_smelted if pick_ok else self.pig_killed))
            | ((self.scenario == 1) & self.escaped)
            | ((self.scenario == 2) & self.escaped)
            | ((self.scenario == 3) & self.opp_killed)
            | ((self.scenario == 4) & (self.gap_bridged if pick_ok else self.door_opened))
        )
        rew += 6.0 * goal_done.float()
        dead = (self.health <= 0.0) | fell_any
        timeout = self.step_count >= self.cfg.max_decisions
        ep_done = goal_done | dead | timeout | done_s1

        self.prev_cmd_done = fb["done"].to(dev).bool()
        self.prev_cmd_fail = fb["failed"].to(dev).bool()
        self.prev_fail_reason = fb["reason"].to(dev).long()
        self.prev_prog = fb["progress"].to(dev).float()
        self.prev_mode = mode_now

        info_out = dict(
            goal_done=goal_done.clone(),
            fell=fell_any.clone(),
            dead=dead.clone(),
            pig_killed=self.pig_killed.clone(),
            opp_killed=self.opp_killed.clone(),
            door_opened=self.door_opened.clone(),
            pork_smelted=self.pork_smelted.clone(),
            escaped=self.escaped.clone(),
            climbed=self.climbed.clone(),
            scenario=self.scenario.clone(),
        )
        if ep_done.any():
            rids = ep_done.nonzero().squeeze(-1)
            e._reset(rids)
            e._entities()
            self.ex.reset(ep_done)
            self._reset_worlds(rids)
            self.ex.set_command(ep_done, CommandSpec.hold(dist=1.0))
            self.s1_obs = e.hist.clone()
        return self.observe(), rew, ep_done, info_out


@torch.no_grad()
def benchmark_system2(hidden: int = 192, iters: int = 1000) -> dict:
    net = System2Planner(S2_OBS_DIM, N_OPTIONS, hidden=hidden).eval()
    x = torch.zeros(1, S2_OBS_DIM)
    h = net.init_state(1, "cpu")
    for _ in range(50):
        _, _, h = net.act(x, h)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _, _, h = net.act(x, h)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(
        params=sum(p.numel() for p in net.parameters()),
        p50_ms=ts[len(ts) // 2],
        p95_ms=ts[int(len(ts) * 0.95)],
        max_ms=ts[-1],
        hz_p95=1e3 / ts[int(len(ts) * 0.95)],
    )
