"""Fighting a Minecraft player: one opponent per robot, vanilla combat rules, in the training sim.

The opponent is a batched copy of players.PlayerBot's rules (no physics body: a 0.6 x 1.8-block hitbox that moves,
sprints in, strafes, swings when its cooldown allows and knocks the robot back when it hits). The robot fights with
what it has: a sword in its right hand (a 0.55 m blade along the hand), which lands a hit when the blade crosses the
opponent's hitbox fast enough and the robot's own cooldown has charged. Damage, cooldowns and knockback are the
game's; the knockback is scaled (vanilla's 6 m/s shove is a curriculum knob, not a starting point).

System 2's part is scripted here, and it is told to system 1 through the same channels as a route: the route
waypoint is a spot at striking distance from the opponent, and the sketch holds a strike token on the opponent's
chest (it moves with them). So a policy that follows routes and makes key contacts can be put in an arena as is.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .env import LocoEnv, ground_at
from .players import HEALTH, REACH, SPRINT, WALK, WEAPONS
from .routes import ROUTE_OBS, route_obs
from .sketch import AHEAD, HANDS_OBS, K, L, SKETCH_OBS, sketch_obs
from .spec import BLOCK_METRES

COOLDOWN_S = 1.0 / WEAPONS["iron_sword"][1]  # 0.625 s: a full-strength swing
BLADE = 0.55  # metres of sword beyond the palm
HITBOX_R, HITBOX_H = 0.3 * BLOCK_METRES, 1.8 * BLOCK_METRES
DAMAGE = WEAPONS["iron_sword"][0]  # half-hearts for a fully charged hit
# A player with the robot's body: its reach is the robot's (shoulder to palm and the blade, to the hitbox's edge) and
# its top speed the walking speed the robot is commanded at. A vanilla player reaches 3 blocks (2.2 m at the G1's
# scale) and sprints at 4.1 m/s, which no G1 can match.
ROBOT_REACH = 1.45  # metres
ROBOT_SPEED = 1.2  # m/s
STYLES = ("vanilla", "robot")
# What the opponent does. Every opponent used to close in and fight back, so a target that stood still was never
# seen: in the game the fighter walked straight past a still mob and wandered off (Nov 25). Fighters keep the skill
# curriculum; the others are things to hunt.
BEHAVIOURS = ("fighter", "dummy", "flee", "wander")
# Spacing: system 2's fighting rhythm (spacing_command). Hold just outside a robot-bodied opponent's reach, facing it and
# circling at a walk; when the sword is charged, step in and strike; once it has swung, step back out. The scrambling
# fighters of Nov 25 were only ever told "close to 0.75 m", and so swung at everything from wherever they were.
READY_M, STRIKE_M = ROBOT_REACH + 0.2, 0.8
STEP_IN, STEP_OUT, CIRCLE = 1.0, 0.6, 0.45  # m/s
# an arm pose to hold between strikes (the sword arm a little forward and bent, the other relaxed): radians added to
# the stance for these joints
GUARD = {"right_shoulder_pitch": -0.35, "right_elbow": 0.5, "left_shoulder_pitch": 0.1, "left_elbow": 0.3}


def spacing_command(me, opp, my_cd, t, offset, footwork_only: bool = False):
    """System 2's command for a robot at me [n, 2] fighting an opponent at opp [n, 2] (metres): velocity [n, 2], facing
    [n], speed [n], and whether to strike now [n]. my_cd [n]: seconds since its last swing; t [n]: seconds into the
    fight; offset [n]: a per-fight phase for the circling direction. Stateless, so the game runs the same function."""
    d = opp - me
    dist = d.norm(dim=1).clamp(min=1e-3)
    u = d / dist[:, None]
    side = torch.stack([-u[:, 1], u[:, 0]], 1) * torch.sign(torch.sin(0.5 * t + offset))[:, None]
    charged = (my_cd >= 0.9 * COOLDOWN_S) & ~torch.as_tensor(footwork_only, device=me.device)
    target = torch.where(charged, torch.full_like(dist, STRIKE_M), torch.full_like(dist, READY_M))
    radial = ((dist - target) * 2.0).clamp(-STEP_OUT, STEP_IN)
    circle = torch.where(charged | ((dist - READY_M).abs() > 0.4), torch.zeros_like(dist), torch.full_like(dist, CIRCLE))
    vel = u * radial[:, None] + side * circle[:, None]
    return vel, torch.atan2(u[:, 1], u[:, 0]), vel.norm(dim=1), charged & (dist < STRIKE_M + 0.6)

BEHAVIOUR_MIX = (0.6, 0.15, 0.15, 0.1)
# A teaching order for the swordsman (--stage, with --free). Each stage teaches a capability and is judged by outcomes
# and generic costs only (no pose, no rhythm), so how it stands, steps and swings stays its own:
#   balance   stand its ground near a still opponent while shoved from random directions every 1.5-3 s; no swinging
#   footwork  stay engaged (1.1-1.9 m away, facing it) with opponents that wander, flee or stand; shoved; no swinging
#   strike    land deliberate hits on opponents that do not hit back (wanderers, still ones); a swing costs energy
#   fight     everything: fighters with the skill curriculum, the others too
STAGES = {
    "balance": dict(mix=(0.0, 1.0, 0.0, 0.0), strike=False, band=0.0, push=1.2, push_every=(1.5, 3.0)),
    "footwork": dict(mix=(0.0, 0.2, 0.3, 0.5), strike=False, band=1.0, push=1.0, push_every=(2.0, 4.0)),
    "strike": dict(mix=(0.0, 0.4, 0.0, 0.6), strike=True, band=0.3, push=0.6, push_every=(3.0, 6.0)),
    "fight": dict(mix=BEHAVIOUR_MIX, strike=True, band=0.0, push=0.0, push_every=(5.0, 10.0)),
}
BAND = (1.1, 1.9)  # metres: engaged, as a task (in reach of a step), not a stance
STAGE_NAMES = tuple(STAGES)
# Replay: each stage keeps rehearsing the ones before it, so learning to strike does not unlearn footwork or balance
# (each fight draws its stage from this mix; the stage decides its opponents, shoves, whether it may strike and its pay)
STAGE_REPLAY = {"balance": {"balance": 1.0},
                "footwork": {"footwork": 0.8, "balance": 0.2},
                "strike": {"strike": 0.6, "footwork": 0.2, "balance": 0.2},
                "fight": {"fight": 0.55, "strike": 0.15, "footwork": 0.15, "balance": 0.15}}


def swing_power(speed):
    """How hard a hit lands, by the blade's own speed at impact (m/s, relative to the body): 0.5 for a swing that just
    registers (2 m/s), 1.0 at 4.7 m/s, 1.25 for a full committed swing (6 m/s or more). Damage and knockback scale with
    it, so the best swing the moment allows pays most, not the smallest swing that counts. Shared with the game."""
    return (0.5 + 0.75 * (speed - 2.0) / 4.0).clamp(0.5, 1.25) if torch.is_tensor(speed) else min(1.25, max(0.5, 0.5 + 0.75 * (speed - 2.0) / 4.0))


class ArenaEnv(LocoEnv):
    RESAMPLE = False

    def __init__(self, robot, terrain, n: int, device: str = "cuda:0", hands: bool = False, knockback: float = 1.5,
                 opp_reach: float = REACH, strike_speed: float = 2.0, hit_bonus: float = 4.0, hurt: float = 2.0,
                 win_bonus: float = 10.0, opponents: str = "vanilla", behaviours=BEHAVIOUR_MIX, spacing: bool = False,
                 style: bool = False, footwork_only: bool = False, free: bool = False, stage: str | None = None,
                 swords: bool = False, poise: bool = False, sword_tiers=None, stutter: float = 3.0, face: float = 0.5,
                 players: bool = False, slash: bool = False, combat_v2: bool = False, combat_v3: bool = False, grasp_sword: bool = False, loose_frac: float = 0.15, scale_hp: bool = False, hp_range: tuple[float, float] = (12.0, 44.0), **kw):
        if stage is not None:  # a stage of the teaching order (and the ones it replays) sets opponents, shoves, striking
            cfg = STAGES[stage]
            behaviours, footwork_only = cfg["mix"], not cfg["strike"]
            kw.setdefault("push", max(STAGES[s]["push"] for s in STAGE_REPLAY[stage]))
            kw.setdefault("push_every", cfg["push_every"])
        self.stage = stage
        self.slash = slash
        self.combat_v3 = combat_v3
        self.combat_v2 = combat_v2 or combat_v3
        self.grasp_sword = grasp_sword
        self.loose_frac = loose_frac
        self.scale_hp = scale_hp
        self.hp_range = hp_range
        self.sword_grasp = None
        self.band_w = STAGES[stage]["band"] if stage else 0.0
        """knockback: the most the robot is shoved when hit (m/s), reached at the top of the curriculum. opp_reach:
        a vanilla opponent's reach in blocks (3). strike_speed: how fast (m/s) the blade must cross the hitbox.
        opponents: "vanilla" (a player by the game's rules), "robot" (a player with the robot's reach and speed) or
        "both" (drawn at random each fight, each kind with its own curriculum). spacing: system 2 keeps a fighting
        rhythm (spacing_command) instead of closing to 0.75 m. style: pay for composure (upright, a guard pose and quiet
        arms between strikes) and charge for swings outside a strike. footwork_only: never strike (the strike token is
        never real, swings are charged): stage 1, footwork and taking hits."""
        self.spacing, self.composure, self.footwork_only = spacing, style, footwork_only  # (self.style is the opponent kind)
        # free: nobody tells it how to move. No velocity or heading command, no spot to stand on (the route part of its
        # observation points at the opponent itself), no walking-pose or command-tracking pay: it is paid for outcomes
        # (hits dealt, hits taken, wins, falls) and generic costs (upright balance, smooth actions, arm energy), plus a
        # potential-based pull toward the opponent that cannot change which behaviour is best (Ng et al. 1999)
        self.free = free
        assert opponents in ("vanilla", "robot", "both"), opponents
        self.opponents = opponents
        dev = torch.device(device)
        self.mix = torch.tensor(behaviours, dtype=torch.float32, device=dev)  # chance of each of BEHAVIOURS per fight
        self.hands = hands
        self.act_dim = robot.nu + (2 if hands else 0)
        self.EXTRA_OBS = ROUTE_OBS + SKETCH_OBS + (HANDS_OBS if hands else 0)
        self.kb_max, self.reach, self.strike_speed = knockback, opp_reach * BLOCK_METRES, strike_speed
        self.hit_bonus, self.hurt, self.win_bonus = hit_bonus, hurt, win_bonus
        z = lambda *s: torch.zeros(*s, device=dev)
        self.opp, self.opp_v = z(n, 2), z(n, 2)  # opponent's feet (x, y), velocity
        self.opp_hp, self.my_hp = z(n), z(n)
        self.opp_max_hp = torch.full((n,), HEALTH, device=dev)
        self.opp_cd, self.my_cd = z(n), z(n)  # seconds since each last swung
        self.skill = z(n)  # 0 .. 1: this fight's opponent skill
        self.skill_by = z(n, 2)  # the curriculum, per robot and kind of opponent
        self.style = torch.full((n,), 1 if opponents == "robot" else 0, dtype=torch.long, device=dev)
        self.wins_by: dict[int, list[float]] = {0: [], 1: []}
        self.behaviour = torch.zeros(n, dtype=torch.long, device=dev)
        self.wander = z(n, 2)  # a wanderer's heading, unit vector
        self.wins_beh: dict[int, list[float]] = {k: [] for k in range(len(BEHAVIOURS))}
        self.circle_phase = z(n)
        # per robot: which stage this fight is (replay), and that stage's settings
        self.env_stage = torch.full((n,), STAGE_NAMES.index(stage) if stage else 0, dtype=torch.long, device=dev)
        self.replay_p = torch.tensor([STAGE_REPLAY[stage].get(s, 0.0) for s in STAGE_NAMES] if stage else [1.0] + [0.0] * 3,
                                     device=dev)
        self.stage_mix = torch.tensor([STAGES[s]["mix"] for s in STAGE_NAMES], dtype=torch.float32, device=dev)
        self.stage_strike = torch.tensor([STAGES[s]["strike"] for s in STAGE_NAMES], device=dev)
        self.stage_band = torch.tensor([STAGES[s]["band"] for s in STAGE_NAMES], device=dev)
        self.stage_push = torch.tensor([STAGES[s]["push"] for s in STAGE_NAMES], device=dev)
        self.strike_on = torch.zeros(n, dtype=torch.bool, device=dev)
        self.last_tip = z(n, 3)
        self.last_palm = z(n, 3)
        # combat_v2 state: whiff cooldown lock + 6-stroke diversity cycling
        self.swing_win = z(n)         # active strike window (s) after swing initiation
        self.swing_charge = z(n)      # charge locked when swing started
        self.stroke_id = torch.randint(0, 6, (n,), device=dev)
        self.stroke_hits = torch.zeros(6, device=dev)
        self.last_hit_stroke = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._last_td = z(n, 2, 2)    # last touchdown xy per foot for smart stutter
        # combat_v3 state: full-arc swing history, hip drive, committed follow-through, anti-farm dodge & riposte,
        # 40ms delayed opponent blade perception buffer, and hysteresis foot contact detector
        self.tip_hist = torch.full((n, 14, 3), float("nan"), device=dev)  # 0.28s blade tip path in heading frame
        self.yaw_hist = torch.full((n, 14), float("nan"), device=dev)     # 0.28s pelvis heading yaw
        self.ft_t = z(n)                                                  # follow-through window timer (s)
        self.ft_dir = z(n, 3)                                             # locked heading-frame cut direction at contact
        self.threat_on = torch.zeros(n, dtype=torch.bool, device=dev)     # opponent windup started while robot in reach
        self.threat_pos = z(n, 2)                                         # robot xy when opponent windup began
        self.got_dodge = torch.zeros(n, dtype=torch.bool, device=dev)
        self.got_riposte = torch.zeros(n, dtype=torch.bool, device=dev)
        self.opp_tip_buf = z(n, 3, 3)                                     # 2-tick (40ms) delayed opponent 3D blade tip
        self._hyst_down = torch.ones(n, 2, dtype=torch.bool, device=dev)  # hysteresis foot contact state
        self._air_ticks = torch.zeros(n, 2, dtype=torch.long, device=dev)
        self.v3_sum = {"dodges": 0.0, "ripostes": 0.0, "ft": 0.0, "arc": 0.0, "arc_n": 0.0, "hyst_steps": 0.0, "n": 0.0}
        from .sketch import SWING_TICKS
        self.rel_hist = torch.full((n, SWING_TICKS, 3), float("nan"), device=dev)  # the sword hand relative to the body
        self.dealt, self.taken = z(n), z(n)
        self.wins: list[float] = []
        self.hits = {"dealt": 0.0, "taken": 0.0, "crits": 0.0}
        kw.setdefault("episode_s", 20.0)
        super().__init__(robot, terrain, n, device, **kw)
        import mujoco
        import warp as wp
        m = robot.model
        self.palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm")
        self.hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.xmat = wp.to_torch(self.sim.d.xmat)
        self._rwrist_act = [i for i, nm in enumerate(robot.joint_names) if "right_wrist" in nm]
        self._qfrc_act = wp.to_torch(self.sim.d.actuator_force)
        # swords: each fight the robot holds a sword of a random tier (mc.items: the robot model must be built with
        # held_sword). The tier sets the sword's mass, balance and inertia (its material) and its damage (the game's);
        # the policy is not told which it holds: it feels it, as it feels the randomised friction and motor strength
        self.swords = swords
        if grasp_sword:
            from .hands import SwordGrasp
            assert hands, "grasp_sword requires --hands (left/right BrainCo Revo2 grip actions)"
            self.sword_grasp = SwordGrasp(self.sim, n, dt=self.dt)
            self.grasp_sum = {"held": 0.0, "two_hand": 0.0, "drops": 0.0, "load_r": 0.0, "load_l": 0.0}
            self.grasp_n = 0
            _guard_2h = (
                ("right_shoulder_pitch_joint", -0.65), ("right_shoulder_roll_joint", 0.10),
                ("right_shoulder_yaw_joint", 0.85), ("right_elbow_joint", 0.80),
                ("left_shoulder_pitch_joint", -0.65), ("left_shoulder_roll_joint", -0.10),
                ("left_shoulder_yaw_joint", -0.85), ("left_elbow_joint", 0.80),
            )
            self._guard_2h_qadr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)]) for nm, _ in _guard_2h]
            self._guard_2h_val = torch.tensor([v for _, v in _guard_2h], device=self.dev)
        if swords:
            from .mc.items import SWORD_DAMAGE, free_sword_inertials, sword_inertials
            assert self.sim.per_world, "swords needs randomize (per-world mass properties)"
            self.sword_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword")
            assert self.sword_body >= 0, "build the robot with mc.items.held_sword"
            self.tier_names = tuple(sword_tiers or SWORD_DAMAGE)  # which tiers it is handed (all of them by default)
            assert all(t in SWORD_DAMAGE for t in self.tier_names), self.tier_names
            inert = free_sword_inertials(self.tier_names) if grasp_sword else sword_inertials(self.tier_names)
            f = dict(dtype=torch.float32, device=dev)
            self.tier_mass = torch.tensor([inert[t][0] for t in self.tier_names], **f)
            self.tier_ipos = torch.tensor(np.stack([inert[t][1] for t in self.tier_names]), **f)
            self.tier_inertia = torch.tensor(np.stack([inert[t][3] for t in self.tier_names]), **f)
            self.tier_damage = torch.tensor([SWORD_DAMAGE[t] for t in self.tier_names], **f)
            self.tier = torch.full((n,), self.tier_names.index("iron"), dtype=torch.long, device=dev)
            self.tier_wins: dict[int, list[float]] = {k: [] for k in range(len(self.tier_names))}
            self._draw_tiers(torch.arange(n, device=dev))
        # poise (free fights): the costs of fumbling, none of which says how to stand or swing. A swing where no hit
        # can count (opponent out of reach, or the sword not recharged), the free hand flailing, stutter steps, the
        # torso wobbling, and turning away from an opponent within 3 m. Measured on the s3/s4 fighters (Nov 26): the
        # sword hand moved fast half the time, the free hand at 2 m/s, 3.8 touchdowns a second, facing 51% of the time
        self.poise = poise
        self.stutter_w, self.face_w = stutter, face  # poise: the price of a touchdown, the pay for facing the opponent
        # players (pvp.py): opponents with a player's habits (crit jumps, axe swaps, sprint hits, strafing, a shield) and
        # aim, whose cues the robot sees in the four hand-state inputs (all zero in the arena before)
        self.players = players
        if players:
            from .pvp import HABITS, Players
            assert hands, "players' cues are shown in the hand-state inputs (--hands)"
            self.pvp = Players(n, dev, telegraph=self.combat_v3)
            self.habit_wins: dict[int, list[float]] = {k: [] for k in range(len(HABITS))}
            self.pvp_count = {"swings": 0.0, "whiffs": 0.0, "crits": 0.0, "crits_landed": 0.0, "heavy": 0.0, "blocked": 0.0}
            ids = torch.arange(n, device=dev)
            self._pvp_reset(ids)

    def _u01(self, k):
        return self._rand(k, lo=0.0, hi=1.0)

    def _pvp_reset(self, ids):
        base = self.spawn[self.level[ids], self.col[ids]][:, :2]
        d = base - self.opp[ids]
        self.pvp.reset(ids, self.skill[ids], self._u01, torch.atan2(d[:, 1], d[:, 0]))

    def _cues(self, me):
        """The opponent's four visible cues (pvp.CUES); zero without players. ArenaRunner supplies the game's."""
        if not getattr(self, "players", False):
            return torch.zeros(len(me), HANDS_OBS, device=me.device)
        return self.pvp.cues(me - self.opp)

    def pred_flags(self) -> torch.Tensor:
        """[n, 3] what the opponent did this tick: swung, swung for a critical hit, swung an axe (prediction targets)."""
        if not self.players:
            return torch.zeros(self.n, 3, device=self.dev)
        return torch.stack([self.pvp.swung, self.pvp.crit, self.pvp.heavy], 1).float()

    def _draw_tiers(self, ids):
        k = len(ids)
        self.tier[ids] = torch.randint(len(self.tier_names), (k,), generator=self.gen, device=self.tier.device)
        t = self.tier[ids]
        self.sim.set_body(ids, self.sword_body, self.tier_mass[t], self.tier_ipos[t], self.tier_inertia[t])

    # ------------------------------------------------------------------ the opponent and the script for system 2
    def _reset(self, ids: torch.Tensor) -> None:
        super()._reset(ids)
        if self.sword_grasp is not None and len(ids):
            import warp as wp, mujoco_warp as mjw
            if self.loose_frac > 0.0:
                h_thr = 0.90 if self.combat_v3 else 0.55
                h_prob = 0.65 if self.combat_v3 else 0.40
                heavy_ids = (self.tier_mass[self.tier[ids]] > h_thr) if self.swords else torch.ones(len(ids), dtype=torch.bool, device=self.dev)
                u2h = heavy_ids & (torch.rand(len(ids), device=self.dev, generator=self.gen) < h_prob)
                if u2h.any():
                    g_ids = ids[u2h]
                    for j_idx, qadr in enumerate(self._guard_2h_qadr):
                        self.sim.qpos[g_ids, qadr] = self._guard_2h_val[j_idx]
            with wp.ScopedDevice(self.sim.device):
                mjw.forward(self.sim.m, self.sim.d)
            self.sword_grasp.place_in_hand(ids, loose_frac=self.loose_frac, gen=self.gen)
            with wp.ScopedDevice(self.sim.device):
                mjw.forward(self.sim.m, self.sim.d)

    def _sample_commands(self, ids):
        k = len(ids)
        if self.opponents == "both":
            self.style[ids] = (self._rand(k, lo=0.0, hi=1.0) < 0.5).long()
        self.skill[ids] = self.skill_by[ids, self.style[ids]]
        if self.stage:  # this fight's stage, drawn from the replay mix
            self.env_stage[ids] = torch.multinomial(self.replay_p.expand(k, -1), 1, generator=self.gen).squeeze(1)
            rows = self.stage_mix[self.env_stage[ids]]
            self.push_scale[ids] = self.stage_push[self.env_stage[ids]] / max(self.push, 1e-6)
        else:
            rows = self.mix.expand(k, -1)
        self.behaviour[ids] = torch.multinomial(rows, 1, generator=self.gen).squeeze(1)
        self.circle_phase[ids] = self._rand(k, lo=0.0, hi=6.283)
        a = self._rand(k, lo=-math.pi, hi=math.pi)
        self.wander[ids] = torch.stack([torch.cos(a), torch.sin(a)], 1)
        ang = self._rand(k, lo=-math.pi, hi=math.pi)
        dist = self._rand(k, lo=2.5, hi=4.5)
        base = self.spawn[self.level[ids], self.col[ids]][:, :2]
        self.opp[ids] = base + torch.stack([torch.cos(ang), torch.sin(ang)], 1) * dist[:, None]
        self.opp_v[ids] = 0.0
        if self.scale_hp:
            self.opp_max_hp[ids] = self._rand(k, lo=self.hp_range[0], hi=self.hp_range[1])
        else:
            self.opp_max_hp[ids] = HEALTH
        self.opp_hp[ids], self.my_hp[ids] = self.opp_max_hp[ids], HEALTH
        if hasattr(self, "_last_dist"):  # the approach potential starts fresh each fight
            self._last_dist[ids] = float("nan")  # (the robot is not at its new spawn yet)
        self.opp_cd[ids], self.my_cd[ids] = COOLDOWN_S, COOLDOWN_S
        self.dealt[ids], self.taken[ids] = 0.0, 0.0
        self.last_tip[ids] = float("nan")
        self.rel_hist[ids] = float("nan")
        self.tip_hist[ids] = float("nan")
        self.yaw_hist[ids] = float("nan")
        self.ft_t[ids] = 0.0
        self.ft_dir[ids] = 0.0
        self.threat_on[ids] = False
        self.got_dodge[ids] = False
        self.got_riposte[ids] = False
        self.opp_tip_buf[ids] = 0.0
        self._hyst_down[ids] = True
        self._air_ticks[ids] = 0
        if getattr(self, "swords", False):  # a new fight, a new sword
            self._draw_tiers(ids)
        if getattr(self, "players", False):  # ... and a new player, with its own habit
            self._pvp_reset(ids)
        self._steer(ids)

    def _steer(self, ids=slice(None)):
        """Close to striking distance (0.75 m) and face the opponent; back off a little when too close. With spacing,
        spacing_command's rhythm instead."""
        if self.free:  # no command: stand-still velocity and the current heading (no error to correct)
            self.vel_w[ids] = 0.0
            self.speed[ids] = 0.0
            self.facing[ids] = self._state()["yaw"][ids]
            return
        if self.spacing:
            t = self.steps[ids].float() * self.dt
            vel, facing, speed, strike = spacing_command(self.sim.qpos[ids, 0:2], self.opp[ids], self.my_cd[ids], t,
                                                         self.circle_phase[ids], self.footwork_only)
            self.vel_w[ids], self.facing[ids], self.speed[ids], self.strike_on[ids] = vel, facing, speed, strike
            return
        me = self.sim.qpos[ids, 0:2]
        d = self.opp[ids] - me
        dist = d.norm(dim=1).clamp(min=1e-3)
        u = d / dist[:, None]
        speed = ((dist - 0.75) * 2.0).clamp(-0.6, 1.2)
        self.speed[ids] = speed.abs()
        self.vel_w[ids] = u * speed[:, None]
        self.facing[ids] = torch.atan2(u[:, 1], u[:, 0])

    def _update_commands(self):
        dt = self.dt
        me = self.sim.qpos[:, 0:2]
        d = me - self.opp
        dist = d.norm(dim=1).clamp(min=1e-3)
        u = d / dist[:, None]  # opponent -> robot
        sk = self.skill
        robo = self.style == 1
        reach = torch.where(robo, torch.full_like(sk, ROBOT_REACH), torch.full_like(sk, self.reach))
        # the opponent: run in to just inside its reach, strafe once there if skilled; knockback decays
        run = torch.where(robo, ROBOT_SPEED * (0.5 + 0.5 * sk), (WALK + (SPRINT - WALK) * sk) * BLOCK_METRES * (0.4 + 0.6 * sk))
        strafe = torch.where(robo, 0.5 * ROBOT_SPEED * sk, WALK * BLOCK_METRES * 0.5 * sk)
        want = torch.where((dist > 0.85 * reach)[:, None], u * run[:, None], torch.stack([-u[:, 1], u[:, 0]], 1) * strafe[:, None])
        beh = self.behaviour
        turn = self._rand(len(sk), lo=0.0, hi=1.0) < dt / 1.5  # a wanderer turns every 1.5 s or so
        a = self._rand(len(sk), lo=-math.pi, hi=math.pi)
        self.wander = torch.where(turn[:, None], torch.stack([torch.cos(a), torch.sin(a)], 1), self.wander)
        want = torch.where((beh == 1)[:, None], torch.zeros_like(want), want)  # a dummy stands
        want = torch.where((beh == 2)[:, None], -u * (0.4 + 0.6 * sk)[:, None], want)  # a target runs away, slower than the robot
        want = torch.where((beh == 3)[:, None], self.wander * 0.5, want)
        self.opp_cd += dt
        self.my_cd += dt
        # it swings when charged and in reach: a beginner waits about 2.5 s more on average, a practised player swings at
        # every charge (the chance per tick is dt over the mean wait; a fixed chance per tick made every opponent a
        # practised one, and the robot lost every fight in 2.7 s)
        wait = 2.5 - 2.45 * sk
        if self.players:  # a player's habits, aim and cues (pvp.py)
            _ohf = (self.opp_hp / self.opp_max_hp.clamp(min=1.0)).clamp(0.0, 1.0) if self.scale_hp else None
            _mhf = (self.my_hp / HEALTH).clamp(0.0, 1.0) if self.scale_hp else None
            # Lighter enemies (<18 HP) sprint slightly faster; armored tanks (>32 HP) march steadily
            _run_eff = run * (1.12 - 0.24 * ((self.opp_max_hp - 12.0) / 32.0).clamp(0.0, 1.0)) if self.scale_hp else run
            want, swing, hit, dmg, kbm, self.opp_cd = self.pvp.step(dt, d, dist, reach, _run_eff, strafe, want, self.opp_cd, sk,
                                                                     beh == 0, wait, self._u01, opp_hp_frac=_ohf, my_hp_frac=_mhf)
            p = self.pvp_count
            p["swings"] += float(swing.sum())
            p["whiffs"] += float(self.pvp.whiff.sum())
            p["crits"] += float(self.pvp.crit.sum())
            p["crits_landed"] += float((self.pvp.crit & hit).sum())
            p["heavy"] += float(self.pvp.heavy.sum())
        else:
            swing = (dist < reach) & (self.opp_cd >= COOLDOWN_S) & (self._rand(len(sk), lo=0.0, hi=1.0) < dt / wait) & (beh == 0)
            frac = (self.opp_cd / COOLDOWN_S).clamp(max=1.0)
            dmg = DAMAGE * (0.2 + 0.8 * frac.square()) * swing.float()
            # critical hits (vanilla: a full-charge hit while falling does x1.5): a player past skill 0.5 jumps for half
            # its swings and times them on the way down (players.PlayerBot), more often the better it is
            opp_crit = swing & (frac > 0.9) & (self._rand(len(sk), lo=0.0, hi=1.0) < ((sk - 0.5) * 2).clamp(0.0, 1.0) * 0.5)
            dmg = torch.where(opp_crit, dmg * 1.5, dmg)
            self.opp_cd = torch.where(swing, torch.zeros_like(self.opp_cd), self.opp_cd)
            hit, kbm = swing, 1.0
        self.opp_v = 0.6 * self.opp_v + 0.4 * want
        self.opp = self.opp + self.opp_v * dt
        if self.combat_v3:
            # Hard physical personal-space separation: opponents NEVER walk through the robot's torso (dist >= 0.78m)
            sep_d = self.opp - me
            sep_r = sep_d.norm(dim=1).clamp(min=1e-4)
            too_close = sep_r < 0.78
            if too_close.any():
                sep_u = sep_d / sep_r[:, None]
                self.opp = torch.where(too_close[:, None], me + 0.78 * sep_u, self.opp)
                inward = (self.opp_v * sep_u).sum(dim=1, keepdim=True).clamp(max=0.0)
                self.opp_v = torch.where(too_close[:, None], self.opp_v - inward * sep_u, self.opp_v)
            # Update 40ms delayed + noisy 3D opponent blade tip observation buffer (zero cheated labels!)
            if self.players:
                ofz = ground_at(self.heights, self.cell, self.opp[:, 0], self.opp[:, 1])
                _, otip, _ = self.pvp.blade_pose(self.opp, ofz)
                noisy_otip = otip + 0.025 * torch.randn_like(otip)
                self.opp_tip_buf = torch.cat([self.opp_tip_buf[:, 1:], noisy_otip[:, None]], 1)
                # Anti-farm skillful dodge detection: only counts if robot WAS in threat when windup started
                # AND physically displaced CoM >= 0.22m so opponent whiffed!
                ws = self.pvp.windup_started
                in_threat = dist < (reach + 0.20)
                self.threat_on = torch.where(ws, in_threat, self.threat_on)
                self.threat_pos = torch.where(ws[:, None], me, self.threat_pos)
                disp = (me - self.threat_pos).norm(dim=1)
                self.got_dodge = self.pvp.whiff & self.threat_on & (disp >= 0.22)
                self.threat_on = self.threat_on & (~swing)
                self.v3_sum["dodges"] += float(self.got_dodge.sum())
            else:
                self.got_dodge[:] = False
        self.my_hp -= dmg
        self.taken += dmg
        self.opp_swung = swing
        kb = self.kb_max * (0.3 + 0.7 * sk) * kbm  # the shove grows with the curriculum (a sprint hit: more)
        self.sim.qvel[:, 0:2] += u * (kb * hit.float())[:, None]
        # the robot's blade: palm plus the hand's forward axis
        if self.sword_grasp is not None:
            palm = self.site[:, self.sword_grasp.s_base]
            tip = self.site[:, self.sword_grasp.s_tip]
            fwd = tip - palm
            fwd = fwd / fwd.norm(dim=1, keepdim=True).clamp(min=1e-4)
        else:
            palm = self.site[:, self.palm]
            fwd = self.xmat[:, self.hand].reshape(-1, 3, 3)[:, :, 0]
            tip = palm + BLADE * fwd
        # the blade's own swing: its speed less the body's (being shoved or running into the opponent is not a hit)
        v_tip = (tip - self.last_tip) / dt - self.sim.qvel[:, 0:3]
        v_palm = (palm - self.last_palm) / dt - self.sim.qvel[:, 0:3]
        # combat_v2 evaluates speed on the outer blade (0.7 * tip + 0.3 * palm) so wrist-flicks inside hitbox don't score
        v_rel = (0.7 * v_tip + 0.3 * v_palm) if self.combat_v2 else v_tip
        if self.slash:
            # tangential cutting-edge speed perpendicular to blade axis `fwd` (axial stabbing contributes 0)
            v_rel = v_rel - (v_rel * fwd).sum(dim=1, keepdim=True) * fwd
        speed = v_rel.norm(dim=1).nan_to_num(0.0)
        self.last_tip = tip.clone()
        self.last_palm = palm.clone()
        # the blade against the hitbox (combat_v2: outer 60% of blade only so hugging palm-inside-capsule can't hit)
        foot_z = ground_at(self.heights, self.cell, self.opp[:, 0], self.opp[:, 1])
        blade_base = (palm + 0.35 * (tip - palm)) if (self.combat_v2 or self.grasp_sword) else palm
        hit_d = _segment_to_vertical(blade_base, tip, self.opp, foot_z, foot_z + HITBOX_H)
        # a deliberate swing, as in sketch.py: combat_v2 measures rel in the heading frame so body-spinning can't fake it
        from .sketch import SWING_MIN
        from .fmp import heading_yaw_from_quat, rot_z_inv, STROKE_DIRS_NP
        rel_world = palm - self.sim.qpos[:, 0:3]
        if self.combat_v2:
            yaw_now = heading_yaw_from_quat(self.sim.qpos[:, 3:7])
            rel = rot_z_inv(yaw_now, rel_world)
        else:
            rel = rel_world
        rel_d = rel - self.rel_hist[:, 0]
        if self.slash and not self.combat_v2:
            to_opp = torch.cat([u, torch.zeros_like(u[:, :1])], dim=1)
            rel_d = rel_d - (rel_d * to_opp).sum(dim=1, keepdim=True) * to_opp
        swung = rel_d.norm(dim=1).nan_to_num(0.0)
        self.rel_hist = torch.cat([self.rel_hist[:, 1:], rel[:, None]], 1)
        if self.combat_v2:
            # Update blade-tip arc & pelvis yaw history in heading frame (used by combat_v3)
            tip_head = rot_z_inv(yaw_now, tip - self.sim.qpos[:, 0:3])
            self.tip_hist = torch.cat([self.tip_hist[:, 1:], tip_head[:, None]], 1)
            self.yaw_hist = torch.cat([self.yaw_hist[:, 1:], yaw_now[:, None]], 1)
            # Fix #1: whiffing resets cooldown! A swing locks its charge for a 0.22s strike window and resets my_cd=0
            self.swing_win = (self.swing_win - dt).clamp(min=0.0)
            vr_hand = (rel - self.rel_hist[:, -2]).norm(dim=1).nan_to_num(0.0) / dt
            start_swing = (vr_hand > 2.0) & (swung >= SWING_MIN) & (self.my_cd >= 0.5 * COOLDOWN_S) & (self.swing_win <= 0.0) & (~self._no_strike())
            self.swing_charge = torch.where(start_swing, (self.my_cd / COOLDOWN_S).clamp(max=1.0), self.swing_charge)
            self.swing_win = torch.where(start_swing, torch.full_like(self.swing_win, 0.22), self.swing_win)
            self.my_cd = torch.where(start_swing, torch.zeros_like(self.my_cd), self.my_cd)
            mine = (hit_d < HITBOX_R + 0.05) & (speed > self.strike_speed) & (swung >= SWING_MIN) & (self.swing_win > 0.0) & (~self._no_strike())
            my_frac = self.swing_charge
            # Classify the ACTUAL blade cut direction in heading frame -> reward diverse strokes & penalize repeating 1 move!
            v_head = rot_z_inv(yaw_now, v_rel)
            v_hat = v_head / v_head.norm(dim=1, keepdim=True).clamp(min=1e-4)
            dirs = torch.as_tensor(STROKE_DIRS_NP[:6], device=self.dev)
            actual_cls = (v_hat @ dirs.T).argmax(dim=1)
            repeated = (actual_cls == self.last_hit_stroke)
            align_mult = torch.where(repeated, torch.full_like(my_frac, 0.65), torch.full_like(my_frac, 1.15))
            if self.combat_v3:
                # Full-arc check: blade tip must sweep >= 0.50m (heavy) or 0.60m (light) across 0.28s (kills short wrist pokes!)
                diffs = (self.tip_hist[:, 1:] - self.tip_hist[:, :-1]).norm(dim=-1).nan_to_num(0.0)
                tip_arc = diffs.sum(dim=1)
                is_heavy = (self.tier_mass[self.tier] > 0.65) if self.swords else torch.zeros(self.n, dtype=torch.bool, device=self.dev)
                min_arc = torch.where(is_heavy, torch.full_like(tip_arc, 0.48), torch.full_like(tip_arc, 0.58))
                _, fh_now = self._feet()
                grounded_base = fh_now.min(dim=1).values < 0.08
                mine = mine & (tip_arc >= min_arc) & (dist >= 0.78) & grounded_base
                # Hip-drive multiplier: rotating pelvis into the cut boosts power & rewards real kinetic chain!
                dyaw = torch.atan2(torch.sin(yaw_now - self.yaw_hist[:, 0]), torch.cos(yaw_now - self.yaw_hist[:, 0])).abs().nan_to_num(0.0)
                hip_mult = 1.0 + 0.30 * (dyaw / 0.35).clamp(0.0, 1.0)
                align_mult = align_mult * hip_mult
                # Riposte counter bonus: landing a qualifying full-arc swing during opponent's recovery window!
                if self.players:
                    self.got_riposte = mine & (self.pvp.recov_t > 0.0)
                    align_mult = torch.where(self.got_riposte, align_mult * 1.35, align_mult)
                    self.v3_sum["ripostes"] += float(self.got_riposte.sum())
                else:
                    self.got_riposte[:] = False
                # Lock committed follow-through window (0.18s) & apply realistic light blade recoil on contact!
                self.ft_t = (self.ft_t - dt).clamp(min=0.0)
                self.ft_dir = torch.where(mine[:, None], v_hat, self.ft_dir)
                self.ft_t = torch.where(mine, torch.full_like(self.ft_t, 0.18), self.ft_t)
                if mine.any():
                    self.v3_sum["arc"] += float(tip_arc[mine].sum())
                    self.v3_sum["arc_n"] += float(mine.sum())
                    if self.sword_grasp is not None:
                        va = self.sword_grasp.vadr
                        recoil = -0.9 * (v_rel / speed.clamp(min=1e-3)[:, None])
                        self.sim.qvel[:, va : va + 3] = torch.where(mine[:, None], self.sim.qvel[:, va : va + 3] + recoil, self.sim.qvel[:, va : va + 3])
            if mine.any():
                for k in range(6):
                    self.stroke_hits[k] += float((mine & (actual_cls == k)).sum())
                self.last_hit_stroke = torch.where(mine, actual_cls, self.last_hit_stroke)
                # Next FMP target stroke: pick an under-used stroke DIFFERENT from what was just landed!
                mids = mine.nonzero(as_tuple=False).squeeze(-1)
                probs = 1.0 / (self.stroke_hits + 10.0)
                probs = probs / probs.sum()
                nxt = torch.multinomial(probs, len(mids), replacement=True)
                same = nxt == actual_cls[mids]
                nxt = torch.where(same, (nxt + 1) % 6, nxt)
                self.stroke_id[mids] = nxt
            self.swing_win = torch.where(mine, torch.zeros_like(self.swing_win), self.swing_win)
        else:
            mine = (hit_d < HITBOX_R + 0.05) & (speed > self.strike_speed) & (swung >= SWING_MIN) & (self.my_cd >= 0.5 * COOLDOWN_S)
            mine = mine & ~self._no_strike()
            my_frac = (self.my_cd / COOLDOWN_S).clamp(max=1.0)
            align_mult = 1.0
        if self.sword_grasp is not None:
            # Must actually be grasping the free-body sword AND attacking from sword's length (hard no-hug gate!)
            mine = mine & self.sword_grasp.held & (dist >= 0.72)
            two_h_mult = torch.where(self.sword_grasp.two_handed, torch.full_like(my_frac, 1.50 if self.combat_v3 else 1.20), torch.ones_like(my_frac))
            align_mult = align_mult * two_h_mult
        if self.players:  # a raised shield takes a frontal hit: it does nothing, and the charge is spent
            blocked = mine & self.pvp.blocks(me - self.opp)
            self.pvp_count["blocked"] += float(blocked.sum())
            self.my_cd = torch.where(blocked, torch.zeros_like(self.my_cd), self.my_cd)
            mine = mine & ~blocked
        power = swing_power(speed)  # the harder the swing, the harder the hit
        weapon = self.tier_damage[self.tier] if self.swords else DAMAGE  # the sword's tier: wood 4 .. netherite 8
        my_dmg = weapon * (0.2 + 0.8 * my_frac.square()) * power * align_mult * mine.float()
        # the robot's critical hit, by the game's rule: full charge, falling, both feet off the ground (a jump attack)
        from .env import CONTACT_HEIGHT
        _, foot_h = self._feet()
        my_crit = mine & (my_frac > 0.9) & (self.sim.qvel[:, 2] < -0.1) & (foot_h >= CONTACT_HEIGHT).all(1)
        my_dmg = torch.where(my_crit, my_dmg * 1.5, my_dmg)
        self.hits["crits"] = self.hits.get("crits", 0.0) + float(my_crit.sum())
        self.opp_hp -= my_dmg
        self.dealt += my_dmg
        self.my_cd = torch.where(mine, torch.zeros_like(self.my_cd), self.my_cd)
        self.opp_v += -u * (3.0 * power * mine.float())[:, None]  # knocked back, harder by a harder swing
        self.got_dealt, self.got_taken = my_dmg, dmg
        self.hits["dealt"] += float(mine.sum())
        self.hits["taken"] += float(hit.sum())
        self._steer()

    def _extra_obs(self, s):
        me, yaw, feet = s["pos"][:, 0:2], s["yaw"], s["z"] - self.stand
        n = len(me)
        foot_z = ground_at(self.heights, self.cell, self.opp[:, 0], self.opp[:, 1])
        d = self.opp - me
        u = d / d.norm(dim=1, keepdim=True).clamp(min=1e-3)
        spot = torch.cat([self.opp - (0.0 if self.free else 0.75) * u, foot_z[:, None]], 1)
        there = torch.cat([self.opp, foot_z[:, None]], 1)
        kind = torch.zeros(n, dtype=torch.long, device=me.device)
        parts = [route_obs(me, yaw, feet, spot, there, kind)]
        # the sketch: a strike with the right hand at the opponent's chest (seen when the sword is charged)
        limb = torch.full((n, AHEAD), L["right_hand"], dtype=torch.long, device=me.device)
        kd = torch.full((n, AHEAD), K["strike"], dtype=torch.long, device=me.device)
        chest = torch.cat([self.opp, (foot_z + 1.3 * BLOCK_METRES)[:, None]], 1)
        where = chest[:, None].expand(n, AHEAD, 3).clone()
        real = torch.zeros(n, AHEAD, dtype=torch.bool, device=me.device)
        cv2 = getattr(self, "combat_v2", False)
        charged = (self.my_cd >= 0.5 * COOLDOWN_S) | (getattr(self, "swing_win", 0.0) > 0.0) if cv2 else (self.my_cd >= 0.5 * COOLDOWN_S)
        real[:, 0] = (self.strike_on if self.spacing else charged) & ~self._no_strike()
        if getattr(self, "sword_grasp", None) is not None:
            sg = self.sword_grasp
            real[:, 0] = real[:, 0] & sg.held
            limb[:, 1] = L["right_hand"]
            kd[:, 1] = K["grab"]
            where[:, 1] = self.site[:, sg.s_grip_r]
            real[:, 1] = ~sg.on[:, 1]
            limb[:, 2] = L["left_hand"]
            kd[:, 2] = K["grab"]
            where[:, 2] = self.site[:, sg.s_grip_l]
            real[:, 2] = sg.on[:, 1] & (~sg.on[:, 0])
        if getattr(self, "combat_v3", False) and getattr(self, "players", False):
            # Token 3: 40ms-delayed noisy 3D opponent blade tip (physically observable in stereo vision & Minecraft!)
            limb[:, 3] = L["left_hand"]
            kd[:, 3] = K["strike"]
            where[:, 3] = self.opp_tip_buf[:, 0]
            real[:, 3] = (self.pvp.windup_t > 0.0) | (self.pvp.strike_t > 0.0)
        parts.append(sketch_obs(me, yaw, feet, self.speed, limb, kd, where, real))
        if self.hands:  # no grips in a fight: these inputs carry the opponent's cues (players), else zero
            parts.append(self._cues(me))
        return torch.cat(parts, 1)

    def step(self, action):
        if self.sword_grasp is not None:
            self.sword_grasp.step(action[:, self.nu : self.nu + 2])
        return super().step(action[:, :self.nu])

    def truth(self) -> dict[str, torch.Tensor]:
        """LocoEnv.truth() and the fight's hidden state: the opponent relative to the robot (its frame) and its
        velocity, how charged each side's swing is (0..1; the opponent's is what a player reads from the animation),
        both healths (0..1), the opponent's skill, and whether it swung this tick (shift it back in time to make a
        "swings within the next 0.3 s" target)."""
        out = super().truth()
        me, yaw = out["pos"][:, 0:2], out["yaw"]
        d = self.opp - me
        c, s = torch.cos(yaw), torch.sin(yaw)
        out.update(opp_rel=torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1), opp_vel=self.opp_v,
                   opp_charge=(self.opp_cd / COOLDOWN_S).clamp(max=1.0), my_charge=(self.my_cd / COOLDOWN_S).clamp(max=1.0),
                   opp_health=self.opp_hp / self.opp_max_hp.clamp(min=1.0), my_health=self.my_hp / HEALTH, opp_skill=self.skill,
                   opp_swung=getattr(self, "opp_swung", torch.zeros(self.n, dtype=torch.bool, device=self.dev)),
                   opp_behaviour=self.behaviour)
        if self.players:
            out.update(opp_cues=self._cues(me), opp_habit=self.pvp.habit, opp_flags=self.pred_flags())
        return out

    def walking(self):
        return torch.zeros(self.n, dtype=torch.bool, device=self.dev)  # always fighting: the arms are never held

    def _shape(self, t, s, down):
        super()._shape(t, s, down)
        if self.free:
            t["track_lin"] = torch.zeros_like(t["track_lin"])  # no command to follow
            t["track_ang"] = torch.zeros_like(t["track_ang"])
            t["pose"] = 0.2 * t["pose"]  # a light hold on joint ranges, not a stance to copy
            if not hasattr(self, "_arm"):
                names = list(self.robot.joint_names)
                self._arm = torch.tensor([i for i, nm in enumerate(names) if any(k in nm for k in ("shoulder", "elbow", "wrist"))],
                                         device=self.dev)
            t["arm_energy"] = (-0.004 if (self.combat_v2 or not self.slash) else -0.002) * s["jv"][:, self._arm].square().sum(1)
            dist = (self.opp - self.sim.qpos[:, 0:2]).norm(dim=1)
            last = getattr(self, "_last_dist", dist)
            last = torch.where(torch.isnan(last), dist, last)
            foot_fight = (self.env_stage == STAGE_NAMES.index("footwork")) if self.stage else torch.zeros_like(dist, dtype=torch.bool)
            centre = 0.5 * (BAND[0] + BAND[1])
            if self.combat_v2:
                phi = lambda x: torch.where(foot_fight, -(x - centre).abs(), -(x - 1.15).abs())
                t["crowd"] = -2.0 * (0.70 - dist).clamp(min=0.0)
            else:
                phi = lambda x: torch.where(foot_fight, -(x - centre).abs(), -(x - 0.9).clamp(min=0.0))
            t["approach"] = 2.0 * (phi(dist) - phi(last)).clamp(-0.2, 0.2) / self.dt
            self._last_dist = dist.clone()
            if self.stage:
                bal = (self.env_stage == STAGE_NAMES.index("balance")).float()  # balance fights: stand its ground
                t["approach"] = t["approach"] * (1.0 - bal)
                t["upright"] = t["upright"] * (1.0 + bal)
                t["steady"] = -0.5 * self.sim.qvel[:, 0:2].square().sum(1) * bal  # being pushed off its spot costs
                band = self.stage_band[self.env_stage]
            else:
                band = torch.full_like(dist, self.band_w)
            if bool((band > 0).any()):  # engaged: within reach of a step, facing the opponent
                d = self.opp - self.sim.qpos[:, 0:2]
                face = (torch.cos(s["yaw"]) * d[:, 0] + torch.sin(s["yaw"]) * d[:, 1]) / dist.clamp(min=1e-3)
                b0, b1 = (0.85, 1.35) if self.sword_grasp is not None else BAND
                inside = (dist > b0) & (dist < b1) & (face > 0.8)
                t["engaged"] = band * inside.float()
                self.engaged_sum = getattr(self, "engaged_sum", 0.0) + float(inside.float().mean())
                self.engaged_n = getattr(self, "engaged_n", 0) + 1
            if self.sword_grasp is not None:
                sg = self.sword_grasp
                held = sg.held
                two_h = sg.two_handed
                # Combat-first strictly monotonic grasp shaping (hold > reach_sword, two_hand > reach_pommel)
                # with -1.2 real drop penalty (-60.0 * dt) so dropping hurts without paralyzing aggressive swings.
                t["hold"] = 0.35 * held.float()
                t["drop_pen"] = -60.0 * sg.dropped.float()
                d_hilt_r = (self.site[:, sg.s_rpalm] - self.site[:, sg.s_grip_r]).norm(dim=-1)
                t["reach_sword"] = 0.15 * torch.exp(-3.0 * d_hilt_r) * (~sg.on[:, 1]).float()
                h_thr = 0.90 if self.combat_v3 else 0.55
                heavy = (self.tier_mass[self.tier] > h_thr) if self.swords else torch.ones(self.n, dtype=torch.bool, device=self.dev)
                high_load = (sg.load[:, 1] > 45.0) | heavy
                w_2h = 1.80 if self.combat_v3 else 1.20
                w_rp = 0.85 if self.combat_v3 else 0.65
                t["two_hand"] = (w_2h * high_load.float() + (0.0 if self.combat_v3 else 0.10)) * two_h.float()
                d_hilt_l = (self.site[:, sg.s_lpalm] - self.site[:, sg.s_grip_l]).norm(dim=-1)
                t["reach_pommel"] = w_rp * torch.exp(-2.5 * d_hilt_l) * (sg.on[:, 1] & (~sg.on[:, 0]) & high_load).float()
                t["crowd"] = -4.0 * (0.78 - dist).clamp(min=0.0)
                self.grasp_sum["held"] += float(held.float().mean())
                self.grasp_sum["two_hand"] += float(two_h.float().mean())
                self.grasp_sum["drops"] += float(sg.dropped.float().sum())
                self.grasp_sum["load_r"] += float(sg.load[:, 1].mean())
                self.grasp_sum["load_l"] += float(sg.load[:, 0].mean())
                self.grasp_n += 1
            if self.combat_v3:
                # 1) Committed follow-through reward along locked cut vector after contact (kills short pokes!)
                in_ft = self.ft_t > 0.0
                v_tip_head = (self.tip_hist[:, -1] - self.tip_hist[:, -2]).nan_to_num(0.0) / self.dt
                ft_proj = (v_tip_head * self.ft_dir).sum(dim=1)
                ft_rew = (1.6 * (ft_proj / 2.8).clamp(0.0, 1.0) - 0.8 * (-ft_proj / 2.0).clamp(0.0, 1.0)) * in_ft.float()
                t["follow_through"] = ft_rew
                self.v3_sum["ft"] += float(ft_rew.mean())
                # 2) IRL-transferable Unitree G1 legwork: zero ice-skating slip + anti-deep-squat knee protection
                _, f_h = self._feet()
                foot_v = (self.site[:, self.feet, :2] - getattr(self, "_v3_prev_fxy", self.site[:, self.feet, :2])) / self.dt
                self._v3_prev_fxy = self.site[:, self.feet, :2].clone()
                foot_v = foot_v.masked_fill(self.fresh[:, None, None], 0.0)
                t["foot_slip"] = -0.75 * (foot_v.square().sum(-1) * down.float()).sum(1)
                g_me = ground_at(self.heights, self.cell, s["pos"][:, 0], s["pos"][:, 1])
                t["stance_z"] = -6.0 * (0.70 - (s["z"] - g_me)).clamp(min=0.0)  # protect real G1 knees on ANY terrain elevation!
                # IRL servo smoothness: extra action-rate damping + joint velocity power penalty (target jitter < 3.0)
                if "action_rate" in t:
                    t["action_rate"] = 2.4 * t["action_rate"]
                t["irl_power"] = -0.002 * s["jv"].square().sum(1)
                # Chest-high resting sword guard between swings (no floor-dragging tip at rest!)
                if self.sword_grasp is not None:
                    tip_z = self.site[:, self.sword_grasp.s_tip, 2]
                    pelvis_z = self.sim.qpos[:, 2]
                    at_rest = self.sword_grasp.held & (self.swing_win <= 0.0) & (~in_ft) & (dist < 3.5)
                    t["high_guard"] = (0.45 * torch.sigmoid(8.0 * (tip_z - (pelvis_z + 0.12)))
                                       - 0.70 * ((pelvis_z - 0.08) - tip_z).clamp(min=0.0)) * at_rest.float()
                # Hysteresis foot contact step counter (eliminates height-threshold chatter)
                want_down = f_h < 0.035
                want_up = f_h > 0.055
                new_down = torch.where(self._hyst_down, ~want_up, want_down & (self._air_ticks >= 3))
                hyst_td = new_down & (~self._hyst_down) & (~self.fresh[:, None])
                self._air_ticks = torch.where(new_down, torch.zeros_like(self._air_ticks), self._air_ticks + 1)
                self._hyst_down = new_down
                self.v3_sum["hyst_steps"] += float(hyst_td.float().sum(1).mean() / self.dt)
                self.v3_sum["n"] += 1.0
                # 3) Real G1 5 Nm wrist torque saturation penalty (naturally motivates 2-hand pommel grip on heavy blades!)
                if self.sword_grasp is not None and self._rwrist_act:
                    rw_tau = self._qfrc_act[:, self._rwrist_act].abs().max(dim=1).values.nan_to_num(0.0)
                    t["wrist_sat"] = -0.55 * (rw_tau - 3.0).clamp(min=0.0) * (~self.sword_grasp.two_handed).float()
            if self.poise:
                self._poise(t, s, down, dist)
        if not self.composure:
            return
        if not hasattr(self, "_guard"):
            names = list(self.robot.joint_names)
            self._arm = torch.tensor([i for i, nm in enumerate(names) if any(k in nm for k in ("shoulder", "elbow", "wrist"))],
                                     device=self.dev)
            g = torch.zeros(len(names), device=self.dev)
            for k, v in GUARD.items():
                g[names.index(k + "_joint")] = v
            self._guard = g[self._arm]
        between = ~self.strike_on
        jq, jv = s["jq"][:, self._arm], s["jv"][:, self._arm]
        t["upright"] = t["upright"] * 2.0  # composure: the torso stays up
        t["guard"] = 1.0 * torch.exp(-(jq - self._guard).square().mean(1) / 0.15) * between.float()
        t["quiet_arms"] = -0.01 * jv.square().sum(1) * between.float()
        palm = self.site[:, self.palm]
        rel = palm - self.sim.qpos[:, 0:3]
        if not hasattr(self, "_last_rel_style"):
            self._last_rel_style = rel.clone()
        flail = ((rel - self._last_rel_style).norm(dim=1) / self.dt > 1.5) & between
        self._last_rel_style = rel.clone()
        t["wasted_swing"] = -2.0 * flail.float()

    def _poise(self, t, s, down, dist):
        """The costs of fumbling (see __init__), each generic: where the hands go and how it stands stay its own."""
        if not hasattr(self, "_lpalm"):
            import mujoco
            self._lpalm = mujoco.mj_name2id(self.sim.robot.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        root = self.sim.qpos[:, 0:3]
        rp, lp = self.site[:, self.palm] - root, self.site[:, self._lpalm] - root
        prev_r, prev_l = getattr(self, "_poise_r", rp), getattr(self, "_poise_l", lp)
        vr = ((rp - prev_r).norm(dim=1) / self.dt).masked_fill(self.fresh, 0.0)
        vl = ((lp - prev_l).norm(dim=1) / self.dt).masked_fill(self.fresh, 0.0)
        self._poise_r, self._poise_l = rp.clone(), lp.clone()
        # a swing that cannot land: the sword hand fast while the opponent is out of reach. The 0.3 s after a hit is
        # its follow-through and free, so a full swing is never cheaper cut short
        fast = vr > 2.0
        if self.combat_v2:
            my_frac_p = (self.my_cd / COOLDOWN_S).clamp(max=1.0)
            useful = (self.my_cd < 0.3) | (self.swing_win > 0.0) | ((dist < ROBOT_REACH) & (my_frac_p >= 0.9))
            t["idle_swing"] = -1.2 * (fast & ~useful).float()
            if self.sword_grasp is not None:
                _hvy = (self.tier_mass[self.tier] > (0.90 if self.combat_v3 else 0.55)) if self.swords else torch.ones(self.n, dtype=torch.bool, device=self.dev)
                two_h_mask = (~(self.sword_grasp.two_handed | _hvy)).float()
            else:
                two_h_mask = 1.0
            t["free_hand"] = -0.20 * vl.square() * two_h_mask
            td_mask = (down & ~self.was_down) & (~self.fresh[:, None])
            fxy = self.site[:, self.feet, :2]
            in_place = (fxy - self._last_td).norm(dim=-1) < (0.16 if self.combat_v3 else 0.10)
            landed = (td_mask & in_place).sum(1).float()
            self._last_td = torch.where(td_mask[:, :, None], fxy, self._last_td)
            t["stutter"] = -min(self.stutter_w, 2.2 if self.combat_v3 else 1.5) * landed
        else:
            useful = (dist < ROBOT_REACH + 0.3) | (self.my_cd < 0.3)
            t["idle_swing"] = -1.0 * (fast & ~useful).float()
            t["free_hand"] = -0.1 * vl.square()
            landed = (down & ~self.was_down).sum(1).float().masked_fill(self.fresh, 0.0)
            t["stutter"] = -self.stutter_w * landed
        t["wobble"] = -0.1 * s["ang"][:, :2].square().sum(1)
        d = self.opp - root[:, 0:2]
        face = (torch.cos(s["yaw"]) * d[:, 0] + torch.sin(s["yaw"]) * d[:, 1]) / dist.clamp(min=1e-3)
        near = dist < 3.0
        t["face"] = self.face_w * ((face > 0.8) & near).float()  # eyes on the opponent
        self.poise_sum = getattr(self, "poise_sum", {})
        for key, v in (("p_fast", fast.float().mean()), ("p_idle_swing", (fast & ~useful).float().mean()),
                       ("p_free_hand", vl.mean()), ("p_steps_s", landed.mean() / self.dt),
                       ("p_facing", ((face > 0.8) & near).float().sum() / near.float().sum().clamp(min=1))):
            self.poise_sum[key] = self.poise_sum.get(key, 0.0) + float(v)
        self.poise_n = getattr(self, "poise_n", 0) + 1

    def _bonus(self, s):
        g = lambda name: getattr(self, name, torch.zeros(self.n, device=self.dev))
        won = (self.opp_hp <= 0).float() * (~self._no_strike()).float()
        hb = self.hit_bonus * (2.0 if self.sword_grasp is not None else 1.0)
        extra = (2.2 * self.got_dodge.float() + 1.5 * self.got_riposte.float()) if self.combat_v3 else 0.0
        if self.scale_hp and self.players:
            extra = extra + 1.8 * ((g("got_dealt") > 0) & self.pvp.retreating).float()
        return hb * g("got_dealt") / DAMAGE - self.hurt * g("got_taken") / DAMAGE + self.win_bonus * won + extra

    def _finished(self, s):
        return self.opp_hp <= 0

    def _failed(self, s):
        return self.my_hp <= 0

    def _promote(self, ids, fell):
        """Winning (or out-dealing the opponent by the end) makes the next one harder; losing, easier."""
        # against a fighter, out-dealing it by the end is a win too; a target that never hits back must be defeated
        fighter_now = self.behaviour[ids] == 0
        won = (self.opp_hp[ids] <= 0) | (fighter_now & (self.dealt[ids] > self.taken[ids]) & ~fell[ids] & (self.my_hp[ids] > 0))
        self.wins += won.float().tolist()
        st, beh = self.style[ids], self.behaviour[ids]
        fighter = beh == 0
        for k in (0, 1):
            self.wins_by[k] += won[(st == k) & fighter].float().tolist()
        for k in range(len(BEHAVIOURS)):
            self.wins_beh[k] += won[beh == k].float().tolist()
        if self.players:  # against fighters, by the opponent's habit
            hab = self.pvp.habit[ids]
            for k in self.habit_wins:
                self.habit_wins[k] += won[(hab == k) & fighter].float().tolist()
        if self.swords:  # against fighters, by the sword it held
            tier = self.tier[ids]
            for k in range(len(self.tier_names)):
                self.tier_wins[k] += won[(tier == k) & fighter].float().tolist()
        # only fights move the fight curriculum: catching a dummy says nothing about beating a fighter
        step = torch.where(won, 0.05, -0.05) * fighter.float()
        self.skill_by[ids, st] = (self.skill_by[ids, st] + step).clamp(0.0, 1.0)

    def _no_strike(self):
        """Robots whose fight does not allow striking (footwork_only, or a stage without it)."""
        if self.stage:
            return ~self.stage_strike[self.env_stage]
        return torch.full((self.n,), bool(self.footwork_only), dtype=torch.bool, device=self.dev)

    def pop_arena_stats(self) -> dict:
        m = lambda x: sum(x) / len(x) if x else float("nan")
        out = dict(won=m(self.wins), skill=float(self.skill.mean()), **self.hits)
        if getattr(self, "engaged_n", 0):
            out["engaged"] = self.engaged_sum / self.engaged_n
            self.engaged_sum, self.engaged_n = 0.0, 0
        for k, name in enumerate(STYLES):
            out[f"won_{name}"], out[f"skill_{name}"] = m(self.wins_by[k]), float(self.skill_by[:, k].mean())
        for k, name in enumerate(BEHAVIOURS):
            out[f"won_{name}"] = m(self.wins_beh[k])
        if self.swords:
            for k, name in enumerate(self.tier_names):
                out[f"won_{name}"] = m(self.tier_wins[k])
            self.tier_wins = {k: [] for k in range(len(self.tier_names))}
        if self.players:
            from .pvp import HABITS
            for k, name in enumerate(HABITS):
                out[f"won_vs_{name}"] = m(self.habit_wins[k])
            self.habit_wins = {k: [] for k in range(len(HABITS))}
            out.update({f"pvp_{k}": v for k, v in self.pvp_count.items()})
            self.pvp_count = {k: 0.0 for k in self.pvp_count}
        if self.poise and getattr(self, "poise_n", 0):
            for key, v in self.poise_sum.items():
                out[key] = v / self.poise_n
        if getattr(self, "grasp_n", 0) > 0:
            for k, v in self.grasp_sum.items():
                out["g_" + k] = v if k == "drops" else v / self.grasp_n
            self.grasp_sum = {k: 0.0 for k in self.grasp_sum}
            self.grasp_n = 0
        if getattr(self, "combat_v3", False) and self.v3_sum["n"] > 0:
            out["v3_dodges"] = self.v3_sum["dodges"]
            out["v3_ripostes"] = self.v3_sum["ripostes"]
            out["v3_ft"] = self.v3_sum["ft"] / self.v3_sum["n"]
            out["v3_arc"] = self.v3_sum["arc"] / max(self.v3_sum["arc_n"], 1.0)
            out["v3_steps_s"] = self.v3_sum["hyst_steps"] / self.v3_sum["n"]
            self.v3_sum = {k: 0.0 for k in self.v3_sum}
        self.poise_sum, self.poise_n = {}, 0
        self.wins, self.hits, self.wins_by = [], {"dealt": 0.0, "taken": 0.0, "crits": 0.0}, {0: [], 1: []}
        self.wins_beh = {k: [] for k in range(len(BEHAVIOURS))}
        return out


def _segment_to_vertical(a: torch.Tensor, b: torch.Tensor, xy: torch.Tensor, z0: torch.Tensor, z1: torch.Tensor, k: int = 8):
    """Distance from segment a-b [n, 3] to the vertical segment at xy [n, 2] between heights z0, z1 [n] (sampled)."""
    t = torch.linspace(0, 1, k, device=a.device)[None, :, None]
    p = a[:, None] + t * (b - a)[:, None]  # [n, k, 3]
    dz = (p[..., 2] - p[..., 2].clamp(min=z0[:, None], max=z1[:, None])).abs()
    dxy = (p[..., :2] - xy[:, None]).norm(dim=-1)
    return (dxy.square() + dz.square()).sqrt().min(1).values
