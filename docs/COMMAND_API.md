# COMMAND_API — `CommandSpec` + `GeneralSystem1Env` (GameBorn Phase 3, updated in Phase 4)

Status: **v2.1 — implemented and tested** (`tests/test_commands.py` 32 passed, `tests/test_general_env.py` 15 passed).
Files: `gameborn/commands.py`, `gameborn/general_env.py`, `gameborn/general_scene.py`, `scripts/preview_general_scene.py`.
Frozen 32-dim command layout = PHASE3_PLAN §3 (unchanged). Changes are logged in the Changelog at the bottom.
Scene stills: `/mnt/win/gameborn_runs/opus55_s1_general/arch/preview/*.png`.


> **Phase 4 changes (envfix) — read first.** The 32-dim layout is unchanged (frozen). Summary:
> 1. **PICK hand.** `CommandSpec.hand` = "auto" | "left" | "right" (default "auto" = LEFT while the right hand holds the
>    sword, else RIGHT; resolved once when the command is applied). Encoded in **slot 31 of a PICK row: +1 right (the only
>    Phase-3 value, so old checkpoints see no change), -1 left**. `CommandSpec.release_sword` (bool, default False).
>    `env.c["hand"]` / `info["pick_hand"]` (0 left, 1 right). `parse_command` understands "with your left/right hand".
>    hand="right" while the sword is held -> failed at once, reason `sword_in_hand` (7), unless `release_sword=True`.
>    `general_env.PICK_LEFT_WITH_SWORD` (True) switches "auto" with the sword in hand to the same `sword_in_hand` failure.
> 2. **PUSH door / lid success** additionally needs robot ARM contact (any forearm/elbow, wrist, palm, finger or thumb
>    geom of either arm, contact dist <= 2 mm, via the Warp contact list, no host sync) with the door leaf / chest lid at
>    some step since the command started WHILE the leaf was still below the target angle (`env.push_credit` (n,); `env.leaf_touch` (n, 2) = any arm touch per [door, lid]; both reset on every command start/switch and reset).
>    A kinematic mover swinging the door open never credits PUSH (regression test).
> 3. **Fall split.** ctx/info `fell_topple` (tilt / root height / collapse / NaN) and `collision_end` (upright, sustained
>    non-foot body/knee contact >= 0.2 s); `fell = fell_topple | collision_end` stays the strict termination (reason
>    `fell`). `pop_stats()["fall_split:<MODE>"]` = (topple rate, collision-end rate). eval_general / render_general /
>    audit_general report both columns.
> 4. **Speed.** `info["base_speed"]` (measured pelvis speed) and `info["speed_cmd"]` (commanded); the commanded speed is
>    a ceiling for the teacher's walker command (flank_skill, sword owner) and run_chains never speeds up a retreat.
> 5. **Executor.** `System1Executor(sword_lock=True)` pins the right hand to the sword-hold grip while the sword is held
>    (any command) unless the command has `release_sword=True`. New fail reason 7 `sword_in_hand`.

## 1. Imports
```python
from gameborn.commands import CommandSpec, Mode, encode_commands, parse_command, CMD_DIM, SLICES   # CMD_DIM == 32
from gameborn.general_env import GeneralSystem1Env, ENTITY_NAMES, EID, FAIL_REASONS, ITEMS
```

## 2. CommandSpec (entity-grounded; the env re-grounds it EVERY control step)
```python
@dataclass
class CommandSpec:
    mode: Mode                      # MOVE_FLANK=0 PICK_AND_PLACE=1 STRIKE_TARGET=2 PUSH_PULL_OPEN=3 CLIMB_STEP=4 HOLD=5
    target: str | None = None       # MOVE: goal entity | STRIKE: pig/opponent/log | PUSH: door/chest_lid | CLIMB: stair/ladder
    src: str | None = None          # PICK: item name, or "held"
    dst: str | None = None          # PICK: slot (None for GRASP_ONLY)
    rel: str | None = None          # MOVE: entity to flank/evade/circle relative to (p1); defaults to target for movers
    phase: str = "FULL"             # PICK: "FULL" | "GRASP_ONLY" | "PLACE_HELD"
    speed: float = 0.45             # v_des m/s (0..1.0)
    approach: float | None = None   # bearing (rad) of the robot relative to the target's OWN heading; pi = behind, 0 = front
    standoff: float | None = None   # MOVE/STRIKE distance from the target (m); None = default (movers 0.9 / STRIKE 0.85 / items 0.42)
    arc: str = "horizontal"         # STRIKE: "horizontal" | "diagonal" | "overhead"
    sign: int = +1                  # MOVE: +1 approach/flank, -1 evade/retreat | CLIMB: +1 up, -1 down
    dist: float | None = None       # PUSH: hinge angle (rad) | MOVE evade: distance to reach | circle: sweep (rad) | HOLD: seconds
    orbit: int = 0                  # MOVE: +1 circle CCW, -1 circle CW around `rel`
    heading: float | None = None    # optional absolute final facing (world yaw)
    point: tuple | None = None      # MOVE: raw world goal (x, y, z) instead of an entity
    timeout_s: float | None = None  # default MOVE 12, PICK 25, STRIKE 15, PUSH 15, CLIMB 12, HOLD 2
```
Constructors: `CommandSpec.move(target, **kw)`, `.pick(src, dst=None, phase=None)` (phase inferred: no dst -> GRASP_ONLY,
src "held" -> PLACE_HELD, else FULL), `.strike(target, arc="horizontal", approach=pi)`, `.push("door"|"chest_lid")`,
`.climb("stair"|"ladder", sign=+1)`, `.hold(dist=1.0)`. Construction validates (ValueError on a bad entity/slot/mode combo).
`"held"` resolves when the command is ISSUED to the item a hand holds (contact + lifted >= 2 cm), else the item nearest a
grasp site within 12 cm, else the command fails at once with reason `invalid`.

### Entity names (canonical; aliases in `commands.ALIASES`)
| kind | names |
|---|---|
| items (free bodies) | `pork`, `coal`, `ore`, `plank`, `stone` (block/cobblestone -> stone, food/meat -> pork, fuel -> coal, wood -> plank) |
| slots (PICK dst) | `furnace_top` (hearth), `furnace_bottom` (firebox), `chest_interior` ("chest" as a dst), `gap` (bridge-gap trench over the lava; bridge_gap/lava_gap) |
| fixtures | `furnace`, `chest`, `chest_lid` (lip), `door` (push bar of the active door), `stair` (top of tread 1; step), `ladder` (top landing = tread 3), `table`, `pedestal`, `log`, `gap_ledge` |
| movers (kinematic) | `pig` (animal, mob), `opponent` (zombie, enemy, person, player, dummy) |
| special | `held`, `robot` |
Ladder note: a vertical rung ladder needs hooked fingers the Revo2 cannot load safely; the scene's "ladder" is a
3-tread **stair-ladder** (rise r per tread, 0.30 m treads, landing 0.60 m deep). `stair` = tread-1 top (r), `ladder` = landing top (3r).

## 3. The 32-dim command vector (frozen) — heading frame = yaw-only frame at the pelvis (x fwd, y left, z up), metres, positions clamped to +-6 m; positions are relative to the pelvis (dz = z_world - pelvis_z)
| idx | MOVE_FLANK | PICK_AND_PLACE | STRIKE_TARGET | PUSH_PULL_OPEN | CLIMB_STEP | HOLD |
|---|---|---|---|---|---|---|
| 0:6 mode one-hot | | | | | | |
| 6:9 p0 | goal point on the floor (z=0): fixture stand point / flank point / point / evade: 1 m away from `rel` / circle: next point on the circle | item centre (held item for PLACE_HELD) | target hit point (pig z 0.36, opponent z 1.0, log centre) | contact: door push bar site / chest lip site | up: floor point 0.80 m in front of tread 1; down: point under the pelvis at its support height | 0 |
| 9:12 p1 | `rel`/target entity point (0 if none) | slot centre (0 for GRASP_ONLY) | desired standing point (z=0): target + standoff along (target yaw + approach); log: its stand point | door: walk-through waypoint 0.9 m behind the frame (z=0); lid: lip position at the requested angle | target tread top centre (z = r or 3r); down: floor landing 0.85 m in front | 0 |
| 12:14 v | (vx,vy) of `rel` mover | 0 | target velocity | 0 | 0 | 0 |
| 14:16 heading | (cos,sin) of (desired facing - current facing): face the entity; evade: face away; circle: face the centre; point: travel direction | toward item, toward slot once held | toward target | door yaw + pi / chest yaw + pi (face the fixture) | climb direction (up: into the stair; down: out) | (1,0) |
| 16 v_des | speed | speed | speed | speed | speed | 0 |
| 17 size | rel radius (pig 0.35, opponent 0.20, item half) | item max half-extent | target radius (log 0.22) | 0 | 0 | 0 |
| 18:21 n | 0 | slot insertion dir: furnace = into the opening (horizontal), chest/gap = (0,0,-1) | cut direction (heading frame): horizontal (0,1,0), diagonal (0,.707,-.707), overhead (0,0,-1) | door: current leaf normal away from the front; lid: lip tangent (lift) direction | 0 | 0 |
| 21 dist | evade distance (2.5) / circle sweep (pi/2) | 0 | 0 | requested hinge angle (door 1.2, lid 1.48 rad = 85 deg) | rise r (m) | 0 |
| 22:25 arc | 0 | 0 | one-hot | 0 | 0 | 0 |
| 25:27 approach | (cos,sin) of approach if given else (0,0) | 0 | same (default behind: (-1,0)) | 0 | 0 | 0 |
| 27:30 phase | FULL | FULL/GRASP_ONLY/PLACE_HELD | FULL | FULL | FULL | FULL |
| 30 flags | sword_held (physical: sword grip within 7 cm of the right grasp site) | | | | | |
| 31 sign | +1 / -1 evade | hand: +1 right / -1 left (Phase 4) | +1 | +1 | +1 up / -1 down | 0 |
- `encode_commands(env, cmds=None)` -> (n,32): `cmds=None` = the env's current commands (noise-free, == `env.cmd_vec_clean`
  after a step); a CommandSpec or list of n specs = encode those against the CURRENT state without changing the env.
- `env.cmd_vec` = the obs copy (perception noise `NoiseConfig.object_pos` on p0/p1 when obs_noise), `env.cmd_vec_clean` = noise-free.
  Teachers should read `env.cmd_vec_clean` (or the world-frame grounding `env.G` = dict p0, p1, has_p1, v, face, size, nvec, dist).

## 4. parse_command(text, scene=None, world=0) -> list[CommandSpec]
Deterministic regex grammar, no LLM. Clauses split on , ; . ! ? "then" and "and <verb>"; "it" = last picked item,
"them/him/her/it" in a strike = last mentioned mover. "pick up X and put it in Y" merges into ONE `PICK FULL`; a separate
"put it in Y" is `PLACE_HELD` with src "held". `scene` (a GeneralSystem1Env) resolves generic words ("the item", "the
target") to the nearest of that type in world `world`. Unknown text -> `ValueError("cannot parse '...': unparsed span: '...'")`.
Covered (tested): walk/go/move to X; approach X from behind/front/left/right/the side (faster/slowly); retreat/run
away/flee from X; strafe/circle around X (clockwise); pick up X; put/place it in the top/bottom slot of the furnace / in
the chest / across the gap; pick up X and place it in Y; slash/swing/hit/attack X (from behind, overhead, diagonally);
chop the log; open/push the door; open the chest; climb the ladder/stairs; step up onto the block/step; go down; stop/hold/wait.

## 5. GeneralSystem1Env
```python
env = GeneralSystem1Env(n=1024, device="cuda", history=4, episode_s=40.0, seed=0,
        split="train",            # "heldout": seeds offset to >= 1_000_000 AND every pose parameter from its held-out band (§7)
        dr=True, obs_noise=True, safety=SafetyConfig(), noise=NoiseConfig(), drc=DRConfig(),
        sword_in_hand=0.5,        # P(sword settled closed in the right hand at reset); forced 1 if the world's chain has a STRIKE
        scheduler="mixed",        # "single" | "chain" | "mixed" | None (you call set_command; worlds start with HOLD)
        switch_p=0.15,            # P(per command) of an interrupting switch at a random time
        sched_modes=None,         # restrict the scheduler to these Modes (chain stages of other modes dropped; empty chains not drawn)
        sched_mode_w=None,        # {Mode: weight} for random single commands (default MOVE .3 PICK .3 STRIKE .2 PUSH .1 CLIMB .1)
        sched_dwell_s=(0.0, 0.0), # random dwell after cmd_done before the next command (e.g. (0.3, 1.5))
        chain_names=None,         # restrict chains, e.g. ("A_pig_to_furnace",)
        item_supports="mixed",    # "mixed" (0-2 on table risers, 0-1 on the pedestal riser, rest floor) | "raised" (4 table + 1 pedestal) | "floor"
        reward_fn=None, nconmax=192, njmax=1000)
obs, info = env.reset(seed=None)            # obs (n, 230); seed reseeds env.gen and the scheduler RNG
env.set_command(world_mask, cmd)            # mask: (n,) bool tensor, index tensor or list; cmd: CommandSpec or list (one per world)
obs, rew, done, info = env.step(action41)   # auto-resets done worlds (info["reset"]); new episodes start with a scheduled command
env.hist (n, history, 230)  env.priv (n, 240)  env.obs_slices  env.cmd_spec / env.commands (list per world)
env.reset_all() -> (hist, priv)             # RealSystem1Env-compatible
```
Subclass of `RealSystem1Env` (same robot builder, 41-dim action, SafeActionFilter, velocity governor, latency, DR, obs
noise, fall/collapse/body-contact rules and constants, sword-in-hand settle). Views kept with the same names:
`env.qpos/qvel/ctrl/xpos/xquat/site/sens/mocap_pos/filter/default_q/scale/qadr/vadr/grasp_site/tip_site/hand_qadr/
touch_adr/s_sword_tip/s_sword_grip/sw_arm_a/item_qadr/item_vadr/I/robot/dt/n/dev`, `env.item_pos(name)`, so WalkerWBC
and Teacher helpers work unchanged. `push` (root velocity kicks) is NOT supported (it would write robot qvel).
Hygiene: `model.neq == 0` asserted; qpos/qvel are written only in `_reset` (tested by source inspection); xfrc_applied never.
Fixture mocap poses are written only at reset; the two movers' mocap every step (kinematic environment, never the robot/items).

### Accessors (privileged, read-only; all world frame, (n, ...) torch)
`entity_pos(name)` (n,3) reference point (§2 table), `entity_yaw(name)`, `entity_vel(name)`, `stand_point(name)` (where the
pelvis stands to work a fixture; for items/movers: on the line from the robot, short by 0.42/0.9 m),
`slot_box(name)` -> (centre, half, yaw) of the slot volume (axes = fixture axes), `item_half(name)` (n,3),
`item_support_z(name)` (n,) support top under the item at reset (floor 0, riser cap top on table/pedestal),
`support_height(xy, z=None)` ((n,2) or (n,k,2) -> top height of the surface under each point; floor 0; door excluded;
risers included; with z, surfaces more than 3 cm above the query point are ignored, e.g. a foot under the table top),
`door_angle()`, `lid_angle()`, `held_item()` (n,) item index or -1, `hand_item_contact()` (n,2,5) bool [left,right] x items,
`item_other` (n,5) item touching a non-hand geom, `sword_held()`, `stair_info()` -> dict(base, top1, top2, top3, rise, yaw),
movers: `ent_pos` (n,2,3) hit points [pig, opponent], `ent_vel` (n,2,2), `ent_yaw` (n,2), `ent_r` (2,), `ent_hits` (n,2)
(and `hits` (n,3) incl. log), `mv_beh` (n,2) 0 wander / 1 flee / 2 circle, `mv_speed` (n,2);
scene params: `fx_pos` (n,8,3) / `fx_yaw` (n,8) / `fx_dz` (n,8) for FX = furnace, chest, door, stair, gap, table, pedestal, log
(`general_env.FXI`), `rise` (n,), `door_side` (n,) 0 = hinge at the +y post (door_l), 1 = -y (door_r), `item_halfs` (n,5,3),
`item_mass` (n,5); obstacles `rects` (n,15,6) = (cx, cy, yaw, half_x, half_y, top_z), rows 0..9 obstacles
(furnace, chest, door frame, tread 1-3, gap, table, pedestal, log stump; `general_env.N_OBST` = 10), 10..14 riser caps; command state: `c` (compiled per-world command tensors), `cmd_steps`, `cmd_progress`, `G` (grounding).
`strike_dbg` = per-step strike-rule components (spd, hspd, arm_rate, fast, armed, rise, peak, gap) for teacher debugging.

### Observation (230 per frame; `env.obs_slices`)
| slice | content |
|---|---|
| 0:127 | IDENTICAL to RealSystem1Env obs 0:127: ang vel*0.25, proj. gravity, 29 jq-default, 29 jv*0.05, last APPLIED action (41), hand q/closed (22) |
| 127:139 | 12 touch f/(f+10 N): left thumb,index,middle,ring,pinky,palm; right same |
| 139:148 | p0 - left grasp site, p0 - right grasp site, p1 - p0 (heading frame; 0 for HOLD / no p1) |
| 148:157 | sword: grip - right grasp, blade direction, tip - pelvis (heading frame) |
| 157:185 | 4 nearest fixtures (oriented boxes): dx, dy, cos(rel yaw), sin(rel yaw), half_x, half_y, top_z (world) |
| 185:190 | nearest mover: dx, dy, dz (hit point), vx, vy (heading frame) |
| 190:194 | left/right foot site height above its floor value, support-surface height under left/right foot |
| 194:198 | active door hinge/1.5, chest lid/1.5, cmd_progress, cmd_steps/timeout |
| 198:230 | the 32-dim command vector (`env.cmd_vec`, noisy p0/p1) |
`priv` (240) = obs + root lin vel (body frame, 3), root z, friction / item-mass / strength scale, latency/20 ms, held-item flag, sword-held flag.

### info (dict of (n,) tensors)
| key | meaning |
|---|---|
| `cmd_progress` | [0,1] progress potential of the command in force during this step |
| `cmd_done` / `cmd_done_event` | success check passed (sticky until the next command) / became done this step |
| `cmd_failed` / `cmd_fail_reason` | failed (sticky) / 0 none, 1 timeout, 2 fell, 3 dropped, 4 sword_lost, 5 invalid, (6 unstable: executor only), 7 sword_in_hand (`FAIL_REASONS`) |
| `cmd_mode`, `cmd_id`, `cmd_steps` | the command in force DURING the step just taken; cmd_id increments on every set_command / scheduler switch. A switch decided this step shows in the NEXT obs (198:204) and in `env.c["mode"]` |
| `act_rms` | per-world running episode RMS of the applied body action change (gate <= 0.08); `act_rate` this step |
| `filter_sat` | this step's raw body request was clipped by the filter; `filter_sat_frac` episode fraction (gate <= 15 %) |
| `foot_slip` (m/s, planted feet), `tilt` (rad), `knee_contact`, `body_contact` (non-foot/hand robot geom on the world/fixtures this step) | gate telemetry |
| `touch_finger_max`, `touch_palm_max` | this step's max finger / palm touch (N) |
| `fell`, `timed_out`, `reset` | episode ended by a fall / time limit; world was reset this step |
| `fell_topple`, `collision_end` | Phase 4 fall split (see top); `fell` = their OR |
| `push_touch`, `leaf_touch` (n,2) | arm touched the PUSH target / [door leaf, chest lid] since the command started |
| `pick_hand`, `base_speed`, `speed_cmd` | resolved PICK hand (0 L / 1 R); pelvis speed; commanded speed |
| `sword_held`, `hits` (n,3) | sword physically in hand; registered strikes on [pig, opponent, log] this episode |
`env.pop_stats()` -> {MODE_NAME: (success rate, fall rate)} of commands finished since the last call + gate metrics
(act_rms, jerk, foot_slip, knee_contact, torso_tilt_deg, peak_torque_frac, touch_max_N, hand_force_excess_N, collapse,
body_contact, filter_sat as (mean, max)) + neq. Accumulated on the GPU (no per-step host sync).

### Rewards
`env.reward_fn(env, ctx)`; ctx keys as RealSystem1Env (phi = cmd_progress, dphi, success_event = cmd_done_event, fell,
upright, tilt, foot_slip, torque_frac, touch, knee_contact, sword_held, hand_force_excess, collapse, body_contact,
act_rate, jerk, filter_sat, mode, hits, dt). Default: `5*dphi + 10*done_event - 5*fell + dt*(0.4 upright + 0.2) - penalties`.

## 6. Physical success checks (no magic)
- **PICK FULL / PLACE_HELD**: item centre inside the slot box (fixture frame), item speed < 5 cm/s and NO hand geom in
  contact with it, continuously 0.5 s (25 steps). Touching the slot while held is never done (tested). The env never writes
  item qpos after reset, so an item cannot be teleported in (tested by source inspection).
  Fail `dropped`: the item was held during the command (hand contact + lifted >= 2 cm) and now rests untouched outside the slot for 0.5 s.
- **GRASP_ONLY**: item bottom >= 8 cm above its support height at command start, in hand contact, touching nothing else, 1 s (50 steps).
- **STRIKE**: a registered hit on the target (real_env rule with tip >= 3 m/s): rising-edge touch > 25 N on the target's
  touch zone, blade tip or mid within 25 cm of it, tip >= 3 m/s and sword hand >= 0.8 m/s relative to the torso, root not
  sinking (> -0.3 m/s), right-arm/waist-yaw applied command changing >= 0.08/step (this or the previous step), re-armed
  15 cm clear, sword held, upright, not fallen. Fail `sword_lost` if the sword was held at command start and is not now.
- **PUSH**: door: active hinge >= dist (1.2 rad); chest lid: >= dist (1.48 rad); AND (Phase 4) the robot's arm touched the leaf / lid since the command started while it was below dist.
- **MOVE**: approach/flank: pelvis xy within 0.25 m of p0 and, if `approach` given, the robot's bearing relative to the
  target's heading within 35 deg of it; evade: distance to `rel` >= dist AND the pelvis moved >= 1.0 m since the command was issued (dist default =
  max(2.5, distance at issue + 1.5) m, written into the vector at idx 21); circle: swept bearing >= dist (pi/2).
  (A flank goal can be met without walking if a mover itself walks into place: rare, measured 2/256 worlds in 8 s.)
- **CLIMB**: up: both foot sites at the target tread's top (+-3 cm) inside its footprint (+2 cm), upright, 1 s;
  down: both feet at floor height clear of the stair footprint, upright, 1 s.
- **HOLD**: upright and pelvis speed < 0.15 m/s for dist (1 s).
- Every command: timeout -> failed `timeout` (HOLD never times out); fall -> failed `fell` (episode ends).

## 7. Randomization (seeded, per reset) and the held-out split
- Robot: |x|,|y| <= 0.3 m, yaw uniform. Fixtures (all mocap, posed only at reset): 8 groups on a ring r in [1.5 + radius, 3.6] m,
  non-overlapping (>= 0.5 m walkway), front (+x local) facing the centre +- offset:
  furnace (0.6 x 0.6 m hollow stone, chambers 0.22 m tall x 0.52 m deep open to the front, 1.5 cm sill; vertical offset
  dz in [-0.06, 0.32] -> bottom slot centre z 0.15-0.53, top slot centre z 0.47-0.85), chest (interior 0.42 x 0.54 x 0.40 m,
  floor z 0.04 + dz, dz in [0, 0.36]; lid hinged at the back, starts open in 35 % of resets), door (free-standing
  frame, 0.90 m leaf, push bar on the front face, opens away from the front, hinge side left/right 50/50),
  stair-ladder (rise r in [0.10, 0.25], 3 treads), lava gap (two 0.40 m ledges + a 9 cm trench, slot centre z 0.16 + dz,
  dz in [-0.06, 0.29]), table (0.45 x 0.60 m, 6 cm slab on four 4 cm legs inset 3 cm, top z in [0.45, 0.85], four 2.4 cm x 5.5 cm
  riser posts), pedestal (0.2 m x 3.5 cm plate on a 6 cm column, top z in [0.45, 0.85], one riser post), log on a 0.45 m stump.
- Items pork/coal/ore/plank/stone: cube side s in [4.5, 7.0] cm (other two axes x0.85-1.0, plank 0.7 thick), mass
  0.08-0.35 kg (x DR item_mass), random yaw; per world 0-2 items on table risers, 0-1 on the pedestal riser, the rest on
  the floor at r in [0.8, 1.3] m.
- Movers: pig and opponent start at r in [1.4, 3.2], speed 0.3-1.0 m/s, behaviour wander / flee / circle (a FIXED
  centre `mv_ctr` on the line from its spawn toward the arena centre, radius `mv_rc` 0.8-1.5 m, direction `mv_cdir`).
  Flee: sprints away while the robot is within 2.0 m for 2.5 s, then tires (0.25 m/s for 1.5 s), then may sprint again;
  the arena edge (r 3.8) turns them back; never closer than 0.75 m (pig) / 0.72 m (opponent) to the robot root (kinematic keep-out).
- Held-out (`split="heldout"`): seed + 1_000_000 (train seeds must be < 1_000_000, asserted) AND every parameter drawn
  ONLY from its band, which training never samples: furnace dz [0.17, 0.25] (top slot centre 0.64-0.72), chest dz
  [0.20, 0.26], gap dz [0.20, 0.26], table/pedestal top [0.62, 0.68], rise [0.17, 0.19], item side [5.6, 6.0] cm,
  fixture facing offset |.| in [0.45, 0.60] rad (train |.| < 0.45).

## 8. Command scheduler (built in; `scheduler=None` disables it)
"single": one random command per segment (weights above; HOLD only if sched_mode_w asks for it). "chain": a random chain.
"mixed": 50/50. Switching: on cmd_done (after the dwell), on failure that is not a fall (timeout/dropped/sword_lost/
invalid), or by a random interrupt (switch_p) at U(1 s, 0.8 timeout); after a chain ends, random single commands follow.
A STRIKE issued while the sword is not held becomes a MOVE to that target. Chains (`general_env.chains()`):
A `A_pig_to_furnace`: MOVE(pig, behind, 0.8) -> STRIKE(pig, behind) -> PICK(pork, GRASP_ONLY) -> PICK(held -> furnace_top, PLACE_HELD)
B `B_escape_bridge`: MOVE(evade opponent) -> PUSH(door) -> CLIMB(stair up) -> CLIMB(stair down) -> PICK(stone -> gap)
C `C_flank_slash`: MOVE(opponent, behind, 0.8) -> STRIKE(opponent, behind)
D `D_smelt`: PICK(coal -> furnace_bottom) -> PICK(ore -> furnace_top)
E `E_store`: PUSH(chest_lid) -> PICK(plank -> chest_interior)
`env.sched_chain[i]` (chain name or "single"), `env.sched_queue[i]` (remaining specs).

## 9. Throughput (GPU 1 shared with the other agents' jobs at 96-100 % util; zero actions, i.e. a fall-reset every ~1.2 s per world)
`arch/scratch/bench.py` (GPU 1 at 96-100 % from other jobs; numbers vary with that load):
21:25 remote: n=1024 10.8k env-steps/s, n=2048 15.1k; 21:36 remote (grounding reuse): n=1024 15.2k env-steps/s (67 ms/step),
n=8 201 env-steps/s (40 ms/step, overhead-bound). One host sync per step (done + scheduler mask).
Model: 41 actuated + 22 hand dofs, nconmax 192, njmax 1000 per world.

## Changelog
- v1 [20:43 remote] first version: API + layouts + names.
- v2 [21:20 remote] implemented. Changes vs v1 (32-dim indices unchanged): obs layout as in v1 (230); info adds
  `filter_sat_frac`, `knee_contact`, `hits`; `set_command` accepts lists; constructor adds `sched_modes`, `sched_mode_w`,
  `sched_dwell_s`, `chain_names`; `push` removed (must be 0); table/pedestal items stand on 2.4 cm riser posts (interact
  request); furnace chambers 0.22 m tall (>= 0.20 m clear); flee with stamina (sword request); mover state as
  `ent_pos/ent_vel/ent_yaw/ent_r/ent_hits`; `cmd_vec_clean`, `G`, `item_support_z`, `strike_dbg`; furnace dz range
  [-0.06, 0.32]; STRIKE uses HIT_PEAK_N 25 N for every target (log included).
- v2.1 [21:27 remote] no API change: vectorized fixture placement (no per-reset host-sync loop) -> 2x throughput;
  per-step stats/records on the GPU. Tests: 47 passed in 29 s (test_commands + test_general_env); full repo suite
  (excluding other agents' WIP test files) 235 passed, 1 xfailed.
- v2.2 [21:28 remote] evade default dist = max(2.5, d_now + 1.5) and evade also needs >= 1 m of own displacement (a
  wandering opponent no longer completes "retreat"); a first "open the chest" of an episode starts with the lid closed;
  the scheduler skips PUSH of an already-open door/lid (issues the other one, else a MOVE).
- v2.3 [21:30 remote] circle behaviour orbits a fixed centre (radius 0.8-1.5 m), not the robot (sword request);
  `env.rects` documented as public.
- v2.4 [21:33 remote] no API change: the command grounding is reused between evaluation and observation when no world
  switched/reset (n=8: 127 -> 40 ms/step).
- v2.5 [22:11 remote] constructor `item_supports="mixed"|"raised"|"floor"` (teacher development / curriculum; default unchanged).
  New test: per-world item sizes are physical (rest height = own half height, < 3 mm) and masses as sampled.
- v2.6 [22:40 remote] (interact request) table = 6 cm slab on four 4 cm legs (inset 3 cm); pedestal = 3.5 cm plate on a
  6 cm column; risers, heights, `rects` rows and footprints unchanged. `support_height(xy, z)` is z-aware (feet/knees
  under the slab report the floor) and the env uses it that way for feet, knees, root and items.
- v3 [Phase 4, envfix] PICK `hand` (slot 31 of PICK rows: +1 right / -1 left) + `release_sword`; PUSH needs arm-leaf
  contact since command start; fall split `fell_topple` / `collision_end` (+ `fall_split:<MODE>` in pop_stats); info
  `push_touch`, `leaf_touch`, `pick_hand`, `base_speed`, `speed_cmd`; fail reason 7 `sword_in_hand`; executor sword lock.
