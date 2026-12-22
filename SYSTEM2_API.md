# SYSTEM2_API — how a System-2 planner drives the frozen general System 1

System 1 is one command-conditioned whole-body executor: a Factorized Looped MoE
(`gameborn/general_system1.py`, ~6.9 M actor parameters). It maps proprioception, touch, local scene geometry and
**one short-horizon `CommandSpec`** to the 41-dim G1 + Revo2 action at 50 Hz. Everything happens through real contact
(`model.neq == 0`): no welds and no teleports. A System 2 decides **which command is in force**, at 5-20 Hz. It never
outputs joint targets.

The current checkpoint, the modes it supports and its measured success rates are in
`/mnt/win/gameborn_runs/opus55_s1_general/CKPT_READY.md`.

Final checkpoint `/mnt/win/gameborn_runs/opus55_s1_general/finisher/g12p/last.pt` (finisher, CKPT_READY `## FINAL
(finisher)`). Held-out seed 7, n=128 per mode:
- **Supported:**
  - MOVE_FLANK: 0.72, fall 0.05.
  - STRIKE_TARGET: 0.27 (log 0.56, opponent 0.14, pig 0.16). Its falls are 0.11, above the 5% gate; prefer static
    targets.
  - PUSH_PULL_OPEN door: 0.88, every gate passes.
  - HOLD: 0.95.
- **Not distilled:** PICK_AND_PLACE (0; the teacher reaches 0.14 on GRASP_ONLY) and CLIMB_STEP (no teacher).
- The previous checkpoint `scientist/g11/last.pt` (MOVE 0.77, PUSH 0.76, HOLD 0.99, STRIKE 0.02) stays usable with
  `supported=(MOVE_FLANK, PUSH_PULL_OPEN, HOLD)`.

Construct the executor with `supported=(Mode.MOVE_FLANK, Mode.STRIKE_TARGET, Mode.PUSH_PULL_OPEN, Mode.HOLD)`. A command
of any other mode is then replaced by HOLD and reported `failed` with reason `invalid`, so a planner learns to route
around it.

## 1. The loop (exact Python contract)

```python
import dataclasses, math, torch
from gameborn.commands import CommandSpec, Mode, parse_command
from gameborn.general_env import GeneralSystem1Env
from gameborn.s1_executor import System1Executor, FAIL_NAMES

env = GeneralSystem1Env(n=1, device="cuda", history=4, split="heldout", scheduler=None)   # scheduler=None: YOU command
ex = System1Executor(CKPT, device="cpu", n=env.n, env=env,         # CKPT from CKPT_READY.md; CPU is the fast path
                     supported=(Mode.MOVE_FLANK, Mode.STRIKE_TARGET, Mode.PUSH_PULL_OPEN, Mode.HOLD))
obs, info = env.reset(seed=1_000_123)
ex.reset()
ex.set_command(None, CommandSpec.move(target="pig", approach=math.pi, speed=0.8))   # all worlds

for t in range(3000):                         # System 1: 50 Hz (env.dt = 0.02 s)
    a = ex.step(obs)                          # (n, 41) action; the obs carries the env's re-grounded command
    obs, rew, done, info = env.step(a.to(env.dev))
    fb = ex.observe(info, done)               # feedback dict, see section 4
    if t % 5 == 0:                            # System 2: 10 Hz here (any 5-20 Hz is fine)
        ...                                   # read fb, call ex.set_command(mask, spec) when the plan changes
```

* `ex.set_command(mask, spec)`: `mask` is an `(n,)` bool tensor, an index tensor, or `None` for all worlds. `spec` is a
  `CommandSpec` (applied to every masked world) or a list with one `CommandSpec` per masked world. It takes effect on
  the next `ex.step`.
* `parse_command(text, scene=env, world=w) -> list[CommandSpec]` turns language into commands:
  `"pick up the pork and put it in the top slot of the furnace"` gives `[PICK(pork -> furnace_top, FULL)]`;
  `"approach behind the pig fast then kill it"` gives `[MOVE(pig, approach=pi, speed=0.8), STRIKE(pig)]`.
  Issue the list one element at a time and advance on `fb["done"]`.
* Without an env (a real robot or another simulator), build the 230-dim observation frame in the GeneralSystem1Env layout
  (`COMMAND_API.md` section 5) and re-ground the command yourself every step into the 32-dim vector (section 3):
  `a = ex.step(obs_frame, cmd=vec)`. In this case feedback is the model's own estimate (section 4).

## 2. Command vocabulary

| mode | constructor | what System 1 does | done when (physical check, env) | default timeout |
|---|---|---|---|---|
| MOVE_FLANK (0) | `CommandSpec.move(target=None, point=None, rel=None, approach=None, speed=0.45, sign=+1, orbit=0, heading=None, standoff=None, dist=None)` | Walks to an entity, a point or a flank bearing around a (moving) entity. With `sign=-1` it evades or retreats; with `orbit=+-1` it circles. | Pelvis within 0.25 m of p0 (and within 35 deg of the approach bearing if one is given). Evade: distance to `rel` >= `dist`. Circle: swept angle >= `dist`. | 12 s |
| PICK_AND_PLACE (1) | `CommandSpec.pick(src, dst=None, phase=None, hand="auto", release_sword=False)` with `phase` FULL / GRASP_ONLY / PLACE_HELD (`src="held"`) | Approaches the item, grasps it with finger and palm friction, carries it, then inserts and releases it. `hand`: "auto" = the LEFT hand while the right hand holds the sword, else the right hand; "left" / "right" force one. The right hand never opens on the sword unless `release_sword=True` (Phase 4). | FULL / PLACE_HELD: the item rests inside the dst slot volume, untouched, for 0.5 s. GRASP_ONLY: the item is lifted >= 8 cm by hand contact for 1 s. | 25 s |
| STRIKE_TARGET (2) | `CommandSpec.strike(target, arc="horizontal", approach=pi, speed)` | Closes on the target from the commanded bearing and lands a waist-led cut with the held sword. | The env registers a hit (blade contact, tip >= 3 m/s relative to the torso). | 15 s |
| PUSH_PULL_OPEN (3) | `CommandSpec.push(target="door"\|"chest_lid", dist=None)` | Pushes the door open with palm or fist contact and walks through it, or lifts the chest lid. | The hinge angle reaches `dist` (door 1.2 rad, lid 1.48 rad) AND the robot's arm (hand, fist, wrist or forearm, either arm) touched the leaf / lid since the command started, while the leaf was still below `dist` (Phase 4: a mover that swings the door open never credits the robot, not even if the robot brushes the open leaf afterwards). | 15 s |
| CLIMB_STEP (4) | `CommandSpec.climb(target="stair"\|"ladder", sign=+1\|-1)` | Steps up onto the tread (or down from it). The "ladder" is a 3-tread stair-ladder climbed with the feet. | Both feet are on the target surface and the robot is stable for 1 s. | 12 s |
| HOLD (5) | `CommandSpec.hold()` | Stands balanced and keeps whatever is in hand. This is the safe stop. | The robot is upright and slower than 0.15 m/s for 1 s. | 2 s |

Entity names, aliases and parameter semantics are in `docs/COMMAND_API.md` (sections 2-3, Phase-4 changelog at the top).
The `speed` parameter is a request and a CEILING: the teacher caps its walker velocity command at it (Phase 4), the
mock System 2 never re-issues a retreat faster, and `info["base_speed"]` / `info["speed_cmd"]` let you watch it. The
walkers cap the real speed further; the measured speeds per mode are listed in CKPT_READY.md.

## 3. Timing and command semantics

* **Rates.** System 1 runs at 50 Hz (20 ms budget per step). Measured batch-1 latency of one `ex.step` for the final
  checkpoint (`benchmark()` in s1_executor.py), on the shared remote box (load average 19, GPU 1 at 100 % from other
  jobs):
  * CPU, exact top-k MoE dispatch (`moe="auto"` picks it on CPU):
    * 1 thread: p50 5.9 ms / p95 6.7 ms;
    * 4 threads: p50 5.3 ms / p95 6.9 ms;
    * 8 threads: p50 4.8 ms / p95 6.4 ms.
  * CUDA, dense path: p50 17.5 ms / p95 27 ms on the contended GPU. **Its p95 misses the 20 ms budget**, so use the CPU
    for single-robot control. Batched GPU inference is for training and evaluation.

  System 2 can run at any rate from 5 to 20 Hz, or be event-driven. Between System-2 ticks, the last command stays in
  force.
* **Hold and re-grounding.** A command names entities, not coordinates. Every 20 ms step, the env (or your perception
  stack) re-expresses it in the robot's current heading frame: positions, the target velocity and the desired facing.
  A fleeing pig is therefore tracked without re-issuing the command. Re-issue only when the *intent* changes, for example
  to go faster or to come from a different side.
* **Re-issuing an identical command** restarts its timeout and clears done/failed, but leaves the robot's motion
  untouched. Avoid doing this every tick, or the timeout never fires.
* **Switching (safe interrupt).** You may call `set_command` at **any** step: in the middle of a stride, mid-reach, or
  while holding an item. System 1 does not reset; its recurrent state carries across the switch, and it continues from
  its current physical state. It was trained on random mid-command switches (DAgger with the scheduler on). Two
  switches need care:
  * Switching **away from PICK while holding an item** keeps the item only if the new command keeps the hand closed.
    HOLD and MOVE do keep the grip. `PICK(held -> slot, PLACE_HELD)` continues from the held state.
  * Switching to STRIKE needs the sword in the right hand. Check the `flags` bit (obs 228, command index 30); without
    the sword, `cmd_failed` is raised with reason `invalid`.
  * **PICK while the sword is in the right hand (Phase 4).** `hand="auto"` (default) picks with the LEFT hand; the
    encoded command carries it in slot 31 of the PICK row (+1 right, -1 left). `System1Executor` pins the right hand to
    the sword-hold grip for every command while the sword is held (`sword_lock=True`, default), so no command can open
    it. Asking for `hand="right"` while the sword is held fails at once with reason `sword_in_hand` (7). To really use
    the right hand, System 2 must stow it explicitly: re-issue the PICK with `hand="right", release_sword=True` (the
    sword is dropped) -- `scripts/run_chains.py` does exactly this on `sword_in_hand`. If the env flag
    `general_env.PICK_LEFT_WITH_SWORD` is False (left-hand PICK not available), every PICK with the sword in hand fails
    with `sword_in_hand` and the same explicit stow applies.
* **HOLD is the universal safe action.** Use it when the plan is uncertain, the target is gone, or the robot is
  `stable == False`.
* `ex.reset()` is for episode starts only, when the robot is spawned or the env reset the world. `ex.observe(info, done)`
  resets the executor state of the worlds the env reset.

* **PICK timeouts.** The current PICK teacher (and so the student) needs up to ~58 s for one pick. Pass
  `timeout_s=58` on PICK commands, or a `timeout` failure fires at the 25 s default.
* **Anti-copycat input (checkpoint option).** If the checkpoint cfg has `lastact_jq`, the model internally replaces
  the last-action inputs of the waist yaw and right arm with the measured joint pose. It is transparent to callers:
  keep feeding the env-layout observation.

## 4. Feedback (per world, `ex.fb` / return value of `ex.observe`)

| key | type | meaning |
|---|---|---|
| `progress` | float [0,1] | Progress of the current command. In sim it is the env's physical potential (distance, hinge angle, lift height). Without an env it is the model's aux-head estimate. |
| `done` | bool, sticky | The physical success check passed (section 2). It is cleared by the next `set_command`. Without an env, `done` means `p_done > 0.5`. |
| `p_done` | float | The model's own P(done). This is always available, which makes it useful on hardware. |
| `failed` | bool, sticky | The command failed. It is cleared by the next `set_command`. |
| `reason` | long | 0 none, 1 timeout, 2 fell, 3 item_dropped, 4 sword_lost, 5 invalid (entity missing or not held), 6 unstable (model-side, tilt > 35 deg), 7 sword_in_hand (PICK asked for the right hand while it holds the sword). `FAIL_NAMES[code]` gives the name. |
| `stable` | bool | Torso tilt < 20 deg and angular speed < 1.5 rad/s, from the IMU part of the obs. |
| `mode` | long | The mode in force. |

The env's `info` also carries raw telemetry if you want it: `act_rms`, `foot_slip`, `tilt`, `touch_finger_max`,
`touch_palm_max`, `body_contact`, `sword_held`, `cmd_id`, `cmd_steps`, and since Phase 4:

| key | meaning |
|---|---|
| `fell` | The strict termination: `fell_topple \| collision_end` (unchanged rule). Reason `fell` (2) in the feedback. |
| `fell_topple` | A real fall: torso tilt > limit, root too low over the support, collapse, or NaN. |
| `collision_end` | The robot stayed upright but had sustained non-foot body/knee contact with a fixture (>= 0.2 s): the episode ends too (no leaning/sitting cheats), but it is not a topple. Report it separately. |
| `push_touch` | The arm touched the PUSH target's leaf / lid since the command started (required for PUSH done). |
| `leaf_touch` | (n, 2) the same flag for [door leaf, chest lid], whatever the command. |
| `pick_hand` | The resolved PICK hand (0 left, 1 right). |
| `base_speed`, `speed_cmd` | Measured horizontal pelvis speed and the commanded speed (m/s). |

`env.pop_stats()` adds `fall_split:<MODE>` = (topple rate, collision-end rate) next to `<MODE>` = (success, fall).

### Recommended reactions (what the mock replanner in `scripts/eval_general.py` does)
| signal | reaction |
|---|---|
| `done` | Advance to the next command of the plan. |
| `failed`, reason timeout, while chasing a mover | Re-issue the MOVE/STRIKE with `speed` +0.2 (up to 1.0) and `approach=pi` ("it ran away? come from behind, faster"). |
| `failed`, reason item_dropped | Re-issue `pick(item, GRASP_ONLY)`, then `pick("held", slot, PLACE_HELD)`. |
| `failed`, reason invalid | Re-plan, because the precondition is missing (no sword, nothing held, entity absent). |
| `failed`, reason sword_in_hand | PICK with the left hand (`hand="auto"`), or stow explicitly: re-issue with `hand="right", release_sword=True`. |
| `failed`, reason timeout, while RETREATING | Re-issue unchanged (never faster than asked: a faster retreat was the Phase-3 2.4 m/s topple). |
| `failed`, reason fell | The episode is over (the env resets the world). |
| `stable == False` for more than 0.3 s | Issue `hold()` until it is stable again, then resume. |
| `progress` not increasing for 2 s while the target's distance grows | Re-issue with more speed or a different approach. |

## 5. Worked chain example ("hungry: kill the fleeing pig -> pick up the pork -> put it in the furnace top slot")
This is the target chain. With the current checkpoint and the `supported` guard, the MOVE and STRIKE stages run.
PICK comes back as `failed` / `invalid` and the robot holds. Measured (held-out seed 7, guard on, CKPT_READY FINAL): A reaches
kill-the-pig in 0.44 of worlds (teacher 0.50) with 0.44 falls; B retreat 1.00 / door 0.84 with 0.03 falls; C (opponent
slash) completes 0.14 (teacher 0.42) with 0.36 falls. STRIKE on moving targets costs falls: prefer static or slow targets. The same loop runs `scripts/eval_general.py
--chains A,B,C` (class `MockSystem2`).

```python
plan = (parse_command("approach the pig from behind quickly", env)
        + parse_command("kill the pig", env)
        + parse_command("pick up the pork", env)
        + parse_command("put it in the top slot of the furnace", env))
k, retries = 0, 0
ex.set_command(None, plan[0])
for t in range(60 * 50):
    a = ex.step(obs); obs, rew, done, info = env.step(a.to(env.dev)); fb = ex.observe(info, done)
    if done.any(): break                                   # fell (or the episode timed out)
    if t % 5: continue                                     # 10 Hz System 2
    if fb["done"][0]:
        k += 1; retries = 0
        if k == len(plan): break                           # chain complete
        ex.set_command(None, plan[k])
    elif fb["failed"][0] and retries < 2:
        retries += 1
        spec = plan[k]
        if spec.mode in (Mode.MOVE_FLANK, Mode.STRIKE_TARGET):      # the pig ran: from behind, faster
            spec = dataclasses.replace(spec, speed=min(1.0, spec.speed + 0.2), approach=math.pi)
            plan[k] = spec
        ex.set_command(None, spec)
```

## 6. Training a System 2 on top (Phase 4)
* Freeze System 1 (`System1Executor`, no gradients). The System-2 action is a discrete choice of a `CommandSpec`
  template plus its continuous parameters (speed, approach bearing, arc), issued every 50-200 ms or on events.
* Observations for System 2 are scene entities (`env.entity_pos/vel/yaw`), the executor feedback (`progress`, `done`,
  `failed`, `reason`, `stable`), what is held (`env.held_item()`), and whether the sword is held.
* Rewards are the env's physical events (`cmd_done_event` per stage, chain completion) and penalties for falls and time.
  Because System 1 owns balance and contact, System 2 cannot make the robot violate the safety gates. A bad plan can only
  produce failures, which System 2 sees through `failed` and `reason`.
* For a vectorised rollout, `n` worlds use the same executor. Masks let each world switch independently.
