# Game link v2: implementation and validation

Validated on the rig on 2026-11-25 (America/Los_Angeles). The integration is implemented, but the full acceptance
test is **not passing**: the supplied parkour checkpoint falls at the first slab step. Work stopped at the user's
policy-failure condition after checking observation parity; neither the course nor the acceptance script was changed.

## Implementation

- `gameborn/server.py`: protocol 2, optional positional walking checkpoint, `--parkour`, `--arena`, `goto`, `follow`,
  `fight`, `hurt`, `stop`, entity snapshots, health/death and sword-hit replies. All wire units and operations are
  documented in its module docstring. Default port is 25690.
- `gameborn/live.py`: one CPU MuJoCo state shared by the controllers; alternating two/three 20 ms control steps per
  50 ms game tick; moving collision patch; route invalidation on block changes and periodic deviation checks;
  goal stopping; health and root-velocity knockback.
- `gameborn/navigation.py`: `Reach(..., G1).plan(start, goal)` over cached blocks, then a `LiveRouteRunner` subclass
  of `RouteRunner`. Tall steps use the same drop label as `build_route_terrain`. `RouteRunner.step`, its policy
  runner, `route_obs`, `tokens_from_route`, `SketchTracker`, `sketch_obs`, and grip handling supply observations and
  actions. Replanning preserves actor history and physics. Recentering translates routes, contacts, grip anchors
  and previous blade positions. Follow targets become new goto goals once per second.
- `gameborn/combat.py`: calls `ArenaEnv._extra_obs` directly, including the approach spot 0.75 m short of the target,
  right-hand chest token gated by half charge, and zero hands observations. Blade geometry, sampled hitbox distance,
  body-relative blade speed, the 12-step deliberate-swing history, charge gate and damage formula match ArenaEnv.
  Entity hitbox dimensions are converted from blocks to metres. Knockback replies are Minecraft blocks/second.
- `plugin/src/main/java/dev/gameborn/GamebornPlugin.java`: v2 commands, target selection through
  `Bukkit.selectEntities`, entity snapshots, attributed damage, velocity impulses, sound/particles, and a pelvis-following
  Interaction hitbox. `PrePlayerAttackEntityEvent` sends player attack damage times attack charge through the same
  hurt path as the debug command. Dead robots remove their displays, hitbox and chunk ticket, with smoke and chat.
  See [Paper's Interaction attack event discussion](https://github.com/PaperMC/Paper/issues/8980) and
  [DamageSource.Builder](https://jd.papermc.io/paper/26.1.2/org/bukkit/damage/DamageSource.Builder.html).
- Plugin `config.yml`, `plugin.yml`, and `build.gradle`: flat `sim-host`/`sim-port` settings, command help, version 0.2.0.
- `.gitignore`: excludes checkpoint copies and rig build output.
- `tests/test_server.py`: adds protocol, pending orders, replanning, follow, mode switching, death, timing, observation
  parity, frame translation, malformed orders, and all sword-hit gates.
- `scripts/check_game_link_policy.py`: independent trained-policy RouteRunner comparison on the acceptance course.

Training files `routes.py`, `sketch.py`, `arena.py`, `env.py`, and `runner.py` are unchanged.

## Rig setup

All builds and execution used `~/gb-link`, `CUDA_VISIBLE_DEVICES=` and CPU affinity `48-63`. The original checkouts
were not edited. Assets are symlinked from `~/gameborn/assets`; Python uses the existing virtual environment without
installing packages. Java 25 and Gradle 9.2.1 compiled the plugin offline successfully.

Checkpoint copies at the start of the task:

- `~/gameborn/runs/x28_hands/model_4951.pt` -> `ckpt/parkour.pt`
- `~/gameborn/runs/x20_arena/model_6764.pt` -> `ckpt/arena.pt`

Both are MLP policies with history 8 and route, sketch and hands observations.

The fresh test server needed its cached `mojang_26.1.2.jar` copied from the existing server cache because DNS was
unavailable. The course chunks were force-loaded so vanilla `/fill` could operate before a robot/player loaded them:
`forceload add -16 -16 48 16` and `forceload add 176 -32 224 32`. Time was set to midnight to exclude sunlight damage
from the zombie health measurement. No course blocks or acceptance conditions were changed outside the test.

## Final acceptance output

Command (with CPU affinity applied to the test process as well as its children):

```sh
CUDA_VISIBLE_DEVICES= PYTHONPATH=. taskset -c 48-63 ~/gameborn/.venv/bin/python scripts/test_game_link.py \
    --parkour ckpt/parkour.pt --arena ckpt/arena.pt --jar plugin/build/libs/gameborn.jar
```

Complete stdout; exit status **1**:

```text
FAIL parkour: robot 1 last at (9.29, 179.7, 0.57, True), goal (25.5, 180, 0.5)
PASS fight: zombie health 14.096
PASS hurt: shoved 0.57 blocks away from the hit
PASS console: 0 plugin stack-trace line(s)
```

The simulation log recorded `robot 2 sword hit 1055b337-c9b1-4cbf-a1b9-602aa3fa5dbb: 6.000 damage`.
This was an actual returned sword hit; the zombie's armor accounts for health 14.096 rather than 14.0.

## Policy failure evidence

`scripts/check_game_link_policy.py --parkour ckpt/parkour.pt` recreates the exact stone/slab/stone/drop course and
the four-second idle before goto. It runs an independent unmodified `RouteRunner` alongside the live controller,
comparing the entire observation history at every control step, including patch recentring.

```text
after idle: (0.9630915602487828, 180.01306215973162, 0.5157071867055869)
route: 25 moves, kinds=[0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], sketch tokens=3
t=0.05s pos=(0.967, 180.012, 0.511) wp=1/25 fallen=False goal=False
t=3.05s pos=(8.002, 179.989, 0.471) wp=8/25 fallen=True goal=False
RouteRunner parity: 152 control steps, maximum full-history observation error=0
policy reached acceptance goal: False
```

The parkour policy reaches the first slab and falls with exactly the same observations as RouteRunner. The real
Paper run then settles at the failed position shown above. No training, checkpoint, speed or course changes were
made to force a pass.

## Unit tests and limits

```text
........................................................................ [ 97%]
..                                                                       [100%]
74 passed in 9.36s
```

The Paper acceptance covers selector targeting, actual returned sword damage, debug hurt, drawing and console
errors. A human player's actual melee attack against the Interaction entity was not exercised in this headless
run; that handler compiled against the installed Paper API and uses the same tested hurt message path.

Planning is limited to a 128 x 64 x 128 block window and known cached terrain; impossible or out-of-window goals
report `navigation_error`. Climbing/hand routes are wired but not validated by this acceptance course. The required
parkour pass remains blocked on the supplied checkpoint's demonstrated failure.

Rig logs: `/tmp/gb-link-acceptance.txt`, `/tmp/gb-link-tests.txt`, `/tmp/gb-link-parity.txt`, `/tmp/gb_link_sim.log`,
and `~/gb-link-server/test_console.log`.
