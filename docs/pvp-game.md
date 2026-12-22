# Player cues and habit-driven sparring in the game link

Validated in `~/gb-pvp` on 2026-11-26, branch `pvp-game`, based on `origin/main`.
All execution used `CUDA_VISIBLE_DEVICES=` and CPU affinity `40-55`. Python was
`~/gameborn/.venv/bin/python` with `PYTHONPATH=.`; the existing `assets` symlink was used.
The protected checkouts, training jobs and tmux sessions were not modified or controlled.
The temporary Paper server, world, logs and test checkpoint live only in this checkout.

## Files changed

- `gameborn/server.py`: protocol **3** and wire documentation; collision-ground lookup and real entity cues;
  one CPU `pvp.Players` instance per spar partner; optional validated habit, aim, jump, weapon, shield,
  swing damage and sprint knockback; shield filtering for incoming robot hits; spar state cleanup.
- `plugin/src/main/java/dev/gameborn/GamebornPlugin.java`: v3 handshake; entity `yaw`, `on_ground`,
  `item`, `blocking`, `sprinting`; explicit JSON null serialization for an empty main hand;
  apply partner position/yaw, sword or axe, active off-hand shield, and swing animation;
  optional habit argument on `/gb spar`.
- `plugin/src/main/resources/plugin.yml`: `/gb spar <id> <entity|off> [skill] [habit]` help.
- `scripts/film_game.py`: mannequin opponents with husk fallback; spar rounds select crit, axe and shield.
- `scripts/film_support.py`: summon-and-check helper and optional protocol observation callback on `PoseProxy`.
- `scripts/test_game_link.py`: RCON coverage of v3, empty hands, all six habits, applied height/yaw,
  axe equipment and shield raise/lower; `--pvp-only`; isolated logs, ports and cached server bootstrap.
- `tests/test_server.py`: ground/collision and yaw cues, flags, every habit, pre-crit/pre-axe cues,
  direct `Players.cues` parity, coordinate conversion, aim misses, shield blocking and protocol socket round-trip.
- `tests/test_film_support.py`: mannequin preference and unsupported-server husk fallback.
- `docs/pvp-game.md`: this report.

## Behavior and conventions

The four policy inputs are `[height_m, cos_aim_error, axe, blocking]`. Height uses the highest cached
collision surface beneath the entity's footprint, including partial blocks, within 16 blocks below its feet;
unknown ground gives zero. Heights are nonnegative and scaled by `BLOCK_METRES`. Entity yaw is Minecraft
degrees: 0 south, 90 west. Aim is horizontal. Missing yaw gives zero aim. `on_ground` and `sprinting`
are reported as telemetry; the four policy cues use position, collision ground, yaw, item and blocking.

Spar habits are `plain`, `crit`, `axe`, `sprint`, `strafe`, `shield`. Omitting `habit` uses `Players.reset`'s
random distribution. `Players.step` runs once per 50 ms game tick with the existing movement smoothing,
reach/speed/skill settings; planar state uses training's east/north axes. Ground height is kept separate
from the jump arc. Cues are exactly `Players.cues` after the movement, as in training. Swings include misses;
only aimed hits damage/shove the robot. Shields block frontal hits after training's raise delay.

On a heavy swing, `Players` immediately resets to sword for the next charge. The policy sees that exact
post-step cue; the visual move retains the axe for the heavy swing's single tick, then shows the sword.
A raised visual shield uses `startUsingItem(OFF_HAND)` and is removed when lowered.

Example:

```text
/gb spar 1 @e[tag=gbtarget,limit=1] 0.5 axe
```

## Jar build

`plugin/` has `build.gradle` but no wrapper. Used the existing cached Gradle 9.2.1 executable,
JDK 25 and Gradle home; no dependencies were downloaded:

```sh
CUDA_VISIBLE_DEVICES= JAVA_HOME=$HOME/opt/jdk25 GRADLE_USER_HOME=$HOME/opt/gradle-home \
  taskset -c 40-55 \
  $HOME/opt/gradle-home/wrapper/dists/gradle-9.2.1-bin/2t0n5ozlw9xmuyvbp7dnzaxug/gradle-9.2.1/bin/gradle \
  --offline --no-daemon -p plugin build
```

```text
Mesh checks passed: pack validation/hash, HTTP GET/HEAD/404, per-player fallback, lighting variants.
Sword checks passed: grip, tip and blade plane after the client half-turn.
BUILD SUCCESSFUL in 3s
5 actionable tasks: 3 executed, 2 up-to-date
```

Only the existing/deprecated API compile note remains. Rebuilt artifact:
`plugin/build/libs/gameborn.jar` (ignored build output, not committed).

SHA-256: `66fd962a702a1f01e470fb0c66a2359863c20911339f3ea77b6f54a583bacf01`.

## Python tests

```sh
CUDA_VISIBLE_DEVICES= PYTHONPATH=. taskset -c 40-55 \
  ~/gameborn/.venv/bin/python -m pytest -q tests
```

```text
........................................................................ [ 67%]
..................................                                       [100%]
106 passed in 11.91s
```

Syntax compilation also passed for the server and all three changed scripts.

## Isolated Paper / RCON verification

Paper `26.1.2-74` was copied with its cached libraries/server jar from `~/gameborn-dev/out/server`
into `out/pvp-server`. It accepted `summon minecraft:mannequin`; the console reported
`Summoned new Mannequin`, and subsequent telemetry contained that entity's UUID and equipment.
No client, GPU, download or shared running server was needed. Paper's background version/authentication
lookups produced DNS errors on the offline rig; the server started and the gameborn plugin had no exceptions.

The test used a local 16-unit MLP actor with seed 17, history 3, route/sketch/hands observations, built
with the same setup as the unit-test fixture. `ckpt/pvp-link-test.pt` is an untrained test fixture, not a
combat-quality checkpoint. The longer axe round uses skill 0.5 because an expert may finish a short round
with sword hits before its probabilistic axe swap. The test still requires an actual axe in the game entity.

```sh
CUDA_VISIBLE_DEVICES= PYTHONPATH=. taskset -c 40-55 \
  ~/gameborn/.venv/bin/python scripts/test_game_link.py --pvp-only \
  --arena ckpt/pvp-link-test.pt --server-dir "$PWD/out/pvp-server" \
  --jar plugin/build/libs/gameborn.jar --port 25721 --rcon-port 35721 \
  --sim-port 25695 --mesh-http-port 25596 --cores 40-55
```

Exit status **0**:

```text
PASS protocol: welcome version 3
PASS fight-telemetry: minecraft:mannequin; yaw, grounded, null hand, nonplayer flags; 11 snapshots
PASS spar-plain: minecraft:mannequin; 53 moves, 52 applied; [gameborn] robot 2 spar

PASS spar-crit: minecraft:mannequin; 46 moves, 45 applied; [gameborn] robot 3 spar

PASS spar-axe: minecraft:mannequin; 95 moves, 94 applied; [gameborn] robot 4 spar

PASS spar-sprint: minecraft:mannequin; 60 moves, 59 applied; [gameborn] robot 5 spar

PASS spar-strafe: minecraft:mannequin; 58 moves, 57 applied; [gameborn] robot 6 spar

PASS spar-shield: minecraft:mannequin; 53 moves, 52 applied; [gameborn] robot 7 spar

PASS console: 0 plugin stack-trace line(s)
```

The RCON test caught Gson dropping explicit null fields; enabling `serializeNulls()` fixed empty-hand
telemetry and the final run verified `item: null`. It also checked next-tick entity positions/yaws against
server moves, observed the axe and airborne crit partner on the game side, and read shield equipment up/down.
Its own Paper/simulation/proxy processes were stopped after the test.

Local evidence: `out/pvp-pytest.txt`, `out/pvp-gradle.txt`, `out/pvp-rcon.txt`,
`out/pvp-server/{test_console.log,sim_console.log,pvp-*.json}`.

## Validation limits

No human player joined, so actual player sprint/block transitions and the client-rendered animations were
not visually exercised. The plugin compiles against the cached Paper API and reads players through
`HumanEntity.isBlocking()` / `Player.isSprinting()`. Mannequin telemetry and all partner equipment/movement
were exercised over RCON. Film selection was updated; no new video was recorded. The old trained-policy
parkour/fight acceptance mode was not rerun; `--pvp-only` validates this change's game link mechanics.
Spar movement remains kinematic, with training's jump arc rather than full Minecraft navigation/collision physics.
