# G1 meshes on a vanilla client

Put the existing G1 pack at `plugins/gameborn/g1-meshes.zip` before starting Paper.
Both `scripts/play_server.sh` and `scripts/film_game.py` copy it from
`~/gb-assets/g1-meshes.zip`. The plugin serves the bytes it hashed at
`http://<meshes.http.public-host>:<meshes.http.port>/<sha1>.zip`; defaults are
`<your-server-ip>` and `25594`. The pack is optional. Missing/invalid packs, mismatched
body names, declined downloads and failed reloads leave the box robot visible.

The joining player gets a short resource-pack prompt. Only `SUCCESSFULLY_LOADED`
enables meshes in automatic mode. `/gb view blocks|meshes|auto` changes that player's
view until disconnect. `meshes` explicitly forces meshes even without a loaded
client pack, just as in mujocraft (the client then draws missing-model placeholders).
An absent server pack always falls back to blocks. Operators can append a player
name for console use, e.g. `gb view blocks GbCam`. `both` is an additional geometry
inspection mode that overlays the two representations.

Each body uses one ItemDisplay with `mujocraft:g1/<body>/<variant>` as its item model.
The namespace remains `mujocraft` because this is the already-built pack. The six
lighting variants and their directions come from `mujocraft-index.json`, format 3.
`MeshVariant` retains the reference's 0.62 full-brightness threshold and 0.05
hysteresis margin. Mesh entities exist only while a player in that world wants them;
boxes remain available, with visibility controlled separately for each player.

## Frames and size

Body positions arrive in blocks and Minecraft axes and are used unchanged.
The body quaternion arrives as MuJoCo `(w,x,y,z)`, in east/north/up axes. Both box
and mesh displays use the normalized JOML quaternion `(x,z,-y,w)`. This conjugates
the rotation by the proper rotation `C: (x,y,z) -> (x,z,-y)` (determinant +1).
The pack's local vertices are already in that converted body frame, in metres.
Display scale is `1 / welcome.block_metres`, currently `1.3655605` blocks/metre.
There is no position offset or extra rotation in the mesh display transformation.

The 26.1.2 item renderer applies `Ry(180) * T(-0.5)` before each item's model
transformation. **The pack's layer matrices already cancel both operations.**
Adding another 180-degree turn in the plugin would rotate each link incorrectly.
The model index's `size_m` is not used to infer scale: gameborn explicitly sends
the scale, and its boxes are collision bounding boxes, unlike mujocraft's visual
box descriptors. The skin and collision boxes have different contours.

`scripts/check_mesh_frames.py` verifies the actual zip without rebuilding it:

- All 30 bodies match `~/mujocraft/assets/robots/g1/g1_rl_mjlab.xml` at the standing
  pose and eight randomized articulated/root orientations: maximum position and
  rotation-matrix differences **0**.
- Quaternion conversion agrees with `C R C^T` within `1.12e-16`.
- Actual masked triangle vertices are reconstructed from every item's layer
  matrices, including the client's centering and half-turn. Bounds agree with
  gameborn's visual geoms within **9.6 mm**, across all 30 links and six variants; variant bounds
  differ by at most **6.2 mm**. The source models' visual bounds also agree.
- Negative controls reject 19 links left in MuJoCo axes and 18 links with an extra
  half-turn. Standing mesh soles are **1.7 and 2.0 mm** below the collision floor.

## Rig verification (2026-11-25)

Build and Java checks (index validation/hash, HTTP GET/HEAD/404, player fallback,
lighting selection/hysteresis) passed offline with JDK 25 and Gradle 9.2.1.
Python: `78 passed in 10.12s`. The existing server test's expected empty tick reply
was updated to include the already-supported `moves: []` field.

The requested spar command completed using `x29_hands/model_4900.pt` (newest when
copied) and `x20_arena/model_6764.pt`. Output: `out/vids_mesh/game_spar.mp4`.
`out/vids_mesh/paper.log` records:

```text
[23:52:35 INFO]: [gameborn] G1 mesh pack: 30 links, sha1 9aeeeaa299a59fa84d138d594d113714bdacb7f5, http://127.0.0.1:25594/9aeeeaa299a59fa84d138d594d113714bdacb7f5.zip
[23:52:47 INFO]: [gameborn] mesh pack GbCam: SUCCESSFULLY_LOADED
```

The filming default is vanilla `26.1.2` under Xvfb/llvmpipe, on CPUs 48–63 with
CUDA disabled. Its own launcher metadata is in `~/gb-cam/main`; cached binaries
are reused read-only. `~/gb-cam/mc/servers.dat` contains the exact join address
and `acceptTextures: 1b`. Filming waits for the pack's successful load before recording.
It refuses protected play ports and occupied ports/displays before starting.

Run `--scenes mesh_check --out out/mesh_check` with the same checkpoints/jar to
reproduce the geometry evidence. A local protocol proxy stops forwarding physics
ticks and replays one saved response while `/gb view` changes representations.
`tests/test_film_support.py` checks that no physics ticks reach the simulation while
frozen. Both camera angles show exactly the body poses in `out/mesh_check/pose.json`:

- `out/mesh_check/front_meshes.png`, `front_blocks.png`, `front_both.png`
- `out/mesh_check/rear_meshes.png`, `rear_blocks.png`, `rear_both.png`
- `out/mesh_check/frame_report.json` and `frame_check.log`: numerical geometry evidence
- `out/vids_mesh/spar_frame.png`: frame extracted from the moving sparring video

The front/rear PNGs and overlays were visually inspected: matching body origins,
limb sides and facing, with the feet on the floor. The opaque collision boxes cover
much of the skin in `both` mode, as expected. Generated packs/checkpoints/media stay
out of Git. No live play-server process or protected port was changed.

## Changed files

- Plugin: `GamebornPlugin.java`, `MeshPack.java`, `MeshVariant.java`, `MeshIds.java`,
  `PackServer.java`, `MeshOffer.java`, `ViewTracker.java` under
  `plugin/src/main/java/dev/gameborn/`; `plugin/src/main/resources/config.yml` and
  `plugin.yml` for HTTP defaults and command help.
- Java verification: `plugin/build.gradle` and
  `plugin/src/meshChecks/java/dev/gameborn/MeshChecks.java`.
- Launch/capture: `scripts/play_server.sh`, `scripts/film_game.py`,
  `scripts/film_support.py` (NBT server preference, private launcher metadata,
  frozen-pose proxy), and `scripts/check_mesh_frames.py`.
- Python verification: `tests/test_film_support.py`, `tests/test_server.py`.
- This report: `docs/MESHES.md`.
