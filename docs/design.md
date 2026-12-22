# gameborn: systems 1 and 2, the environments that train them, and where the loops go

Status as of Nov 25 2026. Numbers are from runs in `runs/` on the rig; each claim names the run.

## The split

| | System 2 (skill) | System 1 (motion) |
|---|---|---|
| Question | What should the body do next, in outline? | How do the joints make that happen without falling? |
| Rate | 5-10 Hz (re-plans as the world changes) | 50 Hz |
| Sees | The world as tokens (block columns, holds, items, opponents), the goal, what the body can do | Its own body, the ground around it (height scan), the next few sketch tokens, its grip state |
| Says | A motion sketch | 29 joint targets and 2 grip commands |
| Model | Looped transformer over world tokens (`plannet.py`) | MLP today; a token model with memory next |

A third level (goals, crafting, talking to players) sits above system 2 and is out of scope until 1 and 2 work.

## The interface: the motion sketch (`sketch.py`)

System 2 tells system 1 two things:

- **A route**: the next places to stand, with the kind of move that reaches each (walk, drop, jump, hang).
- **Key contacts**: tokens `(limb, kind, where, when)`. Limbs are body, feet, left hand and right hand. Kinds are pass, takeoff, land, grab, release, press, strike and place.

Walking needs no tokens. Tokens mark the moments that decide a task: where to leave the ground, where to land, which bar each hand takes next, the button, the opponent's chest, the cell a block goes into. Every skill is the same interface with different tokens, so adding a skill means adding a token generator and a scoring rule, not a new network.

| Skill | Tokens | Environment | Built |
|---|---|---|---|
| Parkour: steps, drops, gaps | takeoff, land | `RouteEnv` / `SketchEnv`, mined and generated terrain | yes |
| Button in mid-air | press | `button` family | yes |
| Monkey bars, hanging | grab, release | `bars` family, grip model | yes |
| Climbing a wall | grab, release, land | `mantle` family | yes |
| Bridging | place | `bridge` family, placed blocks | yes |
| Mining | strike (block face) | `mine` family, breakable blocks | yes |
| Fighting | strike (moving target) | `ArenaEnv` | yes, scripted system 2 |
| Neo (jump around a wall corner) | takeoff, land, arc clearance | `neo` family (planner-checked diagonal jump) | yes, not yet trained |
| Items: tools, using and switching | strike, place, plus item state | not yet | |

## How the environments are designed

These are the principles that have each been bought with a failed run.

1. **One physics, two simulators, shared code.** The training sim (MuJoCo Warp, 4,096 robots) and the game's sim (CPU MuJoCo, one robot) build the robot from one function and run the same observation, sketch, grip and placement code. Every result is re-tested in the game's sim (`eval_routes_cpu.py`, `plan_and_run_cpu.py`).
2. **Ground the world in the real game.** Tasks are cut from real Minecraft world saves (`mine_patches.py`) and built from real block states with their real collision boxes. Scaffolding that isn't a Minecraft shape (half-width gaps, thin bars) is labelled as such and never counted as the final test.
3. **Every task is a ladder.** Each family has rungs from trivial to the body's limit, and a robot moves up a rung on success and down on failure, per family (one curriculum column each, so being stuck on one skill doesn't block practice on another). Real terrain jumps straight from walking to a 73 cm drop, and the run without rungs between them collapsed (x1).
4. **The planner decides what is possible.** A reachability planner (`reach.py`) checks every generated task is solvable for the body, labels its difficulty and writes its route. About 30% of hand-written parkour courses turned out to be impossible.
5. **Start in the middle of the skill.** A skill reached only at the end of a walk gets one attempt per episode. Episodes therefore also start at a jump's take-off edge already moving, or hanging from a bar mid-traverse (`_start_at_jump`, `_start_hanging`).
6. **Success means doing the task, not arriving.** A button course walked past, or monkey bars walked under, is a failure (`_task_ok`: every hand token made).
7. **A stall is a failure.** Without this, standing in front of a gap collecting posture reward beats trying and falling (x8).
8. **Watch for curriculum deadlocks.** A skill that is only practised on rungs a robot reaches by being good at
   the skill is never practised. The bars ladder's bottom rung needed grabbing, but hanging starts were given only
   on rungs with a pit, so the grip outputs never moved from 0 (x18). Starting states must cover every rung.
9. **Give a new action a prior, not a coin flip.** The grip actions started at "undecided" and flickered open; a
   closed-by-default bias (a closed hand only catches at a hold) got the first grabs within minutes (x20).
10. **Bound everything a blown-up world can produce.** Once grips were closed by default, hands clamped to holds
    while the body was thrown elsewhere, and worlds exploded with returns around -3e13 that swamped every update
    (x20). The fixes: grips tear off past 15 cm, a softer constraint, impossible speeds end the episode, and the
    per-step reward is clipped.
11. **Model the body honestly where it decides the outcome.** The G1's 25 Nm arms, a grip that is a solver constraint which slips above a force limit (600 N, an assumption: the robot weighs 327 N and a one-handed swing pulls past 400 N), knockback in m/s. Bars collide with the body but not the hands, because a rubber hand resting on a bar held the robot up without gripping.
12. **No tile's edge may be the world's edge.** The real-walking column sat on the map's border, so overshooting
    its last waypoint was a fall into nothing; a four-block margin continuing the map's edges fixed it.
13. **A default action must not undo the task.** Hands closed by default re-caught the bar they had just let go
    of, so no release ever counted; a hand now catches only the hold its grab token names.
14. **Make the opponent's difficulty a rate, not a per-tick chance.** A fixed swing chance per 20 ms tick made
    every opponent hit at every cooldown, and the robot lost every fight in 2.7 s whatever the curriculum said.
15. **Put targets where the body can reach them and ladder the tolerance.** Strike points at the middle of a
    block face sat 0.27-0.34 m from the closest a standing hand got; moving them up the face and starting the
    strike radius at 0.35 m took mining from 0 to 14 of 64 before any training. Grabs (12 cm to 6 cm) and presses
    (25 cm to 12 cm) have the same kind of ladder.
16. **A state written from outside is stale until the physics runs.** A hanging start writes the robot's pose, but
    the palm positions the grip reads are the last episode's until the next physics step. The tear check read
    them and tore every hanging start off on its first tick, from x20 to x25; the few grabs counted were falling
    robots re-catching the bar. Grips set from outside now get two ticks of grace.
17. **If the body can skip a contact, the route must not.** A block to break, a gap to bridge and a bar to take stop
    the body by themselves; a button beside the course does not, and no policy ever pressed one from a tile's start
    (0 of 64, x22-x26). The route now waits at the waypoint beside a button until it is pressed (at the landing for
    a press in mid-air, so a missed press fails rather than being made from standing). Courses finished went from 2%
    to 55% in training (x27). This is system 2's job: the sketch says "press, then go on", not "press if you can".
18. **Count what was not done.** Token statistics counted made and skipped tokens; a route held at a button never
    skips, so presses read 100% while courses read 2%. The token an episode ends on now counts as missed.
19. **Check what the body can reach before training it.** A random search over arm and waist poses while hanging by
    one hand reaches a bar 0.25 m on, not 0.35 m or more (14-22 cm short); bars beyond that need a swing. The bars
    ladder starts at 0.25 m with three bars, and hanging starts reach as late as the second-to-last bar.

## How the rewards are designed

- **One base for every skill.** The mjlab locomotion terms (velocity and heading tracking, posture, smoothness, foot clearance and slip) plus a fall penalty.
- **Move-aware.** On a drop, jump or hang the terms that punish leaving the ground are switched off (vertical speed, walking posture, swing height), and a hard landing (stopped faster than 3 g) is charged. While a hand holds on, posture counts the legs only.
- **Sparse pay for the contacts that matter**, plus shaping toward a hand's target that pays only for reaching
  beyond what the body's own movement brings (shaping on the raw distance paid for walking past a button).
- **A reach prior:** an inverse-kinematics table of arm poses that put a palm on a point (`armprior.py`). The
  active hand's arm is paid for being near the pose that reaches its target, a dense signal that exploration alone
  never finds. Presses went from 2% to 33% of tokens in 20 minutes with it (x18).
- **Outcome pay** for waypoints, the goal, jumps landed, hits dealt and wins, and a charge for hits taken.
- **Fine-tuning without forgetting.** A critic-only warm-up, an anchor to the previous policy's actions on plain walking moves, and a learning-rate cap. Without these, three runs in a row destroyed the walk (x1-x3); with them, routes finished went from 164 to 357 of 640 (x4).

## Data

- **Mined:** 1,500 real-world patches with planner-labelled tasks, at 24×24, 48×48 and 64×64 blocks.
- **Generated:** terraces, trenches, gaps (full and half width), buttons, bars, walls and bridges, eight rungs each.
- **Planner supervision:** 11,880 problems with random bodies (`make_plan_data.py`); move tables restricted at random so the planner stays reliable when handed only easy moves.
- **Next:** a generative model over mined and generated patches, conditioned on difficulty, to produce tasks at the edge of what the policy can do. It is only worth building once the procedural ladders run out.

## Where the loops go, and what has been measured

**System 2 is where looping pays.** A planner's passes are its planning depth: one pass spreads "I know the way" one move outward over the world's tokens.

- **Depth chosen at run time.** On never-seen 64×64 patches the same looped planner solves 0.4% of 65+-move routes at 16 passes, 18% at 32 and 56% at 64 (p5). The fine-tuned planner reaches 73% at 128 passes (p7).
- **Parameter efficiency.** It has 478k parameters; a stack of 8 separate cores with 2.34M is about as good on short routes and worse on long ones (p5_stack4).
- **Not compute efficiency.** At equal block applications the stack is ahead on middle-length routes. Looping wins on parameters and run-time depth, not per FLOP.
- **What made deep looping work:**
  - train at deep pass counts with only the last 6 passes carrying gradients
  - normalise the loop state every pass
  - a local, size-independent attention, so a model trained on 24×24 works on 64×64
  - pointer outputs, so nothing depends on route length
  - a "known" flag that says when to stop
- **What didn't:** asking the looped core to do fine cost arithmetic (the easiest-route target, p6). Spreading a wave of reachability works; finer choices are made by handing it a restricted move table and widening it.

**System 1: looping has not paid so far.** On walking, a looped controller tied an MLP (3 seeds). For memory, a recurrent network beat the looped controller clearly: 3 falls against 34 when the ground is seen only in glimpses. The plan is a token model over body and sketch tokens with a recurrent memory, and a loop only where a decision takes thinking (the moment of take-off, choosing a hold), measured against the same model without the loop.

**Environments that let loops matter** need problems whose depth varies:
- routes of 5 to 150 moves
- holds to plan in sequence
- an opponent to read several moves ahead

and a reward for finishing fast, so extra passes are spent only where they change the outcome. A planner that thinks for 128 passes on a 5-move route is wasting time a real robot doesn't have.

## Results, Nov 25 (tests from each tile's start, 64 tasks per family)

| Family | x22 start | x23 (75 min) | Note |
|---|---|---|---|
| bridge (place blocks) | 20 | 37-38 | first skill learned from scratch; rungs 0-4 nearly perfect |
| half-width gaps | 60-62 | 61-63 | |
| real terrain, walking | 47-55 | 47-48 | |
| terraces | 52-59 | 48-54 | |
| walls (mantle) | 13-14 | 15-16 | bottom two rungs only |
| buttons in mid-air | 2 | 0 | ~40% of presses made, never all of a course |
| bars, mining, full gaps | 0 | 0-5 | fixes above went into x24 |

Arena (x19, 40 min from x23, wins over 256 fights against a fixed opponent):

| Opponent skill | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| before | 58% | 53% | 21% | 0% | 0% |
| after | 77% | 91% | 84% | 71% | 0% |

A scripted arm test (reach-prior pose held while hanging) gets the free palm only to 0.31-0.47 m of the next bar:
whether a G1 with 25 Nm shoulders can traverse monkey bars at all is not yet shown. Bars are spaced from 0.30 m now.

## Plan (from Nov 25): A, then B, then C, then D

The goal is one generalist that is superhuman at Minecraft. The order of work:
**A** robust, very good environments, sims and rewards (a few days); **B** the architecture, until we know how to
make looping work; **C** rework A around B; **D** training data and transfer.

Phase A is done when every item below holds:

1. **Honest.** `scripts/audit_envs.py` raises no flags on any family: a policy that does not do the skill
   (standing, flailing, the trained policy with its arms locked) never succeeds and never earns reward as fast as
   one that tries. Run after every change to a family, reward or scoring rule.
2. **Broad.** Families for the skills a Minecraft generalist needs, each a planner- or search-verified ladder from
   trivial to past human:
   - parkour: steps, drops, gaps, neo, ladders, ledges, sprint jumps, slippery and slow blocks, water
   - PvP: sword timing and crits, knockback, shields, bows, several opponents; vanilla and robot-bodied
   - building: bridging, pillaring up, walls and stairs
   - items: choosing and switching tools, using items (doors, levers, eating, bows)
   - survival: health and hunger, mobs, falls, lava, night
3. **Measured against people.** Each family has a human yardstick (time, success rate, wins) its top rung exceeds.
4. **Robust.** Randomised body and contact parameters, latency and pushes; every family passes in the game's sim.
5. **Ready for phase B.** Every environment exposes ground truth per tick: heights and blocks around the robot,
   including out of view; hidden state (the opponent's cooldown, its next swing); the robot's own near future. And
   there are tasks that need memory (ground seen only in glimpses, things behind the robot) and prediction
   (timing an opponent).
6. **Fast enough** for phase B's sweeps.

Status (Nov 25 night):
- Honest: the audit is clean except bridging, where the reference policy predates the deliberate-place rule. Fixed by
  it: placing needs the hand to open in reach; a strike is the hand's own swing (25 cm relative to the body within
  0.24 s, toward the target, faster than the body moves), so walking into a block or flicking the wrist no longer
  counts, in mining and with the sword.
- Broad: critical hits (vanilla x1.5 for a full-charge hit while falling) for both sides of the arena; opponents with a
  vanilla player's body or the robot's. Not yet: items and tools, shields, bows, ladders, ledges, pillaring,
  survival. Items need an item channel in the sketch (a token is 16 numbers with none spare), so they wait for phase
  B's token design.
- Measured against people: route time against a player sprinting the same route (eval_routes); PvP's opponent skill
  dial (1.0 swings at every charge, strafes and crits).
- Robust: per-world ground friction (0.5-1.25x) and motor strength (0.85-1.15x) per episode (`--randomize`); pushes,
  payloads, scan noise and glimpses existed already. Not yet: latency, mass.
- Ready for phase B: `env.truth()` gives an 8 m heading-up height map around the robot (beyond its scan, with placed
  blocks), its state and hidden conditions, and the opponent's position, velocity, swing charge, health and swings.
- In the game: `python -m gameborn.server --parkour ... --arena ...` with `/gb goto`, `/gb fight`, hits both ways
  (game link v2, `scripts/test_game_link.py`), and `scripts/film_game.py` films it with a real client.

## Open problems, in order

1. **Full-width jumps:** zero on every run so far. Jump starts and half-width rungs are the current attack (x15).
2. **Hands:** placing is learned; presses half-learned; bar traversal unproven for this body (see above); mining fixed at the target, retraining in x24.
2b. **Expert opponents:** 0% at skill 1.0. The opponent has a vanilla player's reach (3 blocks, 2.2 m at the G1's
    scale) and sprint (4.1 m/s); the robot's blade reaches about 1.5 m and it walks at 1.2 m/s, so spacing (staying
    out of reach while the opponent is charged) is impossible and only out-hitting it at close range is left. Whether
    the opponent should be a vanilla player or a player with the robot's body is a design decision, not yet made.
3. **System 2 judging moves itself** (round 4 was weak). Its move table should come from what system 1 actually manages, measured per kind of move, not from the hand planner's assumptions.
4. **Hold nodes in the planner,** so system 2 plans bars and walls instead of the task generator writing those routes.
5. **Items and the neo.**
6. **System 2 trained by RL on outcomes** with system 1 frozen, then both together.
