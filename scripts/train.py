"""PPO for the walking task. `--actor loop` trains the looped transformer, `--actor mlp` the plain baseline."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch

from gameborn.env import OBS_VERSION, LocoEnv
from gameborn.mc.data import mcdata
from gameborn.models import ActorCritic
from gameborn.runner import actor_kwargs
from gameborn.spec import build
from gameborn.routes import FAMILIES_HANDS, RouteEnv, SketchEnv, build_route_terrain
from gameborn.terrain import KINDS, build_terrain

p = argparse.ArgumentParser()
p.add_argument("--name", default="walk")
p.add_argument("--actor", default="inkling", choices=["refine", "gru", "inkling", "loop", "looped_moe", "factorized_moe", "mlp"])
p.add_argument("--no-carry", action="store_true", help="inkling: no state carried between control ticks")
p.add_argument("--fixed-loops", action="store_true", help="always train with --loops passes, not 1..loops")
p.add_argument("--loops", type=int, default=3)
p.add_argument("--dim", type=int, default=128)
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--iters", type=int, default=1000)
p.add_argument("--horizon", type=int, default=24)
p.add_argument("--history", type=int, default=8)
p.add_argument("--minutes", type=float, default=1e9)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--entropy", type=float, default=0.01)
p.add_argument("--init-std", type=float, default=1.0)
p.add_argument("--fall-penalty", type=float, default=10.0)
p.add_argument("--anytime", type=float, default=0.5, help="refine: weight on earlier passes approximating the final one")
p.add_argument("--device", default="cuda:0")
p.add_argument("--levels", type=int, default=8)
p.add_argument("--terrain-seed", type=int, default=0, help="which terrain; the game-side test uses 0")
p.add_argument("--max-speed", type=float, default=1.0, help="fastest commanded walk, m/s")
p.add_argument("--kinds", default=",".join(KINDS), help="terrain tile kinds, one column each")
p.add_argument("--region", default=os.path.expanduser("~/mujocraft-envs/out/server-worldgen/world/dimensions/minecraft/overworld/region"),
               help="saved Minecraft world to cut the real tiles from")
p.add_argument("--init", default=None, help="checkpoint to start from")
p.add_argument("--routes", default=None, help="folder of mined patches: train on their routes instead of random walking commands")
p.add_argument("--cols", type=int, default=8, help="routes: tiles per difficulty row")
p.add_argument("--families", default=None, help="routes: comma-separated task families to train on (overrides FAMILIES_HANDS)")
p.add_argument("--sketch", action="store_true", help="routes: the policy also sees and is paid for key contacts (sketch.py)")
p.add_argument("--hands", action="store_true", help="sketch: two grip actions and the grip model (hands.py)")
p.add_argument("--grip-bias", type=float, default=0.0, help="hands: added to the grip outputs' bias at the start (closed by default)")
p.add_argument("--arena", action="store_true", help="fight a vanilla-rules player (arena.py) instead of following routes")
p.add_argument("--knockback", type=float, default=1.5, help="arena: the hardest shove (m/s) the opponent gives")
p.add_argument("--spacing", action="store_true", help="arena: system 2 keeps a fighting rhythm (arena.spacing_command)")
p.add_argument("--style", action="store_true", help="arena: pay for composure, a guard pose and quiet arms between strikes")
p.add_argument("--footwork-only", action="store_true", help="arena: never strike (stage 1: footwork and taking hits)")
p.add_argument("--stage", default=None, choices=("balance", "footwork", "strike", "fight"),
               help="arena, with --free: a stage of the swordsman's teaching order (arena.STAGES)")
p.add_argument("--free", action="store_true", help="arena: no commands or stance: it learns how to approach and fight from outcomes")
p.add_argument("--swords", action="store_true", help="arena, with --randomize: a sword of a random tier each fight, its real "
               "mass and inertia in the hand (mc.items.held_sword) and the game's damage")
p.add_argument("--poise", action="store_true", help="arena, with --free: charge for fumbling (swings that cannot land, a "
               "flailing free hand, stutter steps, wobble) and pay for facing the opponent")
p.add_argument("--sword-tiers", default=None, help="arena --swords: comma-separated tiers it is handed (default: all)")
p.add_argument("--combat-v2", action="store_true", help="Claude Opus 5.5 arena fixes: whiff resets cd, anti-hug crowd, outer blade, 6-stroke variety")
p.add_argument("--combat-v3", action="store_true", help="telegraphed duel + hard body separation + full-arc follow-through + dodging/riposte + IRL legwork")
p.add_argument("--grasp-sword", action="store_true", help="free-body droppable 2-hand sword grasped via articulated BrainCo Revo2 Touch hands")
p.add_argument("--loose-frac", type=float, default=0.15, help="fraction of episodes spawning the free sword slightly forward to train active grasping")
p.add_argument("--slash", action="store_true", help="arena: require tangential cutting-edge speed and lateral/vertical arc (no axial stabbing)")
p.add_argument("--uneven", action="store_true", help="arena: fight on uneven Minecraft terrain (flat, scatter, steps, ice) instead of only flat")
p.add_argument("--structures", action="store_true", help="arena: train on real mined Minecraft Overworld patches + multi-elevation structures + climbable holds")
p.add_argument("--structure-kinds", default="real_world,village_courtyard,desert_temple,watchtower_climb,bridge_chasm",
               help="comma-separated structure tile kinds when --structures is set")
p.add_argument("--pbr", action="store_true", help="apply synchronized procedural PBR depth-map micro-terrain (sand/gravel/dirt/cobble/stone_bricks/planks/snow/ice)")
p.add_argument("--pbr-subdiv", type=int, default=2, help="PBR surface grid subdivisions per block (1 or 2)")
p.add_argument("--pbr-amp", type=float, default=1.0, help="PBR heightfield amplitude multiplier")
p.add_argument("--arsenal", action="store_true", help="arena: TacticalArenaEnv with sword + real draw-back bow + arm-thrown ender pearls/wind charges/splash potions + block climbing")
p.add_argument("--climb-pvp", action="store_true", help="arena: focused Climbing + Sword PvP only (NO bow, NO throwables/potions) with progressive rung climbing -> high-ground PvP")
p.add_argument("--scale-hp", action="store_true", help="arena: scale enemy max HP (12..44 half-hearts) with health-reactive advance (high HP) / retreat-kite (low HP) AI")
p.add_argument("--revo2", action="store_true", help="mount BrainCo Revo2 Touch hands (383 g each) on both wrists for G1 EDU U8 transfer")
p.add_argument("--sim2real", action="store_true", help="strict real-world G1 EDU U8 rollout stability (jerk/vel/torque penalties, 0-40ms latency, wide friction/strength DR, IMU/joint noise)")
p.add_argument("--std-floor", type=float, default=0.0, help="optional minimum action std after --init so warm-started policies can explore new manipulation skills")
p.add_argument("--std-ceil", type=float, default=0.0, help="optional maximum action std after --init for smooth low-jitter sim2real polish")
p.add_argument("--amp-motions", default=None, help="folder of 50 Hz retargeted G1 .npz motion clips for AMP style reward")
p.add_argument("--amp-weight", type=float, default=0.0, help="weight of AMP human-motion style reward")
p.add_argument("--amp-combine", choices=("add", "multi_critic"), default="add", help="combine AMP reward via scalar add or separate normalized Multi-Critic")
p.add_argument("--amp-mode", default="upper", choices=("upper", "full", "full_state", "win5"), help="AMP features: upper, full, or full_state (80-D LAFAN1)")
p.add_argument("--players", action="store_true", help="arena, with --hands: opponents with players' habits and aim (pvp.py); "
               "their cues (jump height, aim, axe, shield) take the four hand-state inputs")
p.add_argument("--predict", type=float, default=0.0, help="weight of a prediction head on the actor's last hidden layer: "
               "will the opponent swing / swing for a crit / swing an axe within 0.4 s (MLP actor, --players)")
p.add_argument("--predict-pos-cap", type=float, default=100.0, help="largest weight on a rare positive in the prediction loss")
p.add_argument("--fresh-cues", action="store_true", help="with --init: the four hand-state inputs were always zero in the "
               "checkpoint; reset their normalisation and zero their input weights so the warm start is undisturbed")
p.add_argument("--stutter", type=float, default=3.0, help="arena --poise: the price of each foot touchdown (x 0.02)")
p.add_argument("--face", type=float, default=0.5, help="arena --poise: pay per second for facing an opponent within 3 m")
p.add_argument("--save-every", type=int, default=100, help="iterations between checkpoints (the rig's disk filled up on Nov 26)")
p.add_argument("--keep-last", type=int, default=0, help="if >0, keep only the latest N saved checkpoints to protect disk space")
p.add_argument("--randomize", action="store_true", help="per-episode ground friction (0.5-1.25x) and motor strength (0.85-1.15x)")
p.add_argument("--opponents", default="vanilla", choices=("vanilla", "robot", "both"),
               help="arena: a vanilla player, a player with the robot's reach and speed, or both at random")
p.add_argument("--planner", default=None, help="routes: a trained planner checkpoint whose routes replace the hand-planned ones")
p.add_argument("--critic-warmup", type=int, default=0, help="iterations at the start in which only the critic learns")
p.add_argument("--anchor", default=None, help="checkpoint whose actions the policy is held near on walking moves")
p.add_argument("--anchor-weight", type=float, default=0.0)
p.add_argument("--lr-max", type=float, default=1e-2)
p.add_argument("--kl-target", type=float, default=0.01, help="target KL divergence for adaptive LR")
p.add_argument("--teacher", action="store_true", help="a privileged policy: it sees the hidden load and the true scan")
p.add_argument("--payload", type=float, default=0.0, help="largest hidden load on the torso, newtons")
p.add_argument("--turn-cmds", type=float, default=0.0, help="LocoEnv: fraction of commands in the turning mode (pivots, "
               "slow walks, rotating/jumping facing, spawn yaw +-pi); 0 = original commands")
p.add_argument("--turn-max", type=float, default=1.0, help="LocoEnv: largest yaw rate (rad/s) the turn reward asks for")
p.add_argument("--fine-track", type=float, default=0.0, help="LocoEnv: weight of sharp velocity / yaw-rate tracking terms")
p.add_argument("--action-rate", default=None, help="LocoEnv: action-rate penalty weight, W or a ramp START:END@ITERS "
               "(default: the env's own 0.1)")
p.add_argument("--turn-lin", type=float, default=0.0, help="LocoEnv: weight of the linear turn-progress term")
p.add_argument("--real-contact", action="store_true", help="LocoEnv: elliptic cone + impratio 5, as RealSystem1Env")
p.add_argument("--sword-hand", action="store_true", help="LocoEnv: a rigid sword in the right hand with the REAL env sword's "
               "mass and inertia (0.66 kg, COM 0.2 m up the blade), no collisions")
p.add_argument("--upper-hold", default=None, choices=("sword_guard",), help="LocoEnv: waist yaw + arms held in a pose drawn "
               "between real_env SWORD_ARM and the sword teacher's guard, gravity feed-forward, policy arm outputs ignored")
p.add_argument("--turn-delay", type=float, default=0.0, help="LocoEnv: fraction of turns started from a settled stance")
p.add_argument("--resample-s", type=float, default=10.0, help="LocoEnv: seconds between command re-draws")
p.add_argument("--hand-payload", type=float, default=0.0, help="LocoEnv: largest extra mass (kg) at the right wrist")
p.add_argument("--safety-filter", action="store_true", help="LocoEnv: real_env's default SafeActionFilter in the loop")
p.add_argument("--jerk-w", type=float, default=0.0, help="LocoEnv: weight of the leg+waist action 2nd-difference penalty")
p.add_argument("--obs-noise", action="store_true", help="LocoEnv: RealSystem1Env's observation noise on the actor obs")
p.add_argument("--start-cmds", type=float, default=0.0, help="LocoEnv: fraction of commands starting from standstill (step/ramp to 0.15-0.8)")
p.add_argument("--upper-rand", type=float, default=0.0, help="LocoEnv: fraction of episodes with random carry/reach upper-body holds")
p.add_argument("--upper-move", type=float, default=0.0, help="LocoEnv: rate (1/s) of new upper-body hold goals mid-episode")
p.add_argument("--arm-obs-mask", type=float, default=0.0, help="LocoEnv: fraction of episodes with PostureWalker-style arm-masked obs")
p.add_argument("--upper-rest", type=float, default=0.25, help="LocoEnv upper_rand: share of holds at the rest pose")
p.add_argument("--slip-w", type=float, default=0.0, help="LocoEnv: extra planted-foot slip penalty weight")
p.add_argument("--mc-long-horizon", action="store_true", help="Use large contiguous real-MC worlds (--mc-tile-blocks 32/48/64) + progressive long-horizon multi-waypoint chaining")
p.add_argument("--episode-s", type=float, default=20.0, help="LocoEnv episode horizon in seconds (raise to 40-60s for --mc-long-horizon)")
p.add_argument("--mc-tile-blocks", type=int, default=32, help="Side length in MC blocks of each contiguous world under --mc-long-horizon (32=23.4m, 48=35.2m, 64=46.9m)")
p.add_argument("--mc-lafan-base", action="store_true")
p.add_argument("--mc-lafan-flat", action="store_true", help="Pure flat ground (1 box, ~180k steps/s) for Stage 1 LAFAN1 human locomotion")
p.add_argument("--human-amp-clean", action="store_true")
p.add_argument("--rsi-prob", type=float, default=0.0)
p.add_argument("--wall-rsi-prob", type=float, default=0.0)
p.add_argument("--mc-human-terrain", action="store_true", help="Phase 8 human walk/sprint/jump + 2-5 block wall climb terrain")
p.add_argument("--amp-all-zones", action="store_true", help="apply AMP human-motion prior across ALL zones (walk, sprint, jump, wall climb)")
p.add_argument("--mc-beat-terrain", action="store_true", help="Full 8-pillar Beat-Minecraft locomotion terrain (1-blk climbs/mantles, 1-3 blk jumps+grabs, 1-2h+1v, 1-3 blk drops, narrow bridges, real .mca)")
p.add_argument("--parkour-recovery-terrain", action="store_true", help="Phase 13 unified climb/jump/mountain-descent/get-up terrain")
p.add_argument("--getup-only-terrain", action="store_true", help="Phase 13-S1 ultra-fast dedicated HoST fall-recovery & get-up terrain")
p.add_argument("--climb-jump-mtn-terrain", action="store_true", help="Phase 13-S2 dedicated full 1-blk climb + 2-blk jump + safe mountain descent terrain")
p.add_argument("--recovery-mode", action="store_true", help="Non-terminating fall recovery & human get-up mode")
p.add_argument("--host-assist-iters", type=int, default=0, help="Linearly anneal HoST vertical assist force from 1.0 to 0.0 over first N iters (strictly 0.0 afterward!)")
p.add_argument("--real-g1-pd", action="store_true", help="use real Unitree G1 SDK/HoST PD stiffness (kp=150/100/50), condim=3 all limbs, unblocked target margin")
p.add_argument("--soften-obs-norm", type=float, default=0.0, help="Cap loaded obs_norm/priv_norm count so warm-started norm adapts to new fallen/climb states")
p.add_argument("--lr-min", type=float, default=5e-5, help="Minimum adaptive learning rate floor")
p.add_argument("--mc-parkour-pure", action="store_true", help="100% pure real-MC block climbing + smooth exact-metre lava gap jumping (build_pure_mc_parkour_terrain)")
p.add_argument("--mc-agile", action="store_true", help="Unlock full 0.7323m Minecraft block climbing & 1-block+ lava gap jumping in LocoEnv + build_real_mc_terrain")
p.add_argument("--mc-world-terrain", action="store_true", help="LocoEnv: direct Minecraft 26.1.2 .mca world chunks (villages, hills, Nether fortress, lava deltas) via mc_world_env.build_real_mc_terrain")
p.add_argument("--climb-terrain", action="store_true", help="LocoEnv: climb_skill.build_climb_terrain (stairs with 0.28-0.34 m treads, rise 0.05-0.26 m by row, 4 cm height map) instead of the block terrain")
p.add_argument("--body-contact-w", type=float, default=0.0, help="LocoEnv: penalty per step of non-foot/hand robot-world contact")
p.add_argument("--climb-curriculum", type=float, default=0.0, help="LocoEnv: promote a row once the robot gets this far (m, Chebyshev) from its tile centre without falling (0 = the original travel rule)")
p.add_argument("--stumble-w", type=float, default=0.0, help="LocoEnv: penalty per step of a foot on a riser face (horizontal contact normal)")
p.add_argument("--clear-ahead", type=float, default=0.0, help="LocoEnv: terrain-aware swing height target (1 = + the rise ahead of each foot)")
p.add_argument("--apex-w", type=float, default=0.0, help="LocoEnv: reward for swing-foot apex over the rise ahead")
p.add_argument("--stepup-w", type=float, default=0.0, help="LocoEnv: reward per landing per 10 cm of tread change")
p.add_argument("--leg-std-init", type=float, default=0.0, help="set the 12 leg action stds to this after --init (0 = keep)")
p.add_argument("--reset-std", type=float, default=0.0, help="Floor policy log_std after --init/--resume so arms/legs explore new motion priors")
p.add_argument("--cap-std", type=float, default=0.0, help="Ceiling policy log_std after --init for precision smoothness polish")
p.add_argument("--leg-std-min", type=float, default=0.0, help="floor on the 12 leg action stds after every update (0 = off)")
p.add_argument("--climb-kinds", default="", help="--climb-terrain tile kinds, comma-separated (default climb_skill.CLIMB_KINDS)")
p.add_argument("--climb-no-fall-demote", action="store_true", help="--climb-curriculum: a fall alone does not demote")
p.add_argument("--body-contact-fail", type=float, default=0.0, help="LocoEnv: seconds of such contact that count as a fall (0 = never)")
p.add_argument("--foot-scan", action="store_true", help="LocoEnv (stair): observe the ground ahead of / under each foot relative to its sole (env.foot_scan_obs)")
p.add_argument("--air-time-w", type=float, default=0.0, help="LocoEnv (stair): reward per single-support landing for air time - 0.25 s")
p.add_argument("--climb-rise-lo", type=float, default=None, help="--climb-terrain (stair): rise of the first row (default climb_skill.RISE_LO)")
p.add_argument("--safety-filter-after", type=int, default=0, help="--safety-filter (stair): keep the filter out of the loop for the first N iterations (white-noise exploration for a from-scratch gait), then switch it on")
p.add_argument("--air-time-thr", type=float, default=0.25, help="--air-time-w (stair): air time (s) above which a swing pays")
p.add_argument("--being-gate", action="store_true", help="LocoEnv (stair): pay upright / pose / track_ang in proportion to velocity tracking (env.being_gate)")
p.add_argument("--gait-clock", type=float, default=0.0, help="LocoEnv (stair, needs --foot-scan): gait clock period (s), legged_gym-style phase obs + contact/swing-height terms")
p.add_argument("--stair-cmds", type=float, default=0.0, help="LocoEnv (stair r3): fraction of stop/creep/normal/back-up command draws switching mid-flight")
p.add_argument("--overspeed-w", type=float, default=0.0, help="LocoEnv (stair r3): overspeed penalty weight")
p.add_argument("--overspeed-margin", type=float, default=0.15, help="--overspeed-w: free margin (m/s) above the command")
p.add_argument("--overspeed-hard", type=float, default=0.6, help="--overspeed-w: hard limit (m/s)")
p.add_argument("--stop-w", type=float, default=0.0, help="LocoEnv (stair r3): reward for standing still under a stop command")
p.add_argument("--trench-fail", type=float, default=0.0, help="LocoEnv (Phase 5 parkour): >0 fails if foot plants in a lava trench on elevated parkour tiles")
p.add_argument("--gap-cross-w", type=float, default=0.0, help="LocoEnv (Phase 5 parkour): reward for crossing trenches onto new elevated pads")
p.add_argument("--climb-rise-hi", type=float, default=None, help="--climb-terrain (stair): rise of the last row")
p.add_argument("--climb-rand", type=float, default=0.0, help="LocoEnv --climb-curriculum (stair): fraction of episodes at a uniformly drawn rise")
p.add_argument("--swing-height", type=float, default=None, help="LocoEnv: foot clearance target (m), default 0.1")
p.add_argument("--caps-t", type=float, default=0.0, help="CAPS temporal smoothness: weight of |mu(o_t+1) - mu(o_t)|^2 on the "
               "leg + waist outputs (0..14), consecutive steps of the same episode (0 = off)")
p.add_argument("--caps-s", type=float, default=0.0, help="CAPS spatial smoothness: weight of |mu(o + e) - mu(o)|^2 (legs + waist), e = "
               "RealSystem1Env sensor noise on gyro/gravity/joint pos/vel (x --caps-s-scale)")
p.add_argument("--caps-s-scale", type=float, default=2.0)
p.add_argument("--caps-frac", type=int, default=4, help="CAPS uses 1/caps_frac of each minibatch")
p.add_argument("--blind", type=float, default=0.0, help="fraction of robots with no ground scan")
p.add_argument("--payload-after", type=int, default=0, help="iterations before any load is applied")
p.add_argument("--payload-ramp", type=int, default=1, help="iterations over which the load then grows to --payload")
p.add_argument("--scan-noise", type=float, default=0.0)
p.add_argument("--glimpse", type=float, nargs=2, default=None, help="seconds the ground scan works, then seconds it is dark")
p.add_argument("--groups", action="store_true", help="refine: tokens are the parts of one observation")
p.add_argument("--gru-hidden", type=int, default=256)
p.add_argument("--core-layers", type=int, default=1, help="refine: blocks per pass of the loop")
p.add_argument("--memory", action="store_true", help="refine: a gated memory token carried across ticks")
p.add_argument("--amp", action="store_true", help="run the actor in bfloat16")
p.add_argument("--compile", action="store_true", help="torch.compile the actor forward pass")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--batches", type=int, default=4)
p.add_argument("--push", type=float, default=0.0, help="random shoves of up to this many m/s every 5-10 s")
p.add_argument("--hidden", default="512,256,128", help="mlp actor: hidden layer sizes")
p.add_argument("--experts", type=int, default=0, help="inkling: experts in the looped core (0 = plain)")
p.add_argument("--topk", type=int, default=2)
p.add_argument("--balance", type=float, default=0.01, help="weight of the expert load-balance loss")
p.add_argument("--fmp", default=None, help="frozen Flow-Matching Motion Prior checkpoint (.pt) from scripts/train_fmp.py")
p.add_argument("--fmp-part", choices=("full", "upper", "lower", "dual"), default="full", help="body part read by the FMP style reward")
p.add_argument("--fmp-tau-lower", type=float, default=0.6, help="lower-body FMP tau_s when --fmp-part dual")
p.add_argument("--fmp-weight-ramp", default=None, help="linear style-weight ramp START:END@FRAC e.g. 0.10:0.35@0.30")
p.add_argument("--fmp-tau", type=float, default=0.6, help="FMP projection time tau_s in (0, 1)")
p.add_argument("--fmp-steps", type=int, default=4, help="FMP Euler integration steps N")
p.add_argument("--fmp-kappa", type=float, default=6.0, help="FMP exponential reward sharpness kappa")
p.add_argument("--fmp-weight", type=float, default=0.7, help="FMP style channel weight lambda_style (multi_critic/add)")
p.add_argument("--fmp-combine", choices=("multi_critic", "gated", "add"), default="multi_critic", help="how FMP combines with task reward")
p.add_argument("--fmp-beta", type=float, default=0.3, help="multiplicative gating floor beta when --fmp-combine gated")
p.add_argument("--fmp-warmup-samples", type=int, default=5000000, help="samples over which FMP running error scale e_bar warms up before freezing")
a = p.parse_args()
_early_amp_lib = None
if a.amp_motions and a.amp_mode == "win5":
    from gameborn.amp import StrideWindowMotionLibrary
    _early_amp_lib = StrideWindowMotionLibrary(a.amp_motions, device=a.device)
elif a.amp_motions and a.amp_mode == "full_state":
    from gameborn.amp import FullStateMotionLibrary
    _early_amp_lib = FullStateMotionLibrary(a.amp_motions, device=a.device)
if a.arena:  # the arena speaks to the policy through the route and sketch channels
    a.routes, a.sketch = a.routes or "arena", True

if "LANDLORD_VRAM_GB" in os.environ and torch.cuda.is_available():
    tot = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["LANDLORD_VRAM_GB"]) / tot))
torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True  # the policy update is most of an iteration: let it use TF32
torch.backends.cudnn.allow_tf32 = True
out = Path("runs") / a.name
out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(json.dumps(vars(a), indent=1))

if a.arena:
    if a.structures:
        from gameborn.structures import build_structure_terrain
        terrain = build_structure_terrain(
            mcdata(),
            levels=max(1, min(a.levels, 3)),
            kinds=tuple(k.strip() for k in a.structure_kinds.split(",") if k.strip()),
            region=Path(a.region) if a.region else None,
            pbr=a.pbr,
            pbr_subdivide=a.pbr_subdiv,
            pbr_amp=a.pbr_amp,
            seed=a.terrain_seed,
        )
    elif a.uneven:
        terrain = build_terrain(mcdata(), levels=3, kinds=("flat", "flat", "scatter", "steps_up", "steps_down", "ice_patch"), seed=a.terrain_seed)
        if a.pbr:
            from gameborn.pbr_terrain import apply_pbr_to_boxes
            from gameborn.terrain import Terrain
            terrain = Terrain(boxes=apply_pbr_to_boxes(terrain.boxes, seed=a.terrain_seed + 7, subdivide=a.pbr_subdiv, amp_scale=a.pbr_amp),
                              heights=terrain.heights, spawn=terrain.spawn, kinds=terrain.kinds, levels=terrain.levels)
    else:
        terrain = build_terrain(mcdata(), levels=1, kinds=("flat",), seed=a.terrain_seed)
        if a.pbr:
            from gameborn.pbr_terrain import apply_pbr_to_boxes
            from gameborn.terrain import Terrain
            terrain = Terrain(boxes=apply_pbr_to_boxes(terrain.boxes, seed=a.terrain_seed + 7, subdivide=a.pbr_subdiv, amp_scale=a.pbr_amp),
                              heights=terrain.heights, spawn=terrain.spawn, kinds=terrain.kinds, levels=terrain.levels)
elif a.routes:
    from gameborn.plannet import load_planner
    terrain = build_route_terrain(Path(a.routes), mcdata(), levels=a.levels, cols=a.cols, seed=a.terrain_seed,
                                  families=tuple(a.families.split(",")) if a.families else (FAMILIES_HANDS if a.hands else None),
                                  planner=load_planner(a.planner, a.device) if a.planner else None)
    print(f"routes from the learned planner on {int(terrain.planned.sum())} of {terrain.planned.size} tiles", flush=True)
elif a.mc_lafan_flat:
    from gameborn.mc_world_env import build_lafan_flat_terrain
    terrain = build_lafan_flat_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.mc_lafan_base:
    from gameborn.mc_world_env import build_lafan_base_terrain
    terrain = build_lafan_base_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.mc_human_terrain:
    from gameborn.mc_world_env import build_human_mc_loco_terrain
    terrain = build_human_mc_loco_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.getup_only_terrain:
    from gameborn.mc_world_env import build_getup_only_terrain
    terrain = build_getup_only_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.climb_jump_mtn_terrain:
    from gameborn.mc_world_env import build_climb_jump_mtn_terrain
    terrain = build_climb_jump_mtn_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.parkour_recovery_terrain:
    from gameborn.mc_world_env import build_parkour_recovery_terrain
    terrain = build_parkour_recovery_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.mc_beat_terrain:
    from gameborn.mc_world_env import build_beat_mc_loco_terrain
    terrain = build_beat_mc_loco_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.mc_parkour_pure:
    from gameborn.mc_world_env import build_pure_mc_parkour_terrain
    terrain = build_pure_mc_parkour_terrain(levels=a.levels, seed=a.terrain_seed)
elif a.mc_long_horizon:
    from gameborn.mc_world_env import build_large_mc_world_terrain
    terrain = build_large_mc_world_terrain(tile_blocks=a.mc_tile_blocks, seed=a.terrain_seed)
elif a.mc_world_terrain:
    from gameborn.mc_world_env import build_real_mc_terrain
    terrain = build_real_mc_terrain(levels=a.levels, seed=a.terrain_seed, agile_curriculum=a.mc_agile)
elif a.climb_terrain:
    from gameborn.climb_skill import build_climb_terrain
    terrain = build_climb_terrain(levels=a.levels, seed=a.terrain_seed, **({"rise_lo": a.climb_rise_lo} if a.climb_rise_lo is not None else {}),
                                  **({"rise_hi": a.climb_rise_hi} if a.climb_rise_hi is not None else {}),
                                  **({"kinds": tuple(a.climb_kinds.split(","))} if a.climb_kinds else {}))
else:
    terrain = build_terrain(mcdata(), levels=a.levels, kinds=tuple(a.kinds.split(",")), region=Path(a.region), seed=a.terrain_seed)
from gameborn.routes import PLACEABLE
from gameborn.mc.items import free_bow, free_sword, held_sword, revo2_hands
_need_art = bool(a.grasp_sword or a.arsenal or a.climb_pvp)
_add = (
    ((revo2_hands(articulated=_need_art),) if (a.revo2 or _need_art) else ())
    + ((free_sword("iron") if _need_art else held_sword("iron"),) if (a.swords or _need_art) else ())
    + ((free_bow(),) if (a.arsenal and not a.climb_pvp) else ())
)
if a.sword_hand and not _need_art and not a.swords:
    _add = _add + (held_sword("iron"),)
robot = build("g1", boxes=terrain.boxes, floor=False, placeable=PLACEABLE if a.hands and not a.arena else 0, add=_add, real_g1_pd=a.real_g1_pd)
if a.sword_hand:  # the real env's sword (real_env: 0.66 kg, COM 0.198 m along the blade, inertia 0.0359/0.0356/0.00034)
    import mujoco as _mj
    _m = robot.model
    _sb = _mj.mj_name2id(_m, _mj.mjtObj.mjOBJ_BODY, "sword")
    import numpy as _np
    # where the real env's grasped sword sits: its COM measured in the right-wrist frame in the raised guard
    # (RealSystem1Env task 6, guard + gravity FF, hand closed): (0.133, 0.016, 0.125) m, i.e. forward AND up the blade
    _com_w = _np.array([0.133, 0.016, 0.125])
    _m.body_ipos[_sb] = _com_w - _m.body_pos[_sb]  # the sword body frame is the wrist frame shifted by SWORD_PALM
    _m.body_mass[_sb] = 0.66
    _blade = _com_w / _np.linalg.norm(_com_w)  # the small principal axis along the blade
    _q = _np.zeros(4)
    _mj.mju_quatZ2Vec(_q, _blade)
    _m.body_iquat[_sb] = _q
    _m.body_inertia[_sb] = [0.0359, 0.0356, 0.00034]
    for _g in range(_m.ngeom):
        if _m.geom_bodyid[_g] == _sb:
            _m.geom_contype[_g], _m.geom_conaffinity[_g] = 0, 0
    print(f"sword in hand: mass {_m.body_mass[_sb]:.2f} kg, COM {_m.body_ipos[_sb]}, inertia {_m.body_inertia[_sb]}", flush=True)
_hold = None
if a.upper_hold == "sword_guard":
    from gameborn.real_env import SWORD_ARM as _SA
    from gameborn.sword_skill import FSM2_POSES as _FP
    _names = list(robot.joint_names)
    _idx = [12] + list(range(15, 29))
    _q0 = [float(robot.default_q[j]) for j in _idx]
    _qa, _qb = list(_q0), list(_q0)
    for jn, v in _SA:
        _qa[_idx.index(_names.index(jn))] = v
        _qb[_idx.index(_names.index(jn))] = v
    for jn, v in _FP["guard"].items():
        _qb[_idx.index(_names.index(jn))] = v
    _hold = dict(idx=_idx, a=_qa, b=_qb, ff=True)
    print("upper hold: " + " ".join(f"{_names[j]}={x:.2f}..{y:.2f}" for j, x, y in zip(_idx, _qa, _qb) if x != y or abs(x) > 0), flush=True)
print(f"terrain: {a.levels} levels x {len(terrain.kinds)} kinds {terrain.kinds}, {len(terrain.boxes)} boxes", flush=True)
if a.routes and not a.arena:
    print("planner difficulty by row: " + " ".join(f"{c:.2f}" for c in terrain.crux.mean(1)), flush=True)
from gameborn.arena import ArenaEnv
from gameborn.tactical import TacticalArenaEnv
_ArenaCls = TacticalArenaEnv if (a.arsenal or a.climb_pvp) else ArenaEnv
env = _ArenaCls(robot, terrain, a.envs, a.device, history=a.history, seed=a.seed, fall_penalty=a.fall_penalty, hands=a.hands,
               knockback=a.knockback, opponents=a.opponents, spacing=a.spacing, style=a.style,
               footwork_only=a.footwork_only, free=a.free, stage=a.stage, randomize=a.randomize, swords=a.swords,
               poise=a.poise, sword_tiers=tuple(a.sword_tiers.split(",")) if a.sword_tiers else None, stutter=a.stutter,
               face=a.face, players=a.players, slash=a.slash, combat_v2=a.combat_v2, combat_v3=a.combat_v3, grasp_sword=a.grasp_sword, loose_frac=a.loose_frac, scale_hp=a.scale_hp, safety_filter=a.safety_filter, human_amp_clean=a.human_amp_clean, real_contact=a.real_contact, obs_noise=a.obs_noise, **({"climb_pvp": True} if a.climb_pvp else {})) if a.arena else ((SketchEnv if a.sketch else RouteEnv) if a.routes else LocoEnv)(
    robot, terrain, a.envs, a.device, history=a.history, episode_s=a.episode_s, seed=a.seed, push=a.push, max_speed=a.max_speed,
    fall_penalty=a.fall_penalty, payload=a.payload, blind=a.blind, scan_noise=max(a.scan_noise, 0.02 if a.sim2real else 0.0), randomize=bool(a.randomize or a.sim2real),
    sim2real=a.sim2real, glimpse=tuple(a.glimpse) if a.glimpse else None, **({"hands": True} if a.hands else {}),
    **({k: v for k, v in dict(turn_cmds=a.turn_cmds, turn_max=a.turn_max, fine_track=a.fine_track,
                              hand_payload=a.hand_payload, turn_lin=a.turn_lin, real_contact=a.real_contact, upper_hold=_hold,
                              resample_s=a.resample_s, turn_delay=a.turn_delay, safety_filter=a.safety_filter,
                              jerk_w=a.jerk_w, obs_noise=a.obs_noise, start_cmds=a.start_cmds, upper_rand=a.upper_rand,
                              upper_move=a.upper_move, arm_obs_mask=a.arm_obs_mask, swing_height=a.swing_height,
                              slip_w=a.slip_w, upper_rest=(a.upper_rest if a.upper_rand > 0 else None),
                              body_contact_w=a.body_contact_w, body_contact_fail=a.body_contact_fail,
                              climb_curr=a.climb_curriculum, stumble_w=a.stumble_w,
                              clear_ahead=a.clear_ahead, apex_w=a.apex_w, stepup_w=a.stepup_w,
                              climb_keep_on_fall=float(a.climb_no_fall_demote),
                              foot_scan=a.foot_scan, climb_rand=a.climb_rand, being_gate=a.being_gate, gait_clock=a.gait_clock,
                              stair_cmds=a.stair_cmds, overspeed_w=a.overspeed_w, stop_w=a.stop_w, trench_fail=a.trench_fail, gap_cross_w=a.gap_cross_w, mc_agile=a.mc_agile, long_horizon=a.mc_long_horizon, human_amp_clean=a.human_amp_clean, rsi_lib=_early_amp_lib, rsi_prob=a.rsi_prob, wall_rsi_prob=a.wall_rsi_prob, recovery_mode=a.recovery_mode,
                              overspeed_margin=a.overspeed_margin if a.overspeed_margin != 0.15 else None,
                              overspeed_hard=a.overspeed_hard if a.overspeed_hard != 0.6 else None, air_time_w=a.air_time_w,
                              air_time_thr=a.air_time_thr if a.air_time_thr != 0.25 else None).items()
       if v is not None and v != {"turn_max": 1.0, "resample_s": 10.0}.get(k, 0.0)}))


def action_rate_at(it: int):
    """--action-rate: a constant weight, or START:END@ITERS ramped linearly over the first ITERS iterations."""
    if a.action_rate is None:
        return None
    if "@" not in a.action_rate:
        return float(a.action_rate)
    ends, n_it = a.action_rate.split("@")
    lo, hi = (float(x) for x in ends.split(":"))
    return lo + (hi - lo) * min(1.0, it / max(1, int(n_it)))
kw = actor_kwargs(vars(a), robot.nu)
act_dim = getattr(env, "act_dim", env.nu)  # the joints, and the grips if it has hands
actor_obs_dim = env.tobs_dim if a.teacher else env.obs_dim
use_multi_critic = bool((a.fmp and a.fmp_combine == "multi_critic") or (a.amp_motions and a.amp_weight > 0 and a.amp_combine == "multi_critic"))
ac = ActorCritic(actor_obs_dim, env.priv_dim, act_dim, a.history, actor=a.actor, init_std=a.init_std,
                 predict=3 if a.predict else 0, multi_critic=use_multi_critic, **kw).to(env.dev)
if a.init:
    sd = torch.load(a.init, map_location=env.dev, weights_only=False)["model"]
    cur = ac.state_dict()
    for k, v in list(sd.items()):
        if k in cur and v.shape != cur[k].shape and v.ndim == cur[k].ndim:
            # Clean zero-pad expansion for added observation channels (preserves exact initial policy output!)
            if v.ndim == 1 and cur[k].shape[0] > v.shape[0]:
                pad_val = 1.0 if k.endswith(".var") else 0.0
                nv = torch.full_like(cur[k], pad_val)
                nv[:v.shape[0]] = v
                sd[k] = nv
            elif v.ndim == 2 and v.shape[0] == cur[k].shape[0] and cur[k].shape[1] > v.shape[1]:
                nv = torch.zeros_like(cur[k])
                nv[:, :v.shape[1]] = v
                sd[k] = nv
    missing, unexpected = ac.load_state_dict(sd, strict=False)
    if a.std_ceil > 0 and hasattr(ac, "log_std"):
        import math as _m
        ac.log_std.data.clamp_(max=_m.log(a.std_ceil))
    if a.std_floor > 0 and hasattr(ac, "log_std"):
        import math as _m
        # Preserve stable bipedal leg std (joints 0..11); gently unlock waist/arms (12..28) & Revo2 grips (29..30)
        ac.log_std.data[:12].clamp_(min=_m.log(min(a.std_floor, 0.12)))
        ac.log_std.data[12:-2].clamp_(min=_m.log(a.std_floor))
        ac.log_std.data[-2:].clamp_(min=_m.log(max(a.std_floor, 0.45)))
    if (a.arsenal or a.climb_pvp) and hasattr(ac, "log_std"):
        # Ensure right/left Revo2 grips & arms explore opening/closing (releasing arrows/throwables) from iter 0!
        import math as _m  # arsenal_std_floor
        ac.log_std.data[:-2].clamp_(min=_m.log(0.42))
        ac.log_std.data[-2:].clamp_(min=_m.log(0.85))
    assert all(k.startswith(("predictor.", "style_critic.")) for k in unexpected) and all(k.startswith(("predictor.", "style_critic.")) for k in missing), (missing, unexpected)
    if a.soften_obs_norm > 0:
        ac.obs_norm.count.clamp_(max=float(a.soften_obs_norm))
        ac.priv_norm.count.clamp_(max=float(a.soften_obs_norm))
        print(f"SOFTENED obs_norm/priv_norm count to <= {a.soften_obs_norm:.0f} for new fallen/climb state adaptation!", flush=True)
    if use_multi_critic and any(k.startswith("style_critic.") for k in missing) and a.critic_warmup == 0:
        a.critic_warmup = 10
        print("AUTO CRITIC WARMUP: 10 iters for freshly initialized style_critic!", flush=True)
if a.fresh_cues:  # the hand-state inputs (the last HANDS_OBS of the actor's observation, the same places in the critic's)
    from gameborn.sketch import HANDS_OBS
    assert a.init and a.actor in ("mlp", "looped_moe", "factorized_moe") and a.hands
    idx = torch.arange(actor_obs_dim - HANDS_OBS, actor_obs_dim, device=env.dev)
    scale = torch.tensor([0.3, 0.5, 0.5, 0.5], device=env.dev)  # rough spread: jump height (m), cos(aim), axe, shield
    actor_layer = ac.actor.net[0] if a.actor == "mlp" else ac.actor.embed
    actor_blocks = a.history if a.actor == "mlp" else 1
    with torch.no_grad():
        for norm, layer, blocks in ((ac.obs_norm, actor_layer, actor_blocks), (ac.priv_norm, ac.critic.net[0], 1)):
            seen = (0.0 - norm.mean[idx]) / torch.sqrt(norm.var[idx] + norm.eps)
            width = layer.weight.shape[1] // blocks
            for h in range(blocks):
                cols = h * width + idx
                layer.bias += layer.weight[:, cols] @ seen
                layer.weight[:, cols] = 0.0
            norm.mean[idx], norm.var[idx] = 0.0, scale.square()
    print(f"fresh cues: inputs {idx.tolist()} folded into the bias and reset (normalisation and input weights)", flush=True)
if a.hands and a.grip_bias and a.actor in ("mlp", "looped_moe", "factorized_moe"):  # hands closed by default: a closed hand only catches at a hold
    with torch.no_grad():
        if a.actor == "mlp":
            ac.actor.net[-1].bias[-2:] += a.grip_bias
        elif a.actor == "looped_moe":
            ac.actor.head.bias[-2:] += a.grip_bias
            ac.actor.any_head.bias[-2:] += a.grip_bias
        else:
            for hd in (ac.actor.heads, ac.actor.any_heads):
                hd["larm"].bias[-1] += a.grip_bias
                hd["rarm"].bias[-1] += a.grip_bias
ac.amp = a.amp
if a.compile:
    torch._dynamo.config.cache_size_limit = 32
    ac.actor.compile()
if a.leg_std_init > 0 and hasattr(ac, "log_std"):  # opt-in (climb)
    ac.log_std.data[:12] = float(torch.tensor(a.leg_std_init).log())
if a.reset_std > 0 and hasattr(ac, "log_std"):
    ac.log_std.data.clamp_(min=float(torch.tensor(a.reset_std).log()))
if a.cap_std > 0 and hasattr(ac, "log_std"):
    ac.log_std.data.clamp_(max=float(torch.tensor(a.cap_std).log()))
opt = torch.optim.Adam(ac.parameters(), lr=a.lr)
amp_lib = amp_disc = amp_opt = None
amp_speed_cond = False
amp_win5 = False
if a.amp_motions and a.amp_weight > 0:
    from gameborn.amp import (
        AMPDiscriminator, FullStateMotionLibrary, MotionLibrary, StrideWindowMotionLibrary,
        VX_COL_68, amp_features, amp_full_state_features, amp_kinematic_45_features,
    )
    if a.amp_mode == "win5":
        amp_lib = _early_amp_lib if _early_amp_lib is not None else StrideWindowMotionLibrary(a.amp_motions, device=env.dev)
        amp_speed_cond = True
        amp_win5 = True
        amp_disc = AMPDiscriminator(amp_lib.trans_dim + 1, hidden=(512, 256), grad_pen=10.0).to(env.dev)
        _m = torch.cat([amp_lib.mean, torch.tensor([1.5], device=env.dev)])
        _sd = torch.cat([amp_lib.std, torch.tensor([0.8], device=env.dev)])
        amp_disc.set_norm(_m, _sd)
        amp_opt = torch.optim.Adam(amp_disc.parameters(), lr=1e-4, weight_decay=1e-4)
    elif a.amp_mode == "full_state":
        amp_lib = _early_amp_lib if _early_amp_lib is not None else FullStateMotionLibrary(a.amp_motions, device=env.dev)
        amp_speed_cond = True
        amp_disc = AMPDiscriminator(amp_lib.trans_dim + 1, hidden=(512, 256), grad_pen=10.0).to(env.dev)
        _m = torch.cat([amp_lib.mean, torch.tensor([1.5], device=env.dev)])
        _sd = torch.cat([amp_lib.std, torch.tensor([0.8], device=env.dev)])
        amp_disc.set_norm(_m, _sd)
        amp_opt = torch.optim.Adam(amp_disc.parameters(), lr=5e-5, weight_decay=1e-4)
    else:
        amp_lib = MotionLibrary(a.amp_motions, mode=a.amp_mode, device=env.dev)
        amp_disc = AMPDiscriminator(amp_lib.trans_dim, hidden=(256, 128), grad_pen=10.0).to(env.dev)
        amp_disc.set_norm(amp_lib.mean, amp_lib.std)
        amp_opt = torch.optim.Adam(amp_disc.parameters(), lr=1e-4)
    print(f"AMP prior: {len(amp_lib):,} transitions from {amp_lib.clip_names} ({a.amp_mode}, dim={amp_disc.mean.numel()}, speed_cond={amp_speed_cond}, weight={a.amp_weight})", flush=True)
fmp_rew = None
if a.fmp:
    from gameborn.fmp import COND_DIM_C12, FMPReward, arena_fmp_condition, arena_fmp_condition_c12, load_fmp
    fmp_prior, fmp_meta = load_fmp(a.fmp, env.dev)
    fmp_rew = FMPReward(fmp_prior, env, part=a.fmp_part, tau_s=a.fmp_tau, tau_lower=a.fmp_tau_lower, steps=a.fmp_steps,
                        kappa=a.fmp_kappa, warmup_samples=a.fmp_warmup_samples, use_bf16=a.amp)
    print(f"FMP prior: {a.fmp} (cond_dim={fmp_prior.cond_dim}, part={a.fmp_part}, tau_s={a.fmp_tau}, "
          f"N={a.fmp_steps}, kappa={a.fmp_kappa}, combine={a.fmp_combine}, w={a.fmp_weight})", flush=True)
anchor = None
if a.anchor and a.anchor_weight > 0:  # a frozen copy of the policy we must not forget
    anchor = ActorCritic(actor_obs_dim, env.priv_dim, act_dim, a.history, actor=a.actor, init_std=a.init_std, **kw).to(env.dev)
    anchor.load_state_dict(torch.load(a.anchor, map_location=env.dev, weights_only=False)["model"], strict=False)
    anchor.eval()
    anchor.amp = a.amp
    a_state = anchor.init_state(a.envs, env.dev)
    assert a.actor in ("mlp", "looped_moe", "factorized_moe"), "the anchor is supported for mlp and looped_moe actors"
print(f"ENV FLAGS VERIFIED: human_amp_clean={getattr(env, 'human_amp_clean', False)}, rsi_prob={getattr(env, 'rsi_prob', 0.0)}, rsi_lib={getattr(env, 'rsi_lib', None) is not None}, wall_rsi_prob={getattr(env, 'wall_rsi_prob', 0.0)}, mc_agile={getattr(env, 'mc_agile', False)}, long_horizon={getattr(env, 'long_horizon', False)}, episode_s={getattr(env, 'max_steps', 0)*getattr(env, 'dt', 0.02):.1f}s", flush=True)
print(f"{a.actor} actor: {ac.actor_params():,} parameters; {a.envs} envs x {a.horizon} steps per iteration", flush=True)

GAMMA, LAM, CLIP, EPOCHS, BATCHES, KL = 0.99, 0.95, 0.2, a.epochs, a.batches, a.kl_target
caps_sd = None
if a.caps_s > 0:  # actor obs layout (env.actor_obs): ang*0.25 (3), gravity (3), cmd (4), jq (nu), jv*0.05 (nu), last (nu), scan
    _nu = robot.nu
    caps_sd = torch.zeros(actor_obs_dim, device=env.dev)
    caps_sd[0:3], caps_sd[3:6] = 0.05 * 0.25, 0.02
    caps_sd[10:10 + _nu], caps_sd[10 + _nu:10 + 2 * _nu] = 0.01, 0.15 * 0.05
    caps_sd = caps_sd * a.caps_s_scale
caps_log = []


def caps_loss(idx, loops):
    """CAPS (Mysore et al. 2021) on the deterministic policy mean, legs + waist outputs only."""
    sub_ = idx[: max(1, len(idx) // a.caps_frac)]
    sub_ = sub_[(sub_ // N) < T - 1]
    sub_ = sub_[flat["done"][sub_] < 0.5]          # t and t+1 in the same episode
    if len(sub_) == 0:
        return 0.0
    d0, _ = ac.dist(flat["obs"][sub_], flat["state"][sub_], loops)
    m0 = d0.mean[:, :15].float()
    out = 0.0
    if a.caps_t > 0:
        nx = sub_ + N
        d1, _ = ac.dist(flat["obs"][nx], flat["state"][nx], loops)
        lt = (d1.mean[:, :15].float() - m0).square().sum(-1).mean()
        out = out + a.caps_t * lt
        caps_log.append(("t", float(lt)))
    if caps_sd is not None:
        o = flat["obs"][sub_]
        o = o + torch.randn_like(o) * caps_sd
        d2, _ = ac.dist(o, flat["state"][sub_], loops)
        ls = (d2.mean[:, :15].float() - m0).square().sum(-1).mean()
        out = out + a.caps_s * ls
        caps_log.append(("s", float(ls)))
    return out
N, T = a.envs, a.horizon
buf = dict(obs=torch.zeros(T, N, a.history, actor_obs_dim, device=env.dev), priv=torch.zeros(T, N, env.priv_dim, device=env.dev),
           act=torch.zeros(T, N, act_dim, device=env.dev), logp=torch.zeros(T, N, device=env.dev),
           rew=torch.zeros(T, N, device=env.dev), done=torch.zeros(T, N, device=env.dev), val=torch.zeros(T, N, device=env.dev),
           mu=torch.zeros(T, N, act_dim, device=env.dev), sd=torch.zeros(T, N, act_dim, device=env.dev),
           state=torch.zeros(T, N, *ac.actor.state_shape, device=env.dev),
           anchor=torch.zeros(T, N, act_dim, device=env.dev), walk=torch.ones(T, N, device=env.dev),
           flags=torch.zeros(T, N, 3, device=env.dev))
if use_multi_critic:
    buf["srew"] = torch.zeros(T, N, device=env.dev)
    buf["sval"] = torch.zeros(T, N, device=env.dev)
amp_buf = torch.zeros(T, N, amp_lib.trans_dim + (1 if amp_speed_cond else 0), device=env.dev) if amp_lib is not None else None
amp_ag_buf = torch.zeros(T, N, dtype=torch.bool, device=env.dev) if (amp_lib is not None and amp_speed_cond) else None
amp_valid_buf = torch.ones(T, N, dtype=torch.bool, device=env.dev) if (amp_lib is not None and amp_win5) else None
amp_fall_buf = torch.zeros(T, N, dtype=torch.bool, device=env.dev) if (amp_lib is not None and amp_win5) else None
PRED_K = max(1, int(round(0.4 / env.dt)))  # the prediction window: the next 0.4 s
obs, priv = env.reset_all()
amp_hist = None
amp_ready = None
if amp_win5:
    _H_LEN = amp_lib.stride_ticks * (amp_lib.n_win - 1) + 1
    _H_IDX = torch.arange(0, _H_LEN, amp_lib.stride_ticks, device=env.dev)
    _f0 = amp_kinematic_45_features(env)
    amp_hist = _f0[:, None, :].repeat(1, _H_LEN, 1)
    amp_ready = torch.zeros(N, dtype=torch.bool, device=env.dev)
    def _seed_amp_rsi(reset_ids):
        if len(reset_ids) > 0:
            _fn = amp_kinematic_45_features(env)[reset_ids]
            amp_hist[reset_ids] = _fn[:, None, :].repeat(1, _H_LEN, 1)
            amp_ready[reset_ids] = False
        rids = getattr(env, "last_rsi_ids", None)
        rwin = getattr(env, "last_rsi_win", None)
        if rids is not None and rwin is not None and len(rids) > 0:
            _st = amp_lib.stride_ticks
            for j in range(amp_lib.n_win - 1):
                for u in range(_st):
                    w_a = u / float(_st)
                    amp_hist[rids, j * _st + u] = (1.0 - w_a) * rwin[:, j] + w_a * rwin[:, j + 1]
            amp_hist[rids, -1] = rwin[:, -1]
            amp_ready[rids] = True
    _seed_amp_rsi(torch.arange(N, device=env.dev))
if fmp_rew is not None:
    fmp_rew.reset()
view = (lambda o: env.thist.clone()) if a.teacher else (lambda o: o)  # what the actor is shown
obs = view(obs)
state = ac.init_state(N, env.dev)
variable = a.actor in ("inkling", "loop", "looped_moe", "factorized_moe") and not a.fixed_loops  # refine always acts with all its passes
ac.obs_norm.update(obs[:, -1]), ac.priv_norm.update(priv)
lr, t_start, total = a.lr, time.time(), 0
log = csv.writer(open(out / "progress.csv", "w", newline=""))
log.writerow(["iter", "steps", "minutes", "steps_per_s", "ep_return", "ep_seconds", "std", "lr", "kl", "level"]
             + [f"level_{k}{c}" for c, k in enumerate(terrain.kinds)])

for it in range(1, a.iters + 1):
    t0 = time.time()
    # the hidden load comes in gradually: under the full load from the start the robot learns to stand and never steps
    env.payload = a.payload * min(1.0, max(0.0, (it - a.payload_after) / max(a.payload_ramp, 1)))
    if a.host_assist_iters > 0:
        env.assist_scale = max(0.0, 1.0 - float(it - 1) / float(a.host_assist_iters))
    else:
        env.assist_scale = 0.0
    if a.action_rate is not None:
        env.action_rate_w = action_rate_at(it)
    if a.safety_filter and a.safety_filter_after > 0:  # opt-in (stair): the filter joins the loop at iteration N
        if it == 1:
            env.safety_filter = False
        elif it == a.safety_filter_after:
            env.f_body = env.prev_sent.clone()
            env.safety_filter = True
            print(f"safety filter ON from iteration {it}", flush=True)
    # variable loops: each iteration collects and learns with one pass count, drawn from 1..loops
    loops = int(torch.randint(1, a.loops + 1, ()).item()) if variable else a.loops
    with torch.no_grad():
        for t in range(T):
            buf["state"][t] = state
            d, state = ac.dist(obs, state, loops)
            act = d.sample()
            buf["obs"][t], buf["priv"][t], buf["act"][t] = obs, priv, act
            if anchor is not None:
                ad, a_state = anchor.dist(obs, a_state)
                buf["anchor"][t] = ad.mean
                if a.routes:
                    buf["walk"][t] = env.walking().float()
                elif (a.recovery_mode or a.climb_jump_mtn_terrain) and hasattr(env, "anchor_ok"):
                    buf["walk"][t] = env.anchor_ok.float()
                elif a.mc_agile and hasattr(env, "last_agile_zone"):
                    _fz = getattr(env, "last_fallen_zone", torch.zeros_like(env.last_agile_zone))
                    buf["walk"][t] = ((~env.last_agile_zone) & (~_fz)).float()
            buf["logp"][t], buf["val"][t], buf["mu"][t], buf["sd"][t] = d.log_prob(act).sum(-1), ac.value(priv), d.mean, d.stddev
            if use_multi_critic:
                buf["sval"][t] = ac.style_value(priv)
            if amp_lib is not None:
                _v_cond = env.speed.clamp(0.0, 3.0)[:, None] if amp_speed_cond else None
                if not amp_win5:
                    phi0 = amp_full_state_features(env) if a.amp_mode == 'full_state' else amp_features(env.sim.qpos[:, env.qadr], env.sim.qvel[:, env.vadr], amp_lib.idx)
            obs, priv, rew, done, timeout = env.step(act)
            if amp_lib is not None:
                if amp_win5:
                    _f1 = amp_kinematic_45_features(env)
                    amp_hist[:, :-1] = amp_hist[:, 1:].clone()
                    amp_hist[:, -1] = _f1
                    win = amp_hist[:, _H_IDX, :].reshape(N, -1)
                    trans = torch.cat([win, _v_cond], dim=-1)
                    amp_valid_buf[t] = (~done) & (amp_ready | (env.steps >= (_H_LEN - 1)))
                else:
                    phi1 = amp_full_state_features(env) if a.amp_mode == 'full_state' else amp_features(env.sim.qpos[:, env.qadr], env.sim.qvel[:, env.vadr], amp_lib.idx)
                    trans = torch.cat([phi0, phi1, _v_cond], dim=-1) if amp_speed_cond else torch.cat([phi0, phi1], dim=-1)
                amp_buf[t] = trans
                _fz_now = getattr(env, "last_fallen_zone", torch.zeros(N, dtype=torch.bool, device=env.dev))
                if amp_ag_buf is not None:
                    amp_ag_buf[t] = getattr(env, "last_agile_zone", torch.zeros(N, dtype=torch.bool, device=env.dev))
                if amp_fall_buf is not None:
                    amp_fall_buf[t] = _fz_now
                r_amp = amp_disc.reward(trans) * (~done).float()
                if a.mc_agile and hasattr(env, "last_agile_zone"):
                    if not a.amp_all_zones:
                        # Allow AMP style reward on BOTH flat walking AND fallen/get-up recovery (when getup_fall bank loaded)!
                        _amp_ok_z = (~env.last_agile_zone) | (_fz_now if (a.recovery_mode and getattr(amp_lib, "_getup_all", None) is not None) else False)
                        r_amp = r_amp * _amp_ok_z.float()
                    else:
                        # Phase 15: preserve REAL human AMP discriminator gradient on agile climb/jump/vault zones!
                        r_amp = torch.where(env.last_agile_zone, r_amp * 0.85, r_amp)
                if a.amp_combine == "multi_critic":
                    buf["srew"][t] = r_amp * env.dt + GAMMA * buf["sval"][t] * timeout.float()
                else:
                    rew = rew + a.amp_weight * r_amp * env.dt
                if amp_win5 and bool(done.any()):
                    _seed_amp_rsi(done.nonzero().squeeze(-1))
            fmp_stats = None
            if fmp_rew is not None:
                fmp_sid = None
                if a.arena and fmp_rew.prior.cond_dim == COND_DIM_C12:
                    fmp_cond, fmp_sid = arena_fmp_condition_c12(env)
                elif a.arena and fmp_rew.prior.cond_dim == 7:
                    fmp_cond = arena_fmp_condition(env)
                else:
                    fmp_cond = None
                r_fmp, fmp_stats = fmp_rew.step_reward(fmp_cond, done=done, stroke_id=fmp_sid)
                if a.fmp_combine == "multi_critic":
                    buf["srew"][t] = r_fmp * env.dt + GAMMA * buf["sval"][t] * timeout.float()
                elif a.fmp_combine == "gated":
                    gate = a.fmp_beta + (1.0 - a.fmp_beta) * r_fmp
                    rew = torch.where(rew > 0, rew * gate, rew)
                else:
                    rew = rew + a.fmp_weight * r_fmp * env.dt
            obs = view(obs)
            # an episode cut off by the clock is not a failure: bootstrap its value
            buf["rew"][t] = rew + GAMMA * buf["val"][t] * timeout.float()
            buf["done"][t] = done.float()
            if a.predict:
                buf["flags"][t] = env.pred_flags()  # what the opponent did during this step
            state = state * (~done).float().view(N, 1, 1)  # a new episode starts with nothing carried over
            if anchor is not None:
                a_state = a_state * (~done).float().view(N, 1, 1)
        last = ac.value(priv)
        adv, gae = torch.zeros(T, N, device=env.dev), torch.zeros(N, device=env.dev)
        for t in reversed(range(T)):
            nxt = last if t == T - 1 else buf["val"][t + 1]
            delta = buf["rew"][t] + GAMMA * nxt * (1 - buf["done"][t]) - buf["val"][t]
            gae = delta + GAMMA * LAM * (1 - buf["done"][t]) * gae
            adv[t] = gae
        ret = adv + buf["val"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        if use_multi_critic:
            slast = ac.style_value(priv)
            sadv, sgae = torch.zeros(T, N, device=env.dev), torch.zeros(N, device=env.dev)
            for t in reversed(range(T)):
                snxt = slast if t == T - 1 else buf["sval"][t + 1]
                sdelta = buf["srew"][t] + GAMMA * snxt * (1 - buf["done"][t]) - buf["sval"][t]
                sgae = sdelta + GAMMA * LAM * (1 - buf["done"][t]) * sgae
                sadv[t] = sgae
            sret = sadv + buf["sval"]
            sadv = (sadv - sadv.mean()) / (sadv.std() + 1e-8)
            cur_fmp_w = a.amp_weight if (amp_lib is not None and a.amp_combine == "multi_critic" and fmp_rew is None) else a.fmp_weight
            if a.fmp_weight_ramp and fmp_rew is not None:
                se, fr = a.fmp_weight_ramp.split("@")
                w0, w1 = (float(x) for x in se.split(":"))
                prog = min(1.0, ((time.time() - t_start) / 60.0) / max(a.minutes * float(fr), 1e-3)) if a.minutes else min(1.0, it / max(a.iters * float(fr), 1.0))
                cur_fmp_w = w0 + (w1 - w0) * prog
            adv = adv + cur_fmp_w * sadv
        if a.predict:  # targets: does the opponent swing (for a crit / with an axe) within the next PRED_K steps of this fight?
            tgt, valid = torch.zeros(T, N, 3, device=env.dev), torch.zeros(T, N, 3, device=env.dev)
            nxt = torch.full((N, 3), 1e9, device=env.dev)  # steps from t+1 to the next event of this fight
            ended = torch.zeros(N, dtype=torch.bool, device=env.dev)  # the fight ends at or after t within the rollout
            for t in reversed(range(T)):
                done_t = buf["done"][t] > 0
                nxt = torch.where(done_t[:, None], torch.full_like(nxt, 1e9), nxt)  # past this step is another fight
                ended = ended | done_t
                cur = torch.where(buf["flags"][t] > 0, torch.zeros_like(nxt), nxt + 1)
                tgt[t] = (cur < PRED_K).float()
                # known: positive, or the whole window lies inside the rollout, or the fight ends inside the rollout
                valid[t] = ((cur < PRED_K) | (t + PRED_K <= T) | ended[:, None]).float()
                nxt = cur
            ftgt, fvalid = tgt.flatten(0, 1), valid.flatten(0, 1)
            # attacks are rare (a swing in ~9% of windows, a crit or an axe swing in ~1%): unweighted, the head learns
            # to answer "no" (recall 3% at 40 min, Nov 26). Each positive is weighted by how rare it is (capped)
            base = (ftgt * fvalid).sum(0) / fvalid.sum(0).clamp(min=1.0)
            pos_w = ((1.0 - base) / base.clamp(min=1e-3)).clamp(1.0, a.predict_pos_cap)
    sim_s = time.time() - t0

    flat = {k: v.flatten(0, 1) for k, v in buf.items()}
    fadv, fret = adv.flatten(), ret.flatten()
    fsret = sret.flatten() if use_multi_critic else None
    kls, drifts, pred_stats = [], [], []
    for _ in range(EPOCHS):
        for idx in torch.randperm(T * N, device=env.dev).chunk(BATCHES):
            d, _ = ac.dist(flat["obs"][idx], flat["state"][idx], loops)
            logp = d.log_prob(flat["act"][idx]).sum(-1)
            with torch.no_grad():
                mu0, sd0 = flat["mu"][idx], flat["sd"][idx]
                kl = (torch.log(d.stddev / sd0) + (sd0**2 + (mu0 - d.mean) ** 2) / (2 * d.stddev**2) - 0.5).sum(-1).mean()
                kls.append(kl.item())
            ratio = (logp - flat["logp"][idx]).exp()
            pg = -torch.min(ratio * fadv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * fadv[idx]).mean()
            v = ac.value(flat["priv"][idx])
            v0 = flat["val"][idx]
            if use_multi_critic:
                sv = ac.style_value(flat["priv"][idx])
                sv0 = flat["sval"][idx]
            if it <= a.critic_warmup:  # only the critic learns: the policy must not move on a critic that is still wrong
                loss = (v - fret[idx]).square().mean()
                if use_multi_critic:
                    loss = loss + (sv - fsret[idx]).square().mean()
            else:
                vloss = torch.max((v - fret[idx]) ** 2, (v0 + (v - v0).clamp(-CLIP, CLIP) - fret[idx]) ** 2).mean()
                if use_multi_critic:
                    svloss = torch.max((sv - fsret[idx]) ** 2, (sv0 + (sv - sv0).clamp(-CLIP, CLIP) - fsret[idx]) ** 2).mean()
                    vloss = vloss + svloss
                loss = pg + 1.0 * vloss - a.entropy * d.entropy().sum(-1).mean() + a.balance * ac.balance_loss() \
                    + a.anytime * ac.anytime_loss()
                if a.predict:  # the policy's own last hidden layer must carry what the opponent will do next
                    logit = ac.predict()
                    bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, ftgt[idx], weight=fvalid[idx], pos_weight=pos_w)
                    loss = loss + a.predict * bce
                    with torch.no_grad():
                        pr, y, w = torch.sigmoid(logit), ftgt[idx], fvalid[idx]
                        pred_stats.append(torch.stack([(w * y).sum(0), w.sum(0), (w * y * (pr > 0.5)).sum(0),
                                                       (w * (pr > 0.5)).sum(0), (w * ((pr > 0.5) == (y > 0.5))).sum(0)]))
                if anchor is not None:  # stay near the old policy's actions where the move is a walk
                    nu = robot.nu  # the joints only: the grips are free to change (closed by default, --grip-bias)
                    drift = ((d.mean[:, :nu] - flat["anchor"][idx][:, :nu]).square().mean(-1) * flat["walk"][idx]).mean()
                    loss = loss + a.anchor_weight * drift
                    drifts.append(drift.item())
                if a.caps_t > 0 or a.caps_s > 0:
                    loss = loss + caps_loss(idx, loops)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
            opt.step()
            if a.leg_std_min > 0 and hasattr(ac, "log_std"):  # opt-in (climb): keep exploring with the legs
                ac.log_std.data[:12].clamp_(min=float(torch.tensor(a.leg_std_min).log()))
            if a.std_ceil > 0 and hasattr(ac, "log_std"):
                ac.log_std.data.clamp_(max=float(torch.tensor(a.std_ceil).log()))
    if it > a.critic_warmup and kls:
        mean_kl = sum(kls) / len(kls)
        if mean_kl > 2.0 * KL:
            lr = max(a.lr_min, lr / 1.35)
        elif mean_kl < 0.5 * KL:
            lr = min(a.lr_max, lr * 1.35)
        for g in opt.param_groups:
            g["lr"] = lr

    amp_stats = None
    if amp_lib is not None and it > a.critic_warmup:
        fake_all = amp_buf.flatten(0, 1)
        valid_mask = amp_valid_buf.flatten() if amp_win5 else (buf["done"].flatten() < 0.5)
        if amp_win5 and a.mc_agile and amp_ag_buf is not None and not a.amp_all_zones:
            _f_flat = amp_fall_buf.flatten() if (amp_fall_buf is not None and a.recovery_mode and getattr(amp_lib, "_getup_all", None) is not None) else torch.zeros_like(valid_mask)
            flat_mask = valid_mask & ((~amp_ag_buf.flatten()) | _f_flat)
            if int(flat_mask.sum()) >= 2048:
                valid_mask = flat_mask
        fake_pool = fake_all[valid_mask] if valid_mask.any() else fake_all
        ag_pool = (amp_ag_buf.flatten(0, 1)[valid_mask] if valid_mask.any() else amp_ag_buf.flatten(0, 1)) if amp_speed_cond else None
        fall_pool = (amp_fall_buf.flatten(0, 1)[valid_mask] if valid_mask.any() else amp_fall_buf.flatten(0, 1)) if (amp_fall_buf is not None) else None
        n_d_steps = 2 if amp_win5 else 1
        for _ in range(n_d_steps):
            f_idx = torch.randint(0, len(fake_pool), (2048,), device=env.dev)
            fake_b = fake_pool[f_idx]
            if amp_win5:
                fake_ag = ag_pool[f_idx] if a.amp_all_zones else (ag_pool[f_idx] & (torch.rand(2048, device=env.dev) < 0.50))
                fake_gu = fall_pool[f_idx] if (fall_pool is not None and a.recovery_mode) else None
                real_tr, real_vx = amp_lib.sample_speed_matched(fake_b[:, -1], jump_mask=fake_ag, getup_mask=fake_gu)
                real_tr = real_tr + 0.05 * amp_lib.std * torch.randn_like(real_tr)
                real_vc = (real_vx + 0.12 * torch.randn(2048, device=env.dev)).clamp(0.0, 3.0)[:, None]
                real_b = torch.cat([real_tr, real_vc], dim=-1)
            elif amp_speed_cond:
                fake_ag = ag_pool[f_idx] & (torch.rand(2048, device=env.dev) < 0.50)
                real_tr = amp_lib.sample_speed_matched(fake_b[:, -1], jump_mask=fake_ag)
                real_tr = real_tr + 0.08 * amp_lib.std * torch.randn_like(real_tr)
                real_vc = (real_tr[:, VX_COL_68] + 0.12 * torch.randn(2048, device=env.dev)).clamp(0.0, 3.0)[:, None]
                real_b = torch.cat([real_tr, real_vc], dim=-1)
            else:
                real_b = amp_lib.sample(2048)
                real_b = real_b + 0.05 * amp_lib.std * torch.randn_like(real_b)
            d_loss, amp_stats = amp_disc.loss(real_b, fake_b)
            if (amp_stats["d_real"] - amp_stats["d_fake"]) < 0.85:
                amp_opt.zero_grad()
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(amp_disc.parameters(), 1.0)
                amp_opt.step()
        amp_stats["r"] = float(amp_disc.reward(fake_pool[:2048]).mean())

    # normalisers move only between iterations, so the data and the update see the same scaling
    ac.obs_norm.update(buf["obs"][:, :, -1]), ac.priv_norm.update(buf["priv"])
    total += T * N
    er, es = env.pop_stats()
    mins = (time.time() - t_start) / 60
    row = [it, total, round(mins, 2), int(T * N / (time.time() - t0)), round(er, 3), round(es, 2),
           round(ac.log_std.exp().mean().item(), 3), f"{lr:.2e}", round(sum(kls) / len(kls), 4),
           round(env.level.float().mean().item(), 3)]
    lv = env.level_by_kind()
    log.writerow(row + [round(v, 2) for v in lv.values()])
    if it % 10 == 0 or it == 1:
        if a.recovery_mode:
            _gu_col = torch.zeros_like(env.col, dtype=torch.bool)
            for _ci_l, _kn_l in enumerate(env.terrain.kinds):
                if _kn_l == "getup_recovery":
                    _gu_col |= (env.col == _ci_l)
            _gu_up = float((~env.is_fallen[_gu_col]).float().mean()) if bool(_gu_col.any()) else 0.0
            _gu_cnt = float(env.getup_count[_gu_col].float().mean()) if bool(_gu_col.any()) else 0.0
            _fm = float(torch.minimum(env.host_fmax[_gu_col], torch.full_like(env.host_fmax[_gu_col], 360.0 * env.assist_scale)).mean()) if (bool(_gu_col.any()) and hasattr(env, "host_fmax")) else 0.0
            print(f"          P13B: assist={env.assist_scale:.2f}  fmax={_fm:5.1f}N  getup_upright={100*_gu_up:4.1f}%  getup_done/ep={_gu_cnt:.2f}  fallen_all={100*float(env.is_fallen.float().mean()):4.1f}%", flush=True)
        print(f"it {it:5d}  {mins:6.1f} min  {row[3]:>7,} steps/s (sim {T * N / sim_s:,.0f})  return {er:7.3f}  "
              f"episode {es:5.1f} s  std {row[6]:.3f}  lr {lr:.1e}  level {row[9]:.2f} [" + " ".join(f"{v:.1f}" for v in lv.values()) + "]"
              f"  slip {env.terms.get('slip', 0):.2f} m/s  lift {env.terms.get('lift', 0) * 100:.0f} cm  air {env.terms.get('airborne', 0):.0%}", flush=True)
        if a.turn_cmds > 0:
            print(f"          turn: pivot yaw rate {env.terms.get('pivot_got', 0):+.2f} of {env.terms.get('pivot_req', 0):.2f} rad/s  "
                  f"action_rate_w {env.action_rate_w}  fine lin {env.terms.get('track_lin_fine', 0):.2f} "
                  f"ang {env.terms.get('track_ang_fine', 0):.2f}", flush=True)
        if amp_stats is not None:
            print(f"          AMP: r={amp_stats.get('r', 0):.3f}  d_real={amp_stats.get('d_real', 0):+.2f}  d_fake={amp_stats.get('d_fake', 0):+.2f}  gp={amp_stats.get('gp', 0):.3f}", flush=True)
        if caps_log:
            _ct = [v for k, v in caps_log if k == "t"]; _cs = [v for k, v in caps_log if k == "s"]
            print(f"          caps: temporal {sum(_ct) / max(1, len(_ct)):.4f}  spatial {sum(_cs) / max(1, len(_cs)):.4f}", flush=True)
            caps_log.clear()
        if hasattr(env, "ms_cnt") and float(env.ms_cnt) > 0:
            print(f"          applied act_rms all {float((env.ms_sum / env.ms_cnt).sqrt()):.4f}  walking "
                  f"{float((env.ms_walk / env.ms_wcnt.clamp(min=1)).sqrt()):.4f}  jerk {env.terms.get('jerk', 0):.3f}  "
                  f"action_rate {env.terms.get('action_rate', 0):.3f}", flush=True)
            env.ms_sum.zero_(); env.ms_cnt.zero_(); env.ms_walk.zero_(); env.ms_wcnt.zero_()
        if a.arena:
            st = env.pop_arena_stats()
            by = "  ".join(f"vs {k}: won {st['won_' + k]:.0%} skill {st['skill_' + k]:.2f}" for k in ("vanilla", "robot")
                           if st["won_" + k] == st["won_" + k])  # skip a kind with no fights (nan)
            by += "  " + "  ".join(f"{k} {st['won_' + k]:.0%}" for k in ("fighter", "dummy", "flee", "wander")
                                   if st.get("won_" + k) == st.get("won_" + k))
            print(f"          arena: won {st['won']:.0%}  opponent skill {st['skill']:.2f}  hits dealt {st['dealt']:.0f}  taken {st['taken']:.0f}"
                  f"  crits {st.get('crits', 0):.0f}  {by}" + (f"  engaged {st['engaged']:.0%}" if "engaged" in st else ""), flush=True)
            if a.swords:
                print("          swords (fighters won): " + "  ".join(f"{k} {st['won_' + k]:.0%}" for k in env.tier_names
                                                                      if st["won_" + k] == st["won_" + k]), flush=True)
            if a.players:
                from gameborn.pvp import HABITS
                sw = max(st["pvp_swings"], 1.0)
                print("          players (fighters won): " + "  ".join(f"{h} {st['won_vs_' + h]:.0%}" for h in HABITS
                                                                       if st["won_vs_" + h] == st["won_vs_" + h])
                      + f"  | its swings missed {st['pvp_whiffs'] / sw:.0%}, crits {st['pvp_crits']:.0f} (landed "
                      f"{st['pvp_crits_landed']:.0f}), axe swings {st['pvp_heavy']:.0f}, robot hits on its shield {st['pvp_blocked']:.0f}",
                      flush=True)
            if pred_stats:
                ps = torch.stack(pred_stats).sum(0)  # [pos, n, true pos, predicted pos, correct] x [swing, crit, axe]
                print("          predicts (next 0.4 s): " + "  ".join(
                    f"{name}: base {ps[0, j] / ps[1, j].clamp(min=1):.0%} precision {ps[2, j] / ps[3, j].clamp(min=1):.0%}"
                    f" recall {ps[2, j] / ps[0, j].clamp(min=1):.0%} acc {ps[4, j] / ps[1, j].clamp(min=1):.0%}"
                    for j, name in enumerate(("swing", "crit", "axe"))), flush=True)
            if amp_stats is not None:
                print(f"          amp: r {amp_stats['r']:.2f}  d_real {amp_stats['d_real']:+.2f}  d_fake {amp_stats['d_fake']:+.2f}  gp {amp_stats['gp']:.3f}", flush=True)
            if getattr(env, "combat_v2", False) and env.stroke_hits.sum() > 0:
                from gameborn.fmp import STROKE_NAMES
                sh = env.stroke_hits / env.stroke_hits.sum().clamp(min=1.0)
                print("          strokes: " + "  ".join(f"{STROKE_NAMES[k]} {sh[k]:.0%}" for k in range(6)), flush=True)
            if fmp_rew is not None and fmp_stats is not None:
                print(f"          fmp: r={fmp_stats['r']:.3f}  e={fmp_stats['err']:.4f}  ebar={fmp_stats['e_bar']:.4f}  frozen={fmp_stats['frozen']}", flush=True)
            if "g_held" in st:
                print(f"          grasp: held {st['g_held']:.0%}  2-hand {st['g_two_hand']:.0%}  drops {int(st['g_drops'])}  load_R {st['g_load_r']:.1f}N  load_L {st['g_load_l']:.1f}N", flush=True)
            if "v3_dodges" in st:
                print(f"          v3: dodges {int(st['v3_dodges'])}  ripostes {int(st['v3_ripostes'])}  arc {st['v3_arc']:.2f}m  ft {st['v3_ft']:+.3f}  hyst_steps {st['v3_steps_s']:.2f}/s", flush=True)
            if hasattr(env, "tact_sum"):
                ts = env.tact_sum
                bdraw = ts["bow_draw_sum"] / max(ts["bow_n"], 1.0)
                if a.climb_pvp:
                    print(f"          climb_pvp: climb_latch {int(ts['climb_latches'])}  climb_gain {ts['climb_gain_sum']:.1f}m  summits {int(ts.get('summits', 0))}  chase_hits_on_fleeing {int(ts.get('retreat_hits', 0))}", flush=True)
                else:
                    print(f"          tactical: arrows {int(ts['arrows_fired'])} (hit {int(ts['arrows_hit'])}, draw {bdraw:.2f}m)  throws {int(ts['throws'])} (tp {int(ts['teleports'])}, wind {int(ts['wind_boosts'])}, heal {int(ts['heals'])}, harm {int(ts['harms'])})  climb_latch {int(ts['climb_latches'])}  climb_gain {ts['climb_gain_sum']:.1f}m", flush=True)
                for k in ts:
                    ts[k] = 0.0
            if "p_fast" in st:
                print(f"          poise: sword hand fast {st['p_fast']:.0%} (out of reach {st['p_idle_swing']:.0%})  free hand "
                      f"{st['p_free_hand']:.2f} m/s  steps {st['p_steps_s']:.2f}/s  facing {st['p_facing']:.0%}", flush=True)
        elif a.routes:
            ok, prog, rows = env.pop_route_stats()
            print(f"          routes: goal reached {ok:.0%}, route covered {prog:.0%}, by row " + " ".join(f"{k}:{v:.0%}" for k, v in rows.items()), flush=True)
            if it % 50 == 0:
                print("          goal reached by family: " + "  ".join(f"{k} {v:.0%}" for k, v in env.pop_family_stats().items()), flush=True)
                for name, rows in env.pop_row_terms().items():
                    print(f"          {name:>12} by row " + " ".join(f"{k}:{v:.2f}" for k, v in rows.items()), flush=True)
                if hasattr(env, "sketch"):
                    print("          key contacts made: " + "  ".join(f"{k} {v:.0%}" for k, v in env.sketch.pop_stats().items()), flush=True)
                if drifts:
                    print(f"          drift from the anchor on walking moves: {sum(drifts) / len(drifts):.4f}", flush=True)
    if it % a.save_every == 0 or it == a.iters or mins > a.minutes:
        ckpt_path = out / f"model_{it}.pt"
        torch.save({"model": ac.state_dict(), "args": vars(a), "iter": it, "obs_version": OBS_VERSION}, ckpt_path)
        if a.keep_last > 0:
            saved = sorted(out.glob("model_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
            for old_f in saved[:-a.keep_last]:
                old_f.unlink(missing_ok=True)
    if mins > a.minutes:
        print(f"stopping at the {a.minutes}-minute limit", flush=True)
        break
print("done", flush=True)
