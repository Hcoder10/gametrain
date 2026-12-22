# gametrain

Training real-physics Unitree G1 humanoids inside live Minecraft, then testing how well those policies hold up outside the game.

<p align="center">
  <img src="docs/images/hero_daylight_minecraft.jpg" width="49%" alt="Unitree G1 in vanilla Minecraft" />
  <img src="docs/images/hero_nether_arrival.jpg" width="49%" alt="Unitree G1 entering the Nether" />
</p>

Most robotics projects spend weeks or months building custom simulators just to get enough terrain variety for RL. Minecraft costs $30 and already has cliffs, caves, narrow ledges, trees, water, lava, and real level geometry.

Gametrain connects a 29-DOF Unitree G1 running full MuJoCo physics (`neq = 0`, no force assists, no teleports, real PD joint torques, free-body tools) straight into a live vanilla PaperMC 26.1.2 server. It also tests small looped neural networks (looped transformer / Looped-MoE policies) that train in under an hour and run in 7.2 ms on a regular CPU.

## Results

Raw JSON outputs for every number below are in [`benchmarks/`](benchmarks/).

### 1. Getting up on unseen terrain (trained only in Minecraft vs. HoST)

Falling in Minecraft is way messier than falling on a flat lab floor. The robot lands across block corners, ledges, and tight shafts. I trained a get-up policy only on blocky Minecraft falls, then tested it on 112 new non-Minecraft falls (smooth ramps and uneven rubble) against [HoST (RSS '25)](benchmarks/getup_h2h_v2.json).

<p align="center">
  <img src="docs/images/host_vs_gametrain_24deg.jpg" width="88%" alt="HoST vs Gametrain on a 24 degree slope" />
</p>

<p align="center">
  <img src="docs/images/chart_getup_vs_host.png" width="88%" alt="Get-up results vs HoST" />
</p>

| Test (`benchmarks/getup_h2h_v2.json`) | HoST | Gametrain (MC-only) | Diff |
|---|---:|---:|---:|
| All 112 non-Minecraft falls | 84% (94/112, 18 fails) | **99% (111/112, 1 fail)** | 18x fewer fails |
| Smooth ramps (10-22 deg, never in MC) | 56% (9/16) | **100% (16/16)** | +44 pts |
| Steep ramps (24-32 deg, never in MC) | 17% (2/12) | **92% (11/12)** | 5.5x higher |
| Stay upright 3+ sec on 10-22 deg ramps | 0% (0/16) | **56% (9/16)** | 0 to 56% |
| Blindfolded (proprioception only) | - | **96%** | - |

### 2. Looped-MoE parkour vs. SuperVisualMimic (40 unseen courses)

Swapping in a small looping policy (`experiments/svm_moe_v4/`) helped a lot on both training speed and disturbance robustness on the SuperVisualMimic benchmark (`benchmarks/h2h_55m_vs_55m.json`, `benchmarks/h2h_best_vs_best.json`).

<p align="center">
  <img src="docs/images/chart_looped_moe_vs_svm.png" width="88%" alt="Looped-MoE vs SuperVisualMimic" />
</p>

| Test | SuperVisualMimic | Gametrain Looped-MoE | Diff |
|---|---:|---:|---:|
| Same 55 min of training | 50.0% | **89.0%** | +39.0 pts |
| Standard unseen courses *(SVM trained 77m vs 56m)* | 83.8% | **91.2%** | +7.5 pts |
| Camera blackouts | 85.0% | **97.5%** | +12.5 pts |
| 1-step action lag | 60.0% | **80.0%** | +20.0 pts |
| Height shifts (0.85x) | 62.5% | **82.5%** | +20.0 pts |
| Random pushes | 70.0% | **82.5%** | +12.5 pts |

### 3. Transfer outside Minecraft + CPU speed

Fine-tuning in Minecraft also helped on non-Minecraft parkour courses, especially after bolting heavier dexterous hands (+0.42 kg Revo2) onto the G1 (`benchmarks/svm_revo2_matrix.json`, `benchmarks/svm_bare_matrix.json`).

<p align="center">
  <img src="docs/images/chart_minecraft_transfer.png" width="88%" alt="Minecraft transfer outside Minecraft" />
</p>

- Unseen non-Minecraft courses with Revo2 hands: 79% (SVM) -> 83% (Pre-MC) -> **86% (After MC)** (35% fewer fails)
- Accuracy lost from adding +0.42 kg hands: -6.0 pts (Pre-MC) vs -4.5 pts (SVM) vs **-1.5 pts (After MC)** (4x smaller drop)
- Tight 1-block unguarded beams and stairs with Revo2 hands: 13.9% (SVM, 63.2% cliff falls) -> **67.4% (Gametrain v6b, 13.9% cliff falls)**
- Inference time: **7.2 ms on a regular CPU** (no GPU needed at runtime)

### 4. Live vanilla Minecraft survival run

Running purely on MuJoCo physics (`neq = 0`, 0.000 N assist) bridged into PaperMC 26.1.2, the G1 spawned empty-handed, chopped trees, placed a crafting table and furnace, mined stone and iron ore, smelted iron, crafted an iron pickaxe, iron sword, bucket, and flint & steel, mined 11 diamonds, built a 42-block staircase up to an underground aquifer to scoop a water bucket, cast all 10 obsidian blocks of a Nether portal, lit it, and walked into the Nether.

## Running locally

Needs Python 3.12. CPU eval and inference work on a normal laptop; GPU training uses `mujoco-warp` / CUDA.

### 1. Setup

```bash
git clone https://github.com/Hcoder10/gametrain.git
cd gametrain
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

### 2. Robot files and Minecraft collision data

Unitree G1 robot XML/meshes come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`unitree_g1`, BSD-3) and are not checked into git. Drop `unitree_g1` into `assets/robots/g1/`, then pull block collision shapes:

```bash
python scripts/fetch_mcdata.py
```

### 3. Tests

`gameborn/spec.py` is the single place that defines timestep, solver, friction, PD gains, action scale, and joint limits so CPU MuJoCo (`gameborn/cpu.py`) and GPU MuJoCo-Warp (`gameborn/gpu.py`) stay in sync to `1e-5 rad`.

```bash
pytest tests/test_models.py tests/test_mc.py tests/test_commands.py
```

### 4. Training and eval

```bash
# Looped-MoE parkour (~55 min on 1 GPU)
python -m experiments.svm_moe_v4.train_v4 --help
python -m experiments.svm_moe_v4.eval_v4 --help

# Minecraft-only get-up recovery
python scripts/train_host_getup.py --help

# Real-contact tool manipulation (axe/pickaxe/sword, neq=0)
python scripts/train_w4_amp_tools.py --help
```

### 5. Live Minecraft bridge (PaperMC 26.1.2)

Build the Paper plugin (Java 21):

```bash
cd plugin && ./gradlew build
```

Copy `plugin/build/libs/gameborn-*.jar` into your Paper 26.1.2 `plugins/` directory, then start the bridge:

```bash
python -m gameborn.mc_bridge_survival --help
```

High-level planner / HTTP API docs are in [`SYSTEM2_API.md`](SYSTEM2_API.md), and you can send commands from the CLI with:

```bash
python scripts/mc_bridge_tool.py --port 8766 observe
```

## Repo layout

```text
gametrain/
├── gameborn/                 # Core sim, spec.py, CPU/Warp envs, models, live MC bridge
├── experiments/
│   ├── svm_moe_v4/           # Looped-MoE parkour training, eval, and CPU bridge adapter
│   ├── svm_moe_v3/           # MuJoCo-Warp solid-contact sim and depth ego-map camera
│   ├── svm_moe/              # Stage 1/2 SHAC and voxel terrain code
│   └── supervisualmimic/     # SuperVisualMimic baseline and comparison harness
├── plugin/                   # PaperMC 26.1.2 Java plugin + 3D G1 mesh pack server
├── scripts/                  # Training, eval, and live stack scripts
├── benchmarks/               # Raw JSON benchmark outputs
├── streaming/                # Optional Twitch/YouTube overlay, chat TTS, and 9:16 auto-clipper
├── docs/                     # Design notes, command API, mesh protocol, charts
├── tests/                    # Unit and CPU/GPU parity tests
└── SYSTEM2_API.md            # HTTP JSON API for high-level planners
```

## What's next

- [ ] Test these policies on a real physical Unitree G1
- [ ] Put up a public Minecraft minigame server (parkour races / 1v1 PvP) where people can play against the G1 live
- [ ] Upload pretrained checkpoints to Hugging Face so anyone can run live Minecraft inference without training first
- [ ] Try bridging other games besides Minecraft

## License

MIT ([`LICENSE`](LICENSE)). PRs, forks, and local experiments are welcome, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
