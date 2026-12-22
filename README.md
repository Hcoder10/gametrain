# Gametrain

**Train real-physics humanoid robots inside live video games — and transfer them out to beat state-of-the-art robotics benchmarks.**

<p align="center">
  <img src="docs/images/hero_daylight_minecraft.jpg" width="49%" alt="Unitree G1 in bright vanilla Minecraft" />
  <img src="docs/images/hero_nether_arrival.jpg" width="49%" alt="Unitree G1 entering the Nether with zero teleports" />
</p>

Robotics labs spend months hand-crafting custom physics worlds to train humanoids. Game designers already spent 15+ years building rich, chaotic, interactive worlds — and Minecraft costs $30.

**Gametrain** bridges a full **29-DOF Unitree G1 humanoid** running real **MuJoCo rigid-body physics** (`neq = 0`, `0.000 N` assist, zero teleports, real PD joint torques, real free-body tool grasps) straight into a **live vanilla PaperMC 26.1.2 Minecraft server**, and pairs it with **small looped-transformer / Looped-MoE control policies** that train in under an hour and run in **7.2 ms on a regular CPU**.

---

## Key Results (All Verified JSONs Included in `benchmarks/`)

### 1. Minecraft-Only Get-Up Crushes HoST (RSS '25) on Non-Minecraft Terrain

Getting up inside Minecraft is brutally hard because the robot falls across sharp block edges, ledges, and corners instead of flat lab floors. We trained a posture-adaptive get-up controller **exclusively on blocky Minecraft falls**, then evaluated it zero-shot on **112 unseen non-Minecraft falls** (smooth continuous slopes & jagged uneven rubble) head-to-head against [HoST (RSS '25)](benchmarks/getup_h2h_v2.json):

<p align="center">
  <img src="docs/images/host_vs_gametrain_24deg.jpg" width="88%" alt="HoST tumbling upside-down vs Gametrain standing upright on a 24 degree unseen slope" />
</p>

<p align="center">
  <img src="docs/images/chart_getup_vs_host.png" width="88%" alt="Get-up benchmark chart vs HoST" />
</p>

| Benchmark (`benchmarks/getup_h2h_v2.json`) | HoST (Baseline) | Gametrain (MC-Only) | Gain |
|---|---:|---:|---:|
| **All 112 unseen non-Minecraft falls** | 84% (94/112, 18 fails) | **99% (111/112, 1 fail)** | **18× fewer failures** |
| **Smooth ramps (10°–22°, never in MC)** | 56% (9/16) | **100% (16/16)** | **+44 pts** |
| **Steep ramps (24°–32°, never in MC)** | 17% (2/12) | **92% (11/12)** | **5.5× higher** |
| **Stay standing 3+ sec on 10°–22° ramps** | 0% (0/16) | **56% (9/16)** | **0 → 56%** |
| **Completely blindfolded** | — | **96%** | Pure proprioception |

---

### 2. Looped-MoE Brain vs. SuperVisualMimic (40 Unseen Parkour Courses)

Swapping in a compact looping policy architecture (`experiments/svm_moe_v4/`) dramatically improves both sample efficiency and real-world disturbance robustness on the official SuperVisualMimic parkour suite (`benchmarks/h2h_55m_vs_55m.json`, `benchmarks/h2h_best_vs_best.json`):

<p align="center">
  <img src="docs/images/chart_looped_moe_vs_svm.png" width="88%" alt="Looped-MoE vs SuperVisualMimic parkour benchmark" />
</p>

| Test Suite | SuperVisualMimic | Gametrain Looped-MoE | Delta |
|---|---:|---:|---:|
| **Same 55 min of training** | 50.0% | **89.0%** | **+39.0 pts** |
| **Standard unseen courses** *(SVM trained 38% longer: 77m vs 56m)* | 83.8% | **91.2%** | **+7.5 pts** |
| **Vision / camera blackouts** | 85.0% | **97.5%** | **+12.5 pts** |
| **Action lag (1-step)** | 60.0% | **80.0%** | **+20.0 pts** |
| **Height shifts (0.85×)** | 62.5% | **82.5%** | **+20.0 pts** |
| **Random external pushes** | 70.0% | **82.5%** | **+12.5 pts** |

---

### 3. Minecraft Fine-Tuning Transfers *Outside* Minecraft + Runs in 7.2 ms on CPU

Fine-tuning inside Minecraft improves generalization on **non-Minecraft parkour** — especially after bolting heavier dexterous robot hands (`+0.42 kg` Revo2 hands) onto the Unitree G1 (`benchmarks/svm_revo2_matrix.json`, `benchmarks/svm_bare_matrix.json`):

<p align="center">
  <img src="docs/images/chart_minecraft_transfer.png" width="88%" alt="Minecraft out-of-domain transfer chart" />
</p>

- **Unseen non-Minecraft courses (with real hands):** `79%` (SVM orig) → `83%` (Pre-MC) → **`86%` (After MC)** (`35%` fewer failures).
- **Accuracy lost when bolting on `+0.42 kg` real hands:** `-6.0 pts` (Pre-MC) vs `-4.5 pts` (SVM) vs **`-1.5 pts` (After MC)** (**4× smaller drop**).
- **Constrained 1-block unguarded beams & stairs (with Revo2 hands):** `13.9%` (SVM, `63.2%` cliff falls) → **`67.4%` (Gametrain v6b, `13.9%` cliff falls)** (**~5× higher**).
- **Runtime speed:** **`7.2 ms` per control step on a regular CPU** — zero GPU required for deployment.

---

### 4. Live Zero-Cheat Vanilla Minecraft Survival (Empty-Handed → The Nether)

Running purely on 29-DOF MuJoCo physics (`neq = 0`, `0.000 N` assist) bridged into a live PaperMC 26.1.2 server, our Unitree G1 spawned empty-handed in a sunny meadow, chopped trees, crafted a crafting table and furnace, mined cobblestone and iron ore, smelted iron, crafted an iron pickaxe, iron sword, bucket, and flint & steel, mined 11 real diamonds, built a 42-block staircase up to an underground aquifer to scoop water, cast all 10 obsidian blocks of a 4×5 Nether Portal, lit it with flint & steel, and walked through into the Nether.

---

## Quickstart (Run Locally in 5 Minutes)

### 1. Install

Requires **Python 3.12** (CPU inference works on any laptop; GPU training uses `mujoco-warp` / CUDA):

```bash
git clone https://github.com/Hcoder10/gametrain.git
cd gametrain
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

### 2. Fetch Robot Assets & Minecraft Collision Data

Robot meshes (`unitree_g1`, BSD-3) come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and are not vendored in git:

```bash
# Place MuJoCo Menagerie's unitree_g1 folder at assets/robots/g1/
python scripts/fetch_mcdata.py
```

### 3. Verify CPU / GPU Physics Parity & Tests

**Rule Zero:** `gameborn/spec.py` is the single source of truth for timestep, solver, friction, PD gains, action scale, and limits so CPU MuJoCo (`gameborn/cpu.py`) and GPU MuJoCo-Warp (`gameborn/gpu.py`) agree to `1e-5 rad`:

```bash
pytest tests/test_models.py tests/test_mc.py tests/test_commands.py
```

### 4. Train Policies Locally

```bash
# Train the Looped-MoE parkour policy (beats SuperVisualMimic in ~55 min on 1 GPU)
python -m experiments.svm_moe_v4.train_v4 --help

# Evaluate head-to-head parkour benchmarks on CPU
python -m experiments.svm_moe_v4.eval_v4 --help

# Train Minecraft-only get-up recovery (beats HoST RSS '25 zero-shot on slopes & rubble)
python scripts/train_host_getup.py --help

# Train real-contact tool manipulation (axe/pickaxe/sword, neq=0)
python scripts/train_w4_amp_tools.py --help
```

### 5. Bridge a Real-Physics Humanoid into Live Minecraft (PaperMC 26.1.2)

1. Build the PaperMC plugin (`Java 21`):
   ```bash
   cd plugin && ./gradlew build
   ```
   Copy `plugin/build/libs/gameborn-*.jar` into your Paper 26.1.2 server's `plugins/` folder.
2. Launch the MuJoCo ↔ Minecraft survival bridge:
   ```bash
   python -m gameborn.mc_bridge_survival --help
   ```
3. Control or inspect the robot via the clean HTTP JSON API documented in [`SYSTEM2_API.md`](SYSTEM2_API.md), or CLI helper `scripts/mc_bridge_tool.py`:
   ```bash
   python scripts/mc_bridge_tool.py --port 8766 observe
   ```

---

## Repository Map

```text
gametrain/
├── gameborn/                 # Core Python package (single robot spec, CPU & Warp sims,
│   ├── spec.py               #   exact Minecraft 26.1 collision boxes, models, real-tool
│   ├── cpu.py / gpu.py       #   AMP, live survival bridge mc_bridge_survival.py)
│   ├── models.py             #   Looped Transformer / MoE / MLP policy architectures
│   └── mc_bridge_survival.py #   Full MuJoCo <-> PaperMC 26.1.2 zero-cheat bridge
├── experiments/
│   ├── svm_moe_v4/           # Looped-MoE parkour training, eval & CPU bridge adapter
│   ├── svm_moe_v3/           # Solid-contact MuJoCo-Warp sim & depth ego-map camera
│   ├── svm_moe/              # Stage 1/2 SHAC & voxel terrain primitives
│   └── supervisualmimic/     # Official SuperVisualMimic baseline & comparison harness
├── plugin/                   # PaperMC 26.1.2 Java plugin (GamebornPlugin, 3D G1 mesh pack)
├── scripts/                  # Curated training, evaluation, and live-stack launchers
├── benchmarks/               # Verified raw JSON outputs for every chart & table above
├── streaming/                # Optional Twitch/YouTube live overlay, chat TTS & 9:16 auto-clipper
├── docs/                     # Architecture docs, command API, mesh protocol & charts
├── tests/                    # Unit & physics-parity test suite
└── SYSTEM2_API.md            # High-level planner HTTP API for autonomous survival
```

---

## Roadmap

- [ ] **Real Physical Unitree G1 Sim2Real:** Deploy CPU-fast (`7.2 ms`) locomotion, get-up, and parkour policies onto a physical G1.
- [ ] **Public Multiplayer Minigame Server:** Open live Parkour Races & 1v1 PvP Colosseum where anyone can join Minecraft and race or fight the real-physics humanoid.
- [ ] **Pretrained Checkpoint Release:** Publish Hugging Face weights for Looped-MoE parkour, ANY-Stuck get-up, and Real-Tool AMP so anyone can run live Minecraft inference in 60 seconds with zero training.
- [ ] **More Games:** Extend the same game-to-MuJoCo bridge beyond Minecraft.

## License

MIT — see [`LICENSE`](LICENSE). Contributions, forks, and local experiments are very welcome (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).
