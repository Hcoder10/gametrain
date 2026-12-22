# Contributing to Gametrain

We want anyone with a laptop (or a single GPU) and a copy of Minecraft to be able to train, test, and break humanoid robotics policies in interactive worlds.

## Great Places to Jump In

1. **New Games & Arenas:** Add parkour courses, multiplayer minigames (1v1 PvP colosseums, Spleef, Sky-Parkour races), or bridge new voxel/3D games into the same `gameborn/spec.py` robot definition.
2. **Real Hardware (Sim2Real):** Test our CPU-fast (`7.2 ms`) policies on physical Unitree G1/R1 hardware, improve actuator/friction identification, or contribute safety wrappers.
3. **Looped Policy Architectures:** Experiment with recurrent/looped depth, adaptive compute per step, or depth/vision encoders under `experiments/svm_moe_v4/`.
4. **System-2 Planners:** Build faster reactive planners over the clean HTTP JSON interface in [`SYSTEM2_API.md`](SYSTEM2_API.md).

## Dev Workflow

1. Fork the repo and create a feature branch (`git checkout -b feat/your-idea`).
2. Follow **Rule Zero**: keep robot dynamics defined solely in `gameborn/spec.py` so CPU MuJoCo (`gameborn/cpu.py`) and GPU MuJoCo-Warp (`gameborn/gpu.py`) stay strictly identical.
3. Run tests before opening a PR:
   ```bash
   pytest tests/test_models.py tests/test_mc.py tests/test_commands.py
   ```
4. Never commit checkpoints (`*.pt`, `*.onnx`), secrets (`.env`), or private host IPs.
