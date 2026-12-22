# Contributing

Feel free to fork, experiment locally, or open a PR.

Ideas if you want something to hack on:
- New Minecraft minigames or arenas (parkour races, 1v1 PvP, spleef) or bridging other 3D games into `gameborn/spec.py`
- Sim2real testing on physical Unitree G1/R1 hardware
- Looped policy tweaks or new vision/depth encoders in `experiments/svm_moe_v4/`
- Faster reactive planners over the HTTP API in [`SYSTEM2_API.md`](SYSTEM2_API.md)

Basic checks before opening a PR:
1. Keep robot physics parameters in `gameborn/spec.py` so CPU (`gameborn/cpu.py`) and GPU (`gameborn/gpu.py`) stay matched.
2. Run core tests:
   ```bash
   pytest tests/test_models.py tests/test_mc.py tests/test_commands.py
   ```
3. Don't commit checkpoints (`*.pt`, `*.onnx`), `.env` files, or private IPs.
