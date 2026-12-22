"""Walk a checkpoint through the game-side runner on flat ground and compare what it sees with the training env.

    python scripts/diag_runner.py runs/x/model_500.pt
"""
import math
import sys

import torch

from gameborn.env import LocoEnv, actor_obs, command_obs, height_scan
from gameborn.mc.data import mcdata
from gameborn.runner import PolicyRunner
from gameborn.spec import build
from gameborn.terrain import build_terrain
import math
from gameborn.env import FALL_HEIGHT, FALL_TILT_DEG  # training's fall rule

torch.set_num_threads(1)
ck = sys.argv[1]
t = build_terrain(mcdata(), levels=1, kinds=("flat",))
r = build("g1", boxes=t.boxes, floor=False)
run = PolicyRunner(r, ck, t.heights, t.cell, 3)
sx, sy, _ = (float(v) for v in t.spawn[0, 0])
for hd in (0.0, 0.8, 1.6, 3.1):
    run.reset(sx, sy, hd)
    fell = None
    for i in range(500):
        s = run.step((0.7 * math.cos(hd), 0.7 * math.sin(hd)), hd)
        if s["z"].item() - run.ground(s) < FALL_HEIGHT or s["grav"][0, 2].item() > -math.cos(math.radians(FALL_TILT_DEG)):
            fell = i
            break
    p = s["pos"][0]
    what = "ok" if fell is None else f"fell at step {fell}"
    print(f"runner heading {hd:.1f}: {what}, moved {math.hypot(p[0] - sx, p[1] - sy):.2f} m, "
          f"largest action {run.last_action.abs().max():.2f}")

# the same start in the batched env (CPU device): compare the first observation
env = LocoEnv(r, t, 1, "cpu", seed=0)
run.reset(sx, sy, 0.0)
env.sim.qpos[0] = torch.tensor(run.sim.qpos, dtype=torch.float32)
env.sim.qvel[0] = 0
env.facing[:], env.speed[:] = 0, 0.7
env.vel_w[:] = torch.tensor([[0.7, 0.0]])
env.last_action[:] = 0
o_env, _ = env._observe()
s = run.body()
o_run = actor_obs(s, command_obs(s, torch.tensor([[0.7, 0.0]]), torch.tensor([0.0])), run.last_action,
                  height_scan(run.heights, run.cell, s, run.grid, run.stand))
d = (o_env - o_run).abs()[0]
print(f"first observation: largest difference {d.max().item():.5f} at index {int(d.argmax())}; "
      f"scan range env {o_env[0, -91:].abs().max().item():.3f}, runner {o_run[0, -91:].abs().max().item():.3f}")
print(f"stand: model init z {r.init_qpos[2]:.3f}, runner z {run.sim.qpos[2]:.3f}, ground under it {run.ground(s):.3f}")

# step both from the same state with the policy's mean action and watch them part
state_e = run.ac.init_state(1, "cpu")
run.reset(sx, sy, 0.0)
env.sim.qpos[0] = torch.tensor(run.sim.qpos, dtype=torch.float32)
env.sim.qvel[0] = 0
env.last_action[:] = 0
env.steps[:] = 0
o, _ = env._observe()
env.hist[:] = o[:, None]
obs = env.hist.clone()
with torch.no_grad():
    for i in range(150):
        if i in (1, 2, 5):  # what each side is about to feed the policy
            sr = run.body()
            o_r = actor_obs(sr, command_obs(sr, torch.tensor([[0.7, 0.0]]), torch.tensor([0.0])), run.last_action,
                            height_scan(run.heights, run.cell, sr, run.grid, run.stand))
            dd = (obs[0, -1] - o_r[0]).abs()
            nd = (run.ac.obs_norm(obs[:, -1]) - run.ac.obs_norm(o_r)).abs()[0]
            sd = (state_e - run.state).abs().max().item()
            print(f"  before step {i + 1}: obs diff {dd.max().item():.6f} at {int(dd.argmax())}, after normalising "
                  f"{nd.max().item():.4f} at {int(nd.argmax())} (std there {run.ac.obs_norm.var[int(nd.argmax())].sqrt().item():.5f}), "
                  f"carried-state diff {sd:.5f}, history diff {(obs - run.hist).abs().max().item():.6f}")
        dist, state_e = run.ac.dist(obs, state_e, 3)
        obs, _, _, done, _ = env.step(dist.mean)
        s = run.step((0.7, 0.0), 0.0)
        if i in (0, 1, 4, 9, 24, 49, 99, 149):
            a_diff = (run.last_action - env.last_action).abs().max().item()
            q_diff = (torch.tensor(run.sim.qpos[7:], dtype=torch.float32) - env.sim.qpos[0, 7:]).abs().max().item()
            print(f"  step {i + 1:3d}: action diff {a_diff:.4f}, joint diff {q_diff:.4f} rad, env z {env.sim.qpos[0, 2].item():.3f}, runner z {run.sim.qpos[2]:.3f}")
        if done.any():
            print("  env episode ended at step", i + 1)
            break
