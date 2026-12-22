"""Can a trained policy cross each kind of block terrain, in the game's sim (CPU MuJoCo, one robot, no action noise)?

    python scripts/eval_terrain.py runs/terrain_ink_a/model_900.pt [--loops 1 2 3] [--levels 0 2 4 6 7] [--jobs 16]

Each trial: stand at the tile centre, walk in a straight line for the tile edge. A pass is covering the distance
to the edge without falling. Eight trials per cell: eight compass directions with small start offsets.
"""
import argparse
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import math
from gameborn.env import FALL_HEIGHT, FALL_TILT_DEG  # training's fall rule

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--loops", type=int, nargs="*", default=[None])
p.add_argument("--levels", type=int, nargs="*", default=[0, 2, 4, 6, 7])
p.add_argument("--speed", type=float, default=0.7)
p.add_argument("--trials", type=int, default=8)
p.add_argument("--jobs", type=int, default=16)
p.add_argument("--seed", type=int, default=0, help="terrain seed (the training run's seed gives its own tiles)")
p.add_argument("--region", default=os.path.expanduser("~/mujocraft-envs/out/server-worldgen/world/dimensions/minecraft/overworld/region"))
p.add_argument("--json", default=None)
p.add_argument("--load", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="hidden force on the torso, newtons (x y z)")
p.add_argument("--blind", action="store_true", help="the ground scan reads zero")
p.add_argument("--glimpse", type=float, nargs=2, default=None, help="seconds the ground scan works, then seconds it is dark")

_T = {}


def _terrain(a):
    if "t" not in _T:
        from gameborn.mc.data import mcdata
        from gameborn.terrain import KINDS, build_terrain
        _T["t"] = build_terrain(mcdata(), levels=8, kinds=KINDS, region=Path(a.region), seed=a.seed)
    return _T["t"]


def cell(job):
    """All trials of one (loops, tile kind, level) cell."""
    a, loops, c, lvl = job
    import torch
    torch.set_num_threads(1)
    from gameborn.runner import PolicyRunner
    from gameborn.spec import BLOCK_METRES, build
    from gameborn.terrain import TILE
    terrain = _terrain(a)
    goal = TILE * BLOCK_METRES / 2 - 1.0
    half = TILE * BLOCK_METRES / 2 + 1.0
    sx, sy, _ = terrain.spawn[lvl, c]
    # only this tile's boxes (and a margin): the whole grid is slow to step on one core
    near = tuple(b for b in terrain.boxes if abs(b.center[0] - sx) - b.half[0] < half and abs(b.center[1] - sy) - b.half[1] < half)
    robot = build("g1", boxes=near, floor=False)
    run = PolicyRunner(robot, a.checkpoint, terrain.heights, terrain.cell, loops, load=tuple(a.load), blind=a.blind,
                       glimpse=tuple(a.glimpse) if a.glimpse else None)
    ok = falls = 0
    for t in range(a.trials):
        heading = 2 * math.pi * t / a.trials
        rng = np.random.default_rng(1000 * c + 10 * lvl + t)
        x0, y0 = sx + rng.uniform(-0.2, 0.2), sy + rng.uniform(-0.2, 0.2)
        run.reset(float(x0), float(y0), heading + rng.uniform(-0.15, 0.15))
        vel = (a.speed * math.cos(heading), a.speed * math.sin(heading))
        fell = reached = False
        for _ in range(int((goal / a.speed * 2.5 + 3) / robot.physics.control_dt)):
            s = run.step(vel, heading)
            pos = s["pos"][0]
            if s["z"].item() - run.ground(s) < FALL_HEIGHT or s["grav"][0, 2].item() > -math.cos(math.radians(FALL_TILT_DEG)):
                fell = True
                break
            if (pos[0].item() - x0) * math.cos(heading) + (pos[1].item() - y0) * math.sin(heading) >= goal:
                reached = True
                break
        ok += reached
        falls += fell
    return loops, c, lvl, ok, falls


if __name__ == "__main__":
    a = p.parse_args()
    kinds = _terrain(a).kinds
    jobs = [(a, loops, c, lvl) for loops in a.loops for c in range(len(kinds)) for lvl in a.levels]
    with Pool(a.jobs) as pool:
        done = pool.map(cell, jobs, chunksize=1)
    results = {}
    for loops in a.loops:
        table = {(c, lvl): (ok, f) for lp, c, lvl, ok, f in done if lp == loops}
        results[str(loops)] = {f"{kinds[c]}{c}@{lvl}": v for (c, lvl), v in table.items()}
        print(f"\nloops = {loops if loops else 'trained default'}   passes of {a.trials} (falls)")
        print(f"{'tile':16s}" + "".join(f"  level {l}" for l in a.levels))
        for c, kind in enumerate(kinds):
            print(f"{kind + str(c):16s}" + "".join(f"  {table[(c, l)][0]:2d} ({table[(c, l)][1]:d})  " for l in a.levels))
        print(f"total {sum(v[0] for v in table.values())}/{len(table) * a.trials} passed, {sum(v[1] for v in table.values())} falls")
    if a.json:
        json.dump(results, open(a.json, "w"), indent=1)
