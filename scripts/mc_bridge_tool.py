#!/usr/bin/env python3
"""Quote-safe CLI tool for System-2 Agent controlling the live Paper 26.1.2 <-> MuJoCo bridge!

Commands (all positional, zero shell-quoting hazards!):
  observe                              - Inspect live world pos, inventory, milestones, air-exposed nearby blocks
  scan_area [radius]                   - Wider air-exposed scan (up to 28 blocks; no underground x-ray!)
  walk_to <x> <y> <z>                  - 3D A* + real-PD P28 walk/climb to block (x, y, z)
  explore <dir> [distance]             - Walk north/south/east/west/ne/nw/se/sw across real MC terrain
  mine_at <x> <y> <z>                  - Walk up & physically chop/mine real block (x, y, z) with P30
  dig_staircase <dir> [steps]          - Physically dig a 1x3 staircase down in east/west/north/south (stops on ore/lava!)
  place_block <type> <x> <y> <z>       - Physically place real block from inventory into Paper 26.1.2
  craft <recipe>                       - Craft oak_planks, sticks, crafting_table (2x2) or pickaxes/furnace/bucket/flint_and_steel (needs real placed crafting_table!)
  smelt <count>                        - Smelt raw_iron -> iron_ingot at real placed furnace (needs coal or planks fuel)
  use_bucket <scoop_water|cast_obsidian> <x> <y> <z>
  bridge_gap <dir> [length]            - Physically place cobblestone/dirt bridge blocks across water/lava/ravine
  fight_mob [mob_type]                 - Walk to nearest mob & physically fight with real free-body iron_sword (AMP, neq=0)
  ignite_portal <x> <y> <z>            - Ignite real 4x5 obsidian Nether Portal frame with flint_and_steel
  enter_portal <x> <y> <z>             - Physically walk through swirling purple portal into real world_nether!
  throw_ender_eye                      - Throw vanilla Eye of Ender (Overworld); returns compass/dir_xz bearing (no coords!), 20% shatter
  enter_end_portal <x> <y> <z>         - Physically enter activated End Portal into real world_the_end (Ender Dragon)!
  finish_and_export                    - Stop live Minecraft filming, build 15fps sheets & export summary JSON
"""
from __future__ import annotations

import os

import json
import sys
import urllib.error
import urllib.request


def parse_cli(argv: list[str]) -> tuple[str, dict]:
    if not argv:
        raise SystemExit("Usage: mc_bridge_tool.py <command> [args...]")
    cmd = argv[0].strip()
    rest = argv[1:]
    if len(rest) == 1 and rest[0].strip().startswith("{"):
        return cmd, json.loads(rest[0])
    if cmd in ("observe", "observe_world", "finish_and_export", "throw_ender_eye"):
        return cmd, {}
    if cmd == "scan_area":
        return cmd, {"radius": int(rest[0]) if rest else 24}
    if cmd in ("walk_to", "mine_at", "ignite_portal", "enter_portal", "place_ender_eye", "enter_end_portal"):
        return cmd, {"x": float(rest[0]), "y": float(rest[1]), "z": float(rest[2])}
    if cmd == "fight_mob":
        return cmd, {"mob_type": rest[0] if rest else "any"}
    if cmd == "explore":
        return cmd, {"direction": rest[0], "distance": int(rest[1]) if len(rest) > 1 else 10}
    if cmd in ("dig_staircase", "dig_staircase_up"):
        return cmd, {"direction": rest[0], "steps": int(rest[1]) if len(rest) > 1 else 6}
    if cmd == "pillar_up":
        return cmd, {"height": int(rest[0]) if rest else 4}
    if cmd == "place_block":
        return cmd, {"block_type": rest[0], "x": int(float(rest[1])), "y": int(float(rest[2])), "z": int(float(rest[3]))}
    if cmd == "craft":
        return cmd, {"recipe": rest[0]}
    if cmd == "smelt":
        return cmd, {"count": int(rest[0]) if rest else 3}
    if cmd == "use_bucket":
        return cmd, {"action": rest[0], "x": int(float(rest[1])), "y": int(float(rest[2])), "z": int(float(rest[3]))}
    if cmd == "bridge_gap":
        return cmd, {"direction": rest[0], "length": int(rest[1]) if len(rest) > 1 else 3}
    raise SystemExit(f"Unknown command '{cmd}'")


def main() -> None:
    argv = list(sys.argv[1:])
    url = os.environ.get("GB_BRIDGE_URL", "http://127.0.0.1:8766/tool")
    if len(argv) >= 2 and argv[0] == "--port":
        url = f"http://127.0.0.1:{int(argv[1])}/tool"
        argv = argv[2:]
    name, args = parse_cli(argv)
    payload = json.dumps({"name": name, "args": args}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
            print(body)
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    sys.exit(1)
            except Exception:
                pass
    except urllib.error.HTTPError as e:
        print(e.read().decode("utf-8", errors="replace"))
        sys.exit(1)
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"Bridge tool call failed: {e}"}))
        sys.exit(1)


if __name__ == "__main__":
    main()
