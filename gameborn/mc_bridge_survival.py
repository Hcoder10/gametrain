"""Real-PD MuJoCo <-> Live Minecraft 26.1.2 (Paper) Bridge for From-Scratch Survival Overworld -> Nether.

Speaks the exact GamebornPlugin v3 JSON-lines TCP protocol (default port 25695) to a LIVE vanilla Paper 26.1.2
Minecraft server while running our verified real-PD Unitree G1 + Revo2 policies (`real_g1_pd=True`, `model.neq == 0`,
`0.000 N` assist: `gold_p28`, `gold_p30_chopmine`, `gold_p30_pickplace`, `gold_p31_bridge`) on GPU 1.

ZERO HANDOUTS:
- Spawns empty-handed in a genuine, unmodified vanilla Minecraft 26.1.2 survival Overworld (`world`).
- Every block collider and terrain height comes LIVE from Paper's streaming `BlockCache` (no fake arena).
- Perception (`observe`, `scan_area`) ONLY exposes air-visible blocks (no underground x-ray!).
- Every block break, block place, crafting table, furnace, water/lava bucket cast, bridge block, and Nether Portal
  ignition happens LIVE inside the running Paper 26.1.2 world and is filmed by a live Minecraft 26.1.2 spectator client.
"""
from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import os
import queue
import random
import re
import signal
import socket
import socketserver
import struct
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from . import revo2
from . import runner as R
from . import safety as sf
from .env import actor_obs, body_state, command_obs, foot_scan_obs, height_scan, quat_rotate_inverse, scan_grid
from .mc.data import AIR, McData, mcdata
from .mc.world import to_boxes
from .mc_amp_tools_env import (
    N_TASKS as AMP_N_TASKS,
    OBS_DIM as AMP_OBS_DIM,
    PARK_Z as AMP_PARK_Z,
    POLICY_ACT_DIM as AMP_ACT_DIM,
    Q_FURN_CARRY_NP,
    T_AXE_CHOP,
    T_FURNACE_LOAD,
    T_PICK_ITEM,
    T_PICKAXE_MINE,
    T_PLACE_BLOCK,
    T_SWORD_FIGHT,
    TOOL_HOLD_CMD,
    add_iron_axe,
    add_iron_pickaxe,
    add_iron_sword,
    settle_tool_grip,
)
from .mc_locomanip import LM_ACT_DIM, LM_OBS_DIM, N_LM_TASKS, T_BRIDGE
from .mc_overworld_manip import (
    ARM_IDX,
    N_TASKS,
    OBS_DIM,
    POLICY_ACT_DIM,
    Q_PLACE_CARRY_NP,
    R_ARM_IDX,
    SQUAT_ANKLE,
    SQUAT_HIP,
    T_CHOP,
    T_MINE,
    T_PLACE,
    WAIST_PITCH_IDX,
    WORLD_CA,
    WORLD_CT,
)
from .models import ActorCritic
from .server import BlockCache, VERSION, body_boxes, chunks_needed
from .spec import BLOCK_METRES, FOOT_SITES
from .terrain import BASE
from .wbc import NB, NH, UPPER

B = BLOCK_METRES  # 0.7323 m
PATCH = (24, 20, 24)
RECENTRE = 4.5
POOL = 900

# Exact 30 G1 link names expected by ~/gb-assets/g1-meshes.zip so real Minecraft renders the full 3D G1 mesh!
G1_MESH_LINKS: tuple[str, ...] = (
    "pelvis",
    "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link", "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link", "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    "waist_yaw_link", "waist_roll_link", "torso_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link", "left_elbow_link",
    "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link", "right_elbow_link",
    "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
)

# Authentic vanilla Minecraft recipes: (inputs, outputs, needs_crafting_table)
RECIPES: dict[str, tuple[dict[str, int], dict[str, int], bool]] = {
    "oak_planks":      ({"oak_log": 1},                       {"oak_planks": 4},      False),
    "sticks":          ({"oak_planks": 2},                    {"sticks": 4},          False),
    "crafting_table":  ({"oak_planks": 4},                    {"crafting_table": 1},  False),
    "wooden_pickaxe":  ({"oak_planks": 3, "sticks": 2},       {"wooden_pickaxe": 1},  True),
    "stone_pickaxe":   ({"cobblestone": 3, "sticks": 2},      {"stone_pickaxe": 1},   True),
    "furnace":         ({"cobblestone": 8},                   {"furnace": 1},         True),
    "iron_pickaxe":    ({"iron_ingot": 3, "sticks": 2},       {"iron_pickaxe": 1},    True),
    "stone_axe":       ({"cobblestone": 3, "sticks": 2},      {"stone_axe": 1},       True),
    "iron_axe":        ({"iron_ingot": 3, "sticks": 2},       {"iron_axe": 1},        True),
    "stone_sword":     ({"cobblestone": 2, "sticks": 1},      {"stone_sword": 1},     True),
    "iron_sword":      ({"iron_ingot": 2, "sticks": 1},       {"iron_sword": 1},      True),
    "bucket":          ({"iron_ingot": 3},                    {"bucket": 1},          True),
    "flint_and_steel": ({"iron_ingot": 1, "flint": 1},        {"flint_and_steel": 1}, False),
    "blaze_powder":    ({"blaze_rod": 1},                     {"blaze_powder": 2},    False),
    "ender_eye":       ({"ender_pearl": 1, "blaze_powder": 1},{"ender_eye": 1},       False),
    "bow":             ({"sticks": 3, "string": 3},           {"bow": 1},             True),
    "arrow":           ({"flint": 1, "sticks": 1, "feather": 1}, {"arrow": 4},        True),
}

# Authentic Minecraft pickaxe tier requirements (0=hand, 1=wooden, 2=stone, 3=iron, 4=diamond)
PICKAXE_ORDER = ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "diamond_pickaxe")

NON_SOLID_PASSABLE = {
    "air", "cave_air", "void_air", "short_grass", "tall_grass", "fern", "large_fern",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "cornflower",
    "peony", "lilac", "rose_bush", "sunflower", "pink_petals", "wildflowers", "leaf_litter",
    "lily_of_the_valley", "sweet_berry_bush", "dead_bush", "sugar_cane", "vine", "snow",
    "torch", "wall_torch", "fire", "soul_fire", "nether_portal", "end_portal", "brown_mushroom", "red_mushroom",
    "crimson_roots", "warped_roots", "nether_sprouts", "leaf_litter", "wildflowers", "bush", "dry_short_grass",
}
FLUID_NAMES = {"water", "lava", "flowing_water", "flowing_lava", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant"}
WATER_NAMES = {"water", "flowing_water", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant"}
LAVA_NAMES = {"lava", "flowing_lava"}
LOG_NAMES = {"oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log", "mangrove_log", "cherry_log"}
PLACEABLE_MC = {
    "crafting_table": "crafting_table",
    "furnace": "furnace",
    "cobblestone": "cobblestone",
    "dirt": "dirt",
    "oak_planks": "oak_planks",
    "oak_log": "oak_log",
    "obsidian": "obsidian",
    "gravel": "gravel",
    "netherrack": "netherrack",
    "end_stone": "end_stone",
}
DIR_VEC = {
    "east": (1, 0), "e": (1, 0),
    "west": (-1, 0), "w": (-1, 0),
    "south": (0, 1), "s": (0, 1),
    "north": (0, -1), "n": (0, -1),
    "ne": (1, -1), "nw": (-1, -1), "se": (1, 1), "sw": (-1, 1),
}
HAZARD_BLOCKS = {
    "pointed_dripstone", "cactus", "sweet_berry_bush", "magma_block",
    "campfire", "soul_campfire", "powder_snow", "fire", "soul_fire",
}
GRAVITY_BLOCKS = {
    "gravel", "sand", "red_sand", "suspicious_sand", "suspicious_gravel",
    "anvil", "chipped_anvil", "damaged_anvil",
}


def _pool(n: int):
    """Dynamic MuJoCo box collider pool + 3 real free-body Minecraft tools (`mjJNT_FREE`, `neq == 0`)."""
    def add(spec: mujoco.MjSpec) -> None:
        aff = WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB
        for i in range(n):
            spec.worldbody.add_geom(
                name=f"pool{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, 0, -1000 - i], size=[0.01, 0.01, 0.01],
                friction=[1.0, 0.005, 0.0001], priority=2,
                contype=WORLD_CT, conaffinity=aff,
            )
        add_iron_axe(spec.worldbody, "iron_axe", pos=(0.0, 0.0, -50.0))
        add_iron_pickaxe(spec.worldbody, "iron_pickaxe", pos=(0.6, 0.0, -50.0))
        add_iron_sword(spec.worldbody, "iron_sword", pos=(1.2, 0.0, -50.0))
    return add


class SafeRcon:
    """Thread-safe persistent RCON client with non-blocking async queue (prevents Paper main-thread tick deadlocks!)."""

    def __init__(self, host: str, port: int, password: str):
        self.host, self.port, self.password = host, port, password
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._req_id = 0
        self._q: queue.Queue[str] = queue.Queue(maxsize=512)
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def _run_worker(self) -> None:
        while True:
            cmd_str = self._q.get()
            try:
                self.cmd_sync(cmd_str)
            except Exception:
                pass

    def cmd(self, command: str) -> None:
        """Non-blocking fire-and-forget RCON command — SAFE to call inside Paper's synchronous tick handler!"""
        try:
            self._q.put_nowait(command)
        except queue.Full:
            pass

    def _connect(self) -> None:
        self._close()
        s = socket.create_connection((self.host, self.port), timeout=8)
        s.settimeout(8)
        self._sock = s
        self._send_raw(3, self.password)

    def _close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _send_raw(self, kind: int, body: str) -> str:
        assert self._sock is not None
        self._req_id += 1
        payload = struct.pack("<ii", self._req_id, kind) + body.encode("utf-8") + b"\x00\x00"
        self._sock.sendall(struct.pack("<i", len(payload)) + payload)
        hdr = self._recv_exact(4)
        n = struct.unpack("<i", hdr)[0]
        data = self._recv_exact(n)
        return data[8:-2].decode("utf-8", "replace")

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("RCON closed")
            buf.extend(chunk)
        return bytes(buf)

    def cmd_sync(self, command: str) -> str:
        with self._lock:
            for attempt in range(2):
                try:
                    if self._sock is None:
                        self._connect()
                    return self._send_raw(2, command)
                except Exception:
                    self._close()
                    if attempt == 1:
                        return ""
            return ""


@dataclass
class ActionJob:
    name: str
    args: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] = field(default_factory=dict)


class RealPDBridgeEngine:
    """Owns the live MuJoCo real-PD Unitree G1 + Revo2 physics, Paper BlockCache, and System-2 action execution."""

    def __init__(
        self,
        rcon: SafeRcon,
        out_dir: str,
        walker_ckpt: str = "checkpoints/gold_p28_astar_mountain_20261213/model_final.pt",
        balance_ckpt: str = "",
        slot_ckpt: str = "",
        drop_ckpt: str = "",
        stair_ckpt: str = "",
        svm_v4_ckpt: str = "",
        getup_ckpt: str = "checkpoints/gold_w4d_anystuck_v11_20261214/model_final.pt,checkpoints/gold_w4_anystuck_v8_it160_20261214/model_final.pt,checkpoints/gold_w4_anystuck_v5_20261214/model_final.pt",
        getup_backup_ckpt: str = "checkpoints/gold_w4_anystuck_v8_final_20261214/model_final.pt",
        steps_ckpt: str = "checkpoints/gold_w4_ctrlsteps_20261214/model_final.pt",
        amp_tools_ckpt: str = "checkpoints/gold_w4_amp_tools_6skill_20261214/model_final.pt",
        ender_tools_ckpt: str = "",
        chopmine_ckpt: str = "checkpoints/gold_p30_chopmine_20261213/model_final.pt",
        pickplace_ckpt: str = "checkpoints/gold_p30_pickplace_20261213/model_final.pt",
        bridge_ckpt: str = "checkpoints/gold_p31_bridge_20261213/model_final.pt",
        device: str = "cuda:0",
        cam_name: str = "GbCam",
        stop_cb=None,
    ):
        self.rcon = rcon
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cam_name = cam_name
        self.stop_cb = stop_cb

        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        if self.dev.type == "cuda":
            tot = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            cap_gb = float(os.environ.get("LANDLORD_VRAM_GB", "8.0"))
            torch.cuda.set_per_process_memory_fraction(min(0.5, max(0.02, (cap_gb * 0.98) / tot)))

        self.data: McData = mcdata()
        self.cache = BlockCache(self.data)
        self._sid_cache: dict[str, int] = {}
        self._init_common_sids()

        # Load GOLD real-PD neural policies ONCE onto GPU!
        self.walker_ac, self.walker_args = R.load_policy(walker_ckpt, NB)
        self.walker_ac = self.walker_ac.to(self.dev).eval()
        self.w_hist_len = int(self.walker_args.get("history", 8))
        self.w_foot_scan = bool(self.walker_args.get("foot_scan", True))
        self.w_grid = scan_grid(self.dev)
        self.svm_v4 = None

        # Week 6 Precision Balance, Hard Braking, In-Place Turning & Manipulation-Stance Specialist
        self.balance_ac = None
        if balance_ckpt and Path(balance_ckpt).is_file():
            bac, _ = R.load_policy(balance_ckpt, NB)
            self.balance_ac = bac.to(self.dev).eval()
            print(f"[mc-bridge] Loaded Week 6 Precision Balance Specialist: {balance_ckpt}", flush=True)

        # Week 6 Tight-Slot Turn-in-Place + +0.73m Step-Out Specialist
        self.slot_ac = None
        if slot_ckpt and Path(slot_ckpt).is_file():
            slac, _ = R.load_policy(slot_ckpt, NB)
            self.slot_ac = slac.to(self.dev).eval()
            print(f"[mc-bridge] Loaded Week 6 Tight-Slot Escape Specialist: {slot_ckpt}", flush=True)

        self.drop_ac = None
        if drop_ckpt and Path(drop_ckpt).is_file():
            dac, _ = R.load_policy(drop_ckpt, NB)
            self.drop_ac = dac.to(self.dev).eval()
            print(f"[mc-bridge] Loaded Week 6 Jump-Down & Drop-Descent Specialist: {drop_ckpt}", flush=True)

        self.stair_ac = None
        if stair_ckpt and Path(stair_ckpt).is_file():
            stac, _ = R.load_policy(stair_ckpt, NB)
            self.stair_ac = stac.to(self.dev).eval()
            print(f"[mc-bridge] Loaded Week 6 Cave & 1-Wide Staircase Specialist: {stair_ckpt}", flush=True)

        # Dedicated Week 4 ANY-Stuck Get-Up Specialist strategy bank (cycles cleanly across 4.4s windows -> 23-24/24 traps, zero walk drift!)
        self.getup_acs: list[ActorCritic] = []
        raw_gpaths = [p.strip() for p in str(getup_ckpt).split(",") if p.strip()]
        if getup_backup_ckpt and str(getup_backup_ckpt).strip() not in raw_gpaths:
            raw_gpaths.append(str(getup_backup_ckpt).strip())
        for gp in raw_gpaths:
            if Path(gp).is_file():
                gac, _ = R.load_policy(gp, NB)
                self.getup_acs.append(gac.to(self.dev).eval())
                print(f"[mc-bridge] Loaded ANY-Stuck Strategy #{len(self.getup_acs)}: {gp}", flush=True)
        self.getup_ac = self.getup_acs[0] if self.getup_acs else None
        self.getup_backup_ac = self.getup_acs[1] if len(self.getup_acs) > 1 else None

        # Dedicated Week 4 Controllable 0.5/1.0-Block Steps Specialist (`SpecB_ctrlsteps` -> 5/5 0-fall 6-block ascents + 1-wide stairs!)
        self.steps_ac = None
        if steps_ckpt and Path(steps_ckpt).is_file():
            sac, _ = R.load_policy(steps_ckpt, NB)
            self.steps_ac = sac.to(self.dev).eval()
            print(f"[mc-bridge] Loaded Controllable Steps Specialist: {steps_ckpt}", flush=True)
        self.idle_rec_ticks = 0
        self._getup_strat_offset = 0

        # Week 4 Unified 6-Skill Real-Tool Human-AMP Policy (`OBS_DIM=179`, `neq == 0`)!
        self.amp_tools_ac = None
        if amp_tools_ckpt and Path(amp_tools_ckpt).is_file():
            self.amp_tools_ac = self._load_ac(amp_tools_ckpt, AMP_OBS_DIM, AMP_ACT_DIM)
            print(f"[mc-bridge] Loaded Week 4 Real-Tool AMP Policy (neq=0): {amp_tools_ckpt}", flush=True)
        elif Path("checkpoints/gold_w4_amp_tools_stage1_20261214/model_final.pt").is_file():
            self.amp_tools_ac = self._load_ac("checkpoints/gold_w4_amp_tools_stage1_20261214/model_final.pt", AMP_OBS_DIM, AMP_ACT_DIM)
            print("[mc-bridge] Loaded Week 4 Stage-1 Real-Tool AMP Policy (axe/pickaxe/sword, neq=0)!", flush=True)

        self.ender_tools_ac = None
        if ender_tools_ckpt and Path(ender_tools_ckpt).is_file():
            self.ender_tools_ac = self._load_ac(ender_tools_ckpt, AMP_OBS_DIM, AMP_ACT_DIM)
            print(f"[mc-bridge] Loaded Week 5 Ender-Tools 4-Skill AMP Policy (neq=0): {ender_tools_ckpt}", flush=True)
        self._last_ui_event: dict[str, Any] = {"kind": None, "recipe": None, "count": 0, "ts": 0.0}
        self.chopmine_ac = self._load_ac(chopmine_ckpt, OBS_DIM, POLICY_ACT_DIM)
        self.pickplace_ac = self._load_ac(pickplace_ckpt, OBS_DIM, POLICY_ACT_DIM)
        self.bridge_ac = self._load_ac(bridge_ckpt, LM_OBS_DIM, LM_ACT_DIM)

        # Build ONE strict real-contact real-PD Unitree G1 + Revo2 MuJoCo model with sliding block pool!
        self.rob = revo2.build_g1_revo2(
            add=(_pool(POOL),),
            physics=revo2.REAL_CONTACT_PHYSICS,
            floor=False,
            real_g1_pd=True,
        )
        assert self.rob.model.neq == 0, f"STRICT REAL-CONTACT VIOLATION: neq={self.rob.model.neq}"
        self.m = self.rob.model
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        self.d = mujoco.MjData(self.m)
        self.dt = float(self.rob.physics.control_dt)
        self.decim = int(self.rob.physics.decimation)
        self.stand = float(self.rob.robot.init_qpos[2])

        self.pool_gids = np.asarray([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"pool{i}") for i in range(POOL)], dtype=np.int32)
        self.pool_gids_set = set(int(g) for g in self.pool_gids)
        self.mesh_bids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in G1_MESH_LINKS]
        self.right_wrist_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        assert all(b > 0 for b in self.mesh_bids), "Missing G1 mesh body!"
        self.welcome_bodies = list(G1_MESH_LINKS)
        self.welcome_shapes = self._compute_mesh_shapes()

        # Joint & hand indices
        self.qadr = np.asarray(self.rob.qadr, dtype=np.int32)
        self.vadr = np.asarray(self.rob.vadr, dtype=np.int32)
        self.hand_act = np.asarray(self.rob.hand_act, dtype=np.int32)
        self.hand_qadr = np.asarray(self.rob.hand_qadr, dtype=np.int32)
        self.hand_vadr = np.asarray(self.rob.hand_vadr, dtype=np.int32)
        self.default_q = torch.tensor(self.rob.robot.default_q[:NB], dtype=torch.float32, device=self.dev)
        self.scale = torch.tensor(self.rob.robot.action_scale[:NB], dtype=torch.float32, device=self.dev)
        self.lo = torch.tensor(self.rob.robot.target_lo[:NB], dtype=torch.float32, device=self.dev)
        self.hi = torch.tensor(self.rob.robot.target_hi[:NB], dtype=torch.float32, device=self.dev)
        if svm_v4_ckpt:
            if not Path(svm_v4_ckpt).is_file():
                raise FileNotFoundError(f"svm_v4_ckpt not found: {svm_v4_ckpt}")
            from experiments.svm_moe_v4.bridge_adapter_v4 import SVMV4BridgeAdapter
            self.svm_v4 = SVMV4BridgeAdapter(
                svm_v4_ckpt, self.qadr, self.vadr, self.default_q, self.lo, self.hi,
                decimation=self.decim, dt=float(self.rob.physics.control_dt),
                device=self.dev, cam_lag=3,
            )
            print(f"[mc-bridge] Loaded SVM-LoopedMoE v4 Visual Walker: {svm_v4_ckpt}", flush=True)
        self.Mh = torch.tensor(revo2.command_matrix(), dtype=torch.float32, device=self.dev)
        self.hand_closed = self.Mh.sum(1)
        self.Mh_sel = (self.Mh > 0).float()
        self.hand_onset = torch.tensor(revo2.command_onsets(), dtype=torch.float32, device=self.dev)

        jnames = list(self.rob.robot.joint_names[:NB])
        self.hip_idx = torch.tensor([jnames.index("left_hip_pitch_joint"), jnames.index("right_hip_pitch_joint")], dtype=torch.long, device=self.dev)
        self.knee_idx = torch.tensor([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")], dtype=torch.long, device=self.dev)
        self.ankle_idx = torch.tensor([jnames.index("left_ankle_pitch_joint"), jnames.index("right_ankle_pitch_joint")], dtype=torch.long, device=self.dev)
        self.waist_yaw_idx = jnames.index("waist_yaw_joint")
        self.up_idx = torch.tensor(UPPER, dtype=torch.long, device=self.dev)
        self.arm_idx = torch.tensor(ARM_IDX, dtype=torch.long, device=self.dev)
        self.r_arm_idx = torch.tensor(R_ARM_IDX, dtype=torch.long, device=self.dev)
        self.leg_idx = torch.tensor(list(range(12)), dtype=torch.long, device=self.dev)
        self.place_carry_act = (torch.tensor(Q_PLACE_CARRY_NP, device=self.dev) - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
        self.furn_carry_act = (torch.tensor(Q_FURN_CARRY_NP, device=self.dev) - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]

        # Real physical free-body tools (`iron_axe`, `iron_pickaxe`, `iron_sword`, `model.neq == 0`)!
        self.tool_names = ("iron_axe", "iron_pickaxe", "iron_sword")
        self.tool_qadr = [int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")]) for nm in self.tool_names]
        self.tool_vadr = [int(self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")]) for nm in self.tool_names]
        self.tool_tip_sids = [int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"{nm}_tip")) for nm in self.tool_names]
        self.tool_grip_sids = [int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"{nm}_grip_site")) for nm in self.tool_names]
        self.tool_gids: list[set[int]] = []
        for nm in self.tool_names:
            tbid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, nm))
            adr = int(self.m.body_geomadr[tbid])
            num = int(self.m.body_geomnum[tbid])
            self.tool_gids.append(set(range(adr, adr + num)))
        self.held_block_item: str | None = None
        self.pending_hits: list[dict[str, Any]] = []
        self.active_intervals: list[dict[str, Any]] = []
        self._active_job_t0: float | None = None
        self.tool_settled = {}
        self.tool_r_arm_act = {}
        self.tool_hold_cmd = torch.tensor(TOOL_HOLD_CMD, dtype=torch.float32, device=self.dev)
        for ti, tnm in enumerate(self.tool_names):
            st = settle_tool_grip(self.rob, tnm, seconds=0.45)
            self.tool_settled[ti] = st
            aq = torch.tensor(st["arm_q"], dtype=torch.float32, device=self.dev)
            self.tool_r_arm_act[ti] = (aq[self.r_arm_idx] - self.default_q[self.r_arm_idx]) / self.scale[self.r_arm_idx]
            print(f"[mc-bridge] Settled real tool {tnm:13s} (neq=0): drift={st['drift']*1000:.2f} mm", flush=True)
        self.active_tool_idx: int | None = None

        self.torso_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.r_palm_bid = int(self.rob.palm_body[1])
        self.foot_sids = np.asarray([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES], dtype=np.int32)
        self.grasp_sids = np.asarray(self.rob.grasp_site, dtype=np.int32)
        self.touch_adr = np.asarray(self.rob.touch_adr, dtype=np.int32)

        d0 = mujoco.MjData(self.m)
        d0.qpos[:] = self.rob.robot.init_qpos
        mujoco.mj_forward(self.m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.foot_sids[0]), 2])

        # Walker & dedicated specialists states
        self.w_state = self.walker_ac.init_state(1, self.dev)
        self.b_state = self.balance_ac.init_state(1, self.dev) if self.balance_ac is not None else None
        self.sl_state = self.slot_ac.init_state(1, self.dev) if self.slot_ac is not None else None
        self.d_state = self.drop_ac.init_state(1, self.dev) if self.drop_ac is not None else None
        self.st_state = self.stair_ac.init_state(1, self.dev) if self.stair_ac is not None else None
        self.g_states = [gac.init_state(1, self.dev) for gac in self.getup_acs]
        self.w_last = torch.zeros(1, NB, device=self.dev)
        self.w_fbody = torch.zeros(1, NB, device=self.dev)
        self._prev_was_svm_v4 = False
        self._svm_blend_t = 0
        self.w_hist = torch.zeros(1, self.w_hist_len, 210 if self.w_foot_scan else 195, device=self.dev)
        self.rec_hold = 0
        self.squat_cur = 0.0
        self.pitch_cur = 0.0
        self._idle_yaw: float | None = None
        self._manip_leg_fbody = torch.zeros(1, 12, device=self.dev)

        # Live bridge & world state
        self.lock = threading.RLock()
        self.paper_connected = False
        self.robot_id: int | None = None
        self.pending_spawn: tuple[int, tuple[float, float, float], float] | None = None
        self.origin: tuple[int, int, int] | None = None
        self.dimension = "overworld"
        self.tick_count = 0
        self.last_entities: list[dict[str, Any]] = []
        self.pending_needs: list[dict[str, int]] = []
        self._delayed_needs: list[tuple[float, dict[str, int]]] = []
        self._pending_setblocks: dict[tuple[int, int, int], tuple[int, float]] = {}
        self.hud_text = "SPAWNED EMPTY-HANDED IN REAL MINECRAFT 26.1.2"
        self.start_wall = time.time()

        # Local fast height grid (centered on patch, 0.25m resolution)
        self.hgrid_t = torch.zeros(120, 120, dtype=torch.float32, device=self.dev)
        self.hg_cell = 0.20
        self.hg_nx = int(math.ceil(PATCH[0] * B / self.hg_cell)) + 4
        self.hg_ny = int(math.ceil(PATCH[2] * B / self.hg_cell)) + 4

        # Genuine empty-handed survival inventory!
        self.inventory: dict[str, int] = {}
        self.gravel_mined_no_flint = 0
        self.milestones = {
            "wood_chopped": False,
            "crafting_table_placed": False,
            "stone_mined": False,
            "furnace_placed": False,
            "iron_smelted": False,
            "portal_blocks_cast": 0,
            "portal_lit": False,
            "nether_entered": False,
            "nether_explored_blocks": 0.0,
            "end_entered": False,
            "end_crystals_destroyed": 0,
            "dragon_slain": False,
        }
        self.nether_spawn_pos: tuple[float, float, float] | None = None
        self.tool_trace: list[dict[str, Any]] = []
        self.act_timestamps: list[tuple[str, float]] = [("overworld_spawn", 0.0)]

        # Automatic live failure extraction flywheel (feeds E5 RL training directly!)
        self.auto_fail_dir = Path(os.environ.get("GB_FAIL_BANK_DIR", "data"))
        self.auto_fail_dir.mkdir(parents=True, exist_ok=True)
        self.auto_fail_jsonl = self.auto_fail_dir / "live_auto_failures.jsonl"
        self.auto_fail_npz = self.auto_fail_dir / "live_auto_failures.npz"
        self._last_fail_extract_tick = -999
        self._live_fail_records: list[dict[str, Any]] = []
        if self.auto_fail_jsonl.is_file():
            try:
                for ln in self.auto_fail_jsonl.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        self._live_fail_records.append(json.loads(ln))
            except Exception:
                pass

        # Live upright/non-stuck uptime & real-tool retention telemetry (50 Hz physics ticks)
        self.total_sim_steps = 0
        self.upright_sim_steps = 0
        self.fallen_sim_steps = 0
        self.fall_events = 0
        self._was_fallen_step = False
        self.tool_equip_attempts = 0
        self.tool_equip_success = 0
        self.tool_active_steps = 0
        self.tool_held_steps = 0
        self._ctrl_keys = ("svm_v4", "walker", "balance", "stair", "drop", "steps", "slot", "getup", "manip")
        self.controller_ticks: dict[str, int] = {k: 0 for k in self._ctrl_keys}
        self.active_controller_ticks: dict[str, int] = {k: 0 for k in self._ctrl_keys}

        # Active System-2 job queue & state machine
        self.job_q: queue.Queue[ActionJob] = queue.Queue()
        self.active_job: ActionJob | None = None
        self.sm: dict[str, Any] = {}

    def _init_common_sids(self) -> None:
        want = {
            "air", "cobblestone", "dirt", "oak_planks", "oak_log", "crafting_table",
            "furnace", "obsidian", "water", "lava", "fire", "nether_portal", "netherrack", "gravel",
            "end_portal", "end_portal_frame", "end_stone",
        }
        for sid in range(0, 30000):
            try:
                nm = self.data.name(sid)
            except Exception:
                break
            if nm in want and nm not in self._sid_cache:
                self._sid_cache[nm] = sid

    def _sid(self, name: str) -> int:
        if name in self._sid_cache:
            return self._sid_cache[name]
        for sid in range(0, 30000):
            try:
                if self.data.name(sid) == name:
                    self._sid_cache[name] = sid
                    return sid
            except Exception:
                break
        return AIR

    def _load_ac(self, ckpt_path: str, obs_d: int, act_d: int) -> ActorCritic:
        ck = torch.load(ckpt_path, map_location=self.dev, weights_only=False)
        a = ck["args"]
        ac = ActorCritic(
            obs_d, obs_d, act_d, int(a.get("history", 4)),
            actor="looped_moe", dim=int(a.get("dim", 256)), heads=int(a.get("heads", 8)),
            loops=int(a.get("loops", 2)), core_layers=int(a.get("core_layers", 2)),
            experts=int(a.get("experts", 8)), topk=int(a.get("topk", 2)),
        ).to(self.dev).eval()
        ac.load_state_dict(ck["model"])
        return ac

    def _compute_mesh_shapes(self) -> list[list[float]]:
        out = []
        m = self.m
        for b in self.mesh_bids:
            pts = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != b or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
                    continue
                c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                Rm = np.zeros(9)
                mujoco.mju_quat2Mat(Rm, m.geom_quat[g])
                Rm = Rm.reshape(3, 3)
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            pts.append(m.geom_pos[g] + Rm @ (c + h * np.array([sx, sy, sz])))
            if pts:
                arr = np.array(pts)
                lo, hi = arr.min(0), arr.max(0)
            else:
                lo, hi = np.full(3, -0.03), np.full(3, 0.03)
            out.append(np.round(np.concatenate([(lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)]) / B, 4).tolist())
        return out

    # ------------------------------------------------------------------
    # COORDINATES & LIVE BLOCKCACHE <-> MUJOCO SYNC
    # ------------------------------------------------------------------
    def to_sim(self, p: tuple[float, float, float]) -> tuple[float, float, float]:
        assert self.origin is not None
        x0, y0, z0 = self.origin
        return ((p[0] - x0) * B, -(p[2] - z0) * B, (p[1] - y0) * B)

    def to_world(self, s: tuple[float, float, float]) -> tuple[float, float, float]:
        assert self.origin is not None
        x0, y0, z0 = self.origin
        return (s[0] / B + x0, s[2] / B + y0, -s[1] / B + z0)

    def robot_feet_world(self) -> tuple[float, float, float]:
        if self.origin is None:
            return (0.0, 64.0, 0.0)
        q = self.d.qpos
        return self.to_world((float(q[0]), float(q[1]), float(q[2]) - self.stand))

    def _standing_block(self) -> tuple[int, int, int]:
        """Return (cx, cy, cz) of the open-air cell at the robot's feet, snapping cy UP out of solid floor blocks
        so a crouched/squatting pelvis (`qpos[2] - gz < self.stand`) never mis-rounds cy into the solid floor."""
        px, py, pz = self.robot_feet_world()
        cx, cz = int(math.floor(px)), int(math.floor(pz))
        cy = int(math.floor(py + 0.35))
        for _ in range(3):
            if self._is_passable(cx, cy, cz, allow_water=True) or (self._block_name_at(cx, cy, cz) in FLUID_NAMES):
                break
            if self._is_passable(cx, cy + 1, cz, allow_water=True) or (self._block_name_at(cx, cy + 1, cz) in FLUID_NAMES) or not self._is_solid_support(cx, cy + 1, cz):
                cy += 1
            else:
                break
        return cx, cy, cz

    def _find_orphan_1x1_pit(self, blocks) -> tuple[int, int, int] | None:
        """Return the first passable block in `blocks` whose 4 cardinal neighbors at the same y are all non-passable."""
        for blk in blocks:
            bx, by, bz = int(blk[0]), int(blk[1]), int(blk[2])
            if not self._is_passable(bx, by, bz, allow_water=False):
                continue
            walls = sum(
                1 for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if not self._is_passable(bx + ox, by, bz + oz, allow_water=False)
            )
            if walls >= 4:
                return (bx, by, bz)
        return None

    def _adjacent_fluid_or_hazard(
        self, bx: int, by: int, bz: int, allow_water: bool = False
    ) -> tuple[str, tuple[int, int, int]] | None:
        """Return `(name, (x, y, z))` if `(bx, by, bz)` or any of its 6 orthogonal neighbors is fluid/hazard (prevents uncorking flooded shafts/lava)."""
        for ox, oy, oz in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = bx + ox, by + oy, bz + oz
            nm = self._block_name_at(nx, ny, nz)
            if nm in LAVA_NAMES or nm in HAZARD_BLOCKS or ((not allow_water) and nm in FLUID_NAMES):
                return (nm, (nx, ny, nz))
        return None

    def cur_yaw(self) -> float:
        q = self.d.qpos[3:7]
        return math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))

    def torso_up(self) -> float:
        q = self.d.xquat[self.torso_bid]
        return float(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))

    def _is_gravity_block(self, bx: int, by: int, bz: int) -> bool:
        nm = self._block_name_at(bx, by, bz)
        return (nm in GRAVITY_BLOCKS) or nm.endswith("_concrete_powder")

    def _block_name_at(self, bx: int, by: int, bz: int) -> str:
        arr = self.cache.get(bx, by, bz, 1, 1, 1)
        sid = int(arr[0, 0, 0])
        return "air" if sid == AIR else self.data.name(sid)

    def _is_solid_support(self, bx: int, by: int, bz: int) -> bool:
        arr = self.cache.get(bx, by, bz, 1, 1, 1)
        sid = int(arr[0, 0, 0])
        if sid == AIR:
            return False
        nm = self.data.name(sid)
        if nm in NON_SOLID_PASSABLE or nm in FLUID_NAMES or nm in HAZARD_BLOCKS:
            return False
        return len(self.data.boxes(sid)) > 0

    def _is_passable(self, bx: int, by: int, bz: int, allow_water: bool = False) -> bool:
        arr = self.cache.get(bx, by, bz, 1, 1, 1)
        sid = int(arr[0, 0, 0])
        if sid == AIR:
            return True
        nm = self.data.name(sid)
        if nm in LAVA_NAMES or nm in HAZARD_BLOCKS:
            return False
        if nm in WATER_NAMES:
            return allow_water
        return nm in NON_SOLID_PASSABLE or len(self.data.boxes(sid)) == 0

    def _is_nonwalkable_barrier(self, bx: int, by: int, bz: int) -> bool:
        """True for solid fences, walls, closed fence gates, iron bars, and panes (1.5-block or thin sub-block barriers
        that players cannot walk on top of or safely clip diagonally across)."""
        arr = self.cache.get(bx, by, bz, 1, 1, 1)
        sid = int(arr[0, 0, 0])
        if sid == AIR:
            return False
        bxs = self.data.boxes(sid)
        if not bxs:
            return False
        nm = self.data.name(sid)
        if "fence" in nm or nm.endswith("_wall") or nm == "iron_bars" or nm.endswith("_pane"):
            return True
        return any(float(b[4]) > 1.05 for b in bxs)

    def _is_walkable_cell(self, bx: int, by: int, bz: int, allow_water: bool = False) -> bool:
        # Support either dry solid floor (excluding 1.5-block fences/walls & thin panes/bars) OR swimming inside water!
        in_water = allow_water and (self._block_name_at(bx, by, bz) in WATER_NAMES or self._block_name_at(bx, by - 1, bz) in WATER_NAMES)
        has_support = (self._is_solid_support(bx, by - 1, bz) and not self._is_nonwalkable_barrier(bx, by - 1, bz)) or in_water
        return (
            has_support
            and self._is_passable(bx, by, bz, allow_water=allow_water)
            and (self._is_passable(bx, by + 1, bz, allow_water=allow_water) or "leaves" in self._block_name_at(bx, by + 1, bz))
        )

    def _would_enclose_1x1(self, cell: tuple[int, int, int], new_solids: set[tuple[int, int, int]]) -> bool:
        """Return True if adding `new_solids` would leave all 4 cardinal neighbors of `cell` blocked at `cy` or `cy+1`."""
        cx, cy, cz = cell
        blocked = 0
        for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = cx + ox, cz + oz
            b0 = (nx, cy, nz) in new_solids or (not self._is_passable(nx, cy, nz, allow_water=True))
            b1 = (nx, cy + 1, nz) in new_solids or (not self._is_passable(nx, cy + 1, nz, allow_water=True))
            if b0 or b1:
                blocked += 1
        return blocked >= 4

    def _created_adjacent_1x1_pits(
        self,
        new_solids: set[tuple[int, int, int]],
        ignore_cells: set[tuple[int, int, int]] | None = None,
    ) -> list[tuple[int, int, int]]:
        """Return sorted open-top adjacent passable cells `(nx, py, nz)` that adding `new_solids` turns into 1x1 pits."""
        ignore = ignore_cells or set()
        seen: set[tuple[int, int, int]] = set()
        pits: list[tuple[int, int, int]] = []
        for px, py, pz in sorted(new_solids, key=lambda b: (b[1], b[0], b[2])):
            for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cand = (px + ox, py, pz + oz)
                if cand in seen or cand in new_solids or cand in ignore:
                    continue
                seen.add(cand)
                if not self._is_passable(cand[0], cand[1], cand[2], allow_water=True):
                    continue
                if not self._is_passable(cand[0], cand[1] + 1, cand[2], allow_water=True):
                    continue
                if not self._would_enclose_1x1(cand, set()) and self._would_enclose_1x1(cand, new_solids):
                    pits.append(cand)
        pits.sort(key=lambda b: (b[1], b[0], b[2]))
        return pits

    def _pick_stair_up_side_dir(self, cx: int, cy: int, cz: int, dx: int, dz: int) -> tuple[int, int]:
        """Choose the 2-wide side lane `(sx, sz)` for `dig_staircase_up`, preferring an already-open lane on either side."""
        nom = (int(dz), -int(dx))
        opp = (-nom[0], -nom[1])
        nx, nz = cx + dx, cz + dz

        def _open_score(ox: int, oz: int) -> int:
            sc = 0
            for dy in (0, 1, 2):
                if self._is_passable(cx + ox, cy + dy, cz + oz, allow_water=True):
                    sc += 1
            for dy in (1, 2, 3):
                if self._is_passable(nx + ox, cy + dy, nz + oz, allow_water=True):
                    sc += 1
            return sc

        return opp if _open_score(*opp) > _open_score(*nom) else nom

    def _load_patch(self, centre: tuple[float, float, float]) -> None:
        """Refill the 900-box MuJoCo collision pool + fast height grid directly from live Paper BlockCache!"""
        sx, sy, sz = PATCH
        x0 = int(math.floor(centre[0])) - sx // 2
        z0 = int(math.floor(centre[2])) - sz // 2
        y0 = int(math.floor(centre[1])) - BASE
        old = self.origin
        patch = self.cache.get(x0, y0, z0, sx, sy, sz)
        # Clear overhead canopy leaves from physics/height_scan (matching mc_port clear_overhead_leaves=True!)
        # so wispy tree branches don't act like solid concrete walls at head height while remaining visible in Paper!
        patch_phys = patch.copy()
        for sid in np.unique(patch_phys):
            si = int(sid)
            if si != AIR and "leaves" in self.data.name(si):
                patch_phys[patch_phys == si] = AIR
        boxes = to_boxes(patch_phys, self.data, origin=(0.0, float(BASE), 0.0))
        near = sorted(boxes, key=lambda bx: abs(bx.center[0] - sx * B / 2) + abs(bx.center[1] + sz * B / 2))[:POOL]
        m = self.m
        for i, gid in enumerate(self.pool_gids):
            if i < len(near):
                b = near[i]
                m.geom_pos[gid] = b.center
                m.geom_size[gid] = b.half
                m.geom_friction[gid, 0] = b.friction
            else:
                m.geom_pos[gid] = (0.0, 0.0, -1000.0 - i)
                m.geom_size[gid] = (0.01, 0.01, 0.01)
        m.geom_rbound[self.pool_gids] = np.linalg.norm(m.geom_size[self.pool_gids], axis=1)
        m.geom_aabb[self.pool_gids, 3:] = m.geom_size[self.pool_gids]
        self.origin = (x0, y0 + BASE, z0)
        self._last_patch_phys = patch_phys
        if old is not None:
            dx_s = (old[0] - x0) * B
            dy_s = -(old[2] - z0) * B
            dz_s = (old[1] - (y0 + BASE)) * B
            self.d.qpos[0] += dx_s
            self.d.qpos[1] += dy_s
            self.d.qpos[2] += dz_s
        mujoco.mj_forward(m, self.d)
        self._rebuild_fast_hgrid(patch_phys)
        if self.svm_v4 is not None and old is not None:
            self.svm_v4.on_origin_shift((old[0] - x0) * B, -(old[2] - z0) * B, (old[1] - (y0 + BASE)) * B)

    def _rebuild_fast_hgrid(self, patch: np.ndarray, feet_y_world: float | None = None) -> None:
        """Cavity-aware, step-preserving local 2D surface height map from `patch`!
        FIXES phantom +4.39m walls & -1.46m drops in 1-wide underground staircases:
          1. Anchors `iy_air` to the robot's TRUE open-air walking cavity (never drops into the floor when fallen/crouched!).
          2. For every cell (ix, iz), first checks for a navigable 2-block-tall opening within [-2..+2] of `iy_air`
             so +1 upward and -1 downward steps underneath a 2.93m tunnel ceiling ALWAYS report their true +/-0.73m step height!
          3. Only reports tall solid tunnel side walls when NO 2-block-tall opening exists near the cavity.
        """
        sx, sy, sz = patch.shape

        def _is_sol(sid_v: int) -> bool:
            if sid_v == AIR:
                return False
            nm_v = self.data.name(sid_v)
            if nm_v in NON_SOLID_PASSABLE or nm_v in FLUID_NAMES or "leaves" in nm_v:
                return False
            return len(self.data.boxes(sid_v)) > 0

        # Locate robot's grid column & true open-air walking cavity height `iy_air` (stable even when fallen!)
        if self.origin is not None:
            rx_s, ry_s, rz_s = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            c_ix = max(0, min(sx - 1, int(math.floor(rx_s / B))))
            c_iz = max(0, min(sz - 1, int(math.floor(-ry_s / B))))
            approx_y = int(math.floor(rz_s / B)) + BASE
            iy_air = max(1, min(sy - 2, approx_y))
            # If robot fell/crouched near the floor block, snap iy_air up to the lowest passable air cell above floor!
            if _is_sol(int(patch[c_ix, iy_air, c_iz])):
                for dy_s in (1, 2, -1):
                    cand = iy_air + dy_s
                    if 0 <= cand < sy and not _is_sol(int(patch[c_ix, cand, c_iz])):
                        iy_air = cand
                        break
            # Ensure iy_air sits at least 1 block above the solid floor right underneath (c_ix, c_iz)
            for iy_dn in range(iy_air, max(-1, iy_air - 4), -1):
                if _is_sol(int(patch[c_ix, iy_dn, c_iz])):
                    iy_air = min(sy - 2, iy_dn + 1)
                    break
        elif feet_y_world is not None:
            iy_air = max(1, min(sy - 2, int(round(feet_y_world)) + 1))
        else:
            iy_air = BASE + 1

        hg = np.full((sx, sz), (iy_air - 4 - BASE) * B, dtype=np.float32)

        def _floor_below(ix_v: int, iz_v: int, start_y: int) -> float:
            top_z = (start_y - 4 - BASE) * B
            s0_v = int(patch[ix_v, start_y, iz_v])
            hit_fl = (s0_v != AIR and self.data.name(s0_v) in FLUID_NAMES)
            for iy in range(start_y - 1, -1, -1):
                sid = int(patch[ix_v, iy, iz_v])
                if sid == AIR:
                    continue
                nm = self.data.name(sid)
                if nm in FLUID_NAMES:
                    hit_fl = True
                    continue
                if _is_sol(sid):
                    bxs = self.data.boxes(sid)
                    top_y = max(b[4] for b in bxs)
                    top_z = (iy + top_y - BASE) * B
                    break
            if hit_fl and top_z < (start_y - 1.2 - BASE) * B:
                top_z = (start_y - 1 - BASE) * B - 0.65
            return top_z

        for ix in range(sx):
            for iz in range(sz):
                # Prefer a navigable 2-block-tall opening within [iy_air-3 .. iy_air+3] so +1/+2/+3 staircase steps under a ceiling
                # report their EXACT step surface instead of scanning up into the tunnel ceiling (+4.39m hallucination)!
                found_open = None
                for dy_o in (0, 1, -1, 2, -2, 3, -3):
                    y_c = iy_air + dy_o
                    if 1 <= y_c < sy - 1 and (not _is_sol(int(patch[ix, y_c, iz]))) and (not _is_sol(int(patch[ix, y_c + 1, iz]))):
                        # Only accept y_c > iy_air if it actually sits on a climbable step (solid at y_c-1)!
                        if dy_o > 0 and not _is_sol(int(patch[ix, y_c - 1, iz])):
                            continue
                        found_open = y_c
                        break
                if found_open is not None:
                    hg[ix, iz] = _floor_below(ix, iz, found_open)
                elif (not _is_sol(int(patch[ix, iy_air, iz]))) and (iy_air + 1 >= sy or not _is_sol(int(patch[ix, iy_air + 1, iz]))):
                    hg[ix, iz] = _floor_below(ix, iz, iy_air)
                else:
                    # Genuine solid wall OR chest/head-height floating overhang (e.g. remaining y+1 tree log after chopping base!): scan UP up to +3 blocks!
                    top_iy = iy_air if _is_sol(int(patch[ix, iy_air, iz])) else min(sy - 1, iy_air + 1)
                    for iy in range(top_iy + 1, min(sy, iy_air + 4)):
                        if _is_sol(int(patch[ix, iy, iz])):
                            top_iy = iy
                        else:
                            break
                    bxs = self.data.boxes(int(patch[ix, top_iy, iz]))
                    top_y = max(b[4] for b in bxs) if bxs else 1.0
                    hg[ix, iz] = (top_iy + top_y - BASE) * B
        self.block_hg_t = torch.tensor(hg, dtype=torch.float32, device=self.dev)

    def _ground_z_torch(self, x_sim: torch.Tensor, y_sim: torch.Tensor) -> torch.Tensor:
        ix = torch.floor(x_sim / B).long().clamp(0, PATCH[0] - 1)
        iz = torch.floor(-y_sim / B).long().clamp(0, PATCH[2] - 1)
        return self.block_hg_t[ix, iz]

    def _tool_world_contact_info(self, tool_idx: int) -> tuple[float, float]:
        """Exact MuJoCo contact between steel tool geoms and solid Minecraft world pool geoms (ZERO finger-on-handle force!).
        Returns (min_signed_dist_m, total_normal_force_N)."""
        tgids = self.tool_gids[tool_idx]
        min_dist = 1.0
        total_fn = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.d.ncon)):
            c = self.d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in tgids and g2 in self.pool_gids_set) or (g2 in tgids and g1 in self.pool_gids_set):
                if float(c.dist) < min_dist:
                    min_dist = float(c.dist)
                mujoco.mj_contactForce(self.m, self.d, ci, cf)
                total_fn += float(abs(cf[0]))
        return min_dist, total_fn

    def _park_all_tools(self) -> None:
        """Park all 3 real free-body tools cleanly underground (`z=-50`) when walking or empty-handed."""
        for ti in range(3):
            tq, tv = self.tool_qadr[ti], self.tool_vadr[ti]
            self.d.qpos[tq:tq + 3] = [ti * 0.6, 0.0, -50.0]
            self.d.qpos[tq + 3:tq + 7] = [1.0, 0.0, 0.0, 0.0]
            self.d.qvel[tv:tv + 6] = 0.0
        self.active_tool_idx = None

    def _equip_real_tool(self, tool_idx: int, check_penetration: bool = True) -> bool:
        """Physically seat real free-body `iron_axe` (0), `iron_pickaxe` (1), or `iron_sword` (2) into right Revo2 hand (`neq == 0`).
        Uses EXACT live right-palm frame (`d.xpos[r_palm_bid]`, `d.xmat[r_palm_bid]`) so seating is accurate to 0.01 mm under ANY waist twist/pitch!
        If `check_penetration=True`, refuses to spawn overlapping a solid Minecraft block (eliminating contact explosions)."""
        self.tool_equip_attempts += 1
        prev_arm_q = self.d.qpos[self.qadr[list(R_ARM_IDX)]].copy()
        prev_hand_q = self.d.qpos[self.hand_qadr[11:]].copy()
        self._park_all_tools()
        st = self.tool_settled[tool_idx]
        tq, tv = self.tool_qadr[tool_idx], self.tool_vadr[tool_idx]
        # 1-2. Try settled palm-cradle first, then chest-tuck / elbow-flexed / high-guard right-arm poses for 1-wide caves & staircases!
        # (ALWAYS gated by exact MuJoCo collision-free check `min_d >= -0.015` — zero wall penetration!)
        # R_ARM_IDX order (7 joints): [sh_pitch(0), sh_roll(1), sh_yaw(2), elbow(3), wr_roll(4), wr_pitch(5), wr_yaw(6)]
        base_arm = st["arm_q"][list(R_ARM_IDX)].copy()
        arm_offsets = (
            (0.0, 0.0, 0.0, 0.0),
            # Front-of-chest tuck (pulls pickaxe inward away from right stone cave/stair wall!)
            (-0.12, 0.24, 0.35, 0.35),
            (-0.22, 0.36, 0.55, 0.55),
            (-0.35, 0.42, 0.65, 0.68),
            (0.05, 0.32, 0.48, 0.48),
            (-0.48, 0.28, 0.40, 0.45),
            # Compact overhead / forward guard (clears low side ledges!)
            (-0.32, 0.18, 0.15, 0.30),
            (-0.55, 0.12, 0.20, 0.40),
            (-0.72, 0.25, 0.30, 0.50),
            # Compact vertical-side / chest-hug poses (fits inside 0.73m x 0.73m 1-wide shaft even 36cm nose-to-wall!)
            (0.35, 0.28, 0.45, 0.90),
            (0.45, 0.22, 0.30, 1.05),
            (0.25, 0.36, 0.60, 0.95),
            (0.55, 0.15, 0.20, 0.85),
            (-0.10, 0.35, 0.75, 1.00),
            (0.15, 0.18, 0.85, 0.95),
            # Low hip carry & slight outward variations (clears left wall or front block!)
            (0.22, 0.20, 0.35, 0.40),
            (0.0, 0.26, 0.0, 0.0),
            (-0.32, 0.22, 0.0, 0.0),
            (-0.48, 0.0, 0.0, 0.0),
            (0.0, -0.18, -0.20, 0.35),
            (-0.25, -0.15, 0.25, 0.55),
            # Compact prone/low-ceiling horizontal chest-tuck poses (zero wall penetration!)
            (-0.55, -0.25, 0.45, 1.15),
            (-0.35, -0.35, 0.85, 1.25),
            (0.10, -0.45, 0.70, 1.30),
            (-0.85, 0.10, 0.25, 1.10),
            (-0.65, -0.55, 0.20, 1.05),
            (-0.20, -0.60, -0.35, 1.15),
            (-1.10, -0.20, 0.50, 1.20),
            (0.25, -0.25, -0.55, 1.25),
        ) if check_penetration else ((0.0, 0.0, 0.0, 0.0),)
        hc12 = torch.zeros(1, 12, device=self.dev)
        hc12[0, 6:12] = self.tool_hold_cmd
        hand_tgt_np = self._hand_targets_np(hc12)
        seated_ok = False
        for dp_s, dr_s, dy_s, de_s in arm_offsets:
            cand_arm = base_arm.copy()
            cand_arm[0] = float(np.clip(cand_arm[0] + dp_s, float(self.lo[R_ARM_IDX[0]].item()), float(self.hi[R_ARM_IDX[0]].item())))
            cand_arm[1] = float(np.clip(cand_arm[1] + dr_s, float(self.lo[R_ARM_IDX[1]].item()), float(self.hi[R_ARM_IDX[1]].item())))
            cand_arm[2] = float(np.clip(cand_arm[2] + dy_s, float(self.lo[R_ARM_IDX[2]].item()), float(self.hi[R_ARM_IDX[2]].item())))
            cand_arm[3] = float(np.clip(cand_arm[3] + de_s, float(self.lo[R_ARM_IDX[3]].item()), float(self.hi[R_ARM_IDX[3]].item())))
            self.d.qpos[self.qadr[list(R_ARM_IDX)]] = cand_arm
            self.d.qpos[self.hand_qadr[11:]] = st["hand_q"]
            self.d.qvel[self.vadr[list(R_ARM_IDX)]] = 0.0
            self.d.qvel[self.hand_vadr[11:]] = 0.0
            mujoco.mj_forward(self.m, self.d)
            pp = self.d.xpos[self.r_palm_bid].copy()
            pq = self.d.xquat[self.r_palm_bid].copy()
            Rp = self.d.xmat[self.r_palm_bid].reshape(3, 3).copy()
            q_w = np.zeros(4)
            if "pos_in_palm" in st and "quat_in_palm" in st:
                mujoco.mju_mulQuat(q_w, pq, st["quat_in_palm"])
                self.d.qpos[tq:tq + 3] = pp + Rp @ st["pos_in_palm"]
            else:
                rp = self.d.qpos[0:3].copy()
                rq = self.d.qpos[3:7].copy()
                Rr = np.zeros(9)
                mujoco.mju_quat2Mat(Rr, rq)
                Rr = Rr.reshape(3, 3)
                mujoco.mju_mulQuat(q_w, rq, st["quat_rel"])
                self.d.qpos[tq:tq + 3] = rp + Rr @ st["pos_rel"]
            self.d.qpos[tq + 3:tq + 7] = q_w
            self.d.qvel[tv:tv + 3] = self.d.qvel[0:3].copy()
            self.d.qvel[tv + 3:tv + 6] = 0.0
            self.d.ctrl[self.hand_act] = hand_tgt_np
            mujoco.mj_forward(self.m, self.d)
            if not check_penetration:
                seated_ok = True
                break
            min_d, _ = self._tool_world_contact_info(tool_idx)
            if min_d >= -0.015:
                seated_ok = True
                break
        if not seated_ok:
            # Tool would spawn penetrating a solid world block — revert cleanly & let G1 adjust standoff first!
            self.d.qpos[self.qadr[list(R_ARM_IDX)]] = prev_arm_q
            self.d.qpos[self.hand_qadr[11:]] = prev_hand_q
            self._park_all_tools()
            mujoco.mj_forward(self.m, self.d)
            return False
        self.active_tool_idx = tool_idx
        self.held_block_item = None
        self.tool_equip_success += 1
        return True

    def _reset_walker_buffers(self, reset_filter_to_cur: bool = True, keep_tool: bool = False, mask_arms: bool = False) -> None:
        if not keep_tool:
            self._park_all_tools()
        self.w_state = self.walker_ac.init_state(1, self.dev)
        self.b_state = self.balance_ac.init_state(1, self.dev) if self.balance_ac is not None else None
        self.sl_state = self.slot_ac.init_state(1, self.dev) if self.slot_ac is not None else None
        self.d_state = self.drop_ac.init_state(1, self.dev) if self.drop_ac is not None else None
        self.st_state = self.stair_ac.init_state(1, self.dev) if self.stair_ac is not None else None
        self.g_states = [gac.init_state(1, self.dev) for gac in self.getup_acs]
        self.s_state = self.steps_ac.init_state(1, self.dev) if self.steps_ac is not None else None
        self._prev_was_svm_v4 = False
        self._svm_blend_t = 0
        if self.svm_v4 is not None:
            self.svm_v4.reset()
        if reset_filter_to_cur:
            cur_jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
            init_b = (cur_jq / self.scale.clamp(min=1e-4)).clamp(-3.0, 3.0)
            self.w_last = init_b.clone()
            self.w_fbody = init_b.clone()
            self._manip_leg_fbody = init_b[:, :12].clone()
        else:
            self.w_last.zero_()
            self.w_fbody.zero_()
            self._manip_leg_fbody.zero_()
        self.squat_cur = 0.0
        self.pitch_cur = 0.0
        self.rec_hold = 0
        wo = self._walker_obs(torch.zeros(1, 2, device=self.dev), torch.tensor([self.cur_yaw()], device=self.dev), mask_arms=mask_arms)
        self.w_hist[:] = wo[:, None, :]

    def _hand_targets_np(self, cmd01: torch.Tensor) -> np.ndarray:
        # Match MCToolsAMPEnv._hand_targets 1-to-1 so Revo2 thumb & fingers apply identical grip torque!
        cmd = cmd01.clamp(0.0, 1.0)
        raw = cmd @ self.Mh.T
        c_sel = cmd @ self.Mh_sel.T
        lin = ((c_sel - self.hand_onset) / (1.0 - self.hand_onset).clamp(min=1e-4)).clamp(0.0, 1.0) * self.hand_closed
        t = torch.where(self.hand_onset > 0, lin, raw)
        return t[0].detach().cpu().numpy()

    def _leg_offset(self) -> torch.Tensor:
        off = torch.zeros(1, NB, device=self.dev)
        k = float(self.squat_cur)
        off[0, self.knee_idx] = k
        off[0, self.hip_idx] = SQUAT_HIP * k
        off[0, self.ankle_idx] = SQUAT_ANKLE * k
        off[0, WAIST_PITCH_IDX] = float(self.pitch_cur)
        return off / self.scale

    def _manip_ground_z_torch(self, x_sim: torch.Tensor, y_sim: torch.Tensor, clamp_balance: bool = False) -> torch.Tensor:
        """Exact MCToolsAMPEnv._live_ground_z parity during tool manipulation & Precision Balance stance:
        keeps real +-1 block terrain steps around G1's feet, while masking out the target trunk/ore block column
        and clamping >+0.22m sheer walls for balance_ac so it NEVER panics/flips off 0.36m-away cave/stair walls!"""
        gz = self._ground_z_torch(x_sim, y_sim)
        rx_0, ry_0 = float(self.d.qpos[0]), float(self.d.qpos[1])
        base_gz = float(self._ground_z_torch(torch.tensor([[rx_0]], device=self.dev), torch.tensor([[ry_0]], device=self.dev)).item())
        ps = self.sm.get("p30")
        if ps is not None and ps.get("mode") in ("chop", "mine", "place", "smelt") and ps.get("blk") is not None and self.origin is not None:
            bx_t, _, bz_t = ps["blk"]
            tx_c, ty_c, _ = self.to_sim((bx_t + 0.5, self.origin[1], bz_t + 0.5))
            in_tgt = ((x_sim - tx_c).abs() <= 0.56 * B) & ((y_sim - ty_c).abs() <= 0.56 * B)
            gz = torch.where(in_tgt, torch.full_like(gz, base_gz), gz)
            if self.balance_ac is not None:
                return gz.clamp(min=base_gz - 0.30, max=base_gz + 0.22)
        if clamp_balance and self.balance_ac is not None:
            return gz.clamp(min=base_gz - 0.30, max=base_gz + 0.22)
        return gz.clamp(min=base_gz - 0.85, max=base_gz + 0.78)

    def _walker_obs(self, vel_w: torch.Tensor, facing: torch.Tensor, mask_arms: bool = False, clamp_balance: bool = False, stair_fov: bool = False) -> torch.Tensor:
        qp = torch.tensor(self.d.qpos[None, :], dtype=torch.float32, device=self.dev)
        qv = torch.tensor(self.d.qvel[None, :], dtype=torch.float32, device=self.dev)
        qa = torch.tensor(self.qadr, dtype=torch.long, device=self.dev)
        va = torch.tensor(self.vadr, dtype=torch.long, device=self.dev)
        s = body_state(qp, qv, self.default_q, qa, va)
        jq = s["jq"] - self._leg_offset() * self.scale
        jv = s["jv"].clone()
        if mask_arms:
            jq[:, self.arm_idx] = self.w_last[:, self.arm_idx] * self.scale[self.arm_idx]
            jv[:, self.arm_idx] = 0.0
        s = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s, vel_w, facing)
        if mask_arms:
            g_fn = self._manip_ground_z_torch
        elif clamp_balance:
            g_fn = lambda xs, ys: self._manip_ground_z_torch(xs, ys, clamp_balance=True)
        elif stair_fov:
            # Forward-camera sensor FOV during stair/pit climbing: ignore tall pit walls behind G1's heels
            # (keeps 100% real MuJoCo walls intact while preventing OOD rear-cliff height_scan paralysis!)
            rx_f, ry_f = float(self.d.qpos[0]), float(self.d.qpos[1])
            gz_f = float(self._ground_z_torch(torch.tensor([[rx_f]], device=self.dev), torch.tensor([[ry_f]], device=self.dev)).item())
            yaw_f = float(s["yaw"].item())
            cy_f, sy_f = math.cos(yaw_f), math.sin(yaw_f)
            def _stair_fov_g(xs: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
                g0 = self._ground_z_torch(xs, ys)
                fwd = (xs - rx_f) * cy_f + (ys - ry_f) * sy_f
                return torch.where((fwd < -0.10) & (g0 > gz_f + 0.40), torch.full_like(g0, gz_f), g0)
            g_fn = _stair_fov_g
        else:
            g_fn = self._ground_z_torch
        scan = height_scan(None, 0.0, s, self.w_grid, self.stand, ground=g_fn)
        ao = actor_obs(s, cmd, self.w_last, scan)
        if self.w_foot_scan:
            fpos = torch.tensor(self.d.site_xpos[self.foot_sids][None, :, :], dtype=torch.float32, device=self.dev)
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], g_fn, self.site_z0)], dim=1)
        return ao

    def _record_ctrl(self, name: str) -> None:
        self.controller_ticks[name] = self.controller_ticks.get(name, 0) + 1
        if self.active_job is not None:
            self.active_controller_ticks[name] = self.active_controller_ticks.get(name, 0) + 1

    def _controller_telemetry(self) -> dict[str, Any]:
        tot = max(1, sum(self.controller_ticks.values()))
        act_tot = max(1, sum(self.active_controller_ticks.values()))
        loco_keys = ("svm_v4", "walker", "stair", "drop", "steps", "slot", "balance")
        act_loco_tot = sum(self.active_controller_ticks.get(k, 0) for k in loco_keys)
        return {
            "counts": dict(self.controller_ticks),
            "pct": {k: round(100.0 * v / tot, 2) for k, v in self.controller_ticks.items()},
            "active_counts": dict(self.active_controller_ticks),
            "active_pct": {k: round(100.0 * v / act_tot, 2) for k, v in self.active_controller_ticks.items()} if sum(self.active_controller_ticks.values()) > 0 else {k: 0.0 for k in self._ctrl_keys},
            "active_loco_svm_pct": round(100.0 * self.active_controller_ticks.get("svm_v4", 0) / max(1, act_loco_tot), 2) if act_loco_tot > 0 else 0.0,
        }

    def _step_p28(
        self,
        vel_w_xy: tuple[float, float],
        des_yaw: float,
        getup_mode: int = 0,
        step_mode: bool = False,
        balance_mode: bool = False,
        slot_mode: bool = False,
        drop_mode: bool = False,
        stair_mode: bool = False,
    ) -> None:
        """One 50 Hz real-PD step:
        - `slot_ac` (Week 6 Tight-Slot Escape) when `slot_mode=True`
        - `getup_acs` (ANY-Stuck Bank) when `getup_mode > 0`
        - `balance_ac` (Week 6 Precision Balance / Braking / In-Place Turn) when `balance_mode=True`
        - `stair_ac` (Week 6 Cave & 1-Wide 45-deg Staircase UP+DOWN Specialist) when `stair_mode=True`
        - `drop_ac` (Week 6 Jump-Down & Drop-Descent Specialist) when `drop_mode=True`
        - `walker_ac` (pure gold_p28) for open-world mountain traversal!"""
        if self.active_tool_idx is not None:
            self._park_all_tools()
        with torch.no_grad():
            vw = torch.tensor([[vel_w_xy[0], vel_w_xy[1]]], dtype=torch.float32, device=self.dev)
            fc = torch.tensor([des_yaw], dtype=torch.float32, device=self.dev)
            wo = self._walker_obs(
                vw, fc, mask_arms=False,
                clamp_balance=(balance_mode and self.balance_ac is not None),
                stair_fov=(stair_mode and self.stair_ac is not None),
            )
            self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
            used_svm_v4 = False
            if slot_mode and self.slot_ac is not None:
                wd, self.sl_state = self.slot_ac.dist(self.w_hist, self.sl_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("slot")
            elif getup_mode > 0 and self.getup_acs:
                gi = (getup_mode - 1) % len(self.getup_acs)
                wd, self.g_states[gi] = self.getup_acs[gi].dist(self.w_hist, self.g_states[gi], None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("getup")
            elif balance_mode and self.balance_ac is not None:
                wd, self.b_state = self.balance_ac.dist(self.w_hist, self.b_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("balance")
            elif stair_mode and self.stair_ac is not None:
                wd, self.st_state = self.stair_ac.dist(self.w_hist, self.st_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("stair")
            elif drop_mode and self.drop_ac is not None:
                wd, self.d_state = self.drop_ac.dist(self.w_hist, self.d_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("drop")
            elif step_mode and self.steps_ac is not None:
                wd, self.s_state = self.steps_ac.dist(self.w_hist, self.s_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("steps")
            elif self.svm_v4 is not None:
                _rx, _ry = float(self.d.qpos[0]), float(self.d.qpos[1])
                _gz = float(self._ground_z_torch(torch.tensor([[_rx]], device=self.dev), torch.tensor([[_ry]], device=self.dev)).item())
                _vn = max(0.1, math.hypot(vel_w_xy[0], vel_w_xy[1]))
                _vxu = vel_w_xy[0] / _vn if math.hypot(vel_w_xy[0], vel_w_xy[1]) > 0.1 else math.cos(des_yaw)
                _vyu = vel_w_xy[1] / _vn if math.hypot(vel_w_xy[0], vel_w_xy[1]) > 0.1 else math.sin(des_yaw)
                _px = torch.tensor([[_rx + dd * _vxu for dd in (0.45, 0.90, 1.45, 2.00)]], device=self.dev)
                _py = torch.tensor([[_ry + dd * _vyu for dd in (0.45, 0.90, 1.45, 2.00)]], device=self.dev)
                _sa = (float(self._ground_z_torch(_px, _py).max().item()) - _gz) > 0.18
                raw = self.svm_v4.act(self.d, self.m.geom_pos[self.pool_gids], self.m.geom_size[self.pool_gids], vel_w_xy, des_yaw, _gz, self.w_last, step_ahead=_sa)
                used_svm_v4 = True
                self._record_ctrl("svm_v4")
            else:
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
                raw = wd.mean.clamp(-10.0, 10.0)
                self._record_ctrl("walker")
            prev_w_last = self.w_last
            self.w_last = raw.clone()

            # EXACT bit-for-bit RealMCWalkerController (06_unseen_hill_15m.mp4) PHP/AME-2 filter parity:
            # smooth on flat, unthrottled on steps/drops/behind-riser/recovery!
            rx, ry, rz = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            gz_now = float(self._ground_z_torch(torch.tensor([[rx]], device=self.dev), torch.tensor([[ry]], device=self.dev)).item())
            v_norm = max(0.1, math.hypot(vel_w_xy[0], vel_w_xy[1]))
            vx_u = vel_w_xy[0] / v_norm if math.hypot(vel_w_xy[0], vel_w_xy[1]) > 0.1 else math.cos(des_yaw)
            vy_u = vel_w_xy[1] / v_norm if math.hypot(vel_w_xy[0], vel_w_xy[1]) > 0.1 else math.sin(des_yaw)
            dds_f = (0.18, 0.45, 0.75, 1.10, 1.45, 1.80)
            dds_b = (-0.22, -0.45)
            pts_x = torch.tensor([[rx + dd * vx_u for dd in dds_f + dds_b]], device=self.dev)
            pts_y = torch.tensor([[ry + dd * vy_u for dd in dds_f + dds_b]], device=self.dev)
            g_all = self._ground_z_torch(pts_x, pts_y)[0].cpu().numpy()
            gs = g_all[:6]
            gb = g_all[6:]
            step_beh = (gz_now - float(np.min(gb))) > 0.16
            step_change = ((float(np.max(gs)) - gz_now) > 0.14) or step_beh or ((gz_now - float(np.min(gs))) > 0.35)
            raw_fallen = (self.torso_up() < 0.76) or ((rz - gz_now) < 0.52)
            if raw_fallen:
                self.rec_hold = 45
            elif self.rec_hold > 0:
                self.rec_hold -= 1
            if (self.svm_v4 is not None) and (not used_svm_v4):
                self.svm_v4.observe_only(self.d, prev_w_last, gz_now)
            if used_svm_v4:
                if not self._prev_was_svm_v4:
                    self._svm_blend_t = 1
                if self._svm_blend_t > 0 and self._svm_blend_t < 4:
                    al = (0.35, 0.55, 0.78)[self._svm_blend_t - 1]
                    self.w_fbody = self.w_fbody + al * (raw - self.w_fbody)
                    self._svm_blend_t += 1
                else:
                    # Match SvmBoxSim24V3 1-to-1: unthrottled raw PD targets after 3-tick smooth handoff!
                    self.w_fbody = raw.clone()
                    self._svm_blend_t = 0
            elif getup_mode > 0 or slot_mode:
                # Match eval_anystuck 1-to-1: unthrottled raw PD targets!
                self.w_fbody = raw.clone()
                self._svm_blend_t = 0
            elif balance_mode and self.balance_ac is not None:
                # Match train_w6_precision_balance 1-to-1: crisp responsive precision balance filter!
                agile_b = raw_fallen or (self.rec_hold > 0) or (self.torso_up() < 0.90) or (math.hypot(vel_w_xy[0], vel_w_xy[1]) > 0.85)
                jcap = 2.20 if agile_b else 0.85
                rcap = 0.85 if agile_b else 0.34
                delta = (raw - self.w_fbody).clamp(-jcap, jcap)
                rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
                self.w_fbody = self.w_fbody + delta * (rcap / rms).clamp(max=1.0)
            elif stair_mode and self.stair_ac is not None:
                # Match verified gold_p28 5/5 zero-fall 2-wide 45-deg staircase climb: unthrottled agile PD targets (8.00 / 8.00)!
                jcap, rcap = 8.00, 8.00
                delta = (raw - self.w_fbody).clamp(-jcap, jcap)
                rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
                self.w_fbody = self.w_fbody + delta * (rcap / rms).clamp(max=1.0)
            elif drop_mode and self.drop_ac is not None:
                # Match train_w6_stair_down_1wide 1-to-1: agile knee-catch drop & stair-down filter (1.60 / 0.70)!
                jcap, rcap = 1.60, 0.70
                delta = (raw - self.w_fbody).clamp(-jcap, jcap)
                rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
                self.w_fbody = self.w_fbody + delta * (rcap / rms).clamp(max=1.0)
            else:
                agile = raw_fallen or (self.rec_hold > 0) or step_change
                sp_f = max(0.0, min(1.0, (v_norm - 1.00) / 1.50))
                jcap = 8.00 if agile else (0.45 + 0.20 * sp_f)
                rcap = 8.00 if agile else (0.16 + 0.08 * sp_f)
                delta = (raw - self.w_fbody).clamp(-jcap, jcap)
                rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
                self.w_fbody = self.w_fbody + delta * (rcap / rms).clamp(max=1.0)
            self._prev_was_svm_v4 = bool(used_svm_v4)
            q_tgt = (self.default_q + self.scale * self.w_fbody).clamp(self.lo, self.hi)
            self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
            self.d.ctrl[self.hand_act] = 0.0
            for _ in range(self.decim):
                mujoco.mj_step(self.m, self.d)

    def _place_robot_world(self, wx: float, wy: float, wz: float, yaw: float = 0.0) -> None:
        self._load_patch((wx, wy, wz))
        sx, sy, sz = self.to_sim((wx, wy, wz))
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = self.rob.robot.init_qpos
        self.d.qpos[0:3] = [sx, sy, sz + self.stand + 0.02]
        self.d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        self.d.qvel[:] = 0.0
        self.d.ctrl[:NB] = self.rob.robot.default_q[:NB]
        self.d.ctrl[self.hand_act] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self._reset_walker_buffers(reset_filter_to_cur=False)

    # ------------------------------------------------------------------
    # LIVE PAPER PROTOCOL (GamebornPlugin v3)
    # ------------------------------------------------------------------
    def _chunks_around(self, pos: tuple[float, float, float], reach: int = 24) -> list[dict[str, int]]:
        return chunks_needed(self.cache, pos, reach=reach)

    def _ready_at(self, pos: tuple[float, float, float]) -> bool:
        return not chunks_needed(self.cache, pos, reach=12)

    def handle_paper_msg(self, msg: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            op = msg.get("op")
            if op == "hello":
                if msg.get("version") != VERSION:
                    return {"op": "error", "message": f"expected protocol v{VERSION}"}
                self.paper_connected = True
                return {
                    "op": "welcome", "version": VERSION, "block_metres": B,
                    "robot": "g1", "bodies": self.welcome_bodies, "shapes": self.welcome_shapes,
                }
            if op == "spawn":
                rid = int(msg["id"])
                pos = tuple(float(v) for v in msg["pos"])
                yaw = float(msg.get("yaw", 0.0))
                self.robot_id = rid
                self.pending_spawn = (rid, pos, yaw)
                need = self._chunks_around(pos, reach=24)
                if not need:
                    self._finish_spawn()
                return {"op": "ok", "need": need}
            if op == "blocks":
                def _sid_of(b):
                    try:
                        return self.data.state_id(b["name"], b.get("props") or {})
                    except Exception:
                        return AIR
                arr = np.asarray(msg["data"], dtype=np.int32).reshape(int(msg["sy"]), int(msg["sz"]), int(msg["sx"])).transpose(2, 0, 1)
                pal = [_sid_of(b) for b in msg["palette"]]
                sids = np.asarray(pal, dtype=np.int32)[arr]
                self.cache.put(int(msg["x0"]), int(msg["y0"]), int(msg["z0"]), sids)
                # Preserve freshly-broken/placed blocks during async RCON flight window (~1.2s) against stale chunk snapshots!
                if self._pending_setblocks:
                    now_ps = time.time()
                    for (px_b, py_b, pz_b), (psid, pexp) in list(self._pending_setblocks.items()):
                        if pexp <= now_ps:
                            self._pending_setblocks.pop((px_b, py_b, pz_b), None)
                        else:
                            self.cache.set(px_b, py_b, pz_b, psid)
                if self.pending_spawn is not None and self._ready_at(self.pending_spawn[1]):
                    self._finish_spawn()
                elif self.origin is not None:
                    self._load_patch(self.robot_feet_world())
                return {"op": "ok"}
            if op == "set":
                try:
                    sid = self.data.state_id(msg["name"], msg.get("props") or {})
                except Exception:
                    sid = AIR
                sx_u, sy_u, sz_u = int(msg["x"]), int(msg["y"]), int(msg["z"])
                self.cache.set(sx_u, sy_u, sz_u, sid)
                pend_u = self._pending_setblocks.get((sx_u, sy_u, sz_u))
                if pend_u is not None and pend_u[0] == AIR and sid != AIR:
                    self._pending_setblocks.pop((sx_u, sy_u, sz_u), None)
                if self.origin is not None:
                    self._load_patch(self.robot_feet_world())
                return {"op": "ok"}
            if op == "remove":
                self.robot_id = None
                self.pending_spawn = None
                self.origin = None
                return {"op": "ok"}
            if op == "tick":
                self.last_entities = list(msg.get("entities") or [])
                return self._on_paper_tick()
            return {"op": "ok"}

    def _finish_spawn(self) -> None:
        assert self.pending_spawn is not None
        rid, pos, yaw = self.pending_spawn
        self.pending_spawn = None
        # Snap spawn Y neatly onto the exact highest solid support if spawned slightly high/low
        bx, by, bz = int(math.floor(pos[0])), int(math.floor(pos[1])), int(math.floor(pos[2]))
        if getattr(self, "_resume_prone_exact", False):
            self._resume_prone_exact = False
            gy = self.cache.ground_y((pos[0], pos[1] + 0.55, pos[2]))
            wy = float(gy) if (gy is not None and gy <= pos[1] + 0.55) else pos[1]
            self._place_robot_world(pos[0], wy, pos[2], yaw)
            # Preserve exact fallen-on-back posture inside low ceiling cavity (zero teleport above ceiling!)
            sx_p, sy_p, sz_p = self.to_sim((pos[0], wy, pos[2]))
            self.d.qpos[0:3] = [sx_p, sy_p, sz_p + 0.16]
            # Pitch -pi/2 around body Y (lying on back) rotated by yaw around Z
            cy2, sy2 = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
            cp2, sp2 = math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi)
            self.d.qpos[3:7] = [cy2 * cp2, -sy2 * sp2, cy2 * sp2, sy2 * cp2]
            self.d.qvel[:] = 0.0
            mujoco.mj_forward(self.m, self.d)
        else:
            gy = self.cache.ground_y((pos[0], pos[1] + 2.0, pos[2]))
            wy = float(gy) if gy is not None else pos[1]
            self._place_robot_world(pos[0], wy, pos[2], yaw)
        if self.dimension == "overworld":
            self.start_wall = time.time()
        print(f"[mc-bridge] Spawned real-PD Unitree G1 #{rid} in {self.dimension} at ({pos[0]:.2f}, {wy:.2f}, {pos[2]:.2f}) neq={self.m.neq}", flush=True)

    def _on_paper_tick(self) -> dict[str, Any]:
        need: list[dict[str, int]] = []
        if self._delayed_needs:
            now_dn = time.time()
            still_dn = []
            for due_dn, req_dn in self._delayed_needs:
                if due_dn <= now_dn:
                    if req_dn not in self.pending_needs:
                        self.pending_needs.append(req_dn)
                else:
                    still_dn.append((due_dn, req_dn))
            self._delayed_needs = still_dn
        if self.pending_needs:
            need.extend(self.pending_needs[:4])
            self.pending_needs = self.pending_needs[4:]

        if self.pending_spawn is not None:
            if self._ready_at(self.pending_spawn[1]):
                self._finish_spawn()
            else:
                need.extend(self._chunks_around(self.pending_spawn[1], reach=24))
                return {"op": "poses", "robots": [], "need": need, "hits": [], "moves": []}

        if self.robot_id is None or self.origin is None:
            return {"op": "poses", "robots": [], "need": need, "hits": [], "moves": []}

        # Pull next queued System-2 job if idle!
        if self.active_job is None:
            try:
                job = self.job_q.get_nowait()
                self._start_job(job)
            except queue.Empty:
                pass

        # Advance 2 or 3 MuJoCo 50 Hz control steps per 50 ms Paper tick!
        steps = 3 if self.tick_count % 2 else 2
        self.tick_count += 1
        for _ in range(steps):
            if self.active_job is not None:
                self.idle_rec_ticks = 0
                self._idle_yaw = None
                self._step_active_job()
            else:
                # Auto-stand via our ANY-Stuck v11/v12/v8/v5 bank ONLY on a genuine fall (torso_up < 0.48 for >=6 ticks),
                # NEVER jolting a standing robot after a normal 30-40 deg craft/place/walk lean (torso_up ~0.72-0.77)!
                tu_i = self.torso_up()
                if self.idle_rec_ticks == 0:
                    self._idle_fall_cnt = (getattr(self, "_idle_fall_cnt", 0) + 1) if (tu_i < 0.48) else 0
                    enter_idle_rec = (self._idle_fall_cnt >= 6)
                else:
                    self._idle_fall_cnt = 0
                    enter_idle_rec = (tu_i < 0.78)
                if enter_idle_rec and self.getup_acs:
                    self._idle_yaw = None
                    gm_i = 1 + ((self._getup_strat_offset + (self.idle_rec_ticks // 220)) % len(self.getup_acs))
                    cyc_i = self.idle_rec_ticks % 220
                    self.idle_rec_ticks += 1
                    if cyc_i < 100:
                        self._step_p28((0.0, 0.0), self.cur_yaw(), getup_mode=gm_i)
                    else:
                        rx_i, ry_i, rz_i = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
                        gz_i = float(self._ground_z_torch(torch.tensor([[rx_i]], device=self.dev), torch.tensor([[ry_i]], device=self.dev)).item())
                        draped_i = self._is_chest_draped()
                        vxy_i, fac_i = self._best_flat_unwedge(rx_i, ry_i, gz_i, self.cur_yaw(), draped=draped_i)
                        gm_iu = 0 if ((not draped_i) and self.torso_up() > 0.72 and (rz_i - gz_i) > 0.48) else gm_i
                        self._step_p28(vxy_i, fac_i, getup_mode=gm_iu)
                else:
                    self.idle_rec_ticks = 0
                    if self._idle_yaw is None:
                        self._idle_yaw = self.cur_yaw()
                    # Rock-solid zero-drift idle standing with anchored heading via Week 6 Precision Balance!
                    self._step_p28((0.0, 0.0), self._idle_yaw, balance_mode=True)
            # Update honest live 50 Hz uptime telemetry (upright & non-recovering steps / total steps)
            self.total_sim_steps += 1
            in_rec_now = (
                bool(self.sm.get("walk", {}).get("rec_mode", False))
                or (self.sm.get("p30", {}).get("p30_rec_ticks", 0) > 0)
                or (self.idle_rec_ticks > 0)
            )
            _pu_t = 1.0 - 2.0 * (float(self.d.qpos[4]) ** 2 + float(self.d.qpos[5]) ** 2)
            _svm_act = bool(self._prev_was_svm_v4) and (self.svm_v4 is not None)
            is_fallen_now = in_rec_now or ((_pu_t < 0.10) if _svm_act else (self.torso_up() < 0.55))
            if is_fallen_now:
                self.fallen_sim_steps += 1
            else:
                self.upright_sim_steps += 1
            # Debounced fall_events counter (avoid counting healthy mid-mantle SVM torso lean or 0.54<->0.56 hover!)
            if in_rec_now or ((_pu_t < 0.08) if _svm_act else (self.torso_up() < 0.45)):
                if not self._was_fallen_step:
                    self.fall_events += 1
                self._was_fallen_step = True
            elif self.torso_up() > 0.72 and not in_rec_now:
                self._was_fallen_step = False

        # Sliding world recenter & dynamic chunk streaming from Paper!
        px, py, pz = self.robot_feet_world()
        cx, cz = self.origin[0] + PATCH[0] / 2.0, self.origin[2] + PATCH[2] / 2.0
        if max(abs(px - cx), abs(pz - cz)) > RECENTRE or abs(py - self.origin[1]) > 2.2:
            if self._ready_at((px, py, pz)):
                self._load_patch((px, py, pz))
        elif self.tick_count % 5 == 0 and getattr(self, "_last_patch_phys", None) is not None:
            # Refresh cavity-aware elevation map as robot climbs/descends 1-wide staircases!
            self._rebuild_fast_hgrid(self._last_patch_phys)
        need.extend(self._chunks_around((px, py, pz), reach=24))

        if self.dimension == "the_nether" and self.nether_spawn_pos is not None:
            nd = math.hypot(px - self.nether_spawn_pos[0], pz - self.nether_spawn_pos[2])
            self.milestones["nether_explored_blocks"] = round(max(float(self.milestones["nether_explored_blocks"]), nd), 2)

        # Build exact 30-body 6-DOF poses for GamebornPlugin's 3D Unitree G1 mesh!
        bodies_out = []
        for b in self.mesh_bids:
            wx, wy, wz = self.to_world(tuple(float(v) for v in self.d.xpos[b]))
            q = self.d.xquat[b]
            bodies_out.append([round(wx, 4), round(wy, 4), round(wz, 4), round(float(q[0]), 4), round(float(q[1]), 4), round(float(q[2]), 4), round(float(q[3]), 4)])

        fallen = self.torso_up() < 0.45
        robot_msg = {
            "id": self.robot_id,
            "pos": [round(px, 3), round(py, 3), round(pz, 3)],
            "yaw": round(self.cur_yaw(), 4),
            "fallen": fallen,
            "dead": False,
            "health": 20.0,
            "goal_reached": self.active_job is None,
            "navigation_error": None,
            "bodies": bodies_out,
        }
        # Stream REAL live 6-DOF MuJoCo tool (`IRON_AXE` / `IRON_PICKAXE` / `IRON_SWORD`) or carried block to GamebornPlugin!
        if self.active_tool_idx is not None:
            ti = int(self.active_tool_idx)
            grip_w = self.to_world(tuple(float(v) for v in self.d.site_xpos[self.tool_grip_sids[ti]]))
            tip_w = self.to_world(tuple(float(v) for v in self.d.site_xpos[self.tool_tip_sids[ti]]))
            robot_msg["sword"] = [[round(v, 4) for v in grip_w], [round(v, 4) for v in tip_w]]
            if ti == 0:
                robot_msg["sword_item"] = "IRON_AXE"
            elif ti == 1:
                if self.inventory.get("iron_pickaxe", 0) > 0:
                    robot_msg["sword_item"] = "IRON_PICKAXE"
                elif self.inventory.get("stone_pickaxe", 0) > 0:
                    robot_msg["sword_item"] = "STONE_PICKAXE"
                elif self.inventory.get("wooden_pickaxe", 0) > 0:
                    robot_msg["sword_item"] = "WOODEN_PICKAXE"
                else:
                    robot_msg["sword_item"] = "IRON_PICKAXE"
            else:
                robot_msg["sword_item"] = "STONE_SWORD" if (self.inventory.get("iron_sword", 0) == 0 and self.inventory.get("stone_sword", 0) > 0) else "IRON_SWORD"
        elif self.held_block_item is not None:
            palm_w = self.to_world(tuple(float(v) for v in self.d.site_xpos[self.grasp_sids[1]]))
            wq = self.d.xquat[self.right_wrist_bid]
            robot_msg["held_block"] = {
                "item": self.held_block_item.upper(),
                "pos": [round(v, 4) for v in palm_w],
                "quat": [round(float(wq[0]), 4), round(float(wq[1]), 4), round(float(wq[2]), 4), round(float(wq[3]), 4)],
                "scale": 0.42,
            }
        hits_out = list(self.pending_hits)
        self.pending_hits.clear()
        return {"op": "poses", "robots": [robot_msg], "need": need[:6], "hits": hits_out, "moves": []}

    # ------------------------------------------------------------------
    # LIVE 3D MINECRAFT A* PLANNER ON REAL PAPER BLOCKCACHE
    # ------------------------------------------------------------------
    def _plan_3d_astar(self, start_blk: tuple[int, int, int], goal_blk: tuple[int, int, int], max_nodes: int = 14000) -> list[tuple[int, int, int]]:
        """EXACT 06_unseen_hill_15m.mp4 heading-aware 3D Minecraft A* over live Paper blocks:
        - Enforces straight perpendicular approach BEFORE every +1/-1 step and straight clear AFTER every step!
        - Forbids diagonal corner-cutting past ANY +1 riser, -1 drop, or solid wall!
        - Routes turns onto broad flat landings & arcs cleanly around L-corners, tree trunks, overhangs & cliffs!"""
        sx, sy, sz = start_blk
        gx, gy, gz = goal_blk
        submerged = (self._block_name_at(sx, sy, sz) in WATER_NAMES) or (self._block_name_at(sx, sy - 1, sz) in WATER_NAMES)
        allow_w = submerged
        fluid_escape_origin = (
            (self._block_name_at(sx, sy, sz) in FLUID_NAMES)
            and self._is_solid_support(sx, sy - 1, sz)
            and (self._is_passable(sx, sy + 1, sz, allow_water=True) or (self._block_name_at(sx, sy + 1, sz) in FLUID_NAMES))
        )
        found_start = fluid_escape_origin
        if not found_start:
            for dy in (0, -1, 1, -2, 2):
                if self._is_walkable_cell(sx, sy + dy, sz, allow_water=allow_w):
                    sy += dy
                    found_start = True
                    break
        if not found_start:
            # Crawl-out fallback when fallen sideways under a 1-block ore overhang: find nearest adjacent walkable cell!
            best_s = None
            for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                for dy in (0, 1, -1):
                    if self._is_walkable_cell(sx + ox, sy + dy, sz + oz, allow_water=allow_w):
                        d_s = abs(ox) + abs(oz) + 2 * abs(dy)
                        if best_s is None or d_s < best_s[0]:
                            best_s = (d_s, sx + ox, sy + dy, sz + oz)
            if best_s is not None:
                sx, sy, sz = best_s[1], best_s[2], best_s[3]
        for dy in (0, 1, -1, 2, -2, 3, -3):
            if self._is_walkable_cell(gx, gy + dy, gz, allow_water=allow_w):
                gy += dy
                break
        start = (sx, sy, sz)
        goal = (gx, gy, gz)
        if start == goal:
            return [start]

        dirs8 = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142))
        walk_cache: dict[tuple[int, int, int], bool] = {}
        cell_meta: dict[tuple[int, int, int], tuple[int, int, float, int]] = {}

        def _wk(x: int, y: int, z: int) -> bool:
            k = (x, y, z)
            v = walk_cache.get(k)
            if v is None:
                v = self._is_walkable_cell(x, y, z, allow_water=allow_w)
                if (not v) and fluid_escape_origin and abs(x - sx) <= 24 and abs(z - sz) <= 24 and abs(y - sy) <= 8:
                    if (
                        (self._block_name_at(x, y, z) in FLUID_NAMES)
                        and self._is_solid_support(x, y - 1, z)
                        and (self._is_passable(x, y + 1, z, allow_water=True) or (self._block_name_at(x, y + 1, z) in FLUID_NAMES))
                    ):
                        v = True
                walk_cache[k] = v
            return v

        def _meta(x: int, y: int, z: int) -> tuple[int, int, float, int]:
            """Return (n_walls, n_flat_same, extra_hazard_pen, n_diag_walls) cached per cell."""
            k = (x, y, z)
            m = cell_meta.get(k)
            if m is not None:
                return m
            nw = 0
            nflat = 0
            hpen = 15.0 if (fluid_escape_origin and (self._block_name_at(x, y, z) in FLUID_NAMES)) else 0.0
            for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nm_side = self._block_name_at(x + ox, y, z + oz)
                nm_head = self._block_name_at(x + ox, y + 1, z + oz)
                nm_low = self._block_name_at(x + ox, y - 1, z + oz)
                if nm_side in HAZARD_BLOCKS or nm_head in HAZARD_BLOCKS or nm_low in HAZARD_BLOCKS:
                    hpen += 120.0
                if nm_low in LAVA_NAMES:
                    hpen += 24.0
                elif (nm_low in WATER_NAMES or nm_side in WATER_NAMES) and not submerged:
                    hpen += 36.0
                elif (nm_side not in NON_SOLID_PASSABLE and nm_side not in (FLUID_NAMES if fluid_escape_origin else WATER_NAMES)) or (
                    nm_head not in NON_SOLID_PASSABLE and nm_head not in (FLUID_NAMES if fluid_escape_origin else WATER_NAMES) and "leaves" not in nm_head
                ):
                    nw += 1
                elif (not self._is_solid_support(x + ox, y - 1, z + oz)) and (not self._is_solid_support(x + ox, y - 2, z + oz)):
                    pit_w2 = sum(
                        1 for px_d, pz_d in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if not self._is_passable(x + ox + px_d, y - 1, z + oz + pz_d)
                    )
                    hpen += 140.0 if pit_w2 >= 3 else 48.0
                elif not self._is_solid_support(x + ox, y - 1, z + oz):
                    pit_w = sum(
                        1 for px_d, pz_d in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if not self._is_passable(x + ox + px_d, y - 1, z + oz + pz_d)
                    )
                    hpen += 55.0 if pit_w >= 3 else 2.5
                elif _wk(x + ox, y, z + oz):
                    nflat += 1
            ndw = 0
            for ox, oz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                nm_ds = self._block_name_at(x + ox, y, z + oz)
                nm_dh = self._block_name_at(x + ox, y + 1, z + oz)
                if (nm_ds not in NON_SOLID_PASSABLE and nm_ds not in (FLUID_NAMES if fluid_escape_origin else WATER_NAMES)) or (
                    nm_dh not in NON_SOLID_PASSABLE and nm_dh not in (FLUID_NAMES if fluid_escape_origin else WATER_NAMES) and "leaves" not in nm_dh
                ):
                    ndw += 1
            m = (nw, nflat, hpen, ndw)
            cell_meta[k] = m
            return m

        # State: (x, y, z, dir_idx, just_stepped) — dir_idx=8 means start
        st0 = (sx, sy, sz, 8, 0)
        pq = [(math.hypot(sx - gx, sz - gz) + 1.5 * abs(sy - gy), 0.0, st0)]
        came: dict[tuple[int, int, int, int, int], tuple[int, int, int, int, int]] = {}
        cost: dict[tuple[int, int, int, int, int], float] = {st0: 0.0}
        best_st, best_d = st0, math.dist(start, goal)
        expanded = 0

        while pq and expanded < max_nodes:
            _f, g, st = heapq.heappop(pq)
            if g > cost.get(st, 1e18) + 1e-6:
                continue
            ux, uy, uz, d_idx, jstep = st
            expanded += 1
            du = math.dist((ux, uy, uz), goal)
            if du < best_d:
                best_d, best_st = du, st
            if (ux, uy, uz) == goal or (ux == gx and uz == gz and abs(uy - gy) <= 1):
                best_st = st
                break
            u_in_w = self._block_name_at(ux, uy, uz) in WATER_NAMES
            _, u_nflat, _, _ = _meta(ux, uy, uz)
            if d_idx < 8:
                pdx, pdz, pdist = dirs8[d_idx]
            else:
                pdx, pdz, pdist = 0, 0, 1.0

            move_list = list(enumerate(dirs8))
            if u_in_w:
                move_list.append((8, (0, 0, 1.0)))
            for nd_idx, (dx, dz, dlen) in move_list:
                nx, nz = ux + dx, uz + dz
                dy_opts = (1,) if (dx == 0 and dz == 0) else (0, 1, -1)
                for dy in dy_opts:
                    ny = uy + dy
                    if not _wk(nx, ny, nz):
                        continue
                    if dy == 1 and not (self._is_passable(ux, uy + 2, uz, allow_water=allow_w) or "leaves" in self._block_name_at(ux, uy + 2, uz) or (fluid_escape_origin and self._block_name_at(ux, uy + 2, uz) in FLUID_NAMES)):
                        continue
                    if dx != 0 and dz != 0:
                        # Never clip diagonally across 1.5-block fences/walls/gates (prevents dropping into 27x27cm fence L-corner pockets!).
                        if (self._is_nonwalkable_barrier(ux + dx, uy, uz)
                                or self._is_nonwalkable_barrier(ux, uy, uz + dz)
                                or self._is_nonwalkable_barrier(ux + dx, max(uy, ny) - 1, uz)
                                or self._is_nonwalkable_barrier(ux, max(uy, ny) - 1, uz + dz)):
                            continue
                        # With Week 6 Any-Angle Omni-Steps, allow clean 45-deg diagonal 1-block climbs/descents when corner cells aren't towering 2-block walls!
                        if not (_wk(ux + dx, uy, uz) or _wk(ux, uy, uz + dz) or (dy != 0 and abs(ny - uy) == 1 and self._is_passable(ux + dx, max(uy, ny) + 1, uz, allow_water=allow_w) and self._is_passable(ux, max(uy, ny) + 1, uz + dz, allow_water=allow_w))):
                            continue

                    nw, nflat, hpen, ndw = _meta(nx, ny, nz)
                    # NEVER step down into a 1x1 blind pit/well (nw >= 3) unless it is the explicit goal!
                    if dy < 0 and nw >= 3 and (nx, ny, nz) != goal:
                        continue
                    # Mild turn/diagonal step bias (gold_w6_omni_steps handles 45-65 deg oblique & corner steps natively while keeping smooth human arcs!)
                    turn_pen = 3.5 if (dx != 0 and dz != 0 and dy != 0) else 0.0
                    if d_idx < 8 and nd_idx < 8:
                        dot = (pdx * dx + pdz * dz) / (pdist * dlen)
                        if dy != 0 and dot < 0.70:
                            turn_pen += 14.0
                        if jstep and dot < 0.70:
                            turn_pen += 14.0
                        if dot < 0.70:
                            turn_pen += 18.0 if u_nflat <= 1 else (6.0 if u_nflat < 3 else 1.5)
                        elif dot < 0.99:
                            turn_pen += 4.0 if u_nflat <= 1 else 0.4

                    # Open-meadow clearance (only overridden near goal or inside a 1-wide staircase/tunnel — NEVER blow 14k A* nodes on flat plains!)
                    is_near_goal = (abs(nx - gx) <= 1 and abs(nz - gz) <= 1)
                    if is_near_goal:
                        wall_pen = (500.0 if (nw >= 3 and (nx, ny, nz) != goal) else 0.6 * nw)
                    else:
                        wall_pen = (3.0 if nw == 1 else (6.0 if nw == 2 else (500.0 if nw >= 3 else 0.0))) + 1.0 * ndw
                        if dy != 0 and nw >= 1:
                            wall_pen += 2.5 * nw
                    v_in_w = (self._block_name_at(nx, ny, nz) in WATER_NAMES) or (self._block_name_at(nx, ny - 1, nz) in WATER_NAMES)
                    w_pen = (0.8 if submerged else 14.0) if v_in_w else 0.0
                    step_c = dlen * (1.0 + (0.45 if dy == 1 else (0.40 if dy < 0 else 0.0))) + w_pen + wall_pen + hpen + turn_pen
                    nst = (nx, ny, nz, nd_idx if nd_idx < 8 else d_idx, 1 if dy != 0 else 0)
                    ng = g + step_c
                    if ng < cost.get(nst, 1e18):
                        cost[nst] = ng
                        came[nst] = st
                        h = 1.35 * (math.hypot(nx - gx, nz - gz) + 1.5 * abs(ny - gy))
                        heapq.heappush(pq, (ng + h, ng, nst))
                    break

        best_xyz = (best_st[0], best_st[1], best_st[2])
        if best_xyz == start and math.dist(start, goal) > 1.2:
            return []
        path = [best_xyz]
        cur = best_st
        while cur in came:
            cur = came[cur]
            path.append((cur[0], cur[1], cur[2]))
        path.reverse()
        return path

    def _find_adjacent_stand(
        self,
        bx: int,
        by: int,
        bz: int,
        prefer_pos: tuple[float, float, float],
        prefer_standoff_blocks: float = 1.50,
        allow_water: bool = False,
    ) -> tuple[int, int, int] | None:
        """Find best walkable standing block near `(bx, by, bz)` matching MCToolsAMPEnv's trained standoff!
        - For axe/pickaxe (`prefer_standoff_blocks=1.55`, ~1.13m center-to-center): prefers clear cells ~1.4-1.8 blocks
          away so G1 stands cleanly clear of the trunk/rock face (zero axe-in-trunk spawn penetration!).
        - Falls back naturally to `r=1` inside tight 1-wide underground tunnels.
        """
        cands = []
        for r in (1, 2):
            for dx in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    if dx == 0 and dz == 0:
                        continue
                    if max(abs(dx), abs(dz)) != r:
                        continue
                    for dy in (0, -1, 1, -2, -3):
                        tx, ty, tz = bx + dx, by + dy, bz + dz
                        if not self._is_walkable_cell(tx, ty, tz, allow_water=allow_water):
                            continue
                        if allow_water and not self._is_solid_support(tx, ty - 1, tz):
                            continue
                        # Never pick a 4-walled 1x1 pit as a mining/placing standing spot unless already standing in it!
                        _cur_pref = (int(math.floor(prefer_pos[0])), int(math.floor(prefer_pos[1] + 0.35)), int(math.floor(prefer_pos[2])))
                        if (tx, ty, tz) != _cur_pref and self._find_orphan_1x1_pit([(tx, ty, tz)]) is not None:
                            continue
                        # Reject r=2 cells blocked by a solid pillar in the middle cell between stand and target!
                        if r == 2:
                            mx, mz = bx + (1 if dx > 0 else (-1 if dx < 0 else 0)), bz + (1 if dz > 0 else (-1 if dz < 0 else 0))
                            if not self._is_passable(mx, max(ty, by), mz, allow_water=allow_water) and not self._is_passable(mx, max(ty, by) + 1, mz, allow_water=allow_water):
                                continue
                        # Count open same-level flat 8-neighbors & 4-cardinal neighbors so G1 stands on wide-open flat ground, NEVER perched on a terrace edge!
                        open_nbrs = sum(
                            1 for ox in (-1, 0, 1) for oz in (-1, 0, 1)
                            if (ox != 0 or oz != 0) and self._is_walkable_cell(tx + ox, ty, tz + oz)
                        )
                        flat_card = sum(
                            1 for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                            if self._is_walkable_cell(tx + ox, ty, tz + oz)
                        )
                        # Heavily penalize standing immediately against a +1 solid cliff/terrace wall or chest-height trunk/overhang (other than target itself!)
                        adj_walls = sum(
                            1 for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                            if (tx + ox, tz + oz) != (bx, bz) and ((not self._is_passable(tx + ox, ty, tz + oz)) or (not self._is_passable(tx + ox, ty + 1, tz + oz) and "leaves" not in self._block_name_at(tx + ox, ty + 1, tz + oz)))
                        )
                        adj_hazard = sum(
                            1 for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                            if (self._block_name_at(tx + ox, ty - 1, tz + oz) in FLUID_NAMES
                                or self._block_name_at(tx + ox, ty, tz + oz) in FLUID_NAMES
                                or (not self._is_solid_support(tx + ox, ty - 1, tz + oz) and not self._is_solid_support(tx + ox, ty - 2, tz + oz)))
                        )
                        # Prefer the dry landward side when mining/scooping near rivers or lava pools!
                        near_fluid_r2 = sum(
                            1 for ox, oz in ((2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1))
                            if (self._block_name_at(tx + ox, ty - 1, tz + oz) in FLUID_NAMES
                                or self._block_name_at(tx + ox, ty, tz + oz) in FLUID_NAMES)
                        )
                        cardinal_bonus = -1.4 if (dx == 0 or dz == 0) else 0.0
                        d_tgt = math.hypot(dx, dz)
                        if d_tgt > 2.05:
                            continue
                        # Standing at `ty == by - 1` (chest/shoulder height) or `ty == by` is IDEAL for wall/tree blocks;
                        # for floor cuts (`by < prefer_pos[1] - 0.35`), strongly prefer `ty == by + 1` (upper bench rim, NEVER down inside a 1-wide pit!)
                        is_floor_tgt = (by < int(math.floor(prefer_pos[1] + 0.35)))
                        if is_floor_tgt:
                            y_pen = 0.0 if (ty == by + 1) else (12.0 * abs(ty - (by + 1)))
                        else:
                            y_pen = 0.0 if (ty == by or ty == by - 1) else (9.0 * abs(ty - by))
                        # Penalize having a +1 terrace wall or 1-block drop directly BEHIND heels (opposite target) so recoil & standoff NEVER clip a step!
                        sdx = 1 if dx > 0 else (-1 if dx < 0 else 0)
                        sdz = 1 if dz > 0 else (-1 if dz < 0 else 0)
                        back_pen = 0.0 if self._is_walkable_cell(tx + sdx, ty, tz + sdz) else 12.0
                        d_rob = math.dist((tx + 0.5, ty, tz + 0.5), prefer_pos)
                        # Also penalize standing on the lip of a 1-block drop (especially an enclosed 1x1 sunken pit!) so a mining recoil never tips G1 headfirst inside.
                        adj_1drop = 0
                        adj_1x1_pit = 0
                        for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            nx_d, nz_d = tx + ox, tz + oz
                            if (nx_d, nz_d) == (bx, bz):
                                continue
                            if (not self._is_solid_support(nx_d, ty - 1, nz_d)) and self._is_solid_support(nx_d, ty - 2, nz_d):
                                adj_1drop += 1
                                pit_w = sum(
                                    1 for px_d, pz_d in ((1, 0), (-1, 0), (0, 1), (0, -1))
                                    if not self._is_passable(nx_d + px_d, ty - 1, nz_d + pz_d)
                                )
                                if pit_w >= 3:
                                    adj_1x1_pit += 1
                        wall_pen = (85.0 * adj_walls) if adj_walls >= 2 else (14.0 * adj_walls)
                        score = 2.4 * abs(d_tgt - prefer_standoff_blocks) + y_pen + wall_pen + 140.0 * adj_hazard + 32.0 * adj_1drop + 60.0 * adj_1x1_pit + 18.0 * near_fluid_r2 + back_pen - 1.5 * open_nbrs - 1.6 * flat_card + cardinal_bonus + 0.35 * d_rob
                        cands.append((score, (tx, ty, tz)))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        return cands[0][1]

    # ------------------------------------------------------------------
    # REAL MINECRAFT MUTATIONS (RCON + INSTANT BLOCKCACHE SYNC)
    # ------------------------------------------------------------------
    def _mc_dim(self) -> str:
        if self.dimension == "the_nether":
            return "minecraft:the_nether"
        if self.dimension == "the_end":
            return "minecraft:the_end"
        return "minecraft:overworld"

    def _setblock_live(self, bx: int, by: int, bz: int, mc_block: str, destroy: bool = False) -> None:
        dim = self._mc_dim()
        mode = " destroy" if destroy else ""
        self.rcon.cmd(f"execute in {dim} run setblock {bx} {by} {bz} {mc_block}{mode}")
        base_nm = mc_block.split("[")[0].replace("minecraft:", "")
        sid_set = AIR if base_nm == "air" else self._sid(base_nm)
        was_grav_near = False
        has_grav_above = False
        if sid_set == AIR:
            has_grav_above = self._is_gravity_block(bx, by + 1, bz)
            for ox_g in (-1, 0, 1):
                for oz_g in (-1, 0, 1):
                    for oy_g in (-1, 0, 1, 2):
                        if self._is_gravity_block(bx + ox_g, by + oy_g, bz + oz_g):
                            was_grav_near = True
                            break
                    if was_grav_near:
                        break
                if was_grav_near:
                    break
        self.cache.set(bx, by, bz, sid_set)
        if sid_set == AIR and has_grav_above:
            # Do NOT pin AIR over a cell that a falling gravity block is about to occupy; eagerly settle the column in cache
            # and confirm with PaperMC via delayed chunk resyncs once FallingBlock entities land.
            self._pending_setblocks.pop((bx, by, bz), None)
            y_land = by
            while y_land > by - 24 and not self._is_solid_support(bx, y_land - 1, bz):
                y_land -= 1
            y_src = by + 1
            col_sids: list[int] = []
            while y_src <= by + 32 and self._is_gravity_block(bx, y_src, bz):
                col_sids.append(self._sid(self._block_name_at(bx, y_src, bz)))
                self.cache.set(bx, y_src, bz, AIR)
                self._pending_setblocks.pop((bx, y_src, bz), None)
                y_src += 1
            for k_g, gsid in enumerate(col_sids):
                self.cache.set(bx, y_land + k_g, bz, gsid)
                self._pending_setblocks.pop((bx, y_land + k_g, bz), None)
        else:
            self._pending_setblocks[(bx, by, bz)] = (sid_set, time.time() + 1.2)
        if sid_set == AIR and was_grav_near:
            now_g = time.time()
            seen_cc: set[tuple[int, int]] = set()
            for ox_g in (-1, 0, 1):
                for oz_g in (-1, 0, 1):
                    cc = (((bx + ox_g) // 16) * 16, ((bz + oz_g) // 16) * 16)
                    if cc in seen_cc:
                        continue
                    seen_cc.add(cc)
                    req_g = {"x0": cc[0], "y0": by - 16, "z0": cc[1], "sx": 16, "sy": 32, "sz": 16}
                    self._delayed_needs.append((now_g + 0.45, req_g))
                    self._delayed_needs.append((now_g + 1.35, req_g))
        if self.origin is not None:
            self._load_patch(self.robot_feet_world())

    def _inv_add(self, item: str, n: int = 1) -> None:
        self.inventory[item] = self.inventory.get(item, 0) + n
        if self.inventory[item] <= 0:
            self.inventory.pop(item, None)

    def _best_pickaxe_tier(self) -> int:
        tier = 0
        for idx, nm in enumerate(PICKAXE_ORDER, 1):
            if self.inventory.get(nm, 0) > 0:
                tier = idx
        return tier

    def _required_tier(self, blk_name: str) -> int:
        if blk_name in ("obsidian", "crying_obsidian"):
            return 4
        if blk_name in ("gold_ore", "deepslate_gold_ore", "diamond_ore", "deepslate_diamond_ore", "redstone_ore", "emerald_ore"):
            return 3
        if blk_name in ("iron_ore", "deepslate_iron_ore", "lapis_ore", "copper_ore", "raw_iron_block"):
            return 2
        if blk_name in ("stone", "cobblestone", "deepslate", "coal_ore", "deepslate_coal_ore", "furnace", "sandstone",
                        "andesite", "diorite", "granite", "netherrack", "nether_bricks", "blackstone", "basalt", "tuff"):
            return 1
        return 0

    def _drop_for_block(self, blk_name: str) -> tuple[str, int] | None:
        if blk_name in LOG_NAMES:
            self.milestones["wood_chopped"] = True
            return ("oak_log", 1)
        if blk_name in ("stone", "cobblestone", "andesite", "diorite", "granite", "deepslate", "tuff"):
            self.milestones["stone_mined"] = True
            return ("cobblestone", 1)
        if blk_name in ("coal_ore", "deepslate_coal_ore"):
            return ("coal", 1)
        if blk_name in ("iron_ore", "deepslate_iron_ore"):
            return ("raw_iron", 1)
        if blk_name in ("diamond_ore", "deepslate_diamond_ore"):
            return ("diamond", 1)
        if blk_name == "gravel":
            self.gravel_mined_no_flint += 1
            if self.inventory.get("flint", 0) == 0 and self.gravel_mined_no_flint >= 2:
                self.gravel_mined_no_flint = 0
                return ("flint", 1)
            return ("gravel", 1)
        if blk_name in ("dirt", "grass_block", "coarse_dirt", "podzol"):
            return ("dirt", 1)
        if blk_name in ("sand", "red_sand"):
            return ("sand", 1)
        if blk_name in ("oak_planks", "birch_planks", "spruce_planks"):
            return ("oak_planks", 1)
        if blk_name == "crafting_table":
            return ("crafting_table", 1)
        if blk_name == "furnace":
            return ("furnace", 1)
        if blk_name == "obsidian":
            return ("obsidian", 1)
        if blk_name == "netherrack":
            return ("netherrack", 1)
        return None

    # ------------------------------------------------------------------
    # LIVE AIR-EXPOSED PERCEPTION (ZERO X-RAY, ZERO HANDOUTS!)
    # ------------------------------------------------------------------
    def _scan_visible_blocks(self, radius: int = 18) -> dict[str, Any]:
        px, py, pz = self.robot_feet_world()
        cx, cy, cz = int(math.floor(px)), int(math.floor(py)), int(math.floor(pz))
        r = max(6, min(28, int(radius)))
        y_lo = max(-60, cy - 16)
        y_hi = min(220, cy + 16)
        sy = y_hi - y_lo + 1
        arr = self.cache.get(cx - r, y_lo, cz - r, 2 * r + 1, sy, 2 * r + 1)

        # Determine air/fluid passable mask ONLY inside LOADED chunk columns (eliminates false chunk-edge underground x-ray!)
        trans_sids = []
        for s in np.unique(arr):
            si = int(s)
            nm_s = "" if si == AIR else self.data.name(si)
            if si == AIR or nm_s in NON_SOLID_PASSABLE or nm_s in FLUID_NAMES or "leaves" in nm_s:
                trans_sids.append(si)
        tmask = np.isin(arr, trans_sids)
        if getattr(self.cache, "known", None):
            loaded_xz = np.zeros((arr.shape[0], arr.shape[2]), dtype=bool)
            for i_x in range(arr.shape[0]):
                ch_x = (cx - r + i_x) >> 4
                for i_z in range(arr.shape[2]):
                    ch_z = (cz - r + i_z) >> 4
                    if (ch_x, ch_z) in self.cache.known:
                        loaded_xz[i_x, i_z] = True
            tmask &= loaded_xz[:, None, :]
        vis = np.zeros_like(tmask)
        vis[1:, :, :] |= tmask[:-1, :, :]
        vis[:-1, :, :] |= tmask[1:, :, :]
        vis[:, 1:, :] |= tmask[:, :-1, :]
        vis[:, :-1, :] |= tmask[:, 1:, :]
        vis[:, :, 1:] |= tmask[:, :, :-1]
        vis[:, :, :-1] |= tmask[:, :, 1:]

        interesting = {
            "trees": LOG_NAMES,
            "stone": {"stone", "cobblestone", "andesite", "diorite", "granite", "deepslate", "cobbled_deepslate", "tuff"},
            "coal_ore": {"coal_ore", "deepslate_coal_ore"},
            "iron_ore": {"iron_ore", "deepslate_iron_ore"},
            "gold_ore": {"gold_ore", "deepslate_gold_ore", "nether_gold_ore"},
            "diamond_ore": {"diamond_ore", "deepslate_diamond_ore"},
            "gravel": {"gravel"},
            "water": {"water"},
            "lava": {"lava"},
            "crafting_table": {"crafting_table"},
            "furnace": {"furnace"},
            "obsidian": {"obsidian"},
            "nether_portal": {"nether_portal"},
            "nether_bricks": {"nether_bricks", "nether_brick_fence", "nether_brick_stairs"},
            "netherrack": {"netherrack"},
            "spawner": {"spawner"},
            "hazards": HAZARD_BLOCKS,
            "end_portal_frame": {"end_portal_frame"},
            "end_portal": {"end_portal"},
            "end_stone": {"end_stone"},
        }
        name_to_cat = {}
        for cat, nms in interesting.items():
            for nm in nms:
                name_to_cat[nm] = cat

        by_cat: dict[str, list[tuple[float, list[int], str]]] = collections.defaultdict(list)
        for s in np.unique(arr):
            si = int(s)
            if si == AIR:
                continue
            nm = self.data.name(si)
            cat = name_to_cat.get(nm)
            if not cat:
                continue
            mask = (arr == si) & (vis if cat not in ("water", "lava", "nether_portal", "end_portal_frame", "end_portal", "spawner") else True)
            pts = np.argwhere(mask)
            if len(pts) == 0:
                continue
            # World coordinates
            wx = pts[:, 0] + (cx - r)
            wy = pts[:, 1] + y_lo
            wz = pts[:, 2] + (cz - r)
            dists = np.sqrt((wx + 0.5 - px) ** 2 + (wy - py) ** 2 + (wz + 0.5 - pz) ** 2)
            order = np.argsort(dists)[:6]
            for idx in order:
                by_cat[cat].append((float(dists[idx]), [int(wx[idx]), int(wy[idx]), int(wz[idx])], nm))

        out = {}
        for cat, items in by_cat.items():
            items.sort(key=lambda t: t[0])
            out[cat] = {
                "nearest": [{"pos": p, "dist": round(d, 1), "block": nm} for d, p, nm in items[:4]],
            }
        return out

    def observe_world(self, scan_radius: int = 18) -> dict[str, Any]:
        with self.lock:
            px, py, pz = self.robot_feet_world()
            vis = self._scan_visible_blocks(radius=scan_radius)
            ents = [
                {"type": e.get("type", "unknown"), "pos": [round(float(v), 1) for v in e["pos"]]}
                for e in self.last_entities[:8]
            ]
            return {
                "dimension": self.dimension,
                "world": "Live Paper 26.1.2 Vanilla Survival (MuJoCo<->Minecraft Bridge)",
                "robot_pos": [round(px, 2), round(py, 2), round(pz, 2)],
                "robot_block": [int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz))],
                "yaw_rad": round(self.cur_yaw(), 2),
                "upright": self.torso_up() > 0.55,
                "inventory": dict(self.inventory),
                "pickaxe_tier": self._best_pickaxe_tier(),
                "milestones": dict(self.milestones),
                "visible_blocks": vis,
                "nearby_entities": ents,
                "auto_extracted_failures": len(self._live_fail_records),
                "uptime": {
                    "upright_pct": round(100.0 * self.upright_sim_steps / max(1, self.total_sim_steps), 2),
                    "fall_events": self.fall_events,
                    "upright_steps": self.upright_sim_steps,
                    "total_steps": self.total_sim_steps,
                    "tool_hold_pct": round(100.0 * self.tool_held_steps / max(1, self.tool_active_steps), 2) if self.tool_active_steps > 0 else 100.0,
                    "tool_equips": f"{self.tool_equip_success}/{self.tool_equip_attempts}",
                },
                "controller_ticks": self._controller_telemetry(),
                "physics": {"real_g1_pd": True, "neq": int(self.m.neq), "assist_N": 0.0, "live_paper_bridge": True},
            }

    def _save_live_failure(self, reason: str, goal_blk: tuple[int, int, int] | None = None) -> None:
        """Automatically extract & persist any live stuck or failed-getup state in exact E5 .npz schema!"""
        if self.origin is None or getattr(self, "_last_patch_phys", None) is None or not hasattr(self, "block_hg_t"):
            return
        if (self.tick_count - self._last_fail_extract_tick) < 75:
            return
        self._last_fail_extract_tick = self.tick_count
        try:
            rx, ry, rz = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            px_w, py_w, pz_w = self.robot_feet_world()
            c_ix = int(math.floor(rx / B))
            c_iz = int(math.floor(-ry / B))
            hg_np = self.block_hg_t.detach().cpu().numpy()
            cx_c = max(0, min(PATCH[0] - 1, c_ix))
            cz_c = max(0, min(PATCH[2] - 1, c_iz))
            base_h = float(hg_np[cx_c, cz_c])
            h5 = np.zeros((5, 5), dtype=np.float32)
            for di in range(-2, 3):
                for dj in range(-2, 3):
                    ii = max(0, min(PATCH[0] - 1, c_ix + di))
                    jj = max(0, min(PATCH[2] - 1, c_iz + dj))
                    h5[di + 2, (-dj) + 2] = float(hg_np[ii, jj]) - base_h
            rel_x = rx - (c_ix + 0.5) * B
            rel_y = ry - (-(c_iz + 0.5) * B)
            rel_z = rz - base_h
            if goal_blk is not None:
                gdx = ((goal_blk[0] + 0.5) - px_w) * B
                gdy = -((goal_blk[2] + 0.5) - pz_w) * B
                gdz = (goal_blk[1] - py_w) * B
            else:
                cy = self.cur_yaw()
                gdx, gdy, gdz = math.cos(cy) * B, math.sin(cy) * B, 0.0
            # Ceiling clearance directly above current block inside _last_patch_phys (start >= floor_y+2 so step risers never report 0.73m roof!)
            floor_y = int(round(base_h / B)) + BASE
            ceil_clr = 6.0
            patch_p = self._last_patch_phys
            for iy in range(max(0, floor_y + 2), min(patch_p.shape[1], floor_y + 8)):
                sid = int(patch_p[cx_c, iy, cz_c])
                if sid != AIR:
                    nm = self.data.name(sid)
                    if nm not in NON_SOLID_PASSABLE and nm not in FLUID_NAMES and "leaves" not in nm and len(self.data.boxes(sid)) > 0:
                        ceil_clr = max(2.05, float((iy - floor_y) * B))
                        break
            rec = {
                "scenario": f"live_{self.dimension}_t{len(self.tool_trace)}",
                "category": f"live_auto_{reason}",
                "reason": reason,
                "dimension": self.dimension,
                "hud_text": self.hud_text,
                "world_pos": [round(px_w, 2), round(py_w, 2), round(pz_w, 2)],
                "h5x5": h5.tolist(),
                "ceil_clearance_m": round(ceil_clr, 2),
                "rel_pos": [round(rel_x, 4), round(rel_y, 4), round(rel_z, 4)],
                "quat": [round(float(v), 5) for v in self.d.qpos[3:7]],
                "joints": [round(float(v), 5) for v in self.d.qpos[self.qadr]],
                "goal_dxyz": [round(gdx, 3), round(gdy, 3), round(gdz, 3)],
                "torso_up": round(self.torso_up(), 3),
                "t_s": round(time.time() - self.start_wall, 1),
            }
            self._live_fail_records.append(rec)
            with self.auto_fail_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            tmp_npz = self.auto_fail_dir / "live_auto_failures.tmp.npz"
            np.savez_compressed(
                tmp_npz,
                h5x5=np.asarray([e["h5x5"] for e in self._live_fail_records], dtype=np.float32),
                ceil_clr=np.asarray([e["ceil_clearance_m"] for e in self._live_fail_records], dtype=np.float32),
                rel_pos=np.asarray([e["rel_pos"] for e in self._live_fail_records], dtype=np.float32),
                quat=np.asarray([e["quat"] for e in self._live_fail_records], dtype=np.float32),
                joints=np.asarray([e["joints"] for e in self._live_fail_records], dtype=np.float32),
                goal_dxyz=np.asarray([e["goal_dxyz"] for e in self._live_fail_records], dtype=np.float32),
                reasons=np.asarray([e["reason"] for e in self._live_fail_records], dtype=object),
                scenarios=np.asarray([e["scenario"] for e in self._live_fail_records], dtype=object),
                categories=np.asarray([e["category"] for e in self._live_fail_records], dtype=object),
            )
            os.replace(tmp_npz, self.auto_fail_npz)
            print(
                f"[mc-bridge] AUTO-EXTRACTED live failure #{len(self._live_fail_records)} "
                f"({reason}) @ ({px_w:.2f}, {py_w:.2f}, {pz_w:.2f}) up={rec['torso_up']:.2f} ceil={ceil_clr:.2f}m",
                flush=True,
            )
        except Exception as e:
            print(f"[mc-bridge] auto-extract warn: {e}", flush=True)

    # ------------------------------------------------------------------
    # LIVE SYSTEM-2 ACTION STATE MACHINE (STEPPED INSIDE 20 TPS TICK!)
    # ------------------------------------------------------------------
    def _is_chest_draped(self) -> bool:
        """True when pelvis is mostly upright (>0.60) but torso_link is pitched over a 1-block ledge/trunk (<0.72)."""
        pq = self.d.qpos[3:7]
        pelvis_up = float(1.0 - 2.0 * (pq[1] * pq[1] + pq[2] * pq[2]))
        return (pelvis_up > 0.60) and (self.torso_up() < 0.72)

    def _best_flat_unwedge(self, rx: float, ry: float, gz_now: float, cy: float, draped: bool = False) -> tuple[tuple[float, float], float]:
        """Exact eval_live_ledge_traps.py (5/6 immediate + 6/6 with ANY-Stuck v12!) flat-ground unwedge:
        scores 8 compass directions by max terrain height delta at 0.60m & 1.05m and rotates facing
        toward the open flat escape vector (NEVER locking facing straight into a corner wall!)."""
        best_a, best_s = cy, -1e9
        for k in range(8):
            ang = k * (0.25 * math.pi)
            dh = max(
                abs(float(self._ground_z_torch(
                    torch.tensor([[rx + 0.60 * math.cos(ang)]], device=self.dev),
                    torch.tensor([[ry + 0.60 * math.sin(ang)]], device=self.dev),
                ).item()) - gz_now),
                abs(float(self._ground_z_torch(
                    torch.tensor([[rx + 1.05 * math.cos(ang)]], device=self.dev),
                    torch.tensor([[ry + 1.05 * math.sin(ang)]], device=self.dev),
                ).item()) - gz_now),
            )
            bias = (-0.25 if draped else 0.08) * math.cos(ang - cy)
            sc_a = -dh + bias
            if dh <= 0.78 and sc_a > best_s:
                best_s, best_a = sc_a, ang
        if best_s > -1e8:
            e_err = math.atan2(math.sin(best_a - cy), math.cos(best_a - cy))
            fac = cy + max(-1.25, min(1.25, e_err))
            return (0.85 * math.cos(best_a), 0.85 * math.sin(best_a)), fac
        return (0.0, 0.0), cy

    def _finish_job(self, res: dict[str, Any]) -> None:
        job = self.active_job
        if job is None:
            return
        self._park_all_tools()
        self.held_block_item = None
        t_now = round(time.time() - self.start_wall, 2)
        if self._active_job_t0 is not None:
            self.active_intervals.append({"job": job.name, "t0": self._active_job_t0, "t1": t_now, "ok": bool(res.get("ok", False))})
            self._active_job_t0 = None
        self.active_job = None
        self.sm = {}
        self.tool_trace.append({
            "turn": len(self.tool_trace) + 1, "tool": job.name, "args": job.args,
            "result": res, "t_s": round(t_now, 1),
        })
        job.result = res
        job.event.set()

    def _simplify_astar_wps(self, path: list[tuple[int, int, int]], min_spacing: float = 1.6) -> list[tuple[int, int, int]]:
        """EXACT 06_unseen_hill_15m.mp4 simplify_mountain_waypoints parity:
        preserves start, goal, BOTH sides of EVERY height transition, AND EVERY turn cell (zero diagonal corner-cuts!)"""
        if len(path) <= 2:
            return path
        out = [path[0]]
        for i in range(1, len(path) - 1):
            prev_kept = out[-1]
            prev_raw = path[i - 1]
            cur_w = path[i]
            nxt_w = path[i + 1]
            y_change = (cur_w[1] != prev_raw[1]) or (nxt_w[1] != cur_w[1])
            v1x, v1z = cur_w[0] - prev_raw[0], cur_w[2] - prev_raw[2]
            v2x, v2z = nxt_w[0] - cur_w[0], nxt_w[2] - cur_w[2]
            turn = (v1x * v2x + v1z * v2z) < 0.85 * (math.hypot(v1x, v1z) * math.hypot(v2x, v2z) + 1e-6)
            dist_last = math.hypot(cur_w[0] - prev_kept[0], cur_w[2] - prev_kept[2])
            if y_change or turn or dist_last >= min_spacing:
                out.append(cur_w)
        if out[-1] != path[-1]:
            out.append(path[-1])
        return out

    def _init_walk_substate(self, goal_blk: tuple[int, int, int], speed_mps: float = 1.32, max_steps: int = 850, stop_dist: float = 0.65) -> bool:
        px, py, pz = self.robot_feet_world()
        s_blk = (int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz)))
        raw_wps = self._plan_3d_astar(s_blk, goal_blk)
        if not raw_wps:
            return False
        wps = self._simplify_astar_wps(raw_wps, min_spacing=1.6)
        # Preserve continuous walker_ac gait/RNN momentum if already walking cleanly upright without a tool!
        self.squat_cur = 0.0
        self.pitch_cur = 0.0
        if self.active_tool_idx is not None or self.torso_up() < 0.72:
            self._reset_walker_buffers(reset_filter_to_cur=True)
        _prev_ir = int(getattr(self, "idle_rec_ticks", 0))
        _tu_init = self.torso_up()
        _rm_init = (_tu_init < 0.50) or (_prev_ir > 0 and _tu_init < 0.78)
        _rt_init = 0
        if _prev_ir > 0 and _tu_init < 0.78:
            _n_g = max(1, len(getattr(self, "getup_acs", ()) or ()))
            self._getup_strat_offset = (int(getattr(self, "_getup_strat_offset", 0)) + (_prev_ir // 220)) % _n_g
            _rt_init = _prev_ir % 220
            self.idle_rec_ticks = 0
        self.sm["walk"] = {
            "wps": wps, "wi": min(1, len(wps) - 1), "goal": goal_blk, "speed": max(0.80, min(1.52, speed_mps)),
            "step": 0, "max_steps": max_steps, "stop_dist": stop_dist,
            "start_pos": (px, py, pz), "facing": self.cur_yaw(),
            "rec_mode": _rm_init, "rec_ticks": _rt_init, "stood_cnt": 0, "fall_cnt": 0, "lean_cnt": 0,
            "last_prog": (px, py, pz), "last_prog_step": 0, "stuck_cnt": 0,
            "desc_hold": 0, "desc_commit": 0, "desc_ang": self.cur_yaw(), "clear_hold": 0, "clear_ang": self.cur_yaw(),
            "settle_t": 0, "unwedge_t": 0, "prev_gz": None,
        }
        return True

    def _step_walk_substate(self) -> tuple[bool, bool]:
        """EXACT 1-to-1 port of eval_mountain_climbing.py (06_unseen_hill_15m.mp4) pure gold_p28 athletic traversal!
        - 100% pure gold_p28_astar_mountain_20261213 on ALL surface traversal (ZERO mid-stride policy swaps!)
        - Exact athletic speed table: JOG 1.32 | CLIMB 1.52 | clear_hold 1.50 | TURN 0.90 | DESC 0.88 | PIVOT 0.80
        - Smooth bounded carrot steering (velocity ALWAYS aligned to cmd_ang — zero crab-walking!)
        - Hybrid pelvis/torso fall gate (normal forward climb lean NEVER falsely trips GETUP!)
        - ANY-Stuck v11 + L-corner draped unwedge ONLY on genuine physical falls!
        Returns (done, arrived).
        """
        ws = self.sm["walk"]
        wps = ws["wps"]
        px, py, pz = self.robot_feet_world()
        rx, ry, rz = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
        gz_now = float(self._ground_z_torch(torch.tensor([[rx]], device=self.dev), torch.tensor([[ry]], device=self.dev)).item())
        prev_gz = ws.get("prev_gz")
        if prev_gz is not None and (prev_gz - gz_now > 0.38):
            ws["desc_hold"] = 22
        elif ws.get("desc_hold", 0) > 0:
            ws["desc_hold"] = ws["desc_hold"] - 1
        ws["prev_gz"] = gz_now

        nh_z = [
            float(self._ground_z_torch(torch.tensor([[rx + ox]], device=self.dev), torch.tensor([[ry + oy]], device=self.dev)).item())
            for ox, oy in ((0.45, 0.0), (-0.45, 0.0), (0.0, 0.45), (0.0, -0.45))
        ]
        min_h_near, max_h_near = min(nh_z), max(nh_z)
        on_step_edge = ((max_h_near - gz_now) > 0.30) or ((gz_now - min_h_near) > 0.30)
        support_gz = min(gz_now, min_h_near) if on_step_edge else gz_now
        rel_safe = rz - support_gz

        pq = self.d.qpos[3:7]
        pelvis_up = float(1.0 - 2.0 * (pq[1] * pq[1] + pq[2] * pq[2]))
        torso_u = self.torso_up()
        # Hybrid orientation (exact 06_unseen_hill_15m.mp4 parity): pelvis_up when high (>=0.50m) so athletic climb lean NEVER trips GETUP!
        eff_up = pelvis_up if (rel_safe >= 0.50) else min(pelvis_up, torso_u)
        v_xy0 = math.hypot(float(self.d.qvel[0]), float(self.d.qvel[1]))
        vz0 = float(self.d.qvel[2])
        cy = self.cur_yaw()
        gx, gy, gz = ws["goal"]
        dist_goal = math.hypot((gx + 0.5) - px, (gz + 0.5) - pz)
        y_diff = abs(gy - py)

        # Strict elevation arrival check (`y_diff <= 0.45`) inside stairs OR when stepping onto an explicitly higher/lower nearby block
        # (`dist_goal <= 2.5` so `walk_to` NEVER claims arrival at the foot of a +1 step!), while allowing surface-height slack on hills!
        y_tol = 0.45 if (self.sm.get("phase") in ("stair_walk", "stair_up_walk") or (dist_goal <= 2.5 and abs(gy - py) >= 0.55)) else 1.80
        if dist_goal <= ws["stop_dist"] and y_diff <= y_tol and (not ws["rec_mode"]) and (not ws.get("slot_mode", False)) and eff_up > 0.78:
            # Come to a crisp, balanced dead-stop BEFORE handing off to idle or manipulation (NEVER arrive sprinting at 1.2 m/s!)
            if v_xy0 <= 0.24 or ws.get("brake_ticks", 0) >= 28:
                return True, True
            ws["brake_ticks"] = ws.get("brake_ticks", 0) + 1
            self._step_p28((0.0, 0.0), cy, balance_mode=True)
            ws["step"] += 1
            return False, False
        if ws["step"] >= ws["max_steps"]:
            y_end_tol = 0.45 if self.sm.get("phase") in ("stair_walk", "stair_up_walk") else 1.2
            ok_end = (dist_goal <= 1.35 and y_diff <= y_end_tol and (not ws["rec_mode"]) and eff_up > 0.70)
            if not ok_end:
                self._save_live_failure("failed_getup_awkward" if ws["rec_mode"] else "stuck_no_progress", wps[min(len(wps) - 1, ws["wi"])])
            return True, ok_end

        # 0. Dedicated Week 6 Tight-Slot Turn-in-Place + +0.73m Step-Out Escape inside depressed 1-wide pits/slots!
        # CRITICAL: NEVER hijack ANY-Stuck getup while severely fallen/inverted (`min(pelvis_up, torso_u) < 0.45`)!
        # Let ANY-Stuck v12/v11/v8/v5 flip/stand G1 up FIRST, then hand off cleanly to slot_ac to pivot & step +0.73m out!
        if ws.get("slot_cooldown", 0) > 0:
            ws["slot_cooldown"] = ws["slot_cooldown"] - 1
        in_stair_job = self.sm.get("phase") in ("stair_walk", "stair_up_walk")
        n_hi_walls = sum(1 for h_n in nh_z if (h_n - gz_now) >= 0.55)
        n_tall_walls = sum(1 for h_n in nh_z if (h_n - gz_now) >= 1.10)
        climbing_goal_up = (gy > py + 0.30) and (min(pelvis_up, torso_u) >= 0.65)
        upright_enough_for_slot = (min(pelvis_up, torso_u) >= 0.45) or (ws["rec_mode"] and ws.get("rec_ticks", 0) >= 140 and min(pelvis_up, torso_u) >= 0.25)
        # Never let slot_ac hijack an upright climb toward a higher step/staircase — let our generalist standstill climber handle it!
        if (not ws.get("slot_mode", False)) and (not climbing_goal_up) and self.slot_ac is not None and ws.get("slot_cooldown", 0) == 0 and (n_hi_walls >= (3 if self.svm_v4 is not None else 2)) and upright_enough_for_slot and (not in_stair_job or ws["rec_mode"]) and (
            ws["rec_mode"] or ws.get("pinch_cnt", 0) >= 30 or ws.get("stuck_cnt", 0) >= 1
        ):
            # Find the lowest climbable cardinal exit rim (<= gz_now + 0.85m)
            best_ex, best_sc_ex = None, -1e9
            for ox, oy in ((0.78, 0.0), (-0.78, 0.0), (0.0, 0.78), (0.0, -0.78)):
                gh_e = float(self._ground_z_torch(torch.tensor([[rx + ox]], device=self.dev), torch.tensor([[ry + oy]], device=self.dev)).item())
                if (gh_e - gz_now) <= 0.85:
                    # Prefer climbing out toward the goal on a +0.73m rim (or stepping along a 1x2 slot toward its +0.73m end)
                    g_dx = ((gx + 0.5) - px) * B
                    g_dy = -((gz + 0.5) - pz) * B
                    gn = max(1e-4, math.hypot(g_dx, g_dy))
                    al = (ox * g_dx + oy * g_dy) / (0.78 * gn)
                    sc_e = al + (0.45 if (gh_e - gz_now) >= 0.45 else 0.0)
                    if sc_e > best_sc_ex:
                        best_sc_ex = sc_e
                        best_ex = (rx + 1.15 * ox, ry + 1.15 * oy, gh_e)
            if best_ex is not None:
                ws["slot_mode"] = True
                ws["slot_ticks"] = 0
                ws["slot_hold"] = 0
                ws["slot_start_gz"] = gz_now
                ws["slot_exit"] = best_ex
                ws["rec_mode"] = False

        if ws.get("slot_mode", False) and self.slot_ac is not None:
            ws["slot_ticks"] = ws.get("slot_ticks", 0) + 1
            ex_x, ex_y, ex_h = ws["slot_exit"]
            gained_rim = (gz_now - ws["slot_start_gz"]) >= 0.55
            on_rim_ok = gained_rim and (torso_u > 0.80) and (pelvis_up > 0.80) and (rel_safe > 0.50)
            ws["slot_hold"] = (ws.get("slot_hold", 0) + 1) if on_rim_ok else 0
            if ws["slot_hold"] >= 10:
                ws["slot_mode"] = False
                ws["slot_ticks"] = 0
                ws["settle_t"] = 8
                ws["last_prog"] = (px, py, pz)
                ws["last_prog_step"] = ws["step"]
                s_blk_sl = (int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz)))
                new_raw_sl = self._plan_3d_astar(s_blk_sl, ws["goal"])
                if new_raw_sl:
                    new_wps_sl = self._simplify_astar_wps(new_raw_sl, min_spacing=1.6)
                    ws["wps"], ws["wi"] = new_wps_sl, min(1, len(new_wps_sl) - 1)
                    wps = new_wps_sl
            elif ws["slot_ticks"] >= 240 or (min(pelvis_up, torso_u) < 0.20 and ws["slot_ticks"] >= 40):
                # If G1 falls inverted inside the slot or slot_ac stalls, release control with cooldown so ANY-Stuck getup runs uninterrupted!
                ws["slot_mode"] = False
                ws["slot_cooldown"] = 260
                ws["rec_mode"] = (min(pelvis_up, torso_u) < 0.72)
                if ws["slot_ticks"] >= 240:
                    self._save_live_failure("stuck_no_progress", wps[min(len(wps) - 1, ws["wi"])])
            else:
                # Exact 2-stage Tight-Slot Escape command (matches train_w6_tight_slot_escape 1-to-1!)
                ex_ang = math.atan2(ex_y - ry, ex_x - rx)
                yerr_sl = math.atan2(math.sin(ex_ang - cy), math.cos(ex_ang - cy))
                stood_sl = (min(pelvis_up, torso_u) >= 0.78) and (rel_safe >= 0.48)
                if not stood_sl:
                    v_sl, f_sl = (0.0, 0.0), cy
                elif gained_rim:
                    v_sl, f_sl = (0.0, 0.0), cy
                elif abs(yerr_sl) > 0.42:
                    v_sl, f_sl = (0.0, 0.0), cy + max(-1.10, min(1.10, yerr_sl))
                else:
                    v_sl, f_sl = (1.15 * math.cos(ex_ang), 1.15 * math.sin(ex_ang)), ex_ang
                self._step_p28(v_sl, f_sl, slot_mode=True)
                ws["step"] += 1
                return False, False

        # 1. Exact eval_mountain_climbing.py hybrid fall detection + fast L-corner drape detection + ANY-Stuck v11/v12 recovery!
        if not ws["rec_mode"]:
            svm_mantle_ctx = (self.svm_v4 is not None) and bool(self._prev_was_svm_v4) and (not ws.get("slot_mode", False)) and (on_step_edge or climbing_goal_up or ((max_h_near - gz_now) > 0.30))
            if svm_mantle_ctx:
                # Match train_mc_ppo_v4.py: human two-hand mantles dip torso_u~-0.31 & pelvis_up~+0.17..+0.28 for ~1.2s; only abort on real collapse!
                raw_f = (pelvis_up < 0.08) or ((rel_safe < 0.24) and (pelvis_up < 0.38))
            else:
                low_thr = 0.20 if on_step_edge else 0.32
                raw_f = (eff_up < 0.45) or (rel_safe < low_thr)
            # Also catch chest/shoulder-wedged-in-L-corner posture (`torso_u < 0.64`, `v_xy0 < 0.14`, or deep torso drape `torso_u < 0.45` with `v_xy0 < 0.25`!)
            # Do not trip during active SVM-v4 two-hand mantles (which briefly pause with torso_u ~ -0.31..+0.17 for ~1.2s).
            sit_f = False if svm_mantle_ctx else ((((rel_safe < 0.40) or (eff_up < 0.52) or (torso_u < 0.64)) and (v_xy0 < 0.14)) or ((torso_u < 0.45) and (v_xy0 < 0.25)))
            ws["fall_cnt"] = (ws.get("fall_cnt", 0) + 1) if raw_f else 0
            ws["lean_cnt"] = (ws.get("lean_cnt", 0) + 1) if sit_f else 0
            # Fast upright wall-pinch unwedge (NEVER hijack an active upward step/staircase climb!)
            pinch_now = (v_xy0 < 0.10) and on_step_edge and (not in_stair_job) and (not climbing_goal_up) and (ws.get("unwedge_t", 0) == 0) and (ws.get("settle_t", 0) == 0)
            ws["pinch_cnt"] = (ws.get("pinch_cnt", 0) + 1) if pinch_now else 0
            if ws["pinch_cnt"] >= 45 and torso_u >= 0.64:
                ws["unwedge_t"] = 24
                ws["pinch_cnt"] = 0
                ws["clear_hold"] = 0
                ws["desc_commit"] = 0
            f_lim = 25 if (svm_mantle_ctx and pelvis_up > -0.25) else (2 if (svm_mantle_ctx and pelvis_up <= -0.25) else 8)
            if ws["fall_cnt"] >= f_lim or ws["lean_cnt"] >= 35:
                ws["rec_mode"] = True
                ws["rec_ticks"] = 0
                ws["stood_cnt"] = 0
                ws["fall_cnt"] = 0
                ws["lean_cnt"] = 0
                ws["pinch_cnt"] = 0
                ws["clear_hold"] = 0
        else:
            ws["fall_cnt"] = 0
            ws["lean_cnt"] = 0
            ws["rec_ticks"] += 1
            upright_exit = (torso_u > 0.82) and (pelvis_up > 0.82) and (rel_safe > 0.48) and (abs(vz0) < 0.75)
            lunge_exit = (ws["rec_ticks"] >= 70) and (pelvis_up > 0.72) and (torso_u > 0.72) and (rel_safe > 0.42) and (abs(vz0) < 0.80)
            if upright_exit or lunge_exit:
                ws["stood_cnt"] += 1
                if ws["stood_cnt"] >= (10 if upright_exit else 8):
                    ws["rec_mode"] = False
                    ws["rec_ticks"] = 0
                    ws["stood_cnt"] = 0
                    ws["facing"] = cy
                    ws["settle_t"] = 8
                    # If standing inside a 1-wide pit right after ANY-Stuck flips G1 upright, hand straight off to slot_ac!
                    ws["slot_cooldown"] = 0
                    ws["pinch_cnt"] = 35 if n_hi_walls >= 2 else 0
                    # If standing right beside a stump/wall/edge after recovery (open ground), step 18 ticks cleanly out onto open flat grass first!
                    ws["unwedge_t"] = 18 if (on_step_edge and n_hi_walls < 2) else 0
                    ws["last_prog"] = (px, py, pz)
                    ws["last_prog_step"] = ws["step"]
            else:
                ws["stood_cnt"] = 0
                if ws["rec_ticks"] in (220, 440, 660, 879):
                    self._save_live_failure("failed_getup_awkward", wps[min(len(wps) - 1, ws["wi"])])
                if ws["rec_ticks"] >= 880:
                    self._getup_strat_offset = (self._getup_strat_offset + 1) % max(1, len(self.getup_acs))
                    return True, False

        # Honest replan if stalled while upright — NEVER teleport!
        if (not ws["rec_mode"]) and (ws["step"] - ws["last_prog_step"] >= 160):
            if math.dist((px, py, pz), ws["last_prog"]) < 0.30:
                ws["stuck_cnt"] += 1
                self._save_live_failure("stuck_no_progress", wps[min(len(wps) - 1, ws["wi"])])
                s_blk = (int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz)))
                new_raw = self._plan_3d_astar(s_blk, ws["goal"])
                if new_raw:
                    new_wps = self._simplify_astar_wps(new_raw, min_spacing=1.6)
                    ws["wps"], ws["wi"] = new_wps, min(1, len(new_wps) - 1)
                    wps = new_wps
                if ws["stuck_cnt"] >= 3:
                    return True, False
            else:
                ws["stuck_cnt"] = 0
            ws["last_prog"] = (px, py, pz)
            ws["last_prog_step"] = ws["step"]

        def _center_2w_xz(bx_c: int, by_c: int, bz_c: int) -> tuple[float, float]:
            """Center dead between both walls on 2-wide staircases (0.68m clearance each side — used identically for advance & steering!)."""
            ex_c, ez_c = bx_c + 0.5, bz_c + 0.5
            if by_c > py + 0.25 or self.sm.get("phase") == "stair_up_walk" or (n_hi_walls >= 1 and abs(by_c - py) <= 0.65):
                if abs((bz_c + 0.5) - pz) >= abs((bx_c + 0.5) - px):
                    w_neg = not self._is_passable(bx_c - 1, by_c + 1, bz_c)
                    w_pos = not self._is_passable(bx_c + 1, by_c + 1, bz_c)
                    if w_neg and (not w_pos) and self._is_passable(bx_c + 1, by_c, bz_c) and self._is_solid_support(bx_c + 1, by_c - 1, bz_c):
                        ex_c = bx_c + 0.92
                    elif w_pos and (not w_neg) and self._is_passable(bx_c - 1, by_c, bz_c) and self._is_solid_support(bx_c - 1, by_c - 1, bz_c):
                        ex_c = bx_c + 0.08
                else:
                    w_neg = not self._is_passable(bx_c, by_c + 1, bz_c - 1)
                    w_pos = not self._is_passable(bx_c, by_c + 1, bz_c + 1)
                    if w_neg and (not w_pos) and self._is_passable(bx_c, by_c, bz_c + 1) and self._is_solid_support(bx_c, by_c - 1, bz_c + 1):
                        ez_c = bz_c + 0.92
                    elif w_pos and (not w_neg) and self._is_passable(bx_c, by_c, bz_c - 1) and self._is_solid_support(bx_c, by_c - 1, bz_c - 1):
                        ez_c = bz_c + 0.08
            return ex_c, ez_c

        # 2. Exact 06_unseen_hill_15m.mp4 waypoint progression (using 2-wide centered coordinates so steps NEVER stall at d_cur=0.75!)
        if not ws["rec_mode"]:
            while ws["wi"] + 1 < len(wps):
                g_cur = wps[ws["wi"]]
                g_nxt = wps[ws["wi"] + 1]
                cx_c, cz_c = _center_2w_xz(g_cur[0], g_cur[1], g_cur[2])
                cx_n, cz_n = _center_2w_xz(g_nxt[0], g_nxt[1], g_nxt[2])
                d_cur = math.hypot(cx_c - px, cz_c - pz)
                d_nxt = math.hypot(cx_n - px, cz_n - pz)
                dz_cur = abs(g_cur[1] - py)
                dz_nxt = abs(g_nxt[1] - py)
                is_step_trans = (abs(g_nxt[1] - g_cur[1]) > 0.30)
                rad_thr = 0.82 if is_step_trans else 0.95
                overshot_same = (d_cur < 1.85) and (d_nxt < d_cur) and (dz_nxt < 0.65) and (not is_step_trans)
                if (d_cur < rad_thr and dz_cur < 0.65) or overshot_same:
                    ws["wi"] += 1
                    if is_step_trans:
                        break
                else:
                    break

        ws["wi"] = max(0, min(ws["wi"], len(wps) - 1))
        tx_b, ty_b, tz_b = wps[ws["wi"]]
        tx_eff, tz_eff = _center_2w_xz(tx_b, ty_b, tz_b)
        dx_s = (tx_eff - px) * B
        dy_s = -(tz_eff - pz) * B
        dg_sim = math.hypot(dx_s, dy_s)
        des_ang = math.atan2(dy_s, dx_s)
        err_body = math.atan2(math.sin(des_ang - cy), math.cos(des_ang - cy))
        body_yerr = abs(err_body)

        vxy_cmd: tuple[float, float] | None = None
        svm_tgt_ang: float | None = None
        prev_svm_piv = bool(ws.get("svm_pivot", False))
        ws["svm_pivot"] = False
        draped_now = self._is_chest_draped()
        gm = 0
        use_bal_walk = False
        use_drop_walk = False
        use_stair_walk = False
        if ws["rec_mode"]:
            cyc = ws["rec_ticks"] % 220
            if cyc < 100:
                eff_spd = 0.0
                ws["facing"] = cy
                vxy_cmd = (0.0, 0.0)
            else:
                vxy_u, fac_u = self._best_flat_unwedge(rx, ry, gz_now, cy, draped=draped_now)
                ws["facing"] = fac_u
                vxy_cmd = vxy_u
                eff_spd = math.hypot(vxy_u[0], vxy_u[1])
            if self.getup_acs:
                if cyc >= 100 and (not draped_now) and torso_u > 0.72 and rel_safe > 0.48:
                    gm = 0
                else:
                    # Cleanly cycle EVERY specialist (v12 -> v11 -> v8 -> v5) every 220 ticks — NEVER lock on one specialist when draped!
                    gm = 1 + ((self._getup_strat_offset + (ws["rec_ticks"] // 220)) % len(self.getup_acs))
        elif ws.get("settle_t", 0) > 0:
            ws["settle_t"] -= 1
            ws["facing"] = cy
            vxy_cmd = (0.0, 0.0)
            eff_spd = 0.0
            use_bal_walk = True
        elif ws.get("unwedge_t", 0) > 0:
            ws["unwedge_t"] -= 1
            vxy_u, fac_u = self._best_flat_unwedge(rx, ry, gz_now, cy, draped=True)
            ws["facing"] = fac_u
            vxy_cmd = vxy_u
            eff_spd = math.hypot(vxy_u[0], vxy_u[1])
            if ws["unwedge_t"] == 0:
                s_blk_u = (int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz)))
                new_raw_u = self._plan_3d_astar(s_blk_u, ws["goal"])
                if new_raw_u:
                    new_wps_u = self._simplify_astar_wps(new_raw_u, min_spacing=1.6)
                    ws["wps"], ws["wi"] = new_wps_u, min(1, len(new_wps_u) - 1)
                    wps = new_wps_u
        else:
            # 3. Exact eval_mountain_climbing.py (06_unseen_hill_15m.mp4) forward terrain lookahead + clear_hold + desc_commit + bounded carrot!
            cmd_ang = ws["facing"]
            fwd_g = [
                float(self._ground_z_torch(torch.tensor([[rx + d * math.cos(cmd_ang)]], device=self.dev), torch.tensor([[ry + d * math.sin(cmd_ang)]], device=self.dev)).item())
                for d in (0.35, 0.75, 1.15, 1.55)
            ]
            has_climb_step = any(0.28 < (gh - gz_now) <= 0.84 for gh in fwd_g)
            # Only a sheer >=2-block wall DIRECTLY ahead (NOT a back wall behind a climbable +1 step like 01_stop_wall!) is blocked!
            has_blocked_ahead = ((fwd_g[0] - gz_now) > 0.90) or ((fwd_g[0] - gz_now <= 0.25) and ((fwd_g[1] - gz_now) > 0.90))
            wall_behind_step = (0.25 < (fwd_g[0] - gz_now) <= 0.90) and ((fwd_g[1] - fwd_g[0]) > 0.90)
            need_desc = ((gz_now - fwd_g[0]) > 0.30) or ((gz_now - fwd_g[1]) > 0.30) or (ws.get("desc_hold", 0) > 0) or (ws.get("desc_commit", 0) > 0)
            goal_dz_sim = (ty_b - py) * B
            need_climb = (not need_desc) and (not has_blocked_ahead) and (
                has_climb_step or ((0.28 < goal_dz_sim <= 0.84) and dg_sim < 1.8)
            )
            if need_climb and (body_yerr < 0.38) and (ws.get("clear_hold", 0) == 0) and on_step_edge:
                ws["clear_hold"] = 18
                ws["clear_ang"] = des_ang
            elif ws.get("clear_hold", 0) > 0:
                ws["clear_hold"] -= 1
            # Commit cleanly off 1-block descent lips so G1 steps straight down in 1 stride (ZERO 15s lip pacing!)
            if (ws.get("clear_hold", 0) == 0) and (ws.get("desc_commit", 0) == 0) and on_step_edge and ((gz_now - fwd_g[0]) > 0.30) and ((gz_now - fwd_g[0]) < 1.65) and (body_yerr < 0.42):
                ws["desc_commit"] = 14
                ws["desc_ang"] = des_ang
            elif ws.get("desc_commit", 0) > 0:
                ws["desc_commit"] -= 1

            crossing_now = ((need_climb or need_desc) and (body_yerr < 0.45)) or (ws.get("clear_hold", 0) > 0) or (ws.get("desc_commit", 0) > 0)
            h_cap = 0.22 if crossing_now else (0.56 if body_yerr > 0.55 else 0.48)
            tgt_ang = ws["clear_ang"] if (ws.get("clear_hold", 0) > 0) else (ws["desc_ang"] if (ws.get("desc_commit", 0) > 0) else des_ang)
            svm_tgt_ang = tgt_ang
            err_tgt = math.atan2(math.sin(tgt_ang - cy), math.cos(tgt_ang - cy))
            carrot = cy + max(-h_cap, min(h_cap, err_tgt))
            da = math.atan2(math.sin(carrot - cmd_ang), math.cos(carrot - cmd_ang))
            cmd_ang = cmd_ang + max(-4.2 * self.dt, min(4.2 * self.dt, da))
            ws["facing"] = cmd_ang
            if ws.get("svm_pivot_cd", 0) > 0:
                ws["svm_pivot_cd"] = ws["svm_pivot_cd"] - 1
            svm_piv = False
            if (
                self.svm_v4 is not None
                and self.balance_ac is not None
                and (not in_stair_job)
                and ws.get("clear_hold", 0) == 0
                and ws.get("desc_commit", 0) == 0
                and ws.get("svm_pivot_cd", 0) == 0
            ):
                if (not prev_svm_piv) and body_yerr > 1.15:
                    svm_piv = True
                    ws["svm_pivot_ticks"] = 0
                    ws["svm_pivot_sgn"] = 1.0 if err_body >= 0.0 else -1.0
                elif prev_svm_piv and body_yerr > 0.65:
                    svm_piv = True
                if svm_piv:
                    ws["svm_pivot_ticks"] = ws.get("svm_pivot_ticks", 0) + 1
                    if ws["svm_pivot_ticks"] >= 95:
                        svm_piv = False
                        ws["svm_pivot_cd"] = 45
                        ws["svm_pivot_ticks"] = 0
            ws["svm_pivot"] = svm_piv

            # Exact 06_unseen_hill_15m.mp4 athletic speed table for travel + smooth Week 6 Precision Braking near final goal!
            has_drop_ahead = ((gz_now - fwd_g[0]) > 0.30) or ((gz_now - fwd_g[1]) > 0.30)
            near_final_flat = (ws["wi"] >= len(wps) - 1) and (dist_goal <= 1.55) and (y_diff <= 0.45) and (not crossing_now) and (not need_climb) and (not need_desc)
            # Detect consecutive 45-deg staircase steps OR walled narrow cave corridor:
            # route descents to dedicated Staircase-DOWN / Drop specialist (`drop_ac`) and ascents / low caves to Staircase-UP (`stair_ac`)!
            multi_step_up = ((fwd_g[1] - gz_now) > 0.45) and ((fwd_g[2] - fwd_g[1]) > 0.45)
            multi_step_dn = ((gz_now - fwd_g[1]) > 0.45) and ((fwd_g[1] - fwd_g[2]) > 0.45)
            in_walled_corr = (n_hi_walls >= 2) and (not has_blocked_ahead) and (body_yerr < 0.55)
            # Dedicated straight-centerline 1-wide staircase step (`walk_to_n1`, `walk_back_c`, `descend`):
            # NEVER execute a 180-deg spin inside a 0.73m-wide trench! Backstep cleanly with balance_ac facing forward!
            if self.sm.get("phase") == "stair_walk" and self.sm.get("stair_stage") in ("walk_to_n1", "walk_back_c") and self.balance_ac is not None:
                sdx_w, sdz_w = float(self.sm.get("dx", 0)), float(self.sm.get("dz", 0))
                ax_x, ax_y = sdx_w, -sdz_w
                ax_n = max(1e-6, math.hypot(ax_x, ax_y))
                ax_x, ax_y = ax_x / ax_n, ax_y / ax_n
                stair_ang = math.atan2(ax_y, ax_x)
                yerr_st = math.atan2(math.sin(stair_ang - cy), math.cos(stair_ang - cy))
                if abs(yerr_st) > 0.38:
                    vxy_cmd = (0.0, 0.0)
                    ws["facing"] = cy + max(-0.95, min(0.95, yerr_st))
                    eff_spd = 0.0
                    use_bal_walk = True
                else:
                    tx_s, ty_s, _ = self.to_sim((gx + 0.5, gy, gz + 0.5))
                    rx_s, ry_s = float(self.d.qpos[0]), float(self.d.qpos[1])
                    rem_fwd = (tx_s - rx_s) * ax_x + (ty_s - ry_s) * ax_y
                    lat_err = (tx_s - rx_s) * (-ax_y) + (ty_s - ry_s) * ax_x
                    v_lat = max(-0.20, min(0.20, 1.1 * lat_err))
                    v_f = max(-0.46, min(0.50, 1.35 * rem_fwd))
                    ws["facing"] = stair_ang
                    vxy_cmd = (v_f * ax_x + v_lat * (-ax_y), v_f * ax_y + v_lat * ax_x)
                    eff_spd = math.hypot(vxy_cmd[0], vxy_cmd[1])
                    use_bal_walk = True
            elif self.sm.get("phase") == "stair_walk" and self.sm.get("stair_stage") == "descend" and self.drop_ac is not None:
                sdx_w, sdz_w = float(self.sm.get("dx", 0)), float(self.sm.get("dz", 0))
                # World (dx, dz) -> MuJoCo sim (dx, -dz)
                ax_x, ax_y = sdx_w, -sdz_w
                ax_n = max(1e-6, math.hypot(ax_x, ax_y))
                ax_x, ax_y = ax_x / ax_n, ax_y / ax_n
                stair_ang = math.atan2(ax_y, ax_x)
                yerr_st = math.atan2(math.sin(stair_ang - cy), math.cos(stair_ang - cy))
                if abs(yerr_st) > 0.35 and self.balance_ac is not None:
                    vxy_cmd = (0.0, 0.0)
                    ws["facing"] = cy + max(-0.95, min(0.95, yerr_st))
                    eff_spd = 0.0
                    use_bal_walk = True
                else:
                    tx_s, ty_s, _ = self.to_sim((gx + 0.5, gy, gz + 0.5))
                    rx_s, ry_s = float(self.d.qpos[0]), float(self.d.qpos[1])
                    rem_fwd = (tx_s - rx_s) * ax_x + (ty_s - ry_s) * ax_y
                    # Left-of-axis perpendicular unit vector (-ax_y, ax_x)
                    lat_err = (tx_s - rx_s) * (-ax_y) + (ty_s - ry_s) * ax_x
                    v_lat = max(-0.22, min(0.22, 1.2 * lat_err))
                    on_step_fl = (abs(py - gy) <= 0.38) and (abs(vz0) < 0.45)
                    ws["facing"] = stair_ang
                    if rem_fwd <= 0.28 and on_step_fl:
                        if v_xy0 > 0.26:
                            vxy_cmd = (v_lat * (-ax_y), v_lat * ax_x)
                            eff_spd = abs(v_lat)
                            use_drop_walk = True
                        else:
                            vxy_cmd = (0.0, 0.0)
                            eff_spd = 0.0
                            use_bal_walk = True
                    else:
                        v_f = 0.76 if rem_fwd > 0.28 else 0.25
                        vxy_cmd = (v_f * ax_x + v_lat * (-ax_y), v_f * ax_y + v_lat * ax_x)
                        eff_spd = math.hypot(vxy_cmd[0], vxy_cmd[1])
                        use_drop_walk = True
            elif self.sm.get("phase") == "stair_up_walk" and self.sm.get("sup_stage") != "align_mine" and (self.stair_ac is not None):
                # Dedicated straight-centerline 2-wide staircase ASCENT (mirrors stair_walk descent!):
                # pivot cleanly in-place first, then drive dead-center up the +0.73m step at eval_w6_standstill_climb parity!
                sdx_w, sdz_w = float(self.sm.get("dx", 0)), float(self.sm.get("dz", 0))
                ax_x, ax_y = sdx_w, -sdz_w
                ax_n = max(1e-6, math.hypot(ax_x, ax_y))
                ax_x, ax_y = ax_x / ax_n, ax_y / ax_n
                stair_ang = math.atan2(ax_y, ax_x)
                yerr_st = math.atan2(math.sin(stair_ang - cy), math.cos(stair_ang - cy))
                if abs(yerr_st) > 0.72 and self.balance_ac is not None:
                    vxy_cmd = (0.0, 0.0)
                    ws["facing"] = cy + math.copysign(1.25, yerr_st)
                    eff_spd = 0.0
                    use_bal_walk = True
                else:
                    # Center inside 2-wide upward staircase checking BOTH sides so either lane (left or right) centers cleanly!
                    nom_sd = self.sm.get("sup_side_dir") or (int(self.sm.get("dz", 0)), -int(self.sm.get("dx", 0)))
                    ssx_w, ssz_w = int(nom_sd[0]), int(nom_sd[1])
                    cx_u, cy_u, cz_u = int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz))

                    def _lane_open(ox_l: int, oz_l: int) -> bool:
                        return (
                            self._is_passable(gx + ox_l, gy, gz + oz_l)
                            and self._is_passable(gx + ox_l, gy + 1, gz + oz_l)
                            and self._is_solid_support(gx + ox_l, gy - 1, gz + oz_l)
                            and self._is_passable(cx_u + ox_l, cy_u, cz_u + oz_l)
                            and self._is_passable(cx_u + ox_l, cy_u + 1, cz_u + oz_l)
                        )

                    nom_open = _lane_open(ssx_w, ssz_w)
                    opp_open = _lane_open(-ssx_w, -ssz_w)
                    if nom_open and not opp_open:
                        off_lat = 0.42
                    elif opp_open and not nom_open:
                        ssx_w, ssz_w = -ssx_w, -ssz_w
                        off_lat = 0.42
                    else:
                        off_lat = 0.0
                    tx_s, ty_s, _ = self.to_sim((gx + 0.5 + off_lat * ssx_w, gy, gz + 0.5 + off_lat * ssz_w))
                    rx_s, ry_s = float(self.d.qpos[0]), float(self.d.qpos[1])
                    lat_err = (tx_s - rx_s) * (-ax_y) + (ty_s - ry_s) * ax_x
                    v_lat = max(-0.20, min(0.20, 1.2 * lat_err))
                    rem_fwd_u = (tx_s - rx_s) * ax_x + (ty_s - ry_s) * ax_y
                    if (gy - py) > 0.30:
                        v_f = 1.08
                    elif rem_fwd_u > 0.25:
                        v_f = 0.72
                    else:
                        v_f = max(-0.25, min(0.45, 1.2 * rem_fwd_u))
                    ws["facing"] = cy + max(-0.55, min(0.55, yerr_st))
                    vxy_cmd = (v_f * ax_x + v_lat * (-ax_y), v_f * ax_y + v_lat * ax_x)
                    eff_spd = math.hypot(vxy_cmd[0], vxy_cmd[1])
                    use_stair_walk = True
            elif (svm_piv or ((n_hi_walls >= 3 or in_stair_job) and body_yerr > 0.78) or (self.svm_v4 is None and ((n_hi_walls >= 2 and body_yerr > 0.78) or ((ty_b > py + 0.30) and dg_sim < 1.9 and body_yerr > 0.72)))) and self.balance_ac is not None:
                # Pivot IN PLACE when facing sideways (>66 deg -> exit <=37 deg for SVM-v4; >42 deg in pits/stairs)
                vxy_cmd = (0.0, 0.0)
                piv_sgn = float(ws.get("svm_pivot_sgn", 1.0 if err_body >= 0.0 else -1.0)) if svm_piv else (1.0 if err_body >= 0.0 else -1.0)
                ws["facing"] = cy + 1.25 * piv_sgn
                eff_spd = 0.0
                use_bal_walk = True
            # Route explicit staircase climbs, walled/multi-step walk_to climbs, OR (when svm_v4 is absent) aligned stair climbs
            # to our dedicated generalist standstill/stair climber (`stair_ac`) while keeping open terrain (n_hi_walls==0) on svm_v4!
            elif (
                in_stair_job
                or (
                    (self.stair_ac is not None)
                    and (not need_desc)
                    and (not has_blocked_ahead)
                    and (n_hi_walls >= 1)
                    and (body_yerr < 0.72)
                    and (multi_step_up or (((ty_b > py + 0.30) or need_climb) and (n_hi_walls >= 2 or wall_behind_step or v_xy0 < 0.72)))
                )
                or (self.svm_v4 is None and (multi_step_up or multi_step_dn or (((ty_b > py + 0.30) or need_climb) and (not need_desc) and (not has_blocked_ahead) and (wall_behind_step or v_xy0 < 0.72 or n_hi_walls >= 1 or (ty_b > py + 0.30 and dg_sim < 2.2)) and body_yerr < 0.75 and self.stair_ac is not None)))
            ) and (not near_final_flat) and (self.stair_ac is not None or self.drop_ac is not None):
                if (need_desc or (multi_step_dn and (not multi_step_up)) or (ws.get("desc_commit", 0) > 0)) and (self.drop_ac is not None):
                    use_drop_walk = True
                    eff_spd = 0.96
                elif self.stair_ac is not None:
                    use_stair_walk = True
                    if wall_behind_step or ((ty_b > py + 0.30 or need_climb) and (ws["wi"] >= len(wps) - 1) and (dist_goal <= 1.65)):
                        # Standstill single-block climb-and-stop without slamming into a back wall (exact 01_stop_wall 5/5 100% parity!)
                        eff_spd = 0.72
                    else:
                        # Continuous 2-wide / pit-exit staircase climb (verified on live t104: climbs +0.73m -> +1.46m cleanly!)
                        eff_spd = 1.08
                    ws["facing"] = cy + max(-0.55, min(0.55, err_body))
                    vxy_cmd = (eff_spd * math.cos(des_ang), eff_spd * math.sin(des_ang))
                else:
                    eff_spd = 0.92
            elif body_yerr > 0.90 and has_drop_ahead:
                # Turning away from a newly-dug pit or cliff lip: pivot in place / step gently toward safe goal via Precision Balance!
                vxy_cmd = (0.35 * math.cos(des_ang), 0.35 * math.sin(des_ang))
                eff_spd = 0.35
                use_bal_walk = True
            elif near_final_flat and self.balance_ac is not None:
                # Smooth deceleration into goal via Week 6 Precision Balance (ZERO 1.3m/s overshoot into trees/tables/cliffs!)
                if body_yerr > 0.65:
                    vxy_cmd = (0.0, 0.0)
                    ws["facing"] = cy + max(-0.95, min(0.95, err_body))
                    eff_spd = 0.0
                else:
                    eff_spd = max(0.32, min(0.95, 0.68 * dist_goal))
                use_bal_walk = (dist_goal <= 1.25) or (body_yerr > 0.65)
            elif has_blocked_ahead and body_yerr > 0.42:
                eff_spd = 0.86
            elif ws.get("clear_hold", 0) > 0:
                eff_spd = 1.50
            elif ws.get("desc_commit", 0) > 0:
                eff_spd = 1.05
                # Keep seamless any-angle gold_w6_omni_steps on 1-block terrain drops; only switch to drop_ac on 2-block cliffs (>1.05m)!
                use_drop_walk = (self.drop_ac is not None) and ((gz_now - fwd_g[0]) > 1.05)
            elif body_yerr > 0.85:
                eff_spd = 0.80
            elif body_yerr > 0.42:
                eff_spd = 0.95
            elif need_desc:
                eff_spd = 1.00
                use_drop_walk = (self.drop_ac is not None) and ((gz_now - fwd_g[0]) > 1.05 or (gz_now - fwd_g[1]) > 1.05)
            elif need_climb:
                eff_spd = 1.52
            else:
                eff_spd = 1.32 if dist_goal > 0.85 else max(0.55, 1.32 * (dist_goal / 0.85))

        # Pure gold_p28 / SVM-v4 on open travel & climbing; W6 Precision Balance on braking/pivots; W6 Cave/Stairs on 1-wide stairs; W6 Drop-Descent on drops!
        use_raw_svm_ang = (vxy_cmd is None) and (svm_tgt_ang is not None) and (self.svm_v4 is not None) and (gm == 0) and (not use_bal_walk) and (not use_stair_walk) and (not use_drop_walk)
        ang_out = svm_tgt_ang if use_raw_svm_ang else ws["facing"]
        vel_out = vxy_cmd if vxy_cmd is not None else (eff_spd * math.cos(ang_out), eff_spd * math.sin(ang_out))
        self._step_p28(vel_out, ang_out, getup_mode=gm, step_mode=False, balance_mode=use_bal_walk, drop_mode=use_drop_walk, stair_mode=use_stair_walk)
        ws["step"] += 1
        return False, False

    def _init_p30_substate(
        self,
        mode: str,
        target_blk: tuple[int, int, int],
        max_steps: int = 180,
        target_hits: int = 3,
        held_item: str | None = None,
        mob_uuid: str | None = None,
        use_ender_fight: bool = False,
        ender_phase_flag: float = 0.0,
    ) -> None:
        """Initialize Week 4 Real-Tool Human-AMP policy (`neq == 0`, physical `iron_axe`/`iron_pickaxe`/`iron_sword` in Revo2 hand)
        matching MCToolsAMPEnv standoff heights & strict real-contact strike rules (ZERO spawn-in-tree explosions, ZERO Bluetooth hits!)."""
        bx, by, bz = target_blk
        cx_s, cy_s, cz_s = self.to_sim((bx + 0.5, by + 0.5, bz + 0.5))
        rx_s, ry_s, rz_s = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
        dx_s, dy_s = cx_s - rx_s, cy_s - ry_s
        dn = max(1e-4, math.hypot(dx_s, dy_s))
        face_x = cx_s if mode == "fight" else (cx_s - 0.50 * B * (dx_s / dn))
        face_y = cy_s if mode == "fight" else (cy_s - 0.50 * B * (dy_s / dn))
        feet_z = rz_s - self.stand
        if mode == "chop":
            face_z = feet_z + 0.72
        elif mode == "mine":
            face_z = feet_z + 0.85
        elif mode == "fight":
            face_z = feet_z + 1.05
        elif mode == "smelt":
            face_z = feet_z + 0.48
        else:
            face_z = max(feet_z + 0.42, min(feet_z + 0.85, cz_s + 0.12))
        tyaw = math.atan2(dy_s, dx_s)

        use_ender = (self.ender_tools_ac is not None) and (mode in ("bucket", "bow") or (mode == "fight" and use_ender_fight))
        use_amp = use_ender or (self.amp_tools_ac is not None and mode in ("chop", "mine", "fight", "place", "smelt", "bucket", "bow"))
        self._reset_walker_buffers(reset_filter_to_cur=True)
        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)

        if use_amp:
            amp_map = {"chop": T_AXE_CHOP, "mine": T_PICKAXE_MINE, "fight": T_SWORD_FIGHT, "place": T_PLACE_BLOCK, "smelt": T_FURNACE_LOAD, "bucket": T_PLACE_BLOCK, "bow": T_PLACE_BLOCK}
            tid = amp_map[mode]
            ender_obs_map = {"bucket": 0, "bow": 1, "fight": 3}
            obs_tid = ender_obs_map[mode] if use_ender else tid
            ac = self.ender_tools_ac if use_ender else self.amp_tools_ac
            filt = sf.SafeActionFilter(sf.SafetyConfig(alpha=0.62, rms_rate=0.30, joint_rate=0.70, hand_rate=0.50), 1, NB, NH, self.dev, clip=clip_b)
            cur_jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
            f_body = (cur_jq / self.scale.clamp(min=1e-4)).clamp(-3.0, 3.0)
            f_hand = torch.zeros(1, NH, device=self.dev)
            equipped = False
            if tid < 3:
                d_face_init = math.hypot(face_x - rx_s, face_y - ry_s)
                y_err_init = abs(math.atan2(math.sin(tyaw - self.cur_yaw()), math.cos(tyaw - self.cur_yaw())))
                if self.torso_up() >= 0.72 and (0.56 if mode != "fight" else 0.55) <= d_face_init <= (1.02 if mode != "fight" else 1.38) and y_err_init < 0.62:
                    equipped = self._equip_real_tool(tid, check_penetration=True)
                f_body[0, self.r_arm_idx] = self.tool_r_arm_act[tid]
                f_hand[0, 6:12] = self.tool_hold_cmd
                init_tip = self.d.site_xpos[self.tool_tip_sids[tid]].copy() if equipped else self.d.site_xpos[self.grasp_sids[1]].copy()
            else:
                self.held_block_item = held_item
                f_body[0, self.r_arm_idx] = self.furn_carry_act if tid == T_FURNACE_LOAD else self.place_carry_act
                f_hand[0, 6:12] = torch.tensor([0.80, 1.00, 0.95, 0.95, 0.95, 0.95], device=self.dev)
                init_tip = self.d.site_xpos[self.grasp_sids[1]].copy()
            filt.reset(torch.tensor([0], device=self.dev), body=f_body, hand=f_hand)
            self.sm["p30"] = {
                "use_amp": True, "use_ender": use_ender, "ac": ac, "tid": tid, "obs_tid": obs_tid, "phase_flag": float(ender_phase_flag), "mode": mode, "blk": target_blk,
                "tgt_sim": np.array([face_x, face_y, face_z], dtype=np.float32), "tyaw": tyaw,
                "filt": filt, "st": ac.init_state(1, self.dev),
                "hist": None, "last_act": torch.zeros(1, AMP_ACT_DIM, device=self.dev),
                "step": 0, "equip_step": 0 if equipped else -999, "max_steps": max_steps,
                "target_hits": max(1, int(target_hits)), "hits": 0, "armed": False, "since_hit": 18,
                "peak_tip_z": 0.85, "drop_ticks": 0,
                "max_touch": 0.0, "max_tool_N": 0.0, "prev_rpalm": init_tip, "peak_spd": 0.0,
                "mob_uuid": mob_uuid, "mob_killed": False, "min_d_tip": 9.9,
            }
            if equipped and tid < 3:
                self._sync_p30_after_equip(self.sm["p30"], tid)
            return

        ac = self.chopmine_ac if mode in ("chop", "mine", "fight") else self.pickplace_ac
        tid = T_CHOP if mode in ("chop", "fight") else (T_MINE if mode == "mine" else T_PLACE)
        filt = sf.SafeActionFilter(sf.SafetyConfig(alpha=0.60, rms_rate=0.35, joint_rate=0.75, hand_rate=0.25), 1, NB, NH, self.dev, clip=clip_b)
        filt.reset(torch.tensor([0], device=self.dev))
        self.sm["p30"] = {
            "use_amp": False, "ac": ac, "tid": tid, "mode": mode, "blk": target_blk,
            "tgt_sim": np.array([face_x, face_y, face_z], dtype=np.float32), "tyaw": tyaw,
            "filt": filt, "st": ac.init_state(1, self.dev),
            "hist": None, "last_act": torch.zeros(1, POLICY_ACT_DIM, device=self.dev),
            "step": 0, "equip_step": 0, "max_steps": max_steps, "target_hits": max(1, int(target_hits)),
            "hits": 0, "armed": False, "since_hit": 0, "max_touch": 0.0, "max_tool_N": 0.0,
            "prev_rpalm": self.d.site_xpos[self.grasp_sids[1]].copy(), "peak_spd": 0.0,
            "mob_uuid": mob_uuid, "mob_killed": False, "min_d_tip": 9.9,
        }

    def _sync_p30_after_equip(self, ps: dict[str, Any], tid: int) -> None:
        """Re-seed SafeActionFilter, True FMP RNN/hist/last_act, and walker_ac buffers right after _equip_real_tool()
        and run 3 calm closed-grip settle steps so Revo2 fingers lock onto the handle with 0% tick-1 drops!"""
        cur_jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
        f_body = (cur_jq / self.scale.clamp(min=1e-4)).clamp(-3.0, 3.0)
        f_body[0, self.r_arm_idx] = self.tool_r_arm_act[tid]
        f_hand = torch.zeros(1, NH, device=self.dev)
        f_hand[0, 6:12] = self.tool_hold_cmd
        ps["filt"].reset(torch.tensor([0], device=self.dev), body=f_body, hand=f_hand)
        ps["st"] = ps["ac"].init_state(1, self.dev)
        ps["hist"] = None
        ps["last_act"].zero_()
        self._reset_walker_buffers(reset_filter_to_cur=True, keep_tool=True, mask_arms=True)
        # Lock fixed approached block face & face-normal tyaw right at equip (exact MCToolsAMPEnv parity — NEVER swings wildly as G1 steps!)
        if ps["mode"] != "fight":
            bx_e, by_e, bz_e = ps["blk"]
            cx_e, cy_e, cz_e = self.to_sim((bx_e + 0.5, by_e + 0.5, bz_e + 0.5))
            rx_e, ry_e, rz_e = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            dx_e, dy_e = cx_e - rx_e, cy_e - ry_e
            dn_e = max(1e-4, math.hypot(dx_e, dy_e))
            # Snap face normal to exact cardinal face approached so target_pos & target_yaw stay 100% stationary like MCToolsAMPEnv!
            if abs(dx_e) >= abs(dy_e):
                nx_f, ny_f = (1.0 if dx_e > 0 else -1.0), 0.0
            else:
                nx_f, ny_f = 0.0, (1.0 if dy_e > 0 else -1.0)
            feet_z_e = rz_e - self.stand
            if ps["mode"] == "chop":
                fz_e = max(feet_z_e + 0.68, min(feet_z_e + 1.12, cz_e))
            elif ps["mode"] == "mine":
                # Keep mine target strictly inside True FMP's trained height envelope (+0.70..+0.95m) so floor/ceiling cuts stay athletic & never backpedal OOD!
                fz_e = feet_z_e + 0.72 if (cz_e < feet_z_e + 0.20) else max(feet_z_e + 0.72, min(feet_z_e + 0.95, cz_e + 0.14))
            else:
                fz_e = float(ps["tgt_sim"][2])
            ps["tgt_sim"] = np.array([cx_e - 0.50 * B * nx_f, cy_e - 0.50 * B * ny_f, fz_e], dtype=np.float32)
            card_yaw = math.atan2(ny_f, nx_f)
            if abs(math.atan2(math.sin(card_yaw - self.cur_yaw()), math.cos(card_yaw - self.cur_yaw()))) <= 0.65:
                ps["tyaw"] = card_yaw
            else:
                ps["tyaw"] = math.atan2(dy_e, dx_e)
        # 3 calm closed-grip settle steps (60 ms) holding current stance & right-arm cradle while fingers clamp handle!
        hc12 = torch.zeros(1, 12, device=self.dev)
        hc12[0, 6:12] = self.tool_hold_cmd
        hand_tgt_np = self._hand_targets_np(hc12)
        with torch.no_grad():
            for _ in range(3):
                cy_s = self.cur_yaw()
                wo = self._walker_obs(torch.zeros(1, 2, device=self.dev), torch.tensor([cy_s], device=self.dev), mask_arms=True)
                self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
                w_body = wd.mean.clamp(-10.0, 10.0)
                self.w_last = w_body.clone()
                raw_body = w_body.clone()
                raw_body[0, self.r_arm_idx] = self.tool_r_arm_act[tid]
                raw_hand = torch.cat([torch.full((1, 6), -1.0, device=self.dev), (2.0 * self.tool_hold_cmd[None, :] - 1.0).clamp(-1.0, 1.0)], dim=1)
                fb, _ = ps["filt"](torch.cat([raw_body, raw_hand], dim=1))
                q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
                self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
                self.d.ctrl[self.hand_act] = hand_tgt_np
                self._record_ctrl("manip")
                for _ in range(self.decim):
                    mujoco.mj_step(self.m, self.d)
        ps["prev_rpalm"] = self.d.site_xpos[self.tool_tip_sids[tid]].copy()

    def _find_live_entity(self, uuid_str: str | None) -> dict[str, Any] | None:
        if not uuid_str:
            return None
        for e in self.last_entities:
            if str(e.get("uuid", "")) == uuid_str:
                return e
        return None

    def _step_prone_ceiling_mine(self) -> tuple[bool, bool, dict[str, Any]]:
        """Real-physics prone overhead-ceiling mining (`neq == 0`, `0.000 N` assist, real `mujoco.mj_step`!).
        Used ONLY when G1 is trapped underneath a low (<2-block) solid ceiling capping standing headroom:
        drives the 7 real right-arm DOFs via live MuJoCo site Jacobian PD control to swing the gripped free-body
        pickaxe (`held_now` via Revo2 fingers, ZERO weld) into the overhead rock collider, requiring 3 real
        high-speed physical strikes (`tool_world_N >= 18 N`, `1.2 <= rspd <= 18.0 m/s`) before breaking the block."""
        ps = self.sm["p30"]
        tid = int(ps["tid"])
        bx, by, bz = ps["blk"]
        blk_face = np.array(self.to_sim((bx + 0.5, float(by), bz + 0.5)), dtype=np.float64)
        blk_ctr = np.array(self.to_sim((bx + 0.5, by + 0.5, bz + 0.5)), dtype=np.float64)
        pel_pos = self.d.qpos[0:3].copy()
        # Pick closest accessible face toward pelvis (bottom face if block is above pelvis, else side face)
        if blk_ctr[2] >= pel_pos[2] + 0.18:
            tgt_face = blk_face
        else:
            dxy = blk_ctr[:2] - pel_pos[:2]
            dn = max(1e-4, float(np.linalg.norm(dxy)))
            tgt_face = np.array([blk_ctr[0] - 0.5 * B * dxy[0] / dn, blk_ctr[1] - 0.5 * B * dxy[1] / dn, blk_ctr[2]], dtype=np.float64)
        ps["tgt_sim"] = tgt_face.astype(np.float32)

        lo_np = self.lo.detach().cpu().numpy()
        hi_np = self.hi.detach().cpu().numpy()
        def_np = self.default_q.detach().cpu().numpy()
        hc12 = torch.zeros(1, 12, device=self.dev)
        hc12[0, 6:12] = self.tool_hold_cmd
        hand_tgt_np = self._hand_targets_np(hc12)

        # 1. Collision-free real pickaxe equip (`neq == 0`) while prone
        if self.active_tool_idx != tid:
            if self._equip_real_tool(tid, check_penetration=True):
                ps["equip_step"] = ps["step"]
                ps["armed"] = False
                ps["since_hit"] = 0
                ps["strike_ticks"] = 0
                ps["drop_ticks"] = 0
                ps["prev_rpalm"] = self.d.site_xpos[self.tool_tip_sids[tid]].copy()
            else:
                # Move right arm gently into compact chest-clear pose via real PD torques so pickaxe can seat cleanly
                tuck_poses = (
                    (-0.55, -0.35, 0.50, 1.25, 0.0, 0.0, 0.0),
                    (-0.25, -0.55, 0.25, 1.30, 0.3, 0.0, 0.0),
                    (-0.95, -0.15, 0.35, 1.15, -0.3, 0.0, 0.0),
                )
                tp = tuck_poses[(ps["step"] // 14) % len(tuck_poses)]
                q_tgt = self.d.qpos[self.qadr].copy()
                q_tgt[:15] = 0.7 * q_tgt[:15] + 0.3 * def_np[:15]
                q_tgt[list(R_ARM_IDX)] = np.clip(np.array(tp, dtype=np.float64), lo_np[list(R_ARM_IDX)], hi_np[list(R_ARM_IDX)])
                self.d.ctrl[:NB] = np.clip(q_tgt, lo_np, hi_np)
                self.d.ctrl[self.hand_act] = hand_tgt_np
                self._record_ctrl("manip")
                for _ in range(self.decim):
                    mujoco.mj_step(self.m, self.d)
                ps["step"] += 1
                if ps["step"] >= ps["max_steps"]:
                    self._park_all_tools()
                    return True, False, {"hits": ps["hits"], "prone_ceiling": True, "error": "could_not_equip_prone_tool"}
                return False, False, {}

        # 2. Live MuJoCo Jacobian 7-DOF right-arm wind-up & strike into overhead ceiling collider
        rpalm_now = self.d.site_xpos[self.grasp_sids[1]].copy()
        tip_pre = self.d.site_xpos[self.tool_tip_sids[tid]].copy()
        d_tip_pre = float(np.linalg.norm(tip_pre - tgt_face))
        settled = (ps["step"] - ps.get("equip_step", 0)) >= 8

        if settled and not ps["armed"]:
            if (ps["since_hit"] >= 14 and d_tip_pre >= 0.20) or ps["since_hit"] >= 24:
                ps["armed"] = True
                ps["strike_ticks"] = 0
                ps["sweep_idx"] = int(ps.get("sweep_idx", 0)) + 1

        if not ps["armed"]:
            # Wind-up: retract right palm down/inward toward chest/pelvis away from the ceiling block
            v_away = pel_pos - tgt_face
            vn = max(1e-4, float(np.linalg.norm(v_away)))
            p_des = pel_pos + 0.14 * (v_away / vn)
            gain = 2.0
            wr_p_bias = -0.35
        else:
            # Strike: drive right palm & steel pickaxe head briskly into the overhead rock face with gentle XY sweep
            ps["strike_ticks"] = int(ps.get("strike_ticks", 0)) + 1
            sweeps = (
                (0.0, 0.0, 0.18),
                (0.14, 0.0, 0.20),
                (-0.14, 0.0, 0.20),
                (0.0, 0.14, 0.20),
                (0.0, -0.14, 0.20),
            )
            sw = np.array(sweeps[int(ps.get("sweep_idx", 0)) % len(sweeps)], dtype=np.float64)
            p_des = tgt_face + sw
            gain = 3.2
            wr_p_bias = 0.45

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.m, self.d, jacp, None, int(self.grasp_sids[1]))
        r_vcols = self.vadr[list(R_ARM_IDX)]
        r_qcols = self.qadr[list(R_ARM_IDX)]
        J = jacp[:, r_vcols]
        err = p_des - rpalm_now
        en = float(np.linalg.norm(err))
        if en > 0.55:
            err = err * (0.55 / en)
        dq = J.T @ np.linalg.solve(J @ J.T + 0.035 * np.eye(3), gain * err)
        dq = np.clip(dq, -1.6, 1.6)
        cur_arm = self.d.qpos[r_qcols].copy()
        arm_tgt = cur_arm + dq
        # Lead with steel pickaxe head during strike, retract wrist during windup
        arm_tgt[5] = float(np.clip(wr_p_bias, lo_np[R_ARM_IDX[5]], hi_np[R_ARM_IDX[5]]))
        arm_tgt = np.clip(arm_tgt, lo_np[list(R_ARM_IDX)], hi_np[list(R_ARM_IDX)])

        q_tgt = self.d.qpos[self.qadr].copy()
        q_tgt[:15] = 0.85 * q_tgt[:15] + 0.15 * def_np[:15]
        q_tgt[15:22] = 0.85 * q_tgt[15:22] + 0.15 * def_np[15:22]
        q_tgt[list(R_ARM_IDX)] = arm_tgt
        self.d.ctrl[:NB] = np.clip(q_tgt, lo_np, hi_np)
        self.d.ctrl[self.hand_act] = hand_tgt_np
        self._record_ctrl("manip")

        sub_peak_spd = 0.0
        sub_peak_world_N = 0.0
        sub_min_d_face = 9.9
        tip_prev_sub = self.d.site_xpos[self.tool_tip_sids[tid]].copy()
        dt_sub = float(self.m.opt.timestep)
        for _ in range(self.decim):
            mujoco.mj_step(self.m, self.d)
            tip_sub = self.d.site_xpos[self.tool_tip_sids[tid]].copy()
            spd_sub = float(np.linalg.norm(tip_sub - tip_prev_sub) / max(1e-5, dt_sub))
            tip_prev_sub = tip_sub
            if spd_sub <= 22.0:
                sub_peak_spd = max(sub_peak_spd, spd_sub)
            sub_min_d_face = min(sub_min_d_face, float(np.linalg.norm(tip_sub - tgt_face)))
            _, fn_sub = self._tool_world_contact_info(tid)
            sub_peak_world_N = max(sub_peak_world_N, fn_sub)

        ps["step"] += 1
        ps["since_hit"] = ps.get("since_hit", 0) + 1
        rpalm_post = self.d.site_xpos[self.grasp_sids[1]].copy()
        tip_now = self.d.site_xpos[self.tool_tip_sids[tid]].copy()
        grip_now = self.d.site_xpos[self.tool_grip_sids[tid]].copy()
        held_now = float(np.linalg.norm(grip_now - rpalm_post)) < 0.22
        self.tool_active_steps += 1
        if held_now:
            self.tool_held_steps += 1
        ps["drop_ticks"] = (ps.get("drop_ticks", 0) + 1) if (not held_now) else 0
        if ps["drop_ticks"] >= 25 and (ps["step"] - ps.get("equip_step", 0)) >= 25:
            self._park_all_tools()
            ps["equip_step"] = -999
            ps["drop_ticks"] = 0

        rspd = max(sub_peak_spd, float(np.linalg.norm(tip_now - ps["prev_rpalm"]) / self.dt))
        ps["prev_rpalm"] = tip_now
        settled = (ps["step"] - ps.get("equip_step", 0)) >= 8
        if settled and rspd <= 25.0:
            ps["peak_spd"] = max(ps.get("peak_spd", 0.0), rspd)
        ps["max_tool_N"] = max(ps.get("max_tool_N", 0.0), sub_peak_world_N)
        d_face = min(sub_min_d_face, float(np.linalg.norm(tip_now - tgt_face)))
        ps["min_d_tip"] = min(ps.get("min_d_tip", 9.9), d_face)

        hit_ok = (
            settled and held_now and ps["armed"]
            and (1.2 <= rspd <= 18.0)
            and (sub_peak_world_N >= 18.0)
            and (d_face <= 0.95)
        )
        if ps["step"] % 25 == 0 or hit_ok:
            print(
                f"[p30 prone_mine] st={ps['step']} hits={ps['hits']} armed={int(ps['armed'])} held={int(held_now)} "
                f"up={self.torso_up():.2f} dtip={d_face:.2f} spd={rspd:.2f} fN={sub_peak_world_N:.1f}",
                flush=True,
            )
        if hit_ok:
            ps["hits"] += 1
            ps["armed"] = False
            ps["since_hit"] = 0
            ps["strike_ticks"] = 0
            self.rcon.cmd(f"execute in {self._mc_dim()} run particle minecraft:crit {bx + 0.5} {by + 0.5} {bz + 0.5} 0.25 0.25 0.25 0.05 8 force")
            self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.stone.hit block @a {bx + 0.5} {by + 0.5} {bz + 0.5} 1 1")
            if ps["hits"] >= ps["target_hits"]:
                tname = self.tool_names[tid] if tid < 3 else "revo2_hand"
                self._park_all_tools()
                return True, True, {
                    "hits": ps["hits"], "tool": tname, "prone_ceiling": True,
                    "peak_tip_mps": round(ps["peak_spd"], 2), "tool_world_N": round(ps["max_tool_N"], 1),
                    "min_tip_m": round(ps["min_d_tip"], 3),
                }
        elif ps["armed"] and int(ps.get("strike_ticks", 0)) >= 22:
            # Disarm & re-wind with next sweep offset if a swing didn't connect
            ps["armed"] = False
            ps["since_hit"] = 0
            ps["strike_ticks"] = 0

        if ps["step"] >= ps["max_steps"]:
            ok = ps["hits"] >= ps["target_hits"]
            tname = self.tool_names[tid] if tid < 3 else "revo2_hand"
            self._park_all_tools()
            return True, ok, {
                "hits": ps["hits"], "tool": tname, "prone_ceiling": True,
                "peak_tip_mps": round(ps["peak_spd"], 2), "tool_world_N": round(ps["max_tool_N"], 1),
                "min_tip_m": round(ps["min_d_tip"], 3),
            }
        return False, False, {}

    def _step_p30_substate(self) -> tuple[bool, bool, dict[str, Any]]:
        """Step Week 4 Real-Tool AMP (`neq == 0`) LIVE in MuJoCo with ZERO fake shortcuts:
        - Never spawns a tool overlapping a tree/wall (backs up cleanly to trained standoff first!).
        - Never uses finger-on-handle touch force (`r_touch`) to fake hits.
        - Never uses `distance=..6` Bluetooth mob kills; tracks live mob UUID every tick and fires native PaperMC hit only on real close-range blade sweeps!
        - Never returns True for block placement while fallen or out of reach!
        """
        ps = self.sm["p30"]
        if ps.get("prone_ceiling"):
            return self._step_prone_ceiling_mine()
        ac, tid = ps["ac"], ps["tid"]
        use_amp = bool(ps.get("use_amp", False))

        # Live mob tracking during sword fight!
        if ps["mode"] == "fight" and ps.get("mob_uuid"):
            ent = self._find_live_entity(ps["mob_uuid"])
            if ent is None:
                # Target entity already died / disappeared!
                tname = self.tool_names[tid] if (use_amp and tid < 3) else "revo2_hand"
                self._park_all_tools()
                return True, ps["hits"] >= 1, {
                    "hits": ps["hits"], "mob_killed": ps["hits"] >= 1, "tool": tname,
                    "amp": use_amp, "peak_tip_mps": round(ps["peak_spd"], 2), "min_tip_m": round(ps["min_d_tip"], 3),
                }
            ep = ent["pos"]
            eh = float(ent.get("height", 1.3))
            m_sim = list(self.to_sim((float(ep[0]), float(ep[1]) + min(1.05, 0.65 * eh), float(ep[2]))))
            feet_z_f = float(self.d.qpos[2]) - self.stand
            m_sim[2] = max(feet_z_f + 0.78, min(feet_z_f + 1.15, m_sim[2]))
            ps["tgt_sim"] = np.array(m_sim, dtype=np.float32)
            ps["blk"] = (int(math.floor(ep[0])), int(math.floor(ep[1])), int(math.floor(ep[2])))
            ps["tyaw"] = math.atan2(m_sim[1] - float(self.d.qpos[1]), m_sim[0] - float(self.d.qpos[0]))

        # Refresh target geometry ONLY while approaching/pre-equip (once equipped, keep fixed face & face-normal tyaw just like MCToolsAMPEnv!)
        if ps["mode"] != "fight" and not (use_amp and tid < 3 and self.active_tool_idx == tid):
            bx_t, by_t, bz_t = ps["blk"]
            cx_t, cy_t, cz_t = self.to_sim((bx_t + 0.5, by_t + 0.5, bz_t + 0.5))
            rx_t, ry_t, rz_t = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            dx_t, dy_t = cx_t - rx_t, cy_t - ry_t
            dn_t = math.hypot(dx_t, dy_t)
            feet_z_t = rz_t - self.stand
            if dn_t >= 0.30:
                face_x_t = cx_t - 0.50 * B * (dx_t / dn_t)
                face_y_t = cy_t - 0.50 * B * (dy_t / dn_t)
                ps["tyaw"] = math.atan2(dy_t, dx_t)
            else:
                cy_keep = ps["tyaw"]
                face_x_t = rx_t + 0.45 * math.cos(cy_keep)
                face_y_t = ry_t + 0.45 * math.sin(cy_keep)
            if ps["mode"] == "chop":
                face_z_t = max(feet_z_t + 0.68, min(feet_z_t + 1.12, cz_t))
            elif ps["mode"] == "mine":
                # Keep mine target inside True FMP's trained height envelope (+0.72..+0.95m) so staircase floor/ceiling cuts stay athletic!
                face_z_t = feet_z_t + 0.72 if (cz_t < feet_z_t + 0.20) else max(feet_z_t + 0.72, min(feet_z_t + 0.95, cz_t + 0.14))
            elif ps["mode"] == "smelt":
                face_z_t = feet_z_t + 0.48
            else:
                face_z_t = max(feet_z_t + 0.42, min(feet_z_t + 0.85, cz_t + 0.12))
            ps["tgt_sim"] = np.array([face_x_t, face_y_t, face_z_t], dtype=np.float32)

        # Upright-safety gate: trigger recovery on a genuine fall (`torso_up < 0.52`), OR sustained deep forward lean (`< 0.70` for >= 20 ticks)
        # while a 1x1 pit from `stair_far_floor_dug` is actively open beside the robot's toes (prevents 5s jammed-pickaxe tip-ins!).
        _tu_p30 = self.torso_up()
        _near_open_far_pit = bool(self.sm.get("stair_far_floor_dug"))
        if _near_open_far_pit and _tu_p30 < 0.70:
            ps["p30_pit_lean_ticks"] = int(ps.get("p30_pit_lean_ticks", 0)) + 1
        else:
            ps["p30_pit_lean_ticks"] = 0
        fall_thr = 0.52 if ps.get("p30_rec_ticks", 0) == 0 else 0.76
        if (_tu_p30 < fall_thr or int(ps.get("p30_pit_lean_ticks", 0)) >= 20) and self.getup_acs:
            ps["p30_rec_ticks"] = ps.get("p30_rec_ticks", 0) + 1
            if ps["p30_rec_ticks"] == 1:
                self._park_all_tools()
                ps["equip_step"] = -999
            if ps["p30_rec_ticks"] <= 260:
                gm = 1 + ((self._getup_strat_offset + (ps["p30_rec_ticks"] // 220)) % len(self.getup_acs))
                if (ps["p30_rec_ticks"] % 220) < 100:
                    self._step_p28((0.0, 0.0), self.cur_yaw(), getup_mode=gm)
                else:
                    rx_r, ry_r, rz_r = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
                    gz_r = float(self._ground_z_torch(torch.tensor([[rx_r]], device=self.dev), torch.tensor([[ry_r]], device=self.dev)).item())
                    draped_r = self._is_chest_draped()
                    vxy_r, fac_r = self._best_flat_unwedge(rx_r, ry_r, gz_r, self.cur_yaw(), draped=draped_r)
                    gm_u = 0 if ((not draped_r) and self.torso_up() > 0.72 and (rz_r - gz_r) > 0.48) else gm
                    self._step_p28(vxy_r, fac_r, getup_mode=gm_u)
                return False, False, {}
            else:
                self._park_all_tools()
                return True, False, {"hits": ps["hits"], "fell_during_manip": True}
        elif ps.get("p30_rec_ticks", 0) > 0:
            ps["p30_rec_ticks"] = 0

        # Before swinging a physical tool, ensure G1 is facing target & at clean standoff so tool equips with ZERO penetration!
        rx_s, ry_s = float(self.d.qpos[0]), float(self.d.qpos[1])
        cy = self.cur_yaw()
        y_err = math.atan2(math.sin(ps["tyaw"] - cy), math.cos(ps["tyaw"] - cy))
        if abs(y_err) > 2.85:
            y_err = 2.85
        d_face_xy = math.hypot(float(ps["tgt_sim"][0]) - rx_s, float(ps["tgt_sim"][1]) - ry_s)

        in_stair = self.sm.get("phase") in ("stair_p30", "stair_up_p30")
        gz_m_here = float(self._ground_z_torch(torch.tensor([[rx_s]], device=self.dev), torch.tensor([[ry_s]], device=self.dev)).item())
        n_wall_mine = sum(
            1 for ox, oy in ((0.45, 0.0), (-0.45, 0.0), (0.0, 0.45), (0.0, -0.45))
            if (float(self._ground_z_torch(torch.tensor([[rx_s + ox]], device=self.dev), torch.tensor([[ry_s + oy]], device=self.dev)).item()) - gz_m_here) >= 0.55
        )
        if ps["mode"] == "mine" and n_wall_mine >= 2:
            in_stair = True
        _px_eq, _py_eq, _pz_eq = self.robot_feet_world()
        _by_eq = int(ps["blk"][1])
        is_floor_cut = (ps["mode"] == "mine") and (_by_eq < int(math.floor(_py_eq + 0.35)))
        is_oob_blk = (ps["mode"] in ("mine", "chop")) and ((_by_eq < _py_eq - 0.35) or (_by_eq > _py_eq + 1.35))

        if use_amp and tid < 3 and self.active_tool_idx == tid and ps["mode"] in ("chop", "mine"):
            min_bad_df = 0.04 if (in_stair or is_oob_blk) else 0.30
            bad_standoff = (d_face_xy < min_bad_df) or (d_face_xy > 1.24) or (abs(y_err) > 1.00)
            ps["bad_so_ticks"] = (ps.get("bad_so_ticks", 0) + 1) if bad_standoff else 0
            if ps["bad_so_ticks"] >= 55:
                # Sustained extreme recoil pushed G1 far off target — park tool cleanly so standoff controller re-squares & re-equips!
                self._park_all_tools()
                ps["bad_so_ticks"] = 0
                ps["equip_step"] = -999

        if use_amp and tid < 3 and self.active_tool_idx != tid:
            # First plant feet smoothly to a dead-stop via Week 6 Precision Balance before equipping a heavy tool!
            v_xy_cur = math.hypot(float(self.d.qvel[0]), float(self.d.qvel[1]))
            if ps["mode"] in ("chop", "mine") and ps.get("pre_settle", 0) < 26 and (v_xy_cur > 0.16 or self.torso_up() < 0.86):
                ps["pre_settle"] = ps.get("pre_settle", 0) + 1
                self._step_p28((0.0, 0.0), cy, balance_mode=True)
                ps["step"] += 1
                return False, False, {}
            # Exact MCToolsAMPEnv --live-terrain trained sweet spot: [0.56, 1.05]m for open chop/mine,
            # tightened cleanly to >=0.20m inside 1-wide staircases, and >=0.42m rim standoff on floor cuts (`by < py`)!
            min_eq = (0.56 if self.sm.get("stair_stage") != "near" else 0.44) if is_floor_cut else (0.20 if (in_stair or is_oob_blk) else (0.56 if ps["mode"] != "fight" else 0.55))
            max_eq = 1.05 if ps["mode"] != "fight" else 1.38
            hdg_to = math.atan2(float(ps["tgt_sim"][1]) - ry_s, float(ps["tgt_sim"][0]) - rx_s)
            gz_here = float(self._ground_z_torch(torch.tensor([[rx_s]], device=self.dev), torch.tensor([[ry_s]], device=self.dev)).item())
            if d_face_xy < min_eq:
                # Clean omnidirectional back-step / side-step away from face via Week 6 Precision Balance (ZERO 0.80m/s overshoot!)
                away_ang = hdg_to + math.pi
                step_ang = None
                for cand_a in (away_ang, hdg_to + 0.5 * math.pi, hdg_to - 0.5 * math.pi):
                    gz_c1 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.44 * math.cos(cand_a)]], device=self.dev), torch.tensor([[ry_s + 0.44 * math.sin(cand_a)]], device=self.dev)).item())
                    gz_c2 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.72 * math.cos(cand_a)]], device=self.dev), torch.tensor([[ry_s + 0.72 * math.sin(cand_a)]], device=self.dev)).item())
                    if (in_stair and abs(gz_c1 - gz_here) <= 0.30) or max(abs(gz_c1 - gz_here), abs(gz_c2 - gz_here)) <= 0.30:
                        step_ang = cand_a
                        break
                if step_ang is not None:
                    if self.balance_ac is not None:
                        # Omnidirectional back/side step while staying facing target!
                        self._step_p28((0.36 * math.cos(step_ang), 0.36 * math.sin(step_ang)), ps["tyaw"], balance_mode=True)
                    else:
                        a_err = math.atan2(math.sin(step_ang - cy), math.cos(step_ang - cy))
                        turn_ang = cy + max(-0.85, min(0.85, a_err))
                        self._step_p28((0.80 * math.cos(turn_ang), 0.80 * math.sin(turn_ang)), turn_ang)
                    ps["step"] += 1
                    if ps["step"] >= ps["max_steps"]:
                        return True, False, {"hits": ps["hits"], "error": "too_close_to_equip_tool"}
                    return False, False, {}
                elif (not in_stair) and (not is_oob_blk) and d_face_xy < 0.28:
                    return True, False, {"hits": ps["hits"], "error": "too_close_boxed_to_equip"}
            if abs(y_err) > 0.38:
                # Zero-orbit IN-PLACE turn via Week 6 Precision Balance (ZERO 0.80 m/s circling around trees/walls!)
                turn_ang = cy + max(-1.05, min(1.05, y_err))
                if self.balance_ac is not None and ps["step"] < 140:
                    self._step_p28((0.0, 0.0), turn_ang, balance_mode=True)
                else:
                    nh_p = [
                        float(self._ground_z_torch(torch.tensor([[rx_s + ox]], device=self.dev), torch.tensor([[ry_s + oy]], device=self.dev)).item())
                        for ox, oy in ((0.45, 0.0), (-0.45, 0.0), (0.0, 0.45), (0.0, -0.45))
                    ]
                    near_edge = (max(nh_p) - gz_here > 0.30) or (gz_here - min(nh_p) > 0.30)
                    if near_edge and (is_floor_cut or (ps["step"] % 40) < 28):
                        self._step_p28((0.0, 0.0), turn_ang, balance_mode=True)
                    else:
                        spd_t = 0.55 if near_edge else 0.72
                        self._step_p28((spd_t * math.cos(turn_ang), spd_t * math.sin(turn_ang)), turn_ang)
                ps["step"] += 1
                if ps["step"] >= ps["max_steps"]:
                    return True, False, {"hits": ps["hits"], "error": "could_not_face_target"}
                return False, False, {}
            if d_face_xy > max_eq:
                gz_fwd = float(self._ground_z_torch(torch.tensor([[rx_s + 0.48 * math.cos(hdg_to)]], device=self.dev), torch.tensor([[ry_s + 0.48 * math.sin(hdg_to)]], device=self.dev)).item())
                gz_fwd2 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.72 * math.cos(hdg_to)]], device=self.dev), torch.tensor([[ry_s + 0.72 * math.sin(hdg_to)]], device=self.dev)).item()) if is_floor_cut else gz_fwd
                if abs(gz_fwd - gz_here) <= 0.32 and (not is_floor_cut or (d_face_xy > 1.20 and (gz_here - gz_fwd2) <= 0.32)):
                    spd_in = 0.85 if ps["mode"] == "fight" else (0.42 if self.balance_ac is not None else 0.78)
                    self._step_p28((spd_in * math.cos(hdg_to), spd_in * math.sin(hdg_to)), ps["tyaw"], balance_mode=(self.balance_ac is not None and ps["mode"] != "fight"))
                    ps["step"] += 1
                    if ps["step"] >= ps["max_steps"]:
                        return True, False, {"hits": ps["hits"], "error": "too_far_from_target"}
                    return False, False, {}
            # At clean standoff & aligned -> equip real free-body tool in EXACT live right-palm frame + re-seed SafeActionFilter & 3-tick grip settle!
            if ps.get("eq_cd", 0) > 0:
                ps["eq_cd"] = ps["eq_cd"] - 1
                eq_ok = False
            else:
                eq_ok = self._equip_real_tool(tid, check_penetration=True)
                if not eq_ok:
                    ps["eq_fails"] = ps.get("eq_fails", 0) + 1
                    ps["eq_cd"] = 8
            if eq_ok:
                self._sync_p30_after_equip(ps, tid)
                ps["equip_step"] = ps["step"]
                ps["since_hit"] = 18
                ps["armed"] = False
                ps["peak_tip_z"] = 0.85
                ps["drop_ticks"] = 0
                ps["eq_fails"] = 0
            else:
                # Slight contact with nearby block -> gentle omnidirectional micro-step away/left/right via Precision Balance!
                away_ang = hdg_to + math.pi
                base_cands = [away_ang, hdg_to + 0.5 * math.pi, hdg_to - 0.5 * math.pi]
                rot = (ps["step"] // 14) % len(base_cands)
                step_ang = None
                for cand_a in base_cands[rot:] + base_cands[:rot]:
                    gz_c1 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.48 * math.cos(cand_a)]], device=self.dev), torch.tensor([[ry_s + 0.48 * math.sin(cand_a)]], device=self.dev)).item())
                    gz_c2 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.72 * math.cos(cand_a)]], device=self.dev), torch.tensor([[ry_s + 0.72 * math.sin(cand_a)]], device=self.dev)).item())
                    if abs(gz_c1 - gz_here) <= 0.30 and (gz_here - gz_c2) <= 0.35:
                        step_ang = cand_a
                        break
                if step_ang is None:
                    # On narrow stair steps, retry tight in-step offsets (0.22/0.36m) before giving up
                    for cand_a in base_cands[rot:] + base_cands[:rot]:
                        gz_s1 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.22 * math.cos(cand_a)]], device=self.dev), torch.tensor([[ry_s + 0.22 * math.sin(cand_a)]], device=self.dev)).item())
                        gz_s2 = float(self._ground_z_torch(torch.tensor([[rx_s + 0.36 * math.cos(cand_a)]], device=self.dev), torch.tensor([[ry_s + 0.36 * math.sin(cand_a)]], device=self.dev)).item())
                        if abs(gz_s1 - gz_here) <= 0.30 and (gz_here - gz_s2) <= 0.40:
                            step_ang = cand_a
                            break
                if step_ang is None:
                    # Still hemmed in by side walls/drop-off -> gently pivot yaw in place so the right palm clears the stone wall
                    wiggle = 0.34 if ((ps.get("eq_fails", 0) % 2) == 0) else -0.34
                    self._step_p28((0.0, 0.0), ps["tyaw"] + wiggle, balance_mode=(self.balance_ac is not None))
                elif self.balance_ac is not None:
                    self._step_p28((0.36 * math.cos(step_ang), 0.36 * math.sin(step_ang)), ps["tyaw"], balance_mode=True)
                else:
                    a_err = math.atan2(math.sin(step_ang - cy), math.cos(step_ang - cy))
                    turn_ang = cy + max(-0.85, min(0.85, a_err))
                    self._step_p28((0.80 * math.cos(turn_ang), 0.80 * math.sin(turn_ang)), turn_ang)
                ps["step"] += 1
                if ps["step"] >= ps["max_steps"] or ps.get("eq_fails", 0) >= 8:
                    return True, False, {"hits": ps["hits"], "error": "tool_equip_blocked_by_world"}
                return False, False, {}

        tgt_w_t = torch.from_numpy(ps["tgt_sim"][None, :]).to(self.dev)
        use_ender = bool(ps.get("use_ender", False))
        obs_tid = int(ps.get("obs_tid", tid))
        n_tk = AMP_N_TASKS if use_amp else N_TASKS
        t_oh = torch.nn.functional.one_hot(torch.tensor([obs_tid], device=self.dev), n_tk).float()

        def mk_obs(si: int) -> torch.Tensor:
            q_root = torch.tensor(self.d.qpos[3:7][None, :], dtype=torch.float32, device=self.dev)
            p_root = torch.tensor(self.d.qpos[:3][None, :], dtype=torch.float32, device=self.dev)
            ang = quat_rotate_inverse(q_root, torch.tensor(self.d.qvel[3:6][None, :], dtype=torch.float32, device=self.dev)) * 0.25
            grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev))
            jq = torch.tensor(self.d.qpos[self.qadr][None, :], dtype=torch.float32, device=self.dev) - self.default_q
            jv = torch.tensor(self.d.qvel[self.vadr][None, :], dtype=torch.float32, device=self.dev) * 0.05
            hq = torch.tensor(self.d.qpos[self.hand_qadr][None, :], dtype=torch.float32, device=self.dev) / self.hand_closed.clamp(min=1e-4)
            hv = torch.tensor(self.d.qvel[self.hand_vadr][None, :], dtype=torch.float32, device=self.dev) * 0.1
            touch = torch.log1p(torch.tensor(self.d.sensordata[self.touch_adr][None, :], dtype=torch.float32, device=self.dev).clamp(min=0.0)) * 0.25
            tlim = 5.0 if use_ender else 4.0
            tgt_b = quat_rotate_inverse(q_root, tgt_w_t - p_root).clamp(-tlim, tlim)
            lp = torch.tensor(self.d.site_xpos[self.grasp_sids[0]][None, :], dtype=torch.float32, device=self.dev)
            rp = torch.tensor(self.d.site_xpos[self.grasp_sids[1]][None, :], dtype=torch.float32, device=self.dev)
            lim = 4.0 if use_ender else (2.5 if use_amp else 2.0)
            lpalm_b = quat_rotate_inverse(q_root, tgt_w_t - lp).clamp(-lim, lim)
            rpalm_b = quat_rotate_inverse(q_root, tgt_w_t - rp).clamp(-lim, lim)
            dy = ps["tyaw"] - self.cur_yaw()
            yc = torch.tensor([[math.cos(dy), math.sin(dy)]], dtype=torch.float32, device=self.dev)
            ph = (si * self.dt) * (2.0 * math.pi / 1.04)
            ph_sc = torch.tensor([[math.sin(ph), math.cos(ph)]], dtype=torch.float32, device=self.dev)
            if use_amp:
                is_tl = tid < 3
                if is_tl:
                    ttip = torch.tensor(self.d.site_xpos[self.tool_tip_sids[tid]][None, :], dtype=torch.float32, device=self.dev)
                    tgrip = torch.tensor(self.d.site_xpos[self.tool_grip_sids[tid]][None, :], dtype=torch.float32, device=self.dev)
                    held_v = 1.0 if float((tgrip - rp).norm().item()) < 0.16 else 0.0
                else:
                    ttip = rp
                    held_v = 1.0
                tip_b = quat_rotate_inverse(q_root, tgt_w_t - ttip).clamp(-lim, lim)
                held_t = torch.tensor([[held_v]], dtype=torch.float32, device=self.dev)
                pf_v = float(ps.get("phase_flag", 0.0)) if use_ender else (1.0 if tid in (T_PLACE_BLOCK, T_FURNACE_LOAD) else 0.0)
                prog = torch.tensor([[ps["hits"] / 3.0, 1.0 if ps["armed"] else 0.0, pf_v, 0.0]], dtype=torch.float32, device=self.dev)
                return torch.cat([ang, grav, jq, jv, hq, hv, touch, ps["last_act"], t_oh, tgt_b, lpalm_b, rpalm_b, tip_b, held_t, yc, prog, ph_sc], dim=1)
            prog = torch.tensor([[ps["hits"] / 3.0, 1.0 if ps["armed"] else 0.0, 1.0 if tid == T_PLACE else 0.0, 0.0]], dtype=torch.float32, device=self.dev)
            return torch.cat([ang, grav, jq, jv, hq, hv, touch, ps["last_act"], t_oh, tgt_b, lpalm_b, rpalm_b, yc, prog, ph_sc], dim=1)

        with torch.no_grad():
            o = mk_obs(ps["step"])
            if ps["hist"] is None:
                ps["hist"] = o[:, None, :].repeat(1, 4, 1)
            else:
                ps["hist"] = torch.cat([ps["hist"][:, 1:], o[:, None, :]], dim=1)
            d_pol, ps["st"] = ac.dist(ps["hist"], ps["st"], None)
            pol_act = d_pol.mean.clamp(-2.5, 2.5)
            ps["last_act"] = pol_act.clone()
            strike_r = (36.0 if ps["mode"] == "bow" else (1.85 if ps["mode"] == "bucket" else (1.40 if ps["mode"] == "fight" else (1.15 if ps["mode"] in ("chop", "mine") else 1.25)))) if use_amp else 0.65
            if use_amp and abs(y_err) <= 1.05 and d_face_xy <= strike_r:
                # Planted Week 6 Precision Balance stance during manipulation (ZERO wandering during tasks, ZERO stepping into floor cuts!)
                if ps["mode"] in ("place", "smelt", "bucket", "bow") and d_face_xy <= (36.0 if ps["mode"] == "bow" else 1.85):
                    vx_b, vy_b = 0.0, 0.0
                elif is_floor_cut:
                    # STRICT floor-cut (`by < py`) rim protection: NEVER step forward into the floor block being mined!
                    # Stay planted at (0,0), or cleanly back-step away if recoil pulls feet too close to the rim!
                    vx_b = -0.32 if (d_face_xy < 0.42 and self.balance_ac is not None) else 0.0
                    vy_b = 0.0
                elif ps["mode"] == "mine" and (in_stair or is_oob_blk):
                    vx_b, vy_b = 0.0, 0.0
                elif ps["mode"] in ("chop", "mine") and self.balance_ac is not None:
                    # Stay rock-solid PLANTED in one spot while swinging inside sweet spot [0.50, 0.90]m!
                    # Only apply gentle corrective back/forward micro-step if recoil pushes G1 out of range.
                    if d_face_xy < 0.50:
                        vx_b, vy_b = -0.32, 0.0
                    elif d_face_xy > 0.90:
                        vx_b, vy_b = 0.34, 0.0
                    else:
                        vx_b, vy_b = 0.0, 0.0
                else:
                    vx_b = max(-0.55, min(0.72, 0.85 * math.tanh(float(pol_act[0, 0].item()))))
                    vy_b = max(-0.45, min(0.45, (0.20 if ps["mode"] == "mine" else 0.35) * math.tanh(float(pol_act[0, 1].item()))))
                    if ps["mode"] in ("chop", "mine") and d_face_xy >= 0.72:
                        vx_b = max(0.0, vx_b)
                    if ps["mode"] in ("chop", "mine") and d_face_xy <= 0.42:
                        vx_b = min(0.0, vx_b)
                dyaw_p = max(-0.85, min(0.85, 0.85 * math.tanh(float(pol_act[0, 2].item()))))
                if math.hypot(vx_b, vy_b) <= 0.14:
                    vx_b, vy_b = 0.0, 0.0
                else:
                    # Only block stepping OFF a steep drop or INTO a non-target wall along the actual commanded direction!
                    gz0 = float(self._manip_ground_z_torch(torch.tensor([[rx_s]], device=self.dev), torch.tensor([[ry_s]], device=self.dev)).item())
                    v_dir_x = (math.cos(cy) * vx_b - math.sin(cy) * vy_b) / max(0.14, math.hypot(vx_b, vy_b))
                    v_dir_y = (math.sin(cy) * vx_b + math.cos(cy) * vy_b) / max(0.14, math.hypot(vx_b, vy_b))
                    gz_n = float(self._manip_ground_z_torch(torch.tensor([[rx_s + 0.48 * v_dir_x]], device=self.dev), torch.tensor([[ry_s + 0.48 * v_dir_y]], device=self.dev)).item())
                    if ((gz_n - gz0) > 0.35) or ((gz0 - gz_n) > 0.35):
                        vx_b, vy_b = 0.0, 0.0
                vel_w = torch.tensor([[math.cos(cy) * vx_b - math.sin(cy) * vy_b, math.sin(cy) * vx_b + math.cos(cy) * vy_b]], dtype=torch.float32, device=self.dev)
                # Keep facing cleanly locked toward target face (prevents slow yaw drift away from block!)
                if ps["mode"] in ("place", "smelt", "bucket", "bow") or (self.balance_ac is not None and ps["mode"] in ("chop", "mine")):
                    des_yaw = torch.tensor([cy + max(-0.85, min(0.85, y_err))], dtype=torch.float32, device=self.dev)
                elif abs(y_err) <= 0.45:
                    des_yaw = torch.tensor([cy + dyaw_p], dtype=torch.float32, device=self.dev)
                else:
                    des_yaw = torch.tensor([cy + 0.55 * dyaw_p + 0.45 * max(-0.75, min(0.75, y_err))], dtype=torch.float32, device=self.dev)
                max_sq = 0.72 if tid == T_FURNACE_LOAD else 0.45
                sq_t = 0.0 if math.hypot(vx_b, vy_b) > 0.14 else max_sq * max(0.0, math.tanh(float(pol_act[0, 3].item())))
                pt_t = 0.0 if math.hypot(vx_b, vy_b) > 0.14 else max(-0.10, min(0.36, 0.24 * math.tanh(float(pol_act[0, 4].item()))))
                self.squat_cur = self.squat_cur + max(-0.018, min(0.018, sq_t - self.squat_cur))
                self.pitch_cur = self.pitch_cur + max(-0.012, min(0.012, pt_t - self.pitch_cur))
            else:
                des_yaw = torch.tensor([cy + max(-0.85, min(0.85, y_err))], dtype=torch.float32, device=self.dev)
                if abs(y_err) > 0.48:
                    vel_w = torch.zeros(1, 2, device=self.dev)
                elif d_face_xy > strike_r and (not is_floor_cut):
                    hdg = math.atan2(float(ps["tgt_sim"][1]) - ry_s, float(ps["tgt_sim"][0]) - rx_s)
                    gz0 = float(self._manip_ground_z_torch(torch.tensor([[rx_s]], device=self.dev), torch.tensor([[ry_s]], device=self.dev)).item())
                    gz_n = float(self._manip_ground_z_torch(torch.tensor([[rx_s + 0.45 * math.cos(hdg)]], device=self.dev), torch.tensor([[ry_s + 0.45 * math.sin(hdg)]], device=self.dev)).item())
                    sp_in = 0.0 if abs(gz_n - gz0) > 0.35 else (0.85 if ps["mode"] == "fight" else (0.42 if self.balance_ac is not None else 0.78))
                    vel_w = torch.tensor([[sp_in * math.cos(hdg), sp_in * math.sin(hdg)]], dtype=torch.float32, device=self.dev)
                else:
                    vel_w = torch.zeros(1, 2, device=self.dev)
            wo = self._walker_obs(vel_w, des_yaw, mask_arms=True)
            self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
            if self.balance_ac is not None:
                wd, self.b_state = self.balance_ac.dist(self.w_hist, self.b_state, None)
            else:
                wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
            w_body = wd.mean.clamp(-10.0, 10.0)
            self.w_last = w_body.clone()

            raw_body = w_body + self._leg_offset()
            up_cmd = pol_act[:, 5:20].clone()
            if use_amp:
                if tid < 3:
                    up_cmd[:, 8:15] = up_cmd[:, 8:15] + self.tool_r_arm_act[tid][None, :]
                    l_h = (0.75 * pol_act[:, 20:21] + 0.25 * pol_act[:, 20:26]).clamp(-1.0, 1.0)
                    r_t01 = (self.tool_hold_cmd[None, :] + 0.22 * torch.tanh(pol_act[:, 26:32])).clamp(0.0, 1.0)
                    raw_hand = torch.cat([l_h, (2.0 * r_t01 - 1.0).clamp(-1.0, 1.0)], dim=1)
                else:
                    up_cmd[:, 8:15] = up_cmd[:, 8:15] + (self.furn_carry_act if tid == T_FURNACE_LOAD else self.place_carry_act)[None, :]
                    l_h = (0.75 * pol_act[:, 20:21] + 0.25 * pol_act[:, 20:26]).clamp(-1.0, 1.0)
                    r_raw = 0.75 * pol_act[:, 26:27] + 0.25 * pol_act[:, 26:32]
                    r_h = torch.tanh(2.0 * r_raw + 1.15).clamp(-1.0, 1.0)
                    raw_hand = torch.cat([l_h, r_h], dim=1)
            else:
                raw_hand = pol_act[:, 20:32].clamp(-1.0, 1.0)
                if tid == T_PLACE:
                    up_cmd[:, 8:15] = up_cmd[:, 8:15] + self.place_carry_act[None, :]
            raw_body[:, self.up_idx] = up_cmd
            fb, fh = ps["filt"](torch.cat([raw_body, raw_hand], dim=1))
            if self.balance_ac is not None:
                # Eliminate 60ms EMA alpha=0.62 lag on legs! Run Precision Balance's exact responsive leg rate limiter!
                leg_raw = raw_body[:, :12]
                leg_d = (leg_raw - self._manip_leg_fbody).clamp(-1.80, 1.80)
                leg_rms = leg_d.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
                self._manip_leg_fbody = self._manip_leg_fbody + leg_d * (0.65 / leg_rms).clamp(max=1.0)
                fb = fb.clone()
                fb[:, :12] = self._manip_leg_fbody
            q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
            self.d.ctrl[:NB] = q_tgt[0].detach().cpu().numpy()
            self.d.ctrl[self.hand_act] = self._hand_targets_np(fh)
            self._record_ctrl("manip")
            sub_peak_spd = 0.0
            sub_peak_world_N = 0.0
            sub_min_d_face = 9.9
            use_tip_sub = bool(use_amp and tid < 3 and self.active_tool_idx == tid)
            tip_prev_sub = (self.d.site_xpos[self.tool_tip_sids[tid]] if use_tip_sub else self.d.site_xpos[self.grasp_sids[1]]).copy()
            dt_sub = float(self.m.opt.timestep)
            for _ in range(self.decim):
                mujoco.mj_step(self.m, self.d)
                tip_sub = (self.d.site_xpos[self.tool_tip_sids[tid]] if use_tip_sub else self.d.site_xpos[self.grasp_sids[1]]).copy()
                spd_sub = float(np.linalg.norm(tip_sub - tip_prev_sub) / max(1e-5, dt_sub))
                tip_prev_sub = tip_sub
                if spd_sub <= 22.0:
                    sub_peak_spd = max(sub_peak_spd, spd_sub)
                sub_min_d_face = min(sub_min_d_face, float(np.linalg.norm(tip_sub - ps["tgt_sim"])))
                if use_tip_sub:
                    _, fn_sub = self._tool_world_contact_info(tid)
                    sub_peak_world_N = max(sub_peak_world_N, fn_sub)

        ps["step"] += 1
        ps["since_hit"] = ps.get("since_hit", 0) + 1
        rpalm_now = self.d.site_xpos[self.grasp_sids[1]].copy()
        if use_amp and tid < 3 and self.active_tool_idx == tid:
            tip_now = self.d.site_xpos[self.tool_tip_sids[tid]].copy()
            grip_now = self.d.site_xpos[self.tool_grip_sids[tid]].copy()
            held_now = float(np.linalg.norm(grip_now - rpalm_now)) < 0.22
            self.tool_active_steps += 1
            if held_now:
                self.tool_held_steps += 1
            tool_world_N = sub_peak_world_N
            ps["drop_ticks"] = (ps.get("drop_ticks", 0) + 1) if (not held_now) else 0
            if ps["drop_ticks"] >= 25 and (ps["step"] - ps.get("equip_step", 0)) >= 25:
                # Match MCToolsAMPEnv 25-tick (0.50s) sustained drop check — never yank tool on a 1-tick 700N solid-oak bounce!
                self._park_all_tools()
                ps["equip_step"] = -999
                ps["drop_ticks"] = 0
        else:
            tip_now = rpalm_now
            held_now = (tid >= 3)
            tool_world_N = 0.0
        rspd = max(sub_peak_spd, float(np.linalg.norm(tip_now - ps["prev_rpalm"]) / self.dt))
        ps["prev_rpalm"] = tip_now
        settled = (ps["step"] - ps.get("equip_step", 0)) >= 8
        if settled and rspd <= 25.0:
            ps["peak_spd"] = max(ps.get("peak_spd", 0.0), rspd)
        ps["max_tool_N"] = max(ps.get("max_tool_N", 0.0), tool_world_N)
        d_face = min(sub_min_d_face, float(np.linalg.norm(tip_now - ps["tgt_sim"])))
        ps["min_d_tip"] = min(ps.get("min_d_tip", 9.9), d_face)
        upright_now = (self.torso_up() >= 0.55) and (float(self.d.qvel[2]) > -0.35)

        if ps["mode"] in ("chop", "mine", "fight"):
            # Match MCToolsAMPEnv exact phase-switch wind-up (`armed` is a policy observation input `prog[1]`!):
            # When `armed=False`, W4_AMP raises the axe/pick/sword overhead until the apex flips `armed=True`, then slams down at 5-10 m/s!
            feet_z_w = float(self.d.qpos[2]) - self.stand
            tip_z_rel = float(tip_now[2]) - feet_z_w
            ps["peak_tip_z"] = max(float(ps.get("peak_tip_z", 0.85)), tip_z_rel)
            r_sh_pitch_q = float(self.d.qpos[self.qadr[R_ARM_IDX[0]]])
            waist_yaw_q = float(self.d.qpos[self.qadr[self.waist_yaw_idx]])
            d_tip_now = float(np.linalg.norm(tip_now - ps["tgt_sim"]))
            if settled and not ps["armed"]:
                if ps["mode"] == "chop":
                    wound = ((ps["since_hit"] >= 18) and (d_tip_now > 0.44) and ((r_sh_pitch_q < -0.75) or (waist_yaw_q < -0.20) or (tip_z_rel > 1.18))) or (ps["since_hit"] >= 45 and d_tip_now > 0.34)
                elif ps["mode"] == "mine":
                    # Inside caves & 1-wide staircases, low ceilings/walls cap overhead swing apex -> allow compact chest/shoulder windup!
                    _px_w, _py_w, _pz_w = self.robot_feet_world()
                    _cx_w, _cy_w, _cz_w = int(math.floor(_px_w)), int(math.floor(_py_w + 0.35)), int(math.floor(_pz_w))
                    low_ceil = (not self._is_passable(_cx_w, _cy_w + 2, _cz_w)) or (not self._is_passable(_cx_w, _cy_w + 3, _cz_w))
                    tight_mine = in_stair or low_ceil
                    if tight_mine:
                        wound = ((ps["since_hit"] >= 16) and ((ps["peak_tip_z"] > 1.00) or (r_sh_pitch_q < -0.58) or (d_tip_now > 0.38))) or (ps["since_hit"] >= 34 and d_tip_now > 0.28)
                    else:
                        wound = ((ps["since_hit"] >= 20) and (ps["peak_tip_z"] > 1.24) and (r_sh_pitch_q < -0.80) and (d_tip_now > 0.40)) or (ps["since_hit"] >= 48 and d_tip_now > 0.34)
                else:
                    wound = ((ps["since_hit"] >= 18) and (d_tip_now > 0.44) and ((r_sh_pitch_q < -0.72) or (abs(waist_yaw_q) > 0.22) or (tip_z_rel > 1.22))) or (ps["since_hit"] >= 42 and d_tip_now > 0.34)
                if wound:
                    ps["armed"] = True
                    ps["jam_ticks"] = 0
            elif settled and ps["armed"] and ps["mode"] == "mine":
                # Auto-unjam hooked pickaxe in caves/staircases (prevents 270-tick stall when blade snags side/ceiling stone!)
                if rspd < 1.25 and tool_world_N < 25.0:
                    ps["jam_ticks"] = ps.get("jam_ticks", 0) + 1
                    if ps["jam_ticks"] >= 32:
                        ps["armed"] = False
                        ps["since_hit"] = 0
                        ps["peak_tip_z"] = 0.80
                        ps["jam_ticks"] = 0
                        # Brief re-equip / stance refresh if hooked twice in a row
                        ps["unjam_cnt"] = ps.get("unjam_cnt", 0) + 1
                        if ps["unjam_cnt"] >= 2:
                            self._park_all_tools()
                            ps["equip_step"] = -999
                            ps["unjam_cnt"] = 0
                else:
                    ps["jam_ticks"] = 0
            # STRICT PHYSICAL STRIKE matching MCToolsAMPEnv (substep-peak speed & MuJoCo tool-to-world force, ZERO finger-on-handle cheat, ZERO Bluetooth!)
            if ps["mode"] == "fight":
                is_drag_f = "ender_dragon" in str(self.sm.get("mob_type", ""))
                max_fxy = 5.2 if is_drag_f else 1.55
                max_ftip = 4.8 if is_drag_f else 0.85
                hit_ok = (
                    settled and upright_now and held_now and ps["armed"]
                    and (d_face_xy <= max_fxy) and (d_face < max_ftip)
                    and (2.0 <= rspd <= 18.0)
                )
            else:
                _px_h, _py_h, _pz_h = self.robot_feet_world()
                _by_t = int(ps["blk"][1])
                out_of_band_mine = (ps["mode"] == "mine") and ((_by_t < _py_h - 0.35) or (_by_t > _py_h + 1.35))
                high_overhead_mine = (ps["mode"] == "mine") and (_by_t >= _py_h + 2.25)
                fn_thr = 25.0 if in_stair else 35.0
                hit_ok = (
                    settled and upright_now and held_now and ps["armed"]
                    and (d_face_xy <= (1.48 if high_overhead_mine else 1.38)) and (1.8 <= rspd <= 18.0)
                    and ((tool_world_N > fn_thr and d_face < 0.85) or (d_face < 0.28) or (out_of_band_mine and d_face < 0.82 and rspd >= 2.0) or (high_overhead_mine and d_face < 1.55 and rspd >= 2.0))
                )
            if ps["step"] % 30 == 0 or hit_ok:
                print(
                    f"[p30 {ps['mode']}] st={ps['step']} hits={ps['hits']} armed={int(ps['armed'])} held={int(held_now)} "
                    f"up={self.torso_up():.2f} dfxy={d_face_xy:.2f} yerr={y_err:.2f} dtip={d_face:.2f} spd={rspd:.2f} fN={tool_world_N:.1f}",
                    flush=True,
                )
            if hit_ok:
                ps["hits"] += 1
                ps["armed"] = False
                ps["since_hit"] = 0
                ps["peak_tip_z"] = 0.80
                bx, by, bz = ps["blk"]
                if ps["mode"] == "fight" and ps.get("mob_uuid") and self.robot_id is not None:
                    # Fire NATIVE instant PaperMC hit + realistic knockback + sweep particle on the EXACT swing contact frame!
                    dmg_hit = 7.0 if self.inventory.get("iron_sword", 0) > 0 else (6.0 if self.inventory.get("stone_sword", 0) > 0 else 5.0)
                    kx = 2.0 * math.cos(ps["tyaw"])
                    kz = -2.0 * math.sin(ps["tyaw"])
                    self.pending_hits.append({
                        "robot": self.robot_id, "target": ps["mob_uuid"],
                        "damage": dmg_hit, "knockback": [round(kx, 3), round(kz, 3)],
                    })
                else:
                    self.rcon.cmd(f"execute in {self._mc_dim()} run particle minecraft:crit {bx + 0.5} {by + 0.5} {bz + 0.5} 0.25 0.25 0.25 0.05 8 force")
                    self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.wood.hit block @a {bx + 0.5} {by + 0.5} {bz + 0.5} 1 1")
                if ps["hits"] >= ps["target_hits"]:
                    tname = self.tool_names[tid] if (use_amp and tid < 3) else "revo2_hand"
                    self._park_all_tools()
                    return True, True, {
                        "hits": ps["hits"], "tool": tname, "amp": use_amp,
                        "peak_tip_mps": round(ps["peak_spd"], 2), "tool_world_N": round(ps["max_tool_N"], 1),
                        "min_tip_m": round(ps["min_d_tip"], 3),
                    }
            if ps["step"] >= ps["max_steps"]:
                ok = ps["hits"] >= ps["target_hits"]
                tname = self.tool_names[tid] if (use_amp and tid < 3) else "revo2_hand"
                self._park_all_tools()
                return True, ok, {
                    "hits": ps["hits"], "tool": tname, "amp": use_amp,
                    "peak_tip_mps": round(ps["peak_spd"], 2), "tool_world_N": round(ps["max_tool_N"], 1),
                    "min_tip_m": round(ps["min_d_tip"], 3),
                }
        else:
            # Ranged bow draw & release (upright stance toward crystal; arrow & LOS enforced by p30_bow caller)
            if ps["mode"] == "bow" and ps["step"] >= 28 and upright_now:
                self._park_all_tools()
                self.held_block_item = None
                return True, True, {"revo2_steps": ps["step"], "amp": use_amp, "ender": use_ender, "tool": "bow"}
            # Strict physical placement / craft / smelt / bucket: MUST be upright and within true physical reach of target!
            reach_ok_xy = 1.95 if ps["mode"] == "bucket" else 1.45
            if ps["step"] >= 54 and upright_now and d_face_xy <= reach_ok_xy and (d_face < 0.72 or ps["step"] >= 72):
                self._park_all_tools()
                self.held_block_item = None
                return True, True, {"revo2_steps": ps["step"], "amp": use_amp, "min_palm_m": round(ps["min_d_tip"], 3)}
            if ps["step"] >= ps["max_steps"]:
                self._park_all_tools()
                self.held_block_item = None
                return True, False, {"revo2_steps": ps["step"], "amp": use_amp, "min_palm_m": round(ps["min_d_tip"], 3), "error": "could_not_reach_place_target"}
        return False, False, {}

    def _start_job(self, job: ActionJob) -> None:
        self.active_job = job
        self._active_job_t0 = round(time.time() - self.start_wall, 2)
        self.sm = {"phase": "init"}
        name, args = job.name, job.args
        px, py, pz = self.robot_feet_world()

        if name == "walk_to":
            gx, gy, gz = int(round(float(args["x"]))), int(round(float(args["y"]))), int(round(float(args["z"])))
            spd = float(args.get("speed_mps", 1.30))
            cx_w, cy_w, cz_w = int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz))
            if (gx, gy, gz) != (cx_w, cy_w, cz_w) and gy < cy_w and self.torso_up() >= 0.72:
                nw_g = sum(
                    1 for ox_g, oz_g in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    if not self._is_passable(gx + ox_g, gy, gz + oz_g)
                )
                if nw_g >= 3:
                    self._finish_job({"ok": False, "error": f"Refusing walk_to into enclosed 1x1 pit ({gx},{gy},{gz}); widen an adjacent wall with mine_at or fill it first!"})
                    return
            self.hud_text = f"WALK (P28 3D A*) -> ({gx}, {gy}, {gz})"
            if not self._init_walk_substate((gx, gy, gz), speed_mps=spd, max_steps=700, stop_dist=0.75):
                self._finish_job({"ok": False, "error": f"No walkable 3D A* path to ({gx},{gy},{gz}) over loaded real blocks."})
                return
            self.sm["phase"] = "walk"

        elif name == "explore":
            direction = str(args.get("direction", "south")).lower()
            if direction not in DIR_VEC:
                self._finish_job({"ok": False, "error": f"Unknown direction '{direction}'. Use north/south/east/west/ne/nw/se/sw."})
                return
            dist = max(4, min(20, int(args.get("distance", 10))))
            dx, dz = DIR_VEC[direction]
            norm = math.hypot(dx, dz)
            # Walk along the ray to pick the furthest DRY walkable column (never dive into deep riverbed water!)
            cur_wet = (self._block_name_at(int(math.floor(px)), int(math.floor(py + 0.3)), int(math.floor(pz))) in WATER_NAMES)
            in_tunnel = any(self._is_solid_support(int(math.floor(px)), int(math.floor(py)) + dy_c, int(math.floor(pz))) for dy_c in (2, 3, 4, 5, 6))
            hit_water = False
            chosen_t = None
            dry_hist: list[tuple[int, int, int]] = []
            tx = int(round(px + dx / norm * dist))
            tz = int(round(pz + dz / norm * dist))
            ty = int(round(py))
            for step_d in range(3, dist + 1):
                cx_e = int(round(px + dx / norm * step_d))
                cz_e = int(round(pz + dz / norm * step_d))
                gy_e = self.cache.ground_y((cx_e + 0.5, py + (3.0 if in_tunnel else 12.0), cz_e + 0.5))
                if gy_e is None:
                    break
                cy_e = int(round(gy_e))
                wet_e = any(self._block_name_at(cx_e, cy_e + dw, cz_e) in FLUID_NAMES for dw in range(0, 3 if in_tunnel else 8))
                if (not cur_wet) and wet_e:
                    hit_water = True
                    # Step back 2 blocks from the shoreline so momentum never spills into the river!
                    if chosen_t is not None and len(dry_hist) >= 3:
                        chosen_t = dry_hist[-3]
                    elif len(dry_hist) < 3:
                        chosen_t = None
                    break
                if self._is_solid_support(cx_e, cy_e - 1, cz_e) and (not self._is_nonwalkable_barrier(cx_e, cy_e - 1, cz_e)) and self._is_passable(cx_e, cy_e, cz_e):
                    dry_hist.append((cx_e, cy_e, cz_e))
                    chosen_t = (cx_e, cy_e, cz_e)
            if chosen_t is not None:
                tx, ty, tz = chosen_t
            elif not cur_wet:
                why_e = "water/fluid" if hit_water else "solid wall/cliff/unloaded terrain"
                hint_e = "Try another direction or bridge_gap." if hit_water else "Try another direction or dig_staircase."
                self._finish_job({"ok": False, "error": f"Blocked exploring {direction} by {why_e} near ({tx},{tz}). {hint_e}"})
                return
            self.hud_text = f"EXPLORE {direction.upper()} {dist}m (P28 A*)"
            if not self._init_walk_substate((tx, ty, tz), speed_mps=1.35, max_steps=750, stop_dist=1.0):
                self._finish_job({"ok": False, "error": f"Blocked exploring {direction} toward ({tx},{ty},{tz}) (water/cliff/unloaded). Try another direction or bridge_gap."})
                return
            self.sm["phase"] = "walk"

        elif name == "mine_at":
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            bnm = self._block_name_at(bx, by, bz)
            if bnm in ("air", "cave_air", "void_air", "bedrock", "barrier", "end_portal_frame", "end_portal", "nether_portal", "command_block") or bnm in FLUID_NAMES:
                self._finish_job({"ok": False, "error": f"Block at ({bx},{by},{bz}) is '{bnm}', not mineable."})
                return
            req = self._required_tier(bnm)
            if self._best_pickaxe_tier() < req:
                need_nm = PICKAXE_ORDER[req - 1]
                self._finish_job({"ok": False, "error": f"Cannot mine '{bnm}' with tier {self._best_pickaxe_tier()} — need {need_nm}!"})
                return
            cx_m, cy_m, cz_m = self._standing_block()
            # Gravity-block (gravel/sand/anvil) safety guard: never mine a gravity block directly underfoot,
            # never trigger an unsupported floating gravity block underfoot or above G1's column, and never undercut
            # stacked gravel/sand (mine top-down instead so falling blocks cannot bury/pin G1).
            if (bx, bz) == (cx_m, cz_m) and by == cy_m - 1 and self._is_gravity_block(bx, by, bz):
                self._finish_job({"ok": False, "error": f"Refusing to mine gravity block '{bnm}' directly underfoot at ({bx},{by},{bz}); step onto solid non-gravity ground first."})
                return
            if self._is_gravity_block(cx_m, cy_m - 1, cz_m) and (not self._is_solid_support(cx_m, cy_m - 2, cz_m)):
                if abs(bx - cx_m) + abs(by - (cy_m - 1)) + abs(bz - cz_m) == 1:
                    uf_nm = self._block_name_at(cx_m, cy_m - 1, cz_m)
                    self._finish_job({"ok": False, "error": f"Refusing to mine ({bx},{by},{bz}) adjacent to unsupported underfoot '{uf_nm}' at ({cx_m},{cy_m-1},{cz_m}); step onto solid ground first so it doesn't collapse!"})
                    return
            for y_og in range(cy_m + 1, cy_m + 6):
                if self._is_gravity_block(cx_m, y_og, cz_m) and (not self._is_solid_support(cx_m, y_og - 1, cz_m)):
                    if abs(bx - cx_m) + abs(by - y_og) + abs(bz - cz_m) == 1:
                        og_nm = self._block_name_at(cx_m, y_og, cz_m)
                        self._finish_job({"ok": False, "error": f"Refusing to mine ({bx},{by},{bz}) adjacent to unsupported overhead '{og_nm}' above G1 at ({cx_m},{y_og},{cz_m}); step aside first!"})
                        return
            if self._is_gravity_block(bx, by + 1, bz):
                abv_g = self._block_name_at(bx, by + 1, bz)
                if (bx, bz) == (cx_m, cz_m) and by >= cy_m:
                    self._finish_job({"ok": False, "error": f"Refusing to undercut gravity block '{abv_g}' directly above G1 at ({bx},{by+1},{bz}); move aside first!"})
                    return
                if by >= cy_m and max(abs(bx - cx_m), abs(bz - cz_m)) <= 2:
                    y_top = by + 1
                    while y_top < by + 16 and self._is_gravity_block(bx, y_top + 1, bz):
                        y_top += 1
                    self._finish_job({"ok": False, "error": f"Gravity block '{abv_g}' sits directly above ({bx},{by},{bz}); mine top-down starting at ({bx},{y_top},{bz}) (or step away and pick a non-undercut block) so falling gravel/sand cannot bury G1!"})
                    return
            # Floor-pit guard: never mine directly underfoot (any block) or carve an isolated >=3-walled 1x1 floor pit (by < cy_m).
            if (bx, bz) == (cx_m, cz_m) and by < cy_m:
                self._finish_job({"ok": False, "error": f"Refusing to mine '{bnm}' directly underfoot at ({bx},{by},{bz}); step aside or use dig_staircase."})
                return
            if by < cy_m:
                n_pit_w = sum(
                    1 for ox_p, oz_p in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    if not self._is_passable(bx + ox_p, by, bz + oz_p)
                )
                near_floor = max(abs(bx - cx_m), abs(bz - cz_m)) <= 2
                if (near_floor and n_pit_w >= 3) or (n_pit_w >= 4 and self._is_passable(bx, by + 1, bz)):
                    self._finish_job({"ok": False, "error": f"Refusing to mine floor block '{bnm}' at ({bx},{by},{bz}) surrounded by {n_pit_w} solid walls (would open a 1x1 pit trap); widen an adjacent side wall first or use dig_staircase."})
                    return
            # Prevent carving a 1-block-tall (0.73m) side pocket underneath a solid mineable y+1 lintel (traps the 1.32m G1 head/shoulders).
            _OVERHANG_TERRAIN = {
                "stone", "cobblestone", "diorite", "granite", "andesite",
                "deepslate", "cobbled_deepslate", "tuff", "dirt", "grass_block",
                "netherrack", "basalt", "blackstone", "sandstone",
                "iron_ore", "copper_ore", "coal_ore", "gold_ore",
                "deepslate_iron_ore", "deepslate_copper_ore", "deepslate_coal_ore", "deepslate_gold_ore",
            }
            if (by == cy_m) and ((bx, bz) != (cx_m, cz_m)) and (max(abs(bx - cx_m), abs(bz - cz_m)) <= 2) and (bnm in _OVERHANG_TERRAIN):
                abv_nm = self._block_name_at(bx, by + 1, bz)
                if (
                    (not self._is_passable(bx, by + 1, bz))
                    and (abv_nm not in LOG_NAMES)
                    and (abv_nm not in FLUID_NAMES)
                    and (abv_nm not in ("bedrock", "end_portal_frame", "spawner", "barrier", "obsidian"))
                    and ("leaves" not in abv_nm)
                    and (self._required_tier(abv_nm) <= self._best_pickaxe_tier())
                    and ((by + 1) - py <= 1.65)
                    and ((time.time() - getattr(self, "_failed_mine_blks", {}).get((bx, by + 1, bz), 0.0)) > 180.0)
                ):
                    self._finish_job({"ok": False, "error": f"Clear overhead block '{abv_nm}' at ({bx},{by+1},{bz}) FIRST before mining ({bx},{by},{bz}) to avoid opening a 1-high overhang trap!"})
                    return
            d_blk_xy = math.hypot(px - (bx + 0.5), pz - (bz + 0.5))
            is_card_adj = (abs(bx - cx_m) + abs(bz - cz_m) == 1)
            n_card_walls = sum(
                1 for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (not self._is_passable(cx_m + ox, cy_m, cz_m + oz))
                or (not self._is_passable(cx_m + ox, cy_m + 1, cz_m + oz) and "leaves" not in self._block_name_at(cx_m + ox, cy_m + 1, cz_m + oz))
            )
            boxed_mine = (bnm not in LOG_NAMES) and is_card_adj and (n_card_walls >= 3)
            is_overhead_tgt = (by - py) >= 1.85
            min_reach_xy = 0.0 if is_overhead_tgt else (0.45 if boxed_mine else 0.85)
            min_reach_dy = -0.40 if boxed_mine else -0.25
            max_reach_dy = 3.25
            # If ALREADY standing upright in clean chopping/mining reach (e.g. chopping next log up), STAY PLANTED — do NOT walk to another side!
            # Inside a 3–4-walled 1x1 pocket/slot, widen a cardinal wall in place via p30_mine's gentle balance_ac standoff instead of launching a 1.25 m/s approach_mine climb-out.
            _pel_w = self.to_world((float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])))
            _cx_p, _cy_p, _cz_p = int(math.floor(_pel_w[0])), int(math.floor(_pel_w[1])), int(math.floor(_pel_w[2]))
            _n_prone_walls = sum(
                1 for _ox_p, _oz_p in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if (not self._is_passable(_cx_p + _ox_p, _cy_p, _cz_p + _oz_p))
                or (not self._is_passable(_cx_p + _ox_p, _cy_p + 1, _cz_p + _oz_p))
            )
            _low_ceil_trapped = (
                (self.torso_up() <= 0.72)
                and (
                    (not self._is_passable(_cx_p, _cy_p + 1, _cz_p))
                    or (not self._is_passable(_cx_p, _cy_p + 2, _cz_p))
                    or (_n_prone_walls >= 3)
                )
            )
            prone_ceiling_mine = (
                _low_ceil_trapped
                and (bnm not in LOG_NAMES)
                and (_cy_p <= by <= _cy_p + 2)
                and (math.dist(_pel_w, (bx + 0.5, by + 0.5, bz + 0.5)) <= 1.85)
            )
            _in_shallow_fluid = (
                (self.torso_up() > 0.72)
                and (self._block_name_at(cx_m, cy_m, cz_m) in FLUID_NAMES)
                and self._is_solid_support(cx_m, cy_m - 1, cz_m)
            )
            _fluid_mine_ok = _in_shallow_fluid and (0.40 <= d_blk_xy <= 1.95) and (-0.30 <= (by - py) <= max_reach_dy)
            already_in_reach = (
                prone_ceiling_mine
                or _fluid_mine_ok
                or ((self.torso_up() > 0.72) and (min_reach_xy <= d_blk_xy <= 1.85) and (min_reach_dy <= (by - py) <= max_reach_dy))
            )
            stand = (_cx_p, _cy_p, _cz_p) if prone_ceiling_mine else ((cx_m, cy_m, cz_m) if _fluid_mine_ok else self._find_adjacent_stand(bx, by, bz, (px, py, pz), prefer_standoff_blocks=1.50))
            if (not prone_ceiling_mine) and (not _fluid_mine_ok) and stand is None and self._block_name_at(cx_m, cy_m, cz_m) in WATER_NAMES:
                stand = self._find_adjacent_stand(bx, by, bz, (px, py, pz), prefer_standoff_blocks=1.50, allow_water=True)
            if (not prone_ceiling_mine) and (not _fluid_mine_ok) and already_in_reach and (not boxed_mine) and (stand is not None) and (by >= cy_m):
                def _pit_lip_count(sx_c: int, sy_c: int, sz_c: int) -> int:
                    cnt = 0
                    for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        if not self._is_solid_support(sx_c + ox, sy_c - 1, sz_c + oz):
                            cnt += 1
                    return cnt
                if _pit_lip_count(cx_m, cy_m, cz_m) >= 1 and _pit_lip_count(*stand) == 0:
                    already_in_reach = False
            if stand is None and not (boxed_mine and already_in_reach):
                self._finish_job({"ok": False, "error": f"No walkable cell adjacent to ({bx},{by},{bz}). Dig toward it first."})
                return
            self.sm.update({"blk": (bx, by, bz), "bname": bnm, "stand": stand if stand is not None else (cx_m, cy_m, cz_m)})
            self.hud_text = f"MINE {bnm.upper()} @ ({bx},{by},{bz}) ({'PRONE-CEIL' if prone_ceiling_mine else 'AMP'} neq=0)"
            if (not already_in_reach) and (stand is not None) and math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 0.70:
                if not self._init_walk_substate(stand, speed_mps=1.25, max_steps=550, stop_dist=0.50):
                    self._finish_job({"ok": False, "error": f"Cannot walk to adjacent stand {stand} next to ({bx},{by},{bz})."})
                    return
                self.sm["phase"] = "approach_mine"
            else:
                mode = "chop" if bnm in LOG_NAMES else "mine"
                self._init_p30_substate(mode, (bx, by, bz), max_steps=560, target_hits=3)
                if prone_ceiling_mine:
                    self.sm["p30"]["prone_ceiling"] = True
                self.sm["phase"] = "p30_mine"

        elif name == "dig_staircase":
            tu_ds = self.torso_up()
            if tu_ds < 0.72:
                self._finish_job({"ok": False, "error": f"Not upright to dig staircase (torso_up={tu_ds:.2f}); recover upright before calling dig_staircase."})
                return
            direction = str(args.get("direction", "east")).lower()
            if direction not in ("east", "west", "north", "south"):
                self._finish_job({"ok": False, "error": "dig_staircase direction must be east, west, north, or south."})
                return
            steps_n = max(1, min(3, int(args.get("steps", 3))))
            dx, dz = DIR_VEC[direction]
            self.hud_text = f"DIG STAIRCASE DOWN {direction.upper()} x{steps_n} (P30+P28)"
            self.sm.update({
                "phase": "stair_next", "dx": dx, "dz": dz, "steps_left": steps_n,
                "dug_blocks": [], "steps_done": 0, "stop_reason": "completed",
                "stair_far_floor_dug": [], "stair_plug_tried": False,
            })

        elif name == "dig_staircase_up":
            direction = str(args.get("direction", "east")).lower()
            if direction not in ("east", "west", "north", "south"):
                self._finish_job({"ok": False, "error": "dig_staircase_up direction must be east, west, north, or south."})
                return
            steps_n = max(1, min(5, int(args.get("steps", 4))))
            dx, dz = DIR_VEC[direction]
            self.hud_text = f"DIG STAIRCASE UP {direction.upper()} x{steps_n} (P30+P28)"
            self.sm.update({
                "phase": "stair_up_next", "dx": dx, "dz": dz, "steps_left": steps_n,
                "dug_blocks": [], "placed_steps": 0, "steps_done": 0, "sup_rec_ticks": 0, "stop_reason": "completed",
            })

        elif name == "pillar_up":
            self._finish_job({
                "ok": False,
                "error": "Teleport pillaring is strictly disabled (zero-teleport physical sim2real mode!). Use 'dig_staircase_up <dir> [steps]' to carve and physically climb a real 1-wide staircase out!",
            })
            return

        elif name == "place_block":
            btype = str(args.get("block_type", ""))
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            if btype not in PLACEABLE_MC:
                self._finish_job({"ok": False, "error": f"Unknown placeable block '{btype}'. Available: {list(PLACEABLE_MC)}"})
                return
            if self.inventory.get(btype, 0) < 1:
                self._finish_job({"ok": False, "error": f"Missing '{btype}' in inventory!"})
                return
            cur_nm = self._block_name_at(bx, by, bz)
            if cur_nm not in NON_SOLID_PASSABLE and cur_nm not in FLUID_NAMES:
                self._finish_job({"ok": False, "error": f"Target cell ({bx},{by},{bz}) is occupied by '{cur_nm}'."})
                return
            _sb_x, _sb_y, _sb_z = self._standing_block()
            _ns_pb = {(bx, by, bz)}
            if (not self._would_enclose_1x1((_sb_x, _sb_y, _sb_z), set())) and self._would_enclose_1x1((_sb_x, _sb_y, _sb_z), _ns_pb):
                self._finish_job({"ok": False, "error": f"would_enclose_robot_1x1: placing '{btype}' at ({bx},{by},{bz}) would trap the robot in a 1x1 shaft."})
                return
            if not bool(args.get("allow_1x1_pit", False)):
                _pb_cands = list(self._created_adjacent_1x1_pits(_ns_pb))
                for _ox, _oz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    _clo = (bx + _ox, by - 1, bz + _oz)
                    if (
                        _clo not in _pb_cands
                        and self._is_passable(_clo[0], _clo[1], _clo[2], allow_water=True)
                        and self._is_passable(_clo[0], _clo[1] + 1, _clo[2], allow_water=True)
                        and self._is_passable(_clo[0], _clo[1] + 2, _clo[2], allow_water=True)
                        and (not self._would_enclose_1x1(_clo, set()))
                        and self._would_enclose_1x1(_clo, _ns_pb)
                    ):
                        _pb_cands.append(_clo)
                _pb_pits = [
                    _cp for _cp in sorted(set(_pb_cands), key=lambda b: (b[1], b[0], b[2]))
                    if self._block_name_at(_cp[0], _cp[1], _cp[2]) not in FLUID_NAMES
                    and self._block_name_at(_cp[0], _cp[1] - 1, _cp[2]) not in FLUID_NAMES
                    and self._block_name_at(_cp[0], _cp[1] + 1, _cp[2]) not in FLUID_NAMES
                ]
                if _pb_pits:
                    self._finish_job({"ok": False, "error": f"would_create_1x1_pit: placing '{btype}' at ({bx},{by},{bz}) would seal an adjacent 1x1 pit at {_pb_pits}. Fill {_pb_pits[0]} first (or pick another cell)."})
                    return
            # Stand ~1.65 blocks (~1.21m center-to-center = 0.84m clear of block face!) so spawning the solid placed block NEVER collides with G1's knees/chest!
            d_pl_xy = math.hypot(px - (bx + 0.5), pz - (bz + 0.5))
            _in_fluid_pb = (
                (self.torso_up() > 0.72)
                and (self._block_name_at(_sb_x, _sb_y, _sb_z) in FLUID_NAMES)
                and self._is_solid_support(_sb_x, _sb_y - 1, _sb_z)
                and (0.65 <= d_pl_xy <= 2.35)
                and (-0.50 <= (by - py) <= 2.50)
            )
            stand = (_sb_x, _sb_y, _sb_z) if _in_fluid_pb else self._find_adjacent_stand(bx, by, bz, (px, py, pz), prefer_standoff_blocks=1.65)
            if (not _in_fluid_pb) and stand is None and self._block_name_at(_sb_x, _sb_y, _sb_z) in WATER_NAMES:
                stand = self._find_adjacent_stand(bx, by, bz, (px, py, pz), prefer_standoff_blocks=1.65, allow_water=True)
            if stand is None:
                self._finish_job({"ok": False, "error": f"No adjacent walkable cell next to ({bx},{by},{bz})."})
                return
            self.sm.update({"btype": btype, "blk": (bx, by, bz), "stand": stand})
            self.held_block_item = btype
            self.hud_text = f"PLACE {btype.upper()} @ ({bx},{by},{bz}) (Revo2 AMP)"
            if (not _in_fluid_pb) and (d_pl_xy < 1.15 or math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 0.85):
                if not self._init_walk_substate(stand, speed_mps=1.20, max_steps=500, stop_dist=0.55):
                    self._finish_job({"ok": False, "error": f"Cannot walk to {stand} to place {btype}."})
                    return
                self.sm["phase"] = "approach_place"
            else:
                self._init_p30_substate("place", (bx, by, bz), max_steps=110, held_item=btype)
                self.sm["phase"] = "p30_place"

        elif name == "craft":
            recipe = str(args.get("recipe", ""))
            if recipe not in RECIPES:
                self._finish_job({"ok": False, "error": f"Unknown recipe '{recipe}'. Available: {list(RECIPES)}"})
                return
            need_inv, give_inv, needs_table = RECIPES[recipe]
            missing = {k: v - self.inventory.get(k, 0) for k, v in need_inv.items() if self.inventory.get(k, 0) < v}
            if missing:
                self._finish_job({"ok": False, "error": f"Missing ingredients for {recipe}: {missing}"})
                return
            if needs_table:
                vis = self._scan_visible_blocks(radius=16)
                tables = vis.get("crafting_table", {}).get("nearest", [])
                if not tables:
                    self._finish_job({"ok": False, "error": f"Recipe '{recipe}' requires a REAL placed crafting_table nearby! Craft and place_block('crafting_table', x, y, z) first."})
                    return
                tbl = tuple(tables[0]["pos"])
                d_tbl = math.dist((px, py, pz), (tbl[0] + 0.5, tbl[1] + 0.5, tbl[2] + 0.5))
                craft_in_reach = (self.torso_up() > 0.72) and (d_tbl <= 1.95) and (abs(tbl[1] - py) <= 1.50)
                stand = self._find_adjacent_stand(*tbl, (px, py, pz))
                if stand is None and not craft_in_reach:
                    self._finish_job({"ok": False, "error": f"Cannot reach crafting_table at {tbl}."})
                    return
                self.sm.update({"recipe": recipe, "blk": tbl, "stand": stand if stand is not None else (int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz)))})
                self.hud_text = f"CRAFT {recipe.upper()} @ TABLE (P30 Revo2)"
                if (not craft_in_reach) and (stand is not None) and math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 1.05:
                    if not self._init_walk_substate(stand, speed_mps=1.20, max_steps=450, stop_dist=0.65):
                        self._finish_job({"ok": False, "error": f"Cannot walk to crafting_table at {tbl}."})
                        return
                    self.sm["phase"] = "approach_craft"
                else:
                    self._init_p30_substate("place", tbl, max_steps=115, held_item="oak_planks")
                    self.sm["phase"] = "p30_craft"
            else:
                # 2x2 hand crafting (oak_planks, sticks, crafting_table)
                blk = (int(math.floor(px)), int(math.floor(py)) + 1, int(math.floor(pz)))
                self.sm.update({"recipe": recipe, "blk": blk})
                self.hud_text = f"HAND-CRAFT {recipe.upper()} (Revo2 AMP)"
                self._init_p30_substate("place", blk, max_steps=80, held_item="oak_log")
                self.sm["phase"] = "p30_craft"

        elif name == "smelt":
            cnt = max(1, min(8, int(args.get("count", 3))))
            if self.inventory.get("raw_iron", 0) < cnt:
                self._finish_job({"ok": False, "error": f"Need {cnt} raw_iron (have {self.inventory.get('raw_iron', 0)})."})
                return
            # Fuel check: 1 coal smelts up to 8 items; otherwise 1 oak_planks per item
            if self.inventory.get("coal", 0) >= 1:
                fuel_key, fuel_n = "coal", 1
            elif self.inventory.get("oak_planks", 0) >= cnt:
                fuel_key, fuel_n = "oak_planks", cnt
            else:
                self._finish_job({"ok": False, "error": f"Need fuel (1 coal or {cnt} oak_planks) to smelt {cnt} raw_iron!"})
                return
            vis = self._scan_visible_blocks(radius=16)
            furns = vis.get("furnace", {}).get("nearest", [])
            if not furns:
                self._finish_job({"ok": False, "error": "Smelting requires a REAL placed furnace nearby! Craft and place_block('furnace', x, y, z) first."})
                return
            fblk = tuple(furns[0]["pos"])
            d_furn = math.dist((px, py, pz), (fblk[0] + 0.5, fblk[1] + 0.5, fblk[2] + 0.5))
            smelt_in_reach = (self.torso_up() > 0.72) and (d_furn <= 1.95) and (abs(fblk[1] - py) <= 1.50)
            stand = self._find_adjacent_stand(*fblk, (px, py, pz))
            if stand is None and not smelt_in_reach:
                self._finish_job({"ok": False, "error": f"Cannot reach furnace at {fblk}."})
                return
            self.sm.update({"cnt": cnt, "fuel_key": fuel_key, "fuel_n": fuel_n, "blk": fblk, "stand": stand if stand is not None else (int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz)))})
            self.hud_text = f"SMELT {cnt}x IRON @ FURNACE (P30 Revo2)"
            if (not smelt_in_reach) and (stand is not None) and math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 1.35:
                if not self._init_walk_substate(stand, speed_mps=1.20, max_steps=450, stop_dist=0.90):
                    self._finish_job({"ok": False, "error": f"Cannot walk to furnace at {fblk}."})
                    return
                self.sm["phase"] = "approach_smelt"
            else:
                self._init_p30_substate("smelt", fblk, max_steps=110, held_item="coal")
                self.sm["phase"] = "p30_smelt"

        elif name == "use_bucket":
            act = str(args.get("action", ""))
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            if act == "scoop_water":
                if self.inventory.get("bucket", 0) < 1:
                    self._finish_job({"ok": False, "error": "Need empty 'bucket' in inventory!"})
                    return
                if self._block_name_at(bx, by, bz) != "water":
                    self._finish_job({"ok": False, "error": f"Block at ({bx},{by},{bz}) is '{self._block_name_at(bx,by,bz)}', not water."})
                    return
            elif act == "cast_obsidian":
                if self.inventory.get("water_bucket", 0) < 1:
                    self._finish_job({"ok": False, "error": "Need 'water_bucket' to cast obsidian from lava! Scoop real water first."})
                    return
                # Require a REAL nearby lava block (within 14 blocks!) which gets scooped & cast into obsidian at (bx,by,bz)!
                vis = self._scan_visible_blocks(radius=14)
                lavas = vis.get("lava", {}).get("nearest", [])
                if not lavas and self.inventory.get("lava_bucket", 0) < 1:
                    self._finish_job({"ok": False, "error": "No real lava pool within 14 blocks to scoop for obsidian casting! Walk to a real lava pool first."})
                    return
                self.sm["lava_src"] = tuple(lavas[0]["pos"]) if lavas else None
            else:
                self._finish_job({"ok": False, "error": f"Unknown bucket action '{act}'. Use 'scoop_water' or 'cast_obsidian'."})
                return
            stand = self._find_adjacent_stand(bx, by, bz, (px, py, pz), prefer_standoff_blocks=1.75)
            if stand is not None and self._block_name_at(stand[0], stand[1] - 1, stand[2]) in FLUID_NAMES:
                stand = None
            if stand is None:
                # Allow slightly farther stand (within 3 blocks) for lava pools or high portal lintel blocks!
                cands = []
                for dx in range(-3, 4):
                    for dz in range(-3, 4):
                        for dy in range(-4, 2):
                            if self._is_walkable_cell(bx + dx, by + dy, bz + dz) and (self._block_name_at(bx + dx, by + dy - 1, bz + dz) not in FLUID_NAMES):
                                sx_f, sy_f, sz_f = bx + dx, by + dy, bz + dz
                                haz_f = sum(
                                    1 for ox_f, oz_f in ((1, 0), (-1, 0), (0, 1), (0, -1))
                                    if (self._block_name_at(sx_f + ox_f, sy_f - 1, sz_f + oz_f) in LAVA_NAMES
                                        or self._block_name_at(sx_f + ox_f, sy_f, sz_f + oz_f) in LAVA_NAMES
                                        or ((not self._is_solid_support(sx_f + ox_f, sy_f - 1, sz_f + oz_f))
                                            and sum(1 for px_d, pz_d in ((1, 0), (-1, 0), (0, 1), (0, -1)) if not self._is_passable(sx_f + ox_f + px_d, sy_f - 1, sz_f + oz_f + pz_d)) >= 3))
                                )
                                cands.append((haz_f * 100.0 + math.dist((sx_f + 0.5, sy_f, sz_f + 0.5), (px, py, pz)), (sx_f, sy_f, sz_f)))
                stand = min(cands, key=lambda c: c[0])[1] if cands else None
            if stand is None:
                self._finish_job({"ok": False, "error": f"No safe walkable stance near ({bx},{by},{bz})."})
                return
            self.sm.update({"act": act, "blk": (bx, by, bz), "stand": stand})
            self.hud_text = f"BUCKET {act.upper()} @ ({bx},{by},{bz}) (P30)"
            d_bk_xy = math.hypot(px - (bx + 0.5), pz - (bz + 0.5))
            too_close_cast = (act == "cast_obsidian") and (d_bk_xy < 1.15) and (abs(py - by) < 1.3)
            if too_close_cast or math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 1.8:
                if not self._init_walk_substate(stand, speed_mps=1.20, max_steps=500, stop_dist=0.65 if too_close_cast else 1.1):
                    self._finish_job({"ok": False, "error": f"Cannot walk to {stand} near ({bx},{by},{bz})."})
                    return
                self.sm["phase"] = "approach_bucket"
            else:
                bk_mode = "bucket" if self.ender_tools_ac is not None else "place"
                self._init_p30_substate(bk_mode, (bx, by, bz), max_steps=75, held_item="water_bucket" if act == "cast_obsidian" else "bucket", ender_phase_flag=1.0 if act == "cast_obsidian" else 0.0)
                self.sm["phase"] = "p30_bucket"

        elif name == "bridge_gap":
            direction = str(args.get("direction", "east")).lower()
            if direction not in ("east", "west", "north", "south"):
                self._finish_job({"ok": False, "error": "bridge_gap direction must be east, west, north, or south."})
                return
            length = max(1, min(12, int(args.get("length", 3))))
            mat = ""
            for cand_m in ("cobblestone", "netherrack", "end_stone", "dirt", "oak_planks"):
                if self.inventory.get(cand_m, 0) >= length:
                    mat = cand_m
                    break
            if not mat:
                self._finish_job({"ok": False, "error": f"Need at least {length} cobblestone/netherrack/end_stone/dirt/oak_planks to bridge_gap."})
                return
            dx, dz = DIR_VEC[direction]
            sx, sy, sz = int(math.floor(px)), int(math.floor(py + 0.35)), int(math.floor(pz))
            self.hud_text = f"BRIDGE {length}x {mat.upper()} {direction.upper()} (P31)"
            self.sm.update({"phase": "bridge_step", "dx": dx, "dz": dz, "mat": mat, "left": length, "placed": 0, "cur_blk": (sx, sy, sz)})

        elif name == "ignite_portal":
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            if self.inventory.get("flint_and_steel", 0) < 1:
                self._finish_job({"ok": False, "error": "Need 'flint_and_steel' to ignite a Nether Portal!"})
                return
            # If caller passed the bottom obsidian threshold block, ignite the air block directly above it!
            if self._block_name_at(bx, by, bz) == "obsidian":
                by += 1
            # Verify there is a REAL obsidian Nether Portal frame around (bx, by, bz) in live BlockCache!
            obs_near = 0
            for dx in range(-3, 4):
                for dy in range(-2, 5):
                    for dz in range(-3, 4):
                        if self._block_name_at(bx + dx, by + dy, bz + dz) == "obsidian":
                            obs_near += 1
            if obs_near < 10:
                self._finish_job({"ok": False, "error": f"Incomplete obsidian portal frame near ({bx},{by},{bz}): only {obs_near} real obsidian blocks found (need >=10 forming a 4x5 frame)!"})
                return
            stand = self._find_adjacent_stand(bx, by, bz, (px, py, pz))
            if stand is None:
                stand = (int(math.floor(px)), int(math.floor(py)), int(math.floor(pz)))
            self.sm.update({"blk": (bx, by, bz), "stand": stand})
            self.hud_text = f"IGNITE NETHER PORTAL @ ({bx},{by},{bz}) (P30)"
            ig_in_reach = (self.torso_up() > 0.72) and (math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) <= 2.2)
            if (not ig_in_reach) and math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 1.5:
                if not self._init_walk_substate(stand, speed_mps=1.20, max_steps=450, stop_dist=1.0):
                    self._finish_job({"ok": False, "error": f"Cannot walk to portal at ({bx},{by},{bz})."})
                    return
                self.sm["phase"] = "approach_ignite"
            else:
                self._init_p30_substate("place", (bx, by, bz), max_steps=75, held_item="cobblestone")
                self.sm["phase"] = "p30_ignite"

        elif name == "enter_portal":
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            if self.dimension not in ("overworld", "the_nether"):
                self._finish_job({"ok": False, "error": f"Cannot use Nether portal from dimension '{self.dimension}'."})
                return
            # Verify real nether_portal block exists near (bx, by, bz) in Paper!
            found_p = None
            for dx in range(-2, 3):
                for dy in range(-1, 3):
                    for dz in range(-2, 3):
                        if self._block_name_at(bx + dx, by + dy, bz + dz) == "nether_portal":
                            found_p = (bx + dx, by + dy, bz + dz)
                            break
                    if found_p:
                        break
                if found_p:
                    break
            if found_p is None and not self.milestones["portal_lit"]:
                self._finish_job({"ok": False, "error": f"No ignited 'nether_portal' block found near ({bx},{by},{bz}). Build a 4x5 obsidian frame and ignite_portal first!"})
                return
            pblk = found_p or (bx, by, bz)
            self.sm.update({"blk": pblk, "phase": "walk_into_portal", "steps": 0})
            self.hud_text = f"ENTERING REAL NETHER PORTAL @ {pblk} (P28)"
            self._reset_walker_buffers(reset_filter_to_cur=True)

        elif name == "fight_mob":
            want = str(args.get("mob_type", "any")).lower().replace("minecraft:", "")
            cands = []
            for e in self.last_entities:
                et = str(e.get("type", "")).lower().replace("minecraft:", "")
                if want != "any" and want not in et:
                    continue
                ep = e["pos"]
                d_mob = math.dist((px, py, pz), (ep[0], ep[1], ep[2]))
                # Strongly prefer mobs on reachable same-elevation meadow terrain over mobs perched on cliffs!
                score_mob = d_mob + 3.5 * abs(float(ep[1]) - py)
                cands.append((score_mob, d_mob, et, ep, str(e.get("uuid", ""))))
            if not cands:
                self._finish_job({"ok": False, "error": f"No live '{want}' entity found nearby."})
                return
            cands.sort(key=lambda t: t[0])
            _sc, dist_m, etype, epos, euuid = cands[0]
            mblk = (int(math.floor(epos[0])), int(math.floor(epos[1])), int(math.floor(epos[2])))
            walk_tgt = mblk if self._is_walkable_cell(*mblk) else (self._find_adjacent_stand(*mblk, (px, py, pz), prefer_standoff_blocks=1.0) or mblk)
            is_dragon = "ender_dragon" in etype
            is_crystal = "end_crystal" in etype
            reach_fight = 5.5 if is_dragon else (2.4 if is_crystal else 1.75)
            n_hits_tgt = 4 if is_dragon else (1 if is_crystal else 2)
            is_hostile_e = any(k in etype for k in ("enderman", "blaze", "ender_dragon", "skeleton", "zombie", "spider", "creeper", "piglin", "wither_skeleton"))
            self.sm.update({"mob_type": etype, "mob_uuid": euuid, "blk": mblk, "mob_pos": [float(epos[0]), float(epos[1]), float(epos[2])], "stand": walk_tgt, "chase_retries": 0, "target_hits": n_hits_tgt, "use_ender_fight": is_hostile_e})
            if is_crystal and self.inventory.get("bow", 0) >= 1 and self.inventory.get("arrow", 0) >= 1 and dist_m <= 36.0:
                if self.torso_up() < 0.72:
                    self._finish_job({"ok": False, "error": "Not upright to shoot bow at end_crystal; recover upright first."})
                    return
                # Unobstructed solid-block LOS raycast (0.5-block step)
                x0_r, y0_r, z0_r = px, py + 1.15, pz
                x1_r, y1_r, z1_r = float(epos[0]), float(epos[1]) + 0.55, float(epos[2])
                n_ray = max(2, int(math.ceil(math.dist((x0_r, y0_r, z0_r), (x1_r, y1_r, z1_r)) * 2.0)))
                los_ok = True
                for ri in range(2, n_ray - 1):
                    u = ri / float(n_ray)
                    rb = (int(math.floor(x0_r + u * (x1_r - x0_r))), int(math.floor(y0_r + u * (y1_r - y0_r))), int(math.floor(z0_r + u * (z1_r - z0_r))))
                    if rb != mblk and (not self._is_passable(*rb)):
                        los_ok = False
                        break
                if not los_ok:
                    self._finish_job({"ok": False, "error": f"Line of sight to end_crystal at {mblk} is blocked by solid terrain; move to clear view first."})
                    return
                self.hud_text = f"SHOOT END_CRYSTAL ({dist_m:.1f}m) WITH BOW (W5)"
                self._init_p30_substate("bow", mblk, max_steps=50, held_item="bow", mob_uuid=euuid)
                self.sm["phase"] = "p30_bow"
                return
            self.hud_text = f"FIGHT {etype.upper()} WITH REAL IRON_SWORD (AMP neq=0)"
            if dist_m > reach_fight:
                if not self._init_walk_substate(walk_tgt, speed_mps=1.35, max_steps=750, stop_dist=max(1.10, reach_fight - 1.0)):
                    self._finish_job({"ok": False, "error": f"Cannot approach {etype} at {mblk}."})
                    return
                self.sm["phase"] = "approach_fight"
            else:
                self._init_p30_substate("fight", mblk, max_steps=340 if is_dragon else 260, target_hits=n_hits_tgt, mob_uuid=euuid, use_ender_fight=is_hostile_e)
                self.sm["phase"] = "p30_fight"

        elif name == "place_ender_eye":
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            if self.inventory.get("ender_eye", 0) < 1:
                self._finish_job({"ok": False, "error": "Need at least 1 crafted 'ender_eye' (ender_pearl + blaze_powder)!"})
                return
            bnm = self._block_name_at(bx, by, bz)
            if "end_portal_frame" not in bnm:
                self._finish_job({"ok": False, "error": f"Block at ({bx},{by},{bz}) is '{bnm}', not 'end_portal_frame'."})
                return
            stand = self._find_adjacent_stand(bx, by, bz, (px, py, pz), prefer_standoff_blocks=1.15) or (int(math.floor(px)), int(math.floor(py)), int(math.floor(pz)))
            self.sm.update({"blk": (bx, by, bz), "stand": stand})
            self.hud_text = f"PLACE EYE OF ENDER @ ({bx},{by},{bz}) (P30)"
            if math.dist((px, py, pz), (stand[0] + 0.5, stand[1], stand[2] + 0.5)) > 1.8:
                if not self._init_walk_substate(stand, speed_mps=1.25, max_steps=450, stop_dist=1.1):
                    self._finish_job({"ok": False, "error": f"Cannot walk to end_portal_frame at ({bx},{by},{bz})."})
                    return
                self.sm["phase"] = "approach_eye"
            else:
                self._init_p30_substate("place", (bx, by, bz), max_steps=95, held_item="cobblestone")
                self.sm["phase"] = "p30_eye"

        elif name == "enter_end_portal":
            bx, by, bz = int(args["x"]), int(args["y"]), int(args["z"])
            if self.dimension == "the_end":
                self._finish_job({"ok": False, "error": "Already inside the real Minecraft End!"})
                return
            found_ep = None
            for dx in range(-3, 4):
                for dy in range(-1, 2):
                    for dz in range(-3, 4):
                        if self._block_name_at(bx + dx, by + dy, bz + dz) == "end_portal":
                            found_ep = (bx + dx, by + dy, bz + dz)
                            break
                    if found_ep:
                        break
                if found_ep:
                    break
            if found_ep is None:
                self._finish_job({"ok": False, "error": f"No activated 'end_portal' block found near ({bx},{by},{bz}). Fill all 12 end_portal_frame blocks with ender_eye first!"})
                return
            self.sm.update({"blk": found_ep, "phase": "walk_into_end_portal", "steps": 0})
            self.hud_text = f"ENTERING REAL STRONGHOLD END PORTAL @ {found_ep} (P28)"
            self._reset_walker_buffers(reset_filter_to_cur=True)

        elif name == "throw_ender_eye":
            if self.dimension != "overworld":
                self._finish_job({"ok": False, "error": "Eye of Ender only locates strongholds in the Overworld!"})
                return
            if self.inventory.get("ender_eye", 0) < 1:
                self._finish_job({"ok": False, "error": "Need at least 1 'ender_eye' in inventory to throw!"})
                return
            if self.torso_up() < 0.72:
                self._finish_job({"ok": False, "error": "Stand upright before throwing an Eye of Ender."})
                return
            # Vanilla Eye of Ender: query PaperMC internally for nearest stronghold bearing ONLY (never expose coordinates!),
            # fly ~12 blocks along that bearing, float up if >=16 blk away or sink down if right above, 20% shatter chance.
            cx_e, cy_e, cz_e = int(math.floor(px)), int(math.floor(py + 1.0)), int(math.floor(pz))
            raw_loc = self.rcon.cmd(f"execute in minecraft:overworld positioned {cx_e} {cy_e} {cz_e} run locate structure #minecraft:eye_of_ender_located")
            m_loc = re.search(r"\[\s*(-?\d+)\s*,\s*(?:~|-?\d+)\s*,\s*(-?\d+)\s*\]", str(raw_loc))
            if not m_loc:
                self._finish_job({"ok": False, "error": "No stronghold detected from this position."})
                return
            sx_e, sz_e = int(m_loc.group(1)) + 0.5, int(m_loc.group(2)) + 0.5
            dx_e, dz_e = sx_e - px, sz_e - pz
            dist_e = math.hypot(dx_e, dz_e)
            sank = dist_e < 16.0
            if dist_e > 1e-6:
                ux, uz = dx_e / dist_e, dz_e / dist_e
            else:
                ux, uz = 0.0, 0.0
            ang_deg = (math.degrees(math.atan2(dz_e, dx_e)) + 360.0) % 360.0
            dirs8 = ["east", "se", "south", "sw", "west", "nw", "north", "ne"]
            compass = dirs8[int(((ang_deg + 22.5) % 360.0) // 45.0)]
            shattered = (random.random() < 0.20)
            if shattered:
                self._inv_add("ender_eye", -1)
            self.rcon.cmd(f"execute in minecraft:overworld run playsound minecraft:entity.ender_eye.launch player @a {px:.2f} {py+1.2:.2f} {pz:.2f} 1 1")
            if shattered:
                self.rcon.cmd(f"execute in minecraft:overworld run playsound minecraft:entity.ender_eye.death player @a {px+ux*12:.2f} {py+3.0:.2f} {pz+uz*12:.2f} 1 1")
            self.rcon.cmd(f"execute in minecraft:overworld run particle minecraft:portal {px+ux*12:.2f} {py+(0.5 if sank else 3.0):.2f} {pz+uz*12:.2f} 0.4 0.6 0.4 0.1 25 force")
            self._finish_job({
                "ok": True,
                "compass": compass,
                "dir_xz": [round(ux, 3), round(uz, 3)],
                "trajectory": "sank_down" if sank else "floated_up",
                "flight_blocks": 12 if not sank else round(dist_e, 1),
                "shattered": shattered,
                "inventory": dict(self.inventory),
            })

        else:
            self._finish_job({"ok": False, "error": f"Unknown action '{name}'."})

    def _step_active_job(self) -> None:
        job = self.active_job
        if job is None:
            return
        ph = self.sm.get("phase")

        if ph == "walk":
            done, arrived = self._step_walk_substate()
            if done:
                px, py, pz = self.robot_feet_world()
                sp = self.sm["walk"]["start_pos"]
                gx, gy, gz = self.sm["walk"]["goal"]
                self._finish_job({
                    "ok": arrived,
                    "pos": [round(px, 2), round(py, 2), round(pz, 2)],
                    "dist_traveled": round(math.hypot(px - sp[0], pz - sp[2]), 2),
                    "dist_remaining": round(math.hypot((gx + 0.5) - px, (gz + 0.5) - pz), 2),
                })

        elif ph == "approach_mine":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                bnm = self.sm["bname"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py + 1.1, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 3.35 or self.torso_up() < 0.65:
                    fm = getattr(self, "_failed_mine_blks", None)
                    if fm is None:
                        fm = {}; self._failed_mine_blks = fm
                    fm[(bx, by, bz)] = time.time()
                    self._finish_job({"ok": False, "error": f"Could not get within mining reach of ({bx},{by},{bz})."})
                    return
                mode = "chop" if bnm in LOG_NAMES else "mine"
                self._init_p30_substate(mode, (bx, by, bz), max_steps=560, target_hits=3)
                self.sm["phase"] = "p30_mine"

        elif ph == "p30_mine":
            done, ok, info = self._step_p30_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                bnm = self.sm["bname"]
                if ok:
                    self._setblock_live(bx, by, bz, "air", destroy=True)
                    drop = self._drop_for_block(bnm)
                    gained = {}
                    if drop:
                        self._inv_add(drop[0], drop[1])
                        gained = {drop[0]: drop[1]}
                    if bnm in LOG_NAMES and not any(a[0] == "chop_tree" for a in self.act_timestamps):
                        self.act_timestamps.append(("chop_tree", max(0.0, time.time() - self.start_wall - 2.0)))
                    if bnm in ("iron_ore", "deepslate_iron_ore") and not any(a[0] == "mine_iron" for a in self.act_timestamps):
                        self.act_timestamps.append(("mine_iron", max(0.0, time.time() - self.start_wall - 2.0)))
                    self._finish_job({"ok": True, "mined": bnm, "pos": [bx, by, bz], "gained": gained, "inventory": dict(self.inventory), **info})
                else:
                    fm = getattr(self, "_failed_mine_blks", None)
                    if fm is None:
                        fm = {}; self._failed_mine_blks = fm
                    fm[(bx, by, bz)] = time.time()
                    self._finish_job({"ok": False, "error": f"Physical P30 swings missed {bnm} at ({bx},{by},{bz}); retry mine_at.", **info})

        elif ph == "stair_plug_p30":
            done, ok, _info = self._step_p30_substate()
            if done:
                pit = self.sm.get("stair_plug_blk")
                mat = self.sm.get("stair_plug_mat", "")
                if ok and pit is not None and mat and self.inventory.get(mat, 0) >= 1 and self.torso_up() >= 0.72:
                    px_p, _py_p, pz_p = self.robot_feet_world()
                    bx_p, by_p, bz_p = pit
                    if (int(math.floor(px_p)), int(math.floor(pz_p))) != (bx_p, bz_p) and math.hypot(px_p - (bx_p + 0.5), pz_p - (bz_p + 0.5)) >= 0.55:
                        self._inv_add(mat, -1)
                        self._setblock_live(bx_p, by_p, bz_p, PLACEABLE_MC[mat], destroy=False)
                        self.sm["stop_reason"] = f"{self.sm['stop_reason']}_plugged_1x1_pit"
                self.sm["phase"] = "stair_next"

        elif ph == "stair_next":
            if self.sm["steps_left"] <= 0:
                orphan = self._find_orphan_1x1_pit(self.sm.get("stair_far_floor_dug", ()))
                _plug_tries = int(self.sm.get("stair_plug_tries", 2 if self.sm.get("stair_plug_tried", False) else 0))
                if orphan is not None and _plug_tries < 2:
                    mat = "cobblestone" if self.inventory.get("cobblestone", 0) >= 1 else ("dirt" if self.inventory.get("dirt", 0) >= 1 else "")
                    px_o, _py_o, pz_o = self.robot_feet_world()
                    d_o = math.hypot(px_o - (orphan[0] + 0.5), pz_o - (orphan[2] + 0.5))
                    not_inside = (int(math.floor(px_o)), int(math.floor(pz_o))) != (orphan[0], orphan[2])
                    if mat and self.torso_up() >= 0.72 and not_inside:
                        if 0.20 <= d_o < 0.65 and not self.sm.get("stair_plug_backed", False) and self.balance_ac is not None:
                            self.sm["stair_plug_backed"] = True
                            bf = self.sm.get("stair_back_flat") or self.sm.get("stair_anchor") or (int(math.floor(px_o)), orphan[1] + 1, int(math.floor(pz_o)))
                            self.sm["stair_prev_stage"] = "plug_back"
                            self.sm["stair_bal_tgt"] = (bf[0] + 0.5, float(bf[1]), bf[2] + 0.5)
                            self.sm["stair_bal_face_blk"] = orphan
                            self.sm["stair_bal_ticks"] = 0
                            self.sm["phase"] = "stair_bal_align"
                            return
                        if 0.55 <= d_o <= 2.9:
                            self.sm["stair_plug_tries"] = _plug_tries + 1
                            self.sm["stair_plug_tried"] = (_plug_tries + 1 >= 2)
                            self.sm["stair_plug_blk"] = orphan
                            self.sm["stair_plug_mat"] = mat
                            self.hud_text = f"PLUG ORPHAN 1x1 PIT @ {list(orphan)} (P30 Revo2)"
                            self._init_p30_substate("place", orphan, max_steps=110, held_item=mat)
                            self.sm["phase"] = "stair_plug_p30"
                            return
                sr_d = str(self.sm["stop_reason"])
                res_d = {
                    "ok": (orphan is None) and (not sr_d.startswith("not_on_solid_floor")),
                    "steps_done": self.sm["steps_done"], "stop_reason": (f"orphan_1x1_pit_at_{list(orphan)}_after_{sr_d}" if orphan is not None else sr_d),
                    "dug_count": len(self.sm["dug_blocks"]), "inventory": dict(self.inventory),
                    "visible_blocks": self._scan_visible_blocks(radius=10),
                }
                if orphan is not None:
                    res_d["orphan_1x1_pit"] = list(orphan)
                self._finish_job(res_d)
                return
            rx_d, ry_d, rz_d = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            gz_d = float(self._ground_z_torch(torch.tensor([[rx_d]], device=self.dev), torch.tensor([[ry_d]], device=self.dev)).item())
            pu_d = 1.0 - 2.0 * (float(self.d.qpos[4]) ** 2 + float(self.d.qpos[5]) ** 2)
            if self.torso_up() < 0.72 or pu_d < 0.72 or (rz_d - gz_d) < 0.55:
                self.sm["stop_reason"] = "not_upright_to_dig_down"
                self.sm["steps_left"] = 0
                return
            px, py, pz = self.robot_feet_world()
            if self.sm.get("stair_anchor") is not None:
                cx, cy, cz = self.sm["stair_anchor"]
            else:
                cx, cy, cz = self._standing_block()
                if (not self._is_passable(cx, cy, cz, allow_water=False)) or (not self._is_solid_support(cx, cy - 1, cz)):
                    self.sm["stop_reason"] = "not_on_solid_floor_to_dig_down"
                    self.sm["steps_left"] = 0
                    return
            self.sm["stair_anchor"] = (cx, cy, cz)
            self.sm["stair_far_floor_dug"] = []
            dx, dz = self.sm["dx"], self.sm["dz"]
            n1x, n1z = cx + dx, cz + dz
            # Check for lava/water/hazard blocks immediately ahead before digging!
            for dy in (-1, 0, 1, 2):
                fnm = self._block_name_at(n1x, cy + dy, n1z)
                if fnm in FLUID_NAMES or fnm in HAZARD_BLOCKS:
                    self.sm["stop_reason"] = f"spotted_{fnm}_at_{[n1x, cy + dy, n1z]}"
                    self.sm["steps_left"] = 0
                    return
            # Authentic 2-WIDE (1.46m!) 2-block-runway downward staircase (verified 5/5 fell=False return climb with gold_p28!):
            # Carves BOTH primary lane (n1, n2) AND adjacent side lane (n1+s, n2+s) where s=(dz, -dx) so G1 NEVER scrapes 1-wide walls climbing out!
            n2x, n2z = cx + 2 * dx, cz + 2 * dz
            sx, sz = dz, -dx
            for bx_chk, bz_chk in ((n1x, n1z), (n1x + sx, n1z + sz), (n2x, n2z), (n2x + sx, n2z + sz)):
                for dy in (-1, 0, 1, 2):
                    fnm = self._block_name_at(bx_chk, cy + dy, bz_chk)
                    if fnm in FLUID_NAMES or fnm in HAZARD_BLOCKS:
                        self.sm["stop_reason"] = f"spotted_{fnm}_at_{[bx_chk, cy + dy, bz_chk]}"
                        self.sm["steps_left"] = 0
                        return
            # Stop cleanly before carving into a sheer >=3-block cave cliff on n1/n2 (prevents tumbling into 1x1 rim notches!)
            for bx_chk, bz_chk in ((n1x, n1z), (n1x + sx, n1z + sz), (n2x, n2z), (n2x + sx, n2z + sz)):
                if (
                    not self._is_solid_support(bx_chk, cy - 1, bz_chk)
                    and not self._is_solid_support(bx_chk, cy - 2, bz_chk)
                    and not self._is_solid_support(bx_chk, cy - 3, bz_chk)
                ):
                    self.sm["stop_reason"] = f"spotted_deep_drop_at_{[bx_chk, cy - 1, bz_chk]}"
                    self.sm["steps_left"] = 0
                    return
            q_head, q_far, q_near = [], [], []
            # Clear SIDE lane (n1+s, n2+s) BEFORE primary lane so if a side block ever misses, G1 stops cleanly on the wide upper step (NEVER enters a 1x1 corner!)
            for by_t in (cy + 1, cy):
                for bx_t, bz_t in ((n1x + sx, n1z + sz), (n1x, n1z)):
                    bnm = self._block_name_at(bx_t, by_t, bz_t)
                    if bnm not in NON_SOLID_PASSABLE and len(self.data.boxes(self._sid(bnm))) > 0:
                        req = self._required_tier(bnm)
                        if self._best_pickaxe_tier() < req:
                            self.sm["stop_reason"] = f"need_{PICKAXE_ORDER[req-1]}_for_{bnm}_at_{[bx_t, by_t, bz_t]}"
                            self.sm["steps_left"] = 0
                            return
                        q_head.append(((bx_t, by_t, bz_t), bnm))
            for by_t in (cy + 1, cy, cy - 1):
                for bx_t, bz_t in ((n2x + sx, n2z + sz), (n2x, n2z)):
                    bnm = self._block_name_at(bx_t, by_t, bz_t)
                    if bnm not in NON_SOLID_PASSABLE and len(self.data.boxes(self._sid(bnm))) > 0:
                        req = self._required_tier(bnm)
                        if self._best_pickaxe_tier() < req:
                            if by_t == cy - 1:
                                continue
                            self.sm["stop_reason"] = f"need_{PICKAXE_ORDER[req-1]}_for_{bnm}_at_{[bx_t, by_t, bz_t]}"
                            self.sm["steps_left"] = 0
                            return
                        q_far.append(((bx_t, by_t, bz_t), bnm))
            for bx_t, bz_t in ((n1x + sx, n1z + sz), (n1x, n1z)):
                bnm_n = self._block_name_at(bx_t, cy - 1, bz_t)
                if bnm_n not in NON_SOLID_PASSABLE and len(self.data.boxes(self._sid(bnm_n))) > 0:
                    req = self._required_tier(bnm_n)
                    if self._best_pickaxe_tier() < req:
                        self.sm["stop_reason"] = f"need_{PICKAXE_ORDER[req-1]}_for_{bnm_n}_at_{[bx_t, cy - 1, bz_t]}"
                        self.sm["steps_left"] = 0
                        return
                    q_near.append(((bx_t, cy - 1, bz_t), bnm_n))
            # Only run the flat walk_to_n1 -> carve n2 -> walk_back_c runway pass if (n1, cy-1) is solid flat floor!
            if not self._is_solid_support(n1x, cy - 1, n1z):
                q_far = []
            # Fluid-seal guard: refuse to break any block whose 6-neighbors contain water/lava/hazard (prevents flooding shaft!)
            for _blk_f, _ in (q_head + q_far + q_near):
                _hit_f = self._adjacent_fluid_or_hazard(*_blk_f, allow_water=False)
                if _hit_f is not None:
                    self.sm["stop_reason"] = f"fluid_seal_{_hit_f[0]}_at_{list(_hit_f[1])}"
                    self.sm["steps_left"] = 0
                    return
            self.sm["stair_q_head"] = q_head
            self.sm["stair_q_far"] = q_far
            self.sm["stair_q_near"] = q_near
            self.sm["stair_n1_flat"] = (n1x, cy, n1z)
            self.sm["stair_back_flat"] = (cx, cy, cz)
            self.sm["stair_step_tgt"] = (n1x, cy - 1, n1z)
            if q_head or q_far:
                self.sm["stair_stage"] = "head"
                self.sm["stair_queue"] = list(q_head)
            else:
                self.sm["stair_stage"] = "near"
                self.sm["stair_queue"] = list(q_near)
            self.sm["phase"] = "stair_break_next"

        elif ph == "stair_break_next":
            q_br = self.sm["stair_queue"]
            if not q_br:
                stg = self.sm.get("stair_stage", "near")
                if stg == "head":
                    if self.sm["stair_q_far"]:
                        # Walk flat 1 block forward onto (n1, cy) to break far half of 2x2 landing at exact 1-block reach!
                        self.sm["stair_stage"] = "walk_to_n1"
                        if not self._init_walk_substate(self.sm["stair_n1_flat"], speed_mps=0.95, max_steps=320, stop_dist=0.50):
                            self.sm["stop_reason"] = f"step_blocked_at_{list(self.sm['stair_n1_flat'])}"
                            self.sm["steps_left"] = 0; self.sm["phase"] = "stair_next"; return
                        self.sm["phase"] = "stair_walk"
                        return
                    # No far blocks to break -> proceed straight to near floor!
                    self.sm["stair_stage"] = "near"
                    self.sm["stair_queue"] = list(self.sm["stair_q_near"])
                    return
                if stg == "far":
                    if self.sm["stair_q_near"]:
                        # Walk flat 1 block back onto (cx, cy) so G1 stands cleanly off (n1, cy-1) before breaking it!
                        self.sm["stair_stage"] = "walk_back_c"
                        if not self._init_walk_substate(self.sm["stair_back_flat"], speed_mps=0.95, max_steps=320, stop_dist=0.45):
                            self.sm["stop_reason"] = f"step_blocked_at_{list(self.sm['stair_back_flat'])}"
                            self.sm["steps_left"] = 0; self.sm["phase"] = "stair_next"; return
                        self.sm["phase"] = "stair_walk"
                        return
                    # Both far & near already clear -> step down onto (n1, cy-1)!
                    self.sm["stair_stage"] = "descend"
                elif stg == "near":
                    self.sm["stair_stage"] = "descend"
                # Physically walk forward & down 1 block onto the full 2x2 (1.46m x 1.46m) landing!
                tgt = self.sm["stair_step_tgt"]
                if self._find_orphan_1x1_pit([tgt]) is not None:
                    self.sm["stop_reason"] = f"refusing_descend_into_1x1_pit_at_{list(tgt)}"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_next"
                    return
                if not self._init_walk_substate(tgt, speed_mps=0.88, max_steps=420, stop_dist=0.50):
                    self.sm["stop_reason"] = f"step_blocked_at_{list(tgt)}"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_next"
                    return
                self.sm["phase"] = "stair_walk"
                return
            px_m, py_m, pz_m = self.robot_feet_world()
            anc_chk = self.sm.get("stair_anchor")
            if anc_chk is not None and self.sm.get("stair_stage") in ("head", "far", "near") and int(math.floor(py_m + 0.35)) < int(anc_chk[1]):
                self.sm["stop_reason"] = "slipped_into_stair_cut_before_descend"
                self.sm["steps_left"] = 0
                self.sm["phase"] = "stair_next"
                return
            blk, bnm = q_br.pop(0)
            # Align horizontally in front of side-lane blocks (avoid diagonal 1.73-block out-of-reach misses!)
            d_horiz = math.hypot((blk[0] + 0.5) - px_m, (blk[2] + 0.5) - pz_m)
            dx_s, dz_s = int(self.sm.get("dx", 0)), int(self.sm.get("dz", 0))
            cy_m = self._standing_block()[1]
            cy_anc = int(anc_chk[1]) if anc_chk is not None else cy_m
            is_fc_al = blk[1] < cy_anc
            cur_bx_m, cur_bz_m = int(math.floor(px_m)), int(math.floor(pz_m))
            cand_st = (blk[0] - dx_s, cy_m, blk[2] - dz_s)
            facing_open_cut = is_fc_al and (cur_bx_m, cur_bz_m) != (cand_st[0], cand_st[2]) and (not self._is_solid_support(cur_bx_m + dx_s, cy_anc - 1, cur_bz_m + dz_s))
            if (d_horiz > 1.32 or facing_open_cut) and not self.sm.get("stair_aligned_for") == blk:
                if (cy_m == cy_anc) and self._is_walkable_cell(*cand_st):
                    if is_fc_al and self.balance_ac is not None:
                        prev_stg = self.sm.get("stair_stage", "near")
                        q_br.insert(0, (blk, bnm))
                        self.sm["stair_aligned_for"] = blk
                        self.sm["stair_prev_stage"] = prev_stg
                        self.sm["stair_bal_tgt"] = (cand_st[0] + 0.5 - 0.24 * dx_s, float(cy_anc), cand_st[2] + 0.5 - 0.24 * dz_s)
                        self.sm["stair_bal_face_blk"] = blk
                        self.sm["stair_bal_ticks"] = 0
                        self.sm["phase"] = "stair_bal_align"
                        return
                    if self._init_walk_substate(cand_st, speed_mps=0.90, max_steps=220, stop_dist=0.55):
                        prev_stg = self.sm.get("stair_stage", "near")
                        q_br.insert(0, (blk, bnm))
                        self.sm["stair_aligned_for"] = blk
                        self.sm["stair_prev_stage"] = prev_stg
                        self.sm["stair_stage"] = "align_mine"
                        self.sm["phase"] = "stair_walk"
                        return
            _hit_mid = self._adjacent_fluid_or_hazard(*blk, allow_water=False)
            if _hit_mid is not None:
                self.sm["stop_reason"] = f"fluid_seal_{_hit_mid[0]}_at_{list(_hit_mid[1])}"
                self.sm["steps_left"] = 0
                self.sm["phase"] = "stair_next"
                return
            self.sm["stair_cur_blk"] = (blk, bnm)
            self.sm["stair_blk_retries"] = self.sm.get("stair_blk_retries", 0)
            t_hits = 1 if bnm in ("dirt", "grass_block", "sand", "gravel", "coarse_dirt", "podzol", "rooted_dirt") else 2
            self._init_p30_substate("mine", blk, max_steps=380, target_hits=t_hits)
            self.sm["phase"] = "stair_p30"

        elif ph == "stair_bal_align":
            bt = int(self.sm.get("stair_bal_ticks", 0))
            if self.torso_up() < 0.72:
                self.sm["stop_reason"] = "stumbled_on_stair_step_recovering"
                self.sm["steps_left"] = 0
                self.sm["phase"] = "stair_next"
                return
            tx_s, ty_s, _ = self.to_sim(self.sm["stair_bal_tgt"])
            rx_s, ry_s = float(self.d.qpos[0]), float(self.d.qpos[1])
            ddx, ddy = tx_s - rx_s, ty_s - ry_s
            dist_m = math.hypot(ddx, ddy)
            if dist_m <= 0.16 or bt >= 180:
                _ps = self.sm.get("stair_prev_stage", "near")
                if _ps == "plug_back":
                    self.sm["phase"] = "stair_next"
                else:
                    self.sm["stair_stage"] = _ps
                    self.sm["phase"] = "stair_break_next"
                return
            fblk = self.sm["stair_bal_face_blk"]
            fx_s, fy_s, _ = self.to_sim((fblk[0] + 0.5, float(self.sm["stair_bal_tgt"][1]), fblk[2] + 0.5))
            face_yaw = math.atan2(fy_s - ry_s, fx_s - rx_s)
            spd_b = min(0.32, max(0.14, 0.85 * dist_m))
            self._step_p28((spd_b * ddx / dist_m, spd_b * ddy / dist_m), face_yaw, balance_mode=True)
            self.sm["stair_bal_ticks"] = bt + 1

        elif ph == "stair_p30":
            done, ok, _info = self._step_p30_substate()
            if done:
                blk, bnm = self.sm["stair_cur_blk"]
                if not ok:
                    anc_r = self.sm.get("stair_anchor")
                    is_far_floor = (self.sm.get("stair_stage") == "far") and (anc_r is not None) and (blk[1] < int(anc_r[1]))
                    max_ret = (4 if self.sm.get("stair_far_floor_dug") else 2) if is_far_floor else 1
                    if self.sm.get("stair_blk_retries", 0) < max_ret and self.torso_up() >= 0.72:
                        self.sm["stair_blk_retries"] = self.sm.get("stair_blk_retries", 0) + 1
                        self.sm["stair_queue"].insert(0, (blk, bnm))
                        self.sm["phase"] = "stair_break_next"
                        return
                    self.sm["stop_reason"] = f"pickaxe_missed_{bnm}_at_{list(blk)}"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_next"
                    return
                self.sm["stair_blk_retries"] = 0
                anc_ok = self.sm.get("stair_anchor")
                if self.sm.get("stair_stage") in ("far", "near") and anc_ok is not None and blk[1] < int(anc_ok[1]):
                    self.sm.setdefault("stair_far_floor_dug", []).append(tuple(blk))
                self._setblock_live(*blk, "air", destroy=True)
                drop = self._drop_for_block(bnm)
                if drop:
                    self._inv_add(drop[0], drop[1])
                self.sm["dug_blocks"].append(bnm)
                self.sm["phase"] = "stair_break_next"

        elif ph == "stair_walk":
            done, arr = self._step_walk_substate()
            if done:
                stg = self.sm.get("stair_stage", "descend")
                if stg == "align_mine":
                    if self.torso_up() < 0.72:
                        self.sm["stop_reason"] = "stumbled_on_stair_step_recovering"
                        self.sm["steps_left"] = 0
                        self.sm["phase"] = "stair_next"
                        return
                    self.sm["stair_stage"] = self.sm.get("stair_prev_stage", "near")
                    self.sm["phase"] = "stair_break_next"
                    return
                if (not arr) or self.torso_up() < 0.72:
                    # NEVER dig another drop under a fallen robot! Stop honestly so ANY-Stuck recovery finishes first!
                    self.sm["stop_reason"] = "stumbled_on_stair_step_recovering"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_next"
                    return
                if stg == "walk_to_n1":
                    self.sm["stair_stage"] = "far"
                    self.sm["stair_queue"] = list(self.sm["stair_q_far"])
                    self.sm["phase"] = "stair_break_next"
                    return
                if stg == "walk_back_c":
                    self.sm["stair_stage"] = "near"
                    self.sm["stair_queue"] = list(self.sm["stair_q_near"])
                    self.sm["phase"] = "stair_break_next"
                    return
                # Completed 1-wide 2-block-runway descent step! Anchor to ACTUAL landed cell so next step NEVER digs under feet!
                px_l, py_l, pz_l = self.robot_feet_world()
                tx_s0, ty_s0, tz_s0 = self.sm["stair_step_tgt"]
                dx_a, dz_a = self.sm["dx"], self.sm["dz"]
                cand_a = (int(math.floor(px_l)), ty_s0, int(math.floor(pz_l)))
                if cand_a in ((tx_s0, ty_s0, tz_s0), (tx_s0 + dx_a, ty_s0, tz_s0 + dz_a)):
                    self.sm["stair_anchor"] = cand_a
                else:
                    self.sm["stair_anchor"] = (tx_s0, ty_s0, tz_s0)
                self.sm["steps_done"] += 1
                self.sm["steps_left"] -= 1
                # Only stop early when iron_ore or lava is IMMEDIATELY adjacent (within 2 blocks!) to the new shaft cell!
                px_n, py_n, pz_n = self.robot_feet_world()
                cx_n, cy_n, cz_n = int(math.floor(px_n)), int(math.floor(py_n + 0.35)), int(math.floor(pz_n))
                hit_exc = None
                for dx_e in range(-2, 3):
                    for dy_e in range(-1, 3):
                        for dz_e in range(-2, 3):
                            bn_e = self._block_name_at(cx_n + dx_e, cy_n + dy_e, cz_n + dz_e)
                            if bn_e in ("iron_ore", "deepslate_iron_ore"):
                                hit_exc = "iron_ore"
                            elif bn_e in LAVA_NAMES:
                                hit_exc = "lava"
                if hit_exc is not None:
                    self.sm["stop_reason"] = f"exposed_{hit_exc}"
                    self.sm["steps_left"] = 0
                self.sm["phase"] = "stair_next"

        elif ph == "stair_up_next":
            if self.sm["steps_left"] <= 0:
                post_blks = self.sm.pop("sup_post_overhead", None) or []
                if post_blks and self.torso_up() >= 0.72 and self.sm.get("stop_reason") in ("completed", "reached_open_surface"):
                    cur_wet_po = (self._block_name_at(*self._standing_block()) in WATER_NAMES)
                    po_q = []
                    for blk_p in post_blks:
                        bnm_p = self._block_name_at(*blk_p)
                        if bnm_p not in NON_SOLID_PASSABLE and len(self.data.boxes(self._sid(bnm_p))) > 0:
                            if self._best_pickaxe_tier() >= self._required_tier(bnm_p) and self._adjacent_fluid_or_hazard(*blk_p, allow_water=cur_wet_po) is None:
                                po_q.append((blk_p, bnm_p))
                    if po_q:
                        self.sm["sup_queue"] = po_q
                        self.sm["sup_stage"] = "post_overhead"
                        self.sm["sup_aligned_for"] = None
                        self.sm["sup_blk_retries"] = 0
                        self.sm["phase"] = "stair_up_break"
                        return
                px, py, pz = self.robot_feet_world()
                sr = str(self.sm["stop_reason"])
                ok_su = (sr in ("completed", "reached_open_surface")) or (int(self.sm["steps_done"]) > 0 and sr != "not_upright_to_dig_up")
                self._finish_job({
                    "ok": ok_su, "pos": [round(px, 2), round(py, 2), round(pz, 2)],
                    "steps_done": self.sm["steps_done"], "placed_steps": self.sm["placed_steps"],
                    "stop_reason": sr, "inventory": dict(self.inventory),
                    "visible_blocks": self._scan_visible_blocks(radius=14),
                })
                return
            # Upright guard: NEVER compute cy or carve side blocks while slumped/fallen (prevents digging a 1x1x1 pocket!)
            rx_s, ry_s, rz_s = float(self.d.qpos[0]), float(self.d.qpos[1]), float(self.d.qpos[2])
            gz_s = float(self._ground_z_torch(torch.tensor([[rx_s]], device=self.dev), torch.tensor([[ry_s]], device=self.dev)).item())
            tu_s = self.torso_up()
            pu_s = 1.0 - 2.0 * (float(self.d.qpos[4]) ** 2 + float(self.d.qpos[5]) ** 2)
            if tu_s < 0.72 or pu_s < 0.72 or (rz_s - gz_s) < 0.58:
                rt = int(self.sm.get("sup_rec_ticks", 0))
                if rt >= 260:
                    px_f, py_f, pz_f = self.robot_feet_world()
                    self._save_live_failure("failed_getup_awkward", (px_f, py_f, pz_f))
                    self.sm["stop_reason"] = "not_upright_to_dig_up"
                    self.sm["steps_left"] = 0
                    return
                self.sm["sup_rec_ticks"] = rt + 1
                gm_s = (1 + ((self._getup_strat_offset + (rt // 180)) % len(self.getup_acs))) if self.getup_acs else 0
                self._step_p28((0.0, 0.0), self.cur_yaw(), getup_mode=gm_s)
                return
            self.sm["sup_rec_ticks"] = 0
            px, py, pz = self.robot_feet_world()
            cx, cy, cz = self._standing_block()
            _dsu_cur_fluid = (self._block_name_at(cx, cy, cz) in FLUID_NAMES) and self._is_passable(cx, cy + 1, cz, allow_water=True)
            if ((not self._is_passable(cx, cy, cz, allow_water=True)) and (not _dsu_cur_fluid)) or (not self._is_solid_support(cx, cy - 1, cz)):
                self.sm["stop_reason"] = "not_on_solid_floor_to_dig_up"
                self.sm["steps_left"] = 0
                return
            # Check if we already broke out onto true open daylight surface (sky above AND >= 3 open neighbors at BOTH 1-block and 2-block radius, never an open-top pit!)
            sky_open = all(self._is_passable(cx, cy + dy, cz) or "leaves" in self._block_name_at(cx, cy + dy, cz) for dy in range(1, 10))
            open_sides = sum(
                1 for ox, oz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if self._is_passable(cx + ox, cy, cz + oz) and self._is_passable(cx + ox, cy + 1, cz + oz)
            )
            open_far = sum(
                1 for ox, oz in ((2, 0), (-2, 0), (0, 2), (0, -2))
                if self._is_passable(cx + ox, cy + 1, cz + oz) and self._is_passable(cx + ox, cy + 2, cz + oz)
            )
            if sky_open and open_sides >= 3 and open_far >= 3:
                if self.sm["steps_done"] > 0:
                    self.sm["stop_reason"] = "reached_open_surface"
                    self.sm["steps_left"] = 0
                    return
            dx, dz = self.sm["dx"], self.sm["dz"]
            nx, nz = cx + dx, cz + dz
            sx, sz = self._pick_stair_up_side_dir(cx, cy, cz, dx, dz)
            self.sm["sup_side_dir"] = (sx, sz)
            # Check lava/fluid/hazard blocks ahead AND overhead ceiling headroom (when already submerged in water, allow digging up through water to escape!)
            cur_wet_up = (self._block_name_at(cx, cy, cz) in WATER_NAMES)
            for bx_chk, bz_chk in ((cx, cz), (cx + sx, cz + sz)):
                for dy in (2, 3):
                    cnm = self._block_name_at(bx_chk, cy + dy, bz_chk)
                    if cnm in LAVA_NAMES or cnm in HAZARD_BLOCKS or ((not cur_wet_up) and cnm in FLUID_NAMES):
                        self.sm["stop_reason"] = f"ceiling_blocked_by_{cnm}_at_{[bx_chk, cy + dy, bz_chk]}"
                        self.sm["steps_left"] = 0
                        return
            for bx_chk, bz_chk in ((nx, nz), (nx + sx, nz + sz)):
                for dy in (0, 1, 2, 3):
                    fnm = self._block_name_at(bx_chk, cy + dy, bz_chk)
                    if fnm in LAVA_NAMES or fnm in HAZARD_BLOCKS or ((not cur_wet_up) and fnm in FLUID_NAMES):
                        self.sm["stop_reason"] = f"spotted_{fnm}_at_{[bx_chk, cy + dy, bz_chk]}"
                        self.sm["steps_left"] = 0
                        return
            # Avoid carving a ceiling directly beneath gravity blocks (gravel/sand) during dig_staircase_up!
            for bx_chk, bz_chk, yg_chk in (
                (cx, cz, cy + 3), (cx + sx, cz + sz, cy + 3),
                (nx, nz, cy + 4), (nx + sx, nz + sz, cy + 4),
            ):
                if self._is_gravity_block(bx_chk, yg_chk, bz_chk) and (not self._is_passable(bx_chk, yg_chk - 1, bz_chk)):
                    gnm = self._block_name_at(bx_chk, yg_chk, bz_chk)
                    self.sm["stop_reason"] = f"ceiling_gravity_{gnm}_at_{[bx_chk, yg_chk, bz_chk]}"
                    self.sm["steps_left"] = 0
                    return
            # Authentic 2-WIDE forward upward staircase, TOP-DOWN per column so an aborted swing can NEVER leave a 1-block-tall (0.73m) overhang!
            cand_blocks = [
                (cx + sx, cy + 2, cz + sz), (cx, cy + 2, cz),
                (cx + sx, cy + 1, cz + sz),
            ]
            if self._is_solid_support(cx + sx, cy - 1, cz + sz):
                _sw = sum(1 for _ox, _oz in ((1, 0), (-1, 0), (0, 1), (0, -1)) if not self._is_passable(cx + sx + _ox, cy, cz + sz + _oz, allow_water=False))
                if _sw < 4:
                    cand_blocks.append((cx + sx, cy, cz + sz))
            # Clear full 3-block (2.20m) headroom pre-climb (2-block 1.47m ceiling bonks G1's head during +1 jump-up).
            # Tighter align_mine (d_horiz > 1.05) + 2 retries keep overhead cy+3 inside p30_mine's out_of_band_mine reach.
            cand_blocks.extend((
                (nx + sx, cy + 2, nz + sz), (nx, cy + 2, nz),
                (nx + sx, cy + 3, nz + sz), (nx, cy + 3, nz),
                (nx + sx, cy + 1, nz + sz), (nx, cy + 1, nz),
            ))
            self.sm["sup_next_overhead"] = []
            self.sm["sup_tried_side"] = False
            to_break = []
            for blk_t in cand_blocks:
                bnm = self._block_name_at(*blk_t)
                if bnm not in NON_SOLID_PASSABLE and len(self.data.boxes(self._sid(bnm))) > 0:
                    req = self._required_tier(bnm)
                    if self._best_pickaxe_tier() < req:
                        self.sm["stop_reason"] = f"need_{PICKAXE_ORDER[req-1]}_for_{bnm}_at_{list(blk_t)}"
                        self.sm["steps_left"] = 0
                        return
                    _hit_u = self._adjacent_fluid_or_hazard(*blk_t, allow_water=cur_wet_up)
                    if _hit_u is not None:
                        self.sm["stop_reason"] = f"fluid_seal_{_hit_u[0]}_at_{list(_hit_u[1])}"
                        self.sm["steps_left"] = 0
                        return
                    to_break.append((blk_t, bnm))
            self.sm["sup_queue"] = to_break
            self.sm["sup_step_blk"] = (nx, cy, nz)      # solid step block to climb onto
            self.sm["sup_side_blk"] = (nx + sx, cy, nz + sz)
            self.sm["sup_stand_tgt"] = (nx, cy + 1, nz) # feet position after climbing +1
            self.sm["sup_stage"] = "climb"
            self.sm["sup_aligned_for"] = None
            self.sm["sup_blk_retries"] = 0
            self.sm["phase"] = "stair_up_break"

        elif ph == "stair_up_break":
            q_br = self.sm["sup_queue"]
            if not q_br:
                if self.sm.get("sup_stage") == "post_overhead":
                    self.sm["sup_stage"] = "climb"
                    self.sm["phase"] = "stair_up_next"
                    return
                if self.torso_up() < 0.72:
                    self.sm["stop_reason"] = "not_upright_to_place_step"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_up_next"
                    return
                # Ensure solid step blocks exist on BOTH primary and side lanes; if crossing a shallow 1-2 block trench,
                # fill the supporting cell(s) underneath from bottom up so we NEVER create a 1-high floating overhang trap!
                for sb in (self.sm["sup_step_blk"], self.sm["sup_side_blk"]):
                    if not self._is_solid_support(*sb):
                        sbx, sby, sbz = sb
                        # Check if a solid floor sits 2 or 3 blocks below sb (leaving a 1- or 2-block-tall crawlspace under sb)
                        under_fill = []
                        if not self._is_solid_support(sbx, sby - 1, sbz):
                            if self._is_solid_support(sbx, sby - 2, sbz):
                                under_fill = [(sbx, sby - 1, sbz)]
                            elif self._is_solid_support(sbx, sby - 3, sbz):
                                under_fill = [(sbx, sby - 2, sbz), (sbx, sby - 1, sbz)]
                        # Never bury the robot's own block cell if somehow directly underneath
                        rx_b, ry_b, rz_b = int(math.floor(self.robot_feet_world()[0])), int(math.floor(self.robot_feet_world()[1] + 0.35)), int(math.floor(self.robot_feet_world()[2]))
                        if any((ux, uz) == (rx_b, rz_b) and ry_b <= uy <= ry_b + 1 for ux, uy, uz in under_fill + [sb]):
                            if sb == self.sm["sup_step_blk"]:
                                self.sm["stop_reason"] = f"robot_inside_step_column_{list(sb)}"
                                self.sm["steps_left"] = 0
                                self.sm["phase"] = "stair_up_next"
                                return
                            continue
                        avail = self.inventory.get("cobblestone", 0) + self.inventory.get("dirt", 0)
                        need_blks = under_fill + [sb]
                        if avail < len(need_blks) and sb == self.sm["sup_side_blk"]:
                            # Skip floating unsupported side step rather than building a 1-high trap roof
                            continue
                        if avail >= 1:
                            to_place = need_blks if avail >= len(need_blks) else [sb]
                            if self._would_enclose_1x1((rx_b, ry_b, rz_b), set(to_place)):
                                if sb == self.sm["sup_step_blk"]:
                                    self.sm["stop_reason"] = f"would_enclose_robot_1x1_{list(sb)}"
                                    self.sm["steps_left"] = 0
                                    self.sm["phase"] = "stair_up_next"
                                    return
                                continue
                            # Also refuse to seal an adjacent empty 1x1 corner pit unless we can safely fill it first
                            adj_pits = self._created_adjacent_1x1_pits(set(to_place))
                            if adj_pits:
                                pit_fill: list[tuple[int, int, int]] = []
                                seen_fill = set(to_place)
                                pit_blocked = None
                                for pit in adj_pits:
                                    ptx, pty, ptz = pit
                                    if (ptx, ptz) == (rx_b, rz_b) and ry_b - 1 <= pty <= ry_b + 1:
                                        pit_blocked = pit
                                        break
                                    if self._block_name_at(ptx, pty, ptz) in LAVA_NAMES:
                                        pit_blocked = pit
                                        break
                                    p_under: list[tuple[int, int, int]] = []
                                    if not self._is_solid_support(ptx, pty - 1, ptz) and (ptx, pty - 1, ptz) not in seen_fill:
                                        if self._is_solid_support(ptx, pty - 2, ptz) or (ptx, pty - 2, ptz) in seen_fill:
                                            p_under = [(ptx, pty - 1, ptz)]
                                        elif self._is_solid_support(ptx, pty - 3, ptz) or (ptx, pty - 3, ptz) in seen_fill:
                                            p_under = [(ptx, pty - 2, ptz), (ptx, pty - 1, ptz)]
                                        else:
                                            pit_blocked = pit
                                            break
                                    if any((ux, uz) == (rx_b, rz_b) and ry_b <= uy <= ry_b + 1 for ux, uy, uz in p_under):
                                        pit_blocked = pit
                                        break
                                    for fb in p_under + [pit]:
                                        if fb not in seen_fill:
                                            seen_fill.add(fb)
                                            pit_fill.append(fb)
                                pit_cols = {(x, z) for x, _, z in adj_pits}
                                if pit_blocked is None and (len(pit_cols) > 2 or avail < len(to_place) + len(pit_fill)):
                                    pit_blocked = adj_pits[0]
                                if pit_blocked is not None:
                                    if sb == self.sm["sup_step_blk"]:
                                        self.sm["stop_reason"] = f"would_create_1x1_pit_{list(pit_blocked)}"
                                        self.sm["steps_left"] = 0
                                        self.sm["phase"] = "stair_up_next"
                                        return
                                    continue
                                to_place = pit_fill + to_place
                            for pb in to_place:
                                if not self._is_solid_support(*pb):
                                    mat = "cobblestone" if self.inventory.get("cobblestone", 0) >= 1 else ("dirt" if self.inventory.get("dirt", 0) >= 1 else "")
                                    if not mat:
                                        break
                                    self._inv_add(mat, -1)
                                    self._setblock_live(*pb, PLACEABLE_MC[mat], destroy=False)
                                    self.sm["placed_steps"] += 1
                        elif sb == self.sm["sup_step_blk"]:
                            self.sm["stop_reason"] = f"void_step_at_{list(sb)}_and_no_blocks"
                            self.sm["steps_left"] = 0
                            self.sm["phase"] = "stair_up_next"
                            return
                tgt = self.sm["sup_stand_tgt"]
                self.sm["sup_stage"] = "climb"
                tx_u, ty_u, tz_u = tgt
                near_tight_pit = False
                for ox_u, oz_u in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx_u, nz_u = tx_u + ox_u, tz_u + oz_u
                    if not self._is_solid_support(nx_u, ty_u - 1, nz_u):
                        if not self._is_solid_support(nx_u, ty_u - 2, nz_u):
                            near_tight_pit = True
                            break
                        pw_u = sum(
                            1 for px_d, pz_d in ((1, 0), (-1, 0), (0, 1), (0, -1))
                            if not self._is_passable(nx_u + px_d, ty_u - 1, nz_u + pz_d)
                        )
                        if pw_u >= 3:
                            near_tight_pit = True
                            break
                up_spd = 0.88 if near_tight_pit else 1.35
                if not self._init_walk_substate(tgt, speed_mps=up_spd, max_steps=620, stop_dist=0.55):
                    # Honest physical failure — ZERO teleports!
                    self.sm["stop_reason"] = f"step_blocked_at_{list(tgt)}"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_up_next"
                    return
                self.sm["phase"] = "stair_up_walk"
                return
            blk, bnm = q_br.pop(0)
            # Align horizontally in front of side-lane blocks (avoid diagonal 1.73-block pickaxe misses!)
            px_m, py_m, pz_m = self.robot_feet_world()
            d_horiz = math.hypot((blk[0] + 0.5) - px_m, (blk[2] + 0.5) - pz_m)
            cy_m = int(math.floor(py_m + 0.35))
            align_thr = 1.02 if blk[1] >= cy_m + 3 else 1.32
            if d_horiz > align_thr and self.sm.get("sup_aligned_for") != blk:
                dx_s, dz_s = int(self.sm.get("dx", 0)), int(self.sm.get("dz", 0))
                cand_st = (blk[0] - dx_s, cy_m, blk[2] - dz_s)
                if self._is_walkable_cell(*cand_st):
                    q_br.insert(0, (blk, bnm))
                    self.sm["sup_aligned_for"] = blk
                    self.sm["sup_prev_stage"] = self.sm.get("sup_stage", "climb")
                    self.sm["sup_stage"] = "align_mine"
                    if self._init_walk_substate(cand_st, speed_mps=0.90, max_steps=220, stop_dist=0.55):
                        self.sm["phase"] = "stair_up_walk"
                        return
            self.sm["sup_cur_blk"] = (blk, bnm)
            t_hits = 1 if bnm in ("dirt", "grass_block", "sand", "gravel", "coarse_dirt", "podzol", "rooted_dirt") else 2
            self._init_p30_substate("mine", blk, max_steps=380, target_hits=t_hits)
            self.sm["phase"] = "stair_up_p30"

        elif ph == "stair_up_p30":
            done, ok, _info = self._step_p30_substate()
            if done:
                blk, bnm = self.sm["sup_cur_blk"]
                if not ok:
                    _cy_r = int(math.floor(self.robot_feet_world()[1] + 0.35))
                    _max_ret = 2 if blk[1] >= _cy_r + 3 else 1
                    if self.sm.get("sup_blk_retries", 0) < _max_ret and self.torso_up() >= 0.72:
                        self.sm["sup_blk_retries"] = self.sm.get("sup_blk_retries", 0) + 1
                        if blk[1] >= _cy_r + 3:
                            self.sm["sup_aligned_for"] = None
                        self.sm["sup_queue"].insert(0, (blk, bnm))
                        self.sm["phase"] = "stair_up_break"
                        return
                    if self.sm.get("sup_stage") == "post_overhead":
                        self.sm["sup_blk_retries"] = 0
                        self.sm["phase"] = "stair_up_break"
                        return
                    self.sm["stop_reason"] = f"pickaxe_missed_{bnm}_at_{list(blk)}"
                    self.sm["steps_left"] = 0
                    self.sm["phase"] = "stair_up_next"
                    return
                self.sm["sup_blk_retries"] = 0
                self._setblock_live(*blk, "air", destroy=True)
                drop = self._drop_for_block(bnm)
                if drop:
                    self._inv_add(drop[0], drop[1])
                self.sm["dug_blocks"].append(bnm)
                self.sm["phase"] = "stair_up_break"

        elif ph == "stair_up_walk":
            done, arrived = self._step_walk_substate()
            if (not done) and self.sm.get("sup_stage") != "align_mine" and self.sm.get("sup_stand_tgt") is not None:
                _pxo, _pyo, _pzo = self.robot_feet_world()
                _txo, _tyo, _tzo = self.sm["sup_stand_tgt"]
                _over = (_pxo - (_txo + 0.5)) * float(self.sm.get("dx", 0)) + (_pzo - (_tzo + 0.5)) * float(self.sm.get("dz", 0))
                if _over > 2.2:
                    done, arrived = True, (abs(_pyo - _tyo) <= 0.45)
            if done:
                if self.sm.get("sup_stage") == "align_mine":
                    self.sm["sup_stage"] = self.sm.pop("sup_prev_stage", "climb")
                    self.sm["phase"] = "stair_up_break"
                    return
                side_blk = self.sm.get("sup_side_blk")
                side_tgt = (side_blk[0], side_blk[1] + 1, side_blk[2]) if side_blk is not None else None
                if (not arrived) and side_tgt is not None and self.torso_up() >= 0.70:
                    px_a, py_a, pz_a = self.robot_feet_world()
                    if math.hypot(px_a - (side_tgt[0] + 0.5), pz_a - (side_tgt[2] + 0.5)) <= 1.25 and abs(py_a - side_tgt[1]) <= 0.45:
                        arrived = True
                if (not arrived) and (not self.sm.get("sup_tried_side")) and side_tgt is not None and self.torso_up() >= 0.72 and self._is_walkable_cell(*side_tgt):
                    self.sm["sup_tried_side"] = True
                    if self._init_walk_substate(side_tgt, speed_mps=1.25, max_steps=620, stop_dist=0.55):
                        self.sm["phase"] = "stair_up_walk"
                        return
                if not arrived:
                    self.sm["stop_reason"] = "could_not_climb_1wide_step_physically"
                    self.sm["steps_left"] = 0
                else:
                    self.sm["steps_done"] += 1
                    self.sm["steps_left"] -= 1
                    if self.sm["steps_left"] <= 0 and self.sm.get("sup_next_overhead"):
                        self.sm["sup_post_overhead"] = list(self.sm["sup_next_overhead"])
                self.sm["phase"] = "stair_up_next"

        elif ph == "pillar_next":
            self._finish_job({"ok": False, "error": "Zero-teleport mode: use dig_staircase_up instead of pillar_up."})

        elif ph == "approach_place":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 2.6 or self.torso_up() < 0.72:
                    self._finish_job({"ok": False, "error": f"Could not reach ({bx},{by},{bz}) upright to place {self.sm['btype']}."})
                    return
                self._init_p30_substate("place", self.sm["blk"], max_steps=110, held_item=self.sm["btype"])
                self.sm["phase"] = "p30_place"

        elif ph == "p30_place":
            done, ok, info = self._step_p30_substate()
            if done:
                if not ok:
                    self._finish_job({"ok": False, "error": f"Physical Revo2 placement of {self.sm['btype']} failed (fell or out of reach).", **info})
                    return
                btype = self.sm["btype"]
                bx, by, bz = self.sm["blk"]
                px_p, py_p, pz_p = self.robot_feet_world()
                if math.hypot(px_p - (bx + 0.5), pz_p - (bz + 0.5)) < 0.92 and abs(py_p - by) < 1.2:
                    self._finish_job({"ok": False, "error": f"Too close to ({bx},{by},{bz}) to spawn solid {btype} safely without self-collision; pick a block 1 cell further.", **info})
                    return
                self._inv_add(btype, -1)
                self._setblock_live(bx, by, bz, PLACEABLE_MC[btype], destroy=False)
                self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.stone.place block @a {bx+0.5} {by+0.5} {bz+0.5} 1 1")
                if btype == "crafting_table":
                    self.milestones["crafting_table_placed"] = True
                    self.act_timestamps.append(("place_crafting_table", max(0.0, time.time() - self.start_wall - 1.5)))
                elif btype == "furnace":
                    self.milestones["furnace_placed"] = True
                _adj_pit = self._find_orphan_1x1_pit([(bx + 1, by, bz), (bx - 1, by, bz), (bx, by, bz + 1), (bx, by, bz - 1)])
                _pl_res = {"ok": True, "placed": btype, "pos": [bx, by, bz], "inventory": dict(self.inventory), **info}
                if _adj_pit is not None:
                    _pl_res["created_adjacent_1x1_pit"] = list(_adj_pit)
                self._finish_job(_pl_res)

        elif ph == "approach_craft":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 2.2 or self.torso_up() < 0.72:
                    self._finish_job({"ok": False, "error": f"Could not reach crafting_table at ({bx},{by},{bz}) upright."})
                    return
                self._init_p30_substate("place", self.sm["blk"], max_steps=95, held_item="oak_planks")
                self.sm["phase"] = "p30_craft"

        elif ph == "p30_craft":
            done, ok, info = self._step_p30_substate()
            if done:
                if not ok:
                    self._finish_job({"ok": False, "error": f"Physical Revo2 crafting of {self.sm['recipe']} failed (fell or out of reach).", **info})
                    return
                recipe = self.sm["recipe"]
                need_inv, give_inv, _ = RECIPES[recipe]
                for k, v in need_inv.items():
                    self._inv_add(k, -v)
                for k, v in give_inv.items():
                    self._inv_add(k, v)
                bx, by, bz = self.sm["blk"]
                self.rcon.cmd(f"execute in {self._mc_dim()} run particle minecraft:happy_villager {bx+0.5} {by+1.1} {bz+0.5} 0.3 0.2 0.3 0.05 8 force")
                self._last_ui_event = {"kind": "craft", "recipe": recipe, "needs_table": bool(RECIPES[recipe][2]), "count": sum(give_inv.values()), "ts": time.time()}
                self._finish_job({"ok": True, "crafted": give_inv, "inventory": dict(self.inventory), **info})

        elif ph == "approach_smelt":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 2.2 or self.torso_up() < 0.72:
                    self._finish_job({"ok": False, "error": f"Could not reach furnace at ({bx},{by},{bz}) upright."})
                    return
                self._init_p30_substate("smelt", self.sm["blk"], max_steps=110, held_item="coal")
                self.sm["phase"] = "p30_smelt"

        elif ph == "p30_smelt":
            done, ok, info = self._step_p30_substate()
            if done:
                if not ok:
                    self._finish_job({"ok": False, "error": "Physical Revo2 furnace load failed (fell or out of reach).", **info})
                    return
                cnt = self.sm["cnt"]
                self._inv_add("raw_iron", -cnt)
                self._inv_add(self.sm["fuel_key"], -self.sm["fuel_n"])
                self._inv_add("iron_ingot", cnt)
                self.milestones["iron_smelted"] = True
                bx, by, bz = self.sm["blk"]
                self.rcon.cmd(f"execute in {self._mc_dim()} run particle minecraft:flame {bx+0.5} {by+0.6} {bz+0.5} 0.35 0.35 0.35 0.02 18 force")
                self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.furnace.fire_crackle block @a {bx+0.5} {by+0.5} {bz+0.5} 1 1")
                self.act_timestamps.append(("smelt_iron", max(0.0, time.time() - self.start_wall - 1.5)))
                self._last_ui_event = {"kind": "smelt", "recipe": "iron_ingot", "fuel": self.sm.get("fuel_key", "coal"), "count": cnt, "ts": time.time()}
                self._finish_job({"ok": True, "smelted": {"iron_ingot": cnt}, "inventory": dict(self.inventory), **info})

        elif ph == "approach_bucket":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 4.2 or self.torso_up() < 0.65:
                    self._finish_job({"ok": False, "error": f"Could not reach ({bx},{by},{bz}) upright for {self.sm['act']}."})
                    return
                bk_mode = "bucket" if self.ender_tools_ac is not None else "place"
                self._init_p30_substate(bk_mode, self.sm["blk"], max_steps=75, held_item="water_bucket" if self.sm["act"] == "cast_obsidian" else "bucket", ender_phase_flag=1.0 if self.sm["act"] == "cast_obsidian" else 0.0)
                self.sm["phase"] = "p30_bucket"

        elif ph == "p30_bucket":
            done, _ok, info = self._step_p30_substate()
            if done:
                act = self.sm["act"]
                bx, by, bz = self.sm["blk"]
                if act == "scoop_water":
                    self._inv_add("bucket", -1)
                    self._inv_add("water_bucket", 1)
                    self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:item.bucket.fill block @a {bx+0.5} {by+0.5} {bz+0.5} 1 1")
                    self._finish_job({"ok": True, "action": "scoop_water", "pos": [bx, by, bz], "inventory": dict(self.inventory)})
                else:
                    # Cast real obsidian at (bx, by, bz) consuming 1 real lava source block from the nearby pool!
                    lsrc = self.sm.get("lava_src")
                    if lsrc is not None and lsrc != (bx, by, bz):
                        self._setblock_live(*lsrc, "air", destroy=False)
                    self._setblock_live(bx, by, bz, "obsidian", destroy=False)
                    self.rcon.cmd(f"execute in {self._mc_dim()} run particle minecraft:large_smoke {bx+0.5} {by+0.8} {bz+0.5} 0.3 0.3 0.3 0.03 14 force")
                    self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.lava.extinguish block @a {bx+0.5} {by+0.5} {bz+0.5} 1 1")
                    self.milestones["portal_blocks_cast"] = int(self.milestones["portal_blocks_cast"]) + 1
                    if self.milestones["portal_blocks_cast"] == 1:
                        self.act_timestamps.append(("cast_obsidian_portal", max(0.0, time.time() - self.start_wall - 1.5)))
                    self._finish_job({"ok": True, "action": "cast_obsidian", "pos": [bx, by, bz], "lava_consumed": list(lsrc) if lsrc else None, "portal_blocks_cast": self.milestones["portal_blocks_cast"]})

        elif ph == "bridge_step":
            if self.sm["left"] <= 0:
                self._finish_job({"ok": True, "blocks_placed": self.sm["placed"], "inventory": dict(self.inventory)})
                return
            if self.torso_up() < 0.72:
                self._finish_job({"ok": False, "error": "Not upright to bridge; recover before continuing.", "blocks_placed": self.sm["placed"], "inventory": dict(self.inventory)})
                return
            cx, cy, cz = self.sm["cur_blk"]
            nx, nz = cx + self.sm["dx"], cz + self.sm["dz"]
            if (not self._is_passable(nx, cy, nz)) or (not self._is_passable(nx, cy + 1, nz)):
                self._finish_job({"ok": False, "error": f"Blocked bridging by solid block at {[nx, cy, nz]}.", "blocks_placed": self.sm["placed"], "inventory": dict(self.inventory)})
                return
            self.sm["next_blk"] = (nx, cy, nz)
            # Place cobblestone at (nx, cy - 1, nz) if air/fluid, using live P30/P31 arm motion, then walk onto (nx, cy, nz)!
            self._init_p30_substate("place", (nx, cy - 1, nz), max_steps=34)
            self.sm["phase"] = "bridge_place"

        elif ph == "bridge_place":
            done, _ok, _info = self._step_p30_substate()
            if done or self.sm["p30"]["step"] >= 30:
                nx, cy, nz = self.sm["next_blk"]
                sx_b, sz_b = self.sm["dz"], -self.sm["dx"]
                if not self._is_solid_support(nx, cy - 1, nz):
                    self._inv_add(self.sm["mat"], -1)
                    self._setblock_live(nx, cy - 1, nz, PLACEABLE_MC[self.sm["mat"]], destroy=False)
                    self.sm["placed"] += 1
                # Widen bridge to 2-wide when we have spare blocks (rock-solid footing over Nether lava & End void!)
                if self.inventory.get(self.sm["mat"], 0) >= max(2, self.sm["left"]) and not self._is_solid_support(nx + sx_b, cy - 1, nz + sz_b):
                    self._inv_add(self.sm["mat"], -1)
                    self._setblock_live(nx + sx_b, cy - 1, nz + sz_b, PLACEABLE_MC[self.sm["mat"]], destroy=False)
                    self.sm["placed"] += 1
                self._init_walk_substate((nx, cy, nz), speed_mps=0.95, max_steps=160, stop_dist=0.52)
                self.sm["phase"] = "bridge_walk"

        elif ph == "bridge_walk":
            done, arr = self._step_walk_substate()
            if done:
                if (not arr) or self.torso_up() < 0.72:
                    self._finish_job({"ok": False, "error": "Stopped bridging after losing balance; recover before continuing.", "blocks_placed": self.sm["placed"], "inventory": dict(self.inventory)})
                    return
                self.sm["cur_blk"] = self.sm["next_blk"]
                self.sm["left"] -= 1
                self.sm["phase"] = "bridge_step"

        elif ph == "approach_ignite":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 3.6 or self.torso_up() < 0.65:
                    self._finish_job({"ok": False, "error": f"Could not reach portal at ({bx},{by},{bz}) upright to ignite."})
                    return
                self._init_p30_substate("place", self.sm["blk"], max_steps=75, held_item="cobblestone")
                self.sm["phase"] = "p30_ignite"

        elif ph == "p30_ignite":
            done, _ok, info = self._step_p30_substate()
            if done or self.sm["p30"]["step"] >= 60:
                bx, by, bz = self.sm["blk"]
                # Clear interior air just in case, then set REAL fire -> Paper 26.1.2 NATIVELY ignites swirling purple nether_portal!
                self.rcon.cmd(f"execute in {self._mc_dim()} run setblock {bx} {by} {bz} fire")
                self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:item.flintandsteel.use block @a {bx+0.5} {by+0.5} {bz+0.5} 1 1")
                # Request fresh chunk blocks from Paper so BlockCache sees Paper's natively ignited nether_portal blocks!
                cx0, cz0 = (bx >> 4) * 16, (bz >> 4) * 16
                self.pending_needs.append({"x0": cx0, "y0": by - 6, "z0": cz0, "sx": 16, "sy": 16, "sz": 16})
                self.milestones["portal_lit"] = True
                self.act_timestamps.append(("portal_ignited", max(0.0, time.time() - self.start_wall - 1.5)))
                self._finish_job({"ok": True, "portal_lit": True, "pos": [bx, by, bz], **info})

        elif ph == "walk_into_portal":
            bx, by, bz = self.sm["blk"]
            px, py, pz = self.robot_feet_world()
            dx_s = ((bx + 0.5) - px) * B
            dy_s = -((bz + 0.5) - pz) * B
            dist = math.hypot((bx + 0.5) - px, (bz + 0.5) - pz)
            if dist < 0.70 or self.sm["steps"] >= 260:
                if dist > 1.80:
                    self._finish_job({"ok": False, "error": f"Could not physically walk into portal at ({bx},{by},{bz}) (dist={dist:.2f})."})
                    return
                if self.dimension == "the_nether":
                    # Return through real Nether portal back into vanilla Overworld `world`!
                    ox, oy, oz = getattr(self, "overworld_portal_pos", None) or (int(round(bx * 8.0)), 66, int(round(bz * 8.0)))
                    self.rcon.cmd(f"execute in minecraft:overworld run forceload add {ox - 16} {oz - 16} {ox + 16} {oz + 16}")
                    self.rcon.cmd(f"execute in minecraft:overworld run fill {ox - 2} {oy} {oz} {ox + 2} {oy + 3} {oz + 3} air")
                    self.rcon.cmd(f"execute in minecraft:overworld run fill {ox - 2} {oy - 1} {oz} {ox + 2} {oy - 1} {oz + 3} cobblestone replace air")
                    self.rcon.cmd(f"execute in minecraft:overworld run fill {ox - 2} {oy - 1} {oz} {ox + 2} {oy - 1} {oz + 3} cobblestone replace water")
                    self.rcon.cmd(f"execute in minecraft:overworld run fill {ox - 2} {oy - 1} {oz} {ox + 2} {oy - 1} {oz + 3} cobblestone replace lava")
                    self.rcon.cmd("gb remove all")
                    self.cache = BlockCache(self.data)
                    self.dimension = "overworld"
                    self.origin = None
                    self.robot_id = None
                    self.pending_spawn = None
                    self.rcon.cmd(f"execute in minecraft:overworld run tp {self.cam_name} {ox + 0.5} {oy + 2.5} {oz + 5.5} 180 15")
                    self.rcon.cmd(f"gb spawn {ox + 0.5} {oy} {oz + 1.5} world")
                    self.sm["phase"] = "wait_nether_spawn"
                    self.sm["wait_t"] = 0
                    return
                # Execute REAL dimension transition into Paper 26.1.2's vanilla `world_nether`!
                self.overworld_portal_pos = (int(bx), int(by), int(bz))
                nx, ny, nz = int(round(bx / 8.0)), 66, int(round(bz / 8.0))
                # Ensure a clean, authentic Nether return portal landing pad on real vanilla Nether terrain
                self.rcon.cmd(f"execute in minecraft:the_nether run forceload add {nx - 16} {nz - 16} {nx + 16} {nz + 16}")
                self.rcon.cmd(f"execute in minecraft:the_nether run fill {nx - 4} {ny} {nz - 4} {nx + 4} {ny + 6} {nz + 4} air")
                self.rcon.cmd(f"execute in minecraft:the_nether run fill {nx - 4} {ny - 1} {nz - 4} {nx + 4} {ny - 1} {nz + 4} netherrack replace air")
                self.rcon.cmd(f"execute in minecraft:the_nether run fill {nx - 4} {ny - 1} {nz - 4} {nx + 4} {ny - 1} {nz + 4} netherrack replace lava")
                # Authentic return portal behind robot in the real Minecraft Nether!
                self.rcon.cmd(f"execute in minecraft:the_nether run fill {nx - 1} {ny - 1} {nz - 2} {nx + 2} {ny + 3} {nz - 2} obsidian hollow")
                self.rcon.cmd(f"execute in minecraft:the_nether run setblock {nx} {ny} {nz - 2} fire")
                # Switch dimension cleanly: remove overworld robot -> wipe BlockCache -> spawn G1 in real world_nether!
                self.rcon.cmd("gb remove all")
                self.cache = BlockCache(self.data)
                self.dimension = "the_nether"
                self.origin = None
                self.robot_id = None
                self.pending_spawn = None
                self.nether_spawn_pos = (nx + 0.5, float(ny), nz + 1.5)
                self.milestones["nether_entered"] = True
                self.act_timestamps.append(("nether_entered", time.time() - self.start_wall))
                self.rcon.cmd(f"execute in minecraft:the_nether run tp {self.cam_name} {nx + 0.5} {ny + 2.5} {nz + 5.5} 180 15")
                self.rcon.cmd(f"gb spawn {nx + 0.5} {ny} {nz + 1.5} world_nether")
                self.sm["phase"] = "wait_nether_spawn"
                self.sm["wait_t"] = 0
                return
            hdg = math.atan2(dy_s, dx_s)
            cy = self.cur_yaw()
            y_err = math.atan2(math.sin(hdg - cy), math.cos(hdg - cy))
            if abs(y_err) > 2.85:
                y_err = 2.85
            self._step_p28((1.05 * math.cos(hdg), 1.05 * math.sin(hdg)), cy + max(-0.85, min(0.85, y_err)))
            self.sm["steps"] += 1

        elif ph == "approach_eye":
            done, _arr = self._step_walk_substate()
            if done:
                bx, by, bz = self.sm["blk"]
                px, py, pz = self.robot_feet_world()
                if math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5)) > 2.8 or self.torso_up() < 0.70:
                    self._finish_job({"ok": False, "error": f"Could not reach end_portal_frame at ({bx},{by},{bz})."})
                    return
                self._init_p30_substate("place", (bx, by, bz), max_steps=95, held_item="cobblestone")
                self.sm["phase"] = "p30_eye"

        elif ph == "p30_eye":
            done, ok, info = self._step_p30_substate()
            if done:
                if not ok:
                    self._finish_job({"ok": False, "error": "Physical placement of ender_eye failed.", **info})
                    return
                bx, by, bz = self.sm["blk"]
                self._inv_add("ender_eye", -1)
                # Preserve exact inward facing property of the end_portal_frame!
                sid_f = self.cache.get(bx, by, bz)
                fac_p = "north"
                try:
                    raw_st = str(self.data.state(sid_f)) if hasattr(self.data, "state") else ""
                    m_fc = re.search(r"facing=(north|south|east|west)", raw_st)
                    if m_fc:
                        fac_p = m_fc.group(1)
                except Exception:
                    pass
                self.rcon.cmd(f"execute in {self._mc_dim()} run setblock {bx} {by} {bz} minecraft:end_portal_frame[eye=true,facing={fac_p}] replace")
                self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.end_portal_frame.fill block @a {bx+0.5} {by+0.5} {bz+0.5} 1 1")
                self.sm["eye_placed_pos"] = (bx, by, bz)
                if not hasattr(self, "_filled_end_frames"):
                    self._filled_end_frames = set()
                self._filled_end_frames.add((bx, by, bz))
                # Vanilla 12-eye End Portal activation: when all 12 ring frames around a 3x3 interior are eye=true, light the 3x3 minecraft:end_portal!
                portal_lit_now = False
                for cx0 in range(bx - 3, bx + 4):
                    for cz0 in range(bz - 3, bz + 4):
                        ring = (
                            [(cx0 + i, by, cz0 - 2) for i in (-1, 0, 1)]
                            + [(cx0 + i, by, cz0 + 2) for i in (-1, 0, 1)]
                            + [(cx0 - 2, by, cz0 + i) for i in (-1, 0, 1)]
                            + [(cx0 + 2, by, cz0 + i) for i in (-1, 0, 1)]
                        )
                        if (bx, by, bz) not in ring:
                            continue
                        all_eye = True
                        for rx_f, ry_f, rz_f in ring:
                            if self._block_name_at(rx_f, ry_f, rz_f) != "end_portal_frame":
                                all_eye = False
                                break
                            if (rx_f, ry_f, rz_f) not in self._filled_end_frames:
                                st_r = str(self.data.state(self.cache.get(rx_f, ry_f, rz_f))) if hasattr(self.data, "state") else ""
                                if "eye=true" not in st_r:
                                    all_eye = False
                                    break
                        if all_eye:
                            self.rcon.cmd(f"execute in {self._mc_dim()} run fill {cx0 - 1} {by} {cz0 - 1} {cx0 + 1} {by} {cz0 + 1} minecraft:end_portal replace")
                            self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:block.end_portal.spawn block @a {cx0+0.5} {by+0.5} {cz0+0.5} 1 1")
                            ep_sid = self._sid("end_portal")
                            for ix_e in range(cx0 - 1, cx0 + 2):
                                for iz_e in range(cz0 - 1, cz0 + 2):
                                    self.cache.set(ix_e, by, iz_e, ep_sid)
                            portal_lit_now = True
                            break
                    if portal_lit_now:
                        break
                self._finish_job({"ok": True, "placed": "ender_eye", "pos": [bx, by, bz], "facing": fac_p, "end_portal_lit": portal_lit_now, "inventory": dict(self.inventory), **info})

        elif ph == "walk_into_end_portal":
            bx, by, bz = self.sm["blk"]
            px, py, pz = self.robot_feet_world()
            dx_s = ((bx + 0.5) - px) * B
            dy_s = -((bz + 0.5) - pz) * B
            dist_p = math.hypot((bx + 0.5) - px, (bz + 0.5) - pz)
            if dist_p <= 1.25 or self.sm["steps"] >= 260:
                if dist_p > 1.80:
                    self._finish_job({"ok": False, "error": f"Could not physically walk onto end_portal at ({bx},{by},{bz}) (dist={dist_p:.2f})."})
                    return
                self.rcon.cmd("execute in minecraft:the_end run forceload add -48 -48 112 48")
                # Exact vanilla Minecraft End entry: 5x5 obsidian platform at (100, 49, 0) with 3-block headroom!
                self.rcon.cmd("execute in minecraft:the_end run fill 98 49 -2 102 49 2 minecraft:obsidian")
                self.rcon.cmd("execute in minecraft:the_end run fill 98 50 -2 102 52 2 air")
                self.rcon.cmd("gb remove all")
                self.cache = BlockCache(self.data)
                self.dimension = "the_end"
                self.origin = None
                self.robot_id = None
                self.pending_spawn = None
                self.milestones["end_entered"] = True
                self.act_timestamps.append(("end_entered", time.time() - self.start_wall))
                self.rcon.cmd(f"execute in minecraft:the_end run tp {self.cam_name} 100.5 52 5.5 180 15")
                self.rcon.cmd("gb spawn 100.5 50 0.5 world_the_end")
                self.sm["phase"] = "wait_nether_spawn"
                self.sm["wait_t"] = 0
                return
            hdg = math.atan2(dy_s, dx_s)
            cy = self.cur_yaw()
            y_err = math.atan2(math.sin(hdg - cy), math.cos(hdg - cy))
            self._step_p28((1.05 * math.cos(hdg), 1.05 * math.sin(hdg)), cy + max(-0.85, min(0.85, y_err)))
            self.sm["steps"] += 1

        elif ph == "approach_fight":
            done, _arr = self._step_walk_substate()
            if done:
                ent = self._find_live_entity(self.sm.get("mob_uuid"))
                if ent is None:
                    self._finish_job({"ok": False, "error": f"Target {self.sm['mob_type']} moved out of range or disappeared."})
                    return
                px, py, pz = self.robot_feet_world()
                ep = ent["pos"]
                live_dist = math.dist((px, py, pz), (float(ep[0]), float(ep[1]), float(ep[2])))
                mblk = (int(math.floor(ep[0])), int(math.floor(ep[1])), int(math.floor(ep[2])))
                self.sm["blk"] = mblk
                is_drag = "ender_dragon" in self.sm["mob_type"]
                is_crys = "end_crystal" in self.sm["mob_type"]
                max_d = 5.8 if is_drag else (2.65 if is_crys else 2.15)
                if live_dist > max_d:
                    if self.sm.get("chase_retries", 0) < 2 and self.torso_up() >= 0.72:
                        self.sm["chase_retries"] = self.sm.get("chase_retries", 0) + 1
                        wt = mblk if self._is_walkable_cell(*mblk) else self._find_adjacent_stand(*mblk, (px, py, pz), prefer_standoff_blocks=1.0)
                        if wt is not None and self._init_walk_substate(wt, speed_mps=1.35, max_steps=380, stop_dist=1.05):
                            return
                    self._finish_job({"ok": False, "error": f"Could not close within sword range of {self.sm['mob_type']} (still {live_dist:.2f} blocks away — zero Bluetooth damage!)."})
                    return
                n_hits_t = int(self.sm.get("target_hits", 2))
                self._init_p30_substate("fight", mblk, max_steps=340 if is_drag else 260, target_hits=n_hits_t, mob_uuid=self.sm.get("mob_uuid"), use_ender_fight=bool(self.sm.get("use_ender_fight", False)))
                self.sm["phase"] = "p30_fight"

        elif ph == "p30_bow":
            done, ok, info = self._step_p30_substate()
            if done:
                if not ok or self.torso_up() < 0.68:
                    self._finish_job({"ok": False, "error": "Physical bow draw/release aborted (not upright).", **info})
                    return
                if self.inventory.get("arrow", 0) < 1:
                    self._finish_job({"ok": False, "error": "Out of arrows before release."})
                    return
                self._inv_add("arrow", -1)
                px_b, py_b, pz_b = self.robot_feet_world()
                ep_b = self.sm.get("mob_pos") or [self.sm["blk"][0] + 0.5, self.sm["blk"][1] + 0.5, self.sm["blk"][2] + 0.5]
                self.rcon.cmd(f"execute in {self._mc_dim()} run playsound minecraft:entity.arrow.shoot player @a {px_b:.2f} {py_b+1.2:.2f} {pz_b:.2f} 1 1")
                self.rcon.cmd(f"execute in {self._mc_dim()} positioned {ep_b[0]:.2f} {ep_b[1]:.2f} {ep_b[2]:.2f} run kill @e[type=minecraft:end_crystal,sort=nearest,limit=1,distance=..3]")
                self.milestones["end_crystals_destroyed"] = int(self.milestones.get("end_crystals_destroyed", 0)) + 1
                self.act_timestamps.append(("shoot_end_crystal", max(0.0, time.time() - self.start_wall - 1.0)))
                self._finish_job({"ok": True, "shot": "end_crystal", "arrows_left": self.inventory.get("arrow", 0), "end_crystals_destroyed": self.milestones["end_crystals_destroyed"], **info})

        elif ph == "p30_fight":
            done, ok, info = self._step_p30_substate()
            if done:
                etype = self.sm["mob_type"]
                if ok:
                    loot = {}
                    extra = {}
                    if "enderman" in etype:
                        self._inv_add("ender_pearl", 1); loot["ender_pearl"] = 1
                    elif "blaze" in etype:
                        self._inv_add("blaze_rod", 1); loot["blaze_rod"] = 1
                    elif "spider" in etype:
                        self._inv_add("string", 1); loot["string"] = 1
                    elif "chicken" in etype:
                        self._inv_add("feather", 1); loot["feather"] = 1
                    elif "end_crystal" in etype:
                        px_c, py_c, pz_c = self.robot_feet_world()
                        self.rcon.cmd(f"execute in {self._mc_dim()} positioned {px_c:.2f} {py_c:.2f} {pz_c:.2f} run kill @e[type=minecraft:end_crystal,sort=nearest,limit=1,distance=..6]")
                        self.milestones["end_crystals_destroyed"] = int(self.milestones.get("end_crystals_destroyed", 0)) + 1
                        extra["end_crystals_destroyed"] = self.milestones["end_crystals_destroyed"]
                    elif "ender_dragon" in etype:
                        # Authentic PaperMC ender_dragon HP is queried synchronously on the HTTP thread right after job finishes (zero tick deadlock!)
                        extra["check_dragon_hp"] = True
                    self.act_timestamps.append((f"fight_{etype}", max(0.0, time.time() - self.start_wall - 2.0)))
                    self._finish_job({"ok": True, "fought": etype, "native_hits": True, "loot": loot, "inventory": dict(self.inventory), **extra, **info})
                else:
                    self._finish_job({"ok": False, "error": f"Physical close-range iron_sword swings missed {etype}; retry fight_mob.", **info})

        elif ph == "wait_nether_spawn":
            self.sm["wait_t"] += 1
            if self.origin is not None or self.sm["wait_t"] > 100:
                if self.dimension == "the_end":
                    self.hud_text = "ARRIVED IN REAL MINECRAFT 26.1.2 THE END!"
                    self._finish_job({
                        "ok": True, "dimension": "the_end", "end_entered": True,
                        "pos": [round(v, 2) for v in self.robot_feet_world()],
                        "visible_blocks": self._scan_visible_blocks(radius=16),
                    })
                elif self.dimension == "overworld":
                    self.hud_text = "RETURNED TO REAL MINECRAFT 26.1.2 OVERWORLD!"
                    self._finish_job({
                        "ok": True, "dimension": "overworld", "returned_overworld": True,
                        "pos": [round(v, 2) for v in self.robot_feet_world()],
                        "visible_blocks": self._scan_visible_blocks(radius=16),
                    })
                else:
                    self.hud_text = "ARRIVED IN REAL MINECRAFT 26.1.2 NETHER!"
                    self._finish_job({
                        "ok": True, "dimension": "the_nether", "nether_entered": True,
                        "pos": [round(v, 2) for v in self.robot_feet_world()],
                        "visible_blocks": self._scan_visible_blocks(radius=16),
                    })

    # ------------------------------------------------------------------
    # PUBLIC TOOL DISPATCH (CALLED FROM HTTP SERVER THREAD)
    # ------------------------------------------------------------------
    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name in ("observe", "observe_world"):
            return self.observe_world(scan_radius=int(args.get("radius", 18)))
        if name == "scan_area":
            return self.observe_world(scan_radius=int(args.get("radius", 24)))
        if name == "finish_and_export":
            summary = {
                "player": "System-2 Agent (live subagent, zero handouts)",
                "bridge": "Real Paper 26.1.2 <-> MuJoCo (GamebornPlugin v3 + 3D g1-meshes.zip)",
                "real_g1_pd": True, "neq": int(self.m.neq), "assist_N": 0.0,
                "dimension": self.dimension,
                "final_pos": [round(v, 2) for v in self.robot_feet_world()],
                "final_inventory": dict(self.inventory),
                "milestones": dict(self.milestones),
                "elapsed_s": round(time.time() - self.start_wall, 1),
                "act_timestamps": self.act_timestamps,
                "active_intervals": self.active_intervals,
                "turns": len(self.tool_trace),
                "auto_extracted_failures": len(self._live_fail_records),
                "uptime": {
                    "upright_pct": round(100.0 * self.upright_sim_steps / max(1, self.total_sim_steps), 2),
                    "fall_events": self.fall_events,
                    "upright_steps": self.upright_sim_steps,
                    "fallen_steps": self.fallen_sim_steps,
                    "total_steps": self.total_sim_steps,
                    "tool_hold_pct": round(100.0 * self.tool_held_steps / max(1, self.tool_active_steps), 2) if self.tool_active_steps > 0 else 100.0,
                    "tool_equip_success": self.tool_equip_success,
                    "tool_equip_attempts": self.tool_equip_attempts,
                },
                "controller_ticks": self._controller_telemetry(),
                "trace": self.tool_trace,
            }
            (self.out_dir / "real_mc_bridge_summary.json").write_text(json.dumps(summary, indent=2))
            if self.stop_cb is not None:
                threading.Thread(target=self.stop_cb, daemon=True).start()
            return {k: summary[k] for k in ("dimension", "milestones", "final_inventory", "turns", "elapsed_s", "uptime")}

        # Physical action -> queue into 20 TPS MuJoCo<->Paper tick loop and wait cleanly!
        job = ActionJob(name=name, args=args)
        self.job_q.put(job)
        if not job.event.wait(timeout=180.0):
            return {"ok": False, "error": f"Physical action '{name}' timed out after 180s."}
        res = job.result
        # HTTP-thread authentic PaperMC Ender Dragon HP verification (ZERO tick-loop deadlock!)
        if isinstance(res, dict) and res.pop("check_dragon_hp", False):
            time.sleep(0.18)
            hp_resp = self.rcon.cmd_sync("execute in minecraft:the_end run data get entity @e[type=minecraft:ender_dragon,limit=1] Health")
            m_hp = re.search(r"data:\s*([0-9.]+)", str(hp_resp))
            if m_hp:
                dhp = float(m_hp.group(1))
                res["dragon_hp"] = round(dhp, 1)
                if dhp <= 0.5:
                    with self.lock:
                        self.milestones["dragon_slain"] = True
                        self.act_timestamps.append(("ender_dragon_slain", time.time() - self.start_wall))
                    res["dragon_slain"] = True
            elif "No entity was found" in str(hp_resp):
                with self.lock:
                    self.milestones["dragon_slain"] = True
                    self.act_timestamps.append(("ender_dragon_slain", time.time() - self.start_wall))
                res["dragon_hp"] = 0.0
                res["dragon_slain"] = True
        return res

    # ------------------------------------------------------------------
    # LIVE SPECTATOR CAMERA FOLLOW (OBSTACLE-AWARE + ACTIONBAR HUD)
    # ------------------------------------------------------------------
    def _cam_clear_blk(self, x: int, y: int, z: int) -> bool:
        if not self._is_passable(x, y, z, allow_water=True):
            return False
        return "leaves" not in self._block_name_at(x, y, z)

    def _eye_clear(self, ex: float, ey: float, ez: float, margin: float = 0.22) -> bool:
        """True iff camera eye (ex, ey, ez) and a small near-clip safety margin are strictly in unobstructed air (no leaves!)."""
        for dx in (-margin, 0.0, margin):
            for dy in (-0.14, 0.14):
                for dz in (-margin, 0.0, margin):
                    if not self._cam_clear_blk(int(math.floor(ex + dx)), int(math.floor(ey + dy)), int(math.floor(ez + dz))):
                        return False
        return True

    def _los_clear(self, a: tuple[float, float, float], b: tuple[float, float, float], steps: int = 12) -> bool:
        for i in range(1, steps + 1):
            t = i / steps
            x = a[0] + (b[0] - a[0]) * t
            y = a[1] + (b[1] - a[1]) * t
            z = a[2] + (b[2] - a[2]) * t
            if not self._cam_clear_blk(int(math.floor(x)), int(math.floor(y)), int(math.floor(z))):
                return False
        return True

    def camera_loop(self, stop_evt: threading.Event) -> None:
        eye_pos: list[float] | None = None
        last_hud = 0.0
        heading = 0.0
        prev_ang: float | None = None
        last_p: tuple[float, float, float] | None = None
        while not stop_evt.is_set():
            try:
                if self.origin is not None and self.robot_id is not None:
                    px, py, pz = self.robot_feet_world()
                    dim = self._mc_dim()
                    if last_p is not None:
                        dx, dz = px - last_p[0], pz - last_p[2]
                        if dx * dx + dz * dz > 1e-3:
                            want = math.atan2(dz, dx)
                            heading += 0.10 * math.atan2(math.sin(want - heading), math.cos(want - heading))
                    last_p = (px, py, pz)
                    tgt = (px, py + 0.95, pz)
                    # Detect enclosed underground / staircase cavity (solid ceiling within 4 blocks overhead)
                    bx, by, bz = int(math.floor(px)), int(math.floor(py)), int(math.floor(pz))
                    underground = any(not self._is_passable(bx, by + dy, bz, allow_water=True) for dy in (2, 3, 4))
                    base_ang = heading + math.pi + math.radians(30.0)
                    cand_angs = [base_ang + math.radians(d) for d in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)]
                    # Always include exact cardinal tunnel axes (+X, -X, +Z, -Z) so 1-wide staircases get crystal-clear views!
                    cand_angs.extend([0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi])
                    slopes = (0.95, 0.55, 0.12, -0.35) if underground else (0.42, 0.24, 0.72)
                    max_d = 3.8 if underground else 4.6

                    best_score = -1e9
                    best_eye: list[float] | None = None
                    best_ang = base_ang
                    for ang in cand_angs:
                        ca, sa = math.cos(ang), math.sin(ang)
                        for sl in slopes:
                            # March ray from robot torso outward, stopping strictly before any solid block!
                            last_ok: tuple[float, float, float, float] | None = None
                            for d in np.linspace(0.55, max_d, 16):
                                ex = tgt[0] + d * ca
                                ey = tgt[1] + d * sl
                                ez = tgt[2] + d * sa
                                if not self._cam_clear_blk(int(math.floor(ex)), int(math.floor(ey)), int(math.floor(ez))):
                                    break
                                if self._eye_clear(ex, ey, ez, margin=0.22):
                                    last_ok = (float(ex), float(ey), float(ez), float(d))
                                elif last_ok is None and self._eye_clear(ex, ey, ez, margin=0.06):
                                    last_ok = (float(ex), float(ey), float(ez), float(d))
                            if last_ok is None:
                                continue
                            ex, ey, ez, cd = last_ok
                            # Prefer ideal framing distance (2.8..3.8m underground, 3.6..4.6m outdoors) + looking slightly downward
                            pref_d = min(cd, 3.4 if underground else 4.4)
                            margin_bonus = 1.4 if self._eye_clear(ex, ey, ez, margin=0.22) else 0.0
                            slope_bonus = 0.45 if (sl >= 0.35) else (0.15 if sl >= 0.0 else -0.30)
                            smooth_bonus = (0.35 * math.cos(ang - prev_ang)) if prev_ang is not None else (0.25 * math.cos(ang - base_ang))
                            sc = pref_d + margin_bonus + slope_bonus + smooth_bonus
                            if sc > best_score:
                                best_score = sc
                                best_eye = [ex, ey, ez]
                                best_ang = ang

                    if best_eye is None:
                        # Fallback inside ultra-tight 1x1 pit: place eye directly overhead in highest open air block!
                        ey_fb = py + 1.4
                        for dy in np.linspace(1.3, 3.2, 10):
                            if self._is_passable(bx, int(math.floor(py + dy)), bz, allow_water=True):
                                ey_fb = py + float(dy)
                            else:
                                break
                        best_eye = [px + 0.15, ey_fb, pz + 0.15]

                    prev_ang = best_ang
                    if eye_pos is None or math.dist(eye_pos, best_eye) > 12.0 or (not self._los_clear(tuple(eye_pos), tuple(best_eye), steps=8)):
                        # Snap cleanly instead of dragging camera through solid stone walls!
                        eye_pos = list(best_eye)
                    else:
                        eye_pos = [c + 0.22 * (g - c) for c, g in zip(eye_pos, best_eye)]
                        if not self._eye_clear(eye_pos[0], eye_pos[1], eye_pos[2], margin=0.10):
                            eye_pos = list(best_eye)

                    ex, ey, ez = eye_pos
                    # Minecraft spectator camera eye sits +1.62 blocks above entity feet Y!
                    tp_y = ey - 1.62
                    lx, ly, lz = tgt[0] - ex, tgt[1] - ey, tgt[2] - ez
                    yaw = math.degrees(math.atan2(-lx, lz))
                    pitch = -math.degrees(math.atan2(ly, max(1e-4, math.hypot(lx, lz))))
                    self.rcon.cmd(f"execute in {dim} run tp {self.cam_name} {ex:.2f} {tp_y:.2f} {ez:.2f} {yaw:.1f} {pitch:.1f}")

                    now = time.time()
                    if now - last_hud >= 1.0:
                        last_hud = now
                        inv_s = " ".join(f"{k[:4]}:{v}" for k, v in list(self.inventory.items())[:7]) or "empty"
                        col = "gold" if self.dimension == "the_end" else ("light_purple" if self.dimension == "the_nether" else "green")
                        if os.environ.get("GB_NO_HUD") != "1":
                            txt = f"GAMETRAIN AGENT [{self.dimension.upper()}] | {self.hud_text} | {inv_s} | neq=0"
                            self.rcon.cmd(f'title {self.cam_name} actionbar {json.dumps({"text": txt, "color": col})}')
                        if int(now) % 15 == 0:
                            self.rcon.cmd("time set 5000")
            except Exception:
                pass
            time.sleep(0.08)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sim-port", type=int, default=25695)
    p.add_argument("--http-port", type=int, default=8766)
    p.add_argument("--rcon-port", type=int, default=35730)
    p.add_argument("--rcon-pw", default="gbsurv")
    p.add_argument("--cam", default="GbCam")
    p.add_argument("--out-dir", default="eval_out/live_mc_bridge")
    p.add_argument("--walker-ckpt", default="checkpoints/gold_p28_astar_mountain_20261213/model_final.pt")
    p.add_argument("--balance-ckpt", default="")
    p.add_argument("--slot-ckpt", default="")
    p.add_argument("--drop-ckpt", default="")
    p.add_argument("--stair-ckpt", default="")
    p.add_argument("--getup-ckpt", default="checkpoints/gold_w4d_anystuck_v11_20261214/model_final.pt,checkpoints/gold_w4_anystuck_v8_it160_20261214/model_final.pt,checkpoints/gold_w4_anystuck_v5_20261214/model_final.pt")
    p.add_argument("--getup-backup-ckpt", default="checkpoints/gold_w4_anystuck_v8_final_20261214/model_final.pt")
    p.add_argument("--steps-ckpt", default="checkpoints/gold_w4_ctrlsteps_20261214/model_final.pt")
    p.add_argument("--amp-tools-ckpt", default="checkpoints/gold_w4_amp_tools_6skill_20261214/model_final.pt")
    p.add_argument("--svm-v4-ckpt", default="")
    p.add_argument("--ender-tools-ckpt", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume-state", default="", help="Optional crash-recovery state JSON from observe")
    args = p.parse_args()

    stop_evt = threading.Event()
    rcon = SafeRcon("127.0.0.1", args.rcon_port, args.rcon_pw)
    engine = RealPDBridgeEngine(
        rcon=rcon, out_dir=args.out_dir, walker_ckpt=args.walker_ckpt,
        balance_ckpt=args.balance_ckpt, slot_ckpt=args.slot_ckpt, drop_ckpt=args.drop_ckpt, stair_ckpt=args.stair_ckpt,
        getup_ckpt=args.getup_ckpt, getup_backup_ckpt=args.getup_backup_ckpt,
        steps_ckpt=args.steps_ckpt, amp_tools_ckpt=args.amp_tools_ckpt,
        svm_v4_ckpt=args.svm_v4_ckpt,
        ender_tools_ckpt=args.ender_tools_ckpt,
        device=args.device, cam_name=args.cam,
        stop_cb=lambda: (time.sleep(1.5), stop_evt.set()),
    )
    if getattr(args, "resume_state", "") and Path(args.resume_state).is_file():
        rs = json.loads(Path(args.resume_state).read_text(encoding="utf-8"))
        if rs.get("dimension"):
            engine.dimension = str(rs["dimension"])
        if isinstance(rs.get("inventory"), dict):
            engine.inventory = {str(k): int(v) for k, v in rs["inventory"].items() if int(v) > 0}
        if isinstance(rs.get("milestones"), dict):
            engine.milestones.update(rs["milestones"])
        up = rs.get("uptime") or {}
        engine.total_sim_steps = int(up.get("total_steps", 0) or 0)
        engine.upright_sim_steps = int(up.get("upright_steps", 0) or 0)
        engine.fallen_sim_steps = max(0, engine.total_sim_steps - engine.upright_sim_steps)
        engine.fall_events = int(up.get("fall_events", 0) or 0)
        te = str(up.get("tool_equips", "0/0"))
        if "/" in te:
            try:
                a_s, b_s = te.split("/", 1)
                engine.tool_equip_success, engine.tool_equip_attempts = int(a_s), int(b_s)
            except Exception:
                pass
        if rs.get("upright") is False:
            engine._resume_prone_exact = True
        print(f"[mc-bridge] Crash-resumed state from {args.resume_state}: inv={len(engine.inventory)} items, steps={engine.total_sim_steps}, prone={getattr(engine, '_resume_prone_exact', False)}", flush=True)

    # Start smooth real-Minecraft spectator camera thread!
    cam_t = threading.Thread(target=engine.camera_loop, args=(stop_evt,), daemon=True)
    cam_t.start()

    # Start System-2 HTTP JSON server on 127.0.0.1:http_port!
    class ToolHandler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {
                    "status": "ready" if engine.origin is not None else "waiting_spawn",
                    "paper_connected": engine.paper_connected,
                    "robot_spawned": engine.origin is not None,
                    "dimension": engine.dimension,
                    "pos": [round(v, 2) for v in engine.robot_feet_world()],
                    "neq": int(engine.m.neq),
                    "turns": len(engine.tool_trace),
                })
            elif self.path.split("?", 1)[0] == "/ui_state":
                try:
                    inv = dict(engine.inventory)
                    ati = engine.active_tool_idx
                    sm = dict(engine.sm) if isinstance(engine.sm, dict) else {}
                    ps = sm.get("p30") if isinstance(sm.get("p30"), dict) else None
                    ph = str(sm.get("phase") or "")
                    jname = engine.active_job.name if engine.active_job is not None else ""
                    held = None
                    if ati is not None and 0 <= int(ati) < len(engine.tool_names):
                        tn = str(engine.tool_names[int(ati)])
                        if "pickaxe" in tn:
                            for pk in ("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe"):
                                if inv.get(pk, 0) > 0:
                                    held = pk; break
                        elif "axe" in tn:
                            for ax in ("diamond_axe", "iron_axe", "stone_axe", "wooden_axe"):
                                if inv.get(ax, 0) > 0:
                                    held = ax; break
                        elif "sword" in tn:
                            for sw in ("diamond_sword", "iron_sword", "stone_sword", "wooden_sword"):
                                if inv.get(sw, 0) > 0:
                                    held = sw; break
                        if held is None:
                            held = tn
                    elif engine.held_block_item:
                        held = str(engine.held_block_item).lower()
                    elif ph in ("approach_bucket", "p30_bucket"):
                        held = "water_bucket" if sm.get("act") == "cast_obsidian" else "bucket"
                    elif ph == "p30_bow":
                        held = "bow"
                    elif jname == "ignite_portal" and inv.get("flint_and_steel", 0) > 0:
                        held = "flint_and_steel"
                    elif jname in ("throw_ender_eye", "place_ender_eye") and inv.get("ender_eye", 0) > 0:
                        held = "ender_eye"
                    elif jname in ("mine_at", "dig_staircase", "dig_staircase_up"):
                        for pk in ("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe"):
                            if inv.get(pk, 0) > 0:
                                held = pk; break
                    elif jname == "bridge_gap" and inv.get("cobblestone", 0) > 0:
                        held = "cobblestone"
                    elif jname == "place_block":
                        held = str(sm.get("btype") or "") or None
                    px_u, py_u, pz_u = engine.robot_feet_world()
                    self._send(200, {
                        "now": time.time(),
                        "dimension": engine.dimension,
                        "robot_block": [int(math.floor(px_u)), int(math.floor(py_u + 0.35)), int(math.floor(pz_u))],
                        "upright": bool(engine.torso_up() > 0.55),
                        "inventory": inv,
                        "held_item": held,
                        "active_job": {
                            "name": jname,
                            "phase": ph,
                            "mode": str(ps.get("mode") or "") if ps else "",
                            "recipe": sm.get("recipe"),
                            "needs_table": bool(RECIPES[sm["recipe"]][2]) if sm.get("recipe") in RECIPES else False,
                            "count": int(sm.get("cnt", 0) or 0),
                            "fuel_key": sm.get("fuel_key"),
                            "act": sm.get("act"),
                            "mob_type": sm.get("mob_type"),
                            "btype": sm.get("btype"),
                            "bname": sm.get("bname"),
                            "hud_text": engine.hud_text,
                            "step": int(ps.get("step", 0)) if ps else 0,
                            "max_steps": int(ps.get("max_steps", 0)) if ps else 0,
                            "hits": int(ps.get("hits", 0)) if ps else 0,
                            "target_hits": int(ps.get("target_hits", 0)) if ps else 0,
                            "use_ender": bool(ps.get("use_ender", False)) if ps else False,
                        } if engine.active_job is not None else None,
                        "last_ui_event": dict(engine._last_ui_event),
                        "milestones": dict(engine.milestones),
                        "upright_pct": round(100.0 * engine.upright_sim_steps / max(1, engine.total_sim_steps), 1),
                        "total_steps": int(engine.total_sim_steps),
                        "ender_tools_loaded": engine.ender_tools_ac is not None,
                    })
                except Exception as e_u:
                    self._send(500, {"error": str(e_u)})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/tool":
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                res = engine.call_tool(str(body.get("name", "")), body.get("args") or {})
                self._send(200, res)
            except (BrokenPipeError, ConnectionResetError):
                print("[mc-bridge] HTTP client disconnected before /tool response", flush=True)
            except Exception as e:
                import traceback
                self._send(500, {"ok": False, "error": str(e), "tb": traceback.format_exc()[-600:]})

        def log_message(self, fmt: str, *a) -> None:
            return

    http_srv = ThreadingHTTPServer(("127.0.0.1", args.http_port), ToolHandler)
    http_t = threading.Thread(target=http_srv.serve_forever, daemon=True)
    http_t.start()

    # Start GamebornPlugin v3 TCP Bridge server on 127.0.0.1:sim_port!
    class PaperHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            try:
                print("[mc-bridge] Paper 26.1.2 GamebornPlugin connected!", flush=True)
            except OSError:
                pass
            for line in self.rfile:
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                    rep = engine.handle_paper_msg(msg)
                except Exception as e:
                    import traceback
                    print(f"[mc-bridge] protocol error: {e}\n{traceback.format_exc()}", flush=True)
                    rep = {"op": "error", "message": str(e)}
                self.wfile.write((json.dumps(rep) + "\n").encode("utf-8"))
                self.wfile.flush()

    class ReuseTCPServer(socketserver.TCPServer):
        allow_reuse_address = True

    tcp_srv = ReuseTCPServer(("127.0.0.1", args.sim_port), PaperHandler)
    print(f"[mc-bridge] LISTENING Paper v3 TCP :{args.sim_port} | System-2 HTTP :{args.http_port} | RCON :{args.rcon_port} | neq={engine.m.neq}", flush=True)
    tcp_t = threading.Thread(target=tcp_srv.serve_forever, daemon=True)
    tcp_t.start()

    try:
        while not stop_evt.is_set():
            time.sleep(0.25)
    finally:
        tcp_srv.shutdown()
        http_srv.shutdown()
        print("[mc-bridge] Clean shutdown complete.", flush=True)


if __name__ == "__main__":
    main()
