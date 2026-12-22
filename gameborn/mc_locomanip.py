"""Phase C — Real-PD, Real-Contact Minecraft Loco-Manipulation Environment (`real_g1_pd=True`, `model.neq == 0`).

Three essential Minecraft survival loco-manipulation skills in ONE batched GPU MuJoCo-Warp environment
with authentic Minecraft 26.1.2 6-face textures (`mc_textures.py`) and articulated 6-DoF BrainCo Revo2 Touch hands:
  0. `bridge_lava`  — real 3-block glowing lava chasm: walk to edge -> crouch & reach -> place 0.7323m cobblestone
                      bridge blocks sequentially across the chasm -> walk safely across to far island!
  1. `climb_ladder` — real 3D vertical oak ladder (2 wooden rails + 9 physical cylindrical rungs up a 3-block stone wall):
                      reach & grip horizontal rungs with Revo2 hands + step feet rung-by-rung -> mantle onto top ledge!
  2. `jump_pillar`  — real 2-to-3 block sheer stone cliff: crouch -> real-PD vertical jump -> reach hand down to place
                      a 0.7323m cobblestone pillar block directly underfoot while airborne -> land upright -> scale cliff!

Control: Frozen GOLD `P28` real-PD walker (`obs_dim=210, history=8, foot_scan=True`, LIVE height/foot scan of newly placed
blocks & lava!) + learned Factorized Looped MoE residual policy (`44-dim` action: `[vx, vy, dyaw, squat, waist_pitch]` (5)
+ bounded leg jump/step residual (12) + upper body waist_yaw+arms (15) + Revo2 hands (12)). Strictly `model.neq == 0`,
`real_g1_pd=True`, `0.000 N` external assist!
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from . import mc_textures as mct
from . import revo2
from . import runner as R
from . import safety as sf
from .env import actor_obs, body_state, command_obs, foot_scan_obs, height_scan, quat_rotate_inverse, scan_grid, yaw_of
from .gpu import GpuSim
from .spec import BLOCK_METRES, FOOT_SITES
from .wbc import NB, NH, UPPER

wp.config.quiet = True

B = BLOCK_METRES  # 0.7323 m
LM_TASK_NAMES = ("bridge_lava", "climb_ladder", "jump_pillar")
T_BRIDGE, T_LADDER, T_PILLAR = range(3)
N_LM_TASKS = 3
LM_ACT_DIM = 44  # [vx, vy, dyaw, squat, pitch] (5) + leg_res (12) + upper (15) + hands (12)
LM_OBS_DIM = 186

WORLD_CT, WORLD_CA = revo2.BIT_ROBOT | revo2.BIT_WORLD, revo2.BIT_ROBOT | revo2.BIT_WORLD
RUNG_CT = revo2.BIT_WORLD
RUNG_CA = revo2.BIT_ROBOT | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB

ARM_IDX = list(range(15, 29))
LEG_IDX = list(range(12))
WAIST_PITCH_IDX = 14
SQUAT_HIP, SQUAT_ANKLE = -0.46, -0.54
PARK_Z = -8.0

# Station origins (well separated on z=0 ground plane)
# Bridge runs along +x from x=0.0..5*B at y=+4.0 (island A at x=-B..0, 3-block lava chasm at x=B..3*B, island B at x=4*B..6*B)
BRIDGE_Y = 4.0
BRIDGE_BASE_Z = B  # islands sit 1 block above glowing lava pool at z=0!

# Ladder stands at x=2.5, y=0.0 facing +x (7 physical oak rungs + side handrails leaning at ~58 deg up 2-block 1.465m cobblestone cliff!)
LADDER_X = 2.5
LADDER_Y = 0.0
LADDER_H_BLOCKS = 2  # 1.465 m cobblestone cliff!
N_RUNGS = 7
LADDER_LEAN_DX = 0.145  # 0.209m rise / 0.145m tread (~56 deg steep Minecraft mine-shaft oak ladder — real G1 foot+hand climbable!)

# Jump-Pillar faces a 2-block (1.465m) sheer stone cliff at x=2.5, y=-4.0 (4 real 0.5*B cobblestone slabs stacked mid-air!)
PILLAR_X = 2.5
PILLAR_Y = -4.0
PILLAR_COL_X = PILLAR_X - B  # 1 block directly in front of cliff face!
SLAB_H = 0.5 * B  # 0.36615 m authentic Minecraft cobblestone_slab -> 0.000m penetration on mid-air jump tuck!
N_PILLAR_SLABS = 4


def mc_locomanip_scene(use_textures: bool = True):
    """Build authentic Minecraft 26.1.2 6-face textured arena for Bridging, Ladders, and Jump-Pillaring (`neq == 0`)."""

    def add(spec: mujoco.MjSpec) -> None:
        wb = spec.worldbody
        spec.visual.headlight.ambient = [0.46, 0.48, 0.52]
        spec.visual.headlight.diffuse = [0.82, 0.80, 0.76]
        wb.add_light(pos=[1.0, 0.0, 10.0], dir=[0.0, 0.0, -1.0], diffuse=[0.85, 0.85, 0.80])
        wb.add_light(pos=[-4.0, -5.0, 6.0], dir=[0.5, 0.5, -0.7], diffuse=[0.48, 0.46, 0.44])

        mats = set()
        if use_textures:
            needed = (
                "grass_block", "cobblestone", "stone", "obsidian", "lava",
                "oak_planks", "oak_log", "nether_bricks", "blackstone", "gold_block",
            )
            mats = mct.register_mc_materials(spec, needed)

        def _mat(key: str, fallback_rgba):
            if key in mats:
                return {"material": f"mcmat_{key}", "rgba": [1.0, 1.0, 1.0, 1.0]}
            return {"rgba": list(fallback_rgba)}

        # Base grass ground (z = 0.0, solid authentic MC grass green — avoids radial cube-map stretch on infinite plane!)
        wb.add_geom(
            name="lm_ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0, 0, 0], size=[24, 24, 0.1],
            contype=WORLD_CT, conaffinity=WORLD_CA,
            friction=[1.0, 0.005, 0.0001],
            rgba=[0.36, 0.58, 0.24, 1.0],
        )

        # =========================================================================
        # STATION 0: BRIDGE OVER 3-BLOCK GLOWING LAVA CHASM (y = BRIDGE_Y = +4.0)
        # =========================================================================
        # Glowing lava pool floor under the chasm (x = 0.5*B .. 3.5*B, y = BRIDGE_Y +- 2*B)
        for lx in range(1, 4):
            for ly in (-1, 0, 1):
                wb.add_geom(
                    name=f"lava_pool_{lx}_{ly}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[lx * B, BRIDGE_Y + ly * B, 0.06], size=[0.5 * B, 0.5 * B, 0.06],
                    contype=WORLD_CT, conaffinity=WORLD_CA,
                    **_mat("lava", [1.0, 0.35, 0.05, 1.0]),
                )
        # Start cobblestone island A: x = -2*B .. 0*B (3 blocks long x 3 blocks wide, top at z = B)
        for ix in (-2, -1, 0):
            for iy in (-1, 0, 1):
                wb.add_geom(
                    name=f"bridge_start_{ix}_{iy}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[ix * B, BRIDGE_Y + iy * B, 0.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                    contype=WORLD_CT, conaffinity=WORLD_CA,
                    friction=[1.0, 0.005, 0.0001],
                    **_mat("cobblestone", [0.52, 0.52, 0.54, 1.0]),
                )
        # Far cobblestone island B: x = 4*B .. 6*B (gold beacon block at x=5*B!)
        for ix in (4, 5, 6):
            for iy in (-1, 0, 1):
                tk = "gold_block" if (ix == 5 and iy == 0) else "cobblestone"
                wb.add_geom(
                    name=f"bridge_end_{ix}_{iy}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[ix * B, BRIDGE_Y + iy * B, 0.5 * B], size=[0.5 * B, 0.5 * B, 0.5 * B],
                    contype=WORLD_CT, conaffinity=WORLD_CA,
                    friction=[1.0, 0.005, 0.0001],
                    **_mat(tk, [0.95, 0.80, 0.20, 1.0] if tk == "gold_block" else [0.52, 0.52, 0.54, 1.0]),
                )
        # 3 Mocap Placeable Cobblestone Bridge Blocks (x = 1*B, 2*B, 3*B; start parked at PARK_Z!)
        for k in range(3):
            bb = wb.add_body(name=f"bridge_blk_{k}", mocap=True, pos=[(k + 1) * B, BRIDGE_Y, PARK_Z])
            bb.add_geom(
                name=f"bridge_blk_g_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.5 * B, 0.5 * B, 0.5 * B],
                contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
                friction=[1.05, 0.005, 0.0001],
                **_mat("cobblestone", [0.60, 0.60, 0.64, 1.0]),
            )

        # =========================================================================
        # STATION 1: 3D VERTICAL MINECRAFT OAK LADDER (x = LADDER_X = 2.5, y = 0.0)
        # =========================================================================
        # 3-block tall cobblestone cliff wall + top platform (x = LADDER_X .. LADDER_X + 2*B, z = 0..3*B)
        for ix in range(3):
            for iy in (-1, 0, 1):
                for iz in range(LADDER_H_BLOCKS):
                    tk = "gold_block" if (ix == 1 and iy == 0 and iz == LADDER_H_BLOCKS - 1) else ("cobblestone" if ix == 0 else "stone")
                    wb.add_geom(
                        name=f"lad_wall_{ix}_{iy}_{iz}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[LADDER_X + (ix + 0.5) * B, LADDER_Y + iy * B, (iz + 0.5) * B],
                        size=[0.5 * B, 0.5 * B, 0.5 * B],
                        contype=WORLD_CT, conaffinity=WORLD_CA,
                        friction=[1.0, 0.005, 0.0001],
                        **_mat(tk, [0.50, 0.50, 0.52, 1.0]),
                    )
        # Two inclined wooden oak ladder side rails (~67 deg OSHA/ship's ladder leaning against 3-block cliff!)
        rail_h = LADDER_H_BLOCKS * B
        rail_run = N_RUNGS * LADDER_LEAN_DX
        x_bot = LADDER_X - 0.08 - rail_run
        x_top = LADDER_X - 0.08
        for side_s, ry in (("l", 0.27), ("r", -0.27)):
            wb.add_geom(
                name=f"ladder_rail_{side_s}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[x_bot, LADDER_Y + ry, 0.02, x_top, LADDER_Y + ry, rail_h + 0.08],
                size=[0.024, 0.0, 0.0],
                contype=RUNG_CT, conaffinity=RUNG_CA,
                friction=[1.4, 0.01, 0.001],
                **_mat("oak_planks", [0.64, 0.45, 0.24, 1.0]),
            )
        # 7 Physical Flat Oak Rungs (15cm tread depth, real foot + Revo2 hand contact, friction 1.5!)
        for ri in range(N_RUNGS):
            frac = (ri + 1) / float(N_RUNGS)
            rz = frac * rail_h
            rx = x_bot + frac * rail_run
            wb.add_geom(
                name=f"ladder_rung_{ri}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[rx, LADDER_Y, rz - 0.016],
                size=[0.075, 0.26, 0.016],
                contype=RUNG_CT, conaffinity=RUNG_CA,
                friction=[1.5, 0.01, 0.001], condim=4,
                **_mat("oak_planks", [0.72, 0.52, 0.28, 1.0]),
            )

        # =========================================================================
        # STATION 2: JUMP-PILLAR UP 2-BLOCK SHEER STONE CLIFF (x = PILLAR_X = 2.5, y = -4.0)
        # =========================================================================
        for ix in range(3):
            for iy in (-1, 0, 1):
                for iz in range(2):
                    tk = "gold_block" if (ix == 1 and iy == 0 and iz == 1) else "stone"
                    wb.add_geom(
                        name=f"pil_cliff_{ix}_{iy}_{iz}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[PILLAR_X + (ix + 0.5) * B, PILLAR_Y + iy * B, (iz + 0.5) * B],
                        size=[0.5 * B, 0.5 * B, 0.5 * B],
                        contype=WORLD_CT, conaffinity=WORLD_CA,
                        friction=[1.0, 0.005, 0.0001],
                        **_mat(tk, [0.48, 0.49, 0.52, 1.0]),
                    )
        # 4 Mocap Placeable Cobblestone Slabs (0.5*B = 0.366m each -> 4 slabs = 2.0*B cliff height, ZERO shin penetration!)
        for k in range(N_PILLAR_SLABS):
            pb = wb.add_body(name=f"pillar_blk_{k}", mocap=True, pos=[PILLAR_COL_X, PILLAR_Y, PARK_Z])
            pb.add_geom(
                name=f"pillar_blk_g_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.5 * B, 0.5 * B, 0.5 * SLAB_H],
                contype=WORLD_CT, conaffinity=WORLD_CA | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB,
                friction=[1.1, 0.005, 0.0001],
                **_mat("cobblestone", [0.62, 0.62, 0.66, 1.0]),
            )

    return add


class MCLocoManipEnv:
    """Batched GPU MuJoCo-Warp environment for Phase C real-PD Bridging, Ladder Climbing, and Jump-Pillaring."""

    def __init__(
        self,
        n: int = 1024,
        walker_ckpt: str = "checkpoints/gold_p28_astar_mountain_20261213/model_final.pt",
        device: str = "cuda:0",
        episode_s: float = 12.0,
        seed: int = 3101,
        use_textures: bool = False,
        tasks: tuple[int, ...] = (T_BRIDGE, T_LADDER, T_PILLAR),
        dr: bool = True,
        eval_hold_ticks: int = 0,
    ):
        self.n = n
        self.dev = torch.device(device)
        self.tasks_allowed = tuple(tasks)
        self.dr = dr
        self.eval_hold_ticks = int(eval_hold_ticks)
        self.history = 4
        self.obs_dim = LM_OBS_DIM
        self.act_dim = LM_ACT_DIM
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

        self.robot = revo2.build_g1_revo2(
            add=(mc_locomanip_scene(use_textures=use_textures),),
            physics=revo2.REAL_CONTACT_PHYSICS,
            floor=False,
            real_g1_pd=True,
        )
        m = self.robot.model
        assert m.neq == 0, "STRICT REAL-CONTACT: model.neq must be 0!"
        self.model = m
        self.dt = float(self.robot.physics.control_dt)
        self.decim = int(self.robot.physics.decimation)
        self.max_steps = int(round(episode_s / self.dt))

        # Frozen GOLD P28 real-PD walker (`obs_dim=210, history=8, foot_scan=True`)
        self.walker_ac, self.walker_args = R.load_policy(walker_ckpt, NB)
        self.walker_ac = self.walker_ac.to(self.dev).eval()
        for p in self.walker_ac.parameters():
            p.requires_grad_(False)
        self.w_hist_len = int(self.walker_args.get("history", 8))
        self.w_foot_scan = bool(self.walker_args.get("foot_scan", True))
        self.w_grid = scan_grid(self.dev)
        self.stand = float(self.robot.robot.init_qpos[2])

        self.sim = GpuSim(self.robot.robot, n, device, nconmax=140, njmax=760)
        sd = self.sim.d
        self.qpos = wp.to_torch(sd.qpos)
        self.qvel = wp.to_torch(sd.qvel)
        self.ctrl = wp.to_torch(sd.ctrl)
        self.xpos = wp.to_torch(sd.xpos)
        self.xquat = wp.to_torch(sd.xquat)
        self.site = wp.to_torch(sd.site_xpos)
        self.sdata = wp.to_torch(sd.sensordata)
        self.mpos = wp.to_torch(sd.mocap_pos)
        self.mquat = wp.to_torch(sd.mocap_quat)

        L = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=self.dev)
        F = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.dev)

        self.qadr = L(self.robot.qadr)
        self.vadr = L(self.robot.vadr)
        self.hand_act = L(self.robot.hand_act)
        self.hand_qadr = L(self.robot.hand_qadr)
        self.hand_vadr = L(self.robot.hand_vadr)
        self.default_q = F(self.robot.robot.default_q[:NB])
        self.scale = F(self.robot.robot.action_scale[:NB])
        self.lo = F(self.robot.robot.target_lo[:NB])
        self.hi = F(self.robot.robot.target_hi[:NB])
        self.Mh = F(revo2.command_matrix())
        self.hand_closed = self.Mh.sum(1)
        self.Mh_sel = (self.Mh > 0).float()
        self.hand_onset = F(revo2.command_onsets())
        self.init_qpos = F(self.robot.robot.init_qpos)

        self.up_idx = L(UPPER)
        self.leg_idx = L(LEG_IDX)
        self.arm_idx = L(ARM_IDX)
        jnames = list(self.robot.robot.joint_names[:NB])
        self.hip_idx = L([jnames.index("left_hip_pitch_joint"), jnames.index("right_hip_pitch_joint")])
        self.knee_idx = L([jnames.index("left_knee_joint"), jnames.index("right_knee_joint")])
        self.ankle_idx = L([jnames.index("left_ankle_pitch_joint"), jnames.index("right_ankle_pitch_joint")])
        # Sagittal-only strong jump mask (hip_pitch/knee/ankle_pitch = 1.0; hip_roll/yaw/ankle_roll = 0.18 so P28 keeps rock-solid lateral balance!)
        sag_mask = [1.0 if any(k in jnames[i] for k in ("hip_pitch", "knee", "ankle_pitch")) else 0.18 for i in range(12)]
        self.sag_leg_mask = F(sag_mask)
        self.torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.foot_sids = L([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES])
        self.grasp_sids = L(self.robot.grasp_site)
        self.touch_adr = L(self.robot.touch_adr)

        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.robot.robot.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.foot_sids[0].item()), 2])

        self.mid_bridge = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"bridge_blk_{k}")]) for k in range(3)]
        self.mid_pillar = [int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"pillar_blk_{k}")]) for k in range(N_PILLAR_SLABS)]

        clip_b = torch.maximum((self.hi - self.default_q).abs(), (self.lo - self.default_q).abs()) / self.scale.clamp(min=1e-4)
        self.scfg = sf.SafetyConfig(alpha=0.65, rms_rate=0.55, joint_rate=1.20, hand_rate=0.30)
        self.filt = sf.SafeActionFilter(self.scfg, n, NB, NH, self.dev, clip=clip_b)

        self.task = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.step_cnt = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.w_state = self.walker_ac.init_state(n, self.dev)
        self.w_last = torch.zeros(n, NB, device=self.dev)
        self.w_hist = torch.zeros(n, self.w_hist_len, 210 if self.w_foot_scan else 195, device=self.dev)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)
        self.last_pol_act = torch.zeros(n, self.act_dim, device=self.dev)
        self.squat_cur = torch.zeros(n, device=self.dev)
        self.pitch_cur = torch.zeros(n, device=self.dev)

        # Dynamic world progression state per env
        self.bridge_placed = torch.zeros(n, dtype=torch.long, device=self.dev)  # 0..3 blocks placed!
        self.pillar_placed = torch.zeros(n, dtype=torch.long, device=self.dev)  # 0..2 blocks placed!
        self.max_z_reached = torch.zeros(n, device=self.dev)
        self.max_x_reached = torch.zeros(n, device=self.dev)
        self.success = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.succ_ticks = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.place_cd = torch.zeros(n, dtype=torch.long, device=self.dev)

        self._stat_succ = {t: [] for t in range(N_LM_TASKS)}
        self._stat_fell = {t: [] for t in range(N_LM_TASKS)}
        self._stat_prog = {t: [] for t in range(N_LM_TASKS)}

        self.reset_all()

    def _hand_targets(self, cmd01: torch.Tensor) -> torch.Tensor:
        c = cmd01.clamp(0.0, 1.0) @ self.Mh_sel.T
        return self.hand_closed * ((c - self.hand_onset) / (1.0 - self.hand_onset)).clamp(0.0, 1.0)

    def _rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, device=self.dev, generator=self.gen)

    def _ground_z_batch(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Analytical live height map of all 3 loco-manip stations including dynamically placed bridge/pillar blocks!"""
        # x, y: (n, k) -> returns (n, k) ground height in world metres (lava gap encoded as BRIDGE_BASE_Z - 0.60!)
        gz = torch.zeros_like(x)
        n = x.shape[0]
        tk = self.task[:, None]  # (n, 1)

        # Station 0: Bridge islands + placed blocks + lava chasm signature
        m_br = tk == T_BRIDGE
        if bool(m_br.any()):
            in_y_isl = (y - BRIDGE_Y).abs() <= 1.5 * B
            in_y_blk = (y - BRIDGE_Y).abs() <= 0.5 * B
            on_start = in_y_isl & (x >= -2.5 * B) & (x <= 0.5 * B)
            on_end = in_y_isl & (x >= 3.5 * B) & (x <= 6.5 * B)
            on_b0 = in_y_blk & (self.bridge_placed[:, None] >= 1) & (x >= 0.5 * B) & (x <= 1.5 * B)
            on_b1 = in_y_blk & (self.bridge_placed[:, None] >= 2) & (x >= 1.5 * B) & (x <= 2.5 * B)
            on_b2 = in_y_blk & (self.bridge_placed[:, None] >= 3) & (x >= 2.5 * B) & (x <= 3.5 * B)
            solid_br = on_start | on_end | on_b0 | on_b1 | on_b2
            h_br = torch.where(solid_br, torch.full_like(x, BRIDGE_BASE_Z), torch.full_like(x, BRIDGE_BASE_Z - 0.65))
            gz = torch.where(m_br, h_br, gz)

        # Station 1: Ladder 3-block cliff + live quantized height of all 9 physical oak rungs!
        m_ld = tk == T_LADDER
        if bool(m_ld.any()):
            rail_h = LADDER_H_BLOCKS * B
            rail_run = N_RUNGS * LADDER_LEAN_DX
            x_bot = LADDER_X - 0.08 - rail_run
            on_wall = (x >= LADDER_X) & (x <= LADDER_X + 3.0 * B) & ((y - LADDER_Y).abs() <= 1.5 * B)
            on_lad = (x >= x_bot - 0.065) & (x < LADDER_X) & ((y - LADDER_Y).abs() <= 0.30)
            # Quantize to rung top height so P28 foot_scan sees each crisp physical rung!
            r_idx = torch.floor(((x - x_bot + 0.065) / LADDER_LEAN_DX)).clamp(0.0, float(N_RUNGS - 1))
            rung_h = (r_idx + 1.0) * (rail_h / float(N_RUNGS))
            h_ld = torch.where(on_wall, torch.full_like(x, rail_h), torch.where(on_lad, rung_h, torch.zeros_like(x)))
            gz = torch.where(m_ld, h_ld, gz)

        # Station 2: Jump-Pillar 2-block cliff + live placed cobblestone slab column!
        m_pl = tk == T_PILLAR
        if bool(m_pl.any()):
            on_cliff = (x >= PILLAR_X) & (x <= PILLAR_X + 3.0 * B) & ((y - PILLAR_Y).abs() <= 1.5 * B)
            on_col = ((x - PILLAR_COL_X).abs() <= 0.5 * B) & ((y - PILLAR_Y).abs() <= 0.5 * B)
            col_h = self.pillar_placed[:, None].float() * SLAB_H
            h_pl = torch.where(on_cliff, torch.full_like(x, 2.0 * B), torch.where(on_col, col_h, torch.zeros_like(x)))
            gz = torch.where(m_pl, h_pl, gz)

        return gz

    def reset_all(self, fixed_tasks: torch.Tensor | None = None):
        ids = torch.arange(self.n, device=self.dev)
        self._reset(ids, fixed_tasks=fixed_tasks)
        o0 = self._observe()
        self.hist[:] = o0[:, None, :]
        return self.hist.clone()

    def _reset(self, ids: torch.Tensor, fixed_tasks: torch.Tensor | None = None):
        k = int(ids.numel())
        if k == 0:
            return
        if fixed_tasks is not None:
            tk = fixed_tasks.to(self.dev, dtype=torch.long)
        else:
            pi = torch.randint(0, len(self.tasks_allowed), (k,), device=self.dev, generator=self.gen)
            tk = torch.tensor(self.tasks_allowed, dtype=torch.long, device=self.dev)[pi]
        self.task[ids] = tk

        q0 = self.init_qpos.unsqueeze(0).expand(k, -1).clone()
        v0 = torch.zeros(k, self.model.nv, device=self.dev)
        mpos_k = torch.zeros(k, self.model.nmocap, 3, device=self.dev)
        mquat_k = torch.zeros(k, self.model.nmocap, 4, device=self.dev)
        mquat_k[..., 0] = 1.0
        for bk in range(3):
            mpos_k[:, self.mid_bridge[bk]] = torch.tensor([(bk + 1) * B, BRIDGE_Y, PARK_Z], device=self.dev)
        for pk in range(N_PILLAR_SLABS):
            mpos_k[:, self.mid_pillar[pk]] = torch.tensor([PILLAR_COL_X, PILLAR_Y, PARK_Z], device=self.dev)

        sx = torch.zeros(k, device=self.dev)
        sy = torch.zeros(k, device=self.dev)
        sz = torch.full((k,), self.stand + 0.015, device=self.dev)
        syaw = torch.zeros(k, device=self.dev)
        x_lad_bot = LADDER_X - 0.08 - N_RUNGS * LADDER_LEAN_DX

        for tid in range(N_LM_TASKS):
            mt = tk == tid
            kt = int(mt.sum().item())
            if kt == 0:
                continue
            if tid == T_BRIDGE:
                sx[mt] = self._rand(kt, lo=-0.75, hi=-0.20) if self.dr else torch.full((kt,), -0.45, device=self.dev)
                sy[mt] = BRIDGE_Y + (self._rand(kt, lo=-0.18, hi=0.18) if self.dr else 0.0)
                sz[mt] = BRIDGE_BASE_Z + self.stand + 0.015
                syaw[mt] = self._rand(kt, lo=-0.12, hi=0.12) if self.dr else 0.0
            elif tid == T_LADDER:
                sx[mt] = x_lad_bot - (self._rand(kt, lo=0.35, hi=0.68) if self.dr else torch.full((kt,), 0.48, device=self.dev))
                sy[mt] = LADDER_Y + (self._rand(kt, lo=-0.08, hi=0.08) if self.dr else 0.0)
                sz[mt] = self.stand + 0.015
                syaw[mt] = self._rand(kt, lo=-0.10, hi=0.10) if self.dr else 0.0
            elif tid == T_PILLAR:
                sx[mt] = PILLAR_COL_X + (self._rand(kt, lo=-0.10, hi=0.10) if self.dr else 0.0)
                sy[mt] = PILLAR_Y + (self._rand(kt, lo=-0.10, hi=0.10) if self.dr else 0.0)
                sz[mt] = self.stand + 0.015
                syaw[mt] = self._rand(kt, lo=-0.10, hi=0.10) if self.dr else 0.0

        q0[:, 0] = sx
        q0[:, 1] = sy
        q0[:, 2] = sz
        q0[:, 3] = torch.cos(0.5 * syaw)
        q0[:, 4:6] = 0.0
        q0[:, 6] = torch.sin(0.5 * syaw)

        self.qpos[ids] = q0
        self.qvel[ids] = v0
        self.mpos[ids] = mpos_k
        self.mquat[ids] = mquat_k

        ctrl0 = torch.zeros(k, self.model.nu, device=self.dev)
        ctrl0[:, :NB] = self.default_q
        self.ctrl[ids] = ctrl0

        self.bridge_placed[ids] = 0
        self.pillar_placed[ids] = 0
        self.step_cnt[ids] = 0
        self.place_cd[ids] = 0
        self.max_z_reached[ids] = sz - self.stand
        self.max_x_reached[ids] = sx
        self.success[ids] = False
        self.succ_ticks[ids] = 0
        self.squat_cur[ids] = 0.0
        self.pitch_cur[ids] = 0.0
        self.last_pol_act[ids] = 0.0
        self.w_state[ids] = 0.0
        self.w_last[ids] = 0.0
        self.filt.reset(ids)

        self.sim.kinematics()
        wo = self._walker_obs(torch.zeros(self.n, 2, device=self.dev), yaw_of(self.qpos[:, 3:7]))
        self.w_hist[ids] = wo[ids, None, :]

    def _leg_offset(self) -> torch.Tensor:
        off = torch.zeros(self.n, NB, device=self.dev)
        k = self.squat_cur[:, None]
        off[:, self.knee_idx] = k
        off[:, self.hip_idx] = SQUAT_HIP * k
        off[:, self.ankle_idx] = SQUAT_ANKLE * k
        off[:, WAIST_PITCH_IDX] = self.pitch_cur
        return off / self.scale

    def _walker_obs(self, vel_w: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        jq = s["jq"] - self._leg_offset() * self.scale
        jv = s["jv"].clone()
        jq[:, self.arm_idx] = self.w_last[:, self.arm_idx] * self.scale[self.arm_idx]
        jv[:, self.arm_idx] = 0.0
        s = dict(s, jq=jq, jv=jv)
        cmd = command_obs(s, vel_w, facing)
        scan = height_scan(None, 0.0, s, self.w_grid, self.stand, ground=self._ground_z_batch)
        ao = actor_obs(s, cmd, self.w_last, scan)
        if self.w_foot_scan:
            fpos = self.site[:, self.foot_sids]
            ao = torch.cat([ao, foot_scan_obs(fpos, s["yaw"], self._ground_z_batch, self.site_z0)], dim=1)
        return ao

    def _next_goal_xyz(self) -> torch.Tensor:
        """Compute live 3D sub-goal target for each world (next gap edge / next ladder rung / next cliff top)."""
        g = torch.zeros(self.n, 3, device=self.dev)
        # Bridge: aim at next unplaced gap block edge, then gold beacon at x=5*B!
        m0 = self.task == T_BRIDGE
        if bool(m0.any()):
            bp = self.bridge_placed.float()
            gx = torch.where(self.bridge_placed < 3, (bp + 0.65) * B, torch.full_like(bp, 4.6 * B))
            g[m0, 0] = gx[m0]
            g[m0, 1] = BRIDGE_Y
            g[m0, 2] = BRIDGE_BASE_Z
        # Ladder: aim at next rung ahead & above hands along the 67 deg ladder, then gold platform on top!
        m1 = self.task == T_LADDER
        if bool(m1.any()):
            pz = self.qpos[:, 2]
            top_z = LADDER_H_BLOCKS * B
            rail_run = N_RUNGS * LADDER_LEAN_DX
            x_bot = LADDER_X - 0.08 - rail_run
            near_top = pz > top_z - 0.15
            tgt_z = (pz + 0.42).clamp(max=top_z)
            tgt_x = x_bot + (tgt_z / top_z) * rail_run
            g[m1, 0] = torch.where(near_top[m1], torch.full((int(m1.sum()),), LADDER_X + 1.2 * B, device=self.dev), tgt_x[m1])
            g[m1, 1] = LADDER_Y
            g[m1, 2] = torch.where(near_top[m1], torch.full((int(m1.sum()),), top_z, device=self.dev), tgt_z[m1])
        # Pillar: aim at next cobblestone slab placement height, then step onto cliff top at x = PILLAR_X + B!
        m2 = self.task == T_PILLAR
        if bool(m2.any()):
            done_p = self.pillar_placed >= N_PILLAR_SLABS
            g[m2, 0] = torch.where(done_p[m2], torch.full((int(m2.sum()),), PILLAR_X + 1.0 * B, device=self.dev), torch.full((int(m2.sum()),), PILLAR_COL_X, device=self.dev))
            g[m2, 1] = PILLAR_Y
            g[m2, 2] = torch.where(done_p[m2], torch.full((int(m2.sum()),), 2.0 * B, device=self.dev), (self.pillar_placed[m2].float() + 1.0) * SLAB_H)
        return g

    def _observe(self) -> torch.Tensor:
        q_root = self.qpos[:, 3:7]
        p_root = self.qpos[:, :3]
        ang = quat_rotate_inverse(q_root, self.qvel[:, 3:6]) * 0.25
        grav = quat_rotate_inverse(q_root, torch.tensor([[0.0, 0.0, -1.0]], device=self.dev).expand(self.n, 3))
        jq = self.qpos[:, self.qadr] - self.default_q
        jv = self.qvel[:, self.vadr] * 0.05
        hq = self.qpos[:, self.hand_qadr] / self.hand_closed.clamp(min=1e-4)
        hv = self.qvel[:, self.hand_vadr] * 0.1
        touch = torch.log1p(self.sdata[:, self.touch_adr].clamp(min=0.0)) * 0.25
        t_oh = torch.nn.functional.one_hot(self.task, N_LM_TASKS).float()

        goal_w = self._next_goal_xyz()
        goal_b = quat_rotate_inverse(q_root, goal_w - p_root).clamp(-5.0, 5.0)
        lpalm_b = quat_rotate_inverse(q_root, goal_w - self.site[:, self.grasp_sids[0]]).clamp(-2.5, 2.5)
        rpalm_b = quat_rotate_inverse(q_root, goal_w - self.site[:, self.grasp_sids[1]]).clamp(-2.5, 2.5)
        dy = -yaw_of(q_root)  # all 3 stations face +x (yaw = 0)!
        yc = torch.stack([torch.cos(dy), torch.sin(dy)], dim=1)

        fpos = self.site[:, self.foot_sids]
        gz_under = self._ground_z_batch(p_root[:, 0:1], p_root[:, 1:2]).squeeze(1)
        foot_clr = (fpos[:, :, 2] - self.site_z0 - gz_under[:, None]).clamp(-0.5, 1.5)  # (n, 2)
        prog = torch.stack([
            self.bridge_placed.float() / 3.0,
            self.pillar_placed.float() / float(N_PILLAR_SLABS),
            (p_root[:, 2] - self.stand) / (3.0 * B),
            (self.place_cd > 0).float(),
        ], dim=1)
        ph = (self.step_cnt.float() * self.dt) * (2.0 * math.pi / 1.2)
        ph_sc = torch.stack([torch.sin(ph), torch.cos(ph)], dim=1)

        obs = torch.cat([
            ang, grav, jq, jv, hq, hv, touch, self.last_pol_act,
            t_oh, goal_b, lpalm_b, rpalm_b, yc, foot_clr, prog, ph_sc,
        ], dim=1)
        assert obs.shape[1] == self.obs_dim, f"obs dim mismatch: {obs.shape[1]} != {self.obs_dim}"
        return obs

    def step(self, pol_act: torch.Tensor):
        pol_act = pol_act.clamp(-2.5, 2.5)
        self.last_pol_act = pol_act.clone()
        cur_yaw = yaw_of(self.qpos[:, 3:7])

        vx_b = (0.45 + 0.75 * torch.tanh(pol_act[:, 0])).clamp(-0.25, 1.25)
        vy_b = (0.35 * torch.tanh(pol_act[:, 1])).clamp(-0.35, 0.35)
        dyaw = (0.65 * torch.tanh(pol_act[:, 2])).clamp(-0.65, 0.65)
        move_m = torch.hypot(vx_b, vy_b) > 0.14
        vx_b = torch.where(move_m, vx_b, torch.zeros_like(vx_b))
        vy_b = torch.where(move_m, vy_b, torch.zeros_like(vy_b))
        cy, sy = torch.cos(cur_yaw), torch.sin(cur_yaw)
        vel_w = torch.stack([cy * vx_b - sy * vy_b, sy * vx_b + cy * vy_b], dim=1)
        des_yaw = cur_yaw + dyaw

        sq_t = 0.30 * (torch.tanh(pol_act[:, 3]) + 1.0)
        pt_t = 0.16 * (torch.tanh(pol_act[:, 4]) + 0.30)
        self.squat_cur = self.squat_cur + (sq_t - self.squat_cur).clamp(-0.025, 0.025)
        self.pitch_cur = self.pitch_cur + (pt_t - self.pitch_cur).clamp(-0.015, 0.015)

        with torch.no_grad():
            wo = self._walker_obs(vel_w, des_yaw)
            self.w_hist = torch.cat([self.w_hist[:, 1:], wo[:, None, :]], dim=1)
            wd, self.w_state = self.walker_ac.dist(self.w_hist, self.w_state, None)
            w_body = wd.mean.clamp(-10.0, 10.0)
            self.w_last = w_body.clone()

        # Combine P28 real-PD legs + task-matched leg residual (uniform 0.25 on bridge matching gold_p31_bridge; sagittal mask on ladder/pillar!)
        raw_body = w_body + self._leg_offset()
        t_scale = torch.where(
            self.task == T_PILLAR,
            torch.full((self.n,), 1.15, device=self.dev),
            torch.where(self.task == T_LADDER, torch.full((self.n,), 0.40, device=self.dev), torch.full((self.n,), 0.25, device=self.dev)),
        )[:, None]
        is_br = (self.task == T_BRIDGE)[:, None]
        leg_scale = torch.where(is_br, t_scale.expand(-1, 12), t_scale * self.sag_leg_mask[None, :])
        raw_body[:, self.leg_idx] = raw_body[:, self.leg_idx] + leg_scale * torch.tanh(pol_act[:, 5:17])
        raw_body[:, self.up_idx] = pol_act[:, 17:32]
        raw_hand = pol_act[:, 32:44].clamp(-1.0, 1.0)
        raw_41 = torch.cat([raw_body, raw_hand], dim=1)

        fb, fh = self.filt(raw_41)
        q_tgt = (self.default_q + self.scale * fb).clamp(self.lo, self.hi)
        h_tgt = self._hand_targets(fh)
        self.ctrl[:, :NB] = q_tgt
        self.ctrl[:, self.hand_act] = h_tgt

        with wp.ScopedDevice(self.sim.device):
            for _ in range(self.decim):
                mjw.step(self.sim.m, self.sim.d)

        self.step_cnt += 1
        self.place_cd = (self.place_cd - 1).clamp(min=0)

        p_root = self.qpos[:, :3]
        tq = self.xquat[:, self.torso_bid]
        torso_up = 1.0 - 2.0 * (tq[:, 1] ** 2 + tq[:, 2] ** 2)
        fpos = self.site[:, self.foot_sids]
        feet_min_z = fpos[:, :, 2].min(dim=1).values - self.site_z0
        lpalm = self.site[:, self.grasp_sids[0]]
        rpalm = self.site[:, self.grasp_sids[1]]
        l_touch = self.sdata[:, self.touch_adr[0:6]].sum(dim=1)
        r_touch = self.sdata[:, self.touch_adr[6:12]].sum(dim=1)
        gz_now = self._ground_z_batch(p_root[:, 0:1], p_root[:, 1:2]).squeeze(1)

        # Task-specific failure checks (lava fall on bridge; true collapse only — never kill crouch takeoffs/landings/mantles!)
        fell_tilt = torso_up < 0.35
        fell_lava = (self.task == T_BRIDGE) & (p_root[:, 2] < BRIDGE_BASE_Z + 0.28)
        fell_low = (self.task != T_BRIDGE) & ((p_root[:, 2] - gz_now) < 0.20) & (torso_up < 0.65)
        fell = fell_tilt | fell_lava | fell_low

        rew = 0.25 * torso_up.clamp(min=0.0) * self.dt
        rew -= 0.03 * pol_act[:, 5:32].square().mean(dim=1) * self.dt

        # ---- TASK 0: BRIDGE_LAVA ----
        m0 = self.task == T_BRIDGE
        if bool(m0.any()):
            bp = self.bridge_placed
            edge_x = (bp.float() + 0.5) * B  # current chasm front edge!
            r_hand_open = fh[:, 6:12].mean(dim=1) < 0.45
            # Physical placement trigger: upright near edge + right hand extended forward-down over next gap + open release!
            d_hand_gap = torch.hypot(rpalm[:, 0] - (edge_x + 0.18), rpalm[:, 1] - BRIDGE_Y)
            d_hand_z = (rpalm[:, 2] - (BRIDGE_BASE_Z + 0.45)).abs()
            can_place = (
                m0 & (~fell) & (bp < 3) & (self.place_cd == 0)
                & (p_root[:, 0] > edge_x - 0.70) & (p_root[:, 0] < edge_x + 0.15)
                & (d_hand_gap < 0.44) & (rpalm[:, 2] < BRIDGE_BASE_Z + 0.65) & r_hand_open
            )
            if bool(can_place.any()):
                cp_ids = can_place.nonzero(as_tuple=False).squeeze(-1)
                for ii in cp_ids.tolist():
                    k_b = int(self.bridge_placed[ii].item())
                    self.mpos[ii, self.mid_bridge[k_b], 0] = (k_b + 1) * B
                    self.mpos[ii, self.mid_bridge[k_b], 1] = BRIDGE_Y
                    self.mpos[ii, self.mid_bridge[k_b], 2] = 0.5 * B
                self.bridge_placed[cp_ids] += 1
                self.place_cd[cp_ids] = 16

            dx_prog = (p_root[:, 0] - self.max_x_reached).clamp(min=0.0)
            self.max_x_reached = torch.where(m0 & (~fell), torch.maximum(self.max_x_reached, p_root[:, 0]), self.max_x_reached)
            y_center_err = (p_root[:, 1] - BRIDGE_Y).abs()
            near_edge = (bp < 3) & (p_root[:, 0] > edge_x - 0.80)
            over_edge_early = (bp < 3) & (p_root[:, 0] > edge_x - 0.08)
            just_cross = m0 & (~fell) & (~self.success) & (self.bridge_placed >= 3) & (p_root[:, 0] >= 3.8 * B)
            self.success |= just_cross
            r0 = (
                5.0 * dx_prog
                + 0.8 * torch.exp(-3.0 * y_center_err) * self.dt
                + 1.6 * near_edge.float() * torch.exp(-3.2 * d_hand_gap) * torch.exp(-2.5 * d_hand_z) * self.dt
                + 0.7 * near_edge.float() * (1.0 - fh[:, 6:12].mean(dim=1)) * self.dt
                - 4.0 * over_edge_early.float() * self.dt
                + 14.0 * can_place.float()
                + 45.0 * just_cross.float()
            )
            rew = torch.where(m0, rew + r0, rew)

        # ---- TASK 1: CLIMB_LADDER (real 67 deg oak rung ladder up 3-block 2.20m cliff, real foot+hand contact!) ----
        m1 = self.task == T_LADDER
        if bool(m1.any()):
            cur_h = (p_root[:, 2] - self.stand).clamp(min=0.0)
            dz_prog = (cur_h - self.max_z_reached).clamp(min=0.0)
            self.max_z_reached = torch.where(m1 & (~fell), torch.maximum(self.max_z_reached, cur_h), self.max_z_reached)
            y_lad_err = (p_root[:, 1] - LADDER_Y).abs()
            top_z = LADDER_H_BLOCKS * B
            rail_run = N_RUNGS * LADDER_LEAN_DX
            x_bot = LADDER_X - 0.08 - rail_run
            # Ideal climbing line directly in front of current rung height!
            x_on_lad = x_bot + (cur_h / top_z).clamp(0.0, 1.0) * rail_run - 0.28
            d_lad_x = (p_root[:, 0] - x_on_lad).abs()
            hand_grip_rung = ((l_touch > 0.8) | (r_touch > 0.8)).float()
            hands_above_pelvis = (0.5 * (lpalm[:, 2] + rpalm[:, 2]) - p_root[:, 2]).clamp(0.0, 0.65)
            just_top = m1 & (~fell) & (~self.success) & (p_root[:, 2] >= top_z + 0.45) & (p_root[:, 0] >= LADDER_X + 0.15)
            self.success |= just_top
            r1 = (
                16.0 * dz_prog
                + 0.9 * torch.exp(-4.0 * y_lad_err) * self.dt
                + 0.9 * torch.exp(-3.0 * d_lad_x) * (cur_h < top_z - 0.25).float() * self.dt
                + 1.4 * hand_grip_rung * self.dt
                + 1.1 * hands_above_pelvis * (cur_h < top_z - 0.15).float() * self.dt
                + 3.0 * (cur_h > top_z - 0.35).float() * (p_root[:, 0] - (LADDER_X - 0.35)).clamp(0.0, 1.2) * self.dt
                + 45.0 * just_top.float()
            )
            rew = torch.where(m1, rew + r1, rew)

        # ---- TASK 2: JUMP_PILLAR (real-PD vertical jump + knee tuck + mid-air 0.5*B cobblestone slab placement!) ----
        m2 = self.task == T_PILLAR
        if bool(m2.any()):
            pp = self.pillar_placed
            col_top_z = pp.float() * SLAB_H
            air_clr = feet_min_z - col_top_z
            r_hand_down = (rpalm[:, 2] < p_root[:, 2] + 0.16)
            on_col_xy = torch.hypot(p_root[:, 0] - PILLAR_COL_X, p_root[:, 1] - PILLAR_Y) < 0.34
            # STRICT ZERO-PENETRATION: feet_min_z must clear full SLAB_H (0.366m) + 1.0cm margin (>= 0.376m) mid-air!
            can_pillar = (
                m2 & (~fell) & (pp < N_PILLAR_SLABS) & (self.place_cd == 0)
                & on_col_xy & (air_clr >= SLAB_H + 0.010) & r_hand_down
            )
            if bool(can_pillar.any()):
                cp_ids = can_pillar.nonzero(as_tuple=False).squeeze(-1)
                for ii in cp_ids.tolist():
                    k_p = int(self.pillar_placed[ii].item())
                    self.mpos[ii, self.mid_pillar[k_p], 0] = PILLAR_COL_X
                    self.mpos[ii, self.mid_pillar[k_p], 1] = PILLAR_Y
                    self.mpos[ii, self.mid_pillar[k_p], 2] = (k_p + 0.5) * SLAB_H
                self.pillar_placed[cp_ids] += 1
                self.place_cd[cp_ids] = 24

            cur_h = (p_root[:, 2] - self.stand).clamp(min=0.0)
            dz_prog = (cur_h - self.max_z_reached).clamp(min=0.0)
            self.max_z_reached = torch.where(m2 & (~fell), torch.maximum(self.max_z_reached, cur_h), self.max_z_reached)
            d_col = torch.hypot(p_root[:, 0] - PILLAR_COL_X, p_root[:, 1] - PILLAR_Y)
            vz_up = self.qvel[:, 2].clamp(0.0, 2.5)
            just_cliff = m2 & (~fell) & (~self.success) & (self.pillar_placed >= N_PILLAR_SLABS) & (p_root[:, 0] >= PILLAR_X + 0.15) & (p_root[:, 2] >= 2.0 * B + 0.45)
            self.success |= just_cliff
            r2 = (
                10.0 * dz_prog
                + 0.9 * (pp < N_PILLAR_SLABS).float() * torch.exp(-3.8 * d_col) * self.dt
                + 1.2 * (pp < N_PILLAR_SLABS).float() * on_col_xy.float() * vz_up * self.dt
                + 4.5 * (pp < N_PILLAR_SLABS).float() * on_col_xy.float() * air_clr.clamp(0.0, 0.50) * self.dt
                + 14.0 * can_pillar.float()
                + 3.0 * (pp >= N_PILLAR_SLABS).float() * (p_root[:, 0] - PILLAR_COL_X).clamp(0.0, 1.2) * self.dt
                + 45.0 * just_cliff.float()
            )
            rew = torch.where(m2, rew + r2, rew)

        rew = rew - 5.5 * fell.float()

        self.succ_ticks = torch.where(self.success, self.succ_ticks + 1, self.succ_ticks)
        timed_out = self.step_cnt >= self.max_steps
        done_early = self.success & (self.step_cnt >= 25) & (self.succ_ticks > self.eval_hold_ticks)
        done = fell | timed_out | done_early

        info = {
            "fell": fell.clone(),
            "success": self.success.clone(),
            "bridge_placed": self.bridge_placed.clone(),
            "pillar_placed": self.pillar_placed.clone(),
            "max_z": self.max_z_reached.clone(),
        }

        if bool(done.any()):
            d_ids = done.nonzero(as_tuple=False).squeeze(-1)
            for idx_i in d_ids.tolist():
                ti = int(self.task[idx_i].item())
                self._stat_succ[ti].append(1.0 if bool(self.success[idx_i].item()) else 0.0)
                self._stat_fell[ti].append(1.0 if bool(fell[idx_i].item()) else 0.0)
                pv = float(self.bridge_placed[idx_i].item()) if ti == T_BRIDGE else (float(self.max_z_reached[idx_i].item()) if ti == T_LADDER else float(self.pillar_placed[idx_i].item()))
                self._stat_prog[ti].append(pv)
            self._reset(d_ids)

        o_next = self._observe()
        if bool(done.any()):
            self.hist[done] = o_next[done, None, :]
        alive_m = ~done
        if bool(alive_m.any()):
            self.hist[alive_m] = torch.cat([self.hist[alive_m, 1:], o_next[alive_m, None, :]], dim=1)

        return self.hist.clone(), rew, done, timed_out, info

    def pop_stats(self) -> dict:
        out = {}
        for ti, nm in enumerate(LM_TASK_NAMES):
            s, f, p = self._stat_succ[ti], self._stat_fell[ti], self._stat_prog[ti]
            out[nm] = {
                "n": len(s),
                "succ": round(float(np.mean(s)), 3) if s else 0.0,
                "fell": round(float(np.mean(f)), 3) if f else 0.0,
                "prog": round(float(np.mean(p)), 2) if p else 0.0,
            }
            self._stat_succ[ti].clear()
            self._stat_fell[ti].clear()
            self._stat_prog[ti].clear()
        return out
