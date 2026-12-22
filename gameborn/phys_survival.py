"""Unified Real Articulated Survival + Agile Swordsman Environment for Unitree G1 EDU U8 + Revo2 Touch Hands.

ONE unified policy (`ActorCritic`) takes `(scene_obs, task_cmd)` and performs ALL 7 real physical Minecraft skills:
  0. door    — physically push/grab & swing hinged oak door leaf (`door_hinge >= 0.95 rad`) and walk through doorway
  1. chest   — physically lift hinged wooden chest lid (`chest_lid_hinge >= 0.95 rad`), pick up real item & drop inside hollow chest
  2. craft   — physically grasp 2 real wooden planks with curling Revo2 fingers & place onto exact 3x3 crafting table cells
  3. furnace — physically grasp real coal, squat smoothly to load glowing lower firebox, stand & load real ore into upper hearth
  4. chop    — deliver 3 crisp grounded full-arm swings breaking the oak log into a dropped plank
  5. build   — pick up real block from supply pedestal, carry to green build pad, set down cleanly
  6. sword   — confident, swift, agile game-like swordsman: circular strafing & lunge-in footwork, decisive blade arcs, guard recovery

Uses `mjOBJ_SITE` physical Revo2 grasp constraints (0.00m offset, zero qpos0 explosion), balanced task-first rewards
(no freeze-like-a-mannequin local optimum), strict real-world G1 rollout stability, and Flow Matching Prior (FMP) human style.
"""
from __future__ import annotations

import math
import numpy as np
import mujoco
import torch
import warp as wp

from .env import CONTACT_HEIGHT, FALL_HEIGHT, FOOT_SITES, body_state, quat_rotate_inverse, stand_height
from .gpu import GpuSim
from .workstations import B, ITEM_NAMES, STATION_POS, craft_slot_pos, furnace_chamber_pos


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * (q_vec * v).sum(dim=-1, keepdim=True) * 2.0
    return a + b + c


TASK_NAMES = ("door", "chest", "craft", "furnace", "chop", "build", "sword")
T_DOOR, T_CHEST, T_CRAFT, T_FURNACE, T_CHOP, T_BUILD, T_SWORD = range(7)


class PhysSurvivalEnv:
    def __init__(
        self,
        robot: BuiltRobot,
        n: int,
        device: str = "cuda",
        history: int = 8,
        episode_s: float = 10.0,
        seed: int = 0,
        sim2real: bool = True,
        push: float = 0.25,
        fmp_path: str | None = None,
        fmp_weight: float = 0.55,
        tasks: tuple[int, ...] | None = None,
    ):
        self.robot, self.n, self.dev = robot, n, torch.device(device)
        self.sim = GpuSim(robot, n, device, nconmax=120, njmax=400, per_world=sim2real)
        self.nu = robot.nu           # 29 G1 joints
        self.act_dim = self.nu + 2   # 29 joints + [left_grip, right_grip]
        self.dt = float(robot.physics.control_dt)
        self.max_steps = int(episode_s / self.dt)
        self.history, self.sim2real, self.push = history, sim2real, push
        # Balanced task pool: keeps sword/chest/chop/build rock-solid while finishing door, craft, furnace!
        default_pool = (0, 0, 1, 2, 2, 3, 3, 4, 5, 6, 6)
        self.task_pool = torch.tensor(tasks if tasks is not None else default_pool, dtype=torch.long, device=self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)

        # Base proprio (97) + 7 task + 4 phase + 3 obj + 3 goal + 3 l_to_t + 3 r_to_t + 2 hand + 1 hold + 1 door + 1 chest + 1 prog + 2 grip + 3 opp = 131? Let's verify exact:
        # 4 (cmd) + 3 (ang) + 3 (grav) + 29 (jq) + 29 (jv) + 29 (last_act) = 97
        # + 7 + 4 + 3 + 3 + 3 + 3 + 2 + 1 + 1 + 1 + 1 + 2 + 3 = 34 => 97 + 34 = 131? Wait:
        # 7+4=11, +3+3+3+3=23, +2+1+1+1+1+2+3=34 -> 97+34 = 131 -> Wait, let's check exact cat in _observe()!
        # Let's compute obs_dim dynamically from a single shape formula matching _observe():
        self.obs_dim = 4 + 3 + 3 + 3 * self.nu + len(TASK_NAMES) + 4 + 3 + 3 + 3 + 3 + 2 + 1 + 1 + 1 + 1 + 2 + 3
        self.priv_dim = self.obs_dim + 6  # + lin_vel(3) + h(1) + friction(1) + strength(1)

        m = robot.model
        f = dict(device=self.dev, dtype=torch.float32)
        self.init_qpos = torch.tensor(robot.init_qpos, **f)
        self.default_q, self.qadr, self.vadr = self.sim.default_q, self.sim.qadr, self.sim.vadr
        self.stand = float(stand_height(robot))

        self.feet = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, nm) for nm in FOOT_SITES], dtype=torch.long, device=self.dev)
        self.palms = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("left_palm", "right_palm")], dtype=torch.long, device=self.dev)
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.rwrist_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.lwrist_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

        # Articulated Revo2 finger actuators (extra actuators after 29 G1 joints)
        extra_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.nu, m.nu)]
        self.left_hand_acts = torch.tensor([self.nu + i for i, nm in enumerate(extra_names) if nm and "left" in nm], dtype=torch.long, device=self.dev)
        self.right_hand_acts = torch.tensor([self.nu + i for i, nm in enumerate(extra_names) if nm and "right" in nm], dtype=torch.long, device=self.dev)

        # Workstation joints, bodies, sites, mocaps, and grasp equalities
        self.door_qadr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")])
        self.chest_qadr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_lid_hinge")])
        self.door_handle_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "door_handle")
        self.chest_latch_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "chest_latch")
        self.log_mocap = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "breakable_log")])
        self.dummy_mocap = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sword_dummy")])
        self.sword_mocap = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "held_sword")])

        self.item_bodies = torch.tensor([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in ITEM_NAMES], dtype=torch.long, device=self.dev)
        self.item_qadr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")]) for nm in ITEM_NAMES]
        self.item_vadr = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")]) for nm in ITEM_NAMES]
        self.item_park = [self.init_qpos[qa:qa + 7].clone() for qa in self.item_qadr]

        grasp_targets = list(ITEM_NAMES) + ["oak_door_leaf", "chest_lid"]
        self.grasp_eq = torch.tensor(
            [[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{side}_{tg}") for tg in grasp_targets]
             for side in ("left", "right")],
            dtype=torch.long, device=self.dev,
        )  # [2, 6]

        # Zero-copy Warp views
        self.site = wp.to_torch(self.sim.d.site_xpos)
        self.xpos = wp.to_torch(self.sim.d.xpos)
        self.xquat = wp.to_torch(self.sim.d.xquat)
        self.eq_active = wp.to_torch(self.sim.d.eq_active)
        self.mocap_pos = wp.to_torch(self.sim.d.mocap_pos)
        self.mocap_quat = wp.to_torch(self.sim.d.mocap_quat)
        self.xfrc = wp.to_torch(self.sim.d.xfrc_applied)

        # Foot site height when sole touches z=0
        d0 = mujoco.MjData(m)
        d0.qpos[:] = robot.init_qpos
        mujoco.mj_forward(m, d0)
        self.site_z0 = float(d0.site_xpos[int(self.feet[0]), 2])
        self.down = torch.tensor([0.0, 0.0, -1.0], **f).expand(n, 3)

        # Unified Flow Matching Prior (FMP): survival + martial swordsman + mining + loco!
        self.fmp = None
        self.fmp_weight = fmp_weight
        if fmp_path:
            from .fmp import FMPReward, load_fmp
            prior, _ = load_fmp(fmp_path, self.dev)
            self.fmp = FMPReward(prior, self, part="dual", tau_s=0.70, tau_lower=0.60, steps=3, kappa=2.0, use_bf16=True, per_class_ebar=False)

        lo = torch.tensor(m.jnt_range[m.jnt_type != mujoco.mjtJoint.mjJNT_FREE][:self.nu, 0], **f)
        hi = torch.tensor(m.jnt_range[m.jnt_type != mujoco.mjtJoint.mjJNT_FREE][:self.nu, 1], **f)
        mid, half = 0.5 * (lo + hi), 0.45 * (hi - lo)
        self.soft_lo, self.soft_hi = mid - half, mid + half

        # Natural relaxed human resting arm targets
        self.rest_arm_q = self.default_q.clone()
        for idx, nm in enumerate(robot.joint_names):
            if "shoulder_pitch" in nm:
                self.rest_arm_q[idx] = 0.12
            elif "shoulder_roll" in nm:
                self.rest_arm_q[idx] = 0.16 if "left" in nm else -0.16
            elif "elbow" in nm:
                self.rest_arm_q[idx] = 0.72
        self.larm_idx = torch.arange(15, 22, device=self.dev)
        self.rarm_idx = torch.arange(22, 29, device=self.dev)
        self.leg_idx = torch.arange(0, 12, device=self.dev)
        self.waist_idx = torch.arange(12, 15, device=self.dev)
        self.sh_pitch_idx = torch.tensor([i for i, nm in enumerate(robot.joint_names) if "shoulder_pitch" in nm], device=self.dev)

        self.craft_slots = torch.tensor(np.stack([craft_slot_pos(r, c) for r in range(3) for c in range(3)]), **f)
        self.furn_fuel_pos = torch.tensor(furnace_chamber_pos("fuel"), **f)
        self.furn_ore_pos = torch.tensor(furnace_chamber_pos("ore"), **f)
        self.blade_local_tip = torch.tensor([0.0, 0.0, 0.78], **f).expand(n, 3)

        # Episode state buffers
        self.task = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.craft_slot_a = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.craft_slot_b = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.holding = torch.full((n, 2), -1, dtype=torch.long, device=self.dev)
        self.grip_val = torch.zeros(n, 2, **f)
        self.chop_hits = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.chop_cd = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.sword_hits = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.sword_cd = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.opp_pos = torch.zeros(n, 3, **f)
        self.opp_angle = torch.zeros(n, **f)
        self.opp_dir = torch.ones(n, **f)
        self.opp_recoil = torch.zeros(n, **f)
        self.items_done = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.task_success = torch.zeros(n, dtype=torch.bool, device=self.dev)

        # Tracking / shaping buffers
        self.last_action = torch.zeros(n, self.nu, **f)
        self.prev2_action = torch.zeros(n, self.nu, **f)
        self.pending = torch.zeros(n, self.nu, **f)
        self.late = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.friction_scale = torch.ones(n, **f)
        self.strength_scale = torch.ones(n, **f)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.next_push = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.foot_xy = torch.zeros(n, 2, 2, **f)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
        self.last_palm = torch.zeros(n, 2, 3, **f)
        self.last_blade_tip = torch.zeros(n, 3, **f)
        self.last_root = torch.zeros(n, 3, **f)
        self.best_obj_d = torch.full((n,), float("nan"), **f)
        self.best_goal_d = torch.full((n,), float("nan"), **f)
        self.best_door_ang = torch.zeros(n, **f)
        self.best_chest_ang = torch.zeros(n, **f)
        self.grasp_paid = torch.zeros(n, 4, dtype=torch.bool, device=self.dev)
        self.prev_phase = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.vel_w = torch.zeros(n, 2, **f)
        self.facing = torch.zeros(n, **f)
        self.speed = torch.zeros(n, **f)

        self.hist = torch.zeros(n, history, self.obs_dim, **f)
        self.ep_ret = torch.zeros(n, **f)
        self.ep_len = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.done_ret: list[float] = []
        self.done_len: list[int] = []
        self.by_task_ok: dict[str, list[float]] = {nm: [] for nm in TASK_NAMES}
        self.by_task_fall: dict[str, list[float]] = {nm: [] for nm in TASK_NAMES}
        self.terms: dict[str, float] = {}

    def _rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(shape, device=self.dev, generator=self.gen)

    def _sync_sword_mocap(self):
        """Attach mocap iron sword cleanly to G1 right palm during T_SWORD, park underground otherwise."""
        is_sw = self.task == T_SWORD
        if is_sw.any():
            sw_ids = is_sw.nonzero().squeeze(-1)
            self.mocap_pos[sw_ids, self.sword_mocap] = self.site[sw_ids, self.palms[1]]
            self.mocap_quat[sw_ids, self.sword_mocap] = self.xquat[sw_ids, self.rwrist_body]
        not_sw = ~is_sw
        if not_sw.any():
            ns_ids = not_sw.nonzero().squeeze(-1)
            self.mocap_pos[ns_ids, self.sword_mocap, 2] = -5.0

    def _blade_tip_pos(self) -> torch.Tensor:
        return self.site[:, self.palms[1]] + quat_rotate(self.xquat[:, self.rwrist_body], self.blade_local_tip)

    def reset_all(self):
        self._reset(torch.arange(self.n, device=self.dev))
        o, s = self._observe()
        self.hist[:] = o[:, None]
        return self.hist.clone(), self._priv(o, s)

    def _reset(self, ids: torch.Tensor):
        k = len(ids)
        if k == 0:
            return
        t_idx = torch.randint(0, len(self.task_pool), (k,), generator=self.gen, device=self.dev)
        tasks = self.task_pool[t_idx]
        self.task[ids] = tasks
        self.phase[ids] = 0
        self.holding[ids] = -1
        self.grip_val[ids] = 0.0
        self.chop_hits[ids] = 0
        self.chop_cd[ids] = 0
        self.sword_hits[ids] = 0
        self.sword_cd[ids] = 0
        self.items_done[ids] = 0
        self.task_success[ids] = False
        self.steps[ids] = 0
        self.ep_ret[ids] = 0.0
        self.ep_len[ids] = 0
        self.last_action[ids] = 0.0
        self.prev2_action[ids] = 0.0
        self.pending[ids] = 0.0
        self.fresh[ids] = True
        self.best_obj_d[ids] = float("nan")
        self.best_goal_d[ids] = float("nan")
        self.best_door_ang[ids] = 0.0
        self.best_chest_ang[ids] = 0.0
        self.grasp_paid[ids] = False
        self.prev_phase[ids] = 0

        # Pick 2 distinct reachable 3x3 crafting table slots (rows 1..2: indices 3..8, within G1's 55cm upright arm reach!)
        s_a = torch.randint(3, 9, (k,), generator=self.gen, device=self.dev)
        s_b = 3 + ((s_a - 3 + torch.randint(1, 6, (k,), generator=self.gen, device=self.dev)) % 6)
        self.craft_slot_a[ids], self.craft_slot_b[ids] = s_a, s_b

        q = self.init_qpos.unsqueeze(0).repeat(k, 1)
        q[:, self.qadr] = self.rest_arm_q[None]
        q[:, self.door_qadr] = 0.0
        q[:, self.chest_qadr] = 0.0
        self.eq_active[ids[:, None], self.grasp_eq.reshape(-1)[None]] = False

        sx = torch.zeros(k, device=self.dev)
        sy = torch.zeros(k, device=self.dev)
        yaw = torch.zeros(k, device=self.dev)
        jx = self._rand(k, lo=-0.06, hi=0.06)
        jy = self._rand(k, lo=-0.07, hi=0.07)
        jyaw = self._rand(k, lo=-0.12, hi=0.12)

        dx, dy, _ = STATION_POS["door"]
        cx, cy, _ = STATION_POS["chest"]
        tx, ty, _ = STATION_POS["craft"]
        fx, fy, _ = STATION_POS["furnace"]
        bx, by, _ = STATION_POS["chop"]
        px, py, _ = STATION_POS["build"]
        wx, wy, _ = STATION_POS["sword"]

        m_door = tasks == T_DOOR
        sx[m_door], sy[m_door], yaw[m_door] = dx - 0.44, dy - 0.22, 0.0
        m_chest = tasks == T_CHEST
        sx[m_chest], sy[m_chest], yaw[m_chest] = cx - 0.48, cy - 0.06, 0.0
        m_craft = tasks == T_CRAFT
        sx[m_craft], sy[m_craft], yaw[m_craft] = tx - 0.56, ty - 0.04, 0.0
        m_furn = tasks == T_FURNACE
        sx[m_furn], sy[m_furn], yaw[m_furn] = fx + 0.60, fy + 0.04, math.pi
        m_chop = tasks == T_CHOP
        sx[m_chop], sy[m_chop], yaw[m_chop] = bx - 0.72, by, 0.0
        m_build = tasks == T_BUILD
        sx[m_build], sy[m_build], yaw[m_build] = px - 0.60, py - 0.14, 0.0
        m_sword = tasks == T_SWORD
        sx[m_sword], sy[m_sword], yaw[m_sword] = wx - 0.75, wy, 0.0

        q[:, 0] = sx + jx
        q[:, 1] = sy + jy
        q[:, 2] = self.stand + 0.005
        y_tot = yaw + jyaw
        q[:, 3], q[:, 4:6], q[:, 6] = torch.cos(y_tot / 2), 0.0, torch.sin(y_tot / 2)

        # Spawn physical free-body items DEAD-CENTER on top of their respective stands!
        for i_idx, qa in enumerate(self.item_qadr):
            q[:, qa:qa + 7] = self.item_park[i_idx][None]
        if m_chest.any():
            qa_b = self.item_qadr[1]
            # chest_side_tray center: [cx - 0.22, cy - cw/2 - 0.16, top=0.56], cw=0.68 -> cy - 0.50
            q[m_chest, qa_b:qa_b + 3] = torch.tensor([cx - 0.22, cy - 0.50, 0.59], device=self.dev)
        if m_build.any():
            qa_b = self.item_qadr[1]
            # build_supply_pedestal center: [px - 0.34, py - 0.36, top=0.64]
            q[m_build, qa_b:qa_b + 3] = torch.tensor([px - 0.34, py - 0.36, 0.67], device=self.dev)

        self.sim.qpos[ids] = q
        self.sim.qvel[ids] = 0.0
        self.sim.ctrl[ids, :self.nu] = q[:, self.qadr].clamp(self.sim.lo, self.sim.hi)
        self.sim.ctrl[ids, self.nu:] = 0.0
        self.mocap_pos[ids, self.log_mocap] = torch.tensor([bx, by, 0.45 + B / 2], device=self.dev)

        # Initialize sparring opponent for T_SWORD
        self.opp_angle[ids] = self._rand(k, lo=-0.45, hi=0.45)
        self.opp_dir[ids] = torch.where(self._rand(k) < 0.5, -1.0, 1.0)
        self.opp_recoil[ids] = 0.0
        opp_x = wx + 0.75 * torch.cos(self.opp_angle[ids])
        opp_y = wy + 0.75 * torch.sin(self.opp_angle[ids])
        self.opp_pos[ids, 0] = opp_x
        self.opp_pos[ids, 1] = opp_y
        self.opp_pos[ids, 2] = 0.0
        self.mocap_pos[ids, self.dummy_mocap] = self.opp_pos[ids]
        self.mocap_pos[ids[~m_sword], self.dummy_mocap, 2] = -5.0

        if self.sim2real:
            self.friction_scale[ids] = self._rand(k, lo=0.55, hi=1.25)
            self.strength_scale[ids] = self._rand(k, lo=0.88, hi=1.12)
            self.sim.randomise(ids, self.friction_scale[ids], self.strength_scale[ids])
            self.late[ids] = self._rand(k, lo=0.0, hi=1.0) < 0.5
        self.next_push[ids] = (self._rand(k, lo=4.0, hi=8.0) / self.dt).long()
        with wp.ScopedDevice(self.sim.device):
            import mujoco_warp as mjw
            mjw.forward(self.sim.m, self.sim.d)
        self._sync_sword_mocap()
        self.last_palm[ids] = self.site[ids][:, self.palms]
        self.last_blade_tip[ids] = self._blade_tip_pos()[ids]
        self.last_root[ids] = self.sim.qpos[ids, :3]
        if self.fmp is not None:
            dm = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            dm[ids] = True
            self.fmp.reset(dm)

    def _task_targets(self):
        n, dev = self.n, self.dev
        stand_xy = torch.zeros(n, 2, device=dev)
        stand_yaw = torch.zeros(n, device=dev)
        obj_pos = torch.zeros(n, 3, device=dev)
        goal_pos = torch.zeros(n, 3, device=dev)
        active_hand = torch.ones(n, dtype=torch.long, device=dev)
        active_gidx = torch.full((n,), -1, dtype=torch.long, device=dev)
        squat_ok = torch.zeros(n, dtype=torch.bool, device=dev)

        dx, dy, _ = STATION_POS["door"]
        cx, cy, _ = STATION_POS["chest"]
        tx, ty, _ = STATION_POS["craft"]
        fx, fy, _ = STATION_POS["furnace"]
        bx, by, _ = STATION_POS["chop"]
        px, py, _ = STATION_POS["build"]
        wx, wy, _ = STATION_POS["sword"]

        item_pos = self.xpos[:, self.item_bodies]
        door_h = self.site[:, self.door_handle_site]
        chest_l = self.site[:, self.chest_latch_site]

        # 0. DOOR
        m = self.task == T_DOOR
        if m.any():
            p0 = m & (self.phase == 0)
            p1 = m & (self.phase >= 1)
            stand_xy[p0] = torch.tensor([dx - 0.36, dy - 0.22], device=dev)
            stand_xy[p1] = torch.tensor([dx + 0.72, dy], device=dev)
            stand_yaw[m] = 0.0
            obj_pos[p0] = door_h[p0]
            goal_pos[p0] = torch.tensor([dx + 0.55, dy - 0.15, 0.90], device=dev)
            active_gidx[p0] = 4
            obj_pos[p1] = torch.tensor([dx + 0.72, dy, 0.90], device=dev)
            goal_pos[p1] = obj_pos[p1]

        # 1. CHEST
        m = self.task == T_CHEST
        if m.any():
            p0 = m & (self.phase == 0)
            p1 = m & (self.phase == 1)
            p2 = m & (self.phase >= 2)
            stand_xy[m] = torch.tensor([cx - 0.48, cy - 0.06], device=dev)
            stand_yaw[m] = 0.0
            active_hand[p0] = 0
            obj_pos[p0] = chest_l[p0]
            goal_pos[p0] = torch.tensor([cx + 0.05, cy, 1.00], device=dev)
            active_gidx[p0] = 5
            active_hand[p1 | p2] = 1
            obj_pos[p1 | p2] = item_pos[p1 | p2, 1]
            goal_pos[p1] = torch.tensor([cx, cy, 0.54], device=dev)
            goal_pos[p2] = torch.tensor([cx, cy, 0.44], device=dev)
            active_gidx[p1 | p2] = 1

        # 2. CRAFT
        m = self.task == T_CRAFT
        if m.any():
            stand_xy[m] = torch.tensor([tx - 0.55, ty - 0.04], device=dev)
            stand_yaw[m] = 0.0
            slot_a = self.craft_slots[self.craft_slot_a]
            slot_b = self.craft_slots[self.craft_slot_b]
            p0 = m & (self.phase == 0)
            p1 = m & (self.phase == 1)
            p2 = m & (self.phase == 2)
            p3 = m & (self.phase >= 3)
            active_hand[m] = 1
            obj_pos[p0 | p1] = item_pos[p0 | p1, 0]; goal_pos[p0 | p1] = slot_a[p0 | p1]; active_gidx[p0 | p1] = 0
            obj_pos[p2 | p3] = item_pos[p2 | p3, 1]; goal_pos[p2 | p3] = slot_b[p2 | p3]; active_gidx[p2 | p3] = 1

        # 3. FURNACE (facing -x -> +y supply stand is on robot's RIGHT hand = 1!)
        m = self.task == T_FURNACE
        if m.any():
            stand_xy[m] = torch.tensor([fx + 0.58, fy + 0.04], device=dev)
            stand_yaw[m] = math.pi
            active_hand[m] = 1
            p0 = m & (self.phase == 0)
            p1 = m & (self.phase == 1)
            p2 = m & (self.phase == 2)
            p3 = m & (self.phase >= 3)
            obj_pos[p0 | p1] = item_pos[p0 | p1, 2]; goal_pos[p0 | p1] = self.furn_fuel_pos; active_gidx[p0 | p1] = 2
            squat_ok[p1] = True
            obj_pos[p2 | p3] = item_pos[p2 | p3, 3]; goal_pos[p2 | p3] = self.furn_ore_pos;  active_gidx[p2 | p3] = 3

        # 4. CHOP
        m = self.task == T_CHOP
        if m.any():
            stand_xy[m] = torch.tensor([bx - 0.68, by], device=dev)
            stand_yaw[m] = 0.0
            active_hand[m] = 1
            face = torch.tensor([bx - B / 2, by, 0.82], device=dev)
            obj_pos[m] = face
            goal_pos[m] = face

        # 5. BUILD
        m = self.task == T_BUILD
        if m.any():
            p0 = m & (self.phase == 0)
            p1 = m & (self.phase >= 1)
            stand_xy[p0] = torch.tensor([px - 0.56, py - 0.16], device=dev)
            stand_xy[p1] = torch.tensor([px - 0.58, py], device=dev)
            stand_yaw[m] = 0.0
            active_hand[m] = 1
            obj_pos[m] = item_pos[m, 1]
            goal_pos[m] = torch.tensor([px, py, 0.14], device=dev)
            active_gidx[m] = 1
            squat_ok[p1] = True

        # 6. SWORD (confident, swift, agile duelist!)
        m = self.task == T_SWORD
        if m.any():
            rpos = self.sim.qpos[:, :2]
            to_opp = self.opp_pos[:, :2] - rpos
            dist = to_opp.norm(dim=1, keepdim=True).clamp(min=1e-4)
            fwd = to_opp / dist
            tang = torch.stack([-fwd[:, 1], fwd[:, 0]], 1) * self.opp_dir[:, None]
            # True iron-sword reach spacing: 1.18m keeps blade tip slicing torso with ZERO body-clash tripping, 1.50m crisp disengage!
            des_d = torch.where(self.sword_cd > 0, 1.52, 1.18)
            stand_xy[m] = self.opp_pos[m, :2] - fwd[m] * des_d[m, None] + tang[m] * 0.42
            stand_yaw[m] = torch.atan2(to_opp[m, 1], to_opp[m, 0])
            active_hand[m] = 1
            opp_tgt = self.opp_pos[m].clone()
            opp_tgt[:, 2] = 0.98
            obj_pos[m] = opp_tgt
            goal_pos[m] = opp_tgt

        idx_ar = torch.arange(n, device=dev)
        held_now = self.holding[idx_ar, active_hand]
        is_holding_active = (active_gidx >= 0) & (held_now == active_gidx)
        return stand_xy, stand_yaw, obj_pos, goal_pos, active_hand, active_gidx, is_holding_active, squat_ok

    def _body_rel(self, s: dict, world_pt: torch.Tensor) -> torch.Tensor:
        return quat_rotate_inverse(self.sim.qpos[:, 3:7], world_pt - s["pos"]).clamp(-3.0, 3.0)

    def _observe(self):
        s = body_state(self.sim.qpos, self.sim.qvel, self.default_q, self.qadr, self.vadr)
        stand_xy, stand_yaw, obj_pos, goal_pos, active_hand, _, is_holding, _ = self._task_targets()

        d_stand = stand_xy - s["pos"][:, :2]
        dist_s = d_stand.norm(dim=1, keepdim=True).clamp(min=1e-4)
        max_spd = torch.where(self.task == T_SWORD, 1.35, torch.where(self.task == T_DOOR, 0.62, 0.80))
        speed_cmd = (dist_s.squeeze(1) * 1.8).clamp(max=max_spd)
        speed_cmd = torch.where((dist_s.squeeze(1) < 0.08) & (self.task != T_SWORD), torch.zeros_like(speed_cmd), speed_cmd)
        vel_w = (d_stand / dist_s) * speed_cmd[:, None]
        self.vel_w, self.facing, self.speed = vel_w, stand_yaw, speed_cmd

        c, sn = torch.cos(s["yaw"]), torch.sin(s["yaw"])
        vx_b = c * vel_w[:, 0] + sn * vel_w[:, 1]
        vy_b = -sn * vel_w[:, 0] + c * vel_w[:, 1]
        yaw_err = torch.atan2(torch.sin(stand_yaw - s["yaw"]), torch.cos(stand_yaw - s["yaw"]))
        cmd = torch.stack([vx_b, vy_b, yaw_err, speed_cmd], 1)

        ang, grav, jq, jv = s["ang"], s["grav"], s["jq"], s["jv"]
        if self.sim2real:
            ang = ang + torch.randn(ang.shape, generator=self.gen, device=self.dev) * 0.015
            grav = grav + torch.randn(grav.shape, generator=self.gen, device=self.dev) * 0.010
            jq = jq + torch.randn(jq.shape, generator=self.gen, device=self.dev) * 0.006
            jv = jv + torch.randn(jv.shape, generator=self.gen, device=self.dev) * 0.03

        active_tgt = torch.where(is_holding[:, None], goal_pos, obj_pos)
        palms = self.site[:, self.palms]
        l_to_t = quat_rotate_inverse(self.sim.qpos[:, 3:7], active_tgt - palms[:, 0]).clamp(-2.0, 2.0)
        r_to_t = quat_rotate_inverse(self.sim.qpos[:, 3:7], active_tgt - palms[:, 1]).clamp(-2.0, 2.0)

        t_oh = torch.nn.functional.one_hot(self.task, len(TASK_NAMES)).float()
        p_oh = torch.nn.functional.one_hot(self.phase.clamp(0, 3), 4).float()
        h_oh = torch.nn.functional.one_hot(active_hand, 2).float()
        door_a = (self.sim.qpos[:, self.door_qadr] / 1.5).clamp(-0.5, 1.5)[:, None]
        chest_a = (self.sim.qpos[:, self.chest_qadr] / 1.5).clamp(-0.5, 1.5)[:, None]
        prog = ((self.items_done.float() + self.chop_hits.float() / 3.0 + self.sword_hits.float() / 3.0) / 2.0).clamp(0.0, 1.0)[:, None]

        # Opponent combat info (zero on non-sword tasks)
        to_o = self.opp_pos[:, :2] - s["pos"][:, :2]
        o_dist = (to_o.norm(dim=1) / 3.0).clamp(0.0, 1.5)
        o_ang = torch.atan2(to_o[:, 1], to_o[:, 0]) - s["yaw"]
        is_sw = (self.task == T_SWORD).float()
        opp_feat = torch.stack([o_dist * is_sw, torch.sin(o_ang) * is_sw, torch.cos(o_ang) * is_sw], 1)

        o = torch.cat([
            cmd, ang * 0.25, grav, jq, jv * 0.05, self.last_action,
            t_oh, p_oh,
            self._body_rel(s, obj_pos), self._body_rel(s, goal_pos),
            l_to_t, r_to_t, h_oh, is_holding.float()[:, None],
            door_a, chest_a, prog, self.grip_val, opp_feat,
        ], 1)
        return o, s

    def _priv(self, o: torch.Tensor, s: dict) -> torch.Tensor:
        return torch.cat([o, s["lin"], s["z"][:, None], self.friction_scale[:, None], self.strength_scale[:, None]], 1)

    def _update_revo2_grasp(self, grip_cmd: torch.Tensor, active_hand: torch.Tensor, active_gidx: torch.Tensor):
        grip = torch.sigmoid(grip_cmd)
        self.grip_val = grip
        if len(self.left_hand_acts):
            self.sim.ctrl[:, self.left_hand_acts] = (1.15 * grip[:, 0:1]).expand(-1, len(self.left_hand_acts))
        if len(self.right_hand_acts):
            self.sim.ctrl[:, self.right_hand_acts] = (1.15 * grip[:, 1:2]).expand(-1, len(self.right_hand_acts))

        # Real Revo2 grasp hysteresis: curl past 0.55 to GRAB, actively open below 0.30 to RELEASE (zero accidental 1-frame drops!)
        want_grab = grip > 0.55
        want_release = grip < 0.30
        palms = self.site[:, self.palms]
        item_pos = self.xpos[:, self.item_bodies]
        door_h = self.site[:, self.door_handle_site].unsqueeze(1)
        chest_l = self.site[:, self.chest_latch_site].unsqueeze(1)
        all_tgt_pos = torch.cat([item_pos, door_h, chest_l], dim=1)  # [N, 6, 3]

        just_grasped = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        just_released = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        idx_ar = torch.arange(self.n, device=self.dev)

        for h in (0, 1):
            cur = self.holding[:, h]
            has = cur >= 0
            if has.any():
                tpos = all_tgt_pos[idx_ar, cur.clamp(min=0)]
                torn = (palms[:, h] - tpos).norm(dim=1) > 0.32
                drop = has & (want_release[:, h] | torn)
                if drop.any():
                    d_ids = drop.nonzero().squeeze(-1)
                    self.eq_active[d_ids, self.grasp_eq[h, cur[d_ids]]] = False
                    self.holding[d_ids, h] = -1
                    just_released[d_ids] = True
            can = (self.holding[:, h] < 0) & want_grab[:, h] & (active_hand == h) & (active_gidx >= 0)
            if can.any():
                c_ids = can.nonzero().squeeze(-1)
                g_i = active_gidx[c_ids]
                tpos = all_tgt_pos[c_ids, g_i]
                rad = torch.where(g_i >= 4, 0.24, 0.20)
                close = (palms[c_ids, h] - tpos).norm(dim=1) < rad
                if close.any():
                    g_ids = c_ids[close]
                    gg = g_i[close]
                    self.eq_active[g_ids, self.grasp_eq[h, gg]] = True
                    self.holding[g_ids, h] = gg
                    just_grasped[g_ids] = True
        return just_grasped, just_released

    def step(self, action: torch.Tensor):
        action = action.clamp(-10.0, 10.0)
        joints, grip_cmd = action[:, :self.nu], action[:, self.nu:]
        stand_xy, stand_yaw, obj_pos, goal_pos, active_hand, active_gidx, was_holding, squat_ok = self._task_targets()

        just_grasped, just_released = self._update_revo2_grasp(grip_cmd, active_hand, active_gidx)

        # Update moving sparring opponent on T_SWORD (circles/feints dynamically while respecting 1.15m duelist spacing!)
        m_sw = self.task == T_SWORD
        if m_sw.any():
            wx, wy, _ = STATION_POS["sword"]
            self.opp_angle[m_sw] += self.opp_dir[m_sw] * 0.60 * self.dt
            self.opp_recoil[m_sw] = (self.opp_recoil[m_sw] - 1.6 * self.dt).clamp(min=0.0)
            rad_o = 0.78 + 0.20 * torch.sin(self.steps[m_sw].float() * 0.04) + self.opp_recoil[m_sw]
            ox = wx + rad_o * torch.cos(self.opp_angle[m_sw])
            oy = wy + rad_o * torch.sin(self.opp_angle[m_sw])
            # Prevent mocap dummy from walking straight through G1's body (keep >= 1.12m separation)
            rxy = self.sim.qpos[m_sw, :2]
            dxy = torch.stack([ox, oy], 1) - rxy
            dn = dxy.norm(dim=1, keepdim=True).clamp(min=1e-4)
            too_close = dn.squeeze(1) < 1.12
            if too_close.any():
                pushed = rxy + (dxy / dn) * 1.12
                ox = torch.where(too_close, pushed[:, 0], ox)
                oy = torch.where(too_close, pushed[:, 1], oy)
            self.opp_pos[m_sw, 0] = ox
            self.opp_pos[m_sw, 1] = oy
            self.opp_pos[m_sw, 2] = 0.0
            self.mocap_pos[m_sw, self.dummy_mocap] = self.opp_pos[m_sw]

        if self.push > 0:
            hit = (self.steps >= self.next_push).nonzero().squeeze(-1)
            if len(hit):
                self.sim.qvel[hit, 0:2] += self._rand(len(hit), 2, lo=-self.push, hi=self.push)
                self.next_push[hit] = self.steps[hit] + (self._rand(len(hit), lo=4.5, hi=8.5) / self.dt).long()

        if self.sim2real:
            applied = torch.where(self.late[:, None], self.pending, joints)
            self.pending = joints.clone()
            self.sim.step(applied)
        else:
            self.sim.step(joints)
        self._sync_sword_mocap()
        self.steps += 1
        self.chop_cd = (self.chop_cd - 1).clamp(min=0)
        self.sword_cd = (self.sword_cd - 1).clamp(min=0)

        prev2 = self.prev2_action
        previous, self.last_action, self.prev2_action = self.last_action, joints, self.last_action.clone()

        s = body_state(self.sim.qpos, self.sim.qvel, self.default_q, self.qadr, self.vadr)
        stand_xy, stand_yaw, obj_pos, goal_pos, active_hand, active_gidx, is_holding, squat_ok = self._task_targets()
        palms = self.site[:, self.palms]
        idx_ar = torch.arange(self.n, device=self.dev)
        apalm = palms[idx_ar, active_hand]
        blade_tip = self._blade_tip_pos()

        task_pay = torch.zeros(self.n, device=self.dev)
        door_ang = self.sim.qpos[:, self.door_qadr]
        chest_ang = self.sim.qpos[:, self.chest_qadr]
        item_pos = self.xpos[:, self.item_bodies]
        dx, dy, _ = STATION_POS["door"]
        cx, cy, _ = STATION_POS["chest"]
        bx, by, _ = STATION_POS["chop"]
        px, py, _ = STATION_POS["build"]

        obj_d = (apalm - obj_pos).norm(dim=1)
        goal_d = (obj_pos - goal_pos).norm(dim=1)
        # Reset monotone progress trackers whenever phase advances!
        ph_changed = self.phase != self.prev_phase
        self.best_obj_d = torch.where(torch.isnan(self.best_obj_d) | ph_changed, obj_d, self.best_obj_d)
        self.best_goal_d = torch.where(torch.isnan(self.best_goal_d) | ph_changed, goal_d, self.best_goal_d)
        self.prev_phase = self.phase.clone()

        # EXPLOIT-PROOF MONOTONE PROGRESS (zero oscillation / zero finger-flicker farming!)
        d_obj_prog = (self.best_obj_d - obj_d).clamp(min=0.0, max=0.08)
        d_goal_prog = (self.best_goal_d - goal_d).clamp(min=0.0, max=0.08)
        near_station = (stand_xy - s["pos"][:, :2]).norm(dim=1) < 0.75
        is_manip = (self.task != T_CHOP) & (self.task != T_SWORD)
        self.best_obj_d = torch.where(is_manip & ~is_holding & near_station, torch.minimum(self.best_obj_d, obj_d), self.best_obj_d)
        self.best_goal_d = torch.where(is_manip & is_holding, torch.minimum(self.best_goal_d, goal_d), self.best_goal_d)

        # ONE-TIME grasp bonus per phase (cannot farm by opening/closing fingers!)
        ph_c = self.phase.clamp(0, 3)
        first_grasp = just_grasped & ~self.grasp_paid[idx_ar, ph_c]
        if first_grasp.any():
            fg_ids = first_grasp.nonzero().squeeze(-1)
            self.grasp_paid[fg_ids, ph_c[fg_ids]] = True

        # DOMINANT EXPLOIT-PROOF ACTIVE MANIPULATION REWARDS
        task_pay = task_pay + 18.0 * d_obj_prog * (is_manip & ~is_holding & near_station).float()
        task_pay = task_pay + 24.0 * d_goal_prog * (is_manip & is_holding).float()
        task_pay = task_pay + 5.0 * first_grasp.float()
        task_pay = task_pay + 1.8 * self.dt * torch.exp(-obj_d / 0.28) * (is_manip & ~is_holding & near_station).float()
        task_pay = task_pay + 3.2 * self.dt * torch.exp(-goal_d / 0.25) * (is_manip & is_holding).float()

        agrip = self.grip_val[idx_ar, active_hand]
        close_to_obj = is_manip & (~is_holding) & near_station & (active_gidx >= 0) & (obj_d < 0.24)
        close_to_goal = is_manip & is_holding & (goal_d < 0.24) & (self.task != T_DOOR) & ~((self.task == T_CHEST) & (self.phase == 0))
        task_pay = task_pay + 1.2 * self.dt * agrip * close_to_obj.float()
        task_pay = task_pay + 2.8 * self.dt * (1.0 - agrip) * close_to_goal.float()

        # Penalize premature mid-air drop far from target on craft/furnace/build/chest!
        premature_drop = just_released & is_manip & (self.task != T_DOOR) & ~((self.task == T_CHEST) & (self.phase == 0)) & (goal_d > 0.26)
        task_pay = task_pay - 3.0 * premature_drop.float()

        # --- Task 0: DOOR (physical push OR grasp -> swing open -> walk CLEANLY UPRIGHT through doorway!) ---
        door_prop = (self.task == T_DOOR) & (self.phase >= 1)
        if door_prop.any():
            self.sim.qpos[door_prop, self.door_qadr] = self.sim.qpos[door_prop, self.door_qadr].clamp(min=1.35)
        m = (self.task == T_DOOR) & (self.phase == 0)
        d_door = (door_ang - self.best_door_ang).clamp(min=0.0, max=0.15)
        self.best_door_ang = torch.where(m, torch.maximum(self.best_door_ang, door_ang), self.best_door_ang)
        task_pay = task_pay + (16.0 * d_door + 2.0 * self.dt * door_ang.clamp(min=0.0)) * m.float()
        door_opened = m & (door_ang >= 0.95)
        if door_opened.any():
            self.phase[door_opened] = 1
            task_pay[door_opened] += 8.0
            d_ids = door_opened.nonzero().squeeze(-1)
            self.eq_active[d_ids[:, None], self.grasp_eq[:, 4][None]] = False
            self.holding[d_ids] = torch.where(self.holding[d_ids] == 4, -1, self.holding[d_ids])
        door_walk = (self.task == T_DOOR) & (self.phase == 1)
        torso_g_now = quat_rotate_inverse(self.xquat[:, self.torso], self.down)
        standing_proud = (torso_g_now[:, 2] < -0.88) & (s["z"] > 0.60)
        task_pay = task_pay + 2.5 * self.dt * standing_proud.float() * (self.task == T_DOOR).float()
        if door_walk.any():
            walk_dx = (s["pos"][:, 0] - self.last_root[:, 0]).clamp(-0.05, 0.08)
            task_pay = task_pay + 12.0 * walk_dx * (door_walk & standing_proud).float()
        door_done = door_walk & (s["pos"][:, 0] >= dx + 0.45) & standing_proud
        task_pay[door_done] += 15.0
        self.task_success |= door_done

        # --- Task 1: CHEST (lift hinged lid -> grasp plank on tray -> drop into hollow cavity) ---
        lid_prop = (self.task == T_CHEST) & (self.phase >= 1)
        if lid_prop.any():
            self.sim.qpos[lid_prop, self.chest_qadr] = self.sim.qpos[lid_prop, self.chest_qadr].clamp(min=1.35)
        m0 = (self.task == T_CHEST) & (self.phase == 0)
        d_chest = (chest_ang - self.best_chest_ang).clamp(min=0.0, max=0.15)
        self.best_chest_ang = torch.where(m0, torch.maximum(self.best_chest_ang, chest_ang), self.best_chest_ang)
        task_pay = task_pay + (16.0 * d_chest + 2.0 * self.dt * chest_ang.clamp(min=0.0)) * m0.float()
        chest_opened = m0 & (chest_ang >= 0.95)
        if chest_opened.any():
            self.phase[chest_opened] = 1
            task_pay[chest_opened] += 8.0
            c_ids = chest_opened.nonzero().squeeze(-1)
            self.eq_active[c_ids[:, None], self.grasp_eq[:, 5][None]] = False
            self.holding[c_ids] = torch.where(self.holding[c_ids] == 5, -1, self.holding[c_ids])
        ch_grab = (self.task == T_CHEST) & (self.phase == 1) & (self.holding[:, 1] == 1)
        self.phase[ch_grab] = 2
        ib = item_pos[:, 1]
        in_chest = ((ib[:, 0] - cx).abs() < 0.26) & ((ib[:, 1] - cy).abs() < 0.30) & (ib[:, 2] < 0.50) & (ib[:, 2] > 0.05)
        chest_done = (self.task == T_CHEST) & (self.phase == 2) & (self.holding[:, 1] < 0) & in_chest
        task_pay[chest_done] += 15.0
        self.items_done[chest_done] = 1
        self.task_success |= chest_done

        # --- Task 2: CRAFT (pick & place 2 physical planks onto exact 3x3 cells) ---
        slot_a = self.craft_slots[self.craft_slot_a]
        slot_b = self.craft_slots[self.craft_slot_b]
        c01 = (self.task == T_CRAFT) & (self.phase == 0) & (self.holding[:, 1] == 0)
        self.phase[c01] = 1
        ia = item_pos[:, 0]
        on_a = ((ia[:, :2] - slot_a[:, :2]).norm(dim=1) < 0.19) & (ia[:, 2] > B - 0.04) & (ia[:, 2] < B + 0.15)
        c12 = (self.task == T_CRAFT) & (self.phase == 1) & (self.holding[:, 1] < 0) & on_a
        if c12.any():
            self.phase[c12] = 2
            self.items_done[c12] = 1
            task_pay[c12] += 12.0
        # If dropped off target on table, allow immediate re-grasp (phase 1 -> 0)
        c_re0 = (self.task == T_CRAFT) & (self.phase == 1) & (self.holding[:, 1] < 0) & ~on_a & (ia[:, 2] > B - 0.10)
        self.phase[c_re0] = 0
        c23 = (self.task == T_CRAFT) & (self.phase == 2) & (self.holding[:, 1] == 1)
        self.phase[c23] = 3
        on_b = ((ib[:, :2] - slot_b[:, :2]).norm(dim=1) < 0.19) & (ib[:, 2] > B - 0.04) & (ib[:, 2] < B + 0.15)
        craft_done = (self.task == T_CRAFT) & (self.phase == 3) & (self.holding[:, 1] < 0) & on_b
        if craft_done.any():
            self.items_done[craft_done] = 2
            task_pay[craft_done] += 18.0
            self.task_success |= craft_done
        c_re2 = (self.task == T_CRAFT) & (self.phase == 3) & (self.holding[:, 1] < 0) & ~on_b & (ib[:, 2] > B - 0.10)
        self.phase[c_re2] = 2

        # --- Task 3: FURNACE (right-hand pick coal -> squat load lower firebox -> stand -> load ore upper hearth) ---
        ic, io = item_pos[:, 2], item_pos[:, 3]
        f01 = (self.task == T_FURNACE) & (self.phase == 0) & (self.holding[:, 1] == 2)
        self.phase[f01] = 1
        in_fuel = ((ic[:, :2] - self.furn_fuel_pos[:2]).norm(dim=1) < 0.34) & (ic[:, 2] > 0.08) & (ic[:, 2] < 0.42)
        f12 = (self.task == T_FURNACE) & (self.phase == 1) & (self.holding[:, 1] < 0) & in_fuel
        if f12.any():
            self.phase[f12] = 2
            self.items_done[f12] = 1
            task_pay[f12] += 14.0
        f23 = (self.task == T_FURNACE) & (self.phase == 2) & (self.holding[:, 1] == 3)
        self.phase[f23] = 3
        in_ore = ((io[:, :2] - self.furn_ore_pos[:2]).norm(dim=1) < 0.34) & (io[:, 2] > 0.38) & (io[:, 2] < 0.74)
        furn_done = (self.task == T_FURNACE) & (self.phase == 3) & (self.holding[:, 1] < 0) & in_ore
        if furn_done.any():
            self.items_done[furn_done] = 2
            task_pay[furn_done] += 20.0
            self.task_success |= furn_done

        # --- Task 4: CHOP (3 crisp grounded swings breaking oak log into dropped plank) ---
        m_chop = (self.task == T_CHOP) & ~self.task_success
        if m_chop.any():
            r_vel = (palms[:, 1] - self.last_palm[:, 1]) / self.dt - (self.sim.qpos[:, :3] - self.last_root) / self.dt
            aim = obj_pos - palms[:, 1]
            aim = aim / aim.norm(dim=1, keepdim=True).clamp(min=1e-5)
            fwd_spd = (r_vel * aim).sum(1).clamp(min=0.0)
            chop_near = m_chop & (obj_d < 0.48) & near_station
            task_pay = task_pay + 1.8 * self.dt * torch.exp(-obj_d / 0.30) * m_chop.float()
            task_pay = task_pay + 0.14 * fwd_spd.clamp(max=2.5) * chop_near.float()
            hit_now = m_chop & (self.chop_cd == 0) & (obj_d < 0.24) & (fwd_spd > 0.95)
            if hit_now.any():
                self.chop_hits[hit_now] += 1
                self.chop_cd[hit_now] = 15
                task_pay[hit_now] += 4.5
                h_ids = hit_now.nonzero().squeeze(-1)
                shatter = self.chop_hits[h_ids] >= 3
                if (~shatter).any():
                    s_ids = h_ids[~shatter]
                    self.mocap_pos[s_ids, self.log_mocap, 0] = bx + 0.03 * self.chop_hits[s_ids].float()
                if shatter.any():
                    b_ids = h_ids[shatter]
                    self.mocap_pos[b_ids, self.log_mocap, 2] = -5.0
                    qa_a = self.item_qadr[0]
                    self.sim.qpos[b_ids, qa_a:qa_a + 3] = torch.tensor([bx, by, 0.52], device=self.dev)
                    self.sim.qvel[b_ids, self.item_vadr[0]:self.item_vadr[0] + 6] = 0.0
                    task_pay[b_ids] += 10.0
                    self.task_success[b_ids] = True

        # --- Task 5: BUILD (pick block from pedestal -> carry to green pad -> set down cleanly) ---
        b01 = (self.task == T_BUILD) & (self.phase == 0) & (self.holding[:, 1] == 1)
        self.phase[b01] = 1
        on_pad = ((ib[:, 0] - px).abs() < 0.30) & ((ib[:, 1] - py).abs() < 0.30) & (ib[:, 2] < 0.22)
        build_done = (self.task == T_BUILD) & (self.phase == 1) & (self.holding[:, 1] < 0) & on_pad
        if build_done.any():
            self.items_done[build_done] = 1
            task_pay[build_done] += 15.0
            self.task_success |= build_done

        # --- Task 6: SWORD (confident, swift, agile swordsman: athletic strafe/lunge + decisive blade arcs!) ---
        m_sword = (self.task == T_SWORD) & ~self.task_success
        if m_sword.any():
            opp_tgt = self.opp_pos.clone(); opp_tgt[:, 2] = 0.98
            tip_d = (blade_tip - opp_tgt).norm(dim=1)
            blade_v = (blade_tip - self.last_blade_tip) / self.dt - (self.sim.qpos[:, :3] - self.last_root) / self.dt
            blade_spd = blade_v.norm(dim=1)
            aim_o = opp_tgt - blade_tip
            aim_o = aim_o / aim_o.norm(dim=1, keepdim=True).clamp(min=1e-5)
            strike_spd = (blade_v * aim_o).sum(1).clamp(min=0.0)
            in_range = m_sword & ((self.opp_pos[:, :2] - s["pos"][:, :2]).norm(dim=1) < 1.65)
            ready = in_range & (self.sword_cd == 0)
            # Reward agile footwork + confident raised blade + swift decisive cut through opponent!
            task_pay = task_pay + 2.2 * self.dt * torch.exp(-tip_d / 0.55) * ready.float()
            task_pay = task_pay + 0.14 * (0.6 * blade_spd.clamp(max=4.5) + 0.4 * strike_spd.clamp(max=4.0)) * (ready & (tip_d < 0.85)).float()
            # Keep blade poised in confident guard (z > 0.82) during cooldown
            guard_ok = m_sword & (self.sword_cd > 0) & (blade_tip[:, 2] > 0.82)
            task_pay = task_pay + 0.8 * self.dt * guard_ok.float()
            sw_hit = ready & (tip_d < 0.46) & (blade_spd > 2.0)
            if sw_hit.any():
                self.sword_hits[sw_hit] += 1
                self.sword_cd[sw_hit] = 26  # 0.52s athletic recovery & disengage
                self.opp_recoil[sw_hit] = 0.48
                self.opp_dir[sw_hit] = -self.opp_dir[sw_hit]  # reverse strafe direction after clash!
                task_pay[sw_hit] += 7.5
                s_done = sw_hit & (self.sword_hits >= 3)
                task_pay[s_done] += 14.0
                self.task_success |= s_done

        self.last_palm = palms.clone()
        self.last_blade_tip = blade_tip.clone()
        self.last_root = self.sim.qpos[:, :3].clone()

        # ---------------- BALANCED REAL-WORLD G1 STABILITY + FMP HUMAN STYLE ----------------
        # Deliberately modest positive baseline (~2.2/s) so active task execution (+60..+150) ALWAYS beats freezing!
        foot = self.site[:, self.feet]
        foot_h = foot[..., 2] - self.site_z0
        down = foot_h < CONTACT_HEIGHT
        foot_v = (foot[..., :2] - self.foot_xy).norm(dim=-1) / self.dt
        foot_v = torch.where(self.fresh[:, None], torch.zeros_like(foot_v), foot_v)
        self.foot_xy = foot[..., :2].clone()
        self.fresh[:] = False

        yaw_err = torch.atan2(torch.sin(stand_yaw - s["yaw"]), torch.cos(stand_yaw - s["yaw"]))
        turn = yaw_err.clamp(-1.5, 1.5)
        torso_grav = quat_rotate_inverse(self.xquat[:, self.torso], self.down)
        q = self.sim.qpos[:, self.qadr]

        reaching_now = (near_station | (self.task == T_SWORD)) & ~self.task_success
        l_idle = ~(reaching_now & (active_hand == 0))
        r_idle = ~(reaching_now & (active_hand == 1))
        arm_err_l = (q[:, self.larm_idx] - self.rest_arm_q[self.larm_idx]).square().mean(1)
        arm_err_r = (q[:, self.rarm_idx] - self.rest_arm_q[self.rarm_idx]).square().mean(1)
        leg_err = (q[:, self.leg_idx] - self.default_q[self.leg_idx]).square().mean(1)
        waist_err = (q[:, self.waist_idx] - self.default_q[self.waist_idx]).square().mean(1)
        leg_posture = torch.where(squat_ok | (self.task == T_SWORD), torch.exp(-leg_err / 0.90), torch.exp(-leg_err / 0.28))
        idle_arm_posture = 0.5 * (torch.exp(-arm_err_l / 0.18) * l_idle.float() + torch.exp(-arm_err_r / 0.18) * r_idle.float())
        sh_p = q[:, self.sh_pitch_idx]
        arm_flail = ((sh_p - 0.70).clamp(min=0) + (-1.85 - sh_p).clamp(min=0)).square().sum(1)

        # Higher locomotion tracking & upright athletic posture during swift swordplay and door walk-through!
        lin_w = torch.where((self.task == T_SWORD) | ((self.task == T_DOOR) & (self.phase == 1)), 1.7, 0.75)
        up_w = torch.where(self.task == T_SWORD, 1.25, 0.65)
        t = dict(
            track_lin=lin_w * torch.exp(-((self.vel_w - s["vel_w"]).square().sum(1) + 0.4 * s["lin"][:, 2].square()) / 0.28),
            track_ang=0.55 * torch.exp(-((turn - s["ang"][:, 2]).square() + s["ang"][:, :2].square().sum(1)) / 0.45),
            upright=up_w * torch.exp(-torso_grav[:, :2].square().sum(1) / 0.10),
            leg_pose=0.25 * leg_posture + 0.15 * torch.exp(-waist_err / 0.18),
            arm_pose=0.35 * idle_arm_posture - 1.2 * arm_flail,
            body_ang_vel=-0.06 * s["ang"][:, :2].square().sum(1),
            joint_limits=-1.2 * ((q - self.soft_hi).clamp(min=0) + (self.soft_lo - q).clamp(min=0)).sum(1),
            action_rate=-0.16 * (joints - previous).square().sum(1),
            action_accel=-0.06 * (joints - 2.0 * previous + prev2).square().sum(1),
            joint_vel=-0.0010 * s["jv"][:, :15].square().sum(1) - 0.0002 * s["jv"][:, 15:].square().sum(1),
            torque_eff=-0.0015 * joints.square().sum(1),
            foot_slip=-0.50 * (foot_v.square() * down).sum(1),
            foot_clear=-0.8 * ((foot_h - 0.08).abs() * foot_v).sum(1) * (self.speed > 0.15).float(),
        )
        if self.fmp is not None:
            r_fmp, _ = self.fmp.step_reward(cond_raw=None, done=None)
            t["fmp_human"] = self.fmp_weight * r_fmp
        r = sum(t.values()) * self.dt + task_pay

        # Natural human reaching lean (36 deg, 42 deg when squatting) while still forbidding knee-diving (min_z=0.56m)!
        min_z = torch.where(squat_ok, torch.full_like(s["z"], 0.36), torch.full_like(s["z"], 0.56))
        nan = torch.isnan(self.sim.qpos).any(1) | (self.sim.qvel.abs().amax(1) > 80.0)
        max_tilt = torch.where(squat_ok, torch.full_like(s["z"], -math.cos(math.radians(42.0))), torch.full_like(s["z"], -math.cos(math.radians(36.0))))
        fell = (torso_grav[:, 2] > max_tilt) | (s["grav"][:, 2] > max_tilt) | (s["z"] < min_z) | nan
        timed_out = ((self.steps >= self.max_steps) | self.task_success) & ~fell
        done = fell | timed_out
        r = (r - 8.0 * fell.float()).nan_to_num(0.0).clamp(-20.0, 25.0)

        self.ep_ret += r
        self.ep_len += 1
        if self.steps[0] % 24 == 0:
            self.terms = {k: float(v.mean()) for k, v in t.items()}
            self.terms["slip"] = float((foot_v * down).sum() / down.sum().clamp(min=1))

        ids = done.nonzero().squeeze(-1)
        if len(ids):
            self.done_ret += self.ep_ret[ids].tolist()
            self.done_len += self.ep_len[ids].tolist()
            for ti, ok, fl in zip(self.task[ids].tolist(), self.task_success[ids].tolist(), fell[ids].tolist()):
                nm = TASK_NAMES[ti]
                self.by_task_ok[nm].append(float(ok))
                self.by_task_fall[nm].append(float(fl))
            self._reset(ids)

        o, s = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o[:, None]], 1)
        if len(ids):
            self.hist[ids] = o[ids, None]
        return self.hist.clone(), self._priv(o, s), r, done, timed_out

    def pop_stats(self) -> dict[str, tuple[float, float]]:
        out = {}
        for nm in TASK_NAMES:
            if self.by_task_ok[nm]:
                out[nm] = (sum(self.by_task_ok[nm]) / len(self.by_task_ok[nm]),
                           sum(self.by_task_fall[nm]) / len(self.by_task_fall[nm]))
                self.by_task_ok[nm].clear()
                self.by_task_fall[nm].clear()
        return out
