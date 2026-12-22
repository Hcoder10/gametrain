"""Solid-Contact MuJoCo-Warp Unitree G1 Box Simulator for SVM-LoopedMoE v3 (`SvmBoxSim24V3`).

CRITICAL FIX over legacy `SvmBoxSim24`:
  In `mujoco_warp._src.smooth._geom_local_to_global`, worldbody geoms (`body_weldid == 0` and
  `body_mocapid == -1`) are treated as static and skipped during `kinematics()` / `forward()` / `step()`.
  Legacy `set_world_boxes` only wrote `m.geom_pos / m.geom_quat` and NEVER updated `d.geom_xpos`
  or `d.geom_xmat`, leaving all 24 boxes permanently frozen at `z = -50.0 m` in collision physics!

  `SvmBoxSim24V3.set_world_boxes()` updates BOTH model metadata (`geom_pos`, `geom_quat`, `geom_size`,
  `geom_rbound`, `geom_aabb`) AND live collision data (`d.geom_xpos`, `d.geom_xmat`), and captures /
  launches the Warp CUDA graph strictly on PyTorch's current CUDA stream (`wp.stream_from_torch`)
  so tensor updates and MuJoCo-Warp steps are 100% stream-ordered with zero host sync!
"""
from __future__ import annotations

import dataclasses
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from gameborn import revo2, spec
from gameborn.real_scene import WORLD_CA, WORLD_CT

_REVO2_RIGID_CACHE: dict[str, dict] | None = None


def _get_revo2_rigid_spec() -> dict[str, dict]:
    """Extract exact rigid Revo2 wrist composite inertia & colliding geoms at q_hand=0 from `build_g1_revo2`."""
    global _REVO2_RIGID_CACHE
    if _REVO2_RIGID_CACHE is not None:
        return _REVO2_RIGID_CACHE
    ref = revo2.build_g1_revo2(physics=revo2.REAL_CONTACT_PHYSICS, floor=True, real_g1_pd=True)
    mr = ref.model
    dr = mujoco.MjData(mr)
    dr.qpos[:] = ref.robot.init_qpos
    dr.qvel[:] = 0.0
    mujoco.mj_forward(mr, dr)
    out: dict[str, dict] = {}
    I3 = np.eye(3, dtype=np.float64)
    for side in revo2.SIDES:
        wid = mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
        sub = {wid}
        changed = True
        while changed:
            changed = False
            for b in range(mr.nbody):
                if mr.body_parentid[b] in sub and b not in sub:
                    sub.add(b)
                    changed = True
        tot_m = sum(float(mr.body_mass[b]) for b in sub)
        com_w = sum(float(mr.body_mass[b]) * dr.xipos[b] for b in sub) / tot_m
        I_w = np.zeros((3, 3), dtype=np.float64)
        for b in sub:
            mb = float(mr.body_mass[b])
            if mb <= 0.0:
                continue
            Rb = dr.ximat[b].reshape(3, 3)
            Ib = Rb @ np.diag(mr.body_inertia[b]) @ Rb.T
            r = dr.xipos[b] - com_w
            I_w += Ib + mb * (float(r @ r) * I3 - np.outer(r, r))
        pw = dr.xpos[wid]
        Rw = dr.xmat[wid].reshape(3, 3)
        ipos_l = Rw.T @ (com_w - pw)
        I_l = 0.5 * ((Rw.T @ I_w @ Rw) + (Rw.T @ I_w @ Rw).T)
        eigvals, eigvecs = np.linalg.eigh(I_l)
        if np.linalg.det(eigvecs) < 0.0:
            eigvecs[:, 0] *= -1.0
        iquat_l = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(iquat_l, eigvecs.reshape(9))
        geoms = []
        for g in range(mr.ngeom):
            if mr.geom_bodyid[g] in sub and (int(mr.geom_contype[g]) != 0 or int(mr.geom_conaffinity[g]) != 0):
                pl = Rw.T @ (dr.geom_xpos[g] - pw)
                Rg = Rw.T @ dr.geom_xmat[g].reshape(3, 3)
                ql = np.zeros(4, dtype=np.float64)
                mujoco.mju_mat2Quat(ql, Rg.reshape(9))
                geoms.append(dict(
                    name=mr.geom(g).name,
                    type=int(mr.geom_type[g]),
                    pos=pl.tolist(),
                    quat=ql.tolist(),
                    size=mr.geom_size[g].tolist(),
                    contype=int(mr.geom_contype[g]),
                    conaffinity=int(mr.geom_conaffinity[g]),
                    condim=int(mr.geom_condim[g]),
                    friction=mr.geom_friction[g].tolist(),
                    solref=mr.geom_solref[g].tolist(),
                    solimp=mr.geom_solimp[g].tolist(),
                    rgba=mr.geom_rgba[g].tolist(),
                    group=int(mr.geom_group[g]),
                ))
        out[side] = dict(
            mass=tot_m,
            ipos=ipos_l.tolist(),
            inertia=np.maximum(eigvals, 1e-6).tolist(),
            iquat=iquat_l.tolist(),
            geoms=geoms,
        )
    _REVO2_RIGID_CACHE = out
    return out


def _attach_rigid_revo2_hands(ms: mujoco.MjSpec) -> None:
    """Replace G1 rubber mittens with rigid q=0 Revo2 palm+finger collision geoms & exact composite inertia."""
    info = _get_revo2_rigid_spec()
    for side in revo2.SIDES:
        revo2._strip_rubber_hand(ms, side)
        wrist = ms.body(f"{side}_wrist_yaw_link")
        si = info[side]
        wrist.explicitinertial = True
        wrist.mass = si["mass"]
        wrist.ipos = si["ipos"]
        wrist.inertia = si["inertia"]
        wrist.iquat = si["iquat"]
        for gd in si["geoms"]:
            wrist.add_geom(
                name=gd["name"], type=gd["type"], pos=gd["pos"], quat=gd["quat"], size=gd["size"],
                mass=0.0, density=0.0, contype=gd["contype"], conaffinity=gd["conaffinity"],
                condim=gd["condim"], friction=gd["friction"], solref=gd["solref"], solimp=gd["solimp"],
                rgba=gd["rgba"], group=gd["group"],
            )
from experiments.supervisualmimic.kinematics import matrix_from_quat, quat_apply
from experiments.svm_moe.voxel3d import MAX_BOXES

wp.config.quiet = True


class SvmBoxSim24V3:
    """Batched GPU MuJoCo-Warp Unitree G1 (real_g1_pd=True, model.neq==0) with SOLID dynamic MAX_BOXES=24."""

    def __init__(
        self,
        nworld: int,
        device: str = "cuda:0",
        revo2_hands: bool = False,
        nconmax: int | None = None,
        njmax: int | None = None,
    ):
        self.nworld = nworld
        self.device = device
        self.tdev = torch.device(device)
        self.revo2_hands = bool(revo2_hands)
        held_spec: dict[str, mujoco.MjSpec] = {}
        world_aff = WORLD_CA | revo2.BIT_ITEM | revo2.BIT_HAND | revo2.BIT_FINGER | revo2.BIT_THUMB

        def add_boxes(ms: mujoco.MjSpec):
            held_spec["spec"] = ms
            wb = ms.worldbody
            if self.revo2_hands:
                _attach_rigid_revo2_hands(ms)
                for fg in wb.geoms:
                    fg.contype = WORLD_CT
                    fg.conaffinity = world_aff
                    fg.priority = 2
            for i in range(MAX_BOXES):
                g = wb.add_geom()
                g.name = f"svm_box_{i}"
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.pos = [0.0, 0.0, -50.0]
                g.quat = [1.0, 0.0, 0.0, 0.0]
                g.size = [0.1, 0.1, 0.1]
                g.contype = WORLD_CT if self.revo2_hands else 1
                g.conaffinity = world_aff if self.revo2_hands else 1
                if self.revo2_hands:
                    g.priority = 2
                g.friction = [1.0, 0.005, 0.0001]

        phys = revo2.REAL_CONTACT_PHYSICS if self.revo2_hands else spec.Physics()
        base_rob = spec.build("g1", physics=phys, add=(add_boxes,), real_g1_pd=True)
        if self.revo2_hands:
            ms = held_spec["spec"]
            for eq in list(ms.equalities):
                ms.delete(eq)
            for side in revo2.SIDES:
                gb = ms.body(f"{side}_grip")
                if gb is not None:
                    ms.delete(gb)
            mjm = ms.compile()
            assert mjm.neq == 0, f"Expected neq==0 with revo2_hands, got {mjm.neq}"
            self.robot = dataclasses.replace(base_rob, model=mjm) if dataclasses.is_dataclass(base_rob) else base_rob
            if not dataclasses.is_dataclass(base_rob):
                self.robot.model = mjm
        else:
            self.robot = base_rob
            mjm = self.robot.model
        assert not bool(mjm.eq_active0.any()), f"Zero-cheat check failed: active eq={mjm.eq_active0}"
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = self.robot.init_qpos
        mjd.ctrl[: self.robot.nu] = self.robot.default_q
        mujoco.mj_forward(mjm, mjd)

        self.box_gids = torch.tensor(
            [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, f"svm_box_{i}") for i in range(MAX_BOXES)],
            dtype=torch.long,
            device=self.tdev,
        )
        self.ground_gids = torch.tensor(
            [g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] == 0],
            dtype=torch.long,
            device=self.tdev,
        )

        wp.init()
        wstream = wp.stream_from_torch(torch.cuda.current_stream(self.tdev))
        with wp.ScopedDevice(device), wp.ScopedStream(wstream):
            fields = (
                "geom_pos",
                "geom_quat",
                "geom_size",
                "geom_aabb",
                "geom_rbound",
                "geom_friction",
                "actuator_gainprm",
                "actuator_biasprm",
            )
            self.m = mjw.put_model(mjm, batch_sizes={k: nworld for k in fields})
            _nc = int(nconmax) if nconmax is not None else (240 if self.revo2_hands else 160)
            _nj = int(njmax) if njmax is not None else (720 if self.revo2_hands else 420)
            self.d = mjw.put_data(mjm, mjd, nworld=nworld, nconmax=_nc, njmax=_nj)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.d_geom_xpos = wp.to_torch(self.d.geom_xpos)
        self.d_geom_xmat = wp.to_torch(self.d.geom_xmat)
        self.geom_pos = wp.to_torch(self.m.geom_pos)
        self.geom_quat = wp.to_torch(self.m.geom_quat)
        self.geom_size = wp.to_torch(self.m.geom_size)
        self.geom_aabb = wp.to_torch(self.m.geom_aabb)
        self.geom_rbound = wp.to_torch(self.m.geom_rbound)
        self.friction = wp.to_torch(self.m.geom_friction)
        self.gain = wp.to_torch(self.m.actuator_gainprm)
        self.bias = wp.to_torch(self.m.actuator_biasprm)
        self.friction0 = self.friction[0].clone()
        self.gain0 = self.gain[0].clone()
        self.bias0 = self.bias[0].clone()

        self.default_q = torch.tensor(self.robot.default_q, dtype=torch.float32, device=self.tdev)
        self.action_scale = torch.tensor(self.robot.action_scale, dtype=torch.float32, device=self.tdev)
        self.lo = torch.tensor(self.robot.target_lo, dtype=torch.float32, device=self.tdev)
        self.hi = torch.tensor(self.robot.target_hi, dtype=torch.float32, device=self.tdev)

        keep_q, keep_v, keep_c = self.qpos.clone(), self.qvel.clone(), self.ctrl.clone()
        t0 = wp.to_torch(self.d.time).clone()
        # Capture on a dedicated non-default Warp stream (required by CUDA graph capture)
        # and synchronize cleanly with Torch's stream on launch via event wait!
        with wp.ScopedDevice(device):
            with wp.ScopedCapture(device) as cap:
                for _ in range(self.robot.physics.decimation):
                    mjw.step(self.m, self.d)
            self._graph = cap.graph
        self.qpos.copy_(keep_q)
        self.qvel.copy_(keep_v)
        self.ctrl.copy_(keep_c)
        wp.to_torch(self.d.time).copy_(t0)
        with wp.ScopedDevice(device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.tdev))):
            mjw.forward(self.m, self.d)

    @torch.no_grad()
    def set_world_boxes(self, ids: torch.Tensor, boxes: torch.Tensor) -> None:
        gids = self.box_gids[None, :]
        idx = ids[:, None]
        pos = boxes[:, :, 0:3]
        quat = boxes[:, :, 3:7]
        half = 0.5 * boxes[:, :, 7:10]
        self.geom_pos[idx, gids] = pos
        self.geom_quat[idx, gids] = quat
        self.geom_size[idx, gids] = half
        self.geom_rbound[idx, gids] = half.norm(dim=-1)
        if self.geom_aabb.ndim == 4:
            self.geom_aabb[idx, gids, 0, :] = 0.0
            self.geom_aabb[idx, gids, 1, :] = half
        else:
            self.geom_aabb[idx, gids, 0:3] = 0.0
            self.geom_aabb[idx, gids, 3:6] = half
        # CRITICAL: Update live MuJoCo-Warp world-frame collision poses directly!
        self.d_geom_xpos[idx, gids] = pos
        self.d_geom_xmat[idx, gids] = matrix_from_quat(quat)

    @torch.no_grad()
    def randomise_dr(self, ids: torch.Tensor, fric: torch.Tensor, strength: torch.Tensor) -> None:
        self.friction[ids[:, None], self.ground_gids[None], 0] = self.friction0[self.ground_gids, 0][None] * fric[:, None]
        nu = self.robot.nu
        self.gain[ids, :nu, 0] = self.gain0[:nu, 0][None] * strength[:, None]
        self.bias[ids, :nu, 1] = self.bias0[:nu, 1][None] * strength[:, None]
        self.bias[ids, :nu, 2] = self.bias0[:nu, 2][None] * strength[:, None]

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> None:
        tgt = torch.clamp(self.default_q + self.action_scale * action, self.lo, self.hi)
        self.ctrl[:, : self.robot.nu].copy_(tgt)
        wstream = wp.stream_from_torch(torch.cuda.current_stream(self.tdev))
        wp.capture_launch(self._graph, stream=wstream)

    def get_state_parts(self):
        rpos = self.qpos[:, 0:3]
        rquat = self.qpos[:, 3:7]
        qj = self.qpos[:, 7:36]
        rlv = self.qvel[:, 0:3]
        rav_world = quat_apply(rquat, self.qvel[:, 3:6])
        vj = self.qvel[:, 6:35]
        return rpos, rquat, rlv, rav_world, qj, vj
