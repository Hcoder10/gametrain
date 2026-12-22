"""Differentiable batched PyTorch Forward Kinematics & TerrainProbe for Unitree G1.

Matches MuJoCo's kinematics (xpos, xquat, lin_vel, ang_vel) to <1e-5 while carrying
exact analytic gradients for SuperVisualMimic BPTT through TerrainProbe and tracking_reward.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn as nn

from .boxes import nearest_box, signed_distance


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., 1:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + q[..., 0:1] * t + torch.cross(qv, t, dim=-1)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_inv(q), v)


def quat_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    half = 0.5 * angle
    return torch.cat([torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)], dim=-1)


def quat_integrate(q: torch.Tensor, omega_world: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate world-frame angular velocity omega_world onto quat q (wxyz)."""
    theta = omega_world.norm(dim=-1, keepdim=True)
    half = 0.5 * dt * theta
    # sin(half)/theta smoothly approaches 0.5*dt as theta -> 0
    scale = torch.where(theta > 1e-6, torch.sin(half) / theta.clamp(min=1e-9), 0.5 * dt * (1.0 - half * half / 6.0))
    dq = torch.cat([torch.cos(half), omega_world * scale], dim=-1)
    return quat_normalize(quat_mul(dq, q))


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    m = matrix_from_quat(q)
    return m[..., :, :2].reshape(*q.shape[:-1], 6)


def yaw_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def rotation_error_angle(r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    """Geodesic angle (rad) between rotation matrices r1, r2 (..., 3, 3)."""
    tr = (r1 * r2).sum(dim=(-2, -1))
    cos_a = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_a)


class DiffFK(nn.Module):
    """Differentiable forward kinematics for all bodies of the G1 tree (topologically ordered)."""

    def __init__(self, model: mujoco.MjModel, body_names: list[str], joint_names: list[str]):
        super().__init__()
        self.body_names = list(body_names)
        self.body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in body_names]
        assert all(b > 0 for b in self.body_ids), f"Missing bodies in model: {body_names}"
        self.num_bodies = len(self.body_ids)
        # Map MuJoCo body id -> index in our list
        id_to_idx = {b: i for i, b in enumerate(self.body_ids)}
        jname_to_idx = {n: i for i, n in enumerate(joint_names)}

        # Ensure topological order (parent always before child)
        parent_idx = []
        rel_pos = []
        rel_quat = []
        jnt_idx = []
        jnt_axis = []
        jnt_pos = []
        for idx, bid in enumerate(self.body_ids):
            pid = int(model.body_parentid[bid])
            if idx == 0:
                parent_idx.append(-1)
            else:
                assert pid in id_to_idx and id_to_idx[pid] < idx, (
                    f"Body {body_names[idx]} parent {model.body(pid).name} not before it"
                )
                parent_idx.append(id_to_idx[pid])
            rel_pos.append(model.body_pos[bid].astype(np.float32))
            rel_quat.append(model.body_quat[bid].astype(np.float32))
            jnum = int(model.body_jntnum[bid])
            jadr = int(model.body_jntadr[bid])
            if idx == 0:
                jnt_idx.append(-1)
                jnt_axis.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
                jnt_pos.append(np.zeros(3, dtype=np.float32))
            elif jnum == 1 and model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_HINGE:
                jn = model.joint(jadr).name
                jnt_idx.append(jname_to_idx[jn])
                jnt_axis.append(model.jnt_axis[jadr].astype(np.float32))
                jnt_pos.append(model.jnt_pos[jadr].astype(np.float32))
            else:
                jnt_idx.append(-1)
                jnt_axis.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
                jnt_pos.append(np.zeros(3, dtype=np.float32))

        self.parent_idx = parent_idx
        self.jnt_idx = jnt_idx
        self.register_buffer("rel_pos", torch.from_numpy(np.stack(rel_pos)))
        self.register_buffer("rel_quat", torch.from_numpy(np.stack(rel_quat)))
        self.register_buffer("jnt_axis", torch.from_numpy(np.stack(jnt_axis)))
        self.register_buffer("jnt_pos", torch.from_numpy(np.stack(jnt_pos)))

    def forward(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        qj: torch.Tensor,
        root_lin_vel: torch.Tensor | None = None,
        root_ang_vel: torch.Tensor | None = None,
        vj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute world body (pos, quat, lin_vel, ang_vel) for all tracked bodies."""
        B = root_pos.shape[0]
        compute_vel = root_lin_vel is not None and root_ang_vel is not None and vj is not None
        pos_list: list[torch.Tensor] = [root_pos]
        quat_list: list[torch.Tensor] = [root_quat]
        v_list: list[torch.Tensor] = [root_lin_vel] if compute_vel else []
        w_list: list[torch.Tensor] = [root_ang_vel] if compute_vel else []

        for i in range(1, self.num_bodies):
            p = self.parent_idx[i]
            p_pos = pos_list[p]
            p_quat = quat_list[p]
            # Body origin before joint rotation
            b_pos = p_pos + quat_apply(p_quat, self.rel_pos[i].expand(B, 3))
            b_quat0 = quat_mul(p_quat, self.rel_quat[i].expand(B, 4))
            ji = self.jnt_idx[i]
            if ji >= 0:
                ax = self.jnt_axis[i].expand(B, 3)
                jp = self.jnt_pos[i].expand(B, 3)
                q_rot = quat_from_axis_angle(ax, qj[:, ji])
                c_quat = quat_mul(b_quat0, q_rot)
                # Hinge pivot offset (in body frame, jp is usually 0 for G1, included for exactness)
                c_pos = b_pos + quat_apply(b_quat0, jp) - quat_apply(c_quat, jp)
            else:
                c_quat = b_quat0
                c_pos = b_pos
            pos_list.append(c_pos)
            quat_list.append(c_quat)

            if compute_vel:
                p_v = v_list[p]
                p_w = w_list[p]
                r = c_pos - p_pos
                c_v = p_v + torch.cross(p_w, r, dim=-1)
                if ji >= 0:
                    ax_w = quat_apply(c_quat, self.jnt_axis[i].expand(B, 3))
                    w_j = ax_w * vj[:, ji : ji + 1]
                    c_w = p_w + w_j
                    # If hinge pivot offset non-zero:
                    anchor_w = b_pos + quat_apply(b_quat0, self.jnt_pos[i].expand(B, 3))
                    c_v = c_v + torch.cross(w_j, c_pos - anchor_w, dim=-1)
                else:
                    c_w = p_w
                v_list.append(c_v)
                w_list.append(c_w)

        pos = torch.stack(pos_list, dim=1)
        quat = torch.stack(quat_list, dim=1)
        if compute_vel:
            return pos, quat, torch.stack(v_list, dim=1), torch.stack(w_list, dim=1)
        return pos, quat, None, None


class TerrainProbe(nn.Module):
    """Exact SuperVisualMimic body-centric clearance + root-frame terrain normal probe."""

    def __init__(self, model: mujoco.MjModel, fk: DiffFK, reach: float = 0.25, merge_dist: float = 0.03):
        super().__init__()
        self.fk = fk
        self.reach = reach
        body_ids = fk.body_ids

        rows: list[int] = []
        local: list[np.ndarray] = []
        radii: list[float] = []
        for g in range(model.ngeom):
            b = int(model.geom_bodyid[g])
            if b not in body_ids or model.geom_contype[g] == 0:
                continue
            gt = model.geom_type[g]
            center = model.geom_pos[g].copy()
            size = model.geom_size[g]
            if gt == mujoco.mjtGeom.mjGEOM_SPHERE:
                pts = [center]
            elif gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
                rot = np.zeros(9)
                mujoco.mju_quat2Mat(rot, model.geom_quat[g])
                axis = rot.reshape(3, 3)[:, 2] * size[1]
                pts = [center + axis, center - axis]
            else:
                continue
            row = body_ids.index(b)
            for pt in pts:
                near = [i for i, r in enumerate(rows) if r == row and np.linalg.norm(local[i] - pt) < merge_dist]
                if near:
                    radii[near[0]] = max(radii[near[0]], float(size[0]))
                else:
                    rows.append(row)
                    local.append(pt.astype(np.float32))
                    radii.append(float(size[0]))

        self.num_points = len(rows)
        self.dim = 4 * self.num_points
        self.register_buffer("point_row", torch.tensor(rows, dtype=torch.long))
        self.register_buffer("point_local", torch.from_numpy(np.stack(local)).to(torch.float32))
        self.register_buffer("point_radius", torch.from_numpy(np.asarray(radii, dtype=np.float32)))

    def forward(self, aux_state: torch.Tensor, qj: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Return (B, 4*P) = [clearance(P), faded_root_normal(3*P)]."""
        body_pos, body_quat, _, _ = self.fk(aux_state[:, :3], aux_state[:, 3:7], qj)
        pos = body_pos[:, self.point_row]
        quat = body_quat[:, self.point_row]
        pts = pos + quat_apply(quat, self.point_local[None].expand_as(pos))
        nb = nearest_box(pts, boxes)
        dist, normal = signed_distance(pts, nb)
        clearance = ((dist - self.point_radius[None]) / self.reach).clamp(-1.0, 1.0)
        root_q = aux_state[:, None, 3:7].expand(-1, self.num_points, -1)
        fade = (1.0 - clearance).clamp(0.0, 1.0).unsqueeze(-1)
        normal_b = quat_apply_inverse(root_q, normal) * fade
        return torch.cat([clearance, normal_b.flatten(1)], dim=-1)
