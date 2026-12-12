"""Differentiable fingertip positions from the pinned MuJoCo body tree."""

import mujoco
import torch
from torch import nn

from .models import qmul, qrot


class DifferentiableFingertips(nn.Module):
    def __init__(self, model, tip_sites):
        super().__init__()
        self.parents = [int(x) for x in model.body_parentid]
        self.joint_qpos = []
        for b in range(model.nbody):
            j = int(model.body_jntadr[b]) if model.body_jntnum[b] else -1
            self.joint_qpos.append(int(model.jnt_qposadr[j]) - 7 if j >= 0 and b != 1 else -1)
        self.register_buffer(
            "body_pos", torch.as_tensor(model.body_pos.copy(), dtype=torch.float32)
        )
        self.register_buffer(
            "body_quat", torch.as_tensor(model.body_quat.copy(), dtype=torch.float32)
        )
        self.register_buffer("axis", torch.as_tensor(model.jnt_axis.copy(), dtype=torch.float32))
        self.register_buffer(
            "joint_pos", torch.as_tensor(model.jnt_pos.copy(), dtype=torch.float32)
        )
        self.tip_bodies = [int(model.site_bodyid[i]) for i in tip_sites]
        chains = []
        for body in self.tip_bodies:
            chain = []
            while body > 1:
                chain.append(body)
                body = self.parents[body]
            chains.append(chain[::-1])
        depth = max(map(len, chains))
        bodies = torch.tensor([chain + [0] * (depth - len(chain)) for chain in chains])
        joints = torch.tensor([self.joint_qpos[body] for body in bodies.flatten()]).reshape_as(
            bodies
        )
        self.register_buffer("chain_bodies", bodies, persistent=False)
        self.register_buffer("chain_joints", joints, persistent=False)
        self.batched_tips = True
        self.register_buffer(
            "tip_pos", torch.as_tensor(model.site_pos[tip_sites].copy(), dtype=torch.float32)
        )
        # Collision-mesh vertices in the corresponding fingertip body frame.
        tip_geoms = []
        vertices = []
        for finger, body in enumerate(self.tip_bodies, start=1):
            geom = next(
                g
                for g in range(model.ngeom)
                if model.geom_bodyid[g] == body
                and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g]))
                == f"finger{finger}_tip_link_collision"
            )
            tip_geoms.append(geom)
            mesh = int(model.geom_dataid[geom])
            begin = int(model.mesh_vertadr[mesh])
            count = int(model.mesh_vertnum[mesh])
            local = torch.as_tensor(
                model.mesh_vert[begin : begin + count].copy(), dtype=torch.float32
            )
            geom_quat = torch.as_tensor(model.geom_quat[geom].copy(), dtype=torch.float32)
            geom_pos = torch.as_tensor(model.geom_pos[geom].copy(), dtype=torch.float32)
            vertices.append(geom_pos + qrot(geom_quat.expand(count, -1), local))
        if len({len(v) for v in vertices}) != 1:
            raise ValueError("tip collision meshes must have matching vertex counts")
        self.register_buffer("tip_mesh_vertices", torch.stack(vertices), persistent=False)

    def _body_frames(self, joint_q):
        """Body positions and rotations in the free-joint palm frame."""
        body_pos = self.body_pos.to(joint_q)
        body_quat = self.body_quat.to(joint_q)
        axis = self.axis.to(joint_q)
        joint_pos = self.joint_pos.to(joint_q)
        shape = joint_q.shape[:-1]
        zeros = torch.zeros(*shape, 3, device=joint_q.device, dtype=joint_q.dtype)
        one = torch.ones(*shape, 1, device=joint_q.device, dtype=joint_q.dtype)
        identity = torch.cat([one, zeros], -1)
        positions = [zeros, zeros]
        rotations = [identity, identity]
        for b in range(2, len(self.parents)):
            parent = self.parents[b]
            p = positions[parent] + qrot(rotations[parent], body_pos[b].expand_as(zeros))
            r = qmul(rotations[parent], body_quat[b].expand_as(identity))
            joint = self.joint_qpos[b]
            if joint >= 0:
                j = joint + 1
                angle = joint_q[..., joint : joint + 1]
                jr = torch.cat(
                    [torch.cos(angle / 2), axis[j].expand_as(zeros) * torch.sin(angle / 2)], -1
                )
                anchor = joint_pos[j].expand_as(zeros)
                p = p + qrot(r, anchor - qrot(jr, anchor))
                r = qmul(r, jr)
            positions.append(p)
            rotations.append(r)
        return positions, rotations

    def _tip_frames(self, joint_q):
        if not self.batched_tips:
            positions, rotations = self._body_frames(joint_q)
            return (
                torch.stack([positions[b] for b in self.tip_bodies], -2),
                torch.stack([rotations[b] for b in self.tip_bodies], -2),
            )

        # All five branches are independent in the palm frame. Evaluate joints
        # across branches in parallel and compose transforms by tree depth.
        joints = self.chain_joints.clamp(min=0)
        angle = torch.where(self.chain_joints >= 0, joint_q[..., joints], 0).unsqueeze(-1) / 2
        local_rotation = torch.cat(
            (angle.cos(), self.axis.to(joint_q)[joints + 1] * angle.sin()), -1
        )
        local_pos = self.body_pos.to(joint_q)[self.chain_bodies]
        local_quat = self.body_quat.to(joint_q)[self.chain_bodies]
        axis_anchor = self.joint_pos.to(joint_q)[joints + 1]
        anchor_offset = axis_anchor - qrot(
            local_rotation, axis_anchor.expand_as(local_rotation[..., 1:])
        )
        position = joint_q.new_zeros((*joint_q.shape[:-1], len(self.tip_bodies), 3))
        rotation = torch.cat((torch.ones_like(position[..., :1]), position), -1)
        for depth in range(self.chain_bodies.shape[-1]):
            position = position + qrot(rotation, local_pos[:, depth].expand_as(position))
            rotation = qmul(rotation, local_quat[:, depth])
            position = position + qrot(rotation, anchor_offset[..., depth, :])
            rotation = qmul(rotation, local_rotation[..., depth, :])
        return position, rotation

    def forward(self, joint_q):
        positions, rotations = self._tip_frames(joint_q)
        return positions + qrot(rotations, self.tip_pos.to(joint_q).expand_as(positions))

    def ground_gaps(self, joint_q, root_pos, root_quat, ground_z=0.0):
        """Lowest collision-mesh vertex height above a horizontal ground plane."""
        positions, rotations = self._tip_frames(joint_q)
        local = self.tip_mesh_vertices.to(joint_q).expand(*joint_q.shape[:-1], -1, -1, -1)
        if not self.batched_tips:
            gaps = []
            for finger in range(len(self.tip_bodies)):
                points = local[..., finger, :, :]
                shape = (*points.shape[:-1], 4)
                palm = positions[..., finger, None, :] + qrot(
                    rotations[..., finger, None, :].expand(shape), points
                )
                world = root_pos[..., None, :] + qrot(root_quat[..., None, :].expand(shape), palm)
                gaps.append(world[..., 2].amin(-1) - ground_z)
            return torch.stack(gaps, -1)
        body_quat = rotations.unsqueeze(-2).expand(*local.shape[:-1], 4)
        palm_points = positions.unsqueeze(-2) + qrot(body_quat, local)
        world_quat = root_quat[..., None, None, :].expand(*local.shape[:-1], 4)
        world_z = (root_pos[..., None, None, :] + qrot(world_quat, palm_points))[..., 2]
        return world_z.amin(-1) - ground_z


class DifferentiableCollisionGeometry(nn.Module):
    """Exact mesh/plane distances for all collidable WUJI segments.

    Diagnostics only: the residual WM input/checkpoint is unchanged. The minimum
    mesh vertex is piecewise differentiable; vertex switches are not smoothed or
    represented as collision-free guarantees.
    """

    def __init__(self, model, fingertips):
        super().__init__()
        self.fingertips = fingertips
        self.geom_ids, body_ids, vertices, vertex_geom = [], [], [], []
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] == 0 or not (
                model.geom_contype[geom] or model.geom_conaffinity[geom]
            ):
                continue
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError("WUJI collision geometry expects meshes for robot segments")
            mesh = int(model.geom_dataid[geom])
            begin, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            local = torch.tensor(model.mesh_vert[begin : begin + count].copy())
            quat = torch.tensor(model.geom_quat[geom].copy(), dtype=torch.float32)
            pos = torch.tensor(model.geom_pos[geom].copy(), dtype=torch.float32)
            vertices.append(pos + qrot(quat.expand(count, -1), local))
            body_ids.extend([int(model.geom_bodyid[geom])] * count)
            vertex_geom.extend([len(self.geom_ids)] * count)
            self.geom_ids.append(geom)
        self.register_buffer("vertices", torch.cat(vertices), persistent=False)
        self.register_buffer("body_ids", torch.tensor(body_ids), persistent=False)
        self.register_buffer("vertex_geom", torch.tensor(vertex_geom), persistent=False)

    def forward(self, joint_q, root_pos, root_quat):
        positions, rotations = self.fingertips._body_frames(joint_q)
        p = torch.stack(positions, -2)[..., self.body_ids, :]
        r = torch.stack(rotations, -2)[..., self.body_ids, :]
        local = self.vertices.to(joint_q).expand(*joint_q.shape[:-1], -1, -1)
        palm = p + qrot(r, local)
        world = root_pos.unsqueeze(-2) + qrot(
            root_quat.unsqueeze(-2).expand(*palm.shape[:-1], 4), palm
        )
        indices = self.vertex_geom.expand(*joint_q.shape[:-1], -1)
        gaps = joint_q.new_full((*joint_q.shape[:-1], len(self.geom_ids)), float("inf"))
        gaps = gaps.scatter_reduce(-1, indices, world[..., 2], reduce="amin", include_self=True)
        normals = torch.zeros(*gaps.shape, 3, device=joint_q.device, dtype=joint_q.dtype)
        normals[..., 2] = 1
        return gaps, normals
