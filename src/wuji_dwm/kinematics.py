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
        self.register_buffer(
            "tip_pos", torch.as_tensor(model.site_pos[tip_sites].copy(), dtype=torch.float32)
        )
        # Collision-mesh vertices in the corresponding fingertip body frame.
        tip_geoms = []
        vertices = []
        for finger, body in enumerate(self.tip_bodies, start=1):
            geom = next(
                g for g in range(model.ngeom)
                if model.geom_bodyid[g] == body
                and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                and mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])
                ) == f"finger{finger}_tip_link_collision"
            )
            tip_geoms.append(geom)
            mesh = int(model.geom_dataid[geom])
            begin = int(model.mesh_vertadr[mesh])
            count = int(model.mesh_vertnum[mesh])
            local = torch.as_tensor(model.mesh_vert[begin : begin + count].copy(), dtype=torch.float32)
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

    def forward(self, joint_q):
        positions, rotations = self._body_frames(joint_q)
        tip_pos = self.tip_pos.to(joint_q)
        zeros = torch.zeros_like(joint_q[..., :3])
        tips = [
            positions[b] + qrot(rotations[b], tip_pos[k].expand_as(zeros))
            for k, b in enumerate(self.tip_bodies)
        ]
        return torch.stack(tips, -2)

    def ground_gaps(self, joint_q, root_pos, root_quat, ground_z=0.0):
        """Lowest collision-mesh vertex height above a horizontal ground plane."""
        positions, rotations = self._body_frames(joint_q)
        vertices = self.tip_mesh_vertices.to(joint_q)
        gaps = []
        for k, body in enumerate(self.tip_bodies):
            local = vertices[k].expand(*joint_q.shape[:-1], -1, -1)
            body_quat = rotations[body].unsqueeze(-2).expand(*local.shape[:-1], 4)
            palm_points = positions[body].unsqueeze(-2) + qrot(body_quat, local)
            world_quat = root_quat.unsqueeze(-2).expand(*local.shape[:-1], 4)
            world_z = (root_pos.unsqueeze(-2) + qrot(world_quat, palm_points))[..., 2]
            gaps.append(world_z.amin(-1) - ground_z)
        return torch.stack(gaps, -1)
