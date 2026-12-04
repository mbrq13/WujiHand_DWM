"""Differentiable fingertip positions from the pinned MuJoCo body tree."""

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

    def forward(self, joint_q):
        body_pos = self.body_pos.to(joint_q)
        body_quat = self.body_quat.to(joint_q)
        axis = self.axis.to(joint_q)
        joint_pos = self.joint_pos.to(joint_q)
        tip_pos = self.tip_pos.to(joint_q)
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
                j = joint + 1  # model joint 0 is the palm free joint
                angle = joint_q[..., joint : joint + 1]
                jr = torch.cat(
                    [torch.cos(angle / 2), axis[j].expand_as(zeros) * torch.sin(angle / 2)], -1
                )
                anchor = joint_pos[j].expand_as(zeros)
                p = p + qrot(r, anchor - qrot(jr, anchor))
                r = qmul(r, jr)
            positions.append(p)
            rotations.append(r)
        tips = [
            positions[b] + qrot(rotations[b], tip_pos[k].expand_as(zeros))
            for k, b in enumerate(self.tip_bodies)
        ]
        return torch.stack(tips, -2)
