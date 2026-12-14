"""SuperMimic-style acceleration-level generalized-coordinate dynamics."""

from __future__ import annotations

import math
import torch
from torch import nn


DYNAMICS_VERSION = 4  # measured contact force and normalized velocity residuals


def mlp(inp: int, hidden: tuple[int, ...], out: int) -> nn.Sequential:
    """Upstream SuperMimic Linear/LayerNorm/GELU hidden blocks."""
    layers = []
    for width in hidden:
        layers += [nn.Linear(inp, width), nn.LayerNorm(width), nn.GELU()]
        inp = width
    layers.append(nn.Linear(inp, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("count", torch.tensor(0.0))
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("m2", torch.zeros(dim))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1])
        if not len(x):
            return
        n = torch.tensor(float(len(x)), device=x.device)
        delta = x.mean(0) - self.mean
        total = self.count + n
        self.m2 += x.var(0, unbiased=False) * n + delta.square() * self.count * n / total
        self.mean += delta * n / total
        self.count.copy_(total)

    def forward(self, x):
        std = torch.sqrt(self.m2 / self.count.clamp(min=1) + 1e-6)
        return ((x - self.mean) / std).clamp(-10, 10)


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def qconj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def qrot(q, v):
    t = 2 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def qintegrate(q, omega, dt):
    angle = torch.linalg.vector_norm(omega, dim=-1, keepdim=True) * dt
    half = angle / 2
    scale = torch.where(
        angle < 1e-5,
        0.5 * dt - angle.square() * dt / 48,
        torch.sin(half) * dt / angle.clamp(min=1e-8),
    )
    dq = torch.cat([torch.cos(half), omega * scale], -1)
    return nn.functional.normalize(qmul(dq, q), dim=-1)


class StateLayout:
    """Flat simulator state offsets, derived from the action and delay sizes."""

    def __init__(self, joints=20, delay_steps=1, physical_dim=2):
        self.joints = joints
        self.delay_steps = delay_steps
        offsets = [
            ("qpos", 7 + joints),
            ("qvel", 6 + joints),
            ("target", joints),
            ("filtered", joints),
            ("delay", (delay_steps + 1) * joints),
            ("previous_action", joints),
            ("command", 3),
            ("phase", 1),
            ("lift_ema", 10),
            ("had_contact", 5),
            ("tip", 15),
            ("contact", 5),
            ("tip_force", 5),
            ("palm_contact", 1),
            ("other_contact", 1),
            ("physical_params", physical_dim),
        ]
        start = 0
        for name, width in offsets:
            setattr(self, name, slice(start, start + width))
            start += width
        self.dim = start


def represent(state, layout: StateLayout):
    """[height, body gravity, body linear/angular velocity, joint q/v]."""
    qpos, qvel = state[..., layout.qpos], state[..., layout.qvel]
    quat = nn.functional.normalize(qpos[..., 3:7], dim=-1)
    down = torch.zeros_like(qvel[..., :3])
    down[..., 2] = -1
    return torch.cat(
        [
            qpos[..., 2:3],
            qrot(qconj(quat), down),
            qrot(qconj(quat), qvel[..., :3]),
            # MuJoCo free-joint angular qvel is already in the body frame.
            qvel[..., 3:6],
            qpos[..., 7:],
            qvel[..., 6:],
        ],
        -1,
    )


def actor_frame(state, layout: StateLayout, nominal_q=None):
    rep = represent(state, layout)
    joint_position = rep[..., 10 : 10 + layout.joints]
    if nominal_q is not None:
        joint_position = joint_position - nominal_q
    return torch.cat(
        [
            joint_position,
            rep[..., 1:4],
            rep[..., 7:10],
            state[..., layout.previous_action],
            state[..., layout.command],
        ],
        -1,
    )


def policy_mlp(inp, hidden, out, elu):
    if not elu:
        return mlp(inp, tuple(hidden), out)
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inp, width), nn.ELU()))
        inp = width
    return nn.Sequential(*layers, nn.Linear(inp, out))


class Actor(nn.Module):
    def __init__(
        self, obs_dim=392, hidden=(512, 256, 128), *, squash_limit=None, clip_limit=1.0, elu=False
    ):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.squash_limit = squash_limit
        self.clip_limit = clip_limit
        self.elu = elu
        self.net = policy_mlp(obs_dim, hidden, 20, elu)
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def policy_mean(self, obs):
        return self.net(self.norm(obs))

    def forward(self, obs):
        mean = self.policy_mean(obs)
        if self.squash_limit is not None:
            return self.squash_limit * mean.tanh()
        return mean.clamp(-self.clip_limit, self.clip_limit)


class Critic(nn.Module):
    def __init__(self, state_dim, hidden=(256, 128, 64), *, elu=False):
        super().__init__()
        self.norm = RunningNorm(state_dim)
        self.net = policy_mlp(state_dim, hidden, 1, elu)

    def forward(self, state):
        return self.net(self.norm(state)).squeeze(-1)


class Dynamics(nn.Module):
    """Predict delta body/joint velocities, then integrate pose analytically."""

    def __init__(
        self,
        layout: StateLayout,
        kinematics,
        hidden=(512, 512, 256),
        dt=0.02,
        action_scale=0.06,
        filter_hz=3.0,
        substep_coeff=0.625,
        reward_version="v1",
        control_offset=None,
        geometry_features=False,
        action_limit=1.0,
    ):
        super().__init__()
        self.layout = layout
        self.kinematics = kinematics
        self.dt, self.action_scale = dt, action_scale
        self.filter_hz, self.substep_coeff = filter_hz, substep_coeff
        self.reward_version = reward_version
        self.geometry_features = geometry_features
        self.mlp_bf16 = False
        self.action_limit = action_limit
        self.register_buffer(
            "control_offset",
            torch.as_tensor(
                [1.0, 0.0, 0.0, 0.0] if control_offset is None else control_offset,
                dtype=torch.float32,
            ),
            persistent=False,
        )
        rep_dim = 10 + 2 * layout.joints
        physical_context_dim = 15 + 12 + layout.physical_params.stop - layout.physical_params.start
        self.state_norm = RunningNorm(
            rep_dim + physical_context_dim + (5 if geometry_features else 0)
        )
        self.action_norm = RunningNorm(layout.joints)
        self.net = mlp(
            rep_dim + physical_context_dim + (5 if geometry_features else 0) + layout.joints,
            tuple(hidden), 6 + layout.joints + 12,
        )
        # Zero residual dynamics is a useful initial prediction near a settled pose.
        # Scale the network's dimensionless outputs to physical velocity units.
        final = self.net[-1]
        nn.init.normal_(final.weight, std=1e-3)
        nn.init.zeros_(final.bias)
        self.register_buffer(
            "velocity_scale",
            torch.tensor([0.05] * 3 + [0.5] * 3 + [0.5] * layout.joints),
            persistent=False,
        )

    def features(self, state, rep=None):
        L = self.layout
        # The neural dynamics sees only physical quantities. Target, delay,
        # filtered control, command and reward history are handled analytically.
        features = [
            represent(state, L) if rep is None else rep,
            state[..., L.tip],
            state[..., L.contact.start : L.other_contact.stop],
            state[..., L.physical_params],
        ]
        if self.geometry_features:
            qpos = state[..., L.qpos]
            gaps = self.kinematics.ground_gaps(
                qpos[..., 7:], qpos[..., :3], nn.functional.normalize(qpos[..., 3:7], dim=-1)
            )
            features.append(gaps)
        return torch.cat(features, -1)

    def _controller_step(self, state, action, limits=None):
        L = self.layout
        action = action.clamp(-self.action_limit, self.action_limit)
        target = state[..., L.target] + self.action_scale * torch.tanh(action)
        if limits is not None:
            target = torch.maximum(torch.minimum(target, limits[:, 1]), limits[:, 0])
        delay = state[..., L.delay]
        new_delay = torch.cat([delay[..., L.joints :], target], -1)
        alpha = 1 - math.exp(-2 * math.pi * self.filter_hz * self.dt)
        filtered = state[..., L.filtered] + alpha * (
            new_delay[..., : L.joints] - state[..., L.filtered]
        )
        return action, target, new_delay, filtered

    def update_norm(self, state, action, limits=None):
        self.state_norm.update(self.features(state).detach())
        _, _, _, filtered = self._controller_step(state, action, limits)
        effective_error = filtered - state[..., self.layout.qpos][..., 7:]
        self.action_norm.update(effective_error.detach())

    def vertical_velocity(self, state, tip, joints, velocity):
        delta = ((tip - state[..., self.layout.tip]) / self.dt).unflatten(-1, (5, 3))
        return qrot(qconj(self.control_offset).expand(*delta.shape[:-1], 4), delta)[..., 2]

    def forward(self, state, action, limits=None):
        L = self.layout
        qpos, qvel = state[..., L.qpos], state[..., L.qvel]
        quat = nn.functional.normalize(qpos[..., 3:7], dim=-1)
        rep = represent(state, L)
        action, target, new_delay, filtered = self._controller_step(state, action, limits)
        effective_error = filtered - qpos[..., 7:]
        x = torch.cat(
            [self.state_norm(self.features(state, rep)), self.action_norm(effective_error)], -1
        )
        if self.mlp_bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = self.net(x).float()
        else:
            pred = self.net(x)
        delta_velocity = pred[..., : 6 + L.joints] * self.velocity_scale
        dv, dw = delta_velocity[..., :3], delta_velocity[..., 3:6]
        dj = delta_velocity[..., 6:]
        contact = torch.sigmoid(pred[..., -12:-7])
        tip_force = nn.functional.softplus(pred[..., -7:-2])
        palm_contact = torch.sigmoid(pred[..., -2:-1])
        other_contact = torch.sigmoid(pred[..., -1:])
        c = self.substep_coeff
        v_b, w_b = rep[..., 4:7], rep[..., 7:10]
        next_pos = qpos[..., :3] + self.dt * qrot(quat, v_b + c * dv)
        next_quat = qintegrate(quat, qrot(quat, w_b + c * dw), self.dt)
        next_qj = qpos[..., 7:] + self.dt * (qvel[..., 6:] + c * dj)
        if limits is not None:
            next_qj = torch.maximum(torch.minimum(next_qj, limits[:, 1]), limits[:, 0])
        next_vel = torch.cat([qrot(quat, v_b + dv), w_b + dw, qvel[..., 6:] + dj], -1)
        tip = self.kinematics(next_qj).flatten(-2)
        ema = state[..., L.lift_ema].reshape(*tip.shape[:-1], 5, 2)
        phase = state[..., L.phase]
        had = state[..., L.had_contact]
        if self.reward_version == "v2":
            speed = torch.linalg.vector_norm(state[..., L.command][..., :2], dim=-1, keepdim=True)
            frequency = (1 + (speed - 0.02) / 0.14 * 2.5).clamp(1, 3.5)
            next_phase = phase + 2 * math.pi * frequency * self.dt
            wrapped = next_phase >= 2 * math.pi
            phase = torch.remainder(next_phase, 2 * math.pi)
            tip_vz = self.vertical_velocity(state, tip, next_qj, next_vel[..., 6:])
            wave = torch.stack([torch.cos(phase) * tip_vz, -torch.sin(phase) * tip_vz], -1)
            ema = (1 - self.dt / (self.dt + 0.3)) * ema + self.dt / (self.dt + 0.3) * wave
            soft_loaded = contact * torch.sigmoid((tip_force - 0.15) / 0.03)
            hard_loaded = ((contact >= 0.5) & (tip_force >= 0.15)).to(contact.dtype)
            effective_contact = hard_loaded.detach() - soft_loaded.detach() + soft_loaded
            had = torch.maximum(torch.where(wrapped, 0, had), effective_contact)
        return torch.cat(
            [
                next_pos,
                next_quat,
                next_qj,
                next_vel,
                target,
                filtered,
                new_delay,
                action,
                state[..., L.command],
                phase,
                ema.flatten(-2),
                had,
                tip,
                contact,
                tip_force,
                palm_contact,
                other_contact,
                state[..., L.physical_params],
            ],
            -1,
        )
