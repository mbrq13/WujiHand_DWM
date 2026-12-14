"""Differentiable reward and soft termination for imagined trajectories."""

from __future__ import annotations

import math
import torch
from .env import scale_reward_terms
from .models import StateLayout, qconj, qrot, represent


def reward(
    state,
    next_state,
    action,
    layout: StateLayout,
    nominal_tip,
    task="forward",
    version="v1",
    limits=None,
    nominal_height=None,
    control_offset=None,
    lift_weight=6.25,
    progress_weight=0.0,
    yaw_weight=0.0,
    effort_gain=None,
    effort_limit=None,
    dt=0.02,
    action_limit=1.0,
    reward_config=None,
    tip_velocity=None,
):
    """Returns per-step reward and its named components in Torch."""
    L = layout
    action = action.clamp(-action_limit, action_limit)
    rep = represent(next_state, L)
    if control_offset is None:
        offset_conjugate = rep.new_tensor([1.0, 0.0, 0.0, 0.0])
    else:
        offset_conjugate = qconj(control_offset)
    offset_body = offset_conjugate.expand(*rep.shape[:-1], 4)
    gravity_v = qrot(offset_body, rep[..., 1:4])
    velocity_v = qrot(offset_body, rep[..., 4:7])
    angular_v = qrot(offset_body, rep[..., 7:10])
    command = state[..., L.command]
    tip_body = next_state[..., L.tip].reshape(*next_state.shape[:-1], 5, 3)
    prev_tip_body = state[..., L.tip].reshape_as(tip_body)
    offset_tip = offset_conjugate.expand(*tip_body.shape[:-2], 5, 4)
    tip = qrot(offset_tip, tip_body)
    prev_tip = qrot(offset_tip, prev_tip_body)
    contact = next_state[..., L.contact]
    tip_force = next_state[..., L.tip_force]
    tracking = torch.exp(-((velocity_v[..., :2] - command[..., :2]) ** 2).sum(-1) / 0.1**2)
    speed = torch.linalg.vector_norm(command[..., :2], dim=-1)
    progress = progress_weight * torch.tanh(
        (velocity_v[..., :2] * command[..., :2]).sum(-1) / (speed.clamp(min=1e-8) * 0.1)
    ) * (speed >= 0.02)
    yaw = yaw_weight * torch.exp(-((angular_v[..., 2] - command[..., 2]) ** 2) / 0.225**2)
    tilt = -gravity_v[..., :2].square().sum(-1)
    footprint_weight = -30.0 if reward_config is None else reward_config.footprint_weight
    footprint_axes = (0.25, 1.0, 1.0) if reward_config is None else reward_config.footprint_axes
    footprint = footprint_weight * (
        (tip - nominal_tip).square() * tip.new_tensor(footprint_axes)
    ).sum((-1, -2))
    clearance = -10 * torch.relu(0.06 - next_state[..., L.qpos][..., 2]).square()
    smooth = -0.01 * (action - state[..., L.previous_action]).square().sum(-1)
    action_penalty = -0.001 * action.square().sum(-1)
    if limits is None:
        joint_limit = torch.zeros_like(smooth)
    else:
        joints = next_state[..., L.qpos][..., 7:]
        width = limits[:, 1] - limits[:, 0]
        margin = torch.minimum((joints - limits[:, 0]) / width, (limits[:, 1] - joints) / width)
        joint_limit = -0.1 * torch.relu(0.05 - margin).square().sum(-1)
    position_error = next_state[..., L.filtered] - next_state[..., L.qpos][..., 7:]
    if effort_gain is None:
        actuator_force = position_error
    else:
        gain_scale = next_state[..., L.physical_params][..., 1:2]
        actuator_force = effort_gain * gain_scale * position_error
        if effort_limit is not None:
            actuator_force = torch.maximum(
                torch.minimum(actuator_force, effort_limit[..., 1]), effort_limit[..., 0]
            )
    effort = -2.5e-5 * actuator_force.square().sum(-1)
    acceleration = (
        next_state[..., L.qvel][..., 6:] - state[..., L.qvel][..., 6:]
    ) / dt
    joint_acceleration = -2.5e-7 * acceleration.square().sum(-1)
    palm = -next_state[..., L.palm_contact].squeeze(-1)
    other = -next_state[..., L.other_contact].squeeze(-1)
    terms = dict(
        tracking=tracking,
        progress=progress,
        yaw=yaw,
        tilt=tilt,
        footprint=footprint,
        clearance=clearance,
        smooth=smooth,
        action_penalty=action_penalty,
        joint_limit=joint_limit,
        effort=effort,
        joint_acceleration=joint_acceleration,
        palm=palm,
        other=other,
    )
    if task in {"standing", "recovery"}:
        if nominal_height is None:
            raise ValueError("standing and recovery rewards require settled nominal height")
        if task == "standing":
            terms["tracking"] = torch.zeros_like(tracking)
            terms["yaw"] = torch.zeros_like(yaw)
        terms["progress"] = torch.zeros_like(progress)
        height_weight = 10 if task == "standing" else 5
        terms["height"] = (
            -height_weight * (next_state[..., L.qpos][..., 2] - nominal_height).square()
        )
    if version == "v2":
        ema = next_state[..., L.lift_ema].reshape(*next_state.shape[:-1], 5, 2)
        amp = torch.linalg.vector_norm(ema, dim=-1)
        u = ((amp - 0.005) / 0.010).clamp(0, 1)
        soft_loaded = contact * torch.sigmoid((tip_force - 0.15) / 0.03)
        hard_loaded = ((contact >= 0.5) & (tip_force >= 0.15)).to(contact.dtype)
        effective_contact = hard_loaded.detach() - soft_loaded.detach() + soft_loaded
        swing_gate = (1 - effective_contact) * (speed[..., None] >= 0.02)
        terms["lift"] = lift_weight * 0.015 * (
            swing_gate * next_state[..., L.had_contact] * u.square() * (3 - 2 * u)
        ).sum(-1)
        tip_v = (tip - prev_tip) / dt if tip_velocity is None else tip_velocity
        direction = (tip_v[..., :2] * command[..., None, :2]).sum(-1) / speed[..., None].clamp(
            min=1e-6
        )
        direction_weight = -0.5 if reward_config is None else reward_config.direction_weight
        terms["direction"] = direction_weight * (swing_gate * torch.relu(-direction)).sum(-1)
        terms["vertical_velocity"] = -2 * velocity_v[..., 2].square()
        terms["roll_pitch_rate"] = -0.05 * angular_v[..., :2].square().sum(-1)
    if reward_config is not None:
        scale_reward_terms(terms, reward_config.extra_regularization_scale, reward_config.reward_term_scales)
    return dt * sum(terms.values()), terms


def termination_probability(state, layout: StateLayout, control_offset=None, reward_config=None):
    L = layout
    rep = represent(state, L)
    if control_offset is None:
        gravity_v = rep[..., 1:4]
    else:
        gravity_v = qrot(qconj(control_offset).expand(*rep.shape[:-1], 4), rep[..., 1:4])
    if reward_config is not None and reward_config.paper_termination:
        height = 0.
        roll_margin = gravity_v[..., 1].abs() + gravity_v[..., 2] * math.tan(math.radians(35))
        pitch_margin = gravity_v[..., 0].abs() - math.sin(math.radians(30))
    else:
        height = torch.sigmoid((0.04 - state[..., L.qpos][..., 2]) / 0.01)
        roll_margin = gravity_v[..., 0].abs() - math.sin(math.radians(35))
        pitch_margin = gravity_v[..., 1].abs() - math.sin(math.radians(30))
    roll = torch.sigmoid(roll_margin / 0.03)
    pitch = torch.sigmoid(pitch_margin / 0.03)
    palm = state[..., L.palm_contact].squeeze(-1).clamp(0, 1)
    return 1 - (1 - height) * (1 - roll) * (1 - pitch) * (1 - palm)
