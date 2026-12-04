"""Differentiable reward and soft termination for imagined trajectories."""

from __future__ import annotations

import torch
from .models import StateLayout, represent


def reward(
    state,
    next_state,
    action,
    layout: StateLayout,
    nominal_tip,
    task="forward",
    version="v1",
    limits=None,
    nominal_height=0.19,
):
    """Returns per-step reward and its named components in Torch."""
    L = layout
    rep = represent(next_state, L)
    command = state[..., L.command]
    tip = next_state[..., L.tip].reshape(*next_state.shape[:-1], 5, 3)
    prev_tip = state[..., L.tip].reshape_as(tip)
    contact = next_state[..., L.contact]
    tracking = torch.exp(-((rep[..., 4:6] - command[..., :2]) ** 2).sum(-1) / 0.1**2)
    yaw = 0.5 * torch.exp(-((rep[..., 9] - command[..., 2]) ** 2) / 0.225**2)
    tilt = -rep[..., 1:3].square().sum(-1)
    footprint = -30 * ((tip - nominal_tip) ** 2 * tip.new_tensor([0.25, 1.0, 1.0])).sum((-1, -2))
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
    effort = -2.5e-5 * (
        next_state[..., L.filtered] - next_state[..., L.qpos][..., 7:]
    ).square().sum(-1)
    palm = -torch.sigmoid((0.05 - next_state[..., L.qpos][..., 2]) / 0.01)
    other = torch.zeros_like(palm)
    terms = dict(
        tracking=tracking,
        yaw=yaw,
        tilt=tilt,
        footprint=footprint,
        clearance=clearance,
        smooth=smooth,
        action_penalty=action_penalty,
        joint_limit=joint_limit,
        effort=effort,
        palm=palm,
        other=other,
    )
    if task in {"standing", "recovery"}:
        terms["tracking"] = torch.zeros_like(tracking)
        terms["yaw"] = torch.zeros_like(yaw)
        height_weight = 10 if task == "standing" else 5
        terms["height"] = (
            -height_weight * (next_state[..., L.qpos][..., 2] - nominal_height).square()
        )
    if version == "v2":
        speed = torch.linalg.vector_norm(command[..., :2], dim=-1)
        ema = next_state[..., L.lift_ema].reshape(*next_state.shape[:-1], 5, 2)
        amp = torch.linalg.vector_norm(ema, dim=-1)
        u = ((amp - 0.005) / 0.010).clamp(0, 1)
        gate = (
            (1 - contact)
            * next_state[..., L.had_contact]
            * torch.sigmoid((speed[..., None] - 0.02) / 0.005)
        )
        terms["lift"] = 6.25 * (gate * u.square() * (3 - 2 * u)).sum(-1)
        tip_v = (tip - prev_tip) / 0.02
        direction = (tip_v[..., :2] * command[..., None, :2]).sum(-1) / speed[..., None].clamp(
            min=1e-6
        )
        terms["direction"] = -0.5 * (gate * torch.nn.functional.softplus(-direction * 10) / 10).sum(
            -1
        )
        terms["vertical_velocity"] = -2 * rep[..., 6].square()
        terms["roll_pitch_rate"] = -0.05 * rep[..., 7:9].square().sum(-1)
    return 0.02 * sum(terms.values()), terms


def termination_probability(state, layout: StateLayout):
    L = layout
    rep = represent(state, L)
    height = torch.sigmoid((0.05 - state[..., L.qpos][..., 2]) / 0.01)
    tilt = torch.sigmoid((rep[..., 1:3].square().sum(-1) - 0.35) / 0.03)
    return 1 - (1 - height) * (1 - tilt)
