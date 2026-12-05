"""Online supervised model fitting, BPTT actor-critic, and physical PPO."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal

from .models import StateLayout, actor_frame
from .reward import reward, termination_probability


# Characteristic scales used to report comparable dimensionless prediction errors.
# Orientation uses the sign-invariant mean squared quaternion-component error.
WM_LOSS_SCALES = {
    "root_position": 0.01,           # m
    "root_orientation": 0.05,        # quaternion components, about 0.1 rad
    "joint_position": 0.1,           # rad
    "base_linear_velocity": 0.1,    # m/s
    "base_angular_velocity": 1.0,   # rad/s
    "joint_velocity": 1.0,          # rad/s
    "tip_position": 0.01,            # m
    "tip_contact": 1.0,             # binary cross-entropy
    "forbidden_contact": 1.0,       # binary cross-entropy
}


def gae_returns(values, last_value, rewards, dones, gamma=0.99, lam=0.95):
    """SuperMimic GAE recurrence, with continuous soft-done support."""
    out = torch.empty_like(values)
    advantage = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(len(values))):
        alive = 1 - dones[t]
        delta = rewards[t] + alive * gamma * next_value - values[t]
        advantage = delta + alive * gamma * lam * advantage
        out[t] = advantage + values[t]
        next_value = values[t]
    return out


class WorldModelTrainer:
    def __init__(self, dynamics: nn.Module, lr=2e-4, grad_clip=1.0, loss_weights=None):
        self.dynamics = dynamics
        self.grad_clip = grad_clip
        if loss_weights is not None:
            unknown = set(loss_weights) - set(WM_LOSS_SCALES)
            if unknown or any(value < 0 for value in loss_weights.values()):
                raise ValueError(f"invalid world-model loss weights: {unknown}")
            self.loss_weights = {name: float(loss_weights.get(name, 1.0)) for name in WM_LOSS_SCALES}
        else:
            self.loss_weights = None
        self.optimizer = torch.optim.Adam(dynamics.parameters(), lr=lr)

    def update(
        self, state, action, next_state, limits=None,
        jacobian_batch=None, jacobian_weight=0.0, jacobian_scale=0.05,
    ):
        L = self.dynamics.layout
        self.dynamics.train().requires_grad_(True)
        self.dynamics.update_norm(state, action, limits)
        if state.ndim == 2:
            state, action, next_state = state[:, None], action[:, None], next_state[:, None]
        current = state[:, 0]
        losses = []
        raw_components = {name: [] for name in WM_LOSS_SCALES}
        for t in range(action.shape[1]):
            pred = self.dynamics(current, action[:, t], limits)
            target = next_state[:, t]
            qerr = (pred[..., L.qpos] - target[..., L.qpos]).square()
            # A quaternion and its negation encode the same orientation.
            qp, qt = pred[..., 3:7], target[..., 3:7]
            ori = torch.minimum((qp - qt).square().mean(-1), (qp + qt).square().mean(-1))
            contact = nn.functional.binary_cross_entropy(
                pred[..., L.contact].clamp(1e-6, 1 - 1e-6), target[..., L.contact]
            )
            forbidden_target = target[..., L.palm_contact.start : L.other_contact.stop]
            forbidden_pred = pred[..., L.palm_contact.start : L.other_contact.stop]
            forbidden_contact = nn.functional.binary_cross_entropy(
                forbidden_pred.clamp(1e-6, 1 - 1e-6),
                forbidden_target,
                weight=1 + 9 * forbidden_target,
            )
            velocity_error = (pred[..., L.qvel] - target[..., L.qvel]).square()
            terms = {
                "root_position": qerr[..., :3].mean(),
                "root_orientation": ori.mean(),
                "joint_position": qerr[..., 7:].mean(),
                "base_linear_velocity": velocity_error[..., :3].mean(),
                "base_angular_velocity": velocity_error[..., 3:6].mean(),
                "joint_velocity": velocity_error[..., 6:].mean(),
                "tip_position": (pred[..., L.tip] - target[..., L.tip]).square().mean(),
                "tip_contact": contact,
                "forbidden_contact": forbidden_contact,
            }
            for name, value in terms.items():
                raw_components[name].append(value.detach())
            if self.loss_weights is None:
                # Preserve earlier runs until component scales and weights are validated.
                loss_t = (
                    100 * terms["root_position"]
                    + 100 * terms["root_orientation"]
                    + 10 * terms["joint_position"]
                    + velocity_error.mean()
                    + 10 * terms["tip_position"]
                    + 0.1 * terms["tip_contact"]
                    + terms["forbidden_contact"]
                )
            else:
                loss_t = sum(
                    self.loss_weights[name] * value / WM_LOSS_SCALES[name] ** 2
                    for name, value in terms.items()
                )
            losses.append(loss_t)
            current = pred
        loss = torch.stack(losses).mean()
        jacobian_loss = None
        if jacobian_batch is not None and jacobian_weight > 0:
            js, ja, direction, physical_derivative, epsilon = jacobian_batch
            alpha = 1 - math.exp(-2 * math.pi * self.dynamics.filter_hz * self.dynamics.dt)
            perturbation = epsilon / alpha * direction
            delay_tail = slice(L.delay.stop - L.joints, L.delay.stop)
            plus, minus = js.clone(), js.clone()
            plus[..., delay_tail] = js[..., delay_tail] + perturbation
            minus[..., delay_tail] = js[..., delay_tail] - perturbation
            plus_velocity = self.dynamics(plus, ja, limits)[
                ..., L.qvel.start : L.qvel.start + 3
            ]
            minus_velocity = self.dynamics(minus, ja, limits)[
                ..., L.qvel.start : L.qvel.start + 3
            ]
            predicted_derivative = (plus_velocity - minus_velocity) / (2 * epsilon)
            jacobian_loss = (
                (predicted_derivative - physical_derivative) / jacobian_scale
            ).square().mean()
            loss = loss + jacobian_weight * jacobian_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.dynamics.parameters(), self.grad_clip)
        if not torch.isfinite(loss):
            raise FloatingPointError("world model loss became non-finite")
        self.optimizer.step()
        stats = dict(world_model_loss=float(loss.detach()), model_grad_norm=float(grad))
        if jacobian_loss is not None:
            stats["jacobian_loss"] = float(jacobian_loss.detach())
        for name, values in raw_components.items():
            mean = torch.stack(values).mean()
            stats[f"wm_raw_{name}"] = float(mean)
            stats[f"wm_normalized_{name}"] = float(mean / WM_LOSS_SCALES[name] ** 2)
        return stats


class BpttTrainer:
    def __init__(
        self,
        actor,
        critic,
        dynamics,
        layout: StateLayout,
        nominal_tip,
        nominal_height=None,
        nominal_q=None,
        control_offset=None,
        task="forward",
        version="v1",
        lift_weight=6.25,
        progress_weight=0.0,
        effort_gain=None,
        effort_limit=None,
        horizon=8,
        gamma=0.99,
        lam=0.95,
        lr=2e-4,
        grad_clip=1.0,
    ):
        self.actor, self.critic, self.dynamics = actor, critic, dynamics
        self.layout, self.nominal_tip = layout, nominal_tip
        self.nominal_height = nominal_height
        self.nominal_q = nominal_q
        self.control_offset = control_offset
        self.task, self.version = task, version
        self.lift_weight, self.progress_weight = lift_weight, progress_weight
        self.effort_gain, self.effort_limit = effort_gain, effort_limit
        self.horizon, self.gamma, self.lam, self.grad_clip = horizon, gamma, lam, grad_clip
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    def update(self, initial_state, initial_obs, limits=None):
        self.dynamics.eval().requires_grad_(False)
        self.critic.eval().requires_grad_(False)
        state, obs = initial_state.detach(), initial_obs.detach()
        rewards, dones, states = [], [], []
        survival = torch.ones(state.shape[0], device=state.device)
        ret = torch.zeros_like(survival)
        for t in range(self.horizon):
            action = self.actor(obs)
            next_state = self.dynamics(state, action, limits)
            r, _ = reward(
                state,
                next_state,
                action,
                self.layout,
                self.nominal_tip,
                self.task,
                self.version,
                limits,
                self.nominal_height,
                self.control_offset,
                lift_weight=self.lift_weight,
                progress_weight=self.progress_weight,
                effort_gain=self.effort_gain,
                effort_limit=self.effort_limit,
            )
            done = termination_probability(next_state, self.layout, self.control_offset)
            ret = ret + self.gamma**t * survival * r
            survival = survival * (1 - done)
            states.append(state.detach())
            rewards.append(r.detach())
            dones.append(done.detach())
            frame = actor_frame(next_state, self.layout, self.nominal_q)
            obs = torch.cat([obs[..., frame.shape[-1] :], frame], -1)
            state = next_state
        ret = ret + self.gamma**self.horizon * survival * self.critic(state)
        actor_loss = -ret.mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        grad = nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        if not torch.isfinite(actor_loss):
            raise FloatingPointError("actor loss became non-finite")
        self.actor_optimizer.step()
        self.critic.train().requires_grad_(True)
        states_t = torch.stack(states)
        rewards_t, dones_t = torch.stack(rewards), torch.stack(dones)
        with torch.no_grad():
            targets = gae_returns(
                self.critic(states_t),
                self.critic(state.detach()),
                rewards_t,
                dones_t,
                self.gamma,
                self.lam,
            )
        critic_loss = (self.critic(states_t) - targets).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()
        return dict(
            actor_loss=float(actor_loss.detach()),
            critic_loss=float(critic_loss.detach()),
            actor_grad_norm=float(grad),
            imagined_transitions=initial_state.shape[0] * self.horizon,
        )


class PPOTrainer:
    def __init__(
        self, actor, critic, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, entropy=0.005, grad_clip=1.0
    ):
        self.actor, self.critic = actor, critic
        self.log_std = nn.Parameter(torch.full((20,), -0.7, device=next(actor.parameters()).device))
        self.optimizer = torch.optim.Adam(
            [*actor.parameters(), *critic.parameters(), self.log_std], lr=lr
        )
        self.gamma, self.lam, self.clip, self.entropy = gamma, lam, clip, entropy
        self.grad_clip = grad_clip

    def act(self, obs):
        mean = self.actor(obs)
        normal = Normal(mean, self.log_std.exp())
        raw = normal.rsample()
        action = torch.tanh(raw)
        logp = normal.log_prob(raw).sum(-1) - torch.log(1 - action.square() + 1e-6).sum(-1)
        return action.detach(), logp.detach()

    def update(
        self, obs, states, actions, old_logp, rewards, dones, last_state, epochs=5, minibatches=4
    ):
        with torch.no_grad():
            returns = gae_returns(
                self.critic(states), self.critic(last_state), rewards, dones, self.gamma, self.lam
            )
            advantage = returns - self.critic(states)
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        obs, states, actions, old_logp = [x.flatten(0, 1) for x in (obs, states, actions, old_logp)]
        returns, advantage = returns.flatten(), advantage.flatten()
        n = len(obs)
        losses = []
        for _ in range(epochs):
            for ids in torch.randperm(n, device=obs.device).chunk(minibatches):
                normal = Normal(self.actor(obs[ids]), self.log_std.exp())
                clipped = actions[ids].clamp(-0.99999, 0.99999)
                raw = torch.atanh(clipped)
                logp = normal.log_prob(raw).sum(-1) - torch.log(1 - clipped.square() + 1e-6).sum(-1)
                ratio = (logp - old_logp[ids]).exp()
                surrogate = torch.minimum(
                    ratio * advantage[ids],
                    ratio.clamp(1 - self.clip, 1 + self.clip) * advantage[ids],
                )
                value_loss = (self.critic(states[ids]) - returns[ids]).square().mean()
                loss = (
                    -surrogate.mean()
                    + 0.5 * value_loss
                    - self.entropy * normal.entropy().sum(-1).mean()
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [*self.actor.parameters(), *self.critic.parameters(), self.log_std],
                    self.grad_clip,
                )
                self.optimizer.step()
                losses.append(float(loss.detach()))
        return dict(ppo_loss=sum(losses) / len(losses))
