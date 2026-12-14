"""Online supervised model fitting, BPTT actor-critic, and physical PPO."""

from __future__ import annotations

import math
import time
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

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
    "tip_force": 1.0,               # N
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


def physical_gae_targets(values, successor, rewards, terminated, truncated, gamma=0.99, lam=0.95):
    """Bootstrap a time limit from its real successor, never from a physical fall."""
    advantage = torch.zeros_like(values[0])
    targets = torch.empty_like(values)
    for t in reversed(range(len(values))):
        done = terminated[t] | truncated[t]
        delta = rewards[t] + gamma * successor[t].masked_fill(terminated[t], 0) - values[t]
        advantage = delta + gamma * lam * (~done).float() * advantage
        targets[t] = values[t] + advantage
    return targets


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
                "tip_force": (pred[..., L.tip_force] - target[..., L.tip_force]).square().mean(),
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
                    + 0.5 * terms["tip_force"]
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
        keys = ["world_model_loss", "model_grad_norm"]
        metrics = [loss.detach(), grad]
        if jacobian_loss is not None:
            keys.append("jacobian_loss")
            metrics.append(jacobian_loss.detach())
        for name, values in raw_components.items():
            mean = torch.stack(values).mean()
            keys.extend((f"wm_raw_{name}", f"wm_normalized_{name}"))
            metrics.extend((mean, mean / WM_LOSS_SCALES[name] ** 2))
        values = torch.stack(metrics).cpu().tolist()
        if not all(math.isfinite(value) for value in values[:2]):
            raise FloatingPointError("world model loss or gradient became non-finite")
        self.optimizer.step()
        return dict(zip(keys, values))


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
        yaw_weight=0.0,
        effort_gain=None,
        effort_limit=None,
        horizon=8,
        gamma=0.99,
        lam=0.95,
        lr=2e-4,
        grad_clip=1.0,
        reward_config=None,
        bootstrap_weight=1.0,
        audit_actor_gradients=False,
        bootstrap_grad_ratio=None,
        physical_critic=False,
    ):
        self.actor, self.critic, self.dynamics = actor, critic, dynamics
        self.layout, self.nominal_tip = layout, nominal_tip
        self.nominal_height = nominal_height
        self.nominal_q = nominal_q
        self.control_offset = control_offset
        self.task, self.version = task, version
        self.lift_weight, self.progress_weight, self.yaw_weight = lift_weight, progress_weight, yaw_weight
        self.effort_gain, self.effort_limit = effort_gain, effort_limit
        self.reward_config = reward_config
        self.bootstrap_weight = bootstrap_weight
        self.audit_actor_gradients = audit_actor_gradients
        self.bootstrap_grad_ratio = bootstrap_grad_ratio
        self.physical_critic = physical_critic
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
                yaw_weight=self.yaw_weight,
                effort_gain=self.effort_gain,
                effort_limit=self.effort_limit, dt=self.dynamics.dt, action_limit=self.dynamics.action_limit,
                reward_config=self.reward_config,
            )
            done = termination_probability(
                next_state, self.layout, self.control_offset, self.reward_config
            )
            ret = ret + self.gamma**t * survival * r
            survival = survival * (1 - done)
            states.append(state.detach())
            rewards.append(r.detach())
            dones.append(done.detach())
            frame = actor_frame(next_state, self.layout, self.nominal_q)
            obs = torch.cat([obs[..., frame.shape[-1] :], frame], -1)
            state = next_state
        bootstrap = self.gamma**self.horizon * survival * self.critic(state)
        weight = self.bootstrap_weight
        self.actor_optimizer.zero_grad(set_to_none=True)
        gradient_metrics = {}
        if self.bootstrap_grad_ratio is not None:
            parameters, immediate_grads, bootstrap_grads = self._gradient_parts(ret, bootstrap)
            gradient_metrics = self._gradient_metrics(immediate_grads, bootstrap_grads)
            return_norm = gradient_metrics["actor_return_grad_norm"]
            bootstrap_norm = gradient_metrics["actor_bootstrap_grad_norm"]
            weight = min(weight, self.bootstrap_grad_ratio * return_norm / max(bootstrap_norm, 1e-12))
            for param, immediate, terminal in zip(parameters, immediate_grads, bootstrap_grads):
                param.grad = -(immediate + weight * terminal)
        actor_loss = -(ret + weight * bootstrap).mean()
        if self.bootstrap_grad_ratio is None:
            gradient_metrics = self.actor_gradient_split(ret, bootstrap)
            actor_loss.backward()
        grad = nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        if not bool(torch.isfinite(actor_loss) & torch.isfinite(grad)):
            raise FloatingPointError("actor loss became non-finite")
        self.actor_optimizer.step()
        stats = dict(
            **gradient_metrics, actor_loss=float(actor_loss.detach()),
            actor_grad_norm=float(grad), actor_bootstrap_effective_weight=float(weight),
            imagined_transitions=initial_state.shape[0] * self.horizon,
        )
        if self.physical_critic:
            return stats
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
        return stats | {"critic_loss": float(critic_loss.detach())}

    def fit_physical_critic(self, window):
        """Fit short physical returns from the run's exploratory behavior."""
        self.critic.train().requires_grad_(True)
        states, successor, rewards, terminated, truncated = (
            window[name].transpose(0, 1)
            for name in ("state", "next_state", "reward", "terminated", "truncated")
        )
        values = self.critic(states)
        with torch.no_grad():
            targets = physical_gae_targets(
                values.detach(), self.critic(successor), rewards, terminated, truncated,
                self.gamma, self.lam,
            )
        loss = F.smooth_l1_loss(values, targets)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()
        return float(loss.detach())

    def actor_gradient_split(self, immediate, bootstrap):
        if not self.audit_actor_gradients:
            return {}
        _, grad_return, grad_bootstrap = self._gradient_parts(immediate, bootstrap)
        return self._gradient_metrics(grad_return, grad_bootstrap)

    def _gradient_parts(self, immediate, bootstrap):
        parameters = tuple(self.actor.parameters())
        grad_return = torch.autograd.grad(immediate.mean(), parameters, retain_graph=True)
        grad_bootstrap = torch.autograd.grad(bootstrap.mean(), parameters, retain_graph=True)
        return parameters, grad_return, grad_bootstrap

    @staticmethod
    def _gradient_metrics(grad_return, grad_bootstrap):
        r = torch.cat([grad.flatten() for grad in grad_return])
        b = torch.cat([grad.flatten() for grad in grad_bootstrap])
        r_norm, b_norm = r.norm(), b.norm()
        return dict(
            actor_return_grad_norm=float(r_norm),
            actor_bootstrap_grad_norm=float(b_norm),
            actor_return_bootstrap_cosine=float(r.dot(b) / (r_norm * b_norm).clamp(min=1e-12)),
        )


class PolicyProbe(NamedTuple):
    returns: torch.Tensor
    forbidden: torch.Tensor
    falls: torch.Tensor
    interactions: int
    distance: float | None = None


class DmoTrainer:
    """Physical MuJoCo forward, learned dynamics and reward backward."""

    def __init__(self, bptt: BpttTrainer, env_config, batch_size=8, backend="cpu", sim_device="cpu",
                 probe_protocol="replay_short", probe_scales=(0., .25, .5, 1.), probe_graph=False,
                 probe_steps=None, probe_anchors=(), probe_combined=False):
        from .env import WujiEnv

        self.bptt = bptt
        if probe_protocol not in {"replay_short", "nominal_episode", "nominal_progress", "warp_progress"}:
            raise ValueError("unknown physical policy verification protocol")
        if probe_protocol == "warp_progress" and backend != "mjlab_warp":
            raise ValueError("warp_progress requires MuJoCo Warp")
        self.probe_protocol, self.env_config = probe_protocol, env_config
        self._nominal_probe_cache = None
        self.warp_verifier = None
        if probe_protocol == "warp_progress":
            from .warp_probe import WarpPolicyVerifier

            self.warp_verifier = WarpPolicyVerifier(
                bptt.actor, env_config, sim_device, probe_scales, probe_graph, probe_steps,
                tuple(probe_anchors), probe_combined,
            )
        self.probe_scales, self.probe_graph = probe_scales, probe_graph
        self.probe_steps, self.probe_anchors = probe_steps, probe_anchors
        self.probe_combined = probe_combined
        if probe_protocol in {"nominal_episode", "nominal_progress"}:
            torch.set_num_threads(2)
        self.vector = None
        if backend == "mjlab_warp":
            from .mjlab_env import MjlabVectorEnv
            self.vector = MjlabVectorEnv(batch_size, env_config, seed=21000, device=sim_device)
            self.envs = []
        else:
            self.envs = [WujiEnv(env_config, seed=21000 + i) for i in range(batch_size)]

    @torch.no_grad()
    def _vector_probe(self, state, obs, warmstart, steps):
        """Matched physical rollouts; no critic or model enters the acceptance test."""
        if self.probe_protocol != "replay_short":
            import copy

            import mujoco
            import numpy as np

            from .env import WujiEnv
            config = copy.deepcopy(self.env_config)
            config.task, config.command, config.episode_seconds = "forward", (.05, 0., 0.), 20.
            env = WujiEnv(config, seed=33000)
            actor = copy.deepcopy(self.bptt.actor).cpu().eval()
            observation, _ = env.reset()
            initial_position = env.data.qpos[:3].copy()
            forward = np.empty(3)
            mujoco.mju_rotVecQuat(forward, np.array([1., 0., 0.]), env._control_quat())
            forward[2] = 0
            forward /= np.linalg.norm(forward)
            total = forbidden = fallen = 0.
            for t in range(round(config.episode_seconds / config.control_dt)):
                action = actor(torch.as_tensor(observation)[None])[0].numpy()
                observation, _, r, done, trunc, info = env.step(action)
                total += self.bptt.gamma ** t * r
                forbidden += bool(info["palm_contact"] or info["components"]["other"] < 0)
                fallen += bool(done)
                if done or trunc:
                    break
            distance = float(np.dot(env.data.qpos[:3] - initial_position, forward))
            return PolicyProbe(state.new_tensor([total]), state.new_tensor([forbidden]),
                               state.new_tensor([fallen]), t + 1, distance)
        b, env = self.bptt, self.vector
        env.restore_states(state, obs, warmstart, steps)
        alive = torch.ones(len(state), device=state.device, dtype=torch.bool)
        returns = torch.zeros(len(state), device=state.device)
        forbidden = torch.zeros_like(returns)
        falls = torch.zeros_like(returns)
        horizon = max(32, b.horizon, env.cfg.delay_steps + 2)
        interactions = 0
        for t in range(horizon):
            obs, _, r, done, trunc, components = env.step(b.actor(obs), tensor=True)
            returns += b.gamma ** t * torch.where(alive, r, 0)
            forbidden += alive * ((components["palm"] < 0) | (components["other"] < 0))
            falls += alive * done
            alive &= ~(done | trunc)
            interactions += len(state)
            if not bool(alive.any()):
                break
        return PolicyProbe(returns, forbidden, falls, interactions)

    def _nominal_probe_key(self):
        actor = self.bptt.actor
        return (
            self.env_config.lift_weight,
            self.bptt.gamma,
            tuple((id(tensor), tensor._version) for tensor in (*actor.parameters(), *actor.buffers())),
        )

    def _update_vector(self, initial_state, initial_obs, limits, warmstart=None, steps=None, probe=False):
        """Physical batched forward and model-only backward on the same states."""
        b, env = self.bptt, self.vector
        if initial_state.device != env.device:
            raise ValueError("DMO learner and physical vector must share a device")
        state, obs = initial_state.detach(), initial_obs.detach()
        warp_probe = probe and self.probe_protocol == "warp_progress"
        if probe:
            import copy

            prior_actor = copy.deepcopy(b.actor.state_dict())
            prior_optimizer = copy.deepcopy(b.actor_optimizer.state_dict())
        if probe and not warp_probe:
            probe_start = time.monotonic()
            cache_key = self._nominal_probe_key() if self.probe_protocol != "replay_short" else None
            cache_hit = cache_key is not None and self._nominal_probe_cache is not None and self._nominal_probe_cache[0] == cache_key
            if cache_hit:
                before = self._nominal_probe_cache[1]._replace(interactions=0)
            else:
                before = self._vector_probe(state, obs, warmstart, steps)
            probe_baseline_seconds = time.monotonic() - probe_start
        env.restore_states(state, obs, warmstart, steps)
        b.dynamics.eval().requires_grad_(False)
        b.critic.eval().requires_grad_(False)
        count = state.shape[0]
        alive = torch.ones(count, device=state.device)
        actor_return = torch.zeros_like(alive)
        timeout_bootstrap = torch.zeros_like(alive)
        states, next_states, rewards, terminations, truncations, masks = [], [], [], [], [], []
        disagreement = torch.zeros((), device=state.device)
        base_velocity_error = torch.zeros_like(disagreement)
        base_velocity = slice(b.layout.qvel.start, b.layout.qvel.start + 3)
        physical_forward_seconds = 0.0
        for t in range(b.horizon):
            mask = alive
            action = b.actor(obs)
            forward_start = time.monotonic()
            _, physical_next, real_reward, terminated, truncated, _ = env.step(action.detach(), tensor=True)
            physical_forward_seconds += time.monotonic() - forward_start
            predicted = b.dynamics(state, action, limits)
            swapped = physical_next.detach() + predicted - predicted.detach()
            surrogate, _ = reward(
                state, swapped, action, b.layout, b.nominal_tip,
                b.task, b.version, limits, b.nominal_height, b.control_offset,
                lift_weight=b.lift_weight, progress_weight=b.progress_weight,
                yaw_weight=b.yaw_weight, effort_gain=b.effort_gain,
                effort_limit=b.effort_limit, dt=b.dynamics.dt, action_limit=b.dynamics.action_limit,
                reward_config=b.reward_config,
            )
            differentiable_reward = real_reward.detach() + surrogate - surrogate.detach()
            actor_return = actor_return + (b.gamma ** t) * mask * differentiable_reward
            # A time limit has a valid physical successor for bootstrap; a fall does not.
            time_limit = truncated & ~terminated
            timeout_bootstrap = timeout_bootstrap + (
                b.gamma ** (t + 1) * mask * time_limit * b.critic(swapped)
            )
            states.append(state.detach())
            next_states.append(physical_next.detach())
            rewards.append(real_reward.detach())
            terminations.append(terminated)
            truncations.append(truncated)
            masks.append(mask)
            disagreement = disagreement + mask.dot(
                (predicted[..., b.layout.qvel] - physical_next[..., b.layout.qvel]).square().mean(-1).sqrt().detach()
            )
            base_velocity_error = base_velocity_error + mask.dot(
                (predicted[..., base_velocity] - physical_next[..., base_velocity]).norm(dim=-1).detach()
            )
            alive = mask * (~(terminated | truncated)).float()
            state = torch.where(alive[:, None].bool(), swapped, swapped.detach())
            frame = actor_frame(state, b.layout, b.nominal_q)
            obs = torch.cat((obs[..., frame.shape[-1]:], frame), dim=-1)
            obs = torch.where(alive[:, None].bool(), obs, obs.detach())
        horizon_return = actor_return.detach().mean()
        bootstrap = timeout_bootstrap + (b.gamma ** b.horizon) * alive * b.critic(state)
        gradient_metrics = b.actor_gradient_split(actor_return, bootstrap)
        actor_loss = -(actor_return + b.bootstrap_weight * bootstrap).mean()
        b.actor_optimizer.zero_grad(set_to_none=True)
        backward_start = time.monotonic()
        actor_loss.backward()
        if state.device.type == "cuda":
            torch.cuda.synchronize(state.device)
        actor_backward_seconds = time.monotonic() - backward_start
        grad = nn.utils.clip_grad_norm_(b.actor.parameters(), b.grad_clip)
        if not bool(torch.isfinite(actor_loss) & torch.isfinite(grad)):
            raise FloatingPointError("DMO gradient is non-finite")
        b.actor_optimizer.step()
        verification = dict(physical_update_verified=False, physical_update_accepted=None,
                            policy_verification_interactions=0)
        if warp_probe:
            verification.update(self.warp_verifier.verify(prior_actor, prior_optimizer, b.actor_optimizer))
        elif probe:
            probe_start = time.monotonic()
            candidate = self._vector_probe(initial_state.detach(), initial_obs.detach(), warmstart, steps)
            delta = candidate.returns - before.returns
            if self.probe_protocol == "nominal_progress":
                accepted = (math.isfinite(candidate.distance) and candidate.distance > before.distance
                            and not bool(candidate.forbidden.any() | candidate.falls.any()))
            else:
                accepted = bool(torch.isfinite(delta).all() & (delta.mean() >= 0)
                                & (candidate.forbidden.sum() <= before.forbidden.sum())
                                & (candidate.falls.sum() <= before.falls.sum()))
            if not accepted:
                b.actor.load_state_dict(prior_actor)
                b.actor_optimizer.load_state_dict(prior_optimizer)
            if self.probe_protocol != "replay_short":
                self._nominal_probe_cache = (self._nominal_probe_key(), candidate if accepted else before)
            verification.update(physical_update_verified=True, physical_update_accepted=accepted,
                paired_physical_return_delta_mean=float(delta.mean()),
                paired_physical_return_delta_std=float(delta.std(unbiased=False)),
                probe_forbidden_steps_before=int(before.forbidden.sum()),
                probe_forbidden_steps_candidate=int(candidate.forbidden.sum()),
                probe_forward_distance_before=before.distance,
                probe_forward_distance_candidate=candidate.distance,
                policy_verification_interactions=before.interactions + candidate.interactions,
                probe_baseline_cache_hit=cache_hit,
                policy_verification_seconds=probe_baseline_seconds + time.monotonic() - probe_start)
        b.critic.train().requires_grad_(True)
        critic_start = time.monotonic()
        states = torch.stack(states)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminated = torch.stack(terminations)
        truncated = torch.stack(truncations)
        masks = torch.stack(masks)
        with torch.no_grad():
            values = b.critic(states)
            successor = b.critic(next_states)
            targets = physical_gae_targets(
                values, successor, rewards, terminated, truncated, b.gamma, b.lam
            )
        error = (b.critic(states) - targets).square()
        critic_loss = (error * masks).sum() / masks.sum().clamp(min=1)
        b.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = nn.utils.clip_grad_norm_(b.critic.parameters(), b.grad_clip)
        if not bool(
            torch.isfinite(critic_loss)
            & torch.isfinite(critic_grad)
        ):
            raise FloatingPointError(
                "DMO critic gradient or loss is non-finite"
            )
        b.critic_optimizer.step()
        if state.device.type == "cuda":
            torch.cuda.synchronize(state.device)
        critic_seconds = time.monotonic() - critic_start
        return {
            "actor_loss": float(actor_loss.detach()),
            "critic_loss": float(critic_loss.detach()),
            "actor_grad_norm": float(grad.detach()),
            "critic_grad_norm": float(critic_grad.detach()),
            "physical_gradient_transitions": count * b.horizon,
            "physical_gradient_falls": int((terminated & masks.bool()).sum()),
            "wm_physical_velocity_rmse": float(disagreement / masks.sum().clamp(min=1)),
            "wm_physical_base_velocity_error_m_s": float(base_velocity_error / masks.sum().clamp(min=1)),
            "physical_horizon_return_mean": float(horizon_return),
            "critic_bootstrap_mean": float(bootstrap.detach().mean()),
            **gradient_metrics,
            "physical_update_direction": 1,
            **verification,
            "actor_optimizer_step_applied": verification["physical_update_accepted"] is not False,
            "dmo_physical_forward_seconds": physical_forward_seconds,
            "dmo_actor_backward_seconds": actor_backward_seconds,
            "dmo_critic_seconds": critic_seconds,
        }

    def _restore(self, env, state, obs, warmstart=None, steps=None):
        import mujoco
        import numpy as np

        L = self.bptt.layout
        values = state.detach().cpu().numpy()
        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[:] = values[L.qpos]
        env.data.qvel[:] = values[L.qvel]
        if warmstart is not None:
            env.data.qacc_warmstart[:] = warmstart.detach().cpu().numpy()
        env.target = values[L.target].astype(float).copy()
        env.filtered = values[L.filtered].astype(float).copy()
        env.delay = values[L.delay].reshape(env.cfg.delay_steps + 1, 20).astype(float).copy()
        env.previous_action = values[L.previous_action].astype(float).copy()
        env.command = values[L.command].astype(float).copy()
        env.phase = float(values[L.phase][0])
        env.lift_ema = values[L.lift_ema].reshape(5, 2).astype(float).copy()
        env.had_contact = values[L.had_contact].astype(float).copy()
        env.friction_scale, env.gain_scale = map(float, values[L.physical_params])
        env.model.geom_friction[env.tip_geoms] = env.base_tip_friction * env.friction_scale
        env.model.actuator_gainprm[:, 0] = env.base_gain * env.gain_scale
        env.model.actuator_biasprm[:, 1] = env.base_bias * env.gain_scale
        env.data.ctrl[:] = env.filtered
        mujoco.mj_forward(env.model, env.data)
        env.history = np.asarray(obs.detach().cpu()).reshape(env.cfg.history, 49).copy()
        env.steps = int(steps) if steps is not None else 0
        env.data.time = env.steps * env.cfg.control_dt

    def _closed_loop(self, initial_state, initial_obs, steps=16, random_perturbation=False,
                     warmstart=None, episode_steps=None):
        import mujoco
        import numpy as np

        count = min(len(initial_state), len(self.envs))
        scores, distances, falls = [], [], []
        interactions, invalid = 0, 0
        rng = np.random.default_rng(9017)
        for i in range(count):
            env = self.envs[i]
            self._restore(env, initial_state[i], initial_obs[i],
                          warmstart[i] if warmstart is not None else None,
                          episode_steps[i] if episode_steps is not None else None)
            first = env.data.qpos[:3].copy()
            forward = np.empty(3)
            mujoco.mju_rotVecQuat(forward, np.array([1.0, 0.0, 0.0]), env._control_quat())
            forward[2] = 0
            forward /= np.linalg.norm(forward)
            obs = env.observation()
            total = 0.0
            fallen = False
            for _ in range(steps):
                with torch.no_grad():
                    action = self.bptt.actor(torch.as_tensor(obs, device=initial_state.device)[None]).squeeze(0).cpu().numpy()
                if random_perturbation:
                    action = np.clip(action + rng.normal(0, 0.1, 20), -1, 1)
                obs, _, r, done, truncated, info = env.step(action, audit_substeps=True)
                interactions += 1
                invalid += int(info["forbidden_substeps"] > 0 or info["palm_contact"] or env._contact()[2])
                total += r
                if done or truncated:
                    fallen = done
                    break
            scores.append(total)
            distances.append(float(np.dot(env.data.qpos[:3] - first, forward)))
            falls.append(fallen)
        return {"return": float(np.mean(scores)), "distance_m": float(np.mean(distances)),
                "falls": int(sum(falls)), "interactions": interactions, "forbidden": invalid}

    def update(self, initial_state, initial_obs, limits, probe=False, warmstart=None, steps=None):
        if self.vector is not None:
            return self._update_vector(initial_state, initial_obs, limits, warmstart, steps, probe)
        import copy

        import numpy as np

        b = self.bptt
        device = initial_state.device
        count = min(len(initial_state), len(self.envs))
        physical = self.envs[:count]
        state = initial_state[:count].detach()
        obs = initial_obs[:count].detach()
        probe_state = dict(warmstart=warmstart, episode_steps=steps)
        before = self._closed_loop(state, obs, **probe_state) if probe else None
        random_baseline = self._closed_loop(state, obs, random_perturbation=True, **probe_state) if probe else None
        prior_actor = copy.deepcopy(b.actor.state_dict()) if probe else None
        prior_optimizer = copy.deepcopy(b.actor_optimizer.state_dict()) if probe else None
        for i, (e, s, o) in enumerate(zip(physical, state, obs)):
            self._restore(e, s, o, warmstart[i] if warmstart is not None else None,
                          steps[i] if steps is not None else None)
        b.dynamics.eval().requires_grad_(False)
        b.critic.eval().requires_grad_(False)
        alive = torch.ones(count, device=device)
        actor_return = torch.zeros(count, device=device)
        timeout_bootstrap = torch.zeros_like(actor_return)
        physical_states, physical_next_states, physical_rewards = [], [], []
        physical_terminations, physical_truncations, masks = [], [], []
        disagreement = []
        physical_interactions = 0
        for t in range(b.horizon):
            action = b.actor(obs)
            next_physical = []
            reward_physical = []
            terminated_physical, truncated_physical = [], []
            for i, env in enumerate(physical):
                if alive[i].item() == 0:
                    next_physical.append(state[i].detach().cpu().numpy())
                    reward_physical.append(0.0)
                    terminated_physical.append(True)
                    truncated_physical.append(False)
                    continue
                _, ns, r, done, truncated, _ = env.step(action[i].detach().cpu().numpy())
                physical_interactions += 1
                next_physical.append(ns)
                reward_physical.append(r)
                terminated_physical.append(done)
                truncated_physical.append(truncated)
            physical_next = torch.as_tensor(np.stack(next_physical), device=device)
            predicted_next = b.dynamics(state, action, limits)
            swapped_next = physical_next + predicted_next - predicted_next.detach()
            surrogate_reward, _ = reward(
                state, swapped_next, action, b.layout, b.nominal_tip,
                b.task, b.version, limits, b.nominal_height, b.control_offset,
                lift_weight=b.lift_weight, progress_weight=b.progress_weight,
                yaw_weight=b.yaw_weight, effort_gain=b.effort_gain,
                effort_limit=b.effort_limit, dt=b.dynamics.dt, action_limit=b.dynamics.action_limit,
                reward_config=b.reward_config,
            )
            real_reward = torch.as_tensor(reward_physical, dtype=state.dtype, device=device)
            differentiable_reward = real_reward + surrogate_reward - surrogate_reward.detach()
            actor_return = actor_return + (b.gamma ** t) * alive * differentiable_reward
            terminal = torch.as_tensor(terminated_physical, device=device)
            timeout = torch.as_tensor(truncated_physical, device=device)
            timeout_bootstrap = timeout_bootstrap + (
                b.gamma ** (t + 1) * alive * (timeout & ~terminal) * b.critic(swapped_next)
            )
            physical_states.append(state.detach())
            physical_next_states.append(physical_next)
            physical_rewards.append(real_reward)
            physical_terminations.append(terminal)
            physical_truncations.append(timeout)
            masks.append(alive)
            done_tensor = terminal | timeout
            disagreement.append(float((predicted_next[..., b.layout.qvel] - physical_next[..., b.layout.qvel]).square().mean().sqrt().detach()))
            alive = alive * ~done_tensor
            # A terminated row contributes no later reward and carries no graph
            # into a subsequent physical reset or actor observation.
            state = torch.where(done_tensor[:, None].bool(), swapped_next.detach(), swapped_next)
            frame = actor_frame(state, b.layout, b.nominal_q)
            obs = torch.cat([obs[..., frame.shape[-1]:], frame], dim=-1)
            obs = torch.where(done_tensor[:, None].bool(), obs.detach(), obs)
            if not alive.any():
                break
        physical_horizon_return = actor_return.detach().mean()
        critic_bootstrap = timeout_bootstrap + (b.gamma ** len(physical_rewards)) * alive * b.critic(state)
        gradient_metrics = b.actor_gradient_split(actor_return, critic_bootstrap)
        actor_return = actor_return + b.bootstrap_weight * critic_bootstrap
        actor_loss = -actor_return.mean()
        b.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        grad = nn.utils.clip_grad_norm_(b.actor.parameters(), b.grad_clip)
        if not torch.isfinite(actor_loss) or not torch.isfinite(grad):
            raise FloatingPointError("DMO gradient is non-finite")
        b.actor_optimizer.step()
        if probe:
            forward_candidate = self._closed_loop(initial_state[:count], initial_obs[:count], **probe_state)
            forward_actor = copy.deepcopy(b.actor.state_dict())
            forward_optimizer = copy.deepcopy(b.actor_optimizer.state_dict())
            b.actor.load_state_dict(prior_actor)
            b.actor_optimizer.load_state_dict(prior_optimizer)
            for parameter in b.actor.parameters():
                if parameter.grad is not None:
                    parameter.grad.neg_()
            b.actor_optimizer.step()
            reverse_candidate = self._closed_loop(initial_state[:count], initial_obs[:count], **probe_state)
            for parameter in b.actor.parameters():
                if parameter.grad is not None:
                    parameter.grad.neg_()

            def physical_score(x):
                return x["return"] + 5.0 * x["distance_m"] - 0.1 * x["falls"]

            candidates = [(0, before), (1, forward_candidate), (-1, reverse_candidate)]
            eligible = [
                (direction, result) for direction, result in candidates
                if result["falls"] <= before["falls"]
                and result["forbidden"] <= before["forbidden"]
                and result["return"] >= before["return"] - 0.0005
                and result["distance_m"] >= before["distance_m"] - 0.0001
            ]
            chosen_direction, chosen_result = max(eligible, key=lambda item: physical_score(item[1]))
            if chosen_direction == 1:
                b.actor.load_state_dict(forward_actor)
                b.actor_optimizer.load_state_dict(forward_optimizer)
            elif chosen_direction == 0:
                b.actor.load_state_dict(prior_actor)
                b.actor_optimizer.load_state_dict(prior_optimizer)
        else:
            chosen_direction, chosen_result = 1, None
        b.critic.train().requires_grad_(True)
        states = torch.stack(physical_states)
        rewards = torch.stack(physical_rewards)
        terminations = torch.stack(physical_terminations)
        truncations = torch.stack(physical_truncations)
        masks = torch.stack(masks)
        with torch.no_grad():
            targets = physical_gae_targets(
                b.critic(states), b.critic(torch.stack(physical_next_states)),
                rewards, terminations, truncations, b.gamma, b.lam,
            )
        critic_loss = ((b.critic(states) - targets).square() * masks).sum() / masks.sum().clamp(min=1)
        b.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(b.critic.parameters(), b.grad_clip)
        b.critic_optimizer.step()
        result = {
            "actor_loss": float(actor_loss.detach()),
            "critic_loss": float(critic_loss.detach()),
            "actor_grad_norm": float(grad.detach()),
            "physical_gradient_transitions": physical_interactions,
            "physical_gradient_falls": int((terminations & masks.bool()).sum()),
            "wm_physical_velocity_rmse": float(np.mean(disagreement)),
            "physical_horizon_return_mean": float(physical_horizon_return),
            "critic_bootstrap_mean": float(critic_bootstrap.detach().mean()),
            **gradient_metrics,
        }
        if probe:
            result["closed_loop_before"] = before
            result["closed_loop_after"] = chosen_result
            result["closed_loop_random_perturbation"] = random_baseline
            result["closed_loop_forward_candidate"] = forward_candidate
            result["closed_loop_reverse_candidate"] = reverse_candidate
            result["physical_update_direction"] = chosen_direction
            result["physical_update_accepted"] = chosen_direction != 0
            result["policy_verification_interactions"] = sum(
                trial["interactions"] for trial in (before, random_baseline, forward_candidate, reverse_candidate)
            )
        return result


class PPORollout:
    """Reusable on-policy storage, with pre-reset successor values."""

    def __init__(self, obs, state, steps):
        n = len(obs)
        self.data = {
            "obs": obs.new_empty(steps, *obs.shape),
            "state": state.new_empty(steps, *state.shape),
            "raw": obs.new_empty(steps, n, 20),
            "mean": obs.new_empty(steps, n, 20),
            "logp": obs.new_empty(steps, n),
            "reward": obs.new_empty(steps, n),
            "successor": obs.new_empty(steps, n),
            "terminated": torch.empty((steps, n), device=obs.device, dtype=torch.bool),
            "truncated": torch.empty((steps, n), device=obs.device, dtype=torch.bool),
        }
        self.size = 0

    def append(self, **transition):
        for field, value in transition.items():
            self.data[field][self.size].copy_(value)
        self.size += 1

    def batch(self):
        return {key: value[:self.size] for key, value in self.data.items()}


def squashed_log_prob(raw, mean, log_std, action_limit):
    log_normal = -0.5 * ((raw - mean) * (-log_std).exp()).square() - log_std
    log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
    return (log_normal - 0.5 * math.log(2 * math.pi) - log_jacobian
            - math.log(action_limit)).sum(-1)


class PPOTrainer:
    def __init__(
        self,
        actor,
        critic,
        lr=3e-4,
        gamma=0.99,
        lam=0.95,
        clip=0.2,
        entropy=0.005,
        grad_clip=1.0,
        target_kl=None,
        lr_min=1e-5,
        lr_max=1e-2,
        action_limit=1.0,
        critic_lr=None,
        clipped_normal=False,
    ):
        self.actor, self.critic = actor, critic
        device = next(actor.parameters()).device
        self.clipped_normal = clipped_normal
        self.log_std = nn.Parameter(torch.full((20,), -0.7, device=device))
        actor_parameters = [*actor.parameters(), self.log_std]
        critic_parameters = list(critic.parameters())
        self.parameters = [*actor.parameters(), *critic_parameters, self.log_std]
        groups = self.parameters if critic_lr is None else [
            {"params": actor_parameters}, {"params": critic_parameters, "lr": critic_lr},
        ]
        self.optimizer = torch.optim.Adam(groups, lr=lr, fused=device.type == "cuda")
        self.gamma, self.lam, self.clip, self.entropy = gamma, lam, clip, entropy
        self.grad_clip, self.action_limit = grad_clip, action_limit
        self.target_kl, self.lr_min, self.lr_max = target_kl, lr_min, lr_max
        for norm in (actor.norm, critic.norm):
            norm.count.fill_(1)
            norm.m2.fill_(1)

    def _log_prob(self, raw, mean, log_std):
        if self.clipped_normal:
            # Likelihood of the sampled latent action, before deterministic clipping.
            return (
                -0.5 * ((raw - mean) * (-log_std).exp()).square()
                - log_std
                - 0.5 * math.log(2 * math.pi)
            ).sum(-1)
        return squashed_log_prob(raw, mean, log_std, self.action_limit)

    @torch.no_grad()
    def act(self, obs):
        mean = self.actor.policy_mean(obs)
        log_std = self.log_std.clamp(-5, 2)
        raw = mean + log_std.exp() * torch.randn_like(mean)
        action = (
            raw.clamp(-self.action_limit, self.action_limit)
            if self.clipped_normal
            else self.action_limit * raw.tanh()
        )
        logp = self._log_prob(raw, mean, log_std)
        return action, raw, mean, logp

    def update(self, batch, *, epochs=5, minibatches=4, update_norm=True):
        old_log_std = self.log_std.detach().clamp(-5, 2).clone()
        with torch.no_grad():
            old_values = self.critic(batch["state"])
            returns = physical_gae_targets(
                old_values, batch["successor"], batch["reward"], batch["terminated"],
                batch["truncated"], self.gamma, self.lam,
            )
            advantage = returns - old_values
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
        obs, states, raw, old_mean, old_logp = (
            batch[name].flatten(0, 1) for name in ("obs", "state", "raw", "mean", "logp")
        )
        returns, advantage = returns.flatten(), advantage.flatten()
        size = len(obs)
        if not 1 <= minibatches <= size or epochs < 1:
            raise ValueError("PPO epochs and minibatches must be positive and fit the rollout")
        # Size-weighted means also work for a shortened final rollout.
        totals = obs.new_zeros(5)
        for _ in range(epochs):
            for ids in torch.tensor_split(torch.randperm(size, device=obs.device), minibatches):
                mean = self.actor.policy_mean(obs[ids])
                log_std = self.log_std.clamp(-5, 2)
                logp = self._log_prob(raw[ids], mean, log_std)
                ratio = (logp - old_logp[ids]).exp()
                adv = advantage[ids]
                policy_loss = -torch.minimum(
                    ratio * adv, ratio.clamp(1 - self.clip, 1 + self.clip) * adv
                ).mean()
                value_loss = (self.critic(states[ids]) - returns[ids]).square().mean()
                if self.clipped_normal:
                    entropy = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
                else:
                    sample = mean + log_std.exp() * torch.randn_like(mean)
                    entropy = -squashed_log_prob(sample, mean, log_std, self.action_limit).mean()
                loss = policy_loss + 0.5 * value_loss - self.entropy * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters, self.grad_clip)
                self.optimizer.step()
                clip_fraction = ((ratio.detach() - 1).abs() > self.clip).float().mean()
                totals += len(ids) * torch.stack(
                    (loss.detach(), policy_loss.detach(), value_loss.detach(), entropy.detach(),
                     clip_fraction)
                )

        with torch.no_grad():
            # Latent KL(old || new). Clipping can reduce the executed action KL.
            log_std = self.log_std.clamp(-5, 2)
            new_mean = self.actor.policy_mean(obs)
            kl = (log_std - old_log_std + 0.5 * (
                (2 * (old_log_std - log_std)).exp()
                + ((old_mean - new_mean) * (-log_std).exp()).square() - 1
            )).sum(-1).mean()
            value_variance = returns.var(unbiased=False)
            explained = 1 - (returns - self.critic(states)).var(unbiased=False) / value_variance.clamp(min=1e-8)
            explained = torch.where(value_variance > 1e-8, explained, 0.)
            values = torch.cat((totals / (epochs * size), kl[None], explained[None])).cpu().tolist()
            if not all(math.isfinite(value) for value in values):
                raise FloatingPointError("non-finite PPO optimization metrics")
            if update_norm:
                self.actor.norm.update(obs)
                self.critic.norm.update(states)
        stats = dict(zip(("ppo_loss", "ppo_policy_loss", "ppo_value_loss", "ppo_entropy",
                          "ppo_clip_fraction", "ppo_kl", "ppo_explained_variance"), values))
        if self.clipped_normal:
            # Preserve the historical LR controller while measuring the deployed policy.
            with torch.no_grad():
                deployed = self.actor.policy_mean(obs) if update_norm else new_mean
                inv_std = (-log_std).exp()
                shift = 0.5 * ((deployed - new_mean) * inv_std).square().sum(-1).mean()
                delta = ((old_mean - deployed).square() - (old_mean - new_mean).square())
                effective = kl + 0.5 * (delta * inv_std.square()).sum(-1).mean()
                stats.update(ppo_kl_after_norm=effective.item(), ppo_norm_kl=shift.item())
        lr = self.optimizer.param_groups[0]["lr"]
        stats["ppo_lr_used"] = lr
        if self.target_kl is not None:
            if stats["ppo_kl"] > 2 * self.target_kl:
                lr = max(self.lr_min, lr / 1.5)
            elif stats["ppo_kl"] < self.target_kl / 2:
                lr = min(self.lr_max, lr * 1.5)
            self.optimizer.param_groups[0]["lr"] = lr
        if len(self.optimizer.param_groups) > 1:
            stats["ppo_critic_lr_used"] = self.optimizer.param_groups[1]["lr"]
        return stats | {"ppo_lr": lr, "ppo_optimizer_steps": epochs * minibatches}
