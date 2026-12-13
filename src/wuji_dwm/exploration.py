"""Batched system-identification signals through the policy's incremental controller.

These signals generate physical experience, never policy supervision. Joint/finger
assignments are re-sampled at episode boundaries; no contact sequence is prescribed.
"""

from __future__ import annotations

import math

import torch


class MotorExplorer:
    MODES = ("joint", "finger", "pair", "group", "global")
    SIGNALS = ("multisine", "pulse", "ramp", "correlated")

    def __init__(
        self,
        n,
        cfg,
        nominal_q,
        limits,
        device="cpu",
        seed=0,
        amplitude_range=(0.015, 0.12),
        policy_fraction=0.25,
        center_on_policy=False,
        support_excitation=False,
    ):
        if not 0 <= policy_fraction <= 1:
            raise ValueError("policy_fraction must lie in [0, 1]")
        low, high = amplitude_range
        if not 0 < low <= high:
            raise ValueError("invalid excitation amplitude range")
        self.n, self.cfg, self.device = n, cfg, torch.device(device)
        self.nominal = torch.as_tensor(nominal_q, device=device, dtype=torch.float32)
        self.limits = torch.as_tensor(limits, device=device, dtype=torch.float32)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.amplitude_range, self.policy_fraction = (low, high), policy_fraction
        self.center_on_policy = center_on_policy
        self.support_excitation = support_excitation
        self.episode = torch.full((n,), -1, device=device, dtype=torch.long)
        self.age = torch.zeros(n, device=device)
        self.noise = torch.zeros(n, 20, device=device)
        self.previous_excursion = torch.zeros_like(self.noise)
        self.mode = torch.zeros(n, dtype=torch.long, device=device)
        self.signal = self.mode.clone()
        self.mask = torch.zeros(n, 20, dtype=torch.bool, device=device)
        self.amplitude = torch.zeros(n, 1, device=device)
        self.frequency = torch.zeros(n, 1, device=device)
        self.phase = torch.zeros(n, 20, device=device)
        self.policy_lane = torch.zeros(n, dtype=torch.bool, device=device)
        self.reset(torch.ones(n, dtype=torch.bool, device=device))

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device, generator=self.generator)

    def reset(self, done):
        ids = torch.where(torch.as_tensor(done, device=self.device))[0]
        count = len(ids)
        if not count:
            return
        self.episode[ids] += 1
        self.age[ids] = 0
        self.noise[ids] = 0
        self.previous_excursion[ids] = 0
        # Balanced assignments initially, independently permuted fingers and joints.
        self.mode[ids] = (ids + self.episode[ids]) % len(self.MODES)
        self.signal[ids] = (ids // len(self.MODES) + self.episode[ids]) % len(self.SIGNALS)
        joint = (ids // len(self.MODES) + 7 * self.episode[ids]) % 20
        ranking = self.rand(count, 5).argsort(-1).argsort(-1)
        fingers = ranking < torch.where(self.mode[ids] == 2, 2, 3)[:, None]
        finger_mask = fingers.repeat_interleave(4, -1)
        selected_finger = joint // 4
        joints = torch.arange(20, device=self.device)[None]
        mask = torch.where(
            (self.mode[ids] == 0)[:, None],
            joints == joint[:, None],
            joints // 4 == selected_finger[:, None],
        )
        mask = torch.where((self.mode[ids] >= 2)[:, None], finger_mask, mask)
        self.mask[ids] = mask | (self.mode[ids] == 4)[:, None]
        low, high = self.amplitude_range
        self.amplitude[ids] = low + (high - low) * self.rand(count, 1)
        # Frequencies resolve delay/filter dynamics; no near-Nyquist excitation.
        self.frequency[ids] = 0.25 + 1.25 * self.rand(count, 1)
        self.phase[ids] = 2 * math.pi * self.rand(count, 20)
        self.policy_lane[ids] = self.rand(count) < self.policy_fraction

    @torch.no_grad()
    def actions(self, state, layout, actor_action=None, warmup=False):
        t = self.age[:, None]
        angle = 2 * math.pi * self.frequency * t
        multisine = (
            torch.sin(angle + self.phase) + 0.5 * torch.sin(1.7 * angle + 0.5 * self.phase)
        ) / 1.5
        pulse = torch.sin(angle).pow(3).expand(-1, 20)
        ramp = (2 / math.pi * torch.asin(torch.sin(angle))).expand(-1, 20)
        rho = math.exp(-self.cfg.control_dt / 0.25)
        self.noise.mul_(rho).add_(
            math.sqrt(1 - rho**2)
            * torch.randn(self.n, 20, generator=self.generator, device=self.device)
        )
        signal = torch.where((self.signal == 0)[:, None], multisine, pulse)
        signal = torch.where((self.signal == 2)[:, None], ramp, signal)
        signal = torch.where((self.signal == 3)[:, None], self.noise.tanh(), signal)
        # Start continuously from the actual reset target, then ramp the envelope.
        envelope = (t / 0.3).clamp(0, 1)
        mask = self.mask
        if self.support_excitation:
            # Pair a currently unloaded fingertip with a loaded one in pair lanes.
            # Slow-changing noise breaks ties and changes the explored combination.
            load = state[:, layout.tip_force] + 0.15 * self.noise[:, ::4]
            pairs = load.argsort(dim=-1)
            fingers = torch.arange(5, device=self.device)
            pair_mask = ((fingers == pairs[:, :1]) | (fingers == pairs[:, -1:]))
            mask = torch.where((self.mode == 2)[:, None], pair_mask.repeat_interleave(4, -1), mask)
        excursion = self.amplitude * envelope * signal * mask
        if self.center_on_policy and actor_action is not None and not warmup:
            increment = excursion - self.previous_excursion
            actor_increment = self.cfg.action_scale * torch.tanh(actor_action)
            desired = state[:, layout.target] + actor_increment + increment
        else:
            desired = self.nominal + excursion
        self.previous_excursion.copy_(excursion)
        desired = desired.clamp(self.limits[:, 0], self.limits[:, 1])
        # Invert target += scale*tanh(action), respecting the ordinary action limit.
        limit = math.tanh(self.cfg.action_limit)
        delta = ((desired - state[:, layout.target]) / self.cfg.action_scale).clamp(-limit, limit)
        action = torch.atanh(delta)
        if actor_action is not None and not warmup:
            action = torch.where(self.policy_lane[:, None], actor_action, action)
        self.age += self.cfg.control_dt
        return action

    def state_dict(self):
        names = (
            "episode",
            "age",
            "noise",
            "mode",
            "signal",
            "mask",
            "amplitude",
            "frequency",
            "phase",
            "policy_lane",
            "previous_excursion",
        )
        return {
            **{name: getattr(self, name).clone() for name in names},
            "rng": self.generator.get_state(),
        }

    def load_state_dict(self, state, *, migrate=False):
        for name, value in state.items():
            if name == "rng":
                self.generator.set_state(value.cpu())
            elif migrate:
                target = getattr(self, name)
                common = min(len(target), len(value))
                target[:common].copy_(value[:common])
            else:
                setattr(self, name, value.to(self.device).clone())


def warmup_transitions(cfg, num_envs, control_dt):
    """Require both global interactions and physical time in every parallel lane."""
    seconds = float(cfg.get("warmup_seconds_per_env", 0))
    if seconds < 0:
        raise ValueError("warmup_seconds_per_env must be nonnegative")
    steps = max(math.ceil(seconds / control_dt), int(cfg.get("wm_horizon", 1)))
    return max(int(cfg.get("warmup_steps", 128)), steps * num_envs)
