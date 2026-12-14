"""Independent online crawl baseline. CPU MuJoCo collector, CPU or CUDA learner."""

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch
import yaml

from .env import ROOT, EnvConfig, WujiEnv
from .kinematics import DifferentiableFingertips
from .learners import WorldModelTrainer
from .models import Actor, Dynamics, StateLayout, actor_frame, qconj, qrot
from .reward import reward, termination_probability
from .runner import lift_weight_for_steps, load_config

PRESET = ROOT / "configs/experiments/crawl_dwm.yaml"


class CrawlDynamics(Dynamics):
    def __init__(self, env):
        cfg = env.cfg
        super().__init__(
            StateLayout(delay_steps=cfg.delay_steps, physical_dim=3),
            DifferentiableFingertips(env.model, env.tip_sites),
            dt=cfg.control_dt,
            action_scale=cfg.action_scale,
            filter_hz=cfg.filter_hz,
            reward_version=cfg.reward,
            control_offset=env.control_offset,
            action_limit=cfg.action_limit,
        )
        self.cfg = cfg
        self.register_buffer("order", torch.as_tensor(env.order))
        self.register_buffer("inverse", self.order.argsort())
        self.register_buffer("reference", torch.Tensor(env.reference_q))
        self.register_buffer("limits", torch.Tensor(env.limits))
        self.register_buffer("gain", torch.Tensor(env.base_gain))
        joint_range = env.model.jnt_actfrcrange[1:] / env.params[0]
        self.register_buffer("effort", torch.Tensor(joint_range))

    def velocity(self, joints, velocity):
        # J_site(q) qdot in the moving palm frame, then expressed in V.
        _, v = torch.func.jvp(self.kinematics, (joints,), (velocity,))
        return qrot(qconj(self.control_offset).expand(*v.shape[:-1], 4), v)

    def vertical_velocity(self, state, tip, joints, velocity):
        return self.velocity(joints, velocity)[..., 2]

    def observe(self, obs, successor):
        frames = obs[..., self.inverse].unflatten(-1, (-1, 49))
        frame = actor_frame(successor, self.layout, self.reference)
        history = torch.cat([frames[..., 1:, :], frame.unsqueeze(-2)], -2)
        return history.flatten(-2)[..., self.order]

    def score(self, state, successor, action, anchor):
        layout = self.layout
        velocity = self.velocity(
            successor[..., layout.qpos][..., 7:], successor[..., layout.qvel][..., 6:]
        )
        effort = self.effort * state[..., -1:, None]
        return reward(
            state,
            successor,
            action,
            layout,
            anchor,
            task=self.cfg.task,
            version="v2",
            limits=self.limits,
            control_offset=self.control_offset,
            lift_weight=self.cfg.lift_weight,
            yaw_weight=self.cfg.yaw_weight,
            effort_gain=self.gain,
            effort_limit=effort,
            dt=self.dt,
            action_limit=self.action_limit,
            reward_config=self.cfg,
            tip_velocity=velocity,
        )[0]

    def imagine(self, actor, state, obs, anchor, horizon, gamma, perturb=None):
        weight = torch.ones_like(state[..., 0])
        total = 0
        for t in range(horizon):
            action = actor(obs)
            if t == 0 and perturb is not None:
                action = action + perturb
            nxt = self(state, action, self.limits)
            total = total + weight * self.score(state, nxt, action, anchor)
            done = termination_probability(nxt, self.layout, self.control_offset, self.cfg)
            weight = gamma * weight * (1 - done)
            obs = self.observe(obs, nxt)
            state = nxt
        return total


def physical_state(env):
    # The final 412 entries of the PPO state are privileged torque and actor history.
    return np.append(env.state()[:-412], np.float32(env.params[0]))


def audit(env, model, actor, tensor, horizon, gamma, ledger):
    """Paired first-action probe, excluded from replay and actor selection."""
    snapshot = env.snapshot()
    obs = tensor(env.observation()[None])
    delta = torch.zeros(1, 20, device=obs.device, requires_grad=True)
    value = model.imagine(
        actor,
        tensor(physical_state(env)[None]),
        obs,
        tensor(env.footprint_ref),
        horizon,
        gamma,
        delta,
    )
    (grad,) = torch.autograd.grad(value.sum(), delta)
    direction = torch.nn.functional.normalize(grad).cpu().numpy()[0]
    returns, events = [], []
    for sign in (-1, 0, 1):
        current, _ = env.restore(snapshot)
        ledger["restores"] += 1
        score, trace = 0.0, []
        for t in range(horizon):
            with torch.no_grad():
                a = actor(tensor(current)).cpu().numpy()
            if not t:
                a += sign * 0.01 * direction
            current, _, r, fall, timeout, info = env.step(a, audit_substeps=True)
            ledger["perturb" if sign else "audit"] += 1
            score += gamma**t * r
            trace.append(
                (tuple(info["tip_forces_n"] >= 0.15), info["forbidden_substeps"], fall, timeout)
            )
            if fall or timeout:
                break
        returns.append(score)
        events.append(trace)
    env.restore(snapshot)
    ledger["restores"] += 1
    return {
        "predicted_slope": grad.norm().item(),
        "measured_slope": (returns[2] - returns[0]) / 0.02,
        "returns": returns,
        "same_events": events[0] == events[1] == events[2],
    }


def run(settings, device="cpu", output=None):
    c = settings
    base = load_config(c["environment"])
    if c["environment"] != "crawl_base" or not 1 < c["wm_horizon"] <= c["block"] <= c["controls"]:
        raise ValueError("expected crawl_base and 2 <= wm_horizon <= block <= controls")
    if min(c["actor_horizon"], c["batch"], c["wm_updates"], c["replay_blocks"]) < 1:
        raise ValueError("empty update")
    if output:
        Path(output).mkdir(parents=True, exist_ok=False)
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    env = WujiEnv(EnvConfig(**base["env"]), seed=c["seed"])
    model = CrawlDynamics(env).to(device)
    actor = Actor(env.obs_dim, base["actor_hidden"], clip_limit=env.cfg.action_limit, elu=True).to(
        device
    )
    trainer = WorldModelTrainer(model, lr=c["wm_lr"], loss_weights={})
    optimizer = torch.optim.Adam(actor.parameters(), lr=c["actor_lr"])
    ledger = Counter(resets=1, collect=0, audit=0, perturb=0, restores=0)
    replay = deque(maxlen=c["block"] * c["replay_blocks"])
    noise = np.zeros(20)
    rho = c["noise_rho"]
    history = []
    done = False

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)

    for start in range(0, c["controls"], c["block"]):
        observations = []
        for k in range(start, min(start + c["block"], c["controls"])):
            if done:
                env.reset()
                ledger["resets"] += 1
                noise.fill(0)
            env.cfg.lift_weight = lift_weight_for_steps(base, k, 1)
            env.cfg.yaw_weight = (
                base["env"]["yaw_weight"] if k >= base["yaw_start_per_env"] else 0.0
            )
            state, obs = physical_state(env), env.observation()
            observations.append(obs)
            noise = rho * noise + math.sqrt(1 - rho**2) * rng.normal(size=20)
            with torch.no_grad():
                action = actor(tensor(obs)).cpu().numpy() + c["noise_std"] * noise
            _, _, _, fall, timeout, _ = env.step(action)
            ledger["collect"] += 1
            done = fall or timeout
            replay.append((state, action, physical_state(env), obs, done))
        actor.norm.update(tensor(observations))
        h = c["wm_horizon"]
        data = list(replay)
        starts = [
            i for i in range(len(data) - h + 1) if not any(row[4] for row in data[i : i + h - 1])
        ]
        if not starts:
            continue
        for _ in range(c["wm_updates"]):
            ids = rng.choice(starts, c["batch"])
            window = [tensor([[row[j] for row in data[i : i + h]] for i in ids]) for j in range(3)]
            metrics = trainer.update(*window, limits=model.limits)
        model.requires_grad_(False)
        rows = [data[i] for i in rng.choice(len(data), c["batch"])]
        states, obs = [tensor([row[j] for row in rows]) for j in (0, 3)]
        objective = model.imagine(
            actor, states, obs, tensor(env.footprint_ref), c["actor_horizon"], base["gamma"]
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        (-objective).backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(
            dict(
                controls=ledger["collect"],
                objective=objective.item(),
                actor_grad=norm.item(),
                **metrics,
            )
        )
    probe = None
    if c["audit_horizon"] and not done:
        probe = audit(env, model, actor, tensor, c["audit_horizon"], base["gamma"], ledger)
    ledger["physical"] = ledger["collect"] + ledger["audit"] + ledger["perturb"]
    ledger["substeps"] = ledger["physical"] * round(env.cfg.control_dt / env.cfg.physics_dt)
    result = {
        "settings": c,
        "device": str(device),
        "torch": str(torch.__version__),
        "ledger": dict(ledger),
        "updates": history,
        "probe": probe,
    }
    if output:
        path = Path(output)
        (path / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        torch.save({"actor": actor.state_dict(), "dynamics": model.state_dict()}, path / "final.pt")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PRESET)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(yaml.safe_load(args.config.read_text()), args.device, args.output), allow_nan=False
        )
    )
