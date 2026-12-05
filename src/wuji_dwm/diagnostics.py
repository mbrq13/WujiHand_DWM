"""Held-out physical trajectory diagnostics for the learned dynamics."""

from pathlib import Path
import numpy as np
import torch

from .env import EnvConfig, WujiEnv
from .models import DYNAMICS_VERSION, Dynamics, StateLayout, qintegrate, qrot
from .kinematics import DifferentiableFingertips


def diagnose(run_dir, seeds=(2000, 2001, 2002), horizon=8):
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    if ck.get("dynamics_version") != DYNAMICS_VERSION:
        raise ValueError("checkpoint uses incompatible world-model physics")
    cfg = ck["config"]
    ec = EnvConfig(**cfg["env"])
    layout = StateLayout(delay_steps=ec.delay_steps)
    template = WujiEnv(ec)
    model = Dynamics(
        layout,
        DifferentiableFingertips(template.model, template.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt,
        ec.action_scale,
        ec.filter_hz,
        reward_version=ec.reward,
        control_offset=template.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    )
    model.load_state_dict(ck["dynamics"])
    model.eval()
    limits = torch.as_tensor(template.limits, dtype=torch.float32)
    errors = {
        name: []
        for name in (
            "root_position_m",
            "palm_orientation_rad",
            "joint_position_rad",
            "joint_velocity_rad_s",
            "base_velocity_m_s",
            "tip_position_m",
            "contact_accuracy",
            "contact_transition_tip_m",
        )
    }
    one_step = {name: [] for name in errors}
    with torch.no_grad():
        for seed in seeds:
            env = WujiEnv(ec, seed=seed)
            _, initial = env.reset()
            predicted = torch.as_tensor(initial)[None]
            physical = initial
            previous_contact = physical[layout.contact]
            rng = np.random.default_rng(seed + 10000)
            for step in range(horizon):
                action = rng.uniform(-0.15, 0.15, 20).astype(np.float32)
                _, physical, _, done, trunc, _ = env.step(action)
                predicted = model(predicted, torch.as_tensor(action)[None], limits)
                pred = predicted.squeeze(0).numpy()
                values = {
                    "root_position_m": float(np.linalg.norm(pred[:3] - physical[:3])),
                    "palm_orientation_rad": float(
                        2 * np.arccos(np.clip(abs(np.dot(pred[3:7], physical[3:7])), -1, 1))
                    ),
                    "joint_position_rad": float(
                        np.sqrt(np.mean((pred[7:27] - physical[7:27]) ** 2))
                    ),
                    "joint_velocity_rad_s": float(
                        np.sqrt(np.mean((pred[33:53] - physical[33:53]) ** 2))
                    ),
                    "base_velocity_m_s": float(np.linalg.norm(pred[27:30] - physical[27:30])),
                }
                tip_error = float(np.sqrt(np.mean((pred[layout.tip] - physical[layout.tip]) ** 2)))
                values["tip_position_m"] = tip_error
                values["contact_accuracy"] = float(
                    np.mean((pred[layout.contact] > 0.5) == physical[layout.contact])
                )
                if np.any(previous_contact != physical[layout.contact]):
                    values["contact_transition_tip_m"] = tip_error
                for key, value in values.items():
                    errors[key].append(value)
                    if step == 0:
                        one_step[key].append(value)
                previous_contact = physical[layout.contact]
                if done or trunc:
                    break

    def mean_values(source):
        return {key: float(np.mean(vals)) if vals else None for key, vals in source.items()}

    return {
        "one_step": mean_values(one_step),
        "multi_step_mean": mean_values(errors),
        "held_out_seeds": list(seeds),
        "horizon": horizon,
    }


def diagnose_replay(run_dir, max_samples_per_group=256):
    """Measure one-step model errors by contact event on stored training transitions."""
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    if ck.get("dynamics_version") != DYNAMICS_VERSION:
        raise ValueError("checkpoint uses incompatible world-model physics")
    cfg = ck["config"]
    ec = EnvConfig(**cfg["env"])
    layout = StateLayout(delay_steps=ec.delay_steps)
    template = WujiEnv(ec)
    model = Dynamics(
        layout,
        DifferentiableFingertips(template.model, template.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt,
        ec.action_scale,
        ec.filter_hz,
        reward_version=ec.reward,
        control_offset=template.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    )
    model.load_state_dict(ck["dynamics"])
    model.eval()
    limits = torch.as_tensor(template.limits, dtype=torch.float32)
    storage = ck["replay_storage"]
    envs, capacity = storage.batch_size
    count = int(ck["replay_count"])
    base = int(ck["replay_step"]) if count == capacity else 0
    slots = (base + torch.arange(count)) % capacity
    state = storage["state"][:, slots].reshape(-1, layout.dim)
    target = storage["next_state"][:, slots].reshape(-1, layout.dim)
    action = storage["action"][:, slots].reshape(-1, layout.joints)
    terminated = storage["terminated"][:, slots].reshape(-1)
    before = state[:, layout.contact] > 0.5
    after = target[:, layout.contact] > 0.5
    liftoff = (before & ~after).any(-1)
    touchdown = (~before & after).any(-1)
    change = liftoff | touchdown
    forbidden = (
        (target[:, layout.palm_contact].squeeze(-1) > 0.5)
        | (target[:, layout.other_contact].squeeze(-1) > 0.5)
    )
    groups = {
        "all": torch.ones_like(change),
        "stable_contact": ~change & ~forbidden & ~terminated,
        "liftoff": liftoff,
        "touchdown": touchdown,
        "forbidden_contact": forbidden,
        "fall": terminated,
    }
    generator = torch.Generator().manual_seed(42)

    def constant_velocity(s):
        pred = s.clone()
        qpos = s[..., layout.qpos]
        qvel = s[..., layout.qvel]
        pred[..., layout.qpos.start : layout.qpos.start + 3] = qpos[..., :3] + ec.control_dt * qvel[..., :3]
        pred[..., layout.qpos.start + 3 : layout.qpos.start + 7] = qintegrate(
            qpos[..., 3:7], qrot(qpos[..., 3:7], qvel[..., 3:6]), ec.control_dt
        )
        pred[..., layout.qpos.start + 7 : layout.qpos.stop] = (
            qpos[..., 7:] + ec.control_dt * qvel[..., 6:]
        )
        pred[..., layout.tip] = model.kinematics(pred[..., layout.qpos][..., 7:]).flatten(-2)
        return pred

    def errors(pred, truth):
        return {
            "root_position_m": float(torch.linalg.vector_norm(
                pred[..., layout.qpos][..., :3] - truth[..., layout.qpos][..., :3], dim=-1
            ).mean()),
            "base_linear_velocity_m_s": float(torch.linalg.vector_norm(
                pred[..., layout.qvel][..., :3] - truth[..., layout.qvel][..., :3], dim=-1
            ).mean()),
            "base_angular_velocity_rad_s": float(torch.linalg.vector_norm(
                pred[..., layout.qvel][..., 3:6] - truth[..., layout.qvel][..., 3:6], dim=-1
            ).mean()),
            "joint_position_rmse_rad": float((
                pred[..., layout.qpos][..., 7:] - truth[..., layout.qpos][..., 7:]
            ).square().mean().sqrt()),
            "tip_position_rmse_m": float((
                pred[..., layout.tip] - truth[..., layout.tip]
            ).square().mean().sqrt()),
            "tip_contact_brier": float((
                pred[..., layout.contact] - truth[..., layout.contact]
            ).square().mean()),
            "palm_other_contact_brier": float((
                pred[..., layout.palm_contact.start : layout.other_contact.stop]
                - truth[..., layout.palm_contact.start : layout.other_contact.stop]
            ).square().mean()),
        }

    result = {}
    with torch.no_grad():
        for name, mask in groups.items():
            ids = torch.nonzero(mask).flatten()
            total = int(ids.numel())
            if total == 0:
                result[name] = {"count": 0}
                continue
            if total > max_samples_per_group:
                ids = ids[torch.randperm(total, generator=generator)[:max_samples_per_group]]
            s, a, y = state[ids], action[ids], target[ids]
            predictions = {
                "world_model": model(s, a, limits),
                "persistence": s,
                "constant_velocity": constant_velocity(s),
            }
            result[name] = {
                "count": total,
                "sampled": int(ids.numel()),
                "errors": {key: errors(pred, y) for key, pred in predictions.items()},
            }
    return {
        "source": "training_replay",
        "physical_transitions_stored": envs * count,
        "groups": result,
    }
