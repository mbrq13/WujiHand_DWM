"""Held-out physical trajectory diagnostics for the learned dynamics."""

from pathlib import Path
import numpy as np
import torch

from .env import EnvConfig, WujiEnv
from .models import Dynamics, StateLayout
from .kinematics import DifferentiableFingertips


def diagnose(run_dir, seeds=(2000, 2001, 2002), horizon=8):
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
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
