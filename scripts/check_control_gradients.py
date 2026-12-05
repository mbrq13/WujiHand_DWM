"""Compare WM velocity Jacobians with MuJoCo finite differences of delayed control."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.models import DYNAMICS_VERSION, Dynamics, StateLayout


def restore(env, state, layout):
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[:] = state[layout.qpos]
    env.data.qvel[:] = state[layout.qvel]
    env.target = state[layout.target].astype(np.float64).copy()
    env.filtered = state[layout.filtered].astype(np.float64).copy()
    env.delay = state[layout.delay].reshape(-1, 20).astype(np.float64).copy()
    env.previous_action = state[layout.previous_action].astype(np.float64).copy()
    env.command = state[layout.command].astype(np.float64).copy()
    env.phase = float(state[layout.phase][0])
    env.lift_ema = state[layout.lift_ema].reshape(5, 2).astype(np.float64).copy()
    env.had_contact = state[layout.had_contact].astype(np.float64).copy()
    env.data.ctrl[:] = env.filtered
    env.steps = 0
    mujoco.mj_forward(env.model, env.data)
    env.history = np.tile(env._frame(), (env.cfg.history, 1))


def _summary(model_jacobians, physical_jacobians):
    model_jacobians = np.stack(model_jacobians)
    physical_jacobians = np.stack(physical_jacobians)
    model_norm = np.linalg.norm(model_jacobians, axis=(1, 2))
    physical_norm = np.linalg.norm(physical_jacobians, axis=(1, 2))
    cosine = (model_jacobians * physical_jacobians).sum((1, 2)) / np.maximum(
        model_norm * physical_norm, 1e-12
    )
    model_joint_norm = np.linalg.norm(model_jacobians, axis=1)
    physical_joint_norm = np.linalg.norm(physical_jacobians, axis=1)
    joint_cosine = (model_jacobians * physical_jacobians).sum(1) / np.maximum(
        model_joint_norm * physical_joint_norm, 1e-12
    )
    return {
        "samples": len(model_jacobians),
        "mean_jacobian_cosine": float(cosine.mean()),
        "median_jacobian_cosine": float(np.median(cosine)),
        "mean_model_jacobian_norm": float(model_norm.mean()),
        "mean_physical_jacobian_norm": float(physical_norm.mean()),
        "median_norm_ratio": float(np.median(model_norm / np.maximum(physical_norm, 1e-12))),
        "per_joint_model_norm": model_joint_norm.mean(0).tolist(),
        "per_joint_physical_norm": physical_joint_norm.mean(0).tolist(),
        "per_joint_cosine": joint_cosine.mean(0).tolist(),
    }


def run(run_dir, dataset, samples_per_group=8, epsilons=(0.0005, 0.001, 0.005),
        horizons=(1, 2, 4)):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    if ck.get("dynamics_version") != DYNAMICS_VERSION:
        raise ValueError("checkpoint uses incompatible world-model physics")
    ec = EnvConfig(**ck["config"]["env"])
    env = WujiEnv(ec)
    layout = StateLayout(delay_steps=ec.delay_steps)
    model = Dynamics(
        layout, DifferentiableFingertips(env.model, env.tip_sites),
        tuple(ck["config"].get("model_hidden", [512, 512, 256])),
        ec.control_dt, ec.action_scale, ec.filter_hz,
        reward_version=ec.reward, control_offset=env.control_offset,
        geometry_features=ck["config"].get("wm_geometry_features", False),
    )
    model.load_state_dict(ck["dynamics"])
    model.eval()
    limits = torch.as_tensor(env.limits, dtype=torch.float32)
    with np.load(dataset) as data:
        states = data["state"].copy()
        next_states = data["next_state"].copy()
        actions = data["action"].copy()
        valid = data["valid"].copy()
        terminated = data["terminated"].copy()
    changed = (
        states[..., layout.contact] > 0.5
    ) != (next_states[..., layout.contact] > 0.5)
    changed = changed.any(-1)
    alpha = 1 - math.exp(-2 * math.pi * ec.filter_hz * ec.control_dt)
    rng = np.random.default_rng(42)
    results = {}
    for horizon in horizons:
        starts = valid.shape[1] - horizon + 1
        if starts <= 0:
            raise ValueError("horizon exceeds trajectory length")
        eligible = np.ones((valid.shape[0], starts), dtype=bool)
        contact_event = np.zeros_like(eligible)
        for offset in range(horizon):
            eligible &= valid[:, offset : offset + starts]
            contact_event |= changed[:, offset : offset + starts]
            if offset < horizon - 1:
                eligible &= ~terminated[:, offset : offset + starts]
        groups = {
            "contact_change": eligible & contact_event,
            "no_contact_change": eligible & ~contact_event,
        }
        results[str(horizon)] = {}
        for group_name, mask in groups.items():
            candidates = np.argwhere(mask)
            chosen = candidates[rng.permutation(len(candidates))[:samples_per_group]]
            if not len(chosen):
                results[str(horizon)][group_name] = {"samples": 0}
                continue
            model_jacobians = []
            physical_by_epsilon = {epsilon: [] for epsilon in epsilons}
            preserving_by_epsilon = {epsilon: [] for epsilon in epsilons}
            for episode, start in chosen:
                state = states[episode, start]
                action_sequence = actions[episode, start : start + horizon]
                restore(env, state, layout)
                baseline_contacts = []
                for action in action_sequence:
                    _, next_state, _, _, _, _ = env.step(action)
                    baseline_contacts.append(
                        next_state[layout.contact.start : layout.other_contact.stop] > 0.5
                    )
                baseline_contacts = np.stack(baseline_contacts)
                state_tensor = torch.from_numpy(state).unsqueeze(0).requires_grad_()
                predicted = state_tensor
                for action in action_sequence:
                    predicted = model(predicted, torch.from_numpy(action).unsqueeze(0), limits)
                velocity = predicted[..., layout.qvel.start : layout.qvel.start + 3]
                model_jacobians.append(np.stack([
                    torch.autograd.grad(velocity[0, axis], state_tensor, retain_graph=True)[0]
                    [0, layout.delay.stop - 20 : layout.delay.stop].detach().numpy() / alpha
                    for axis in range(3)
                ]))
                for epsilon in epsilons:
                    physical_jacobian = np.zeros((3, 20))
                    preserving_joints = np.ones(20, dtype=bool)
                    for joint in range(20):
                        velocities = []
                        for sign in (-1, 1):
                            altered = state.copy()
                            altered[layout.delay.stop - 20 + joint] += sign * epsilon / alpha
                            restore(env, altered, layout)
                            probe_contacts = []
                            for action in action_sequence:
                                _, next_state, _, _, _, _ = env.step(action)
                                probe_contacts.append(
                                    next_state[
                                        layout.contact.start : layout.other_contact.stop
                                    ] > 0.5
                                )
                            velocities.append(env.data.qvel[:3].copy())
                            if not np.array_equal(np.stack(probe_contacts), baseline_contacts):
                                preserving_joints[joint] = False
                        physical_jacobian[:, joint] = (
                            velocities[1] - velocities[0]
                        ) / (2 * epsilon)
                    physical_by_epsilon[epsilon].append(physical_jacobian)
                    preserving_by_epsilon[epsilon].append(preserving_joints)
            summary = {}
            for epsilon in epsilons:
                result = _summary(model_jacobians, physical_by_epsilon[epsilon])
                mask = np.stack(preserving_by_epsilon[epsilon])
                model_masked = [jac * keep[None] for jac, keep in zip(model_jacobians, mask)]
                physical_masked = [
                    jac * keep[None] for jac, keep in zip(physical_by_epsilon[epsilon], mask)
                ]
                result["contact_discontinuous_joint_fraction"] = float((~mask).mean())
                result["contact_preserving_only"] = _summary(model_masked, physical_masked)
                summary[str(epsilon)] = result
            reference = np.stack(physical_by_epsilon[epsilons[0]])
            for epsilon in epsilons[1:]:
                current = np.stack(physical_by_epsilon[epsilon])
                score = (reference * current).sum((1, 2)) / np.maximum(
                    np.linalg.norm(reference, axis=(1, 2))
                    * np.linalg.norm(current, axis=(1, 2)), 1e-12
                )
                summary[str(epsilon)]["physical_fd_cosine_vs_smallest"] = float(score.mean())
            results[str(horizon)][group_name] = summary
    return {
        "dataset": str(dataset), "effective_control_units": "rad filtered actuator target",
        "perturbation_sizes_rad": list(epsilons), "groups": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("dataset")
    parser.add_argument("--samples-per-group", type=int, default=8)
    parser.add_argument("--epsilons", nargs="+", type=float, default=[0.0005, 0.001, 0.005])
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run(
        args.run_dir, args.dataset, args.samples_per_group,
        tuple(args.epsilons), tuple(args.horizons),
    )
    payload = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    print(payload)
