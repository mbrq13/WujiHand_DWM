"""Held-out physical return test for imagined action-gradient directions; no actor training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from check_control_gradients import restore
from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.models import DYNAMICS_VERSION, Dynamics, StateLayout
from wuji_dwm.reward import reward, termination_probability


def run(run_dir, dataset, horizon=4, samples_per_group=16, action_step=0.15):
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
    model.eval().requires_grad_(False)
    limits = torch.as_tensor(env.limits, dtype=torch.float32)
    nominal_tip = torch.as_tensor(env.nominal_tips, dtype=torch.float32)
    control_offset = torch.as_tensor(env.control_offset, dtype=torch.float32)
    effort_gain = torch.as_tensor(env.base_gain, dtype=torch.float32)
    effort_limit = torch.as_tensor(env.model.actuator_forcerange.copy(), dtype=torch.float32)
    with np.load(dataset) as data:
        states = data["state"].copy()
        next_states = data["next_state"].copy()
        actions = data["action"].copy()
        valid = data["valid"].copy()
        terminated = data["terminated"].copy()
    changed = (
        (states[..., layout.contact] > 0.5)
        != (next_states[..., layout.contact] > 0.5)
    ).any(-1)
    starts = valid.shape[1] - horizon + 1
    eligible = np.ones((valid.shape[0], starts), dtype=bool)
    contact_event = np.zeros_like(eligible)
    for offset in range(horizon):
        eligible &= valid[:, offset : offset + starts]
        contact_event |= changed[:, offset : offset + starts]
        if offset < horizon - 1:
            eligible &= ~terminated[:, offset : offset + starts]
    rng = np.random.default_rng(42)

    def imagined_score(state, action_sequence, first_action):
        current = torch.from_numpy(state).unsqueeze(0)
        survival = torch.ones(1)
        score = torch.zeros(1)
        for t in range(horizon):
            action = first_action if t == 0 else torch.from_numpy(action_sequence[t]).unsqueeze(0)
            following = model(current, action, limits)
            step_reward, _ = reward(
                current, following, action, layout, nominal_tip,
                task=ec.task, version=ec.reward, limits=limits,
                nominal_height=env.nominal_height, control_offset=control_offset,
                lift_weight=ec.lift_weight, progress_weight=ec.progress_weight,
                effort_gain=effort_gain, effort_limit=effort_limit,
            )
            score = score + 0.99**t * survival * step_reward
            survival = survival * (1 - termination_probability(
                following, layout, control_offset
            ))
            current = following
        return score.sum()

    def physical_score(state, action_sequence, first_action):
        restore(env, state, layout)
        x0 = float(env.data.qpos[0])
        score = 0.0
        done = False
        forward_velocities = []
        tilts = []
        for t in range(horizon):
            action = first_action if t == 0 else action_sequence[t]
            _, _, step_reward, terminated_now, truncated_now, info = env.step(action)
            score += 0.99**t * step_reward
            forward_velocities.append(float(info["control_velocity"][0]))
            tilts.append(float(np.sqrt(max(0.0, -info["components"]["tilt"]))))
            if terminated_now or truncated_now:
                done = True
                break
        return {
            "return": score,
            "world_x_displacement_m": float(env.data.qpos[0] - x0),
            "control_forward_displacement_m": ec.control_dt * sum(forward_velocities),
            "mean_base_forward_velocity_m_s": float(np.mean(forward_velocities)),
            "max_tilt_sine": max(tilts),
            "steps_survived": len(forward_velocities),
            "terminated": done,
        }

    result = {}
    for group_name, mask in {
        "contact_change": eligible & contact_event,
        "no_contact_change": eligible & ~contact_event,
    }.items():
        candidates = np.argwhere(mask)
        chosen = []
        for episode in rng.permutation(np.unique(candidates[:, 0]))[:samples_per_group]:
            starts_for_episode = candidates[candidates[:, 0] == episode, 1]
            chosen.append((episode, rng.choice(starts_for_episode)))
        if not len(chosen):
            result[group_name] = {"samples": 0}
            continue
        rows = []
        for episode, start in chosen:
            state = states[episode, start]
            sequence = actions[episode, start : start + horizon]
            center = np.clip(sequence[0], -1 + action_step, 1 - action_step)
            first = torch.from_numpy(center.copy()).unsqueeze(0).requires_grad_()
            gradient = torch.autograd.grad(imagined_score(state, sequence, first), first)[0]
            norm = float(gradient.norm())
            if not torch.isfinite(gradient).all() or norm < 1e-9:
                continue
            direction = gradient.squeeze(0).detach().numpy() / norm
            random_direction = rng.normal(size=20)
            random_direction /= np.linalg.norm(random_direction)
            trial = {"episode": int(episode), "start": int(start)}
            for name, vector in (("imagined_gradient", direction), ("random", random_direction)):
                plus = center + action_step * vector
                minus = center - action_step * vector
                with torch.no_grad():
                    imagined_difference = float(
                        imagined_score(
                            state, sequence, torch.from_numpy(plus.astype(np.float32))[None]
                        )
                        - imagined_score(
                            state, sequence, torch.from_numpy(minus.astype(np.float32))[None]
                        )
                    )
                positive = physical_score(state, sequence, plus)
                opposite = physical_score(state, sequence, minus)
                trial[name] = {
                    "imagined_return_difference": imagined_difference,
                    "physical_return_difference": positive["return"] - opposite["return"],
                    "forward_displacement_difference_m": (
                        positive["control_forward_displacement_m"]
                        - opposite["control_forward_displacement_m"]
                    ),
                    "mean_base_forward_velocity_difference_m_s": (
                        positive["mean_base_forward_velocity_m_s"]
                        - opposite["mean_base_forward_velocity_m_s"]
                    ),
                    "survival_steps_difference": (
                        positive["steps_survived"] - opposite["steps_survived"]
                    ),
                    "any_termination": positive["terminated"] or opposite["terminated"],
                    "positive": positive,
                    "opposite": opposite,
                }
            rows.append(trial)
        result[group_name] = {
            "samples": len(rows),
            "per_sample": rows,
            "imagined_gradient": {
                "positive_return_fraction": float(np.mean([
                    row["imagined_gradient"]["physical_return_difference"] > 0 for row in rows
                ])),
                "mean_return_difference": float(np.mean([
                    row["imagined_gradient"]["physical_return_difference"] for row in rows
                ])),
                "mean_imagined_return_difference": float(np.mean([
                    row["imagined_gradient"]["imagined_return_difference"] for row in rows
                ])),
                "mean_forward_displacement_difference_m": float(np.mean([
                    row["imagined_gradient"]["forward_displacement_difference_m"] for row in rows
                ])),
                "mean_base_forward_velocity_difference_m_s": float(np.mean([
                    row["imagined_gradient"]["mean_base_forward_velocity_difference_m_s"]
                    for row in rows
                ])),
                "mean_survival_steps_difference": float(np.mean([
                    row["imagined_gradient"]["survival_steps_difference"] for row in rows
                ])),
                "mean_max_tilt_sine_difference": float(np.mean([
                    row["imagined_gradient"]["positive"]["max_tilt_sine"]
                    - row["imagined_gradient"]["opposite"]["max_tilt_sine"]
                    for row in rows
                ])),
                "mean_positive_return": float(np.mean([
                    row["imagined_gradient"]["positive"]["return"] for row in rows
                ])),
                "mean_opposite_return": float(np.mean([
                    row["imagined_gradient"]["opposite"]["return"] for row in rows
                ])),
                "termination_pairs": int(sum(
                    row["imagined_gradient"]["any_termination"] for row in rows
                )),
            },
            "random": {
                "positive_return_fraction": float(np.mean([
                    row["random"]["physical_return_difference"] > 0 for row in rows
                ])),
                "mean_return_difference": float(np.mean([
                    row["random"]["physical_return_difference"] for row in rows
                ])),
            },
        }
    return {"horizon": horizon, "action_step": action_step, "groups": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("dataset")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--samples-per-group", type=int, default=16)
    parser.add_argument("--action-step", type=float, default=0.15)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run(args.run_dir, args.dataset, args.horizon, args.samples_per_group,
                 args.action_step)
    payload = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    print(payload)
