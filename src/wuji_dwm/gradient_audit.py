"""Action-sequence finite differences from complete saved physical/controller states."""

import json
from pathlib import Path

import numpy as np
import torch

from .env import EnvConfig, WujiEnv
from .experience import atomic_json, restore_cpu, sha256, verify_experience
from .kinematics import DifferentiableFingertips
from .models import Critic, Dynamics, StateLayout
from .reward import reward


def audit(
    checkpoint,
    dataset,
    output,
    horizons=(1, 4, 8, 16, 32),
    epsilons=(0.001, 0.01, 0.05),
    samples_per_group=4,
    split=1,
    critic_checkpoint=None,
    reward_gradients=False,
):
    """Separate differentiable prediction from contact-preserving physical derivatives.

    This checks the first policy action with the delayed, filtered controller.
    An optional frozen critic supplies a separately reported terminal derivative.
    """
    verify_experience(dataset)
    path = Path(dataset)
    manifest = json.loads((path / "manifest.json").read_text())
    meta = manifest["metadata"]
    if meta["backend"] != "cpu":
        raise ValueError(
            "CPU FD audit requires CPU-source snapshots; no cross-backend substitution"
        )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("stance_sha256", "mjcf_sha256", "dynamics_version"):
        if payload.get(key, payload.get("artifact_hashes", {}).get(key)) != meta[key]:
            raise ValueError(f"checkpoint and physical dataset differ: {key}")
    cfg = payload["config"]
    ec = EnvConfig(**cfg["env"])
    source_ec = EnvConfig(**meta["config"]["env"])
    for name in (
        "control_dt",
        "physics_dt",
        "delay_steps",
        "filter_hz",
        "action_scale",
        "action_limit",
        "history",
        "reward",
        "domain_randomization",
    ):
        if getattr(ec, name) != getattr(source_ec, name):
            raise ValueError(f"checkpoint controller differs: {name}")
    env = WujiEnv(ec)
    layout = StateLayout(delay_steps=ec.delay_steps)
    model = Dynamics(
        layout,
        DifferentiableFingertips(env.model, env.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt,
        ec.action_scale,
        ec.filter_hz,
        action_limit=ec.action_limit,
        reward_version=ec.reward,
        control_offset=env.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    )
    if not epsilons or min(epsilons) <= 0 or max(epsilons) >= ec.action_limit:
        raise ValueError("finite-difference magnitudes must fit within the action limit")
    model.load_state_dict(payload["dynamics"])
    model.eval().requires_grad_(False)
    limits = torch.tensor(env.limits, dtype=torch.float32)
    tip = torch.tensor(env.nominal_tips, dtype=torch.float32)
    offset = torch.tensor(env.control_offset, dtype=torch.float32)
    gain = torch.tensor(env.base_gain, dtype=torch.float32)
    effort_limit = torch.tensor(env.model.actuator_forcerange.copy(), dtype=torch.float32)
    rng = np.random.default_rng(713)
    critic = None
    if critic_checkpoint is not None:
        critic_payload = torch.load(critic_checkpoint, map_location="cpu", weights_only=False)
        critic = Critic(layout.dim, tuple(critic_payload["config"].get("critic_hidden", [256, 128, 64])))
        critic.load_state_dict(critic_payload["critic"])
        critic.eval().requires_grad_(False)
    gamma = float(cfg.get("gamma", 0.99))
    result = dict(
        checkpoint_sha256=sha256(checkpoint),
        dataset_manifest_sha256=sha256(path / "manifest.json"),
        kind="first_action_sequence_derivatives",
        split=split,
        horizons={},
        epsilons_action_units=list(epsilons),
        critic_sha256=sha256(critic_checkpoint) if critic_checkpoint is not None else None,
        physical_interactions=0,
    )

    for horizon in horizons:
        candidates = {
            key: [] for key in ("stable", "liftoff", "touchdown", "transfer", "forbidden", "fall")
        }
        for block in manifest["blocks"]:
            with np.load(path / block["file"]) as archive:
                d = {
                    name: archive[name]
                    for name in (
                        "state",
                        "next_state",
                        "split",
                        "episode_id",
                        "terminated",
                        "truncated",
                    )
                }
                if len(d["state"]) < horizon:
                    continue
                starts = len(d["state"]) - horizon + 1
                eligible = d["split"][:starts] == split
                events = {
                    key: np.zeros_like(eligible)
                    for key in ("liftoff", "touchdown", "forbidden", "fall")
                }
                for j in range(horizon):
                    eligible &= d["episode_id"][j : j + starts] == d["episode_id"][:starts]
                    if j < horizon - 1:
                        eligible &= ~(
                            d["terminated"][j : j + starts] | d["truncated"][j : j + starts]
                        )
                    s, y = d["state"][j : j + starts], d["next_state"][j : j + starts]
                    before = (s[..., layout.contact] > 0.5) & (s[..., layout.tip_force] >= 0.15)
                    after = (y[..., layout.contact] > 0.5) & (y[..., layout.tip_force] >= 0.15)
                    events["liftoff"] |= (before & ~after).any(-1)
                    events["touchdown"] |= (~before & after).any(-1)
                    events["forbidden"] |= (
                        y[..., layout.palm_contact.start : layout.other_contact.stop] > 0.5
                    ).any(-1)
                    events["fall"] |= d["terminated"][j : j + starts]
                events["transfer"] = events["liftoff"] & events["touchdown"]
                events["stable"] = ~np.logical_or.reduce(list(events.values()))
                for key in candidates:
                    pairs = np.argwhere(eligible & events[key])
                    # Sample at most one start per root seed in a block.
                    for lane in rng.permutation(np.unique(pairs[:, 1])):
                        t = rng.choice(pairs[pairs[:, 1] == lane, 0])
                        candidates[key].append((block["file"], int(t), int(lane)))
        report = {}
        for key, pairs in candidates.items():
            rows, used_roots = [], set()
            for index in rng.permutation(len(pairs)):
                if len(rows) >= samples_per_group:
                    break
                filename, t, lane = pairs[index]
                with np.load(path / filename) as data:
                    root = int(data["root_seed"][t, lane])
                    if root in used_roots:
                        continue
                    used_roots.add(root)
                    sequence = data["action"][t : t + horizon, lane].copy()
                    # Symmetric perturbations must not hit clipping. Re-center the
                    # first action identically for both simulator and world model.
                    limit = ec.action_limit - max(epsilons)
                    sequence[0] = np.clip(sequence[0], -limit, limit)
                    first = torch.tensor(sequence[0:1], requires_grad=True)
                    current = torch.tensor(data["state"][t, lane][None])
                    predicted_return = current.new_zeros(1)
                    term_returns = {}
                    for j in range(horizon):
                        a = first if j == 0 else torch.tensor(sequence[j : j + 1])
                        following = model(current, a, limits)
                        r, terms = reward(
                            current,
                            following,
                            a,
                            layout,
                            tip,
                            task=ec.task,
                            version=ec.reward,
                            limits=limits,
                            nominal_height=env.nominal_height,
                            control_offset=offset,
                            lift_weight=ec.lift_weight,
                            progress_weight=ec.progress_weight,
                            yaw_weight=ec.yaw_weight,
                            effort_gain=gain,
                            effort_limit=effort_limit,
                            dt=ec.control_dt,
                            action_limit=ec.action_limit,
                            reward_config=ec,
                        )
                        predicted_return = predicted_return + gamma**j * r
                        if reward_gradients:
                            coefficient = gamma**j * ec.control_dt
                            for name, value in terms.items():
                                term_returns[name] = term_returns.get(name, 0.) + coefficient * value
                        current = following
                    gradient = torch.autograd.grad(
                        predicted_return.sum(), first, retain_graph=True
                    )[0][0].numpy()
                    v = current[0, layout.qvel.start : layout.qvel.start + 3]
                    jacobian = np.stack(
                        [
                            torch.autograd.grad(v[j], first, retain_graph=True)[0][0].numpy()
                            for j in range(3)
                        ]
                    )
                    directions = list(np.eye(20))
                    bootstrap_gradient = None
                    if critic is not None:
                        bootstrap_gradient = torch.autograd.grad(
                            (gamma**horizon * critic(current)).sum(), first,
                            retain_graph=reward_gradients,
                        )[0][0].numpy()
                    row = dict(
                        root_seed=root,
                        episode_id=int(data["episode_id"][t, lane]),
                        start=t,
                        model_action_gradient_norm=float(np.linalg.norm(gradient)),
                        model_velocity_jacobian_norm=float(np.linalg.norm(jacobian)),
                        perturbations=[],
                    )
                    if reward_gradients:
                        row["model_reward_terms"] = {}
                        for name, value in term_returns.items():
                            term_gradient = (
                                torch.autograd.grad(value.sum(), first, retain_graph=True)[0][0].numpy()
                                if value.requires_grad else np.zeros_like(gradient)
                            )
                            row["model_reward_terms"][name] = dict(
                                discounted_return=float(value.detach()),
                                gradient=gradient_metrics(term_gradient, gradient),
                            )
                    restore_cpu(env, data, (t, lane))
                    saved_snapshot = env.snapshot()

                    def physical(action0):
                        env.restore(saved_snapshot)
                        total, contacts, ended = 0.0, [], False
                        for j in range(horizon):
                            _, s, r, done, trunc, info = env.step(
                                action0 if j == 0 else sequence[j], audit_substeps=True
                            )
                            result["physical_interactions"] += 1
                            total += gamma**j * r
                            contacts.append(
                                np.r_[
                                    (s[layout.contact] > 0.5) & (s[layout.tip_force] >= 0.15),
                                    s[layout.palm_contact.start : layout.other_contact.stop] > 0.5,
                                    info["forbidden_substeps"],
                                ]
                            )
                            if done or trunc:
                                ended = True
                                break
                        return total, env.data.qvel[:3].copy(), np.array(contacts), ended

                    baseline = physical(sequence[0])
                    row["physical_horizon_return"] = baseline[0]
                    utilities = {"return_only": gradient}
                    if bootstrap_gradient is not None:
                        utilities["bootstrap_only"] = bootstrap_gradient
                        utilities["combined"] = gradient + bootstrap_gradient
                        row["bootstrap_gradient"] = gradient_metrics(bootstrap_gradient, gradient)
                    previous = None
                    row["central_summaries"] = []
                    for epsilon in sorted(epsilons):
                        physical_gradient = []
                        physical_velocity = []
                        for direction_id, direction in enumerate(directions):
                            plus = physical(sequence[0] + epsilon * direction)
                            minus = physical(sequence[0] - epsilon * direction)
                            fd = (plus[1] - minus[1]) / (2 * epsilon)
                            pred = jacobian @ direction
                            preserving = all(
                                np.array_equal(trial[2], baseline[2]) and trial[3] == baseline[3]
                                for trial in (plus, minus)
                            )
                            fd_return = (plus[0] - minus[0]) / (2 * epsilon)
                            physical_gradient.append(fd_return if preserving else np.nan)
                            physical_velocity.append(fd if preserving else np.full(3, np.nan))
                            row["perturbations"].append(
                                dict(
                                    epsilon=epsilon,
                                    direction_id=direction_id,
                                    physical_return_derivative=float(fd_return),
                                    model_return_derivative=float(gradient @ direction),
                                    physical_velocity_derivative=fd.tolist(),
                                    model_velocity_derivative=pred.tolist(),
                                    contact_preserving=preserving,
                                    termination=bool(plus[3] or minus[3]),
                                )
                            )
                        physical_gradient = np.asarray(physical_gradient)
                        summary = dict(
                            epsilon=epsilon,
                            return_gradient=gradient_metrics(gradient, physical_gradient),
                            velocity_jacobian=gradient_metrics(
                                jacobian.T.ravel(), np.asarray(physical_velocity).ravel()
                            ),
                            direction_utility={},
                        )
                        if previous is not None:
                            summary["difference_from_smaller_epsilon"] = gradient_metrics(
                                previous, physical_gradient
                            )
                        previous = physical_gradient
                        for name, g in utilities.items():
                            norm = np.linalg.norm(g)
                            if norm <= 1e-12:
                                continue
                            trial = physical(sequence[0] + epsilon * g / norm)
                            summary["direction_utility"][name] = dict(
                                return_delta=trial[0] - baseline[0],
                                contact_preserving=bool(
                                    np.array_equal(trial[2], baseline[2]) and trial[3] == baseline[3]
                                ),
                            )
                        row["central_summaries"].append(summary)
                    rows.append(row)
            report[key] = dict(samples=len(rows), rows=rows)
        result["horizons"][str(horizon)] = report
        atomic_json(output, result)
    return result


def gradient_metrics(predicted, physical):
    mask = np.isfinite(predicted) & np.isfinite(physical)
    p, q = predicted[mask], physical[mask]
    p_norm, q_norm = np.linalg.norm(p), np.linalg.norm(q)
    active = np.abs(q) > 1e-9
    return dict(
        coordinates=int(mask.sum()),
        norm_predicted=float(p_norm),
        norm_reference=float(q_norm),
        cosine=float(p @ q / (p_norm * q_norm)) if min(p_norm, q_norm) > 1e-12 else None,
        norm_ratio=float(p_norm / q_norm) if q_norm > 1e-12 else None,
        sign_agreement=float((np.sign(p[active]) == np.sign(q[active])).mean()) if active.any() else None,
        rmse=float(np.sqrt(np.mean((p - q)**2))) if len(p) else None,
    )
