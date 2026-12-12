"""Action-sequence finite differences from complete saved physical/controller states."""

import json
from pathlib import Path

import numpy as np
import torch

from .env import EnvConfig, WujiEnv
from .experience import atomic_json, restore_cpu, sha256, verify_experience
from .kinematics import DifferentiableFingertips
from .models import Dynamics, StateLayout
from .reward import reward


def audit(
    checkpoint,
    dataset,
    output,
    horizons=(1, 2, 4, 8, 16),
    epsilons=(0.001, 0.01, 0.05),
    samples_per_group=4,
    split=1,
):
    """Separate differentiable prediction from contact-preserving physical derivatives.

    This checks action derivatives (including controller delay), not derivatives
    of a directly perturbed filtered control. No critic masks model errors here.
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
    env = WujiEnv(source_ec)
    layout = StateLayout(delay_steps=ec.delay_steps)
    model = Dynamics(
        layout,
        DifferentiableFingertips(env.model, env.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt,
        ec.action_scale,
        ec.filter_hz,
        reward_version=ec.reward,
        control_offset=env.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    )
    model.load_state_dict(payload["dynamics"])
    model.eval().requires_grad_(False)
    limits = torch.tensor(env.limits, dtype=torch.float32)
    tip = torch.tensor(env.nominal_tips, dtype=torch.float32)
    offset = torch.tensor(env.control_offset, dtype=torch.float32)
    gain = torch.tensor(env.base_gain, dtype=torch.float32)
    effort_limit = torch.tensor(env.model.actuator_forcerange.copy(), dtype=torch.float32)
    rng = np.random.default_rng(713)
    result = dict(
        checkpoint_sha256=sha256(checkpoint),
        dataset_manifest_sha256=sha256(path / "manifest.json"),
        kind="first_action_sequence_derivatives",
        split=split,
        horizons={},
        epsilons_action_units=list(epsilons),
        physical_interactions=0,
    )

    for horizon in horizons:
        candidates = {"stable": [], "liftoff": [], "touchdown": [], "forbidden": [], "fall": []}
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
                labels = np.zeros_like(eligible, dtype=np.int8)
                for i, key in enumerate(("liftoff", "touchdown", "forbidden", "fall"), 1):
                    labels[events[key]] = i
                for i, key in enumerate(candidates):
                    pairs = np.argwhere(eligible & (labels == i))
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
                    sequence[0] = np.clip(sequence[0], -1 + max(epsilons), 1 - max(epsilons))
                    first = torch.tensor(sequence[0:1], requires_grad=True)
                    current = torch.tensor(data["state"][t, lane][None])
                    predicted_return = current.new_zeros(1)
                    for j in range(horizon):
                        a = first if j == 0 else torch.tensor(sequence[j : j + 1])
                        following = model(current, a, limits)
                        r, _ = reward(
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
                        )
                        predicted_return = predicted_return + 0.99**j * r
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
                    directions = rng.normal(size=(4, 20))
                    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
                    directions = np.r_[
                        gradient[None] / max(np.linalg.norm(gradient), 1e-12),
                        directions,
                        np.eye(20)[(lane + t) % 20][None],
                    ]
                    row = dict(
                        root_seed=root,
                        episode_id=int(data["episode_id"][t, lane]),
                        start=t,
                        model_action_gradient_norm=float(np.linalg.norm(gradient)),
                        model_velocity_jacobian_norm=float(np.linalg.norm(jacobian)),
                        perturbations=[],
                    )
                    restore_cpu(env, data, (t, lane))
                    saved_snapshot = env.snapshot()

                    def physical(action0):
                        env.restore(saved_snapshot)
                        total, contacts, ended = 0.0, [], False
                        for j in range(horizon):
                            _, s, r, done, trunc, _ = env.step(action0 if j == 0 else sequence[j])
                            result["physical_interactions"] += 1
                            total += 0.99**j * r
                            contacts.append(
                                np.r_[
                                    (s[layout.contact] > 0.5) & (s[layout.tip_force] >= 0.15),
                                    s[layout.palm_contact.start : layout.other_contact.stop] > 0.5,
                                ]
                            )
                            if done or trunc:
                                ended = True
                                break
                        return total, env.data.qvel[:3].copy(), np.array(contacts), ended

                    for epsilon in epsilons:
                        _derivatives, _estimates = [], []
                        for direction_id, direction in enumerate(directions):
                            plus = physical(sequence[0] + epsilon * direction)
                            minus = physical(sequence[0] - epsilon * direction)
                            fd = (plus[1] - minus[1]) / (2 * epsilon)
                            pred = jacobian @ direction
                            preserving = np.array_equal(plus[2], minus[2]) and plus[3] == minus[3]
                            fd_return = (plus[0] - minus[0]) / (2 * epsilon)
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
                    rows.append(row)
            report[key] = dict(samples=len(rows), rows=rows)
        result["horizons"][str(horizon)] = report
        atomic_json(output, result)
    return result
