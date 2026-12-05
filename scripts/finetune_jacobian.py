"""Controlled WM-only ablation of directional MuJoCo Jacobian supervision."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from check_control_gradients import restore
from pretrain_world_model import (
    control_sensitivity,
    load_experience,
    pools,
    sample_stratified,
    velocity_metrics,
)
from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.learners import WM_LOSS_SCALES, WorldModelTrainer
from wuji_dwm.models import DYNAMICS_VERSION, Dynamics, StateLayout


def physical_probe(env, state, action, direction, epsilon, alpha, layout, sign):
    altered = state.copy()
    altered[layout.delay.stop - 20 : layout.delay.stop] += sign * epsilon / alpha * direction
    restore(env, altered, layout)
    _, next_state, _, _, _, _ = env.step(action)
    return env.data.qvel[:3].copy(), (
        next_state[layout.contact.start : layout.other_contact.stop] > 0.5
    )


def build_labels(train_s, train_a, train_y, env, layout, output, count=512,
                 epsilon=0.001, seed=31415):
    rng = np.random.default_rng(seed)
    before = train_s[:, layout.contact] > 0.5
    after = train_y[:, layout.contact] > 0.5
    changed = (before != after).any(-1).numpy()
    groups = [np.flatnonzero(changed), np.flatnonzero(~changed)]
    candidate_ids = np.concatenate([
        rng.permutation(group)[: min(len(group), count)] for group in groups
    ])
    rng.shuffle(candidate_ids)
    alpha = 1 - math.exp(-2 * math.pi * env.cfg.filter_hz * env.cfg.control_dt)
    records = []
    for index in candidate_ids:
        state = train_s[index].numpy()
        action = train_a[index].numpy()
        direction = rng.normal(size=20)
        direction /= np.linalg.norm(direction)
        restore(env, state, layout)
        _, baseline_state, _, _, _, _ = env.step(action)
        baseline_contacts = (
            baseline_state[layout.contact.start : layout.other_contact.stop] > 0.5
        )
        plus, plus_contacts = physical_probe(
            env, state, action, direction, epsilon, alpha, layout, 1
        )
        minus, minus_contacts = physical_probe(
            env, state, action, direction, epsilon, alpha, layout, -1
        )
        small_plus, small_plus_contacts = physical_probe(
            env, state, action, direction, epsilon / 2, alpha, layout, 1
        )
        small_minus, small_minus_contacts = physical_probe(
            env, state, action, direction, epsilon / 2, alpha, layout, -1
        )
        derivative = (plus - minus) / (2 * epsilon)
        small_derivative = (small_plus - small_minus) / epsilon
        preserving = all(np.array_equal(contact, baseline_contacts) for contact in (
            plus_contacts, minus_contacts, small_plus_contacts, small_minus_contacts
        ))
        cosine = float(np.dot(derivative, small_derivative) / max(
            np.linalg.norm(derivative) * np.linalg.norm(small_derivative), 1e-12
        ))
        stable = preserving and cosine >= 0.95
        records.append((index, direction, derivative, stable, preserving, cosine, changed[index]))
        if sum(row[3] for row in records) >= count:
            break
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        index=np.asarray([row[0] for row in records], dtype=np.int64),
        direction=np.asarray([row[1] for row in records], dtype=np.float32),
        derivative=np.asarray([row[2] for row in records], dtype=np.float32),
        stable=np.asarray([row[3] for row in records], dtype=bool),
        contact_preserving=np.asarray([row[4] for row in records], dtype=bool),
        fd_cosine=np.asarray([row[5] for row in records], dtype=np.float32),
        original_contact_change=np.asarray([row[6] for row in records], dtype=bool),
        metadata=json.dumps({"epsilon_effective_rad": epsilon, "source_count": len(train_s)}),
    )
    return {
        "probes": len(records),
        "contact_preserving": sum(row[4] for row in records),
        "stable_labels": sum(row[3] for row in records),
        "contact_discontinuous": sum(not row[4] for row in records),
    }


def run(base_run, train_data, validation_data, labels_path, output, weight,
        steps=200, batch_size=256, label_batch_size=64):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    ck = torch.load(Path(base_run) / "checkpoint.pt", map_location="cpu", weights_only=False)
    if ck.get("dynamics_version") != DYNAMICS_VERSION:
        raise ValueError("checkpoint uses incompatible world-model physics")
    cfg = ck["config"]
    ec = EnvConfig(**cfg["env"])
    env = WujiEnv(ec)
    layout = StateLayout(delay_steps=ec.delay_steps)
    _, train_s, train_a, train_y, train_done = load_experience(train_data, layout)
    train_s, train_a, train_y, train_done = (
        tensor[:64000] for tensor in (train_s, train_a, train_y, train_done)
    )
    _, val_s, val_a, val_y, _ = load_experience(validation_data, layout)
    labels_path = Path(labels_path)
    if not labels_path.exists():
        label_info = build_labels(train_s, train_a, train_y, env, layout, labels_path)
    else:
        label_info = None
    with np.load(labels_path) as labels:
        meta = json.loads(str(labels["metadata"]))
        if meta["source_count"] != len(train_s):
            raise ValueError("Jacobian labels do not match training transition count")
        stable = labels["stable"]
        label_ids = torch.from_numpy(labels["index"][stable].copy())
        directions = torch.from_numpy(labels["direction"][stable].copy())
        derivatives = torch.from_numpy(labels["derivative"][stable].copy())
        epsilon = meta["epsilon_effective_rad"]
        label_totals = {
            "probes": len(labels["index"]), "stable_labels": int(stable.sum()),
            "contact_discontinuous": int((~labels["contact_preserving"]).sum()),
            "unstable_same_contact": int((labels["contact_preserving"] & ~stable).sum()),
        }
    if not len(label_ids):
        raise ValueError("no smooth physical Jacobian labels")
    model = Dynamics(
        layout, DifferentiableFingertips(env.model, env.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt, ec.action_scale, ec.filter_hz,
        reward_version=ec.reward, control_offset=env.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    )
    model.load_state_dict(ck["dynamics"])
    trainer = WorldModelTrainer(
        model, lr=2e-4, grad_clip=1.0,
        loss_weights={name: 1.0 for name in WM_LOSS_SCALES},
    )
    limits = torch.as_tensor(env.limits, dtype=torch.float32)
    groups = pools(train_s, train_y, train_done, layout)
    evaluation_ids = torch.randperm(
        len(train_s), generator=torch.Generator().manual_seed(777)
    )[:4096]
    label_generator = torch.Generator().manual_seed(2025)
    history = []
    for step in range(steps + 1):
        if step in {0, 50, 100, steps}:
            model.eval()
            history.append({
                "step": step,
                "train": velocity_metrics(
                    model, train_s[evaluation_ids], train_a[evaluation_ids],
                    train_y[evaluation_ids], limits, layout,
                ),
                "validation": velocity_metrics(model, val_s, val_a, val_y, limits, layout),
            })
        if step < steps:
            ids = sample_stratified(groups, batch_size)
            jacobian_batch = None
            if weight > 0:
                probe_ids = torch.randint(
                    len(label_ids), (label_batch_size,), generator=label_generator
                )
                source = label_ids[probe_ids]
                jacobian_batch = (
                    train_s[source], train_a[source], directions[probe_ids],
                    derivatives[probe_ids], epsilon,
                )
            trainer.update(
                train_s[ids], train_a[ids], train_y[ids], limits,
                jacobian_batch=jacobian_batch, jacobian_weight=weight,
            )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps({"config": cfg, "seed": 42}, indent=2))
    torch.save(
        {"config": cfg, "seed": 42, "dynamics": model.state_dict(),
         "dynamics_version": DYNAMICS_VERSION}, output / "checkpoint.pt",
    )
    result = {
        "jacobian_weight": weight, "steps": steps,
        "prediction_loss": "normalized_components_equal_weights",
        "jacobian_scale_m_s_per_rad": 0.05,
        "labels": label_totals, "labels_generated_this_run": label_info,
        "history": history,
        "validation_control_sensitivity_m_s_per_rad": control_sensitivity(
            model, val_s, val_a, limits, layout
        ),
    }
    (output / "finetune_metrics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_run")
    parser.add_argument("train_data")
    parser.add_argument("validation_data")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    print(json.dumps(run(
        args.base_run, args.train_data, args.validation_data,
        args.labels, args.output, args.weight, steps=args.steps,
    ), indent=2))
