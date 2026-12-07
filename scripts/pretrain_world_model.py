"""CPU-friendly WM-only pretraining from stable-stance physical trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from wuji_dwm.env import MODEL, STANCE, EnvConfig, WujiEnv
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.learners import WM_LOSS_SCALES, WorldModelTrainer
from wuji_dwm.models import DYNAMICS_VERSION, Dynamics, StateLayout


def load_experience(path, layout):
    with np.load(path) as data:
        meta = json.loads(str(data["metadata"]))
        mask = data["valid"].reshape(-1)
        return (
            meta,
            torch.from_numpy(data["state"].reshape(-1, layout.dim)[mask].copy()),
            torch.from_numpy(data["action"].reshape(-1, layout.joints)[mask].copy()),
            torch.from_numpy(data["next_state"].reshape(-1, layout.dim)[mask].copy()),
            torch.from_numpy(data["terminated"].reshape(-1)[mask].copy()),
        )


def pools(state, target, done, layout):
    before = (state[:, layout.contact] > 0.5) & (state[:, layout.tip_force] >= 0.15)
    after = (target[:, layout.contact] > 0.5) & (target[:, layout.tip_force] >= 0.15)
    liftoff = (before & ~after).any(-1)
    touchdown = (~before & after).any(-1)
    forbidden = (target[:, layout.palm_contact.start : layout.other_contact.stop] > 0.5).any(-1)
    masks = [
        ~done & ~forbidden & ~liftoff & ~touchdown,
        ~done & liftoff & ~touchdown,
        ~done & touchdown,
        ~done & forbidden & ~liftoff & ~touchdown,
        done,
    ]
    return [torch.nonzero(mask).flatten() for mask in masks]


def sample_stratified(groups, batch_size):
    fractions = (0.30, 0.25, 0.25, 0.10, 0.10)
    counts = [int(batch_size * fraction) for fraction in fractions]
    counts[0] += batch_size - sum(counts)
    draws = []
    for group, count in zip(groups, counts):
        if len(group) and count:
            draws.append(group[torch.randint(len(group), (count,))])
    missing = batch_size - sum(len(x) for x in draws)
    if missing:
        available = torch.cat([group for group in groups if len(group)])
        draws.append(available[torch.randint(len(available), (missing,))])
    return torch.cat(draws)


def velocity_metrics(model, state, action, target, limits, layout):
    with torch.no_grad():
        predictions = []
        for start in range(0, len(state), 256):
            end = start + 256
            predictions.append(model(state[start:end], action[start:end], limits)[
                ..., layout.qvel.start : layout.qvel.start + 3
            ])
        pred = torch.cat(predictions)
        now = state[..., layout.qvel.start : layout.qvel.start + 3]
        truth = target[..., layout.qvel.start : layout.qvel.start + 3]
        residual = pred - now
        physical_residual = truth - now
        pred_norm = torch.linalg.vector_norm(residual, dim=-1)
        true_norm = torch.linalg.vector_norm(physical_residual, dim=-1)
        meaningful = true_norm > 0.01
        cosine = (residual * physical_residual).sum(-1) / (
            pred_norm * true_norm
        ).clamp(min=1e-8)
        return {
            "base_velocity_error_m_s": float(torch.linalg.vector_norm(pred - truth, dim=-1).mean()),
            "predicted_residual_m_s": float(pred_norm.mean()),
            "physical_residual_m_s": float(true_norm.mean()),
            "residual_cosine_mean": float(cosine[meaningful].mean()) if meaningful.any() else 0.0,
            "residual_optimal_scale": float(
                (residual * physical_residual).sum() / residual.square().sum().clamp(min=1e-8)
            ),
        }


def control_sensitivity(model, state, action, limits, layout):
    sample = state[:16].detach().clone().requires_grad_()
    output = model(sample, action[:16], limits)[
        ..., layout.qvel.start : layout.qvel.start + 3
    ]
    squared = 0
    for component in range(3):
        gradient = torch.autograd.grad(output[:, component].sum(), sample, retain_graph=True)[0]
        squared = squared + gradient[:, layout.filtered].square().sum(-1)
    return float(squared.sqrt().mean())


def run(template_run, train_data, validation_data, output, steps=300, batch_size=256,
        geometry=False, seed=42, max_transitions=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    template = json.loads((Path(template_run) / "config.json").read_text())
    cfg = template["config"].copy()
    cfg["method"] = "wm"
    cfg["wm_geometry_features"] = geometry
    ec = EnvConfig(**cfg["env"])
    layout = StateLayout(delay_steps=ec.delay_steps)
    train_meta, train_s, train_a, train_y, train_done = load_experience(train_data, layout)
    if max_transitions is not None:
        if len(train_s) < max_transitions:
            raise ValueError(f"requested {max_transitions} transitions, found {len(train_s)}")
        train_s, train_a, train_y, train_done = (
            tensor[:max_transitions] for tensor in (train_s, train_a, train_y, train_done)
        )
    val_meta, val_s, val_a, val_y, _ = load_experience(validation_data, layout)
    if train_meta["kind"] != "training_correlated_actions":
        raise ValueError("training data must be generated with build-experience")
    if val_meta["kind"] != "held_out_correlated_actions":
        raise ValueError("validation data must be held out")
    if train_meta["env_sha256"] != val_meta["env_sha256"]:
        raise ValueError("training and validation environments differ")
    if train_meta.get("stance_sha256") != val_meta.get("stance_sha256"):
        raise ValueError("training and validation stances differ")
    if train_meta.get("mjcf_sha256") != val_meta.get("mjcf_sha256"):
        raise ValueError("training and validation MJCFs differ")
    if train_meta.get("mjcf_sha256") != hashlib.sha256(MODEL.read_bytes()).hexdigest():
        raise ValueError("experience data uses a different MJCF")
    if train_meta.get("dynamics_version") != DYNAMICS_VERSION:
        raise ValueError("experience data uses a different dynamics version")
    stance_hash = train_meta.get("stance_sha256")
    if stance_hash is not None and stance_hash != hashlib.sha256(STANCE.read_bytes()).hexdigest():
        raise ValueError("experience data uses a different nominal stance")
    train_seeds = set(range(train_meta["seed_start"], train_meta["seed_start"] + train_meta["episodes"]))
    val_seeds = set(range(val_meta["seed_start"], val_meta["seed_start"] + val_meta["episodes"]))
    if train_seeds & val_seeds:
        raise ValueError("training and validation seeds overlap")
    env = WujiEnv(ec)
    model = Dynamics(
        layout, DifferentiableFingertips(env.model, env.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt, ec.action_scale, ec.filter_hz,
        reward_version=ec.reward, control_offset=env.control_offset,
        geometry_features=geometry,
    )
    trainer = WorldModelTrainer(
        model, lr=2e-4, grad_clip=1.0,
        loss_weights={name: 1.0 for name in WM_LOSS_SCALES},
    )
    limits = torch.as_tensor(env.limits, dtype=torch.float32)
    groups = pools(train_s, train_y, train_done, layout)
    evaluation_ids = torch.randperm(
        len(train_s), generator=torch.Generator().manual_seed(777)
    )[: min(4096, len(train_s))]
    history = []
    for step in range(steps + 1):
        if step in {0, 50, 100, 200, steps}:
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
            trainer.update(train_s[ids], train_a[ids], train_y[ids], limits)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps({"config": cfg, "seed": seed}, indent=2))
    torch.save(
        {"config": cfg, "seed": seed, "dynamics": model.state_dict(),
         "dynamics_version": DYNAMICS_VERSION,
         "stance_sha256": hashlib.sha256(STANCE.read_bytes()).hexdigest(),
         "mjcf_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest()},
        output / "checkpoint.pt",
    )
    result = {
        "geometry_features": geometry,
        "train_transitions": len(train_s), "validation_transitions": len(val_s),
        "train_error_sample_size": len(evaluation_ids),
        "pool_counts": [len(group) for group in groups],
        "validation_persistence_base_velocity_m_s": float(torch.linalg.vector_norm(
            val_s[..., layout.qvel.start : layout.qvel.start + 3]
            - val_y[..., layout.qvel.start : layout.qvel.start + 3], dim=-1
        ).mean()),
        "history": history,
        "validation_control_sensitivity_m_s_per_rad": control_sensitivity(
            model, val_s, val_a, limits, layout
        ),
    }
    (output / "pretrain_metrics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("template_run")
    parser.add_argument("train_data")
    parser.add_argument("validation_data")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument("--max-transitions", type=int)
    args = parser.parse_args()
    print(json.dumps(run(
        args.template_run, args.train_data, args.validation_data, args.output,
        steps=args.steps, batch_size=args.batch_size, geometry=args.geometry,
        max_transitions=args.max_transitions,
    ), indent=2))
