"""Local one-step memorization check against a fixed held-out simulator set.

Example: .venv/bin/python scripts/overfit_world_model.py RUN_DIR DATASET
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.learners import WorldModelTrainer
from wuji_dwm.models import Dynamics, StateLayout


def velocity_error(pred, target, layout):
    return float(torch.linalg.vector_norm(
        pred[..., layout.qvel.start : layout.qvel.start + 3]
        - target[..., layout.qvel.start : layout.qvel.start + 3], dim=-1
    ).mean())


def run(run_dir, dataset, steps=300, seed=42, batch_size=64, normalized=False):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(seed)
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    ec = EnvConfig(**ck["config"]["env"])
    env = WujiEnv(ec)
    layout = StateLayout(delay_steps=ec.delay_steps)
    storage = ck["replay_storage"]
    n, capacity = int(ck["replay_count"]), storage["state"].shape[1]
    start = int(ck["replay_step"]) if n == capacity else 0
    slots = (start + torch.arange(n)) % capacity
    state = storage["state"][:, slots].reshape(-1, layout.dim)
    target = storage["next_state"][:, slots].reshape(-1, layout.dim)
    action = storage["action"][:, slots].reshape(-1, 20)
    done = (storage["terminated"] | storage["truncated"])[:, slots]
    alignment = (storage["next_state"][:, slots][:, :-1]
                 - storage["state"][:, slots][:, 1:]).abs().amax(-1)
    aligned = alignment[~done[:, :-1]]
    before = state[:, layout.contact] > 0.5
    after = target[:, layout.contact] > 0.5
    liftoff = (before & ~after).any(-1)
    touchdown = (~before & after).any(-1)
    forbidden = (target[:, layout.palm_contact.start : layout.other_contact.stop] > 0.5).any(-1)
    groups = [liftoff, touchdown, forbidden, ~(liftoff | touchdown | forbidden)]
    generator = torch.Generator().manual_seed(seed)
    count_each = batch_size // len(groups)
    ids = []
    for mask in groups:
        options = torch.nonzero(mask).flatten()
        if len(options) < count_each:
            raise ValueError("insufficient replay samples in a requested contact stratum")
        ids.append(options[torch.randperm(len(options), generator=generator)[:count_each]])
    ids = torch.cat(ids)
    train_s, train_a, train_y = state[ids], action[ids], target[ids]
    with np.load(dataset) as data:
        meta = json.loads(str(data["metadata"]))
        if meta["env_sha256"] != __import__("hashlib").sha256(
            json.dumps(ck["config"]["env"], sort_keys=True).encode()
        ).hexdigest():
            raise ValueError("held-out environment differs from checkpoint")
        mask = data["valid"].reshape(-1)
        val_s = torch.from_numpy(data["state"].reshape(-1, layout.dim)[mask].copy())
        val_a = torch.from_numpy(data["action"].reshape(-1, 20)[mask].copy())
        val_y = torch.from_numpy(data["next_state"].reshape(-1, layout.dim)[mask].copy())
    model = Dynamics(
        layout, DifferentiableFingertips(env.model, env.tip_sites),
        tuple(ck["config"].get("model_hidden", [512, 512, 256])),
        ec.control_dt, ec.action_scale, ec.filter_hz,
        reward_version=ec.reward, control_offset=env.control_offset,
        geometry_features=ck["config"].get("wm_geometry_features", False),
    )
    limits = torch.as_tensor(env.limits, dtype=torch.float32)
    weights = dict.fromkeys((
        "root_position", "root_orientation", "joint_position", "base_linear_velocity",
        "base_angular_velocity", "joint_velocity", "tip_position", "tip_contact",
        "forbidden_contact",
    ), 1.0) if normalized else None
    trainer = WorldModelTrainer(model, lr=1e-3, grad_clip=10.0, loss_weights=weights)
    history = []
    for step in range(steps + 1):
        if step in {0, 25, 50, 100, 200, steps}:
            model.eval()
            with torch.no_grad():
                train_pred = model(train_s, train_a, limits)
                val_pred = model(val_s, val_a, limits)
                history.append({
                    "step": step,
                    "train_base_linear_velocity_m_s": velocity_error(train_pred, train_y, layout),
                    "validation_base_linear_velocity_m_s": velocity_error(val_pred, val_y, layout),
                })
        if step < steps:
            trainer.update(train_s, train_a, train_y, limits)
    return {
        "train_samples": len(ids), "validation_samples": len(val_s),
        "normalized_loss": normalized,
        "replay_aligned_pairs": len(aligned),
        "replay_alignment_max_abs_error": float(aligned.max()),
        "train_persistence_base_linear_velocity_m_s": velocity_error(train_s, train_y, layout),
        "validation_persistence_base_linear_velocity_m_s": velocity_error(val_s, val_y, layout),
        "history": history,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("dataset")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--normalized", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run(args.run_dir, args.dataset, steps=args.steps, normalized=args.normalized)
    payload = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n")
    print(payload)
