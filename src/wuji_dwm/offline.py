"""Controlled multi-step finetuning of the existing single residual world model."""

import json
from pathlib import Path

import torch

from .env import EnvConfig, WujiEnv
from .experience import HistoricalReplay, atomic_json, sha256
from .kinematics import DifferentiableFingertips
from .learners import WM_LOSS_SCALES, WorldModelTrainer
from .models import Dynamics, StateLayout


@torch.no_grad()
def measure_rollouts(model, samples, limits):
    """Compare fixed physical windows against a constant-velocity prediction."""
    layout = model.layout
    report = {}
    for horizon, sample in samples.items():
        first = sample["state"][:, 0]
        state = first
        for action in sample["action"].unbind(dim=1):
            state = model(state, action, limits)
        target = sample["next_state"][:, -1]
        vel = slice(layout.qvel.start, layout.qvel.start + 3)
        velocity_error = (state[:, vel] - target[:, vel]).norm(dim=-1)
        persistence = (first[:, vel] - target[:, vel]).norm(dim=-1)
        contact_changes = (sample["state"][..., layout.contact] != sample["next_state"][..., layout.contact])
        contact_switch = contact_changes.flatten(1).any(dim=-1)
        dot = (state[:, 3:7] * target[:, 3:7]).sum(-1).abs().clamp(0, 1)
        switch_count = int(contact_switch.sum())
        report[str(horizon)] = dict(
            count=len(first),
            root_position_m=float((state[:, :3] - target[:, :3]).norm(dim=-1).mean()),
            base_velocity_m_s=float(velocity_error.mean()),
            orientation_rad=float((2 * torch.acos(dot)).mean()),
            force_rmse_n=float((state[:, layout.tip_force] - target[:, layout.tip_force]).square().mean().sqrt()),
            contact_brier=float((state[:, layout.contact] - target[:, layout.contact]).square().mean()),
            persistence_base_velocity_m_s=float(persistence.mean()),
            contact_switch_windows=switch_count,
            contact_switch_velocity_error_m_s=float(velocity_error[contact_switch].mean())
            if switch_count else None,
            contact_switch_persistence_m_s=float(persistence[contact_switch].mean())
            if switch_count else None,
        )
    return report


def finetune(checkpoint, dataset, output, updates=300, horizon=4, batch_size=128, lr=5e-5, seed=42):
    torch.manual_seed(seed)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    ec = EnvConfig(**cfg["env"])
    env = WujiEnv(ec)
    layout = StateLayout(delay_steps=ec.delay_steps)
    meta = json.loads((Path(dataset) / "manifest.json").read_text())["metadata"]
    for field in (
        "physics_dt",
        "control_dt",
        "delay_steps",
        "history",
        "filter_hz",
        "action_scale",
        "action_limit",
        "reward",
        "domain_randomization",
    ):
        if getattr(ec, field) != getattr(EnvConfig(**meta["config"]["env"]), field):
            raise ValueError(f"finetuning controller mismatch: {field}")
    expected = {key: payload[key] for key in ("stance_sha256", "mjcf_sha256", "dynamics_version")}
    source = HistoricalReplay(dataset, horizon, split=0, seed=seed, expected=expected)
    validation = {
        h: HistoricalReplay(dataset, h, split=1, seed=1729, expected=expected).sample(128)
        for h in (1, 4, 8, 16)
    }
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
    trainer = WorldModelTrainer(model, lr=lr, loss_weights={key: 1.0 for key in WM_LOSS_SCALES})
    limits = torch.tensor(env.limits, dtype=torch.float32)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    history = []

    def measure():
        model.eval()
        return measure_rollouts(model, validation, limits)

    counts_before = {
        key: float(value) for key, value in model.state_dict().items() if key.endswith(".count")
    }
    for step in range(updates + 1):
        if step % 50 == 0 or step == updates:
            history.append(dict(update=step, validation=measure()))
            atomic_json(
                output / "metrics.json",
                dict(
                    history=history,
                    updates=updates,
                    horizon=horizon,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed,
                    source_checkpoint_sha256=sha256(checkpoint),
                    dataset_manifest_sha256=sha256(Path(dataset) / "manifest.json"),
                    normalizer_counts_before=counts_before,
                    physical_training_interactions=0,
                    offline_supervised_transitions=step * batch_size * horizon,
                    limitation="motor-only finetuning; this branch has no forbidden contacts or fall examples",
                ),
            )
        if step < updates:
            batch = source.sample(batch_size)
            trainer.update(batch["state"], batch["action"], batch["next_state"], limits)
    payload["dynamics"] = model.state_dict()
    payload["offline_training"] = dict(
        dataset_manifest_sha256=sha256(Path(dataset) / "manifest.json"),
        updates=updates,
        horizon=horizon,
        source_checkpoint_sha256=sha256(checkpoint),
    )
    torch.save(payload, output / "checkpoint.pt")
    atomic_json(output / "config.json", dict(config=cfg, seed=seed))
    return history
