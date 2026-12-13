"""Run one controlled 100-proposal CPU experiment from the campaign artifacts."""

import argparse
import json
from pathlib import Path

import torch

from wuji_dwm.runner import train

ABLATIONS = {
    "baseline": {},
    "horizon16": {"horizon": 16},
    "bootstrap0": {"actor_bootstrap_weight": 0.0},
    "policy_motor": {"motor_center_on_policy": True},
    "wm_once": {"wm_batches": 1},
    "stratified_replay": {"wm_stratified_replay": True},
    "small_step": {"actor_lr": 2e-6},
    "ppo": {
        "method": "ppo",
        "pretrained_actor": None,
        "pretrained_world_model": None,
        "motor_exploration": False,
        "warmup_steps": 0,
        "freeze_actor_normalizer": False,
    },
}
REWARD_ABLATIONS = {
    "footprint60": {"footprint_weight": -60.0},
    "direction0": {"direction_weight": 0.0},
    "extra0": {"extra_regularization_scale": 0.0},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=sorted(ABLATIONS.keys() | REWARD_ABLATIONS.keys()))
    parser.add_argument("seed", type=int)
    parser.add_argument("--campaign", type=Path, default=Path("outputs/runs/wuji-compiled-v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/paper_audit/cpu_trials"))
    parser.add_argument("--audit-actor-gradients", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)

    root = args.campaign.resolve()
    source = json.loads((root / "config.json").read_text())["config"]
    keys = (
        "actor_hidden",
        "critic_hidden",
        "model_hidden",
        "wm_geometry_features",
        "wm_loss_weights",
        "gamma",
        "lam",
        "grad_clip",
        "env",
    )
    cfg = {key: source[key] for key in keys}
    cfg.update(
        method="dwm",
        num_envs=8,
        sim_backend="cpu",
        learner_device="cpu",
        pretrained_actor=str(root / "checkpoints/cpu_best_checkpoint.pt"),
        pretrained_world_model=str(root / "checkpoints/initial_checkpoint.pt"),
        horizon=8,
        wm_horizon=4,
        wm_batches=2,
        wm_batch_size=32,
        actor_batch_size=8,
        warmup_steps=32,
        rollout_steps=4,
        replay_capacity=128,
        max_physical_steps=3200,
        max_iterations=100,
        evaluation_interval=25,
        checkpoint_interval=100,
        actor_lr=2e-5,
        exploration_std=0.12,
        exploration_rho=0.94,
        motor_exploration=True,
        motor_policy_fraction=0.25,
        freeze_actor_normalizer=True,
        normalizer_freeze_steps=1024,
        audit_actor_gradients=args.audit_actor_gradients,
    )
    cfg["env"].update(REWARD_ABLATIONS.get(args.variant, {}))
    cfg.update(ABLATIONS.get(args.variant, {}))
    name = f"{args.variant}-{args.seed}"
    if (args.output / name).exists():
        raise FileExistsError(args.output / name)
    print(train(cfg, args.seed, result_root=args.output, run_name=name), flush=True)


if __name__ == "__main__":
    main()
