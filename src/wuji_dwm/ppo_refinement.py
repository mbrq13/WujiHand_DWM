"""Actor-only transfer for a new PPO campaign with a different reward."""

import hashlib
import math
from pathlib import Path

import torch

from .env import EnvConfig

INTERFACE = (
    "control_dt",
    "physics_dt",
    "action_scale",
    "action_limit",
    "filter_hz",
    "delay_steps",
    "history",
)


def load_initial_actor(actor, cfg, fingerprints):
    setup = cfg["ppo_initialize"]
    path = Path(setup["checkpoint"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != setup["sha256"]:
            raise ValueError(f"PPO initialization checkpoint digest differs: {path}")
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=False)
    source = payload["config"]
    if source.get("method") != "ppo" or source.get("ppo_action_distribution") != "tanh_normal":
        raise ValueError("PPO refinement requires a tanh-normal PPO training or audit checkpoint")
    original, current = EnvConfig(**source["env"]), EnvConfig(**cfg["env"])
    for name in INTERFACE:
        if getattr(original, name) != getattr(current, name):
            raise ValueError(f"PPO initialization controller differs: {name}")
    for key in ("stance_sha256", "mjcf_sha256"):
        expected = setup[key]
        if (
            expected != fingerprints[key]
            or payload.get("artifact_hashes", {}).get(key, expected) != expected
        ):
            raise ValueError(f"PPO initialization asset differs: {key}")
    state = payload["actor"]
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("non-finite PPO actor state")
    if state["norm.count"].item() <= 0 or (state["norm.m2"] < 0).any():
        raise ValueError("invalid PPO observation normalizer")
    actor.load_state_dict(state, strict=True)
    return {
        **setup,
        "iteration": payload["iteration"],
        "source_seed": setup.get("source_seed", payload.get("seed")),
        "checkpoint_keys": sorted(payload),
        "transferred": ["actor", "observation_normalizer"],
        "critic": "fresh",
        "optimizer": "fresh",
    }


def refinement_config(
    cfg,
    checkpoint,
    digest,
    source_control_steps,
    hashes,
    *,
    log_std=-2.0,
    actor_lr=1e-6,
):
    if cfg["method"] != "ppo":
        raise ValueError("refinement configuration must use PPO")
    if source_control_steps < 0 or not -5 <= log_std <= 2:
        raise ValueError("invalid curriculum offset or PPO initial log standard deviation")
    if not math.isfinite(actor_lr) or actor_lr <= 0:
        raise ValueError("PPO refinement actor learning rate must be finite and positive")
    setup = dict(
        checkpoint=str(checkpoint),
        sha256=digest,
        log_std=log_std,
        control_steps=source_control_steps,
    )
    for key in ("stance_sha256", "mjcf_sha256"):
        setup[key] = hashes[key]
    return cfg | {
        "ppo_initialize": setup,
        "ppo_lr": actor_lr,
        "ppo_lr_min": actor_lr / 10,
        "ppo_lr_max": actor_lr * 3,
        "ppo_critic_lr": cfg.get("ppo_critic_lr", cfg.get("ppo_lr", 1e-3)),
    }
