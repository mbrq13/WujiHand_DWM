"""Preflight and bounded H100 training with artifacts on the existing volume."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("wuji-hand-dwm")
volume = modal.Volume.from_name(
    "dwm-emb1-evaluation",
    create_if_missing=False,
)
wandb_secret_name = os.environ.get("WUJI_WANDB_SECRET")
wandb_secrets = [modal.Secret.from_name(wandb_secret_name)] if wandb_secret_name else []

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "libgl1", "libegl1", "libosmesa6", "ffmpeg")
    .run_commands("pip install uv==0.8.22")
    .workdir("/app")
    .add_local_file(str(ROOT / "pyproject.toml"), "/app/pyproject.toml", copy=True)
    .add_local_file(str(ROOT / "uv.lock"), "/app/uv.lock", copy=True)
    .add_local_file(str(ROOT / "dependencies.lock.json"), "/app/dependencies.lock.json", copy=True)
    .add_local_dir(str(ROOT / "scripts"), "/app/scripts", copy=True)
    .run_commands("python scripts/download_dependencies.py")
    .add_local_dir(str(ROOT / "src"), "/app/src", copy=True)
    .add_local_dir(str(ROOT / "configs"), "/app/configs", copy=True)
    .run_commands(
        "uv sync --frozen --extra gpu --extra viz --extra cloud --no-dev",
        "uv run --no-sync python scripts/prepare_assets.py",
    )
    .env(
        {
            "PYTHONPATH": "/app/src:/app/outputs/repositories/mjlab_research/src:/app/.venv/lib/python3.13/site-packages",
            "MUJOCO_GL": "egl",
        }
    )
)


@app.function(image=image, timeout=180)
def check(steps: int = 20):
    import json
    import hashlib
    import subprocess

    import mjlab
    import mujoco
    import mujoco_warp
    import numpy as np

    from wuji_dwm.env import EnvConfig
    from wuji_dwm.env import WujiEnv

    del mjlab, mujoco_warp
    manifest = json.loads(Path("/app/dependencies.lock.json").read_text())["repositories"]
    for name, spec in manifest.items():
        actual = subprocess.check_output(
            ["git", "-C", f"/app/outputs/repositories/{name}", "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != spec["commit"]:
            raise RuntimeError(f"{name}: {actual} != {spec['commit']}")

    model = mujoco.MjModel.from_xml_path("/app/outputs/assets/wuji_right_locomotion.xml")
    env = WujiEnv()
    obs, state = env.reset()
    for _ in range(steps):
        obs, state, reward, done, trunc, _ = env.step(np.zeros(20))
        if not (np.isfinite(obs).all() and np.isfinite(state).all() and np.isfinite(reward)):
            raise FloatingPointError("invalid MuJoCo state")
        if done or trunc:
            obs, state = env.reset()
    return {
        "repositories": len(manifest),
        "mujoco": mujoco.__version__,
        "nq": model.nq,
        "nu": model.nu,
        "steps": steps,
        "obs_dim": len(obs),
        "state_dim": len(state),
    }


@app.function(image=image, timeout=600, volumes={"/results": volume}, gpu="H100")
def preflight(config: str = "forward_dmo_h100_30min"):
    """Validate CUDA Warp and replay restoration without optimizer steps."""
    import hashlib
    import torch

    from wuji_dwm.env import EnvConfig
    from wuji_dwm.kinematics import DifferentiableFingertips
    from wuji_dwm.mjlab_env import MjlabVectorEnv
    from wuji_dwm.models import Actor, Critic, Dynamics, StateLayout
    from wuji_dwm.reward import reward
    from wuji_dwm.runner import load_config

    cfg = load_config(config)
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("H100 CUDA unavailable")
    for key in ("pretrained_world_model", "jacobian_experience", "jacobian_labels"):
        path = Path(cfg[key])
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != cfg["artifact_sha256"][key]:
            raise RuntimeError(f"artifact hash mismatch: {path}")
    env = MjlabVectorEnv(2, EnvConfig(**cfg["env"]), device="cuda:0")
    obs, state = env._outputs(tensor=True)
    warmstart, steps = env.sim.data.qacc_warmstart.clone(), env.steps.clone()
    action = torch.zeros((2, 20), device="cuda:0")
    first = env.step(action, tensor=True)
    env.restore_states(state, obs, warmstart, steps)
    second = env.step(action, tensor=True)
    if first[1].device.type != "cuda" or not torch.isfinite(first[1]).all():
        raise RuntimeError("Warp physical states are not finite CUDA tensors")
    if not torch.allclose(first[1], second[1], atol=1e-5, rtol=1e-5):
        raise RuntimeError("GPU replay restoration is not deterministic")
    layout = StateLayout(delay_steps=env.cfg.delay_steps)
    actor = Actor(env.obs_dim, tuple(cfg["actor_hidden"])).cuda()
    critic = Critic(env.state_dim, tuple(cfg["critic_hidden"])).cuda()
    dynamics = Dynamics(
        layout, DifferentiableFingertips(env.reference.model, env.reference.tip_sites),
        tuple(cfg["model_hidden"]), reward_version=env.cfg.reward,
        control_offset=env.reference.control_offset,
        geometry_features=cfg["wm_geometry_features"],
    ).cuda()
    pretrained = torch.load(cfg["pretrained_world_model"], map_location="cpu", weights_only=False)
    dynamics.load_state_dict(pretrained["dynamics"])
    env.restore_states(state, obs, warmstart, steps)
    action = actor(obs)
    _, physical_next, _, _, _, _ = env.step(action.detach(), tensor=True)
    predicted = dynamics(state, action, env.limits)
    swapped = physical_next.detach() + predicted - predicted.detach()
    surrogate, _ = reward(
        state, swapped, action, layout,
        torch.as_tensor(env.reference.nominal_tips, dtype=torch.float32, device="cuda:0"),
        env.cfg.task, env.cfg.reward, env.limits, env.reference.nominal_height,
        env.control_offset, lift_weight=env.cfg.lift_weight,
        progress_weight=env.cfg.progress_weight, yaw_weight=env.cfg.yaw_weight,
        effort_gain=torch.as_tensor(env.reference.base_gain, dtype=torch.float32, device="cuda:0"),
        effort_limit=torch.as_tensor(env.reference.model.actuator_forcerange.copy(), dtype=torch.float32, device="cuda:0"),
    )
    actor_grads = torch.autograd.grad(surrogate.mean() + 0.01 * critic(swapped).mean(),
                                      actor.parameters(), retain_graph=True)
    wm_loss = (predicted[:, layout.qvel] - physical_next[:, layout.qvel]).square().mean()
    wm_grads = torch.autograd.grad(wm_loss, dynamics.net.parameters())
    critic_grads = torch.autograd.grad(critic(state).square().mean(), critic.parameters())
    for name, grads in (("actor", actor_grads), ("world_model", wm_grads), ("critic", critic_grads)):
        if not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"non-finite {name} CUDA gradient")
    result = {"gpu": torch.cuda.get_device_name(0), "state_dim": state.shape[1],
              "restore_max_error": float((first[1] - second[1]).abs().max()),
              "actor_grad_norm": float(torch.linalg.vector_norm(torch.stack([g.norm() for g in actor_grads]))),
              "wm_grad_norm": float(torch.linalg.vector_norm(torch.stack([g.norm() for g in wm_grads]))),
              "critic_grad_norm": float(torch.linalg.vector_norm(torch.stack([g.norm() for g in critic_grads])))}
    print(result)
    return result
def validate_artifacts(cfg):
    import hashlib

    volume.reload()

    root = Path("/results/artifacts").resolve()

    print(f"Volume contents: {list(Path('/results').iterdir())}")

    for key, expected in cfg["artifact_sha256"].items():
        path = Path(cfg[key])

        print(f"Checking: {path}", flush=True)
        print(f"Resolved: {path.resolve()}", flush=True)

        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path}")

        if not path.resolve().is_relative_to(root):
            raise RuntimeError(f"Invalid artifact path: {path}")

        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()

        if actual != expected:
            raise RuntimeError(f"Hash mismatch: {key}")

        print(f"{key}: OK", flush=True)

    return True
@app.function(
    image=image,
    timeout=120,
    volumes={"/results": volume},
)
def check_artifacts(config: str = "forward_dmo_h100_30min"):
    from wuji_dwm.runner import load_config

    cfg = load_config(config)
    return validate_artifacts(cfg)
@app.function(
    image=image, timeout=2100, volumes={"/results": volume}, gpu="H100",
    max_containers=1, secrets=wandb_secrets
)
def train(config: str = "forward_dwm_probe", seed: int = 42, resume: str | None = None):
    import hashlib
    import json
    import torch
    import numpy as np
    from wuji_dwm.env import EnvConfig
    from wuji_dwm.models import DYNAMICS_VERSION
    from wuji_dwm.runner import artifact_hashes, load_config
    from wuji_dwm.runner import train as run_training

    cfg = load_config(config)
    if cfg.get("method") == "dmo":
        if cfg.get("sim_backend") != "mjlab_warp" or cfg.get("sim_device") != "cuda:0" or cfg.get("learner_device") != "cuda:0":
            raise RuntimeError("H100 DMO requires Warp and matching CUDA devices")
        if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("CUDA H100 is unavailable; refusing CPU fallback")
        if cfg.get("max_runtime_seconds", 0) > 1650:
            raise RuntimeError("training runtime exceeds the 1650-second budget")
        hashes = artifact_hashes(cfg)
        validate_artifacts(cfg)
        pretrained = torch.load(cfg["pretrained_world_model"], map_location="cpu", weights_only=False)
        if (pretrained.get("dynamics_version"), pretrained.get("stance_sha256"), pretrained.get("mjcf_sha256")) != (
            DYNAMICS_VERSION, hashes["stance_sha256"], hashes["mjcf_sha256"]
        ):
            raise RuntimeError("pretrained world model is incompatible with this code or physical assets")
        source_cfg = pretrained.get("config", {})
        source_env, train_env = EnvConfig(**source_cfg.get("env", {})), EnvConfig(**cfg["env"])
        for field in ("physics_dt", "control_dt", "action_scale", "action_limit", "filter_hz", "delay_steps", "history", "reward", "domain_randomization"):
            if getattr(source_env, field) != getattr(train_env, field):
                raise RuntimeError(f"pretrained physical/control setting differs: {field}")
        for field in ("model_hidden", "wm_geometry_features"):
            if source_cfg.get(field) != cfg.get(field):
                raise RuntimeError(f"pretrained world-model architecture differs: {field}")
        for name, value in pretrained["dynamics"].items():
            if "norm." in name and not torch.isfinite(value).all():
                raise RuntimeError(f"non-finite pretrained normalizer: {name}")
        with np.load(cfg["jacobian_experience"]) as experience:
            metadata = json.loads(str(experience["metadata"]))
            valid_count = int(experience["valid"].sum())
        if (metadata.get("stance_sha256"), metadata.get("mjcf_sha256"), metadata.get("dynamics_version")) != (
            hashes["stance_sha256"], hashes["mjcf_sha256"], DYNAMICS_VERSION
        ):
            raise RuntimeError("Jacobian experience is incompatible with this code or physical assets")
        with np.load(cfg["jacobian_labels"]) as labels:
            label_metadata = json.loads(str(labels["metadata"]))
        if label_metadata.get("source_count") != valid_count:
            raise RuntimeError("Jacobian labels do not match the uploaded experience")
    run = run_training(
        config,
        seed,
        resume=resume,
        result_root="/results",
        checkpoint_callback=volume.commit,
        backend_override="mjlab_warp",
    )
    volume.commit()
    return run.name
