"""Two Modal functions: check the environment and train on one H100 GPU."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("wuji-hand-dwm")
volume = modal.Volume.from_name(
    "dwm-emb1-evaluation",
    create_if_missing=True,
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
    import subprocess

    import mjlab
    import mujoco
    import mujoco_warp
    import numpy as np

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


@app.function(
    image=image, timeout=2100, volumes={"/results": volume}, gpu="H100",
    max_containers=1, secrets=wandb_secrets
)
def train(config: str = "forward_dwm_probe", seed: int = 42, resume: str | None = None):
    from wuji_dwm.runner import train as run_training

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
