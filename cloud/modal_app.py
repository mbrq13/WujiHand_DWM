"""Pinned Modal image and remote entrypoints. Training currently uses the CPU simulator."""

from pathlib import Path
import os
import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("wuji-hand-dwm")
volume = modal.Volume.from_name("wuji-dwm-results", create_if_missing=True)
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
    .env({"PYTHONPATH": "/app/src", "MUJOCO_GL": "egl"})
)


@app.function(image=image, timeout=180)
def _smoke(steps: int = 20):
    import numpy as np
    from wuji_dwm.env import WujiEnv

    env = WujiEnv()
    obs, state = env.reset()
    for _ in range(steps):
        obs, state, reward, done, trunc, _ = env.step(np.zeros(20))
        if not (np.isfinite(obs).all() and np.isfinite(state).all() and np.isfinite(reward)):
            raise FloatingPointError("invalid MuJoCo state")
        if done or trunc:
            env.reset()
    return {"steps": steps, "obs_dim": len(obs), "state_dim": len(state)}


@app.function(image=image, timeout=180)
def _validate():
    import json
    import subprocess

    import mjlab
    import mujoco
    import mujoco_warp

    del mjlab, mujoco_warp
    manifest = json.loads(Path("/app/dependencies.lock.json").read_text())["repositories"]
    for name, spec in manifest.items():
        actual = subprocess.check_output(
            ["git", "-C", f"/app/outputs/repositories/{name}", "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != spec["commit"]:
            raise RuntimeError(f"{name}: {actual} != {spec['commit']}")
    model = mujoco.MjModel.from_xml_path("/app/outputs/assets/wuji_right_locomotion.xml")
    return {
        "repositories": len(manifest),
        "mujoco": mujoco.__version__,
        "nq": model.nq,
        "nu": model.nu,
    }


@app.function(image=image, timeout=1800)
def _benchmark(num_envs: int = 2, steps: int = 100):
    import time
    import numpy as np
    from wuji_dwm.env import CpuVectorEnv, EnvConfig

    env = CpuVectorEnv(num_envs, EnvConfig())
    env.reset()
    actions = np.zeros((num_envs, 20))
    start = time.perf_counter()
    for _ in range(steps):
        env.step(actions)
    elapsed = time.perf_counter() - start
    return {
        "backend": "cpu_mujoco",
        "num_envs": num_envs,
        "transitions_per_second": num_envs * steps / elapsed,
        "seconds": elapsed,
    }


@app.function(image=image, timeout=1800, gpu="L4")
def _warp_benchmark(num_envs: int = 512, steps: int = 100):
    import time
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp

    wp.init()
    wp.set_device("cuda")
    model = mujoco.MjModel.from_xml_path("/app/outputs/assets/wuji_right_locomotion.xml")
    data = mujoco.MjData(model)
    wm = mjwarp.put_model(model)
    wd = mjwarp.put_data(model, data, nworld=num_envs, nconmax=128 * num_envs, njmax=512 * num_envs)
    mjwarp.step(wm, wd)
    wp.synchronize_device()
    start = time.perf_counter()
    for _ in range(steps):
        mjwarp.step(wm, wd)
    wp.synchronize_device()
    elapsed = time.perf_counter() - start
    return {
        "backend": "mujoco_warp",
        "worlds": num_envs,
        "physics_steps": steps,
        "physics_steps_per_second": num_envs * steps / elapsed,
        "seconds": elapsed,
    }


@app.function(image=image, timeout=10800, volumes={"/results": volume}, gpu="L4",
              secrets=wandb_secrets)
def _train(config: str, seed: int, resume: str | None):
    from wuji_dwm.runner import train

    run = train(
        config, seed, resume=resume, result_root="/results", checkpoint_callback=volume.commit
    )
    volume.commit()
    return run.name


@app.function(image=image, timeout=1800, volumes={"/results": volume})
def _evaluate(run_id: str):
    from wuji_dwm.cli import load_actor
    from wuji_dwm.runner import evaluate

    volume.reload()
    actor, cfg = load_actor(Path("/results") / run_id)
    return evaluate(actor, cfg, seeds=(1000, 1001, 1002))


@app.function(image=image, timeout=1800, volumes={"/results": volume})
def _video(run_id: str, frames: int = 150):
    from wuji_dwm.cli import load_actor, render_video

    volume.reload()
    actor, cfg = load_actor(Path("/results") / run_id)
    target = Path("/results") / run_id / "evaluation.mp4"
    render_video(actor, cfg, target, frames)
    volume.commit()
    return str(target)


@app.local_entrypoint()
def smoke_test(steps: int = 20):
    print(_smoke.remote(steps))


@app.local_entrypoint()
def validate_dependencies():
    print(_validate.remote())


@app.local_entrypoint()
def benchmark(num_envs: int = 2, steps: int = 100):
    print(_benchmark.remote(num_envs, steps))


@app.local_entrypoint()
def warp_benchmark(num_envs: int = 512, steps: int = 100, gpu: str = "L4"):
    if gpu not in {"L4", "A10", "L40S"}:
        raise ValueError("gpu must be L4, A10, or L40S")
    print(_warp_benchmark.with_options(gpu=gpu).remote(num_envs, steps))


@app.local_entrypoint()
def train(config: str = "smoke", seed: int = 42, resume: str | None = None, gpu: str = "L4"):
    if gpu not in {"L4", "A10", "L40S"}:
        raise ValueError("gpu must be L4, A10, or L40S")
    print(_train.with_options(gpu=gpu).remote(config, seed, resume))


@app.local_entrypoint()
def train_world_model(config: str = "world_model", seed: int = 42, gpu: str = "L4"):
    if gpu not in {"L4", "A10", "L40S"}:
        raise ValueError("gpu must be L4, A10, or L40S")
    print(_train.with_options(gpu=gpu).remote(config, seed, None))


@app.local_entrypoint()
def evaluate(run_id: str):
    print(_evaluate.remote(run_id))


@app.local_entrypoint()
def video(run_id: str, frames: int = 150):
    print(_video.remote(run_id, frames))
