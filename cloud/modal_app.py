"""Diagnostics and resumable H100 training on the existing app and volume."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
# Record both the base commit and a source digest (dirty experiments included).
import hashlib
import subprocess

CODE_COMMIT = os.environ.get("WUJI_CODE_COMMIT") or (
    subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if (ROOT / ".git").exists()
    else "unknown"
)
SOURCE_SHA256 = (
    os.environ.get("WUJI_SOURCE_SHA256")
    or hashlib.sha256(
        b"".join(
            p.relative_to(ROOT).as_posix().encode() + p.read_bytes()
            for folder in ("src", "scripts", "cloud", "configs")
            for p in sorted((ROOT / folder).rglob("*"))
            if p.is_file() and p.suffix in {".py", ".yaml", ".json"}
        )
    ).hexdigest()
)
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
    .add_local_dir(
        str(ROOT / "scripts"), "/app/scripts", copy=True, ignore=["**/__pycache__/**", "**/*.pyc"]
    )
    .run_commands("python scripts/download_dependencies.py")
    .run_commands(
        "uv sync --frozen --extra gpu --extra viz --extra cloud --no-dev --no-install-project"
    )
    .add_local_dir(
        str(ROOT / "src"), "/app/src", copy=True, ignore=["**/__pycache__/**", "**/*.pyc"]
    )
    .add_local_dir(str(ROOT / "configs"), "/app/configs", copy=True)
    .run_commands(
        "uv sync --frozen --extra gpu --extra viz --extra cloud --no-dev",
        "uv run --no-sync python scripts/prepare_assets.py",
    )
    .env(
        {
            "PYTHONPATH": "/app/src:/app/outputs/repositories/mjlab_research/src:/app/.venv/lib/python3.13/site-packages",
            "MUJOCO_GL": "egl",
            "WUJI_CODE_COMMIT": CODE_COMMIT,
            "WUJI_SOURCE_SHA256": SOURCE_SHA256,
        }
    )
)


@app.function(image=image, timeout=600, volumes={"/results": volume})
def check(
    steps: int = 20, evaluation_run: str | None = None, checkpoint: str = "best_checkpoint.pt",
    audit: bool = False,
):
    import json
    import subprocess

    if evaluation_run is not None:
        import re

        import torch

        from wuji_dwm.cli import load_actor
        from wuji_dwm.experience import atomic_json
        from wuji_dwm.runner import evaluate, physical_selection_score

        volume.reload()
        root = Path("/results")
        run = root / evaluation_run
        known = {"best_checkpoint.pt", "final_checkpoint.pt", "checkpoint.pt", "cpu_best_checkpoint.pt", "cpu_best_quality_checkpoint.pt"}
        valid = bool(re.fullmatch(r"audits/iteration-\d+-[0-9a-f]{8}\.pt", checkpoint)) if audit else checkpoint in known
        if not run.resolve().is_relative_to(root.resolve()) or not valid:
            raise ValueError("invalid checkpoint location")
        torch.set_num_threads(2)
        actor, cfg = load_actor(run, checkpoint)
        cfg["env"].update(task="forward", command=[0.05, 0.0, 0.0], episode_seconds=20.0)
        if cfg.get("fixed_forward_evaluation"):
            cfg["env"]["domain_randomization"] = False
        quality_key = None
        seeds = (31000, 31001, 31002)
        if cfg.get("ppo_locomotion_quality"):
            from wuji_dwm.locomotion_quality import evaluate_checkpoint_config, quality_selection_key, rollout_cpu

            payload = torch.load(run / checkpoint, map_location="cpu", weights_only=False, mmap=True)
            cfg = evaluate_checkpoint_config(cfg, payload)
            del payload
            result = [rollout_cpu(actor, cfg, seed)[0] for seed in seeds]
            quality_key = quality_selection_key(result)
        else:
            result = evaluate(actor, cfg, seeds=seeds, varied=False, detailed=True)
        if audit:
            audit_result = dict(
                checkpoint=checkpoint, episodes=result, score=physical_selection_score(result),
                quality_selection_key=quality_key,
                passed=all(row["completed_episode"] and not row["fell"]
                           and not row["forbidden_contact_steps"] for row in result),
            )
            atomic_json(run / Path(checkpoint).with_suffix(".json"), audit_result)
            volume.commit()
            return audit_result
        export = run / (checkpoint.removesuffix(".pt") + "_actor.pt")
        torch.save(
            dict(
                actor=actor.state_dict(),
                config=cfg["env"],
                actor_hidden=cfg.get("actor_hidden", [512, 256, 128]),
                squash_limit=actor.squash_limit,
            ),
            export,
        )
        volume.commit()
        return dict(
            checkpoint=checkpoint,
            run=evaluation_run,
            episodes=result,
            evaluation_physical_interactions=sum(x["physical_steps"] for x in result),
            actor_export=str(export),
        )

    import mjlab
    import mujoco
    import mujoco_warp
    import numpy as np

    from wuji_dwm.env import WujiEnv

    del mjlab, mujoco_warp
    manifest = json.loads(Path("/app/dependencies.lock.json").read_text())["repositories"]
    for name, spec in manifest.items():
        if spec.get("research_only", False):
            continue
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
        "repositories": sum(not s.get("research_only", False) for s in manifest.values()),
        "source_sha256": os.environ.get("WUJI_SOURCE_SHA256"),
        "mujoco": mujoco.__version__,
        "nq": model.nq,
        "nu": model.nu,
        "steps": steps,
        "obs_dim": len(obs),
        "state_dim": len(state),
    }


@app.function(image=image, timeout=3600, volumes={"/results": volume}, gpu="H100!", max_containers=1)
def preflight(config: str = "forward_dmo_h100_30min", mode: str = "checks"):
    """Validate CUDA Warp and replay restoration without optimizer steps."""
    import hashlib
    import subprocess

    import torch

    from wuji_dwm.env import EnvConfig
    from wuji_dwm.kinematics import DifferentiableFingertips
    from wuji_dwm.mjlab_env import MjlabVectorEnv
    from wuji_dwm.models import Actor, Critic, Dynamics, StateLayout
    from wuji_dwm.reward import reward
    from wuji_dwm.runner import load_config

    volume.reload()
    cfg = load_config(config)
    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
        device = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        raise RuntimeError(f"H100 CUDA unavailable, nvidia-smi returned {device.stdout.strip()}")
    if mode == "crawl_smoke":
        import json
        import tempfile
        from wuji_dwm.runner import train

        if config != "crawl_base":
            raise ValueError("smoke requires crawl_base")
        with tempfile.TemporaryDirectory() as directory:
            run = train(cfg, result_root=directory, profile_iterations=1)
            stats = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
            probe = MjlabVectorEnv(
                8, EnvConfig(**load_config("crawl_adapt")["env"]), device="cuda:0"
            )
            probe.reset_done(torch.arange(8, device="cuda:0") % 2 == 0, tensor=True)
            obs, state, reward, *_ = probe.step(torch.zeros(8, 20, device="cuda:0"), tensor=True)
            assert torch.isfinite(torch.cat((obs, state, reward[:, None]), dim=1)).all()
            result = {
                k: stats[k] for k in ("physical_steps", "ppo_loss", "ppo_kl", "ppo_optimizer_steps")
            }
            print(result, flush=True)
            return result
    if mode == "h100_scaling" or mode.startswith("h100_scaling:"):
        from datetime import datetime, timezone

        from wuji_dwm.h100_benchmark import sweep

        group = mode.partition(":")[2] or "all"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return sweep(cfg, f"/results/research/h100_scaling_{group}_{stamp}", volume.commit, group=group)
    if mode == "h100_probe":
        from wuji_dwm.cli import load_actor
        from wuji_dwm.experience import atomic_json
        from wuji_dwm.runner import evaluate
        from wuji_dwm.warp_probe import WarpProgressProbe

        import time

        source = Path(cfg["resume_phase"]["run"])
        baseline, _ = load_actor(source, "initial_checkpoint.pt")
        candidate, _ = load_actor(source, "final_checkpoint.pt")
        scales = (0., .25, .5, 1.)
        result = dict(gpu=torch.cuda.get_device_name(), source=str(source), timings={})
        actor = candidate.cuda().eval()
        before = {name: value.cuda() for name, value in baseline.state_dict().items()}
        after = actor.state_dict()
        for graph in (False, True):
            probe = WarpProgressProbe(actor, EnvConfig(**cfg["env"]), actor.norm.mean.device,
                                      scales=scales, graph=graph)
            durations = []
            for _ in range(3):
                t0 = time.perf_counter()
                trials = probe.compare(before, after)
                durations.append(time.perf_counter() - t0)
            result["timings"]["graph" if graph else "eager"] = dict(seconds=durations, trials=trials)
            del probe
        if cfg.get("policy_probe_steps"):
            for combined in (False, True):
                short = WarpProgressProbe(
                    actor, EnvConfig(**cfg["env"]), actor.norm.mean.device, scales=scales, graph=True,
                    steps=cfg["policy_probe_steps"], anchor_steps=cfg["policy_probe_anchors"], combined=combined,
                )
                durations = []
                for _ in range(4):
                    t0 = time.perf_counter()
                    trials = short.compare(before, after)
                    durations.append(time.perf_counter() - t0)
                name = "anchored_combined" if combined else "anchored"
                result["timings"][name] = dict(seconds=durations, trials=trials,
                                               steps=short.steps, anchors=short.anchor_steps)
                del short
        cpu = []
        torch.set_num_threads(2)
        for scale in scales:
            baseline.load_state_dict({name: torch.lerp(before[name], param, scale).cpu()
                                      for name, param in after.items()})
            t0 = time.perf_counter()
            metrics = evaluate(baseline, cfg, seeds=(33000,))[0]
            cpu.append(dict(scale=scale, seconds=time.perf_counter() - t0, **metrics))
        result["cpu"] = cpu
        target = Path("/results/research") / f"h100_probe_{os.environ['WUJI_SOURCE_SHA256'][:12]}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(target, result)
        volume.commit()
        return result
    if mode == "benchmark":
        from wuji_dwm.research import benchmark

        result = benchmark(
            cfg, "/results/research/benchmark_" + os.environ["WUJI_SOURCE_SHA256"][:12]
        )
        volume.commit()
        return result
    if mode == "benchmark_kinematics":
        from wuji_dwm.research import benchmark_kinematics

        result = benchmark_kinematics(cfg)
        path = (
            Path("/results/research") / f"kinematics_{os.environ['WUJI_SOURCE_SHA256'][:12]}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        from wuji_dwm.experience import atomic_json

        atomic_json(path, result)
        volume.commit()
        return result
    if mode == "validate_experience":
        from wuji_dwm.research import verify_restoration

        result = verify_restoration(cfg["historical_experience"])
        volume.commit()
        return result
    if mode == "paper_gate":
        from wuji_dwm.cli import load_actor
        from wuji_dwm.experience import atomic_json
        from wuji_dwm.warp_probe import WarpProgressProbe

        run = Path("/results/campaigns/wuji-compiled-v1/run")
        incumbent, effective_cfg = load_actor(run, "cpu_best_checkpoint.pt")
        challenger, _ = load_actor(run, "final_checkpoint.pt")
        incumbent, challenger = incumbent.cuda(), challenger.cuda()
        probe = WarpProgressProbe(incumbent, EnvConfig(**effective_cfg["env"]), "cuda:0",
                                  scales=(0., 1.), audit_substeps=True)
        result = dict(
            trials=probe.compare(incumbent.state_dict(), challenger.state_dict()),
            physical_interactions=2 * probe.steps,
            source_sha256=os.environ["WUJI_SOURCE_SHA256"],
        )
        path = Path("/results/research/paper_gate_" + result["source_sha256"][:12] + ".json")
        atomic_json(path, result)
        volume.commit()
        print(path)
        return result
    if mode in {"parity", "paper_audit"}:
        from wuji_dwm.research import physical_parity

        result = physical_parity(cfg)
        if mode == "paper_audit":
            from wuji_dwm.cli import load_actor
            from wuji_dwm.runner import evaluate_warp
            from wuji_dwm.warp_probe import WarpProgressProbe

            run = Path("/results/campaigns/wuji-compiled-v1/run")
            actor, effective_cfg = load_actor(run, "cpu_best_checkpoint.pt")
            actor = actor.cuda().eval()
            result["cpu_best_on_warp"] = evaluate_warp(actor, effective_cfg, seeds=(31000,))
            result["physical_interactions"] += result["cpu_best_on_warp"][0]["physical_steps"]
            env_cfg = EnvConfig(**effective_cfg["env"])
            quick = WarpProgressProbe(actor, env_cfg, "cuda:0", graph=True, steps=8, anchor_steps=(0, 8))
            eager = WarpProgressProbe(actor, env_cfg, "cuda:0", steps=8, anchor_steps=(0, 8))
            weights = actor.state_dict()
            result["graph_probe"] = quick.compare(weights, weights)
            result["eager_probe"] = eager.compare(weights, weights)
            result["physical_interactions"] += sum(
                p.steps * p.anchor_count * len(p.scales) + p.reference_interactions + (2 * p.env.n if p.input_graph is not None else 0)
                for p in (quick, eager)
            )

            env = MjlabVectorEnv(2, env_cfg, device="cuda:0")
            _, state = env._outputs(tensor=True)
            layout = StateLayout(delay_steps=env_cfg.delay_steps)
            model = Dynamics(
                layout, DifferentiableFingertips(env.reference.model, env.reference.tip_sites),
                tuple(effective_cfg["model_hidden"]), reward_version=env_cfg.reward,
                control_offset=env.reference.control_offset, geometry_features=True,
            ).cuda().eval()
            model.load_state_dict(torch.load(
                run / "initial_checkpoint.pt", map_location="cpu", weights_only=False
            )["dynamics"])
            model.requires_grad_(False)
            action = torch.zeros((2, 20), device="cuda", requires_grad=True)

            def prediction_and_gradient():
                predicted = model(state, action, env.limits)
                second = model(predicted, torch.zeros_like(action), env.limits)
                gradient = torch.autograd.grad(second[:, layout.qvel].square().sum(), action)[0]
                return second.detach(), gradient

            first = prediction_and_gradient()
            model.compile(dynamic=False)
            second = prediction_and_gradient()
            result["compile"] = dict(
                prediction_max_error=float((first[0] - second[0]).abs().max()),
                gradient_max_error=float((first[1] - second[1]).abs().max()),
                passed=all(torch.allclose(a, b, atol=1e-5, rtol=1e-5) for a, b in zip(first, second)),
            )
            result["source_sha256"] = os.environ["WUJI_SOURCE_SHA256"]
        target = Path("/results/research/parity_" + os.environ["WUJI_SOURCE_SHA256"][:12] + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        from wuji_dwm.experience import atomic_json

        atomic_json(target, result)
        volume.commit()
        return result
    if mode != "checks":
        raise ValueError(f"unknown preflight mode: {mode}")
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
        layout,
        DifferentiableFingertips(env.reference.model, env.reference.tip_sites),
        tuple(cfg["model_hidden"]),
        reward_version=env.cfg.reward,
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
        state,
        swapped,
        action,
        layout,
        torch.as_tensor(env.reference.nominal_tips, dtype=torch.float32, device="cuda:0"),
        env.cfg.task,
        env.cfg.reward,
        env.limits,
        env.reference.nominal_height,
        env.control_offset,
        lift_weight=env.cfg.lift_weight,
        progress_weight=env.cfg.progress_weight,
        yaw_weight=env.cfg.yaw_weight,
        effort_gain=torch.as_tensor(env.reference.base_gain, dtype=torch.float32, device="cuda:0"),
        effort_limit=torch.as_tensor(
            env.reference.model.actuator_forcerange.copy(), dtype=torch.float32, device="cuda:0"
        ),
    )
    actor_grads = torch.autograd.grad(
        surrogate.mean() + 0.01 * critic(swapped).mean(), actor.parameters(), retain_graph=True
    )
    wm_loss = (predicted[:, layout.qvel] - physical_next[:, layout.qvel]).square().mean()
    wm_grads = torch.autograd.grad(wm_loss, dynamics.net.parameters())
    critic_grads = torch.autograd.grad(critic(state).square().mean(), critic.parameters())
    for name, grads in (
        ("actor", actor_grads),
        ("world_model", wm_grads),
        ("critic", critic_grads),
    ):
        if not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"non-finite {name} CUDA gradient")
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "state_dim": state.shape[1],
        "restore_max_error": float((first[1] - second[1]).abs().max()),
        "actor_grad_norm": float(
            torch.linalg.vector_norm(torch.stack([g.norm() for g in actor_grads]))
        ),
        "wm_grad_norm": float(torch.linalg.vector_norm(torch.stack([g.norm() for g in wm_grads]))),
        "critic_grad_norm": float(
            torch.linalg.vector_norm(torch.stack([g.norm() for g in critic_grads]))
        ),
    }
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

    if Path(config).is_absolute():
        volume.reload()
    cfg = load_config(config)
    return validate_artifacts(cfg)


@app.function(
    image=image,
    timeout=86400,
    volumes={"/results": volume},
    gpu="H100!",
    max_containers=1,
    retries=modal.Retries(max_retries=2, initial_delay=10),
    secrets=wandb_secrets,
)
def train(
    config: str = "forward_dwm_probe",
    seed: int = 42,
    resume: str | None = None,
    campaign: str | None = None,
    epoch: str | None = None,
    ordinal: int = 0,
):
    return _train_run(config, seed, resume, campaign, epoch, ordinal)


@app.function(
    image=image, timeout=86400, volumes={"/results": volume}, gpu="H100!", max_containers=1,
    retries=modal.Retries(max_retries=2, initial_delay=10), secrets=wandb_secrets,
)
def train_ppo(campaign: str, epoch: str, ordinal: int = 0, locomotion_protocol: bool = False):
    return _train_run(None, 0, None, campaign, epoch, ordinal, expected_method="ppo",
                      locomotion_protocol=locomotion_protocol)


@app.function(
    image=image, timeout=86400, volumes={"/results": volume}, gpu="H100!", max_containers=1,
    retries=modal.Retries(max_retries=2, initial_delay=10), secrets=wandb_secrets,
)
def train_dwm(campaign: str, epoch: str, ordinal: int = 0):
    return _train_run(None, 0, None, campaign, epoch, ordinal, expected_method="dwm")


def poll_audit(call_id, *, crawl=False):
    """Modal 1.7 raises built-in TimeoutError while get(0) is pending."""
    try:
        return modal.FunctionCall.from_id(call_id).get(timeout=0)
    except Exception as exc:
        # Keep FunctionTimeoutError and OutputExpiredError terminal.
        if type(exc) is modal.exception.TimeoutError or (crawl and type(exc) is TimeoutError):
            return None
        return {"error": type(exc).__name__}


def _train_run(config, seed, resume, campaign, epoch, ordinal, expected_method=None,
               locomotion_protocol=False):
    import json

    import numpy as np
    import torch

    from wuji_dwm.env import EnvConfig
    from wuji_dwm.models import DYNAMICS_VERSION
    from wuji_dwm.runner import artifact_hashes, load_config
    from wuji_dwm.runner import train as run_training

    frozen = None
    if campaign is not None:
        from wuji_dwm.campaign import (
            APP, campaign_call_options, campaign_path, campaign_worker, read_json, run_segment,
            validate_request,
        )

        volume.reload()
        request = read_json(Path("/results") / campaign_path(campaign) / "request.json")
        if request is None or request["epoch"] != epoch:
            return {"state": "superseded", "epoch": epoch}
        validate_request(request)
        config = request["config"]
        frozen = request.get("settings")
        call_options = campaign_call_options(request)
        if bool(call_options) != locomotion_protocol:
            raise ValueError("worker invocation does not match the frozen PPO locomotion protocol")
        worker = "train" if expected_method is None else f"train_{expected_method}"
        if campaign_worker(request) != worker:
            raise ValueError("campaign belongs to a different Modal worker")

    if frozen is None and Path(config).is_absolute():
        volume.reload()
    cfg = frozen if frozen is not None else load_config(config)
    if expected_method is not None and cfg["method"] != expected_method:
        raise ValueError("Modal worker and training method differ")
    if campaign is not None and cfg["method"] in {"ppo", "dwm"}:
        if (cfg.get("sim_backend"), cfg.get("sim_device"), cfg.get("learner_device")) != (
            "mjlab_warp", "cuda:0", "cuda:0"
        ):
            raise ValueError("H100 training requires Warp and matching CUDA devices")
        if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("CUDA H100 is unavailable")
        if cfg.get("artifact_sha256"):
            validate_artifacts(cfg)
    if not 0 < float(cfg.get("max_runtime_seconds", 3600)) <= 85800:
        raise ValueError("runtime must leave at least 600 seconds before Modal's 24h timeout")
    if cfg.get("method") == "collect_motor":
        from wuji_dwm.research import collect_motor, coverage, verify_restoration

        if campaign is not None:
            raise ValueError("use campaign collect for physical experience generation")

        result = collect_motor(
            cfg, cfg["experience_output"], seed, checkpoint_callback=volume.commit
        )
        coverage(cfg["experience_output"])
        result["restoration"] = verify_restoration(cfg["experience_output"])
        volume.commit()
        return result
    if cfg.get("method") == "dmo":
        if (
            cfg.get("sim_backend") != "mjlab_warp"
            or cfg.get("sim_device") != "cuda:0"
            or cfg.get("learner_device") != "cuda:0"
        ):
            raise RuntimeError("H100 DMO requires Warp and matching CUDA devices")
        if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("CUDA H100 is unavailable; refusing CPU fallback")
        hashes = artifact_hashes(cfg)
        validate_artifacts(cfg)
        pretrained = torch.load(
            cfg["pretrained_world_model"], map_location="cpu", weights_only=False
        )
        if (
            pretrained.get("dynamics_version"),
            pretrained.get("stance_sha256"),
            pretrained.get("mjcf_sha256"),
        ) != (DYNAMICS_VERSION, hashes["stance_sha256"], hashes["mjcf_sha256"]):
            raise RuntimeError(
                "pretrained world model is incompatible with this code or physical assets"
            )
        source_cfg = pretrained.get("config", {})
        source_env, train_env = EnvConfig(**source_cfg.get("env", {})), EnvConfig(**cfg["env"])
        for field in (
            "physics_dt",
            "control_dt",
            "action_scale",
            "action_limit",
            "filter_hz",
            "delay_steps",
            "history",
            "reward",
            "domain_randomization",
        ):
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
        if (
            metadata.get("stance_sha256"),
            metadata.get("mjcf_sha256"),
            metadata.get("dynamics_version"),
        ) != (hashes["stance_sha256"], hashes["mjcf_sha256"], DYNAMICS_VERSION):
            raise RuntimeError(
                "Jacobian experience is incompatible with this code or physical assets"
            )
        with np.load(cfg["jacobian_labels"]) as labels:
            label_metadata = json.loads(str(labels["metadata"]))
        if label_metadata.get("source_count") != valid_count:
            raise RuntimeError("Jacobian labels do not match the uploaded experience")
    if campaign is not None:
        if cfg.get("method") not in {"dmo", "dwm", "ppo"}:
            raise ValueError("unsupported managed training method")

        def enqueue(name, request_epoch, segment):
            return (
                modal.Function.from_name(APP, worker)
                .spawn(campaign=name, epoch=request_epoch, ordinal=segment, **call_options)
                .object_id
            )

        def audit_checkpoint(run, checkpoint):
            return check.spawn(evaluation_run=run, checkpoint=checkpoint, audit=True).object_id

        return run_segment(
            "/results",
            campaign,
            epoch,
            ordinal,
            modal.current_function_call_id(),
            volume,
            run_training,
            enqueue,
            audit_checkpoint if cfg.get("cpu_audits", True) else None,
            (lambda call_id: poll_audit(call_id, crawl=bool(cfg["env"].get("crawl_phase"))))
            if cfg.get("cpu_audits", True) else None,
        )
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


@app.function(image=image, timeout=900, volumes={"/results": volume}, gpu="H100!", max_containers=1)
def benchmark_pipelines():
    import json
    from datetime import datetime, timezone

    import torch

    from wuji_dwm.h100_benchmark import pipeline_sweep
    from wuji_dwm.runner import load_config

    if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("CUDA H100 required")
    volume.reload()
    configs = [load_config(name) for name in ("h100_ppo", "h100_dwm")]
    validate_artifacts(configs[1])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = Path("/results/research") / f"pipeline_benchmark_{stamp}_{SOURCE_SHA256[:12]}.json"
    report = pipeline_sweep(configs, report_path, callback=volume.commit)
    return json.dumps(report | {"report_path": str(report_path), "source_sha256": SOURCE_SHA256})


@app.function(image=image, timeout=420, volumes={"/results": volume})
def smoke_pipeline_campaigns():
    """Exercise both managed workers concurrently with three updates each."""
    import json
    import uuid

    from wuji_dwm.campaign import campaign_path, read_json, settings_digest
    from wuji_dwm.experience import atomic_json
    from wuji_dwm.runner import load_config

    suffix = uuid.uuid4().hex[:10]
    volume.reload()
    requests = {}
    for method, worker in (("ppo", train_ppo), ("dwm", train_dwm)):
        name = f"smoke-{method}-{suffix}"
        settings = load_config(f"h100_{method}") | {
            "num_envs": 128, "max_iterations": 3, "cpu_audits": False,
        }
        if method == "dwm":
            settings |= {
                "warmup_seconds_per_env": 0., "dwm_critic_warmup_updates": 1,
                "wm_batch_size": 128, "actor_batch_size": 64,
                "dwm_critic_batch_size": 64, "validation_datasets": [],
            }
        epoch = uuid.uuid4().hex
        path = Path("/results") / campaign_path(name)
        path.mkdir(parents=True)
        atomic_json(path / "request.json", {
            "epoch": epoch, "method": method, "config": f"h100_{method}", "settings": settings,
            "settings_sha256": settings_digest(settings), "seed": 43, "duration_seconds": 180,
            "segment_seconds": 180, "checkpoint_seconds": 60,
        })
        requests[method] = (name, path, epoch, worker)
    volume.commit()
    calls = {
        method: worker.spawn(campaign=name, epoch=epoch)
        for method, (name, _, epoch, worker) in requests.items()
    }
    results = {method: call.get(timeout=300) for method, call in calls.items()}
    volume.reload()
    for method, (_, path, _, _) in requests.items():
        status = results[method]
        saved = read_json(path / "run/config.json")
        recorded = read_json(path / "status.json")
        if (status["state"] != "limit_reached" or status["actor_updates"] != 3
                or recorded["method"] != method or saved["config"]["method"] != method):
            raise RuntimeError(f"{method} isolated campaign failed: {status}")
    return json.dumps({"source_sha256": SOURCE_SHA256, "campaigns": results})
