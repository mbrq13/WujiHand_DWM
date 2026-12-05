"""Physical collection, online learning, evaluation, and atomic checkpoints."""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import mujoco
import torch
from tensordict import TensorDict

from .env import CpuVectorEnv, EnvConfig, WujiEnv
from .learners import BpttTrainer, PPOTrainer, WorldModelTrainer
from .models import DYNAMICS_VERSION, Actor, Critic, Dynamics, StateLayout
from .kinematics import DifferentiableFingertips
from .replay_buffer import FieldSpec, ReplayBuffer


ROOT = Path(__file__).resolve().parents[2]


def load_config(name):
    import yaml

    path = Path(name)
    if not path.exists():
        path = ROOT / "configs/experiments" / f"{name}.yaml"
    return yaml.safe_load(path.read_text())


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def make_buffer(num_envs, capacity, obs_dim, state_dim):
    schema = {
        "state": FieldSpec(state_dim),
        "next_state": FieldSpec(state_dim),
        "obs": FieldSpec(obs_dim),
        "action": FieldSpec(20),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
    }
    return ReplayBuffer(schema, capacity, num_envs)


def lift_weight_for_steps(cfg, physical_steps, num_envs):
    """Geometric 6.25-to-0.625 style curriculum measured per environment."""
    initial = float(cfg["env"].get("lift_weight", 6.25))
    if "lift_weight_final" not in cfg:
        return initial
    final = float(cfg["lift_weight_final"])
    start = float(cfg.get("lift_decay_start_per_env", 18000))
    duration = float(cfg.get("lift_decay_duration_per_env", 36000))
    if initial <= 0 or final <= 0 or start < 0 or duration <= 0:
        raise ValueError("invalid lift curriculum parameters")
    fraction = max(0.0, min(1.0, (physical_steps / num_envs - start) / duration))
    return initial * (final / initial) ** fraction


def evaluate(actor, cfg, seeds=(1000, 1001), max_steps=None, varied=False):
    scores = []
    actor_device = next(actor.parameters()).device
    for seed in seeds:
        env = WujiEnv(EnvConfig(**cfg["env"]), seed=seed)
        obs, _ = env.reset()
        if varied:
            rng = np.random.default_rng(seed)
            env.command[0] = rng.uniform(0.03, 0.07)
            for _ in range(10):
                joints = np.clip(
                    env.nominal_q + rng.normal(0.0, 0.01, size=20),
                    env.limits[:, 0], env.limits[:, 1],
                )
                env.data.qpos[env.qidx] = joints
                env.target = joints.copy()
                env.filtered = joints.copy()
                env.delay[:] = joints
                env.data.ctrl[:] = joints
                mujoco.mj_forward(env.model, env.data)
                contacts, palm_contact, other_contact = env._contact()
                if contacts.sum() >= 3 and not palm_contact and not other_contact:
                    break
            else:
                raise RuntimeError("could not sample a valid perturbed claw stance")
            env.data.qvel[:2] = rng.normal(0.0, 0.02, size=2)
            env.data.qvel[3:6] = rng.normal(0.0, 0.05, size=3)
            env.history = np.tile(env._frame(), (env.cfg.history, 1))
            obs = env.observation()
        reward_sum = 0.0
        steps = 0
        distance = 0.0
        palm = 0
        command_velocity_sum = 0.0
        first_position = env.data.qpos[:3].copy()
        with torch.no_grad():
            for _ in range(max_steps or round(env.cfg.episode_seconds / env.cfg.control_dt)):
                action = (
                    actor(torch.as_tensor(obs, device=actor_device)[None]).squeeze(0).cpu().numpy()
                )
                obs, _, r, done, trunc, info = env.step(action)
                reward_sum += r
                steps += 1
                palm += int(info["palm_contact"])
                command_velocity_sum += float(info["control_velocity"][0])
                distance = float(info["position"][0] - first_position[0])
                if done or trunc:
                    break
        scores.append(
            dict(
                seed=seed,
                return_=reward_sum,
                steps=steps,
                forward_distance=distance,
                command_forward_velocity=command_velocity_sum / steps,
                command_forward=float(env.command[0]),
                varied=varied,
                palm_contact_rate=palm / steps,
                fell=bool(done),
                physical_steps=steps,
            )
        )
    return scores


def train(
    config_name="smoke",
    seed=42,
    resume=None,
    result_root=None,
    checkpoint_callback=None,
    backend_override=None,
):
    cfg = load_config(config_name)
    if backend_override is not None:
        cfg["sim_backend"] = backend_override
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.monotonic()
    env_cfg = EnvConfig(**cfg["env"])
    n = int(cfg["num_envs"])
    backend = cfg.get("sim_backend", "cpu")
    if backend == "cpu":
        env = CpuVectorEnv(n, env_cfg, seed)
    elif backend == "mjlab_warp":
        from .mjlab_env import MjlabVectorEnv

        env = MjlabVectorEnv(n, env_cfg, seed, device=cfg.get("sim_device", "cuda:0"))
    else:
        raise ValueError(f"unknown simulation backend {backend}")
    learner_device = torch.device(
        cfg.get(
            "learner_device",
            "cuda:0" if backend == "mjlab_warp" and env.device.type == "cuda" else "cpu",
        )
    )
    obs_np, state_np = env.reset()
    L = StateLayout(delay_steps=env_cfg.delay_steps)
    if state_np.shape[-1] != L.dim:
        raise ValueError(f"state layout {state_np.shape[-1]} != {L.dim}")
    actor = Actor(env.obs_dim, tuple(cfg.get("actor_hidden", [512, 256, 128]))).to(learner_device)
    critic = Critic(env.state_dim, tuple(cfg.get("critic_hidden", [256, 128, 64]))).to(
        learner_device
    )
    dynamics = Dynamics(
        L,
        DifferentiableFingertips(env.reference.model, env.reference.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        dt=env_cfg.control_dt,
        action_scale=env_cfg.action_scale,
        filter_hz=env_cfg.filter_hz,
        reward_version=env_cfg.reward,
        control_offset=env.reference.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    ).to(learner_device)
    wm = WorldModelTrainer(
        dynamics,
        cfg.get("wm_lr", 2e-4),
        cfg.get("grad_clip", 1.0),
        cfg.get("wm_loss_weights"),
    )
    nominal_tip = torch.as_tensor(
        env.reference.nominal_tips, dtype=torch.float32, device=learner_device
    )
    bptt = BpttTrainer(
        actor,
        critic,
        dynamics,
        L,
        nominal_tip,
        nominal_height=env.reference.nominal_height,
        nominal_q=torch.as_tensor(
            env.reference.reference_q, dtype=torch.float32, device=learner_device
        ),
        control_offset=torch.as_tensor(
            env.reference.control_offset, dtype=torch.float32, device=learner_device
        ),
        task=env_cfg.task,
        version=env_cfg.reward,
        lift_weight=env_cfg.lift_weight,
        progress_weight=env_cfg.progress_weight,
        effort_gain=torch.as_tensor(
            env.reference.base_gain, dtype=torch.float32, device=learner_device
        ),
        effort_limit=torch.as_tensor(
            env.reference.model.actuator_forcerange.copy(),
            dtype=torch.float32, device=learner_device,
        ),
        horizon=cfg.get("horizon", 8),
        gamma=cfg.get("gamma", 0.99),
        lam=cfg.get("lam", 0.95),
        lr=cfg.get("actor_lr", 2e-4),
        grad_clip=cfg.get("grad_clip", 1.0),
    )
    ppo = PPOTrainer(
        actor,
        critic,
        lr=cfg.get("ppo_lr", 3e-4),
        gamma=cfg.get("gamma", 0.99),
        lam=cfg.get("lam", 0.95),
        clip=cfg.get("ppo_clip", 0.2),
        entropy=cfg.get("ppo_entropy", 0.005),
        grad_clip=cfg.get("grad_clip", 1.0),
    )
    replay = make_buffer(n, int(cfg.get("replay_capacity", 2048)), env.obs_dim, env.state_dim)
    root = Path(result_root or ROOT / "outputs/runs")
    if resume:
        run_dir = root / resume
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        if checkpoint.get("dynamics_version") != DYNAMICS_VERSION:
            raise ValueError("checkpoint uses incompatible world-model physics; start a new run")
        if checkpoint["config"] != cfg or checkpoint["seed"] != seed:
            raise ValueError("resume config or seed mismatch")
        actor.load_state_dict(checkpoint["actor"])
        critic.load_state_dict(checkpoint["critic"])
        dynamics.load_state_dict(checkpoint["dynamics"])
        wm.optimizer.load_state_dict(checkpoint["wm_optimizer"])
        bptt.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        bptt.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        ppo.optimizer.load_state_dict(checkpoint["ppo_optimizer"])
        ppo.log_std.data.copy_(checkpoint["ppo_log_std"])
        replay._storage = checkpoint["replay_storage"]
        replay._step, replay.num_transitions = checkpoint["replay_step"], checkpoint["replay_count"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if learner_device.type == "cuda" and checkpoint.get("cuda_rng_states") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        np.random.set_state(checkpoint["numpy_rng"])
        start_iteration = checkpoint["iteration"] + 1
        physical_steps = checkpoint["physical_steps"]
        imagined_steps = checkpoint["imagined_steps"]
        evaluation_physical_steps = checkpoint.get("evaluation_physical_steps", 0)
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        run_dir = root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        start_iteration = physical_steps = imagined_steps = evaluation_physical_steps = 0
    (run_dir / "config.json").write_text(json.dumps(dict(config=cfg, seed=seed), indent=2))
    logs = run_dir / "metrics.jsonl"
    wandb_run = None
    if cfg.get("logging_backend", "local") == "wandb" and os.environ.get("WANDB_API_KEY"):
        import wandb

        wandb_run = wandb.init(
            project="wuji-dwm",
            id=run_dir.name,
            resume="allow" if resume else None,
            dir=str(run_dir),
            config={"seed": seed, **cfg},
        )
    limits = torch.as_tensor(env.reference.limits, dtype=torch.float32, device=learner_device)
    max_steps = int(cfg.get("max_physical_steps", 10000))
    max_imagined = int(cfg.get("max_imagined_transitions", 10**12))
    max_iters = int(cfg.get("max_iterations", 100))
    max_seconds = float(cfg.get("max_runtime_seconds", 3600))
    method = cfg["method"]
    if method not in {"dwm", "ppo", "wm"}:
        raise ValueError(f"unknown method {method}")

    def save_checkpoint(iteration):
        atomic_save(
            dict(
                config=cfg,
                seed=seed,
                iteration=iteration,
                physical_steps=physical_steps,
                evaluation_physical_steps=evaluation_physical_steps,
                imagined_steps=imagined_steps,
                actor=actor.state_dict(),
                critic=critic.state_dict(),
                dynamics=dynamics.state_dict(),
                dynamics_version=DYNAMICS_VERSION,
                wm_optimizer=wm.optimizer.state_dict(),
                actor_optimizer=bptt.actor_optimizer.state_dict(),
                critic_optimizer=bptt.critic_optimizer.state_dict(),
                ppo_optimizer=ppo.optimizer.state_dict(),
                ppo_log_std=ppo.log_std.detach(),
                replay_storage=replay._storage,
                replay_step=replay._step,
                replay_count=replay.num_transitions,
                torch_rng=torch.get_rng_state(),
                cuda_rng_states=torch.cuda.get_rng_state_all()
                if learner_device.type == "cuda"
                else None,
                numpy_rng=np.random.get_state(),
            ),
            run_dir / "checkpoint.pt",
        )
        if checkpoint_callback is not None:
            checkpoint_callback()

    last_iteration = last_checkpoint_iteration = start_iteration - 1
    for iteration in range(start_iteration, max_iters):
        if physical_steps >= max_steps or time.monotonic() - t0 >= max_seconds:
            break
        lift_weight = lift_weight_for_steps(cfg, physical_steps, n)
        env_cfg.lift_weight = lift_weight
        bptt.lift_weight = lift_weight
        actor.norm.update(torch.as_tensor(obs_np, device=learner_device))
        critic.norm.update(torch.as_tensor(state_np, device=learner_device))
        rollout = {key: [] for key in ("obs", "state", "action", "logp", "reward", "done")}
        physical_rewards = []
        component_totals = {}
        fingertip_contact_total = 0.0
        palm_contact_total = 0
        forward_velocity_total = 0.0
        command_forward_velocity_total = 0.0
        velocity_error_total = 0.0
        action_magnitude_total = 0.0
        completed_episodes = 0
        falls = 0
        collect_start = time.monotonic()
        for _ in range(
            min(int(cfg.get("rollout_steps", 24)), max(1, (max_steps - physical_steps) // n))
        ):
            if physical_steps + n > max_steps or time.monotonic() - t0 >= max_seconds:
                break
            obs_t = torch.as_tensor(obs_np, device=learner_device)
            state_t = torch.as_tensor(state_np, device=learner_device)
            if method == "ppo" and physical_steps >= cfg.get("warmup_steps", 0):
                action_t, logp_t = ppo.act(obs_t)
            elif method == "wm" or physical_steps < cfg.get("warmup_steps", 0):
                warmup_limit = float(cfg.get("warmup_action_limit", 0.15))
                action_t = torch.empty(n, 20, device=learner_device).uniform_(
                    -warmup_limit, warmup_limit
                )
                logp_t = torch.zeros(n, device=learner_device)
            else:
                with torch.no_grad():
                    action_t = actor(obs_t)
                    if method == "dwm" and cfg.get("exploration_std", 0) > 0:
                        action_t = torch.clamp(
                            action_t
                            + torch.randn_like(action_t) * float(cfg["exploration_std"]),
                            -1,
                            1,
                        )
                logp_t = torch.zeros(n, device=learner_device)
            next_obs, next_state, reward_np, terminated, truncated, infos = env.step(
                action_t.detach().cpu().numpy()
            )
            train_reward = reward_np.copy()
            if method == "ppo" and truncated.any():
                with torch.no_grad():
                    bootstrap = critic(
                        torch.as_tensor(next_state[truncated], device=learner_device)
                    )
                train_reward[truncated] += cfg.get("gamma", 0.99) * bootstrap.cpu().numpy()
            td = TensorDict(
                dict(
                    state=state_t.detach().cpu(),
                    next_state=torch.as_tensor(next_state.copy()),
                    obs=obs_t.detach().cpu(),
                    action=action_t.detach().cpu(),
                    terminated=torch.as_tensor(terminated),
                    truncated=torch.as_tensor(truncated),
                ),
                batch_size=[n],
            )
            replay.insert(td)
            for key, val in zip(
                rollout,
                (
                    obs_t,
                    state_t,
                    action_t,
                    logp_t,
                    torch.as_tensor(train_reward, device=learner_device),
                    torch.as_tensor(terminated | truncated, device=learner_device),
                ),
            ):
                rollout[key].append(val)
            physical_rewards.extend(reward_np.tolist())
            commands = env.commands
            for j, info in enumerate(infos):
                for name, value in info["components"].items():
                    component_totals[name] = component_totals.get(name, 0.0) + float(value)
                fingertip_contact_total += float(np.sum(info["contacts"]))
                palm_contact_total += int(info["palm_contact"])
                forward_velocity_total += float(info["velocity"][0])
                command_forward_velocity_total += float(info["control_velocity"][0])
                velocity_error_total += float(
                    np.linalg.norm(info["control_velocity"][:2] - commands[j, :2])
                )
                action_magnitude_total += float(np.linalg.norm(action_t[j].detach().cpu().numpy()))
                completed_episodes += int(terminated[j] or truncated[j])
                falls += int(terminated[j])
            done_mask = terminated | truncated
            if done_mask.any():
                reset_obs, reset_state = env.reset_done(done_mask)
                next_obs[done_mask], next_state[done_mask] = (
                    reset_obs[done_mask],
                    reset_state[done_mask],
                )
            obs_np, state_np = next_obs, next_state
            physical_steps += n
            if physical_steps >= max_steps:
                break
        if not physical_rewards:
            break
        collection_seconds = time.monotonic() - collect_start
        cuda_available = torch.cuda.is_available()
        gpu_free_bytes, gpu_total_bytes = torch.cuda.mem_get_info() if cuda_available else (0, 0)
        gpu_used_bytes = gpu_total_bytes - gpu_free_bytes
        peak_torch_gpu_bytes = torch.cuda.max_memory_allocated() if cuda_available else 0
        stats = {
            "iteration": iteration,
            "sim_backend": backend,
            "physics_device": str(env.device) if backend == "mjlab_warp" else "cpu",
            "learner_device": str(learner_device),
            "physical_steps": physical_steps,
            "lift_weight": lift_weight,
            "evaluation_physical_steps": evaluation_physical_steps,
            "imagined_steps": imagined_steps,
            "physical_reward_mean": float(np.mean(physical_rewards)),
            "reward_components_mean": {
                key: value / len(physical_rewards) for key, value in component_totals.items()
            },
            "fingertip_contacts_mean": fingertip_contact_total / len(physical_rewards),
            "palm_contact_rate": palm_contact_total / len(physical_rewards),
            "forward_velocity_mean": forward_velocity_total / len(physical_rewards),
            "command_forward_velocity_mean": command_forward_velocity_total
            / len(physical_rewards),
            "velocity_tracking_error_mean": velocity_error_total / len(physical_rewards),
            "action_magnitude_mean": action_magnitude_total / len(physical_rewards),
            "completed_episodes": completed_episodes,
            "falls": falls,
            "wall_seconds": time.monotonic() - t0,
            "collection_seconds": collection_seconds,
            "physical_transitions_per_second": len(physical_rewards)
            / max(collection_seconds, 1e-9),
            "gpu_model": torch.cuda.get_device_name(0) if cuda_available else None,
            "gpu_memory_used_bytes": gpu_used_bytes,
            "gpu_memory_total_bytes": gpu_total_bytes,
            "peak_torch_gpu_bytes": peak_torch_gpu_bytes,
        }
        if method == "ppo" and physical_steps > cfg.get("warmup_steps", 0):
            policy_start = time.monotonic()
            batch = {k: torch.stack(v) for k, v in rollout.items()}
            stats.update(
                ppo.update(
                    batch["obs"],
                    batch["state"],
                    batch["action"],
                    batch["logp"],
                    batch["reward"],
                    batch["done"].float(),
                    torch.as_tensor(state_np, device=learner_device),
                    epochs=cfg.get("ppo_epochs", 5),
                )
            )
            stats["policy_optimization_seconds"] = time.monotonic() - policy_start
        elif method in {"dwm", "wm"} and physical_steps >= cfg.get("warmup_steps", 128):
            wm_start = time.monotonic()
            for _ in range(int(cfg.get("wm_batches", 2))):
                sample = (
                    replay.sample_contact_stratified(
                        int(cfg.get("wm_horizon", 1)), int(cfg.get("wm_batch_size", 32)), L
                    )
                    if cfg.get("wm_stratified_replay", False)
                    else replay.sample(
                        int(cfg.get("wm_horizon", 1)), int(cfg.get("wm_batch_size", 32))
                    )
                )
                stats.update(
                    wm.update(
                        sample["state"].to(learner_device),
                        sample["action"].to(learner_device),
                        sample["next_state"].to(learner_device),
                        limits,
                    )
                )
            stats["world_model_optimization_seconds"] = time.monotonic() - wm_start
            if method == "dwm":
                expected = int(cfg.get("actor_batch_size", 32)) * int(cfg.get("horizon", 8))
                if imagined_steps + expected <= max_imagined:
                    policy_start = time.monotonic()
                    start = replay.sample(1, int(cfg.get("actor_batch_size", 32)))[:, 0]
                    stats.update(
                        bptt.update(
                            start["state"].to(learner_device),
                            start["obs"].to(learner_device),
                            limits,
                        )
                    )
                    imagined_steps += stats["imagined_transitions"]
                    stats["imagined_steps"] = imagined_steps
                    stats["policy_optimization_seconds"] = time.monotonic() - policy_start
        if iteration % int(cfg.get("evaluation_interval", 10)) == 0:
            eval_start = time.monotonic()
            stats["evaluation"] = evaluate(actor, cfg, seeds=(1000, 1001), max_steps=100)
            evaluation_physical_steps += sum(x["physical_steps"] for x in stats["evaluation"])
            stats["evaluation_physical_steps"] = evaluation_physical_steps
            stats["evaluation_seconds"] = time.monotonic() - eval_start
        hourly_rate = cfg.get("gpu_hourly_rate_usd") or os.environ.get("WUJI_GPU_HOURLY_RATE")
        if hourly_rate is not None:
            stats["estimated_gpu_cost_usd"] = (time.monotonic() - t0) / 3600 * float(hourly_rate)
        memory_limit = cfg.get("max_gpu_memory_gb")
        memory_exceeded = bool(
            memory_limit is not None
            and cuda_available
            and gpu_used_bytes > float(memory_limit) * 1024**3
        )
        stats["gpu_memory_limit_exceeded"] = memory_exceeded
        with logs.open("a") as out:
            out.write(json.dumps(stats) + "\n")
        last_iteration = iteration
        if wandb_run is not None:
            wandb_run.log(
                {k: v for k, v in stats.items() if isinstance(v, (int, float))}, step=physical_steps
            )
        if (
            iteration % int(cfg.get("checkpoint_interval", 10)) == 0
            or physical_steps >= max_steps
            or memory_exceeded
        ):
            save_checkpoint(iteration)
            last_checkpoint_iteration = iteration
        if memory_exceeded:
            break
    if last_iteration > last_checkpoint_iteration:
        save_checkpoint(last_iteration)
    if wandb_run is not None:
        wandb_run.finish()
    print(run_dir)
    return run_dir
