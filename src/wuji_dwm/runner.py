"""Physical collection, online learning, evaluation, and atomic checkpoints."""

from __future__ import annotations

import json
import hashlib
import copy
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import mujoco
import torch
from tensordict import TensorDict

from .env import MODEL, STANCE, CpuVectorEnv, EnvConfig, WujiEnv
from .learners import BpttTrainer, DmoTrainer, PPOTrainer, WorldModelTrainer
from .models import DYNAMICS_VERSION, Actor, Critic, Dynamics, StateLayout
from .kinematics import DifferentiableFingertips
from .replay_buffer import FieldSpec, ReplayBuffer


ROOT = Path(__file__).resolve().parents[2]


def artifact_hashes(cfg):
    return {
        "stance_sha256": hashlib.sha256(STANCE.read_bytes()).hexdigest(),
        "mjcf_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "dynamics_version": DYNAMICS_VERSION,
    }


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


def make_buffer(num_envs, capacity, obs_dim, state_dim, device="cpu", nv=26):
    schema = {
        "state": FieldSpec(state_dim),
        "next_state": FieldSpec(state_dim),
        "obs": FieldSpec(obs_dim),
        "action": FieldSpec(20),
        "warmstart": FieldSpec(nv),
        "env_steps": FieldSpec(dtype=torch.int32),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
    }
    return ReplayBuffer(schema, capacity, num_envs, device=device)


def sample_actor_starts(replay, layout, count, nominal_height):
    """Use physically balanced replay states for the actor's short rollouts."""
    sample = replay.sample(1, count * 8)[:, 0]
    state = sample["state"]
    loaded = (state[..., layout.contact] > 0.5) & (state[..., layout.tip_force] >= 0.15)
    valid = (
        (loaded.sum(-1) >= 3)
        & (state[..., layout.palm_contact].squeeze(-1) < 0.5)
        & (state[..., layout.other_contact].squeeze(-1) < 0.5)
        & (state[..., layout.qpos.start + 2] > nominal_height - 0.02)
        & (torch.linalg.vector_norm(state[..., layout.qvel.start + 3 : layout.qvel.start + 6], dim=-1) < 1.5)
    )
    chosen = torch.nonzero(valid).flatten()[:count]
    if len(chosen) < count:
        fallback = torch.nonzero(~valid).flatten()[: count - len(chosen)]
        chosen = torch.cat((chosen, fallback))
    return sample[chosen], float(valid.float().mean())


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
        forward_world = np.empty(3)
        mujoco.mju_rotVecQuat(forward_world, np.array([1.0, 0.0, 0.0]), env._control_quat())
        forward_world[2] = 0
        forward_world /= np.linalg.norm(forward_world)
        force_sum = np.zeros(5)
        loaded_count = np.zeros(5)
        geometric_count = np.zeros(5)
        touchdown_count = np.zeros(5)
        forbidden_steps = 0
        previous_loaded = np.zeros(5, dtype=bool)
        action_abs_sum = np.zeros(20)
        action_saturated = np.zeros(20)
        index_joint_margin_sum = np.zeros(4)
        index_joint_near_limit = np.zeros(4)
        with torch.no_grad():
            for _ in range(max_steps or round(env.cfg.episode_seconds / env.cfg.control_dt)):
                action = (
                    actor(torch.as_tensor(obs, device=actor_device)[None]).squeeze(0).cpu().numpy()
                )
                obs, _, r, done, trunc, info = env.step(action)
                action_abs_sum += np.abs(action)
                action_saturated += np.abs(action) >= 0.95
                index_q = env.data.qpos[env.qidx][4:8]
                index_margin = np.minimum(index_q - env.limits[4:8, 0], env.limits[4:8, 1] - index_q)
                index_joint_margin_sum += index_margin
                index_joint_near_limit += index_margin < 0.01
                reward_sum += r
                steps += 1
                palm += int(info["palm_contact"])
                forbidden_steps += int(info["components"]["other"] < 0 or info["palm_contact"])
                force_sum += info["tip_forces_n"]
                loaded = info["tip_forces_n"] >= 0.15
                loaded_count += loaded
                geometric_count += info["contacts"]
                touchdown_count += loaded & ~previous_loaded
                previous_loaded = loaded
                command_velocity_sum += float(info["control_velocity"][0])
                distance = float(np.dot(info["position"] - first_position, forward_world))
                if done or trunc:
                    break
        scores.append(
            dict(
                seed=seed,
                return_=reward_sum,
                steps=steps,
                forward_distance=distance,
                command_forward_velocity=command_velocity_sum / steps,
                projected_forward_speed=distance / (steps * env.cfg.control_dt),
                command_forward=float(env.command[0]),
                varied=varied,
                palm_contact_rate=palm / steps,
                forbidden_contact_steps=forbidden_steps,
                tip_normal_force_mean_n=(force_sum / steps).tolist(),
                load_bearing_fraction=(loaded_count / steps).tolist(),
                geometric_contact_fraction=(geometric_count / steps).tolist(),
                loaded_touchdowns=touchdown_count.astype(int).tolist(),
                action_absolute_mean=(action_abs_sum / steps).tolist(),
                action_saturation_fraction=(action_saturated / steps).tolist(),
                index_joint_margin_mean_rad=(index_joint_margin_sum / steps).tolist(),
                index_joint_near_limit_fraction=(index_joint_near_limit / steps).tolist(),
                fell=bool(done),
                physical_steps=steps,
            )
        )
    return scores


def evaluate_warp(actor, cfg, seeds=(1000, 1001), max_steps=None, varied=False):
    """Evaluate complete physical episodes in one Warp batch on the actor device."""
    from .mjlab_env import MjlabVectorEnv, _inverse_rotate

    device = next(actor.parameters()).device
    env_cfg = EnvConfig(**cfg["env"])
    layout = StateLayout(delay_steps=env_cfg.delay_steps)
    n = len(seeds)
    env = MjlabVectorEnv(n, env_cfg, seed=int(seeds[0]), device=str(device))
    env.reset(tensor=True)
    if varied:
        generator = torch.Generator(device=device).manual_seed(int(seeds[0]))
        joints = (env.reference_q + 0.003 * torch.randn((n, 20), generator=generator, device=device)).clamp(
            env.limits[:, 0], env.limits[:, 1]
        )
        env.sim.data.qpos[:, env.qidx] = joints
        env.target, env.filtered = joints.clone(), joints.clone()
        env.delay = joints[:, None].expand(-1, env.cfg.delay_steps + 1, -1).clone()
        env.sim.data.ctrl[:] = joints
        env.command[:, 0] = 0.03 + 0.04 * torch.rand(n, generator=generator, device=device)
        env.sim.forward()
        env.history = env._frame()[:, None].repeat(1, env.cfg.history, 1)
    obs, _ = env._outputs(tensor=True)
    first = env.sim.data.qpos[:, :3].clone()
    forward = _inverse_rotate(
        torch.cat((env._control_quat()[:, :1], -env._control_quat()[:, 1:]), -1),
        torch.tensor([1., 0., 0.], device=device).expand(n, -1),
    )
    forward[:, 2] = 0
    forward = torch.nn.functional.normalize(forward, dim=-1)
    command = env.command[:, 0].clone()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    fell = torch.zeros_like(alive)
    steps = torch.zeros(n, device=device)
    reward_sum = torch.zeros_like(steps)
    position = first.clone()
    forbidden = torch.zeros_like(steps)
    force_sum = torch.zeros((n, 5), device=device)
    loaded_sum = torch.zeros_like(force_sum)
    contact_sum = torch.zeros_like(force_sum)
    control_velocity_sum = torch.zeros_like(steps)
    physical_steps = 0
    with torch.no_grad():
        for _ in range(max_steps or round(env.cfg.episode_seconds / env.cfg.control_dt)):
            action = actor(obs)
            next_obs, state, reward_t, terminated, truncated, components = env.step(action, tensor=True)
            mask = alive.float()
            reward_sum += mask * reward_t
            steps += mask
            forbidden += mask * ((components["palm"] < 0) | (components["other"] < 0)).float()
            forces = state[:, layout.tip_force]
            force_sum += mask[:, None] * forces
            loaded_sum += mask[:, None] * (forces >= 0.15).float()
            contact_sum += mask[:, None] * state[:, layout.contact]
            control_velocity_sum += mask * _inverse_rotate(env._control_quat(), env.sim.data.qvel[:, :3])[:, 0]
            position = torch.where(alive[:, None], env.sim.data.qpos[:, :3], position)
            fell |= alive & terminated
            ended = alive & (terminated | truncated)
            alive &= ~ended
            physical_steps += 1
            if bool(ended.any()):
                reset_obs, _ = env.reset_done(ended, tensor=True)
                obs = torch.where(ended[:, None], reset_obs, next_obs)
            else:
                obs = next_obs
            if not bool(alive.any()):
                break
    distance = ((position - first) * forward).sum(-1)
    packed = torch.cat((
        reward_sum[:, None], steps[:, None], distance[:, None], forbidden[:, None],
        control_velocity_sum[:, None], fell.float()[:, None], command[:, None],
        force_sum, loaded_sum, contact_sum,
    ), -1).cpu().numpy()
    scores = []
    for i, seed in enumerate(seeds):
        row = packed[i]
        duration = max(row[1], 1)
        scores.append(dict(
            seed=seed, return_=float(row[0]), steps=int(row[1]),
            forward_distance=float(row[2]),
            projected_forward_speed=float(row[2] / (duration * env.cfg.control_dt)),
            forbidden_contact_steps=int(row[3]),
            command_forward_velocity=float(row[4] / duration),
            fell=bool(row[5]), command_forward=float(row[6]), varied=varied,
            tip_normal_force_mean_n=(row[7:12] / duration).tolist(),
            load_bearing_fraction=(row[12:17] / duration).tolist(),
            geometric_contact_fraction=(row[17:22] / duration).tolist(),
            physical_steps=physical_steps,
        ))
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
    fingerprints = artifact_hashes(cfg)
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
    tensor_mode = backend == "mjlab_warp" and cfg["method"] == "dmo"
    if tensor_mode and (learner_device.type != "cuda" or env.device != learner_device):
        raise RuntimeError("Warp DMO requires matching CUDA simulation and learner devices")
    obs_np, state_np = env.reset()
    if tensor_mode:
        obs_np, state_np = env._outputs(tensor=True)
    exploration_state = (
        torch.zeros((n, 20), device=learner_device) if tensor_mode
        else np.zeros((n, 20), dtype=np.float32)
    )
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
    if not resume and cfg.get("pretrained_world_model"):
        pretrained_path = Path(cfg["pretrained_world_model"])
        if pretrained_path.is_dir():
            pretrained_path = pretrained_path / "checkpoint.pt"
        pretrained = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        if pretrained.get("dynamics_version") != DYNAMICS_VERSION:
            raise ValueError("pretrained world model uses a different dynamics version")
        if (pretrained.get("stance_sha256"), pretrained.get("mjcf_sha256")) != (
            fingerprints["stance_sha256"], fingerprints["mjcf_sha256"]
        ):
            raise ValueError("pretrained world model uses a different stance or MJCF")
        dynamics.load_state_dict(pretrained["dynamics"])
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
        yaw_weight=env_cfg.yaw_weight,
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
    dmo = DmoTrainer(
        bptt, env_cfg, batch_size=int(cfg.get("actor_batch_size", 8)),
        backend=backend, sim_device=cfg.get("sim_device", "cuda:0"),
    ) if cfg["method"] == "dmo" else None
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
    replay = make_buffer(
        n, int(cfg.get("replay_capacity", 2048)), env.obs_dim, env.state_dim,
        device=str(learner_device) if tensor_mode else "cpu",
        nv=env.reference.model.nv,
    )
    jacobian_pool = None
    if cfg.get("jacobian_labels"):
        with np.load(cfg["jacobian_labels"]) as labels, np.load(cfg["jacobian_experience"]) as experience:
            metadata = json.loads(str(experience["metadata"]))
            if (metadata.get("stance_sha256"), metadata.get("mjcf_sha256")) != (
                fingerprints["stance_sha256"], fingerprints["mjcf_sha256"]
            ):
                raise ValueError("Jacobian experience uses incompatible physical assets")
            valid = experience["valid"].reshape(-1)
            states = experience["state"].reshape(-1, L.dim)[valid]
            actions = experience["action"].reshape(-1, 20)[valid]
            stable = labels["stable"] & (np.linalg.norm(labels["derivative"], axis=1) <= 0.5)
            ids = labels["index"][stable]
            if not len(ids) or np.max(ids) >= len(states):
                raise ValueError("no valid physical Jacobian labels")
            label_meta = json.loads(str(labels["metadata"]))
            if label_meta["source_count"] != len(states):
                raise ValueError("Jacobian labels do not match physical experience")
            jacobian_pool = (
                torch.as_tensor(states[ids].copy(), device=learner_device),
                torch.as_tensor(actions[ids].copy(), device=learner_device),
                torch.as_tensor(labels["direction"][stable].copy(), device=learner_device),
                torch.as_tensor(labels["derivative"][stable].copy(), device=learner_device),
                float(label_meta["epsilon_effective_rad"]),
            )
    root = Path(result_root or ROOT / "outputs/runs")
    if resume:
        run_dir = root / resume
        checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
        if checkpoint.get("dynamics_version") != DYNAMICS_VERSION:
            raise ValueError("checkpoint uses incompatible world-model physics; start a new run")
        if checkpoint.get("artifact_hashes") != fingerprints:
            raise ValueError("checkpoint posture, MJCF or configuration hashes differ")
        if checkpoint["config"] != cfg or checkpoint["seed"] != seed:
            raise ValueError("resume config or seed mismatch")
        actor.load_state_dict(checkpoint["actor"])
        bptt.horizon = checkpoint.get("policy_horizon", bptt.horizon)
        critic.load_state_dict(checkpoint["critic"])
        dynamics.load_state_dict(checkpoint["dynamics"])
        wm.optimizer.load_state_dict(checkpoint["wm_optimizer"])
        bptt.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        bptt.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        ppo.optimizer.load_state_dict(checkpoint["ppo_optimizer"])
        ppo.log_std.data.copy_(checkpoint["ppo_log_std"])
        replay._storage = checkpoint["replay_storage"].to(replay.device)
        replay._step, replay.num_transitions = checkpoint["replay_step"], checkpoint["replay_count"]
        if "env_snapshot" not in checkpoint:
            raise ValueError("checkpoint lacks the physical controller snapshot")
        obs_np, state_np = env.restore(checkpoint["env_snapshot"])
        if tensor_mode:
            obs_np, state_np = env._outputs(tensor=True)
        exploration_state = checkpoint.get("exploration_state", exploration_state)
        if tensor_mode:
            exploration_state = torch.as_tensor(exploration_state, device=learner_device)
        torch.set_rng_state(checkpoint["torch_rng"])
        if learner_device.type == "cuda" and checkpoint.get("cuda_rng_states") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        np.random.set_state(checkpoint["numpy_rng"])
        start_iteration = checkpoint["iteration"] + 1
        physical_steps = checkpoint["physical_steps"]
        imagined_steps = checkpoint["imagined_steps"]
        physical_gradient_steps = checkpoint.get("physical_gradient_steps", 0)
        actor_updates = checkpoint.get("actor_updates", 0)
        evaluation_physical_steps = checkpoint.get("evaluation_physical_steps", 0)
        best_score = checkpoint.get("best_score", float("-inf"))
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        run_dir = root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        start_iteration = physical_steps = imagined_steps = evaluation_physical_steps = 0
        physical_gradient_steps = 0
        actor_updates = 0
        best_score = float("-inf")
    (run_dir / "config.json").write_text(json.dumps(dict(config=cfg, seed=seed, artifact_hashes=fingerprints), indent=2))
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
    if method not in {"dwm", "dmo", "ppo", "wm"}:
        raise ValueError(f"unknown method {method}")

    def save_checkpoint(iteration, name="checkpoint.pt"):
        atomic_save(
            dict(
                config=cfg,
                seed=seed,
                iteration=iteration,
                physical_steps=physical_steps,
                evaluation_physical_steps=evaluation_physical_steps,
                imagined_steps=imagined_steps,
                physical_gradient_steps=physical_gradient_steps,
                actor_updates=actor_updates,
                policy_horizon=bptt.horizon,
                best_score=best_score,
                actor=actor.state_dict(),
                critic=critic.state_dict(),
                dynamics=dynamics.state_dict(),
                dynamics_version=DYNAMICS_VERSION,
                artifact_hashes=fingerprints,
                wm_optimizer=wm.optimizer.state_dict(),
                actor_optimizer=bptt.actor_optimizer.state_dict(),
                critic_optimizer=bptt.critic_optimizer.state_dict(),
                ppo_optimizer=ppo.optimizer.state_dict(),
                ppo_log_std=ppo.log_std.detach(),
                replay_storage=replay._storage,
                replay_step=replay._step,
                replay_count=replay.num_transitions,
                env_snapshot=env.snapshot(),
                exploration_state=exploration_state,
                torch_rng=torch.get_rng_state(),
                cuda_rng_states=torch.cuda.get_rng_state_all()
                if learner_device.type == "cuda"
                else None,
                numpy_rng=np.random.get_state(),
            ),
            run_dir / name,
        )
        if checkpoint_callback is not None:
            checkpoint_callback()

    if not resume:
        baseline = (evaluate_warp if tensor_mode else evaluate)(actor, cfg, seeds=(1000, 1001, 1002), varied=True)
        evaluation_physical_steps += sum(x["physical_steps"] for x in baseline)
        best_score = float(np.mean([
            x["forward_distance"] - 0.2 * x["fell"] - 0.02 * x["forbidden_contact_steps"]
            for x in baseline
        ]))
        (run_dir / "baseline_evaluation.json").write_text(json.dumps(baseline, indent=2) + "\n")
        save_checkpoint(-1, "initial_checkpoint.pt")
        save_checkpoint(-1, "best_checkpoint.pt")
    best_actor_state = copy.deepcopy(actor.state_dict())
    best_actor_optimizer_state = copy.deepcopy(bptt.actor_optimizer.state_dict())
    if resume and (run_dir / "best_checkpoint.pt").exists():
        best_payload = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        best_actor_state = best_payload["actor"]
        best_actor_optimizer_state = best_payload["actor_optimizer"]

    last_iteration = last_checkpoint_iteration = start_iteration - 1
    for iteration in range(start_iteration, max_iters):
        if physical_steps >= max_steps or time.monotonic() - t0 >= max_seconds:
            break
        lift_weight = lift_weight_for_steps(cfg, physical_steps, n)
        env_cfg.lift_weight = lift_weight
        bptt.lift_weight = lift_weight
        if physical_steps < int(cfg.get("normalizer_freeze_steps", 10**12)):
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
        action_absolute_total = np.zeros(20)
        action_saturation_total = np.zeros(20)
        tip_force_total = np.zeros(5)
        load_bearing_total = np.zeros(5)
        index_margin_total = np.zeros(4)
        completed_episodes = 0
        falls = 0
        if tensor_mode:
            gpu_totals = {
                key: torch.zeros((), device=learner_device) for key in
                ("contacts", "palm", "velocity", "command_velocity", "velocity_error",
                 "action_magnitude", "completed", "falls")
            }
            gpu_vectors = {key: torch.zeros(5 if key in {"tip_force", "load"} else 20, device=learner_device)
                           for key in ("tip_force", "load", "action_absolute", "action_saturation")}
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
                rho = float(cfg.get("exploration_rho", 0.0))
                if tensor_mode:
                    exploration_state = rho * exploration_state + np.sqrt(1 - rho**2) * torch.randn_like(exploration_state) * warmup_limit
                    action_t = exploration_state.clamp(-warmup_limit, warmup_limit)
                else:
                    exploration_state = rho * exploration_state + np.sqrt(1 - rho**2) * np.random.normal(
                        size=exploration_state.shape
                    ).astype(np.float32) * warmup_limit
                    action_t = torch.as_tensor(np.clip(exploration_state, -warmup_limit, warmup_limit), device=learner_device)
                logp_t = torch.zeros(n, device=learner_device)
            else:
                with torch.no_grad():
                    action_t = actor(obs_t)
                    if method in {"dwm", "dmo"} and cfg.get("exploration_std", 0) > 0:
                        rho = float(cfg.get("exploration_rho", 0.0))
                        noise = torch.randn_like(exploration_state) if tensor_mode else np.random.normal(
                            size=exploration_state.shape
                        ).astype(np.float32)
                        exploration_state = rho * exploration_state + np.sqrt(1 - rho**2) * noise * float(cfg["exploration_std"])
                        action_t = torch.clamp(action_t + torch.as_tensor(exploration_state, device=learner_device), -1, 1)
                logp_t = torch.zeros(n, device=learner_device)
            if backend == "mjlab_warp":
                warmstart = env.sim.data.qacc_warmstart.clone().to(replay.device)
                env_steps = env.steps.clone().to(replay.device)
            else:
                warmstart = torch.as_tensor(np.stack([e.data.qacc_warmstart for e in env.envs]).copy())
                env_steps = torch.as_tensor(np.array([e.steps for e in env.envs], dtype=np.int32))
            if tensor_mode:
                next_obs, next_state, reward_np, terminated, truncated, infos = env.step(
                    action_t.detach(), tensor=True
                )
            else:
                next_obs, next_state, reward_np, terminated, truncated, infos = env.step(
                    action_t.detach().cpu().numpy()
                )
            train_reward = reward_np.clone() if tensor_mode else reward_np.copy()
            if method == "ppo" and truncated.any():
                with torch.no_grad():
                    bootstrap = critic(
                        torch.as_tensor(next_state[truncated], device=learner_device)
                    )
                train_reward[truncated] += cfg.get("gamma", 0.99) * bootstrap.cpu().numpy()
            td = TensorDict(
                dict(
                    state=state_t.detach() if tensor_mode else state_t.detach().cpu(),
                    next_state=next_state.detach() if tensor_mode else torch.as_tensor(next_state.copy()),
                    obs=obs_t.detach() if tensor_mode else obs_t.detach().cpu(),
                    action=action_t.detach() if tensor_mode else action_t.detach().cpu(),
                    warmstart=warmstart,
                    env_steps=env_steps,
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
            if tensor_mode:
                physical_rewards.append(reward_np.detach())
                contacts = next_state[:, L.contact]
                forces = next_state[:, L.tip_force]
                gpu_totals["contacts"] += contacts.sum()
                gpu_totals["palm"] += next_state[:, L.palm_contact].sum()
                gpu_totals["velocity"] += next_state[:, L.qvel.start].sum()
                from .mjlab_env import _inverse_rotate
                control_v = _inverse_rotate(env._control_quat(), env.sim.data.qvel[:, :3])
                gpu_totals["command_velocity"] += control_v[:, 0].sum()
                gpu_totals["velocity_error"] += (control_v[:, :2] - env.command[:, :2]).norm(dim=-1).sum()
                gpu_totals["action_magnitude"] += action_t.norm(dim=-1).sum()
                gpu_totals["completed"] += (terminated | truncated).sum()
                gpu_totals["falls"] += terminated.sum()
                gpu_vectors["tip_force"] += forces.sum(0)
                gpu_vectors["load"] += (forces >= 0.15).sum(0)
                gpu_vectors["action_absolute"] += action_t.abs().sum(0)
                gpu_vectors["action_saturation"] += (action_t.abs() >= 0.95).sum(0)
                for name, value in infos.items():
                    component_totals[name] = component_totals.get(name, torch.zeros((), device=learner_device)) + value.sum()
            else:
                physical_rewards.extend(reward_np.tolist())
            commands = env.commands if not tensor_mode else None
            for j, info in enumerate(infos if not tensor_mode else []):
                for name, value in info["components"].items():
                    component_totals[name] = component_totals.get(name, 0.0) + float(value)
                fingertip_contact_total += float(np.sum(info["contacts"]))
                tip_force_total += info["tip_forces_n"]
                load_bearing_total += info["tip_forces_n"] >= 0.15
                palm_contact_total += int(info["palm_contact"])
                forward_velocity_total += float(info["velocity"][0])
                command_forward_velocity_total += float(info["control_velocity"][0])
                velocity_error_total += float(
                    np.linalg.norm(info["control_velocity"][:2] - commands[j, :2])
                )
                action_np = action_t[j].detach().cpu().numpy()
                action_magnitude_total += float(np.linalg.norm(action_np))
                action_absolute_total += np.abs(action_np)
                action_saturation_total += np.abs(action_np) >= 0.95
                if backend == "cpu":
                    q_index = env.envs[j].data.qpos[env.envs[j].qidx][4:8]
                    index_margin_total += np.minimum(
                        q_index - env.reference.limits[4:8, 0],
                        env.reference.limits[4:8, 1] - q_index,
                    )
                completed_episodes += int(terminated[j] or truncated[j])
                falls += int(terminated[j])
            done_mask = terminated | truncated
            if tensor_mode or done_mask.any():
                exploration_state[done_mask] = 0
                reset_obs, reset_state = env.reset_done(done_mask, tensor=tensor_mode) if tensor_mode else env.reset_done(done_mask)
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
        if tensor_mode:
            physical_rewards = torch.cat(physical_rewards).cpu().numpy().tolist()
            component_totals = {k: float(v) for k, v in component_totals.items()}
            fingertip_contact_total = float(gpu_totals["contacts"])
            palm_contact_total = float(gpu_totals["palm"])
            forward_velocity_total = float(gpu_totals["velocity"])
            command_forward_velocity_total = float(gpu_totals["command_velocity"])
            velocity_error_total = float(gpu_totals["velocity_error"])
            action_magnitude_total = float(gpu_totals["action_magnitude"])
            completed_episodes = int(gpu_totals["completed"])
            falls = int(gpu_totals["falls"])
            tip_force_total = gpu_vectors["tip_force"].cpu().numpy()
            load_bearing_total = gpu_vectors["load"].cpu().numpy()
            action_absolute_total = gpu_vectors["action_absolute"].cpu().numpy()
            action_saturation_total = gpu_vectors["action_saturation"].cpu().numpy()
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
            "physical_gradient_steps": physical_gradient_steps,
            "total_physical_interactions": physical_steps + physical_gradient_steps + evaluation_physical_steps,
            "actor_updates": actor_updates,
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
            "action_absolute_mean": (action_absolute_total / len(physical_rewards)).tolist(),
            "action_saturation_fraction": (action_saturation_total / len(physical_rewards)).tolist(),
            "tip_normal_force_mean_n": (tip_force_total / len(physical_rewards)).tolist(),
            "load_bearing_fraction": (load_bearing_total / len(physical_rewards)).tolist(),
            "index_joint_margin_mean_rad": (index_margin_total / len(physical_rewards)).tolist() if backend == "cpu" else None,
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
        elif method in {"dwm", "dmo", "wm"} and physical_steps >= cfg.get("warmup_steps", 128):
            wm_start = time.monotonic()
            replay_sampling_seconds = 0.0
            for _ in range(int(cfg.get("wm_batches", 2))):
                sample_start = time.monotonic()
                sample = (
                    replay.sample_contact_stratified(
                        int(cfg.get("wm_horizon", 1)), int(cfg.get("wm_batch_size", 32)), L
                    )
                    if cfg.get("wm_stratified_replay", False)
                    else replay.sample(
                        int(cfg.get("wm_horizon", 1)), int(cfg.get("wm_batch_size", 32))
                    )
                )
                replay_sampling_seconds += time.monotonic() - sample_start
                jacobian_batch = None
                if jacobian_pool is not None:
                    count = int(cfg.get("jacobian_label_batch_size", 32))
                    ids = torch.randint(len(jacobian_pool[0]), (count,), device=learner_device)
                    jacobian_batch = tuple(item[ids] for item in jacobian_pool[:4]) + (jacobian_pool[4],)
                stats.update(
                    wm.update(
                        sample["state"].to(learner_device),
                        sample["action"].to(learner_device),
                        sample["next_state"].to(learner_device),
                        limits,
                        jacobian_batch=jacobian_batch,
                        jacobian_weight=float(cfg.get("jacobian_weight", 0.0)),
                    )
                )
            stats["world_model_optimization_seconds"] = time.monotonic() - wm_start
            stats["replay_sampling_seconds"] = replay_sampling_seconds
            if method in {"dwm", "dmo"}:
                expected = int(cfg.get("actor_batch_size", 32)) * int(cfg.get("horizon", 8))
                if method == "dmo" or imagined_steps + expected <= max_imagined:
                    policy_start = time.monotonic()
                    actor_sample_start = time.monotonic()
                    start, stable_fraction = sample_actor_starts(
                        replay, L, int(cfg.get("actor_batch_size", 32)), env.reference.nominal_height
                    )
                    stats["actor_start_sampling_seconds"] = time.monotonic() - actor_sample_start
                    stats["stable_actor_start_fraction"] = stable_fraction
                    initial_state = start["state"].to(learner_device)
                    initial_obs = start["obs"].to(learner_device)
                    if method == "dmo":
                        stats.update(dmo.update(
                            initial_state, initial_obs, limits,
                            probe=iteration % int(cfg.get("policy_probe_interval", 10)) == 0,
                            warmstart=start["warmstart"].to(learner_device),
                            steps=start["env_steps"].to(learner_device),
                        ))
                        physical_gradient_steps += stats["physical_gradient_transitions"]
                        actor_updates += 1
                        stats["actor_updates"] = actor_updates
                        stats["total_physical_interactions"] = physical_steps + physical_gradient_steps + evaluation_physical_steps
                    else:
                        stats.update(bptt.update(initial_state, initial_obs, limits))
                        imagined_steps += stats["imagined_transitions"]
                    stats["imagined_steps"] = imagined_steps
                    stats["physical_gradient_steps"] = physical_gradient_steps
                    stats["policy_optimization_seconds"] = time.monotonic() - policy_start
                    stats["actor_updates_per_second"] = 1 / max(stats["policy_optimization_seconds"], 1e-9)
        if iteration % int(cfg.get("evaluation_interval", 10)) == 0:
            eval_start = time.monotonic()
            stats["evaluation"] = (evaluate_warp if tensor_mode else evaluate)(actor, cfg, seeds=(1000, 1001, 1002), varied=True)
            evaluation_physical_steps += sum(x["physical_steps"] for x in stats["evaluation"])
            stats["evaluation_physical_steps"] = evaluation_physical_steps
            stats["total_physical_interactions"] = physical_steps + physical_gradient_steps + evaluation_physical_steps
            stats["evaluation_seconds"] = time.monotonic() - eval_start
            score = float(np.mean([
                x["forward_distance"] - 0.2 * x["fell"] - 0.02 * x["forbidden_contact_steps"]
                for x in stats["evaluation"]
            ]))
            stats["physical_selection_score"] = score
            if score > best_score:
                best_score = score
                save_checkpoint(iteration, "best_checkpoint.pt")
                best_actor_state = copy.deepcopy(actor.state_dict())
                best_actor_optimizer_state = copy.deepcopy(bptt.actor_optimizer.state_dict())
            elif method == "dmo" and cfg.get("rollback_to_best", False) and score < best_score - 0.02:
                actor.load_state_dict(best_actor_state)
                bptt.actor_optimizer.load_state_dict(best_actor_optimizer_state)
                stats["policy_rollback_to_best"] = True
            if method == "dmo" and cfg.get("speed_gated_horizon", False) and all(not x["fell"] and x["forbidden_contact_steps"] == 0 for x in stats["evaluation"]):
                speed = float(np.mean([x["projected_forward_speed"] for x in stats["evaluation"]]))
                if speed >= 0.01:
                    bptt.horizon = min(int(cfg.get("max_horizon", 32)), 32)
                elif speed >= 0.005:
                    bptt.horizon = min(int(cfg.get("max_horizon", 32)), 16)
                elif speed >= 0.002:
                    bptt.horizon = min(int(cfg.get("max_horizon", 32)), 8)
            stats["policy_horizon"] = bptt.horizon
        if method == "dmo" and iteration >= int(cfg.get("horizon_32_after_iteration", 10**12)):
            bptt.horizon = min(32, int(cfg.get("max_horizon", 32)))
        hourly_rate = cfg.get("gpu_hourly_rate_usd") or os.environ.get("WUJI_GPU_HOURLY_RATE")
        if tensor_mode and iteration % int(cfg.get("evaluation_interval", 50)) == 0:
            sample = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False,
            )
            if sample.returncode == 0:
                utilization, used_mb = sample.stdout.splitlines()[0].split(",")[:2]
                stats["gpu_utilization_percent"] = float(utilization)
                stats["gpu_memory_used_mb_nvidia_smi"] = float(used_mb)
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

    # Preserve the final policy before evaluating it.
    save_checkpoint(last_iteration, "final_checkpoint.pt")

    # Evaluate the final policy using the same selection seeds.
    evaluation_fn = evaluate_warp if tensor_mode else evaluate

    final_evaluation = evaluation_fn(
        actor,
        cfg,
        seeds=(1000, 1001, 1002),
        varied=True,
    )

    evaluation_physical_steps += sum(
        x["physical_steps"] for x in final_evaluation
    )

    final_score = float(np.mean([
        x["forward_distance"]
        - 0.2 * x["fell"]
        - 0.02 * x["forbidden_contact_steps"]
        for x in final_evaluation
    ]))

    (run_dir / "final_evaluation.json").write_text(
        json.dumps(
            {
                "score": final_score,
                "episodes": final_evaluation,
            },
            indent=2,
        ) + "\n"
    )

    if final_score > best_score:
        best_score = final_score
        save_checkpoint(
            last_iteration,
            "best_checkpoint.pt",
        )

    if checkpoint_callback is not None:
        checkpoint_callback()

    if wandb_run is not None:
        wandb_run.finish()

    print(run_dir)
    return run_dir
