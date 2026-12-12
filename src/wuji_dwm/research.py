"""Physical motor-exploration pilots and component benchmarks (one world model)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from .env import CpuVectorEnv, EnvConfig
from .experience import (
    ExperienceWriter,
    atomic_json,
    capture,
    provenance,
    restore_cpu,
    split_for_seed,
    verify_experience,
)
from .exploration import MotorExplorer
from .models import StateLayout
from .physical import diagnostics


def make_env(cfg, n, seed):
    ec = EnvConfig(**cfg["env"])
    if cfg.get("sim_backend", "cpu") == "cpu":
        return CpuVectorEnv(n, ec, seed)
    from .mjlab_env import MjlabVectorEnv

    return MjlabVectorEnv(n, ec, seed, device=cfg.get("sim_device", "cuda:0"))


def collect_motor(cfg, path, seed=42, checkpoint_callback=None):
    """Bounded collection question: which controls/support events does each signal reach?"""
    from .runner import atomic_save

    n = int(cfg["num_envs"])
    steps = int(cfg["motor_steps_per_env"])
    env = make_env(cfg, n, seed)
    tensor_mode = hasattr(env, "sim")
    device = env.device if tensor_mode else torch.device("cpu")
    obs, state = env.reset(tensor=True) if tensor_mode else env.reset()
    state = torch.as_tensor(state, device=device)
    layout = StateLayout(delay_steps=env.cfg.delay_steps)
    explorer = MotorExplorer(
        n,
        env.cfg,
        env.reference.nominal_q,
        env.reference.limits,
        device=device,
        seed=seed,
        amplitude_range=tuple(cfg.get("motor_amplitude_range", [0.015, 0.12])),
        policy_fraction=0,
    )
    metadata = provenance(cfg, seed, cfg.get("sim_backend", "cpu"))
    metadata["geom_names"] = [
        mujoco.mj_id2name(env.reference.model, mujoco.mjtObj.mjOBJ_GEOM, i)
        for i in range(env.reference.model.ngeom)
    ]
    metadata["joint_names"] = [
        mujoco.mj_id2name(env.reference.model, mujoco.mjtObj.mjOBJ_JOINT, int(i))
        for i in env.reference.joint_ids
    ]
    metadata["controller"] = asdict(env.cfg)
    path = Path(path)
    resume_file = path / "collector.pt"
    writer = ExperienceWriter(
        path, metadata, chunk_steps=int(cfg.get("experience_chunk_steps", 32))
    )
    ids = torch.arange(n, device=device, dtype=torch.int64)
    episode = ids.clone()
    root_seed = ids + seed
    split = torch.tensor([split_for_seed(seed + i) for i in range(n)], device=device)
    start = 0
    if resume_file.exists():
        ck = torch.load(resume_file, map_location="cpu", weights_only=False)
        writer.recover_to(ck["transitions"])
        env.restore(ck["env"])
        explorer.load_state_dict(ck["explorer"])
        episode = ck["episode"].to(device)
        state = (
            env._outputs(tensor=True)[1]
            if tensor_mode
            else torch.as_tensor(np.stack([e.state() for e in env.envs]))
        )
        start = ck["step"]
    elif writer.manifest["transitions"]:
        writer.recover_to(0)
    t0 = time.monotonic()
    simulation_seconds = persistence_seconds = 0.0
    correlated_noise = torch.zeros(n, 20, device=device)
    if resume_file.exists():
        correlated_noise = ck.get("correlated_noise", correlated_noise).to(device)
    try:
        for t in range(start, steps):
            before = capture(env)
            action = explorer.actions(state, layout, warmup=True)
            if cfg.get("exploration_strategy", "motor") == "correlated":
                rho = float(cfg.get("exploration_rho", 0.94))
                scale = float(cfg.get("exploration_std", 0.12))
                correlated_noise = rho * correlated_noise + (
                    1 - rho**2
                ) ** 0.5 * scale * torch.randn(n, 20, device=device, generator=explorer.generator)
                action = correlated_noise.clamp(-env.cfg.action_limit, env.cfg.action_limit)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            sim_start = time.monotonic()
            result = env.step(action, tensor=True) if tensor_mode else env.step(action.numpy())
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            simulation_seconds += time.monotonic() - sim_start
            next_obs, next_state, reward, terminated, truncated, _ = result
            next_state = torch.as_tensor(next_state, device=device)
            terminated = torch.as_tensor(terminated, device=device)
            truncated = torch.as_tensor(truncated, device=device)
            record = dict(
                state=state,
                next_state=next_state,
                action=action,
                effective_ctrl=(
                    env.sim.data.ctrl.clone()
                    if tensor_mode
                    else torch.tensor(np.stack([e.data.ctrl for e in env.envs]))
                ),
                reward=torch.as_tensor(reward, device=device),
                terminated=terminated,
                truncated=truncated,
                episode_id=episode.clone(),
                step=before["steps"],
                root_seed=root_seed,
                split=split,
                strategy=explorer.mode.clone(),
                signal=explorer.signal.clone(),
                active_joints=explorer.mask.clone(),
                amplitude_rad=explorer.amplitude[:, 0].clone(),
                **{"pre_" + k: v for k, v in before.items()},
                **{"post_" + k: v for k, v in capture(env).items()},
                **diagnostics(env),
            )
            if cfg.get("exploration_strategy", "motor") == "correlated":
                record["strategy"] = torch.full_like(explorer.mode, 5)
                record["signal"] = torch.full_like(explorer.signal, 3)
                record["active_joints"] = torch.ones_like(explorer.mask)
                record["amplitude_rad"] = torch.zeros_like(explorer.amplitude[:, 0])
            persist_start = time.monotonic()
            writer.append(record)
            persistence_seconds += time.monotonic() - persist_start
            done = terminated | truncated
            correlated_noise[done] = 0
            explorer.reset(done)
            episode = torch.where(done, episode + n, episode)
            if tensor_mode:
                _, state = env.reset_done(done, tensor=True)
            else:
                obs_reset, state_reset = env.reset_done(done.numpy())
                state = next_state.clone()
                state[done] = torch.as_tensor(state_reset)[done]
            if (t + 1) % int(cfg.get("experience_checkpoint_steps", 128)) == 0 or t + 1 == steps:
                writer.flush()
                for pending in writer.pending:
                    pending.result()
                atomic_save(
                    dict(
                        env=env.snapshot(),
                        explorer=explorer.state_dict(),
                        episode=episode,
                        step=t + 1,
                        transitions=writer.manifest["transitions"],
                        correlated_noise=correlated_noise,
                    ),
                    resume_file,
                )
                if checkpoint_callback:
                    checkpoint_callback()
    finally:
        writer.close()
    report = verify_experience(path)
    report.update(
        steps_per_env=steps,
        seconds_per_env=steps * env.cfg.control_dt,
        simulation_seconds=simulation_seconds,
        persistence_staging_seconds=persistence_seconds,
        total_seconds=time.monotonic() - t0,
        physical_transitions_per_simulation_second=(steps - start)
        * n
        / max(simulation_seconds, 1e-9),
    )
    atomic_json(path / "collection_report.json", report)
    (path / "README.md").write_text(dataset_card(metadata))
    if checkpoint_callback:
        checkpoint_callback()
    return report


def dataset_card(metadata):
    return """---
license: mit
task_categories:
- robotics
---
# WUJI physical motor exploration

Private research data generated from `mi_postura_viable` using the ordinary
incremental, delayed, filtered joint-position controller. No demonstrations or
locomotion schedules. A single residual dynamics world model is the consumer.

`manifest.json` pins source, MJCF, calibrated and manual poses, dependencies,
simulator versions, seed, controller and configuration. Blocks are compressed
numeric NPZ arrays with axes [time, environment, ...], no pickle.
`state`/`next_state` follow `StateLayout` (qpos, qvel, target, filtered, delay,
previous action, command, phase, lift EMA, contact memory, tip geometry, contact
flags/forces, friction/gain). `pre_*` and `post_*` preserve exact simulator and
controller memories including observation history, warm-start, clock and steps.
`action` is proposed policy-space excitation, `effective_ctrl` is the delayed,
filtered actuator target in radians. Actions use joint/finger/pair/group/global
assignments and multisine/pulse/ramp/correlated signals. Assignments change at
episode boundaries. Both informative successes and failures are retained.

World coordinates: metres, seconds, radians, kilograms, newtons; quaternion wxyz.
Free-joint angular qvel uses the body frame. Contact forces and moments use world
orientation. `geom_slip_m_s` is load-weighted tangential contact-point speed.
Forces are measured at control-step endpoints; impulses integrated over physics
substeps are NOT available. Geom and joint names are in the manifest.

`split`: 0=train, 1=validation, 2=test, stable hash of root exploration seed.
All episodes descended from a lane seed stay in one split. Windows must stay in
one episode; current loader uses only windows contained in a block. Test data
must remain unused for model/architecture selection. Identical nominal starts
are intentional; exploration seeds/action sequences are independent.

Limitations: simulation only; no hardware calibration claim, no learned walking
claim, no certification of dynamic recoverability. Large contact discontinuities
must be identified when using finite differences. The support polygon alone is
not used as a viability condition. See validation/coverage reports alongside the
manifest; numerical integrity alone does not establish physical correctness.
"""


def verify_restoration(path, samples=16):
    """Replay saved transitions on their source backend, including controller memory."""
    verify_experience(path)
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    meta = manifest["metadata"]
    if (
        meta["mjcf_sha256"]
        != provenance(meta["config"], meta["seed"], meta["backend"])["mjcf_sha256"]
    ):
        raise ValueError("cannot restore experience from a different MJCF")
    if meta["backend"] != "cpu":
        # Restore one saved lane into a single-world Warp env; all tested states
        # remain physical states, with the original pre-step history and time.
        env = make_env(meta["config"], 1, meta["seed"])
    else:
        env = make_env(meta["config"], 1, meta["seed"]).reference
    errors, reward_errors, physical_count = [], [], 0
    rng = np.random.default_rng(771)
    for block in manifest["blocks"][:samples]:
        with np.load(path / block["file"]) as data:
            for _ in range(max(1, samples // len(manifest["blocks"]))):
                row = (
                    int(rng.integers(len(data["state"]))),
                    int(rng.integers(data["state"].shape[1])),
                )
                if meta["backend"] == "cpu":
                    restore_cpu(env, data, row)
                    result = env.step(data["action"][row])
                    predicted = result[1]
                    reward = result[2]
                else:
                    snapshot = env.snapshot()
                    for key in SNAPSHOT_PHYSICS:
                        snapshot["physical"][key] = data["pre_" + key][row][None].copy()
                    for key in snapshot["memory"]:
                        snapshot["memory"][key] = data["pre_" + key][row][None].copy()
                    env.restore(snapshot)
                    result = env.step(
                        torch.as_tensor(data["action"][row][None], device=env.device), tensor=True
                    )
                    predicted = result[1][0].cpu().numpy()
                    reward = float(result[2][0])
                errors.append(float(np.max(np.abs(predicted - data["next_state"][row]))))
                reward_errors.append(abs(reward - float(data["reward"][row])))
                physical_count += 1
    report = dict(
        samples=physical_count,
        max_state_error=max(errors),
        max_reward_error=max(reward_errors),
        backend=meta["backend"],
        passed=max(errors) < (1e-6 if meta["backend"] == "cpu" else 5e-3)
        and max(reward_errors) < 1e-5,
        verification_physical_interactions=physical_count,
    )
    atomic_json(path / "restoration_report.json", report)
    return report


SNAPSHOT_PHYSICS = ("qpos", "qvel", "qacc_warmstart", "time", "ctrl")


def coverage(path):
    """Report excitation, achieved joints and loaded-support transitions per strategy."""
    verify_experience(path)
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    layout = StateLayout(delay_steps=EnvConfig(**manifest["metadata"]["config"]["env"]).delay_steps)
    result = {}
    for block in manifest["blocks"]:
        with np.load(path / block["file"]) as d:
            for mode, name in enumerate((*MotorExplorer.MODES, "correlated_baseline")):
                mask = d["strategy"] == mode
                s, y = d["state"][mask], d["next_state"][mask]
                if not len(s):
                    continue
                item = result.setdefault(
                    name,
                    dict(
                        transitions=0,
                        falls=0,
                        forbidden=0,
                        support_patterns={},
                        support_transitions={},
                        joint_min=[float("inf")] * 20,
                        joint_max=[-float("inf")] * 20,
                        action_square_sum=[0.0] * 20,
                        effective_error_square_sum=[0.0] * 20,
                        finger_force_sum=[0.0] * 5,
                        loaded_sum=[0] * 5,
                        slip_load_sum=0.0,
                        normal_load_sum=0.0,
                    ),
                )
                before = (s[:, layout.contact] > 0.5) & (s[:, layout.tip_force] >= 0.15)
                loaded = (y[:, layout.contact] > 0.5) & (y[:, layout.tip_force] >= 0.15)
                weights = 2 ** np.arange(5)
                patterns = loaded @ weights
                changes = (before @ weights) * 32 + patterns
                for key, values in (
                    ("support_patterns", patterns),
                    ("support_transitions", changes),
                ):
                    unique, counts = np.unique(values, return_counts=True)
                    for value, count in zip(unique, counts):
                        item[key][str(value)] = item[key].get(str(value), 0) + int(count)
                item["transitions"] += len(s)
                item["falls"] += int(d["terminated"][mask].sum())
                item["forbidden"] += int(
                    (y[:, layout.palm_contact.start : layout.other_contact.stop] > 0.5)
                    .any(-1)
                    .sum()
                )
                item["joint_min"] = np.minimum(item["joint_min"], y[:, 7:27].min(0)).tolist()
                item["joint_max"] = np.maximum(item["joint_max"], y[:, 7:27].max(0)).tolist()
                for key, values in (
                    ("action_square_sum", d["action"][mask] ** 2),
                    ("effective_error_square_sum", (d["effective_ctrl"][mask] - s[:, 7:27]) ** 2),
                    ("finger_force_sum", y[:, layout.tip_force]),
                    ("loaded_sum", loaded),
                ):
                    item[key] = (np.array(item[key]) + values.sum(0)).tolist()
                normal = d["geom_normal_force"][mask]
                item["slip_load_sum"] += float((normal * d["geom_slip_m_s"][mask]).sum())
                item["normal_load_sum"] += float(normal.sum())
    for item in result.values():
        n = item["transitions"]
        item["joint_range_rad"] = (np.array(item["joint_max"]) - item["joint_min"]).tolist()
        item["action_rms"] = np.sqrt(np.array(item.pop("action_square_sum")) / n).tolist()
        item["effective_error_rms_rad"] = np.sqrt(
            np.array(item.pop("effective_error_square_sum")) / n
        ).tolist()
        item["mean_finger_force_n"] = (np.array(item.pop("finger_force_sum")) / n).tolist()
        item["loaded_fraction"] = (np.array(item.pop("loaded_sum")) / n).tolist()
        item["load_weighted_slip_m_s"] = item.pop("slip_load_sum") / max(
            item.pop("normal_load_sum"), 1e-12
        )
    atomic_json(path / "coverage_report.json", result)
    return result


def benchmark(cfg, output):
    """Measure simulation, replay, WM and BPTT separately; never claim learning."""
    import gc
    import subprocess

    from tensordict import TensorDict

    from .kinematics import DifferentiableFingertips
    from .learners import BpttTrainer, WorldModelTrainer
    from .models import Actor, Critic, Dynamics
    from .runner import make_buffer

    if not torch.cuda.is_available():
        raise RuntimeError("H100 benchmark requires CUDA")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(
        metadata=provenance(cfg, 42, "mjlab_warp"),
        gpu=torch.cuda.get_device_name(0),
        experiments=[],
    )
    for n in cfg.get("benchmark_num_envs", [2048, 4096, 8192, 16384]):
        row = {"num_envs": n}
        env = replay = explorer = dynamics = actor = critic = wm = bptt = None
        try:
            torch.cuda.reset_peak_memory_stats()
            init = time.monotonic()
            env = make_env(cfg, n, 42)
            obs, state = env._outputs(tensor=True)
            device = env.device
            layout = StateLayout(delay_steps=env.cfg.delay_steps)
            explorer = MotorExplorer(
                n,
                env.cfg,
                env.reference.nominal_q,
                env.reference.limits,
                device=device,
                seed=42,
                policy_fraction=0,
            )
            replay = make_buffer(
                n,
                int(cfg.get("benchmark_replay_capacity", 128)),
                env.obs_dim,
                env.state_dim,
                device=device,
            )
            row["initialization_seconds"] = time.monotonic() - init
            for t in range(8):
                action = explorer.actions(state, layout, warmup=True)
                obs, state, *_ = env.step(action, tensor=True)
            torch.cuda.synchronize()
            begin = time.monotonic()
            sim_seconds = replay_seconds = 0.0
            steps = int(cfg.get("benchmark_control_steps", 32))
            for _ in range(steps):
                action = explorer.actions(state, layout, warmup=True)
                warmstart, env_steps = env.sim.data.qacc_warmstart.clone(), env.steps.clone()
                torch.cuda.synchronize()
                begin_sim = time.monotonic()
                no, ns, _, done, trunc, _ = env.step(action, tensor=True)
                torch.cuda.synchronize()
                sim_seconds += time.monotonic() - begin_sim
                begin_replay = time.monotonic()
                replay.insert(
                    TensorDict(
                        dict(
                            state=state,
                            next_state=ns,
                            obs=obs,
                            action=action,
                            warmstart=warmstart,
                            env_steps=env_steps,
                            terminated=done,
                            truncated=trunc,
                        ),
                        batch_size=[n],
                    )
                )
                torch.cuda.synchronize()
                replay_seconds += time.monotonic() - begin_replay
                explorer.reset(done | trunc)
                obs, state = env.reset_done(done | trunc, tensor=True)
            torch.cuda.synchronize()
            row.update(
                collection_seconds=time.monotonic() - begin,
                simulation_seconds=sim_seconds,
                replay_insert_seconds=replay_seconds,
                physical_interactions=n * (8 + steps),
                physical_transitions_per_second=n * steps / sim_seconds,
                collection_transitions_per_second=n * steps / (time.monotonic() - begin),
                cuda_graphs=env.sim.use_cuda_graph,
            )
            dynamics = Dynamics(
                layout,
                DifferentiableFingertips(env.reference.model, env.reference.tip_sites),
                tuple(cfg.get("model_hidden", [512, 512, 256])),
                reward_version=env.cfg.reward,
                control_offset=env.reference.control_offset,
                geometry_features=cfg.get("wm_geometry_features", True),
            ).to(device)
            if cfg.get("pretrained_world_model"):
                payload = torch.load(
                    cfg["pretrained_world_model"], weights_only=False, map_location=device
                )
                dynamics.load_state_dict(payload["dynamics"])
            wm = WorldModelTrainer(dynamics)
            actor = Actor(env.obs_dim, tuple(cfg.get("actor_hidden", [512, 256, 128]))).to(device)
            critic = Critic(env.state_dim, tuple(cfg.get("critic_hidden", [256, 128, 64]))).to(
                device
            )
            actor.norm.update(obs)
            critic.norm.update(state)
            begin_sample = time.monotonic()
            sample = replay.sample(
                int(cfg.get("wm_horizon", 4)), int(cfg.get("wm_batch_size", 1024))
            )
            torch.cuda.synchronize()
            row["replay_sampling_seconds"] = time.monotonic() - begin_sample
            for _ in range(2):
                wm.update(sample["state"], sample["action"], sample["next_state"], env.limits)
            torch.cuda.synchronize()
            begin_wm = time.monotonic()
            wm.update(sample["state"], sample["action"], sample["next_state"], env.limits)
            torch.cuda.synchronize()
            row["wm_update_seconds"] = time.monotonic() - begin_wm
            row["wm_transitions_per_second"] = (
                sample["action"].shape[0] * sample["action"].shape[1] / row["wm_update_seconds"]
            )
            bptt = BpttTrainer(
                actor,
                critic,
                dynamics,
                layout,
                torch.tensor(env.reference.nominal_tips, device=device, dtype=torch.float32),
                nominal_height=env.reference.nominal_height,
                nominal_q=env.reference_q,
                control_offset=env.control_offset,
                version=env.cfg.reward,
                horizon=int(cfg.get("horizon", 16)),
                progress_weight=env.cfg.progress_weight,
                effort_gain=torch.tensor(
                    env.reference.base_gain, device=device, dtype=torch.float32
                ),
                effort_limit=torch.tensor(
                    env.reference.model.actuator_forcerange.copy(),
                    device=device,
                    dtype=torch.float32,
                ),
            )
            starts = replay.sample(1, int(cfg.get("actor_batch_size", 512)))[:, 0]
            bptt.update(starts["state"], starts["obs"], env.limits)
            torch.cuda.synchronize()
            begin_pi = time.monotonic()
            stats = bptt.update(starts["state"], starts["obs"], env.limits)
            torch.cuda.synchronize()
            row["actor_update_seconds"] = time.monotonic() - begin_pi
            row["imagined_transitions_per_second"] = (
                stats["imagined_transitions"] / row["actor_update_seconds"]
            )
            row["imagined_interactions"] = 2 * stats["imagined_transitions"]
            row["actor_updates"] = 2
            row["peak_torch_memory_bytes"] = torch.cuda.max_memory_allocated()
            free, total = torch.cuda.mem_get_info()
            row["device_used_bytes"], row["device_total_bytes"] = total - free, total
            sample_smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            )
            row["nvidia_smi_single_sample"] = sample_smi.stdout.strip()
            row["status"] = "measured"
        except torch.cuda.OutOfMemoryError:
            row["status"] = "out_of_memory"
        finally:
            del env, replay, explorer, dynamics, actor, critic, wm, bptt
            gc.collect()
            torch.cuda.empty_cache()
        result["experiments"].append(row)
        atomic_json(output / "benchmark.json", result)
        print(json.dumps(row), flush=True)
    return result


def benchmark_kinematics(cfg):
    """Compare the two kinematics paths inside matched DMO updates on one GPU."""
    import copy
    from statistics import median

    from .kinematics import DifferentiableFingertips
    from .learners import BpttTrainer, DmoTrainer, WorldModelTrainer
    from .models import Actor, Critic, Dynamics

    torch.manual_seed(42)
    batch = int(cfg.get("actor_batch_size", 512))
    env = make_env(cfg, batch, 42)
    device, ref = env.device, env.reference
    layout = StateLayout(delay_steps=env.cfg.delay_steps)
    dtype = torch.float32
    fk = DifferentiableFingertips(ref.model, ref.tip_sites)
    model = Dynamics(
        layout,
        fk,
        tuple(cfg["model_hidden"]),
        reward_version=env.cfg.reward,
        control_offset=ref.control_offset,
        geometry_features=True,
    ).to(device)
    payload = torch.load(cfg["pretrained_world_model"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["dynamics"])
    actor = Actor(env.obs_dim, tuple(cfg["actor_hidden"])).to(device)
    critic = Critic(env.state_dim, tuple(cfg["critic_hidden"])).to(device)
    bptt = BpttTrainer(
        actor,
        critic,
        model,
        layout,
        torch.as_tensor(ref.nominal_tips, device=device, dtype=dtype),
        nominal_height=ref.nominal_height,
        nominal_q=env.reference_q,
        control_offset=env.control_offset,
        version=env.cfg.reward,
        horizon=8,
        progress_weight=env.cfg.progress_weight,
    )
    trainer = DmoTrainer(
        bptt, env.cfg, batch_size=batch, backend="mjlab_warp", sim_device=str(device)
    )
    wm = WorldModelTrainer(model)
    obs, state = env._outputs(tensor=True)
    explorer = MotorExplorer(batch, env.cfg, ref.nominal_q, ref.limits, device=device, seed=42)
    for _ in range(12):
        action = explorer.actions(state, layout, warmup=True)
        obs, state, *_ = env.step(action, tensor=True)
    start_obs, start_state = obs, state
    warmstart, steps = env.sim.data.qacc_warmstart.clone(), env.steps.clone()
    actions, states, successors = [], [], []
    for _ in range(4):
        action = explorer.actions(state, layout, warmup=True)
        states.append(state)
        actions.append(action)
        _, state, *_ = env.step(action, tensor=True)
        successors.append(state)
    training = [torch.stack(items, dim=1) for items in (states, actions, successors)]
    actor.norm.update(start_obs)
    critic.norm.update(start_state)
    modules = [actor, critic, model, wm.optimizer, bptt.actor_optimizer, bptt.critic_optimizer]
    saved = [copy.deepcopy(module.state_dict()) for module in modules]

    def trial(batched):
        for module, state_dict in zip(modules, saved):
            module.load_state_dict(state_dict)
        fk.batched_tips = batched
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        wm_stats = wm.update(*training, limits=env.limits)
        torch.cuda.synchronize()
        wm_seconds = time.monotonic() - started
        started = time.monotonic()
        dmo_stats = trainer.update(
            start_state, start_obs, env.limits, warmstart=warmstart, steps=steps
        )
        torch.cuda.synchronize()
        return dict(
            wm_seconds=wm_seconds,
            dmo_seconds=time.monotonic() - started,
            backward_seconds=dmo_stats["dmo_actor_backward_seconds"],
            actor_loss=dmo_stats["actor_loss"],
            grad_norm=dmo_stats["actor_grad_norm"],
            world_model_loss=wm_stats["world_model_loss"],
            peak_bytes=torch.cuda.max_memory_allocated(),
        )

    trial(False)
    trial(True)
    measurements = {"serial": [], "batched": []}
    for _ in range(3):
        for name, batched in (("serial", False), ("batched", True)):
            measurements[name].append(trial(batched))
    return dict(
        metadata=provenance(cfg, 42, "mjlab_warp"),
        gpu=torch.cuda.get_device_name(device),
        actor_batch=batch,
        actor_horizon=8,
        wm_batch=batch,
        wm_horizon=4,
        medians={
            name: {key: median(row[key] for row in rows) for key in rows[0]}
            for name, rows in measurements.items()
        },
        trials=measurements,
    )


def physical_parity(cfg, steps=48):
    """Compare GPU steps with CPU steps restored to the identical extended state."""
    from .env import WujiEnv
    from .physical import cpu_diagnostics, warp_diagnostics

    vector = make_env(cfg, 4, 33100)
    if not hasattr(vector, "sim") or vector.device.type != "cuda":
        raise ValueError("parity diagnostic requires GPU Warp")
    cpu = WujiEnv(vector.cfg, seed=33100)
    rng = np.random.default_rng(33100)
    action = np.zeros((4, 20), dtype=np.float32)
    maxima = dict(qpos=0.0, qvel=0.0, controller=0.0, reward=0.0, geom_force=0.0, com_velocity=0.0)
    contact_mismatches = total_contacts = replay_error = 0
    records = []
    for step_index in range(steps):
        before = capture(vector)
        action = 0.9 * action + 0.08 * rng.normal(size=action.shape).astype(np.float32)
        snapshot = cpu.snapshot()
        for name in before:
            value = before[name][0].cpu().numpy()
            snapshot[name] = value.item() if value.ndim == 0 else value.copy()
        cpu.restore(snapshot)
        cpu_next = cpu.step(action[0])
        obs, state, reward, terminated, truncated, _ = vector.step(
            torch.tensor(action, device=vector.device), tensor=True
        )
        first = state.clone()
        physical = warp_diagnostics(vector)
        a, b = state[0].cpu().numpy(), cpu_next[1]
        maxima["qpos"] = max(maxima["qpos"], float(np.max(np.abs(a[:27] - b[:27]))))
        maxima["qvel"] = max(maxima["qvel"], float(np.max(np.abs(a[27:53] - b[27:53]))))
        maxima["controller"] = max(
            maxima["controller"], float(np.max(np.abs(a[53:153] - b[53:153])))
        )
        maxima["reward"] = max(maxima["reward"], abs(float(reward[0]) - cpu_next[2]))
        cdiag = cpu_diagnostics(cpu)
        maxima["geom_force"] = max(
            maxima["geom_force"],
            float(
                np.max(
                    np.abs(
                        physical["geom_force_world"][0].cpu().numpy() - cdiag["geom_force_world"]
                    )
                )
            ),
        )
        maxima["com_velocity"] = max(
            maxima["com_velocity"],
            float(
                np.max(
                    np.abs(
                        physical["com_velocity_world"][0].cpu().numpy()
                        - cdiag["com_velocity_world"]
                    )
                )
            ),
        )
        layout = StateLayout(delay_steps=vector.cfg.delay_steps)
        differences = {
            "root_position_m": float(np.max(np.abs(a[:3] - b[:3]))),
            "root_quaternion": float(np.max(np.abs(a[3:7] - b[3:7]))),
            "joint_position_rad": float(np.max(np.abs(a[7:27] - b[7:27]))),
            "base_linear_velocity_m_s": float(np.max(np.abs(a[27:30] - b[27:30]))),
            "base_angular_velocity_rad_s": float(np.max(np.abs(a[30:33] - b[30:33]))),
            "joint_velocity_rad_s": float(np.max(np.abs(a[33:53] - b[33:53]))),
        }
        cpu_contact = b[layout.contact] > 0.5
        warp_contact = a[layout.contact] > 0.5
        cpu_loaded = cpu_contact & (b[layout.tip_force] >= 0.15)
        warp_loaded = warp_contact & (a[layout.tip_force] >= 0.15)
        records.append(
            dict(
                step=step_index,
                errors=differences,
                geometric_contact_agrees=bool(np.array_equal(cpu_contact, warp_contact)),
                loaded_contact_agrees=bool(np.array_equal(cpu_loaded, warp_loaded)),
                cpu_tip_forces=b[layout.tip_force].tolist(),
                warp_tip_forces=a[layout.tip_force].tolist(),
            )
        )
        contact_mismatches += int(np.sum((a[layout.contact] > 0.5) != (b[layout.contact] > 0.5)))
        total_contacts += 5
        # A physical branch can be repeated from identical GPU memories.
        replay_snapshot = vector.snapshot()
        for name in before:
            section = "physical" if name in SNAPSHOT_PHYSICS else "memory"
            replay_snapshot[section][name] = before[name].cpu().numpy()
        vector.restore(replay_snapshot)
        repeat = vector.step(torch.tensor(action, device=vector.device), tensor=True)
        replay_error = max(replay_error, float((first - repeat[1]).abs().max()))
        vector.reset_done(terminated | truncated, tensor=True)
    return dict(
        max_absolute_errors=maxima,
        geometric_contact_mismatches=contact_mismatches,
        geometric_contact_comparisons=total_contacts,
        gpu_restore_max_error=replay_error,
        physical_interactions=steps * (4 * 2 + 1),
        per_step=records,
        tolerances=dict(
            qpos=1e-4,
            qvel=5e-3,
            controller=1e-5,
            reward=1e-4,
            geom_force=5e-2,
            com_velocity=1e-3,
            gpu_restore=1e-4,
        ),
        passed=all(
            maxima[k] <= v
            for k, v in dict(
                qpos=1e-4,
                qvel=5e-3,
                controller=1e-5,
                reward=1e-4,
                geom_force=5e-2,
                com_velocity=1e-3,
            ).items()
        )
        and replay_error < 1e-4,
    )
