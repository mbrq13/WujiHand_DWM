"""Physical collection, online learning, evaluation, and atomic checkpoints."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from .env import MODEL, STANCE, CpuVectorEnv, EnvConfig, WujiEnv, quat_rotate_inverse
from .exploration import MotorExplorer, warmup_transitions
from .kinematics import DifferentiableFingertips
from .learners import BpttTrainer, DmoTrainer, PPORollout, PPOTrainer, WorldModelTrainer
from .models import DYNAMICS_VERSION, Actor, Critic, Dynamics, StateLayout
from .physical import contact_posture_summary
from .replay_buffer import FieldSpec, ReplayBuffer

ROOT = Path(__file__).resolve().parents[2]
RESUME_BUDGET_FIELDS = {
    "checkpoint_interval", "max_physical_steps", "max_iterations", "max_runtime_seconds",
    "max_imagined_transitions", "max_total_physical_interactions",
}
SCALING_FIELDS = {
    "num_envs", "replay_capacity", "rollout_steps", "actor_batch_size", "horizon", "max_horizon",
    "wm_batch_size", "wm_batches", "wm_horizon", "matmul_precision", "evaluation_interval",
    "wm_mlp_bf16", "compile_dynamics",
}


def resume_config_compatible(previous, current, phase=False):
    excluded = RESUME_BUDGET_FIELDS | ({
        "resume_phase", "hypothesis", "policy_probe_interval", "policy_probe_protocol",
        "policy_probe_scales", "policy_probe_graph", "validation_datasets", "cpu_audit_interval",
        "policy_probe_steps", "policy_probe_anchors", "policy_probe_combined",
    } if phase else set())
    if phase and current.get("resume_phase", {}).get("migrate"):
        excluded |= SCALING_FIELDS
    return {k: v for k, v in previous.items() if k not in excluded} == {
        k: v for k, v in current.items() if k not in excluded
    }


def artifact_hashes(cfg):
    stance = STANCE
    extra = {}
    if cfg.get("env", {}).get("crawl_phase"):
        from .crawl import CALIBRATION, URDF

        stance = CALIBRATION
        extra["urdf_sha256"] = hashlib.sha256(URDF.read_bytes()).hexdigest()
    return {
        **extra,
        "stance_sha256": hashlib.sha256(stance.read_bytes()).hexdigest(),
        "mjcf_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "dynamics_version": DYNAMICS_VERSION,
    }


def load_config(name):
    path = Path(name)
    if not path.exists() and not path.is_absolute() and path.parent == Path("."):
        path = ROOT / "configs/experiments" / (name if path.suffix else f"{name}.yaml")
    return _load_config_path(path.resolve(), ())


def _load_config_path(path, ancestors):
    import yaml

    if path in ancestors:
        raise ValueError(f"cyclic configuration inheritance: {path}")
    settings = yaml.safe_load(path.read_text())
    parent = settings.pop("extends", None)
    if parent is None:
        return settings
    base = _load_config_path((path.parent / parent).resolve(), (*ancestors, path))
    return (base | settings) | {"env": base["env"] | settings.get("env", {})}


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def make_buffer(num_envs, capacity, obs_dim, state_dim, device="cpu", nv=26, *, with_reward=False):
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
    if with_reward:
        schema["reward"] = FieldSpec()
    return ReplayBuffer(schema, capacity, num_envs, device=device)


def sample_actor_starts(replay, layout, count, nominal_height):
    """Use physically balanced replay states for the actor's short rollouts."""
    sample = replay.sample(1, count * 8)[:, 0]
    state = sample["state"]
    valid = (
        (state[..., layout.palm_contact].squeeze(-1) < 0.5)
        & (state[..., layout.other_contact].squeeze(-1) < 0.5)
        & (state[..., layout.qpos.start + 2] > nominal_height - 0.02)
        & (torch.linalg.vector_norm(state[..., layout.qvel.start + 3 : layout.qvel.start + 6], dim=-1) < 1.5)
    )
    # Half the starts emphasize viable physical states; the other half preserve
    # dynamic transfers, partial loss of support and recoverable failures.
    chosen = torch.nonzero(valid).flatten()[:count // 2]
    remaining = torch.ones(len(state), dtype=torch.bool, device=state.device)
    remaining[chosen] = False
    chosen = torch.cat((chosen, torch.nonzero(remaining).flatten()[:count - len(chosen)]))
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


def physical_selection_score(episodes):
    """Every complete, legal episode outranks any invalid episode, regardless of return."""
    if any(x["fell"] or x["forbidden_contact_steps"] or not x.get("completed_episode", False)
           or not np.isfinite(x["forward_distance"])
           for x in episodes):
        return -1000.0 - sum(x["forbidden_contact_steps"] + 100 * x["fell"] for x in episodes)
    return float(np.mean([np.clip(x["forward_distance"], -10, 10) for x in episodes]))


def evaluate(actor, cfg, seeds=(1000, 1001), max_steps=None, varied=False, detailed=False):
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
        previous_loaded = env._contact_details()[1] >= 0.15
        tip_bodies = env.model.site_bodyid[env.tip_sites]
        pad_axes = None if env.cfg.pad_axes_local is None else np.asarray(env.cfg.pad_axes_local)
        if pad_axes is not None:
            pad_axes = pad_axes / np.linalg.norm(pad_axes, axis=-1, keepdims=True)
        tilt_sum = np.zeros(5)
        non_nail = np.zeros(5)
        action_abs_sum = np.zeros(20)
        action_saturated = np.zeros(20)
        joint_margin_sum = np.zeros(20)
        joint_near_limit = np.zeros(20)
        tip_delta_squared = np.zeros((5, 3))
        tip_delta_sum = np.zeros((5, 3))
        longest_support = np.zeros(5, dtype=int)
        support_run = np.zeros(5, dtype=int)
        interval_distances = []
        term_sum = {}
        forbidden_substeps = 0
        geom_load = np.zeros(env.model.ngeom)
        geom_force = np.zeros((env.model.ngeom, 3))
        slip_load_sum = normal_load_sum = 0.0
        tracking_error_sum = 0.0
        max_tilt = 0.0
        with torch.no_grad():
            for _ in range(max_steps or round(env.cfg.episode_seconds / env.cfg.control_dt)):
                action = (
                    actor(torch.as_tensor(obs, device=actor_device)[None]).squeeze(0).cpu().numpy()
                )
                obs, _, r, done, trunc, info = env.step(action, audit_substeps=True)
                action_abs_sum += np.abs(action)
                action_saturated += np.abs(action) >= 0.95 * env.cfg.action_limit
                joints = env.data.qpos[env.qidx]
                margin = np.minimum(joints - env.limits[:, 0], env.limits[:, 1] - joints)
                joint_margin_sum += margin
                joint_near_limit += margin < 0.01
                tip_delta = env._tip_v() - (
                    env.footprint_ref if env.cfg.crawl_phase else env.nominal_tips
                )
                tip_delta_sum += tip_delta
                tip_delta_squared += tip_delta**2
                reward_sum += r
                steps += 1
                palm += int(info["palm_contact"])
                forbidden_substeps += info["forbidden_substeps"]
                forbidden_steps += int(info["other_contact"] or info["palm_contact"] or info["forbidden_substeps"] > 0)
                for name, value in info["components"].items():
                    term_sum[name] = term_sum.get(name, 0.) + env.cfg.control_dt * value
                force_sum += info["tip_forces_n"]
                loaded = info["tip_forces_n"] >= 0.15
                loaded_count += loaded
                geometric_count += info["contacts"]
                touchdown_count += loaded & ~previous_loaded
                previous_loaded = loaded
                if pad_axes is not None:
                    world_z = env.data.xmat[tip_bodies].reshape(5, 3, 3)[:, 2, :]
                    pad_tilt = np.degrees(np.arcsin(np.clip((world_z * pad_axes).sum(-1), -1, 1)))
                    tilt_sum += loaded * pad_tilt
                    non_nail += loaded & (pad_tilt < 64)
                support_run = np.where(loaded, support_run + 1, 0)
                longest_support = np.maximum(longest_support, support_run)
                command_velocity_sum += float(info["control_velocity"][0])
                tracking_error_sum += float(np.linalg.norm(info["control_velocity"][:2] - env.command[:2]))
                down = quat_rotate_inverse(env._control_quat(), np.array([0., 0., -1.]))
                max_tilt = max(max_tilt, float(np.linalg.norm(down[:2])))
                if detailed:
                    from .physical import cpu_diagnostics
                    physical = cpu_diagnostics(env)
                    geom_load += physical["geom_normal_force"]
                    geom_force += physical["geom_force_world"]
                    slip_load_sum += float((physical["geom_normal_force"] * physical["geom_slip_m_s"]).sum())
                    normal_load_sum += float(physical["geom_normal_force"].sum())
                distance = float(np.dot(info["position"] - first_position, forward_world))
                if steps % max(1, round(2 / env.cfg.control_dt)) == 0 or done or trunc:
                    interval_distances.append(distance)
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
                completed_episode=bool(trunc and not done),
                survival_seconds=steps * env.cfg.control_dt,
                velocity_tracking_error_mean=tracking_error_sum / steps,
                max_tilt_sine=max_tilt,
                success=bool(not varied and not done and trunc and forbidden_steps == 0
                             and env.cfg.episode_seconds == 20 and steps == 1000
                             and np.allclose(env.command, [0.05, 0, 0]) and distance >= 0.8
                             and len(interval_distances) == 10
                             and np.all(np.diff([0., *interval_distances]) > 0)),
                geom_normal_force_mean_n=(geom_load / steps).tolist() if detailed else None,
                geom_force_world_mean_n=(geom_force / steps).tolist() if detailed else None,
                load_weighted_slip_m_s=slip_load_sum / max(normal_load_sum, 1e-12) if detailed else None,
                palm_contact_rate=palm / steps,
                forbidden_contact_steps=forbidden_steps,
                forbidden_contact_substeps=forbidden_substeps,
                forward_distance_intervals_m=np.diff([0., *interval_distances]).tolist(),
                reward_components_return=term_sum,
                tip_normal_force_mean_n=(force_sum / steps).tolist(),
                load_bearing_fraction=(loaded_count / steps).tolist(),
                geometric_contact_fraction=(geometric_count / steps).tolist(),
                loaded_touchdowns=touchdown_count.astype(int).tolist(),
                action_absolute_mean=(action_abs_sum / steps).tolist(),
                action_saturation_fraction=(action_saturated / steps).tolist(),
                index_joint_margin_mean_rad=(joint_margin_sum[4:8] / steps).tolist(),
                index_joint_near_limit_fraction=(joint_near_limit[4:8] / steps).tolist(),
                joint_margin_mean_rad=(joint_margin_sum / steps).tolist(),
                joint_near_limit_fraction=(joint_near_limit / steps).tolist(),
                tip_offset_rms_v_m=np.sqrt(tip_delta_squared / steps).tolist(),
                tip_offset_mean_v_m=(tip_delta_sum / steps).tolist(),
                longest_loaded_support_s=(longest_support * env.cfg.control_dt).tolist(),
                five_finger_participation=bool(np.all((touchdown_count >= 3) & (loaded_count >= 0.05 * steps))),
                contact_posture=contact_posture_summary(
                    tilt_sum, non_nail, loaded_count, touchdown_count, steps
                ) if pad_axes is not None else None,
                fell=bool(done),
                physical_steps=steps,
            )
        )
    return scores


def evaluate_warp(actor, cfg, seeds=(1000, 1001), max_steps=None, varied=False, detailed=False):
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
    forbidden_substeps = torch.zeros_like(steps)
    force_sum = torch.zeros((n, 5), device=device)
    loaded_sum = torch.zeros_like(force_sum)
    contact_sum = torch.zeros_like(force_sum)
    control_velocity_sum = torch.zeros_like(steps)
    tracking_error = torch.zeros_like(steps)
    max_tilt = torch.zeros_like(steps)
    touchdown_count = torch.zeros_like(force_sum)
    previous_loaded = env._contact_details()[1] >= 0.15
    pad_axes = None if env_cfg.pad_axes_local is None else first.new_tensor(env_cfg.pad_axes_local)
    if pad_axes is not None:
        pad_axes = torch.nn.functional.normalize(pad_axes, dim=-1)
    tilt_sum, non_nail = torch.zeros_like(force_sum), torch.zeros_like(force_sum)
    support_run, longest_support = torch.zeros_like(force_sum), torch.zeros_like(force_sum)
    tip_delta_squared = first.new_zeros(n, 5, 3)
    tip_delta_sum = torch.zeros_like(tip_delta_squared)
    joint_margin_sum = first.new_zeros(n, 20)
    joint_near_limit = torch.zeros_like(joint_margin_sum)
    interval_positions = []
    term_sum = {}
    geom_load = torch.zeros((n, env.model.ngeom), device=device)
    slip_load = torch.zeros_like(steps)
    geom_force = torch.zeros(n, env.model.ngeom, 3, device=device)
    physical_steps = 0
    with torch.no_grad():
        for t in range(max_steps or round(env.cfg.episode_seconds / env.cfg.control_dt)):
            action = actor(obs)
            next_obs, state, reward_t, terminated, truncated, components = env.step(
                action, tensor=True, audit_substeps=True
            )
            mask = alive.float()
            reward_sum += mask * reward_t
            for name, value in components.items():
                if name != "forbidden_substeps":
                    term_sum[name] = term_sum.get(name, 0.) + mask * env.cfg.control_dt * value
            steps += mask
            substeps = components["forbidden_substeps"]
            forbidden_substeps += mask * substeps
            forbidden += mask * (
                (state[:, layout.palm_contact].flatten() > 0)
                | (state[:, layout.other_contact].flatten() > 0) | (substeps > 0)
            )
            forces = state[:, layout.tip_force]
            force_sum += mask[:, None] * forces
            loaded_sum += mask[:, None] * (forces >= 0.15).float()
            loaded = forces >= 0.15
            touchdown_count += mask[:, None] * (loaded & ~previous_loaded)
            previous_loaded = loaded
            support_run = (support_run + 1) * (loaded & alive[:, None])
            longest_support = torch.maximum(longest_support, support_run)
            tip_delta = env._tip_v() - (
                env.footprint_ref if env.cfg.crawl_phase else env.nominal_tips
            )
            tip_delta_sum += mask[:, None, None] * tip_delta
            tip_delta_squared += mask[:, None, None] * tip_delta.square()
            joints = state[:, layout.qpos][:, 7:]
            margin = torch.minimum(joints - env.limits[:, 0], env.limits[:, 1] - joints)
            joint_margin_sum += mask[:, None] * margin
            joint_near_limit += alive[:, None] & (margin < 0.01)
            if pad_axes is not None:
                world_z = env.sim.data.xmat[:, env.tip_bodies].reshape(n, 5, 3, 3)[:, :, 2]
                pad_tilt = torch.rad2deg(torch.asin((world_z * pad_axes).sum(-1).clamp(-1, 1)))
                tilt_sum += mask[:, None] * loaded * pad_tilt
                non_nail += alive[:, None] & loaded & (pad_tilt < 64)
            contact_sum += mask[:, None] * state[:, layout.contact]
            control_velocity_sum += mask * _inverse_rotate(env._control_quat(), env.sim.data.qvel[:, :3])[:, 0]
            tracking_error += mask * (_inverse_rotate(env._control_quat(), env.sim.data.qvel[:, :3])[:, :2] - env.command[:, :2]).norm(dim=-1)
            gravity = _inverse_rotate(env._control_quat(), env._down)
            max_tilt = torch.maximum(max_tilt, mask * gravity[:, :2].norm(dim=-1))
            if detailed:
                from .physical import warp_diagnostics
                physical = warp_diagnostics(env)
                geom_load += mask[:, None] * physical["geom_normal_force"]
                geom_force += mask[:, None, None] * physical["geom_force_world"]
                slip_load += mask * (physical["geom_normal_force"] * physical["geom_slip_m_s"]).sum(-1)
            position = torch.where(alive[:, None], env.sim.data.qpos[:, :3], position)
            if (t + 1) % max(1, round(2 / env.cfg.control_dt)) == 0:
                interval_positions.append(position)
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
    touchdowns = touchdown_count.cpu().numpy()
    tracking_errors, tilts = tracking_error.cpu().numpy(), max_tilt.cpu().numpy()
    substep_counts = forbidden_substeps.cpu().numpy()
    if not interval_positions or interval_positions[-1] is not position:
        interval_positions.append(position)
    interval_distances = torch.stack([((p - first) * forward).sum(-1) for p in interval_positions])
    interval_deltas = torch.diff(torch.cat((torch.zeros_like(steps)[None], interval_distances)), dim=0).T.cpu().numpy()
    reward_terms = {name: value.cpu().tolist() for name, value in term_sum.items()}
    supports = (longest_support * env.cfg.control_dt).cpu().numpy()
    tip_deviation = (tip_delta_squared / steps.clamp(min=1)[:, None, None]).sqrt().cpu().numpy()
    tip_offsets = (tip_delta_sum / steps.clamp(min=1)[:, None, None]).cpu().numpy()
    margins, near_limits = joint_margin_sum.cpu().numpy(), joint_near_limit.cpu().numpy()
    pad_tilts, planted = tilt_sum.cpu().numpy(), non_nail.cpu().numpy()
    loads, world_forces, slips = geom_load.cpu().numpy(), geom_force.cpu().numpy(), slip_load.cpu().numpy()
    for i, seed in enumerate(seeds):
        row = packed[i]
        duration = max(row[1], 1)
        scores.append(dict(
            seed=seed, return_=float(row[0]), steps=int(row[1]),
            forward_distance=float(row[2]),
            projected_forward_speed=float(row[2] / (duration * env.cfg.control_dt)),
            forbidden_contact_steps=int(row[3]),
            forbidden_contact_substeps=int(substep_counts[i]),
            forward_distance_intervals_m=interval_deltas[i].tolist(),
            reward_components_return={name: values[i] for name, values in reward_terms.items()},
            longest_loaded_support_s=supports[i].tolist(),
            tip_offset_rms_v_m=tip_deviation[i].tolist(),
            tip_offset_mean_v_m=tip_offsets[i].tolist(),
            joint_margin_mean_rad=(margins[i] / duration).tolist(),
            joint_near_limit_fraction=(near_limits[i] / duration).tolist(),
            five_finger_participation=bool(np.all((touchdowns[i] >= 3) & (row[12:17] >= 0.05 * row[1]))),
            contact_posture=contact_posture_summary(
                pad_tilts[i], planted[i], row[12:17], touchdowns[i], row[1]
            ) if pad_axes is not None else None,
            command_forward_velocity=float(row[4] / duration),
            fell=bool(row[5]), command_forward=float(row[6]), varied=varied,
            tip_normal_force_mean_n=(row[7:12] / duration).tolist(),
            load_bearing_fraction=(row[12:17] / duration).tolist(),
            geometric_contact_fraction=(row[17:22] / duration).tolist(),
            loaded_touchdowns=touchdowns[i].astype(int).tolist(),
            completed_episode=bool(not row[5] and row[1] >= round(env.cfg.episode_seconds / env.cfg.control_dt)),
            survival_seconds=float(row[1] * env.cfg.control_dt),
            velocity_tracking_error_mean=float(tracking_errors[i] / duration),
            max_tilt_sine=float(tilts[i]),
            success=bool(not varied and not row[5] and row[3] == 0 and row[1] == 1000
                         and env.cfg.episode_seconds == 20 and abs(row[6] - 0.05) < 1e-7
                         and row[2] >= 0.8 and len(interval_deltas[i]) == 10
                         and np.all(interval_deltas[i] > 0)),
            geom_normal_force_mean_n=(loads[i] / duration).tolist() if detailed else None,
            geom_force_world_mean_n=(world_forces[i] / duration).tolist() if detailed else None,
            load_weighted_slip_m_s=float(slips[i] / max(loads[i].sum(), 1e-12)) if detailed else None,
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
    run_name=None,
    stop_requested=None,
    training_deadline=None,
    checkpoint_seconds=None,
    profile_iterations=None,
    audit_checkpoint=None,
    poll_audit=None,
    profile_full_io=False,
):
    cfg = copy.deepcopy(config_name) if isinstance(config_name, dict) else load_config(config_name)
    method = cfg["method"]
    is_ppo = method == "ppo"
    physical_critic = method == "dwm" and bool(cfg.get("dwm_physical_critic", False))
    crawl = cfg["env"].get("crawl_phase")
    if crawl and (not is_ppo or cfg.get("ppo_initialize")):
        raise ValueError("crawl is a separate PPO protocol")
    if cfg.get("ppo_initialize") and not is_ppo:
        raise ValueError("actor-only PPO initialization requires method: ppo")
    if is_ppo:
        cfg.setdefault("ppo_action_distribution", "tanh_normal")
        if cfg["ppo_action_distribution"] != ("clipped_normal" if crawl else "tanh_normal"):
            raise ValueError("PPO distribution must match the environment interface")
        if cfg.get("pretrained_actor") or cfg.get("resume_phase"):
            raise ValueError("use explicit ppo_initialize for actor-only PPO transfer")
        if cfg.get("warmup_steps", 0):
            raise ValueError("PPO requires on-policy samples from the first rollout")
    phase = cfg.get("resume_phase") if resume is None else None
    migrate = bool(phase and phase.get("migrate"))
    managed = training_deadline is not None
    if backend_override is not None:
        cfg["sim_backend"] = backend_override
    evaluation_cfg = cfg
    if cfg.get("fixed_forward_evaluation", False):
        evaluation_cfg = cfg | {"env": cfg["env"] | {
            "task": "forward", "command": [0.05, 0., 0.], "episode_seconds": 20.,
            "domain_randomization": False,
        }}
    fingerprints = artifact_hashes(cfg)
    torch.set_float32_matmul_precision(cfg.get("matmul_precision", "highest"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.monotonic()
    env_cfg = EnvConfig(**cfg["env"])
    if not is_ppo and (env_cfg.body_tilt_weight or env_cfg.pad_tilt_weight):
        raise ValueError("the optional physical posture rewards are available for PPO training")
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
    tensor_mode = backend == "mjlab_warp"
    if tensor_mode and env.device != learner_device:
        raise RuntimeError("Warp training requires matching simulation and learner devices")
    obs_np, state_np = env.reset(tensor=True) if tensor_mode else env.reset()
    exploration_state = None if is_ppo else (
        torch.zeros((n, 20), device=learner_device) if tensor_mode
        else np.zeros((n, 20), dtype=np.float32)
    )
    L = StateLayout(delay_steps=env_cfg.delay_steps)
    warmup_required = warmup_transitions(cfg, n, env_cfg.control_dt)
    motor_explorer = MotorExplorer(
        n, env_cfg, env.reference.nominal_q, env.reference.limits,
        device=learner_device, seed=seed,
        amplitude_range=tuple(cfg.get("motor_amplitude_range", [0.015, 0.12])),
        policy_fraction=float(cfg.get("motor_policy_fraction", 0.25)),
        center_on_policy=bool(cfg.get("motor_center_on_policy", False)),
        support_excitation=bool(cfg.get("motor_support_excitation", False)),
    ) if not is_ppo and cfg.get("motor_exploration", False) else None
    if state_np.shape[-1] != L.dim + (20 + env.obs_dim if crawl else 0):
        raise ValueError(f"state layout {state_np.shape[-1]} != {L.dim}")
    actor = Actor(
        env.obs_dim,
        tuple(cfg.get("actor_hidden", [512, 256, 128])),
        squash_limit=env_cfg.action_limit if is_ppo and not crawl else None,
        clip_limit=env_cfg.action_limit if crawl else 1.0,
        elu=bool(crawl),
    ).to(learner_device)
    if not resume and not phase and cfg.get("pretrained_actor"):
        path = Path(cfg["pretrained_actor"])
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["config"].get("method") == "ppo":
            raise ValueError("model-based training cannot initialize from a PPO actor")
        source_env = EnvConfig(**payload["config"]["env"])
        for field in ("physics_dt", "control_dt", "action_scale", "action_limit", "filter_hz",
                      "delay_steps", "history"):
            if getattr(source_env, field) != getattr(env_cfg, field):
                raise ValueError(f"pretrained actor controller differs: {field}")
        actor.load_state_dict(payload["actor"])

    def critic_input(state):
        if not crawl:
            return state
        # Actor history, root pose and twist, applied joint torques, five normal forces.
        return torch.cat(
            (
                state[..., L.dim + 20 :],
                state[..., :7],
                state[..., L.qvel.start : L.qvel.start + 6],
                state[..., L.dim : L.dim + 20],
                state[..., L.tip_force],
            ),
            -1,
        )

    critic = Critic(
        env.obs_dim + 38 if crawl else env.state_dim,
        tuple(cfg.get("critic_hidden", [256, 128, 64])),
        elu=bool(crawl),
    ).to(learner_device)
    dynamics = wm = bptt = dmo = warp_verifier = None
    compilation_events = None
    compile_setup_seconds = 0.
    if not is_ppo:
        dynamics = Dynamics(
            L,
            DifferentiableFingertips(env.reference.model, env.reference.tip_sites),
            tuple(cfg.get("model_hidden", [512, 512, 256])),
            dt=env_cfg.control_dt,
            action_scale=env_cfg.action_scale,
            filter_hz=env_cfg.filter_hz,
            substep_coeff=(round(env_cfg.control_dt / env_cfg.physics_dt) + 1)
            / (2 * round(env_cfg.control_dt / env_cfg.physics_dt)),
            action_limit=env_cfg.action_limit,
            reward_version=env_cfg.reward,
            control_offset=env.reference.control_offset,
            geometry_features=cfg.get("wm_geometry_features", False),
        ).to(learner_device)
        dynamics.mlp_bf16 = bool(cfg.get("wm_mlp_bf16", False))
        if cfg.get("compile_dynamics", False):
            from torch._dynamo.utils import compilation_time_metrics

            compilation_events = compilation_time_metrics
            compile_started = time.monotonic()
            dynamics.compile(dynamic=False)
            compile_setup_seconds = time.monotonic() - compile_started
        if not resume and not phase and cfg.get("pretrained_world_model"):
            pretrained_path = Path(cfg["pretrained_world_model"])
            if pretrained_path.is_dir():
                pretrained_path = pretrained_path / "checkpoint.pt"
            expected_hash = cfg.get("artifact_sha256", {}).get("pretrained_world_model")
            if expected_hash:
                with pretrained_path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != expected_hash:
                        raise ValueError("pretrained world-model checksum differs")
            pretrained = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            if pretrained.get("dynamics_version") != DYNAMICS_VERSION:
                raise ValueError("pretrained world model uses a different dynamics version")
            hashes = pretrained.get("artifact_hashes", pretrained)
            if (hashes.get("stance_sha256"), hashes.get("mjcf_sha256")) != (
                fingerprints["stance_sha256"], fingerprints["mjcf_sha256"]
            ):
                raise ValueError("pretrained world model uses a different stance or MJCF")
            pretrained_cfg = pretrained.get("config", {})
            source_env = EnvConfig(**pretrained_cfg.get("env", {}))
            for field in ("physics_dt", "control_dt", "action_scale", "action_limit", "filter_hz", "delay_steps", "history", "reward", "domain_randomization"):
                if getattr(source_env, field) != getattr(env_cfg, field):
                    raise ValueError(f"pretrained controller differs: {field}")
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
            reward_config=env_cfg,
            bootstrap_weight=float(cfg.get("actor_bootstrap_weight", 1.0)),
            audit_actor_gradients=bool(cfg.get("audit_actor_gradients", False)),
            bootstrap_grad_ratio=cfg.get("actor_bootstrap_grad_ratio"),
            physical_critic=physical_critic,
        )
        dmo = DmoTrainer(
            bptt, env_cfg, batch_size=int(cfg.get("actor_batch_size", 8)),
            backend=backend, sim_device=cfg.get("sim_device", "cuda:0"),
            probe_protocol=cfg.get("policy_probe_protocol", "replay_short"),
            probe_scales=tuple(cfg.get("policy_probe_scales", (0., .25, .5, 1.))),
            probe_graph=bool(cfg.get("policy_probe_graph", False)),
            probe_steps=cfg.get("policy_probe_steps"),
            probe_anchors=tuple(cfg.get("policy_probe_anchors", ())),
            probe_combined=bool(cfg.get("policy_probe_combined", False)),
        ) if cfg["method"] == "dmo" else None
        warp_verifier = dmo.warp_verifier if dmo else None
        if cfg["method"] == "dwm" and cfg.get("policy_probe_protocol") == "warp_progress":
            if not tensor_mode:
                raise ValueError("warp_progress requires MuJoCo Warp")
            from .warp_probe import WarpPolicyVerifier

            warp_verifier = WarpPolicyVerifier(
                actor, env_cfg, env.device, tuple(cfg.get("policy_probe_scales", (0., .25, .5, 1.))),
                bool(cfg.get("policy_probe_graph", False)), cfg.get("policy_probe_steps"),
                tuple(cfg.get("policy_probe_anchors", ())), bool(cfg.get("policy_probe_combined", False)),
            )
    ppo = (
        PPOTrainer(
            actor,
            critic,
            lr=cfg.get("ppo_lr", 3e-4),
            gamma=cfg.get("gamma", 0.99),
            lam=cfg.get("lam", 0.95),
            clip=cfg.get("ppo_clip", 0.2),
            entropy=cfg.get("ppo_entropy", 0.005),
            grad_clip=cfg.get("grad_clip", 1.0),
            target_kl=cfg.get("ppo_target_kl"),
            lr_min=cfg.get("ppo_lr_min", 1e-5),
            lr_max=cfg.get("ppo_lr_max", 1e-2),
            action_limit=env_cfg.action_limit,
            critic_lr=cfg.get("ppo_critic_lr"),
            clipped_normal=bool(crawl),
        )
        if is_ppo
        else None
    )
    refinement = None
    if crawl == "adapt" and not resume:
        from .crawl import continue_base

        continue_base(cfg, seed, actor, critic, ppo, fingerprints)
    ppo_curriculum_offset = 0
    if is_ppo and cfg.get("ppo_initialize"):
        ppo_curriculum_offset = int(cfg["ppo_initialize"]["control_steps"])
        if ppo_curriculum_offset < 0:
            raise ValueError("PPO curriculum offset must be nonnegative")
        if not resume:
            from .ppo_refinement import load_initial_actor

            # PPOTrainer initializes normalizer buffers, so transfer after construction.
            refinement = load_initial_actor(actor, cfg, fingerprints)
            with torch.no_grad():
                ppo.log_std.fill_(cfg["ppo_initialize"]["log_std"])
    ppo_rollout = (
        PPORollout(
            torch.as_tensor(obs_np, device=learner_device),
            critic_input(torch.as_tensor(state_np, device=learner_device)),
            int(cfg.get("rollout_steps", 24)),
        )
        if is_ppo
        else None
    )
    replay = make_buffer(
        n, int(cfg.get("replay_capacity", 2048)), env.obs_dim, env.state_dim,
        device=str(learner_device) if tensor_mode else "cpu",
        nv=env.reference.model.nv, with_reward=physical_critic,
    ) if not is_ppo else None
    historical = None
    if not is_ppo and cfg.get("historical_experience"):
        from .experience import HistoricalReplay
        manifest = json.loads((Path(cfg["historical_experience"]) / "manifest.json").read_text())
        if manifest["metadata"].get("config", {}).get("method") == "ppo":
            raise ValueError("model-based training cannot use experience from a PPO run")
        historical = HistoricalReplay(
            cfg["historical_experience"], int(cfg.get("wm_horizon", 1)), seed=seed,
            expected={key: fingerprints[key] for key in ("stance_sha256", "mjcf_sha256", "dynamics_version")},
        )
    jacobian_pool = None
    if not is_ppo and cfg.get("jacobian_labels"):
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
    training_base = 0.
    if resume or phase:
        if phase:
            source = root / phase["run"] / phase.get("checkpoint", "checkpoint.pt")
            run_id = run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
            run_dir = root / run_id
            run_dir.mkdir(parents=True, exist_ok=managed)
        else:
            run_dir = root / resume
            source = run_dir / "checkpoint.pt"
        checkpoint = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
        if backend == "mjlab_warp" and checkpoint.get("execution_metadata", {}).get("warp_contact_aggregation_version") != 2:
            raise ValueError("checkpoint replay uses obsolete Warp contact aggregation")
        if not is_ppo and checkpoint.get("dynamics_version") != DYNAMICS_VERSION:
            raise ValueError("checkpoint uses incompatible world-model physics; start a new run")
        ignored_fingerprints = {"config_sha256", "dynamics_version"} if is_ppo else {"config_sha256"}
        old_fingerprints = {k: v for k, v in checkpoint.get("artifact_hashes", {}).items()
                            if k not in ignored_fingerprints}
        new_fingerprints = {k: v for k, v in fingerprints.items() if k not in ignored_fingerprints}
        if old_fingerprints != new_fingerprints:
            raise ValueError("checkpoint posture, MJCF or configuration hashes differ")
        if not resume_config_compatible(checkpoint["config"], cfg, phase=bool(phase)) or checkpoint["seed"] != seed:
            raise ValueError("resume config or seed mismatch")
        actor.load_state_dict(checkpoint["actor"])
        critic.load_state_dict(checkpoint["critic"])
        saved_replay = None
        if is_ppo:
            ppo.optimizer.load_state_dict(checkpoint["ppo_optimizer"])
            with torch.no_grad():
                ppo.log_std.copy_(checkpoint["ppo_log_std"])
        else:
            if not migrate or checkpoint["config"].get("horizon") == cfg.get("horizon"):
                bptt.horizon = checkpoint.get("policy_horizon", bptt.horizon)
            dynamics.load_state_dict(checkpoint["dynamics"])
            wm.optimizer.load_state_dict(checkpoint["wm_optimizer"])
            bptt.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            bptt.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            saved_replay = checkpoint.get("replay_storage")
            if saved_replay is None:
                raise ValueError("policy snapshot has no replay; resume a training checkpoint")
            replay.restore(saved_replay, checkpoint["replay_count"], checkpoint["replay_step"],
                           checkpoint.get("replay_lane_counts"), migrate=migrate)
        if "env_snapshot" not in checkpoint:
            raise ValueError("checkpoint lacks the physical controller snapshot")
        snapshot = checkpoint["env_snapshot"]
        previous_n = int(checkpoint["config"]["num_envs"])
        common = min(previous_n, n)
        if migrate and previous_n != n:
            if not tensor_mode:
                raise ValueError("changing the number of environments requires CUDA Warp")
            expanded = env.snapshot()
            for group in ("physical", "memory"):
                for field, values in expanded[group].items():
                    values[:common] = snapshot[group][field][:common]
            expanded["rng"] = snapshot["rng"]
            snapshot = expanded
        if tensor_mode:
            obs_np, state_np = env.restore(snapshot, tensor=True)
        else:
            obs_np, state_np = env.restore(snapshot)
        previous_exploration = checkpoint.get("exploration_state", exploration_state)
        if exploration_state is not None:
            exploration_state[:common] = previous_exploration[:common]
        torch.set_rng_state(checkpoint["torch_rng"])
        if learner_device.type == "cuda" and checkpoint.get("cuda_rng_states") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        np.random.set_state(checkpoint["numpy_rng"])
        if motor_explorer is not None:
            motor_explorer.load_state_dict(checkpoint["motor_explorer"], migrate=migrate)
        if historical is not None:
            historical.rng.bit_generator.state = checkpoint["historical_rng"]
        start_iteration = checkpoint["iteration"] + 1
        physical_steps = checkpoint["physical_steps"]
        imagined_steps = checkpoint["imagined_steps"]
        physical_gradient_steps = checkpoint.get("physical_gradient_steps", 0)
        policy_verification_steps = checkpoint.get("policy_verification_steps", 0)
        actor_updates = checkpoint.get("actor_updates", 0)
        critic_updates = checkpoint.get("physical_critic_updates", 0)
        evaluation_physical_steps = checkpoint.get("evaluation_physical_steps", 0)
        best_score = checkpoint.get("best_score", float("-inf"))
        control_steps = checkpoint.get("control_steps", physical_steps // previous_n)
        if resume:
            training_base = float(checkpoint.get("training_seconds", 0))
    else:
        run_id = run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        run_dir = root / run_id
        if managed and (run_dir / "config.json").is_file():
            prior_config = json.loads((run_dir / "config.json").read_text())
            if (prior_config["artifact_hashes"]["config_sha256"] != fingerprints["config_sha256"]
                    or prior_config["seed"] != seed):
                raise ValueError("existing incomplete run uses a different configuration or seed")
        run_dir.mkdir(parents=True, exist_ok=managed)
        start_iteration = physical_steps = imagined_steps = evaluation_physical_steps = 0
        physical_gradient_steps = 0
        policy_verification_steps = 0
        actor_updates = critic_updates = 0
        best_score = float("-inf")
        control_steps = 0
    from .experience import atomic_json, provenance
    from .campaign import read_json
    execution_metadata = provenance(cfg, seed, backend)
    if is_ppo and cfg.get("ppo_initialize"):
        execution_metadata["ppo_initialization"] = (
            checkpoint["execution_metadata"]["ppo_initialization"] if resume else refinement
        )
        from .locomotion_quality import evaluate_checkpoint_config

        weights = evaluate_checkpoint_config(cfg, {"control_steps": 0})["env"]
        execution_metadata["ppo_initialization"].update(
            initial_lift_weight=weights["lift_weight"],
            initial_yaw_weight=weights.get("yaw_weight", 0.),
        )
    if resume or phase:
        execution_metadata["resume_budget_changes"] = {
            key: {"previous": checkpoint["config"].get(key), "current": cfg.get(key)}
            for key in RESUME_BUDGET_FIELDS if checkpoint["config"].get(key) != cfg.get(key)
        }
        if phase:
            execution_metadata["parent_checkpoint"] = str(source)
            execution_metadata["algorithm_phase_changes"] = {
                key: {"previous": checkpoint["config"].get(key), "current": cfg.get(key)}
                for key in {"hypothesis", "policy_probe_interval", "policy_probe_protocol"} | SCALING_FIELDS
                if checkpoint["config"].get(key) != cfg.get(key)
            }
            if migrate:
                counts = checkpoint.get("replay_lane_counts")
                execution_metadata["replay_migration"] = dict(
                    source_envs=previous_n, target_envs=n,
                    source_transitions=int(counts.sum()) if counts is not None
                    else previous_n * checkpoint["replay_count"],
                    retained_transitions=int(replay._lane_counts.sum()) if replay._lane_counts is not None
                    else n * replay.num_transitions,
                    restored_physics_lanes=common,
                )
                del counts
        if managed:
            # Adam can keep CPU counters by reference after load_state_dict.
            # Release every mapped storage before Modal reloads its volume.
            optimizers = (ppo.optimizer,) if is_ppo else (
                wm.optimizer, bptt.actor_optimizer, bptt.critic_optimizer
            )
            for optimizer in optimizers:
                for state in optimizer.state.values():
                    state.update({key: value.clone() for key, value in state.items()
                                  if isinstance(value, torch.Tensor) and value.device.type == "cpu"})
            del checkpoint, saved_replay, snapshot, previous_exploration
    atomic_json(run_dir / "config.json",
                dict(config=cfg, seed=seed, artifact_hashes=fingerprints, execution=execution_metadata))
    logs = run_dir / "metrics.jsonl"
    if resume and managed and logs.exists():
        # Modal can persist metrics after the last durable training state.
        # Replay only iterations after the checkpoint, without duplicate rows.
        with logs.open("rb+") as history:
            while line := history.readline():
                try:
                    iteration_number = json.loads(line)["iteration"]
                except (ValueError, KeyError):
                    iteration_number = start_iteration
                if iteration_number >= start_iteration:
                    history.truncate(history.tell() - len(line))
                    break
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
    validation = {}
    if not is_ppo and cfg.get("validation_datasets") and profile_iterations is None:
        from .experience import HistoricalReplay

        expected = {key: fingerprints[key] for key in ("stance_sha256", "mjcf_sha256", "dynamics_version")}
        for dataset in cfg["validation_datasets"]:
            validation[dataset] = {
                h: HistoricalReplay(dataset, h, split=1, seed=1729, expected=expected).sample(256, learner_device)
                for h in (1, 4, 8, 16)
            }

    def validate_dynamics(iteration):
        from .offline import measure_rollouts

        directory = run_dir / "world_model_validation"
        directory.mkdir(exist_ok=True)
        report = {dataset: measure_rollouts(dynamics, samples, limits)
                  for dataset, samples in validation.items()}
        atomic_json(directory / f"{iteration:09d}.json", dict(iteration=iteration, datasets=report))
        ratios = [
            item["base_velocity_m_s"] / item["persistence_base_velocity_m_s"]
            for dataset in report.values() for item in dataset.values()
            if item["persistence_base_velocity_m_s"] > 1e-12
        ]
        if ratios:
            from .experience import read_json

            score = float(np.mean(ratios))
            record = directory / "best_predictive.json"
            if score < read_json(record, {}).get("score", float("inf")):
                atomic_save(dict(config=cfg, iteration=iteration, dynamics=dynamics.state_dict(),
                                 dynamics_version=DYNAMICS_VERSION, artifact_hashes=fingerprints,
                                 validation_score=score), run_dir / "best_predictive_dwm.pt")
                atomic_json(record, dict(iteration=iteration, score=score))

    max_steps = int(cfg.get("max_physical_steps", 10000))
    max_total_steps = int(cfg.get("max_total_physical_interactions", 10**15))
    max_imagined = int(cfg.get("max_imagined_transitions", 10**12))
    max_iters = int(cfg.get("max_iterations", 100))
    if profile_iterations is not None:
        max_iters = start_iteration + profile_iterations
    max_seconds = float(cfg.get("max_runtime_seconds", 3600))
    if method not in {"dwm", "dmo", "ppo", "wm"}:
        raise ValueError(f"unknown method {method}")

    training_start = None
    committed_seconds = training_base

    def elapsed():
        return training_base + (time.monotonic() - training_start if training_start is not None else 0.)

    def total_physical_interactions():
        return (physical_steps + physical_gradient_steps + evaluation_physical_steps
                + policy_verification_steps + audit_state.get("physical_steps", 0))

    def log_timing(stage, seconds, **fields):
        with (run_dir / "infrastructure_timings.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(stage=stage, seconds=seconds, **fields)) + "\n")

    if compilation_events is not None:
        log_timing("compile_wrapper_setup", compile_setup_seconds)
    compile_frame_seconds = sum((compilation_events or {}).get("_compile.compile_inner", ()))

    def publish_checkpoint():
        if checkpoint_callback is not None:
            start = time.monotonic()
            checkpoint_callback()
            log_timing("volume_commit", time.monotonic() - start)

    def save_checkpoint(iteration, name="checkpoint.pt", publish=True):
        nonlocal committed_seconds
        start = time.monotonic()
        snapshot_seconds = elapsed()
        stored_replay = None
        if replay is not None and name == "checkpoint.pt":
            stored_replay = (replay._storage if replay.num_transitions == replay.buffer_size
                             else replay._storage[:, :replay.num_transitions].clone())
        atomic_save(
            dict(
                config=cfg,
                execution_metadata=execution_metadata,
                seed=seed,
                iteration=iteration,
                physical_steps=physical_steps,
                evaluation_physical_steps=evaluation_physical_steps,
                imagined_steps=imagined_steps,
                physical_gradient_steps=physical_gradient_steps,
                policy_verification_steps=policy_verification_steps,
                actor_updates=actor_updates,
                physical_critic_updates=critic_updates,
                training_seconds=snapshot_seconds,
                best_score=best_score,
                actor=actor.state_dict(),
                critic=critic.state_dict(),
                artifact_hashes=fingerprints,
                checkpoint_kind="training_resume" if name == "checkpoint.pt" else "policy_snapshot",
                control_steps=control_steps,
                env_snapshot=env.snapshot() if name == "checkpoint.pt" else None,
                exploration_state=exploration_state,
                motor_explorer=motor_explorer.state_dict() if motor_explorer else None,
                historical_rng=historical.rng.bit_generator.state if historical else None,
                torch_rng=torch.get_rng_state(),
                cuda_rng_states=torch.cuda.get_rng_state_all()
                if learner_device.type == "cuda"
                else None,
                numpy_rng=np.random.get_state(),
            ) | (dict(ppo_optimizer=ppo.optimizer.state_dict(), ppo_log_std=ppo.log_std.detach())
                 if is_ppo else dict(
                     policy_horizon=bptt.horizon, dynamics=dynamics.state_dict(),
                     dynamics_version=DYNAMICS_VERSION, wm_optimizer=wm.optimizer.state_dict(),
                     actor_optimizer=bptt.actor_optimizer.state_dict(),
                     critic_optimizer=bptt.critic_optimizer.state_dict(),
                     replay_storage=stored_replay, replay_step=replay._step,
                     replay_count=replay.num_transitions,
                     replay_lane_counts=replay._lane_counts if stored_replay is not None else None,
                 )),
            run_dir / name,
        )
        log_timing("checkpoint_serialization", time.monotonic() - start, iteration=iteration,
                   checkpoint=name, includes_replay=stored_replay is not None)
        if name == "checkpoint.pt" and managed:
            atomic_json(run_dir / "checkpoint_meta.json", dict(iteration=iteration,
                        training_seconds=snapshot_seconds, physical_steps=physical_steps,
                        actor_updates=actor_updates, best_score=best_score))
        if publish:
            publish_checkpoint()
        if name == "checkpoint.pt":
            committed_seconds = snapshot_seconds

    def current_evaluation_config():
        if is_ppo and (cfg.get("ppo_initialize") or cfg.get("ppo_locomotion_quality")):
            from .locomotion_quality import evaluate_checkpoint_config

            return evaluate_checkpoint_config(evaluation_cfg, {"control_steps": control_steps})
        return evaluation_cfg

    if profile_iterations is not None:
        pass
    elif not resume and not phase:
        baseline = (evaluate_warp if tensor_mode else evaluate)(
            actor, current_evaluation_config(), seeds=(1000, 1001, 1002), varied=False
        )
        evaluation_physical_steps += sum(x["physical_steps"] for x in baseline)
        best_score = physical_selection_score(baseline)
        (run_dir / "baseline_evaluation.json").write_text(json.dumps(baseline, indent=2) + "\n")
        save_checkpoint(-1, "initial_checkpoint.pt")
        save_checkpoint(-1, "best_checkpoint.pt")
    elif phase:
        save_checkpoint(start_iteration - 1, "initial_checkpoint.pt")
        save_checkpoint(start_iteration - 1, "best_checkpoint.pt")
    if managed and not resume:
        save_checkpoint(start_iteration - 1)
    if validation and not resume:
        validate_dynamics(start_iteration - 1)
    audit_path = run_dir / "cpu_audit_state.json"
    audit_state = read_json(audit_path, {}) if audit_checkpoint else {}
    recorded_rollbacks = {
        item["iteration"]: item["restore"] for item in audit_state.get("rollback_history", [])
        if resume and item["iteration"] >= start_iteration - 1
    }
    next_audit_poll = 0.

    def restore_approved_actor(name):
        known = torch.load(run_dir / name, map_location="cpu", weights_only=False)
        actor.load_state_dict(known["actor"])
        bptt.actor_optimizer.load_state_dict(known["actor_optimizer"])
        if warp_verifier:
            warp_verifier.invalidate_references()

    def audit_policy(iteration, *, schedule=False):
        nonlocal next_audit_poll
        if iteration in recorded_rollbacks:
            restore_approved_actor(recorded_rollbacks.pop(iteration))
        pending = audit_state.get("pending")
        if pending is not None:
            pending_iteration = int(Path(pending).stem.split("-")[1])
            if iteration < pending_iteration:
                return
            report = read_json(run_dir / Path(pending).with_suffix(".json"))
            if report is None and poll_audit is not None and time.monotonic() >= next_audit_poll:
                next_audit_poll = time.monotonic() + 3
                report = poll_audit(audit_state["call_id"])
            if report is None:
                if time.time() - audit_state.get("pending_at", time.time()) < float(
                    cfg.get("cpu_audit_timeout_seconds", 900)
                ):
                    return
                report = {"error": "CPU audit expired"}
            if "error" in report:
                audit_state.update(pending=None, last_result=dict(checkpoint=pending, **report))
                atomic_json(audit_path, audit_state)
                publish_checkpoint()
                return
            prior = audit_state.get("approved")
            previous_score = audit_state.get("score", -1000.)
            approved = report["passed"] and report["score"] >= previous_score
            audit_state["physical_steps"] = audit_state.get("physical_steps", 0) + sum(
                row["physical_steps"] for row in report.get("episodes", ())
            )
            audit_state.update(pending=None, last_result=dict(
                checkpoint=pending, score=report["score"], passed=report["passed"], accepted=approved,
            ))
            if approved and (prior is None or report["score"] > previous_score):
                cpu_best = run_dir / "cpu_best_checkpoint.pt"
                staged = cpu_best.with_suffix(".tmp")
                shutil.copyfile(run_dir / pending, staged)
                os.replace(staged, cpu_best)
                audit_state.update(approved=pending, score=report["score"])
                if warp_verifier:
                    warp_verifier.invalidate_references()
            quality = report.get("quality_selection_key") if is_ppo else None
            if quality is not None and (
                "quality_key" not in audit_state or quality > audit_state["quality_key"]
            ):
                quality_best = run_dir / "cpu_best_quality_checkpoint.pt"
                staged = quality_best.with_suffix(".tmp")
                shutil.copyfile(run_dir / pending, staged)
                os.replace(staged, quality_best)
                audit_state.update(quality_approved=pending, quality_key=quality)
            if not approved and not is_ppo:
                restore_from = prior or "initial_checkpoint.pt"
                restore_approved_actor(restore_from)
                audit_state["rollbacks"] = audit_state.get("rollbacks", 0) + 1
                audit_state.setdefault("rollback_history", []).append(
                    dict(iteration=iteration, restore=restore_from)
                )
            atomic_json(audit_path, audit_state)
            publish_checkpoint()
        if schedule:
            name = f"audits/iteration-{max(0, iteration)}-{uuid.uuid4().hex[:8]}.pt"
            started = time.monotonic()
            snapshot = dict(actor=actor.state_dict(), config=cfg, iteration=iteration)
            if not is_ppo:
                snapshot["actor_optimizer"] = bptt.actor_optimizer.state_dict()
            atomic_save(snapshot, run_dir / name)
            log_timing("audit_snapshot_serialization", time.monotonic() - started, iteration=iteration)
            publish_checkpoint()
            try:
                call_id = audit_checkpoint(name)
            except Exception as exc:
                audit_state["last_result"] = dict(checkpoint=name, error=type(exc).__name__)
                atomic_json(audit_path, audit_state)
                publish_checkpoint()
                return
            audit_state.update(pending=name, call_id=call_id, pending_at=time.time())
            atomic_json(audit_path, audit_state)
            publish_checkpoint()

    if refinement is not None and audit_checkpoint and not audit_state.get("pending"):
        audit_policy(-1, schedule=True)

    best_actor_state = copy.deepcopy(actor.state_dict())
    best_actor_optimizer_state = copy.deepcopy(bptt.actor_optimizer.state_dict()) if bptt else None
    if resume and (run_dir / "best_checkpoint.pt").exists():
        best_payload = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        best_actor_state = best_payload["actor"]
        best_actor_optimizer_state = best_payload.get("actor_optimizer")

    last_iteration = last_checkpoint_iteration = start_iteration - 1
    training_start = time.monotonic()
    last_checkpoint_time = training_start
    stop_reason = "iteration_cap"

    def set_curriculum(step):
        step += ppo_curriculum_offset
        env_cfg.lift_weight = lift_weight_for_steps(cfg, step, 1)
        if bptt:
            bptt.lift_weight = env_cfg.lift_weight
        if "yaw_start_per_env" in cfg:
            yaw_weight = float(cfg["env"].get("yaw_weight", 0.5))
            env_cfg.yaw_weight = yaw_weight if step >= cfg["yaw_start_per_env"] else 0.
            if bptt:
                bptt.yaw_weight = env_cfg.yaw_weight

    for iteration in range(start_iteration, max_iters):
        if stop_requested is not None and stop_requested():
            stop_reason = "stop_requested"
            break
        if physical_steps >= max_steps or total_physical_interactions() >= max_total_steps:
            stop_reason = "physics_cap"
            break
        budget_exhausted = (
            elapsed() >= training_deadline if managed else time.monotonic() - t0 >= max_seconds
        )
        if budget_exhausted:
            stop_reason = "segment_budget"
            break
        audit_started = time.monotonic()
        if audit_checkpoint:
            audit_policy(iteration - 1, schedule=(
                iteration == start_iteration and not audit_state
                or iteration % int(cfg.get("cpu_audit_interval", 128)) == 0
            ))
        audit_seconds = time.monotonic() - audit_started
        set_curriculum(control_steps)
        if not is_ppo and physical_steps < int(cfg.get("normalizer_freeze_steps", 10**12)):
            if not cfg.get("freeze_actor_normalizer", False):
                actor.norm.update(torch.as_tensor(obs_np, device=learner_device))
            critic.norm.update(torch.as_tensor(state_np, device=learner_device))
        if ppo_rollout is not None:
            ppo_rollout.size = 0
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
            if "lift_weight_final" in cfg or "yaw_start_per_env" in cfg:
                set_curriculum(control_steps)
            obs_t = torch.as_tensor(obs_np, device=learner_device)
            state_t = torch.as_tensor(state_np, device=learner_device)
            if is_ppo:
                action_t, raw, mean, logp_t = ppo.act(obs_t)
            elif motor_explorer is not None:
                with torch.no_grad():
                    action_t = motor_explorer.actions(
                        state_t, L, actor(obs_t),
                        warmup=(actor_updates == 0 and physical_steps < warmup_required) or method == "wm",
                    )
            elif method == "wm" or (actor_updates == 0 and physical_steps < warmup_required):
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
            if not is_ppo:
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
            if is_ppo:
                with torch.no_grad():
                    ppo_rollout.append(
                        obs=obs_t,
                        state=critic_input(state_t),
                        raw=raw,
                        mean=mean,
                        logp=logp_t,
                        reward=torch.as_tensor(reward_np, device=learner_device),
                        successor=critic(
                            critic_input(torch.as_tensor(next_state, device=learner_device))
                        ),
                        terminated=torch.as_tensor(terminated, device=learner_device),
                        truncated=torch.as_tensor(truncated, device=learner_device),
                    )
            else:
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
                if physical_critic:
                    td["reward"] = torch.as_tensor(reward_np, device=replay.device)
                replay.insert(td)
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
                gpu_vectors["action_saturation"] += (
                    action_t.abs() >= 0.95 * env_cfg.action_limit
                ).sum(0)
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
                action_saturation_total += np.abs(action_np) >= 0.95 * env_cfg.action_limit
                if backend == "cpu":
                    q_index = env.envs[j].data.qpos[env.envs[j].qidx][4:8]
                    index_margin_total += np.minimum(
                        q_index - env.reference.limits[4:8, 0],
                        env.reference.limits[4:8, 1] - q_index,
                    )
                completed_episodes += int(terminated[j] or truncated[j])
                falls += int(terminated[j])
            done_mask = terminated | truncated
            if motor_explorer is not None:
                motor_explorer.reset(done_mask)
            if tensor_mode:
                if exploration_state is not None:
                    exploration_state.masked_fill_(done_mask[:, None], 0)
                reset = env.reset_done(done_mask, tensor=True, skip_empty=True)
                if reset is not None:
                    next_obs, next_state = reset
            elif done_mask.any():
                if exploration_state is not None:
                    exploration_state[done_mask] = 0
                reset_obs, reset_state = env.reset_done(done_mask)
                next_obs[done_mask], next_state[done_mask] = reset_obs[done_mask], reset_state[done_mask]
            obs_np, state_np = next_obs, next_state
            physical_steps += n
            control_steps += 1
            if physical_steps >= max_steps:
                break
        if not physical_rewards:
            break
        if tensor_mode:
            count = len(physical_rewards) * n
            scalar_keys = ("contacts", "palm", "velocity", "command_velocity", "velocity_error",
                           "action_magnitude", "completed", "falls")
            scalar = torch.stack([torch.stack(physical_rewards).mean(),
                                  *(gpu_totals[key] for key in scalar_keys), *component_totals.values()])
            packed = torch.cat([scalar, *gpu_vectors.values()]).cpu().numpy()
            (reward_mean, fingertip_contact_total, palm_contact_total, forward_velocity_total,
             command_forward_velocity_total, velocity_error_total, action_magnitude_total,
             completed_episodes, falls) = map(float, packed[:9])
            completed_episodes, falls = int(completed_episodes), int(falls)
            component_end = 9 + len(component_totals)
            component_totals = dict(zip(component_totals, map(float, packed[9:component_end])))
            tip_force_total, load_bearing_total, action_absolute_total, action_saturation_total = (
                np.split(packed[component_end:], [5, 10, 30])
            )
        else:
            count, reward_mean = len(physical_rewards), float(np.mean(physical_rewards))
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
            "warmup_required_transitions": warmup_required,
            "physical_seconds_per_env": control_steps * env_cfg.control_dt,
            "cpu_audit_seconds": audit_seconds,
            "cpu_audit_physical_steps": audit_state.get("physical_steps", 0),
            "lift_weight": env_cfg.lift_weight,
            "yaw_weight": env_cfg.yaw_weight,
            "evaluation_physical_steps": evaluation_physical_steps,
            "imagined_steps": imagined_steps,
            "physical_gradient_steps": physical_gradient_steps,
            "policy_verification_steps": policy_verification_steps,
            "total_physical_interactions": total_physical_interactions(),
            "actor_updates": actor_updates,
            "physical_reward_mean": reward_mean,
            "reward_components_mean": {
                key: value / count for key, value in component_totals.items()
            },
            "fingertip_contacts_mean": fingertip_contact_total / count,
            "palm_contact_rate": palm_contact_total / count,
            "forward_velocity_mean": forward_velocity_total / count,
            "command_forward_velocity_mean": command_forward_velocity_total / count,
            "velocity_tracking_error_mean": velocity_error_total / count,
            "action_magnitude_mean": action_magnitude_total / count,
            "action_absolute_mean": (action_absolute_total / count).tolist(),
            "action_saturation_fraction": (action_saturation_total / count).tolist(),
            "tip_normal_force_mean_n": (tip_force_total / count).tolist(),
            "load_bearing_fraction": (load_bearing_total / count).tolist(),
            "index_joint_margin_mean_rad": (index_margin_total / count).tolist() if backend == "cpu" else None,
            "completed_episodes": completed_episodes,
            "falls": falls,
            "wall_seconds": time.monotonic() - t0,
            "training_seconds": elapsed(),
            "collection_seconds": collection_seconds,
            "physical_transitions_per_second": count
            / max(collection_seconds, 1e-9),
            "gpu_model": torch.cuda.get_device_name(0) if cuda_available else None,
            "gpu_memory_used_bytes": gpu_used_bytes,
            "gpu_memory_total_bytes": gpu_total_bytes,
            "peak_torch_gpu_bytes": peak_torch_gpu_bytes,
        }
        if is_ppo:
            policy_start = time.monotonic()
            stats.update(ppo.update(
                ppo_rollout.batch(), epochs=cfg.get("ppo_epochs", 5),
                minibatches=cfg.get("ppo_minibatches", 4),
                update_norm=physical_steps <= int(cfg.get("normalizer_freeze_steps", 10**12)),
            ))
            actor_updates += 1
            stats["actor_updates"] = actor_updates
            stats["policy_optimization_seconds"] = time.monotonic() - policy_start
        elif (method in {"dwm", "dmo", "wm"}
              and (physical_steps >= warmup_required or actor_updates > 0
                   or (physical_critic and cfg.get("dwm_learn_during_warmup", True)))
              and replay.num_transitions >= int(cfg.get("wm_horizon", 1))):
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
                train_state = sample["state"].to(learner_device)
                train_action = sample["action"].to(learner_device)
                train_next = sample["next_state"].to(learner_device)
                if historical is not None:
                    fraction = float(cfg.get("historical_fraction", 0.25))
                    if not 0 < fraction < 1:
                        raise ValueError("historical_fraction must be strictly between 0 and 1")
                    count = max(1, min(len(train_state) - 1, round(fraction * len(train_state))))
                    old = historical.sample(count, learner_device)
                    train_state = torch.cat((train_state[count:], old["state"]))
                    train_action = torch.cat((train_action[count:], old["action"]))
                    train_next = torch.cat((train_next[count:], old["next_state"]))
                    stats["historical_batch_fraction"] = count / len(train_state)
                jacobian_batch = None
                if jacobian_pool is not None:
                    count = int(cfg.get("jacobian_label_batch_size", 32))
                    ids = torch.randint(len(jacobian_pool[0]), (count,), device=learner_device)
                    jacobian_batch = tuple(item[ids] for item in jacobian_pool[:4]) + (jacobian_pool[4],)
                stats.update(
                    wm.update(
                        train_state,
                        train_action,
                        train_next,
                        limits,
                        jacobian_batch=jacobian_batch,
                        jacobian_weight=float(cfg.get("jacobian_weight", 0.0)),
                    )
                )
            stats["world_model_optimization_seconds"] = time.monotonic() - wm_start
            stats["replay_sampling_seconds"] = replay_sampling_seconds
            if physical_critic:
                critic_start = time.monotonic()
                critic_horizon = min(replay.num_transitions, int(cfg.get("dwm_critic_horizon", 16)))
                critic_window = replay.sample(critic_horizon, int(cfg.get("dwm_critic_batch_size", 256)))
                stats["physical_critic_loss"] = bptt.fit_physical_critic(critic_window.to(learner_device))
                critic_updates += 1
                stats["physical_critic_updates"] = critic_updates
                stats["physical_critic_seconds"] = time.monotonic() - critic_start
            actor_ready = not physical_critic or (
                physical_steps >= warmup_required
                and critic_updates >= int(cfg.get("dwm_critic_warmup_updates", 0))
            )
            if method in {"dwm", "dmo"} and actor_ready:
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
                            probe=(warp_verifier is not None or
                                   iteration % int(cfg.get("policy_probe_interval", 10)) == 0),
                            warmstart=start["warmstart"].to(learner_device),
                            steps=start["env_steps"].to(learner_device),
                        ))
                        physical_gradient_steps += stats["physical_gradient_transitions"]
                        policy_verification_steps += stats.get("policy_verification_interactions", 0)
                        stats["policy_verification_steps"] = policy_verification_steps
                        actor_updates += 1
                        stats["actor_updates"] = actor_updates
                        stats["total_physical_interactions"] = total_physical_interactions()
                    else:
                        if warp_verifier is not None:
                            previous_actor = copy.deepcopy(actor.state_dict())
                            previous_optimizer = copy.deepcopy(bptt.actor_optimizer.state_dict())
                        ramp = max(1, int(cfg.get("actor_bootstrap_ramp_updates", 1)))
                        bptt.bootstrap_weight = float(cfg.get("actor_bootstrap_weight", 1.)) * min(
                            1., (actor_updates + 1) / ramp
                        )
                        stats.update(bptt.update(initial_state, initial_obs, limits))
                        if warp_verifier is not None:
                            stats.update(warp_verifier.verify(
                                previous_actor, previous_optimizer, bptt.actor_optimizer
                            ))
                            policy_verification_steps += stats["policy_verification_interactions"]
                            stats["policy_verification_steps"] = policy_verification_steps
                            stats["total_physical_interactions"] += stats["policy_verification_interactions"]
                        imagined_steps += stats["imagined_transitions"]
                        actor_updates += 1
                        stats["actor_updates"] = actor_updates
                    stats["imagined_steps"] = imagined_steps
                    stats["physical_gradient_steps"] = physical_gradient_steps
                    stats["policy_optimization_seconds"] = time.monotonic() - policy_start
                    stats["actor_updates_per_second"] = 1 / max(stats["policy_optimization_seconds"], 1e-9)
        improved = False
        if (
            (profile_iterations is None and iteration % int(cfg.get("evaluation_interval", 10)) == 0)
            or (profile_full_io and iteration == max_iters - 1)
        ):
            eval_start = time.monotonic()
            stats["evaluation"] = (evaluate_warp if tensor_mode else evaluate)(
                actor, current_evaluation_config(), seeds=(1000, 1001, 1002), varied=False
            )
            evaluation_physical_steps += sum(x["physical_steps"] for x in stats["evaluation"])
            stats["evaluation_physical_steps"] = evaluation_physical_steps
            stats["total_physical_interactions"] = total_physical_interactions()
            stats["evaluation_seconds"] = time.monotonic() - eval_start
            score = physical_selection_score(stats["evaluation"])
            stats["physical_selection_score"] = score
            if score > best_score:
                best_score = score
                improved = True
                if not profile_full_io:
                    save_checkpoint(iteration, "best_checkpoint.pt", publish=not managed)
                best_actor_state = copy.deepcopy(actor.state_dict())
                best_actor_optimizer_state = copy.deepcopy(bptt.actor_optimizer.state_dict()) if bptt else None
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
            if bptt:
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
        if compilation_events is not None:
            compiled = sum(compilation_events.get("_compile.compile_inner", ()))
            stats["dynamics_compile_frame_seconds"] = compiled - compile_frame_seconds
            compile_frame_seconds = compiled
        stats["iteration_finished_seconds"] = elapsed()
        stats["recorded_at"] = time.time()
        with logs.open("a") as out:
            out.write(json.dumps(stats) + "\n")
        last_iteration = iteration
        if wandb_run is not None:
            wandb_run.log(
                {k: v for k, v in stats.items() if isinstance(v, (int, float))}, step=physical_steps
            )
        if profile_iterations is None and (
            (not managed and iteration % int(cfg.get("checkpoint_interval", 10)) == 0)
            or physical_steps >= max_steps
            or memory_exceeded
            or (managed and improved)
            or (checkpoint_seconds is not None and time.monotonic() - last_checkpoint_time >= checkpoint_seconds)
        ):
            save_checkpoint(iteration)
            last_checkpoint_iteration = iteration
            last_checkpoint_time = time.monotonic()
        if managed and (iteration == start_iteration or iteration % 16 == 0):
            print(json.dumps({k: stats.get(k) for k in (
                "iteration", "training_seconds", "physical_steps", "physical_gradient_steps",
                "policy_verification_steps", "actor_updates", "world_model_loss", "evaluation",
                "physical_selection_score", "gpu_memory_used_bytes",
            )}), flush=True)
        if validation and iteration % 256 == 0:
            validate_dynamics(iteration)
        if memory_exceeded:
            stop_reason = "memory_limit"
            break
    if profile_iterations is not None:
        if profile_full_io:
            save_checkpoint(last_iteration)
        atomic_save(dict(actor=actor.state_dict(), config=cfg, iteration=last_iteration),
                    run_dir / "final_checkpoint.pt")
        return run_dir
    if last_iteration > last_checkpoint_iteration:
        save_checkpoint(last_iteration)

    if managed:
        # Intermediate segments have periodic evaluations and one resumable
        # checkpoint. Run the held-out CPU audit explicitly via Modal check.
        if audit_checkpoint:
            audit_policy(last_iteration, schedule=True)
        if validation:
            validate_dynamics(last_iteration)
        save_checkpoint(last_iteration, "final_checkpoint.pt", publish=False)
        atomic_json(run_dir / "segment.json", dict(reason=stop_reason, iteration=last_iteration,
                    training_seconds=committed_seconds, physical_steps=physical_steps,
                    actor_updates=actor_updates, evaluation_physical_steps=evaluation_physical_steps,
                    cpu_audit=audit_state))
        publish_checkpoint()
        if wandb_run is not None:
            wandb_run.finish()
        return run_dir

    # Held-out fixed-protocol evaluation, independent of checkpoint selection.
    evaluation_fn = evaluate_warp if tensor_mode else evaluate

    final_cfg = copy.deepcopy(current_evaluation_config())
    final_cfg["env"].update(task="forward", command=[0.05, 0.0, 0.0], episode_seconds=20.0)
    final_evaluation = evaluation_fn(
        actor, final_cfg, seeds=(31000, 31001, 31002), varied=False, detailed=True,
    )

    evaluation_physical_steps += sum(
        x["physical_steps"] for x in final_evaluation
    )

    final_score = physical_selection_score(final_evaluation)

    (run_dir / "final_evaluation.json").write_text(
        json.dumps(
            {
                "score": final_score,
                "episodes": final_evaluation,
            },
            indent=2,
        ) + "\n"
    )

    # Test results never select the best checkpoint or tune training decisions.
    save_checkpoint(last_iteration, "final_checkpoint.pt")
    save_checkpoint(last_iteration)

    if checkpoint_callback is not None:
        checkpoint_callback()

    if wandb_run is not None:
        wandb_run.finish()

    print(run_dir)
    return run_dir
