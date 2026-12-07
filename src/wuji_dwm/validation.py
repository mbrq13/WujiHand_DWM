"""Fixed, simulator-generated validation trajectories never inserted into training replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .env import MODEL, STANCE, EnvConfig, WujiEnv
from .kinematics import DifferentiableFingertips
from .models import DYNAMICS_VERSION, Dynamics, StateLayout, qintegrate, qrot


def _config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text())["config"]


def _env_hash(cfg):
    return hashlib.sha256(json.dumps(cfg["env"], sort_keys=True).encode()).hexdigest()


def build_validation(
    run_dir, output, episodes=24, steps=64, seed_start=9000,
    vary_command=False, kind="held_out_correlated_actions", diverse=False,
):
    """Collect correlated random probes from settled, near-nominal claw stances."""
    cfg = _config(run_dir)
    ec = EnvConfig(**cfg["env"])
    layout = StateLayout(delay_steps=ec.delay_steps)
    states = np.zeros((episodes, steps, layout.dim), dtype=np.float32)
    next_states = np.zeros_like(states)
    actions = np.zeros((episodes, steps, 20), dtype=np.float32)
    valid = np.zeros((episodes, steps), dtype=bool)
    terminated = np.zeros_like(valid)
    accepted_attempts = []

    for episode in range(episodes):
        seed = seed_start + episode
        env = WujiEnv(ec, seed=seed)
        rng = np.random.default_rng(seed)
        for attempt in range(1, 51):
            env.reset()
            joint_sigma = rng.uniform(0.005, 0.03) if diverse else 0.01
            joints = np.clip(
                env.nominal_q + rng.normal(0.0, joint_sigma, size=20),
                env.limits[:, 0], env.limits[:, 1],
            )
            env.data.qpos[env.qidx] = joints
            if diverse:
                mujoco.mju_quatIntegrate(
                    env.data.qpos[3:7], rng.normal(0.0, 0.025, size=3), 1.0
                )
                env.data.qpos[2] += rng.uniform(-0.003, 0.003)
            env.target = joints.copy()
            env.filtered = joints.copy()
            env.delay[:] = joints
            env.data.ctrl[:] = joints
            mujoco.mj_forward(env.model, env.data)
            tip, palm, other = env._contact()
            if tip.sum() < 3 or palm or other:
                continue
            start = env.data.qpos[:3].copy()
            stable = True
            for _ in range(25):
                _, _, _, done, _, info = env.step(np.zeros(20))
                if done or info["components"]["other"] < 0:
                    stable = False
                    break
            if (
                stable
                and np.linalg.norm(env.data.qpos[:3] - start) < 0.01
                and info["contacts"].sum() >= 3
            ):
                accepted_attempts.append(attempt)
                break
        else:
            raise RuntimeError(f"no stable perturbed stance for validation seed {seed}")

        if vary_command:
            env.command[:] = [rng.uniform(0.03, 0.07), 0.0, 0.0]
        if diverse:
            env.data.qvel[:3] += rng.normal(0.0, 0.025, size=3)
            env.data.qvel[3:6] += rng.normal(0.0, 0.1, size=3)
            env.data.qvel[6:] += rng.normal(0.0, 0.15, size=20)
            mujoco.mj_forward(env.model, env.data)
        env.phase = 0.0
        env.lift_ema[:] = 0
        env.had_contact[:] = 0
        env.history = np.tile(env._frame(), (env.cfg.history, 1))
        action = np.zeros(20)
        rho = rng.uniform(0.70, 0.98) if diverse else 0.9
        noise = rng.uniform(0.1, 0.4) if diverse else 0.25
        bias = rng.normal(0.0, 0.1, size=20) if diverse else np.zeros(20)
        active_finger = int(rng.integers(5)) if diverse else -1
        for t in range(steps):
            perturb = rng.normal(size=20)
            if diverse and episode % 4 == 0:
                perturb *= 0.25
                perturb[4 * active_finger : 4 * active_finger + 4] *= 4
            action = np.clip(rho * action + noise * perturb + (1 - rho) * bias, -1, 1)
            states[episode, t] = env.state()
            actions[episode, t] = action
            _, next_state, _, done, trunc, _ = env.step(action)
            next_states[episode, t] = next_state
            valid[episode, t] = True
            terminated[episode, t] = done or trunc
            if done or trunc:
                break

    metadata = {
        "kind": kind,
        "seed_start": seed_start,
        "episodes": episodes,
        "steps_per_episode": steps,
        "settle_steps": 25,
        "vary_command": vary_command,
        "diverse": diverse,
        "env_sha256": _env_hash(cfg),
        "stance_sha256": hashlib.sha256(STANCE.read_bytes()).hexdigest(),
        "mjcf_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        "dynamics_version": DYNAMICS_VERSION,
        "nominal_stance_candidate": json.loads(STANCE.read_text()).get("search_candidate_index"),
        "accepted_attempts": accepted_attempts,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        state=states,
        next_state=next_states,
        action=actions,
        valid=valid,
        terminated=terminated,
        metadata=json.dumps(metadata),
    )
    before = states[..., layout.contact] > 0.5
    after = next_states[..., layout.contact] > 0.5
    changes = np.any(before != after, axis=-1) & valid
    return {
        "path": str(output),
        "physical_transitions": int(valid.sum()),
        "contact_transitions": int(changes.sum()),
        "falls": int((terminated & valid).sum()),
        "metadata": metadata,
    }


def _constant_velocity(state, layout, model, dt):
    pred = state.clone()
    qpos, qvel = state[..., layout.qpos], state[..., layout.qvel]
    pred[..., layout.qpos.start : layout.qpos.start + 3] = qpos[..., :3] + dt * qvel[..., :3]
    pred[..., layout.qpos.start + 3 : layout.qpos.start + 7] = qintegrate(
        qpos[..., 3:7], qrot(qpos[..., 3:7], qvel[..., 3:6]), dt
    )
    pred[..., layout.qpos.start + 7 : layout.qpos.stop] = qpos[..., 7:] + dt * qvel[..., 6:]
    pred[..., layout.tip] = model.kinematics(pred[..., layout.qpos][..., 7:]).flatten(-2)
    return pred


def _errors(pred, target, layout):
    pq, tq = pred[..., layout.qpos], target[..., layout.qpos]
    pv, tv = pred[..., layout.qvel], target[..., layout.qvel]
    return {
        "root_position_m": float(torch.linalg.vector_norm(pq[..., :3] - tq[..., :3], dim=-1).mean()),
        "base_linear_velocity_m_s": float(torch.linalg.vector_norm(pv[..., :3] - tv[..., :3], dim=-1).mean()),
        "base_angular_velocity_rad_s": float(torch.linalg.vector_norm(pv[..., 3:6] - tv[..., 3:6], dim=-1).mean()),
        "joint_position_rmse_rad": float((pq[..., 7:] - tq[..., 7:]).square().mean().sqrt()),
        "tip_position_rmse_m": float((pred[..., layout.tip] - target[..., layout.tip]).square().mean().sqrt()),
        "tip_contact_brier": float((pred[..., layout.contact] - target[..., layout.contact]).square().mean()),
        "palm_other_contact_brier": float((
            pred[..., layout.palm_contact.start : layout.other_contact.stop]
            - target[..., layout.palm_contact.start : layout.other_contact.stop]
        ).square().mean()),
    }


def validate_model(run_dir, dataset, horizons=(1, 4, 8, 16, 32), max_windows=128):
    """Compare autoregressive WM predictions with two simple baselines on held-out data."""
    cfg = _config(run_dir)
    with np.load(dataset) as data:
        metadata = json.loads(str(data["metadata"]))
        if metadata["env_sha256"] != _env_hash(cfg):
            raise ValueError("validation environment does not match checkpoint configuration")
        stance_hash = metadata.get("stance_sha256")
        if (
            stance_hash is not None
            and stance_hash != hashlib.sha256(STANCE.read_bytes()).hexdigest()
        ):
            raise ValueError("validation data uses a different nominal stance")
        if metadata.get("mjcf_sha256") != hashlib.sha256(MODEL.read_bytes()).hexdigest():
            raise ValueError("validation data uses a different MJCF")
        if metadata.get("dynamics_version") != DYNAMICS_VERSION:
            raise ValueError("validation data uses a different dynamics version")
        state = torch.from_numpy(data["state"].copy())
        next_state = torch.from_numpy(data["next_state"].copy())
        action = torch.from_numpy(data["action"].copy())
        valid = torch.from_numpy(data["valid"].copy())
        terminated = torch.from_numpy(data["terminated"].copy())
    ec = EnvConfig(**cfg["env"])
    layout = StateLayout(delay_steps=ec.delay_steps)
    if state.shape[-1] != layout.dim:
        raise ValueError("validation state layout does not match checkpoint")
    ck = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    if ck.get("dynamics_version") != DYNAMICS_VERSION:
        raise ValueError("checkpoint uses incompatible world-model physics")
    template = WujiEnv(ec)
    model = Dynamics(
        layout,
        DifferentiableFingertips(template.model, template.tip_sites),
        tuple(cfg.get("model_hidden", [512, 512, 256])),
        ec.control_dt,
        ec.action_scale,
        ec.filter_hz,
        reward_version=ec.reward,
        control_offset=template.control_offset,
        geometry_features=cfg.get("wm_geometry_features", False),
    )
    model.load_state_dict(ck["dynamics"])
    model.eval()
    limits = torch.as_tensor(template.limits, dtype=torch.float32)
    before = state[..., layout.contact] > 0.5
    after = next_state[..., layout.contact] > 0.5
    changed = (before != after).any(-1) & valid
    generator = torch.Generator().manual_seed(42)
    results = {}
    with torch.no_grad():
        for horizon in horizons:
            if horizon > valid.shape[1]:
                raise ValueError(f"horizon {horizon} exceeds validation length")
            starts = valid.shape[1] - horizon + 1
            eligible = torch.ones(valid.shape[0], starts, dtype=torch.bool)
            contact_event = torch.zeros_like(eligible)
            for offset in range(horizon):
                eligible &= valid[:, offset : offset + starts]
                contact_event |= changed[:, offset : offset + starts]
                if offset < horizon - 1:
                    eligible &= ~terminated[:, offset : offset + starts]
            groups = {
                "all": eligible,
                "contact_change": eligible & contact_event,
                "no_contact_change": eligible & ~contact_event,
            }
            horizon_results = {}
            for group, mask in groups.items():
                pairs = torch.nonzero(mask)
                total = len(pairs)
                if total == 0:
                    horizon_results[group] = {"count": 0}
                    continue
                if total > max_windows:
                    pairs = pairs[torch.randperm(total, generator=generator)[:max_windows]]
                episode, start = pairs[:, 0], pairs[:, 1]
                initial = state[episode, start]
                predictions = {
                    "world_model": initial,
                    "persistence": initial,
                    "constant_velocity": initial,
                }
                for offset in range(horizon):
                    a = action[episode, start + offset]
                    predictions["world_model"] = model(predictions["world_model"], a, limits)
                    predictions["constant_velocity"] = _constant_velocity(
                        predictions["constant_velocity"], layout, model, ec.control_dt
                    )
                target = next_state[episode, start + horizon - 1]
                horizon_results[group] = {
                    "count": total,
                    "sampled": len(pairs),
                    "errors": {name: _errors(pred, target, layout) for name, pred in predictions.items()},
                }
            results[str(horizon)] = horizon_results
    return {"source": str(dataset), "metadata": metadata, "horizons": results}
