"""CPU/Warp measurements and held-out selection for physical PPO actors."""

import math

import mujoco
import numpy as np
import torch

from .distal_geometry import SURFACES, DistalGeometry, pad_tilt_deg
from .env import EnvConfig, WujiEnv
from .physical import contact_posture_summary

LOAD_N = 0.15
NAIL_DEG = 64.0


def _contact_rows(geometry, geoms, points, distances, forces, velocities, rotations, origins):
    fingers = np.asarray([geometry.finger_by_geom[int(g)] for g in geoms], dtype=int)
    rotation = rotations[fingers]
    local = np.einsum("ni,nij->nj", points - origins[fingers], rotation)
    # The plane/mesh contact position is midway between its two witnesses.
    witness = points.copy()
    witness[:, 2] += distances / 2
    local_witness = np.einsum("ni,nij->nj", witness - origins[fingers], rotation)
    normals = geometry.surface_normals(geoms, local_witness, -rotation[:, 2, :])
    return dict(
        finger=fingers,
        geom=geoms,
        local_m=local,
        local_surface_m=local_witness,
        world_m=points,
        distance_m=distances,
        force_world_n=forces,
        slip_m_s=np.linalg.norm(velocities[:, :2], axis=-1),
        surface=geometry.classify(fingers, normals),
        fingertip_geom=geoms == geometry.tip_geoms[fingers],
    )


def _sample(geometry, rotations, q_v, qpos, tips_v, rows):
    fingers, is_tip = rows["finger"], rows["fingertip_geom"]
    f = fingers[is_tip]
    forces = rows["force_world_n"][is_tip]
    normal = np.maximum(forces[:, 2], 0)
    total_normal = np.bincount(f, weights=normal, minlength=5)
    tangential = np.bincount(f, weights=np.linalg.norm(forces[:, :2], axis=-1), minlength=5)
    slip = np.bincount(f, weights=normal * rows["slip_m_s"][is_tip], minlength=5)
    surface_keys = f * len(SURFACES) + rows["surface"][is_tip]
    surface_load = np.bincount(surface_keys, weights=normal, minlength=5 * len(SURFACES)).reshape(
        5, len(SURFACES)
    )
    v_matrix = np.empty(9)
    mujoco.mju_quat2Mat(v_matrix, q_v)
    vx, vy, vz = v_matrix.reshape(3, 3)[2]
    return dict(
        geometric=np.bincount(f, minlength=5) > 0,
        normal_n=total_normal,
        tangential_n=tangential,
        slip_m_s=slip / np.maximum(total_normal, 1e-12),
        surface_normal_n=surface_load,
        tilt_deg=pad_tilt_deg(rotations, geometry.axes),
        roll_pitch_deg=np.degrees([math.atan2(vy, vz), math.asin(np.clip(-vx, -1, 1))]),
        qpos=qpos.copy(),
        tips_v_m=tips_v.copy(),
        contacts=rows,
    )


def sample_cpu(env, geometry):
    data, model = env.data, env.model
    geoms, points, distances, forces, velocities = [], [], [], [], []
    jac = np.empty((3, model.nv))
    wrench = np.empty(6)
    for k in range(data.ncon):
        c = data.contact[k]
        if env.ground_id not in c.geom or c.dist > 0:
            continue
        sign = 1 if c.geom[0] == env.ground_id else -1
        geom = int(c.geom[1] if sign == 1 else c.geom[0])
        if geom not in geometry.finger_by_geom:
            continue
        mujoco.mj_contactForce(model, data, k, wrench)
        mujoco.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[geom])
        geoms.append(geom)
        points.append(c.pos.copy())
        distances.append(c.dist)
        forces.append(sign * (c.frame.reshape(3, 3).T @ wrench[:3]))
        velocities.append(jac @ data.qvel)
    rotations = data.xmat[geometry.bodies].reshape(-1, 3, 3)
    rows = _contact_rows(
        geometry,
        np.array(geoms, dtype=int),
        np.asarray(points).reshape(-1, 3),
        np.asarray(distances),
        np.asarray(forces).reshape(-1, 3),
        np.asarray(velocities).reshape(-1, 3),
        rotations,
        data.xpos[geometry.bodies],
    )
    return _sample(geometry, rotations, env._control_quat(), data.qpos, env._tip_v(), rows)


def sample_warp(env, geometry, lane=0):
    """Read the same endpoint quantities from Warp's native contact records."""
    if env.model.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
        raise ValueError("WUJI contact metrics require pyramidal friction")
    data = env.sim.data
    contact = data.contact
    active = slice(0, int(data.nacon[0]))
    pair = contact.geom[active]
    sign = torch.where(pair[:, 0] == env.ground_id, 1.0, -1.0)
    geoms = torch.where(sign > 0, pair[:, 1], pair[:, 0])
    on_ground = (pair == env.ground_id).any(dim=-1)
    distal_geoms = torch.tensor(list(geometry.finger_by_geom), device=env.device)
    mask = (
        on_ground
        & (contact.worldid[active] == lane)
        & (contact.dim[active] > 0)
        & (contact.dist[active] <= 0)
        & torch.isin(geoms, distal_geoms)
    )
    ids = mask.nonzero().flatten()
    geoms = geoms[ids].long()
    if (contact.dim[ids] != 3).any():
        raise ValueError("WUJI contact metrics require condim=3")
    addresses = contact.efc_address[ids, :4].long()
    efc = data.efc.force[lane, addresses.clamp(min=0)] * (addresses >= 0)
    force = torch.stack(
        (
            efc.sum(-1),
            (efc[:, 0] - efc[:, 1]) * contact.friction[ids, 0],
            (efc[:, 2] - efc[:, 3]) * contact.friction[ids, 1],
        ),
        dim=-1,
    )
    force = sign[ids, None] * torch.einsum("ni,nij->nj", force, contact.frame[ids])
    body = env.geom_body[geoms].long()
    spatial = data.cvel[lane, body]
    points = contact.pos[ids]
    velocity = spatial[:, 3:] + torch.cross(
        spatial[:, :3], points - data.subtree_com[lane, env.palm_body], dim=-1
    )
    rotations = data.xmat[lane, env.tip_bodies].detach().cpu().numpy()
    rows = _contact_rows(
        geometry,
        geoms.cpu().numpy(),
        points.cpu().numpy(),
        contact.dist[ids].cpu().numpy(),
        force.cpu().numpy(),
        velocity.cpu().numpy(),
        rotations,
        data.xpos[lane, env.tip_bodies].cpu().numpy(),
    )
    return _sample(
        geometry,
        rotations,
        env._control_quat()[lane].cpu().numpy(),
        data.qpos[lane].cpu().numpy(),
        env._tip_v()[lane].cpu().numpy(),
        rows,
    )


def _support(mask, initial, dt):
    begins = mask & ~np.vstack((initial, mask[:-1]))
    durations = []
    for series in mask.T:
        edges = np.diff(np.r_[0, series.astype(int), 0])
        durations.append((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * dt)
    return dict(
        touchdowns=begins.sum(0).tolist(),
        frequency_hz=(begins.sum(0) / (len(mask) * dt)).tolist(),
        contact_fraction=mask.mean(0).tolist(),
        mean_support_s=[float(x.mean()) if len(x) else None for x in durations],
        longest_support_s=[float(x.max()) if len(x) else None for x in durations],
        support_durations_s=[x.tolist() for x in durations],
    )


def summarize_contact(mask, initial, tilt, dt):
    support = _support(mask, initial, dt)
    steps = len(mask)
    count = mask.sum(0)
    planted = (mask & (tilt < NAIL_DEG)).sum(0)
    touchdowns = np.asarray(support["touchdowns"])
    posture = contact_posture_summary(
        np.where(mask, tilt, 0).sum(0), planted, count, touchdowns, steps
    )
    return (
        support
        | posture
        | dict(
            worst_fingertip_contact_tilt_deg=posture["worst_contact_tilt_deg"],
            five_finger_participation=bool(np.all((touchdowns >= 3) & (count >= 0.05 * steps))),
            non_nail_contact_fraction=(planted / steps).tolist(),
            planting_fraction=[float(p / n) if n else None for p, n in zip(planted, count)],
        )
    )


def loaded_contact(sample, crawl):
    normal = sample["normal_n"]
    return sample["geometric"] & ((normal >= LOAD_N) if crawl else (normal > LOAD_N))


def summarize_episode(trace, initial, dt, seed, *, fell, completed, episode_steps=None, crawl=False):
    columns = {
        key: np.asarray([row[key] for row in trace])
        for key in trace[0]
        if key not in {"contacts", "reward_terms"}
    }
    normal = columns["normal_n"]
    geometric = columns["geometric"]
    loaded = loaded_contact(columns, crawl)
    loaded_initial = loaded_contact(initial, crawl)
    angles = columns["roll_pitch_deg"]
    length = len(trace)
    interval = max(1, round(2 / dt))
    progress = columns["forward_m"]
    boundaries = np.r_[interval - 1 : length - 1 : interval, length - 1].astype(int)
    distances = np.diff(np.r_[0.0, progress[boundaries]])
    accumulated_load = normal.sum(0)
    total_load = accumulated_load.sum()
    surface_load = columns["surface_normal_n"].sum(0)
    surface_count = np.zeros((5, len(SURFACES)), dtype=int)
    for row in trace:
        contacts = row["contacts"]
        np.add.at(surface_count, (contacts["finger"], contacts["surface"]), 1)
    forbidden = columns["forbidden_substeps"]

    def weighted_mean(values):
        return (normal * values).sum(0) / np.maximum(accumulated_load, 1e-12)

    geometric_metrics = summarize_contact(geometric, initial["geometric"], columns["tilt_deg"], dt)
    loaded_metrics = summarize_contact(loaded, loaded_initial, columns["tilt_deg"], dt)
    if episode_steps is not None and length < episode_steps:
        # Participation refers to the full prescribed episode duration.
        for metrics in (geometric_metrics, loaded_metrics):
            for key in ("five_finger_participation", "non_nail_five_finger_participation"):
                fraction = (
                    "contact_fraction" if key.startswith("five") else "non_nail_contact_fraction"
                )
                metrics[key] = all(
                    n >= 3 and f * length >= 0.05 * episode_steps
                    for n, f in zip(metrics["touchdowns"], metrics[fraction])
                )
    return dict(
        seed=seed,
        steps=length,
        physical_steps=length,
        survival_seconds=length * dt,
        completed_episode=bool(completed),
        fell=bool(fell),
        forbidden_contact_substeps=int(forbidden.sum()),
        forbidden_contact_steps=int(
            np.count_nonzero((forbidden > 0) | columns["forbidden_endpoint"])
        ),
        forward_distance=float(progress[-1]),
        forward_distance_intervals_m=distances.tolist(),
        sustained_progress=bool(completed and np.all(distances > 0.0)),
        physical_objective_pass=bool(
            completed
            and not fell
            and progress[-1] >= 0.8
            and not np.any(forbidden)
            and not np.any(columns["forbidden_endpoint"])
        ),
        projected_forward_speed=float(progress[-1] / (length * dt)),
        geometric=geometric_metrics,
        loaded=loaded_metrics,
        mean_normal_n=normal.mean(0).tolist(),
        peak_normal_n=normal.max(0).tolist(),
        mean_tangential_n=columns["tangential_n"].mean(0).tolist(),
        peak_tangential_n=columns["tangential_n"].max(0).tolist(),
        load_share=(accumulated_load / max(total_load, 1e-12)).tolist(),
        distal_contact_point_count=surface_count.tolist(),
        surface_normal_impulse_ns=(surface_load * dt).tolist(),
        surface_load_fraction=(
            surface_load / np.maximum(accumulated_load[:, None], 1e-12)
        ).tolist(),
        load_weighted_slip_m_s=weighted_mean(columns["slip_m_s"]).tolist(),
        total_load_weighted_slip_m_s=float(
            (normal * columns["slip_m_s"]).sum() / max(total_load, 1e-12)
        ),
        roll_pitch_mean_deg=angles.mean(0).tolist(),
        roll_pitch_rms_deg=np.sqrt(np.mean(angles**2, axis=0)).tolist(),
        roll_pitch_min_deg=angles.min(0).tolist(),
        roll_pitch_max_deg=angles.max(0).tolist(),
        roll_pitch_max_abs_deg=np.abs(angles).max(0).tolist(),
        tip_offset_mean_v_m=columns["tip_offset_v_m"].mean(0).tolist(),
        tip_offset_rms_v_m=np.sqrt(np.mean(columns["tip_offset_v_m"] ** 2, axis=0)).tolist(),
        reward_components_return={
            term: float(dt * sum(row["reward_terms"][term] for row in trace))
            for term in trace[0]["reward_terms"]
        },
    )


def evaluate_checkpoint_config(cfg, payload):
    from .runner import lift_weight_for_steps

    steps = payload.get("control_steps")
    if steps is None:
        steps = (payload["iteration"] + 1) * cfg.get("rollout_steps", 24)
    steps += cfg.get("ppo_initialize", {}).get("control_steps", 0)
    env = cfg["env"] | {"lift_weight": lift_weight_for_steps(cfg, steps, 1)}
    if "yaw_start_per_env" in cfg:
        env["yaw_weight"] = (
            float(env.get("yaw_weight", 0.5)) if steps >= cfg["yaw_start_per_env"] else 0.0
        )
    return cfg | {"env": env}


def fixed_config(cfg, randomized=False):
    return EnvConfig(
        **(
            cfg["env"]
            | dict(
                task="forward",
                command=(0.05, 0.0, 0.0),
                episode_seconds=20.0,
                domain_randomization=randomized,
            )
        )
    )


def _forward_axis(control_quat):
    forward = np.empty(3)
    mujoco.mju_rotVecQuat(forward, np.array([1.0, 0.0, 0.0]), control_quat)
    forward[2] = 0.0
    return forward / np.linalg.norm(forward)


def _record_step(sample, initial, forward, nominal_tips, time_s, forbidden, endpoint, terms):
    sample.update(
        time_s=time_s,
        forward_m=(sample["qpos"][:3] - initial["qpos"][:3]) @ forward,
        tip_offset_v_m=sample["tips_v_m"] - nominal_tips,
        forbidden_substeps=forbidden,
        forbidden_endpoint=endpoint,
        reward_terms=terms,
    )


@torch.inference_mode()
def rollout_cpu(
    actor, cfg, seed, *, env=None, geometry=None, on_step=None, steps=None, randomized=False
):
    env = env or WujiEnv(fixed_config(cfg, randomized), seed=seed)
    geometry = geometry or DistalGeometry(env, env.cfg.pad_axes_local)
    obs, _ = env.reset()
    initial = sample_cpu(env, geometry)
    forward = _forward_axis(env._control_quat())
    device = next(actor.parameters()).device
    trace = []
    episode_steps = round(env.cfg.episode_seconds / env.cfg.control_dt)
    for index in range(episode_steps if steps is None else steps):
        action = actor(torch.as_tensor(obs, device=device)[None])[0].cpu().numpy()
        obs, _, _, fell, timeout, info = env.step(action, audit_substeps=True)
        sample = sample_cpu(env, geometry)
        _record_step(
            sample,
            initial,
            forward,
            env.footprint_ref if env.cfg.crawl_phase else env.nominal_tips,
            (index + 1) * env.cfg.control_dt,
            info["forbidden_substeps"],
            info["palm_contact"] or info["other_contact"],
            info["components"],
        )
        trace.append(sample)
        if on_step:
            on_step(env, geometry, sample)
        if fell or timeout:
            break
    report = summarize_episode(
        trace,
        initial,
        env.cfg.control_dt,
        seed,
        fell=fell,
        completed=timeout and not fell,
        episode_steps=episode_steps,
        crawl=bool(env.cfg.crawl_phase),
    )
    report.update(friction_scale=env.friction_scale, gain_scale=env.gain_scale)
    return report, trace


@torch.inference_mode()
def rollout_warp(actor, cfg, seed, *, device="cpu", randomized=False):
    from .mjlab_env import MjlabVectorEnv
    from .models import StateLayout

    env_cfg = fixed_config(cfg, randomized)
    # Match CPU's NumPy reset distribution for independent randomized episodes.
    env_cfg.device_reset_rng = False
    env = MjlabVectorEnv(1, env_cfg, seed=seed, device=device)
    geometry = DistalGeometry(env.reference, env_cfg.pad_axes_local)
    obs, _ = env.reset(tensor=True)
    initial = sample_warp(env, geometry)
    forward = _forward_axis(env._control_quat()[0].cpu().numpy())
    episode_steps = round(env_cfg.episode_seconds / env_cfg.control_dt)
    nominal = env.nominal_tips.cpu().numpy()
    layout = StateLayout(delay_steps=env_cfg.delay_steps)
    trace = []
    actor_device = next(actor.parameters()).device
    for index in range(episode_steps):
        action = actor(obs.to(actor_device))
        obs, state, _, fell, timeout, terms = env.step(action, tensor=True, audit_substeps=True)
        sample = sample_warp(env, geometry)
        term_values = {key: float(value[0]) for key, value in terms.items()}
        forbidden = int(term_values.pop("forbidden_substeps"))
        endpoint = bool(
            (state[0, layout.palm_contact] > 0).any() or (state[0, layout.other_contact] > 0).any()
        )
        _record_step(
            sample,
            initial,
            forward,
            env.footprint_ref[0].cpu().numpy() if env_cfg.crawl_phase else nominal,
            (index + 1) * env_cfg.control_dt,
            forbidden,
            endpoint,
            term_values,
        )
        trace.append(sample)
        if fell[0] or timeout[0]:
            break
    report = summarize_episode(
        trace,
        initial,
        env_cfg.control_dt,
        seed,
        fell=bool(fell[0]),
        completed=bool(timeout[0] and not fell[0]),
        episode_steps=episode_steps,
        crawl=bool(env_cfg.crawl_phase),
    )
    report.update(friction_scale=float(env.friction_scale[0]), gain_scale=float(env.gain_scale[0]))
    return report, trace


def aggregate(episodes):
    report = {}
    for mode in ("geometric", "loaded"):
        rows = [episode[mode] for episode in episodes]
        report[mode] = {}
        for key in (
            "five_finger_participation",
            "mean_contact_tilt_deg",
            "worst_contact_tilt_deg",
            "worst_fingertip_contact_tilt_deg",
            "worst_tip_planting_fraction",
            "non_nail_five_finger_participation",
        ):
            values = [row[key] for row in rows if row[key] is not None]
            report[mode][key] = float(np.mean(values)) if values else None
        counts = (
            np.asarray([row["contact_fraction"] for row in rows])
            * np.asarray([episode["steps"] for episode in episodes])[:, None]
        )
        total = counts.sum(0)
        angle = np.nan_to_num(np.asarray([row["pad_tilt_mean_deg"] for row in rows], dtype=float))
        pooled = (angle * counts).sum(0) / np.maximum(total, 1)
        report[mode]["pooled_per_finger_contact_tilt_deg"] = [
            float(value) if n else None for value, n in zip(pooled, total)
        ]
    report["mean_forward_distance_m"] = float(
        np.mean([row["forward_distance"] for row in episodes])
    )
    report["quality_selection_key"] = quality_selection_key(episodes)
    return report


def quality_selection_key(episodes):
    """Only eligible CPU actors enter the quality ranking. Prefer participation and planting."""
    if not episodes or any(
        not row["completed_episode"]
        or row["fell"]
        or row["forbidden_contact_steps"]
        or not np.isfinite(row["forward_distance"])
        or row["forward_distance"] < 0.8
        for row in episodes
    ):
        return None
    geom = [row["geometric"] for row in episodes]
    return [
        float(np.mean([row["non_nail_five_finger_participation"] for row in geom])),
        float(np.mean([row["five_finger_participation"] for row in geom])),
        float(np.mean([min(row["non_nail_contact_fraction"]) for row in geom])),
        float(np.mean([row["worst_tip_planting_fraction"] or 0 for row in geom])),
        -float(np.mean([np.linalg.norm(row["roll_pitch_rms_deg"]) for row in episodes])),
        -float(np.mean([row["total_load_weighted_slip_m_s"] for row in episodes])),
    ]
