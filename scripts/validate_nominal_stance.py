"""Audit the calibrated stance, local fingertip workspace, and single-tip cycles."""

import json
import math

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from probe_morphology import probe
from search_nominal_stance import contact_metrics, support_margin, terminal_contact_metrics
from wuji_dwm.env import EnvConfig, ROOT, WujiEnv, quat_rotate_inverse


def workspace(env: WujiEnv, finger: int, seed: int = 100) -> dict:
    model, data = env.model, env.data
    rng = np.random.default_rng(seed + finger)
    saved = data.qpos.copy()
    j = 4 * (finger - 1)
    tip = env.tip_sites[finger - 1]
    origin = data.site_xpos[tip].copy()
    yaw = json.loads((ROOT / "configs/env/nominal_stance.json").read_text())[
        "control_frame_forward_yaw_rad"
    ]
    level_quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    base = saved[env.qidx[j : j + 4]].copy()
    reachable = []
    airborne = []
    for _ in range(1600):
        trial = np.clip(
            base + rng.uniform(-0.25, 0.25, 4),
            env.limits[j : j + 4, 0] + 0.01,
            env.limits[j : j + 4, 1] - 0.01,
        )
        if finger in (2, 3, 4) and (trial[2] < 0.15 or trial[3] < 0.06):
            continue
        data.qpos[env.qidx[j : j + 4]] = trial
        mujoco.mj_forward(model, data)
        _, forbidden, depth = contact_metrics(env)
        if forbidden or depth < -0.0003:
            continue
        difference = quat_rotate_inverse(level_quat, data.site_xpos[tip] - origin)
        reachable.append(difference)
        if difference[2] > 0.005:
            airborne.append(difference)
    data.qpos[:] = saved
    mujoco.mj_forward(model, data)
    reachable = np.asarray(reachable)
    airborne = np.asarray(airborne)
    if not len(reachable):
        raise RuntimeError(f"no valid local workspace samples for finger {finger}")
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, int(tip))
    singular = np.linalg.svd(jacp[:, env.vidx[j : j + 4]], compute_uv=False)
    return {
        "finger": finger,
        "valid_samples": len(reachable),
        "airborne_samples": len(airborne),
        "local_tip_delta_min_v_m": reachable.min(axis=0).tolist(),
        "local_tip_delta_max_v_m": reachable.max(axis=0).tolist(),
        "airborne_fore_aft_min_max_v_m": (
            [float(airborne[:, 0].min()), float(airborne[:, 0].max())] if len(airborne) else None
        ),
        "tip_jacobian_singular_values_m_per_rad": singular.tolist(),
    }


def main() -> None:
    stance = json.loads((ROOT / "configs/env/nominal_stance.json").read_text())
    env = WujiEnv(EnvConfig(task="standing"))
    forces, forbidden, depth = contact_metrics(env)
    xy = env.data.site_xpos[env.tip_sites, :2]
    hull = ConvexHull(xy)
    com = np.sum(env.data.xipos * env.model.body_mass[:, None], axis=0) / sum(env.model.body_mass)
    result = {
        "source": "CPU MuJoCo, official first-generation hand, no payload",
        "mass_kg": float(sum(env.model.body_mass)),
        "settle_seconds": stance["settle_seconds"],
        "tip_forces_n": forces.tolist(),
        "contact_flags": env._contact()[0].astype(int).tolist(),
        "forbidden_contact": forbidden,
        "terminal_contacts": terminal_contact_metrics(env),
        "max_pad_penetration_m": -depth,
        "tip_positions_world_m": env.data.site_xpos[env.tip_sites].tolist(),
        "center_of_mass_world_m": com.tolist(),
        "support_area_m2": float(hull.volume),
        "support_margin_m": support_margin(env, np.ones(5, dtype=bool)),
        "leave_one_out_margins_m": [support_margin(env, np.arange(5) != i) for i in range(5)],
        "joint_lower_reserve_rad": (env.nominal_q - env.limits[:, 0]).tolist(),
        "joint_upper_reserve_rad": (env.limits[:, 1] - env.nominal_q).tolist(),
        "workspace": [workspace(env, i) for i in range(1, 6)],
    }
    env = WujiEnv(EnvConfig(task="standing"))
    record = {
        "root": stance["settled_root_pos_m"] + stance["settled_root_quat_wxyz"],
        "settled_joints": stance["settled_joint_positions_rad"],
        "targets": stance["joint_positions_rad"],
        "tips": env.data.site_xpos[env.tip_sites].tolist(),
        "yaw_rad": stance["control_frame_forward_yaw_rad"],
    }
    result["single_finger_cycles"] = probe(env, record)
    env = WujiEnv(EnvConfig(task="standing"))
    initial = env.data.qpos[:3].copy()
    min_forces = np.full(5, np.inf)
    forbidden_steps = 0
    side_contact_steps = 0
    for step in range(1000):
        env.step(np.zeros(20))
        if step >= 800:
            f, bad, _ = contact_metrics(env)
            min_forces = np.minimum(min_forces, f)
            forbidden_steps += int(bad)
            side_contact_steps += int(not terminal_contact_metrics(env)["all_terminal"])
    result["standing_20s"] = {
        "final_contact_flags": env._contact()[0].astype(int).tolist(),
        "minimum_last_4s_forces_n": min_forces.tolist(),
        "forbidden_steps_last_4s": forbidden_steps,
        "side_contact_steps_last_4s": side_contact_steps,
        "root_drift_m": float(np.linalg.norm(env.data.qpos[:3] - initial)),
    }
    path = ROOT / "outputs/stance_search/nominal_validation.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path)
    print(
        "five cycles", all(p["lifted"] and p["replanted"] for p in result["single_finger_cycles"])
    )


if __name__ == "__main__":
    main()
