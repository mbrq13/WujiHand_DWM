"""Search broad WUJI claw footprints and palm inclinations in the level frame.

Targets are fingertip locations, not copied joint angles. Each surviving IK
candidate holds fixed position targets for four seconds in CPU MuJoCo.
"""

from __future__ import annotations

import argparse
import json
import math
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares

from search_nominal_stance import contact_metrics, evaluate
from wuji_dwm.env import MODEL, ROOT, WujiEnv, quat_rotate_inverse


OUT = ROOT / "outputs/stance_search/broad_candidates.json"
TEMPLATES = np.array(
    [
        [[0.003, 0.032], [0.118, 0.066], [0.090, 0.015], [0.085, -0.045], [0.030, -0.050]],
        [[-0.005, 0.040], [0.110, 0.055], [0.100, 0.005], [0.080, -0.040], [0.020, -0.060]],
        [[0.015, 0.030], [0.130, 0.060], [0.105, 0.020], [0.095, -0.040], [0.040, -0.055]],
        [[0.000, 0.035], [0.105, 0.070], [0.080, 0.020], [0.070, -0.040], [0.025, -0.065]],
        [[0.000, 0.040], [0.090, 0.055], [0.100, 0.010], [0.085, -0.040], [0.020, -0.050]],
        [[0.005, 0.035], [0.095, 0.055], [0.105, 0.015], [0.090, -0.045], [0.025, -0.055]],
        [[-0.005, 0.045], [0.085, 0.055], [0.095, 0.020], [0.075, -0.040], [0.015, -0.050]],
        [[0.000, 0.035], [0.100, 0.050], [0.105, 0.010], [0.080, -0.045], [0.020, -0.055]],
    ]
)
SITE_Z = np.array([0.0046, 0.0013, 0.0048, 0.0032, 0.0035])


def tilted_root(base: np.ndarray, pitch: float, roll: float, height: float) -> np.ndarray:
    root = base.copy()
    q_pitch = np.empty(4)
    q_roll = np.empty(4)
    tmp = np.empty(4)
    mujoco.mju_axisAngle2Quat(q_pitch, np.array([0.0, 1.0, 0.0]), math.radians(pitch))
    mujoco.mju_axisAngle2Quat(q_roll, np.array([1.0, 0.0, 0.0]), math.radians(roll))
    mujoco.mju_mulQuat(tmp, q_pitch, q_roll)
    mujoco.mju_mulQuat(root[3:7], tmp, base[3:7])
    root[2] = height
    return root


def level_geometry(env: WujiEnv) -> dict:
    model, data = env.model, env.data
    palm = env.palm_body
    distal = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"finger{i}_link4") for i in range(2, 6)
    ]
    direction = data.xpos[distal].mean(axis=0) - data.xpos[palm]
    yaw = math.atan2(direction[1], direction[0])
    qv = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    tips = np.array(
        [quat_rotate_inverse(qv, data.site_xpos[site] - data.xpos[palm]) for site in env.tip_sites]
    )
    com = np.sum(data.xipos * model.body_mass[:, None], axis=0) / sum(model.body_mass)
    com_v = quat_rotate_inverse(qv, com - data.xpos[palm])
    return {"yaw_rad": yaw, "tips_v_m": tips.tolist(), "com_v_m": com_v.tolist()}


def shape_loss(tips: np.ndarray, q: np.ndarray, limits: np.ndarray) -> tuple[float, dict]:
    x, y = tips[:, 0], tips[:, 1]
    central = x[1:4]
    rear = x[[0, 4]]
    defects = {
        "central_forward_m": max(0.0, 0.075 - float(min(central))),
        "rear_offset_m": max(0.0, 0.025 - float(min(central) - max(rear))),
        "index_middle_gap_m": max(0.0, 0.018 - float(y[1] - y[2])),
        "middle_ring_gap_m": max(0.0, 0.018 - float(y[2] - y[3])),
        "rear_lateral_span_m": max(0.0, 0.075 - float(y[0] - y[4])),
        "thumb_lateral_m": max(0.0, 0.015 - float(y[0] - y[2])),
        "little_lateral_m": max(0.0, 0.015 - float(y[2] - y[4])),
        "fore_aft_span_m": max(0.0, 0.095 - float(max(central) - min(rear))),
    }
    reserve = np.minimum(q - limits[:, 0], limits[:, 1] - q)
    joint_deficit = sum(
        max(0.0, 0.10 - reserve[4 * f + j]) for f in (1, 2, 3) for j in (0, 1, 2, 3)
    )
    defects["central_joint_reserve_rad"] = float(joint_deficit)
    loss = sum((v / 0.010) ** 2 for k, v in defects.items() if k.endswith("_m"))
    loss += (joint_deficit / 0.20) ** 2
    return float(loss), defects


def inverse_footprint(
    env: WujiEnv,
    root: np.ndarray,
    targets: np.ndarray,
    preferred: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray | None, list[float], int | None]:
    model, data = env.model, env.data
    q = preferred.copy()
    data.qpos[:7] = root
    errors = []
    for finger in range(1, 6):
        j = 4 * (finger - 1)
        lower = env.limits[j : j + 4, 0] + 0.015
        upper = env.limits[j : j + 4, 1] - 0.015
        if finger in (2, 3, 4):
            lower[2:] = np.maximum(lower[2:], [0.15, 0.10])
            upper[2:] = np.minimum(upper[2:], [1.20, 1.20])
        if finger == 5:
            lower[2:] = np.maximum(lower[2:], [0.08, 0.08])
            upper[2:] = np.minimum(upper[2:], [0.90, 0.90])
        prior = np.clip(preferred[j : j + 4], lower, upper)
        tip = int(env.tip_sites[finger - 1])

        target = targets[finger - 1]

        def residual(x: np.ndarray, j=j, tip=tip, prior=prior, target=target) -> np.ndarray:
            q[j : j + 4] = x
            data.qpos[env.qidx] = q
            mujoco.mj_forward(model, data)
            error = data.site_xpos[tip] - target
            return np.r_[error * 120, (x - prior) * 0.04]

        best = None
        for start in (prior, np.clip(reference[j : j + 4], lower, upper)):
            result = least_squares(residual, start, bounds=(lower, upper), max_nfev=55)
            if best is None or np.linalg.norm(result.fun[:3]) < np.linalg.norm(best.fun[:3]):
                best = result
        error = float(np.linalg.norm(best.fun[:3]) / 120)
        errors.append(error)
        if error > 0.005:
            return None, errors, finger
        q[j : j + 4] = best.x
    return q, errors, None


def tip_mesh_bottoms(env: WujiEnv) -> np.ndarray:
    model, data = env.model, env.data
    bottoms = []
    for geom in env.tip_geoms:
        mesh = int(model.geom_dataid[geom])
        first = model.mesh_vertadr[mesh]
        count = model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[first : first + count]
        world = data.geom_xpos[geom] + vertices @ data.geom_xmat[geom].reshape(3, 3).T
        bottoms.append(float(world[:, 2].min()))
    return np.asarray(bottoms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=320)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    original = json.loads((ROOT / "configs/env/stance_search_seed.json").read_text())
    # Fix the MJCF reference root as well as the IK seeds. MuJoCo's compiled
    # free-body reference pose affects contact numerics after reset.
    search_model = ROOT / "outputs/assets/wuji_search_seed.xml"
    tree = ET.parse(MODEL)
    palm = tree.getroot().find("worldbody/body[@name='palm_link']")
    reference_root = original["search_model_root_pose"]
    palm.set("pos", " ".join(map(str, reference_root[:3])))
    palm.set("quat", " ".join(map(str, reference_root[3:])))
    tree.write(search_model, encoding="unicode", xml_declaration=True)
    env = WujiEnv(model_path=search_model)
    model, data = env.model, env.data
    base_root = np.asarray(original["root_position_m"] + original["root_quat_wxyz"], dtype=float)
    current = np.asarray(original["search_reference_joint_positions_rad"], dtype=float)
    seed_yaw = float(original["search_frame_forward_yaw_rad"])
    rotation = np.array(
        [[math.cos(seed_yaw), -math.sin(seed_yaw)], [math.sin(seed_yaw), math.cos(seed_yaw)]]
    )
    results = []
    counts = {"ik": 0, "initial": 0, "settled": 0, "shape": 0}
    ik_fingers = {str(i): 0 for i in range(1, 6)}
    for index in range(args.count):
        family = index % len(TEMPLATES)
        target_v = TEMPLATES[family].copy()
        target_v += rng.uniform(-0.012, 0.012, size=(5, 2))
        pitch = float(rng.uniform(-12, 12) if family < 4 else rng.uniform(-5, 9))
        roll = float(rng.uniform(-10, 10) if family < 4 else rng.uniform(1, 11))
        height = float(rng.uniform(0.135, 0.147))
        root = tilted_root(base_root, pitch, roll, height)
        desired = np.c_[
            root[:2] + target_v @ rotation.T, SITE_Z + rng.uniform(-0.0007, 0.0007, size=5)
        ]
        preferred = current.copy()
        preferred += rng.uniform(-0.30, 0.30, size=20)
        preferred[2:4] = rng.uniform(-0.1, 0.5, size=2)
        preferred[18:20] = rng.uniform(0.12, 0.55, size=2)
        q, ik_errors, failed_finger = inverse_footprint(env, root, desired, preferred, current)
        if q is None:
            counts["ik"] += 1
            ik_fingers[str(failed_finger)] += 1
            continue
        # Site origins are not pad bottoms. Refit each tip height using the
        # transformed collision mesh so all five pads start near the floor.
        for _ in range(2):
            data.qpos[:7] = root
            data.qpos[env.qidx] = q
            mujoco.mj_forward(model, data)
            desired[:, 2] += 0.0001 - tip_mesh_bottoms(env)
            q, ik_errors, failed_finger = inverse_footprint(env, root, desired, q, current)
            if q is None:
                break
        if q is None:
            counts["ik"] += 1
            ik_fingers[str(failed_finger)] += 1
            continue
        data.qpos[:7] = root
        data.qpos[env.qidx] = q
        mujoco.mj_forward(model, data)
        _, forbidden, depth = contact_metrics(env)
        if forbidden:
            counts["initial"] += 1
            continue
        if depth < -0.0002:
            root[2] += min(0.008, -depth + 0.0003)
        result = evaluate(env, q, root, check_morphology=False)
        if not result["valid"]:
            counts["settled"] += 1
            continue
        geom = level_geometry(env)
        tips = np.asarray(geom["tips_v_m"])
        loss, defects = shape_loss(tips, q, env.limits)
        result.update(
            index=index,
            family=family,
            target_tips_v_m=target_v.tolist(),
            pitch_delta_deg=pitch,
            roll_delta_deg=roll,
            start_height_m=height,
            targets=q.tolist(),
            ik_errors_m=ik_errors,
            **geom,
            shape_loss=loss,
            shape_defects=defects,
        )
        if loss > 8.0:
            counts["shape"] += 1
            continue
        results.append(result)
        print(
            "valid",
            index,
            "shape",
            round(loss, 2),
            "tilt",
            round(pitch),
            round(roll),
            "tips",
            np.round(tips[:, :2], 3).tolist(),
            flush=True,
        )
    results.sort(key=lambda x: (x["shape_loss"], -min(x["four_tip_margins_m"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "attempted": args.count,
                "rejections": counts,
                "ik_failure_finger": ik_fingers,
                "candidates": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"retained {len(results)} of {args.count}; {counts}; {ik_fingers}")


if __name__ == "__main__":
    main()
