"""Bounded index refinement around nominal candidate 302; preserve rear supports."""

import argparse
import json
import math
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares

from search_morphology import level_geometry, tip_mesh_bottoms
from search_nominal_stance import evaluate
from wuji_dwm.env import MODEL, ROOT, WujiEnv


def fit_index(env, root, base, target, q2_upper, q2_prior):
    model, data = env.model, env.data
    j = slice(4, 8)
    lower = env.limits[j, 0] + 0.02
    upper = env.limits[j, 1] - 0.02
    upper[1] = q2_upper
    lower[2:] = [0.20, 0.15]
    prior = base[j].copy()
    prior[1] = q2_prior
    tip = env.tip_sites[1]

    def residual(x):
        data.qpos[:7] = root
        data.qpos[env.qidx] = base
        data.qpos[env.qidx[j]] = x
        mujoco.mj_forward(model, data)
        return np.r_[(data.site_xpos[tip] - target) * 120, (x - prior) * 0.03]

    best = None
    for start in (np.clip(base[j], lower, upper), np.clip(prior, lower, upper)):
        result = least_squares(residual, start, bounds=(lower, upper), max_nfev=80)
        if best is None or np.linalg.norm(result.fun[:3]) < np.linalg.norm(best.fun[:3]):
            best = result
    error = float(np.linalg.norm(best.fun[:3]) / 120)
    return best.x, error


def profile(env):
    model, data = env.model, env.data
    geom = level_geometry(env)
    yaw = geom["yaw_rad"]
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    out = []
    for finger in (2, 3, 4):
        points = []
        for link in (1, 2, 3, 4):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"finger{finger}_link{link}")
            delta = data.xpos[body] - data.xpos[env.palm_body]
            points.append([*(delta[:2] @ rotation), float(delta[2])])
        delta = data.site_xpos[env.tip_sites[finger - 1]] - data.xpos[env.palm_body]
        points.append([*(delta[:2] @ rotation), float(delta[2])])
        out.append(points)
    return np.asarray(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=int, help="write one candidate to nominal_stance.json")
    args = parser.parse_args()
    seed = json.loads((ROOT / "configs/env/stance_refinement_seed.json").read_text())
    search_model = ROOT / "outputs/assets/wuji_refinement_seed.xml"
    tree = ET.parse(MODEL)
    palm = tree.getroot().find("worldbody/body[@name='palm_link']")
    palm.set("pos", " ".join(map(str, seed["palm_position_m"])))
    palm.set("quat", " ".join(map(str, seed["palm_quat_wxyz"])))
    tree.write(search_model, encoding="unicode", xml_declaration=True)
    env = WujiEnv(model_path=search_model)
    base = np.asarray(seed["joint_positions_rad"], dtype=float)
    root = np.asarray(seed["settled_root_pos_m"] + seed["settled_root_quat_wxyz"], dtype=float)
    env.data.qpos[:7] = root
    env.data.qpos[env.qidx] = seed["settled_joint_positions_rad"]
    mujoco.mj_forward(env.model, env.data)
    original_tip = env.data.site_xpos[env.tip_sites[1]].copy()
    original_profile = profile(env)
    records = []
    index = 0
    for q2_upper in (0.36, 0.38, 0.40, 0.42):
        for dx in (-0.003, 0.0, 0.003):
            for dy in (-0.008, -0.006, -0.004):
                target = original_tip + [dx, dy, 0]
                x, error = fit_index(env, root, base, target, q2_upper, 0.30)
                if error > 0.001:
                    continue
                q = base.copy()
                q[4:8] = x
                # Match pad bottom height for the new index curl.
                for _ in range(2):
                    env.data.qpos[:7] = root
                    env.data.qpos[env.qidx] = q
                    mujoco.mj_forward(env.model, env.data)
                    target[2] += 0.0001 - tip_mesh_bottoms(env)[1]
                    x, error = fit_index(env, root, base, target, q2_upper, 0.30)
                    if error > 0.001:
                        break
                    q[4:8] = x
                if error > 0.001:
                    continue
                release_root = root.copy()
                release_root[2] += 0.002
                result = evaluate(env, q, release_root, check_morphology=False)
                if not result["valid"]:
                    continue
                if min(result["four_tip_margins_m"]) < 0.007:
                    continue
                if min(result["forces_n"]) < 0.20:
                    continue
                geom = level_geometry(env)
                p = profile(env)
                # All central tips must return inward from their middle links.
                if not np.all(np.max(p[:, 2:4, 0], axis=1) - p[:, 4, 0] > 0.008):
                    continue
                tips = np.asarray(geom["tips_v_m"])
                if not (tips[1, 1] - tips[2, 1] > 0.025 and np.all(tips[1:4, 0] > 0.07)):
                    continue
                result.update(
                    index=index,
                    target_delta_world_m=[dx, dy],
                    index_q2_upper=q2_upper,
                    targets=q.tolist(),
                    profile_v_m=p.tolist(),
                    profile_302_v_m=original_profile.tolist(),
                    **geom,
                )
                records.append(result)
                print(
                    index,
                    "q2",
                    round(q[5], 3),
                    "margin4",
                    round(min(result["four_tip_margins_m"]) * 1000, 1),
                    "forces",
                    np.round(result["forces_n"], 2).tolist(),
                    flush=True,
                )
                index += 1
    output = ROOT / "outputs/stance_search/local_refinement.json"
    output.write_text(json.dumps({"base_candidate": 302, "records": records}, indent=2) + "\n")
    print("retained", len(records))
    if args.select is not None:
        record = next((c for c in records if c["index"] == args.select), None)
        if record is None:
            raise ValueError(f"candidate {args.select} did not pass local physical filters")
        stance = seed.copy()
        stance.update(
            source="Local refinement of candidate 302 with forward index replant",
            palm_position_m=record["root"][:3],
            palm_height_m=record["root"][2],
            palm_quat_wxyz=record["root"][3:],
            settled_root_pos_m=record["root"][:3],
            settled_root_quat_wxyz=record["root"][3:],
            joint_positions_rad=record["targets"],
            settled_joint_positions_rad=record["settled_joints"],
            search_candidate_index=f"302r{args.select}",
            parent_search_candidate_index=302,
        )
        destination = ROOT / "configs/env/nominal_stance.json"
        destination.write_text(json.dumps(stance, indent=2) + "\n")
        print("selected", destination)


if __name__ == "__main__":
    main()
