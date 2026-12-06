"""Bounded ring and little-finger shape search around calibrated 302r10."""

import argparse
import json
import math
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares

from search_morphology import level_geometry, tip_mesh_bottoms
from search_nominal_stance import evaluate, terminal_contact_metrics
from wuji_dwm.env import MODEL, ROOT, WujiEnv


RING_SHIFTS_V = ((0.0, 0.0), (0.002, 0.002), (0.004, 0.004), (0.006, 0.005))
LITTLE_SHIFTS_V = ((0.0, 0.0), (0.002, 0.0), (0.003, 0.0))


def fit_tip(env, root, base, finger, destination):
    model, data = env.model, env.data
    j = slice(4 * (finger - 1), 4 * finger)
    lower = env.limits[j, 0] + 0.02
    upper = env.limits[j, 1] - 0.02
    if finger == 5:
        lower[2:] = [0.25, 0.25]
    prior = base[j]
    tip = env.tip_sites[finger - 1]

    def residual(x):
        data.qpos[:7] = root
        data.qpos[env.qidx] = base
        data.qpos[env.qidx[j]] = x
        mujoco.mj_forward(model, data)
        return np.r_[(data.site_xpos[tip] - destination) * 100, (x - prior) * 0.03]

    best = None
    for start in (np.clip(prior, lower, upper), (lower + upper) / 2):
        result = least_squares(residual, start, bounds=(lower, upper), max_nfev=80)
        if best is None or np.linalg.norm(result.fun[:3]) < np.linalg.norm(best.fun[:3]):
            best = result
    return best.x, float(np.linalg.norm(best.fun[:3]) / 100)


def finger_heading(env, finger, yaw):
    model, data = env.model, env.data
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"finger{finger}_link1")
    delta = data.site_xpos[env.tip_sites[finger - 1], :2] - data.xpos[body, :2]
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    v = delta @ rotation
    return math.degrees(math.atan2(v[1], v[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", type=int)
    args = parser.parse_args()
    seed = json.loads((ROOT / "configs/env/stance_shape_seed.json").read_text())
    search_model = ROOT / "outputs/assets/wuji_shape_seed.xml"
    tree = ET.parse(MODEL)
    palm = tree.getroot().find("worldbody/body[@name='palm_link']")
    palm.set("pos", " ".join(map(str, seed["palm_position_m"])))
    palm.set("quat", " ".join(map(str, seed["palm_quat_wxyz"])))
    tree.write(search_model, encoding="unicode", xml_declaration=True)
    env = WujiEnv(model_path=search_model)
    model, data = env.model, env.data
    root = np.asarray(seed["settled_root_pos_m"] + seed["settled_root_quat_wxyz"])
    base = np.asarray(seed["joint_positions_rad"])
    data.qpos[:7] = root
    data.qpos[env.qidx] = seed["settled_joint_positions_rad"]
    mujoco.mj_forward(model, data)
    origins = data.site_xpos[env.tip_sites].copy()
    yaw = seed["control_frame_forward_yaw_rad"]
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    records = []
    for ring_v in RING_SHIFTS_V:
        for little_v in LITTLE_SHIFTS_V:
            q = base.copy()
            targets = origins.copy()
            for finger, shift in ((4, ring_v), (5, little_v)):
                targets[finger - 1, :2] += rotation @ shift
                x, error = fit_tip(env, root, q, finger, targets[finger - 1])
                if error > 0.001:
                    break
                q[4 * (finger - 1) : 4 * finger] = x
            else:
                # Refit both pad heights using the collision meshes.
                for _ in range(2):
                    data.qpos[:7] = root
                    data.qpos[env.qidx] = q
                    mujoco.mj_forward(model, data)
                    bottoms = tip_mesh_bottoms(env)
                    for finger in (4, 5):
                        targets[finger - 1, 2] += 0.0001 - bottoms[finger - 1]
                        x, error = fit_tip(env, root, q, finger, targets[finger - 1])
                        if error > 0.001:
                            break
                        q[4 * (finger - 1) : 4 * finger] = x
                    if error > 0.001:
                        break
                if error > 0.001:
                    continue
                start = root.copy()
                start[2] += 0.002
                result = evaluate(env, q, start, check_morphology=False)
                if not result["valid"] or min(result["four_tip_margins_m"]) < 0.006:
                    continue
                if min(result["forces_n"]) < 0.2:
                    continue
                contact_quality = terminal_contact_metrics(env)
                if not contact_quality["all_terminal"]:
                    continue
                geometry = level_geometry(env)
                tips = np.asarray(geometry["tips_v_m"])
                if not (tips[4, 0] < tips[3, 0] - 0.03 and tips[3, 1] < tips[2, 1] - 0.018):
                    continue
                heading = finger_heading(env, 4, geometry["yaw_rad"])
                if heading < -75:
                    continue
                result.update(
                    index=len(records),
                    targets=q.tolist(),
                    ring_shift_v_m=ring_v,
                    little_shift_v_m=little_v,
                    ring_heading_deg=heading,
                    terminal_contacts=contact_quality,
                    **geometry,
                )
                records.append(result)
                print(
                    "valid",
                    result["index"],
                    ring_v,
                    little_v,
                    "heading",
                    round(heading, 1),
                    "m4",
                    round(min(result["four_tip_margins_m"]) * 1000, 1),
                    "force5",
                    round(result["forces_n"][4], 2),
                    flush=True,
                )
    path = ROOT / "outputs/stance_search/contact_shape_refinement.json"
    path.write_text(json.dumps({"base": "302r10", "records": records}, indent=2) + "\n")
    print("retained", len(records))
    if args.select is not None:
        record = next((x for x in records if x["index"] == args.select), None)
        if record is None:
            raise ValueError(f"candidate {args.select} not viable")
        stance = seed.copy()
        stance.update(
            source="Local contact-shape refinement of 302r10",
            palm_position_m=record["root"][:3],
            palm_height_m=record["root"][2],
            palm_quat_wxyz=record["root"][3:],
            settled_root_pos_m=record["root"][:3],
            settled_root_quat_wxyz=record["root"][3:],
            joint_positions_rad=record["targets"],
            settled_joint_positions_rad=record["settled_joints"],
            search_candidate_index=f"302r10s{args.select}",
            parent_search_candidate_index="302r10",
        )
        out = ROOT / "configs/env/nominal_stance.json"
        out.write_text(json.dumps(stance, indent=2) + "\n")
        print("selected", out)


if __name__ == "__main__":
    main()
