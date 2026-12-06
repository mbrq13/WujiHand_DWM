"""Measure individual lift/replant options for settled broad-search stances.

The probe tests small independent motions; it does not encode a gait in the
environment or the policy. A trial succeeds only with the other four pads
loaded and the projected center of mass inside their support polygon.
"""

import argparse
import json
import math

import mujoco
import numpy as np
from scipy.optimize import least_squares

from search_nominal_stance import contact_metrics, support_margin, terminal_contact_metrics
from wuji_dwm.env import ROOT, WujiEnv


def solve_tip(env, finger, qpos, destination, prior):
    j = 4 * (finger - 1)
    lower = env.limits[j : j + 4, 0] + 0.015
    upper = env.limits[j : j + 4, 1] - 0.015
    if finger in (2, 3, 4):
        lower[2:] = np.maximum(lower[2:], [0.15, 0.08])
    if finger == 5:
        lower[2:] = np.maximum(lower[2:], [0.08, 0.08])
    tip = int(env.tip_sites[finger - 1])
    data = env.data
    data.qpos[:] = qpos

    def residual(x):
        data.qpos[env.qidx[j : j + 4]] = x
        mujoco.mj_forward(env.model, data)
        return np.r_[(data.site_xpos[tip] - destination) * 100, (x - prior) * 0.04]

    best = None
    for start in (np.clip(prior, lower, upper), (lower + upper) / 2):
        result = least_squares(residual, start, bounds=(lower, upper), max_nfev=60)
        if best is None or np.linalg.norm(result.fun[:3]) < np.linalg.norm(best.fun[:3]):
            best = result
    return best.x, float(np.linalg.norm(best.fun[:3]) / 100)


def probe(env, record, fingers=range(1, 6), transfer=None):
    model, data = env.model, env.data
    yaw = record["yaw_rad"]
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    base = np.asarray(record["targets"])
    settled = np.r_[record["root"], record["settled_joints"]]
    directions = [
        (0.006, 0.0),
        (-0.006, 0.0),
        (0.0, 0.006),
        (0.0, -0.006),
        (0.005, 0.005),
        (-0.005, -0.005),
    ]
    results = []
    for finger in fingers:
        j = 4 * (finger - 1)
        active = np.arange(5) != finger - 1
        successes = []
        failures = []
        for shift_v in directions:
            mujoco.mj_resetData(model, data)
            data.qpos[:] = settled
            data.ctrl[:] = base
            mujoco.mj_forward(model, data)
            original = data.qpos.copy()
            original_tip = data.site_xpos[env.tip_sites[finger - 1]].copy()
            delta = rotation @ shift_v
            destination = original_tip + [delta[0], delta[1], 0.010]
            lift_q, error = solve_tip(env, finger, original, destination, base[j : j + 4])
            if error > 0.0025:
                failures.append("ik")
                continue
            data.qpos[:] = original
            data.qvel[:] = 0
            data.ctrl[:] = base
            bad = False
            assist = (transfer or {}).get(finger, {})
            for joint, delta_joint in assist.items():
                data.ctrl[joint] = np.clip(base[joint] + delta_joint, *env.limits[joint])
            if assist:
                mujoco.mj_forward(model, data)
                for _ in range(round(0.3 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                    bad |= contact_metrics(env)[1]
                preload_forces, _, _ = contact_metrics(env)
                if bad or np.any(preload_forces < 0.08) or not terminal_contact_metrics(env)[
                    "all_terminal"
                ]:
                    failures.append("preload")
                    continue
            data.ctrl[j : j + 4] = lift_q
            mujoco.mj_forward(model, data)
            for _ in range(round(0.7 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                bad |= contact_metrics(env)[1]
            forces, forbidden, _ = contact_metrics(env)
            terminal_lift = terminal_contact_metrics(env)["all_terminal"]
            margin = support_margin(env, active)
            lifted = data.site_xpos[env.tip_sites[finger - 1]].copy()
            lift_ok = (
                not bad
                and not forbidden
                and terminal_lift
                and forces[finger - 1] < 0.05
                and np.all(forces[active] > 0.08)
                and margin > 0
                and lifted[2] > original_tip[2] + 0.004
            )
            if not lift_ok:
                failures.append("dynamics")
                continue
            lifted_qpos = data.qpos.copy()
            lifted_qvel = data.qvel.copy()
            # A distinct target 4 mm from the original foothold tests reposition.
            replant_destination = original_tip + [delta[0] * 0.67, delta[1] * 0.67, 0.0]
            replant_q, replant_error = solve_tip(
                env, finger, original, replant_destination, base[j : j + 4]
            )
            if replant_error > 0.0025:
                failures.append("replant_ik")
                continue
            # The IK solver changes qpos; restore the lifted dynamic state.
            data.qpos[:] = lifted_qpos
            data.qvel[:] = lifted_qvel
            data.ctrl[:] = base
            data.ctrl[j : j + 4] = replant_q
            mujoco.mj_forward(model, data)
            for _ in range(round(0.9 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                bad |= contact_metrics(env)[1]
            if assist:
                for joint in assist:
                    data.ctrl[joint] = base[joint]
                for _ in range(round(0.3 / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                    bad |= contact_metrics(env)[1]
            final_forces, forbidden, _ = contact_metrics(env)
            terminal_replant = terminal_contact_metrics(env)["all_terminal"]
            final_tip = data.site_xpos[env.tip_sites[finger - 1]].copy()
            offset_v = rotation.T @ (final_tip[:2] - original_tip[:2])
            root_offset_v = rotation.T @ (data.qpos[:2] - original[:2])
            replant_ok = (
                not bad
                and not forbidden
                and terminal_replant
                and np.all(final_forces > 0.08)
                and np.dot(offset_v, shift_v) > 0.000008
            )
            successes.append(
                {
                    "shift_v_m": list(shift_v),
                    "lifted": True,
                    "replanted": bool(replant_ok),
                    "lift_forces_n": forces.tolist(),
                    "replant_forces_n": final_forces.tolist(),
                    "four_tip_margin_m": margin,
                    "tip_offset_v_m": offset_v.tolist(),
                    "root_offset_v_m": root_offset_v.tolist(),
                }
            )
        results.append(
            {
                "finger": finger,
                "options": successes,
                "lifted": bool(successes),
                "replanted": any(s["replanted"] for s in successes),
                "failed_trials": failures,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    records = {
        c["index"]: c
        for c in json.loads((ROOT / "outputs/stance_search/broad_candidates.json").read_text())[
            "candidates"
        ]
    }
    env = WujiEnv()
    result = {str(i): probe(env, records[i]) for i in args.indices}
    path = ROOT / "outputs/stance_search/morphology_probes.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    for index, rows in result.items():
        print(index, [(r["finger"], r["lifted"], r["replanted"]) for r in rows])


if __name__ == "__main__":
    main()
