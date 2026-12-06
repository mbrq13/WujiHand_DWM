"""Local, morphology-constrained search for a five-tip WUJI stance.

Every simulated candidate holds its joint targets for four seconds. The
search deliberately scores support, joint reserve and single-finger motion;
it does not impose a contact schedule or a gait.
"""

# Closures inside finger loops are passed immediately to least_squares.
# ruff: noqa: B023

from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from wuji_dwm.env import ROOT, WujiEnv


OUT = ROOT / "outputs/stance_search"


def contact_metrics(env: WujiEnv) -> tuple[np.ndarray, bool, float]:
    forces = np.zeros(5)
    forbidden = False
    deepest = 0.0
    for k, con in enumerate(env.data.contact):
        deepest = min(deepest, float(con.dist))
        if env.ground_id not in (con.geom1, con.geom2):
            forbidden = True
            continue
        geom = con.geom2 if con.geom1 == env.ground_id else con.geom1
        match = np.flatnonzero(env.tip_geoms == geom)
        if len(match) == 0:
            forbidden = True
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, k, wrench)
        forces[match[0]] += max(0.0, wrench[0])
    return forces, forbidden, deepest


def terminal_contact_metrics(env: WujiEnv, threshold: float = 0.85) -> dict:
    """Locate ground contacts along each terminal collision mesh's distal axis.

    A fraction of one is the far end of the tip mesh. Contacts below the
    threshold carry load on its proximal side rather than its terminal cap.
    """
    model, data = env.model, env.data
    fractions = [[] for _ in range(5)]
    side_forces = np.zeros(5)
    for k, contact in enumerate(data.contact):
        if env.ground_id not in (contact.geom1, contact.geom2):
            continue
        geom = contact.geom2 if contact.geom1 == env.ground_id else contact.geom1
        match = np.flatnonzero(env.tip_geoms == geom)
        if not len(match):
            continue
        finger = int(match[0])
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"finger{finger + 1}_link4"
        )
        direction = data.site_xpos[env.tip_sites[finger]] - data.xpos[body]
        direction /= np.linalg.norm(direction)
        mesh = int(model.geom_dataid[geom])
        first = model.mesh_vertadr[mesh]
        count = model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[first : first + count]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        local_axis = rotation.T @ direction
        axial = vertices @ local_axis
        local_contact = rotation.T @ (contact.pos - data.geom_xpos[geom])
        fraction = float((local_contact @ local_axis - axial.min()) / (axial.max() - axial.min()))
        fractions[finger].append(fraction)
        if fraction < threshold:
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, k, wrench)
            side_forces[finger] += max(0.0, wrench[0])
    return {
        "axial_contact_fractions": fractions,
        "side_contact_forces_n": side_forces.tolist(),
        "all_terminal": bool(np.all(side_forces < 0.02)),
    }


def support_margin(env: WujiEnv, active: np.ndarray) -> float:
    xy = env.data.site_xpos[env.tip_sites[active], :2]
    if len(xy) < 3:
        return -1.0
    com = np.sum(env.data.xipos * env.model.body_mass[:, None], axis=0)[:2] / sum(
        env.model.body_mass
    )
    hull = ConvexHull(xy)
    return float(-np.max(hull.equations[:, :2] @ com + hull.equations[:, 2]))


def morphological_check(env: WujiEnv, q: np.ndarray) -> bool:
    if np.any(q < env.limits[:, 0] + 0.01) or np.any(q > env.limits[:, 1] - 0.01):
        return False
    # The three forward digits flex at both interphalangeal joints. Their
    # parent axes are +Y; positive angles fold the distal chain palmward.
    for finger in (2, 3, 4):
        j = 4 * (finger - 1)
        if not (0.15 <= q[j + 2] <= 0.95 and 0.06 <= q[j + 3] <= 0.90):
            return False
    mujoco.mj_forward(env.model, env.data)
    # In the settled manual pose each successive forward segment has less
    # +X reach; this guards against inverted, backward-bending fingers.
    for finger in (2, 3, 4):
        bodies = [
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"finger{finger}_link{k}")
            for k in (2, 3, 4)
        ]
        points = np.vstack((env.data.xpos[bodies], env.data.site_xpos[env.tip_sites[finger - 1]]))
        lengths = np.diff(points[:, 0])
        if not (lengths[0] > lengths[1] - 0.003 and lengths[1] > lengths[2] - 0.003):
            return False
    return True


def make_candidate(
    env: WujiEnv, base: np.ndarray, tip_target: np.ndarray, delta: np.ndarray
) -> np.ndarray | None:
    q = base.copy()
    # Change distal flexion and replant the tip with proximal flexion and
    # abduction, retaining the manual hand's forward, concave silhouette.
    for finger in (2, 3, 4):
        j = 4 * (finger - 1)
        q[j + 2 : j + 4] += delta[finger - 2]
        if np.any(q[j + 2 : j + 4] < env.limits[j + 2 : j + 4, 0] + 0.02):
            return None

        def residual(x: np.ndarray) -> np.ndarray:
            q[j : j + 2] = x
            env.data.qpos[env.qidx] = q
            mujoco.mj_forward(env.model, env.data)
            error = env.data.site_xpos[env.tip_sites[finger - 1]] - tip_target[finger - 1]
            return np.r_[error * [25, 25, 60], (x - base[j : j + 2]) * 0.12]

        result = least_squares(
            residual,
            base[j : j + 2],
            bounds=(env.limits[j : j + 2, 0] + 0.018, env.limits[j : j + 2, 1] - 0.018),
            max_nfev=30,
        )
        q[j : j + 2] = result.x
        if np.linalg.norm(result.fun[:3]) > 0.25:
            return None
    return q


def reposition_candidate(
    env: WujiEnv, base: np.ndarray, middle_xy: tuple[float, float], little_xy: tuple[float, float]
) -> np.ndarray | None:
    q = base.copy()
    for finger, xy in ((3, middle_xy), (5, little_xy)):
        j = 4 * (finger - 1)
        destination = np.r_[xy, 0.002]
        lower = env.limits[j : j + 4, 0] + 0.01
        upper = env.limits[j : j + 4, 1] - 0.01
        preferred = base[j : j + 4].copy()
        if finger == 3:
            lower[2:] = np.maximum(lower[2:], [0.15, 0.06])
            preferred = np.array([0.6, 0.4, 0.6, 0.7])
        else:
            preferred = np.array([1.0, 0.05, 0.2, 0.2])

        def residual(x: np.ndarray) -> np.ndarray:
            q[j : j + 4] = x
            env.data.qpos[env.qidx] = q
            mujoco.mj_forward(env.model, env.data)
            error = env.data.site_xpos[env.tip_sites[finger - 1]] - destination
            return np.r_[error * 100, (x - preferred) * 0.05]

        result = least_squares(residual, preferred, bounds=(lower, upper), max_nfev=70)
        q[j : j + 4] = result.x
        if np.linalg.norm(result.fun[:3]) / 100 > 0.002:
            return None
    return q


def evaluate(
    env: WujiEnv, q: np.ndarray, root: np.ndarray, check_morphology: bool = True
) -> dict:
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[:7] = root
    env.data.qpos[env.qidx] = q
    env.data.ctrl[:] = q
    mujoco.mj_forward(env.model, env.data)
    if check_morphology and not morphological_check(env, q):
        return {"valid": False, "reason": "morphology"}
    initial_forces, initial_forbidden, initial_depth = contact_metrics(env)
    if initial_forbidden or initial_depth < -0.0005:
        return {"valid": False, "reason": "initial collision"}
    min_forces = np.full(5, np.inf)
    forbidden_steps = 0
    for step in range(round(4.0 / env.model.opt.timestep)):
        mujoco.mj_step(env.model, env.data)
        if step >= round(3.0 / env.model.opt.timestep) and step % 10 == 0:
            forces, forbidden, _ = contact_metrics(env)
            min_forces = np.minimum(min_forces, forces)
            forbidden_steps += int(forbidden)
    forces, forbidden, depth = contact_metrics(env)
    margin = support_margin(env, np.ones(5, dtype=bool))
    four_margins = [support_margin(env, np.arange(5) != i) for i in range(5)]
    reserve = np.minimum(q - env.limits[:, 0], env.limits[:, 1] - q)
    # Higher force entropy reduces reliance on one digit. Longitudinal tip
    # range and joint reserve preserve room for DWM to discover stepping.
    weights = forces / max(sum(forces), 1e-8)
    entropy = float(-np.sum(weights * np.log(np.maximum(weights, 1e-8))) / np.log(5))
    reach = env.data.site_xpos[env.tip_sites, 0]
    span = float(max(reach) - min(reach))
    valid = bool(
        np.all(forces > 0.12)
        and np.all(min_forces > 0.08)
        and not forbidden
        and forbidden_steps == 0
        and depth > -0.0005
        and margin > 0.012
    )
    score = (
        2.0 * entropy
        + 14.0 * margin
        + 1.5 * span
        + 0.12 * float(np.mean(np.minimum(reserve, 0.35)))
    )
    return {
        "valid": valid,
        "score": score,
        "forces_n": forces.tolist(),
        "minimum_last_second_forces_n": min_forces.tolist(),
        "force_entropy": entropy,
        "support_margin_m": margin,
        "four_tip_margins_m": four_margins,
        "longitudinal_span_m": span,
        "joint_reserve_rad": reserve.tolist(),
        "forbidden_steps_last_second": forbidden_steps,
        "max_penetration_m": -depth,
        "root": env.data.qpos[:7].tolist(),
        "settled_joints": env.data.qpos[env.qidx].tolist(),
        "tips": env.data.site_xpos[env.tip_sites].tolist(),
        "initial_forces_n": initial_forces.tolist(),
    }


def release_and_replant(
    env: WujiEnv,
    record: dict,
    transfer: dict[int, dict[int, float]] | None = None,
    replant_depth: float = 0.0,
    replant_shifts: dict[int, float] | None = None,
) -> list[dict]:
    """Probe each digit independently; no periodic sequence is assumed."""
    results = []
    model, data = env.model, env.data
    settled_qpos = np.r_[record["root"], record["settled_joints"]]
    for finger in range(1, 6):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = settled_qpos
        data.ctrl[:] = record["targets"]
        mujoco.mj_forward(model, data)
        original = data.qpos.copy()
        initial_root = data.qpos[:3].copy()
        tip_id = env.tip_sites[finger - 1]
        original_tip = data.site_xpos[tip_id].copy()
        direction = -1.0 if finger in (1, 5) else 1.0
        j = 4 * (finger - 1)
        base = np.asarray(record["targets"])
        lower = env.limits[j : j + 4, 0] + 0.01
        upper = env.limits[j : j + 4, 1] - 0.01
        if finger in (2, 3, 4):
            lower[2:] = np.maximum(lower[2:], [0.15, 0.06])

        def solve(destination: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float]:
            def residual(x: np.ndarray) -> np.ndarray:
                data.qpos[env.qidx[j : j + 4]] = x
                mujoco.mj_forward(model, data)
                error = data.site_xpos[tip_id] - destination
                return np.r_[error * 100, (x - base[j : j + 4]) * 0.25]

            result = least_squares(residual, seed, bounds=(lower, upper), max_nfev=45)
            data.qpos[:] = original
            mujoco.mj_forward(model, data)
            return result.x, float(np.linalg.norm(result.fun[:3]) / 100)

        lifted = original_tip + [direction * 0.008, 0.0, 0.012]
        lift_q, lift_error = solve(lifted, np.clip(base[j : j + 4], lower, upper))
        data.qpos[:] = original
        data.qvel[:] = 0
        data.ctrl[:] = base
        mujoco.mj_forward(model, data)
        bad = False
        preload_forces = None
        for joint, delta in (transfer or {}).get(finger, {}).items():
            data.ctrl[joint] = np.clip(base[joint] + delta, *env.limits[joint])
        if (transfer or {}).get(finger):
            for _ in range(round(0.5 / model.opt.timestep)):
                mujoco.mj_step(model, data)
                bad |= contact_metrics(env)[1]
            preload_forces = contact_metrics(env)[0].tolist()
        data.ctrl[j : j + 4] = lift_q
        for _ in range(round(0.8 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            bad |= contact_metrics(env)[1]
        lift_tip = data.site_xpos[tip_id].copy()
        lift_forces, forbidden, _ = contact_metrics(env)
        active = np.ones(5, dtype=bool)
        active[finger - 1] = False
        lift_margin = support_margin(env, active)
        lifted_ok = bool(
            lift_error < 0.003
            and lift_tip[2] > original_tip[2] + 0.005
            and direction * (lift_tip[0] - original_tip[0]) > 0.003
            and lift_forces[finger - 1] < 0.04
            and np.all(lift_forces[active] > 0.08)
            and lift_margin > 0.0
            and not bad
            and not forbidden
        )
        # Solve replant from the original stable pose to avoid fitting to a
        # transient root rotation. The new foothold is 8 mm forward.
        dynamic_qpos = data.qpos.copy()
        dynamic_qvel = data.qvel.copy()
        data.qpos[:] = original
        replant_shift = (replant_shifts or {}).get(
            finger, {1: 0.010, 4: 0.015, 5: -0.006}.get(finger, 0.006)
        )
        replanted = original_tip + [replant_shift, 0.0, replant_depth]
        replant_q, replant_error = solve(replanted, lift_q)
        data.qpos[:] = dynamic_qpos
        data.qvel[:] = dynamic_qvel
        mujoco.mj_forward(model, data)
        data.ctrl[j : j + 4] = replant_q
        for _ in range(round(1.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            bad |= contact_metrics(env)[1]
        # The temporary transfer ends once the moved tip has reached its
        # new target; observe the hand after the other targets return home.
        for joint in (transfer or {}).get(finger, {}):
            data.ctrl[joint] = base[joint]
        for _ in range(round(0.75 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            bad |= contact_metrics(env)[1]
        final_forces, forbidden, _ = contact_metrics(env)
        final_tip = data.site_xpos[tip_id].copy()
        replanted_ok = bool(
            replant_error < 0.003
            and final_forces[finger - 1] > 0.08
            and np.all(final_forces > 0.08)
            and np.sign(replant_shift) * (final_tip[0] - original_tip[0]) > 0.002
            and not bad
            and not forbidden
        )
        results.append(
            {
                "finger": finger,
                "lifted": lifted_ok,
                "replanted": replanted_ok,
                "preload_forces_n": preload_forces,
                "lift_tip_m": lift_tip.tolist(),
                "replant_tip_m": final_tip.tolist(),
                "lift_forces_n": lift_forces.tolist(),
                "replant_forces_n": final_forces.tolist(),
                "four_tip_margin_m": lift_margin,
                "lift_ik_error_m": lift_error,
                "replant_ik_error_m": replant_error,
                "root_displacement_m": (data.qpos[:3] - initial_root).tolist(),
                "forbidden_contact": bool(bad or forbidden),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--family", choices=("curl", "reposition"), default="reposition")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    env = WujiEnv()
    seed = json.loads((ROOT / "configs/env/stance_search_seed.json").read_text())
    base = np.asarray(seed["joint_positions_rad"], dtype=np.float64)
    root = np.asarray(seed["root_position_m"] + seed["root_quat_wxyz"], dtype=np.float64)
    env.data.qpos[:7] = root
    env.data.qpos[env.qidx] = base
    mujoco.mj_forward(env.model, env.data)
    tips = env.data.site_xpos[env.tip_sites].copy()
    rng = np.random.default_rng(11)
    if args.family == "curl":
        deltas = [np.zeros((3, 2))]
        for curl in (0.06, 0.12, 0.18):
            deltas.append(
                np.array(
                    [[curl * 0.7, curl * 0.6], [curl * 0.8, curl * 0.6], [-curl * 0.4, curl * 1.3]]
                )
            )
        deltas += [
            rng.normal(0, 0.085, size=(3, 2)) for _ in range(max(0, args.count - len(deltas)))
        ]
        designs = [
            (i, delta.tolist(), make_candidate(env, base, tips, delta))
            for i, delta in enumerate(deltas)
        ]
    else:
        layouts = [
            (x, y, lx, ly)
            for x in (0.04, 0.045, 0.05, 0.055)
            for y in (0.0, 0.005, 0.01)
            for lx, ly in ((0.01, -0.055), (0.02, -0.055))
        ]
        designs = []
        for layout in layouts:
            candidate = reposition_candidate(env, base, layout[:2], layout[2:])
            for ring_delta in (0.08, 0.12, 0.16, 0.20):
                q = None if candidate is None else candidate.copy()
                if q is not None:
                    q[12] += ring_delta
                designs.append((len(designs), [*layout, ring_delta], q))
        # The reshaped distal meshes extend below their tip-site origins.
        # Start 3 mm higher so the first physics step has no deep overlap.
        root[2] += 0.003
    results = []
    for index, delta, q in designs:
        env.data.qpos[:7] = root
        if q is None:
            continue
        result = evaluate(env, q, root)
        result.update(index=index, design=delta, targets=q.tolist())
        results.append(result)
        if result["valid"]:
            print(
                index,
                "score",
                round(result["score"], 4),
                "forces",
                np.round(result["forces_n"], 2),
                "margin",
                round(result["support_margin_m"], 3),
                flush=True,
            )
    results.sort(key=lambda r: min(r.get("four_tip_margins_m", [-1])), reverse=True)
    for result in [r for r in results if r["valid"]][:16]:
        result["release_probes"] = release_and_replant(
            env,
            result,
            transfer={1: {4: -0.1, 12: 0.06}, 2: {8: -0.1, 12: 0.08}},
            replant_shifts={4: 0.012},
        )
        result["release_count"] = sum(
            x["lifted"] and x["replanted"] for x in result["release_probes"]
        )
        print("release", result["index"], result["release_count"], flush=True)
    results.sort(
        key=lambda r: (
            r.get("release_count", -1),
            min(r.get("four_tip_margins_m", [-1])),
            r.get("score", -1),
        ),
        reverse=True,
    )
    (OUT / "candidates.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"{len(results)} evaluated, {sum(r['valid'] for r in results)} valid")


if __name__ == "__main__":
    main()
