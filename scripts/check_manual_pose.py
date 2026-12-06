"""Check a pose-editor save without changing the active nominal stance."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from pose_editor import load_pose
from search_nominal_stance import contact_metrics, support_margin, terminal_contact_metrics
from wuji_dwm.env import WujiEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    env = WujiEnv()
    targets, root = load_pose(args.pose, env)
    payload = json.loads(args.pose.read_text())
    initial = np.asarray(payload.get("actual_joint_positions_rad", targets), dtype=float)
    if (
        initial.shape != (20,)
        or np.any(initial < env.limits[:, 0])
        or np.any(initial > env.limits[:, 1])
    ):
        initial = targets
    model, data = env.model, env.data
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = root
    data.qpos[env.qidx] = initial
    data.ctrl[:] = targets
    mujoco.mj_forward(model, data)
    start = data.qpos[:3].copy()
    step_count = round(20.0 / model.opt.timestep)
    settle_step = round(4.0 / model.opt.timestep)
    last_four = round(16.0 / model.opt.timestep)
    forbidden_steps = 0
    side_steps = 0
    min_last_four = np.full(5, np.inf)
    settled = None
    for step in range(step_count):
        mujoco.mj_step(model, data)
        forces, forbidden, _ = contact_metrics(env)
        quality = terminal_contact_metrics(env)
        forbidden_steps += int(forbidden)
        if step >= last_four:
            min_last_four = np.minimum(min_last_four, forces)
            side_steps += int(not quality["all_terminal"])
        if step == settle_step - 1:
            settled = {
                "tip_forces_n": forces.tolist(),
                "endcap_contact_fractions": quality["axial_contact_fractions"],
                "all_terminal": quality["all_terminal"],
                "four_tip_margins_m": [support_margin(env, np.arange(5) != i) for i in range(5)],
            }
    final_forces, final_forbidden, _ = contact_metrics(env)
    quality = terminal_contact_metrics(env)
    result = {
        "pose": str(args.pose),
        "fixed_target_seconds": 20.0,
        "after_four_seconds": settled,
        "final_tip_forces_n": final_forces.tolist(),
        "minimum_final_four_seconds_forces_n": min_last_four.tolist(),
        "final_endcap_contact_fractions": quality["axial_contact_fractions"],
        "forbidden_contact_steps": forbidden_steps,
        "side_contact_steps_final_four_seconds": side_steps,
        "root_displacement_m": float(np.linalg.norm(data.qpos[:3] - start)),
    }
    result["static_viable"] = bool(
        np.all(min_last_four > 0.08)
        and min(settled["four_tip_margins_m"]) > 0
        and settled["all_terminal"]
        and quality["all_terminal"]
        and not final_forbidden
        and forbidden_steps == 0
        and side_steps == 0
        and result["root_displacement_m"] < 0.005
    )
    output = args.output or args.pose.with_name(args.pose.stem + "_check.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "static_viable": result["static_viable"],
                "forces_n": result["final_tip_forces_n"],
                "four_tip_margin_min_m": min(settled["four_tip_margins_m"]),
                "all_terminal": quality["all_terminal"],
                "report": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
