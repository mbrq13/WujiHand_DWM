"""Edit WUJI joints and the initial root pose in MuJoCo, then save both."""

from __future__ import annotations

import argparse
import json
import math
import queue
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from wuji_dwm.env import ROOT, WujiEnv


DEFAULT_POSE = ROOT / "outputs/manual_stance.json"


def load_pose(path: Path, env: WujiEnv) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(path.read_text())
    targets = np.asarray(payload["joint_positions_rad"], dtype=np.float64)
    if targets.shape != (20,) or not np.isfinite(targets).all():
        raise ValueError(f"{path}: expected twenty finite joint targets")
    if np.any(targets < env.limits[:, 0]) or np.any(targets > env.limits[:, 1]):
        raise ValueError(f"{path}: joint target exceeds model limits")
    root = env.model.qpos0[:7].copy()
    position = np.asarray(
        payload.get("spawn_root_position_m", payload.get("root_position_m", root[:3])),
        dtype=np.float64,
    )
    quat = np.asarray(
        payload.get("spawn_root_quat_wxyz", payload.get("root_quat_wxyz", root[3:7])),
        dtype=np.float64,
    )
    if position.shape != (3,) or quat.shape != (4,):
        raise ValueError(f"{path}: expected root position (3) and quaternion (4)")
    root[:3], root[3:7] = position, quat
    if not np.isfinite(root).all() or root[2] < 0.03 or np.linalg.norm(root[3:7]) < 1e-8:
        raise ValueError(f"{path}: invalid initial root pose")
    root[3:7] /= np.linalg.norm(root[3:7])
    return targets, root


def load_targets(path: Path, env: WujiEnv) -> np.ndarray:
    """Compatibility helper for joint-only callers."""
    return load_pose(path, env)[0]


def save_pose(
    path: Path, env: WujiEnv, targets: np.ndarray, spawn_root: np.ndarray | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    root = env.model.qpos0[:7] if spawn_root is None else spawn_root
    payload = {
        "source": "manual MuJoCo pose editor",
        "joint_positions_rad": targets.tolist(),
        "spawn_root_position_m": root[:3].tolist(),
        "spawn_root_quat_wxyz": root[3:7].tolist(),
        "actual_joint_positions_rad": env.data.qpos[env.qidx].tolist(),
        "root_position_m": env.data.qpos[:3].tolist(),
        "root_quat_wxyz": env.data.qpos[3:7].tolist(),
        "fingertip_contacts": env._contact()[0].astype(int).tolist(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved pose: {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", type=Path, help="load saved joints and initial root pose")
    parser.add_argument("--save", type=Path, default=DEFAULT_POSE)
    parser.add_argument("--step-rad", type=float, default=0.03)
    parser.add_argument("--root-step-m", type=float, default=0.005)
    parser.add_argument("--angle-step-deg", type=float, default=3.0)
    args = parser.parse_args()
    if args.step_rad <= 0 or args.root_step_m <= 0 or args.angle_step_deg <= 0:
        parser.error("all step sizes must be positive")

    env = WujiEnv()
    targets, spawn_root = (
        load_pose(args.load, env)
        if args.load
        else (env.nominal_q.copy(), env.model.qpos0[:7].copy())
    )
    selected = 0
    paused = True
    pressed: queue.SimpleQueue[int] = queue.SimpleQueue()

    def reset_to() -> None:
        env.reset()
        env.data.qpos[:7] = spawn_root
        env.data.qpos[env.qidx] = targets
        env.data.ctrl[:] = targets
        mujoco.mj_forward(env.model, env.data)

    def rotate_root(axis: list[float], degrees: float) -> None:
        delta = np.empty(4)
        updated = np.empty(4)
        mujoco.mju_axisAngle2Quat(delta, np.asarray(axis), math.radians(degrees))
        mujoco.mju_mulQuat(updated, delta, spawn_root[3:7])
        spawn_root[3:7] = updated / np.linalg.norm(updated)
        reset_to()

    def report() -> None:
        name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, selected)
        print(
            f"Joint {selected + 1}/20 {name}: target {targets[selected]:+.3f} rad; "
            f"actual {env.data.qpos[env.qidx[selected]]:+.3f} rad; "
            f"tip contacts {int(env._contact()[0].sum())}/5",
            flush=True,
        )

    reset_to()
    print(
        "Click the viewer first. In the left Control panel, drag the actuator sliders. "
        "Or use LEFT/RIGHT or [/] to select a joint and UP/DOWN or J/K to change it.",
        flush=True,
    )
    print(
        "Root: I/M world X, U/O world Y, T/G height, Q/E front tilt, "
        "A/D side tilt, Z/X yaw. SPACE run/pause, R reset, C capture current root, "
        "S save complete pose, L load.",
        flush=True,
    )
    print(
        "Starts paused: edits move the model immediately. SPACE runs or pauses physics.", flush=True
    )
    report()

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=lambda key: pressed.put(key)
    ) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.0, 0.0, 0.09]
            viewer.cam.distance = 0.36
            viewer.cam.azimuth = 0
            viewer.cam.elevation = -15
        while viewer.is_running():
            started = time.monotonic()
            # The native MuJoCo Control sliders write to data.ctrl during sync().
            # Keep their values as targets instead of overwriting them each frame.
            targets[:] = np.clip(env.data.ctrl, env.limits[:, 0], env.limits[:, 1])
            while True:
                try:
                    key = pressed.get_nowait()
                except queue.Empty:
                    break
                if key in (glfw.KEY_RIGHT, glfw.KEY_RIGHT_BRACKET):
                    selected = (selected + 1) % 20
                    report()
                elif key in (glfw.KEY_LEFT, glfw.KEY_LEFT_BRACKET):
                    selected = (selected - 1) % 20
                    report()
                elif key in (glfw.KEY_UP, glfw.KEY_DOWN, glfw.KEY_J, glfw.KEY_K):
                    direction = 1 if key in (glfw.KEY_UP, glfw.KEY_K) else -1
                    targets[selected] = np.clip(
                        targets[selected] + direction * args.step_rad,
                        env.limits[selected, 0],
                        env.limits[selected, 1],
                    )
                    env.data.ctrl[selected] = targets[selected]
                    report()
                elif key in (glfw.KEY_T, glfw.KEY_G):
                    direction = 1 if key == glfw.KEY_T else -1
                    spawn_root[2] = np.clip(spawn_root[2] + direction * args.root_step_m, 0.03, 0.5)
                    reset_to()
                    report()
                elif key in (glfw.KEY_I, glfw.KEY_M, glfw.KEY_U, glfw.KEY_O):
                    axis = 0 if key in (glfw.KEY_I, glfw.KEY_M) else 1
                    direction = 1 if key in (glfw.KEY_I, glfw.KEY_U) else -1
                    spawn_root[axis] += direction * args.root_step_m
                    reset_to()
                    report()
                elif key in (glfw.KEY_Q, glfw.KEY_E):
                    rotate_root(
                        [1.0, 0.0, 0.0], (-1 if key == glfw.KEY_Q else 1) * args.angle_step_deg
                    )
                    report()
                elif key in (glfw.KEY_A, glfw.KEY_D):
                    rotate_root(
                        [0.0, 1.0, 0.0], (-1 if key == glfw.KEY_A else 1) * args.angle_step_deg
                    )
                    report()
                elif key in (glfw.KEY_Z, glfw.KEY_X):
                    rotate_root(
                        [0.0, 0.0, 1.0], (-1 if key == glfw.KEY_Z else 1) * args.angle_step_deg
                    )
                    report()
                elif key == glfw.KEY_SPACE:
                    paused = not paused
                    print("Paused" if paused else "Running", flush=True)
                elif key == glfw.KEY_R:
                    reset_to()
                    report()
                elif key == glfw.KEY_C:
                    spawn_root[:] = env.data.qpos[:7]
                    print("Captured current root pose as the initial root", flush=True)
                    report()
                elif key == glfw.KEY_S:
                    save_pose(args.save, env, targets, spawn_root)
                elif key == glfw.KEY_L:
                    if args.save.exists():
                        targets[:], spawn_root[:] = load_pose(args.save, env)
                        reset_to()
                        report()
                    else:
                        print(f"No saved pose at {args.save}", flush=True)

            if paused:
                env.data.qpos[env.qidx] = targets
                env.data.qvel[:] = 0
                mujoco.mj_forward(env.model, env.data)
            else:
                for _ in range(round(env.cfg.control_dt / env.cfg.physics_dt)):
                    mujoco.mj_step(env.model, env.data)
            name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, selected)
            viewer.set_texts(
                (
                    None,
                    None,
                    "WUJI pose editor",
                    f"Joint {selected + 1}/20 {name}: {targets[selected]:+.2f} rad | "
                    f"root z={spawn_root[2]:.3f} m | contacts={int(env._contact()[0].sum())}/5"
                    f" | {'PAUSED (edit)' if paused else 'RUNNING'}\n"
                    "Sliders or [/] + J/K | I/M, U/O, T/G root | Q/E, A/D, Z/X rotate | S save",
                )
            )
            viewer.sync()
            time.sleep(max(0.0, env.cfg.control_dt - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
