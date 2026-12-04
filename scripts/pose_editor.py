"""Interactively edit WUJI joint targets while MuJoCo holds them in position.

Arrow keys select and move a joint. S saves targets; L loads them; R resets the
simulation while keeping the current targets. Saved poses live in ignored outputs/.
"""

from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from wuji_dwm.env import ROOT, WujiEnv


DEFAULT_POSE = ROOT / "outputs/manual_stance.json"


def load_targets(path: Path, env: WujiEnv) -> np.ndarray:
    targets = np.asarray(json.loads(path.read_text())["joint_positions_rad"], dtype=np.float64)
    if targets.shape != (20,) or not np.isfinite(targets).all():
        raise ValueError(f"{path}: expected twenty finite joint targets")
    if np.any(targets < env.limits[:, 0]) or np.any(targets > env.limits[:, 1]):
        raise ValueError(f"{path}: joint target exceeds model limits")
    return targets


def save_pose(path: Path, env: WujiEnv, targets: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "manual MuJoCo pose editor",
        "joint_positions_rad": targets.tolist(),
        "actual_joint_positions_rad": env.data.qpos[env.qidx].tolist(),
        "root_position_m": env.data.qpos[:3].tolist(),
        "root_quat_wxyz": env.data.qpos[3:7].tolist(),
        "fingertip_contacts": env._contact()[0].astype(int).tolist(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved pose: {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", type=Path, help="load saved joint targets at startup")
    parser.add_argument("--save", type=Path, default=DEFAULT_POSE)
    parser.add_argument("--step-rad", type=float, default=0.03)
    args = parser.parse_args()
    if args.step_rad <= 0:
        parser.error("--step-rad must be positive")

    env = WujiEnv()
    initial_targets = load_targets(args.load, env) if args.load else env.nominal_q.copy()
    targets = initial_targets.copy()
    selected = 0
    paused = False
    pressed: queue.SimpleQueue[int] = queue.SimpleQueue()

    def reset_to(targets_to_load: np.ndarray) -> None:
        env.reset()
        env.data.qpos[env.qidx] = targets_to_load
        env.data.ctrl[:] = targets_to_load
        mujoco.mj_forward(env.model, env.data)

    def report() -> None:
        name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_ACTUATOR, selected)
        print(
            f"Joint {selected + 1}/20 {name}: target {targets[selected]:+.3f} rad; "
            f"actual {env.data.qpos[env.qidx[selected]]:+.3f} rad; "
            f"tip contacts {int(env._contact()[0].sum())}/5",
            flush=True,
        )

    reset_to(targets)
    print(
        "LEFT/RIGHT: select joint | UP/DOWN: change target | SPACE: pause | "
        "S: save | L: load saved targets | R: reset with current targets",
        flush=True,
    )
    report()

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=lambda key: pressed.put(key)
    ) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.0, 0.05, 0.065]
            viewer.cam.distance = 0.32
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -18
        while viewer.is_running():
            started = time.monotonic()
            while not pressed.empty():
                key = pressed.get_nowait()
                if key == glfw.KEY_RIGHT:
                    selected = (selected + 1) % 20
                    report()
                elif key == glfw.KEY_LEFT:
                    selected = (selected - 1) % 20
                    report()
                elif key in (glfw.KEY_UP, glfw.KEY_DOWN):
                    direction = 1 if key == glfw.KEY_UP else -1
                    targets[selected] = np.clip(
                        targets[selected] + direction * args.step_rad,
                        env.limits[selected, 0],
                        env.limits[selected, 1],
                    )
                    report()
                elif key == glfw.KEY_SPACE:
                    paused = not paused
                    print("Paused" if paused else "Running", flush=True)
                elif key == glfw.KEY_R:
                    reset_to(targets)
                    report()
                elif key == glfw.KEY_S:
                    save_pose(args.save, env, targets)
                elif key == glfw.KEY_L:
                    if args.save.exists():
                        targets[:] = load_targets(args.save, env)
                        reset_to(targets)
                        report()
                    else:
                        print(f"No saved pose at {args.save}", flush=True)

            if not paused:
                env.data.ctrl[:] = targets
                for _ in range(round(env.cfg.control_dt / env.cfg.physics_dt)):
                    mujoco.mj_step(env.model, env.data)
            viewer.sync()
            time.sleep(max(0.0, env.cfg.control_dt - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
