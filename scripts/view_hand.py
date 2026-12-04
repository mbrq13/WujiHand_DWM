"""Interactive WUJI viewer: R reset, SPACE pause, N toggle random actions."""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from wuji_dwm.env import EnvConfig, WujiEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--action", nargs=20, type=float, default=[0.0] * 20)
    a = p.parse_args()
    env = WujiEnv(EnvConfig(task="standing", episode_seconds=3600.0))
    env.reset()
    flags = {"reset": False, "paused": False, "random": False}
    last_report = time.monotonic()

    def key(code):
        if code in (ord("R"), ord("r")):
            flags["reset"] = True
        elif code == 32:
            flags["paused"] = not flags["paused"]
        elif code in (ord("N"), ord("n")):
            flags["random"] = not flags["random"]

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.0, 0.05, 0.065]
            viewer.cam.distance = 0.32
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -18
        while viewer.is_running():
            started = time.monotonic()
            if flags["reset"]:
                env.reset()
                flags["reset"] = False
            if not flags["paused"]:
                action = env.rng.uniform(-0.15, 0.15, 20) if flags["random"] else np.array(a.action)
                _, _, _, done, trunc, _ = env.step(action)
                if done or trunc:
                    env.reset()
            if time.monotonic() - last_report > 1.0:
                print(
                    "targets",
                    np.round(env.target, 2).tolist(),
                    "palm_quat",
                    np.round(env.data.qpos[3:7], 3).tolist(),
                )
                last_report = time.monotonic()
            with viewer.lock():
                scene = viewer.user_scn
                scene.ngeom = 0
                com = (env.data.xipos * env.model.body_mass[:, None]).sum(
                    0
                ) / env.model.body_mass.sum()
                mujoco.mjv_initGeom(
                    scene.geoms[0],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    [0.007, 0.007, 0.007],
                    com,
                    np.eye(3).reshape(-1),
                    [0.1, 1.0, 0.1, 1.0],
                )
                scene.ngeom = 1
                for i, site in enumerate(env.tip_sites):
                    color = [0.1, 1.0, 0.1, 1.0] if env._contact()[0][i] else [1.0, 0.1, 0.1, 1.0]
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        [0.006, 0.006, 0.006],
                        env.data.site_xpos[site],
                        np.eye(3).reshape(-1),
                        color,
                    )
                    scene.ngeom += 1
            viewer.sync()
            time.sleep(max(0, env.cfg.control_dt - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
