"""Interactive WUJI viewer: R reset, SPACE pause, N random, V camera view."""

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
    flags = {"reset": False, "paused": False, "random": False, "side": True, "view_changed": False}
    last_report = time.monotonic()

    def key(code):
        if code in (ord("R"), ord("r")):
            flags["reset"] = True
        elif code == 32:
            flags["paused"] = not flags["paused"]
        elif code in (ord("N"), ord("n")):
            flags["random"] = not flags["random"]
        elif code in (ord("V"), ord("v")):
            flags["side"] = not flags["side"]
            flags["view_changed"] = True

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.0, 0.0, 0.09]
            viewer.cam.distance = 0.36
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -15
        while viewer.is_running():
            started = time.monotonic()
            if flags["view_changed"]:
                with viewer.lock():
                    viewer.cam.azimuth = 90 if flags["side"] else 0
                print("side view" if flags["side"] else "front view", flush=True)
                flags["view_changed"] = False
            if flags["reset"]:
                env.reset()
                flags["reset"] = False
            if not flags["paused"]:
                action = env.rng.uniform(-0.15, 0.15, 20) if flags["random"] else np.array(a.action)
                _, _, _, done, trunc, _ = env.step(action)
                if done or trunc:
                    env.reset()
            if time.monotonic() - last_report > 1.0:
                contacts = env._contact()[0]
                print(
                    f"contacts {int(contacts.sum())}/5 "
                    f"(thumb={int(contacts[0])}, little={int(contacts[4])}), "
                    f"palm_z={env.data.qpos[2]:.3f} m; "
                    f"targets={np.round(env.target, 2).tolist()}",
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
