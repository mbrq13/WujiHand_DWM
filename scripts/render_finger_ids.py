"""Render a color key for identifying WUJI fingers in MuJoCo views."""

from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

from wuji_dwm.env import ROOT, WujiEnv


COLORS = (
    (1.0, 0.35, 0.12, 1),
    (0.12, 0.42, 0.95, 1),
    (0.10, 0.78, 0.62, 1),
    (0.72, 0.37, 0.88, 1),
    (0.95, 0.24, 0.55, 1),
)


def main():
    env = WujiEnv()
    model, data = env.model, env.data
    for geom in range(model.ngeom):
        body = model.geom_bodyid[geom]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        for finger in range(1, 6):
            if name.startswith(f"finger{finger}_"):
                rgba = np.asarray(COLORS[finger - 1])
                model.geom_rgba[geom] = rgba
                break
    destination = ROOT / "outputs/stance_search"
    for view, azimuth, elevation in (("side", 90, -12), ("front", 0, -12), ("top", 45, -86)):
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = data.xpos[env.palm_body] + [0.055, 0, -0.065]
        camera.distance = 0.37
        camera.azimuth, camera.elevation = azimuth, elevation
        with mujoco.Renderer(model, height=600, width=800) as renderer:
            renderer.update_scene(data, camera=camera)
            iio.imwrite(destination / f"finger_ids_{view}.png", renderer.render())


if __name__ == "__main__":
    main()
