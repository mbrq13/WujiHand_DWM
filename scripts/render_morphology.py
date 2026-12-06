"""Render broad-search poses and label their level-frame top footprints."""

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from wuji_dwm.env import ROOT, WujiEnv


NAMES = ("1 pulgar", "2 índice", "3 medio", "4 anular", "5 meñique")
COLORS = ("#e37238", "#286ea6", "#4ba596", "#8d72b3", "#cc5c88")


def render_record(env: WujiEnv, record: dict, destination: Path) -> None:
    model, data = env.model, env.data
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = record["root"]
    data.qpos[env.qidx] = record["settled_joints"]
    mujoco.mj_forward(model, data)
    index = record["index"]
    rendered = {}
    for view, azimuth, elevation in (
        ("front", 0.0, -12.0),
        ("side", 90.0, -12.0),
        ("top", 45.0, -86.0),
    ):
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = data.xpos[env.palm_body] + [0.055, 0.0, -0.065]
        camera.distance = 0.37
        camera.azimuth, camera.elevation = azimuth, elevation
        with mujoco.Renderer(model, height=600, width=800) as renderer:
            renderer.update_scene(data, camera=camera)
            rendered[view] = renderer.render()
        iio.imwrite(destination / f"morph_{index}_{view}.png", rendered[view])

    tips = np.asarray(record["tips_v_m"])[:, :2]
    com = np.asarray(record["com_v_m"])[:2]
    forces = np.asarray(record["forces_n"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    axes[0].imshow(rendered["top"])
    axes[0].set(title=f"Candidata {index}: vista superior MuJoCo")
    axes[0].axis("off")
    ax = axes[1]
    ax.scatter(tips[:, 0], tips[:, 1], s=180 + forces * 180, c=COLORS, edgecolor="black", zorder=3)
    for i, point in enumerate(tips):
        offset = np.array([0.004, 0.004 if i < 3 else -0.011])
        ax.text(*(point + offset), NAMES[i], fontsize=10, weight="bold")
    hull = ConvexHull(tips)
    polygon = tips[np.r_[hull.vertices, hull.vertices[0]]]
    ax.plot(polygon[:, 0], polygon[:, 1], color="#253a37", lw=2)
    ax.scatter(*com, marker="X", s=180, color="black", zorder=4)
    ax.text(com[0] + 0.004, com[1] - 0.008, "CoM", weight="bold")
    ax.annotate(
        "+Xᵥ avance",
        xy=(0.105, -0.075),
        xytext=(0.035, -0.075),
        arrowprops={"arrowstyle": "->", "lw": 2.5, "color": "#167c45"},
        color="#167c45",
        fontsize=11,
        weight="bold",
    )
    ax.scatter([0.0], [0.0], marker="+", color="gray", s=100)
    ax.text(-0.009, -0.012, "palma", color="gray", fontsize=9)
    ax.set(
        xlabel="Xᵥ longitudinal (m)",
        ylabel="Yᵥ lateral (m)",
        title="Puntas y centro de masa en el frame nivelado V",
        xlim=(-0.035, 0.17),
        ylim=(-0.09, 0.10),
        aspect="equal",
    )
    ax.grid(alpha=0.25)
    fig.savefig(destination / f"morph_{index}_top_annotated.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", nargs="+", type=int)
    args = parser.parse_args()
    path = ROOT / "outputs/stance_search"
    records = {
        r["index"]: r
        for r in json.loads((path / "broad_candidates.json").read_text())["candidates"]
    }
    env = WujiEnv()
    for index in args.indices:
        render_record(env, records[index], path)
        print(f"rendered morphology candidate {index}")


if __name__ == "__main__":
    main()
