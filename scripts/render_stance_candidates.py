"""Render settled stance candidates from three views and map their support."""

import argparse
import json

import imageio.v3 as iio
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from wuji_dwm.env import ROOT, WujiEnv
from search_nominal_stance import contact_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", nargs="*", type=int, default=[2, 56, 80])
    parser.add_argument("--nominal", action="store_true")
    args = parser.parse_args()
    path = ROOT / "outputs/stance_search"
    if args.nominal:
        stance = json.loads((ROOT / "configs/env/nominal_stance.json").read_text())
        records = {
            0: {
                "root": stance["settled_root_pos_m"] + stance["settled_root_quat_wxyz"],
                "settled_joints": stance["settled_joint_positions_rad"],
                "forces_n": None,
            }
        }
        args.indices = [0]
    else:
        records = {r["index"]: r for r in json.loads((path / "candidates.json").read_text())}
    env = WujiEnv()
    fig, axes = plt.subplots(
        1, len(args.indices), figsize=(5 * len(args.indices), 5), constrained_layout=True
    )
    for ax, index in zip(np.atleast_1d(axes), args.indices, strict=True):
        record = records[index]
        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[:7] = record["root"]
        env.data.qpos[env.qidx] = record["settled_joints"]
        mujoco.mj_forward(env.model, env.data)
        if record["forces_n"] is None:
            record["forces_n"] = contact_metrics(env)[0].tolist()
        for name, azimuth, elevation in (
            ("oblique", 45, -25),
            ("front", 0, -10),
            ("side", 90, -10),
            ("overhead", 45, -85),
        ):
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.04, -0.005, 0.07]
            cam.distance = 0.38
            cam.azimuth = azimuth
            cam.elevation = elevation
            with mujoco.Renderer(env.model, height=600, width=800) as renderer:
                renderer.update_scene(env.data, camera=cam)
                prefix = "nominal" if args.nominal else f"candidate_{index}"
                iio.imwrite(path / f"{prefix}_{name}.png", renderer.render())
        tips = env.data.site_xpos[env.tip_sites, :2]
        com = np.sum(env.data.xipos * env.model.body_mass[:, None], axis=0)[:2] / sum(
            env.model.body_mass
        )
        ax.scatter(
            tips[:, 0],
            tips[:, 1],
            s=np.asarray(record["forces_n"]) * 180,
            c=["#da7437", "#508eae", "#508eae", "#508eae", "#a86faa"],
            edgecolors="black",
            zorder=3,
        )
        for finger, xy in enumerate(tips, 1):
            ax.annotate(str(finger), xy + [0.003, 0.003])
        hull = ConvexHull(tips)
        order = list(hull.vertices) + [hull.vertices[0]]
        ax.plot(tips[order, 0], tips[order, 1], color="#456553")
        ax.scatter(*com, marker="x", s=100, c="black", label="CoM")
        title = "Nominal" if args.nominal else f"Candidate {index}"
        ax.set(
            title=f"{title}; force in marker area",
            xlabel="world X (m)",
            ylabel="world Y (m)",
            xlim=(-0.025, 0.145),
            ylim=(-0.09, 0.06),
            aspect="equal",
        )
        ax.grid(alpha=0.2)
    fig.savefig(
        path / ("nominal_footprint.png" if args.nominal else "candidate_footprints.png"), dpi=180
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
