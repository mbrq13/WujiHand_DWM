"""Audit, compare, and visualize WUJI PPO policies using MuJoCo."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

from wuji_dwm.cli import load_actor
from wuji_dwm.distal_geometry import FINGERS, SURFACES, DistalGeometry, mesh_triangles, pad_tilt_deg
from wuji_dwm.env import ROOT, STANCE, WujiEnv
from wuji_dwm.experience import atomic_json
from wuji_dwm.locomotion_quality import (
    LOAD_N,
    NAIL_DEG,
    aggregate,
    evaluate_checkpoint_config,
    fixed_config,
    loaded_contact,
    rollout_cpu,
    rollout_warp,
    sample_cpu,
    sample_warp,
    summarize_contact,
)

SEEDS = (34043, 34044, 34045)
COLORS = ("#168369", "#2e65ab", "#dc8a1c", "#bd3844", "#928a9e")


def checkpoint_actor(checkpoint):
    actor, cfg = load_actor(checkpoint.parent, checkpoint.name)
    if cfg.get("method") != "ppo":
        raise ValueError("audit expects a PPO checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    return actor, evaluate_checkpoint_config(cfg, payload)


def archive_trace(path, trace):
    keys = [key for key in trace[0] if key not in {"contacts", "reward_terms"}]
    columns = {key: np.stack([row[key] for row in trace]) for key in keys}
    contacts = [row["contacts"] for row in trace]
    columns.update(
        {"contact_" + key: np.concatenate([row[key] for row in contacts]) for key in contacts[0]}
    )
    columns["contact_time_s"] = np.repeat(
        columns["time_s"], [len(row["finger"]) for row in contacts]
    )
    names = tuple(trace[0]["reward_terms"])
    columns["reward_term_names"] = names
    columns["reward_terms"] = [[row["reward_terms"][name] for name in names] for row in trace]
    np.savez_compressed(path, **columns)


def evaluate(args):
    actor, cfg = checkpoint_actor(args.checkpoint)
    env = WujiEnv(fixed_config(cfg))
    geometry = DistalGeometry(env, env.cfg.pad_axes_local)
    args.output.mkdir(parents=True, exist_ok=True)

    def evaluate_seed(seed):
        if args.backend == "warp":
            report, trace = rollout_warp(
                actor, cfg, seed, randomized=args.randomized, device=args.device
            )
        else:
            report, trace = rollout_cpu(
                actor, cfg, seed, randomized=args.randomized, geometry=geometry
            )
        archive_trace(args.output / f"seed-{seed}.npz", trace)
        return report

    with ThreadPoolExecutor(
        max_workers=(min(3, len(args.seeds)) if args.backend == "mujoco" else 1)
    ) as pool:
        episodes = list(pool.map(evaluate_seed, args.seeds))
    results = aggregate(episodes)
    atomic_json(
        args.output / "report.json",
        dict(
            checkpoint=str(args.checkpoint),
            backend=args.backend,
            device=args.device,
            randomized=args.randomized,
            config=cfg["env"],
            pad_axes_local=geometry.axes.tolist(),
            fingers=geometry.identities,
            surfaces=SURFACES,
            summary=results,
            episodes=episodes,
        ),
    )
    print(results)


def geometry_audit(args):
    import json

    env = WujiEnv()
    geometry = DistalGeometry(env)
    nominal = sample_cpu(env, geometry)
    snapshot = env.snapshot()
    angles = np.linspace(0, 2 * np.pi, 4096, endpoint=False) * (1 + np.sqrt(5))
    z = np.linspace(-1, 1, len(angles))
    xy = np.sqrt(1 - z**2)
    directions = np.stack((xy * np.cos(angles), xy * np.sin(angles), z), -1)
    frame = np.empty(9)
    mujoco.mju_quat2Mat(frame, env._control_quat())
    scalar_metrics = []
    for index, identity in enumerate(geometry.identities):
        axis, body = geometry.axes[index], geometry.bodies[index]
        support_delta = {}
        for collision, name in identity["collision_meshes"].items():
            visual = next(
                key
                for key, value in identity["visual_meshes"].items()
                if value + "_collision" == name
            )
            rendered, _ = mesh_triangles(env.model, visual, hull=False)
            hull, _ = mesh_triangles(env.model, collision, hull=True)
            delta = (hull @ directions.T).max(0) - (rendered @ directions.T).max(0)
            support_delta[name] = dict(
                min_mm=float(delta.min() * 1000),
                max_mm=float(delta.max() * 1000),
                rms_mm=float(np.sqrt(np.mean(delta**2)) * 1000),
            )
        # Real DIP sweeps from nominal and two rigid FK orientations exposing either side.
        address = env.model.joint(identity["joints"][-1]).qposadr[0]
        dip = []
        for delta in (-0.2, 0.0, 0.2):
            env.data.qpos[address] = snapshot["qpos"][address] + delta
            mujoco.mj_kinematics(env.model, env.data)
            rotation = env.data.xmat[body].reshape(3, 3)
            dip.append(float(pad_tilt_deg(rotation, axis)))
        env.restore(snapshot)
        base_rot = env.data.xmat[env.palm_body].reshape(3, 3).copy()
        body_rot = env.data.xmat[body].reshape(3, 3).copy()
        sign_cases = {}
        for sign, name in ((-1.0, "pad_down"), (1.0, "dorsal_down")):
            up_local = sign * axis
            x_local = np.cross([0.0, 0.0, 1.0], up_local)
            x_local /= np.linalg.norm(x_local)
            target = np.stack((x_local, np.cross(up_local, x_local), up_local))
            root_rotation = target @ body_rot.T @ base_rot
            mujoco.mju_mat2Quat(env.data.qpos[3:7], root_rotation.reshape(9))
            mujoco.mj_kinematics(env.model, env.data)
            achieved = env.data.xmat[body].reshape(3, 3)
            vertices, _ = mesh_triangles(env.model, geometry.tip_geoms[index], hull=True)
            lowest = vertices[(vertices @ achieved[2]).argmin()]
            normal = geometry.surface_normals(
                geometry.tip_geoms[index : index + 1],
                lowest[None],
                -achieved[2:3],
            )
            category = SURFACES[geometry.classify(np.array([index]), normal)[0]]
            tilt = float(pad_tilt_deg(achieved, axis))
            expected = "pad" if sign < 0 else "dorsal"
            if category != expected or not np.isclose(tilt, sign * 90, atol=1e-4):
                raise AssertionError((identity["finger"], name, category, tilt))
            sign_cases[name] = dict(tilt_deg=tilt, surface=category, local_point_m=lowest.tolist())
        env.restore(snapshot)
        scalar_metrics.append(
            dict(
                **identity,
                pad_axis_local=axis.tolist(),
                dip_tilt_deg_at_minus_0_2_0_plus_0_2_rad=dip,
                signed_fk=sign_cases,
                hull_minus_visual_support=support_delta,
            )
        )

    stance = json.loads(STANCE.read_text())
    manual = json.loads((ROOT / "configs/env/mi_postura_viable.json").read_text())
    env.data.qpos[:3] = manual["root_position_m"]
    env.data.qpos[3:7] = manual["root_quat_wxyz"]
    env.data.qpos[env.qidx] = manual["actual_joint_positions_rad"]
    env.data.qvel[:] = 0
    env.data.ctrl[:] = manual["joint_positions_rad"]
    mujoco.mj_forward(env.model, env.data)
    forbidden = 0
    for _ in range(round(4 / env.cfg.physics_dt)):
        mujoco.mj_step(env.model, env.data)
        _, _, palm, other = env._contact_details()
        forbidden += int(palm or other)
    mujoco.mj_forward(env.model, env.data)
    settled = sample_cpu(env, geometry)
    expected_forward = env.data.xpos[geometry.bodies[1:]].mean(0) - env.data.xpos[env.palm_body]
    yaw = np.arctan2(expected_forward[1], expected_forward[0])
    audit = dict(
        fingers=scalar_metrics,
        pad_axes_local=geometry.axes.tolist(),
        nominal_targets_v_m=env.nominal_tips.tolist(),
        nominal_site_error_max_m=float(np.abs(nominal["tips_v_m"] - env.nominal_tips).max()),
        nominal_rotation_v=frame.reshape(3, 3).tolist(),
        nominal_contacts=nominal["geometric"].tolist(),
        nominal_forces_n=nominal["normal_n"].tolist(),
        nominal_surfaces=[SURFACES[i] for i in nominal["contacts"]["surface"]],
        settled_manual_contacts=settled["geometric"].tolist(),
        settled_manual_forces_n=settled["normal_n"].tolist(),
        settled_manual_forbidden_substeps=forbidden,
        settled_manual_yaw_error_deg=float(
            np.degrees(yaw - stance["control_frame_forward_yaw_rad"])
        ),
        settled_manual_tip_offset_max_m=float(np.abs(settled["tips_v_m"] - env.nominal_tips).max()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, audit)
    if args.figure:
        plot_calibration(args.figure, env, geometry, scalar_metrics)


def plot_calibration(path, env, geometry, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(14, 6), constrained_layout=True)
    for index, row in enumerate(rows):
        ax = axes[0, index]
        ax.set_title(row["finger"])
        tip_geom = row["tip_geom_id"]
        name = row["collision_meshes"][tip_geom].removesuffix("_collision")
        visual = next(key for key, value in row["visual_meshes"].items() if value == name)
        for geom, hull, color, label in [
            (visual, False, "#808999", "Visual"),
            (tip_geom, True, "#2e65ab", "Colisión"),
        ]:
            points, _ = mesh_triangles(env.model, geom, hull=hull)
            ax.scatter(
                points[:, 0] * 1000, points[:, 2] * 1000, color=color, alpha=0.28, s=6, label=label
            )
        x, _, z = np.asarray(row["site_local_m"]) * 1000
        nx, _, nz = geometry.axes[index] * 10
        ax.quiver(x, z, nx, nz, color="#dc8a1c", angles="xy", scale_units="xy", scale=1)
        ax.set(xlabel="X local (mm)", ylabel="Z local (mm)", xlim=(-12, 13))
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        axes[1, index].plot(
            [-0.2, 0, 0.2],
            row["dip_tilt_deg_at_minus_0_2_0_plus_0_2_rad"],
            "o-",
            color="#dc8a1c",
        )
        axes[1, index].axhline(0, color="#808999", linewidth=0.7)
        axes[1, index].set(xlabel="Variación DIP (rad)", ylabel="Tilt (°)", ylim=(-30, 14))
    axes[0, 0].legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


@torch.inference_mode()
def parity(args):
    from wuji_dwm.mjlab_env import MjlabVectorEnv

    actor, cfg = checkpoint_actor(args.checkpoint)
    cpu = WujiEnv(fixed_config(cfg), seed=SEEDS[0])
    warp = MjlabVectorEnv(1, cpu.cfg, seed=SEEDS[0], device=args.device)
    geometry = DistalGeometry(cpu, cpu.cfg.pad_axes_local)
    obs, state = cpu.reset()
    cpu_before = sample_cpu(cpu, geometry)
    warp_before = sample_warp(warp, geometry)
    cpu_rows, warp_rows = [], []
    contact_xyz_errors = []
    contact_differences = surface_differences = safety_mismatches = 0
    for _ in range(args.steps):
        if cpu.cfg.crawl_phase:
            # The flat replay state omits the lane-specific footprint and domain.
            snapshot = warp.snapshot()
            source = cpu.snapshot()
            for group in ("physical", "memory"):
                for key, values in snapshot[group].items():
                    values[0] = source[key]
            warp.restore(snapshot, tensor=True)
        else:
            warm = torch.as_tensor(cpu.data.qacc_warmstart[None].copy(), dtype=torch.float32)
            warp.restore_states(
                torch.from_numpy(state[None]),
                torch.from_numpy(obs[None]),
                warm,
                torch.tensor([cpu.steps]),
            )
        action = actor(torch.from_numpy(obs[None])).numpy()
        obs, state, _, fell, timeout, info = cpu.step(action[0], audit_substeps=True)
        _, _, _, warp_fell, _, components = warp.step(action, tensor=True, audit_substeps=True)
        safety_mismatches += int(
            fell != bool(warp_fell[0])
            or info["forbidden_substeps"] != int(components["forbidden_substeps"][0])
        )
        cpu_sample, warp_sample = sample_cpu(cpu, geometry), sample_warp(warp, geometry)
        cpu_rows.append(cpu_sample)
        warp_rows.append(warp_sample)
        a, b = cpu_sample["contacts"], warp_sample["contacts"]
        for geom in set(a["geom"]) | set(b["geom"]):
            lhs, rhs = a["geom"] == geom, b["geom"] == geom
            count_a, count_b = lhs.sum(), rhs.sum()
            contact_differences += abs(int(count_a) - int(count_b))
            if count_a and count_b:
                distances = np.linalg.norm(
                    a["local_surface_m"][lhs, None] - b["local_surface_m"][None, rhs], axis=-1
                )
                nearest = distances.argmin(1)
                contact_xyz_errors.extend(distances.min(1).tolist())
                surface_differences += int(
                    np.count_nonzero(a["surface"][lhs] != b["surface"][rhs][nearest])
                )
        if fell or timeout:
            break
    cpu_cols = {
        key: np.stack([row[key] for row in cpu_rows]) for key in cpu_before if key != "contacts"
    }
    warp_cols = {
        key: np.stack([row[key] for row in warp_rows]) for key in warp_before if key != "contacts"
    }
    metric = {}
    for mode in ("geometric", "loaded"):

        def mask(rows, mode=mode):
            return (
                rows["geometric"]
                if mode == "geometric"
                else loaded_contact(rows, cpu.cfg.crawl_phase)
            )

        metric[mode] = dict(
            mismatched_finger_controls=int(np.count_nonzero(mask(cpu_cols) != mask(warp_cols))),
            cpu=summarize_contact(
                mask(cpu_cols), mask(cpu_before), cpu_cols["tilt_deg"], cpu.cfg.control_dt
            ),
            warp=summarize_contact(
                mask(warp_cols), mask(warp_before), warp_cols["tilt_deg"], cpu.cfg.control_dt
            ),
        )
    maximum = {
        key: float(np.max(np.abs(cpu_cols[key] - warp_cols[key])))
        for key in cpu_cols
        if key != "geometric"
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output,
        dict(
            checkpoint=str(args.checkpoint),
            warp_device=args.device,
            paired_controls=len(cpu_rows),
            safety_mismatches=safety_mismatches,
            metric=metric,
            max_abs_difference=maximum,
            contact_count_difference=contact_differences,
            surface_label_mismatches=surface_differences,
            local_surface_nearest_max_m=max(contact_xyz_errors, default=None),
        ),
    )
    print(maximum)


def comparison_plots(args):
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True, exist_ok=True)
    traces = []
    for path in args.traces:
        with np.load(path) as data:
            traces.append(dict(data))
    labels = args.labels or [f"{p.parent.name} / {p.stem}" for p in args.traces]
    if len(labels) != len(traces):
        raise ValueError("provide one label per trace")
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for trace, label in zip(traces, labels):
        t = trace["time_s"]
        axes[0].plot(t, trace["forward_m"], label=label)
        axes[1].plot(t, trace["roll_pitch_deg"][:, 0], label=label)
        axes[2].plot(t, trace["roll_pitch_deg"][:, 1], label=label)
        n = trace["normal_n"]
        slip = (n * trace["slip_m_s"]).sum(1) / np.maximum(n.sum(1), 1e-12)
        axes[3].plot(t, 1000 * slip, linewidth=0.7)
    for ax, title in zip(
        axes, ("Avance (m)", "Roll en V (°)", "Pitch en V (°)", "Deslizamiento (mm/s)")
    ):
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set_xlabel("Tiempo (s)")
    fig.savefig(args.output / "evolution.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(
        5,
        len(traces),
        squeeze=False,
        figsize=(5.5 * len(traces), 10),
        constrained_layout=True,
        sharex=True,
    )
    for col, (trace, label) in enumerate(zip(traces, labels)):
        axes[0, col].set_title(label)
        for finger, name in enumerate(FINGERS):
            ax = axes[finger, col]
            t, force = trace["time_s"], trace["normal_n"][:, finger]
            ax.plot(t, force, color="#2e65ab", linewidth=0.75)
            ax.plot(t, trace["tangential_n"][:, finger], color="#168369", linewidth=0.65)
            ax.axhline(LOAD_N, linewidth=0.6, color="#334155", alpha=0.5)
            twin = ax.twinx()
            tilt = np.where(trace["geometric"][:, finger], trace["tilt_deg"][:, finger], np.nan)
            twin.plot(t, tilt, color="#bd3844", linewidth=0.8, alpha=0.8)
            twin.set_ylim(-90, 90)
            twin.axhline(NAIL_DEG, linewidth=0.6, linestyle="--", color="#bd3844")
            ax.set_ylabel(f"{name}\nFuerza (N)")
            if col == len(traces) - 1:
                twin.set_ylabel("Tilt (°)")
            axes[-1, col].set_xlabel("Tiempo (s)")
    fig.suptitle("Fuerza normal (azul), tangencial (verde) y tilt en contacto (rojo)")
    fig.savefig(args.output / "fingers.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(
        2 * len(traces),
        5,
        squeeze=False,
        figsize=(14, 5 * len(traces)),
        constrained_layout=True,
        sharex=True,
    )
    for lane, (trace, label) in enumerate(zip(traces, labels)):
        for finger, name in enumerate(FINGERS):
            for projection, dimension in enumerate(("X", "Y")):
                ax = axes[2 * lane + projection, finger]
                ax.set_title(f"{label} · {name}", fontsize=9)
                for surface, color in enumerate(COLORS):
                    mask = (
                        (trace["contact_finger"] == finger)
                        & (trace["contact_surface"] == surface)
                        & trace["contact_fingertip_geom"]
                    )
                    points = trace["contact_local_surface_m"][mask] * 1000
                    load = trace["contact_force_world_n"][mask, 2]
                    ax.scatter(
                        points[:, projection],
                        points[:, 2],
                        s=3 + 12 * np.maximum(load, 0),
                        c=color,
                        alpha=0.27,
                        label=SURFACES[surface],
                    )
                ax.set_xlabel(f"{dimension} local (mm)")
                ax.set_ylabel("Z local (mm)")
                ax.set_aspect("equal", adjustable="datalim")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, ncol=5, loc="outside lower center")
    fig.savefig(args.output / "contact_maps.png", dpi=170)
    plt.close(fig)


def draw_overlay(scene, env, geometry, row):
    def arrow(start, end, rgb, width=0.0013):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).flatten(),
            np.asarray((*rgb, 1), dtype=np.float32),
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, start, end)
        scene.ngeom += 1

    frame = np.empty(9)
    mujoco.mju_quat2Mat(frame, env._control_quat())
    frame = frame.reshape(3, 3)
    palm = env.data.xpos[env.palm_body]
    for axis, color in zip(frame.T, ((1.0, 0.2, 0.2), (0.2, 1.0, 0.2), (0.2, 0.5, 1.0))):
        arrow(palm, palm + 0.05 * axis, color)
    arrow(palm, palm + np.array([0.0, 0.0, 0.05]), (0.85, 0.85, 0.85))
    for i, site in enumerate(env.tip_sites):
        tip = env.data.site_xpos[site]
        axis = env.data.xmat[geometry.bodies[i]].reshape(3, 3) @ geometry.axes[i]
        arrow(tip, tip + 0.023 * axis, (0.95, 0.53, 0.13))
        target = palm + frame @ env.nominal_tips[i]
        if np.linalg.norm(target - tip) > 1e-6:
            arrow(tip, target, (0.8, 0.15, 0.9), 0.0008)
        arrow(target, target + np.array([0.0, 0.0, 0.008]), (0.8, 0.15, 0.9))
    for p, force in zip(row["contacts"]["world_m"], row["contacts"]["force_world_n"]):
        arrow(p, p + np.array([0.0, 0.0, 0.004 + 0.014 * max(force[2], 0.0)]), (0.15, 0.95, 0.95))


def visualize(args):
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        actor, cfg = checkpoint_actor(args.checkpoint)
    else:
        actor, cfg = None, {"env": {}}
    env = WujiEnv(fixed_config(cfg))
    geometry = DistalGeometry(env, env.cfg.pad_axes_local)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 0.43, 151, -24
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = not args.opaque

    def center(env):
        return (env.data.xpos[env.palm_body] + env.data.site_xpos[env.tip_sites].mean(0)) / 2

    if args.output:
        import imageio.v2 as imageio

        is_video = args.output.suffix == ".mp4"
        writer = imageio.get_writer(args.output, fps=25) if is_video else None
        paths = args.output
        try:
            with mujoco.Renderer(env.model, height=480, width=640) as renderer:
                index = 0

                def render(env, geometry, row):
                    nonlocal index
                    index += 1
                    if is_video and index % 2:
                        return
                    camera.lookat[:] = center(env)
                    renderer.update_scene(env.data, camera=camera, scene_option=options)
                    draw_overlay(renderer.scene, env, geometry, row)
                    frame = renderer.render()
                    if writer:
                        writer.append_data(frame)
                    else:
                        imageio.imwrite(paths, frame)

                if actor:
                    steps = (
                        None if is_video else max(1, round(args.at_seconds / env.cfg.control_dt))
                    )

                    def selected(env, geometry, row):
                        if is_video or env.steps == steps:
                            render(env, geometry, row)

                    _, trace = rollout_cpu(
                        actor,
                        cfg,
                        SEEDS[0],
                        env=env,
                        geometry=geometry,
                        on_step=selected,
                        steps=steps,
                    )
                    if not is_video and index == 0:
                        render(env, geometry, trace[-1])
                else:
                    render(env, geometry, sample_cpu(env, geometry))
        finally:
            if writer:
                writer.close()
        return

    import mujoco.viewer as viewer_module

    with viewer_module.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.43, 151, -24
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = options.flags[
            mujoco.mjtVisFlag.mjVIS_TRANSPARENT
        ]

        def update(env, geometry, row):
            with viewer.lock():
                viewer.cam.lookat[:] = center(env)
                viewer.user_scn.ngeom = 0
                draw_overlay(viewer.user_scn, env, geometry, row)
            viewer.sync()
            time.sleep(env.cfg.control_dt)

        while viewer.is_running():
            if actor:

                def visible(env, geometry, row):
                    if viewer.is_running():
                        update(env, geometry, row)

                rollout_cpu(actor, cfg, SEEDS[0], env=env, geometry=geometry, on_step=visible)
            else:
                update(env, geometry, sample_cpu(env, geometry))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("checkpoint", type=Path)
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ev.add_argument("--randomized", action="store_true")
    ev.add_argument("--backend", choices=("mujoco", "warp"), default="mujoco")
    ev.add_argument("--device", default="cpu")
    ev.set_defaults(func=evaluate)
    geo = sub.add_parser("geometry")
    geo.add_argument("--output", type=Path, required=True)
    geo.add_argument("--figure", type=Path)
    geo.set_defaults(func=geometry_audit)
    pair = sub.add_parser("parity")
    pair.add_argument("checkpoint", type=Path)
    pair.add_argument("--device", default="cpu")
    pair.add_argument("--steps", type=int, default=64)
    pair.add_argument("--output", type=Path, required=True)
    pair.set_defaults(func=parity)
    plot = sub.add_parser("plot")
    plot.add_argument("traces", type=Path, nargs="+")
    plot.add_argument("--labels", nargs="+")
    plot.add_argument("--output", type=Path, required=True)
    plot.set_defaults(func=comparison_plots)
    view = sub.add_parser("visualize")
    view.add_argument("checkpoint", nargs="?", type=Path)
    view.add_argument("--output", type=Path)
    view.add_argument("--at-seconds", type=float, default=8.0)
    view.add_argument("--opaque", action="store_true")
    view.set_defaults(func=visualize)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.func(args)


if __name__ == "__main__":
    main()
