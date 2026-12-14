"""VI-A randomized episodes plus the separate local fixed-command benchmark."""

import argparse
from pathlib import Path

import numpy as np
import torch
from ppo_locomotion import archive_trace, checkpoint_actor

from wuji_dwm.distal_geometry import SURFACES, DistalGeometry
from wuji_dwm.env import EnvConfig, WujiEnv, quat_rotate_inverse
from wuji_dwm.experience import atomic_json
from wuji_dwm.locomotion_quality import aggregate, rollout_cpu


def episode(actor, cfg, env, geometry, seed):
    speeds = []

    def observe(current, geometry, sample):
        velocity = quat_rotate_inverse(current._control_quat(), current.data.qvel[:3])
        cmd = current.command[:2]
        speeds.append(float(velocity[:2] @ cmd / max(np.linalg.norm(cmd), 1e-12)))

    report, trace = rollout_cpu(actor, cfg, seed, env=env, geometry=geometry, on_step=observe)
    pitch = np.array([row["roll_pitch_deg"][1] for row in trace])
    thumb = np.array([row["normal_n"][0] >= 0.15 for row in trace])
    report.update(
        command=env.command.tolist(),
        task_speed_m_s=float(np.mean(speeds)),
        pitch_std_deg=float(pitch.std()),
        pitch_over_20_fraction=float(np.mean(abs(pitch) > 20)),
        pitch_by_thumb_load_deg=[
            float(pitch[thumb == v].mean()) if np.any(thumb == v) else None for v in (False, True)
        ],
        effort_scale=float(env.params[0]),
        payload_offset_v_m=env.params[1:4].tolist(),
        tip_friction=report.pop("friction_scale"),
    )
    return report, trace


def summarize(rows):
    summary = aggregate(rows)
    # VI-A uses the fraction of the episode in contact. Also retain the
    # historical, stricter 20 s denominator if a fall ends an episode early.
    for mode in ("geometric", "loaded"):
        for metric, fraction in (
            ("five_finger_participation", "contact_fraction"),
            ("non_nail_five_finger_participation", "non_nail_contact_fraction"),
        ):
            participation = [
                min(r[mode]["touchdowns"]) >= 3 and min(r[mode][fraction]) >= 0.05 for r in rows
            ]
            summary[mode]["observed_" + metric] = float(np.mean(participation))
    summary.update(
        task_speed_m_s=float(np.mean([r["task_speed_m_s"] for r in rows])),
        mean_survival_s=float(np.mean([r["survival_seconds"] for r in rows])),
        falls=sum(r["fell"] for r in rows),
        forbidden_substeps=sum(r["forbidden_contact_substeps"] for r in rows),
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=34043)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument(
        "--common-weights", action="store_true",
        help="Score all crawl actors with the final Table III footprint/lift/direction/yaw weights",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor, cfg = checkpoint_actor(args.checkpoint)
    if not cfg["env"].get("crawl_phase") or args.episodes < 1:
        parser.error("expected a crawl checkpoint and positive episode count")
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"checkpoint": str(args.checkpoint), "surfaces": SURFACES, "seed": args.seed}
    if args.common_weights:
        weights = dict(footprint_weight=-30.0, lift_weight=0.625, direction_weight=-0.5, yaw_weight=0.5)
        cfg = cfg | {"env": cfg["env"] | weights}
        result["common_weights"] = weights
    for mode in ("fixed", "randomized"):
        randomized = mode == "randomized"
        config = EnvConfig(
            **(
                cfg["env"]
                | {
                    "task": "omni" if randomized else "forward",
                    "domain_randomization": randomized,
                    "command": (0.05, 0.0, 0.0),
                    "episode_seconds": 20.0,
                }
            )
        )
        env = WujiEnv(config, args.seed)
        geometry = DistalGeometry(env, config.pad_axes_local)
        rows = []
        for i in range(args.episodes if randomized else 1):
            report, trace = episode(actor, cfg, env, geometry, args.seed)
            report["episode"] = i
            rows.append(report)
            if i == 0:
                archive_trace(args.output / f"{mode}.npz", trace)
            if randomized and len(rows) % 16 == 0:
                print(f"Randomized episodes {len(rows)}/{args.episodes}", flush=True)
        summary = summarize(rows)
        result[mode] = {"summary": summary, "episodes": rows}
        print(mode, summary)
    atomic_json(args.output / "report.json", result)


if __name__ == "__main__":
    main()
