"""Replay crawl actors under common weights without changing training artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import ConvexHull

from wuji_dwm.cli import load_actor
from wuji_dwm.env import WujiEnv
from wuji_dwm.locomotion_quality import evaluate_checkpoint_config, fixed_config, rollout_cpu


def stance(cfg):
    env = WujiEnv(cfg)
    for _ in range(200):
        env.step(np.zeros(20))
    contacts = env.data.contact
    com = np.r_[env.data.subtree_com[env.palm_body, :2], 1]

    def margin(points):
        return -1000 * max(ConvexHull(points[:, :2]).equations @ com)

    return {
        "mass": env.model.body_mass.sum(),
        "normal": env._contact_details()[1].tolist(),
        "margin_mm": margin(contacts.pos),
        "without_mm": [margin(contacts.pos[~(contacts.geom == g).any(1)]) for g in env.tip_geoms],
        "anchor_shift_mm": (
            1000 * np.linalg.norm(env.footprint_ref - env.nominal_tips, axis=1)
        ).tolist(),
    }


def swings(load, sites):
    """Completed unload intervals between two loaded samples per finger."""
    result = []
    for mask, xyz in zip(load.T, sites.transpose(1, 0, 2)):
        indices = np.flatnonzero(mask)
        a = indices[:-1][np.diff(indices) > 1]
        b = indices[1:][np.diff(indices) > 1]
        span = np.linalg.norm(xyz[b, :2] - xyz[a, :2], axis=1) * 1000
        rise = (
            np.array([xyz[i : j + 1, 2].max() - max(xyz[i, 2], xyz[j, 2]) for i, j in zip(a, b)])
            * 1000
        )
        result.append(
            {
                "count": len(a),
                "single": int(sum(b - a == 2)),
                "median_ms": float(np.median(b - a - 1) * 20) if len(a) else None,
                "median_mm": float(np.median(span)) if len(a) else None,
                "median_rise_mm": float(np.median(rise)) if len(a) else None,
                "sustained": int(sum((b - a >= 4) & (span >= 2) & (rise >= 1))),
            }
        )
    return result


def archived(run, name):
    """Reweight integrated features from randomized runs with yaw already active."""
    path = run / f"{name}_checkpoint.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    env = evaluate_checkpoint_config(ck["config"], ck)["env"]
    if env["yaw_weight"] != 0.5 or env["lift_weight"] <= 0:
        raise ValueError("Cannot reconstruct missing yaw or lift features")
    data = json.loads((run / f"eval_{name}/report.json").read_text())["randomized"]
    episodes = []
    for row in data["episodes"]:
        terms = row["reward_components_return"].copy()
        terms["lift"] *= 0.625 / env["lift_weight"]
        total = sum(terms.values())
        episodes.append(
            {
                "command": row["command"],
                "late": total,
                "early": total - terms["yaw"] + 9 * terms["lift"],
                "terms": terms,
            }
        )
    return episodes


def replay(path, *, zero=False):
    actor, cfg = load_actor(path.parent, path.name)
    if zero:
        with torch.no_grad():
            for param in actor.parameters():
                param.zero_()
    config = fixed_config(cfg)
    if config.crawl_phase != "base":
        raise ValueError(path)
    config.lift_weight, config.yaw_weight = 0.625, 0.5
    env = WujiEnv(config, seed=34043)
    sites, limits, torque, saturation, speed, filtered = [], [], [], [], [], []

    def record(e, geometry, sample):
        sites.append(e.data.site_xpos[e.tip_sites].copy())
        limits.append((e.target == e.limits.T).any(0))
        torque.append(abs(e.data.qfrc_actuator[6:]) >= e.model.jnt_actfrcrange[1:, 1] - 1e-7)
        saturation.append(abs(e.previous_action) >= 2.85)
        filtered.append(e.filtered.copy())
        speed.append(e.data.qvel[6:].copy())

    report, trace = rollout_cpu(actor, cfg, 34043, env=env, on_step=record)
    terms = report["reward_components_return"]
    total = sum(terms.values())
    loaded = np.stack([r["normal_n"] for r in trace]) >= 0.15
    return {
        "distance": report["forward_distance"],
        "steps": len(trace),
        "terms": terms,
        "late": total,
        "early": total - terms["yaw"] + 9 * terms["lift"],
        "loaded": loaded.mean(0).tolist(),
        "swings": swings(loaded, np.stack(sites)),
        "target_limit": np.mean(limits, 0).tolist(),
        "torque_limit": np.mean(torque, 0).tolist(),
        "saturation": np.mean(saturation, 0).tolist(),
        "peak_filtered": np.max(abs(np.diff(filtered, axis=0) / 0.02), 0).tolist()
        if len(trace) > 1
        else [],
        "peak_speed": np.max(np.abs(speed), 0).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, cfg = load_actor(args.run, "final_checkpoint.pt")
    output = {"zero": replay(args.run / "final_checkpoint.pt", zero=True)}
    for name in ("cpu_best", "final"):
        if (args.run / f"eval_{name}/report.json").exists():
            output[f"random_{name}"] = archived(args.run, name)
    for phase in ("base", "adapt"):
        config = fixed_config(cfg)
        config.crawl_phase = phase
        output[phase] = stance(config)
    paths = sorted(
        (args.run / "recovered/audits").glob("*.pt"), key=lambda p: int(p.stem.split("-")[1])
    )
    paths.extend((args.run / "recovered").glob("best_checkpoint.pt"))
    for path in paths + [args.run / "cpu_best_checkpoint.pt", args.run / "final_checkpoint.pt"]:
        output[path.stem] = replay(path)
        print(path.stem, output[path.stem]["distance"], flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
