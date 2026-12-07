"""Plot physical 20-second evaluation and contact metrics for one local run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.run_dir / "metrics.jsonl").read_text().splitlines()]
    evaluations = [row for row in rows if row.get("evaluation")]
    if not evaluations:
        raise ValueError("run has no physical evaluations")
    steps = np.asarray([row["physical_steps"] for row in evaluations])
    mean = lambda key: np.asarray([np.mean([episode[key] for episode in row["evaluation"]]) for row in evaluations])
    distance = mean("forward_distance")
    speed = mean("projected_forward_speed")
    falls = mean("fell")
    forbidden = mean("forbidden_contact_steps")
    forces = np.asarray([
        np.mean([episode["tip_normal_force_mean_n"] for episode in row["evaluation"]], axis=0)
        for row in evaluations
    ])
    participation = np.asarray([
        np.mean([episode["load_bearing_fraction"] for episode in row["evaluation"]], axis=0)
        for row in evaluations
    ])
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), layout="constrained")
    axes[0, 0].plot(steps, distance, marker="o")
    axes[0, 0].axhline(0.8, color="tab:green", linestyle="--", label="80 cm objective")
    axes[0, 0].set(ylabel="Forward displacement (m)", xlabel="Physical training steps")
    axes[0, 1].plot(steps, speed, marker="o")
    axes[0, 1].axhline(0.04, color="tab:green", linestyle="--", label="0.04 m/s objective")
    axes[0, 1].set(ylabel="Projected speed (m/s)", xlabel="Physical training steps")
    axes[1, 0].plot(steps, falls, label="Fall fraction")
    axes[1, 0].plot(steps, forbidden, label="Forbidden contact steps")
    axes[1, 0].set(xlabel="Physical training steps")
    axes[1, 0].legend()
    axes[1, 1].plot(steps, [row.get("world_model_loss", np.nan) for row in evaluations], label="WM loss")
    axes[1, 1].plot(steps, [row.get("jacobian_loss", np.nan) for row in evaluations], label="Jacobian loss")
    axes[1, 1].set(xlabel="Physical training steps")
    axes[1, 1].legend()
    for finger, name in enumerate(("thumb", "index", "middle", "ring", "little")):
        axes[2, 0].plot(steps, forces[:, finger], label=name)
        axes[2, 1].plot(steps, participation[:, finger], label=name)
    axes[2, 0].set(xlabel="Physical training steps", ylabel="Mean normal force (N)")
    axes[2, 1].set(xlabel="Physical training steps", ylabel="Load-bearing fraction")
    axes[2, 0].legend(ncol=2)
    axes[2, 1].legend(ncol=2)
    fig.savefig(args.run_dir / "learning_curves.png", dpi=160)
    print(args.run_dir / "learning_curves.png")


if __name__ == "__main__":
    main()
