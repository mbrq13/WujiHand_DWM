"""Plot physical learning curves against interactions, time, GPU-hours, or cost."""

import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--x-axis", choices=("physical_steps", "total_physical_interactions",
                                         "training_seconds", "wall_seconds", "gpu_hours",
                                         "estimated_gpu_cost_usd"), default="physical_steps")
    p.add_argument("--metric", choices=("reward", "forward", "valid-forward", "forbidden", "falls"),
                   default="reward")
    a = p.parse_args()
    import matplotlib.pyplot as plt

    def y_value(row):
        if a.metric == "reward":
            return row.get("physical_reward_mean")
        episodes = row.get("evaluation")
        if not episodes:
            return None
        if a.metric == "valid-forward" and any(
            not e["completed_episode"] or e["fell"] or e["forbidden_contact_steps"]
            for e in episodes
        ):
            return None
        if a.metric == "forbidden":
            return mean(e["forbidden_contact_steps"] for e in episodes)
        if a.metric == "falls":
            return mean(e["fell"] for e in episodes)
        return mean(e["forward_distance"] for e in episodes)

    for run in a.runs:
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        cfg = json.loads((run / "config.json").read_text())
        def x_value(row):
            if a.x_axis == "gpu_hours":
                return row["wall_seconds"]/3600 if row.get("gpu_model") else None
            return row.get(a.x_axis)
        selected = [(x_value(r), y_value(r)) for r in rows]
        selected = [(x, y) for x, y in selected if x is not None and y is not None]
        label = f"{cfg['config']['method']} {run.name}"
        plt.plot([x for x, _ in selected], [y for _, y in selected], label=label,
                 marker=None if a.metric == "reward" else ".", markersize=4,
                 linestyle="none" if a.metric == "valid-forward" else "-")
        if not selected:
            print(f"{label} has no {a.metric} measurements")
    plt.xlabel(a.x_axis.replace("_", " "))
    plt.ylabel({
        "reward": "Mean physical reward per control step",
        "forward": "Mean displacement (m)",
        "valid-forward": "Mean displacement of valid evaluations (m)",
        "forbidden": "Mean controls with forbidden contact",
        "falls": "Fraction of evaluations with a fall",
    }[a.metric])
    plt.legend()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.output, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
