"""Plot physical learning curves against interactions, time, GPU-hours, or cost."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--x-axis", choices=("physical_steps", "wall_seconds", "gpu_hours",
                                         "estimated_gpu_cost_usd"), default="physical_steps")
    a = p.parse_args()
    import matplotlib.pyplot as plt

    for run in a.runs:
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        cfg = json.loads((run / "config.json").read_text())
        def x_value(row):
            if a.x_axis == "gpu_hours":
                return row["wall_seconds"]/3600 if row.get("gpu_model") else None
            return row.get(a.x_axis)
        selected = [(x_value(r), r["physical_reward_mean"]) for r in rows
                    if x_value(r) is not None]
        if not selected:
            raise ValueError(f"{run} has no {a.x_axis} data")
        plt.plot(
            [x for x, _ in selected],
            [y for _, y in selected],
            label=f"{cfg['config']['method']} {run.name}",
        )
    plt.xlabel(a.x_axis.replace("_", " "))
    plt.ylabel("Mean physical reward per step")
    plt.legend()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.output, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
