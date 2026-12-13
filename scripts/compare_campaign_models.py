"""Compare the three recoverable DWM snapshots on identical held-out windows."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch

from wuji_dwm.cli import load_actor
from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.experience import HistoricalReplay, atomic_json, sha256
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.models import Dynamics, StateLayout
from wuji_dwm.offline import measure_rollouts
from wuji_dwm.runner import atomic_save, evaluate

STAGES = ("initial", "best", "final")
DATASETS = ("motor_h100_v2_verified", "correlated_cpu_v1", "motor_cpu_v1")


def save_model(path, checkpoint, metric):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    keys = ("config", "iteration", "dynamics", "dynamics_version", "artifact_hashes")
    atomic_save(
        {key: payload[key] for key in keys}
        | {"selection_metric": metric, "source_sha256": sha256(checkpoint)},
        path,
    )


def select_models(run, output):
    checkpoints = {name: run / "checkpoints" / f"{name}_checkpoint.pt" for name in STAGES}
    prediction_scores, differential_scores = {}, {}
    for name in STAGES:
        prediction = json.loads((output / f"{name}_prediction.json").read_text())
        prediction_scores[name] = mean(
            row["base_velocity_m_s"] / row["persistence_base_velocity_m_s"]
            for dataset in prediction.values()
            for row in dataset.values()
            if row["persistence_base_velocity_m_s"] > 0
        )
        audit_path = output / f"{name}_gradient.json"
        if not audit_path.exists():
            continue
        audit = json.loads(audit_path.read_text())
        if audit["checkpoint_sha256"] != sha256(checkpoints[name]):
            raise ValueError(f"gradient report is for different weights: {audit_path}")
        samples = [
            item
            for horizon in (4, 8, 16, 32)
            for group in audit["horizons"][str(horizon)].values()
            for row in group["rows"]
            for item in row["central_summaries"]
            if item["epsilon"] == 0.01
        ]
        returns = [row["direction_utility"]["return_only"] for row in samples]
        cosines = [
            row["return_gradient"]["cosine"]
            for row in samples
            if row["return_gradient"]["cosine"] is not None
        ]
        differential_scores[name] = (
            mean(x["return_delta"] > 0 and x["contact_preserving"] for x in returns),
            median(cosines),
        )
    predictive = min(prediction_scores, key=prediction_scores.get)
    save_model(
        output / "best_predictive_dwm.pt", checkpoints[predictive], prediction_scores[predictive]
    )
    differential = None
    if len(differential_scores) == len(STAGES):
        differential = max(differential_scores, key=differential_scores.get)
        save_model(
            output / "best_differential_dwm.pt",
            checkpoints[differential],
            differential_scores[differential],
        )
    atomic_json(
        output / "model_selection.json",
        {
            "predictive": predictive,
            "predictive_score": prediction_scores,
            "differential": differential,
            "differential_score": differential_scores,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("outputs/runs/wuji-compiled-v1"))
    parser.add_argument("--datasets", type=Path, default=Path("outputs/research"))
    parser.add_argument("--output", type=Path, default=Path("outputs/paper_audit"))
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.select_only:
        select_models(args.campaign, args.output)
        return
    torch.set_num_threads(2)
    cfg = json.loads((args.campaign / "config.json").read_text())["config"]
    ec = EnvConfig(**cfg["env"])
    env = WujiEnv(ec)
    model = Dynamics(
        StateLayout(delay_steps=ec.delay_steps),
        DifferentiableFingertips(env.model, env.tip_sites),
        tuple(cfg["model_hidden"]),
        ec.control_dt,
        ec.action_scale,
        ec.filter_hz,
        reward_version=ec.reward,
        control_offset=env.control_offset,
        geometry_features=cfg["wm_geometry_features"],
        action_limit=ec.action_limit,
    ).eval()
    limits = torch.tensor(env.limits, dtype=torch.float32)
    datasets = {
        name: {
            h: HistoricalReplay(args.datasets / name, h, split=1, seed=1729).sample(256)
            for h in (1, 4, 8, 16, 32)
        }
        for name in DATASETS
    }
    for name in STAGES:
        checkpoint = f"checkpoints/{name}_checkpoint.pt"
        model.load_state_dict(
            torch.load(args.campaign / checkpoint, map_location="cpu", weights_only=False)[
                "dynamics"
            ]
        )
        atomic_json(
            args.output / f"{name}_prediction.json",
            {
                dataset: measure_rollouts(model, windows, limits)
                for dataset, windows in datasets.items()
            },
        )
        actor, config = load_actor(args.campaign, checkpoint)
        [episode] = evaluate(actor, config, seeds=(31000,), detailed=True)
        atomic_json(args.output / f"{name}_cpu.json", episode)
    select_models(args.campaign, args.output)


if __name__ == "__main__":
    main()
