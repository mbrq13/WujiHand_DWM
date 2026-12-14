"""Export the normalized FP32 actor. The incremental controller runs outside ONNX."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

from wuji_dwm.cli import load_actor
from wuji_dwm.crawl import CALIBRATION, WIDTHS
from wuji_dwm.env import EnvConfig, WujiEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actor, cfg = load_actor(args.checkpoint.parent, args.checkpoint.name)
    if not actor.elu or not cfg["env"].get("crawl_phase"):
        parser.error("expected a crawl checkpoint")
    torch.set_num_threads(1)
    env = WujiEnv(EnvConfig(**(cfg["env"] | {"domain_randomization": False})))
    obs = torch.from_numpy(env.observation()[None])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        actor,
        (obs,),
        args.output,
        input_names=["history"],
        output_names=["clipped_action"],
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    model = onnx.load(args.output)
    onnx.checker.check_model(model)
    evaluator = ReferenceEvaluator(model)
    errors = []
    for _ in range(16):
        with torch.no_grad():
            expected = actor(obs).numpy()
        result = evaluator.run(None, {"history": obs.numpy()})[0]
        np.testing.assert_allclose(result, expected, atol=2e-5, rtol=2e-5)
        errors.append(float(abs(result - expected).max()))
        obs = torch.from_numpy(env.step(result[0])[0][None])
    metadata = {
        "env": cfg["env"],
        "calibration": json.loads(CALIBRATION.read_text()),
        "limits_rad": env.limits.tolist(),
        "history_terms": [
            "q_relative",
            "gravity_B",
            "omega_B",
            "previous_clipped_action",
            "command_V",
        ],
        "widths": WIDTHS,
        "oldest_first": True,
        "max_abs_error": max(errors),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Maximum absolute error", max(errors))


if __name__ == "__main__":
    main()
