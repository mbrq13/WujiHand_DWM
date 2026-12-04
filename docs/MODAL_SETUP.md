# Modal setup

The image builds from tracked code and pinned public repositories; `outputs/` is not uploaded. It installs Python 3.13, uv, MJLab Research, MuJoCo Warp, rendering libraries, and the project. `dwm-emb1-evaluation` is mounted at `/results`; checkpoints are atomic files and the volume is explicitly committed after each checkpoint.

```bash
uv sync --frozen --extra cloud
uv run modal token new
uv run modal run cloud/modal_app.py::validate_dependencies
uv run modal run cloud/modal_app.py::smoke_test --steps 20
uv run modal run cloud/modal_app.py::benchmark --num-envs 2 --steps 100
uv run modal run cloud/modal_app.py::warp_benchmark --num-envs 512 --steps 100 --gpu L4
uv run modal run --detach cloud/modal_app.py::train_world_model --config world_model --seed 42 --gpu L4
uv run modal run cloud/modal_app.py::train --config forward_dwm_probe --seed 42 --gpu L4
uv run modal run cloud/modal_app.py::evaluate --run-id RUN_ID
uv run modal run cloud/modal_app.py::video --run-id RUN_ID
uv run modal volume get dwm-emb1-evaluation RUN_ID/checkpoint.pt outputs/checkpoints/RUN_ID.pt
```

Only the `train` command is needed to start a DWM run after the image is ready. Validation and benchmarking are checks; evaluation and video are optional analysis after training. The image built successfully and `forward_dwm_probe` completed on a Modal L4 with MJLab MuJoCo Warp: 2,048 physical and 6,656 imagined transitions in about 140 seconds of runner time. The learned actor did not yet walk. `warp_benchmark` uses the same backend and accepts `L4`, `A10`, or `L40S`. Replay storage stays on CPU. Per-world friction and actuator-gain randomization passed CPU tests. No W&B credentials are required. Cloud workloads are billable.

For optional W&B logging, create a Modal Secret containing `WANDB_API_KEY`, set local `WUJI_WANDB_SECRET` to that Secret's name before `modal run`, and set `logging_backend: wandb` in the chosen experiment YAML. Without the variable or key, local JSONL logging remains active.
