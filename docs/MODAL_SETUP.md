# Modal setup

The image builds from tracked code and pinned public repositories; `outputs/` is not uploaded. It installs Python 3.13, uv, MJLab Research, MuJoCo Warp, rendering libraries, and the project. `dwm-emb1-evaluation` is mounted at `/results`; checkpoints are atomic files and the volume is explicitly committed after each checkpoint.

```bash
uv sync --frozen --extra cloud
uv run modal token new
uv run modal run cloud/modal_app.py::check --steps 20
uv run modal run cloud/modal_app.py::train --config forward_dwm_probe --seed 42
```

Modal registers only two remote functions: `check` verifies pinned dependencies and runs a short CPU MuJoCo simulation, while `train` uses one H100 container. Use `train --config world_model` for world-model-only training; DWM configs train the model and policy together. `check` is optional once the image is known to work. The earlier `forward_dwm_probe` completed on an L4: 2,048 physical and 6,656 imagined transitions. A bounded H100 V2 experiment (`forward_dwm_h100_30m`, run `20261204T220601Z_f9c48a86`) reached 278,016 physical and 183,296 imagined transitions before it was stopped early. The downloaded checkpoint at iteration 180 fell after 36 steps and moved 3.4 cm backward on the standard CPU evaluation. The lift term outweighed velocity tracking, so this run is a failed locomotion experiment, not a trained walking policy. Replay storage stays on CPU. Per-world friction and actuator-gain randomization passed CPU tests. No W&B credentials are required. Cloud workloads are billable.

The corrected H100 experiment (`forward_dwm_h100_corrected`, run `20261204T234155Z_bbaeeab5`) completed its 1,650-second runner limit: 770 metric records, 1,182,528 physical and 786,432 imagined transitions. The final checkpoint at iteration 769 fell after 34 steps and moved 5.3 cm backward in CPU evaluation. The 8-step random-action diagnostic reported 0.13 m/s mean base-velocity error but observed no fingertip contact transition; its 100% contact accuracy therefore does not validate touchdown prediction. The fixed command and disabled domain randomization make different evaluation seeds deterministic duplicates. The run is retained as a baseline for later changes.

Download a run directory to evaluate or render it locally, without creating another Modal App:

```bash
mkdir -p outputs/runs/RUN_ID
uv run modal volume get dwm-emb1-evaluation RUN_ID/checkpoint.pt outputs/runs/RUN_ID/checkpoint.pt
uv run wuji-dwm evaluate outputs/runs/RUN_ID --seeds 1000 1001 1002
MUJOCO_GL=egl uv run wuji-dwm video outputs/runs/RUN_ID --output outputs/videos/RUN_ID.mp4
```

Local speed checks remain available through `uv run wuji-dwm benchmark` and `uv run --extra gpu python scripts/mjlab_smoke.py --device cpu --num-envs 2 --steps 20`.

For optional W&B logging, create a Modal Secret containing `WANDB_API_KEY`, set local `WUJI_WANDB_SECRET` to that Secret's name before `modal run`, and set `logging_backend: wandb` in the chosen experiment YAML. Without the variable or key, local JSONL logging remains active.
