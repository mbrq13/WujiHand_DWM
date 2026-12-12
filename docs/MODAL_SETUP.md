# H100 DMO

Run these commands from the repository root. The volume is the existing
`dwm-emb1-evaluation`; the image builds tracked code and regenerates the MJCF.
The three local artifacts are uploaded separately because `outputs/` is ignored
by the Modal image build.

```bash
uv sync --frozen --extra cloud
modal volume put -f dwm-emb1-evaluation outputs/manual_wm_pretrain/checkpoint.pt artifacts/manual_wm_pretrain/checkpoint.pt
modal volume put -f dwm-emb1-evaluation outputs/experience/manual_train_64k.npz artifacts/experience/manual_train_64k.npz
modal volume put -f dwm-emb1-evaluation outputs/experience/manual_jacobian_labels.npz artifacts/experience/manual_jacobian_labels.npz
modal volume ls dwm-emb1-evaluation artifacts/
modal deploy cloud/modal_app.py
```

The training function checks that its device is an H100, that simulation and
learning both use `cuda:0`, and that every uploaded file matches the SHA-256 in
`forward_dmo_h100_30min.yaml`. It also checks the posture and MJCF hashes,
dynamics version, and Jacobian experience/label count before training begins.
The historical configuration runs for up to 1,650 seconds. New configurations can
run longer within the deployed function timeout of 24 hours, with 600 seconds
reserved for shutdown and checkpoint commit. Invoke the existing deployment from
the Modal SDK:

```python
import modal

train = modal.Function.from_name("wuji-hand-dwm", "train")
call = train.spawn(config="forward_dmo_h100_30min", seed=42)
print(call.object_id)
print(call.get())
```

The returned value is `RUN_ID`. To download and inspect the result:

```bash
mkdir -p outputs/runs/RUN_ID
modal volume get dwm-emb1-evaluation RUN_ID/best_checkpoint.pt outputs/runs/RUN_ID/best_checkpoint.pt
modal volume get dwm-emb1-evaluation RUN_ID/metrics.jsonl outputs/runs/RUN_ID/metrics.jsonl
uv run wuji-dwm evaluate outputs/runs/RUN_ID --seeds 1000 1001 1002 --best
uv run wuji-dwm evaluate outputs/runs/RUN_ID --seeds 2000 2001 2002 --varied --best
uv run --extra viz python scripts/plot_physical_learning.py outputs/runs/RUN_ID
MUJOCO_GL=egl uv run --extra viz wuji-dwm video outputs/runs/RUN_ID --best --frames 1000 --output outputs/runs/RUN_ID/best.mp4
```

The run saves `initial_checkpoint.pt`, `best_checkpoint.pt`, and
`final_checkpoint.pt` for evaluation. `checkpoint.pt` holds replay and optimizer
state for resuming training. Point `train` at the same configuration and seed
with `resume="RUN_ID"` and extend the operational budgets if needed.
`metrics.jsonl` records collection,
WM, replay sampling, DMO forward/backward, critic, evaluation and GPU metrics,
as well as all physical interactions including actor and evaluation rollouts.
The local machine can run CPU tests and Warp CPU parity tests; its current CUDA
driver cannot run the installed CUDA Warp build, so H100 throughput and numerical
behavior still require verification on the remote device.

To compare serial and batched fingertip kinematics using the same data, pretrained
model, initial weights and physical states on the H100:

```python
preflight = modal.Function.from_name("wuji-hand-dwm", "preflight")
result = preflight.remote(config="research_h100_benchmark", mode="benchmark_kinematics")
print(result["medians"])
```

Use the deployed `check` function with `evaluation_run=RUN_ID` and
`checkpoint="final_checkpoint.pt"` for a fixed 20 s MuJoCo CPU evaluation.
It also writes a compact actor export to the volume for local playback.
