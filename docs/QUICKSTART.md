# Local quickstart

Run these commands from the repository root. You need Python 3.13 and [`uv`](https://docs.astral.sh/uv/). The dependency script downloads pinned public sources to ignored `outputs/repositories/`; asset preparation generates the WUJI MuJoCo scene from those sources.

```bash
python3 scripts/download_dependencies.py
uv sync --frozen
uv run python scripts/prepare_assets.py
```

Check the environment, inspect the hand and run a small training smoke test:

```bash
uv run wuji-dwm smoke --steps 100
uv run python scripts/view_hand.py
uv run wuji-dwm train --config smoke --seed 42
```

For the complete local training and evaluation cycle:

```bash
uv run wuji-dwm train --config forward_dwm --seed 42
uv run wuji-dwm train --config forward_ppo --seed 42
uv run wuji-dwm evaluate outputs/runs/RUN_ID --seeds 1000 1001 1002
uv run wuji-dwm diagnose outputs/runs/RUN_ID --horizon 8
uv run wuji-dwm play outputs/runs/RUN_ID
MUJOCO_GL=egl uv run wuji-dwm video outputs/runs/RUN_ID --output outputs/videos/RUN_ID.mp4
```

Local training uses independent CPU MuJoCo environments by default. The batched MJLab/Warp backend requires `uv sync --frozen --extra gpu` and a compatible device. See [experiments](EXPERIMENTS.md) for configs and metrics, [Modal setup](MODAL_SETUP.md) for cloud runs and [environment](WUJI_ENVIRONMENT.md) for viewer controls and pose editing. The saved checkpoints, videos and replay data under `outputs/` are ignored by Git.

## Other useful commands

```bash
uv run python scripts/pose_editor.py
uv run python scripts/pose_editor.py --load outputs/manual_stance.json
uv run python scripts/validate_nominal_stance.py
uv run wuji-dwm benchmark --steps 1000
uv run wuji-dwm train --config forward_dwm --seed 42 --resume RUN_ID
uv run wuji-dwm export outputs/runs/RUN_ID --output outputs/checkpoints/RUN_ID_actor.pt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q
```

The pose editor can save an experimental posture to ignored `outputs/manual_stance.json`; it does not replace the versioned [nominal stance](../configs/env/nominal_stance.json). Morphology search, calibration and contact-probe commands are documented in the [stance study](STANCE_OPTIMIZATION.md).
