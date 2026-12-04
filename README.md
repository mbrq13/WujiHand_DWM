# WUJI Hand DWM

Reference-free WUJI right-hand locomotion with a physical MuJoCo environment, online world-model learning, imagined BPTT actor-critic updates, and a physical PPO baseline. This is a research implementation in progress; see [implementation status](docs/IMPLEMENTATION_STATUS.md) before using results.

## Setup

Requires `uv` and Python 3.13. The dependency script downloads pinned public repositories to ignored `outputs/repositories/` and refuses dirty checkouts.

No remote has been created. From a copy or clone of this directory, run:

```bash
cd WujiHand_DWM
python3 scripts/download_dependencies.py
uv sync --frozen
uv run python scripts/prepare_assets.py
```

The MJLab Research and MuJoCo Warp dependencies are available with `uv sync --frozen --extra gpu`; local CPU training does not require CUDA. The generated first-generation model lives in `outputs/assets/` and references downloaded WUJI meshes with a relative path.

## Local commands

```bash
uv run wuji-dwm smoke --steps 100
uv run python scripts/view_hand.py
uv run python scripts/pose_editor.py
uv run python scripts/pose_editor.py --load outputs/manual_stance.json
uv run python scripts/calibrate_stance.py  # reproduce the four-second stance reference
uv run wuji-dwm benchmark --steps 1000
uv run --extra gpu python scripts/mjlab_smoke.py --device cpu --num-envs 2 --steps 20
uv run wuji-dwm train --config smoke --seed 42
uv run wuji-dwm train --config forward_dwm --seed 42
uv run wuji-dwm train --config forward_ppo --seed 42
uv run wuji-dwm train --config forward_dwm --seed 42 --resume RUN_ID
uv run wuji-dwm evaluate outputs/runs/RUN_ID --seeds 1000 1001 1002
uv run wuji-dwm diagnose outputs/runs/RUN_ID --horizon 8
uv run wuji-dwm play outputs/runs/RUN_ID
MUJOCO_GL=egl uv run wuji-dwm video outputs/runs/RUN_ID --output outputs/videos/RUN_ID.mp4
uv run wuji-dwm export outputs/runs/RUN_ID --output outputs/checkpoints/RUN_ID_actor.pt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q
```

Local training defaults to independent CPU MuJoCo environments. Set `sim_backend: mjlab_warp` and `sim_device: cpu` in a copied experiment YAML to exercise batched MJLab physics locally; short online DWM, PPO, and V2 randomized runs completed with this path. The starting pose uses the user's saved claw-shaped hand, with only finger 4's base joint adjusted to bring its tip down. All five fingertips touch the ground at reset, including the rear thumb and little finger, while the three middle fingers remain forward along world +X. It completed a 20-second zero-action episode with all five contacts in CPU MuJoCo and less than 1 mm root drift. The generated scene uses a checkerboard floor to show the contact plane. `scripts/calibrate_stance.py` reproduces the four-second settling and stance-aligned control frame. This simulated stance lacks the paper's payload and measured actuator calibration; it is not a learned controller. The 20-joint policy observation follows the paper's 8-frame, 49-value history (392 values). The privileged world-model state has 194 values, including controller delay/filter state, reward history, and randomized physical parameters.

To set your own initial pose, run `uv run python scripts/pose_editor.py` and click its MuJoCo window. The editor starts paused so joint edits move the hand immediately. Drag the actuator sliders in the left **Control** panel, or select a joint with LEFT/RIGHT or `[`/`]` and change it with UP/DOWN or J/K. Move the initial root with I/M (world X), U/O (world Y), and T/G (height); rotate it with Q/E, A/D, and Z/X. Press SPACE to run or pause physics, R to reset to the edited initial pose, and S to save joints and root to ignored `outputs/manual_stance.json`. Reopen it with `uv run python scripts/pose_editor.py --load outputs/manual_stance.json`. The editor drives position actuators directly, without the policy's delay/filter pipeline.

## Cloud

The Modal image installs Python 3.13, uv, pinned upstream sources, MJLab Research, MuJoCo Warp, and this package. Remote training selects batched MJLab MuJoCo Warp physics and places actor, critic, and world model on the GPU. Replay storage remains on CPU; physical observations and sampled batches cross the device boundary. The batched environment and training loop passed CPU tests, but CUDA and the Modal image remain untested. GPU throughput claims and large experiments are therefore premature. No cloud job has been launched.

```bash
uv sync --frozen --extra cloud
uv run modal token new
uv run modal run cloud/modal_app.py::validate_dependencies
uv run modal run cloud/modal_app.py::smoke_test --steps 20
uv run modal run cloud/modal_app.py::benchmark --num-envs 2 --steps 100
uv run modal run --detach cloud/modal_app.py::train --config smoke --seed 42 --gpu L4
uv run modal run cloud/modal_app.py::evaluate --run-id RUN_ID
uv run modal run cloud/modal_app.py::video --run-id RUN_ID --frames 150
uv run modal volume get dwm-emb1-evaluation RUN_ID/checkpoint.pt outputs/checkpoints/RUN_ID.pt
```

The Modal commands above are **unexecuted** and would incur cloud charges. A small GPU smoke run is the next validation step before any larger experiment. See [Modal setup](docs/MODAL_SETUP.md).

## Research sources

- [SuperMimic project](https://supermimic.github.io/) and [official implementation](https://github.com/HybridRobotics/supermimic)
- [Fingers as Legs paper](https://arxiv.org/pdf/2609.17172)
- [WUJI MuJoCo model](https://github.com/wuji-technology/mujoco-sim)
- [MJLab Research](https://github.com/HybridRobotics/mjlab_research)

See [architecture](docs/ARCHITECTURE.md), [upstream adaptation](docs/UPSTREAM_ADAPTATION.md), and [reward design](docs/REWARD_DESIGN.md).
