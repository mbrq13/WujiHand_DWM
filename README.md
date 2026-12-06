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
uv run python scripts/search_morphology.py --count 768
MUJOCO_GL=egl uv run python scripts/render_morphology.py 528 302 564
uv run python scripts/refine_nominal_stance.py --select 10
uv run python scripts/render_lateral_profiles.py
uv run python scripts/prepare_assets.py
uv run python scripts/calibrate_stance.py  # settle for four seconds and update the control frame
uv run python scripts/prepare_assets.py  # synchronize the generated MJCF root with calibration
uv run python scripts/validate_nominal_stance.py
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

Local training defaults to independent CPU MuJoCo environments. Set `sim_backend: mjlab_warp` and `sim_device: cpu` in a copied experiment YAML to exercise batched MJLab physics locally; short online DWM, PPO, and V2 randomized runs completed with this path. The [optimized claw stance](docs/STANCE_OPTIMIZATION.md) retains a rear thumb and flexed little finger, with three forward, inward-curved digits. It uses five effective fingertip contacts at reset, completed a 20-second fixed-target episode with 0.173 mm root drift, and passed individual lift and replant probes for all five fingers. A local refinement of candidate 302 improved index abduction reserve from 0.015 to 0.095 rad and enabled a forward index replant while retaining all five contacts. The four-second calibration records settled root and joint positions, then derives the stance-aligned control frame and footprint. This simulated stance lacks the paper's payload and measured actuator calibration; it is not a learned controller. The 20-joint policy observation follows the paper's 8-frame, 49-value history (392 values). The privileged world-model state has 196 values, including controller delay/filter state, reward history, palm and other-link contacts, and randomized physical parameters.

To set your own initial pose, run `uv run python scripts/pose_editor.py` and click its MuJoCo window. The editor starts paused so joint edits move the hand immediately. Drag the actuator sliders in the left **Control** panel, or select a joint with LEFT/RIGHT or `[`/`]` and change it with UP/DOWN or J/K. Move the initial root with I/M (world X), U/O (world Y), and T/G (height); rotate it with Q/E, A/D, and Z/X. Press SPACE to run or pause physics, R to reset to the edited initial pose, and S to save joints and root to ignored `outputs/manual_stance.json`. Reopen it with `uv run python scripts/pose_editor.py --load outputs/manual_stance.json`. The editor drives position actuators directly, without the policy's delay/filter pipeline.

## Cloud

The Modal image installs Python 3.13, uv, pinned upstream sources, MJLab Research, MuJoCo Warp, and this package. Remote training uses one H100 container at a time with batched MJLab MuJoCo Warp physics; actor, critic, and world model run on the GPU. Replay storage remains on CPU. The earlier L4 probe completed 2,048 physical and 6,656 imagined transitions. A bounded H100 V2 run reached 278,016 physical transitions but was stopped early because its high lift reward dominated velocity tracking. The corrected H100 run `20261204T234155Z_bbaeeab5` completed 1,182,528 physical and 786,432 imagined transitions in 1,650 runner seconds. Its final checkpoint fell after 34 steps and moved 5.3 cm backward in CPU evaluation. None of these runs demonstrates stable locomotion.

```bash
uv sync --frozen --extra cloud
uv run modal run cloud/modal_app.py::check --steps 20
uv run modal run cloud/modal_app.py::train --config forward_dwm_probe --seed 42
```

The first remote DWM probe has completed. Modal exposes only `check` and `train`; evaluation and video can run locally after downloading the checkpoint. Each new Modal invocation consumes cloud resources. See [Modal setup](docs/MODAL_SETUP.md).

## Research sources

- [SuperMimic project](https://supermimic.github.io/) and [official implementation](https://github.com/HybridRobotics/supermimic)
- [Fingers as Legs paper](https://arxiv.org/pdf/2609.17172)
- [WUJI MuJoCo model](https://github.com/wuji-technology/mujoco-sim)
- [MJLab Research](https://github.com/HybridRobotics/mjlab_research)

See [architecture](docs/ARCHITECTURE.md), [upstream adaptation](docs/UPSTREAM_ADAPTATION.md), and [reward design](docs/REWARD_DESIGN.md).
