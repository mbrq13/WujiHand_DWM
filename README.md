# WUJI Hand · Fingertip locomotion

**[Technical Report v0 (PDF)](report/v0/main.pdf)** · [LaTeX and figures](report/v0/) · [Evidence](docs/EVIDENCE.md) · [Quickstart](#quickstart) · [Documentation](docs/README.md)

Can a robotic hand follow a velocity command while supporting itself on its fingertips? We study a floating-base WUJI hand in MuJoCo. PPO provides a locomotion baseline. A differentiable world model (DWM) lets us test how well learned dynamics predict changes in support.

<p align="center">
  <a href="docs/assets/overview/ppo-crawl-2099.mp4"><img src="docs/assets/overview/ppo-crawl-preview.webp" width="680" alt="Six seconds of the PPO 2099 replay in MuJoCo with elapsed time and forward progress"></a>
  <br>
  <em>PPO 2099 in MuJoCo · 81.63 cm in 20 s · 5 cm/s command</em>
  <br>
  <a href="docs/assets/overview/ppo-crawl-2099.mp4">Full video (MP4)</a> · <a href="docs/assets/overview/ppo-crawl-2099-fixed.csv">50 Hz measurements</a> · <a href="report/v0/main.pdf">Read the report</a>
</p>

> **Research status.** The calibrated stance and PPO baseline are demonstrated in simulation. Robust locomotion learned with the DWM, sample-efficiency gains and hardware transfer remain open.

## Results

| Experiment | What the evidence shows |
| --- | --- |
| **Starting stance** | The 302r10 stance held five fingertip contacts for **20 s** with **0.173 mm** of base drift. Each finger passed a separate lift-and-replant probe. [Calibration study](docs/STANCE_OPTIMIZATION.md) |
| **PPO baseline** | The selected checkpoint advanced **81.6 cm in 20 s** along the initial heading at a **5 cm/s** command, with zero falls and zero forbidden contacts. The middle fingertip carried load for **0.1%** of that episode. In **2 of 16** randomized episodes, all five fingers met the loaded-participation criterion. [Evaluation](docs/EVIDENCE.md#ppo-baseline) |
| **Differentiable model (DWM)** | A standalone implementation trains the dynamics and actor from scratch. Short CPU and CUDA learner runs exercised the pipeline. A later Warp/CUDA pilot completed **6,144 simulated controls** and exposed a gap between the imagined action gradients and the response measured in MuJoCo. [Model audit](docs/EVIDENCE.md#differentiable-world-model) |

<p align="center">
  <img src="docs/assets/overview/ppo-crawl-2099-evidence.png" width="720" alt="PPO traveled 81.6 cm versus a 100 cm command reference. The middle finger was loaded for only 0.1 percent of the episode.">
  <br>
  <em>One deterministic PPO episode. The shaded intervals mark when each fingertip is loaded.</em>
</p>

### Where the model loses contact accuracy

In one moving-state replay, the learned model predicts five loaded fingertips after eight controls. MuJoCo measures only two above 0.15 N. The same rollout misses the reversal of lateral velocity.

<p align="center">
  <a href="report/v0/figures/moving.pdf"><img src="docs/assets/overview/moving.png" width="860" alt="Predicted and simulated lateral and vertical velocities over 160 ms and final normal forces. Only index and little fingers are loaded in MuJoCo."></a>
  <br>
  <em>L4 pilot, frozen model evaluated against CPU MuJoCo. Finger order runs from thumb to little finger.</em>
</p>

[Trajectory data](report/v0/provenance/moving.csv) · [Gradient audit](docs/EVIDENCE.md#differentiable-world-model) · [Failure cases and DMO video](docs/EXPERIMENTS.md#exploratory-physical-gradient-run)

## Method

The simulated hand has a floating base and 20 actuated joints. The policy observes joint angles, projected gravity, angular velocity, previous actions and the velocity command over eight time steps. It updates joint targets at **50 Hz**. MuJoCo advances four **5 ms** substeps per control. The task rewards command tracking and measures fingertip contact and load during evaluation. [Environment](docs/WUJI_ENVIRONMENT.md) · [PPO protocol](docs/CRAWL_PPO.md)

<p align="center">
  <img src="docs/assets/overview/stance-302r10-evidence.png" width="660" alt="MuJoCo view of the hand and a plan view of the measured support polygon with labeled fingertips and center of mass">
  <br>
  <em>Calibrated 302r10 stance. The measured footprint locates the five support points and the center of mass.</em>
</p>

The standalone crawl DWM learns changes in generalized velocities plus contact probabilities and fingertip forces. It combines those predictions with analytical kinematics and controller state to roll the hand forward. Backpropagation through those short rollouts updates the actor. PPO updates its policy from transitions collected directly in simulation.

```mermaid
flowchart TD
    sim["MuJoCo · WUJI hand"] --> replay["Simulated transitions"]
    replay --> model["Differentiable dynamics and contacts"]
    model --> rollout["Predicted rollouts · 8 controls"]
    rollout --> actor["DWM policy update"]
    replay --> ppo["PPO policy update"]
    actor --> eval["MuJoCo evaluation · progress, tracking and contacts"]
    ppo --> eval
```

[Architecture](docs/ARCHITECTURE.md) · [Standalone crawl DWM](docs/CRAWL_DWM.md) · [Actor training](docs/BPTT_TRAINING.md)

## Quickstart

Install Python 3.13 and [uv](https://docs.astral.sh/uv/). Run from the repository root:

```bash
python3 scripts/download_dependencies.py
uv sync --frozen
uv run --frozen python scripts/prepare_assets.py
uv run --frozen wuji-dwm smoke --steps 100
```

Run the standalone crawl DWM on CPU. Choose a fresh output path for each run.

```bash
OMP_NUM_THREADS=1 uv run --frozen python -m wuji_dwm.crawl_dwm \
  --output outputs/crawl-dwm-smoke
```

This run collects 64 controls and writes a JSON interaction ledger and a model snapshot. See the [quickstart](docs/QUICKSTART.md) for training, evaluation and video commands, and the [technical evidence](docs/EVIDENCE.md#evaluation-commands) for the published traces and evaluation settings.

## Open experiments

1. **Validate action response at contact changes.** Compare predicted changes in load and return against paired perturbations in MuJoCo, with held-out states and several rollout horizons.
2. **Compare DWM and PPO from scratch.** Use matched training seeds and count simulator interactions for collection, verification and evaluation. Report tracking, progress, falls and loaded participation alongside reward.
3. **Calibrate for hardware.** Measure actuator response under load, mass and center of mass before assessing transfer to the physical hand.

[Experimental design](docs/CRAWL_DWM.md#diseño-de-falsación) · [Historical audit](docs/CRAWL_DWM_EVIDENCIA.md)

## References

[SuperMimic](https://github.com/HybridRobotics/supermimic) informs the differentiable training loop. [Fingers as Legs](https://arxiv.org/abs/2609.17172) motivates the self-supported locomotion task. The simulated hand is based on the [WUJI MuJoCo model](https://github.com/wuji-technology/mujoco-sim). This repository develops an independent adaptation. See [upstream adaptation](docs/UPSTREAM_ADAPTATION.md), [third-party notices](THIRD_PARTY_NOTICES.md) and the [Apache 2.0 license](LICENSE).
