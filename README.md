# WUJI Hand DWM

[Revisión de crawl, baseline DWM desde cero y pruebas CPU/CUDA](docs/CRAWL_DWM.md) · [Resultados históricos](docs/CRAWL_DWM_EVIDENCIA.md) · [Comparación científica](docs/CRAWL_DWM_LITERATURA.md)

**Can a robotic hand learn to move on its fingertips using a differentiable world model?** This research prototype adapts the world-model control loop of [SuperMimic](https://github.com/HybridRobotics/supermimic) to a right WUJI hand in MuJoCo, with the self-supported locomotion task motivated by [*Fingers as Legs*](https://arxiv.org/abs/2609.17172).

> **Current status:** the simulated starting stance and training pipeline work. A reliable learned walking policy has **not** been demonstrated. Results below are simulation experiments, not hardware results.

<p align="center">
  <img src="docs/assets/stance/nominal_front.png" alt="Front view of the five-fingertip WUJI starting stance in MuJoCo" width="48%">
  <img src="docs/assets/stance/nominal_side.png" alt="Side view of the WUJI starting stance in MuJoCo" width="48%">
</p>
<p align="center"><em>Calibrated 302r10 starting stance: all five fingertips support the hand before policy training.</em></p>

## The idea

A walking hand must repeatedly free a finger while the other four support its body. This repository builds that problem in a first-generation [WUJI MuJoCo model](https://github.com/wuji-technology/mujoco-sim), then explores whether a learned dynamics model can help train a controller with fewer physical simulator interactions. The controller receives a velocity command; there is no prescribed stepping sequence or reference motion.

```mermaid
flowchart LR
    A[WUJI hand<br/>physical MuJoCo] -->|transitions| B[Replay data]
    B --> C[Learned<br/>world model]
    C -->|predicted trajectories| D[Actor update<br/>through the model]
    D --> E[Velocity-command policy]
    E -->|joint targets| A
    A --> F[PPO baseline]
    A -.-> G[Experimental physical-gradient update]
```

The world model predicts generalized-coordinate dynamics and contact-related signals. The actor learns through short model rollouts with backpropagation through time; PPO provides a physical-simulation baseline. A separate experimental path tests physical gradients. [Architecture](docs/ARCHITECTURE.md) · [World model](docs/WORLD_MODEL.md) · [Training method](docs/BPTT_TRAINING.md)

## What has been tested

| Milestone | Evidence | Reading |
| --- | --- | --- |
| Starting stance | Five fingertip contacts held for **20 s** with fixed targets and **0.173 mm** root drift; each finger passed an individual lift-and-replant probe. | [Stance study](docs/STANCE_OPTIMIZATION.md) |
| World-model training | Replay, multi-step prediction, contact outputs and differentiable actor updates run in local and GPU probes. Prediction under learned actions still needs stronger validation. | [Model diagnostics](docs/WORLD_MODEL.md) |
| Learned control | An H100 DWM run collected **1.18M physical transitions**; its final policy fell after 34 steps in CPU evaluation. An exploratory physical-gradient run moved forward in three 20 s evaluations but made forbidden contacts on **892–952 of 1,000 steps** per episode. Neither is a walking result. | [Experiment log and video](docs/EXPERIMENTS.md#exploratory-physical-gradient-run) |

[▶ Watch the 20 s exploratory rollout](docs/assets/experiments/20261207_dmo_final_rollout.mp4) · [View its learning curves](docs/assets/experiments/20261207_dmo_learning_curves.png). The video shows a failed research probe with persistent forbidden contacts.

<p align="center">
  <img src="docs/assets/stance/nominal_top_labeled.png" alt="Top view of the WUJI hand and diagram of the five fingertip support polygon" width="88%">
</p>
<p align="center"><em>The five-contact footprint and center of mass in the stance-aligned frame.</em></p>

## Research checklist

- [x] Build the floating-base hand environment and calibrate a five-contact initial stance.
- [x] Implement physical PPO, a generalized-coordinate world model and model-based actor training.
- [x] Run bounded GPU training probes and record physical evaluations.
- [ ] Validate multi-step model predictions and action gradients across contact changes.
- [ ] Learn stable, command-following fingertip locomotion without forbidden contacts.
- [ ] Compare PPO and world-model control across multiple seeds and equal physical-interaction budgets.
- [ ] Calibrate actuator response and payload before making hardware-transfer claims.

## Explore and reproduce

Start with the [local quickstart](docs/QUICKSTART.md) or the [independent PPO and DWM pipelines on H100](docs/H100_PIPELINES.md). Detailed commands, dependencies, cloud runs and evaluation live in the [documentation index](docs/README.md). The repository tracks the stance figures and a small exploratory evaluation video; training checkpoints and bulk replay data remain outside Git.

**Research basis:** [SuperMimic](https://github.com/HybridRobotics/supermimic) for the differentiable world-model training approach; [*Fingers as Legs*](https://arxiv.org/abs/2609.17172) for the hand-locomotion task and reward inspiration; [WUJI MuJoCo model](https://github.com/wuji-technology/mujoco-sim) for the simulated hand. This is an independent adaptation, not a reproduction of either paper. See [upstream adaptation](docs/UPSTREAM_ADAPTATION.md), [third-party notices](THIRD_PARTY_NOTICES.md) and [license](LICENSE).
