# Technical evidence

[Technical Report v0](../report/v0/main.pdf) · [Project overview](../README.md) · [Documentation index](README.md)

These results come from MuJoCo simulation. The nominal stance, PPO evaluation and world-model audits use different protocols. Each section states the conditions and available artifacts.

## Stance calibration

The nominal 302r10 posture was selected by testing support geometry, joint-limit reserve and local fingertip motion. With fixed targets, the base drifted **0.173 mm in 20 s**. The five-tip support polygon had a center-of-mass margin of **30.3 mm**. The minimum margin across four-contact subsets was **8.6 mm**. Each finger passed an individual unloading and replanting probe. These probes establish local reachability while the hand is supported.

[Stance study](STANCE_OPTIMIZATION.md#refinamiento-definitivo-302r10) · [Measured footprint (JSON)](assets/overview/stance-302r10.json) · [Historical 302r10 pose](../report/v0/provenance/stance_config.json) · [CPU reconstruction](../report/v0/scripts/stance.sh)

## PPO baseline

**Protocol.** Checkpoint 2099 is the CPU-selected actor from one PPO Base training seed (43). The reported replay uses MuJoCo CPU and evaluation seed 34043. It contains one deterministic straight-line episode and 16 episodes with randomized commands and simulation settings. The deterministic episode commands 0.05 m/s forward, with lateral velocity and yaw rate set to zero.

| Measure | Fixed command | Randomized |
| --- | --- | --- |
| Duration | 20 s | 20 s each |
| Fall count | 0 of 1 | 0 of 16 |
| Forbidden contact | 0 simulator substeps | 0 simulator substeps |
| Progress along initial heading | 81.6 cm | Commands vary by episode |
| All five fingertips meet the loaded-participation criterion | 0 of 1 | 2 of 16 |

A fingertip is loaded when its normal force reaches **0.15 N**. The participation criterion requires at least three loaded touchdowns and at least 5% of the episode under load for each finger. A loaded touchdown is a threshold crossing. It can occur with very little lift, so the audit also inspects height and displacement across unload–replant cycles. This is one selected policy, evaluated multiple times. The final checkpoint of the same run (2999) advanced 65.7 cm in the fixed test. Variation across independently trained policies remains unmeasured.

[Video](assets/overview/ppo-crawl-2099.mp4) · [Figure (SVG)](assets/overview/ppo-crawl-2099-evidence.svg) · [Fixed rollout at 50 Hz (CSV)](assets/overview/ppo-crawl-2099-fixed.csv) · [Episode summaries (JSON)](assets/overview/ppo-crawl-2099-evaluation.json) · [Historical checkpoint audit](CRAWL_DWM_EVIDENCIA.md#ppo-y-crawl)

## Differentiable world model

The standalone crawl model trains from simulated transitions and uses an **H4** dynamics target and an **H8** actor rollout. H8 covers **160 ms** at the 50 Hz control rate. The CPU run and the CUDA learner run each collected 64 controls and spent another 24 on an action-perturbation audit. Both used CPU MuJoCo physics. [CPU JSON](assets/crawl_dwm/cpu.json) · [CUDA learner JSON](assets/crawl_dwm/l4.json) · [Model and objective](CRAWL_DWM.md#baseline-b0-implementado)

A later batched pilot used MuJoCo Warp with 64 environments on an NVIDIA L4. The three blocks collected **6,144 simulator controls**. A separate CPU audit perturbed the first action from moving states and measured the direction of change in the eight-control return. Across the three snapshots, the mean cosine to that reference was **0.233** for direct backpropagation and **0.236** for the imagined support estimator. Their mean L2 error was **0.08208** in both cases to the precision reported. The latter reduced variance inside the imagined estimator with little change in agreement with MuJoCo. These snapshots share one short training run. The results describe a local first-action diagnostic, with policy-level improvement still open. The runnable smoke above covers the standalone baseline. The follow-up logs record the Warp pilot and its separate CPU audit.

[Warp pilot JSON](assets/overview/dwm-warp-l4-pilot.json) · [H8 gradient audit JSON](assets/overview/dwm-warp-l4-h8-audit.json)

| Earlier experiment | What happened |
| --- | --- |
| H100 DWM with imagined rollouts | The final policy fell after 34 controls in CPU evaluation after 1,182,528 training transitions. |
| Exploratory DMO with simulated forward dynamics | Three 20 s episodes moved 13.9–14.2 cm forward and made forbidden contacts on 892–952 of 1,000 controls per episode. |

[Earlier DWM and DMO logs](EXPERIMENTS.md#exploratory-physical-gradient-run) · [History and interaction accounting](CRAWL_DWM_EVIDENCIA.md#libro-de-interacciones)

## Figures and reproducibility

The overview figures pair actual MuJoCo renders with plots made in Matplotlib. The [stance figure (SVG)](assets/overview/stance-302r10-evidence.svg) shows the measured support polygon in world coordinates. The rollout chart plots 50 Hz displacement and shows intervals when the normal force crosses the load threshold.

Regenerate both figures from the data checked into this repository:

```bash
uv run --frozen --extra viz python scripts/plot_project_evidence.py --output outputs/paper-figures
```

The [PPO poses](assets/overview/ppo-crawl-2099-poses.csv) and [nominal DMO poses](assets/overview/dmo-nominal-poses.csv) contain simulation time and 27 generalized positions at 25 Hz. To render the movies without policy weights, prepare the WUJI assets, install SciPy, Pillow and the project dependencies in the project environment, and provide EGL, DejaVu Sans and FFmpeg with libx264.

```bash
bash report/v0/scripts/run gallery.py
bash report/v0/scripts/run gallery.py --dmo
```

The camera follows the hand. Lighting, floor and material colors change only the visualization. Each video frame shows the second endpoint of a pair of 50 Hz controls. The DMO counter accumulates controls with any forbidden substep. The PPO readout projects root displacement onto the initial heading.

### Evaluation commands

- Follow the [quickstart](QUICKSTART.md) to prepare the pinned dependencies, then run the [standalone CPU baseline](../README.md#quickstart).
- The CSV and JSON above allow inspection of the reported PPO results without a trained checkpoint. The fixed trace includes forward displacement, per-finger normal force and forbidden substeps at each control.
- With a compatible crawl checkpoint from the [PPO training protocol](CRAWL_PPO.md#ejecución-desde-la-raíz-de-wujihand_dwm), the evaluator can run the same protocol. The published demo artifacts contain the rollout and evaluation data. The selected training checkpoint and bulk replay are kept outside the public repository.

```bash
uv run --frozen python scripts/evaluate_crawl.py path/to/checkpoint.pt \
  --common-weights --episodes 16 --seed 34043 --output outputs/crawl-eval

MUJOCO_GL=egl uv run --frozen python scripts/ppo_locomotion.py visualize \
  path/to/checkpoint.pt --opaque --output outputs/crawl-eval/rollout.mp4
```
