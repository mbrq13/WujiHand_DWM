# Experiments

Configs: `smoke`, `standing_ppo`, `standing_dwm`, `forward_ppo`, `forward_dwm`, `omnidirectional_ppo`, `omnidirectional_dwm`, and `world_model`. Matched `forward_ppo_v2` and `forward_dwm_v2` profiles enable the paper-inspired reward and domain randomization. A zero-action posture completed 20 seconds of simulated standing. The current scientific priority is learning perturbation-resistant standing, then 0.05 m/s forward tracking. All policy evaluation runs in physical MuJoCo with fixed independent seeds. The baseline and DWM use the same scene, actor observation, task reward and episode rules. Set `env.domain_randomization: true` to enable the paper-range friction and gain scales.

Metrics are JSON Lines under each unique run directory. Record physical simulator steps separately from imagined transitions. Final comparisons require multiple training seeds and learning curves against physical interactions, elapsed time, GPU-hours and estimated cost. No final comparisons or performance claims have been made.

Every run enforces maximum physical steps, iterations, wall time, and imagined transitions. Logs include collection throughput, optimization durations, evaluation duration, GPU name and peak PyTorch allocation when CUDA is available. Set `WUJI_GPU_HOURLY_RATE` to record a simple estimated GPU cost; this is not total Modal billing.

For completed runs, `uv run --extra viz python scripts/plot_runs.py outputs/runs/RUN_A outputs/runs/RUN_B --x-axis physical_steps --output outputs/plots/comparison.png` produces a physical-reward curve. `--x-axis` also accepts `wall_seconds`, `gpu_hours` and `estimated_gpu_cost_usd` when those fields were recorded.

The checkpoint retains replay and optimizer state. `wuji-dwm export` saves the actor and its running observation-normalization state; the CPU integration test confirms exported actions match the checkpoint actor. `wuji-dwm play` supports keyboard reset (R) and forward/lateral command changes (I/K and J/L).

## Exploratory physical-gradient run

The 2026-12-07 H100 run `20261207T020833Z_23ec2403` used the experimental `dmo` path, a pretrained world model and Jacobian labels. It is **not** the imagined-rollout DWM result. The run recorded 1,429,504 physical training transitions; physical-gradient steps and evaluation interactions are counted separately in its logs. The configuration used seed 42 and did not enable domain randomization during training. This is a single-run probe, not a benchmark.

In final physical MuJoCo evaluations with varied settings and seeds 1000–1002, the policy moved 0.139–0.142 m forward over 20 s and did not trigger the fall condition. It also produced forbidden contact on 892–952 of 1,000 steps per episode and did not consistently load all five fingertips. Thus forward displacement alone cannot be called successful fingertip locomotion. The zero-action baseline had no forbidden contacts in those three evaluations but moved slightly backward.

![Exploratory DMO physical training curves](assets/experiments/20261207_dmo_learning_curves.png)

[Watch the 20 s final-policy rollout](assets/experiments/20261207_dmo_final_rollout.mp4) · [Inspect the three final evaluation episodes](assets/experiments/20261207_dmo_final_evaluation.json). The plot and video are selected evidence from the run; the full checkpoint and metrics log remain in ignored `outputs/`.

For the earlier imagined-rollout DWM path, run `20261204T234155Z_bbaeeab5` completed 1,182,528 physical and 786,432 imagined transitions. Its final checkpoint fell after 34 steps and moved 5.3 cm backward in CPU evaluation. These experiments do not yet support a PPO-versus-DWM performance comparison.
