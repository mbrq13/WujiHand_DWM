# Experiments

Configs: `smoke`, `standing_ppo`, `standing_dwm`, `forward_ppo`, `forward_dwm`, `omnidirectional_ppo`, `omnidirectional_dwm`, and `world_model`. Matched `forward_ppo_v2` and `forward_dwm_v2` profiles enable the paper-inspired reward and domain randomization. A zero-action posture completed 20 seconds of simulated standing. The current scientific priority is learning perturbation-resistant standing, then 0.05 m/s forward tracking. All policy evaluation runs in physical MuJoCo with fixed independent seeds. The baseline and DWM use the same scene, actor observation, task reward and episode rules. Set `env.domain_randomization: true` to enable the paper-range friction and gain scales.

Metrics are JSON Lines under each unique run directory. Record physical simulator steps separately from imagined transitions. Final comparisons require multiple training seeds and learning curves against physical interactions, elapsed time, GPU-hours and estimated cost. No final comparisons or performance claims have been made.

Every run enforces maximum physical steps, iterations, wall time, and imagined transitions. Logs include collection throughput, optimization durations, evaluation duration, GPU name and peak PyTorch allocation when CUDA is available. Set `WUJI_GPU_HOURLY_RATE` to record a simple estimated GPU cost; this is not total Modal billing.

For completed runs, `uv run --extra viz python scripts/plot_runs.py outputs/runs/RUN_A outputs/runs/RUN_B --x-axis physical_steps --output outputs/plots/comparison.png` produces a physical-reward curve. `--x-axis` also accepts `wall_seconds`, `gpu_hours` and `estimated_gpu_cost_usd` when those fields were recorded.

The checkpoint retains replay and optimizer state. `wuji-dwm export` saves the actor and its running observation-normalization state; the CPU integration test confirms exported actions match the checkpoint actor. `wuji-dwm play` supports keyboard reset (R) and forward/lateral command changes (I/K and J/L).
