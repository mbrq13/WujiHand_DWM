# Implementation status

See the [2026-12-12 physical audit](RESEARCH_AUDIT_20261212.md) for later motor
exploration datasets, exact controller snapshots, private Hub archive, multistep
finetuning, H100 benchmarks and the stale Warp contact correction. Valid locomotion
remains unproved. The original table below describes the earlier implementation.

| Area | Implemented | Tested locally | Research validated |
|---|---:|---:|---:|
| Pinned source downloads and lock | Yes | Partly | No |
| First-generation WUJI floating-base MuJoCo | Yes | Yes | No |
| 20-joint delayed filtered control and 392-D observation | Yes | Yes | No |
| Standing and forward tasks | Yes | Stable zero-action standing; forward smoke | No locomotion result |
| Physical CPU PPO | Yes | Short run | No |
| Generalized-coordinate DWM and BPTT | Yes | Short run and gradients | No |
| Multi-step WM loss and differentiable fingertip FK | Yes | Short run / FK comparison | No |
| Batched MJLab MuJoCo Warp model compilation and step | Yes | 2 CPU worlds | No |
| MJLab batched physical training environment | Yes | CPU parity and 2,048-transition L4 DWM probe | No learned locomotion |
| Modal image and volume definitions | Yes | Image build, L4 run, and checkpoint download | No |
| Headless video | Yes | Five-frame clip | No |
| Five-tip hand-shaped starting stance and calibrated hardware model | Simulated stance only | 20-second CPU standing | No hardware calibration |
| Experimental physical-gradient DMO | Yes | One H100 run and three 20-second physical evaluations | No valid fingertip locomotion |

The current repository does **not** satisfy the full research definition of done. GPU execution works, but multi-step model validation across contact changes, exact paper reward reproduction, reliable locomotion policy performance, hardware calibration, and final PPO-versus-DWM experiments remain outstanding. The nominal posture is stable under zero actions and small initial velocity perturbations in CPU MuJoCo; learned recovery and locomotion remain unproved. Bounded L4 and H100 DWM probes completed. A later exploratory H100 DMO run moved forward in three evaluations while making forbidden contacts on most steps. See [experiments](EXPERIMENTS.md#exploratory-physical-gradient-run).

Run metrics count physical training transitions and evaluation transitions separately. Evaluation calls are not part of the configured training interaction cap. The JSONL record also includes reward components, fingertip contact count, palm contact rate, forward velocity, tracking error, action magnitude, completed episodes, and falls.
