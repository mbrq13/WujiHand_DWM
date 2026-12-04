# Implementation status

| Area | Implemented | Tested locally | Research validated |
|---|---:|---:|---:|
| Pinned source downloads and lock | Yes | Partly | No |
| First-generation WUJI floating-base MuJoCo | Yes | Yes | No |
| 20-joint delayed filtered control and 392-D observation | Yes | Yes | No |
| Standing and forward tasks | Yes | Smoke only | No |
| Physical CPU PPO | Yes | Short run | No |
| Generalized-coordinate DWM and BPTT | Yes | Short run and gradients | No |
| Multi-step WM loss and differentiable fingertip FK | Yes | Short run / FK comparison | No |
| Batched MJLab MuJoCo Warp model compilation and step | Yes | 2 CPU worlds | No |
| GPU MJLab vector training environment | No | No | No |
| Modal image and volume definitions | Yes | CLI parse only | No |
| Headless video | Yes | Five-frame clip | No |
| Stable nominal stance and calibrated hardware model | No | Instability observed | No |

The current repository does **not** satisfy the full research definition of done. In particular, GPU simulation, long-horizon model validation, exact paper reward reproduction, robust stance, and final PPO-versus-DWM experiments remain outstanding. No paid Modal workload or full training experiment has been run.

Run metrics count physical training transitions and evaluation transitions separately. Evaluation calls are not part of the configured training interaction cap. The JSONL record also includes reward components, fingertip contact count, palm contact rate, forward velocity, tracking error, action magnitude, completed episodes, and falls.
