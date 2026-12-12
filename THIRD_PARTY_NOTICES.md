# Third-party notices

| Source | Pinned commit | Use | License |
|---|---|---|---|
| [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` | `src/wuji_dwm/replay_buffer.py` copied; MLP layout, generalized-coordinate integration, and GAE recurrence adapted in `models.py` and `learners.py` | Apache-2.0 |
| [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research) | `379c55e88b1dec73f93943e524a879b2ebbf45c5` | Downloaded, unmodified optional dependency | Apache-2.0 |
| [wuji-technology/mujoco-sim](https://github.com/wuji-technology/mujoco-sim) | `394d0017c415557c855e555ed279a8cc8ee2e3c1` | Source MJCF via `wuji_hand_description` submodule; generated scene only | MIT |
| [wuji-technology/wuji_hand_description](https://github.com/wuji-technology/wuji_hand_description) | `63d2785932eb5b91523e44222f5d0bcffbce1e74` (submodule) | First-generation right-hand geometry, meshes, mass, joints and actuators | MIT |

The copied replay buffer retains its original source-level structure. The adapted modules remove motion-reference dependencies and add the WUJI controller, reward state, and learned contact outputs. Downloaded sources and generated MJCF remain under ignored `outputs/`; no upstream source is edited.

The 2026-12-12 audit also pins study-only official TGI (MIT), DMO and SHAC/AHAC
(NVIDIA Source Code License for DiffRL, non-commercial), and PWM (MIT) sources in
`dependencies.lock.json`. `--research` downloads them into ignored `third_party/`,
retaining their license files. These sources are not installed in the GPU runtime.
No NVIDIA-licensed implementation was copied into the MIT core. Motor exploration,
persistence, physical audits and policy-update verification are original code;
research connections are documented in `docs/RESEARCH_AUDIT_20261212.md`.
