# Architecture

```mermaid
flowchart LR
  A[Physical MuJoCo WUJI] --> B[Episode-aware SuperMimic replay]
  B --> C[Acceleration-level generalized-coordinate dynamics]
  C --> D[Imagined rollouts]
  D --> E[BPTT actor and GAE critic]
  E --> A
  A --> F[Physical PPO baseline]
```

`env.py` owns the standard MuJoCo right-hand scene, incremental target controller, action delay, 3 Hz filter, observations, rewards and contacts. `mjlab_env.py` implements the same transition contract for batched MJLab MuJoCo Warp physics, including per-world parameter randomization. `models.py` owns the full-state layout, generalized-coordinate representation, integrated dynamics, actor and critic. `reward.py` provides a Torch-only imagined reward and soft termination. `runner.py` collects real transitions, fits the world model, optimizes BPTT or PPO, logs metrics, and checkpoints state. With CUDA physics, learned networks run on GPU and replay storage stays on CPU.

The actor observes 8 × (20 joint angles + 3 projected gravity + 3 angular velocity + 20 previous action + 3 command) = 392 floats. The model sees root pose/velocity, joints, controller targets, filter and delay buffers, command, prior action, tip positions, fingertip, palm and other-link contacts, temporal lift state, and two randomized physical parameters. Its 196-dimensional layout is derived from `StateLayout`.

The fixed stance offset in `configs/env/nominal_stance.json` maps the palm frame to a level frame whose forward axis follows the index–little-finger distal-link centroid. `scripts/calibrate_stance.py` derives it from four seconds of simulated settling. Physical and imagined rewards rotate velocities and fingertip positions into this frame; actor gravity and angular-velocity inputs remain in the palm frame.
