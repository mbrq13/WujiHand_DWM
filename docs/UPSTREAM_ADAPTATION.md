# Upstream adaptation

The local read-only SuperMimic checkout was on branch `full-body-vr` at `dfadc5ddde56aca38ffdbb5f546509778fd2538f`, with many uncommitted teleoperation edits. The independent project uses the clean official repository at `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` and does not link to the local checkout.

| Component | Treatment |
|---|---|
| Replay buffer | Copied from clean upstream, including episode-boundary-safe sequence sampling. |
| MLP blocks | Same Linear → LayerNorm → GELU architecture. |
| Generalized coordinates | Same height, body gravity, body velocities and joint q/v representation; acceleration-level velocity deltas and semi-implicit integration adapted to this hand. |
| GAE critic | Same reverse-time recurrence; simplified CPU optimizer path. |
| Motion goals and human teleoperation | Removed; replaced by a 3-value velocity command. |
| Actor | Feedforward 392-value paper observation; not upstream motion-goal multi-encoder. |
| Contact/tip prediction | Added because reference-free locomotion reward needs these signals. |

This implementation is an **algorithmic adaptation**, not a byte-for-byte execution of the upstream learner. The original `WorldModelLearner`, `WorldModelEnv`, and `ActorCriticPolicyLearner` remain tightly coupled to motion tracking, MJLab managers, and reference-body rewards. The local learner preserves the core acceleration-level model, imagined BPTT, and GAE but uses a simpler optimizer schedule. It supports CPU MuJoCo and batched MJLab physical collection; the actor, critic, and world model use the configured learner device while replay storage stays on CPU. No teleoperation modifications were transferred.
