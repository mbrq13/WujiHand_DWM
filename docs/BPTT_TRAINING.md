# BPTT training

After an exploratory warm-up, each iteration collects physical transitions, fits the dynamics, samples initial states and historical actor observations from replay, imagines a configurable horizon, computes Torch rewards and a soft survival mask, and updates the actor through the frozen dynamics. The critic is updated separately with GAE targets. `tests/test_learning.py` verifies multi-step action gradients, actor updates, unchanged model weights during BPTT, and independent critic updates.

Actor loss and model losses use an Adam schedule rather than the full upstream Muon/CUDA-graph schedule. The BPTT path completed short CPU runs and a bounded Modal L4 run, but is not yet a calibrated physics-efficient locomotion result. Checkpoints include model, actor, critic, optimizers, normalization and replay. Resume restores these plus Torch/NumPy RNG state; physical environment state and per-env RNG streams reset, so it is a resumable run, not an exact continuation.
