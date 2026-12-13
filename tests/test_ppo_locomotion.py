"""Contact-metric definitions and PPO actor-only transfer regressions."""

from hashlib import sha256

import numpy as np
import pytest
import torch

from wuji_dwm.learners import PPOTrainer
from wuji_dwm.locomotion_quality import summarize_contact
from wuji_dwm.models import Actor, Critic
from wuji_dwm.ppo_refinement import load_initial_actor, refinement_config
from wuji_dwm.runner import lift_weight_for_steps, load_config


def test_paper_metrics_keep_loaded_and_geometric_landings_separate():
    geometric = np.zeros((60, 5), dtype=bool)
    geometric[[0, 10, 20, 30], :] = True
    before = np.ones(5, dtype=bool)
    tilt = np.ones((60, 5)) * 20
    tilt[30, 1] = 64
    tilt[20, 1] = 65
    result = summarize_contact(geometric, before, tilt, 0.02)
    assert result["touchdowns"] == [3] * 5
    assert result["five_finger_participation"]
    assert not result["non_nail_five_finger_participation"]
    assert result["worst_tip_planting_fraction"] == 0.5
    assert result["worst_contact_tilt_deg"] == 42.25
    force = geometric.astype(float) * 0.16
    force[10, 4] = 0.15
    loaded = summarize_contact(geometric & (force > 0.15), before, tilt, 0.02)
    assert loaded["touchdowns"][4] == 2
    assert not loaded["five_finger_participation"]


def test_ppo_transfer_keeps_normalizer_and_checks_the_source(tmp_path):
    cfg = load_config("ppo_locomotion_baseline")
    f60 = load_config("ppo_locomotion_f60")
    assert cfg | {"env": cfg["env"] | {"footprint_weight": -60}} == f60
    l2 = load_config("ppo_locomotion_l2")
    assert lift_weight_for_steps(l2, 36000, 1) == pytest.approx(
        2 * lift_weight_for_steps(cfg, 36000, 1)
    )
    assert lift_weight_for_steps(cfg, 99624, 1) == pytest.approx(0.625)
    source = Actor(hidden=(8,), squash_limit=1.0)
    source.norm.update(torch.randn(5, 392))
    path = tmp_path / "audited.pt"
    torch.save({"config": cfg, "iteration": 3999, "actor": source.state_dict()}, path)
    digest = sha256(path.read_bytes()).hexdigest()
    hashes = {"stance_sha256": "stance", "mjcf_sha256": "mjcf"}
    refined = refinement_config(f60, path, digest, 99624, hashes)
    target = Actor(hidden=(8,), squash_limit=1.0)
    critic = Critic(8, (8,))
    trainer = PPOTrainer(target, critic)
    critic_before = {key: val.clone() for key, val in critic.state_dict().items()}
    provenance = load_initial_actor(target, refined, hashes)
    assert provenance["iteration"] == 3999
    assert provenance["checkpoint_keys"] == ["actor", "config", "iteration"]
    obs = torch.randn(3, 392)
    torch.testing.assert_close(target(obs), source(obs), atol=0, rtol=0)
    for key, val in critic.state_dict().items():
        torch.testing.assert_close(val, critic_before[key])
    assert not trainer.optimizer.state
    with pytest.raises(ValueError, match="asset differs"):
        load_initial_actor(target, refined, hashes | {"mjcf_sha256": "different"})
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="digest differs"):
        load_initial_actor(target, refined, hashes)
