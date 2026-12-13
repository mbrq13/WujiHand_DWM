"""Physical parity between CPU MuJoCo and the batched MJLab Warp bridge."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wuji_dwm.env import EnvConfig, WujiEnv


@pytest.mark.parametrize("modified", [False, True])
def test_mjlab_cpu_matches_standard_mujoco(modified):
    pytest.importorskip("mjlab")
    from wuji_dwm.mjlab_env import MjlabVectorEnv

    weights = dict(footprint_weight=-60, direction_weight=0, extra_regularization_scale=0,
                   reward_term_scales={"effort": 0.25}, paper_termination=True) if modified else {}
    cfg = EnvConfig(reward="v2", episode_seconds=0.06, **weights)
    cpu = [WujiEnv(cfg, seed=i) for i in range(2)]
    warp = MjlabVectorEnv(2, cfg, device="cpu")
    warp.reset()
    for env in cpu:
        env.reset()
    rng = np.random.default_rng(123)
    for step in range(3):
        actions = rng.uniform(-0.1, 0.1, (2, 20)).astype(np.float32)
        physical = [env.step(actions[i], audit_substeps=True) for i, env in enumerate(cpu)]
        _, states, rewards, terminated, truncated, infos = warp.step(actions, audit_substeps=True)
        for i, result in enumerate(physical):
            np.testing.assert_allclose(states[i, :53], result[1][:53], atol=5e-4)
            np.testing.assert_allclose(rewards[i], result[2], atol=5e-4)
            np.testing.assert_array_equal(infos[i]["contacts"], result[5]["contacts"])
            np.testing.assert_allclose(
                infos[i]["control_velocity"], result[5]["control_velocity"], atol=5e-4
            )
            assert terminated[i] == result[3]
            assert truncated[i] == result[4]
            assert infos[i]["components"]["forbidden_substeps"] == result[5]["forbidden_substeps"]
        if step == 2:
            reset_obs, reset_state = warp.reset_done(np.array([True, False]))
            cpu_obs, cpu_state = cpu[0].reset()
            np.testing.assert_allclose(reset_obs[0], cpu_obs, atol=5e-4)
            np.testing.assert_allclose(reset_state[0, :53], cpu_state[:53], atol=5e-4)


def test_mjlab_randomizes_only_selected_world():
    pytest.importorskip("mjlab")
    from wuji_dwm.mjlab_env import MjlabVectorEnv

    env = MjlabVectorEnv(2, EnvConfig(domain_randomization=True, reward="v2"), device="cpu")
    before = env._state()[:, -2:].numpy().copy()
    assert np.all((0.3 <= before[:, 0]) & (before[:, 0] <= 1.3))
    assert np.all((0.78 <= before[:, 1]) & (before[:, 1] <= 1.22))
    np.testing.assert_allclose(
        env.sim.model.geom_friction[0, env.tip_geoms].numpy(),
        env.default_geom_friction[env.tip_geoms].numpy() * before[0, 0],
    )
    env.reset_done(np.array([True, False]))
    after = env._state()[:, -2:].numpy()
    np.testing.assert_array_equal(after[1], before[1])
    assert not np.array_equal(after[0], before[0])


def test_warp_gate_rejects_local_improvement_with_invalid_full_episode():
    pytest.importorskip("mjlab")
    from wuji_dwm.warp_probe import WarpPolicyVerifier

    actor = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(actor.parameters())
    prior_actor = copy.deepcopy(actor.state_dict())
    prior_optimizer = copy.deepcopy(optimizer.state_dict())
    actor(torch.ones(1, 2)).sum().backward()
    optimizer.step()

    def trial(scale, distance, forbidden=0):
        return dict(scale=scale, distance_m=distance, forbidden_steps=forbidden, fell=False)

    verifier = WarpPolicyVerifier(actor, EnvConfig(), "cpu", (0., 1.), False, 96, (0, 125), False)
    verifier.quick = SimpleNamespace(
        steps=96, anchor_count=2, reference_seconds=0., reference_interactions=125,
        compare=lambda *_: [trial(0., 0.01), trial(1., 0.02)],
    )
    verifier.full = SimpleNamespace(
        steps=1000, compare=lambda *_: [trial(0., 0.07), trial(1., 0.10, forbidden=1)],
    )
    result = verifier.verify(prior_actor, prior_optimizer, optimizer)
    assert not result["physical_update_accepted"]
    assert result["policy_verification_interactions"] == 2509
    assert all(torch.equal(value, prior_actor[name]) for name, value in actor.state_dict().items())
    assert optimizer.state_dict() == prior_optimizer
