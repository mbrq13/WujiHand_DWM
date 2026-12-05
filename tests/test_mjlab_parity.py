"""Physical parity between CPU MuJoCo and the batched MJLab Warp bridge."""

import numpy as np
import pytest

from wuji_dwm.env import EnvConfig, WujiEnv


def test_mjlab_cpu_matches_standard_mujoco():
    pytest.importorskip("mjlab")
    from wuji_dwm.mjlab_env import MjlabVectorEnv

    cfg = EnvConfig(reward="v2", episode_seconds=0.06)
    cpu = [WujiEnv(cfg, seed=i) for i in range(2)]
    warp = MjlabVectorEnv(2, cfg, device="cpu")
    warp.reset()
    for env in cpu:
        env.reset()
    rng = np.random.default_rng(123)
    for step in range(3):
        actions = rng.uniform(-0.1, 0.1, (2, 20)).astype(np.float32)
        physical = [env.step(actions[i]) for i, env in enumerate(cpu)]
        _, states, rewards, terminated, truncated, infos = warp.step(actions)
        for i, result in enumerate(physical):
            np.testing.assert_allclose(states[i, :53], result[1][:53], atol=5e-4)
            np.testing.assert_allclose(rewards[i], result[2], atol=5e-4)
            np.testing.assert_array_equal(infos[i]["contacts"], result[5]["contacts"])
            np.testing.assert_allclose(
                infos[i]["control_velocity"], result[5]["control_velocity"], atol=5e-4
            )
            assert terminated[i] == result[3]
            assert truncated[i] == result[4]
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
