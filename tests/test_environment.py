import numpy as np
import mujoco
from scipy.spatial import ConvexHull

from wuji_dwm.env import EnvConfig, WujiEnv


def test_official_floating_model_and_physics():
    env = WujiEnv()
    assert (env.model.nq, env.model.nv, env.model.nu) == (27, 26, 20)
    assert env.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert len(set(env.joint_ids)) == 20
    assert env.data.ncon == 0  # no initial penetration
    start_z = env.data.qpos[2]
    obs, state, reward, term, trunc, info = env.step(np.zeros(20))
    assert env.data.qpos[2] < start_z  # gravity moves the free palm
    assert obs.shape == (392,) and state.shape == (env.state_dim,)
    assert np.isfinite(obs).all() and np.isfinite(state).all() and np.isfinite(reward)
    assert all(np.isfinite(v) for v in info["components"].values())


def test_action_mapping_limits_and_timeout():
    env = WujiEnv(EnvConfig(episode_seconds=0.04))
    env.step(np.ones(20))
    assert np.all(env.target <= env.limits[:, 1])
    assert np.all(env.target >= env.limits[:, 0])
    assert np.any(env.target != 0)
    _, _, _, _, truncated, _ = env.step(np.zeros(20))
    assert truncated


def test_domain_randomization_is_recorded_in_privileged_state():
    env = WujiEnv(
        EnvConfig(domain_randomization=True, friction_range=(0.5, 0.6), gain_range=(1.1, 1.2))
    )
    _, state = env.reset()
    assert 0.5 <= state[-2] <= 0.6
    assert 1.1 <= state[-1] <= 1.2
    assert np.allclose(env.model.geom_friction[env.tip_geoms], env.base_tip_friction * state[-2])
    assert np.allclose(env.model.actuator_gainprm[:, 0], env.base_gain * state[-1])


def test_nominal_stance_remains_fingertip_supported_for_full_episode():
    env = WujiEnv(EnvConfig(task="standing"))
    assert env.data.ncon == 0
    for step in range(1000):
        _, _, _, terminated, truncated, info = env.step(np.zeros(20))
        assert not terminated
        assert not info["palm_contact"]
        if step == 999:
            assert truncated
            np.testing.assert_array_equal(info["contacts"], [0, 1, 1, 1, 1])
            assert info["components"]["other"] == 0
    assert env.data.qpos[2] > 0.15
    assert env.data.site_xpos[env.tip_sites[0], 2] > 0.06
    tip_xy = env.data.site_xpos[env.tip_sites[1:], :2]
    com_xy = (
        env.data.xipos * env.model.body_mass[:, None]
    ).sum(axis=0)[:2] / env.model.body_mass.sum()
    support_hull = ConvexHull(tip_xy)
    support_margin = -np.max(
        support_hull.equations[:, :2] @ com_xy + support_hull.equations[:, 2]
    )
    assert support_margin > 0.01
    for finger in range(2, 6):
        knuckle = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, f"finger{finger}_link1"
        )
        delta_y = env.data.site_xpos[env.tip_sites[finger - 1], 1] - env.data.xpos[knuckle, 1]
        assert delta_y < -0.015 if finger <= 3 else delta_y > 0.015
