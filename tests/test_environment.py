import math

import numpy as np
import mujoco
from scipy.spatial import ConvexHull

from wuji_dwm.env import EnvConfig, WujiEnv


def test_official_floating_model_and_physics():
    env = WujiEnv()
    assert (env.model.nq, env.model.nv, env.model.nu) == (27, 26, 20)
    assert env.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert len(set(env.joint_ids)) == 20
    np.testing.assert_array_equal(env._contact()[0], np.ones(5))
    assert not any(env._contact()[1:])
    assert min(contact.dist for contact in env.data.contact) > -0.0002
    start_z = env.data.qpos[2]
    obs, state, reward, term, trunc, info = env.step(np.zeros(20))
    assert abs(env.data.qpos[2] - start_z) < 0.005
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
    start_root = env.data.qpos[:3].copy()
    np.testing.assert_array_equal(env._contact()[0], np.ones(5))
    for step in range(1000):
        _, _, _, terminated, truncated, info = env.step(np.zeros(20))
        assert not terminated
        assert not info["palm_contact"]
        np.testing.assert_array_equal(info["contacts"], [1, 1, 1, 1, 1])
        assert info["components"]["other"] == 0
        if step == 999:
            assert truncated
    assert env.data.qpos[2] > 0.12
    assert np.linalg.norm(env.data.qpos[:3] - start_root) < 0.005
    tip_xy = env.data.site_xpos[env.tip_sites, :2]
    com_xy = (env.data.xipos * env.model.body_mass[:, None]).sum(axis=0)[
        :2
    ] / env.model.body_mass.sum()
    support_hull = ConvexHull(tip_xy)
    support_margin = -np.max(support_hull.equations[:, :2] @ com_xy + support_hull.equations[:, 2])
    assert support_margin > 0.025
    tips = env.data.site_xpos[env.tip_sites]
    distal = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, f"finger{i}_link4")
        for i in range(2, 6)
    ]
    direction = env.data.xpos[distal].mean(axis=0) - env.data.xpos[env.palm_body]
    yaw = math.atan2(direction[1], direction[0])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    tip_v = (tips[:, :2] - env.data.xpos[env.palm_body, :2]) @ rotation
    assert np.all(tip_v[1:4, 0] > 0.07)
    assert max(tip_v[[0, 4], 0]) < min(tip_v[1:4, 0]) - 0.025
    assert tip_v[1, 1] - tip_v[2, 1] > 0.018
    assert tip_v[2, 1] - tip_v[3, 1] > 0.018
    assert tip_v[0, 1] - tip_v[4, 1] > 0.07
    assert env.nominal_q[18] > 0.1 and env.nominal_q[19] > 0.1  # flexed little finger
    assert env.limits[5, 1] - env.nominal_q[5] > 0.08  # index abduction reserve
    for finger in (2, 3, 4):
        chain_x = []
        for link in (1, 2, 3, 4):
            body = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_BODY, f"finger{finger}_link{link}"
            )
            chain_x.append(
                (env.data.xpos[body, :2] - env.data.xpos[env.palm_body, :2]) @ rotation[:, 0]
            )
        tip_x = tip_v[finger - 1, 0]
        assert tip_x > chain_x[0] + 0.005
        assert max(chain_x[2:]) > tip_x + 0.008  # distal chain curves back inward


def test_claw_stance_recovers_five_contacts_after_small_lateral_push():
    env = WujiEnv(EnvConfig(task="standing"))
    start_root = env.data.qpos[:3].copy()
    env.data.qvel[1] = 0.1
    for _ in range(250):
        _, _, _, terminated, _, info = env.step(np.zeros(20))
        assert not terminated
        assert not info["palm_contact"]
        assert info["components"]["other"] == 0
    np.testing.assert_array_equal(info["contacts"], [1, 1, 1, 1, 1])
    assert np.linalg.norm(env.data.qpos[:3] - start_root) < 0.005
