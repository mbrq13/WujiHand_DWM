import numpy as np
import torch
import mujoco
import math
from tensordict import TensorDict

from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.learners import WM_LOSS_SCALES, BpttTrainer, WorldModelTrainer
from wuji_dwm.models import Actor, Critic, Dynamics, StateLayout, actor_frame, qintegrate, qrot
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.replay_buffer import FieldSpec, ReplayBuffer
from wuji_dwm.reward import reward, termination_probability


def setup_models():
    env = WujiEnv()
    layout = StateLayout()
    assert env.state_dim == layout.dim
    dynamics = Dynamics(layout, DifferentiableFingertips(env.model, env.tip_sites), (32, 32))
    actor = Actor(env.obs_dim, (32, 32))
    critic = Critic(env.state_dim, (32, 32))
    s = torch.tensor(env.state())[None]
    o = torch.tensor(env.observation())[None]
    tip = torch.tensor(env.nominal_tips, dtype=torch.float32)
    return env, layout, dynamics, actor, critic, s, o, tip


def test_imagined_actor_frame_uses_nominal_joint_offsets():
    env, layout, _, _, _, state, _, _ = setup_models()
    frame = actor_frame(state, layout, torch.tensor(env.reference_q, dtype=torch.float32))
    np.testing.assert_allclose(frame.squeeze(0).numpy(), env._frame(), atol=1e-6)


def test_stance_frame_reward_matches_physical_continuous_terms():
    env = WujiEnv()
    state = torch.tensor(env.state())[None]
    action = torch.zeros(1, 20)
    _, next_state, _, _, _, info = env.step(np.zeros(20))
    _, terms = reward(
        state,
        torch.tensor(next_state)[None],
        action,
        StateLayout(),
        torch.tensor(env.nominal_tips, dtype=torch.float32),
        limits=torch.tensor(env.limits, dtype=torch.float32),
        nominal_height=env.nominal_height,
        control_offset=torch.tensor(env.control_offset, dtype=torch.float32),
    )
    for name in ("tracking", "yaw", "tilt", "footprint", "clearance", "smooth", "joint_limit"):
        np.testing.assert_allclose(float(terms[name][0]), info["components"][name], atol=1e-5)


def test_world_model_supervised_and_rotations():
    env, layout, model, _, _, state, _, _ = setup_models()
    action = torch.zeros(1, 20)
    next_state = torch.tensor(env.step(np.zeros(20))[1])[None]
    trainer = WorldModelTrainer(model, lr=1e-3)
    before = trainer.update(state, action, next_state)["world_model_loss"]
    for _ in range(30):
        after = trainer.update(state, action, next_state)["world_model_loss"]
    assert after < before
    pred = model(state, action)
    assert torch.allclose(pred[..., 3:7].norm(dim=-1), torch.ones(1), atol=1e-5)
    assert torch.isfinite(pred).all()


def test_world_model_can_supervise_effective_control_derivative():
    env, layout, model, _, _, state, _, _ = setup_models()
    action = torch.zeros(1, 20)
    target = torch.tensor(env.step(np.zeros(20))[1])[None]
    direction = torch.zeros(1, 20)
    direction[0, 0] = 1
    trainer = WorldModelTrainer(
        model, lr=1e-3,
        loss_weights={name: 1.0 for name in WM_LOSS_SCALES},
    )
    stats = trainer.update(
        state, action, target, torch.tensor(env.limits, dtype=torch.float32),
        jacobian_batch=(state, action, direction, torch.zeros(1, 3), 0.001),
        jacobian_weight=0.1,
    )
    assert np.isfinite(stats["jacobian_loss"])
    assert stats["model_grad_norm"] > 0


def test_controller_memory_transition_matches_physics_interface():
    env, layout, model, _, _, state, _, _ = setup_models()
    action = torch.linspace(-0.5, 0.5, 20)[None]
    predicted = model(state, action, torch.tensor(env.limits, dtype=torch.float32))
    physical = torch.tensor(env.step(action.squeeze(0).numpy())[1])[None]
    for field in (
        layout.target,
        layout.filtered,
        layout.delay,
        layout.previous_action,
        layout.command,
        layout.phase,
    ):
        assert torch.allclose(predicted[..., field], physical[..., field], atol=1e-6)


def test_delayed_action_does_not_change_first_physical_step():
    env, layout, model, _, _, state, _, _ = setup_models()
    limits = torch.tensor(env.limits, dtype=torch.float32)
    positive = torch.full((1, 20), 0.4)
    negative = -positive
    predicted_a = model(state, positive, limits)
    predicted_b = model(state, negative, limits)
    torch.testing.assert_close(predicted_a[..., layout.qpos], predicted_b[..., layout.qpos])
    torch.testing.assert_close(predicted_a[..., layout.qvel], predicted_b[..., layout.qvel])
    torch.testing.assert_close(predicted_a[..., layout.contact], predicted_b[..., layout.contact])
    assert not torch.equal(predicted_a[..., layout.target], predicted_b[..., layout.target])
    a = WujiEnv()
    b = WujiEnv()
    physical_a = a.step(positive.squeeze(0).numpy())[1]
    physical_b = b.step(negative.squeeze(0).numpy())[1]
    np.testing.assert_allclose(physical_a[layout.qpos], physical_b[layout.qpos], atol=1e-7)
    np.testing.assert_allclose(physical_a[layout.qvel], physical_b[layout.qvel], atol=1e-7)


def test_neural_features_exclude_control_memory_and_reward_state():
    _, layout, model, _, _, state, _, _ = setup_models()
    altered = state.clone()
    for field in (
        layout.target, layout.filtered, layout.delay, layout.previous_action,
        layout.command, layout.phase, layout.lift_ema, layout.had_contact,
    ):
        altered[..., field] += 0.1
    torch.testing.assert_close(model.features(state), model.features(altered))
    _, _, _, original_control = model._controller_step(state, torch.zeros(1, 20))
    _, _, _, altered_control = model._controller_step(altered, torch.zeros(1, 20))
    assert not torch.equal(original_control, altered_control)


def test_free_joint_angular_velocity_is_local():
    env = WujiEnv()
    qpos = env.data.qpos.copy()
    qpos[3:7] = np.array([0.72, 0.31, -0.28, 0.55])
    qpos[3:7] /= np.linalg.norm(qpos[3:7])
    qvel = np.zeros(env.model.nv)
    qvel[3:6] = [0.4, -0.7, 0.2]
    integrated = qpos.copy()
    mujoco.mj_integratePos(env.model, integrated, qvel, 0.02)
    quat = torch.tensor(qpos[3:7], dtype=torch.float64)
    omega_local = torch.tensor(qvel[3:6], dtype=torch.float64)
    predicted = qintegrate(quat, qrot(quat, omega_local), 0.02)
    np.testing.assert_allclose(predicted.numpy(), integrated[3:7], atol=1e-12)


def test_differentiable_fk_matches_mujoco():
    env, _, model, _, _, _, _, _ = setup_models()
    for _ in range(5):
        joints = env.rng.uniform(env.limits[:, 0], env.limits[:, 1])
        env.data.qpos[env.qidx] = joints
        mujoco.mj_forward(env.model, env.data)
        expected = env._tip_local()
        joint_t = torch.as_tensor(joints, dtype=torch.float32).requires_grad_()
        actual = model.kinematics(joint_t).detach().numpy()
        assert np.max(np.abs(actual - expected)) < 1e-6
        grad = torch.autograd.grad(model.kinematics(joint_t).square().sum(), joint_t)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    q = torch.zeros(20, dtype=torch.float64, requires_grad=True)
    analytic = torch.autograd.grad(model.kinematics(q)[0, 2], q)[0][1]
    eps = 1e-4
    plus = q.detach().clone()
    plus[1] += eps
    minus = q.detach().clone()
    minus[1] -= eps
    numerical = (model.kinematics(plus)[0, 2] - model.kinematics(minus)[0, 2]) / (2 * eps)
    assert analytic.abs() > 1e-4
    assert torch.allclose(analytic, numerical, atol=1e-4)


def test_tip_collision_mesh_ground_gaps_match_mujoco():
    env = WujiEnv()
    kinematics = DifferentiableFingertips(env.model, env.tip_sites)
    joint = torch.tensor(env.data.qpos[7:], dtype=torch.float64, requires_grad=True)
    root_pos = torch.tensor(env.data.qpos[:3], dtype=torch.float64)
    root_quat = torch.tensor(env.data.qpos[3:7], dtype=torch.float64)
    gaps = kinematics.ground_gaps(joint, root_pos, root_quat)
    expected = []
    for geom in env.tip_geoms:
        mesh = env.model.geom_dataid[geom]
        first = env.model.mesh_vertadr[mesh]
        count = env.model.mesh_vertnum[mesh]
        vertices = env.model.mesh_vert[first : first + count]
        world = vertices @ env.data.geom_xmat[geom].reshape(3, 3).T + env.data.geom_xpos[geom]
        expected.append(world[:, 2].min())
    np.testing.assert_allclose(gaps.detach().numpy(), expected, atol=1e-7)
    assert torch.autograd.grad(gaps.sum(), joint)[0].abs().sum() > 0


def test_bptt_gradients_and_frozen_model():
    env, layout, model, actor, critic, state, obs, tip = setup_models()
    a = torch.full((1, 20), 0.1, requires_grad=True)
    two = model(model(state, a), a)
    grad = torch.autograd.grad(two[..., layout.qpos][..., 2].sum(), a)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    next_state = model(state, a)
    offset = torch.tensor(env.control_offset, dtype=torch.float32)
    r, _ = reward(state, next_state, a, layout, tip, control_offset=offset)
    assert torch.autograd.grad(r.sum(), a, retain_graph=True)[0].abs().sum() > 0
    old_actor = [p.clone() for p in actor.parameters()]
    old_model = [p.clone() for p in model.parameters()]
    old_critic = [p.clone() for p in critic.parameters()]
    learner = BpttTrainer(
        actor,
        critic,
        model,
        layout,
        tip,
        nominal_height=env.nominal_height,
        nominal_q=torch.tensor(env.reference_q, dtype=torch.float32),
        control_offset=offset,
        horizon=3,
    )
    stats = learner.update(state, obs)
    assert stats["actor_grad_norm"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(old_actor, actor.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(old_model, model.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(old_critic, critic.parameters()))


def test_v2_temporal_reward_state_has_gradients():
    env = WujiEnv(EnvConfig(reward="v2"))
    layout = StateLayout()
    model = Dynamics(
        layout, DifferentiableFingertips(env.model, env.tip_sites), (32, 32), reward_version="v2"
    )
    state = torch.tensor(env.state())[None]
    action = torch.full((1, 20), 0.1, requires_grad=True)
    predicted = model(state, action)
    r, terms = reward(
        state,
        predicted,
        action,
        layout,
        torch.tensor(env.nominal_tips, dtype=torch.float32),
        version="v2",
        control_offset=torch.tensor(env.control_offset, dtype=torch.float32),
    )
    assert "lift" in terms and "direction" in terms
    assert predicted[..., layout.phase].item() > 0
    assert torch.isfinite(r).all()
    assert torch.autograd.grad(r.sum(), action)[0].abs().sum() > 0


def test_v2_imagined_reward_matches_physics_components():
    env = WujiEnv(EnvConfig(reward="v2", progress_weight=1.0))
    layout = StateLayout()
    rng = np.random.default_rng(1)
    largest = {}
    for _ in range(40):
        before = torch.tensor(env.state())[None]
        action = np.clip(0.5 * rng.normal(size=20), -1, 1)
        _, physical_state, _, done, _, info = env.step(action)
        _, imagined = reward(
            before, torch.tensor(physical_state)[None],
            torch.tensor(action, dtype=torch.float32)[None], layout,
            torch.tensor(env.nominal_tips, dtype=torch.float32),
            version="v2", limits=torch.tensor(env.limits, dtype=torch.float32),
            control_offset=torch.tensor(env.control_offset, dtype=torch.float32),
            progress_weight=1.0,
            effort_gain=torch.tensor(env.base_gain, dtype=torch.float32),
            effort_limit=torch.tensor(env.model.actuator_forcerange, dtype=torch.float32),
        )
        for name, physical in info["components"].items():
            largest[name] = max(
                largest.get(name, 0.0), abs(float(imagined[name][0]) - float(physical))
            )
        if done:
            break
    assert max(largest.values()) < 1e-5, largest


def test_v2_contact_history_restarts_at_each_step_cycle():
    env = WujiEnv(EnvConfig(reward="v2"))
    env.phase = 2 * math.pi - 0.001
    env.had_contact[:] = 1
    state = torch.tensor(env.state())[None]
    model = Dynamics(
        StateLayout(), DifferentiableFingertips(env.model, env.tip_sites), (32, 32),
        reward_version="v2"
    )
    predicted = model(state, torch.zeros(1, 20))
    layout = StateLayout()
    expected_loaded = ((predicted[..., layout.contact] >= 0.5)
                       & (predicted[..., layout.tip_force] >= 0.15)).float()
    torch.testing.assert_close(predicted[..., layout.had_contact], expected_loaded)
    _, _, _, _, _, info = env.step(np.zeros(20))
    np.testing.assert_array_equal(env.had_contact, info["tip_forces_n"] >= 0.15)


def test_paper_lift_force_gate_and_acceleration_scale():
    env = WujiEnv(EnvConfig(reward="v2"))
    layout = StateLayout()
    state = torch.tensor(env.state())[None]
    following = state.clone()
    following[..., layout.contact] = 1
    following[..., layout.tip_force] = 1
    following[..., layout.tip_force.start + 2] = 0.149
    following[..., layout.had_contact] = 0
    following[..., layout.had_contact.start + 2] = 1
    following[..., layout.lift_ema] = 0
    following[..., layout.lift_ema.start + 4] = 0.02
    following[..., layout.qvel.start + 6] += 2.0
    _, terms = reward(
        state, following, torch.zeros(1, 20), layout,
        torch.tensor(env.nominal_tips, dtype=torch.float32), version="v2",
    )
    assert abs(float(terms["lift"]) - 6.25 * 0.015) < 1e-6
    assert abs(float(terms["joint_acceleration"]) + 0.0025) < 1e-6
    following[..., layout.tip_force.start + 2] = 0.15
    _, terms_loaded = reward(
        state, following, torch.zeros(1, 20), layout,
        torch.tensor(env.nominal_tips, dtype=torch.float32), version="v2",
    )
    assert float(terms_loaded["lift"]) == 0.0


def test_gradient_swap_preserves_delayed_controller_dependence():
    env = WujiEnv(EnvConfig(reward="v2"))
    layout = StateLayout()
    model = Dynamics(
        layout, DifferentiableFingertips(env.model, env.tip_sites), (32, 32),
        reward_version="v2", control_offset=env.control_offset,
    ).eval().requires_grad_(False)
    limits = torch.tensor(env.limits, dtype=torch.float32)
    state = torch.tensor(env.state())[None]
    first_action = torch.zeros(1, 20, requires_grad=True)
    _, physical_first, _, _, _, _ = env.step(first_action.detach().numpy()[0])
    prediction_first = model(state, first_action, limits)
    swapped_first = torch.tensor(physical_first)[None] + prediction_first - prediction_first.detach()
    _, physical_second, _, _, _, _ = env.step(np.zeros(20))
    prediction_second = model(swapped_first, torch.zeros_like(first_action), limits)
    swapped_second = torch.tensor(physical_second)[None] + prediction_second - prediction_second.detach()
    one_step = torch.autograd.grad(
        swapped_first[0, layout.filtered.start], first_action, retain_graph=True
    )[0][0, 0]
    two_step = torch.autograd.grad(swapped_second[0, layout.filtered.start], first_action)[0][0, 0]
    alpha = 1 - math.exp(-2 * math.pi * env.cfg.filter_hz * env.cfg.control_dt)
    assert abs(float(one_step)) < 1e-8
    assert abs(float(two_step) - alpha * env.cfg.action_scale) < 1e-6
    torch.testing.assert_close(swapped_second.detach()[0], torch.tensor(physical_second))


def test_v2_airborne_direction_penalty_does_not_need_prior_contact():
    env = WujiEnv(EnvConfig(reward="v2"))
    layout = StateLayout()
    state = torch.tensor(env.state())[None]
    next_state = state.clone()
    state[..., layout.tip] = 0
    next_state[..., layout.tip] = 0
    next_state[..., layout.tip.start] = -0.01
    next_state[..., layout.contact] = 0
    next_state[..., layout.had_contact] = 0
    _, terms = reward(
        state, next_state, torch.zeros(1, 20), layout,
        torch.tensor(env.nominal_tips, dtype=torch.float32), version="v2"
    )
    assert terms["direction"].item() < -0.1
    assert terms["lift"].item() == 0


def test_lift_requires_support_since_wrap_and_decays_without_motion(monkeypatch):
    env = WujiEnv(EnvConfig(reward="v2", footprint_weight=-60, direction_weight=0))
    tips = env._tip_v()
    load = np.zeros(5)
    speed_step = np.zeros_like(tips)
    speed_step[2, 2] = 0.02
    monkeypatch.setattr(env, "_contact_details", lambda: ((load > 0).astype(float), load, False, False))
    action = np.zeros(20)

    def lift(old_tips):
        return env._reward(action, old_tips)[1]["lift"]

    assert lift(tips - speed_step) == 0
    load[2] = 0.15
    assert lift(tips - speed_step) == 0
    load[2] = 0
    assert lift(tips - speed_step) > 0
    env.phase = 2 * np.pi - 0.001
    assert lift(tips - speed_step) == 0
    assert env.had_contact[2] == 0


def test_imagined_reward_uses_physical_forbidden_contacts_and_progress():
    env = WujiEnv(EnvConfig(progress_weight=1.0))
    layout = StateLayout()
    state = torch.tensor(env.state())[None]
    env.data.qpos[2] = 0.12
    env.data.qvel[0] = -0.05
    mujoco.mj_forward(env.model, env.data)
    next_state = torch.tensor(env.state())[None]
    assert next_state[..., layout.other_contact].item() == 1
    assert next_state[..., layout.palm_contact].item() == 0
    _, physical, _, _ = env._reward(np.zeros(20), env._tip_v())
    _, imagined = reward(
        state, next_state, torch.zeros(1, 20), layout,
        torch.tensor(env.nominal_tips, dtype=torch.float32),
        limits=torch.tensor(env.limits, dtype=torch.float32),
        control_offset=torch.tensor(env.control_offset, dtype=torch.float32),
        progress_weight=1.0,
    )
    for name in ("tracking", "progress", "palm", "other"):
        np.testing.assert_allclose(imagined[name].item(), physical[name], atol=1e-5)
    assert imagined["progress"].item() < 0
    assert imagined["other"].item() == -1

    env.data.qpos[2] = 0.06
    mujoco.mj_forward(env.model, env.data)
    palm_state = torch.tensor(env.state())[None]
    assert palm_state[..., layout.palm_contact].item() == 1
    assert termination_probability(palm_state, layout).item() == 1


def test_forbidden_contact_reward_has_actor_gradient():
    env = WujiEnv()
    layout = StateLayout()
    state = torch.tensor(env.state())[None]
    next_state = state.clone().requires_grad_()
    score, _ = reward(
        state, next_state, torch.zeros(1, 20), layout,
        torch.tensor(env.nominal_tips, dtype=torch.float32),
    )
    gradient = torch.autograd.grad(score.sum(), next_state)[0]
    assert gradient[..., layout.palm_contact].item() < 0
    assert gradient[..., layout.other_contact].item() < 0


def test_replay_migration_preserves_newest_windows_and_excludes_empty_lanes():
    from tensordict import TensorDict

    from wuji_dwm.replay_buffer import FieldSpec, ReplayBuffer

    schema = {name: FieldSpec(dtype=dtype) for name, dtype in (
        ("value", torch.int64), ("terminated", torch.bool), ("truncated", torch.bool)
    )}
    old = ReplayBuffer(schema, buffer_size=4, num_envs=2)
    for i in range(6):
        old.insert(TensorDict(dict(value=torch.tensor([i, 10 + i]),
                                   terminated=torch.zeros(2, dtype=torch.bool),
                                   truncated=torch.zeros(2, dtype=torch.bool)), batch_size=[2]))
    new = ReplayBuffer(schema, buffer_size=3, num_envs=4)
    new.restore(old._storage, old.num_transitions, old._step, migrate=True)
    assert new._storage["value"][:2].tolist() == [[3, 4, 5], [13, 14, 15]]
    first = new.sample(3, 32)["value"]
    assert (first[:, 0] > 0).all()
    assert (first[:, 1:] - first[:, :-1] == 1).all()
    new.insert(TensorDict(dict(value=torch.tensor([6, 16, 20, 30]),
                               terminated=torch.zeros(4, dtype=torch.bool),
                               truncated=torch.zeros(4, dtype=torch.bool)), batch_size=[4]))
    window, padded = new.sample_causal(3, 256)
    cold = window["value"][:, -1] >= 20
    assert cold.any()
    assert padded[cold].all(dim=0).tolist() == [True, True, False]


def test_replay_does_not_cross_episode_boundary():
    schema = {
        "state": FieldSpec(1),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
    }
    replay = ReplayBuffer(schema, buffer_size=8, num_envs=1)
    for t in range(6):
        replay.insert(
            TensorDict(
                {
                    "state": torch.tensor([[float(t)]]),
                    "terminated": torch.tensor([t == 2]),
                    "truncated": torch.tensor([False]),
                },
                batch_size=[1],
            )
        )
    for _ in range(20):
        seq = replay.sample(3, 4)["state"].squeeze(-1)
        assert not ((seq[:, 0] <= 2) & (seq[:, -1] >= 3)).any()


def test_contact_stratified_replay_keeps_valid_windows():
    layout = StateLayout()
    schema = {
        "state": FieldSpec(layout.dim),
        "next_state": FieldSpec(layout.dim),
        "action": FieldSpec(20),
        "terminated": FieldSpec(dtype=torch.bool),
        "truncated": FieldSpec(dtype=torch.bool),
    }
    replay = ReplayBuffer(schema, buffer_size=12, num_envs=1)
    contacts = [(1, 1), (1, 0), (0, 0), (0, 1), (1, 1), (1, 1), (1, 1), (1, 0), (0, 0)]
    for t, (before, after) in enumerate(contacts):
        state = torch.zeros(1, layout.dim)
        target = state.clone()
        state[:, 0] = t
        target[:, 0] = t + 1
        state[:, layout.contact.start] = before
        target[:, layout.contact.start] = after
        if t == 4:
            target[:, layout.other_contact] = 1
        replay.insert(TensorDict({
            "state": state, "next_state": target, "action": torch.zeros(1, 20),
            "terminated": torch.tensor([t == 5]), "truncated": torch.tensor([False]),
        }, batch_size=[1]))
    for _ in range(8):
        sample = replay.sample_contact_stratified(2, 40, layout)
        times = sample["state"][..., 0]
        assert not ((times[:, 0] <= 5) & (times[:, 1] >= 6)).any()
        assert not sample["terminated"][:, 0].any()
        assert (sample["state"][..., layout.contact] !=
                sample["next_state"][..., layout.contact]).any()


def test_ppo_uses_same_squashed_action_likelihood_at_collection_and_update():
    from wuji_dwm.learners import PPOTrainer, squashed_log_prob
    from wuji_dwm.models import Actor, Critic

    actor = Actor(7, (8,), squash_limit=0.5)
    trainer = PPOTrainer(actor, Critic(9, (8,)), action_limit=0.5)
    obs = torch.randn(32, 7)
    action, raw, mean, logp = trainer.act(obs)
    torch.testing.assert_close(action, 0.5 * raw.tanh())
    torch.testing.assert_close(
        logp, squashed_log_prob(raw, actor.policy_mean(obs), trainer.log_std, 0.5)
    )
    assert torch.isfinite(
        squashed_log_prob(torch.full_like(raw, 30.0), mean, trainer.log_std, 0.5)
    ).all()
    torch.testing.assert_close(actor(obs), 0.5 * mean.tanh())


def test_ppo_gae_bootstraps_truncation_without_crossing_reset_or_fall():
    from wuji_dwm.learners import physical_gae_targets

    values = torch.tensor([[1.], [10.], [100.]])
    next_values = torch.tensor([[3.], [float("nan")], [12.]])
    rewards = torch.tensor([[2.], [4.], [7.]])
    terminated = torch.tensor([[False], [True], [False]])
    truncated = torch.tensor([[True], [True], [False]])
    result = physical_gae_targets(values, next_values, rewards, terminated, truncated, 0.9, 0.95)
    torch.testing.assert_close(result, torch.tensor([[4.7], [4.0], [17.8]]))
