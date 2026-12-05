import numpy as np
import torch
import mujoco
import math
from tensordict import TensorDict

from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.learners import BpttTrainer, WorldModelTrainer
from wuji_dwm.models import Actor, Critic, Dynamics, StateLayout, actor_frame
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


def test_bptt_gradients_and_frozen_model():
    env, layout, model, actor, critic, state, obs, tip = setup_models()
    a = torch.zeros(1, 20, requires_grad=True)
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
    torch.testing.assert_close(
        predicted[..., layout.had_contact], predicted[..., layout.contact]
    )
    _, _, _, _, _, info = env.step(np.zeros(20))
    np.testing.assert_array_equal(env.had_contact, info["contacts"])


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
