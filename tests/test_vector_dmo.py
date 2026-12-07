import torch

from wuji_dwm.env import EnvConfig
from wuji_dwm.kinematics import DifferentiableFingertips
from wuji_dwm.learners import BpttTrainer, DmoTrainer, physical_gae_targets
from wuji_dwm.mjlab_env import MjlabVectorEnv
from wuji_dwm.models import Actor, Critic, Dynamics, StateLayout


def test_physical_critic_targets_distinguish_fall_and_time_limit():
    values = torch.zeros(2, 2)
    successor = torch.tensor([[10.0, 10.0], [20.0, 20.0]])
    rewards = torch.ones(2, 2)
    terminated = torch.tensor([[True, False], [False, False]])
    truncated = torch.tensor([[False, True], [False, False]])
    targets = physical_gae_targets(values, successor, rewards, terminated, truncated, gamma=0.5, lam=1)
    assert targets[0, 0] == 1  # fall: no bootstrap and no later reward
    assert targets[0, 1] == 6  # time limit: bootstrap physical successor only


def test_gradient_swap_uses_physical_value_and_model_derivative():
    action = torch.tensor(2.0, requires_grad=True)
    prediction = 3 * action
    physical = torch.tensor(7.0)
    swapped = physical + prediction - prediction.detach()
    assert swapped.item() == 7
    swapped.backward()
    assert action.grad.item() == 3


def test_vector_replay_restoration_and_finite_dmo_update():
    cfg = EnvConfig(reward="v2", progress_weight=1.0)
    env = MjlabVectorEnv(2, cfg, device="cpu")
    obs, state = env._outputs(tensor=True)
    warmstart = env.sim.data.qacc_warmstart.clone()
    steps = env.steps.clone()
    action = torch.zeros(2, 20)
    first = env.step(action, tensor=True)
    env.restore_states(state, obs, warmstart, steps)
    second = env.step(action, tensor=True)
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=1e-6)
    torch.testing.assert_close(first[2], second[2], rtol=0, atol=1e-6)

    L = StateLayout(delay_steps=cfg.delay_steps)
    ref = env.reference
    actor = Actor(env.obs_dim, (32, 16))
    critic = Critic(env.state_dim, (32, 16))
    dynamics = Dynamics(
        L, DifferentiableFingertips(ref.model, ref.tip_sites), (32, 16),
        reward_version="v2", control_offset=ref.control_offset, geometry_features=True,
    )
    bptt = BpttTrainer(
        actor, critic, dynamics, L, torch.tensor(ref.nominal_tips, dtype=torch.float32),
        nominal_height=ref.nominal_height,
        nominal_q=torch.tensor(ref.reference_q, dtype=torch.float32),
        control_offset=torch.tensor(ref.control_offset, dtype=torch.float32),
        version="v2", progress_weight=1.0,
        effort_gain=torch.tensor(ref.base_gain, dtype=torch.float32),
        effort_limit=torch.tensor(ref.model.actuator_forcerange.copy(), dtype=torch.float32),
        horizon=2,
    )
    trainer = DmoTrainer(bptt, cfg, batch_size=2, backend="mjlab_warp", sim_device="cpu")
    result = trainer.update(state, obs, torch.tensor(ref.limits, dtype=torch.float32),
                            warmstart=warmstart, steps=steps)
    assert result["physical_gradient_transitions"] == 4
    assert result["actor_grad_norm"] > 0
    assert torch.isfinite(torch.tensor([result["actor_loss"], result["critic_loss"]])).all()
