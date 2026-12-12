import json

import numpy as np
import pytest
import torch

from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.experience import HistoricalReplay, verify_experience
from wuji_dwm.exploration import MotorExplorer, warmup_transitions
from wuji_dwm.kinematics import DifferentiableCollisionGeometry, DifferentiableFingertips
from wuji_dwm.models import Dynamics, StateLayout
from wuji_dwm.physical import cpu_diagnostics
from wuji_dwm.research import collect_motor, verify_restoration
from wuji_dwm.runner import physical_selection_score


def test_warmup_preserves_time_when_scaling_environments():
    cfg = {"warmup_steps": 32768, "warmup_seconds_per_env": 20, "wm_horizon": 8}
    for n in (2048, 4096, 8192, 16384):
        transitions = warmup_transitions(cfg, n, 0.02)
        assert transitions >= cfg["warmup_steps"]
        assert transitions / n * 0.02 >= 20


def test_motor_signals_identify_joints_without_bypassing_controller():
    env = WujiEnv(EnvConfig(delay_steps=1))
    layout = StateLayout(delay_steps=1)
    s = torch.tensor(env.state())[None].repeat(100, 1)
    explorer = MotorExplorer(100, env.cfg, env.nominal_q, env.limits, seed=81)
    action = explorer.actions(s, layout, warmup=True)
    assert torch.equal(action, torch.zeros_like(action))
    # Capture/reload stochastic exploration, including correlated memory.
    snapshot = explorer.state_dict()
    first = explorer.actions(s, layout, warmup=True)
    explorer.load_state_dict(snapshot)
    second = explorer.actions(s, layout, warmup=True)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.all(first.abs() <= env.cfg.action_limit)
    assert not first[~explorer.mask].any()
    assert explorer.mask[:, :4].any() and explorer.mask[:, 16:].any()
    assert torch.all(explorer.mask[explorer.mode == 0].sum(-1) == 1)
    assert torch.all(explorer.mask[explorer.mode == 1].sum(-1) == 4)
    assert torch.all(explorer.mask[explorer.mode == 2].sum(-1) == 8)
    assert torch.all(explorer.mask[explorer.mode == 3].sum(-1) == 12)


def test_delayed_action_has_no_immediate_physical_velocity_effect():
    env = WujiEnv(EnvConfig(delay_steps=2))
    layout = StateLayout(delay_steps=2)
    model = Dynamics(layout, DifferentiableFingertips(env.model, env.tip_sites), (32,))
    state = torch.tensor(env.state())[None]
    action = torch.full((1, 20), 0.1, requires_grad=True)
    predicted = model(state, action, torch.tensor(env.limits, dtype=torch.float32))
    gradient = torch.autograd.grad(predicted[:, layout.qvel].sum(), action)[0]
    assert torch.equal(gradient, torch.zeros_like(gradient))
    snapshot = env.snapshot()
    _, plus, *_ = env.step(np.full(20, 0.2))
    env.restore(snapshot)
    _, minus, *_ = env.step(np.full(20, -0.2))
    np.testing.assert_array_equal(plus[layout.qvel], minus[layout.qvel])
    # Action persists in the target and delay state for later causal influence.
    assert not np.array_equal(plus[layout.target], minus[layout.target])


def test_collision_queries_match_transformed_physical_meshes():
    env = WujiEnv()
    fk = DifferentiableFingertips(env.model, env.tip_sites)
    geometry = DifferentiableCollisionGeometry(env.model, fk)
    q = torch.tensor(env.data.qpos[None], requires_grad=True)
    gap, normals = geometry(q[:, 7:], q[:, :3], q[:, 3:7])
    for index, geom in enumerate(geometry.geom_ids):
        mesh = env.model.geom_dataid[geom]
        start, count = env.model.mesh_vertadr[mesh], env.model.mesh_vertnum[mesh]
        world = (
            env.model.mesh_vert[start : start + count] @ env.data.geom_xmat[geom].reshape(3, 3).T
            + env.data.geom_xpos[geom]
        )
        assert abs(gap[0, index].item() - world[:, 2].min()) < 1e-7
    gradient = torch.autograd.grad(gap.sum(), q)[0]
    assert gradient[0, 2] == len(geometry.geom_ids)
    assert (normals[..., 2] == 1).all()


def test_batched_fingertips_preserve_values_and_gradients():
    env = WujiEnv()
    fk = DifferentiableFingertips(env.model, env.tip_sites).double()
    initial = torch.tensor(env.data.qpos, dtype=torch.float64)
    random = torch.Generator().manual_seed(6)
    joints = (initial[7:] + 0.1 * torch.randn(2, 3, 20, generator=random)).requires_grad_()
    position = initial[:3].expand(2, 3, 3).clone().requires_grad_()
    rotation = initial[3:7].expand(2, 3, 4).clone().requires_grad_()
    outputs = []
    for batched in (False, True):
        fk.batched_tips = batched
        tips = fk(joints)
        gaps = fk.ground_gaps(joints, position, rotation)
        objective = tips.square().sum() + gaps.square().sum()
        outputs.append((tips, gaps, *torch.autograd.grad(objective, (joints, position, rotation))))
    for actual, reference in zip(*outputs):
        torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-10)


def test_persistent_experience_restores_failures_and_never_crosses_splits(tmp_path):
    cfg = dict(
        num_envs=16,
        env=dict(reward="v2", episode_seconds=0.08),
        motor_steps_per_env=12,
        experience_chunk_steps=4,
    )
    report = collect_motor(cfg, tmp_path, seed=11000)
    assert report["transitions"] == 16 * 12
    assert verify_restoration(tmp_path, 8)["passed"]
    replay = HistoricalReplay(tmp_path, 3, split=0)
    sample = replay.sample(128)
    # Within windows controller state is continuous, and resets are excluded.
    torch.testing.assert_close(
        sample["next_state"][:, :-1], sample["state"][:, 1:], rtol=0, atol=1e-6
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    # All roots are assigned once, including trajectories spanning block boundaries.
    assert verify_experience(tmp_path)["root_seed_groups"] == 16
    block = tmp_path / manifest["blocks"][0]["file"]
    original = block.read_bytes()
    block.write_bytes(original[:-8] + b"corrupt!")
    with pytest.raises(ValueError, match="integrity"):
        verify_experience(tmp_path)


def test_valid_policy_selection_dominates_invalid_distance():
    valid = dict(
        fell=False, forbidden_contact_steps=0, completed_episode=True, forward_distance=0.0
    )
    invalid = dict(
        fell=False, forbidden_contact_steps=1, completed_episode=True, forward_distance=100.0
    )
    assert physical_selection_score([valid]) > physical_selection_score([invalid])


def test_collector_recovers_after_manifest_advances_past_checkpoint(tmp_path):
    import shutil

    cfg = dict(
        num_envs=4,
        env=dict(reward="v2"),
        motor_steps_per_env=16,
        experience_chunk_steps=4,
        experience_checkpoint_steps=8,
    )
    saved = tmp_path / "step8.pt"

    def remember_checkpoint():
        checkpoint = torch.load(tmp_path / "collector.pt", weights_only=False)
        if checkpoint["step"] == 8:
            shutil.copyfile(tmp_path / "collector.pt", saved)

    collect_motor(cfg, tmp_path, seed=19000, checkpoint_callback=remember_checkpoint)
    original = json.loads((tmp_path / "manifest.json").read_text())
    shutil.copyfile(saved, tmp_path / "collector.pt")
    collect_motor(cfg, tmp_path, seed=19000)
    restored = json.loads((tmp_path / "manifest.json").read_text())
    assert restored["transitions"] == original["transitions"] == 64
    assert list((tmp_path / "uncommitted").rglob("block-*.npz"))
    assert verify_restoration(tmp_path, 8)["passed"]


def test_stance_load_and_contact_decoder_match_cpu_warp():
    from wuji_dwm.mjlab_env import MjlabVectorEnv
    from wuji_dwm.physical import warp_diagnostics

    cfg = EnvConfig(reward="v2")
    env = WujiEnv(cfg)
    vector = MjlabVectorEnv(2, cfg, device="cpu")
    for _ in range(3):
        env.step(np.zeros(20))
        vector.step(torch.zeros(2, 20), tensor=True)
    cpu = cpu_diagnostics(env)
    warp = warp_diagnostics(vector)
    for key in cpu:
        np.testing.assert_allclose(warp[key][0].numpy(), cpu[key], atol=2e-4, rtol=1e-3)
    mass = env.model.body_mass.sum()
    assert abs(cpu["geom_normal_force"].sum() - mass * 9.81) < 0.01


def test_unused_warp_contact_slots_cannot_create_force_or_contact_labels():
    from wuji_dwm.mjlab_env import MjlabVectorEnv
    from wuji_dwm.physical import warp_diagnostics

    env = MjlabVectorEnv(2, EnvConfig(reward="v2"), device="cpu")
    for _ in range(3):
        env.step(torch.zeros(2, 20), tensor=True)
    before = env._contact_details()
    diagnostic = warp_diagnostics(env)
    contact = env.sim.data.contact
    end = int(env.sim.data.nacon[0])
    for name in ("geom", "worldid", "dim", "dist", "efc_address", "frame", "friction", "pos"):
        field = getattr(contact, name)
        field[end] = field[0]
    for a, b in zip(before, env._contact_details()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    after = warp_diagnostics(env)
    for key in diagnostic:
        torch.testing.assert_close(diagnostic[key], after[key], rtol=0, atol=0)


def test_nondefault_controller_and_recovery_reward_match_physical_cpu():
    from wuji_dwm.reward import reward

    cfg = EnvConfig(
        task="recovery",
        reward="v2",
        control_dt=0.04,
        physics_dt=0.005,
        delay_steps=3,
        action_limit=0.4,
        filter_hz=4.2,
    )
    env = WujiEnv(cfg)
    layout = StateLayout(delay_steps=3)
    model = Dynamics(
        layout,
        DifferentiableFingertips(env.model, env.tip_sites),
        (32,),
        dt=cfg.control_dt,
        action_limit=cfg.action_limit,
        filter_hz=cfg.filter_hz,
    )
    limits = torch.tensor(env.limits, dtype=torch.float32)
    for t in range(6):
        action = np.full(20, 0.8 if t % 2 else -0.8, dtype=np.float32)
        state = torch.tensor(env.state())[None]
        predicted = model(state, torch.tensor(action)[None], limits)
        _, following, physical_reward, *_ = env.step(action)
        target = torch.tensor(following)[None]
        for field in (layout.target, layout.filtered, layout.delay, layout.previous_action):
            torch.testing.assert_close(predicted[:, field], target[:, field], rtol=0, atol=2e-7)
        differentiable_reward, _ = reward(
            state,
            target,
            torch.tensor(action)[None],
            layout,
            torch.tensor(env.nominal_tips, dtype=torch.float32),
            task=cfg.task,
            version=cfg.reward,
            limits=limits,
            nominal_height=env.nominal_height,
            control_offset=torch.tensor(env.control_offset, dtype=torch.float32),
            effort_gain=torch.tensor(env.base_gain, dtype=torch.float32),
            effort_limit=torch.tensor(env.model.actuator_forcerange.copy(), dtype=torch.float32),
            dt=cfg.control_dt,
            action_limit=cfg.action_limit,
        )
        assert abs(differentiable_reward.item() - physical_reward) < 1e-7
