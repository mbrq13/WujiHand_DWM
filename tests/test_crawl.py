"""Physical and interface contracts specific to the separate crawl PPO."""

import json
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch

from wuji_dwm.crawl import CALIBRATION, URDF
from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.learners import PPOTrainer
from wuji_dwm.models import Actor, Critic
from wuji_dwm.runner import lift_weight_for_steps, load_config


def config(name="crawl_base", **kwargs):
    return EnvConfig(**(load_config(name)["env"] | kwargs))


def test_paired_urdf_and_stance():
    env = WujiEnv(config("crawl_adapt", domain_randomization=False))
    m = env.model
    robot = ET.parse(URDF)
    fixed = {j.find("parent").get("link"): j for j in robot.findall("joint[@type='fixed']")}

    def properties(link, offset=0):
        inertia = link.find("inertial")
        tensor = inertia.find("inertia")
        mass = float(inertia.find("mass").get("value"))
        center = offset + np.fromstring(inertia.find("origin").get("xyz"), sep=" ")
        matrix = np.array(
            [[float(tensor.get("i" + "".join(sorted([i, j])))) for j in "xyz"] for i in "xyz"]
        )
        return mass, center, matrix

    for body_id in range(1, m.nbody - 1):
        body = m.body(body_id)
        parts = [properties(robot.find(f"link[@name='{body.name}']"))]
        if body.name in fixed:
            joint = fixed[body.name]
            child = joint.find("child").get("link")
            offset = np.fromstring(joint.find("origin").get("xyz"), sep=" ")
            np.testing.assert_allclose(offset, m.site(child.removesuffix("_link")).pos)
            parts.append(properties(robot.find(f"link[@name='{child}']"), offset))
        mass = sum(a for a, _, _ in parts)
        np.testing.assert_allclose(body.mass, mass, atol=1e-8)
        center = sum(a * b for a, b, _ in parts) / mass
        np.testing.assert_allclose(body.ipos, center, atol=1e-7)
        expected = np.zeros((3, 3))
        for weight, position, tensor in parts:
            delta = position - center
            expected += tensor + weight * (np.eye(3) * (delta @ delta) - np.outer(delta, delta))
        r = np.empty(9)
        mujoco.mju_quat2Mat(r, body.iquat)
        actual = r.reshape(3, 3) @ np.diag(body.inertia) @ r.reshape(3, 3).T
        np.testing.assert_allclose(actual, expected, atol=2e-9)
    assert m.body_mass.sum() == pytest.approx(0.65)
    stance = json.loads(CALIBRATION.read_text())
    assert stance["support_margin_m"] > 0.03
    assert min(stance["settled_tip_normal_forces_n"]) > 0.15
    np.testing.assert_allclose(env._tip_v(), env.nominal_tips, atol=1e-8)
    assert np.linalg.norm(env._control_quat()[1:3]) < 1e-10
    for _ in range(200):
        env.step(np.zeros(20))
    _, forces, palm, other = env._contact_details()
    assert min(forces) > 0.15 and not palm and not other
    assert forces.sum() == pytest.approx(0.65 * 9.81, abs=0.002)


def test_controller_and_history():
    env = WujiEnv(config(domain_randomization=False))
    q = env.target.copy()
    obs, state, _, _, _, info = env.step(np.full(20, 5.0))
    assert obs.shape == (392,)
    np.testing.assert_allclose(
        obs,
        np.concatenate([x.ravel() for x in np.split(env.history, [20, 23, 26, 46], axis=1)]),
        atol=1e-7,
    )
    np.testing.assert_allclose(state[-392:], obs)
    np.testing.assert_allclose(state[-412:-392], env.data.qfrc_actuator[6:], atol=1e-7)
    np.testing.assert_allclose(env.previous_action, 3.0)
    np.testing.assert_allclose(env.filtered, q)
    assert env.target[10] - q[10] == pytest.approx(0.06 * np.tanh(3))
    assert info["components"]["footprint"] == 0.0
    ref = env.footprint_ref.copy()
    env.step(np.zeros(20))
    assert env.filtered[10] - q[10] == pytest.approx(
        0.06 * np.tanh(3) * (1 - np.exp(-2 * np.pi * 0.06))
    )
    env.set_command([0, 0.16, -0.2])
    assert not env.phase and not env.lift_ema.any() and not env.had_contact.any()
    env.reset()
    np.testing.assert_equal(env.footprint_ref, ref)


def test_latent_gaussian():
    actor = Actor(hidden=(8,), clip_limit=3.0)
    trainer = PPOTrainer(actor, Critic(430, (8,)), clipped_normal=True, action_limit=3.0)
    with torch.no_grad():
        actor.net[-1].bias.fill_(4.0)
    obs = torch.zeros(4, 392)
    action, raw, mean, logp = trainer.act(obs)
    torch.testing.assert_close(action, raw.clamp(-3, 3))
    torch.testing.assert_close(actor(obs), mean.clamp(-3, 3))
    torch.testing.assert_close(
        logp, torch.distributions.Normal(mean, trainer.log_std.exp()).log_prob(raw).sum(-1)
    )


def test_domain_and_snapshot():
    env = WujiEnv(
        config(
            "crawl_adapt",
            friction_range=(0.3, 0.3),
            gain_range=(0.78, 0.78),
            palm_mass_range=(1.1, 1.1),
            palm_com_radius_m=0.002,
            gyro_bias_radius=0.01,
        )
    )
    np.testing.assert_allclose(env.data.contact.friction[:, 0], 0.3)
    np.testing.assert_allclose(env.model.actuator_gainprm[:, 0], env.base_gain * 0.78)
    assert env.model.body_mass[1] == pytest.approx(0.2179 * 1.1)
    assert env.model.jnt_actfrcrange[1, 1] == pytest.approx(0.6 * env.params[0])
    assert np.all(abs(env.params[1:4]) <= [0.01, 0.01, 0.015])
    snap = env.snapshot()
    before = env.step(np.ones(20))
    env.reset()
    env.restore(snap)
    after = env.step(np.ones(20))
    np.testing.assert_allclose(before[1], after[1], atol=1e-6)
    assert before[2] == pytest.approx(after[2])


def test_curriculum_and_ablations():
    cfg = load_config("crawl_base")
    assert cfg["num_envs"] == 4096 and cfg["env"]["task"] == "omni"
    assert "ppo_initialize" not in cfg and cfg["ppo_lr"] == 0.001
    for step, weight in [(18000, 6.25), (36000, 6.25 / np.sqrt(10)), (54000, 0.625)]:
        assert lift_weight_for_steps(cfg, step * 4096, 4096) == pytest.approx(weight)
    for key, field, value in [
        ("d0", "direction_weight", 0),
        ("f60", "footprint_weight", -60),
        ("f99", "footprint_weight", -99),
    ]:
        assert load_config("crawl_" + key) == cfg | {"env": cfg["env"] | {field: value}}
    assert lift_weight_for_steps(load_config("crawl_l2"), 54000, 1) == 1.25


@pytest.mark.parametrize("name", ["crawl_base", "crawl_adapt"])
def test_warp_parity(name):
    pytest.importorskip("mjlab")
    from wuji_dwm.mjlab_env import MjlabVectorEnv

    cfg = config(name, device_reset_rng=False, friction_range=(0.42, 0.42))
    cpu = WujiEnv(cfg)
    warp = MjlabVectorEnv(1, cfg, device="cpu")
    np.testing.assert_allclose(cpu.params, warp.params[0].numpy(), atol=1e-6)
    for action in np.random.default_rng(5).normal(0, 0.12, (5, 20)):
        obs, state, reward, _, _, info = cpu.step(action)
        wo, ws, wr, _, _, terms = warp.step(torch.tensor(action[None]), tensor=True)
        np.testing.assert_allclose(wo[0], obs, atol=2e-4)
        np.testing.assert_allclose(ws[0], state, atol=2e-3)
        assert wr.item() == pytest.approx(reward, abs=1e-5)
        for k, v in info["components"].items():
            assert terms[k].item() == pytest.approx(v, abs=2e-4), k
    snap = warp.snapshot()
    warp.set_command([0, 0, 0])
    assert not warp.phase.any() and not warp.lift_ema.any() and not warp.had_contact.any()
    warp.reset()
    warp.restore(snap)
    np.testing.assert_allclose(warp.footprint_ref[0], cpu.footprint_ref, atol=1e-6)


def test_ramp_response_and_delay():
    env = WujiEnv(config("crawl_adapt", domain_randomization=False))
    env.model.opt.gravity[:] = 0
    env.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    for i, expected in ((9, 2.839), (10, 2.860), (11, 2.877)):
        env.reset()
        if i == 9:
            env.data.qpos[7 + i] = env.filtered[i] = env.delay[:, i] = env.target[i] = -0.35
        positions = []
        for _ in range(12):
            env.step(np.eye(20)[i] * 3)
            positions.append(env.data.qpos[7 + i])
        assert (positions[11] - positions[4]) / 0.14 == pytest.approx(expected, abs=0.01)


def test_lift_rotating_reference_gate_and_reward_units(monkeypatch):
    env = WujiEnv(config(domain_randomization=False))
    env.set_command([0.16, 0, 0])
    env.had_contact.fill(1.0)
    env.lift_ema[:, 0] = 0.01 / (1 - 0.02 / 0.32)
    # No rigid-body rotation or translation may enter relative tip velocity.
    env.data.qvel[:6] = [1.0, -0.2, 0.1, 3.0, 1.0, 2.0]
    mujoco.mj_forward(env.model, env.data)
    force = np.array([0.149, 0.15, 0.16, 0.15, 0.15])
    monkeypatch.setattr(env, "_contact_details", lambda: (np.ones(5), force, False, True))
    value, terms, *_ = env._reward(np.zeros(20), env._tip_v())
    assert terms["lift"] == pytest.approx(6.25 * 0.015 * 0.5)
    assert terms["direction"] == pytest.approx(0.0)
    assert terms["other"] == -1 and not env._fallen(False)
    assert env.phase == pytest.approx(0.02 * 2 * np.pi * 3.5)
    assert value == pytest.approx(0.02 * sum(terms.values()))
    env.phase = 2 * np.pi - 0.01
    _, terms, *_ = env._reward(np.zeros(20), env._tip_v())
    assert terms["lift"] == 0 and not env.had_contact[0]


def test_adaptation_requires_completed_matching_base(tmp_path):
    from wuji_dwm.crawl import continue_base
    from wuji_dwm.runner import artifact_hashes

    base = load_config("crawl_base")
    adapt = load_config("crawl_adapt") | {"crawl_checkpoint": str(tmp_path / "base.pt")}
    actor = Actor(hidden=(8,), clip_limit=3.0)
    critic = Critic(430, (8,))
    ppo = PPOTrainer(actor, critic, clipped_normal=True, action_limit=3.0)
    payload = {
        "config": base,
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "ppo_optimizer": ppo.optimizer.state_dict(),
        "ppo_log_std": ppo.log_std.detach(),
        "seed": 43,
        "actor_updates": 8000,
        "artifact_hashes": artifact_hashes(base),
    }
    torch.save(payload, adapt["crawl_checkpoint"])
    with torch.no_grad():
        ppo.log_std.zero_()
    continue_base(adapt, 43, actor, critic, ppo, artifact_hashes(adapt))
    assert torch.allclose(ppo.log_std, torch.full((20,), -0.7))
    torch.save(payload | {"actor_updates": 7999}, adapt["crawl_checkpoint"])
    with pytest.raises(ValueError):
        continue_base(adapt, 43, actor, critic, ppo, artifact_hashes(adapt))


def test_elu_actor_critic_and_export(tmp_path):
    from wuji_dwm.cli import load_actor, load_exported

    actor = Actor(392, (512, 256, 128), clip_limit=3.0, elu=True)
    critic = Critic(430, elu=True)
    for model in (actor, critic):
        assert sum(isinstance(m, torch.nn.ELU) for m in model.net) == 3
        assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.net)
    cfg = load_config("crawl_base")
    torch.save({"config": cfg, "actor": actor.state_dict()}, tmp_path / "checkpoint.pt")
    restored, _ = load_actor(tmp_path)
    torch.save(
        {
            "config": cfg["env"],
            "actor": restored.state_dict(),
            "actor_hidden": cfg["actor_hidden"],
            "clip_limit": restored.clip_limit,
            "elu": restored.elu,
        },
        tmp_path / "actor.pt",
    )
    exported, _ = load_exported(tmp_path / "actor.pt")
    obs = torch.randn(3, 392)
    torch.testing.assert_close(actor(obs), exported(obs))


def test_crawl_loaded_boundary_and_yaw_ablation():
    from wuji_dwm.locomotion_quality import loaded_contact

    row = {"geometric": np.ones(3, bool), "normal_n": np.array([0.149, 0.15, 0.151])}
    np.testing.assert_equal(loaded_contact(row, True), [False, True, True])
    np.testing.assert_equal(loaded_contact(row, False), [False, False, True])
    cfg = load_config("crawl_base")
    assert load_config("crawl_y0") == cfg | {"env": cfg["env"] | {"yaw_weight": 0}}


def test_poll_pending_vs_expired(monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock

    modal = pytest.importorskip("modal")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cloud"))
    from modal_app import poll_audit

    call = Mock()
    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda _: call)
    call.get.side_effect = [TimeoutError(), modal.exception.TimeoutError(),
                            modal.exception.FunctionTimeoutError(), {"passed": True}]
    assert poll_audit("id", crawl=True) is None
    assert poll_audit("id", crawl=True) is None
    assert poll_audit("id", crawl=True) == {"error": "FunctionTimeoutError"}
    assert poll_audit("id", crawl=True) == {"passed": True}
    call.get.assert_called_with(timeout=0)


def test_deployed_kl_includes_normalization_change():
    actor = Actor(4, (8,), clip_limit=3.0, elu=True)
    trainer = PPOTrainer(actor, Critic(6, (8,)), clipped_normal=True, action_limit=3.0, lr=0)
    obs = torch.full((2, 4, 4), 3.0)
    _, raw, mean, logp = trainer.act(obs)
    done = torch.zeros(2, 4, dtype=torch.bool)
    batch = dict(obs=obs, raw=raw, mean=mean, logp=logp, state=torch.ones(2, 4, 6),
                 reward=done.float(), successor=done.float(), terminated=done, truncated=done)
    stats = trainer.update(batch, epochs=1, minibatches=1)
    assert stats["ppo_kl"] == pytest.approx(0, abs=1e-8)
    assert stats["ppo_norm_kl"] > 0
    assert stats["ppo_kl_after_norm"] == pytest.approx(stats["ppo_norm_kl"])


def test_crawl_relative_velocity_against_site_jacobians():
    env = WujiEnv(config(domain_randomization=False))
    env.set_command([0.08, -0.06, 0.3])
    # Make every tip airborne and exercise the angular transport term.
    env.data.qpos[2] += 0.3
    env.data.qvel[:] = np.random.default_rng(71).normal(size=env.model.nv)
    mujoco.mj_forward(env.model, env.data)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, env._control_quat())
    jac = np.empty((3, env.model.nv))
    velocity = []
    for site in env.tip_sites:
        mujoco.mj_jacSite(env.model, env.data, jac, None, site)
        velocity.append(rotation.reshape(3, 3).T @ (jac[:, 6:] @ env.data.qvel[6:]))
    _, terms, *_ = env._reward(np.zeros(20), env._tip_v())
    velocity = np.stack(velocity)
    np.testing.assert_allclose(np.linalg.norm(env.lift_ema, axis=1), abs(velocity[:, 2]) / 16)
    reverse = np.maximum(0, -(velocity[:, :2] @ [0.8, -0.6]))
    assert terms["direction"] == pytest.approx(-0.5 * reverse.sum())
    assert terms["lift"] == 0
