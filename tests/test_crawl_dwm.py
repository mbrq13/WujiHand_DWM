import numpy as np
import pytest
import torch
import yaml

from wuji_dwm.crawl_dwm import PRESET, CrawlDynamics, physical_state, run
from wuji_dwm.env import EnvConfig, WujiEnv
from wuji_dwm.runner import load_config


def test_crawl_dwm_interface():
    env = WujiEnv(EnvConfig(**load_config("crawl_base")["env"]), seed=43)
    model = CrawlDynamics(env)
    layout = model.layout
    rng = np.random.default_rng(43)
    for _ in range(9):
        obs, state = torch.tensor(env.observation()), torch.tensor(physical_state(env))
        action = torch.tensor(rng.normal(size=20), dtype=torch.float32)
        expected, _, score, *_ = env.step(action.numpy())
        nxt = torch.tensor(physical_state(env))
        np.testing.assert_allclose(model.observe(obs, nxt), expected, atol=2e-6)
        estimate = model.score(state, nxt, action, torch.Tensor(env.footprint_ref))
        assert estimate.item() == pytest.approx(score, abs=2e-6)
        _, target, fifo, filtered = model._controller_step(state, action, model.limits)
        for actual, field in [
            (target, layout.target),
            (fifo, layout.delay),
            (filtered, layout.filtered),
        ]:
            torch.testing.assert_close(actual, nxt[field])
        vz = model.velocity(nxt[layout.qpos][7:], nxt[layout.qvel][6:])[:, 2]
        ema = state[layout.lift_ema].view(5, 2) * (15 / 16)
        phase = nxt[layout.phase]
        ema += vz[:, None] * torch.cat([phase.cos(), -phase.sin()]) / 16
        torch.testing.assert_close(ema.flatten(), nxt[layout.lift_ema], atol=1e-6, rtol=1e-5)

    action.requires_grad_()
    pred = model(state[None], action[None], model.limits)
    (g,) = torch.autograd.grad(pred[..., layout.qvel].sum(), action)
    assert not g.any()


def test_budget(tmp_path):
    c = yaml.safe_load(PRESET.read_text()) | {
        "controls": 6,
        "block": 6,
        "batch": 2,
        "wm_updates": 1,
        "actor_horizon": 2,
        "audit_horizon": 2,
    }
    result = run(c, output=tmp_path / "new")
    assert result["ledger"] == {
        "physical": 12,
        "substeps": 48,
        "audit": 2,
        "perturb": 4,
        "collect": 6,
        "resets": 1,
        "restores": 4,
    }
    assert result["updates"][0]["actor_grad"] > 0
    with pytest.raises(FileExistsError):
        run(c, output=tmp_path / "new")


def test_support_control_variate():
    from wuji_dwm.support_cv import corrected_mean_gradient, support_projector

    # Exact Gaussian quadrature through degree three, incorrect linear DWM surrogate.
    points = torch.tensor([-(3.0**0.5), 0.0, 3.0**0.5], dtype=torch.float64)
    mass = points.new_tensor([1.0, 4.0, 1.0]) / 6
    eps = torch.cartesian_prod(points, points)
    p = torch.outer(mass, mass).flatten()
    jac = points.new_tensor([[1.0, -1.0], [-1.0, 1.0]])
    proj = support_projector(jac, 0.01)
    torch.testing.assert_close(proj, support_projector(jac.flip(0), 0.01))
    true = points.new_tensor([2.0, -1.0])
    wrong = points.new_tensor([-0.3, 1.0])
    a = eps * 0.2
    for weights in [(0.0, 0.0), (0.7, -0.2), (1.0, 1.0)]:
        g = corrected_mean_gradient(eps, 0.2, a @ true, a @ wrong, wrong, proj, weights)
        torch.testing.assert_close(p @ g, true)
