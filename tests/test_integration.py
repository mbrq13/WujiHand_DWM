import json
from pathlib import Path

import pytest
import yaml
import torch

from wuji_dwm.cli import load_actor, load_exported
from wuji_dwm.runner import load_config, train


def test_short_online_dwm_and_resume(tmp_path):
    c = yaml.safe_load(open("configs/experiments/smoke.yaml"))
    c["max_physical_steps"] = 16
    c["evaluation_interval"] = 100
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(c))
    run = train(str(p), seed=7, result_root=tmp_path)
    ck = torch.load(run / "checkpoint.pt", weights_only=False)
    assert ck["physical_steps"] == 16
    assert ck["imagined_steps"] > 0
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert metrics[-1]["physical_steps"] == 16
    assert metrics[-1]["evaluation_physical_steps"] > 0
    assert "fingertip_contacts_mean" in metrics[-1]
    assert "tracking" in metrics[-1]["reward_components_mean"]
    c["max_physical_steps"] = 24
    # Resuming with a changed budget requires an identical config snapshot.
    # Continue the same run after changing only the saved and supplied cap.
    c["max_physical_steps"] = 16
    p.write_text(yaml.safe_dump(c))
    assert train(str(p), seed=7, resume=run.name, result_root=tmp_path) == run
    actor, cfg = load_actor(run)
    exported = tmp_path / "actor.pt"
    torch.save(
        {"actor": actor.state_dict(), "config": cfg["env"], "actor_hidden": cfg["actor_hidden"]},
        exported,
    )
    restored, _ = load_exported(exported)
    sample_obs = torch.randn(3, 392)
    assert torch.allclose(actor(sample_obs), restored(sample_obs))


def test_short_ppo(tmp_path):
    c = yaml.safe_load(open("configs/experiments/smoke.yaml"))
    c.update(method="ppo", warmup_steps=0, max_physical_steps=8, evaluation_interval=100)
    p = tmp_path / "ppo.yaml"
    p.write_text(yaml.safe_dump(c))
    run = train(str(p), seed=8, result_root=tmp_path)
    assert (run / "checkpoint.pt").exists()
    assert "ppo_loss" in (run / "metrics.jsonl").read_text()


def test_resume_extends_only_operational_budgets(tmp_path):
    from wuji_dwm.runner import resume_config_compatible
    c = yaml.safe_load(open("configs/experiments/smoke.yaml"))
    c.update(max_physical_steps=8, evaluation_interval=100)
    path = tmp_path / "extend.yaml"
    path.write_text(yaml.safe_dump(c))
    run = train(str(path), seed=11, result_root=tmp_path)
    c["max_physical_steps"] = 16
    path.write_text(yaml.safe_dump(c))
    assert train(str(path), seed=11, resume=run.name, result_root=tmp_path) == run
    ck = torch.load(run / "checkpoint.pt", weights_only=False)
    assert ck["physical_steps"] == 16
    assert ck["execution_metadata"]["resume_budget_changes"]["max_physical_steps"] == {
        "previous": 8, "current": 16,
    }
    assert not resume_config_compatible(c, {**c, "num_envs": 3})


def test_absolute_config_path_is_preserved(tmp_path):
    config = tmp_path / "experiment.yaml"
    with pytest.raises(FileNotFoundError) as error:
        load_config(str(config))
    assert Path(error.value.filename) == config
    config.write_text("method: dmo\n")
    assert load_config(str(config)) == {"method": "dmo"}


def test_managed_resume_releases_the_checkpoint_mapping(tmp_path):
    cfg = load_config("smoke")
    cfg.update(max_physical_steps=16, evaluation_interval=100)
    run = train(cfg, seed=11, result_root=tmp_path, run_name="managed", training_deadline=60)
    checkpoint = run / "checkpoint.pt"

    def should_stop():
        maps = Path("/proc/self/maps")
        if maps.exists():
            assert str(checkpoint) not in maps.read_text()
        return True

    train(cfg, seed=11, result_root=tmp_path, resume="managed", training_deadline=60,
          stop_requested=should_stop)
    assert json.loads((run / "segment.json").read_text())["reason"] == "stop_requested"


def test_failed_cpu_audit_journals_actor_rollback_without_serializing_replay(tmp_path):
    cfg = load_config("smoke")
    cfg.update(max_iterations=3, max_physical_steps=1000, evaluation_interval=100,
               cpu_audit_interval=1)
    cfg["env"]["episode_seconds"] = 0.04
    calls = []

    def audit(checkpoint):
        calls.append(checkpoint)
        report = (tmp_path / "managed" / checkpoint).with_suffix(".json")
        report.write_text(json.dumps({"passed": len(calls) == 1,
                                      "score": 0.1 if len(calls) == 1 else -1001.0}))
        return str(len(calls))

    run = train(cfg, seed=11, result_root=tmp_path, run_name="managed",
                training_deadline=60, audit_checkpoint=audit)
    state = json.loads((run / "cpu_audit_state.json").read_text())
    event = state["rollback_history"][0]
    assert event["restore"] == calls[0]
    timings = [json.loads(line) for line in (run / "infrastructure_timings.jsonl").read_text().splitlines()]
    assert not any(row.get("includes_replay") and row["iteration"] == event["iteration"]
                   for row in timings)
