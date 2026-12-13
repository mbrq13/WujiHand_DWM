from wuji_dwm.campaign import campaign_path, run_segment
from wuji_dwm.experience import atomic_json


def test_segment_stop_and_resume_preserve_budget_and_checkpoint(tmp_path):
    epoch = "a" * 32
    directory = tmp_path / campaign_path("example")
    directory.mkdir(parents=True)
    request = dict(epoch=epoch, duration_seconds=5, segment_seconds=2, checkpoint_seconds=1,
                   config="h100_campaign", seed=43)
    atomic_json(directory / "request.json", request)

    class Volume:
        def commit(self):
            pass

        def reload(self):
            pass

    resumed = []
    dispatched = []

    def train(config, seed, *, resume, result_root, training_deadline, **_):
        resumed.append(resume)
        run = result_root / "run"
        run.mkdir(exist_ok=True)
        (run / "checkpoint.pt").touch()
        payload = dict(training_seconds=training_deadline, reason="segment_budget")
        atomic_json(run / "checkpoint_meta.json", payload)
        atomic_json(run / "segment.json", payload)

    def enqueue(name, request_epoch, ordinal):
        dispatched.append((name, request_epoch, ordinal))
        return f"next-{ordinal}"

    def segment(request_epoch, ordinal):
        return run_segment(tmp_path, "example", request_epoch, ordinal, "call", Volume(), train, enqueue)

    assert segment(epoch, 0)["training_seconds"] == 2
    assert segment(epoch, 0)["next_call_id"] == "next-1"
    assert dispatched == [("example", epoch, 1)]
    atomic_json(directory / f"stop-{epoch}.json", {})
    assert segment(epoch, 1)["state"] == "stopped"
    fresh_epoch = "b" * 32
    atomic_json(directory / "request.json", request | dict(epoch=fresh_epoch, duration_seconds=1))
    finished = segment(fresh_epoch, 0)
    assert finished["state"] == "completed"
    assert finished["training_seconds"] == 3
    assert resumed == [None, "run"]


def test_frozen_ppo_and_dwm_requests_are_routed_to_independent_runs(tmp_path):
    import pytest

    from wuji_dwm.campaign import campaign_worker, settings_digest, validate_request

    class Volume:
        def commit(self):
            pass

        def reload(self):
            pass

    calls = []
    epoch = "9" * 32

    def train(config, seed, *, result_root, training_deadline, **kwargs):
        calls.append((config["method"], result_root))
        run = result_root / "run"
        run.mkdir(exist_ok=True)
        (run / "checkpoint.pt").touch()
        data = dict(training_seconds=training_deadline, reason="segment_budget")
        atomic_json(run / "checkpoint_meta.json", data)
        atomic_json(run / "segment.json", data)

    for method in ("ppo", "dwm"):
        config = {"method": method, "num_envs": 4096}
        request = dict(epoch=epoch, method=method, config=f"h100_{method}", settings=config,
                       settings_sha256=settings_digest(config), seed=43, duration_seconds=1,
                       segment_seconds=1, checkpoint_seconds=1)
        assert campaign_worker(request) == f"train_{method}"
        with pytest.raises(ValueError, match="digest"):
            validate_request(request | {"settings": config | {"num_envs": 8192}})
        path = tmp_path / campaign_path(method)
        path.mkdir(parents=True)
        atomic_json(path / "request.json", request)
    for method in ("ppo", "dwm"):
        result = run_segment(tmp_path, method, epoch, 0, method, Volume(), train,
                             lambda *_: pytest.fail("terminal request enqueued another segment"))
        assert result["state"] == "completed"
        assert result["method"] == method
    assert calls == [(method, tmp_path / campaign_path(method)) for method in ("ppo", "dwm")]
