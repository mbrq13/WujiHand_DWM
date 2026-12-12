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
