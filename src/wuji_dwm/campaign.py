"""Durable orchestration for the existing Modal training function and volume."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

APP = "wuji-hand-dwm"
VOLUME = "dwm-emb1-evaluation"
MAX_SEGMENT_SECONDS = 6 * 3600
TERMINAL = {"completed", "stopped", "limit_reached"}
WORKERS = {"ppo": "train_ppo", "dwm": "train_dwm", "dmo": "train"}


def campaign_path(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("campaign name must use lowercase letters, digits, hyphens or underscores")
    return f"campaigns/{name}"


def validate_request(request):
    if not re.fullmatch(r"[0-9a-f]{32}", request["epoch"]):
        raise ValueError("invalid campaign epoch")
    for key in ("duration_seconds", "segment_seconds", "checkpoint_seconds"):
        if not math.isfinite(value := float(request[key])) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if request["segment_seconds"] > MAX_SEGMENT_SECONDS:
        raise ValueError("segments may run for up to six hours")
    if "settings" in request:
        settings = request["settings"]
        if settings["method"] not in WORKERS or settings["method"] != request.get("method"):
            raise ValueError("campaign method does not match its frozen configuration")
        if settings_digest(settings) != request.get("settings_sha256"):
            raise ValueError("campaign configuration digest differs")


def settings_digest(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()


def campaign_worker(request):
    return WORKERS[request["method"]] if "method" in request else "train"


def campaign_call_options(request):
    settings = request.get("settings", {})
    if settings.get("method") == "ppo" and (
        settings.get("ppo_locomotion_quality") or settings.get("ppo_initialize")
    ):
        return {"locomotion_protocol": True}
    return {}


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def run_segment(root, name, epoch, ordinal, call_id, volume, run_training, enqueue,
                audit_checkpoint=None, poll_audit=None):
    """Execute one segment and enqueue its successor after committing state.

    Only the existing H100 function writes training state. The epoch and ordinal
    reject stale and duplicate calls. A retry uses the same absolute deadline and
    resumes from the last atomic checkpoint rather than extending the budget.
    """
    from .experience import atomic_json

    directory = Path(root) / campaign_path(name)
    volume.reload()
    request = read_json(directory / "request.json")
    if request is None or request["epoch"] != epoch:
        return {"state": "superseded", "epoch": epoch}
    validate_request(request)
    status_file = directory / "status.json"
    previous = read_json(status_file, {})
    same_epoch = previous.get("epoch") == epoch
    if same_epoch and (previous["state"] in TERMINAL or previous["ordinal"] > ordinal):
        return previous
    if ordinal and (not same_epoch or previous["ordinal"] < ordinal - 1):
        raise ValueError("campaign segment has no committed predecessor")
    stop_file = directory / f"stop-{epoch}.json"
    checkpoint_meta = read_json(directory / "run/checkpoint_meta.json", {})
    base = float(checkpoint_meta.get("training_seconds", previous.get("training_seconds", 0.0)))
    if same_epoch:
        target = float(previous["target_seconds"])
    else:
        target = base + request["duration_seconds"]
    repeated = same_epoch and previous["ordinal"] == ordinal
    resume = (directory / "run" / "checkpoint.pt").is_file()
    deadline = (
        previous["deadline_seconds"] if repeated else min(target, base + request["segment_seconds"])
    )
    state = dict(
        epoch=epoch,
        ordinal=ordinal,
        call_id=call_id,
        state="running",
        target_seconds=target,
        deadline_seconds=deadline,
        training_seconds=base,
        seed=request["seed"],
        config=request["config"],
        method=request.get("method"),
        settings_sha256=request.get("settings_sha256"),
        run=f"{campaign_path(name)}/run",
    )

    def publish(**fields):
        state.update(fields, updated_at=time.time())
        atomic_json(status_file, state)
        volume.commit()
        return state.copy()

    if stop_file.exists():
        return publish(state="stopped", reason="stop_requested")
    if repeated and previous["state"] == "continuing":
        if previous.get("next_call_id"):
            return previous
        state.update(previous)
        successor = enqueue(name, epoch, ordinal + 1)
        return publish(next_call_id=successor)

    publish()
    next_poll = 0.0

    def should_stop():
        nonlocal next_poll
        now = time.monotonic()
        if now >= next_poll:
            volume.reload()
            next_poll = now + 10
        return stop_file.exists()

    run_training(
        request.get("settings", request["config"]),
        request["seed"],
        resume="run" if resume else None,
        result_root=directory,
        run_name="run",
        checkpoint_callback=volume.commit,
        backend_override="mjlab_warp",
        stop_requested=should_stop,
        training_deadline=deadline,
        checkpoint_seconds=request["checkpoint_seconds"],
        audit_checkpoint=(lambda checkpoint: audit_checkpoint(state["run"], checkpoint))
        if audit_checkpoint is not None else None,
        poll_audit=poll_audit,
    )
    report = read_json(directory / "run/segment.json")
    reason = report["reason"]
    state.update(report)
    # Reload after committing the runner's outputs to observe a stop requested
    # while it was saving the checkpoint.
    volume.reload()
    if reason == "stop_requested" or stop_file.exists():
        return publish(state="stopped", reason="stop_requested")
    if reason != "segment_budget":
        return publish(state="limit_reached")
    if report["training_seconds"] >= target:
        return publish(state="completed")
    publish(state="continuing")
    successor = enqueue(name, epoch, ordinal + 1)
    return publish(next_call_id=successor)
