"""Operator commands for the existing H100 deployment."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from .campaign import (
    APP, TERMINAL, VOLUME, campaign_call_options, campaign_path, campaign_worker,
    settings_digest, validate_request,
)


def read_remote(volume, path, default=None):
    try:
        return json.loads(b"".join(volume.read_file(path)))
    except FileNotFoundError:
        return default


def write_remote(volume, files, *, force=False):
    with volume.batch_upload(force=force) as upload:
        for path, value in files.items():
            upload.put_file(io.BytesIO(json.dumps(value, allow_nan=False).encode()), path)


def inspect_campaign(volume, path):
    request = read_remote(volume, path + "/request.json")
    if request is None:
        raise ValueError(f"campaign does not exist: {path.split('/')[-1]}")
    status = read_remote(volume, path + "/status.json", {})
    if status.get("epoch") != request["epoch"]:
        status = {"state": "queued", "epoch": request["epoch"]}
    if status.get("next_call_id") and status["state"] == "continuing":
        status["call_id"] = status["next_call_id"]
    handle = read_remote(volume, path + "/submission-" + request["epoch"] + ".json", {})
    if handle and (not status.get("call_id") or handle.get("submitted_at", 0) > status.get("updated_at", 0)):
        status["call_id"] = handle["call_id"]
        status["state"] = "queued"
    status["checkpoint"] = read_remote(volume, path + "/run/checkpoint_meta.json")
    audit = read_remote(volume, path + "/run/cpu_audit_state.json")
    if audit is not None:
        if audit.get("pending"):
            report_path = Path(audit["pending"]).with_suffix(".json").as_posix()
            report = read_remote(volume, path + "/run/" + report_path)
            if report is not None:
                audit["inbox_result"] = {
                    key: report[key] for key in ("checkpoint", "score", "passed", "quality_selection_key") if key in report
                }
        status["cpu_audit"] = audit
    if read_remote(volume, path + "/stop-" + request["epoch"] + ".json") is not None:
        status["stop_requested"] = True
    return request, status


def remote_state(modal, status):
    if status["state"] in TERMINAL or not status.get("call_id"):
        return status
    try:
        result = modal.FunctionCall.from_id(status["call_id"]).get(timeout=0)
    except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError) as error:
        status.update(state="failed", error_type=type(error).__name__, error=str(error))
    except (TimeoutError, modal.exception.TimeoutError):
        return status
    except (
        modal.exception.AuthError,
        modal.exception.ConnectionError,
        modal.exception.InternalError,
        modal.exception.ServiceError,
    ):
        # A transport failure does not establish that the remote work stopped.
        raise
    except Exception as error:
        status.update(state="failed", error_type=type(error).__name__, error=str(error))
    else:
        if isinstance(result, dict) and result.get("state") in TERMINAL:
            status.update(result)
    return status


def submit(modal, volume, path, args, *, prior=None):
    epoch = uuid4().hex
    request = dict(
        epoch=epoch,
        config=prior["config"] if prior else args.config,
        seed=prior["seed"] if prior else args.seed,
        duration_seconds=args.hours * 3600,
        segment_seconds=args.segment_minutes * 60,
        checkpoint_seconds=args.checkpoint_minutes * 60,
    )
    if prior:
        request.update({key: prior[key] for key in ("method", "settings", "settings_sha256")
                        if key in prior})
    else:
        from .runner import load_config

        config_path = Path(args.config)
        if config_path.is_absolute() and not config_path.is_file():
            import yaml

            remote_path = config_path
            if config_path.is_relative_to("/results"):
                remote_path = config_path.relative_to("/results")
            settings = yaml.safe_load(b"".join(volume.read_file(remote_path.as_posix())))
        else:
            settings = load_config(args.config)
        if settings.get("env", {}).get("crawl_phase") == "adapt":
            if args.operation != "start" or not args.crawl_source:
                raise ValueError("start crawl_adapt with --crawl-source <completed crawl_base>")
            source_path = campaign_path(args.crawl_source)
            origin, status = inspect_campaign(volume, source_path)
            if (
                origin.get("config") != "crawl_base"
                or origin["seed"] != args.seed
                or status["state"] not in TERMINAL
                or status["checkpoint"]["iteration"] != 7999
            ):
                raise ValueError("expected a completed crawl_base with matching seed")
            settings["crawl_checkpoint"] = f"/results/{source_path}/run/final_checkpoint.pt"
        elif getattr(args, "crawl_source", None):
            raise ValueError("--crawl-source is only valid for crawl_adapt")
        if args.operation == "refine":
            import re
            from hashlib import sha256

            from .ppo_refinement import refinement_config

            source_path = campaign_path(args.source_campaign)
            source_request, source_status = inspect_campaign(volume, source_path)
            if source_request.get("method") != "ppo" or source_status["state"] not in TERMINAL:
                raise ValueError("refinement source must be a stopped or completed PPO campaign")
            selected = args.source_checkpoint or source_status.get("cpu_audit", {}).get("approved")
            if not selected:
                raise ValueError("refinement source lacks a CPU-approved actor")
            if selected not in {"cpu_best_checkpoint.pt", "final_checkpoint.pt", "checkpoint.pt",
                                "cpu_best_quality_checkpoint.pt", "best_checkpoint.pt"} and not re.fullmatch(
                r"audits/iteration-\d+-[0-9a-f]{8}\.pt", selected
            ):
                raise ValueError("invalid source checkpoint name")
            source_run = f"{source_path}/run"
            source_config = read_remote(volume, f"{source_run}/config.json")
            source_meta = source_status["checkpoint"]
            if not source_meta or source_config["config"]["method"] != "ppo":
                raise ValueError("refinement source lacks effective PPO configuration or counters")
            source_steps, remainder = divmod(
                source_meta["physical_steps"], source_config["config"]["num_envs"]
            )
            if remainder:
                raise ValueError("invalid PPO source control step count")
            digest = sha256()
            source_steps += source_config["config"].get("ppo_initialize", {}).get("control_steps", 0)
            remote_checkpoint = f"{source_run}/{selected}"
            for block in volume.read_file(remote_checkpoint):
                digest.update(block)
            settings = refinement_config(
                settings, f"/results/{remote_checkpoint}", digest.hexdigest(),
                source_steps, source_config["artifact_hashes"], log_std=args.log_std,
                actor_lr=args.actor_lr,
            )
            settings["ppo_initialize"].update(
                source_campaign=args.source_campaign, source_seed=source_request["seed"],
            )
        if args.max_iterations is not None:
            if args.max_iterations <= 0:
                raise ValueError("max iterations must be positive")
            settings = settings | {"max_iterations": args.max_iterations}
        request.update(method=settings["method"], settings=settings,
                       settings_sha256=settings_digest(settings))
    validate_request(request)
    write_remote(volume, {path + "/request.json": request}, force=prior is not None)
    submitted_at = time.time()
    call = modal.Function.from_name(APP, campaign_worker(request)).spawn(
        campaign=args.name, epoch=epoch, **campaign_call_options(request)
    )
    write_remote(volume, {path + f"/submission-{epoch}.json": {
        "call_id": call.object_id, "submitted_at": submitted_at,
    }})
    return dict(campaign=args.name, epoch=epoch, call_id=call.object_id, state="queued")


def download_run(volume, path, status, destination, checkpoint):
    audit = status.get("cpu_audit", {})
    pending = audit.get("pending")
    inbox = audit.get("inbox_result", {})
    source_override = None
    selected = None
    if checkpoint == "quality":
        selected = audit.get("quality_approved")
        key = inbox.get("quality_selection_key")
        if pending and key is not None and (selected is None or key > audit["quality_key"]):
            selected = source_override = pending
        if selected is None:
            raise ValueError("there is no CPU-audited actor eligible for quality selection")
        checkpoint_name = "cpu_best_quality_checkpoint.pt"
    elif checkpoint in {"cpu", "best"}:
        selected = audit.get("approved")
        if pending and inbox.get("passed") and (
            selected is None or inbox["score"] > audit["score"]
        ):
            selected = source_override = pending
        checkpoint_name = (
            "cpu_best_checkpoint.pt" if selected or checkpoint == "cpu" else "best_checkpoint.pt"
        )
    else:
        checkpoint_name = f"{checkpoint}_checkpoint.pt"
    files = [checkpoint_name, "config.json", "metrics.jsonl", "infrastructure_timings.jsonl",
             "cpu_audit_state.json", "checkpoint_meta.json", "segment.json"]
    destinations = [(name, source_override if i == 0 and source_override else name)
                    for i, name in enumerate(files)]
    if selected:
        destinations.append((checkpoint_name.replace(".pt", ".audit.json"),
                             Path(selected).with_suffix(".json").as_posix()))
    destination.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for i, (name, source) in enumerate(destinations):
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
            staged = Path(stream.name)
            try:
                for chunk in volume.read_file(f"{path}/run/{source}"):
                    stream.write(chunk)
                stream.close()
                staged.replace(destination / name)
            except FileNotFoundError:
                if i < 3:
                    raise
                continue
            finally:
                staged.unlink(missing_ok=True)
        downloaded.append(name)
    return {"run": str(destination), "checkpoint": checkpoint_name,
            "source_checkpoint": selected or checkpoint_name, "files": downloaded}


def archive_experience(volume, name, destination, repo):
    from .experience import sha256

    prefix = f"experience/{campaign_path(name).split('/')[-1]}"
    manifest = read_remote(volume, prefix + "/manifest.json")
    if not manifest:
        raise ValueError("experience manifest is missing")
    restored = read_remote(volume, prefix + "/restoration_report.json", {})
    if not restored.get("passed"):
        raise ValueError("the Modal restoration check must pass before publishing")
    destination.mkdir(parents=True, exist_ok=True)
    files = {item["file"]: item["sha256"] for item in manifest["blocks"]}
    files.update(
        dict.fromkeys(
            (
                "manifest.json",
                "README.md",
                "collection_report.json",
                "coverage_report.json",
                "restoration_report.json",
            )
        )
    )
    for name, expected_hash in files.items():
        if Path(name).name != name:
            raise ValueError("invalid experience manifest filename")
        target = destination / name
        if expected_hash and target.exists() and sha256(target) == expected_hash:
            continue
        pending = target.with_suffix(".download")
        with pending.open("wb") as output:
            for piece in volume.read_file(prefix + "/" + name):
                output.write(piece)
        if expected_hash and sha256(pending) != expected_hash:
            raise ValueError(f"download checksum mismatch for {name}")
        pending.replace(target)
    uploader = Path(__file__).resolve().parents[2] / "scripts/sync_experience_hf.py"
    command = [sys.executable, str(uploader), str(destination)]
    if repo:
        command.extend(("--repo-id", repo))
    subprocess.run(command, check=True)
    record = json.loads((destination / "hf_upload_record.json").read_text())
    write_remote(volume, {prefix + "/hf_upload_record.json": record}, force=True)
    return record


def add_commands(parser):
    sub = parser.add_subparsers(dest="operation", required=True)
    for operation in ("start", "refine", "resume", "recover", "status", "stop", "evaluate", "download",
                      "collect", "publish"):
        command = sub.add_parser(operation)
        command.add_argument("name")
        if operation in {"start", "refine", "resume"}:
            command.add_argument(
                "--hours", type=float, required=True, help="additional training hours"
            )
            command.add_argument("--segment-minutes", type=float, default=360)
            command.add_argument("--checkpoint-minutes", type=float, default=10)
        if operation in {"start", "refine"}:
            command.add_argument("--config", default="h100_campaign" if operation == "start"
                                 else "ppo_locomotion_f60")
            command.add_argument("--seed", type=int, default=43)
            command.add_argument("--max-iterations", type=int, help="cap training updates in the new campaign")
        if operation == "start":
            command.add_argument("--crawl-source")
        if operation == "refine":
            command.add_argument("--source-campaign", required=True)
            command.add_argument("--source-checkpoint", help="defaults to the CPU-approved actor")
            command.add_argument("--log-std", type=float, default=-2.0)
            command.add_argument("--actor-lr", type=float, default=1e-6)
        if operation == "status":
            command.add_argument("--watch", action="store_true")
        if operation == "evaluate":
            command.add_argument("--checkpoint", choices=("best", "final"), default="best")
        if operation == "download":
            command.add_argument("--checkpoint", choices=("best", "cpu", "final", "quality"), default="best")
            command.add_argument("--output", type=Path, required=True)
        if operation == "collect":
            command.add_argument("--config", default="motor_h100_pilot")
            command.add_argument("--seed", type=int, default=24000)
            command.add_argument("--envs", type=int)
            command.add_argument("--steps", type=int)
        if operation == "publish":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--repo")


def run_command(args):
    import modal

    volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
    path = campaign_path(args.name)
    operation = args.operation
    if operation in {"start", "refine"}:
        result = submit(modal, volume, path, args)
    elif operation == "collect":
        from .runner import load_config

        config = load_config(args.config)
        if config["method"] != "collect_motor":
            raise ValueError("collection requires a collect_motor config")
        for override, key in ((args.envs, "num_envs"), (args.steps, "motor_steps_per_env")):
            if override is not None:
                if override <= 0:
                    raise ValueError(f"{key} must be positive")
                config[key] = override
        config["experience_output"] = f"/results/experience/{args.name}"
        config["collection_seed"] = args.seed
        config_file = f"experiments/collect-{args.name}.json"
        old = read_remote(volume, config_file)
        if old is None:
            write_remote(volume, {config_file: config})
        elif old != config:
            raise ValueError("this experience name already uses different settings")
        call = modal.Function.from_name(APP, "train").spawn(
            config=f"/results/{config_file}", seed=args.seed
        )
        print(
            json.dumps({"call_id": call.object_id, "path": config["experience_output"]}), flush=True
        )
        result = call.get()
    elif operation == "publish":
        result = archive_experience(volume, args.name, args.output, args.repo)
    else:
        request, status = inspect_campaign(volume, path)
        if operation == "stop":
            write_remote(
                volume,
                {path + f"/stop-{request['epoch']}.json": {"requested_at": time.time()}},
                force=True,
            )
            result = {"state": "stop_requested", "call_id": status.get("call_id")}
        elif operation == "resume":
            status = remote_state(modal, status)
            if status["state"] not in TERMINAL | {"failed"}:
                raise ValueError(
                    f"campaign is still {status['state']}; wait for its checkpoint and stop acknowledgement"
                )
            result = submit(modal, volume, path, args, prior=request)
        elif operation == "recover":
            status = remote_state(modal, status)
            if status.get("call_id") and status["state"] != "failed":
                raise ValueError(f"campaign is {status['state']}; recovery requires a failed call")
            if status["state"] in TERMINAL:
                raise ValueError(f"campaign is {status['state']}; use resume to add training hours")
            ordinal = status.get("ordinal", 0) + int(bool(status.get("next_call_id")))
            epoch = request["epoch"]
            submitted_at = time.time()
            call = modal.Function.from_name(APP, campaign_worker(request)).spawn(
                campaign=args.name, epoch=epoch, ordinal=ordinal, **campaign_call_options(request)
            )
            write_remote(volume, {path + f"/submission-{epoch}.json": {
                "call_id": call.object_id, "submitted_at": submitted_at,
            }}, force=True)
            result = {"state": "queued", "call_id": call.object_id, "epoch": epoch, "ordinal": ordinal}
        elif operation == "evaluate":
            checkpoint = args.checkpoint + "_checkpoint.pt"
            if args.checkpoint == "best" and status.get("cpu_audit", {}).get("approved"):
                checkpoint = "cpu_best_checkpoint.pt"
            result = modal.Function.from_name(APP, "check").remote(
                evaluation_run=path + "/run", checkpoint=checkpoint
            )
        elif operation == "download":
            result = download_run(volume, path, status, args.output, args.checkpoint)
        else:
            while args.watch:
                status = remote_state(modal, status)
                print(json.dumps(status), flush=True)
                if status["state"] in TERMINAL | {"failed"}:
                    return
                time.sleep(10)
                _, status = inspect_campaign(volume, path)
            result = remote_state(modal, status)
    print(json.dumps(result, indent=2), flush=True)
