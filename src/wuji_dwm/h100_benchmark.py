"""Controlled scaling experiments using the same training path as a campaign."""

import gc
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch

from .experience import atomic_json
from .runner import train


def _cases():
    base = dict(num_envs=4096, actor_batch_size=512, wm_batch_size=1024, wm_batches=2,
                rollout_steps=4, replay_capacity=256, horizon=8, wm_horizon=4,
                matmul_precision="highest", policy_probe_graph=True)
    yield "cpu_gate", base | dict(policy_probe_protocol="nominal_progress", policy_probe_graph=False)
    base["policy_probe_protocol"] = "warp_progress"
    base["policy_probe_steps"] = 96
    base["policy_probe_anchors"] = [0, 125, 250, 400, 575, 760]
    for n in (4096, 8192, 16384, 32768):
        yield f"envs_{n}", base | dict(num_envs=n)
    base["num_envs"] = 8192
    for batch in (1024, 2048, 4096, 8192):
        yield f"actor_{batch}", base | dict(actor_batch_size=batch)
    base["actor_batch_size"] = 2048
    for batch in (2048, 4096, 8192, 16384):
        yield f"wm_{batch}", base | dict(wm_batch_size=batch)
    yield "short_replay", base | dict(replay_capacity=128, rollout_steps=2, wm_batches=1)
    yield "long_replay", base | dict(replay_capacity=512, rollout_steps=8, wm_batches=4)
    yield "long_horizon", base | dict(horizon=16, max_horizon=16, wm_horizon=8, wm_batches=4)
    yield "tf32", base | dict(matmul_precision="high", wm_batch_size=4096)
    yield "bf16", base | dict(wm_mlp_bf16=True, wm_batch_size=4096)
    yield "compiled", base | dict(compile_dynamics=True, wm_batch_size=4096)


def sweep(cfg, output, commit, *, group="all", iterations=8):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if group == "selected":
        iterations = 48
    report = dict(gpu=torch.cuda.get_device_name(), iterations=iterations, results=[])
    cases = list(_cases())
    groups = {"all": cases, "envs": cases[:5], "actor": cases[5:9],
              "wm": cases[9:13], "balance": cases[13:], "selected": [("selected", {})]}
    for name, setting in groups[group]:
        experiment = cfg | setting | {
            "resume_phase": cfg["resume_phase"] | {"migrate": True},
            "max_horizon": setting.get("max_horizon", setting.get("horizon", cfg["max_horizon"])),
        }
        case = {"name": name, "settings": setting}
        try:
            case.update(_measure(experiment, output, iterations))
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            case["error"] = str(exc)
        gc.collect()
        torch.cuda.empty_cache()
        report["results"].append(case)
        atomic_json(output / "benchmark.json", report)
        commit()
        print(json.dumps(case), flush=True)
    return report


def _measure(cfg, output, iterations):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+") as samples:
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits", "--loop-ms=200",
        ], stdout=samples, stderr=subprocess.DEVNULL)
        try:
            run = train(cfg, seed=43, result_root=output, profile_iterations=iterations)
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        gpu = [row for line in samples if len(row := line.strip().split(", ")) == 3]
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    first, *measured = rows[1:]
    total_seconds = measured[-1]["iteration_finished_seconds"] - first["iteration_finished_seconds"]
    active_samples = []
    for timestamp, util, memory in gpu:
        when = time.mktime(time.strptime(timestamp.split(".")[0], "%Y/%m/%d %H:%M:%S"))
        when += float("0." + timestamp.partition(".")[2])
        if first["recorded_at"] <= when <= measured[-1]["recorded_at"] and util.isdigit():
            active_samples.append((int(util), int(memory)))
    columns = ("collection_seconds", "world_model_optimization_seconds", "replay_sampling_seconds",
               "policy_optimization_seconds", "policy_verification_seconds", "dmo_actor_backward_seconds",
               "dmo_critic_seconds", "wm_physical_velocity_rmse", "world_model_loss", "actor_grad_norm")
    averages = {key: statistics.mean(row[key] for row in measured) for key in columns}
    updates = measured[-1]["actor_updates"] - first["actor_updates"]
    transitions = measured[-1]["physical_steps"] - first["physical_steps"]
    result = dict(
        run=run.name, job_seconds=time.perf_counter() - t0, measured_seconds=total_seconds,
        average=averages, throughput_transitions_s=transitions / total_seconds,
        throughput_actor_updates_s=updates / total_seconds,
        throughput_wm_updates_s=updates * cfg["wm_batches"] / total_seconds,
        proposals_accepted=sum(bool(row["physical_update_accepted"]) for row in measured),
        screen_distance_m=measured[-1]["probe_forward_distance_candidate"]
        if measured[-1]["physical_update_accepted"] else measured[-1]["probe_forward_distance_before"],
        screen_horizon_control_steps=measured[-1].get("probe_horizon_control_steps", 1000),
        torch_peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
        gpu_samples=len(active_samples),
        gpu_busy_mean_pct=statistics.mean(v for v, _ in active_samples) if active_samples else None,
        gpu_memory_peak_gib=max((m for _, m in active_samples), default=0) / 1024.,
    )
    result["projection"] = [dict(
        hours=hours,
        actor_proposals=round(hours * 3600 * result["throughput_actor_updates_s"]),
        wm_updates=round(hours * 3600 * result["throughput_wm_updates_s"]),
        physical_transitions=round(hours * 3600 * result["throughput_transitions_s"]),
    ) for hours in (4, 8, 12, 24)]
    return result


def pipeline_sweep(configs, output, *, iterations=7, seed=43, callback=None):
    """Bounded PPO and DWM measurements, including a real evaluation and checkpoint."""
    report = {"gpu": torch.cuda.get_device_name(), "iterations": iterations, "results": []}
    for cfg in configs:
        for n in (4096, 8192, 16384):
            case = {"method": cfg["method"], "num_envs": n}
            measurement_cfg = cfg | {"num_envs": n}
            if cfg["method"] == "dwm":
                # Exercise both post-calibration stages without running the full warm-up.
                measurement_cfg |= {
                    "warmup_seconds_per_env": 0., "dwm_critic_warmup_updates": 1,
                }
            with tempfile.TemporaryDirectory(prefix="wuji-h100-bench-") as scratch:
                try:
                    case.update(_measure_pipeline(measurement_cfg, Path(scratch), iterations, seed))
                except (RuntimeError, ValueError) as exc:
                    case["error"] = str(exc)
            gc.collect()
            torch.cuda.empty_cache()
            report["results"].append(case)
            atomic_json(output, report)
            if callback is not None:
                callback()
            print(json.dumps(case), flush=True)
    return report


def _measure_pipeline(cfg, root, iterations, seed):
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    with tempfile.TemporaryFile(mode="w+") as samples:
        monitor = subprocess.Popen([
            "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits", "--loop-ms=200",
        ], stdout=samples, stderr=subprocess.DEVNULL)
        try:
            run = train(cfg, seed=seed, result_root=root, profile_iterations=iterations,
                        profile_full_io=True)
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        gpu = [row for line in samples if len(row := line.strip().split(", ")) == 3]
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    if len(rows) != iterations:
        raise RuntimeError(f"pipeline recorded {len(rows)} of {iterations} benchmark iterations")
    first = rows[1]
    measured = rows[2:-1]
    seconds = measured[-1]["iteration_finished_seconds"] - first["iteration_finished_seconds"]
    samples = []
    for timestamp, util, memory in gpu:
        stamp = time.mktime(time.strptime(timestamp.split(".")[0], "%Y/%m/%d %H:%M:%S"))
        stamp += float("0." + timestamp.partition(".")[2])
        if first["recorded_at"] <= stamp <= measured[-1]["recorded_at"] and util.isdigit():
            samples.append((int(util), int(memory)))
    timings = [json.loads(line) for line in (run / "infrastructure_timings.jsonl").read_text().splitlines()]
    timing_fields = (
        "collection_seconds", "policy_optimization_seconds", "world_model_optimization_seconds",
        "physical_critic_seconds", "policy_verification_seconds",
    )
    checkpoint = run / "checkpoint.pt"
    result = {
        "config": {key: cfg[key] for key in ("method", "num_envs", "rollout_steps")},
        "job_seconds": time.perf_counter() - begin,
        "steady_seconds": seconds,
        "physical_transitions_per_second": (measured[-1]["physical_steps"] - first["physical_steps"]) / seconds,
        "actor_updates_per_second": (measured[-1]["actor_updates"] - first["actor_updates"]) / seconds,
        "mean_stage_seconds": {key: statistics.mean(row.get(key, 0.) for row in measured)
                               for key in timing_fields},
        "evaluation_seconds": rows[-1]["evaluation_seconds"],
        "evaluation_physical_steps": rows[-1]["evaluation_physical_steps"],
        "checkpoint_seconds": sum(row["seconds"] for row in timings
                                  if row.get("checkpoint") == "checkpoint.pt"),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "torch_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu_samples": len(samples),
        "gpu_busy_mean_pct": statistics.mean(v for v, _ in samples) if samples else None,
        "gpu_memory_peak_gib": max((m for _, m in samples), default=0) / 1024 if samples else None,
        "collected_steps": rows[-1]["physical_steps"],
        "physical_gradient_steps": rows[-1]["physical_gradient_steps"],
        "imagined_steps": rows[-1]["imagined_steps"],
        "verification_steps": rows[-1]["policy_verification_steps"],
        "actor_updates": rows[-1]["actor_updates"],
    }
    if cfg["num_envs"] == 4096:
        # Exercise checkpoint restoration through the real runner on the same GPU.
        restored = train(cfg, seed=seed, result_root=root, resume=run.name, profile_iterations=1)
        after = json.loads((restored / "metrics.jsonl").read_text().splitlines()[-1])
        result["resume"] = {"passed": after["iteration"] == rows[-1]["iteration"] + 1
                                      and after["actor_updates"] == rows[-1]["actor_updates"] + 1,
                            "additional_physical_steps": after["total_physical_interactions"]
                            - rows[-1]["total_physical_interactions"]}
    return result
