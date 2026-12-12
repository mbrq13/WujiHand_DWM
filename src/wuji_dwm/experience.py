"""Versioned numerical trajectory blocks, atomic manifests and episode-safe windows.

No pickle or credential is stored. Disk compression runs outside the stepping
loop; at most two CPU blocks can be pending. A manifest only references complete,
checksummed blocks. All descendants of one lane's exploration seed share a split.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .env import MODEL, STANCE
from .models import DYNAMICS_VERSION

SCHEMA_VERSION = 1
SNAPSHOT_FIELDS = (
    "qpos",
    "qvel",
    "qacc_warmstart",
    "time",
    "ctrl",
    "target",
    "filtered",
    "delay",
    "previous_action",
    "command",
    "phase",
    "lift_ema",
    "had_contact",
    "history",
    "steps",
    "friction_scale",
    "gain_scale",
)


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def provenance(cfg, seed, backend):
    root = Path(__file__).resolve().parents[2]
    commit = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        if (root / ".git").exists()
        else os.environ.get("WUJI_CODE_COMMIT", "unknown")
    )
    # Include a digest of the executed sources, including uncommitted edits.
    digest = hashlib.sha256()
    for path in sorted((root / "src/wuji_dwm").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    versions = {}
    for name in ("torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        schema_version=SCHEMA_VERSION,
        extended_state_version=1,
        dynamics_version=DYNAMICS_VERSION,
        warp_contact_aggregation_version=2 if backend == "mjlab_warp" else None,
        config=cfg,
        seed=seed,
        backend=backend,
        code_commit=commit,
        source_sha256=digest.hexdigest(),
        mjcf_sha256=sha256(MODEL),
        stance_sha256=sha256(STANCE),
        manual_pose_sha256=sha256(root / "configs/env/mi_postura_viable.json"),
        dependencies_sha256=sha256(root / "dependencies.lock.json"),
        versions=versions,
        frame="world xyz; quaternion wxyz; angular qvel body",
        units="m, s, rad, kg, N; endpoint forces, not substep-integrated impulses",
    )


def capture(env):
    """Copy exact simulator + controller memories on their current device."""
    if hasattr(env, "sim"):
        return {
            name: (
                getattr(env.sim.data, name)
                if name in {"qpos", "qvel", "qacc_warmstart", "time", "ctrl"}
                else getattr(env, name)
            ).clone()
            for name in SNAPSHOT_FIELDS
        }
    snapshots = [e.snapshot() for e in env.envs]
    return {
        name: torch.from_numpy(np.stack([s[name] for s in snapshots])) for name in SNAPSHOT_FIELDS
    }


def restore_cpu(env, data, row):
    """Restore a numerical block row to the CPU reference (same backend only)."""
    snapshot = env.snapshot()
    for name in SNAPSHOT_FIELDS:
        value = data["pre_" + name][row]
        snapshot[name] = value.item() if np.ndim(value) == 0 else value.copy()
    return env.restore(snapshot)


def split_for_seed(seed, salt="wuji-motor-v1"):
    value = int(hashlib.sha256(f"{salt}:{seed}".encode()).hexdigest()[:8], 16) % 10
    return 0 if value < 8 else (1 if value == 8 else 2)


class ExperienceWriter:
    def __init__(self, path, metadata, chunk_steps=32):
        if chunk_steps < 1:
            raise ValueError("chunk_steps must be positive")
        self.path = Path(path)
        metadata = json.loads(json.dumps(metadata, sort_keys=True, allow_nan=False))
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.path / "manifest.json"
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
            if self.manifest["metadata"] != metadata:
                raise ValueError("cannot append incompatible experience")
            verify_experience(self.path)
        else:
            self.manifest = dict(metadata=metadata, blocks=[], transitions=0)
            atomic_json(self.manifest_path, self.manifest)
        self.chunk_steps, self.pending, self.buffers = chunk_steps, [], []
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.next_index = len(self.manifest["blocks"])

    def append(self, record):
        self.buffers.append(
            {
                k: v.detach().clone() if isinstance(v, torch.Tensor) else torch.as_tensor(v).clone()
                for k, v in record.items()
            }
        )
        if len(self.buffers) >= self.chunk_steps:
            self.flush()

    def recover_to(self, transitions):
        """Resume at the last collector checkpoint, preserving later blocks separately.

        A process can stop after manifest commit but before collector checkpoint.
        Such blocks must not be silently appended twice or used with the wrong RNG.
        """
        referenced = {block["file"] for block in self.manifest["blocks"]}
        orphans = [path for path in self.path.glob("block-*.npz") if path.name not in referenced]
        if transitions == self.manifest["transitions"] and not orphans:
            return
        kept, extra, total = [], [], 0
        for block in self.manifest["blocks"]:
            if total < transitions:
                kept.append(block)
                total += block["transitions"]
            else:
                extra.append(block)
        if total != transitions or transitions > self.manifest["transitions"]:
            raise ValueError("collector checkpoint is not on a committed block boundary")
        quarantine = self.path / "uncommitted" / uuid.uuid4().hex
        quarantine.mkdir(parents=True)
        atomic_json(quarantine / "manifest.json", self.manifest)
        # Save the shorter manifest first. If interrupted, extra files remain
        # recognizable orphans and the next recovery moves them before appending.
        self.manifest = {**self.manifest, "blocks": kept, "transitions": transitions}
        atomic_json(self.manifest_path, self.manifest)
        for file in [self.path / block["file"] for block in extra] + orphans:
            os.replace(file, quarantine / file.name)
        self.next_index = len(kept)

    def flush(self):
        if not self.buffers:
            return
        if len(self.pending) >= 2:
            self.pending.pop(0).result()
        block = {
            k: torch.stack([r[k] for r in self.buffers]).cpu().numpy() for k in self.buffers[0]
        }
        index = self.next_index
        self.next_index += 1
        self.buffers.clear()
        self.pending.append(self.executor.submit(self._write, index, block))

    def _write(self, index, block):
        started = time.monotonic()
        name = f"block-{index:06d}.npz"
        path = self.path / name
        if path.exists():
            raise FileExistsError(f"uncommitted block exists; inspect before resuming: {path}")
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **block)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        transitions = int(block["reward"].size)
        self.manifest["blocks"].append(
            dict(
                file=name,
                sha256=sha256(path),
                bytes=path.stat().st_size,
                transitions=transitions,
                shape=list(block["reward"].shape),
                write_seconds=time.monotonic() - started,
            )
        )
        self.manifest["transitions"] += transitions
        atomic_json(self.manifest_path, self.manifest)

    def close(self):
        try:
            self.flush()
            for pending in self.pending:
                pending.result()
        finally:
            self.executor.shutdown(wait=True)


def verify_experience(path):
    """Verify hashes, finite values, time/episode continuity, and split isolation."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["metadata"]["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported experience schema")
    total, previous, roots = 0, None, {}
    for block in manifest["blocks"]:
        file = path / block["file"]
        if file.parent != path or sha256(file) != block["sha256"]:
            raise ValueError(f"block integrity failure: {block['file']}")
        with np.load(file, allow_pickle=False) as archive:
            needed = {
                "root_seed",
                "split",
                "episode_id",
                "step",
                "state",
                "next_state",
                "terminated",
                "truncated",
                "reward",
            }
            data = {}
            for key in archive.files:
                values = archive[key]
                if not np.isfinite(values).all():
                    raise ValueError(f"nonfinite {key} in {file.name}")
                if key in needed:
                    data[key] = values
            for root, split in zip(data["root_seed"].flat, data["split"].flat):
                if roots.setdefault(int(root), int(split)) != int(split):
                    raise ValueError("related exploration seeds cross dataset splits")
            for t in range(len(data["state"])):
                if previous is not None:
                    same = data["episode_id"][t] == previous["episode_id"]
                    ended = previous["terminated"] | previous["truncated"]
                    if np.any(same & ended) or np.any(~same & ~ended):
                        raise ValueError("invalid episode boundary")
                    if np.any(data["step"][t, same] != previous["step"][same] + 1):
                        raise ValueError("nonconsecutive episode steps")
                    if not np.allclose(
                        data["state"][t, same], previous["next_state"][same], atol=1e-6, rtol=0
                    ):
                        raise ValueError("discontinuous physical trajectory")
                previous = {
                    key: data[key][t].copy()
                    for key in ("episode_id", "step", "next_state", "terminated", "truncated")
                }
            if data["reward"].size != block["transitions"]:
                raise ValueError("block transition count mismatch")
            total += data["reward"].size
    if total != manifest["transitions"]:
        raise ValueError("manifest transition count mismatch")
    return dict(
        transitions=total,
        blocks=len(manifest["blocks"]),
        root_seed_groups=len(roots),
        split_groups={str(s): sum(v == s for v in roots.values()) for s in (0, 1, 2)},
    )


class HistoricalReplay:
    """An independent persistent source, never overwritten by online replay.

    Windows stay inside one episode and one lane/seed split. Blocks are loaded
    lazily; eligible counts weight block sampling without loading the full archive.
    """

    def __init__(self, path, horizon, split=0, seed=0, expected=None, cache_bytes=128 * 1024**2):
        self.path, self.horizon = Path(path), horizon
        verify_experience(path)
        manifest = json.loads((self.path / "manifest.json").read_text())
        if (
            manifest["metadata"]["backend"] == "mjlab_warp"
            and manifest["metadata"].get("warp_contact_aggregation_version") != 2
        ):
            raise ValueError("historical Warp contact labels use obsolete aggregation")
        if expected:
            for key, value in expected.items():
                if manifest["metadata"].get(key) != value:
                    raise ValueError(f"historical experience differs: {key}")
        self.rng = np.random.default_rng(seed)
        self.cache_bytes, self._cache_size, self._cache = cache_bytes, 0, OrderedDict()
        self.blocks, self.pairs = [], []
        for block in manifest["blocks"]:
            file = self.path / block["file"]
            with np.load(file) as d:
                length, lanes = d["reward"].shape
                starts = length - horizon + 1
                if starts <= 0:
                    continue
                mask = d["split"][:starts] == split
                for j in range(horizon):
                    mask &= d["episode_id"][j : j + starts] == d["episode_id"][:starts]
                    if j < horizon - 1:
                        mask &= ~(d["terminated"][j : j + starts] | d["truncated"][j : j + starts])
                pairs = np.argwhere(mask)
                if len(pairs):
                    self.blocks.append(file)
                    self.pairs.append(pairs)
        if not self.blocks:
            raise ValueError("no historical windows for requested split/horizon")
        self.probabilities = np.array([len(p) for p in self.pairs], dtype=float)
        self.probabilities /= self.probabilities.sum()

    def sample(self, count, device="cpu"):
        if count < 1:
            raise ValueError("historical batch size must be positive")
        indices = self.rng.choice(len(self.blocks), count, p=self.probabilities)
        samples = []
        for index in np.unique(indices):
            size = int((indices == index).sum())
            pairs = self.pairs[index][self.rng.integers(len(self.pairs[index]), size=size)]
            rows = pairs[:, :1] + np.arange(self.horizon)
            lanes = pairs[:, 1:]
            file = self.blocks[index]
            if file in self._cache:
                data = self._cache.pop(file)
                self._cache[file] = data
            else:
                with np.load(file) as archive:
                    data = {key: archive[key] for key in ("state", "action", "next_state")}
                size = sum(value.nbytes for value in data.values())
                if size <= self.cache_bytes:
                    while self._cache and self._cache_size + size > self.cache_bytes:
                        _, removed = self._cache.popitem(last=False)
                        self._cache_size -= sum(value.nbytes for value in removed.values())
                    self._cache[file] = data
                    self._cache_size += size
            samples.append({key: data[key][rows, lanes] for key in data})
        return {
            key: torch.as_tensor(np.concatenate([s[key] for s in samples]), device=device)
            for key in samples[0]
        }
