"""Hash reviewed materials without vendoring training weights or private run metadata."""

import csv, hashlib, json, subprocess, tarfile
from pathlib import Path

V = Path(__file__).resolve().parents[1]
R = V.parents[1]
P = V / "provenance"


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def git(*a):
    return subprocess.check_output(["git", *a], cwd=R, text=True)


def write(file, header, rows):
    with (P / file).open("w") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


paths = set()
for pat in [
    "src/wuji_dwm/*.py",
    "scripts/*.py",
    "cloud/*.py",
    "tests/*.py",
    "docs/*.md",
    "docs/assets/crawl_dwm/**/*.json",
    "docs/assets/crawl_dwm/inventory.csv",
    "docs/assets/overview/*.json",
    "docs/assets/overview/*.csv",
    "docs/assets/experiments/*.json",
    "configs/**/*.yaml",
    "configs/**/*.json",
    "dependencies.lock.json",
    "uv.lock",
    "*.tar.gz",
    "README.md",
    "outputs/crawl/*/*.json",
    "outputs/crawl/*/metrics.jsonl",
    "outputs/crawl/*/eval_*/*",
    "outputs/crawl/*/*.pt",
    "outputs/crawl/*/recovered/audits/iteration-999-*.pt",
    "outputs/review_20261214/campaigns/crawl*/run/audits/*.json",
    "outputs/review_20261214/campaigns/wuji-compiled-v1/run/audits/*.json",
    "outputs/stance_search/*.json",
    "outputs/stance_search/*.log",
    "outputs/experience/302r10*.npz",
    "outputs/validation/wuji_contact_fixed_command_v2.npz",
    "outputs/assets/wuji_right_locomotion.xml",
    "outputs/repositories/mujoco-sim/wuji_hand_description/urdf/right.urdf",
    "outputs/repositories/mujoco-sim/wuji_hand_description/mjcf/right.xml",
    "outputs/replay_diagnostic_20261204T234155Z.json",
    "outputs/b0_*/*.json",
    "outputs/b0_*/*.pt",
    "outputs/paper_audit/*.json",
    "outputs/paper_audit/remote/segment.json",
    "outputs/research/historical_contact_diagnosis.json",
    "outputs/runs/wuji-compiled-v1/checkpoints/*.pt",
    "outputs/local_ablation/*/jacobians.json",
    "outputs/local_ablation/*/*metrics.json",
    "outputs/local_ablation/jacobian_labels_v1.npz",
    *[
        f"outputs/research/{d}/*.{suffix}"
        for d in ["motor_h100_v2_verified", "motor_cpu_v1", "correlated_cpu_v1"]
        for suffix in ["json", "npz"]
    ],
    *[
        f"outputs/runs/{d}/*.{suffix}"
        for d in ["20261204T234155Z_bbaeeab5", "20261207T020833Z_23ec2403", "wuji-compiled-v1"]
        for suffix in ["json", "pt", "jsonl"]
    ],
]:
    paths.update(p for p in R.glob(pat) if p.is_file())
write(
    "inputs.csv",
    ["repo_relative", "bytes", "sha256"],
    [(str(p.relative_to(R)), p.stat().st_size, sha(p)) for p in sorted(paths)],
)
# Compare archive file contents in memory, never extract over a working tree.
archives = []
for a in sorted(R.glob("*.tar.gz")):
    with tarfile.open(a) as f:
        for m in f:
            if not m.isfile():
                continue
            h = hashlib.file_digest(f.extractfile(m), "sha256").hexdigest()
            dest = (R / m.name).resolve()
            state = "absent"
            if dest.is_relative_to(R) and dest.is_file():
                state = "identical" if sha(dest) == h else "different"
            archives.append([a.name, m.name, h, state])
write("archives.csv", ["tarball", "member", "sha256", "vs_worktree"], archives)
snapshot = dict(
    head=git("rev-parse", "HEAD").strip(),
    stance=git("rev-parse", "0e5ef1e").strip(),
    early_dwm=git("rev-parse", "e687e3a").strip(),
    pending_outside_report=git("status", "--short", "--", ".", ":!report").splitlines(),
)
(P / "snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
for f in ["stance", "early_dwm"]:
    b = subprocess.check_output(
        ["git", "show", snapshot[f] + ":configs/env/nominal_stance.json"], cwd=R
    )
    (P / (f + "_config.json")).write_bytes(b)
print(len(paths), "files,", len(archives), "archive members")
