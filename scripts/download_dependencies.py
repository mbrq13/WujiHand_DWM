"""Idempotent, pinned source download with dirty-worktree protection."""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/repositories"


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true", help="also fetch study-only sources")
    args = parser.parse_args()
    entries = json.loads((ROOT / "dependencies.lock.json").read_text())["repositories"]
    for name, spec in entries.items():
        if spec.get("research_only", False) and not args.research:
            continue
        destination = ROOT / "third_party" if args.research else DEST
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / name
        if not path.exists():
            reference = ["--reference-if-able", str(DEST / name)] if (DEST / name).exists() else []
            subprocess.run(
                ["git", "clone", "--filter=blob:none", *reference, spec["url"], str(path)], check=True
            )
        if git("remote", "get-url", "origin", cwd=path) != spec["url"]:
            raise RuntimeError(f"{name}: origin mismatch")
        if git("status", "--porcelain", cwd=path):
            raise RuntimeError(f"{name}: local modifications; refusing checkout")
        if git("rev-parse", "HEAD", cwd=path) != spec["commit"]:
            subprocess.run(["git", "fetch", "origin", spec["commit"]], cwd=path, check=True)
            subprocess.run(["git", "checkout", "--detach", spec["commit"]], cwd=path, check=True)
        if spec.get("submodules"):
            subprocess.run(
                ["git", "submodule", "update", "--init", "--recursive"], cwd=path, check=True
            )
            for sub, expected in spec["submodules"].items():
                actual = git("rev-parse", "HEAD", cwd=path / sub)
                if actual != expected:
                    raise RuntimeError(f"{name}/{sub}: {actual} != {expected}")
        print(f"{name}: {git('rev-parse', 'HEAD', cwd=path)}")


if __name__ == "__main__":
    main()
