"""Idempotent, pinned source download with dirty-worktree protection."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "outputs/repositories"


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    entries = json.loads((ROOT / "dependencies.lock.json").read_text())["repositories"]
    for name, spec in entries.items():
        path = DEST / name
        if not path.exists():
            subprocess.run(
                ["git", "clone", "--filter=blob:none", spec["url"], str(path)], check=True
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
