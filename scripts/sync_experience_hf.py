"""Upload validated numerical experience to the user's existing private dataset.

Run with: uv run --no-project --with huggingface-hub==1.33.0 --with torch --with
numpy --with mujoco --with pyyaml python scripts/sync_experience_hf.py DATASET
or use the project's environment with huggingface-hub installed. Credentials are
read exclusively by the Hub SDK from its normal environment/cache mechanisms.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from wuji_dwm.experience import atomic_json, sha256, verify_experience


def sync(path, repo_id=None, download_verify=True):
    path = Path(path)
    verify_experience(path)
    restoration = json.loads((path / "restoration_report.json").read_text())
    if not restoration["passed"]:
        raise ValueError("physical restoration validation must pass before upload")
    if not (path / "coverage_report.json").exists():
        raise ValueError("physical coverage report is required before upload")
    api = HfApi()
    owner = api.whoami()["name"]
    existing = [
        d.id
        for d in api.list_datasets(author=owner)
        if "wuji" in d.id.lower() and ("experience" in d.id.lower() or "dwm" in d.id.lower())
    ]
    if repo_id is None:
        if len(existing) > 1:
            raise ValueError(f"multiple existing WUJI datasets; choose one: {existing}")
        repo_id = existing[0] if existing else f"{owner}/wuji-hand-dwm-physical-experience"
    if not repo_id.startswith(owner + "/"):
        raise ValueError("dataset must belong to the authenticated user's account")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise ValueError("refusing to upload private experience to a public repository")
    digest = sha256(path / "manifest.json")
    version = f"v1/{path.name}-{digest[:12]}"
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(path),
        path_in_repo=version,
        allow_patterns=["block-*.npz", "manifest.json", "README.md", "*_report.json"],
        commit_message=f"Validated physical experience {digest[:12]}",
    )
    api.upload_file(
        repo_id=repo_id,
        repo_type="dataset",
        path_or_fileobj=str(path / "README.md"),
        path_in_repo="README.md",
        commit_message="Describe WUJI physical experience schema",
    )
    revision = api.repo_info(repo_id, repo_type="dataset").sha
    report = dict(
        repo_id=repo_id,
        private=True,
        revision=revision,
        version=version,
        manifest_sha256=digest,
        download_integrity_verified=False,
    )
    if download_verify:
        local = snapshot_download(
            repo_id, repo_type="dataset", revision=revision, allow_patterns=[version + "/*"]
        )
        report["download_integrity"] = verify_experience(Path(local) / version)
        report["download_integrity_verified"] = True
    atomic_json(path / "hf_upload_record.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--repo-id")
    args = parser.parse_args()
    sync(args.dataset, args.repo_id)
