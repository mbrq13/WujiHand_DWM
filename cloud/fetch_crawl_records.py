"""Fetch small historical records from Modal. Never download model binaries."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal


def fetch(destination):
    volume = modal.Volume.from_name("dwm-emb1-evaluation", create_if_missing=False)
    entries = [
        i
        for i in volume.iterdir("/", recursive=True)
        if i.path.startswith(("2026", "campaigns/", "research/"))
    ]
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "index.json").write_text(json.dumps([(i.path, i.size) for i in entries]))

    def download(entry):
        relative = Path(entry.path)
        if ".." in relative.parts or relative.is_absolute():
            raise ValueError(entry.path)
        if relative.suffix not in {".json", ".jsonl", ".yaml"} or entry.size >= 100_000_000:
            return
        if len(relative.parts) > {"research": 100, "campaigns": 5}.get(relative.parts[0], 2):
            return
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = b"".join(volume.read_file(entry.path))
        if len(content) != entry.size:
            raise ValueError(f"Size changed during retrieval of {entry.path}")
        target.write_bytes(content)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    fetch(parser.parse_args().destination)
