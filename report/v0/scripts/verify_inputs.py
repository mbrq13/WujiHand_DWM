"""Read-only comparison to the published SHA-256 input manifest."""

from pathlib import Path
from hashlib import sha256
import csv

report = Path(__file__).resolve().parents[1]
root = report.parents[1]
count = errors = 0
with (report / "provenance/inputs.csv").open(newline="") as source:
    for row in csv.DictReader(source):
        path = root / row["repo_relative"]
        count += 1
        if not path.is_file():
            print("Missing", row["repo_relative"])
            errors += 1
            continue
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != row["sha256"]:
            print("Changed", row["repo_relative"])
            errors += 1
print(f"{count} listed, {errors} missing or changed")
raise SystemExit(int(errors > 0))
