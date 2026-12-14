"""Read-only inventory of historical counters, including duplicate and partial logs."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def inventory(root):
    files = [*root.glob("**/metrics.jsonl"), *root.glob("research/*metrics.jsonl")]
    for path in sorted(files):
        if "repositories" in path.parts or (
            root.name == "outputs" and path.relative_to(root).parts[0].startswith("review_")
        ):
            continue
        config = path.with_name("config.json")
        cfg = json.loads(config.read_text()) if config.exists() else {}
        cfg = cfg.get("config", cfg)
        lines = path.read_bytes()
        rows = [json.loads(line) for line in lines.splitlines() if line.strip()]
        if not rows:
            continue
        last = rows[-1]
        ev = next((r["evaluation"] for r in reversed(rows) if r.get("evaluation")), [])
        ev = ev.get("episodes", []) if isinstance(ev, dict) else ev
        final = path.with_name("final_evaluation.json")
        if final.exists():
            data = json.loads(final.read_text())
            ev = data.get("episodes", []) if isinstance(data, dict) else data
        episode = ev[0] if isinstance(ev, list) and ev else {}
        audits = list(path.parent.glob("audits/*.json"))
        fields = (
            "physical_steps",
            "physical_gradient_steps",
            "policy_verification_steps",
            "evaluation_physical_steps",
            "imagined_steps",
            "wall_seconds",
            "world_model_loss",
        )
        yield {
            "source": str(path.relative_to(root)),
            "sha256": hashlib.sha256(lines).hexdigest(),
            "method": cfg.get("method"),
            "wm_h": cfg.get("wm_horizon"),
            "actor_h": cfg.get("horizon"),
            "rows": len(rows),
            "first": rows[0].get("iteration"),
            "last": last.get("iteration"),
            "distinct_iterations": len({r.get("iteration") for r in rows}),
            **{k: last.get(k) for k in fields},
            "audit_files": len(audits),
            "audit_controls": sum(
                e.get("physical_steps", e.get("steps", 0))
                for f in audits
                for e in json.loads(f.read_text()).get("episodes", [])
            )
            if audits
            else None,
            "eval_source": "final" if final.exists() else "periodic" if episode else "",
            **{
                k: episode.get(k)
                for k in ("forward_distance", "steps", "fell", "forbidden_contact_steps")
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    records = [dict(origin=root.name, **entry) for root in args.roots for entry in inventory(root)]
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
