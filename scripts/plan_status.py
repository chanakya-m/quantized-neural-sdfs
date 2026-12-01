"""Progress of each part of run/plan.json in a copy of the shared runs folder.

    python scripts/plan_status.py <copy of runs/> [--plan run/plan.json]

Lists every planned job with its status (done / trained / partial / todo / waiting) and the
estimated GPU hours left per part (scripts/plan.py costs).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep  # noqa: E402
from plan import cost  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--plan", type=Path, default=sweep.ROOT / "run" / "plan.json")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    by = defaultdict(list)
    for c in plan["configs"]:
        cfg = yaml.safe_load(open(c))
        base = sweep.ROOT / cfg.get("runs", "runs")
        for j in sweep.load_jobs(cfg):
            key = sweep.plan_key(c, j, cfg)
            if key not in plan["jobs"]:
                continue
            j = {**j, "run_dir": args.runs / j["run_dir"].relative_to(base),
                 "snapshot_dirs": [args.runs / d.relative_to(base) for d in j["snapshot_dirs"]]}
            if j.get("source"):
                j["source"] = args.runs / j["source"].relative_to(base)
            by[plan["jobs"][key]].append((key, sweep.status(j), j))
    for p in sorted(by):
        n = defaultdict(int)
        for _, st, _ in by[p]:
            n[st] += 1
        left = sum(cost(j) for _, st, j in by[p] if st != "done")
        print(f"\npart {p}: {dict(n)}  ~{left:.1f} GPU h left")
        for key, st, _ in by[p]:
            print(f"   {st:8s} {key}")


if __name__ == "__main__":
    main()
