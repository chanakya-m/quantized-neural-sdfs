"""Freeze how the remaining work is split across machines, so every machine runs a fixed share.

    python scripts/plan.py configs/igr_steps.yaml configs/ablation.yaml configs/main.yaml \\
        configs/shapenet.yaml configs/qat.yaml --parts 6 --runs <copy of the shared runs folder> \\
        --skip-methods igr --always configs/igr_steps.yaml

Looks at which jobs are already done in --runs (a current copy of the shared runs folder), drops
them, and splits the rest so the parts take about the same time (longest jobs first). QAT jobs go
to the same part as the run they fine-tune, so they run after it there. The plan is written to
run/plan.json; the machines then run  PART=K/N bash run/7_all.sh  and sweep.py follows the plan.
A job that is in no part (done, or skipped) is not run by anyone.

--keep OLD_PLAN keeps every job of OLD_PLAN in its part (machines may be running them right now; moving a
job could make two machines train the same run). Only jobs that are not in OLD_PLAN are newly assigned,
and with --new-parts 1 2 5 6 only to those parts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep  # noqa: E402

# GPU hours per job (training + evaluation), measured on the first sweep (2026-10-22).
# IGR: ~7 h at 100k steps measured; it now trains 30k steps, so ~2.2 h.
GPU_HOURS = {"igr": 2.2, "neatsdf": 1.25, "heatsdf": 1.0, "nsh": 0.55, "steik": 0.3, "hotspot": 0.25}


def cost(job) -> float:
    h = GPU_HOURS.get(job["method"], 1.0)
    return 0.1 * h + 0.07 if job.get("qat") else h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--parts", type=int, required=True)
    ap.add_argument("--runs", type=Path, required=True, help="current copy of the shared runs folder")
    ap.add_argument("--skip-methods", nargs="*", default=[], help="leave these methods out ...")
    ap.add_argument("--always", nargs="*", default=[], help="... except in these configs")
    ap.add_argument("--out", type=Path, default=sweep.ROOT / "run" / "plan.json")
    ap.add_argument("--keep", type=Path, help="existing plan; its jobs stay in their parts")
    ap.add_argument("--new-parts", nargs="*", type=int, help="parts that may receive new jobs (default: all)")
    args = ap.parse_args()

    todo, seen = [], set()  # (key, job); a run directory is planned once, by the first config
    for c in args.configs:
        cfg = yaml.safe_load(open(c))
        base = sweep.ROOT / cfg.get("runs", "runs")
        for j in sweep.load_jobs(cfg):
            rel = j["run_dir"].relative_to(base)
            key = sweep.plan_key(c, j, cfg)
            if rel in seen:
                continue
            if j["method"] in args.skip_methods and c not in args.always:
                continue
            seen.add(rel)
            # status against the copy of the shared folder
            j = {**j, "run_dir": args.runs / rel,
                 "snapshot_dirs": [args.runs / d.relative_to(base) for d in j["snapshot_dirs"]]}
            if j.get("source"):
                j["source_rel"] = j["source"].relative_to(base)
                j["source"] = args.runs / j["source_rel"]
            st = sweep.status(j)
            if st == "done":
                continue
            todo.append((key, rel, j, st))

    planned_rel = {rel for _, rel, _, _ in todo}
    load = [0.0] * args.parts
    part_of_rel, plan, notes = {}, {}, []
    kept = {}
    if args.keep:
        old = json.loads(args.keep.read_text())
        if old["n_parts"] != args.parts:
            sys.exit(f"{args.keep} has {old['n_parts']} parts, not {args.parts}")
        kept = old["jobs"]
    free = [k - 1 for k in args.new_parts] if args.new_parts else list(range(args.parts))
    for key, rel, j, st in todo:
        if key in kept:
            load[kept[key] - 1] += cost(j)
            part_of_rel[rel] = kept[key] - 1
            plan[key] = kept[key]
    todo = [t for t in todo if t[0] not in kept]
    for key, rel, j, st in sorted(todo, key=lambda t: (-cost(t[2]) if not t[2].get("qat") else 0)):
        if j.get("qat"):
            continue
        k = min(free, key=lambda k: (load[k], k))
        load[k] += cost(j)
        part_of_rel[rel] = k
        plan[key] = k + 1
    for key, rel, j, st in todo:
        if not j.get("qat"):
            continue
        src = j["source_rel"]
        if st == "waiting" and src not in planned_rel:
            notes.append(f"skipped {key}: its source run {src} is not trained and not planned")
            continue
        k = part_of_rel.get(src, min(free, key=lambda k: (load[k], k)))
        load[k] += cost(j)
        plan[key] = k + 1

    args.out.write_text(json.dumps({
        "made": time.strftime("%Y-%m-%d %H:%M"), "n_parts": args.parts, "from_runs": str(args.runs),
        "configs": args.configs, "skip_methods": args.skip_methods, "always": args.always,
        "kept_from": str(args.keep) if args.keep else None, "new_parts": args.new_parts,
        "estimated_hours": [round(x, 2) for x in load], "jobs": dict(sorted(plan.items())),
    }, indent=1) + "\n")
    for k in range(args.parts):
        mine = [key for key, p in plan.items() if p == k + 1]
        print(f"part {k + 1}: {len(mine):2d} jobs, ~{load[k]:.1f} GPU-hours")
        for key in mine:
            print(f"    {key}")
    for n in notes:
        print(n)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
