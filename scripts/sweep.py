"""Run an experiment config: train every job, then quantize and evaluate it.

    python scripts/sweep.py configs/main.yaml              # every job, one after another
    python scripts/sweep.py configs/main.yaml --list       # show the jobs and their status
    python scripts/sweep.py configs/main.yaml --index 7    # only job 7 (one SLURM array task)
    python scripts/sweep.py configs/main.yaml --part 2/6   # the 2nd of 6 equal shares (one machine each)
    python scripts/sweep.py configs/main.yaml --part 2/6 --plan run/plan.json
                                     # share 2 of a frozen plan (scripts/plan.py) instead of the split

Safe to rerun at any time, and safe to run several copies at once:
  - finished training (ckpt.pt) is skipped; interrupted training resumes from its last checkpoint;
  - evaluation skips rows already in <run>/results.jsonl;
  - each job takes a lock on its run directory, so two processes never work on the same run;
  - a failed job is logged and the sweep moves on (exit code 1 at the end).
Output of each job goes to <run>/train.log and <run>/eval.log.

Config keys:
  methods:  [hotspot, ...]
  grids:    [{shapes: [...], densities: [...], overrides: {method: {key: value}}}, ...]
            (or top-level shapes + densities). A grid's overrides apply on top of the variant's,
            without changing run folder names (e.g. a setting a few shapes need).
  variants: [{tag, overrides: {method: {key: value}}, qat: {...}, eval: {...}}, ...]
            optional; default is one variant from top-level tag/overrides.
            qat: {bits, scheme, from_tag: "", steps_frac: 0.1, lr_factor: 0.1} fine-tunes the
            trained run <shape>_<density>[_<from_tag>] instead of training from scratch.
  runs, smoke, eval: {bits, schemes, mc_res, n_recon}
A method override `snapshots: [20000, 30000]` (IGR) also saves and evaluates the model at those
steps, as runs <shape>_<density>[_<tag>]_s<k>k next to the job's own run.
"""
import argparse
import fcntl
import os
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def snapshot_suffix(step: int) -> str:  # same as scripts/train.py
    return f"s{step // 1000}k" if step % 1000 == 0 else f"s{step}"


def load_jobs(cfg: dict) -> list[dict]:
    grids = cfg.get("grids") or [{"shapes": cfg["shapes"], "densities": cfg["densities"]}]
    variants = cfg.get("variants") or [{"tag": cfg.get("tag", ""), "overrides": cfg.get("overrides")}]
    tags = [v.get("tag", "") for v in variants]
    if any(v.get("qat") and not v.get("tag") for v in variants):
        sys.exit("every QAT variant needs its own tag")
    if len(set(tags)) != len(tags):
        sys.exit(f"variant tags must be distinct (they name the run folders): {tags}")
    runs = ROOT / cfg.get("runs", "runs")
    jobs = []
    for v in variants:
        tag = v.get("tag", "") or ("smoke" if cfg.get("smoke") else "")
        for m in cfg["methods"]:
            for g in grids:
                for s in g["shapes"]:
                    for d in g["densities"]:
                        job = {"method": m, "shape": s, "density": int(d), "tag": tag,
                               "run_dir": runs / m / (f"{s}_{d}" + (f"_{tag}" if tag else "")),
                               "overrides": {**(v.get("overrides") or {}).get(m, {}),
                                             **(g.get("overrides") or {}).get(m, {})},
                               "qat": v.get("qat"), "eval": {**cfg.get("eval", {}), **v.get("eval", {})}}
                        job["snapshot_dirs"] = [
                            runs / m / "_".join(x for x in (f"{s}_{d}", tag, snapshot_suffix(k)) if x)
                            for k in job["overrides"].get("snapshots", [])]
                        if job["qat"]:
                            ft = job["qat"].get("from_tag", "") or ("smoke" if cfg.get("smoke") else "")
                            job["source"] = runs / m / (f"{s}_{d}" + (f"_{ft}" if ft else ""))
                        jobs.append(job)
    return jobs


# Rough training cost per job in GPU hours (Apple M2, 50k points), used only to split a sweep into
# shares of equal total work. Unknown methods count as 1.
COST_HOURS = {"igr": 11.4, "heatsdf": 4.3, "neatsdf": 3.7, "nsh": 1.2, "steik": 0.65, "hotspot": 0.5}


def plan_key(config_path, job, cfg) -> str:
    """Name of a job in a plan file: config name plus run directory relative to the runs root."""
    runs = ROOT / cfg.get("runs", "runs")
    return f"{Path(config_path).stem}:{job['run_dir'].relative_to(runs).as_posix()}"


def split_parts(jobs: list[dict], n_parts: int) -> list[int]:
    """Part (0-based) of every job: longest jobs first, each to the least-loaded part.
    Deterministic, so every machine computes the same split from the same config."""
    cost = [COST_HOURS.get(j["method"], 1.0) * (0.1 if j.get("qat") else 1.0) for j in jobs]
    load, part = [0.0] * n_parts, [0] * len(jobs)
    for i in sorted(range(len(jobs)), key=lambda i: (-cost[i], i)):
        k = min(range(n_parts), key=lambda k: (load[k], k))
        part[i] = k
        load[k] += cost[i]
    return part


def walk_key(item) -> tuple:
    """Order in which a share works through its jobs (2026-11-13). Only the order changes, never which share owns a
    job, so machines still never overlap. QAT jobs are grouped by the model they start from: all settings and the
    control of one source run together, sources of lower seed first (seed 0, then 1, then 2), then by shape and
    method. A share that stops early therefore leaves whole blocks, never a model with some settings missing.
    Jobs without a source (ordinary training) keep their config order and come first."""
    i, j = item
    if not j.get("source"):
        return (0, 0, "", "", "", i)
    src = Path(j["source"]).name
    m = re.search(r"_seed(\d+)", src)
    return (1, int(m.group(1)) if m else 0, j["shape"], j["method"], src, i)


def parse_part(text: str) -> tuple[int, int]:
    try:
        k, n = (int(x) for x in text.split("/"))
        assert 1 <= k <= n
    except Exception:
        sys.exit(f"--part must look like 2/6 (share 2 of 6), got {text!r}")
    return k, n


def status(job) -> str:
    rd = job["run_dir"]
    if (rd / "eval_done.json").exists():
        if all((d / "eval_done.json").exists() for d in job.get("snapshot_dirs", [])):
            return "done"
        return "trained"
    if (rd / "ckpt.pt").exists():
        return "trained"
    if any(rd.glob("resume_*.pt")):
        return "partial"
    if job.get("source") and not (job["source"] / "ckpt.pt").exists():
        return "waiting"
    return "todo"


# NSDFQ_MODE splits a job between machines: "train" trains (or resumes) and stops before any evaluation
# (GPU machines with few CPU cores), "eval" only evaluates runs whose training finished
# (ckpt.pt present) and skips the rest (CPU machines). Empty = both, as before.
MODE = os.environ.get("NSDFQ_MODE", "")
assert MODE in ("", "train", "eval"), f"NSDFQ_MODE must be train, eval or empty, got {MODE!r}"
# Several workers on one machine (--workers in run/cloud_session.py, 2026-11-12) all walk the same share and take the next
# job nobody holds. The lock that marks a job as taken lives on the machine's local disk, where flock works, because
# locks on a network drive mount are not reliable. Machines never share a job (PART/SHARED_PART), so a local lock suffices.
LOCAL_LOCKS = Path(os.environ.get("NSDFQ_LOCK_DIR", "/tmp/nsdfq_locks"))
EXTRA_DONE = "extra_done.json"   # written once evaluate_extra.py and evaluate_round3.py have finished
PROGRESS_EVERY_S = float(os.environ.get("NSDFQ_PROGRESS_S", 120))


def _last_line(path: Path) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            lines = [l.strip() for l in f.read().decode(errors="replace").splitlines() if l.strip()]
        return lines[-1] if lines else ""
    except OSError:
        return ""


def run_logged(cmd, log_path: Path, what: str = "") -> int:
    """Run cmd with its output in log_path. Every PROGRESS_EVERY_S, print the log's newest line
    so a long job shows signs of life in the console."""
    with open(log_path, "a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  $ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                return proc.wait(timeout=PROGRESS_EVERY_S)
            except subprocess.TimeoutExpired:
                line = _last_line(log_path)
                print(f"      {what} {(time.time() - t0) / 60:5.1f} min | {line[:110]}", flush=True)
            except KeyboardInterrupt:
                proc.terminate()
                raise


def run_job(job, cfg, device, dry_run=False) -> str:
    rd = job["run_dir"]
    py = sys.executable
    if job.get("source"):
        if not (job["source"] / "ckpt.pt").exists():
            return "WAITING (source run not trained yet)"
        train = [py, "scripts/train.py", "--qat-from", str(job["source"]), "--tag", job["tag"],
                 "--qat-bits", str(job["qat"]["bits"]), "--qat-scheme", job["qat"]["scheme"],
                 "--qat-steps-frac", str(job["qat"].get("steps_frac", 0.1)),
                 "--qat-lr-factor", str(job["qat"].get("lr_factor", 0.1))]
        if job["qat"].get("control"):
            train += ["--qat-control"]
    else:
        train = [py, "scripts/train.py", "--method", job["method"], "--shape", job["shape"],
                 "--points", str(job["density"])]
        if job["tag"]:
            train += ["--tag", job["tag"]]
        if cfg.get("smoke"):
            train += ["--smoke"]
        for k, v in job["overrides"].items():
            train += ["--set", f"{k}={json.dumps(v)}"]
    train += ["--device", device, "--runs", str(rd.parent.parent)]
    ev = job["eval"]
    evaluate = [py, "scripts/evaluate.py", str(rd), "--device", device,
                "--bits", *map(str, ev.get("bits", [32, 8, 6, 4])),
                "--schemes", *ev.get("schemes", ["per_tensor", "per_channel"]),
                "--mc-res", str(ev.get("mc_res", 256))]
    if "n_recon" in ev:
        evaluate += ["--n-recon", str(ev["n_recon"])]
    if dry_run:
        return "\n    " + " ".join(train) + "\n    " + " ".join(evaluate)

    rd.mkdir(parents=True, exist_ok=True)
    LOCAL_LOCKS.mkdir(parents=True, exist_ok=True)
    with open(LOCAL_LOCKS / f"{rd.parent.name}__{rd.name}.lock", "w") as local_lock:
        try:
            fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "BUSY (another worker on this machine is running this job)"
        return _run_locked(job, rd, ev, train, evaluate, device)


def _run_locked(job, rd, ev, train, evaluate, device) -> str:
    py = sys.executable
    with open(rd / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "BUSY (another process is running this job)"
        except OSError as e:  # filesystem without lock support (e.g. some network drives)
            print(f"warning: cannot lock {rd} ({e}); running without a lock", flush=True)
        if not (rd / "ckpt.pt").exists():
            if MODE == "eval":
                return "NOT TRAINED (eval-only mode, skipped)"
            print(f"      training ... (log: {rd / 'train.log'})", flush=True)
            if run_logged(train, rd / "train.log", "train") != 0:
                return f"TRAIN FAILED (see {rd / 'train.log'})"
        if MODE == "train":
            return "ok"
        for d in [rd] + job.get("snapshot_dirs", []):
            if (d / "eval_done.json").exists():
                continue
            if not (d / "ckpt.pt").exists():
                return f"SNAPSHOT MISSING ({d}); delete {rd / 'ckpt.pt'} to retrain"
            print(f"      evaluating {d.name} ...", flush=True)
            if run_logged([str(d) if a == str(rd) else a for a in evaluate], d / "eval.log", "eval ") != 0:
                return f"EVAL FAILED (see {d / 'eval.log'})"
        # eval: {extra: true} also runs the field checks of evaluate_extra.py and evaluate_round3.py on this
        # run right away, on the machine that trained it (no second pass, no two machines on one run).
        if ev.get("extra") and not (rd / EXTRA_DONE).exists():
            res = ["--mc-res", str(ev.get("mc_res", 256))] + (["--n-recon", str(ev["n_recon"])] if "n_recon" in ev else [])
            for cmd, log in (([py, "scripts/evaluate_extra.py", str(rd), "--device", device] + res, "eval_extra.log"),
                             ([py, "scripts/evaluate_round3.py", str(rd), "--checks", "own", "noise", "mc512",
                               "--device", device] + res, "eval_round3.log")):
                print(f"      field checks ({cmd[1]}) ...", flush=True)
                if run_logged(cmd, rd / log, "extra") != 0:
                    return f"FIELD CHECKS FAILED (see {rd / log})"
            (rd / EXTRA_DONE).write_text(json.dumps({"time": time.ctime()}))
    return "ok"


HELPER_MARK = ".helper"   # file a helper writes into a run directory it has taken


def helper_next(jobs, n_parts, k, m):
    """Next job for helper k of m, or None. The machines already running use --part i/n_parts and work
    through their share in index order. A helper takes jobs from the end of those shares, so the
    running machines find them done when they get there. Rules:
      - jobs are split between helpers by index (index % m), so two helpers never take the same job;
      - a running machine's position is its furthest job whose run directory exists without a helper mark;
      - a job is taken only if that machine needs at least twice the job's own cost to reach it;
      - of the eligible jobs, the one furthest from being reached goes first."""
    part = split_parts(jobs, n_parts)
    cost = [COST_HOURS.get(j["method"], 1.0) * (0.1 if j.get("qat") else 1.0) for j in jobs]
    best, best_lead = None, 0.0
    for p in range(n_parts):
        seq = [i for i in range(len(jobs)) if part[i] == p]
        pos = 0   # first job of this share the running machine has not started yet
        for q, i in enumerate(seq):
            rd = jobs[i]["run_dir"]
            if rd.exists() and not (rd / HELPER_MARK).exists():
                pos = q + 1
        for q in range(pos + 1, len(seq)):   # leave the machine's next job alone
            i = seq[q]
            if i % m != k - 1 or status(jobs[i]) == "done" or (jobs[i]["run_dir"] / HELPER_MARK).exists():
                continue
            lead = sum(cost[seq[r]] for r in range(pos, q))
            if lead > 2 * cost[i] and lead - cost[i] > best_lead:
                best, best_lead = i, lead - cost[i]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--index", type=int, help="run only this job (0-based), e.g. $SLURM_ARRAY_TASK_ID")
    ap.add_argument("--part", help="K/N: run only share K of N (split by estimated cost); one per machine")
    ap.add_argument("--plan", help="with --part: run the jobs a frozen plan (scripts/plan.py) gives this part")
    ap.add_argument("--pool", help="A-B/N: before --part, keep only shares A..B of N (2026-11-12), e.g. "
                    "--pool 1-9/15 --part k/M divides shares 1-9 of 15 of a group into any number M of shares")
    ap.add_argument("--helper", help="K/M: extra machine K of M that takes jobs from the end of the shares "
                    "being run by machines with --part i/N (give N with --parts); see helper_next()")
    ap.add_argument("--parts", type=int, help="with --helper: the N the running machines use in --part i/N")
    ap.add_argument("--list", action="store_true", help="list jobs and their status, then exit")
    ap.add_argument("--count", action="store_true", help="print the number of jobs, then exit")
    ap.add_argument("--shutdown", action="store_true", help="sudo shutdown -h now when done (cloud VMs)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    jobs = load_jobs(cfg)

    if args.count:
        print(len(jobs))
        return
    if args.helper:
        if not args.parts or args.part:
            sys.exit("--helper needs --parts N and no --part")
        k, m = parse_part(args.helper)
        (ROOT / "logs").mkdir(exist_ok=True)
        log_path = ROOT / "logs" / f"sweep_{Path(args.config).stem}_helper{k}of{m}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        n_ok = n_run = 0
        with open(log_path, "w") as log:
            while (i := helper_next(jobs, args.parts, k, m)) is not None:
                job, t0 = jobs[i], time.time()
                if not args.dry_run:
                    job["run_dir"].mkdir(parents=True, exist_ok=True)
                    (job["run_dir"] / HELPER_MARK).write_text(f"helper {k}/{m} {time.ctime()}\n")
                print(f"[helper {k}/{m}] job {i} {job['method']} {job['shape']} {job['density']} {job['tag']} "
                      f"starting, status {status(job)}", flush=True)
                st = run_job(job, cfg, args.device, args.dry_run)
                n_run += 1
                n_ok += st == "ok"
                line = f"[helper {k}/{m}] job {i} {job['method']:8s} {job['shape']:12s} {job['tag']:14s} {st}  ({(time.time() - t0) / 60:.1f} min)"
                print(line, flush=True)
                log.write(line + "\n")
                log.flush()
                if args.dry_run:
                    break
        print(f"helper {k}/{m}: no job left that the running machines will not reach first; {n_ok}/{n_run} ok. Log: {log_path}", flush=True)
        return
    in_part = [True] * len(jobs)
    if args.plan and not args.part:
        sys.exit("--plan needs --part")
    if args.pool:
        rng, n_pool = args.pool.split("/")
        a_, b_ = (int(x) for x in rng.split("-"))
        pool = [a_ - 1 <= p <= b_ - 1 for p in split_parts(jobs, int(n_pool))]
    else:
        pool = [True] * len(jobs)
    if args.part and args.pool:
        if args.plan:
            sys.exit("--plan cannot be combined with --pool")
        k, n = parse_part(args.part)
        idx = [i for i in range(len(jobs)) if pool[i]]
        sub = split_parts([jobs[i] for i in idx], n)
        mine = {i for i, p in zip(idx, sub) if p == k - 1}
        in_part = [i in mine for i in range(len(jobs))]
    elif args.pool:
        in_part = pool
    elif args.part:
        k, n = parse_part(args.part)
        if args.plan:
            plan = json.loads(Path(args.plan).read_text())
            if plan["n_parts"] != n:
                sys.exit(f"{args.plan} was made for {plan['n_parts']} parts, not {n}")
            mine = {key for key, p in plan["jobs"].items() if p == k}
            in_part = [plan_key(args.config, j, cfg) in mine for j in jobs]
        else:
            in_part = [p == k - 1 for p in split_parts(jobs, n)]
    if args.list:
        shown = [j for j, keep in zip(jobs, in_part) if keep]
        for i, j in sorted(enumerate(jobs), key=walk_key):  # in the order the share works through them
            if in_part[i]:
                print(f"{i:4d}  {status(j):8s} {j['method']:8s} {j['shape']:12s} {j['density']:>7d} {j['tag']}")
        counts = {}
        for j in shown:
            counts[status(j)] = counts.get(status(j), 0) + 1
        what = f"part {args.part}: {len(shown)} of {len(jobs)} jobs" if args.part else f"{len(jobs)} jobs"
        print(f"{what}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        return

    selected = [(i, j) for i, j in enumerate(jobs) if in_part[i]]
    if args.index is not None:
        if not 0 <= args.index < len(jobs):
            sys.exit(f"--index {args.index} out of range (0..{len(jobs) - 1})")
        selected = [(args.index, jobs[args.index])]
    else:
        selected.sort(key=walk_key)
        # NSDFQ_SKIP_METHODS / NSDFQ_ONLY_METHODS (comma lists, 2026-11-13): run/18 makes one pass without IGR and
        # then one with IGR only, so IGR comes last in every group. Only which jobs this call runs changes,
        # never which share owns a job.
        skip = {m for m in os.environ.get("NSDFQ_SKIP_METHODS", "").split(",") if m}
        only = {m for m in os.environ.get("NSDFQ_ONLY_METHODS", "").split(",") if m}
        selected = [(i, j) for i, j in selected if j["method"] not in skip and (not only or j["method"] in only)]

    (ROOT / "logs").mkdir(exist_ok=True)
    name = Path(args.config).stem + (f"_job{args.index}" if args.index is not None else "")
    if args.part and args.index is None:
        name += "_part" + args.part.replace("/", "of")
    log_path = ROOT / "logs" / f"sweep_{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    part = f" (part {args.part})" if args.part else ""
    print(f"{len(selected)} job(s) from {args.config}{part}; log: {log_path}", flush=True)
    n_ok = 0
    with open(log_path, "w") as log:
        for n_done, (i, job) in enumerate(selected):
            t0 = time.time()
            if not args.dry_run:
                print(f"[{n_done + 1}/{len(selected)} here] {job['method']} {job['shape']} {job['density']} "
                      f"{job['tag']} starting, status {status(job)}", flush=True)
            st = run_job(job, cfg, args.device, args.dry_run)
            n_ok += st == "ok"
            line = (f"[{n_done + 1}/{len(selected)} here] {job['method']:8s} {job['shape']:12s} {job['density']:>7d} "
                    f"{job['tag']:14s} {st}  ({(time.time() - t0) / 60:.1f} min)")
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
    print(f"done; {n_ok}/{len(selected)} ok. Log: {log_path}", flush=True)
    if args.shutdown and not args.dry_run:
        subprocess.run(["sudo", "shutdown", "-h", "now"])
    if not args.dry_run and n_ok < len(selected):
        sys.exit(1)


if __name__ == "__main__":
    main()
