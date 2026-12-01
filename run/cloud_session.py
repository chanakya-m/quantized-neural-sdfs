#!/usr/bin/env python3
"""Run one step of the sweep on a cloud GPU session whose results live on a mounted network drive.

    python run/cloud_session.py --step all --drive-dir /mnt/drive/nsdfq --code-dir /tmp/quantized-neural-sdfs \
        [--part 2/6] [--workers 2]

What it does, in order:
  1. Unpacks the code bundle <drive-dir>/nsdfq_bundle.tgz (made with `bash run/pack.sh`) into --code-dir whenever a
     new bundle was uploaded. The old code folder is moved aside, never deleted.
  2. Links runs/, results/ and logs/ in the code folder to <drive-dir>, so a disconnect loses nothing. Finished work
     is skipped on the next run and unfinished training resumes from its last checkpoint.
  3. Installs requirements.txt without its torch pin (the session's own torch build matches its GPU driver; every
     result row records the torch version used).
  4. Runs the step with --workers worker processes on the one GPU. Workers share --part and each takes the next job
     that nobody holds. Ctrl-C stops all workers cleanly.

Splitting the work over several sessions: give every session the same N and a different k in --part k/N, all writing
to the same drive folder. No two sessions may run the same k at the same time. Without --part a step runs every job,
so then only one session may run.
"""
import argparse
import collections
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

STEPS = {
    "smoke": "python scripts/smoke_all.py --device cuda",
    "all": "bash run/7_all.sh",
    "main": "bash run/3_main.sh",
    "ablation": "bash run/4_ablation.sh",
    "qat": "bash run/5_qat.sh",
    "shapenet": "bash run/9_shapenet.sh",
    "analyze": "bash run/6_analyze.sh",
    "status": "bash run/status.sh",
    "round2": "bash run/11_round2.sh",
    "latency": "bash run/12_latency.sh",
    "fgrid": "bash run/13_fgrid.sh",
    "more": "bash run/14_more_models.sh",
    "round3": "bash run/15_round3.sh",
    "qat_all": "bash run/16_qat_all.sh",
    "qat_settings": "bash run/18_qat_settings.sh",
    "qat_eval": "bash run/19_qat_eval.sh",
    "seeds_more": "bash run/17_seeds_more.sh",
}
SINGLE_PROCESS = {"smoke", "analyze", "status", "latency"}
DEFAULT_CONFIGS = "qat qat_control qat_all seeds_more qat_ablation qat_seeds igr_normals"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, **kw)


def unpack_bundle(drive_dir: Path, code_dir: Path):
    bundle = drive_dir / "nsdfq_bundle.tgz"
    if not bundle.exists():
        sys.exit(f"upload nsdfq_bundle.tgz to {drive_dir} first (bash run/pack.sh makes it)")
    st = bundle.stat()
    stamp = f"{st.st_size}-{int(st.st_mtime)}"
    stamp_file = code_dir / ".bundle_stamp"
    old = stamp_file.read_text() if stamp_file.exists() else None
    if code_dir.exists() and old != stamp:
        aside = code_dir.parent / f"old_code_{int(time.time())}"
        code_dir.rename(aside)
        print(f"new bundle: old code moved to {aside}")
    if not code_dir.exists():
        sh(f'tar xzf "{bundle}" -C "{code_dir.parent}"', check=True)
        stamp_file.write_text(stamp)


def link_outputs(drive_dir: Path, code_dir: Path):
    for d in ["runs", "results", "logs"]:
        target = drive_dir / d
        target.mkdir(parents=True, exist_ok=True)
        local = code_dir / d
        if local.is_symlink():
            continue
        if local.exists():
            # keep anything the bundle brought along, without overwriting what is already on the drive
            sh(f'cp -rn "{local}/." "{target}/"', check=True)
            aside = code_dir / f".{d}_from_bundle"
            local.rename(aside)
        local.symlink_to(target)


def install_requirements(code_dir: Path):
    req = (code_dir / "requirements.txt").read_text().splitlines()
    tmp = code_dir / ".req_no_torch.txt"
    tmp.write_text("\n".join(l for l in req if not l.startswith("torch==")) + "\n")
    sh(f'{sys.executable} -m pip install -q -r "{tmp}"', check=True)
    sh(f'{sys.executable} -c "import torch, igl; print(\'torch\', torch.__version__, \'cuda\', '
       f'torch.cuda.is_available())"')


def run_workers(cmd, env, workers, log_dir: Path):
    stamp = time.strftime("%m%d_%H%M")
    logs = [log_dir / f"worker_{stamp}_{j}of{workers}.log" for j in range(1, workers + 1)]
    procs = []
    try:
        for j, lg in enumerate(logs, start=1):
            procs.append(subprocess.Popen(cmd, shell=True, env=env, stdout=open(lg, "w"), stderr=subprocess.STDOUT,
                                          start_new_session=True))
            print(f"worker {j}/{workers} started, log {lg}", flush=True)
            if j < workers:
                time.sleep(5)  # stagger so the workers do not all start the same job at once
        last_print = time.time()
        while any(p.poll() is None for p in procs):
            time.sleep(5)
            if time.time() - last_print < 120:
                continue
            last_print = time.time()
            gpu = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
                                 shell=True, capture_output=True, text=True).stdout.strip()
            print(time.strftime("%H:%M"), "GPU", gpu, flush=True)
            for j, lg in enumerate(logs, start=1):
                last = [l for l in lg.read_text().splitlines() if "here]" in l or "====" in l][-1:]
                print(f"  worker {j}: {last[0][:150] if last else '(starting)'}", flush=True)
        print("all workers finished, exit codes", [p.returncode for p in procs])
        seen = {}
        for lg in logs:
            for l in lg.read_text().splitlines():
                m = re.match(r"\[\d+/\d+ here\] +(\S+) +(\S+) +\d+ +(\S+) +(.+?)  \(([\d.]+) min\)$", l)
                if m and not m.group(4).startswith("BUSY"):
                    st = ("trained or evaluated now" if m.group(4) == "ok" and float(m.group(5)) > 0 else
                          "already done" if m.group(4) == "ok" else m.group(4).split(" (")[0])
                    seen[m.group(1, 2, 3)] = st
        print("jobs in this part:", dict(collections.Counter(seen.values())))
        print("WAITING jobs start once their source model exists: run this step again later with the same --part.")
        return max((p.returncode or 0) for p in procs)
    except KeyboardInterrupt:
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)  # the sweep stops cleanly; training resumes from its checkpoint
        time.sleep(30)
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        print("stopped all workers")
        return 130


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="all", choices=sorted(STEPS))
    ap.add_argument("--part", default="", help='share of the work, e.g. "2/6"; empty runs every job')
    ap.add_argument("--configs", default=DEFAULT_CONFIGS, help="job groups for the qat_settings step")
    ap.add_argument("--shared-pool", default="", help="restrict shared job groups to a portion, e.g. 1-9/15")
    ap.add_argument("--helper", default="", help='extra session taking jobs from the end of the running shares, e.g. "1/4"')
    ap.add_argument("--help-parts", default="6", help="with --helper: the N of the running sessions' --part k/N")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--drive-dir", type=Path, required=True, help="mounted folder that holds the bundle and outputs")
    ap.add_argument("--code-dir", type=Path, required=True, help="local folder the bundle is unpacked to")
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    args.drive_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("nvidia-smi"):
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    else:
        print("no GPU found")
    unpack_bundle(args.drive_dir, args.code_dir)
    link_outputs(args.drive_dir, args.code_dir)
    os.chdir(args.code_dir)
    if not args.skip_install:
        install_requirements(args.code_dir)

    cmd = STEPS[args.step]
    env = dict(os.environ, PYTHON="python", DEVICE="cuda", PART=args.part, CONFIGS=args.configs,
               SHARED_POOL=args.shared_pool, HELPER=args.helper, HELP_PARTS=args.help_parts)
    who = f"(helper {args.helper})" if args.helper else f"(part {args.part})" if args.part else "(all jobs)"
    print("running:", cmd, who, f"with {args.workers} worker(s)", flush=True)
    if args.workers <= 1 or args.step in SINGLE_PROCESS:
        sys.exit(subprocess.run(cmd, shell=True, env=env).returncode)
    sys.exit(run_workers(cmd, env, args.workers, args.code_dir.parent))


if __name__ == "__main__":
    main()
