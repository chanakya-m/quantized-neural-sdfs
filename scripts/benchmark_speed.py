"""Time a few training steps of each method at its full published settings and
project the time for a complete run on this machine.

    python scripts/benchmark_speed.py --shape bunny --points 50000 --device auto
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.methods import Run, all_methods, get_method  # noqa: E402

# Shrink only the step counts; batch sizes and networks stay at full size.
SHORT = {
    "igr": {"steps": 30},
    "steik": {"steps": 30},
    "hotspot": {"steps": 30},
    "nsh": {"steps": 30},
    "heatsdf": {"heat_epochs": 1, "heat_steps_per_epoch": 30, "sdf_epochs": 1, "sdf_steps_per_epoch": 30},
    "neatsdf": {"steps_per_epoch": 2},  # 30 epochs x 2 steps: every phase and grid refinement
}


def full_steps(name, cfg):
    if name == "heatsdf":
        return {"heat": cfg["heat_epochs"] * cfg["heat_steps_per_epoch"],
                "sdf": cfg["sdf_epochs"] * cfg["sdf_steps_per_epoch"]}
    if name == "neatsdf":
        return {"": cfg["epochs"] * cfg["steps_per_epoch"]}
    return {"": cfg["steps"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="bunny")
    ap.add_argument("--points", type=int, default=50000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--methods", nargs="+", default=all_methods())
    ap.add_argument("--out", default="results/speed.json")
    args = ap.parse_args()
    device = pick_device(args.device)
    pts, nrm = get_shape(args.shape).pointcloud(args.points)
    report = {"device": str(device), "shape": args.shape, "points": args.points, "methods": {}}
    for name in args.methods:
        m = get_method(name)
        full_cfg = m.default_config()
        cfg = m.config(SHORT[name])
        run = Run(None, log_every=1)
        t0 = time.time()
        m.train(pts, nrm, cfg, device, run)
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.time() - t0
        # Per-stage step time from log timestamps, skipping the first steps (warm-up, setup).
        proj, per = 0.0, {}
        for stage, n_full in full_steps(name, full_cfg).items():
            rows = [r for r in run.rows if r["stage"] == stage]
            a, b = rows[min(5, len(rows) - 2)], rows[-1]
            dt = (b["elapsed_s"] - a["elapsed_s"]) / max(1, b["step"] - a["step"])
            per[stage or "main"] = dt
            proj += dt * n_full
        report["methods"][name] = {"sec_per_step": per, "projected_full_run_min": proj / 60,
                                   "benchmark_wall_s": wall}
        print(f"{name:8s} " + " ".join(f"{k}={v * 1000:.0f}ms/step" for k, v in per.items())
              + f"  -> full run ~{proj / 60:.0f} min on {device}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
