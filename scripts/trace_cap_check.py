"""Is tunnelling a step-limit artifact? (review of 2026-11-11, point 5.)

    python scripts/trace_cap_check.py --runs-root runs_1111b/runs --methods nsh --configs 32:none 8:per_channel \
        4:per_channel --caps 256 2048
    python scripts/trace_cap_check.py --runs-root runs_1111b/runs --configs 32:none --caps 256   # every method

Same rays, sign rule and tracer as scripts/evaluate_extra.py (nsdfq/spheretrace.py), but each ray that has a
zero crossing of the field (the field's own surface) is classified by how the tracer ends:
  ok         hit within 0.01 of the first crossing
  overshoot  hit more than 0.01 beyond the first crossing (stepped through a part of the surface)
  exited     left the box without a hit although the field has a crossing (stepped over every crossing)
  cap        still marching when the step limit ran out (counted as tunnelling by the paper's metric)
  early      hit more than 0.01 before the crossing (not tunnelling)
tunnel = overshoot + exited + cap, which equals st_tunnel_frac. Also reports the field's overestimation of the
distance to its own crossing along tunnelling rays at the last sample before the crossing was passed.
Writes one JSON row per (run, config, cap) to results/tracing_cap.jsonl (rows already present are skipped).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from evaluate_extra import Oriented, build, outside_sign  # noqa: E402
from nsdfq import records  # noqa: E402
from nsdfq import spheretrace as st  # noqa: E402
from paper_figures import CUTOFF  # noqa: E402

TOL = st.DEPTH_TOL


def classify(field, o, d, t0, t1, device, cap):
    t_st, steps, conv = st.sphere_trace(field, o, d, t0, t1, device, max_steps=cap)
    t_own = st.first_crossing(field, o, d, t0, t1, device)
    in_box = np.isfinite(t0)
    own = np.isfinite(t_own) & in_box
    hit = np.isfinite(t_st)
    fin = lambda t: np.where(np.isfinite(t), t, 0.0)  # noqa: E731
    gap = fin(t_st) - fin(t_own)
    cls = {
        "ok": own & hit & (np.abs(gap) <= TOL),
        "overshoot": own & hit & (gap > TOL),
        "early": own & hit & (gap < -TOL),
        "exited": own & ~hit & conv,
        "cap": own & ~hit & ~conv,
    }
    n_own = max(int(own.sum()), 1)
    out = {f"{k}_frac": float(v.sum() / n_own) for k, v in cls.items()}
    out["tunnel_frac"] = out["overshoot_frac"] + out["exited_frac"] + out["cap_frac"]
    out["cap_all_frac"] = float((~conv & in_box).sum() / max(int(in_box.sum()), 1))
    out["n_own"] = int(own.sum())
    out["steps_mean_own"] = float(steps[own].mean())
    out["steps_p99_own"] = float(np.percentile(steps[own], 99)) if own.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs_1111b/runs")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--configs", nargs="+", default=["32:none"])
    ap.add_argument("--caps", nargs="+", type=int, default=[256])
    ap.add_argument("--n-points", type=int, default=50000)
    ap.add_argument("--limit", type=int, default=0, help="at most this many runs per method")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(ROOT / "results" / "tracing_cap.jsonl"))
    a = ap.parse_args()
    from evaluate_extra import run_list
    runs = run_list(ROOT / a.runs_root)
    keep = []
    for r in runs:
        c = json.loads((r / "config.json").read_text())
        if a.methods and c["method"] not in a.methods:
            continue
        if a.n_points and c["n_points"] != a.n_points:
            continue
        rows = records.read_rows(r / "results.jsonl") if (r / "results.jsonl").exists() else []
        fp = [x for x in rows if x["bits"] >= 32]
        if not fp or fp[-1]["cd_l1"] / fp[-1]["floor_cd_l1"] > CUTOFF:
            continue
        keep.append(r)
    if a.limit:  # at most `limit` runs per method
        per = {}
        for r in keep:
            per.setdefault(r.parent.name, []).append(r)
        keep = [rs[i] for i in range(a.limit) for rs in per.values() if i < len(rs)]  # round robin
    done = {(r["run"], r["bits"], r["scheme"], r["cap"]) for r in records.read_rows(a.out)} \
        if Path(a.out).exists() else set()
    device = torch.device(a.device)
    o, d = st.camera_rays()
    t0, t1, _ = st.box_interval(o, d)
    cfgs = [(int(s.split(":")[0]), s.split(":")[1]) for s in a.configs]
    print(f"{len(keep)} runs x {len(cfgs)} configs x {len(a.caps)} caps", flush=True)
    for run in keep:
        key = str(run.relative_to(ROOT))
        todo = [(b, s, c) for b, s in cfgs for c in a.caps if (key, b, s, c) not in done]
        if not todo:
            continue
        ckpt, base = load_run(run, device)
        fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        sign = outside_sign(base, device)
        for b, s, cap in todo:
            t = time.time()
            model, _ = build(base, fp_sd, b, s)
            res = classify(Oriented(model, sign), o, d, t0, t1, device, cap)
            row = {"run": key, "method": ckpt["method"], "shape": ckpt["shape"], "n_points": ckpt["n_points"],
                   "bits": b, "scheme": s, "cap": cap, **res, "seconds": round(time.time() - t, 1)}
            records.append(row, a.out)
            print(f"{key} {b} {s} cap={cap} tunnel={res['tunnel_frac']:.3f} (over {res['overshoot_frac']:.3f} "
                  f"exit {res['exited_frac']:.3f} cap {res['cap_frac']:.4f}) steps p99={res['steps_p99_own']:.0f} "
                  f"({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
