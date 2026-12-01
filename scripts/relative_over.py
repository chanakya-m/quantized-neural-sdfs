"""Relative overestimation check (review of 2026-11-11, point 4).

The paper's Over share counts points with |f| > d + 0.005, an absolute margin. Far from the surface a gradient
norm slightly above one accumulates more than 0.005 once d is a few tenths, so the absolute share may mostly
measure a small slope excess. This script re-evaluates f on exactly the seeded point sets of nsdfq.metrics
(eval_points, seed 0) and reports, per set (volume, band0.01, band0.05):
  abs_over      share with |f| - d > 0.005 (the paper's metric, reproduced as a check)
  rel_over_e    share with |f| > (1 + e) d for e in 0.02, 0.05, 0.10, over points with d > D_FLOOR
  ratio_q10/50/90  quantiles of |f| / d over points with d > D_FLOOR
for every untagged, non-QAT main-benchmark model at 50k points (standard and ShapeNet shapes), at FP32 and at
4 bits per channel.

    python scripts/relative_over.py --runs runs_1111b/runs [--limit 2] [--out results/relative_over]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from evaluate_extra import MAIN_METHODS, MAIN_SHAPES, run_list  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.metrics import DIST_OVER_TOL, eval_points, mesh_distance  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402

D_FLOOR = 0.01
EPS = (0.02, 0.05, 0.10)
SETS = ("volume", "band0.01", "band0.05")
CONFIGS = [(32, "none"), (4, "per_channel")]
CUTOFF = 5.0


@torch.no_grad()
def field_values(model, x, batch=1 << 15):
    return torch.cat([model(x[i:i + batch]).reshape(-1) for i in range(0, x.shape[0], batch)])


def stats(f, d):
    f, d = f.abs().double(), d.double()
    ok = torch.isfinite(f)
    f, d = f[ok], d[ok]
    out = {"abs_over": float(((f - d) > DIST_OVER_TOL).double().mean()),
           "dist_mean": float((f - d).abs().mean())}
    m = d > D_FLOOR
    r = f[m] / d[m]
    for e in EPS:
        out[f"rel_over_{e:g}"] = float((r > 1 + e).double().mean())
    for q in (0.1, 0.5, 0.9):
        out[f"ratio_q{int(q * 100)}"] = float(torch.quantile(r.float(), q))
    out["n_floor"] = int(m.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs_1111b" / "runs")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "relative_over")
    args = ap.parse_args()
    torch.set_num_threads(4)
    runs = [r for r in run_list(args.runs, MAIN_METHODS, MAIN_SHAPES)
            if json.loads((r / "config.json").read_text())["n_points"] == 50000]
    if args.limit:
        runs = runs[: args.limit]
    rows_path = args.out.with_suffix(".jsonl")
    done = set()
    if rows_path.exists():
        for ln in rows_path.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["run"], r["bits"], r["scheme"], r["set"]))
    cache = {}
    for run in runs:
        key = str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
        if all((key, b, s, st) in done for b, s in CONFIGS for st in SETS):
            continue
        ckpt, base = load_run(run, "cpu")
        shape = ckpt["shape"]
        if shape not in cache:
            sh = get_shape(shape, args.data)
            gt_pts, _ = sh.ground_truth()
            pts = eval_points(gt_pts)
            cache[shape] = {s: (pts[s], torch.from_numpy(mesh_distance(sh.mesh(), pts[s].numpy())).float())
                            for s in SETS}
        stored = {(r["bits"], r["scheme"]): r for r in map(json.loads, (run / "results.jsonl").read_text().splitlines())}
        floor = json.loads((ROOT / args.data / shape / "floor.json").read_text())["cd_l1"]
        fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        for bits, scheme in CONFIGS:
            model = base
            if bits < 32:
                q_sd, _ = quantize_state_dict(fp_sd, bits, scheme)
                model = copy.deepcopy(base)
                model.net.load_state_dict(q_sd)
                model.eval()
            st = stored.get((bits, scheme), {})
            for s in SETS:
                x, d = cache[shape][s]
                row = {"run": key, "method": ckpt["method"], "shape": shape, "bits": bits, "scheme": scheme,
                       "set": s, **stats(field_values(model, x), d),
                       "stored_abs_over": st.get(f"dist_{s}_over_frac"), "stored_dist_mean": st.get(f"dist_{s}_mean"),
                       "fp_xfl": stored.get((32, "none"), {}).get("cd_l1", np.nan) / floor}
                with open(rows_path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            print(key, bits, scheme, flush=True)
    summarize(rows_path, args.out)


def summarize(rows_path, out):
    df = pd.read_json(rows_path, lines=True)
    df["check_abs"] = (df["abs_over"] - df["stored_abs_over"]).abs()
    df["check_dist"] = (df["dist_mean"] - df["stored_dist_mean"]).abs()
    df.to_csv(out.with_suffix(".csv"), index=False)
    cols = ["abs_over"] + [f"rel_over_{e:g}" for e in EPS] + ["ratio_q10", "ratio_q50", "ratio_q90"]
    lines = [f"Relative overestimation. Points with d <= {D_FLOOR} are left out of rel_over and ratio quantiles.",
             f"abs_over = share with |f| - d > {DIST_OVER_TOL} (all points). Medians over passing models "
             f"(FP32 Chamfer <= {CUTOFF}x floor), 50k points, standard + ShapeNet shapes.",
             f"Reproduction check vs stored metrics: max |abs_over diff| {df.check_abs.max():.2e}, "
             f"max |dist_mean diff| {df.check_dist.max():.2e}", ""]
    ok = df[df.fp_xfl <= CUTOFF]
    for (bits, scheme), g in ok.groupby(["bits", "scheme"], sort=False):
        for s in SETS:
            t = g[g.set == s].groupby("method")[cols].median()
            t["n"] = g[g.set == s].groupby("method").size()
            t = t.reindex([m for m in MAIN_METHODS if m in t.index])
            lines += [f"== {bits} {scheme} | {s} ==", t.to_string(float_format=lambda v: f"{v:.3f}"), ""]
    out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
