"""Two small analyses from the review of 2026-11-10 (no meshing; minutes on the Mac).

    python scripts/round3_small.py            (default: the full analysis stack; checkpoints from the first root that has them)

1. Displacement identity. Near the zero level set a change delta f of the field moves the surface by about
   delta f / |grad f|. For every passing model and baseline setting we compare the predicted displacement,
   mean |f_q - f| on B_0 divided by the model's FP32 gradient norm on B_0, with the measured increase of the
   Chamfer distance, cd_l1(q) - cd_l1(FP32). Reports the Spearman correlation and the median ratio per method,
   and the FP32 gradient norm at the surface per method (a norm above one shrinks displacement for a given
   value change).
2. Sample size of the FP32-change check. |f_q - f| averaged over n = 100, 1000, 10000 near-surface samples
   (B_0.01, fixed seed) for the 50k-point models at 8/6/4 bits per channel and per tensor; AUC for tracing
   damage (st_wrong_frac up by > 5 points, from results_extra.jsonl) within each setting, against n.
Writes results/paper_numbers_round3_small.txt.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import ckpt_path, load_run  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.metrics import eval_points  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from paper_figures import CUTOFF, METHODS, auc, load  # noqa: E402
from paper_round2 import load_extra  # noqa: E402

STACK = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
         "runs_1113/runs"] + [f"runs_b{i}/runs" for i in range(1, 8)]
SETTINGS = [(8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
            (4, "per_tensor"), (4, "per_channel")]


@torch.no_grad()
def field_on(model, x):
    return torch.cat([model(x[i:i + (1 << 15)]).reshape(-1).float().cpu() for i in range(0, len(x), 1 << 15)])


def displacement(df, x, p):
    d = x[(x.fp_xfl <= CUTOFF) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])].copy()
    fp = df[df.bits >= 32].set_index("run")
    d["gn0"] = d.run.map(fp["eik_band0.0_gradnorm_mean"])
    d["cd_fp"] = d.run.map(fp["cd_l1"])
    d["pred"] = d["diff_band0.0_mean"] / d.gn0
    d["meas"] = d.cd_l1 - d.cd_fp
    ok = d.meas > 0
    p("\nDisplacement identity, pred = mean|f_q - f| on B_0 / |grad f|_FP32, meas = cd_l1(q) - cd_l1(FP32):")
    p(f"  all settings: Spearman(pred, meas) = {spearmanr(d.pred[ok], d.meas[ok]).statistic:.2f} (n={ok.sum()}); "
      f"median meas/pred = {(d.meas[ok] / d.pred[ok]).median():.2f}")
    for b, s in SETTINGS:
        g = d[(d.bits == b) & (d.scheme == s) & ok]
        p(f"  {b} {s}: rho={spearmanr(g.pred, g.meas).statistic:.2f} median meas/pred={(g.meas / g.pred).median():.2f} n={len(g)}")
    p("  per method: FP32 |grad f| on B_0 (median), rho, median meas/pred")
    for m in METHODS:
        g = d[(d.method == m) & ok]
        p(f"    {m}: gradnorm={g.gn0.median():.3f} rho={spearmanr(g.pred, g.meas).statistic:.2f} "
          f"meas/pred={(g.meas / g.pred).median():.2f} n={len(g)}")
    # value change needed per unit Chamfer increase, per method: is NSH's robustness a value-change story?
    g4 = d[(d.bits == 4) & (d.scheme == "per_channel")]
    p("  4 per channel, median mean|f_q - f| on B_0 per method (x1e-3): " + " ".join(
        f"{m}={1000 * g4[g4.method == m]['diff_band0.0_mean'].median():.2f}" for m in METHODS))


def find_ckpt(roots, run, method):
    for root in roots:
        for rd in (Path(root) / Path(run).relative_to("runs"), Path(root) / method / Path(run).name):
            if ckpt_path(rd).exists():
                return rd
    raise FileNotFoundError(run)


def sample_size(df, x, runs, p, device):
    ex = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])]
    ex = ex.set_index(["run", "bits", "scheme"])
    rows = []
    done = set()
    for key, r in ex.iterrows():
        run = key[0]
        if run in done:
            continue
        done.add(run)
        rd = find_ckpt(runs, run, r.method)
        ckpt, base = load_run(rd, device)
        shape = get_shape(ckpt["shape"], "data/processed")
        gt_pts, _ = shape.ground_truth()
        pts = eval_points(gt_pts, n=10000, seed=1)["band0.01"].to(device)
        f0 = field_on(base, pts)
        sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        for b, s in SETTINGS:
            if (run, b, s) not in ex.index:
                continue
            q_sd, _ = quantize_state_dict(sd, b, s)
            q = copy.deepcopy(base)
            q.net.load_state_dict(q_sd)
            dfl = (field_on(q, pts) - f0).abs()
            row = {"run": run, "method": r.method, "bits": b, "scheme": s, "rel_cd_l1": ex.loc[(run, b, s)]["rel_cd_l1"],
                   "tracing": ex.loc[(run, b, s)]["rel_st_wrong_frac"] > 0.05,
                   "surface": ex.loc[(run, b, s)]["rel_cd_l1"] > 2}
            for n in (100, 1000, 10000):
                row[f"diff{n}"] = dfl[:n].mean().item()
            rows.append(row)
        print(f"  {run}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results" / "diff_sample_size.csv", index=False)
    p("\nFP32-change check against sample size: AUC for tracing / surface damage within each setting (50k models)")
    for b, s in SETTINGS:
        g = t[(t.bits == b) & (t.scheme == s)]
        p(f"  {b} {s} (n={len(g)}, tracing-damaged {int(g.tracing.sum())}, surface-damaged {int(g.surface.sum())}): " + "  ".join(
            f"n={n}: {auc(g[f'diff{n}'], g.tracing):.2f}/{auc(g[f'diff{n}'], g.surface):.2f}" for n in (100, 1000, 10000)))
    p("Spearman correlation with the Chamfer ratio within each setting, 100 against 10000 samples (all models | "
      "mean within methods with at least four models):")
    diffs = []
    for b, s in SETTINGS:
        g = t[(t.bits == b) & (t.scheme == s)]
        vals = []
        for n in (100, 10000):
            pooled = spearmanr(g[f"diff{n}"], g.rel_cd_l1).statistic
            w = [(len(h), spearmanr(h[f"diff{n}"], h.rel_cd_l1).statistic) for _, h in g.groupby("method") if len(h) >= 4]
            within = sum(k * r for k, r in w) / sum(k for k, _ in w)
            vals.append((pooled, within))
        diffs += [abs(vals[0][0] - vals[1][0]), abs(vals[0][1] - vals[1][1])]
        p(f"  {b} {s} (n={len(g)}): 100: {vals[0][0]:.3f} | {vals[0][1]:.3f}   10000: {vals[1][0]:.3f} | {vals[1][1]:.3f}")
    p(f"  largest change of a correlation from 10000 to 100 samples: {max(diffs):.3f}")
    p("  rank correlation of the 100-sample and 10000-sample means over all rows: "
      f"{spearmanr(t.diff100, t.diff10000).statistic:.3f}; median |diff100/diff10000 - 1| = "
      f"{(t.diff100 / t.diff10000 - 1).abs().median():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=STACK)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    roots = [str(ROOT / r) for r in args.runs]
    df = load(roots)
    x = load_extra(roots)
    L = []
    p = L.append
    displacement(df, x, p)
    sample_size(df, x, roots, p, torch.device(args.device))
    out = ROOT / "results" / "paper_numbers_round3_small.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()
