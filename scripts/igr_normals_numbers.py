"""IGR with normals against IGR without normals on the 15 shape-density pairs of the main benchmark (2026-11-18).

    python scripts/igr_normals_numbers.py [--runs <roots, later win>]

Per model: FP32 Chamfer / floor (failure cutoff as in the main analysis) and the degradation relative to its own FP32
at every PTQ setting. Per setting: medians over the passing models of each variant, and the paired ratio
(with normals / without) over the pairs where both pass, with a bootstrap interval over pairs.
Writes results/igr_normals_numbers.txt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import CONFIGS, CUTOFF, load  # noqa: E402

RUNS = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
        "runs_1113/runs"] + [f"runs_b{i}/runs" for i in range(1, 8)]
METRICS = [("rel_cd_l1", "Chamfer"), ("rel_dist_band0.01_mean", "dist err near"),
           ("rel_eik_band0.01_mean", "Eikonal near"), ("rel_dist_volume_mean", "dist err volume")]
PAIRS = [(s, n) for s in ["armadillo", "bunny", "cow", "dragon", "teapot"] for n in (10000, 50000)] + \
        [(s, 50000) for s in ["sn_sofa", "sn_display", "sn_phone", "sn_table", "sn_lamp"]]


def boot_ratio(a, b, rng, n=5000):
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    return np.percentile(np.median(a[idx] / b[idx], axis=1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=RUNS)
    args = ap.parse_args()
    df = load([str(ROOT / r) for r in args.runs if (ROOT / r).exists()])
    d = df[(df["method"] == "igr") & ~df["is_qat"] & df["variant"].isin(["", "normals"])]
    d = d[[(s, n) in PAIRS for s, n in zip(d["shape"], d["n_points"])]]
    rng = np.random.default_rng(0)
    L = []
    p = L.append
    p(f"roots {args.runs}")
    fp = d[d["bits"] >= 32]
    p("\nFP32 Chamfer / floor per pair (without | with normals), * = fails (> %.0fx floor);"
      " near-surface Eikonal residual and distance error at FP32" % CUTOFF)
    tab = {}
    for s, n in PAIRS:
        row = []
        for v in ["", "normals"]:
            g = fp[(fp["shape"] == s) & (fp["n_points"] == n) & (fp["variant"] == v)]
            if len(g):
                r = g.iloc[-1]
                tab[(s, n, v)] = r
                row.append(f"{r['xfl']:6.2f}{'*' if r['xfl'] > CUTOFF else ' '} eik {r['eik_band0.01_mean']:.3f} "
                           f"dist {r['dist_band0.01_mean']:.2e}")
            else:
                row.append(f"{'missing':>36s}")
        p(f"  {s:10s} {n:6d}  {row[0]}  |  {row[1]}")
    for v, name in [("", "without"), ("normals", "with")]:
        g = fp[fp["variant"] == v]
        ok = g[g["xfl"] <= CUTOFF]
        p(f"  {name} normals: {len(g)} models, {len(g) - len(ok)} fail; passing medians: Chamfer/floor "
          f"{ok['xfl'].median():.2f}, eik near {ok['eik_band0.01_mean'].median():.3f}, "
          f"eik volume {ok['eik_volume_mean'].median():.3f}, dist near {ok['dist_band0.01_mean'].median():.2e}")
    for metric, label in METRICS:
        p(f"\n== {label} ({metric}), relative to each model's FP32: median without | with normals (n passing);"
          " paired ratio with/without over pairs where both pass [95% CI]")
        for b, sch in CONFIGS:
            q = d[(d["bits"] == b) & (d["scheme"] == sch) & (d["fp_xfl"] <= CUTOFF)]
            a = q[q["variant"] == ""].set_index(["shape", "n_points"])[metric]
            w = q[q["variant"] == "normals"].set_index(["shape", "n_points"])[metric]
            a, w = a[~a.index.duplicated(keep="last")], w[~w.index.duplicated(keep="last")]
            both = a.index.intersection(w.index)
            ratio = (w[both] / a[both]).median() if len(both) else np.nan
            lo, hi = boot_ratio(w[both].values, a[both].values, rng) if len(both) > 2 else (np.nan, np.nan)
            p(f"  {b} {sch:11s} {a.median():8.2f} ({len(a):2d}) | {w.median():8.2f} ({len(w):2d})   "
              f"paired {ratio:6.2f} [{lo:.2f}, {hi:.2f}] over {len(both)}")
            # 2026-11-25: the shape is the unit. One ratio per shape (geometric mean over its densities), the
            # count above one with an exact two-sided sign test, and the distribution-free interval [x(1), x(n)]
            lr = np.log(w[both] / a[both]).groupby(level="shape").mean()
            if len(lr) >= 3:
                from scipy.stats import binomtest
                k, n = int((lr > 0).sum()), len(lr)
                cov = 1 - 2 * 0.5 ** n
                p(f"      per shape (n={n}): median {np.exp(lr.median()):.2f}, range [{np.exp(lr.min()):.2f}, "
                  f"{np.exp(lr.max()):.2f}] ({100 * cov:.1f}% order-statistic interval), above 1 on {k} of {n}, "
                  f"sign test p={binomtest(k, n, 0.5).pvalue:.3f}")
    out = ROOT / "results" / "igr_normals_numbers.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
