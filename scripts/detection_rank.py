"""Detection without damage labels (decided 2026-11-12): rank correlations instead of AUCs.

    python scripts/detection_rank.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs

The paper no longer labels models damaged or undamaged. A check is judged by how well its score orders the
quantized models by the harm they actually took, within one PTQ setting (so bit width does not enter):
  targets  rel_cd_l1           Chamfer ratio to own full precision
           rel_st_wrong_frac   rise in wrong sphere-traced pixels (against the true surface)
           rel_st_tunnel_frac  rise in rays that tunnel through the field's own surface
  checks   eik_band0.01_mean (absolute Eikonal residual), rel_eik_band0.01_mean (its ratio to full precision),
           diff_band0.01_mean (mean |f_q - f| on the near-surface samples)
Pooled Spearman over all passing models of the setting, and a within-method Spearman: the mean of the per-method
correlations (methods with at least MIN_N models), weighted by model count, which cannot use differences between
methods. 95% percentile bootstrap intervals resample models within the setting.

Also printed: the same pooled correlation with the check computed on 100 and on 10,000 near-surface samples
(results/diff_sample_size.csv), the relation of surface and field ratios without thresholds, the relation of
own-surface tunnelling and the Chamfer ratio, and the worst case at 8 bits with the output layer in FP32.
Writes results/detection_rank.txt and .csv and paper/tables/detection_rank.tex.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import CUTOFF, NAME  # noqa: E402
from paper_round2 import load_extra  # noqa: E402

SETTINGS = [(8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
            (4, "per_tensor"), (4, "per_channel")]
CHECKS = [("eik_band0.01_mean", "Eik abs"), ("rel_eik_band0.01_mean", "Eik/FP32"),
          ("diff_band0.01_mean", "|f_q-f|")]
TARGETS = [("rel_cd_l1", "Chamfer ratio"), ("rel_st_wrong_frac", "wrong pixels"),
           ("rel_st_tunnel_frac", "own tunnelling")]
MIN_N = 4
N_BOOT = 1000


def rho(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return spearmanr(a, b).statistic


def within(s, t, g):
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        if m.sum() >= MIN_N:
            r = rho(s[m], t[m])
            if np.isfinite(r):
                num += r * m.sum()
                den += m.sum()
    return num / den if den else np.nan


def cluster_idx(c, rng):
    """Row indices of one bootstrap draw that resamples clusters (shapes) with replacement (2026-11-25)."""
    u = np.unique(c)
    pick = rng.choice(u, len(u))
    return np.concatenate([np.flatnonzero(c == k) for k in pick])


def boot(fn, s, t, g, seed=0, c=None):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(N_BOOT):
        i = cluster_idx(c, rng) if c is not None else rng.integers(0, len(s), len(s))
        v = fn(s[i], t[i], g[i])
        if np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if len(vals) > N_BOOT / 2 else (np.nan, np.nan)


def fmt(v, ci=None):
    if not np.isfinite(v):
        return "--"
    return f"{v:.2f}" if ci is None or not np.isfinite(ci[0]) else f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "detection_rank.txt"))
    a = ap.parse_args()
    x = load_extra(a.runs)
    d = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000)]  # 2026-11-25: one model per method x shape
    lines, rows = [], []
    p = lambda s="": (print(s), lines.append(s))  # noqa: E731
    p(f"models passing the cutoff: {d[d.bits >= 32].run.nunique()} (50k points); intervals resample shapes; roots: {a.runs}")
    for tcol, tname in TARGETS:
        p(f"\n== target: {tname} ({tcol}) ==")
        for b, sch in SETTINGS:
            g = d[(d.bits == b) & (d.scheme == sch)].dropna(subset=[tcol])
            t, grp, cl = g[tcol].values.astype(float), g.method.values, g["shape"].values
            p(f"  {b} {sch:11s} n={len(g)}  target median {np.median(t):.3g}, range {t.min():.3g} to {t.max():.3g}")
            for ccol, cname in CHECKS:
                s = g[ccol].values.astype(float)
                r = rho(s, t)
                r_ci = boot(lambda s_, t_, g_: rho(s_, t_), s, t, grp, c=cl) if np.isfinite(r) else (np.nan, np.nan)
                w = within(s, t, grp)
                w_ci = boot(within, s, t, grp, c=cl) if np.isfinite(w) else (np.nan, np.nan)
                p(f"      {cname:9s} pooled {fmt(r, r_ci):22s} within {fmt(w, w_ci)}")
                rows.append(dict(target=tname, bits=b, scheme=sch, check=cname, n=len(g), rho=r, rho_lo=r_ci[0],
                                 rho_hi=r_ci[1], within=w, within_lo=w_ci[0], within_hi=w_ci[1]))
    res = pd.DataFrame(rows)

    # paired difference of two checks' correlations with the same target (they share the target variable):
    # cluster bootstrap over shapes of rho(change, target) - rho(Eikonal ratio, target) (2026-11-25)
    p("\n== paired difference rho(|f_q - f|, target) - rho(Eik/FP, target), 95% shape-cluster bootstrap ==")
    ca, cb = "diff_band0.01_mean", "rel_eik_band0.01_mean"
    for tcol, tname in TARGETS[:2]:
        for b, sch in SETTINGS:
            g = d[(d.bits == b) & (d.scheme == sch)].dropna(subset=[tcol, ca, cb])
            t, cl = g[tcol].values.astype(float), g["shape"].values
            sa, sb = g[ca].values.astype(float), g[cb].values.astype(float)
            est = rho(sa, t) - rho(sb, t)
            rng = np.random.default_rng(0)
            v = []
            for _ in range(N_BOOT):
                i = cluster_idx(cl, rng)
                dv = rho(sa[i], t[i]) - rho(sb[i], t[i])
                if np.isfinite(dv):
                    v.append(dv)
            lo, hi = np.percentile(v, [2.5, 97.5])
            p(f"  {tname:13s} {b} {sch:11s} n={len(g)} diff {est:.2f} [{lo:.2f}, {hi:.2f}]"
              f"{'  excludes 0' if lo > 0 or hi < 0 else ''}")

    # sample size of the check
    ss = pd.read_csv(ROOT / "results" / "diff_sample_size.csv")
    key = d.assign(run_key=d.run.str.replace(r"^.*?(runs/)", r"\1", regex=True))
    j = ss.drop(columns=["rel_cd_l1"], errors="ignore").merge(key[["run_key", "bits", "scheme", "rel_cd_l1"]], left_on=["run", "bits", "scheme"],
                 right_on=["run_key", "bits", "scheme"])
    p(f"\n== check on 100 against 10,000 near-surface samples (pooled Spearman with the Chamfer ratio; "
      f"{len(j)} of {len(ss)} rows matched) ==")
    diffs = []
    for (b, sch), g in j.groupby(["bits", "scheme"]):
        r100, r10k = rho(g.diff100.values, g.rel_cd_l1.values), rho(g.diff10000.values, g.rel_cd_l1.values)
        diffs.append(abs(r100 - r10k))
        p(f"  {b} {sch:11s} n={len(g)} rho 100 = {r100:.3f}, 10,000 = {r10k:.3f}, "
          f"rho(100, 10,000) = {rho(g.diff100.values, g.diff10000.values):.3f}")
    p(f"  largest change of the correlation: {max(diffs):.3f}")

    # surface against field without thresholds (PTQ, six settings, passing models, both densities)
    q = d[(d.bits < 32) & d.scheme.isin(["per_tensor", "per_channel"])].copy()
    q["dist_over_cd"] = q["rel_dist_band0.01_mean"] / q.rel_cd_l1
    q["eik_over_cd"] = q["rel_eik_band0.01_mean"] / q.rel_cd_l1
    p(f"\n== surface against field, {len(q)} PTQ configurations ==")
    p(f"  pooled over all settings (inflated by bit width): Spearman Chamfer ratio vs distance-error ratio "
      f"{rho(q.rel_cd_l1.values, q['rel_dist_band0.01_mean'].values):.2f}, vs Eikonal ratio "
      f"{rho(q.rel_cd_l1.values, q['rel_eik_band0.01_mean'].values):.2f}, models {q.run.nunique()}")
    for c in ["dist_over_cd", "eik_over_cd"]:
        v = q[c].dropna()
        p(f"  {c}: median {v.median():.2f}, 5th pct {v.quantile(0.05):.2f}, 95th pct {v.quantile(0.95):.2f}, "
          f"share < 1: {100 * (v < 1).mean():.0f}%")
    for name, m in [("Chamfer ratio <= 1.5", q.rel_cd_l1 <= 1.5)]:
        g = q[m]
        p(f"  where {name} (n={len(g)}): distance ratio median {g['rel_dist_band0.01_mean'].median():.2f}, "
          f"95th pct {g['rel_dist_band0.01_mean'].quantile(0.95):.2f}, max {g['rel_dist_band0.01_mean'].max():.2f}; "
          f"Eikonal ratio median {g['rel_eik_band0.01_mean'].median():.2f}, 95th pct "
          f"{g['rel_eik_band0.01_mean'].quantile(0.95):.2f}, max {g['rel_eik_band0.01_mean'].max():.2f}")
    # own-surface tunnelling against the Chamfer ratio, within settings
    p("\n== own-surface tunnelling rise against the Chamfer ratio (Spearman within each setting) ==")
    for b, sch in SETTINGS:
        g = q[(q.bits == b) & (q.scheme == sch)]
        p(f"  {b} {sch:11s} rho {rho(g.rel_st_tunnel_frac.values, g.rel_cd_l1.values):.2f} "
          f"(wrong pixels vs Chamfer {rho(g.rel_st_wrong_frac.values, g.rel_cd_l1.values):.2f})")

    # worst case at 8 bits
    p("\n== worst case over the 50k-point models at 8 bits (rises in percentage points) ==")
    for sch in ("per_channel", "per_channel_lastfp32"):
        g = d[(d.bits == 8) & (d.scheme == sch) & (d.n_points == 50000)]
        i = g.rel_cd_l1.idxmax()
        p(f"  8 {sch}: n={len(g)} Chamfer ratio max {g.rel_cd_l1.max():.2f} ({NAME[g.loc[i, 'method']]}), "
          f"wrong pixels max +{100 * g.rel_st_wrong_frac.max():.1f}, tunnelling max "
          f"+{100 * g.rel_st_tunnel_frac.max():.1f}")

    Path(a.out).write_text("\n".join(lines) + "\n")
    res.to_csv(Path(a.out).with_suffix(".csv"), index=False)

    # paper table: |f_q - f| and Eik/FP32 and Eik abs, pooled (within) for the Chamfer ratio and wrong pixels
    tex = []
    for b, sch in SETTINGS:
        cells = [f"{b} per {'channel' if sch == 'per_channel' else 'tensor'}"]
        for tname in ["Chamfer ratio", "wrong pixels"]:
            for _, cname in CHECKS:
                r = res[(res.target == tname) & (res.bits == b) & (res.scheme == sch) & (res.check == cname)].iloc[0]
                w = "--" if not np.isfinite(r.within) else f"{r.within:.2f}"
                cells.append(f"{r.rho:.2f} ({w})")
        tex.append(" & ".join(cells) + "\\\\")
    (ROOT / "paper" / "tables" / "detection_rank.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
