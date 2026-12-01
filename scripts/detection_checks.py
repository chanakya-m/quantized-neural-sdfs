"""Detection and sphere-tracing checks asked for in the review of 2026-11-11 (no new model evaluation).

    python scripts/detection_checks.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs

Reads results_extra.jsonl (scripts/evaluate_extra.py) through paper_round2.load_extra (main benchmark, untagged
runs, last row per run x setting) and keeps the models that pass the full-precision cutoff.

  (a) Per setting, for surface damage (Chamfer ratio > 2) and tracing damage (wrong pixels +5 points): positive
      and negative counts, the pooled AUC of three checks with a 95% percentile bootstrap interval (models
      resampled within the setting), and a within-method AUC that compares damaged and undamaged models of the
      same method only (pairs pooled over methods; Mantel-Haenszel-style stratified AUC). The within-method AUC
      cannot rank methods against each other, so it measures whether the check finds the damaged models inside
      a method. Undefined (--) when a setting has no positives or no negatives (or, within method, no method
      with both).
  (b) Tracing damage against the model's own surface: the rise over full precision in rays that tunnel through
      the field's own first zero crossing (st_tunnel_frac) exceeds a cutoff. This label does not involve the
      ground truth, so a displaced but safe-to-trace field is not counted. Same AUC table, cutoffs 2, 5, 10
      points.
  (d) Output layer in full precision at 8 bits (per_channel_lastfp32, per_tensor_lastfp32): surface and tracing
      damage per method, the evidence behind the 'safe' rule of the practical guidance.

Writes results/detection_ci.txt and results/detection_ci.csv.
"""
import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import CUTOFF, METHODS, NAME, auc  # noqa: E402
from paper_round2 import load_extra  # noqa: E402

SETTINGS = [(8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
            (4, "per_tensor"), (4, "per_channel")]
CHECKS = [("eik_band0.01_mean", "Eik abs"), ("rel_eik_band0.01_mean", "Eik/FP32"),
          ("diff_band0.01_mean", "|f_q-f|")]
N_BOOT = 1000


def within_auc(score, label, group):
    """AUC over (damaged, undamaged) pairs of the same group only, ties half."""
    num = den = 0.0
    for g in np.unique(group):
        m = group == g
        s, l = score[m], label[m]
        a = auc(s, l)
        if np.isfinite(a):
            n1, n0 = l.sum(), (~l).sum()
            num += a * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


def per_method_auc(score, label, group):
    out = {}
    for g in np.unique(group):
        m = group == g
        out[g] = auc(score[m], label[m])
    return out


def boot(fn, score, label, group, seed=0):
    rng = np.random.default_rng(seed)
    n = len(score)
    vals = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        v = fn(score[i], label[i], group[i])
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < N_BOOT / 2:
        return np.nan, np.nan
    return tuple(np.percentile(vals, [2.5, 97.5]))


def fmt(v, ci=None):
    if not np.isfinite(v):
        return "--"
    if ci is None or not np.isfinite(ci[0]):
        return f"{v:.2f}"
    return f"{v:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def auc_table(d, label_fn, name, p, rows):
    p(f"\n== {name} ==")
    p("setting: n, positives/negatives, then per check: pooled AUC [95% CI] | within-method AUC [95% CI]"
      " | methods with both classes")
    for b, sch in SETTINGS:
        g = d[(d.bits == b) & (d.scheme == sch)]
        lab = label_fn(g).values
        grp = g.method.values
        n1 = int(lab.sum())
        p(f"  {b} {sch:11s} n={len(g)} pos={n1} neg={len(g) - n1}")
        for col, cname in CHECKS:
            s = g[col].values.astype(float)
            a = auc(s, lab)
            a_ci = boot(lambda s_, l_, g_: auc(s_, l_), s, lab, grp) if np.isfinite(a) else (np.nan, np.nan)
            w = within_auc(s, lab, grp)
            w_ci = boot(within_auc, s, lab, grp) if np.isfinite(w) else (np.nan, np.nan)
            pm = {k: v for k, v in per_method_auc(s, lab, grp).items() if np.isfinite(v)}
            # a perfect ranking has a degenerate bootstrap interval; the chance that a random ranking puts
            # all positives on top is 1 / C(n, pos), an exact permutation p-value for that cell
            perm = f" (perfect: random-order p = 1/C({len(g)},{n1}) = {1 / comb(len(g), n1):.1e})" if a == 1 else ""
            p(f"      {cname:9s} pooled {fmt(a, a_ci):22s}{perm} within {fmt(w, w_ci):22s} "
              f"per method {', '.join(f'{NAME[k]} {v:.2f}' for k, v in pm.items()) or '--'}")
            rows.append(dict(label=name, bits=b, scheme=sch, check=cname, n=len(g), pos=n1, neg=len(g) - n1,
                             auc=a, auc_lo=a_ci[0], auc_hi=a_ci[1], within=w, within_lo=w_ci[0],
                             within_hi=w_ci[1], n_methods_both=len(pm)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "detection_ci.txt"))
    a = ap.parse_args()
    x = load_extra(a.runs)
    d = x[x.fp_xfl <= CUTOFF]
    lines = []
    p = lambda s="": (print(s), lines.append(s))  # noqa: E731
    p(f"models passing the cutoff: {d[d.bits >= 32].run.nunique()} (both densities); roots: {a.runs}")
    rows = []
    auc_table(d, lambda g: g.rel_cd_l1 > 2, "surface damage (Chamfer ratio > 2)", p, rows)
    auc_table(d, lambda g: g.rel_st_wrong_frac > 0.05, "tracing damage vs ground truth (wrong pixels +5 points)",
              p, rows)
    # (b) own-surface tracing damage
    fp = d[d.bits >= 32]
    p("\n== tunnelling at full precision (rays through own surface, % of rays with a crossing) ==")
    p(fp.groupby("method").st_tunnel_frac.describe()[["count", "min", "50%", "max"]].mul(
        [1, 100, 100, 100]).round(2).to_string())
    f16 = d[d.scheme == "fp16"]
    p(f"FP16 minus FP32 tunnelling (a change that is not quantization), points: median "
      f"{100 * f16.rel_st_tunnel_frac.median():.2f}, max |.| {100 * f16.rel_st_tunnel_frac.abs().max():.2f} "
      f"(n={len(f16)})")
    for cut in (0.02, 0.05, 0.10):
        auc_table(d, lambda g, c=cut: g.rel_st_tunnel_frac > c,
                  f"tracing damage vs own surface (tunnelling +{int(cut * 100)} points)", p, rows)
    # overlap of the two tracing labels
    q = d[(d.bits < 32) & d.scheme.isin(["per_tensor", "per_channel"])]
    gt_lab, own_lab = q.rel_st_wrong_frac > 0.05, q.rel_st_tunnel_frac > 0.05
    p(f"\nlabel overlap over the six settings: wrong-pixels damaged {int(gt_lab.sum())}, tunnelling damaged "
      f"{int(own_lab.sum())}, both {int((gt_lab & own_lab).sum())}; tunnelling damaged with Chamfer ratio <= 1.5: "
      f"{int((own_lab & (q.rel_cd_l1 <= 1.5)).sum())}")
    # (d) output layer FP32
    p("\n== 8 bits with the output layer in FP32 (50k-point models; only 50k models get this variant) ==")
    for sch in ("per_channel", "per_channel_lastfp32", "per_tensor_lastfp32"):
        g = d[(d.bits == 8) & (d.scheme == sch) & (d.n_points == 50000)]
        s = g.groupby("method").agg(n=("run", "count"), cd_med=("rel_cd_l1", "median"),
                                    cd_max=("rel_cd_l1", "max"),
                                    wrong_max=("rel_st_wrong_frac", lambda v: 100 * v.max()),
                                    tunnel_max=("rel_st_tunnel_frac", lambda v: 100 * v.max()))
        p(f"  8 {sch}: n={len(g)} surface-damaged={int((g.rel_cd_l1 > 2).sum())} tracing-damaged="
          f"{int((g.rel_st_wrong_frac > 0.05).sum())} tunnelling+5={int((g.rel_st_tunnel_frac > 0.05).sum())}")
        p(s.round(3).to_string())
    Path(a.out).write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(Path(a.out).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
