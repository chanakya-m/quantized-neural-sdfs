"""Analysis for the review of 2026-11-10 (round 3): the same data, sliced the way a reviewer asked.

    python scripts/paper_round3.py --runs runs_1109/runs

Writes
  paper/tables/stratified.tex   Spearman(Chamfer ratio, field ratio) and detector AUCs within each
                                (bits, scheme) setting, so that bit width cannot drive the correlation.
  paper/tables/pershape.tex     Chamfer ratio per method x shape at 4 bits per channel (50k), with FP32
                                CD/floor, so the reader sees which models each median is over.
  results/paper_numbers_round3.txt   every number quoted in the text: stratified rows, correlation of
                                FP32 CD/floor with 4-bit degradation within each method, ablation medians
                                with bootstrap intervals and the smallest detectable ratio, common-pass
                                medians, FP16 maxima, NC/F-score checks.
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
from paper_figures import CUTOFF, METHODS, NAME, STANDARD, auc, bootstrap_ci, f, load, main_models  # noqa: E402
from paper_round2 import ablation_seed_rows, damage_defs, load_extra  # noqa: E402

SETTINGS = [(8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
            (4, "per_tensor"), (4, "per_channel")]
from analyze import MAIN_SHAPES as SHAPES  # noqa: E402


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return np.nan
    return spearmanr(a[ok], b[ok]).statistic


def table_stratified(x, out, p):
    """One row per quantized setting: n, rho(CD ratio, near distance-error ratio), rho(CD ratio, near Eikonal
    ratio), and the AUC of three checks for surface damage (CD ratio > 2) within that setting."""
    d = x[(x.fp_xfl <= CUTOFF) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])]
    checks = [("eik_band0.01_mean", "Eik abs"), ("rel_eik_band0.01_mean", "Eik/FP32"),
              ("diff_band0.01_mean", "change from FP32")]
    lines = []
    auc_lines = []
    p("\nstratified by setting (passing models, both densities): n, rho_dist, rho_eik, AUC(surface) of 3 checks,"
      " AUC(tracing) of the same, damaged counts")
    for b, sch in SETTINGS:
        g = d[(d.bits == b) & (d.scheme == sch)]
        defs = damage_defs(g)
        rd = sp(g.rel_cd_l1.values, g["rel_dist_band0.01_mean"].values)
        re_ = sp(g.rel_cd_l1.values, g["rel_eik_band0.01_mean"].values)
        a_s = [auc(g[c], defs["surface"]) for c, _ in checks]
        a_t = [auc(g[c], defs["tracing"]) for c, _ in checks]
        ns, nt = int(defs["surface"].sum()), int(defs["tracing"].sum())
        label = f"{b} per {'tensor' if sch == 'per_tensor' else 'channel'}"
        cell = lambda v: "--" if not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
        lines.append(f"{label} & {len(g)} & {cell(rd)} & {cell(re_)}\\\\")
        auc_lines.append(f"{label} & {len(g)} & {ns} & " + " & ".join(cell(v) for v in a_s)
                         + f" & {nt} & " + " & ".join(cell(v) for v in a_t) + "\\\\")
        p(f"  {label}: n={len(g)} rho_dist={rd:.2f} rho_eik={re_:.2f} surface-damaged={ns} AUC={['%.2f' % v for v in a_s]}"
          f" tracing-damaged={nt} AUC={['%.2f' % v for v in a_t]}")
    # pooled, for reference, and within method x setting
    defs = damage_defs(d)
    p(f"  pooled: n={len(d)} rho_dist={sp(d.rel_cd_l1.values, d['rel_dist_band0.01_mean'].values):.2f} "
      f"rho_eik={sp(d.rel_cd_l1.values, d['rel_eik_band0.01_mean'].values):.2f} "
      + " ".join(f"AUC_s({n})={auc(d[c], defs['surface']):.2f}" for c, n in checks))
    p("  within method x setting (n>=6): rho_dist median over cells and range")
    cells = []
    for m in METHODS:
        for b, sch in SETTINGS:
            g = d[(d.method == m) & (d.bits == b) & (d.scheme == sch)]
            if len(g) >= 6:
                cells.append((m, b, sch, len(g), sp(g.rel_cd_l1.values, g["rel_dist_band0.01_mean"].values),
                              sp(g.rel_cd_l1.values, g["rel_eik_band0.01_mean"].values)))
    c = pd.DataFrame(cells, columns=["method", "bits", "scheme", "n", "rho_dist", "rho_eik"])
    p(c.round(2).to_string())
    p(f"  median rho_dist over cells {c.rho_dist.median():.2f} (range {c.rho_dist.min():.2f}..{c.rho_dist.max():.2f}); "
      f"rho_eik {c.rho_eik.median():.2f} ({c.rho_eik.min():.2f}..{c.rho_eik.max():.2f})")
    # by method, pooled over settings (what the paper quoted per method), and within method at 4pc only
    for m in METHODS:
        g = d[d.method == m]
        g4 = g[(g.bits == 4) & (g.scheme == "per_channel")]
        p(f"  {m}: pooled rho_dist={sp(g.rel_cd_l1.values, g['rel_dist_band0.01_mean'].values):.2f} "
          f"rho_eik={sp(g.rel_cd_l1.values, g['rel_eik_band0.01_mean'].values):.2f}; 4pc only (n={len(g4)}) "
          f"rho_dist={sp(g4.rel_cd_l1.values, g4['rel_dist_band0.01_mean'].values):.2f} "
          f"rho_eik={sp(g4.rel_cd_l1.values, g4['rel_eik_band0.01_mean'].values):.2f}")
    # the displacement identity: how much of diff is explained by the surface moving
    p("  AUC of change-from-FP32 for FAR-FIELD damage, per setting: " + " ".join(
        f"{b}{sch[4]}={auc(d[(d.bits == b) & (d.scheme == sch)]['diff_band0.01_mean'], damage_defs(d[(d.bits == b) & (d.scheme == sch)])['far field']):.2f}"
        for b, sch in SETTINGS))
    Path(out).write_text("\n".join(lines) + "\n")
    Path(out).with_name("stratified_auc.tex").write_text("\n".join(auc_lines) + "\n")


def table_pershape(df, out, p):
    """Method x shape at 4 bits per channel, 50k: 'FP32 CD/floor -> Chamfer ratio'; failed models marked."""
    d = df[(df.variant == "") & ~df.is_qat & df.in_main_set & (df.n_points == 50000)]
    lines = []
    for m in METHODS:
        cells = []
        for s in SHAPES:
            g = d[(d.method == m) & (d["shape"] == s)]
            fp = g[g.bits >= 32]
            q = g[(g.bits == 4) & (g.scheme == "per_channel")]
            if fp.empty or q.empty:
                cells.append("--")
                continue
            xf = fp.iloc[0].xfl
            if xf > CUTOFF:
                cells.append(f"\\textcolor{{gray}}{{{xf:.0f}\\,f}}")
            else:
                cells.append(f"{xf:.1f}\\,/\\,{q.iloc[0].rel_cd_l1:.1f}")
        lines.append(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
    Path(out).write_text("\n".join(lines) + "\n")
    # does closeness to the cutoff predict fragility?
    p("\nwithin-method Spearman(FP32 CD/floor, Chamfer ratio) and (FP32 CD/floor, added CD/floor = quantized - FP32) "
      "over passing 50k models, 4 per channel / 6 per channel:")
    q = main_models(df)
    q = q[q.n_points == 50000]
    for m in METHODS:
        out_ = []
        for b in (4, 6):
            g = q[(q.method == m) & (q.bits == b) & (q.scheme == "per_channel")]
            out_.append(f"{b}pc rho={sp(g.fp_xfl.values, g.rel_cd_l1.values):.2f} added "
                        f"{sp(g.fp_xfl.values, (g.xfl - g.fp_xfl).values):.2f} (n={len(g)})")  # added: 2026-11-25
        p(f"  {m}: " + "; ".join(out_))
    g = q[(q.bits == 4) & (q.scheme == "per_channel")]
    p(f"  all methods pooled, 4pc: rho={sp(g.fp_xfl.values, g.rel_cd_l1.values):.2f} (n={len(g)})")
    # common-pass shapes block
    common = [s for s in SHAPES if all(((d.method == m) & (d["shape"] == s) & (d.bits >= 32) & (d.xfl <= CUTOFF)).any()
                                        for m in METHODS)]
    p(f"  shapes on which every method passes at 50k: {common}")
    for b, sch in SETTINGS:
        g = d[(d.bits == b) & (d.scheme == sch) & d["shape"].isin(common)]
        p(f"  common-pass median Chamfer ratio {b} {sch}: " + " ".join(
            f"{m}={g[g.method == m].rel_cd_l1.median():.2f}" for m in METHODS))


def ablation(df, p):
    """2026-11-25: the shape is the unit. Levels are medians over shapes of the per-shape median over seeds; the
    weight-30 against weight-1 comparison is paired by shape (per-shape ratio of the seed medians) with a bootstrap
    that resamples shapes jointly for both weights."""
    ab = ablation_seed_rows(df)
    g = ab[(ab.bits == 4) & (ab.scheme == "per_channel")]
    p("\nablation, 4 per channel, per weight: absolute CD/floor (median over shapes of per-shape seed medians, "
      "all models) and the Chamfer ratio over passing models, 95% bootstrap over shapes")
    for w in sorted(g.w.unique()):
        h = g[g.w == w]
        hp = h[h.fp_xfl <= CUTOFF]
        sx = h.groupby("shape").xfl.median()
        sr = hp.groupby("shape").rel_cd_l1.median()
        ci = bootstrap_ci(sx)
        cir = bootstrap_ci(sr) if len(sr) else (np.nan, np.nan)
        p(f"  w={w:g}: CD/floor {sx.median():.1f} [{ci[0]:.1f}, {ci[1]:.1f}] shapes={len(sx)} models={len(h)}; "
          f"ratio {sr.median():.1f} [{cir[0]:.1f}, {cir[1]:.1f}] shapes={len(sr)} models={len(hp)}")
    s1 = g[g.w == 1].groupby("shape").xfl.median()
    s30 = g[g.w == 30].groupby("shape").xfl.median()
    sh = sorted(set(s1.index) & set(s30.index))
    a1, a30 = s1[sh].values, s30[sh].values
    rng = np.random.default_rng(0)
    r = []
    for _ in range(5000):
        i = rng.integers(0, len(sh), len(sh))
        r.append(np.median(a30[i]) / np.median(a1[i]))
    per = a30 / a1
    p(f"  w=30 over w=1, 4pc CD/floor, paired by shape: ratio of medians {np.median(a30) / np.median(a1):.2f} "
      f"[{np.percentile(r, 2.5):.2f}, {np.percentile(r, 97.5):.2f}] (bootstrap over {len(sh)} shapes); per-shape "
      f"ratios {', '.join(f'{s} {v:.2f}' for s, v in zip(sh, per))}; below 1 on {(per < 1).sum()} of {len(sh)}")


def misc(df, x, p):
    q = main_models(df)
    q = q[q.n_points == 50000]
    p("\nmax Chamfer ratio under FP16 per method: " + " ".join(
        f"{m}={x[(x.method == m) & (x.scheme == 'fp16') & (x.fp_xfl <= CUTOFF)].rel_cd_l1.max():.3f}" for m in METHODS))
    p("8 per channel, median ratio of near distance error and NC change per method: " + " ".join(
        f"{m}: dist={q[(q.method == m) & (q.bits == 8) & (q.scheme == 'per_channel')]['rel_dist_band0.01_mean'].median():.2f}"
        f" NC={q[(q.method == m) & (q.bits == 8) & (q.scheme == 'per_channel')]['rel_normal_consistency'].median():+.3f}"
        for m in METHODS))
    # does NC lead Chamfer? among settings with Chamfer ratio <= 1.5, how many lose > 0.02 NC?
    g = q[q.rel_cd_l1 <= 1.5]
    p(f"settings with Chamfer ratio <= 1.5: {len(g)}; NC down by > 0.02 in {(g.rel_normal_consistency < -0.02).sum()}; "
      f"Spearman(CD ratio, -NC change) over all = {sp(q.rel_cd_l1.values, -q.rel_normal_consistency.values):.2f}")
    # overestimation near the surface in B_0.05 at FP32 (the band that matters for tracing)
    fp = df[(df.variant == "") & ~df.is_qat & df.in_main_set & (df.bits >= 32) & (df.n_points == 50000) & (df.xfl <= CUTOFF)]
    p("FP32 overestimation fraction, median per method, B_0.01 / B_0.05 / volume: " + " ".join(
        f"{m}={fp[fp.method == m]['dist_band0.01_over_frac'].median():.2f}/{fp[fp.method == m]['dist_band0.05_over_frac'].median():.2f}"
        f"/{fp[fp.method == m]['dist_volume_over_frac'].median():.2f}" for m in METHODS))
    p("FP32 median volume distance error (x1e-3) per method: " + " ".join(
        f"{m}={1000 * fp[fp.method == m]['dist_volume_mean'].median():.0f}" for m in METHODS))
    p("FP32 median gradient norm in B_0 per method: " + " ".join(
        f"{m}={fp[fp.method == m]['eik_band0.0_gradnorm_mean'].median():.2f}" for m in METHODS))
    # IGR near-surface distance error at 8pc, quoted against the abstract's 'within 20%'
    for m in METHODS:
        g = q[(q.method == m) & (q.bits == 8) & (q.scheme == "per_channel")]
        p(f"8pc medians {m}: CD {g.rel_cd_l1.median():.2f} dist {g['rel_dist_band0.01_mean'].median():.2f} "
          f"eik {g['rel_eik_band0.01_mean'].median():.2f} CD_L2 {g['rel_cd_l2'].median():.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", type=Path, default=ROOT)
    args = ap.parse_args()
    df = load(args.runs)
    if "rel_normal_consistency" not in df:
        fp = df[df.bits >= 32].set_index("run")
        df["rel_normal_consistency"] = df.normal_consistency - df.run.map(fp.normal_consistency)
    x = load_extra(args.runs)
    L = []
    p = L.append
    tables = args.out / "paper" / "tables"
    table_stratified(x, tables / "stratified.tex", p)
    table_pershape(df, tables / "pershape.tex", p)
    ablation(df, p)
    misc(df, x, p)
    out = args.out / "results" / "paper_numbers_round3.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()
