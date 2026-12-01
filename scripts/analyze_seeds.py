"""Seed analysis: three seeds per method and shape (default seed + seed1 + seed2), 50k points.

    PYTHONPATH=. python scripts/analyze_seeds.py --runs runs_XXXX/runs [more roots]

Uses every shape on which a method has all three seeds (configs/seeds.yaml: bunny, sn_sofa;
configs/seeds_more.yaml: armadillo, cow, dragon, teapot; HotSpot's come from the ablation, whose
default-weight seeds are the same runs). Models that fail at full precision (> CUTOFF x floor) are
left out seed by seed, as in the main analysis.

For each method and setting:
  - value = median over shapes of the per-shape median over seeds (degradation relative to the
    model's own FP32, so seeds with different FP32 quality stay comparable)
  - 95% CI by a bootstrap that resamples shapes, each with its per-shape median over seeds (since 2026-11-25)
  - spread on a log scale: typical seed-to-seed SD within a shape vs SD between shape medians
For each pair of methods (paired over the shapes both have): the ratio of their values with a
two-level bootstrap CI, flagged '*' when the CI excludes 1 ('?' = fewer than 4 shared shapes, no flag).

Writes results/paper_numbers_seeds.txt and paper/tables/seeds_ci.tex (2026-11-15: one row per method with the
full-precision failures over all seed models and the Chamfer median [95% CI] at TEX_SETTINGS, for tab:seeds).
2026-11-23: the same for QAT (configs/qat_seeds.yaml with the default-seed QAT runs): every QAT model at the setting
it was fine-tuned for, ratio to the full-precision model it started from (scripts/qat_pop.py), same nested median and
two-level bootstrap over the six seed shapes; a second block of seeds_ci.tex. Run with all roots:
    python scripts/analyze_seeds.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs runs_1113/runs runs_b1/runs ... runs_b7/runs
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import CUTOFF, METHODS, NAME, load  # noqa: E402

SETTINGS = [(8, "per_channel"), (8, "per_tensor"), (6, "per_channel"), (6, "per_tensor"), (4, "per_channel"),
            (4, "per_tensor")]
METRICS = [("rel_cd_l1", "Chamfer L1"), ("rel_dist_band0.01_mean", "distance error near the surface")]
N_BOOT = 5000
TEX_SETTINGS = [(8, "per_channel"), (6, "per_channel"), (4, "per_channel"), (4, "per_tensor")]


def fmt(x):
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def seed_table(df):
    """Rows of the default-seed, seed1 and seed2 runs at 50k, with a 'seed' label."""
    d = df[(df["n_points"] == 50000) & ~df["is_qat"] & df["variant"].isin(["", "seed1", "seed2"])].copy()
    d["seed"] = d["variant"].replace({"": "seed0"})
    return d


def qat_seed_table(df):
    """QAT models (default weight) on the seed shapes at their own setting, ratios to the source FP32, with 'seed'."""
    from qat_pop import population
    q = population(df, "qat", ratios=["cd_l1", "dist_band0.01_mean"], cutoff=False)  # nested() drops failing seeds
    q = q[q["shape"].isin(set(seed_table(df).query("seed != 'seed0'")["shape"]))].copy()
    q["seed"] = "seed" + q.qseed.astype(str)
    return q


def nested(d, metric, method, bits, scheme):
    """{shape: array of per-seed values} for shapes with all three seeds trained; failed seeds dropped."""
    g = d[(d["method"] == method) & (d["bits"] == bits) & (d["scheme"] == scheme)]
    out = {}
    for shape, s in g.groupby("shape"):
        if s["seed"].nunique() < 3:
            continue
        v = s[s["fp_xfl"] <= CUTOFF][metric].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v):
            out[shape] = v
    return out


def point(groups):
    return float(np.median([np.median(v) for v in groups])) if groups else np.nan


def boot(groups_by_method, rng, n=N_BOOT):
    """Bootstrap of point() that resamples shapes only, each with its per-shape median over seeds (2026-11-25;
    before, seeds were also resampled within each shape, which double counts the within-shape variance: Davison &
    Hinkley 1997 via Ng et al. 2013; Ren et al. 2010). groups_by_method = list (one per method) of lists of arrays
    over the same shapes in the same order. Shapes are drawn once per replicate and shared (paired)."""
    k = len(groups_by_method[0])
    meds = [np.array([np.median(v) for v in groups]) for groups in groups_by_method]
    res = np.empty((n, len(groups_by_method)))
    for i in range(n):
        idx = rng.integers(0, k, k)
        for j, m in enumerate(meds):
            res[i, j] = np.median(m[idx])
    return res


def holm(pvals):
    """Holm (1979) adjusted p-values."""
    pv = np.asarray(pvals, float)
    order = np.argsort(pv)
    adj = np.empty_like(pv)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(pv) - r) * pv[i]))
        adj[i] = run
    return adj


def spread(groups):
    """Log10 SD of seeds within a shape (median over shapes) and SD of the shape medians."""
    within = [np.std(np.log10(v), ddof=1) for v in groups if len(v) > 1]
    between = np.std(np.log10([np.median(v) for v in groups]), ddof=1) if len(groups) > 1 else np.nan
    return (float(np.median(within)) if within else np.nan), float(between)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", type=Path, default=ROOT)
    args = ap.parse_args()
    df_all = load(args.runs)
    d = seed_table(df_all)
    rng = np.random.default_rng(0)
    L, tex = [], []
    p = L.append
    p(f"Seed analysis: default seed + seeds 1, 2 at 50k; failed FP32 seeds (> {CUTOFF}x floor) dropped")
    for metric, label in METRICS:
        p(f"\n== {label} ({metric}), relative to each model's FP32")
        for bits, scheme in SETTINGS:
            p(f"-- {bits}-bit {scheme}")
            data = {m: nested(d, metric, m, bits, scheme) for m in METHODS}
            for m in METHODS:
                g = data[m]
                if not g:
                    p(f"  {NAME[m]:8s} no shape with three seeds")
                    continue
                groups = list(g.values())
                lo, hi = np.percentile(boot([groups], rng)[:, 0], [2.5, 97.5])
                w, b = spread(groups)
                n_seeds = sum(len(v) for v in groups)
                p(f"  {NAME[m]:8s} {point(groups):7.2f} [{lo:.2f}, {hi:.2f}]  shapes={len(groups)} models={n_seeds}  "
                  f"log10 SD seeds-within-shape {w:.2f}, between shapes {b:.2f}  ({', '.join(sorted(g))})")
                if metric == "rel_cd_l1" and (bits, scheme) in TEX_SETTINGS:
                    tex.append((m, (bits, scheme), point(groups), lo, hi))
            # 2026-11-25: one log ratio per shared shape (per-shape medians over seeds); paired t-test on them with
            # Holm over the 15 pairs of the setting (Demsar 2006; Benavoli et al. 2016; Bender & Lange 2001). Exact
            # rank tests cannot pass Holm at <= 9 shapes, and bootstrap p-values over-reject at 5-6 shapes.
            p("  pairs (row/col over shared shapes: ratio of nested medians; geometric mean of per-shape ratios with "
              "95% t interval; shapes where row > col; paired t p; Holm p over the pairs; * = Holm p < 0.05):")
            prs = []
            for a, c in itertools.combinations([m for m in METHODS if data[m]], 2):
                shared = sorted(set(data[a]) & set(data[c]))
                if len(shared) < 3:
                    continue
                ga, gc = [data[a][s] for s in shared], [data[c][s] for s in shared]
                lr = np.log([np.median(u) / np.median(v) for u, v in zip(ga, gc)])
                t = ttest_1samp(lr, 0.0)
                h = tdist.ppf(0.975, len(lr) - 1) * lr.std(ddof=1) / np.sqrt(len(lr))
                prs.append((a, c, point(ga) / point(gc), np.exp(lr.mean()), np.exp(lr.mean() - h),
                            np.exp(lr.mean() + h), int((lr > 0).sum()), len(lr), t.pvalue))
            adj = holm([r[-1] for r in prs]) if prs else []
            for r, ph in zip(prs, adj):
                a, c, mr, gm, lo, hi, w, n, pv = r
                p(f"    {NAME[a]:8s}/{NAME[c]:8s} {mr:7.2f}  gm {gm:.2f} [{lo:.2f}, {hi:.2f}]  {w}/{n} shapes  "
                  f"p={pv:.4f} holm={ph:.4f} {'*' if ph < 0.05 else ' '}")
            if prs:
                p(f"  pairs with Holm p < 0.05: {int((np.asarray(adj) < 0.05).sum())} of {len(prs)}")
    q = qat_seed_table(df_all)
    qtex = []
    p("\n== QAT: Chamfer L1 ratio to the source FP32, each model at its own setting (sources failing at FP32 dropped)")
    for bits, scheme in SETTINGS:
        p(f"-- {bits}-bit {scheme}")
        data = {m: nested(q, "rel_cd_l1", m, bits, scheme) for m in METHODS}
        for m in METHODS:
            g = data[m]
            if not g:
                p(f"  {NAME[m]:8s} no shape with three seeds")
                continue
            groups = list(g.values())
            lo, hi = np.percentile(boot([groups], rng)[:, 0], [2.5, 97.5])
            w, b = spread(groups)
            p(f"  {NAME[m]:8s} {point(groups):7.2f} [{lo:.2f}, {hi:.2f}]  shapes={len(groups)} "
              f"models={sum(len(v) for v in groups)}  log10 SD seeds-within-shape {w:.2f}, between shapes {b:.2f}")
            if (bits, scheme) in TEX_SETTINGS:
                qtex.append((m, (bits, scheme), point(groups), lo, hi))
    out_txt = args.out / "results" / "paper_numbers_seeds.txt"
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(L) + "\n")
    seeded = set(d[d["seed"] != "seed0"]["shape"])  # shapes with extra seeds (seed_table also has every default run)
    fp = d[(d["bits"] >= 32) & d["shape"].isin(seeded)]
    rows = []
    for m in METHODS:
        f = fp[fp["method"] == m]
        cells = {st: f"${fmt(v)}$\\,{{\\scriptsize$[{fmt(lo)}, {fmt(hi)}]$}}" for mm, st, v, lo, hi in tex if mm == m}
        rows.append(f"{NAME[m]} & {int((f['xfl'] > CUTOFF).sum())}/{len(f)} & "
                    + " & ".join(cells.get(st, "--") for st in TEX_SETTINGS) + "\\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{6}{@{}l}{QAT, ratio to the source model}\\\\")
    for m in METHODS:
        cells = {st: f"${fmt(v)}$\\,{{\\scriptsize$[{fmt(lo)}, {fmt(hi)}]$}}" for mm, st, v, lo, hi in qtex if mm == m}
        rows.append(f"{NAME[m]} & -- & " + " & ".join(cells.get(st, "--") for st in TEX_SETTINGS) + "\\\\")
    out_tex = args.out / "paper" / "tables" / "seeds_ci.tex"
    out_tex.write_text("\n".join(rows) + "\n")
    print("\n".join(L))
    print(f"wrote {out_txt} and {out_tex}")


if __name__ == "__main__":
    main()
