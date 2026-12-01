"""Numbers added to the paper after checking an independent data-only outline (2026-11-18).

    PYTHONPATH=. python scripts/outline_check_numbers.py

Computes, on the analysis stack (later roots win):
  1. control (ft4pc, fine-tuned without the quantizer, then PTQ) against PTQ and QAT at every setting
     (standard shapes, 50k, passing sources): Chamfer and near-surface Eikonal ratios, and NSH's 8-bit
     tunnelling after the control and after QAT
  2. NeatSDF and HeatSDF volume Eikonal residual after PTQ and QAT
  3. absolute near-surface Eikonal residual at full precision and 4 bits per channel (main set, 50k, passing)
  4. predicted surface displacement (mean |f_q - f| on the true surface / mean gradient norm there) against the
     observed mean distance from the extracted surface to the true one (acc_l1)
  5. method / shape / seed shares of the variance of log10 Chamfer ratio on the seed shapes
  6. same-architecture pairs (NSH/HeatSDF, StEik/HotSpot): paired added Chamfer, relative weight error
  7. HotSpot ablation: added near-surface Eikonal residual after PTQ and after QAT per weight
Writes results/outline_check_numbers.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from paper_figures import CUTOFF, load  # noqa: E402
from paper_round2 import load_extra  # noqa: E402

BASE = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
        "runs_1113/runs"]
EXTRA_ROOTS = [f"runs_b{i}/runs" for i in range(1, 8)]
STD = ["armadillo", "bunny", "cow", "dragon", "teapot"]
SEEDSH = STD + ["sn_sofa"]
E = "eik_band0.01_mean"
SET = [(8, "per_channel"), (8, "per_tensor"), (6, "per_channel"), (6, "per_tensor"), (4, "per_channel"),
       (4, "per_tensor")]
lines = []


def p(s=""):
    print(s)
    lines.append(str(s))


def lbl(b, s):
    return f"{b}{'pc' if s == 'per_channel' else 'pt'}"


def control_vs_qat(df, ex):
    """2026-11-23: every fine-tuned model of the default weight (scripts/qat_pop.py), standard and ShapeNet shapes,
    all seeds. Levels: median over method x shape units of the per-shape seed median (pooled), or over shapes (per
    method). The tunnelling rise needs extra rows on the source, which only the default seed has."""
    from qat_pop import population
    p("== 1. control at every setting (all QAT shapes and seeds, 50k, passing sources)")
    r = ["cd_l1", E, "eik_volume_mean"]
    q = population(df, "qat", ratios=r, ptq=True)
    c = population(df, "ft", ratios=r, ptq=True)
    k = ["qat.source", "bits", "scheme"]
    d = c.merge(q[k + ["rel_cd_l1", f"rel_{E}"]], on=k, suffixes=("_c", "_q"))
    d = d.rename(columns={"rel_cd_l1_c": "c", "rel_cd_l1_q": "q", "ptq_rel_cd_l1": "p", f"rel_{E}_c": "ce",
                          f"rel_{E}_q": "qe", f"ptq_rel_{E}": "pe"})
    d["set"] = [lbl(b, s) for b, s in zip(d.bits, d.scheme)]
    d["cp"] = d.c / d.p
    u = d.groupby(["method", "shape", "set"], as_index=False)[["c", "p", "q", "ce", "pe", "qe", "cp"]].median()
    for st, g in d.groupby("set", sort=False):
        h = u[u.set == st]
        p(f"  {st} models={len(g)} units={len(h)} Chamfer ratio PTQ {h.p.median():.2f} control {h.c.median():.2f} "
          f"QAT {h.q.median():.2f}; control/PTQ median {h.cp.median():.2f}; QAT below control on "
          f"{100 * (g.q < g.c).mean():.0f}% of models")
    p("  near-surface Eikonal ratio to FP32, PTQ / control / QAT (median over shapes):")
    for m in ["neatsdf", "heatsdf", "nsh"]:
        g = u[u.method == m].groupby("set", sort=False)[["pe", "ce", "qe"]].median().round(2)
        p(f"  {m}: " + "; ".join(f"{kk} {rr.pe}/{rr.ce}/{rr.qe}" for kk, rr in g.iterrows()))
    p("  models where QAT 4pc Chamfer exceeds PTQ 4pc: " + ", ".join(
        f"{rr.method}/{rr['shape']}/seed{rr.qseed} ({rr.ptq_rel_cd_l1:.2f}->{rr.rel_cd_l1:.2f})"
        for _, rr in q[(q.bits == 4) & (q.scheme == "per_channel") & (q.rel_cd_l1 > q.ptq_rel_cd_l1)].iterrows()))
    for kind in ["ft", "qat"]:
        g = population(ex, kind, diffs=["st_tunnel_frac"])
        g = g[(g.method == "nsh") & (g.bits == 8) & (g.scheme == "per_channel")]
        p(f"  NSH 8pc tunnelling rise after {kind}: median {100 * g.rel_st_tunnel_frac.median():.1f} points "
          f"(n={len(g)}, default seed, shapes {g['shape'].nunique()})")


def volume_eik(df):
    from qat_pop import population
    p("\n== 2. volume Eikonal, PTQ vs QAT (all QAT shapes and seeds, 50k, passing sources; levels over shapes)")
    q = population(df, "qat", ratios=["eik_volume_mean"], ptq=True)
    for m in ["neatsdf", "heatsdf"]:
        for (b, sc), g in q[q.method == m].groupby(["bits", "scheme"]):
            u = g.groupby("shape")[["src_eik_volume_mean", "ptq_eik_volume_mean", "eik_volume_mean"]].median()
            p(f"  {m} {lbl(b, sc)} models={len(g)} shapes={len(u)} FP32 {u.src_eik_volume_mean.median():.3f} "
              f"PTQ {u.ptq_eik_volume_mean.median():.3f} QAT {u.eik_volume_mean.median():.3f}; QAT below PTQ on "
              f"{int((g.eik_volume_mean < g.ptq_eik_volume_mean).sum())}/{len(g)} models")


def absolute_eik(df):
    p("\n== 3. absolute near-surface Eikonal residual (main set, 50k, passing)")
    m = df[(df.tag == "") & (df.n_points == 50000) & (df.fp_xfl <= CUTOFF)]
    for meth, g in m.groupby("method"):
        f = g[g.bits >= 32][E].median()
        q = g[(g.bits == 4) & (g.scheme == "per_channel")][E].median()
        p(f"  {meth:8s} FP32 {f:.3f}  4pc {q:.3f}  added {q - f:+.3f}")


def displacement(ex):
    p("\n== 4. predicted vs observed displacement (main set, 50k, passing)")
    x = ex[(ex.tag == "") & (ex.n_points == 50000) & (ex.fp_xfl <= CUTOFF)]
    fp = x[x.bits >= 32].set_index("run")
    q = x[(x.bits < 32) & x.scheme.isin(["per_channel", "per_tensor"])].copy()
    q["pred"] = q["diff_band0.0_mean"] / q.run.map(fp["eik_band0.0_gradnorm_mean"])
    for (b, s), g in q.groupby(["bits", "scheme"]):
        r = g.pred / g.acc_l1
        p(f"  {lbl(b, s)} n={len(g)} pred/obs median {r.median():.2f} IQR {r.quantile(.25):.2f}-{r.quantile(.75):.2f}"
          f" Spearman {spearmanr(g.pred, g.acc_l1)[0]:.2f}")
    g = q[(q.bits == 4) & (q.scheme == "per_tensor")]
    p("  4pt per method (pred, obs, volume change):")
    p(g.groupby("method")[["pred", "acc_l1", "diff_volume_mean"]].median().round(3).to_string())


def variance(df):
    p("\n== 5. variance shares of log10 Chamfer ratio (seed shapes, 50k, passing)")
    d = df[(df.n_points == 50000) & ~df.is_qat & ~df.is_ft_control & df.variant.isin(["", "seed1", "seed2"])
           & df["shape"].isin(SEEDSH)]
    for b, s in SET:
        g = d[(d.bits == b) & (d.scheme == s) & (d.fp_xfl <= CUTOFF) & np.isfinite(d.rel_cd_l1)].copy()
        y = np.log10(g.rel_cd_l1)
        gm = y.groupby(g.method).transform("mean")
        gs = y.groupby([g.method, g["shape"]]).transform("mean")
        tot = ((y - y.mean()) ** 2).sum()
        p(f"  {lbl(b, s)} n={len(g)} method {((gm - y.mean()) ** 2).sum() / tot:.2f} "
          f"shape {((gs - gm) ** 2).sum() / tot:.2f} seed {((y - gs) ** 2).sum() / tot:.2f}")


def pairs(df):
    """2026-11-25: one observation per shape (50k points), the added Chamfer distance of each method as the median
    over the passing seeds of the shape; counts the shapes on which the first method adds less."""
    p("\n== 6. same-architecture pairs (50k, per shape, seeds combined by median, where both pass)")
    d = df[~df.is_qat & ~df.is_ft_control & df.variant.isin(["", "seed1", "seed2"]) & (df.n_points == 50000)].copy()
    key = ["method", "shape", "variant"]
    fp = d[d.bits >= 32].drop_duplicates(key, keep="last").set_index(key)
    for a, b in [("nsh", "heatsdf"), ("steik", "hotspot")]:
        for bits, s in SET:
            q = d[(d.bits == bits) & (d.scheme == s)].drop_duplicates(key, keep="last").set_index(key)
            res = {}
            for m in (a, b):
                j = q.loc[m].join(fp.loc[m][["cd_l1", "xfl"]], rsuffix="_fp")
                j = j[j.xfl_fp <= CUTOFF]
                res[m] = (j.cd_l1 - j.cd_l1_fp).groupby(level="shape").median()
                res[m + "_w"] = j["quant_rel_rms_err_mean"].groupby(level="shape").median()
            sh = sorted(set(res[a].index) & set(res[b].index))
            p(f"  {a}<{b} {lbl(bits, s)}: {int((res[a][sh] < res[b][sh]).sum())}/{len(sh)} shapes; added CD "
              f"{res[a][sh].median():.4f} vs {res[b][sh].median():.4f}; rel weight error "
              f"{res[a + '_w'][sh].median():.3f} vs {res[b + '_w'][sh].median():.3f}")

def ablation(df):
    p("\n== 7. HotSpot ablation, added near-surface Eikonal residual (standard shapes, 50k, passing sources)")
    h = df[(df.method == "hotspot") & (df.n_points == 50000) & df["shape"].isin(STD)].copy()

    def weight(v):
        for t, val in [("eik0.3", 0.3), ("eik0", 0.0), ("eik10", 10.0), ("eik1", 1.0), ("eik30", 30.0)]:
            if v == t or v.startswith(t + "_"):
                return val
        return 3.0 if (v in ("", "seed1", "seed2") or v.startswith(("qat", "ft4pc", "seed1_", "seed2_"))) else np.nan
    h["w"] = h.variant.map(weight)
    fp = h[(h.bits >= 32) & ~h.is_qat & ~h.is_ft_control].set_index("run")
    pt = h[(h.bits < 32) & ~h.is_qat & ~h.is_ft_control & (h.fp_xfl <= CUTOFF)].copy()
    pt["add"] = pt[E] - pt.run.map(fp[E])
    q = h[h.is_qat & (h["qat.bits"] == h.bits) & (h["qat.scheme"] == h.scheme)].copy()
    q = q[q["qat.source"].isin(fp.index)]
    q = q[q["qat.source"].map(fp.fp_xfl) <= CUTOFF]
    q["add"] = q[E] - q["qat.source"].map(fp[E])
    for b, s in [(4, "per_channel"), (4, "per_tensor"), (6, "per_channel")]:
        # 2026-11-25: median over shapes of the per-shape median over seeds; size = models
        nest = lambda t: t.groupby(["w", "shape"])["add"].median().groupby("w").median()  # noqa: E731
        ta, tc = pt[(pt.bits == b) & (pt.scheme == s)], q[(q.bits == b) & (q.scheme == s)]
        a = pd.DataFrame({"size": ta.groupby("w").size(), "median": nest(ta)})
        c = pd.DataFrame({"size": tc.groupby("w").size(), "median": nest(tc)})
        p(f"  {lbl(b, s)}: " + "; ".join(f"w={w:g} PTQ {a.loc[w, 'median']:+.3f} (n={a.loc[w, 'size']}) "
                                          f"QAT {c.loc[w, 'median']:+.3f} (n={c.loc[w, 'size']})" for w in a.index if w in c.index))


def main():
    df = load([str(ROOT / r) for r in BASE + EXTRA_ROOTS])
    df["tag"] = df.tag.fillna("")
    df["variant"] = df.variant.fillna("")
    ex = load_extra([str(ROOT / r) for r in BASE + EXTRA_ROOTS], main_only=False)
    ex["tag"] = ex.tag.fillna("")
    control_vs_qat(df, ex)
    volume_eik(df)
    absolute_eik(df)
    displacement(ex)
    variance(df)
    pairs(df)
    ablation(df)
    (ROOT / "results" / "outline_check_numbers.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
