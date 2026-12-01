"""Within-cell correlations of surface and field degradation (review of 2026-11-11).

    python scripts/within_cell.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs

A cell is one method at one quantized setting. Within a cell, bit width and method are fixed, so a
Spearman correlation across its models asks whether a model whose surface moved more also has a larger
near-surface distance error (or Eikonal residual). Fig. 4 (fig_together) pools over settings, which
inflates both correlations because every metric grows as the bit width falls.

PTQ cells: passing main-benchmark models (FP32 Chamfer <= CUTOFF x floor), both densities, the six
baseline settings, ratios to the model's own FP32 result. This is exactly the definition of
scripts/paper_round3.py (table_stratified), which gave the paper's medians 0.53 / 0.03 over 32 cells
from runs_1109 alone.
QAT cells: one QAT model per (source model, setting), evaluated at the setting it was fine-tuned for,
ratios to the FP32 model the fine-tuning started from (qat.source). Only passing sources. Since 2026-11-23 every
fine-tuned model of the default weight: standard and ShapeNet shapes, all three seeds (scripts/qat_pop.py). Since
2026-11-25 one observation per shape: the median of each ratio over the shape's passing seeds.

Also writes paper/figures/within_cell_simple.pdf (not in the paper): one point per method, the median over its
settings of the within-cell correlation with the distance-error ratio and with the Eikonal ratio, PTQ and QAT.

Writes paper/figures/within_cell.{pdf,png} and results/within_cell.txt.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr, wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import CUTOFF, GRID, INK, INK2, METHODS, NAME, load, style  # noqa: E402
from paper_round2 import load_extra  # noqa: E402

SETTINGS = [(8, "per_channel"), (6, "per_channel"), (4, "per_channel"),
            (8, "per_tensor"), (6, "per_tensor"), (4, "per_tensor")]
SHORT = {(b, s): f"{b}{'c' if s == 'per_channel' else 't'}" for b, s in SETTINGS}
DIST, EIK = "rel_dist_band0.01_mean", "rel_eik_band0.01_mean"
C_DIST, C_EIK = "#2a78d6", "#eb6834"  # the two series colours of fig_together
MIN_PTQ, MIN_QAT = 6, 5
DEFAULT_RUNS = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
                "runs_1113/runs"] + [f"runs_b{i}/runs" for i in range(1, 8)]


def ptq_rows(x):
    """Passing main-benchmark PTQ rows (tag ''), as in paper_round3.table_stratified."""
    x = x[(x["tag"].fillna("") == "") & (x.n_points == 50000)]  # 2026-11-25: one model per method x shape (50k)
    return x[(x.fp_xfl <= CUTOFF) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])].copy()


def qat_rows(x):
    """QAT rows (not controls) with ratios to the source FP32 model; passing sources only. Since 2026-11-23 every
    fine-tuned model of the default weight (scripts/qat_pop.py: standard and ShapeNet shapes, all seeds), each one
    observation, as the PTQ cells count the 10k and 50k models of a shape separately."""
    from qat_pop import population
    q = population(x, "qat", ratios=("cd_l1", "dist_band0.01_mean", "eik_band0.01_mean"))
    q["source"] = q["qat.source"]
    return q


def per_shape(q, cols=("rel_cd_l1", DIST, EIK)):
    """One observation per shape (2026-11-25): the median over the passing seeds of each ratio, the convention of
    qat_pop.shape_level. The seeds of one shape are replicates of the same input, so counting each as a model
    would weight the six shapes with seeds three times and narrow the bootstrap intervals."""
    from qat_pop import shape_level
    return shape_level(q, list(cols))


def boot_spearman(a, b, n_boot=4000, seed=0):
    """Percentile 95% bootstrap interval of Spearman's rho, resampling models. Resamples with a constant
    column (undefined rho) are dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    ra, rb = rankdata(a[idx], axis=1), rankdata(b[idx], axis=1)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    r = np.where(den > 0, (ra * rb).sum(1) / np.where(den > 0, den, 1), np.nan)
    r = r[np.isfinite(r)]
    return tuple(np.percentile(r, [2.5, 97.5])) if len(r) else (np.nan, np.nan)


def fisher_ci(r, n):
    """95% interval for Spearman's rho: Fisher z with the Bonett-Wright (2000) standard error sqrt((1 + r^2/2)/(n - 3))
    and a t(n - 2) critical value (Ruscio 2008, following Woods 2007). Replaces the percentile bootstrap, which
    under-covers at n = 6-10 (2026-11-25)."""
    from scipy.stats import t as tdist
    if not np.isfinite(r) or n < 4:
        return np.nan, np.nan
    z = np.arctanh(np.clip(r, -0.9999, 0.9999))
    h = tdist.ppf(0.975, n - 2) * np.sqrt((1 + r ** 2 / 2) / (n - 3))
    return float(np.tanh(z - h)), float(np.tanh(z + h))


def cell_table(d, min_n, settings=SETTINGS, x="rel_cd_l1", ys=((DIST, "dist"), (EIK, "eik"))):
    rows = []
    for m in METHODS:
        for b, s in settings:
            g = d[(d.method == m) & (d.bits == b) & (d.scheme == s)]
            g = g[np.isfinite(g[x])]
            if len(g) < min_n:
                continue
            row = {"method": m, "bits": b, "scheme": s, "n": len(g)}
            for col, k in ys:
                row[f"rho_{k}"] = spearmanr(g[x], g[col]).statistic
                row[f"lo_{k}"], row[f"hi_{k}"] = fisher_ci(row[f"rho_{k}"], len(g))
            rows.append(row)
    return pd.DataFrame(rows)


def cluster_boot_diff(d, min_n, settings, n_boot=2000, seed=0, x="rel_cd_l1"):
    """Median over cells of rho_dist and rho_eik and of their difference, with a 95% percentile interval from a
    bootstrap that resamples shapes (each draw carries every method and setting of a shape) and recomputes every
    cell. Shapes are the clusters (2026-11-25)."""
    shapes = np.array(sorted(d["shape"].unique()))
    rng = np.random.default_rng(seed)
    groups = {s: d[d["shape"] == s] for s in shapes}
    out = []
    for _ in range(n_boot):
        draw = rng.choice(shapes, len(shapes))
        parts = []
        for i, s in enumerate(draw):
            g = groups[s].copy()
            g["shape"] = f"{s}#{i}"
            parts.append(g)
        b = pd.concat(parts)
        rd, re_ = [], []
        for m in METHODS:
            for bb, sc in settings:
                g = b[(b.method == m) & (b.bits == bb) & (b.scheme == sc)]
                g = g[np.isfinite(g[x])]
                if len(g) < min_n or g[x].nunique() < 2:
                    continue
                a = spearmanr(g[x], g[DIST]).statistic
                e = spearmanr(g[x], g[EIK]).statistic
                if np.isfinite(a) and np.isfinite(e):
                    rd.append(a)
                    re_.append(e)
        if rd:
            rd, re_ = np.array(rd), np.array(re_)
            out.append((np.median(rd), np.median(re_), np.median(rd - re_)))
    out = np.array(out)
    return {k: tuple(np.percentile(out[:, i], [2.5, 97.5])) for i, k in enumerate(["dist", "eik", "diff"])}


def summarize(c, label, p):
    p(f"\n{label}: {len(c)} cells, models per cell {c.n.min()}..{c.n.max()} (total {c.n.sum()})")
    show = c.copy()
    show["setting"] = [SHORT[(b, s)] for b, s in zip(c.bits, c.scheme)]
    p(show[["method", "setting", "n", "rho_dist", "lo_dist", "hi_dist", "rho_eik", "lo_eik", "hi_eik"]]
      .round(2).to_string(index=False))
    p(f"  median rho_dist {c.rho_dist.median():.2f} (range {c.rho_dist.min():.2f}..{c.rho_dist.max():.2f}); "
      f"median rho_eik {c.rho_eik.median():.2f} (range {c.rho_eik.min():.2f}..{c.rho_eik.max():.2f}); "
      f"rho_eik < 0 in {(c.rho_eik < 0).sum()} cells")
    p(f"  median of rho_dist - rho_eik over cells {(c.rho_dist - c.rho_eik).median():.2f}")
    p(f"  cells whose 95% interval (Fisher z, Bonett-Wright SE, t(n-2)) excludes 0: dist {(c.lo_dist > 0).sum()} above, {(c.hi_dist < 0).sum()} below; "
      f"eik {(c.lo_eik > 0).sum()} above, {(c.hi_eik < 0).sum()} below")
    diff = (c.rho_dist - c.rho_eik).dropna()
    if len(diff) >= 5:
        w = wilcoxon(diff)
        p(f"  rho_dist > rho_eik in {(diff > 0).sum()} of {len(diff)} cells; median difference {diff.median():.2f}; "
          f"Wilcoxon signed-rank p = {w.pvalue:.2g} (cells share models across settings, so p is optimistic)")
    for m in METHODS:
        h = c[c.method == m]
        if len(h):
            p(f"  {NAME[m]}: median rho_dist {h.rho_dist.median():.2f}, rho_eik {h.rho_eik.median():.2f} over {len(h)} cells")


def fig_within_cell(cp, cq, out):
    """Two rows (PTQ, QAT) x six methods. In each panel one column per quantized setting, with the
    within-cell Spearman of the Chamfer ratio with the distance-error ratio (blue circles) and with the
    Eikonal ratio (orange squares), each with its 95% bootstrap interval. n under each tick."""
    fig, axes = plt.subplots(2, 6, figsize=(6.8, 3.55), sharey=True)
    for i, (c, kind) in enumerate([(cp, "PTQ"), (cq, "QAT")]):
        for j, m in enumerate(METHODS):
            ax = axes[i, j]
            h = c[c.method == m] if len(c) else c
            ax.axhline(0, color=INK2, lw=0.6, zorder=1)
            ax.set_xlim(-0.6, len(SETTINGS) - 0.4)
            ax.set_ylim(-1.55, 1.08)
            ax.axhspan(-1.55, -1.12, color="#f4f3f0", lw=0, zorder=0)
            ax.set_yticks([-1, -0.5, 0, 0.5, 1])
            ax.set_yticklabels(["-1", "", "0", "", "1"], fontsize=6.5)
            ax.axvline(2.5, color=GRID, lw=0.8, zorder=0)
            labels = []
            for k, (b, s) in enumerate(SETTINGS):
                r = h[(h.bits == b) & (h.scheme == s)] if len(h) else h
                if len(r) == 0:
                    labels.append(f"{SHORT[(b, s)]}\n ")
                    continue
                r = r.iloc[0]
                labels.append(f"{SHORT[(b, s)]}\n{r.n}")
                for dx, key, col, mk in [(-0.17, "dist", C_DIST, "o"), (0.17, "eik", C_EIK, "s")]:
                    ax.plot([k + dx, k + dx], [r[f"lo_{key}"], r[f"hi_{key}"]], color=col, lw=0.9, alpha=0.55,
                            solid_capstyle="butt", zorder=2)
                    ax.plot(k + dx, r[f"rho_{key}"], mk, color=col, ms=3.3, mec="white", mew=0.4, zorder=3)
            ax.set_xticks(range(len(SETTINGS)), labels, fontsize=5.6, linespacing=1.0)
            ax.tick_params(axis="x", length=0, pad=1.5)
            ax.tick_params(axis="y", length=2, pad=1.5)
            ax.grid(axis="x", visible=False)
            if len(h):  # medians over this panel's cells, in the strip below -1
                ax.text(0.40, -1.335, "median ", fontsize=5.6, color=INK2, va="center", ha="right",
                        transform=ax.get_yaxis_transform())
                ax.text(0.41, -1.335, f"{h.rho_dist.median():.2f}", fontsize=5.8, color=C_DIST, va="center",
                        ha="left", transform=ax.get_yaxis_transform())
                ax.text(0.69, -1.335, f"{h.rho_eik.median():.2f}", fontsize=5.8, color=C_EIK, va="center",
                        ha="left", transform=ax.get_yaxis_transform())
            else:
                ax.text(0.5, 0.5, f"fewer than {MIN_QAT}\nmodels per\nsetting", transform=ax.transAxes,
                        fontsize=6, color=INK2, ha="center", va="center",
                        bbox=dict(fc="white", ec="none", pad=1.5))
            if i == 0:
                ax.set_title(NAME[m], fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{kind}\nSpearman $\\rho$", fontsize=7)
    handles = [plt.Line2D([], [], marker="o", color=C_DIST, ms=3.5, lw=0.9, label="distance-error ratio"),
               plt.Line2D([], [], marker="s", color=C_EIK, ms=3.5, lw=0.9, label="Eikonal ratio")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02),
               title="Spearman correlation with the Chamfer ratio, within one method and setting (95% interval)",
               title_fontsize=7)
    fig.supxlabel("setting (bits, c = per channel, t = per tensor) and number of shapes", fontsize=7, y=0.04)
    fig.tight_layout(w_pad=0.35, h_pad=0.5, rect=(0, 0.02, 1, 0.92))
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(Path(out).with_suffix(".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def fig_simple(cp, cq, out):
    """Simpler alternative to fig_within_cell (2026-11-23, not in the paper): two panels (PTQ, QAT), one row per
    method. Each row shows the median over that method's settings of the within-cell Spearman correlation of the
    Chamfer ratio with the distance-error ratio (blue circle) and with the Eikonal ratio (orange square), joined by
    a grey line. The bottom row gives the median over every cell of the panel."""
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.5), sharey=True, sharex=True)
    names = [NAME[m] for m in METHODS] + ["all cells"]
    for ax, (c, kind) in zip(axes, [(cp, "PTQ"), (cq, "QAT")]):
        for i, m in enumerate(METHODS + ["all"]):
            h = c if m == "all" else c[c.method == m]
            y = len(METHODS) - i + (-0.4 if m == "all" else 0)
            if h.empty:
                continue
            dv, ev = h.rho_dist.median(), h.rho_eik.median()
            ax.plot([ev, dv], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
            ax.plot(dv, y, "o", color=C_DIST, ms=5.5, zorder=3, mec="white", mew=0.5)
            ax.plot(ev, y, "s", color=C_EIK, ms=5.0, zorder=3, mec="white", mew=0.5)
            ax.text(1.02, y, f"{len(h)}", fontsize=6, color=INK2, va="center", ha="left",
                    transform=ax.get_yaxis_transform())
        ax.axvline(0, color=INK2, lw=0.6, zorder=0)
        ax.axhline(0.8 - 0.2, color=GRID, lw=0.6)
        ax.set_xlim(-0.6, 1.0)
        ax.set_title(f"{kind}", fontsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("median within-cell Spearman $\\rho$\nwith the Chamfer ratio", fontsize=7)
        ax.text(1.02, len(METHODS) + 0.75, "cells", fontsize=6, color=INK2, ha="left", va="center",
                transform=ax.get_yaxis_transform())
    yt = [len(METHODS) - i for i in range(len(METHODS))] + [-0.4]
    axes[0].set_yticks(yt, names, fontsize=7)
    axes[0].set_ylim(-1.0, len(METHODS) + 1.0)
    handles = [plt.Line2D([], [], marker="o", color=C_DIST, ls="none", ms=5, label="distance-error ratio"),
               plt.Line2D([], [], marker="s", color=C_EIK, ls="none", ms=5, label="Eikonal ratio")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(Path(out).with_suffix(".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()
    style()
    L = []
    p = L.append
    # reproduction of the paper's numbers (paper_round3.py on runs_1109 alone)
    c0 = cell_table(ptq_rows(load_extra(["runs_1109/runs"])), MIN_PTQ)
    p(f"reproduction, runs_1109 only: {len(c0)} cells, median rho_dist {c0.rho_dist.median():.2f}, "
      f"median rho_eik {c0.rho_eik.median():.2f}, rho_eik < 0 in {(c0.rho_eik < 0).sum()} cells "
      "(paper: 0.53 / 0.03 over 32 cells, 14 negative)")
    x = load_extra(args.runs)
    p(f"data: {args.runs} (later roots win). Note: load_extra over runs_1111b also returns QAT and "
      "fine-tuning-control rows (tags qat*, ft4pc). paper_round3.table_stratified does not filter them, which "
      "would mix them into the PTQ cells. They are excluded here.")
    xp = ptq_rows(x)
    cp = cell_table(xp, MIN_PTQ)
    summarize(cp, f"PTQ, passing 50k models (one per method x shape), cells with >= {MIN_PTQ} models", p)
    bp = cluster_boot_diff(xp, MIN_PTQ, SETTINGS)
    p(f"  shape-cluster bootstrap 95% intervals of the medians over cells: dist [{bp['dist'][0]:.2f}, "
      f"{bp['dist'][1]:.2f}], eik [{bp['eik'][0]:.2f}, {bp['eik'][1]:.2f}], dist - eik [{bp['diff'][0]:.2f}, "
      f"{bp['diff'][1]:.2f}]")
    # QAT rows from results.jsonl (the first evaluation pass), which covers more QAT runs than
    # results_extra.jsonl so far. Where both exist the metrics are identical (checked 2026-11-11).
    df = load(args.runs)
    df["tag"] = df["tag"].fillna("")
    q = qat_rows(df[df.in_main_set])
    p(f"QAT models: {len(q)} on {q['shape'].nunique()} shapes, seeds {sorted(q.qseed.unique())}")
    p(f"\nQAT models available (passing sources): {len(q)}; per method x setting:")
    p(q.groupby(["method", "bits", "scheme"]).size().to_string())
    qs = sorted({(b, s) for b, s in zip(q.bits, q.scheme)})
    cq_models = cell_table(q, MIN_QAT, settings=[s for s in SETTINGS if s in qs])
    summarize(cq_models, f"QAT, every fine-tuned model one observation (old Fig. 3, for reference), cells with >= "
              f"{MIN_QAT} models", p)
    qsh = per_shape(q)
    p(f"\nQAT per shape (median over passing seeds): {len(qsh)} observations; per method x setting:")
    p(qsh.groupby(["method", "bits", "scheme"]).size().to_string())
    cq = cell_table(qsh, MIN_QAT, settings=[s for s in SETTINGS if s in qs])
    summarize(cq, f"QAT, one observation per shape (median over its passing seeds), ratios to the source FP32 "
              f"model, cells with >= {MIN_QAT} shapes", p)
    bq = cluster_boot_diff(qsh, MIN_QAT, [s for s in SETTINGS if s in qs])
    p(f"  shape-cluster bootstrap 95% intervals of the medians over cells: dist [{bq['dist'][0]:.2f}, "
      f"{bq['dist'][1]:.2f}], eik [{bq['eik'][0]:.2f}, {bq['eik'][1]:.2f}], dist - eik [{bq['diff'][0]:.2f}, "
      f"{bq['diff'][1]:.2f}]")
    fig_within_cell(cp, cq, ROOT / "paper" / "figures" / "within_cell.pdf")
    fig_simple(cp, cq, ROOT / "paper" / "figures" / "within_cell_simple.pdf")
    cp.to_csv(ROOT / "results" / "within_cell_ptq.csv", index=False)
    cq.to_csv(ROOT / "results" / "within_cell_qat.csv", index=False)
    (ROOT / "results" / "within_cell.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
