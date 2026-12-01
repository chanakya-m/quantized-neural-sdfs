"""Summary version of the within-cell figure (2026-11-28, after blind review 6).

    PYTHONPATH=. python scripts/fig_within_cell_summary.py   -> paper/figures/within_cell_summary.{pdf,png},
                                                                results/within_cell_summary.txt

Same cells as scripts/within_cell.py (Fig. 3, now in the appendix): one method at one setting, the passing 50k-point
models with each shape once. For each method this plots the median over its six cells of the within-cell Spearman
correlation of the Chamfer ratio with the near-surface distance-error ratio, the Eikonal ratio and the self-distance
ratio, each with a 95% percentile interval from a bootstrap that resamples shapes (every method and setting of a drawn
shape comes along, as in within_cell.cluster_boot_diff). The bottom row is the median over all 36 cells, labelled
with the paired difference distance - Eikonal and its interval from within_cell.cluster_boot_diff (the paper's
numbers).
PTQ: within_cell.ptq_rows. QAT distance and Eikonal: one observation per shape, the median over its passing seeds
(within_cell.per_shape). QAT self-distance: default seed only, since the full-precision self-distance of a source
exists for the default seed only (review4_numbers.py section 2).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import within_cell as W  # noqa: E402
from paper_figures import GRID, INK, INK2, METHODS, NAME, load, style  # noqa: E402
from paper_round2 import load_extra  # noqa: E402
from qat_pop import population  # noqa: E402

SELF = "rel_self_band0.01_mean"
C_SELF = "#1baf7a"
N_BOOT = int(__import__("os").environ.get("NBOOT", 2000))
SERIES = [(W.DIST, "distance-error ratio", W.C_DIST, "o"), (SELF, "self-distance ratio", C_SELF, "D"),
          (W.EIK, "Eikonal ratio", W.C_EIK, "s")]


def cell_rhos(d, col, min_n, settings):
    out = {}
    for m in METHODS:
        for b, s in settings:
            g = d[(d.method == m) & (d.bits == b) & (d.scheme == s)].dropna(subset=["rel_cd_l1", col])
            if len(g) < min_n or g.rel_cd_l1.nunique() < 2 or g[col].nunique() < 2:
                continue
            r = spearmanr(g.rel_cd_l1, g[col]).statistic
            if np.isfinite(r):
                out[(m, b, s)] = r
    return out


def medians(rhos):
    v = {m: np.median([r for k, r in rhos.items() if k[0] == m]) if any(k[0] == m for k in rhos) else np.nan
         for m in METHODS}
    v["all"] = np.median(list(rhos.values())) if rhos else np.nan
    return v


def summary(d, col, min_n, settings, seed=0):
    """Point estimates and shape-bootstrap 95% intervals of the per-method and overall medians over cells."""
    est = medians(cell_rhos(d, col, min_n, settings))
    shapes = np.array(sorted(d["shape"].unique()))
    groups = {s: d[d["shape"] == s] for s in shapes}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(N_BOOT):
        draw = rng.choice(shapes, len(shapes))
        b = pd.concat([groups[s].assign(shape=f"{s}#{i}") for i, s in enumerate(draw)])
        boots.append(medians(cell_rhos(b, col, min_n, settings)))
    ci = {k: tuple(np.nanpercentile([bb[k] for bb in boots], [2.5, 97.5])) for k in est}
    return est, ci


def main():
    style()
    roots = W.DEFAULT_RUNS
    x = load_extra(roots)
    xa = load_extra(roots, main_only=False)
    dp = W.ptq_rows(x)
    df = load(roots)
    df["tag"] = df["tag"].fillna("")
    q = W.qat_rows(df[df.in_main_set])
    qs = [s for s in W.SETTINGS if s in {(b, sc) for b, sc in zip(q.bits, q.scheme)}]
    qsh = W.per_shape(q)
    qself = population(xa, "qat", seeds=False, ratios=("cd_l1", "dist_band0.01_mean", "eik_band0.01_mean",
                                                       "self_band0.01_mean")).dropna(subset=[SELF])
    panels = {"PTQ": {W.DIST: (dp, W.MIN_PTQ, W.SETTINGS), W.EIK: (dp, W.MIN_PTQ, W.SETTINGS),
                      SELF: (dp, W.MIN_PTQ, W.SETTINGS)},
              "QAT": {W.DIST: (qsh, W.MIN_QAT, qs), W.EIK: (qsh, W.MIN_QAT, qs), SELF: (qself, W.MIN_QAT, qs)}}
    diffs = {"PTQ": W.cluster_boot_diff(dp, W.MIN_PTQ, W.SETTINGS)["diff"],
             "QAT": W.cluster_boot_diff(qsh, W.MIN_QAT, qs)["diff"]}
    L, res = [], {}
    for kind, cols in panels.items():
        res[kind] = {}
        for col, (d, mn, st) in cols.items():
            est, ci = summary(d, col, mn, st)
            res[kind][col] = (est, ci)
            L.append(f"{kind} {col}: " + "  ".join(f"{k} {est[k]:.2f} [{ci[k][0]:.2f}, {ci[k][1]:.2f}]"
                                                    for k in METHODS + ["all"]))
        dd = res[kind][W.DIST][0]["all"] - res[kind][W.EIK][0]["all"]
        L.append(f"{kind} all-cell median difference dist - eik (median of differences in within_cell.txt): "
                 f"interval {diffs[kind][0]:.2f} to {diffs[kind][1]:.2f}; difference of medians {dd:.2f}")
    txt = "\n".join(L) + "\n"
    (ROOT / "results" / "within_cell_summary.txt").write_text(txt)
    print(txt)

    cp = pd.read_csv(ROOT / "results" / "within_cell_ptq.csv")
    cq = pd.read_csv(ROOT / "results" / "within_cell_qat.csv")
    meddiff = {"PTQ": (cp.rho_dist - cp.rho_eik).median(), "QAT": (cq.rho_dist - cq.rho_eik).median()}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharey=True, sharex=True)
    rows = METHODS + ["all"]
    ypos = {m: len(METHODS) - i for i, m in enumerate(METHODS)}
    ypos["all"] = -0.6
    off = {W.DIST: 0.22, SELF: 0.0, W.EIK: -0.22}
    for ax, kind in zip(axes, ["PTQ", "QAT"]):
        ax.axvline(0, color=INK2, lw=0.6, zorder=0)
        ax.axhline(0.2, color=GRID, lw=0.8, zorder=0)
        for m in rows:
            for col, _, colr, mk in SERIES:
                est, ci = res[kind][col]
                y = ypos[m] + off[col] * (1.25 if m == "all" else 1)
                if not np.isfinite(est[m]):
                    continue
                ax.plot(ci[m], [y, y], color=colr, lw=1.1, alpha=0.8, zorder=2, solid_capstyle="butt")
                ms = 5.6 if m == "all" else 4.6
                face = colr if mk != "s" else "white"
                ax.plot(est[m], y, mk, ms=ms, mfc=face, mec=colr, mew=1.2, zorder=3)
        lo, hi = diffs[kind]
        ax.text(-0.97, ypos["all"] - 0.75, f"distance $-$ Eikonal: {meddiff[kind]:.2f} [{lo:.2f}, {hi:.2f}]",
                fontsize=6.5, color=INK, ha="left", va="center")
        ax.set_xlim(-1.0, 1.0)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["$-1$", "$-0.5$", "0", "0.5", "1"])
        ax.set_title(kind, fontsize=8.5)
        ax.set_xlabel("median within-cell Spearman $\\rho$\nwith the Chamfer ratio", fontsize=7.5)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.5)
    axes[0].set_yticks([ypos[m] for m in rows], [NAME[m] for m in METHODS] + ["All methods"])
    axes[0].set_ylim(-1.75, len(METHODS) + 0.55)
    handles = [plt.Line2D([], [], marker=mk, color=c, mfc=(c if mk != "s" else "white"), mew=1.2, ls="-", lw=1.1,
                          ms=4.6, label=lab) for _, lab, c, mk in SERIES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.5)
    out = ROOT / "paper" / "figures" / "within_cell_summary.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
