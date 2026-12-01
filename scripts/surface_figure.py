"""Degradation figure with PTQ and QAT: paper/figures/surface_degradation.pdf (per channel, main text) and
paper/figures/surface_degradation_pt.pdf (per tensor, appendix).

    python scripts/surface_figure.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs runs_1113/runs \
        runs_b1/runs runs_b2/runs runs_b3/runs runs_b4/runs runs_b5/runs runs_b6/runs runs_b7/runs

One column per method and one row per metric (Chamfer L1, near-surface Eikonal residual, near-surface distance
error), each as the quantized model over its own full-precision model. Since 2026-11-23 the methods sit in separate
columns, because the tick labels carry the analytic model size of each method at each bit width (Prof. Zwicker's
request: storage per model and quantization level). PTQ: median (line) and interquartile range (shading) over the
passing 50k-point models of each method, as in scripts/paper_figures.fig_surface. QAT (open markers, with the
interquartile range as a whisker): every fine-tuned model of the default Eikonal weight on the standard and ShapeNet
shapes with all seeds (scripts/qat_pop.py), each divided by the full-precision model it was fine-tuned from
(qat.source); median over shapes of the per-shape median over seeds. The model counts are printed so the caption can
be checked.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import COLOR, INK2, MARKER, METHODS, NAME, load, logfmt, main_models, style  # noqa: E402
from qat_pop import population, shape_level, size_kib  # noqa: E402

MIN_QAT = 3  # shapes
BITS = [32, 8, 6, 4]
ROWS = [("cd_l1", "Chamfer L1"), ("eik_band0.01_mean", "Eikonal residual\nnear surface"),
        ("dist_band0.01_mean", "distance error\nnear surface")]
QAT_DX = 0.16  # open markers sit just right of the PTQ point so the two never overlap


def qat_rows(df):
    """Fine-tuned models at their own setting, with ratios to the source model's full precision."""
    return population(df, "qat", ratios=[m for m, _ in ROWS])


def figure(df, q, scheme, out, ylim, sizes):
    d = main_models(df)
    d = d[(d["n_points"] == 50000) & (d["scheme"] == scheme)]
    qs = q[q["scheme"] == scheme]
    qlev = shape_level(qs, [f"rel_{m}" for m, _ in ROWS])
    fig, axes = plt.subplots(len(ROWS), len(METHODS), figsize=(6.8, 4.6), sharey=True)
    counts = {}
    for j, m in enumerate(METHODS):
        for i, (metric, title) in enumerate(ROWS):
            ax = axes[i, j]
            v = [d[(d["method"] == m) & (d["bits"] == b)][f"rel_{metric}"] for b in BITS[1:]]
            y = [1.0] + [x.median() for x in v]
            lo = [1.0] + [x.quantile(0.25) for x in v]
            hi = [1.0] + [x.quantile(0.75) for x in v]
            ax.fill_between(range(4), lo, hi, color=COLOR[m], alpha=0.15, linewidth=0)
            ax.plot(range(4), y, color=COLOR[m], marker=MARKER[m], lw=1.3, ms=3.2)
            for k, b in enumerate(BITS[1:], start=1):
                g = qlev[(qlev["method"] == m) & (qlev["bits"] == b)][f"rel_{metric}"].dropna()
                nm = qs[(qs["method"] == m) & (qs["bits"] == b)][f"rel_{metric}"].notna().sum()
                counts[(m, b)] = (len(v[k - 1]), len(g), nm)
                if len(g) >= MIN_QAT:
                    ax.plot([k + QAT_DX] * 2, [g.quantile(0.25), g.quantile(0.75)], color=COLOR[m], lw=0.8,
                            alpha=0.8, zorder=3)
                    ax.plot([k + QAT_DX], [g.median()], linestyle="none", marker=MARKER[m], ms=4.0,
                            markerfacecolor="white", markeredgecolor=COLOR[m], markeredgewidth=1.1, zorder=4)
            ax.set_yscale("log")
            ax.set_ylim(*ylim)
            logfmt(ax)
            ax.set_xlim(-0.35, 3.45)
            ax.tick_params(axis="both", labelsize=6.3, pad=1.5)
            if i == 0:
                ax.set_title(NAME[m], fontsize=7.5)
            if j == 0:
                ax.set_ylabel(title, fontsize=7)
            ax.set_xticks(range(4))
            if i < len(ROWS) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                labels = []
                for b in BITS:
                    kib = sizes[(m, 32, "none")] if b >= 32 else sizes[(m, b, scheme)]
                    labels.append(f"{'FP32' if b >= 32 else b}\n{kib:.0f}")
                ax.set_xticks(range(4), labels, fontsize=5.8, linespacing=1.05)
    key = [Line2D([], [], color=INK2, marker="o", lw=1.3, ms=3.2, label="PTQ, median and IQR"),
           Line2D([], [], color=INK2, marker="o", lw=0.8, ms=4.0, markerfacecolor="white", markeredgewidth=1.1,
                  label="QAT, median and IQR over shapes")]
    fig.legend(handles=key, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.supylabel(f"{scheme.replace('_', ' ')}, quantized / own FP32", fontsize=7.5, x=0.035)
    fig.supxlabel("bits (top) and model size in KiB (bottom)", fontsize=7, y=0.035)
    fig.tight_layout(w_pad=0.25, h_pad=0.4, rect=(0.01, 0.02, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(Path(out).with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"\n{out.name}: per method and bit width, PTQ models / QAT shapes / QAT models (Chamfer)")
    for m in METHODS:
        print(f"  {NAME[m]:16s} " + "  ".join(f"{b}: {'/'.join(map(str, counts[(m, b)]))}" for b in BITS[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    style()
    df = load(a.runs)
    q = qat_rows(df)
    sizes = size_kib(df[df["in_main_set"]]).to_dict()
    fig_dir = ROOT / "paper" / "figures"
    figure(df, q, "per_channel", fig_dir / "surface_degradation.pdf", (0.5, 100), sizes)
    figure(df, q, "per_tensor", fig_dir / "surface_degradation_pt.pdf", (0.5, 400), sizes)


if __name__ == "__main__":
    main()
