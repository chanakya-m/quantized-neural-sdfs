"""Figures, tables and key numbers for the paper, from a (copy of the) runs folder.

    python scripts/paper_figures.py --runs runs_1109/runs

Writes paper/figures/*.pdf, paper/tables/*.tex and results/paper_numbers.txt.

A model whose full-precision Chamfer L1 exceeds CUTOFF x its shape's sampling floor counts as
failed before quantization. Its quantized results are kept in all_rows but left out of every
relative-degradation summary (the ratio to a broken baseline is meaningless). The numbers file
repeats the main summaries at cutoffs 3x and 10x as a sensitivity check.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import prepare  # noqa: E402
from nsdfq.records import load_results  # noqa: E402

CUTOFF = 5.0
METHODS = ["igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf"]  # order of tab:methods
NAME = {"igr": "IGR w/o normals", "steik": "StEik", "nsh": "NSH", "hotspot": "HotSpot", "neatsdf": "NeatSDF", "heatsdf": "HeatSDF"}
# Reference categorical palette, slots 1-6 in fixed order (validated: adjacent pairs pass; all-pairs do
# not, so every plot also encodes the method by marker shape and a direct label or legend).
COLOR = dict(zip(METHODS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MARKER = dict(zip(METHODS, ["o", "s", "^", "D", "v", "P"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STANDARD = ["armadillo", "bunny", "cow", "dragon", "teapot"]
CONFIGS = [(8, "per_channel"), (6, "per_channel"), (4, "per_channel"),
           (8, "per_tensor"), (6, "per_tensor"), (4, "per_tensor")]


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    })


EXTRA_ERRORS = ["cd_l2"] + [f"{k}_{s}_mean" for k in ("eik", "dist") for s in ("band0.0", "band0.05")]
EXTRA_SCORES = ["fscore@0.005", "fscore@0.02"] + [f"dist_{s}_over_frac" for s in ("band0.01", "band0.05", "volume")]


def add_relative(df, errors=EXTRA_ERRORS, scores=EXTRA_SCORES):
    """rel_<m> = quantized / own FP32 for errors, quantized - own FP32 for scores and fractions."""
    fp = df[df["bits"] >= 32].set_index("run")
    for m in errors + scores:
        if m in df and f"rel_{m}" not in df:
            base = df["run"].map(fp[m])
            df[f"rel_{m}"] = df[m] / base if m in errors else df[m] - base
    return df


def load(runs):
    df = prepare(load_results(*runs))
    df["variant"] = df["variant"].fillna("")
    df["xfl"] = df["cd_l1"] / df["floor_cd_l1"]
    fp = df[df["bits"] >= 32].set_index("run")
    df["fp_xfl"] = df["run"].map(fp["xfl"])
    return add_relative(df)


def main_models(df, cutoff=CUTOFF, quantized=True):
    d = df[(df["variant"] == "") & ~df["is_qat"] & df["in_main_set"]]
    d = d[d["bits"] < 32] if quantized else d[d["bits"] >= 32]
    return d[d["fp_xfl"] <= cutoff] if cutoff else d


def bits_axis(ax, bits):
    ax.set_xticks(range(len(bits)), ["FP32" if b >= 32 else str(b) for b in bits])
    ax.set_xlabel("bits")


# ---------------------------------------------------------------- figures
def fig_surface(df, out):
    """Main degradation figure: rows per channel / per tensor, columns Chamfer, Eikonal near, distance error near."""
    d = main_models(df)
    d = d[d["n_points"] == 50000]
    bits = [32, 8, 6, 4]
    cols = [("cd_l1", "Chamfer L1"), ("eik_band0.01_mean", "Eikonal residual, near surface"),
            ("dist_band0.01_mean", "distance error, near surface")]
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.2), sharex=True, sharey=True)
    for r, scheme in enumerate(["per_channel", "per_tensor"]):
        g = d[d["scheme"] == scheme]
        for c, (metric, title) in enumerate(cols):
            ax = axes[r, c]
            ends = []
            for m in METHODS:
                v = [g[(g["method"] == m) & (g["bits"] == b)][f"rel_{metric}"] for b in bits[1:]]
                y = [1.0] + [x.median() for x in v]
                lo = [1.0] + [x.quantile(0.25) for x in v]
                hi = [1.0] + [x.quantile(0.75) for x in v]
                ax.fill_between(range(4), lo, hi, color=COLOR[m], alpha=0.10, linewidth=0)
                ax.plot(range(4), y, color=COLOR[m], marker=MARKER[m], label=NAME[m], lw=1.3, ms=3.5)
                ends.append((y[-1], m))
            if c == 0:
                place_end_labels(ax, ends, x=3)
            ax.set_yscale("log")
            ax.set_ylim(0.8, 400)
            logfmt(ax)
            if r == 0:
                ax.set_title(title, fontsize=8)
            if r == 1:
                bits_axis(ax, bits)
            if c == 0:
                ax.set_ylabel(f"{scheme.replace('_', ' ')}\nquantized / own FP32")
            ax.set_xlim(-0.2, 4.3)
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def logfmt(ax, axis="y"):
    """Plain numbers on a log axis, no labels on minor ticks."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def place_end_labels(ax, ends, x):
    """Direct labels at the right end of each line, nudged apart in log space."""
    ends = sorted(ends)
    ys, last = [], None
    for y, m in ends:
        ly = np.log10(y)
        if last is not None and ly - last < 0.14:
            ly = last + 0.14
        ys.append((ly, m))
        last = ly
    for ly, m in ys:
        ax.annotate(NAME[m], (x, 10 ** ly), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK)


FIELD = [("eik_band0.01_mean", "Eikonal residual\nnear surface"), ("eik_volume_mean", "Eikonal residual\nvolume"),
         ("dist_band0.01_mean", "distance error\nnear surface"), ("dist_volume_mean", "distance error\nvolume")]


def fig_field(df, out):
    d = main_models(df)
    d = d[d["n_points"] == 50000]
    bits = [32, 8, 6, 4]
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 4.4), sharex=True)
    for r, scheme in enumerate(["per_channel", "per_tensor"]):
        g = d[d["scheme"] == scheme]
        for c, (metric, title) in enumerate(FIELD):
            ax = axes[r, c]
            for m in METHODS:
                v = [g[(g["method"] == m) & (g["bits"] == b)][f"rel_{metric}"] for b in bits[1:]]
                y = [1.0] + [x.median() for x in v]
                lo = [1.0] + [x.quantile(0.25) for x in v]
                hi = [1.0] + [x.quantile(0.75) for x in v]
                ax.fill_between(range(4), lo, hi, color=COLOR[m], alpha=0.10, linewidth=0)
                ax.plot(range(4), y, color=COLOR[m], marker=MARKER[m], label=NAME[m], lw=1.3, ms=3.5)
            ax.set_yscale("log")
            ax.set_ylim(0.8, 200)
            logfmt(ax)
            if r == 0:
                ax.set_title(title)
            if r == 1:
                bits_axis(ax, bits)
            if c == 0:
                ax.set_ylabel(f"{scheme.replace('_', '-')}\nquantized / own FP32")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_together(df, out):
    """Two rows (distance error, Eikonal residual near the surface) by six methods; one point per model x setting."""
    d = main_models(df)
    rows = [("rel_dist_band0.01_mean", "distance error ratio", "#2a78d6", "dist"),
            ("rel_eik_band0.01_mean", "Eikonal ratio", "#eb6834", "eik")]
    fig, axes = plt.subplots(2, 6, figsize=(6.8, 2.9), sharex=True, sharey=True)
    for j, m in enumerate(METHODS):
        g = d[d["method"] == m]
        for i, (col, ylab, color, short) in enumerate(rows):
            ax = axes[i, j]
            ax.scatter(g["rel_cd_l1"], g[col], s=5, color=color, alpha=0.75, lw=0, zorder=3)
            ax.plot([0.5, 1000], [0.5, 1000], color=INK2, lw=0.6, ls="--", zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.5, 1000)
            ax.set_ylim(0.5, 1000)
            ax.set_xticks([1, 10, 100, 1000])
            ax.set_yticks([1, 10, 100, 1000])
            ax.set_xticklabels(["1", "10", "100", "1000"], fontsize=6)
            ax.set_yticklabels(["1", "10", "100", "1000"], fontsize=6)
            ax.tick_params(length=2, pad=1.5)
            rho = spearmanr(g["rel_cd_l1"], g[col]).statistic
            ax.text(0.06, 0.94, f"$\\rho$ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=6.5, color=INK)
            if i == 0:
                ax.set_title(f"{NAME[m]} ({g['run'].nunique()})", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=7)
    fig.supxlabel("Chamfer ratio (quantized / own full precision)", fontsize=7.5, y=0.01)
    fig.tight_layout(w_pad=0.4, h_pad=0.6, rect=(0, 0.04, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def ablation_rows(df):
    a = df[(df["method"] == "hotspot") & ~df["is_qat"] & df["variant"].isin(["", "eik0", "eik1", "eik10"])
           & (df["n_points"] == 50000) & df["shape"].isin(STANDARD)].copy()
    a["w"] = a["variant"].map({"": 3, "eik0": 0, "eik1": 1, "eik10": 10})
    return a


def fig_ablation(df, out):
    a = ablation_rows(df)
    ws = [0, 1, 3, 10]
    # Sequential: one hue, light -> dark with decreasing bit width (ordered magnitude).
    seq = {32: "#9ec5f1", 8: "#5c9ae6", 6: "#2a78d6", 4: "#174f94"}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
    for ax, (metric, ylabel) in zip(axes, [("xfl", "Chamfer L1 / sampling floor"),
                                           ("eik_band0.01_mean", "Eikonal residual near surface")]):
        for b, label in [(32, "FP32"), (8, "8-bit"), (6, "6-bit"), (4, "4-bit")]:
            g = a[(a["bits"] == b) & (a["scheme"].isin(["per_channel", "none"]))]
            y = [g[g["w"] == w][metric].median() for w in ws]
            ax.plot(range(4), y, color=seq[b], marker="o", label=label)
        ax.set_xticks(range(4), [str(w) for w in ws])
        ax.set_xlabel("HotSpot Eikonal weight (default 3)")
        ax.set_yscale("log")
        logfmt(ax)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.set_ylabel(ylabel)
    axes[0].axhline(CUTOFF, color=INK2, lw=0.8, ls=":")
    axes[0].annotate("failure cutoff", (3.0, CUTOFF), xytext=(0, 3), textcoords="offset points", ha="right",
                     fontsize=6.5, color=INK2)
    axes[1].legend(title="per-channel", frameon=False, fontsize=7, title_fontsize=7)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def find_boxes(gray):
    """Axes frames in a render grid: long dark horizontal/vertical runs."""
    dark = gray < 60
    rows = np.where(dark.sum(1) > 0.5 * gray.shape[1])[0]
    cols = np.where(dark.sum(0) > 0.5 * gray.shape[0])[0]

    def groups(idx):
        out, start = [], idx[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b != a + 1:
                out.append((start, a))
                start = b
        out.append((start, idx[-1]))
        return [int(np.mean(g)) for g in out]
    r, c = groups(rows), groups(cols)
    return list(zip(r[0::2], r[1::2])), list(zip(c[0::2], c[1::2]))


def fig_qualitative(runs_dir, out, shape="armadillo_50000", view=0):
    picks = [(1, "FP32"), (2, "8-bit per-tensor"), (4, "6-bit per-tensor"), (5, "6-bit per-channel"),
             (7, "4-bit per-channel"), (6, "4-bit per-tensor")]
    fig, axes = plt.subplots(len(METHODS), len(picks), figsize=(6.5, 6.9))
    for i, m in enumerate(METHODS):
        im = np.asarray(Image.open(Path(runs_dir) / m / shape / "render_quant.png").convert("L"))
        rboxes, cboxes = find_boxes(im)
        for j, (row, title) in enumerate(picks):
            (y0, y1), (x0, x1) = rboxes[row], cboxes[view]
            axes[i, j].imshow(im[y0 + 3:y1 - 2, x0 + 3:x1 - 2], cmap="gray", vmin=0, vmax=255)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for s in axes[i, j].spines.values():
                s.set_visible(True)
                s.set_color(GRID)
            if i == 0:
                axes[i, j].set_title(title, fontsize=7)
        axes[i, 0].set_ylabel(NAME[m], fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.06, right=0.995, top=0.96, bottom=0.005)
    fig.savefig(out, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- tables
def f(x, nd=2):
    if pd.isna(x):
        return "--"
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def table_fp32(df, out):
    allm = main_models(df, cutoff=None, quantized=False)
    ok = main_models(df, quantized=False)
    ok = ok[ok["n_points"] == 50000]
    # Volume Over is relative (|f| > 1.1 d, d > 0.01), from scripts/relative_over.py: a fixed 0.005 margin
    # counts a slope a few percent above one as overestimation on most far-field points.
    rel = pd.read_csv(ROOT / "results" / "relative_over.csv")
    rel = rel[(rel["set"] == "volume") & (rel["bits"] >= 32)].set_index(["method", "shape"])["rel_over_0.1"]
    from qat_pop import fmt_kib, size_kib
    sizes = size_kib(df[df["in_main_set"]])  # analytic FP32 size in KiB (2026-11-23, Prof. Zwicker)
    lines = []
    for m in METHODS:
        a = allm[allm["method"] == m]
        g = ok[ok["method"] == m]
        vol_over = np.nanmedian([rel.get((m, s), np.nan) for s in g["shape"]])
        failed = (a["xfl"] > CUTOFF).sum()
        med = g.median(numeric_only=True)
        lines.append(f"{NAME[m]} & {fmt_kib(sizes[(m, 32, 'none')])} & {failed}/{len(a)} & {f(med['xfl'])} & {f(med['fscore@0.01'], 3)} & "
                     f"{f(med['normal_consistency'], 3)} & {f(med['eik_band0.01_mean'], 3)} & "
                     f"{f(med['eik_volume_mean'], 3)} & {f(1000 * med['dist_band0.01_mean'], 2)} & "
                     f"{f(1000 * med['dist_volume_mean'], 1)} & {f(100 * med['dist_band0.01_over_frac'], 1)} & "
                     f"{f(100 * vol_over, 1)}\\\\")
    from tex_bold import FP32_RULES, bold_rows
    Path(out).write_text(bold_rows("\n".join(lines) + "\n", FP32_RULES))


def table_degradation(df, out):
    d = main_models(df)
    d = d[d["n_points"] == 50000]
    lines = []
    for scheme in ["per_channel", "per_tensor"]:
        lines.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{scheme.replace('_', '-')}}}}}\\\\")
        for m in METHODS:
            cells = []
            for metric in ["cd_l1", "eik_band0.01_mean", "dist_band0.01_mean"]:
                for b in [8, 6, 4]:
                    g = d[(d["method"] == m) & (d["scheme"] == scheme) & (d["bits"] == b)]
                    cells.append(f(g[f"rel_{metric}"].median()))
            lines.append(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
        if scheme == "per_channel":
            lines.append("\\midrule")
    from tex_bold import DEGRADATION_RULES, bold_rows
    Path(out).write_text(bold_rows("\n".join(lines) + "\n", DEGRADATION_RULES))


def table_qat(df, out):
    lines = []
    q = df[df["is_qat"] & (df["bits"] < 32)]
    for m in ["hotspot", "igr"]:
        rows = []
        for _, r in q[q["method"] == m].iterrows():
            src = df[(df["method"] == m) & (df["shape"] == r["shape"]) & (df["n_points"] == r["n_points"])
                     & (df["variant"] == "") & ~df["is_qat"] & df["in_main_set"]]
            fp = src[src["bits"] >= 32].iloc[0]
            if fp["xfl"] > CUTOFF:
                continue
            ptq = src[(src["bits"] == r["bits"]) & (src["scheme"] == r["scheme"])].iloc[0]
            rows.append({"n": 1, "train": fp["train_seconds"], "qat_s": r["qat_seconds"],
                         **{f"{k}_{c}": x[c] for k, x in [("fp", fp), ("ptq", ptq), ("qat", r)]
                            for c in ["xfl", "fscore@0.01", "eik_band0.01_mean", "dist_band0.01_mean"]}})
        t = pd.DataFrame(rows).median(numeric_only=True)
        n = len(rows)
        for k, label in [("fp", "FP32"), ("ptq", "PTQ 4-bit"), ("qat", "QAT 4-bit")]:
            cost = f"{t['qat_s'] / t['train'] * 100:.0f}\\%" if k == "qat" else ""
            first = f"\\multirow{{3}}{{*}}{{{NAME[m]} ({n})}}" if k == "fp" else ""
            lines.append(f"{first} & {label} & {f(t[f'{k}_xfl'])} & {f(t[f'{k}_fscore@0.01'], 3)} & "
                         f"{f(t[f'{k}_eik_band0.01_mean'], 3)} & {f(1000 * t[f'{k}_dist_band0.01_mean'], 2)} & {cost}\\\\")
        if m == "hotspot":
            lines.append("\\midrule")
    Path(out).write_text("\n".join(lines) + "\n")


def seed_rows(df):
    return df[~df["is_qat"] & df["variant"].isin(["", "seed1", "seed2"]) & (df["n_points"] == 50000)
              & df["shape"].isin(["bunny", "sn_sofa"])]


def table_seeds(df, out):
    s = seed_rows(df)
    lines = []
    for m in METHODS:
        g = s[s["method"] == m]
        fp = g[g["bits"] >= 32]
        failed = (fp["xfl"] > CUTOFF).sum()
        okq = g[(g["fp_xfl"] <= CUTOFF) & (g["bits"] < 32)]
        cells = []
        for b, sch in [(8, "per_tensor"), (6, "per_channel"), (6, "per_tensor"), (4, "per_channel")]:
            v = okq[(okq["bits"] == b) & (okq["scheme"] == sch)]["rel_cd_l1"]
            cells.append(f"{f(v.min(), 1)}--{f(v.max(), 1)}" if len(v) else "--")
        lines.append(f"{NAME[m]} & {failed}/{len(fp)} & " + " & ".join(cells) + "\\\\")
    Path(out).write_text("\n".join(lines) + "\n")


def table_shapenet_rows(out):
    import trimesh
    lines = []
    for s, label in [("sn_phone", "Phone"), ("sn_sofa", "Sofa"), ("sn_table", "Pool table"),
                     ("sn_display", "Monitor"), ("sn_lamp", "Street lamp")]:
        mesh = trimesh.load(ROOT / "data" / "processed" / s / "mesh.ply", process=False)
        fl = pd.read_json(ROOT / "data" / "processed" / s / "floor.json", typ="series")["cd_l1"]
        lines.append(f"{label} & ${fl * 1000:.2f}\\times10^{{-3}}$\\\\")
    Path(out).write_text("\n".join(lines) + "\n")


def bootstrap_ci(x, n=5000, q=(2.5, 97.5), seed=0):
    """Percentile bootstrap CI of the median, resampling models."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return tuple(np.percentile(meds, q))


CI_METRICS = [("rel_cd_l1", "Chamfer L1"), ("rel_dist_band0.01_mean", "distance error, near surface"),
              ("rel_eik_band0.01_mean", "Eikonal residual, near surface"),
              ("rel_dist_volume_mean", "distance error, volume"), ("rel_eik_volume_mean", "Eikonal residual, volume")]


def table_ci(df, out):
    """Median ratio to own FP32 with a 95% bootstrap interval over models, 50k points, one block per metric."""
    d = main_models(df)
    d = d[d["n_points"] == 50000]
    lines = []
    for i, (col, label) in enumerate(CI_METRICS):
        if i:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}}\\\\")
        for m in METHODS:
            cells = []
            for b, sch in CONFIGS:
                v = d[(d["method"] == m) & (d["bits"] == b) & (d["scheme"] == sch)][col]
                lo, hi = bootstrap_ci(v)
                cells.append(f"{f(v.median())} [{f(lo)}, {f(hi)}]")
            n = d[d["method"] == m]["run"].nunique()
            lines.append(f"{NAME[m]} ({n}) & " + " & ".join(cells) + "\\\\")
    Path(out).write_text("\n".join(lines) + "\n")


ALL_METRICS = [("rel_cd_l2", "Chamfer L2", "x"), ("rel_hausdorff", "Hausdorff", "x"),
               ("rel_fscore@0.005", "F@0.005", "d"), ("rel_fscore@0.02", "F@0.02", "d"),
               ("rel_normal_consistency", "normal consistency", "d"),
               ("rel_eik_band0.0_mean", "Eikonal residual $B_0$", "x"),
               ("rel_eik_band0.05_mean", "Eikonal residual $B_{0.05}$", "x"),
               ("rel_dist_band0.0_mean", "distance error $B_0$", "x"),
               ("rel_dist_band0.05_mean", "distance error $B_{0.05}$", "x"),
               ("rel_dist_band0.05_over_frac", "overestimation $B_{0.05}$ (points)", "p"),
               ("rel_dist_volume_over_frac", "overestimation volume (points)", "p")]


def table_allmetrics(df, out):
    """Every other metric of the protocol, median change relative to FP32, 50k points."""
    d = main_models(df)
    d = d[d["n_points"] == 50000]
    lines = []
    for b, sch, label in [(8, "per_channel", "8 bits per channel"), (4, "per_channel", "4 bits per channel"),
                          (4, "per_tensor", "4 bits per tensor")]:
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}}\\\\")
        g = d[(d["bits"] == b) & (d["scheme"] == sch)]
        for col, name, kind in ALL_METRICS:
            cells = []
            for m in METHODS:
                v = g[g["method"] == m][col].median()
                cells.append(f"{v * 100:+.0f}" if kind == "p" else (f"{v:+.3f}" if kind == "d" else f(v)))
            lines.append(f"{name} & " + " & ".join(cells) + "\\\\")
        if label != "4 bits per tensor":
            lines.append("\\midrule")
    Path(out).write_text("\n".join(lines) + "\n")


def auc(score, label):
    """P(score of a damaged setting > score of an undamaged one), ties count half."""
    from scipy.stats import rankdata
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------------------------------------------------------- numbers for the text
def numbers(df, out):
    L = []
    p = L.append
    allfp = main_models(df, cutoff=None, quantized=False)
    p(f"main models: {len(allfp)}; failed >3x {(allfp.xfl > 3).sum()}, >5x {(allfp.xfl > 5).sum()}, "
      f">10x {(allfp.xfl > 10).sum()}")
    p("failed >5x: " + ", ".join(f"{r.method}/{r.shape}_{r.n_points // 1000}k {r.xfl:.1f}"
                                 for r in allfp[allfp.xfl > 5].sort_values(['method', 'xfl']).itertuples()))
    ok = allfp[allfp.xfl <= CUTOFF]
    p(f"FP32 xfl of passing models: median {ok.xfl.median():.2f}, range {ok.xfl.min():.2f}-{ok.xfl.max():.2f}")
    for cut in [3, 5, 10]:
        d = main_models(df, cutoff=cut)
        d = d[d.n_points == 50000]
        t = d.groupby(["method", "config"])["rel_cd_l1"].median().unstack()
        p(f"\ncutoff {cut}x: median rel Chamfer, 50k\n{t.round(2).to_string()}")
    d = main_models(df)
    p("\nSpearman rel_cd vs field metrics (all passing models, both densities):")
    for m in METHODS + ["all"]:
        g = d if m == "all" else d[d.method == m]
        p(f"  {m:8s} n={len(g):3d} " + " ".join(
            f"{k}={spearmanr(g.rel_cd_l1, g[f'rel_{k}']).statistic:.2f}" for k, _ in FIELD))
    s = d[d.rel_cd_l1 < 1.5]
    p(f"\nsurface intact (rel_cd<1.5): {len(s)} configs; eikB>1.5: {(s['rel_eik_band0.01_mean'] > 1.5).sum()}, "
      f"distB>2: {(s['rel_dist_band0.01_mean'] > 2).sum()}, eikV>1.5: {(s['rel_eik_volume_mean'] > 1.5).sum()}, "
      f"distV>1.5: {(s['rel_dist_volume_mean'] > 1.5).sum()}")
    d50 = d[d.n_points == 50000]
    p("\noverestimation fraction near surface (band 0.01), median, 50k:")
    p(d50.groupby(["method", "config"])["dist_band0.01_over_frac"].median().unstack().round(3).to_string())
    fp50 = ok[ok.n_points == 50000]
    p(fp50.groupby("method")["dist_band0.01_over_frac"].median().round(3).to_string())
    p("\nabsolute Eikonal residual near surface, median, 50k (fp32 then configs):")
    p(fp50.groupby("method")["eik_band0.01_mean"].median().round(3).to_string())
    p(d50.groupby(["method", "config"])["eik_band0.01_mean"].median().unstack().round(3).to_string())
    # density
    m = d[d["shape"].isin(STANDARD)]
    pv = m.pivot_table(index=["method", "shape", "config"], columns="n_points", values="rel_cd_l1").dropna()
    lr = np.log(pv[10000] / pv[50000])
    p(f"\ndensity: {len(pv)} paired configs; median 10k/50k ratio {np.exp(lr.median()):.2f}; "
      f"10k less degraded in {(lr < 0).mean():.0%}")
    for c in sorted(pv.index.get_level_values("config").unique()):
        x = lr.xs(c, level="config")
        p(f"  {c:18s} pairs={len(x):2d} median ratio {np.exp(x.median()):.2f} wilcoxon p={wilcoxon(x).pvalue:.3f}")
    p(lr.groupby(level="method").agg(lambda x: f"{np.exp(x.median()):.2f} ({len(x)})").to_string())
    # ablation
    a = ablation_rows(df)
    p("\nablation FP32 xfl by shape x weight:\n" + a[a.bits >= 32].pivot(index="shape", columns="w", values="xfl").round(1).to_string())
    for metric in ["xfl", "eik_band0.01_mean", "rel_cd_l1", "rel_eik_band0.01_mean", "rel_dist_band0.01_mean"]:
        p(f"ablation median {metric}:\n" + a.groupby(["config", "w"])[metric].median().unstack().round(3).to_string())
    # seeds
    sd = seed_rows(df)
    p("\nseeds FP32 xfl:\n" + sd[sd.bits >= 32].pivot_table(index=["method", "shape"], columns="variant", values="xfl").round(1).to_string())
    # timing
    t = df[(df.bits >= 32) & (df.variant == "") & ~df.is_qat].drop_duplicates("run")
    p("\nmedian training minutes per model:\n" + (t.groupby("method").train_seconds.median() / 60).round(1).to_string())
    u = df.drop_duplicates("run")
    trained = u[~u["is_qat"] & ~u["is_ft_control"]]
    # QAT rows carry the source model's train_seconds plus their own; count only the fine-tuning.
    p(f"total GPU hours: training {trained.train_seconds.sum() / 3600:.1f} ({len(trained)} trained models), "
      f"QAT {u.qat_seconds.sum() / 3600:.1f} ({int((u.is_qat | u.is_ft_control).sum())} fine-tunes incl. {int(u.is_ft_control.sum())} controls), "
      f"evaluation {df.eval_seconds.sum() / 3600:.1f}; rows {len(df)}")
    p("trained models by variant group: " + trained.assign(
        g=np.select([trained.variant == "", trained.variant.str.startswith("seed"), trained.variant.str.startswith("eik")],
                    ["main", "seeds", "ablation"], "other")).groupby("g").size().to_string().replace("\n", "; "))
    review_numbers(df, p)
    Path(out).write_text("\n".join(L) + "\n")


def review_numbers(df, p):
    """Numbers added after the internal review (2026-11-07)."""
    from scipy.stats import false_discovery_control  # noqa: F401  (scipy present; Holm done by hand)
    d = main_models(df)
    d50 = d[d.n_points == 50000]
    fp = main_models(df, quantized=False)
    fp50 = fp[fp.n_points == 50000]
    p("\n=== review additions ===")
    p("models per 50k median (passing): " + str(d50.groupby("method").run.nunique().to_dict()))
    p("FP32 overestimation fraction, median 50k: volume " + str(fp50.groupby("method").dist_volume_over_frac.median().round(3).to_dict())
      + "; band0.05 " + str(fp50.groupby("method")["dist_band0.05_over_frac"].median().round(3).to_dict()))
    p("volume overestimation fraction by config, median 50k:\n"
      + d50.groupby(["method", "config"]).dist_volume_over_frac.median().unstack().round(3).to_string())
    # matched shape set
    allfp = main_models(df, cutoff=None, quantized=False)
    a50 = allfp[allfp.n_points == 50000]
    npass = a50[a50.xfl <= CUTOFF].groupby("shape").method.nunique()
    matched = sorted(npass[npass == len(METHODS)].index)
    mm = d50[d50["shape"].isin(matched)]
    p(f"matched shapes (pass for all six at 50k): {matched}\n"
      + mm.groupby(["method", "config"]).rel_cd_l1.median().unstack().round(2).to_string())
    # Spearman pooled and within configuration
    p("pooled Spearman rel_cd vs rel_dist_band0.0: "
      f"{spearmanr(d.rel_cd_l1, d['rel_dist_band0.0_mean']).statistic:.2f}")
    p("within-config Spearman with rel_cd (all passing models, both densities):")
    for c, g in d.groupby("config"):
        p(f"  {c:18s} n={len(g):3d} " + " ".join(
            f"{k}={spearmanr(g.rel_cd_l1, g[f'rel_{k}']).statistic:.2f}"
            for k in ["dist_band0.01_mean", "eik_band0.01_mean", "dist_volume_mean", "eik_volume_mean"]))
    # density with Holm correction over the six configs
    m = d[d["shape"].isin(STANDARD)]
    pv = m.pivot_table(index=["method", "shape", "config"], columns="n_points", values="rel_cd_l1").dropna()
    lr = np.log(pv[10000] / pv[50000])
    ps = {c: wilcoxon(lr.xs(c, level="config")).pvalue for c in sorted(set(pv.index.get_level_values("config")))}
    order = sorted(ps, key=ps.get)
    holm, run = {}, 0.0
    for i, c in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[c]))
        holm[c] = run
    p("density Wilcoxon p (raw -> Holm): " + "; ".join(f"{c} {ps[c]:.3f}->{holm[c]:.3f}" for c in order))
    # cutoff sensitivity, all headline metrics
    mets = ["rel_cd_l1", "rel_eik_band0.01_mean", "rel_dist_band0.01_mean", "rel_eik_volume_mean", "rel_dist_volume_mean"]
    base = main_models(df, cutoff=5)
    base = base[base.n_points == 50000].groupby(["method", "config"])[mets].median()
    for cut in [3, 10]:
        o = main_models(df, cutoff=cut)
        o = o[o.n_points == 50000].groupby(["method", "config"])[mets].median()
        ch = (o / base - 1).abs().max()
        p(f"cutoff {cut}x vs 5x, max relative change of medians: " + str(ch.round(3).to_dict()))
    # marching-cubes floor as the reference instead of the sampling floor
    mcf = ROOT / "results" / "mc_floor.json"
    if mcf.exists():
        import json
        mc = json.loads(mcf.read_text())
        allfp = allfp.assign(x_mc=allfp.cd_l1 / allfp["shape"].map({k: v["mc_cd_l1"] for k, v in mc.items()}))
        p("marching-cubes floor / sampling floor: " + str({k: round(v["mc_over_sampling"], 2) for k, v in mc.items()}))
        p(f"failures against the MC floor (>5x): {(allfp.x_mc > 5).sum()} of {len(allfp)}; changed: "
          + ", ".join(f"{r.method}/{r.shape}_{r.n_points // 1000}k {r.xfl:.1f}->{r.x_mc:.1f}"
                      for r in allfp[(allfp.xfl > 5) != (allfp.x_mc > 5)].itertuples()))
    # per-shape detail behind the 8-bit per-channel claims
    for meth, col in [("igr", "rel_cd_l1"), ("hotspot", "rel_dist_band0.01_mean"), ("hotspot", "rel_cd_l1")]:
        g = d50[(d50.method == meth) & (d50.config == "int8 per_channel")].set_index("shape")[col]
        p(f"{meth} 8-bit per-channel {col} per shape: {g.round(2).to_dict()} (median {g.median():.2f}, max {g.max():.2f})")
    p("8-bit per-channel medians, 50k (cd, eikB, distB, eikV, distV):\n"
      + d50[d50.config == "int8 per_channel"].groupby("method")[mets].median().round(3).to_string())
    # detection analysis on existing metrics (both densities, passing models)
    dmg = {"surface (Chamfer ratio > 2)": d.rel_cd_l1 > 2,
           "far field (volume overestimation +10 points)": d.rel_dist_volume_over_frac > 0.10}
    dets = {"Eikonal near, absolute": d["eik_band0.01_mean"], "Eikonal volume, absolute": d["eik_volume_mean"],
            "Eikonal near, ratio": d["rel_eik_band0.01_mean"], "Eikonal volume, ratio": d["rel_eik_volume_mean"],
            "distance near, ratio": d["rel_dist_band0.01_mean"], "distance volume, ratio": d["rel_dist_volume_mean"]}
    p("detection AUC (rows: detectors; damage definitions in columns):")
    for name, lab in dmg.items():
        p(f"  damage = {name}: {int(lab.sum())} of {len(lab)} settings")
    for k, sc in dets.items():
        p(f"  {k:28s} " + "  ".join(f"{auc(sc, lab):.2f}" for lab in dmg.values()))
    sel = d[(d["rel_eik_band0.01_mean"] < 1.2) & (d["rel_dist_band0.01_over_frac"] > 0.20)]
    p(f"settings with near-surface Eikonal ratio < 1.2 but near-surface overestimation +20 points: {len(sel)}; "
      f"min Chamfer ratio among them {sel.rel_cd_l1.min():.2f}; "
      + ", ".join(f"{r.method}/{r.shape}_{r.n_points // 1000}k {r.config}" for r in sel.itertuples()))
    # ablation, per shape (seed 0)
    a = ablation_rows(df)
    a4 = a[(a.bits == 4) & (a.scheme == "per_channel")].pivot(index="shape", columns="w", values="xfl")
    p("ablation 4-bit per-channel xfl per shape (seed 0):\n" + a4.round(1).to_string())
    if {1, 10} <= set(a4.columns):
        lr = np.log(a4[10] / a4[1])
        p(f"  w=10 better than w=1 on {(lr < 0).sum()} of {len(lr)} shapes; median ratio {np.exp(lr.median()):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    args = ap.parse_args()
    style()
    df = load(args.runs)
    fig_dir, tab_dir = ROOT / "paper" / "figures", ROOT / "paper" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_surface(df, fig_dir / "surface_degradation.pdf")
    fig_field(df, fig_dir / "field_degradation.pdf")
    fig_together(df, fig_dir / "surface_vs_field.pdf")
    round2 = bool(df["is_ft_control"].any()) or df["variant"].str.contains("_seed").any()
    if not round2:  # with round-2 runs, scripts/paper_round2.py writes ablation.pdf and qat.tex
        fig_ablation(df, fig_dir / "ablation.pdf")
    # qualitative.png comes from scripts/qualitative.py (renders saved during evaluation are partial)
    table_fp32(df, tab_dir / "fp32.tex")
    table_degradation(df, tab_dir / "degradation.tex")
    if not round2:
        table_qat(df, tab_dir / "qat.tex")
    table_seeds(df, tab_dir / "seeds.tex")
    table_shapenet_rows(tab_dir / "shapenet_rows.tex")
    table_ci(df, tab_dir / "ci.tex")
    table_allmetrics(df, tab_dir / "allmetrics.tex")
    (ROOT / "results").mkdir(exist_ok=True)
    numbers(df, ROOT / "results" / "paper_numbers.txt")
    print("wrote", fig_dir, tab_dir, ROOT / "results" / "paper_numbers.txt")


if __name__ == "__main__":
    main()
