"""Figures, tables and numbers from the review follow-up (round 2, 2026-11-07).

    python scripts/paper_round2.py --runs runs_round2/runs

Reads <run>/results_extra.jsonl (scripts/evaluate_extra.py) and the new training runs
(configs/qat_control.yaml, configs/ablation_seeds.yaml) from results.jsonl. Writes
paper/tables/{variants,trace,detection,qat}.tex, paper/figures/{ablation,trace}.pdf and
results/paper_numbers_round2.txt. Same failure rule as scripts/paper_figures.py.
"""
import argparse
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
from nsdfq.records import read_rows  # noqa: E402
from paper_figures import (COLOR, CUTOFF, INK, INK2, MARKER, METHODS, NAME, STANDARD, auc, bootstrap_ci, f,  # noqa: E402
                           load, logfmt, style)

ERR = ["cd_l1", "hausdorff", "eik_band0.01_mean", "eik_volume_mean", "dist_band0.01_mean", "dist_volume_mean",
       "self_band0.01_mean", "self_volume_mean", "diff_band0.01_mean", "diff_volume_mean"]
FRAC = ["fscore@0.01", "dist_band0.01_over_frac", "dist_volume_over_frac", "self_volume_over_frac",
        "st_tunnel_frac", "st_wrong_frac", "own_wrong_frac", "st_early_frac", "st_nonconv_frac"]


def load_extra(runs, main_only=True):
    rows = []
    for src in runs:
        for fpath in sorted(Path(src).rglob("results_extra.jsonl")):
            rows += read_rows(fpath)
    # duplicate folders ("cow_10000 (1)") from a download were evaluated as separate runs: same model, drop them.
    rows = [r for r in rows if " (" not in r["run"]]
    last = {(r["run"], r["bits"], r["scheme"]): r for r in rows}
    df = pd.json_normalize(list(last.values()))
    df["xfl"] = df.cd_l1 / df.floor_cd_l1
    fp = df[df.bits >= 32].set_index("run")
    df["fp_xfl"] = df.run.map(fp.xfl)
    for m in ERR:
        df[f"rel_{m}"] = df[m] / df.run.map(fp[m])
    for m in FRAC:
        df[f"rel_{m}"] = df[m] - df.run.map(fp[m])
    df["cfg"] = np.where(df.bits >= 32, "fp32", df.bits.astype(str) + " " + df.scheme)
    from analyze import MAIN_SHAPES
    if not main_only:
        return df
    # Main benchmark only: untagged runs. QAT, control, seed and ablation runs carry a tag.
    untagged = df["tag"].fillna("").eq("") if "tag" in df else True
    return df[df.method.isin(METHODS) & df["shape"].isin(MAIN_SHAPES) & untagged]


VARIANTS = [  # (label, bits, scheme) in table order
    ("8 per tensor", 8, "per_tensor"), ("\\quad output layer FP32", 8, "per_tensor_lastfp32"),
    ("\\quad range without zero", 8, "per_tensor_nozero"),
    ("8 per channel", 8, "per_channel"), ("\\quad output layer FP32", 8, "per_channel_lastfp32"),
    ("6 per tensor", 6, "per_tensor"), ("\\quad MSE clipping", 6, "per_tensor_mse"),
    ("4 per channel", 4, "per_channel"), ("\\quad output layer FP32", 4, "per_channel_lastfp32"),
    ("\\quad input layer FP32", 4, "per_channel_firstfp32"),
    ("\\quad input and output FP32", 4, "per_channel_firstlastfp32"),
    ("\\quad range without zero", 4, "per_channel_nozero"), ("\\quad MSE clipping", 4, "per_channel_mse"),
    ("4 per tensor", 4, "per_tensor"), ("\\quad output layer FP32", 4, "per_tensor_lastfp32"),
    ("\\quad MSE clipping", 4, "per_tensor_mse"),
    ("FP16 (weights and activations)", 16, "fp16"), ("BF16 (weights and activations)", 16, "bf16"),
    ("FP8 E4M3 (weights)", 8, "fp8_e4m3")]


def passing(x, n=50000):
    x = x[(x.fp_xfl <= CUTOFF) & (x.bits < 32)]
    return x[x.n_points == n] if n else x


def table_variants(x, out, metric="rel_cd_l1"):
    d = passing(x)
    lines = []
    for label, b, sch in VARIANTS:
        g = d[(d.bits == b) & (d.scheme == sch)]
        cells = [f(g[g.method == m][metric].median()) for m in METHODS]
        if sch in ("per_tensor", "per_channel") and label[0].isdigit() and lines:
            lines.append("\\midrule")
        lines.append(f"{label} & " + " & ".join(cells) + "\\\\")
    Path(out).write_text("\n".join(lines) + "\n")


TRACE_CFGS = [(32, "none", "FP32"), (8, "per_tensor", "8 per tensor"), (8, "per_channel", "8 per channel"),
              (6, "per_channel", "6 per channel"), (4, "per_channel", "4 per channel"), (16, "fp16", "FP16")]


def qat_own_setting(xa, src=None):
    """Fine-tuned models of the default Eikonal weight (scripts/qat_pop.py: standard and ShapeNet shapes, all seeds)
    at 50k points, each at the setting it was fine-tuned for, whose source passes the failure cutoff (2026-11-23;
    before, the default seed on the standard shapes only)."""
    from qat_pop import population
    return population(xa, "qat", src=src)


def table_trace(x, out, xa=None, src=None):
    """Sphere tracing: tunnelling through the field's own surface and pixels wrong against the GT. With xa (all rows,
    load_extra(main_only=False)) each quantized setting gets a row for the fine-tuned models at that setting."""
    d = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000)]
    q = qat_own_setting(xa, src) if xa is not None else None
    lines = []

    def row(g, label):
        cells = []
        for m in METHODS:
            h = g[g.method == m]
            cells.append("--" if h.empty else
                         f"{100 * h.st_tunnel_frac.median():.1f} / {100 * h.st_wrong_frac.median():.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + "\\\\")

    for b, sch, label in TRACE_CFGS:
        row(d[(d.bits == b) & (d.scheme == sch)], label)
        if q is not None and b < 16 and sch.startswith("per_"):
            # 2026-11-27: default seed only, paired with the rows above. Sphere tracing was run on the
            # default-seed sources only, so seed fine-tunes cannot be paired with their sources.
            g = q[(q.bits == b) & (q.scheme == sch) & (q.qseed == 0)]
            if not g.empty:
                row(g, "\\quad after QAT")
    Path(out).write_text("\n".join(lines) + "\n")


DETECTORS = [("Eikonal residual near, absolute", "eik_band0.01_mean", False),
             ("Eikonal residual volume, absolute", "eik_volume_mean", False),
             ("Eikonal residual near, vs.\\ FP32", "rel_eik_band0.01_mean", False),
             ("Eikonal residual volume, vs.\\ FP32", "rel_eik_volume_mean", False),
             ("change from FP32 field, near", "diff_band0.01_mean", False),
             ("change from FP32 field, volume", "diff_volume_mean", False),
             ("self-distance error, volume, vs.\\ FP32", "rel_self_volume_mean", False),
             ("distance error near, vs.\\ FP32", "rel_dist_band0.01_mean", True),
             ("distance error volume, vs.\\ FP32", "rel_dist_volume_mean", True)]


def damage_defs(d):
    return {"surface": d.rel_cd_l1 > 2,
            "tracing": d.rel_st_wrong_frac > 0.05,
            "far field": d.rel_dist_volume_over_frac > 0.10}


def table_detection(x, out):
    d = x[(x.fp_xfl <= CUTOFF) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])]
    defs = damage_defs(d)
    lines = []
    for label, col, needs_gt in DETECTORS:
        cells = [f"{auc(d[col], lab):.2f}" for lab in defs.values()]
        lines.append(f"{label}{'$^*$' if needs_gt else ''} & " + " & ".join(cells) + "\\\\")
    Path(out).write_text("\n".join(lines) + "\n")
    return {k: (int(v.sum()), len(v)) for k, v in defs.items()}


def table_qat(df, out):
    """QAT vs the full-precision fine-tuning control, both quantized at 4 bits per channel (2026-11-23: every
    fine-tuned model of the default weight, standard and ShapeNet shapes, all seeds; scripts/qat_pop.py). Every row
    of a method uses the same source models (those with both a QAT and a control run). Values are medians over shapes
    of the per-shape median over seeds. The size column is the analytic model size in KiB."""
    from qat_pop import population, size_kib, fmt_kib
    cols = ["xfl", "fscore@0.01", "eik_band0.01_mean", "dist_band0.01_mean"]
    sizes = size_kib(df[df.in_main_set]).to_dict()
    pc4 = dict(bits=4, scheme="per_channel")
    q = population(df, "qat", ratios=cols, ptq=True)
    q = q[(q.bits == 4) & (q.scheme == "per_channel")]
    c = population(df, "ft")
    c = c[(c.bits == 4) & (c.scheme == "per_channel")].drop_duplicates("qat.source", keep="last").set_index("qat.source")
    cfp = df[df.run.isin(set(c.run)) & (df.bits >= 32)].drop_duplicates("run", keep="last").set_index("run")
    q = q[q["qat.source"].isin(c.index)].copy()
    for col in cols:
        q[f"fp_{col}"] = q[f"src_{col}"] if col != "xfl" else q.fp_xfl
        q[f"qat_{col}"] = q[col]
        q[f"ctl_{col}"] = q["qat.source"].map(c[col])
        q[f"cfp_{col}"] = q["qat.source"].map(c.run).map(cfp[col])
    q["train"] = q["qat.source"].map(df[df.bits >= 32].drop_duplicates("run", keep="last").set_index("run").train_seconds)
    q["qat_s"] = q.qat_seconds
    keys = [f"{k}_{col}" for k in ("fp", "ptq", "cfp", "ctl", "qat") for col in cols] + ["train", "qat_s"]
    lines = []
    for m in METHODS:
        g = q[q.method == m]
        if g.empty:
            continue
        if lines:
            lines.append("\\midrule")
        t = g.groupby("shape")[keys].median().median()
        n = len(g)
        labels = [("fp", "FP32", (32, "none")), ("ptq", "PTQ 4-bit", (4, "per_channel")),
                  ("cfp", "FP32 fine-tuned (control)", (32, "none")),
                  ("ctl", "control, then PTQ 4-bit", (4, "per_channel")), ("qat", "QAT 4-bit", (4, "per_channel"))]
        print(f"{m}: {n} models on {g['shape'].nunique()} shapes; fine-tuning cost {t['qat_s'] / t['train'] * 100:.0f}%"
              " of training (median over shapes)")
        for i, (k, label, st) in enumerate(labels):
            first = f"\\multirow{{{len(labels)}}}{{*}}{{{NAME[m]} ({n})}}" if i == 0 else ""
            lines.append(f"{first} & {label} & {fmt_kib(sizes[(m, *st)])} & {f(t[f'{k}_xfl'])} & "
                         f"{f(t[f'{k}_fscore@0.01'], 3)} & {f(t[f'{k}_eik_band0.01_mean'], 3)} & "
                         f"{f(1000 * t[f'{k}_dist_band0.01_mean'], 2)}\\\\")
    if not lines:
        return False
    from tex_bold import QAT_ONLY, QAT_RULES, bold_rows
    Path(out).write_text(bold_rows("\n".join(lines) + "\n", QAT_RULES, only=QAT_ONLY))
    return True


# ------------------------------------------------------------------ ablation with seeds
def ablation_seed_rows(df):
    a = df[(df.method == "hotspot") & ~df.is_qat & ~df.is_ft_control & (df.n_points == 50000)
           & df["shape"].isin(STANDARD)].copy()
    v = a.variant
    w = pd.Series(np.nan, index=a.index)
    w[v.isin(["", "seed1", "seed2"])] = 3.0
    for tag, val in [("eik0", 0.0), ("eik0.3", 0.3), ("eik1", 1.0), ("eik10", 10.0), ("eik30", 30.0)]:
        w[(v == tag) | v.str.startswith(tag + "_seed")] = val
    a["w"] = w
    a["seed"] = np.where(v.str.contains("seed2"), 2, np.where(v.str.contains("seed1"), 1, 0))
    return a[a.w.notna()]


def nmed(g, metric):
    """Median over shapes of the per-shape median over seeds (2026-11-25; the shape is the unit)."""
    v = g[["shape", metric]].replace([np.inf, -np.inf], np.nan).dropna()
    return float(v.groupby("shape")[metric].median().median()) if len(v) else np.nan


def fig_ablation(df, out):
    a = ablation_seed_rows(df)
    ws = sorted(a.w.unique())
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4))
    seq = {32: "#9ec5f1", 6: "#2a78d6", 4: "#174f94"}
    panels = [("xfl", "Chamfer L1 / floor", True), ("eik_band0.01_mean", "Eikonal residual near surface", True),
              ("rel_cd_l1", "Chamfer, quantized / own FP32", True)]
    for ax, (metric, ylabel, logy) in zip(axes, panels):
        for b, label in [(32, "FP32"), (6, "6-bit"), (4, "4-bit")]:
            if metric == "rel_cd_l1" and b == 32:
                continue
            g = a[(a.bits == b) & a.scheme.isin(["per_channel", "none"])]
            if metric.startswith("rel_"):
                g = g[g.fp_xfl <= CUTOFF]
            xs = np.arange(len(ws))
            med = [nmed(g[g.w == w], metric) for w in ws]
            ax.plot(xs, med, color=seq[b], marker="o", label=label, zorder=3)
            for k, w in enumerate(ws):
                v = g[g.w == w][metric].dropna()
                ax.scatter(np.full(len(v), k) + np.random.default_rng(k + b).uniform(-0.12, 0.12, len(v)), v,
                           s=5, color=seq[b], alpha=0.35, linewidth=0, zorder=2)
        ax.set_xticks(range(len(ws)), [f"{w:g}" for w in ws])
        ax.set_xlabel("Eikonal weight (default 3)")
        if logy:
            ax.set_yscale("log")
            logfmt(ax)
        ax.set_ylabel(ylabel)
    axes[0].axhline(CUTOFF, color=INK2, lw=0.8, ls=":")
    axes[0].legend(title="per channel", frameon=False, fontsize=6.5, title_fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_trace(x, out):
    """Tunnelling fraction and wrong-pixel fraction against bit width, per method (per channel)."""
    d = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000)]
    cfgs = [(32, "none"), (8, "per_channel"), (6, "per_channel"), (4, "per_channel")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), sharex=True)
    for ax, (col, ylabel) in zip(axes, [("st_tunnel_frac", "rays through own surface (%)"),
                                        ("st_wrong_frac", "pixels wrong vs. true surface (%)")]):
        for m in METHODS:
            y = [100 * d[(d.method == m) & (d.bits == b) & (d.scheme == s)][col].median() for b, s in cfgs]
            ax.plot(range(4), y, color=COLOR[m], marker=MARKER[m], label=NAME[m])
        ax.set_xticks(range(4), ["FP32", "8", "6", "4"])
        ax.set_xlabel("bits (per channel)")
        ax.set_ylabel(ylabel)
    axes[1].legend(frameon=False, fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def numbers(df, x, out, defs_counts):
    L = []
    p = L.append
    d = passing(x)
    p(f"extra rows: {len(x)}; runs: {x.run.nunique()}")
    # consistency with the first pass
    base = df[(df.variant == "") & ~df.is_qat & df.in_main_set][["run", "bits", "scheme", "cd_l1"]]
    mrg = x.merge(base, on=["run", "bits", "scheme"], suffixes=("", "_first"))
    if len(mrg):
        rel = (mrg.cd_l1 / mrg.cd_l1_first - 1).abs()
        p(f"first-pass consistency: {len(mrg)} rows; max relative Chamfer difference {rel.max():.2e}; "
          f"median {rel.median():.2e}")
    for metric in ["rel_cd_l1", "rel_dist_band0.01_mean", "rel_eik_band0.01_mean", "rel_self_volume_mean"]:
        p(f"\nvariants, median {metric} (50k passing):")
        t = d.groupby(["cfg", "method"])[metric].median().unstack().reindex(columns=METHODS)
        p(t.round(2).to_string())
    dd = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000)]
    for col in ["st_tunnel_frac", "st_wrong_frac", "own_wrong_frac", "st_steps_mean", "st_nonconv_frac",
                "st_early_frac", "dist_volume_over_frac", "self_volume_over_frac", "self_band0.01_mean",
                "self_volume_mean", "dist_band0.01_mean"]:
        t = dd.groupby(["cfg", "method"])[col].median().unstack().reindex(columns=METHODS)
        p(f"\nmedian {col} (50k passing):\n" + t.round(4).to_string())
    a = x[(x.fp_xfl <= CUTOFF) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])]
    p("\nSpearman with rel_cd_l1 (first-pass configs, both densities): " + " ".join(
        f"{c}={spearmanr(a.rel_cd_l1, a[c], nan_policy='omit').statistic:.2f}"
        for c in ["rel_dist_band0.01_mean", "rel_self_band0.01_mean", "rel_self_volume_mean", "rel_dist_volume_mean",
                  "rel_st_wrong_frac", "rel_st_tunnel_frac"]))
    p(f"damage counts: {defs_counts}")
    # how often does a tracing failure come with an intact surface?
    tr = a[a.rel_st_wrong_frac > 0.05]
    p(f"tracing damaged (+5 points wrong pixels): {len(tr)}; of them Chamfer ratio <= 1.5: {(tr.rel_cd_l1 <= 1.5).sum()}"
      f", <= 2: {(tr.rel_cd_l1 <= 2).sum()}")
    tun = a[a.rel_st_tunnel_frac > 0.05]
    p(f"tunnelling +5 points: {len(tun)}; Chamfer ratio <= 1.5: {(tun.rel_cd_l1 <= 1.5).sum()}; "
      + ", ".join(f"{r.method}/{r.shape}_{r.n_points // 1000}k {r.cfg}" for r in tun[tun.rel_cd_l1 <= 1.5].itertuples()))
    # ablation with seeds
    ab = ablation_seed_rows(df)
    p("\nablation runs per weight (FP32 rows): " + str(ab[ab.bits >= 32].groupby("w").size().to_dict()))
    p("ablation FP32 failures per weight: " + str(ab[ab.bits >= 32].groupby("w").apply(lambda g: int((g.xfl > CUTOFF).sum())).to_dict()))
    for b, sch in [(32, "none"), (6, "per_channel"), (4, "per_channel"), (8, "per_tensor")]:
        g = ab[(ab.bits == b) & (ab.scheme == sch)]
        for metric in ["xfl", "eik_band0.01_mean", "rel_cd_l1", "rel_eik_band0.01_mean", "rel_dist_band0.01_mean"]:
            h = g if not metric.startswith("rel_") else g[g.fp_xfl <= CUTOFF]
            med = pd.Series({w: nmed(hw, metric) for w, hw in h.groupby("w")})
            ci = {w: bootstrap_ci(h[h.w == w].groupby("shape")[metric].median()) for w in med.index}
            p(f"ablation {b} {sch} {metric}: " + "; ".join(f"w={w:g} {med[w]:.3g} [{ci[w][0]:.3g}, {ci[w][1]:.3g}] n={int((h.w == w).sum())}"
                                                            for w in med.index))
    Path(out).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", type=Path, default=ROOT, help="root for paper/tables, paper/figures, results/")
    args = ap.parse_args()
    style()
    df = load(args.runs)
    x = load_extra(args.runs)
    tab, fig, res = args.out / "paper" / "tables", args.out / "paper" / "figures", args.out / "results"
    for d in (tab, fig, res):
        d.mkdir(parents=True, exist_ok=True)
    table_variants(x, tab / "variants.tex")
    table_trace(x, tab / "trace.tex", load_extra(args.runs, main_only=False), df)
    counts = table_detection(x, tab / "detection.tex")
    if not table_qat(df, tab / "qat.tex"):
        print("no QAT control runs yet: qat.tex left unchanged")
    fig_ablation(df, fig / "ablation.pdf")
    fig_trace(x, fig / "trace.pdf")
    numbers(df, x, res / "paper_numbers_round2.txt", counts)
    print("wrote round-2 tables, figures and results/paper_numbers_round2.txt")


if __name__ == "__main__":
    main()
