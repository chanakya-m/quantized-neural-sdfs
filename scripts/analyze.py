"""Tables and figures from all results.

    python scripts/analyze.py                  # reads runs/, writes results/analysis/
    python scripts/analyze.py --runs runs_test --out results/analysis_test

Works on partial results (run it any time during a sweep). Degradation is always relative to
the same model's own full-precision row: ratio q/fp32 for error metrics, difference q - fp32
for score metrics. Values are medians over shapes.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nsdfq.records import load_results  # noqa: E402

ERRORS = ["cd_l1", "hausdorff", "eik_band0.01_mean", "eik_volume_mean", "dist_band0.01_mean", "dist_volume_mean"]
SCORES = ["fscore@0.01", "normal_consistency"]
NICE = {
    "cd_l1": "Chamfer L1", "hausdorff": "Hausdorff", "fscore@0.01": "F-score@0.01",
    "normal_consistency": "normal consistency", "eik_band0.01_mean": "Eikonal residual, band 0.01",
    "eik_volume_mean": "Eikonal residual, volume", "dist_band0.01_mean": "distance error, band 0.01",
    "dist_volume_mean": "distance error, volume",
}
METHOD_ORDER = ["igr", "steik", "nsh", "neatsdf", "hotspot", "heatsdf"]
# The six-method benchmark on the ten main shapes. Other untagged runs (the feature-grid model, the bunny
# scan) are reported separately and must not enter the main summaries.
MAIN_SHAPES = ["armadillo", "bunny", "cow", "dragon", "teapot", "sn_sofa", "sn_display", "sn_phone", "sn_table",
               "sn_lamp"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["variant"] = df["tag"].fillna("").str.replace(r"(^|_)smoke$", "", regex=True)
    # json_normalize flattens the qat dict into qat.bits, qat.scheme, ...; plain runs have qat = None.
    # QAT fine-tunes; full-precision fine-tuning controls (qat.control) are flagged separately.
    ctrl = (df["qat.control"].fillna(False).astype(bool) if "qat.control" in df
            else pd.Series(False, index=df.index))
    df["is_ft_control"] = ctrl
    df["is_qat"] = (df["qat.bits"].notna() & ~ctrl) if "qat.bits" in df else False
    df["in_main_set"] = df["method"].isin(METHOD_ORDER) & df["shape"].isin(MAIN_SHAPES)
    df["config"] = np.where(df["bits"] >= 32, "fp32", "int" + df["bits"].astype(str) + " " + df["scheme"])
    fp = df[df["bits"] >= 32].set_index("run")
    for m in ERRORS + SCORES:
        if m not in df:
            continue
        base = df["run"].map(fp[m])
        df[f"rel_{m}"] = df[m] / base if m in ERRORS else df[m] - base
    return df


def main_rows(df):
    """The six-method benchmark: untagged, non-QAT runs."""
    return df[(df["variant"] == "") & ~df["is_qat"] & df["in_main_set"]]


def ordered(methods):
    return [m for m in METHOD_ORDER if m in set(methods)] + sorted(set(methods) - set(METHOD_ORDER))


def fig_degradation(df, density, scheme, path):
    d = main_rows(df)
    d = d[(d["n_points"] == density) & ((d["scheme"] == scheme) | (d["bits"] >= 32))]
    if d.empty:
        return False
    metrics = [m for m in ERRORS + SCORES if f"rel_{m}" in d]
    bits = sorted(d["bits"].unique(), reverse=True)
    fig, axes = plt.subplots(2, (len(metrics) + 1) // 2, figsize=(4 * ((len(metrics) + 1) // 2), 7))
    for ax, m in zip(axes.flat, metrics):
        for meth in ordered(d["method"]):
            g = d[d["method"] == meth].groupby("bits")[f"rel_{m}"].median().reindex(bits)
            ax.plot(range(len(bits)), g.values, marker="o", label=meth)
        ax.set_xticks(range(len(bits)), [("fp32" if b >= 32 else str(b)) for b in bits])
        ax.set_title(NICE.get(m, m), fontsize=9)
        if m in ERRORS:
            ax.set_yscale("log")
            ax.set_ylabel("quantized / fp32")
        else:
            ax.set_ylabel("quantized - fp32")
        ax.set_xlabel("bits")
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"Degradation vs bit width ({scheme}, {density} points; median over shapes)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def fig_surface_vs_field(df, path):
    d = main_rows(df)
    d = d[(d["bits"] < 32)]
    if d.empty or "rel_eik_band0.01_mean" not in d:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, field in zip(axes, ["eik_band0.01_mean", "dist_band0.01_mean"]):
        for meth in ordered(d["method"]):
            g = d[d["method"] == meth]
            ax.scatter(g["rel_cd_l1"], g[f"rel_{field}"], s=14, alpha=0.7, label=meth)
        lim = [0.5, max(2.0, np.nanmax(d[["rel_cd_l1", f"rel_{field}"]].values) * 1.2)]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Chamfer L1: quantized / fp32")
        ax.set_ylabel(f"{NICE[field]}: quantized / fp32")
    axes[0].legend(fontsize=7)
    fig.suptitle("Do the surface and the field degrade together? (every run x quantized config)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def eikonal_weight(row):
    p = row.get("cfg.eikonal_decay_params")
    return float(p[-1]) if isinstance(p, (list, tuple)) else np.nan


def fig_ablation(df, path):
    d = df[(df["method"] == "hotspot") & ~df["is_qat"]].copy()
    d = d[d["variant"].str.match(r"^(eik\d+)?$")]
    if d["variant"].nunique() < 2:
        return None
    d["eik_weight"] = d.apply(eikonal_weight, axis=1)
    density = d[d["variant"] != ""]["n_points"].max()
    d = d[(d["n_points"] == density) & (d["scheme"].isin(["per_channel", "none"]))]
    metrics = ["cd_l1", "eik_band0.01_mean", "eik_volume_mean", "dist_band0.01_mean"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.8))
    for ax, m in zip(axes, metrics):
        for b in sorted(d["bits"].unique(), reverse=True):
            g = d[d["bits"] == b].groupby("eik_weight")[m].median()
            ax.plot(g.index, g.values, marker="o", label="fp32" if b >= 32 else f"int{b} per-channel")
        ax.set_yscale("log")
        ax.set_xlabel("HotSpot Eikonal weight")
        ax.set_title(NICE[m], fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Ablation: HotSpot Eikonal weight ({density} points; median over shapes; absolute values)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    t = d.groupby(["eik_weight", "config"])[[f"rel_{m}" for m in metrics] + metrics].median()
    return t


def run_key(path: str) -> str:
    """The `run` column's form of a run directory: relative to the project root."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    try:
        return str(Path(os.path.abspath(p)).relative_to(ROOT))
    except ValueError:
        return str(p)


def qat_table(df):
    """Each QAT model next to post-training quantization of the run it was fine-tuned from."""
    q = df[df["is_qat"] & (df["bits"] < 32)]
    if q.empty:
        return None
    rows = []
    for _, r in q.iterrows():
        src = df[(df["run"] == run_key(r["qat.source"])) & ~df["is_qat"]]
        fp = src[src["bits"] >= 32]
        ptq = src[(src["bits"] == r["bits"]) & (src["scheme"] == r["scheme"])]
        for m in ["cd_l1", "fscore@0.01", "eik_band0.01_mean", "eik_volume_mean", "dist_band0.01_mean"]:
            rows.append({"method": r["method"], "shape": r["shape"], "n_points": r["n_points"],
                         "config": r["config"], "metric": m,
                         "fp32": fp[m].iloc[0] if len(fp) else np.nan,
                         "ptq": ptq[m].iloc[0] if len(ptq) else np.nan, "qat": r[m]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = ap.parse_args()
    df = load_results(*args.runs)
    if df.empty:
        sys.exit(f"no results found under {args.runs}")
    df = prepare(df)
    args.out.mkdir(parents=True, exist_ok=True)
    made = []

    df.drop(columns=[c for c in df.columns if c.startswith(("cfg.", "eval_env."))]).to_csv(
        args.out / "all_rows.csv", index=False)
    made.append("all_rows.csv")
    keys = ["method", "variant", "n_points"]
    fp = df[(df["bits"] >= 32) & ~df["is_qat"]]
    fp.groupby(keys)[[m for m in ERRORS + SCORES if m in df] + ["n_params"]].median().to_csv(
        args.out / "fp32_baselines.csv")
    made.append("fp32_baselines.csv")
    rel = [f"rel_{m}" for m in ERRORS + SCORES if f"rel_{m}" in df]
    df[~df["is_qat"]].groupby(keys + ["config"])[rel + ["compression"]].median().to_csv(
        args.out / "degradation.csv")
    made.append("degradation.csv")

    for density in sorted(main_rows(df)["n_points"].unique()):
        for scheme in sorted(set(df["scheme"]) - {"none"}):
            name = f"degradation_{scheme}_{density}.png"
            if fig_degradation(df, density, scheme, args.out / name):
                made.append(name)
    if fig_surface_vs_field(df, args.out / "surface_vs_field.png"):
        made.append("surface_vs_field.png")
    t = fig_ablation(df, args.out / "ablation_hotspot_eikonal.png")
    if t is not None:
        t.to_csv(args.out / "ablation_hotspot_eikonal.csv")
        made += ["ablation_hotspot_eikonal.png", "ablation_hotspot_eikonal.csv"]
    q = qat_table(df)
    if q is not None:
        q.to_csv(args.out / "qat_vs_ptq.csv", index=False)
        made.append("qat_vs_ptq.csv")

    n_runs = df["run"].nunique()
    print(f"{len(df)} rows from {n_runs} runs -> {args.out}/")
    for m in made:
        print("  " + m)


if __name__ == "__main__":
    main()
