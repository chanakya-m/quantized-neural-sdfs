"""Analysis of the round-3 evaluation checks (results_round3.jsonl from scripts/evaluate_round3.py).

    python scripts/analyze_round3.py            (default: the full analysis stack, later roots win)

Joins each check to the main results (results.jsonl, same model, same bits and scheme) on
method/shape/n_points/tag and reports, for passing models (FP32 Chamfer within CUTOFF x the floor):

own    Eikonal residual in the band around the model's own zero level set against the band around the true
       surface (B_0.01): per-setting medians and the Spearman correlation across models.
noise  Gaussian weight noise with the per-channel rounding variance (sigma = step / sqrt(12)) against rounding
       itself at 8 and 4 bits per channel: degradation ratios for Chamfer, Eikonal and distance error.
mc512  Marching cubes at 512^3 against 256^3 for FP32 and 8/4 bits per channel: Chamfer over the floor and the
       degradation factor at both resolutions.
int8   PyTorch's int8 engine (uint8 static activations) against 8-bit per-channel fake quantization: Chamfer
       and distance-error degradation.
Writes results/paper_numbers_round3b.txt and paper/tables/round3checks.tex (one row per method).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import CUTOFF, METHODS, NAME, load  # noqa: E402

STACK = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
         "runs_1113/runs"] + [f"runs_b{i}/runs" for i in range(1, 8)]
KEY = ["method", "shape", "n_points", "tag"]
SETTINGS = [(8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
            (4, "per_tensor"), (4, "per_channel")]


def load_round3(roots):
    """Union of results_round3.jsonl under every root; duplicate (model, check, bits, scheme, seed) rows keep the last root's."""
    rows = []
    for root in roots:
        for f in sorted(Path(root).rglob("results_round3.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["tag"] = df["tag"].fillna("")
    return df.drop_duplicates(subset=KEY + ["check", "bits", "scheme", "seed"], keep="last")


def fmt(v, nd=2):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def med(s):
    s = s.dropna()
    return float(s.median()) if len(s) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=STACK, help="main results roots, later roots win")
    ap.add_argument("--round3", nargs="*", default=[], help="additional roots with results_round3.jsonl")
    args = ap.parse_args()
    main_df = load([str(ROOT / r) for r in args.runs])
    main_df["tag"] = main_df["tag"].fillna("")
    main_df = main_df[(main_df.fp_xfl <= CUTOFF) & (main_df.variant == "") & ~main_df.is_qat & ~main_df.is_ft_control]
    main_df = main_df[main_df.n_points == 50000]                     # the 50k-point models, as in the table caption
    r3 = load_round3([str(ROOT / r) for r in args.runs] + args.round3)
    passing = main_df[KEY].drop_duplicates()
    r3 = r3.merge(passing, on=KEY)
    L = []
    p = L.append
    fp = main_df[main_df.bits >= 32].set_index(KEY)
    q = main_df[main_df.bits < 32].set_index(KEY + ["bits", "scheme"])
    summary = {m: {} for m in METHODS}

    # 1. own-surface band
    own = r3[r3.check == "own"].set_index(KEY + ["bits", "scheme"])
    p("Own-surface band B_0.01 around the model's own zero level set (own) against the band around the true surface (true)")
    p("  per setting: n, median Eikonal true / own, Spearman(true, own) across models, median own/true ratio; FP32 row first")
    o32 = own[own.index.get_level_values("bits") >= 32].reset_index(level=["bits", "scheme"], drop=True)
    if len(o32):
        t = fp["eik_band0.01_mean"].reindex(o32.index)
        p(f"  FP32: n={len(o32)} true={med(t):.3f} own={med(o32['eik_own0.01_mean']):.3f} "
          f"rho={spearmanr(t, o32['eik_own0.01_mean'], nan_policy='omit').statistic:.2f} "
          f"own/true={med(o32['eik_own0.01_mean'] / t):.2f}")
    for b, s in SETTINGS:
        try:
            g = own.xs((b, s), level=("bits", "scheme"))
        except KeyError:
            continue
        t = q["eik_band0.01_mean"].reindex([(k[0], k[1], k[2], k[3], b, s) for k in g.index])
        t.index = g.index
        rho = spearmanr(t, g["eik_own0.01_mean"], nan_policy="omit").statistic if len(g) > 2 else float("nan")
        p(f"  {b} {s}: n={len(g)} true={med(t):.3f} own={med(g['eik_own0.01_mean']):.3f} rho={rho:.2f} "
          f"own/true={med(g['eik_own0.01_mean'] / t):.2f}")
        if (b, s) == (4, "per_channel"):
            for m in METHODS:
                gm = g[g.index.get_level_values("method") == m]
                tm = t[t.index.get_level_values("method") == m]
                summary[m]["own_true4"] = med(tm)
                summary[m]["own_own4"] = med(gm["eik_own0.01_mean"])
    p("  per method at 4 per channel, median Eikonal true / own: " + "  ".join(
        f"{m}={fmt(summary[m].get('own_true4'), 3)}/{fmt(summary[m].get('own_own4'), 3)}" for m in METHODS))

    # 2. noise control
    noise = r3[r3.check == "noise"].set_index(KEY + ["bits"])
    p("\nGaussian noise with the per-channel rounding variance against rounding, per-channel. Degradation = value / own FP32;")
    p("  reported: median degradation under noise, under rounding, and the median ratio noise/rounding (n models)")
    for b in (8, 4):
        try:
            g = noise.xs(b, level="bits")
        except KeyError:
            continue
        idx = [(k[0], k[1], k[2], k[3], b, "per_channel") for k in g.index]
        for metric in ["cd_l1", "eik_band0.01_mean", "dist_band0.01_mean", "eik_volume_mean"]:
            base = fp[metric].reindex(g.index)
            dn = (g[metric].values / base.values)
            dr = q[metric].reindex(idx).values / base.values
            ratio = pd.Series(dn / dr, index=g.index)
            p(f"  {b} bits {metric}: noise={np.nanmedian(dn):.2f} rounding={np.nanmedian(dr):.2f} "
              f"noise/rounding={np.nanmedian(ratio):.2f} (n={len(g)})")
            if metric == "cd_l1":
                for m in METHODS:
                    summary[m][f"noise_ratio{b}"] = med(ratio[ratio.index.get_level_values("method") == m])
                    summary[m][f"noise_deg{b}"] = med(pd.Series(dn, index=g.index)[g.index.get_level_values("method") == m])
        p("    per method cd_l1 noise/rounding: " + "  ".join(f"{m}={fmt(summary[m].get(f'noise_ratio{b}'))}" for m in METHODS))

    # 3. marching cubes 512^3
    mc = r3[r3.check == "mc512"].set_index(KEY + ["bits", "scheme"])
    p("\nMarching cubes 512^3 against 256^3: Chamfer over the sampling floor (xfl) and degradation factor rel_cd_l1")
    m32 = mc[mc.index.get_level_values("bits") >= 32].reset_index(level=["bits", "scheme"], drop=True)
    if len(m32):
        x256 = fp["xfl"].reindex(m32.index)
        x512 = m32["cd_l1"] / m32["floor_cd_l1"]
        p(f"  FP32: n={len(m32)} xfl 256={med(x256):.2f} 512={med(x512):.2f} median 512/256 Chamfer={med(m32['cd_l1'] / fp['cd_l1'].reindex(m32.index)):.2f}")
        for m in METHODS:
            sel = m32.index.get_level_values("method") == m
            summary[m]["mc_fp_ratio"] = med((m32["cd_l1"] / fp["cd_l1"].reindex(m32.index))[sel])
    for b in (8, 4):
        try:
            g = mc.xs((b, "per_channel"), level=("bits", "scheme"))
        except KeyError:
            continue
        idx = [(k[0], k[1], k[2], k[3], b, "per_channel") for k in g.index]
        d512 = g["cd_l1"].values / m32["cd_l1"].reindex(g.index).values
        d256 = q["rel_cd_l1"].reindex(idx).values
        p(f"  {b} per channel: n={len(g)} degradation median 256={np.nanmedian(d256):.2f} 512={np.nanmedian(d512):.2f} "
          f"rho={spearmanr(d256, d512, nan_policy='omit').statistic:.2f}")
        for m in METHODS:
            sel = g.index.get_level_values("method") == m
            summary[m][f"mc_deg256_{b}"] = float(np.nanmedian(d256[sel])) if sel.any() else float("nan")
            summary[m][f"mc_deg512_{b}"] = float(np.nanmedian(d512[sel])) if sel.any() else float("nan")

    # 4. int8 engine: every layer on the integer path (int8_engine) and outer layers in FP32 (int8_engine_io; the older int8_engine_fl rows are ignored)
    for scheme, tag, label in [("int8_engine", "int8_engine", "every layer on the integer path"),
                               ("int8_engine_io", "int8_fl", "input and output layers in FP32")]:
        e = r3[(r3.check == "int8") & (r3.scheme == scheme)].set_index(KEY)
        p(f"\nPyTorch int8 engine, {label}, against 8-bit per-channel fake quantization")
        if not len(e):
            p("  no rows yet")
            continue
        idx = [(k[0], k[1], k[2], k[3], 8, "per_channel") for k in e.index]
        for metric in ["cd_l1", "dist_band0.01_mean", "dist_volume_mean"]:
            base = fp[metric].reindex(e.index).values
            de = e[metric].values / base
            dq = q[metric].reindex(idx).values / base
            p(f"  {metric}: engine={np.nanmedian(de):.2f} fake={np.nanmedian(dq):.2f} engine/fake={np.nanmedian(de / dq):.2f} (n={len(e)})")
            if metric == "cd_l1":
                for m in METHODS:
                    sel = e.index.get_level_values("method") == m
                    summary[m][tag] = float(np.nanmedian(de[sel])) if sel.any() else float("nan")
                    if scheme == "int8_engine":
                        summary[m]["int8_fake"] = float(np.nanmedian(dq[sel])) if sel.any() else float("nan")
        xfl_e = e["cd_l1"] / e["floor_cd_l1"]
        p("  Chamfer over the floor per method (median): " + "  ".join(
            f"{m}={fmt(med(xfl_e[xfl_e.index.get_level_values('method') == m]))}" for m in METHODS))
        p(f"  models above {CUTOFF}x the floor: {int((xfl_e > CUTOFF).sum())} of {len(e)}")
        p("    per method cd_l1 degradation (engine / fake): " + "  ".join(
            f"{m}={fmt(summary[m].get(tag))}/{fmt(summary[m].get('int8_fake'))}" for m in METHODS))

    # table: one row per method
    lines = []
    for m in METHODS:
        s = summary[m]
        lines.append(" & ".join([NAME[m],
                                 fmt(s.get("own_true4"), 3), fmt(s.get("own_own4"), 3),
                                 fmt(s.get("noise_ratio8")), fmt(s.get("noise_ratio4")),
                                 fmt(s.get("mc_deg256_4")), fmt(s.get("mc_deg512_4")),
                                 fmt(s.get("int8_fake")), fmt(s.get("int8_engine")),
                                 fmt(s.get("int8_fl"))]) + "\\\\")
    out = ROOT / "paper" / "tables" / "round3checks.tex"
    out.write_text("\n".join(lines) + "\n")
    txt = ROOT / "results" / "paper_numbers_round3b.txt"
    txt.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("\n".join(lines))
    print("wrote", out, "and", txt)


if __name__ == "__main__":
    main()
