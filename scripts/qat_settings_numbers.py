"""QAT at every PTQ setting against PTQ of the same models: numbers for the paper text (2026-11-13, all QAT data
since 2026-11-23).

    python scripts/qat_settings_numbers.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs runs_1113/runs runs_b1/runs runs_b2/runs \
        runs_b3/runs runs_b4/runs runs_b5/runs runs_b6/runs \
        runs_b7/runs

Models (scripts/qat_pop.py): every fine-tuned model of the default Eikonal weight at 50k points (standard and
ShapeNet shapes, all seeds), each evaluated at the setting it was fine-tuned for, whose source model passes the
failure cutoff. Every ratio and difference is taken against that source model at full precision, and PTQ is the same
source model quantized at the same setting, so QAT and PTQ are compared on identical models. Levels are medians over
shapes of the per-shape median over seeds (per method), and over (method, shape) units when pooled over methods.

Chamfer, near-surface Eikonal and distance-error ratios use every model (results.jsonl). The self-distance error,
the overestimated share and the sphere-tracing rises need the source's results_extra.jsonl, which the seed-1/seed-2
source models do not have (configs/seeds*.yaml ran without the extra pass); those columns cover the default seed.
The control (ft4pc, then PTQ) is summarised the same way. Writes results/qat_settings_numbers.txt and .csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import METHODS, NAME, load  # noqa: E402
from paper_round2 import load_extra  # noqa: E402
from qat_pop import QAT_SETTINGS as SETTINGS, population  # noqa: E402

SHORT = {(b, s): f"{b} per {'channel' if s == 'per_channel' else 'tensor'}" for b, s in SETTINGS}
RATIO = ["cd_l1", "eik_band0.01_mean", "dist_band0.01_mean"]
XRATIO = ["self_band0.01_mean"]
DIFF = ["dist_band0.01_over_frac", "st_wrong_frac", "st_tunnel_frac"]


def unit(d, cols, by=("method", "bits", "scheme")):
    return d.groupby(list(by) + ["shape"], as_index=False)[cols].median()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    df = load(a.runs)
    x = load_extra(a.runs, main_only=False)
    q = population(df, "qat", ratios=RATIO, ptq=True)
    qx = population(x, "qat", ratios=XRATIO, diffs=DIFF, ptq=True)  # default seed: sources with extra rows
    c = population(df, "ft", ratios=RATIO, ptq=True)
    cols = [f"{k}rel_{m}" for k in ("", "ptq_") for m in RATIO]
    xcols = [f"{k}rel_{m}" for k in ("", "ptq_") for m in XRATIO + DIFF]
    lines = []
    p = lambda s="": (print(s), lines.append(s))  # noqa: E731
    p(f"{len(q)} QAT models with a passing source and a PTQ counterpart ({q['shape'].nunique()} shapes, seeds "
      f"{sorted(q.qseed.unique())}); {len(qx)} with extra metrics on the source (default seed); roots {a.runs}")
    p("per method and setting: models/shapes, level PTQ -> QAT of the Chamfer | Eikonal | distance-error ratio; "
      "[default seed] self-distance ratio, rise in points of the overestimated share | wrong pixels | tunnelling")
    u, ux, uc = unit(q, cols), unit(qx, xcols), unit(c, cols)
    out = []
    for m in METHODS:
        for b, s in SETTINGS:
            sel = lambda t: t[(t.method == m) & (t.bits == b) & (t.scheme == s)]  # noqa: E731
            g, gx, gm = sel(u), sel(ux), sel(q)
            if g.empty:
                continue
            r = " | ".join(f"{g[f'ptq_rel_{k}'].median():.2f}->{g[f'rel_{k}'].median():.2f}" for k in RATIO)
            sx = f"{gx[f'ptq_rel_{XRATIO[0]}'].median():.2f}->{gx[f'rel_{XRATIO[0]}'].median():.2f}"
            f = " | ".join(f"{100 * gx[f'ptq_rel_{k}'].median():+.1f}->{100 * gx[f'rel_{k}'].median():+.1f}" for k in DIFF)
            p(f"  {NAME[m]:16s} {SHORT[(b, s)]:15s} n={len(gm)}/{len(g)}  {r}   [{len(gx)}] {sx}  {f}")
            out.append({"method": m, "bits": b, "scheme": s, "models": len(gm), "shapes": len(g),
                        **{k: g[k].median() for k in cols}, **{k: gx[k].median() for k in xcols}})
    p("\npooled over methods, per setting (median over method x shape units of the per-shape seed median):")
    for b, s in SETTINGS:
        g = u[(u.bits == b) & (u.scheme == s)]
        gm = q[(q.bits == b) & (q.scheme == s)]
        gc = uc[(uc.bits == b) & (uc.scheme == s)]
        better = (gm.rel_cd_l1 < gm.ptq_rel_cd_l1).mean() * 100
        i = g.rel_cd_l1.idxmax()
        p(f"  {SHORT[(b, s)]:15s} models={len(gm)} units={len(g)} Chamfer {g.ptq_rel_cd_l1.median():.2f}->"
          f"{g.rel_cd_l1.median():.2f} (QAT better on {better:.0f}% of models), Eikonal "
          f"{g['ptq_rel_eik_band0.01_mean'].median():.2f}->{g['rel_eik_band0.01_mean'].median():.2f}, distance "
          f"{g['ptq_rel_dist_band0.01_mean'].median():.2f}->{g['rel_dist_band0.01_mean'].median():.2f}; "
          f"control Chamfer {gc.rel_cd_l1.median():.2f} = {(gc.rel_cd_l1 / gc.ptq_rel_cd_l1).median():.2f} x PTQ "
          f"(per unit); max unit QAT Chamfer {g.rel_cd_l1.max():.2f} ({NAME[g.loc[i, 'method']]}, {g.loc[i, 'shape']})")
    # 2026-11-25: paired control factor = control Chamfer / PTQ Chamfer of the same source model at the same setting,
    # per model, then the median over seeds of a shape and the median over shapes (results.tex QAT paragraph)
    cc = c.assign(cp=c.rel_cd_l1 / c.ptq_rel_cd_l1)
    p("\npaired control factor (control/PTQ Chamfer per model; nested median) at 4 per channel: " + "  ".join(
        f"{NAME[m]} {cc[(cc.method == m) & (cc.bits == 4) & (cc.scheme == 'per_channel')].groupby('shape').cp.median().median():.3f}"
        for m in METHODS))
    p("\nper method, the largest per-shape QAT Chamfer ratio over all six settings and the Eikonal ratio range:")
    for m in METHODS:
        g = u[u.method == m]
        i = g.rel_cd_l1.idxmax()
        p(f"  {NAME[m]:16s} {g.rel_cd_l1.max():.2f} at {SHORT[(g.loc[i, 'bits'], g.loc[i, 'scheme'])]} on "
          f"{g.loc[i, 'shape']}; QAT Eikonal ratio {g['rel_eik_band0.01_mean'].min():.2f} to "
          f"{g['rel_eik_band0.01_mean'].max():.2f}")
    p("\nNeatSDF / HeatSDF: share of per-shape units whose QAT near-surface Eikonal ratio exceeds PTQ, per setting:")
    for m in ["neatsdf", "heatsdf"]:
        p(f"  {NAME[m]}: " + "; ".join(
            f"{SHORT[(b, s)]} {int((g['rel_eik_band0.01_mean'] > g['ptq_rel_eik_band0.01_mean']).sum())}/{len(g)}"
            for b, s in SETTINGS for g in [u[(u.method == m) & (u.bits == b) & (u.scheme == s)]]))
        p(f"  {NAME[m]} control: " + "; ".join(
            f"{SHORT[(b, s)]} {int((g['rel_eik_band0.01_mean'] > g['ptq_rel_eik_band0.01_mean']).sum())}/{len(g)}"
            for b, s in SETTINGS for g in [uc[(uc.method == m) & (uc.bits == b) & (uc.scheme == s)]]))
    res = ROOT / "results" / "qat_settings_numbers.txt"
    res.write_text("\n".join(lines) + "\n")
    pd.DataFrame(out).to_csv(res.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
