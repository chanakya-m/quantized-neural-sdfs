"""Per-layer weight statistics and per-layer sensitivity for every method (review item of 2026-11-10).

    python scripts/weight_stats.py --runs runs_1109/runs [--shape armadillo_50000]

For each weight matrix of each network: size, range, standard deviation, excess kurtosis, the ratio of the
largest to the smallest per-row range (what per-channel scales fix), and the fraction of weights within a
quarter of the 4-bit per-channel step of zero. Sensitivity: quantize that one matrix at 4 bits per channel,
keep the rest in FP32, and measure the mean change of the field from FP32 on the near-surface band B_0.01
(no meshing, so it runs on the Mac in seconds). Writes results/weight_stats.csv and paper/tables/weightstats.tex
(one summary row per method) and prints the Spearman correlation between the statistics and the sensitivity.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.metrics import eval_points  # noqa: E402
from nsdfq.quantize import default_predicate, fake_quant  # noqa: E402

METHODS = ["igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf"]
NAME = {"igr": "IGR w/o normals", "steik": "StEik", "nsh": "NSH", "hotspot": "HotSpot", "neatsdf": "NeatSDF", "heatsdf": "HeatSDF"}


def layer_rows(sd):
    rows = []
    for k, t in sd.items():
        if not default_predicate(k, t):
            continue
        w = t.detach().double().cpu()
        flat = w.reshape(w.shape[0], -1)
        row_range = (flat.max(1).values - flat.min(1).values)
        step_pc = row_range.clamp(min=1e-12) / 15.0  # 4-bit per-channel step (range includes zero below)
        lo, hi = flat.min(1).values.clamp(max=0), flat.max(1).values.clamp(min=0)
        step_pc = (hi - lo) / 15.0
        near0 = (flat.abs() < step_pc[:, None] / 4).double().mean().item()
        rows.append({"key": k, "numel": w.numel(), "range": (w.max() - w.min()).item(), "std": w.std().item(),
                     "kurtosis": float(kurtosis(w.reshape(-1).numpy())),
                     "row_range_ratio": (row_range.max() / row_range.clamp(min=1e-12).min()).item(),
                     "near_zero_frac_4pc": near0, "step_4pc_over_std": (step_pc.mean() / w.std()).item()})
    return rows


@torch.no_grad()
def field_on(model, x):
    out = []
    for i in range(0, x.shape[0], 1 << 15):
        out.append(model(x[i:i + (1 << 15)]).reshape(-1).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_1109/runs")
    ap.add_argument("--shape", default="armadillo_50000")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    rows = []
    for m in METHODS:
        run = Path(args.runs) / m / args.shape
        ckpt, model = load_run(run, dev)
        shape = get_shape(ckpt["shape"], "data/processed")
        gt_pts, _ = shape.ground_truth()
        x = eval_points(gt_pts, n=20000)["band0.01"].to(dev)
        f0 = field_on(model, x)
        sd = model.net.state_dict()
        for r in layer_rows(sd):
            q = copy.deepcopy(model)
            qsd = {k: v.clone() for k, v in sd.items()}
            qsd[r["key"]], _, _ = fake_quant(sd[r["key"]], 4, True)
            q.net.load_state_dict(qsd)
            r["diff_band0.01_4pc"] = (field_on(q, x) - f0).abs().mean().item()
            r["method"] = m
            rows.append(r)
            print(f"{m:8s} {r['key']:28s} n={r['numel']:8d} range={r['range']:.3f} kurt={r['kurtosis']:6.1f} "
                  f"rowratio={r['row_range_ratio']:6.1f} near0={r['near_zero_frac_4pc']:.2f} "
                  f"step/std={r['step_4pc_over_std']:.2f} diff={r['diff_band0.01_4pc']:.2e}", flush=True)
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "weight_stats.csv", index=False)
    for c in ["range", "kurtosis", "row_range_ratio", "near_zero_frac_4pc", "step_4pc_over_std", "numel"]:
        print(f"Spearman({c}, per-layer sensitivity) over all layers: {spearmanr(df[c], df['diff_band0.01_4pc']).statistic:.2f}")
    lines = []
    for m in METHODS:
        g = df[df.method == m]
        top = g.sort_values("diff_band0.01_4pc", ascending=False).iloc[0]
        key = top.key.replace("_", "\\_")
        share = 100 * top["diff_band0.01_4pc"] / g["diff_band0.01_4pc"].sum()
        lines.append(f"{NAME[m]} & {len(g)} & {g['range'].median():.2f} & {g['kurtosis'].median():.1f} & "
                     f"{g.row_range_ratio.median():.1f} & {100 * g.near_zero_frac_4pc.median():.0f}\\% & "
                     f"{g.step_4pc_over_std.median():.2f} & {key} ({share:.0f}\\%)\\\\")
    out = ROOT / "paper" / "tables" / "weightstats.tex"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
