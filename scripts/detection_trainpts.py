"""Detection check at the training points (2026-11-28).

    PYTHONPATH=. python scripts/detection_trainpts.py [--device cpu]

A deployer always has the training point cloud. For the 52 passing 50k-point models of the default seed at the six PTQ
settings this evaluates the full-precision field f and the quantized field f_q at the model's own 50k training points
and writes to results/diff_trainpts.csv, over the first 100 points (a random subset, since clouds are stored shuffled)
and over all 50k:
  tq<n>   mean |f_q|          drift of the quantized zero level set from the input samples
  tf<n>   mean |f|            the same for the full-precision model
  td<n>   mean |f_q - f|      the change from full precision, on the input samples
No meshing and no ground truth.
"""
import argparse
import copy
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from paper_figures import CUTOFF  # noqa: E402
from paper_round2 import load_extra  # noqa: E402
from round3_small import SETTINGS, STACK, field_on, find_ckpt  # noqa: E402

OUT = ROOT / "results" / "diff_trainpts.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=STACK)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    roots = [str(ROOT / r) for r in args.runs]
    dev = torch.device(args.device)
    x = load_extra(roots)
    ex = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000) & (x.bits < 32) & x.scheme.isin(["per_tensor", "per_channel"])]
    runs = ex.drop_duplicates("run")[["run", "method"]].values
    done = set(pd.read_csv(OUT).run) if OUT.exists() else set()
    for run, method in runs:
        if run in done:
            continue
        ckpt, base = load_run(find_ckpt(roots, run, method), dev)
        pts, _ = get_shape(ckpt["shape"], str(ROOT / "data" / "processed")).pointcloud(ckpt["n_points"])
        pts = torch.from_numpy(pts.astype("float32")).to(dev)
        f0 = field_on(base, pts)
        sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        rows = []
        for b, s in SETTINGS:
            q_sd, _ = quantize_state_dict(sd, b, s)
            q = copy.deepcopy(base)
            q.net.load_state_dict(q_sd)
            fq = field_on(q, pts)
            row = {"run": run, "method": method, "shape": ckpt["shape"], "bits": b, "scheme": s}
            for n, lab in ((100, "100"), (len(pts), "all")):
                row[f"tq{lab}"] = fq[:n].abs().mean().item()
                row[f"tf{lab}"] = f0[:n].abs().mean().item()
                row[f"td{lab}"] = (fq[:n] - f0[:n]).abs().mean().item()
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"{run}: done", flush=True)


if __name__ == "__main__":
    main()
