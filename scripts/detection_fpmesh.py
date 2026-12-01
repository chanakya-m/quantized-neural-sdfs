"""Detection check without ground truth (2026-11-27, after blind review 5).

    PYTHONPATH=. python scripts/detection_fpmesh.py [--device auto]

The FP32-change check |f_q - f| of the paper (results.tex, detection paragraph) samples B_0.01 around the TRUE surface,
which a deployer does not have. Here the same band is drawn around each model's own FP32 surface: the FP32 field is
meshed with the evaluation's marching cubes (nsdfq.extract.extract_mesh, default grid), 10,000 points are sampled
uniformly by area on that mesh (fixed seed) and offset by isotropic Gaussian noise of std 0.01, as in B_0.01.
For the 52 passing 50k-point models of the default seed at the six PTQ settings this writes the mean |f_q - f| over the
first 100, 1000 and 10000 points to results/diff_fpmesh.csv (columns fpm100, fpm1000, fpm10000).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from nsdfq.extract import extract_mesh  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from paper_figures import CUTOFF  # noqa: E402
from paper_round2 import load_extra  # noqa: E402
from round3_small import SETTINGS, STACK, field_on, find_ckpt  # noqa: E402

OUT = ROOT / "results" / "diff_fpmesh.csv"
N, SIGMA, SEED = 10000, 0.01, 1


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
        rd = find_ckpt(roots, run, method)
        ckpt, base = load_run(rd, dev)
        mesh, info = extract_mesh(base, device=dev)
        assert mesh is not None, run
        g = np.random.default_rng(SEED)
        pts, _ = mesh.sample(N, return_index=True, seed=SEED) if "seed" in mesh.sample.__code__.co_varnames else (
            mesh.sample(N, return_index=True))
        pts = np.asarray(pts, dtype=np.float32) + SIGMA * g.standard_normal((N, 3)).astype(np.float32)
        pts = torch.from_numpy(pts).to(dev)
        f0 = field_on(base, pts)
        sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        rows = []
        for b, s in SETTINGS:
            q_sd, _ = quantize_state_dict(sd, b, s)
            q = copy.deepcopy(base)
            q.net.load_state_dict(q_sd)
            d = (field_on(q, pts) - f0).abs()
            rows.append({"run": run, "method": method, "shape": ckpt["shape"], "bits": b, "scheme": s,
                         **{f"fpm{n}": d[:n].mean().item() for n in (100, 1000, 10000)}})
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"{run}: done", flush=True)


if __name__ == "__main__":
    main()
