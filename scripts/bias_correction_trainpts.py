"""Bias correction at the training points (2026-11-28, after blind review 6).

    PYTHONPATH=. python scripts/bias_correction_trainpts.py [--device auto]     # evaluate (resumes)
    PYTHONPATH=. python scripts/bias_correction_trainpts.py --summary           # -> results/bias_correction_trainpts.txt

scripts/bias_correction.py computes the offset c = mean(f_q - f) on 100 samples of B_0.01 around the TRUE surface,
which a deployer does not have. Here c is computed at the first 100 of the model's own 50k training points (the
points of scripts/detection_trainpts.py; clouds are stored shuffled) and subtracted at the output in the same way
(corrected() of bias_correction.py). Only 4 bits per channel, the setting the paper reports, and only the Chamfer
distance: a constant shift leaves the gradient and hence the Eikonal residual unchanged. Rows go to
results/bias_correction_trainpts.csv. The summary compares with plain PTQ, with QAT and with the B_0.01 version,
using results/bias_correction.csv for those columns.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from bias_correction import corrected, field_on  # noqa: E402
from evaluate import load_run  # noqa: E402
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import extract_mesh  # noqa: E402
from nsdfq.metrics import surface_metrics  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from round3_small import STACK, find_ckpt  # noqa: E402

OUT = ROOT / "results" / "bias_correction_trainpts.csv"
BC = ROOT / "results" / "bias_correction.csv"
BITS, SCHEME, N = 4, "per_channel", 100


def evaluate(device):
    roots = [str(ROOT / r) for r in STACK]
    bc = pd.read_csv(BC)
    bc = bc[(bc.bits == BITS) & (bc.scheme == SCHEME)]
    done = set(pd.read_csv(OUT).run) if OUT.exists() else set()
    for run, method in bc[["run", "method"]].values:
        if run in done:
            continue
        t0 = time.time()
        ckpt, base = load_run(find_ckpt(roots, run, method), device)
        shape = get_shape(ckpt["shape"], str(ROOT / "data" / "processed"))
        pts, _ = shape.pointcloud(ckpt["n_points"])
        x = torch.from_numpy(pts[:N].astype("float32"))
        gt_pts, gt_nrm = shape.ground_truth()
        floor = json.loads((shape.root / "floor.json").read_text())
        sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        q_sd, _ = quantize_state_dict(sd, BITS, SCHEME)
        q = copy.deepcopy(base)
        q.net.load_state_dict(q_sd)
        q.eval()
        f0, fq = field_on(base, x, device), field_on(q, x, device)
        c = float((fq - f0).mean())
        model, mode = corrected(q, c, x, fq, device)
        mesh, _ = extract_mesh(model, device=device)
        surf = surface_metrics(mesh, gt_pts, gt_nrm)
        row = {"run": run, "method": method, "shape": ckpt["shape"], "bits": BITS, "scheme": SCHEME,
               "bct_offset": c, "bct_mode": mode, "bct_cd_l1": surf["cd_l1"], "floor_cd_l1": floor["cd_l1"],
               "seconds": round(time.time() - t0, 1)}
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(f"{run}: c={c:+.2e} ({mode}) cd/floor={surf['cd_l1'] / floor['cd_l1']:.2f} ({row['seconds']}s)",
              flush=True)


def summary():
    from paper_figures import METHODS
    bc = pd.read_csv(BC)
    bc = bc[(bc.bits == BITS) & (bc.scheme == SCHEME)]
    t = pd.read_csv(OUT)
    d = bc.merge(t[["run", "bct_offset", "bct_mode", "bct_cd_l1"]], on="run")
    d["xflt"] = d.bct_cd_l1 / d.floor_cd_l1
    d["r_bct"] = d.xflt / d.fp_xfl
    L = [f"Bias correction at 100 training points, {BITS} bits {SCHEME}, n={len(d)} models "
         f"(modes {d.bct_mode.value_counts().to_dict()}).",
         "Chamfer ratios to FP32, medians. BC band = offset from 100 B_0.01 samples (bias_correction.csv), BC train = "
         "offset from 100 training points. recov = median of (log PTQ - log BC)/(log PTQ - log QAT) where QAT gains "
         ">5%.",
         f"  {'method':8s} {'n':>3s} {'PTQ':>7s} {'BCband':>7s} {'BCtrain':>8s} {'QAT':>7s} {'recB':>6s} {'recT':>6s}"]
    for m in METHODS + ["all"]:
        h = d if m == "all" else d[d.method == m]
        gain = np.log(h.ptq_xfl) - np.log(h.qat_xfl)
        ok = gain > np.log(1.05)
        rec = {k: ((np.log(h.ptq_xfl) - np.log(h[k]))[ok] / gain[ok]).median() for k in ("xfl", "xflt")}
        L.append(f"  {m:8s} {len(h):3d} {h.r_ptq_xfl.median():7.2f} {h.r_xfl.median():7.2f} {h.r_bct.median():8.2f} "
                 f"{h.r_qat_xfl.median():7.2f} {rec['xfl']:6.2f} {rec['xflt']:6.2f}")
    from scipy.stats import spearmanr
    L.append(f"offsets: rank corr train vs band {spearmanr(d.bct_offset, d.bc_offset)[0]:.3f}, "
             f"median ratio {(d.bct_offset / d.bc_offset).median():.3f}, "
             f"median |c_train - c_band| {(d.bct_offset - d.bc_offset).abs().median():.2e}, "
             f"median |c_band| {d.bc_offset.abs().median():.2e}")
    L.append(f"BC train lowers Chamfer below PTQ on {(d.xflt < d.ptq_xfl).sum()} of {len(d)}; beats QAT on "
             f"{(d.xflt < d.qat_xfl).sum()}; BC band beats QAT on {(d.xfl < d.qat_xfl).sum()}")
    L.append(f"BC train vs BC band, per-model Chamfer ratio: median {(d.xflt / d.xfl).median():.3f}, "
             f"range {(d.xflt / d.xfl).min():.3f} to {(d.xflt / d.xfl).max():.3f}")
    txt = "\n".join(L) + "\n"
    (ROOT / "results" / "bias_correction_trainpts.txt").write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
    else:
        evaluate(pick_device(args.device))


if __name__ == "__main__":
    main()
