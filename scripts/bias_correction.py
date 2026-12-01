"""Bias correction after PTQ: a no-training baseline for QAT (review of 2026-11-11).

    python scripts/bias_correction.py --runs runs_1111b/runs [--settings 4pc 6pc 8pt] [--part 1/2]
    python scripts/bias_correction.py --runs runs_1111b/runs --summary     # tables only
    python scripts/bias_correction.py --runs runs_1111b/runs --summary --stack runs_1109/runs \
        runs_dupfix/runs runs_1123/runs runs_1111b/runs runs_1113/runs \
        runs_b1/runs ... runs_b7/runs      # 2026-11-23, every default-seed QAT model

Quantization adds a roughly constant offset to the field (results/offset_split.txt). QAT keeps the biases in
FP32 and can absorb that offset. This baseline removes it without training, as in the bias correction of
Nagel et al. (2019): quantize with PTQ, compute c = mean(f_q - f) on the 100 near-surface samples the FP32-change
check uses (B_0.01, eval_points(n=10000, seed=1)[:100], as in scripts/round3_small.py), then subtract c from the
output. The subtraction is done by shifting the bias of the network's output Linear (the one Linear with a
single output, which every method adds directly into f: NeatSDF's quadratic head x^T A x is added beside it) by
c / out_scale, where out_scale is the frame scale of CanonicalSDF. The script checks that the shift moves f by
exactly -c on the sample and falls back to subtracting c in a wrapper if it does not (reported in the row).

For every main-benchmark run (six methods, standard and ShapeNet shapes, 50k points, untagged) and setting it
writes <run>/results_biascorr.jsonl with the main evaluation's surface and field metrics plus
  bc_offset       c
  bc_mode         "bias" or "wrapper"
  diff_band0.01_mean / _p90   |f_bc - f| on the paper's B_0.01 points (the change from full precision)
  diffq_band0.01_mean         |f_q - f| for the uncorrected PTQ model on the same points
Rows already present are skipped. --summary compares with plain PTQ and QAT and writes
results/bias_correction.txt and results/bias_correction.csv.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from evaluate_extra import run_list  # noqa: E402
from nsdfq import pick_device, records  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import DEFAULT_RES, extract_mesh  # noqa: E402
from nsdfq.metrics import N_RECON_SAMPLES, eval_points, field_metrics, surface_metrics  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402

RESULTS = "results_biascorr.jsonl"
SETTINGS = {"8pt": (8, "per_tensor"), "8pc": (8, "per_channel"), "6pt": (6, "per_tensor"),
            "6pc": (6, "per_channel"), "4pt": (4, "per_tensor"), "4pc": (4, "per_channel")}
N_DETECT = 100


@torch.no_grad()
def field_on(model, x, device):
    return torch.cat([model(x[i:i + (1 << 15)].to(device)).reshape(-1).float().cpu()
                      for i in range(0, len(x), 1 << 15)])


class Shifted(nn.Module):
    def __init__(self, field, c):
        super().__init__()
        self.field, self.c = field, c

    def forward(self, x):
        return self.field(x) - self.c


def output_linear(model):
    lin = [m for m in model.net.modules() if isinstance(m, nn.Linear) and m.out_features == 1 and m.bias is not None]
    return lin[-1] if len(lin) == 1 else None


def corrected(model, c, x_det, f_det_q, device):
    """Subtract c from the field by shifting the output bias; check it, else wrap."""
    m = copy.deepcopy(model)
    lin = output_linear(m)
    if lin is not None:
        with torch.no_grad():
            lin.bias -= c / float(m.out_scale)
        shift = field_on(m, x_det, device) - f_det_q
        if torch.allclose(shift, torch.full_like(shift, -c), atol=1e-5 + 1e-4 * abs(c)):
            return m.eval(), "bias"
    return Shifted(model, c).eval(), "wrapper"


def evaluate_run(run, settings, device, mc_res, n_recon):
    run_key = str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
    results = run / RESULTS
    done = {(r["bits"], r["scheme"]) for r in records.read_rows(results)}
    todo = [SETTINGS[s] for s in settings if SETTINGS[s] not in done]
    if not todo:
        return
    ckpt, base = load_run(run, device)
    shape = get_shape(ckpt["shape"], str(ROOT / "data" / "processed"))
    gt_pts, gt_nrm = shape.ground_truth()
    gt_mesh = shape.mesh()
    floor = json.loads((shape.root / "floor.json").read_text())
    x_det = eval_points(gt_pts, n=10000, seed=1)["band0.01"][:N_DETECT]
    x_band = eval_points(gt_pts)["band0.01"]
    f_det, f_band = field_on(base, x_det, device), field_on(base, x_band, device)
    fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
    for bits, scheme in todo:
        t0 = time.time()
        q_sd, _ = quantize_state_dict(fp_sd, bits, scheme)
        q = copy.deepcopy(base)
        q.net.load_state_dict(q_sd)
        q.eval()
        f_det_q = field_on(q, x_det, device)
        c = float((f_det_q - f_det).mean())
        model, mode = corrected(q, c, x_det, f_det_q, device)
        mesh, ext = extract_mesh(model, res=mc_res, device=device)
        surf = surface_metrics(mesh, gt_pts, gt_nrm, n_recon=n_recon)
        fld = field_metrics(model, gt_pts, gt_mesh, device=device)
        e = (field_on(model, x_band, device) - f_band).abs()
        eq = (field_on(q, x_band, device) - f_band).abs()
        row = {"method": ckpt["method"], "shape": ckpt["shape"], "n_points": ckpt["n_points"],
               "tag": ckpt.get("tag", ""), "run": run_key, "bits": bits, "scheme": scheme,
               "bc_offset": c, "bc_mode": mode, "bc_n_detect": N_DETECT,
               **ext, **surf, **fld,
               "diff_band0.01_mean": float(e.mean()), "diff_band0.01_p90": float(torch.quantile(e, 0.9)),
               "diffq_band0.01_mean": float(eq.mean()),
               "floor_cd_l1": floor["cd_l1"], "eval_seconds": round(time.time() - t0, 1),
               "eval_env": records.environment(), "pass": "biascorr_2026-11-11"}
        records.append(row, results)
        print(f"{run_key} {bits} {scheme:12s} c={c:+.2e} ({mode}) cd={surf['cd_l1']:.3e} "
              f"eikB={fld['eik_band0.01_mean']:.3f} distB={fld['dist_band0.01_mean']:.2e} "
              f"diff {float(eq.mean()):.2e}->{float(e.mean()):.2e} ({row['eval_seconds']}s)", flush=True)


# ------------------------------------------------------------------ summary
def summary(runs_root, stack=None):
    """stack (2026-11-23): the full analysis stack for the PTQ and QAT rows (later roots win), so the QAT
    counterparts on the ShapeNet shapes count too. Bias correction exists for the default-seed models only."""
    import pandas as pd
    from paper_figures import CUTOFF, METHODS, load

    df = load([str(r) for r in stack] if stack else [str(runs_root)])
    bc = pd.DataFrame([r for p in sorted(Path(runs_root).glob(f"*/*/{RESULTS}")) for r in records.read_rows(p)])
    bc["run"] = "runs/" + bc["run"].astype(str).str.split("runs/", n=1).str[-1]  # same key as load()
    fp = df[(df.bits >= 32) & (df.variant == "") & ~df.is_qat].copy()
    fp = fp.drop_duplicates("run").set_index("run")
    base = df[(df.variant == "") & ~df.is_qat & (df.bits < 32)].drop_duplicates(["run", "bits", "scheme"])
    base = base.set_index(["run", "bits", "scheme"])
    bc = bc[bc.run.isin(fp.index)].copy()
    bc["fp_xfl"] = bc.run.map(fp["xfl"])
    bc = bc[bc.fp_xfl <= CUTOFF]
    bc["xfl"] = bc.cd_l1 / bc.floor_cd_l1
    key = list(zip(bc.run, bc.bits, bc.scheme))
    for col in ["xfl", "eik_band0.01_mean", "dist_band0.01_mean", "fscore@0.01", "normal_consistency"]:
        bc[f"ptq_{col}"] = [base[col][k] if k in base.index else np.nan for k in key]
        bc[f"fp_{col}"] = bc.run.map(fp[col])
    # QAT at the same setting, same source model (variant qat<bits><pc|pt>, no seed / ablation tag)
    q = df[df.is_qat & (df.bits < 32) & df.variant.str.fullmatch(r"qat\d+p[ct]")].copy()
    q = q[(q["qat.bits"] == q.bits) & (q["qat.scheme"] == q.scheme)]  # each QAT model at its own setting
    q["srck"] = q.run.str.replace(r"_qat\d+p[ct]$", "", regex=True).str.split("runs/", n=1).str[-1]
    qi = q.drop_duplicates(["srck", "bits", "scheme"]).set_index(["srck", "bits", "scheme"])
    rk = [(r.split("runs/", 1)[-1], b, s) for r, b, s in key]
    for col in ["xfl", "eik_band0.01_mean", "dist_band0.01_mean"]:
        bc[f"qat_{col}"] = [qi[col][k] if k in qi.index else np.nan for k in rk]
    for col in ["xfl", "eik_band0.01_mean", "dist_band0.01_mean"]:
        for k in ("", "ptq_", "qat_"):
            bc[f"r_{k}{col}"] = bc[f"{k}{col}"] / bc[f"fp_{col}"]
    bc.to_csv(ROOT / "results" / "bias_correction.csv", index=False)

    lines = []
    p = lines.append
    p("Bias correction after PTQ (c = mean(f_q - f) on 100 B_0.01 samples, subtracted at the output).")
    p(f"Models passing at FP32 (CD <= {CUTOFF} x floor), 50k points, standard + ShapeNet shapes.")
    p("Ratios are to the model's own FP32 value. 'fail' = CD above the cutoff. QAT columns use only models with a")
    p("QAT run at that setting. 'recovered' = median over models of (log PTQ - log BC) / (log PTQ - log QAT) for")
    p("Chamfer, where QAT beats PTQ by more than 5%.")
    p(f"bias modes: {bc.bc_mode.value_counts().to_dict()}")
    for (b, s), g in bc.groupby(["bits", "scheme"], sort=False):
        p(f"\n{b} bits {s} (n={len(g)})")
        p(f"  {'method':8s} {'n':>3s} {'CD PTQ':>8s} {'CD BC':>8s} {'CD QAT':>8s} {'nQ':>3s} {'fail PTQ/BC/QAT':>16s} "
          f"{'eikB PTQ':>9s} {'eikB BC':>8s} {'dist PTQ':>9s} {'dist BC':>8s} {'diff q->bc':>14s} {'recov':>6s}")
        for m in METHODS + ["all"]:
            h = g if m == "all" else g[g.method == m]
            if h.empty:
                continue
            hq = h[h.qat_xfl.notna()]
            gain = np.log(hq.ptq_xfl) - np.log(hq.qat_xfl)
            ok = gain > np.log(1.05)
            rec = ((np.log(hq.ptq_xfl) - np.log(hq.xfl))[ok] / gain[ok]).median() if ok.any() else np.nan
            p(f"  {m:8s} {len(h):3d} {h.r_ptq_xfl.median():8.2f} {h.r_xfl.median():8.2f} "
              f"{hq.r_qat_xfl.median() if len(hq) else np.nan:8.2f} {len(hq):3d} "
              f"{int((h.ptq_xfl > CUTOFF).sum()):>6d}/{int((h.xfl > CUTOFF).sum())}/"
              f"{int((hq.qat_xfl > CUTOFF).sum()) if len(hq) else '-'}{'':>4s} "
              f"{h['r_ptq_eik_band0.01_mean'].median():9.2f} {h['r_eik_band0.01_mean'].median():8.2f} "
              f"{h['r_ptq_dist_band0.01_mean'].median():9.2f} {h['r_dist_band0.01_mean'].median():8.2f} "
              f"{1e3 * h['diffq_band0.01_mean'].median():6.2f}->{1e3 * h['diff_band0.01_mean'].median():5.2f}e-3 "
              f"{rec:6.2f}")
        better = (g.xfl < g.ptq_xfl).mean()
        p(f"  BC lowers Chamfer below PTQ on {100 * better:.0f}% of models; median |c| = {g.bc_offset.abs().median():.2e}")
    txt = "\n".join(lines) + "\n"
    (ROOT / "results" / "bias_correction.txt").write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs_1111b" / "runs")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--n-points", type=int, default=50000)
    ap.add_argument("--only", nargs="*", default=None, help="run names (method/shape_n) to restrict to")
    ap.add_argument("--part", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mc-res", type=int, default=DEFAULT_RES)
    ap.add_argument("--n-recon", type=int, default=N_RECON_SAMPLES)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--stack", nargs="+", default=None, help="analysis stack for the PTQ and QAT rows (--summary)")
    args = ap.parse_args()
    if args.summary:
        summary(args.runs, args.stack)
        return
    device = pick_device(args.device)
    runs = [Path(os.path.abspath(r)) for r in run_list(args.runs)]
    runs = [r for r in runs if json.loads((r / "config.json").read_text())["n_points"] == args.n_points]
    if args.only:
        runs = [r for r in runs if f"{r.parent.name}/{r.name}" in args.only]
    # cheap methods first, IGR (largest network) last, so a time limit cuts the fewest models
    runs.sort(key=lambda r: (r.parent.name == "igr", r.name.startswith("sn_"), str(r)))
    if args.part:
        k, n = map(int, args.part.split("/"))
        runs = runs[k - 1::n]
    print(f"{len(runs)} runs, settings {args.settings}, device {device}", flush=True)
    for r in runs:
        evaluate_run(r, args.settings, device, args.mc_res, args.n_recon)


if __name__ == "__main__":
    main()
