"""Third evaluation pass (review of 2026-11-10). Four checks a reviewer asked for, on existing models.

    python scripts/evaluate_round3.py runs/hotspot/armadillo_50000 [...] [--checks own noise mc512 int8]
    python scripts/evaluate_round3.py --all runs --part 2/6

Writes <run>/results_round3.jsonl, one row per (run, check, bits, scheme, seed), with these fields.
  own      Eikonal residual and distance error in a band of width 0.01 around the model's OWN extracted
           surface (sampled from its 256^3 mesh) for the seven baseline configurations. The paper's bands
           follow the true surface, so a displaced quantized surface is partly scored far from itself.
           Fields: eik_own0.01_*, self_own0.01_* (distance to own mesh), plus cd_l1 of that mesh.
  noise    A control for 'rounding' against 'perturbation': every weight matrix gets iid Gaussian noise
           with the standard deviation of uniform rounding error, step / sqrt(12), where step is the
           per-group step of the matching quantizer (8 and 4 bits per channel), three seeds. Surface and
           field metrics as in the first pass. scheme = 'noise_per_channel'.
  mc512    Chamfer, F-score and Hausdorff with marching cubes at 512^3 instead of 256^3, at FP32, 8 and 4
           bits per channel, to show the ratios do not depend on the mesh resolution.
  int8     Accuracy of PyTorch's real int8 inference path (uint8 activations with static per-tensor ranges,
           int8 per-channel weights, qnnpack/fbgemm kernels, CPU only): surface metrics and distance error
           (no gradients through quantized kernels, so no Eikonal residual). scheme = 'int8_engine'.
           scheme = 'int8_engine_io' keeps every Linear that reads the coordinates or writes f in FP32
           (the coordinates and the distance value are then not cast to uint8), the same layers as the
           firstlastfp32 weight variant. The older 'int8_engine_fl' rows kept the first and last Linear in
           execution order, which misses part of the input and output blocks of StEik and HotSpot (and
           NeatSDF's quadratic head); they are no longer produced. Runs only on CPU, only with --checks int8.
Rows already present are skipped.

QAT runs (--qat, added 2026-11-11): a QAT model is checked at the setting it was fine-tuned for (own, mc512),
its noise control uses that setting's step (scheme = 'noise_<per_channel|per_tensor>'), and the int8 engine
runs only for 8-bit per-channel QAT models. Control runs are checked like main-benchmark models.
"""
import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from evaluate_extra import MAIN_METHODS, MAIN_SHAPES, is_first, is_last, run_list  # noqa: E402
from nsdfq import records  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import extract_mesh  # noqa: E402
from nsdfq.metrics import (_distance_stats, _residual_stats, field_gradient, field_metrics, mesh_distance,  # noqa: E402
                           surface_metrics)
from nsdfq.quantize import default_predicate, fake_quant, quantize_state_dict  # noqa: E402

CHECKS = ["own", "noise", "mc512", "int8"]
BASE = [(32, "none"), (8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
        (4, "per_tensor"), (4, "per_channel")]
RESULTS = "results_round3.jsonl"


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def quantized_model(base, bits, scheme):
    sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
    q_sd, _ = quantize_state_dict(sd, bits, scheme if scheme != "none" else "per_tensor")
    m = copy.deepcopy(base)
    m.net.load_state_dict(q_sd)
    return m.eval()


def noisy_model(base, bits, seed, per_channel=True):
    """iid Gaussian noise per weight with std = step / sqrt(12) of the quantizer at `bits` (per channel or
    per tensor)."""
    g = torch.Generator().manual_seed(seed)
    sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
    for k, t in sd.items():
        if default_predicate(k, t):
            _, _, scale = fake_quant(t, bits, per_channel)
            shape = [1] * t.ndim
            shape[0] = -1
            std = (scale.reshape(shape).to(t.dtype) / np.sqrt(12.0)).to(t.device)
            sd[k] = t + torch.randn(t.shape, generator=g).to(t.device, t.dtype) * std
    m = copy.deepcopy(base)
    m.net.load_state_dict(sd)
    return m.eval()


def own_band_metrics(model, mesh, device, n=100000, sigma=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    pts = torch.from_numpy(np.asarray(mesh.sample(n, seed=seed), dtype=np.float32))
    x = pts + sigma * torch.randn(n, 3, generator=g)
    f, grad = field_gradient(model, x.to(device))
    out = _residual_stats(grad.norm(dim=-1), f"eik_own{sigma}")
    d = torch.from_numpy(mesh_distance(mesh, x.numpy())).float()
    out.update(_distance_stats(f, d, f"self_own{sigma}"))
    return out


# --- real int8 path (CPU engine), static per-tensor activation ranges calibrated on the FP32 model ----
class EngineLinear(nn.Module):
    def __init__(self, lin, x_cal, y_cal):
        super().__init__()
        w = lin.weight.detach().float().cpu()
        b = None if lin.bias is None else lin.bias.detach().float().cpu()
        s = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
        qw = torch.quantize_per_channel(w, s.double(), torch.zeros(w.shape[0], dtype=torch.long), 0, torch.qint8)
        self.packed = torch.ops.quantized.linear_prepack(qw, b)
        self.xs, self.xz = x_cal
        self.ys, self.yz = y_cal
        self.out_features = lin.out_features

    def forward(self, x):
        shp = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1]).float().cpu()
        qx = torch.quantize_per_tensor(x, self.xs, self.xz, torch.quint8)
        y = torch.ops.quantized.linear(qx, self.packed, self.ys, self.yz).dequantize()
        return y.reshape(*shp, -1)


def _range(t):
    lo, hi = min(float(t.min()), 0.0), max(float(t.max()), 0.0)
    s = max(hi - lo, 1e-8) / 255.0
    return s, int(round(-lo / s))


def int8_engine_model(base, x_cal, keep_first_last=False, keep_io=False):
    """Replace every nn.Linear by the engine path; activation ranges from one FP32 pass on x_cal.
    keep_first_last leaves the first and the last Linear (in execution order) in FP32. That is wrong for
    the quadratic networks of StEik and HotSpot, whose input and output blocks each hold three Linears
    (kept for the int8_engine_fl rows already written). keep_io leaves every Linear that reads the
    coordinates or writes f in FP32, with the same rule as the outer-layer variants of evaluate_extra.py."""
    base = copy.deepcopy(base).cpu().eval()
    cal = {}
    hooks = []
    for name, mod in base.net.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lambda m, i, o, name=name: cal.__setitem__(name, (i[0].detach(), o.detach()))))
    with torch.no_grad():
        base(x_cal.cpu())
    for h in hooks:
        h.remove()
    order = list(cal)  # execution order (dict insertion order)
    keep = {order[0], order[-1]} if keep_first_last else set()
    if keep_io:
        keep = {n for n, mod in base.net.named_modules() if isinstance(mod, nn.Linear)
                and (is_first(f"{n}.weight", mod.weight) or is_last(f"{n}.weight", mod.weight))}

    def swap(module, prefix=""):
        for name, child in module.named_children():
            full = f"{prefix}{name}"
            if isinstance(child, nn.Linear) and full not in keep:
                xi, yo = cal[full]
                setattr(module, name, EngineLinear(child, _range(xi), _range(yo)))
            else:
                swap(child, full + ".")
    swap(base.net)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--all", default=None, help="runs root: every main-benchmark run under it")
    ap.add_argument("--part", default=None)
    ap.add_argument("--methods", nargs="+", default=MAIN_METHODS)
    ap.add_argument("--shapes", nargs="+", default=MAIN_SHAPES)
    ap.add_argument("--checks", nargs="+", default=["own", "noise", "mc512"], choices=CHECKS)
    ap.add_argument("--qat", action="store_true", help="with --all: the QAT and control runs instead")
    ap.add_argument("--mc512-shapes", nargs="+", default=["armadillo", "cow", "sn_sofa"])
    ap.add_argument("--noise-seeds", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--mc-res", type=int, default=256)
    ap.add_argument("--n-recon", type=int, default=1_000_000)
    args = ap.parse_args()
    device = pick_device(args.device)
    runs = list(args.runs)
    if args.all:
        runs += run_list(Path(args.all), args.methods, args.shapes, qat=args.qat)
        if args.part:
            k, n = map(int, args.part.split("/"))
            runs = sorted(runs)[k - 1::n]
    if device.type == "cpu":
        eng = torch.backends.quantized.supported_engines
        for e in ("qnnpack" if platform.machine() in ("arm64", "aarch64") else "x86", "fbgemm", "qnnpack"):
            if e in eng:
                torch.backends.quantized.engine = e
                break

    for run in runs:
        run = Path(os.path.abspath(run))
        run_key = str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
        results = run / RESULTS
        done = {(r["run"], r["check"], r["bits"], r["scheme"], r.get("seed", 0)) for r in records.read_rows(results)}
        ckpt, base = load_run(run, device)
        q = ckpt.get("qat") or {}
        is_qat = bool(q) and not q.get("control")
        own_cfgs = [(int(q["bits"]), q["scheme"])] if is_qat else BASE
        shape = get_shape(ckpt["shape"], args.data)
        gt_pts, gt_nrm = shape.ground_truth()
        gt_mesh = shape.mesh()
        floor = json.loads((shape.root / "floor.json").read_text())
        common = {"method": ckpt["method"], "shape": ckpt["shape"], "n_points": ckpt["n_points"],
                  "tag": ckpt.get("tag", ""), "run": run_key, "floor_cd_l1": floor["cd_l1"], "qat": ckpt.get("qat"),
                  "eval_env": records.environment()}
        jobs = []
        if "own" in args.checks:
            jobs += [("own", b, s, 0) for b, s in own_cfgs]
        if "noise" in args.checks:
            noise = [(int(q["bits"]), q["scheme"])] if is_qat else [(8, "per_channel"), (4, "per_channel")]
            jobs += [("noise", b, f"noise_{s}", seed) for b, s in noise for seed in range(args.noise_seeds)]
        if "mc512" in args.checks and ckpt["shape"] in args.mc512_shapes and ckpt["n_points"] == 50000:
            jobs += [("mc512", b, s, 0) for b, s in
                     (own_cfgs if is_qat else [(32, "none"), (8, "per_channel"), (4, "per_channel")])]
        if "int8" in args.checks and device.type == "cpu" and (not is_qat or (q["bits"], q["scheme"]) == (8, "per_channel")):
            jobs += [("int8", 8, "int8_engine", 0), ("int8", 8, "int8_engine_io", 0)]
        todo = [j for j in jobs if (run_key, *j) not in done]
        if not todo:
            print(f"{run_key}: nothing to do", flush=True)
            continue
        for check, bits, scheme, seed in todo:
            t0 = time.time()
            row = {**common, "check": check, "bits": bits, "scheme": scheme, "seed": seed}
            if check == "own":
                model = quantized_model(base, bits, scheme)
                mesh, ext = extract_mesh(model, res=args.mc_res, device=device)
                row.update(ext)
                row.update(surface_metrics(mesh, gt_pts, gt_nrm, n_recon=args.n_recon))
                if mesh is not None:
                    row.update(own_band_metrics(model, mesh, device))
            elif check == "noise":
                model = noisy_model(base, bits, seed, per_channel=(scheme == "noise_per_channel"))
                mesh, ext = extract_mesh(model, res=args.mc_res, device=device)
                row.update(ext)
                row.update(surface_metrics(mesh, gt_pts, gt_nrm, n_recon=args.n_recon))
                row.update(field_metrics(model, gt_pts, gt_mesh, device=device))
            elif check == "mc512":
                model = quantized_model(base, bits, scheme)
                mesh, ext = extract_mesh(model, res=512, device=device, batch=1 << 15)
                row.update(ext)
                row.update(surface_metrics(mesh, gt_pts, gt_nrm, n_recon=args.n_recon))
            elif check == "int8":
                x_cal = torch.from_numpy(np.asarray(gt_pts[:20000], dtype=np.float32))
                x_cal = torch.cat([x_cal + 0.05 * torch.randn_like(x_cal), torch.rand(10000, 3) * 2 - 1])
                model = int8_engine_model(base, x_cal, keep_first_last=(scheme == "int8_engine_fl"), keep_io=(scheme == "int8_engine_io"))
                mesh, ext = extract_mesh(model, res=args.mc_res, device="cpu")
                row.update(ext)
                row.update(surface_metrics(mesh, gt_pts, gt_nrm, n_recon=args.n_recon))
                # distance error without gradients
                from nsdfq.metrics import eval_points
                for name, x in eval_points(gt_pts).items():
                    with torch.no_grad():
                        fv = torch.cat([model(x[i:i + (1 << 15)]).reshape(-1) for i in range(0, len(x), 1 << 15)])
                    d = torch.from_numpy(mesh_distance(gt_mesh, x.numpy())).float()
                    row.update(_distance_stats(fv, d, f"dist_{name}"))
            row["eval_seconds"] = round(time.time() - t0, 1)
            records.append(row, results)
            print(f"{run_key} {check:6s} {bits:2d} {scheme:18s} seed={seed} cd_l1={row.get('cd_l1', float('nan')):.3e} "
                  f"({row['eval_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
