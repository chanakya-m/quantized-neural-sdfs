"""Second evaluation pass (added 2026-11-07, after the internal review).

    python scripts/evaluate_extra.py runs/hotspot/bunny_50000 [...]
    python scripts/evaluate_extra.py --all runs --part 2/6     # main-benchmark runs, one of 6 shares

For each run it writes <run>/results_extra.jsonl, one row per (run, bits, scheme), with every
column of results.jsonl plus
  self_<set>_*  distance error against the model's OWN extracted mesh, | |f(x)| - d_own(x) |,
                on the same fixed point sets (bands around the GT surface and the volume). This
                asks whether the values are distances to the field's own zero set, separately
                from whether that zero set moved (which the surface metrics measure). No GT needed.
  st_*          sphere-tracing test (nsdfq/spheretrace.py).
  diff_<set>_mean / _p90   | f_q(x) - f_fp32(x) |: the change against the model's own FP32 field on the
                same point sets, the check a deployer can run without the shape.
  diffsrc_<set>_mean / _p90  (QAT and control runs only) the same change against the FP32 model the
                fine-tuning started from (qat.source). For a QAT run, diff_* compares with its own latent
                FP32 weights and diffsrc_* with the trained model a deployer had before fine-tuning.
Rows already present are skipped, so an interrupted pass continues where it stopped.

QAT runs (--qat, added 2026-11-11): a QAT model is evaluated only at the setting it was fine-tuned for
(that is the deployed model). A control run (same fine-tuning without the quantizer) is an ordinary FP32
model and gets the seven baseline configurations, like every main-benchmark model.

Configurations. Every model: the seven of the first pass (FP32; 8/6/4 bits per tensor and per
channel). 50k-point models also get (scheme names in the `scheme` column):
  <s>_lastfp32       output layer kept in FP32, the rest as <s>          (8 and 4 bits)
  per_channel_firstfp32, per_channel_firstlastfp32   input layer (and output layer) in FP32 (4 bits)
  <s>_nozero         min/max range that need not include 0 (8 bits per tensor, 4 bits per channel)
  <s>_mse            per-group clipping chosen to minimise weight MSE (4 and 6 bits per tensor,
                     4 bits per channel)
  fp16, bf16         the whole network, weights and activations, in that format (bits = 16)
  fp8_e4m3           weights cast to FP8 E4M3 with a per-tensor scale, activations FP32 (bits = 8)
"""
import argparse
import copy
import fcntl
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
from nsdfq import pick_device, records  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import DEFAULT_RES, extract_mesh  # noqa: E402
from nsdfq.metrics import N_RECON_SAMPLES, _distance_stats, eval_points, field_metrics, surface_metrics  # noqa: E402
from nsdfq.quantize import FP_BITS, default_predicate, quantize_state_dict  # noqa: E402
from nsdfq import spheretrace as st  # noqa: E402

RESULTS = "results_extra.jsonl"
BASE = [(32, "none"), (8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"),
        (4, "per_tensor"), (4, "per_channel")]
EXTRA = [(8, "per_tensor_lastfp32"), (8, "per_channel_lastfp32"), (4, "per_tensor_lastfp32"),
         (4, "per_channel_lastfp32"), (4, "per_channel_firstfp32"), (4, "per_channel_firstlastfp32"),
         (8, "per_tensor_nozero"), (4, "per_channel_nozero"),
         (4, "per_tensor_mse"), (6, "per_tensor_mse"), (4, "per_channel_mse"),
         (16, "fp16"), (16, "bf16"), (8, "fp8_e4m3")]
COST = {"igr": 4.0}  # relative evaluation cost per config (IGR's network is the largest)


# Feature-grid model: grid table and decoder quantized separately (the main pass quantizes both jointly).
GRID_SPLIT = [(b, f"{g}_{part}") for b in (8, 6, 4) for g in ("per_tensor", "per_channel")
              for part in ("gridonly", "decoderonly")]
MAIN_METHODS = ("igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf")
MAIN_SHAPES = ("armadillo", "bunny", "cow", "dragon", "teapot", "sn_sofa", "sn_display", "sn_phone", "sn_table",
               "sn_lamp")


def configs_for(n_points, method=None):
    cfgs = BASE + (EXTRA if n_points >= 50000 else [])
    return cfgs + GRID_SPLIT if method == "fgrid" else cfgs


def run_configs(c):
    """Configurations for one run, from its config.json or checkpoint dict."""
    q = c.get("qat")
    if q and not q.get("control"):
        return [(int(q["bits"]), q["scheme"])]
    if q:
        return list(BASE)
    return configs_for(c["n_points"], c["method"])


def source_run(run: Path, source: str) -> Path:
    """Trained run a QAT or control run started from. qat.source is project-relative ('runs/<m>/<run>');
    the sibling folder is tried first so that a downloaded copy of runs/ works too."""
    for cand in (run.parent / Path(source).name, ROOT / source, Path(source)):
        if (cand / "ckpt.pt").exists():
            return cand
    raise FileNotFoundError(f"source run {source} of {run} not found")


# ------------------------------------------------------------------ layer selection
def is_first(key, t):
    return t.ndim == 2 and t.shape[1] == 3  # takes the xyz input

def is_last(key, t):
    return t.ndim == 2 and (t.shape[0] == 1 or key == "quad_head.2.weight")  # writes f (NeatSDF: + quadratic head)


def predicate_for(variant):
    keep_first = variant in ("firstfp32", "firstlastfp32")
    keep_last = variant in ("lastfp32", "firstlastfp32")

    def pred(key, t):
        if not default_predicate(key, t):
            return False
        if variant == "gridonly":
            return key.startswith("grid.")
        if variant == "decoderonly":
            return key.startswith("decoder.")
        return not ((keep_first and is_first(key, t)) or (keep_last and is_last(key, t)))
    return pred


# ------------------------------------------------------------------ float formats
class CastField(nn.Module):
    """The whole network in a reduced float format; inputs cast in, outputs cast back to float32."""

    def __init__(self, model, dtype):
        super().__init__()
        self.m = copy.deepcopy(model).to(dtype)
        self.dtype = dtype

    def forward(self, x):
        return self.m(x.to(self.dtype)).float()


def fp8_state_dict(sd):
    new, bits, fp = {}, 0, 0
    for k, t in sd.items():
        if torch.is_tensor(t) and t.is_floating_point():
            fp += t.numel() * FP_BITS
            if default_predicate(k, t):
                tc = t.detach().cpu().float()  # FP8 casts are not available on every device (MPS)
                s = tc.abs().max().clamp(min=1e-30) / 448.0
                new[k] = ((tc / s).to(torch.float8_e4m3fn).float() * s).to(device=t.device, dtype=t.dtype)
                bits += t.numel() * 8 + FP_BITS
                continue
            bits += t.numel() * FP_BITS
        new[k] = t
    return new, {"size_bits": bits, "size_bits_fp32": fp}


def build(base, fp_sd, bits, scheme):
    """Model for one configuration plus its size report."""
    model = copy.deepcopy(base)
    if scheme in ("fp16", "bf16"):
        n = sum(t.numel() for t in fp_sd.values() if torch.is_tensor(t) and t.is_floating_point())
        return CastField(model, torch.float16 if scheme == "fp16" else torch.bfloat16).eval(), \
            {"size_bits": 16 * n, "size_bits_fp32": 32 * n}
    if scheme == "fp8_e4m3":
        sd, rep = fp8_state_dict(fp_sd)
        model.net.load_state_dict(sd)
        return model.eval(), rep
    if bits >= 32:
        return model.eval(), quantize_state_dict(fp_sd, 32, "per_tensor")[1]
    parts = scheme.split("_")
    gran = "_".join(parts[:2])            # per_tensor / per_channel
    variant = "_".join(parts[2:])         # "", lastfp32, firstfp32, firstlastfp32, nozero, mse, gridonly, ...
    range_mode = {"nozero": "minmax", "mse": "mse"}.get(variant, "minmax0")
    sd, rep = quantize_state_dict(fp_sd, bits, gran, predicate=predicate_for(variant), range_mode=range_mode)
    model.net.load_state_dict(sd)
    return model.eval(), rep


class Oriented(nn.Module):
    """sign * f. Some models are negative outside (HeatSDF; NSH on one shape); sphere tracing needs
    positive outside. The sign is taken once per run from the FP32 field at the box corners."""

    def __init__(self, field, sign):
        super().__init__()
        self.field, self.sign = field, float(sign)

    def forward(self, x):
        return self.sign * self.field(x).reshape(-1)


@torch.no_grad()
def outside_sign(model, device):
    import itertools
    c = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), device=device)
    return 1.0 if model(c).reshape(-1).median().item() >= 0 else -1.0


# ------------------------------------------------------------------ metrics
def self_distance_metrics(field, mesh, gt_pts, device) -> dict:
    sets = eval_points(gt_pts)
    out = {}
    if mesh is None or len(mesh.faces) == 0:
        for name in sets:
            for s in ("mean", "median", "p90", "over_mean", "over_frac"):
                out[f"self_{name}_{s}"] = float("nan")
        return out
    import igl
    V = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    F = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    tree = igl.AABB()
    tree.init(V, F)
    for name, x in sets.items():
        f = st._eval(field, x, device)
        sq, _, _ = tree.squared_distance(V, F, np.ascontiguousarray(x.numpy(), dtype=np.float64))
        d = torch.from_numpy(np.sqrt(np.maximum(sq, 0))).float()
        out.update(_distance_stats(f, d, f"self_{name}"))
    return out


def run_list(runs_root: Path, methods=MAIN_METHODS, shapes=MAIN_SHAPES, qat=False):
    """Main-benchmark runs (untagged, not QAT) of `methods` under runs_root/<method>/<run>. The default
    (the six main methods) keeps the --part shares of the round-2 pass fixed when other runs are added.
    qat=True instead lists every finished QAT and control run (any tag: ablation and seed runs too)."""
    out = []
    for cfg in sorted(runs_root.glob("*/*/config.json")):
        c = json.loads(cfg.read_text())
        if c["method"] not in methods or c["shape"] not in shapes or not (cfg.parent / "ckpt.pt").exists():
            continue
        if (bool(c.get("qat")) if qat else (c.get("tag", "") == "" and not c.get("qat"))):
            out.append(cfg.parent)
    return out


def share(runs, part):
    """Deterministic cost-balanced split (longest first, greedy)."""
    k, n = map(int, part.split("/"))
    def cost(r):
        c = json.loads((r / "config.json").read_text())
        return COST.get(c["method"], 1.0) * len(run_configs(c))
    bins = [[0.0, []] for _ in range(n)]
    for r in sorted(runs, key=lambda r: (-cost(r), str(r))):
        b = min(bins, key=lambda b: b[0])
        b[0] += cost(r)
        b[1].append(r)
    return sorted(bins[k - 1][1])


def evaluate_run(run: Path, device, mc_res, n_recon, only=None):
    run_key = str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
    results = run / RESULTS
    done = {(r["run"], r["bits"], r["scheme"]) for r in records.read_rows(results)}
    ckpt, base = load_run(run, device)
    wanted = [c for c in run_configs(ckpt) if only is None or c in only]
    todo = [c for c in wanted if (run_key, *c) not in done]
    if not todo:
        print(f"{run_key}: done", flush=True)
        return
    shape = get_shape(ckpt["shape"], str(ROOT / "data" / "processed"))
    gt_pts, gt_nrm = shape.ground_truth()
    gt_mesh = shape.mesh()
    floor = json.loads((shape.root / "floor.json").read_text())
    o, d = st.camera_rays()
    t0, t1, _ = st.box_interval(o, d)
    t_gt = st.gt_first_hit(gt_mesh, o, d)
    fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
    sign = outside_sign(base, device)
    sets = eval_points(gt_pts)
    f_ref = {name: st._eval(base, x, device) for name, x in sets.items()}
    f_src = None
    if ckpt.get("qat"):
        _, src_base = load_run(source_run(run, ckpt["qat"]["source"]), device)
        f_src = {name: st._eval(src_base, x, device) for name, x in sets.items()}
        del src_base
    for bits, scheme in todo:
        t_start = time.time()
        model, rep = build(base, fp_sd, bits, scheme)
        mesh, ext = extract_mesh(model, res=mc_res, device=device)
        surf = surface_metrics(mesh, gt_pts, gt_nrm, n_recon=n_recon)
        fld = field_metrics(model, gt_pts, gt_mesh, device=device)
        slf = self_distance_metrics(model, mesh, gt_pts, device)
        trc = st.trace_metrics(Oriented(model, sign), o, d, t0, t1, t_gt, device)
        dif = {}
        for name, x in sets.items():
            f_q = st._eval(model, x, device)
            for prefix, ref in (("diff", f_ref), ("diffsrc", f_src)):
                if ref is None:
                    continue
                e = (f_q - ref[name]).abs()
                e = e[torch.isfinite(e)]
                dif[f"{prefix}_{name}_mean"] = float(e.mean()) if e.numel() else float("nan")
                dif[f"{prefix}_{name}_p90"] = float(torch.quantile(e, 0.9)) if e.numel() else float("nan")
        row = {"method": ckpt["method"], "shape": ckpt["shape"], "n_points": ckpt["n_points"],
               "tag": ckpt.get("tag", ""), "run": run_key, "bits": bits, "scheme": scheme,
               "size_bits": rep["size_bits"], "size_bits_fp32": rep["size_bits_fp32"],
               "compression": rep["size_bits_fp32"] / rep["size_bits"],
               **ext, **surf, **fld, **slf, **trc, **dif,
               "outside_sign": sign, "floor_cd_l1": floor["cd_l1"], "floor_cd_l2": floor["cd_l2"],
               "train_seconds": ckpt["train_seconds"], "cfg": ckpt["cfg"], "qat": ckpt.get("qat"),
               "eval_seconds": round(time.time() - t_start, 1), "eval_env": records.environment(),
               "pass": "extra_2026-11-07"}
        records.append(row, results)
        print(f"{run_key} {bits:>2} {scheme:28s} cd={surf['cd_l1']:.3e} eikB={fld['eik_band0.01_mean']:.3f} "
              f"selfV={slf['self_volume_mean']:.3e} tunnel={trc['st_tunnel_frac']:.3f} "
              f"wrong={trc['st_wrong_frac']:.3f}/{trc['own_wrong_frac']:.3f} ({row['eval_seconds']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--all", type=Path, help="evaluate every main-benchmark run under this runs folder")
    ap.add_argument("--part", help="K/N: this machine's share of --all")
    ap.add_argument("--methods", nargs="+", default=list(MAIN_METHODS), help="methods included by --all")
    ap.add_argument("--shapes", nargs="+", default=list(MAIN_SHAPES), help="shapes included by --all")
    ap.add_argument("--qat", action="store_true", help="with --all: the QAT and control runs instead")
    ap.add_argument("--only", nargs="*", help="restrict to configs, e.g. 32:none 4:per_channel")
    ap.add_argument("--mc-res", type=int, default=DEFAULT_RES)
    ap.add_argument("--n-recon", type=int, default=N_RECON_SAMPLES)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    runs = [Path(os.path.abspath(r)) for r in args.runs]
    if args.all:
        found = run_list(Path(os.path.abspath(args.all)), tuple(args.methods), tuple(args.shapes), qat=args.qat)
        runs += share(found, args.part) if args.part else found
    only = None
    if args.only:
        only = [(int(b), s) for b, s in (x.split(":") for x in args.only)]
    print(f"{len(runs)} runs", flush=True)
    failed = 0
    for run in runs:
        with open(run / ".lock_extra", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"{run}: busy, skipping", flush=True)
                continue
            except OSError:
                pass
            try:
                evaluate_run(run, device, args.mc_res, args.n_recon, only)
            except Exception as e:  # keep going; report at the end
                failed += 1
                print(f"{run}: FAILED {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
