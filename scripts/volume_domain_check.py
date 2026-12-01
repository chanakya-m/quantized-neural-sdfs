"""Do the volume field metrics measure extrapolation outside a method's training domain?

For each method, the uniform training samples cover an axis-aligned box in the canonical frame:
  IGR      global samples uniform in [-global_sigma, global_sigma]^3 (no frame change)
  StEik/NSH/HotSpot  in_offset + [-grid_range, grid_range]^3 / in_scale   (digs.py)
  HeatSDF  in_offset + [-domain_bound, domain_bound]^3 / in_scale          (weidemaier.py)
  NeatSDF  [-grid_len/2, grid_len/2]^3 / in_scale (initial sampling grid)   (weidemaier.py)
The volume evaluation set is metrics.eval_points(...)["volume"]: uniform in [-1, 1]^3.

Part 1: fraction of volume points outside each run's box (all 50k shapes, FP32 and QAT runs).
Part 2: for runs with uncovered points, the volume metrics on all points vs inside the box only,
        for FP32, PTQ 4-bit per-channel, and the QAT 4-bit per-channel model (5 standard shapes).
Uses nsdfq.metrics (eval_points, field_gradient, _residual_stats, _distance_stats, mesh_distance)
and nsdfq.quantize.quantize_state_dict, as scripts/evaluate.py does.

Usage: python scripts/volume_domain_check.py [--out results/volume_domain.txt]
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.methods import get_method  # noqa: E402
from nsdfq.metrics import (_distance_stats, _residual_stats, eval_points, field_gradient,  # noqa: E402
                           mesh_distance)
from nsdfq.quantize import quantize_state_dict  # noqa: E402

METHODS = ["igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf"]
STD = ["armadillo", "bunny", "cow", "dragon", "teapot"]
KEYS = ["eik_volume_mean", "dist_volume_mean", "dist_volume_over_frac"]


def run_dir(method, name):
    """Latest runs_* root that has the run."""
    for root in sorted(ROOT.glob("runs_1*"), reverse=True):
        p = root / "runs" / method / name
        if (p / "ckpt.pt").exists():
            return p
    return None


def load(p):
    ckpt = torch.load(p / "ckpt.pt", map_location="cpu", weights_only=False)
    model = get_method(ckpt["method"]).build(ckpt["cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return ckpt, model.eval()


def train_box(method, ckpt):
    sd, cfg = ckpt["state_dict"], ckpt["cfg"]
    off, sc = sd["in_offset"].numpy().astype(np.float64), float(sd["in_scale"])
    if method == "igr":
        b = cfg["global_sigma"]
        return -b * np.ones(3), b * np.ones(3)
    b = {"neatsdf": cfg.get("grid_len", 0) / 2, "heatsdf": cfg.get("domain_bound")}.get(method, cfg.get("grid_range"))
    return off - b / sc, off + b / sc


def stats(f, g, d, mask=None):
    if mask is not None:
        f, g, d = f[mask], g[mask], d[mask]
    out = {**_residual_stats(g.norm(dim=-1), "eik_volume"), **_distance_stats(f, d, "dist_volume")}
    return {k: out[k] for k in KEYS}


def stored(p, bits, scheme):
    for line in (p / "results.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["bits"] == bits and r["scheme"] == scheme:
            return r.get("eik_volume_mean")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "volume_domain.txt")
    ap.add_argument("--shapes", nargs="+", default=STD, help="shapes for part 2")
    ap.add_argument("--n", type=int, default=None, help="subsample the 100k volume points (default: all)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    lines = []

    def p(s=""):
        print(s, flush=True)
        lines.append(s)

    p("Part 1: share of the volume set (uniform [-1,1]^3, 100k seeded points) outside each run's uniform "
      "training box, canonical frame")
    shapes = sorted(d.name for d in (ROOT / "data" / "processed").iterdir() if d.is_dir())
    frac = {}
    for s in shapes:
        gt, _ = get_shape(s, str(ROOT / "data" / "processed")).ground_truth()
        x = eval_points(gt)["volume"].numpy()
        for m in METHODS:
            for tag in ["", "_qat4pc"]:
                rp = run_dir(m, f"{s}_50000{tag}")
                if rp is None:
                    continue
                ckpt = torch.load(rp / "ckpt.pt", map_location="cpu", weights_only=False)
                lo, hi = train_box(m, ckpt)
                out = 1 - np.all((x >= lo) & (x <= hi), 1).mean()
                frac[(s, m + tag)] = out
                p(f"  {s:10s} {m + tag:15s} box lo={np.round(lo, 3)} hi={np.round(hi, 3)}  outside={100 * out:.2f}%  "
                  f"[{rp.relative_to(ROOT)}]")

    p(f"\nPart 2: volume metrics, all points vs inside the training box (50k points; shapes {args.shapes})")
    p("  cols: eik_volume_mean | dist_volume_mean x1e3 | dist_volume_over_frac %   (all -> inside; "
      "outside-only in brackets)")
    rows = []
    for s in args.shapes:
        shape = get_shape(s, str(ROOT / "data" / "processed"))
        gt, _ = shape.ground_truth()
        x = eval_points(gt)["volume"]
        if args.n:
            x = x[: args.n]
        d = None
        for m in METHODS:
            base_p = run_dir(m, f"{s}_50000")
            ckpt, base = load(base_p)
            lo, hi = train_box(m, ckpt)
            mask = torch.from_numpy(np.all((x.numpy() >= lo) & (x.numpy() <= hi), 1))
            if mask.all():
                continue
            if d is None:
                d = torch.from_numpy(mesh_distance(shape.mesh(), x.numpy())).float()
            models = [("fp32", base_p, base, None), ("ptq4pc", base_p, base, (4, "per_channel"))]
            qp = run_dir(m, f"{s}_50000_qat4pc")
            if qp is not None:
                models.append(("qat4pc", qp, load(qp)[1], (4, "per_channel")))
            for label, rp, mdl, q in models:
                t0 = time.time()
                mdl = copy.deepcopy(mdl)
                if q is not None:
                    q_sd, _ = quantize_state_dict({k: v.detach().clone() for k, v in mdl.net.state_dict().items()},
                                                  q[0], q[1])
                    mdl.net.load_state_dict(q_sd)
                mdl.eval()
                f, g = field_gradient(mdl, x)
                a, i, o = stats(f, g, d), stats(f, g, d, mask), stats(f, g, d, ~mask)
                ref = stored(rp, *(q or (32, "none")))
                rows.append(dict(shape=s, method=m, model=label, outside=float(1 - mask.float().mean()),
                                 **{f"all_{k}": a[k] for k in KEYS}, **{f"in_{k}": i[k] for k in KEYS},
                                 **{f"out_{k}": o[k] for k in KEYS}, stored_eik_volume_mean=ref))
                p(f"  {s:10s} {m:8s} {label:7s} out={100 * (1 - mask.float().mean()):.1f}%  "
                  f"eik {a['eik_volume_mean']:.3f}->{i['eik_volume_mean']:.3f} [{o['eik_volume_mean']:.3f}]  "
                  f"dist {1e3 * a['dist_volume_mean']:.1f}->{1e3 * i['dist_volume_mean']:.1f} "
                  f"[{1e3 * o['dist_volume_mean']:.1f}]  "
                  f"over {100 * a['dist_volume_over_frac']:.1f}->{100 * i['dist_volume_over_frac']:.1f} "
                  f"[{100 * o['dist_volume_over_frac']:.1f}]  "
                  f"(stored eik {ref if ref is None else round(ref, 3)}; {time.time() - t0:.0f}s)")

    p(f"\nMedians over {len(args.shapes)} shapes (all -> inside):")
    import pandas as pd
    df = pd.DataFrame(rows)
    med = df.groupby(["method", "model"])[[f"{w}_{k}" for k in KEYS for w in ("all", "in")]].median()
    for (m, label), r in med.iterrows():
        p(f"  {m:8s} {label:7s} eik {r['all_eik_volume_mean']:.3f}->{r['in_eik_volume_mean']:.3f}  "
          f"dist x1e3 {1e3 * r['all_dist_volume_mean']:.1f}->{1e3 * r['in_dist_volume_mean']:.1f}  "
          f"over% {100 * r['all_dist_volume_over_frac']:.1f}->{100 * r['in_dist_volume_over_frac']:.1f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
