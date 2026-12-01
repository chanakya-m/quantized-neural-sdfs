"""IGR step-count experiment (configs/igr_steps.yaml): is the model at 20k or 30k steps the same
as at 100k, before and after quantization?

    python scripts/compare_igr_steps.py [--runs runs]

For each shape, prints the main metrics of the 100k run and of the 20k/30k snapshots at every bit
width and scheme, and how far the weights moved after each snapshot, in units of the 8-bit
per-tensor rounding step of the same tensor (below 1 = the extra steps change the weights by
less than 8-bit rounding does).
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsdfq.records import read_rows  # noqa: E402

METRICS = ["cd_l1", "normal_consistency", "fscore@0.01", "eik_band0.01_mean", "eik_volume_mean",
           "dist_band0.01_mean"]


def suffix(step: int) -> str:  # same as scripts/train.py
    return f"s{step // 1000}k" if step % 1000 == 0 else f"s{step}"


def weight_move(a: dict, b: dict) -> tuple[float, float]:
    """Largest and median, over weight tensors, of max|a - b| / (8-bit per-tensor step of b)."""
    r = []
    for k, w in b.items():
        if w.dim() < 2:  # biases are not quantized
            continue
        lo, hi = min(w.min().item(), 0.0), max(w.max().item(), 0.0)
        step = (hi - lo) / 255
        r.append(((a[k] - w).abs().max().item()) / step)
    r.sort()
    return r[-1], r[len(r) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--config", default="configs/igr_steps.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    snaps = cfg["overrides"]["igr"]["snapshots"]
    for g in cfg["grids"]:
        for s in g["shapes"]:
            for d in g["densities"]:
                tag = "smoke" if cfg.get("smoke") else ""
                base = args.runs / "igr" / "_".join(x for x in (f"{s}_{d}", tag) if x)
                runs = {"final": base} | {suffix(k): base.parent / f"{base.name}_{suffix(k)}" for k in snaps}
                print(f"\n=== igr {s} {d}")
                missing = [n for n, r in runs.items() if not (r / "results.jsonl").exists()]
                if missing:
                    print(f"    not evaluated yet: {', '.join(missing)}")
                    continue
                rows = {n: {(x["bits"], x["scheme"]): x for x in read_rows(r / "results.jsonl")}
                        for n, r in runs.items()}
                print(f"    {'bits scheme':20s} {'steps':>5s} " + " ".join(f"{m:>18s}" for m in METRICS))
                for key in sorted(rows["final"], key=lambda t: (-t[0], t[1])):
                    for n in runs:
                        x = rows[n].get(key, {})
                        vals = " ".join(f"{x.get(m, float('nan')):18.4g}" for m in METRICS)
                        print(f"    {key[0]:>2d} {key[1]:16s} {n:>5s} {vals}")
                final = torch.load(base / "ckpt.pt", map_location="cpu", weights_only=False)["state_dict"]
                for n, r in runs.items():
                    if n == "final":
                        continue
                    sd = torch.load(r / "ckpt.pt", map_location="cpu", weights_only=False)["state_dict"]
                    mx, med = weight_move(sd, final)
                    print(f"    weights {n} -> final: max change = {mx:.3g} x the 8-bit step "
                          f"(worst tensor), {med:.3g} x (median tensor)")


if __name__ == "__main__":
    main()
