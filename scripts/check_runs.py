"""Quick sanity table of evaluated runs in a copy of the runs folder.

    python scripts/check_runs.py <runs copy> [--since <older runs copy>]

One line per evaluated run: full-precision Chamfer L1 and its multiple of the shape's sampling
floor, normal consistency, mesh components, Eikonal residual (band 0.01, volume), and Chamfer
relative to full precision at 8-bit per-tensor, 6-bit per-tensor and 4-bit per-channel.
With --since, runs already evaluated in the older copy are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nsdfq.records import read_rows  # noqa: E402


def floor(shape):
    return json.load(open(ROOT / "data" / "processed" / shape / "floor.json"))["cd_l1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--since", type=Path)
    args = ap.parse_args()
    for f in sorted(args.runs.glob("*/*/eval_done.json")):
        d = f.parent
        if args.since and (args.since / d.relative_to(args.runs) / "eval_done.json").exists():
            continue
        q = {(r["bits"], r["scheme"]): r for r in read_rows(d / "results.jsonl")}
        fp = q.get((32, "none"))
        if fp is None:  # QAT runs: their full-precision row is the fine-tuned net, still useful
            print(f"{d.parent.name:8s} {d.name:26s} no fp32 row")
            continue

        def rel(b, s):
            r = q.get((b, s))
            return r["cd_l1"] / fp["cd_l1"] if r and r.get("cd_l1") else float("nan")

        print(f"{d.parent.name:8s} {d.name:26s} cd={fp['cd_l1']:.2e} xfloor={fp['cd_l1'] / floor(fp['shape']):5.1f} "
              f"nc={fp['normal_consistency']:.3f} comps={fp['n_components']:4d} "
              f"eikB={fp['eik_band0.01_mean']:.3f} eikV={fp['eik_volume_mean']:.3f} | "
              f"8pt={rel(8, 'per_tensor'):5.2f} 6pt={rel(6, 'per_tensor'):6.2f} 4pc={rel(4, 'per_channel'):7.2f}")


if __name__ == "__main__":
    main()
