"""Sensitivity of the detection AUCs to the surface-damage threshold (offered 2026-11-12, run 2026-11-12).

    python scripts/detection_threshold.py --runs runs_1109/runs runs_dupfix/runs runs_1123/runs \
        runs_1111b/runs

The paper labels a quantized model surface-damaged when its Chamfer distance exceeds twice its own full-precision
value (sec:damage). This repeats the AUC table of scripts/detection_checks.py (pooled and within-method AUC with
bootstrap intervals, same models and checks) with the threshold at 1.5x, 2x (the paper's) and 3x.
Writes results/detection_threshold.txt and .csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from detection_checks import CUTOFF, auc_table, load_extra  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "detection_threshold.txt"))
    a = ap.parse_args()
    x = load_extra(a.runs)
    d = x[x.fp_xfl <= CUTOFF]
    lines, rows = [], []
    p = lambda s="": (print(s), lines.append(s))  # noqa: E731
    p(f"models passing the cutoff: {d[d.bits >= 32].run.nunique()} (both densities); roots: {a.runs}")
    for cut in (1.5, 2.0, 3.0):
        auc_table(d, lambda g, c=cut: g.rel_cd_l1 > c, f"surface damage (Chamfer ratio > {cut:g})", p, rows)
    Path(a.out).write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(Path(a.out).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
