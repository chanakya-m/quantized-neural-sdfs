"""Analysis of results/diff_fpmesh.csv (scripts/detection_fpmesh.py), as review4_numbers.py section 1 for the
ground-truth band: per PTQ setting, Spearman of the FP32-change check with the Chamfer ratio and with the rise in wrong
pixels, pooled and within method; the paired shape-cluster bootstrap of rho(check, target) - rho(Eik/FP32, target);
and the agreement with the check on the true-surface band (diff100 in results/diff_sample_size.csv).

    PYTHONPATH=. python scripts/detection_fpmesh_numbers.py   -> results/detection_fpmesh_numbers.txt
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import detection_rank as D  # noqa: E402
import within_cell as W  # noqa: E402
from paper_figures import CUTOFF  # noqa: E402
from paper_round2 import load_extra  # noqa: E402
from review4_numbers import pair_boot  # noqa: E402

L = []


def p(s=""):
    print(s)
    L.append(s)


def main():
    x = load_extra([str(ROOT / r) for r in W.DEFAULT_RUNS])
    d = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000)].copy()
    d["run_key"] = d.run.str.replace(r"^.*?(runs/)", r"\1", regex=True)
    fm = pd.read_csv(ROOT / "results" / "diff_fpmesh.csv").rename(columns={"run": "run_key"})
    ss = pd.read_csv(ROOT / "results" / "diff_sample_size.csv").rename(columns={"run": "run_key"})
    d = d.merge(fm[["run_key", "bits", "scheme", "fpm100", "fpm10000"]], on=["run_key", "bits", "scheme"])
    d = d.merge(ss[["run_key", "bits", "scheme", "diff100"]], on=["run_key", "bits", "scheme"], how="left")
    p(f"models: {d.run_key.nunique()}, rows {len(d)}")
    p(f"rank correlation fpm100 vs diff100 (true band) over all rows: {D.rho(d.fpm100.values, d.diff100.values):.3f}; "
      f"median fpm100/diff100 {(d.fpm100 / d.diff100).median():.3f}")
    for tcol in ["rel_cd_l1", "rel_st_wrong_frac"]:
        p(f"\ntarget {tcol}: pooled/within Spearman; paired difference to Eik/FP32 with 95% shape bootstrap")
        for b, sch in D.SETTINGS:
            g = d[(d.bits == b) & (d.scheme == sch)].dropna(subset=[tcol, "fpm100"])
            t, grp, cl = g[tcol].values.astype(float), g.method.values, g["shape"].values
            cells = []
            for c, lab in [("fpm100", "FPmesh100"), ("fpm10000", "FPmesh1e4"), ("diff100", "true100"),
                           ("rel_eik_band0.01_mean", "Eik/FP")]:
                s = g[c].values.astype(float)
                cells.append(f"{lab} {D.rho(s, t):.2f}/{D.within(s, t, grp):.2f}")
            est, lo, hi = pair_boot(g.fpm100.values.astype(float), g["rel_eik_band0.01_mean"].values.astype(float), t, cl)
            p(f"  {b} {sch:11s} n={len(g)}  " + "  ".join(cells) + f"  | FPmesh100 - Eik/FP {est:.2f} [{lo:.2f}, {hi:.2f}]")
    (ROOT / "results" / "detection_fpmesh_numbers.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
