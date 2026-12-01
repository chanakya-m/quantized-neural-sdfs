"""Analysis of results/diff_trainpts.csv (scripts/detection_trainpts.py), as detection_fpmesh_numbers.py: per PTQ
setting, Spearman of each training-point check with the Chamfer ratio and with the rise in wrong pixels, pooled and
within method, against the Eikonal ratio and the check near the model's own FP32 mesh (fpm100), with the paired
shape-cluster bootstrap of rho(check, target) - rho(Eik/FP32, target).

    PYTHONPATH=. python scripts/detection_trainpts_numbers.py   -> results/detection_trainpts_numbers.txt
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
    tp = pd.read_csv(ROOT / "results" / "diff_trainpts.csv").rename(columns={"run": "run_key"})
    fm = pd.read_csv(ROOT / "results" / "diff_fpmesh.csv").rename(columns={"run": "run_key"})
    k = ["run_key", "bits", "scheme"]
    d = d.merge(tp.drop(columns=["method", "shape"]), on=k).merge(fm[k + ["fpm100"]], on=k)
    for n in ("100", "all"):
        d[f"tr{n}"] = d[f"tq{n}"] / d[f"tf{n}"]  # drift relative to the model's own FP32 fit
    p(f"models: {d.run_key.nunique()}, rows {len(d)}")
    p(f"rank correlation td100 vs fpm100: {D.rho(d.td100.values, d.fpm100.values):.3f}; "
      f"tq100 vs tqall: {D.rho(d.tq100.values, d.tqall.values):.3f}; tr100 vs trall: "
      f"{D.rho(d.tr100.values, d.trall.values):.3f}; median mean|f| at training points 100/50k: "
      f"{d.tf100.median():.2e}/{d.tfall.median():.2e}")
    checks = [("tq100", "|fq| 100"), ("tqall", "|fq| 50k"), ("tr100", "|fq|/|f| 100"), ("trall", "|fq|/|f| 50k"),
              ("td100", "|fq-f| 100"),
              ("fpm100", "FPmesh 100"), ("rel_eik_band0.01_mean", "Eik/FP")]
    for tcol in ["rel_cd_l1", "rel_st_wrong_frac"]:
        p(f"\ntarget {tcol}: pooled/within Spearman; paired difference of |fq| 100 and |fq-f| 100 to Eik/FP32")
        for b, sch in D.SETTINGS:
            g = d[(d.bits == b) & (d.scheme == sch)].dropna(subset=[tcol])
            t, grp, cl = g[tcol].values.astype(float), g.method.values, g["shape"].values
            cells = [f"{lab} {D.rho(g[c].values.astype(float), t):.2f}/{D.within(g[c].values.astype(float), t, grp):.2f}"
                     for c, lab in checks]
            eik = g["rel_eik_band0.01_mean"].values.astype(float)
            pb = [pair_boot(g[c].values.astype(float), eik, t, cl) for c in ("tq100", "td100")]
            p(f"  {b} {sch:11s} n={len(g)}  " + "  ".join(cells) + "  | " +
              "  ".join(f"{c}-Eik {e:.2f} [{lo:.2f}, {hi:.2f}]" for c, (e, lo, hi) in zip(("tq100", "td100"), pb)))
    (ROOT / "results" / "detection_trainpts_numbers.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
