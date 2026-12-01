"""Numbers added after blind review 4 (2026-11-25). CPU only, full analysis stack.

    PYTHONPATH=. python scripts/review4_numbers.py

1. Detection check on 100 near-surface samples (results/diff_sample_size.csv) against the Eikonal ratio: pooled and
   within-method Spearman with the Chamfer ratio and the wrong pixels, and the paired shape-cluster bootstrap of
   rho(change, target) - rho(Eik/FP, target), as in detection_rank.py.
2. Within-cell correlations (Fig. 3 cells) of the Chamfer ratio with the self-distance ratio and with the additive
   near-surface Eikonal change, PTQ (50k, one model per shape) and QAT (default seed, the only seed with the
   source's extra metrics); shape-cluster bootstrap of the median differences.
3. Paired per-model factors of the 4-bit per-tensor variants (output layer FP32, MSE clipping).
4. HeatSDF median Chamfer ratio over the shapes with the default occupancy grid.
5. Largest seed-to-seed factor of a shape per method and setting.
6. Own-surface band: per method and setting the median of the per-model ratio own/true.
Writes results/review4_numbers.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_round3 as A  # noqa: E402
import detection_rank as D  # noqa: E402
import within_cell as W  # noqa: E402
from analyze_seeds import nested, seed_table  # noqa: E402
from paper_figures import CUTOFF, METHODS, load  # noqa: E402
from paper_round2 import load_extra, passing  # noqa: E402
from qat_pop import population  # noqa: E402

ROOTS = [str(ROOT / r) for r in W.DEFAULT_RUNS]
SELF = "rel_self_band0.01_mean"
L = []


def p(s=""):
    print(s)
    L.append(s)


def pair_boot(sa, sb, t, cl, seed=0):
    est = D.rho(sa, t) - D.rho(sb, t)
    rng, v = np.random.default_rng(seed), []
    for _ in range(D.N_BOOT):
        i = D.cluster_idx(cl, rng)
        dv = D.rho(sa[i], t[i]) - D.rho(sb[i], t[i])
        if np.isfinite(dv):
            v.append(dv)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return est, lo, hi


def main():
    x = load_extra(ROOTS)
    xa = load_extra(ROOTS, main_only=False)
    df = load(ROOTS)

    # 1. detection on 100 samples
    d = x[(x.fp_xfl <= CUTOFF) & (x.n_points == 50000)].copy()
    ss = pd.read_csv(ROOT / "results" / "diff_sample_size.csv")
    d["run_key"] = d.run.str.replace(r"^.*?(runs/)", r"\1", regex=True)
    d = d.merge(ss[["run", "bits", "scheme", "diff100"]].rename(columns={"run": "run_key"}),
                on=["run_key", "bits", "scheme"], how="left")
    d["add_eik"] = d["eik_band0.01_mean"] - d["eik_band0.01_mean"] / d["rel_eik_band0.01_mean"]
    p("1. Detection check on 100 samples (pooled / within-method Spearman); paired difference to Eik/FP, 95% shape bootstrap")
    for tcol in ["rel_cd_l1", "rel_st_wrong_frac"]:
        p(f"  target {tcol}")
        for b, sch in D.SETTINGS:
            g = d[(d.bits == b) & (d.scheme == sch)].dropna(subset=[tcol, "diff100"])
            t, grp, cl = g[tcol].values.astype(float), g.method.values, g["shape"].values
            cells = []
            for c, lab in [("diff100", "change100"), ("diff_band0.01_mean", "change1e5"),
                           ("rel_eik_band0.01_mean", "Eik/FP"), ("add_eik", "Eik added")]:
                s = g[c].values.astype(float)
                cells.append(f"{lab} {D.rho(s, t):.2f}/{D.within(s, t, grp):.2f}")
            est, lo, hi = pair_boot(g["diff100"].values.astype(float), g["rel_eik_band0.01_mean"].values.astype(float),
                                    t, cl)
            p(f"    {b} {sch:11s} n={len(g)}  " + "  ".join(cells) +
              f"  | change100 - Eik/FP {est:.2f} [{lo:.2f}, {hi:.2f}]{'  above 0' if lo > 0 else ''}")

    # 2. within-cell self-distance and additive Eikonal change
    p("\n2. Within-cell Spearman of the Chamfer ratio (Fig. 3 cells)")
    dp = W.ptq_rows(x)
    dp["add_eik"] = dp["eik_band0.01_mean"] - dp["eik_band0.01_mean"] / dp["rel_eik_band0.01_mean"]
    q = population(xa, "qat", seeds=False, ratios=("cd_l1", "dist_band0.01_mean", "eik_band0.01_mean",
                                                   "self_band0.01_mean")).dropna(subset=[SELF])
    for lab, dd, mn, cols in [("PTQ", dp, W.MIN_PTQ, [W.DIST, W.EIK, SELF, "add_eik"]),
                              ("QAT default seed", q, W.MIN_QAT, [W.DIST, W.EIK, SELF])]:
        p(f"  {lab} ({len(dd)} rows)")
        for col in cols:
            c = W.cell_table(dd, mn, ys=((col, "y"),))
            p(f"    {col:24s} cells {len(c)} n {c.n.min()}-{c.n.max()} median {c.rho_y.median():.2f}  " +
              "  ".join(f"{m} {c[c.method == m].rho_y.median():.2f}" for m in METHODS))
        pairs = [(SELF, W.EIK), (W.DIST, SELF)] + ([(W.DIST, "add_eik")] if lab == "PTQ" else [])
        for a, b in pairs:
            W.DIST, W.EIK = a, b
            ca = W.cell_table(dd, mn, ys=((a, "a"), (b, "b")))
            r = W.cluster_boot_diff(dd, mn, W.SETTINGS, n_boot=1000)
            W.DIST, W.EIK = "rel_dist_band0.01_mean", "rel_eik_band0.01_mean"
            p(f"    median difference {a} - {b}: {(ca.rho_a - ca.rho_b).median():.2f} "
              f"[{r['diff'][0]:.3f}, {r['diff'][1]:.3f}]; larger in {(ca.rho_a > ca.rho_b).sum()} of {len(ca)} cells")

    qa = population(df, "qat", ratios=("cd_l1", "dist_band0.01_mean", "eik_band0.01_mean"))
    u = qa.groupby(["method", "bits", "scheme", "shape"], as_index=False)[
        ["rel_cd_l1", "rel_dist_band0.01_mean", "rel_eik_band0.01_mean"]].median()
    r, e = u["rel_dist_band0.01_mean"] / u.rel_cd_l1, u["rel_eik_band0.01_mean"] / u.rel_cd_l1
    p(f"  QAT configurations (method x shape x setting, seeds by median): {len(u)}; distance ratio / Chamfer ratio "
      f"median {r.median():.2f}, 95th percentile {r.quantile(0.95):.2f}; Eikonal ratio < Chamfer ratio in "
      f"{100 * (e < 1).mean():.0f}%, median Eikonal / Chamfer ratio {e.median():.2f}")

    # 3. 4-bit per-tensor variants, paired per model
    p("\n3. 4-bit per-tensor variants, paired per model (variant / baseline Chamfer ratio)")
    pv = passing(x)
    for var in ["per_tensor_lastfp32", "per_tensor_mse"]:
        for m in ["igr", "steik", "hotspot"]:
            a = pv[(pv.method == m) & (pv.bits == 4) & (pv.scheme == "per_tensor")].set_index("shape").rel_cd_l1
            b = pv[(pv.method == m) & (pv.bits == 4) & (pv.scheme == var)].set_index("shape").rel_cd_l1
            r = (b / a).dropna()
            p(f"  {var:20s} {m:8s} median {r.median():.3f} range {r.min():.2f}-{r.max():.2f} n={len(r)}")

    # 4. HeatSDF occupancy grid
    p("\n4. HeatSDF median Chamfer ratio, all shapes against the default-grid shapes")
    fine = ["sn_phone", "sn_table", "sn_lamp"]
    for b, s in [(4, "per_channel"), (4, "per_tensor"), (6, "per_channel")]:
        g = pv[(pv.method == "heatsdf") & (pv.bits == b) & (pv.scheme == s)].set_index("shape").rel_cd_l1
        h = g.drop(fine, errors="ignore")
        p(f"  {b} {s}: all {g.median():.2f} (n={len(g)}), default grid {h.median():.2f} (n={len(h)}); "
          + ", ".join(f"{k} {v:.2f}" for k, v in g.sort_values().items()))

    # 5. seed spread
    p("\n5. Largest seed-to-seed factor (max/min Chamfer ratio over the passing seeds of a shape)")
    st = seed_table(df)
    for b, s in [(8, "per_channel"), (6, "per_channel"), (4, "per_channel"), (4, "per_tensor")]:
        cells = []
        for m in METHODS:
            sp = {k: v.max() / v.min() for k, v in nested(st, "rel_cd_l1", m, b, s).items() if len(v) > 1}
            k = max(sp, key=sp.get)
            cells.append(f"{m} {sp[k]:.2f} ({k})")
        p(f"  {b} {s}: " + "  ".join(cells))

    # 6. own band
    p("\n6. Own-surface band, median of the per-model ratio own/true, per method and setting")
    md = df[(df.fp_xfl <= CUTOFF) & (df.variant == "") & ~df.is_qat & ~df.is_ft_control & (df.n_points == 50000)].copy()
    md["tag"] = md["tag"].fillna("")
    r3 = A.load_round3(ROOTS).merge(md[A.KEY].drop_duplicates(), on=A.KEY)
    own = r3[r3.check == "own"].set_index(A.KEY + ["bits", "scheme"])
    qq = md[md.bits < 32].set_index(A.KEY + ["bits", "scheme"])
    for m in METHODS:
        cells = []
        for b, s in A.SETTINGS:
            g = own.xs((b, s), level=("bits", "scheme"))
            g = g[g.index.get_level_values("method") == m]
            t = qq.xs((b, s), level=("bits", "scheme")).reindex(g.index)["eik_band0.01_mean"]
            cells.append(f"{b}{s[4]} {A.med(g['eik_own0.01_mean'] / t):.2f}")
        p(f"  {m:8s} " + "  ".join(cells))

    (ROOT / "results" / "review4_numbers.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
