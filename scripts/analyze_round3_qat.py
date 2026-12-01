"""The protocol checks of scripts/analyze_round3.py for the quantization-aware fine-tuned models (2026-11-23).

    python scripts/analyze_round3_qat.py

Population: scripts/qat_pop.population(kind="qat"), i.e. every QAT model of the default Eikonal weight at 50k points
(standard and ShapeNet shapes, all seeds), scored at the setting it was fine-tuned for, source passing the cutoff.
Checks, from results_round3.jsonl of each QAT run (written by scripts/evaluate_round3.py at the run's own setting):

own    Eikonal residual in the band B_0.01 around the model's own zero level set against the band around the true
       surface (the QAT row's eik_band0.01_mean): median own/true per method and setting.
noise  Gaussian noise with the rounding variance (sigma = step / sqrt(12) per group, three seeds) on the fine-tuned
       weights against rounding them: median over seeds of Chamfer(noise) / Chamfer(rounding), then medians.
mc512  Marching cubes at 512^3 against 256^3: the QAT model's degradation (Chamfer over its source's full-precision
       Chamfer) at both resolutions, where the source has a 512^3 full-precision row, plus Chamfer 512 / 256 of the
       quantized model itself for every model.
Medians (2026-11-25): median over shapes of the per-shape median over the passing seeds (qat_pop.level convention).
Writes results/round3_qat_numbers.txt.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_figures import METHODS, NAME, load  # noqa: E402
from qat_pop import QAT_SETTINGS, population  # noqa: E402

ROOTS = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
         "runs_1113/runs"] + [f"runs_b{i}/runs" for i in range(1, 8)]


def load_r3(roots):
    """results_round3.jsonl rows of every root; later roots win for the same (run, check, bits, scheme, seed)."""
    rows = []
    for order, root in enumerate(roots):
        for f in sorted((ROOT / root).rglob("results_round3.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    r["_order"] = order
                    r["qat_source"] = (r.get("qat") or {}).get("source")
                    r.pop("qat", None)
                    r.pop("eval_env", None)
                    rows.append(r)
    df = pd.DataFrame(rows).sort_values("_order")
    return df.drop_duplicates(["run", "check", "bits", "scheme", "seed"], keep="last")


def med(s):
    s = pd.Series(s).replace([np.inf, -np.inf], np.nan).dropna()
    return float(s.median()) if len(s) else float("nan")


def lvl(g, col):
    """Median over shapes (and methods, if g mixes them) of the per-shape median over the passing seeds, the
    qat_pop.level convention (2026-11-25; before, every fine-tuned model counted once)."""
    h = g[["method", "shape", col]].replace([np.inf, -np.inf], np.nan).dropna()
    return med(h.groupby(["method", "shape"])[col].median()) if len(h) else float("nan")


def main():
    df = load([str(ROOT / r) for r in ROOTS])
    q = population(df, "qat")
    q = q.set_index(["run", "bits", "scheme"])
    r3 = load_r3(ROOTS)
    L = []
    p = L.append
    p(f"QAT population: {q.index.get_level_values('run').nunique()} models (default weight, 50k, passing sources)")

    # own-surface band
    own = r3[r3.check == "own"].set_index(["run", "bits", "scheme"])
    j = q.join(own[["eik_own0.01_mean"]], how="inner")
    j["own_true"] = j["eik_own0.01_mean"] / j["eik_band0.01_mean"]
    p(f"\nOwn-surface band B_0.01 against the true-surface band, median own/true (n models with the check: {len(j)})")
    p("  setting   " + " ".join(f"{NAME[m][:10]:>10s}" for m in METHODS) + "      all")
    allv = []
    for b, s in QAT_SETTINGS:
        g = j.xs((b, s), level=("bits", "scheme")) if (b, s) in set(zip(j.index.get_level_values(1), j.index.get_level_values(2))) else j.iloc[:0]
        vals = [lvl(g[g.method == m], "own_true") for m in METHODS]
        allv += [v for v in vals if np.isfinite(v)]
        p(f"  {b}{s[4]}        " + " ".join(f"{v:10.2f}" for v in vals) + f" {lvl(g, 'own_true'):8.2f}  n={len(g)}")
    p(f"  range of the method medians over all settings: {min(allv):.2f} to {max(allv):.2f}")

    # noise control
    nz = r3[r3.check == "noise"].copy()
    nz["scheme"] = nz.scheme.str.replace("noise_", "", regex=False)
    nzm = nz.groupby(["run", "bits", "scheme"]).cd_l1.median().rename("cd_noise")
    j = q.join(nzm, how="inner")
    j["noise_round"] = j.cd_noise / j.cd_l1
    p(f"\nGaussian noise with the rounding variance against rounding, median Chamfer(noise)/Chamfer(rounding) "
      f"(median over three noise seeds per model; n models: {len(j)})")
    p("  setting   " + " ".join(f"{NAME[m][:10]:>10s}" for m in METHODS) + "      all")
    for b, s in QAT_SETTINGS:
        sel = (j.index.get_level_values(1) == b) & (j.index.get_level_values(2) == s)
        g = j[sel]
        vals = [lvl(g[g.method == m], "noise_round") for m in METHODS]
        p(f"  {b}{s[4]}        " + " ".join(f"{v:10.2f}" for v in vals) + f" {lvl(g, 'noise_round'):8.2f}  n={len(g)}")

    # marching cubes 512^3
    mc = r3[r3.check == "mc512"]
    mcq = mc[mc.bits < 32].set_index(["run", "bits", "scheme"])["cd_l1"].rename("cd512")
    j = q.join(mcq, how="inner")
    j["self_512_256"] = j.cd512 / j.cd_l1
    src512 = mc[mc.bits >= 32].drop_duplicates("run", keep="last").set_index("run")["cd_l1"]
    fp256 = df[(df.bits >= 32)].drop_duplicates("run", keep="last").set_index("run")["cd_l1"]
    j["d256"] = j.cd_l1 / j["qat.source"].map(fp256)
    j["d512"] = j.cd512 / j["qat.source"].map(src512)
    p(f"\nMarching cubes 512^3 against 256^3 (n models with the check: {len(j)}; with a 512^3 source row: "
      f"{j.d512.notna().sum()})")
    p("  setting  median Chamfer 512/256 of the QAT model | median degradation 256, 512 | max |512-256| of the "
      "per-method median degradation")
    for b, s in QAT_SETTINGS:
        sel = (j.index.get_level_values(1) == b) & (j.index.get_level_values(2) == s)
        g = j[sel]
        h = g[g.d512.notna()]
        diffs = [abs(lvl(h[h.method == m], "d512") - lvl(h[h.method == m], "d256")) for m in METHODS]
        diffs = [d for d in diffs if np.isfinite(d)]
        p(f"  {b}{s[4]}  {lvl(g, 'self_512_256'):.2f} (n={len(g)}) | {lvl(h, 'd256'):.2f}, {lvl(h, 'd512'):.2f} (n={len(h)}) | "
          f"{max(diffs) if diffs else float('nan'):.3f}")
    out = ROOT / "results" / "round3_qat_numbers.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
