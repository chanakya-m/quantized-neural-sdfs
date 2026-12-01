"""Offset split of the field change near the surface (review of 2026-11-11).

    python scripts/offset_split.py eval [--n-band 20000] [--methods ...] [--limit K]   # checkpoints -> rows
    python scripts/offset_split.py analyze                                             # rows -> numbers

On the near-surface band B_0.01 (the fixed seeded points of nsdfq.metrics.eval_points, first n_band of
them) the quantized field f_q differs from the reference field f by delta = f_q - f. We split
    mean |delta|  into  |mean(delta)|              (a constant offset over the band)
                  and   mean |delta - mean(delta)| (everything else).
A constant offset moves the zero level set but leaves grad f, and therefore the Eikonal residual,
unchanged. offset share = |mean delta| / (|mean delta| + mean |delta - mean delta|). By the triangle
inequality the two parts bound mean |delta| from above, so the share is a share of that bound. The
squared version is exact: mean delta^2 = mean(delta)^2 + var(delta); msq_share = mean(delta)^2 / mean delta^2.

Models
  PTQ  every passing and failing main-benchmark model at 50k points, six quantized settings, reference =
       the same model in FP32.
  QAT  every QAT run (not the controls) of the main shapes at the setting it was fine-tuned for; the
       deployed model is the QAT weights quantized at that setting. Reference = the FP32 model the
       fine-tuning started from (qat.source). The change against the QAT run's own latent FP32 weights is
       also stored (own_*) and checked against diff_band0.01_mean of results_extra.jsonl.
Checkpoints are taken from the latest runs root that holds them. CPU, float32 forward.

Writes results/offset_split_rows.csv (eval) and results/offset_split.txt (analyze).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from evaluate_extra import MAIN_METHODS, MAIN_SHAPES, build  # noqa: E402
from nsdfq import records  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.metrics import eval_points  # noqa: E402

# 2026-11-14: runs_1115 (full download) replaces 1110, 1111, 1113 and igr_1113 (all contained in it).
# 2026-11-15: runs_1123 (next full download, a superset of 1115) replaces runs_1115.
# runs_dupfix holds the one file whose correct copy downloads only as "results_extra(1).jsonl".
ROOTS = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs",
         "runs_1111b/runs",  # after 1115: two results files were re-evaluated locally into 1111b only
         # 2026-11-13: QAT at every setting
         "runs_b1/runs", "runs_b2/runs", "runs_b3/runs",
         "runs_1113/runs",
         # 2026-11-23: every QAT model of the default weight (scripts/qat_pop.py)
         "runs_b4/runs", "runs_b5/runs", "runs_b6/runs",
         "runs_b7/runs"]
# QAT models (2026-11-23): every fine-tuned model of the default weight (tags [seed<k>_]qat<b>p<c>, not the
# ablation weights or the controls) on the standard and ShapeNet shapes, as in scripts/qat_pop.py.
QAT_TAG = r"(?:seed[12]_)?qat[468]p[ct]"
QAT_SHAPES = list(MAIN_SHAPES)
QSET = [(8, "per_tensor"), (8, "per_channel"), (6, "per_tensor"), (6, "per_channel"), (4, "per_tensor"),
        (4, "per_channel")]
ROWS = ROOT / "results" / "offset_split_rows.csv"


def latest(run_key):
    """Folder of run_key ('runs/<m>/<name>') in the latest root that has its checkpoint."""
    for r in reversed(ROOTS):
        p = ROOT / r / Path(run_key).relative_to("runs")
        if (p / "ckpt.pt").exists():
            return p
    return None


def jobs(methods):
    """(kind, run_key, source_key or None, settings) for every model."""
    seen = {}
    for r in ROOTS:
        for cfg in sorted((ROOT / r).glob("*/*/config.json")):
            try:
                c = json.loads(cfg.read_text())
            except json.JSONDecodeError:  # a few empty config.json files of unfinished runs
                continue
            if c["method"] not in methods or c["shape"] not in MAIN_SHAPES:
                continue
            key = f"runs/{c['method']}/{cfg.parent.name}"
            q = c.get("qat")
            if not q and c.get("tag", "") == "" and c["n_points"] == 50000:
                seen[key] = ("ptq", key, None, QSET)
            elif (q and not q.get("control") and re.fullmatch(QAT_TAG, c.get("tag", ""))
                  and c["shape"] in QAT_SHAPES):
                seen[key] = ("qat", key, q["source"], [(int(q["bits"]), q["scheme"])])
    return [j for j in seen.values() if latest(j[1]) is not None]


@torch.no_grad()
def field(model, x):
    return model(x).reshape(-1).double()


def split(delta):
    m = delta.mean()
    rest = (delta - m).abs().mean()
    return {"mean_abs": float(delta.abs().mean()), "offset": float(m.abs()), "rest": float(rest),
            "signed_offset": float(m), "msq": float((delta ** 2).mean()), "var": float(delta.var(unbiased=False))}


def evaluate(args):
    torch.set_num_threads(args.threads)
    done = set()
    if ROWS.exists():
        old = pd.read_csv(ROWS)
        done = set(zip(old.run, old.bits, old.scheme))
    todo = [j for j in jobs(tuple(args.methods)) if any((j[1], b, s) not in done for b, s in j[3])]
    if args.kinds:
        todo = [j for j in todo if j[0] in args.kinds]
    todo = todo[: args.limit] if args.limit else todo
    print(f"{len(todo)} models to evaluate", flush=True)
    cache = {}
    t_all = time.time()
    for kind, key, src, settings in todo:
        t0 = time.time()
        ckpt, base = load_run(latest(key), "cpu")
        shp = ckpt["shape"]
        if shp not in cache:
            gt, _ = get_shape(shp, str(ROOT / "data" / "processed")).ground_truth()
            cache = {shp: eval_points(gt)["band0.01"][: args.n_band]}  # same seeded points as the metrics
        x = cache[shp]
        f_own = field(base, x)
        if kind == "qat":
            sp = latest(src)
            if sp is None:
                print(f"{key}: source {src} missing, skipped", flush=True)
                continue
            _, sbase = load_run(sp, "cpu")
            f_ref = field(sbase, x)
        else:
            f_ref = f_own
        sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        for bits, scheme in settings:
            model, _ = build(base, sd, bits, scheme)
            fq = field(model, x)
            row = {"kind": kind, "run": key, "source": src or key, "method": ckpt["method"], "shape": shp,
                   "n_points": ckpt["n_points"], "bits": bits, "scheme": scheme, "n_band": len(x),
                   **split(fq - f_ref)}
            if kind == "qat":
                row.update({f"own_{k}": v for k, v in split(fq - f_own).items()})
            records.append(row, ROWS.with_suffix(".jsonl"))
        print(f"{kind} {key} {len(settings)} settings {time.time() - t0:.1f}s", flush=True)
    rows = records.read_rows(ROWS.with_suffix(".jsonl"))
    pd.DataFrame(rows).drop_duplicates(["run", "bits", "scheme"], keep="last").to_csv(ROWS, index=False)
    print(f"total {time.time() - t_all:.1f}s; {len(rows)} rows in {ROWS}")


# ------------------------------------------------------------------ analysis
def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 4 else np.nan


def analyze(args):
    from paper_figures import CUTOFF, METHODS, NAME, load
    from paper_round2 import load_extra
    from within_cell import SETTINGS, SHORT, boot_spearman
    r = pd.read_csv(ROWS)
    name = r.run.str.split("/").str[-1]
    main_qat = name.str.fullmatch(r"(" + "|".join(QAT_SHAPES) + r")_\d+_" + QAT_TAG)
    r = r[(r.kind == "ptq") | main_qat].copy()
    r["share"] = r.offset / (r.offset + r["rest"])
    r["msq_share"] = r.signed_offset ** 2 / r.msq
    df = load(ROOTS)
    df["tag"] = df["tag"].fillna("")
    from qat_pop import sources
    fp = sources(df)  # every trained model incl. the seed-1/seed-2 sources
    # Chamfer, distance error and Eikonal of each model, ratios to the reference FP32 model
    met = df.set_index(["run", "bits", "scheme"])
    for col in ("cd_l1", "dist_band0.01_mean", "eik_band0.01_mean"):
        r[col] = [met[col].get((a, b, c), np.nan) for a, b, c in zip(r.run, r.bits, r.scheme)]
        r[f"rel_{col}"] = r[col] / r.source.map(fp[col])
    r["fp_xfl"] = r.source.map(fp.xfl)
    r["fp_eik"] = r.source.map(fp["eik_band0.01_mean"])
    L = []
    p = L.append
    p(f"rows: {len(r)} ({(r.kind == 'ptq').sum()} PTQ, {(r.kind == 'qat').sum()} QAT); band points per model "
      f"{r.n_band.min()} of the 100k B_0.01 points (seeded, the same for every model of a shape)")
    # bug check: mean |delta| against the recorded diff_band0.01_mean (100k points)
    x = load_extra(ROOTS, main_only=True)
    ex = x.set_index(["run", "bits", "scheme"])
    rec = np.array([ex["diff_band0.01_mean"].get((a, b, c), np.nan) for a, b, c in zip(r.run, r.bits, r.scheme)])
    mine = np.where(r.kind == "qat", r.get("own_mean_abs", np.nan), r.mean_abs)
    ok = np.isfinite(rec) & (rec > 0)
    rel = np.abs(mine[ok] / rec[ok] - 1)
    p(f"check against results_extra diff_band0.01_mean (100k points): {ok.sum()} rows, median relative "
      f"difference {np.median(rel):.3f}, 95th percentile {np.percentile(rel, 95):.3f}")
    if "diffsrc_band0.01_mean" in ex:
        rec2 = np.array([ex["diffsrc_band0.01_mean"].get((a, b, c), np.nan) for a, b, c in zip(r.run, r.bits, r.scheme)])
        ok2 = np.isfinite(rec2) & (rec2 > 0) & (r.kind == "qat").values
        if ok2.any():
            rel2 = np.abs(r.mean_abs.values[ok2] / rec2[ok2] - 1)
            p(f"check against diffsrc_band0.01_mean (QAT vs source): {ok2.sum()} rows, median relative difference "
              f"{np.median(rel2):.3f}, 95th percentile {np.percentile(rel2, 95):.3f}")
    r.to_csv(ROOT / "results" / "offset_split_joined.csv", index=False)

    for kind, title in [("ptq", "PTQ, 50k points"), ("qat", "QAT, against the source FP32 model")]:
        g0 = r[r.kind == kind]
        g = g0[g0.fp_xfl <= CUTOFF]
        p(f"\n=== {title}: {len(g0)} models, {len(g)} with a passing FP32 source ===")
        p("offset share |mean d| / (|mean d| + mean|d - mean d|), median [IQR] over passing models; "
          "msq = mean(d)^2 / mean(d^2); n")
        tab = []
        for m in METHODS:
            for b, s in SETTINGS:
                h = g[(g.method == m) & (g.bits == b) & (g.scheme == s)]
                if len(h) == 0:
                    continue
                tab.append({"method": NAME[m], "setting": SHORT[(b, s)], "n": len(h),
                            "share": h.share.median(), "q25": h.share.quantile(0.25), "q75": h.share.quantile(0.75),
                            "msq": h.msq_share.median(), "mean_abs": h.mean_abs.median(),
                            "rho_cd_offset": sp(h.rel_cd_l1, h.offset) if len(h) >= 5 else np.nan,
                            "rho_cd_rest": sp(h.rel_cd_l1, h["rest"]) if len(h) >= 5 else np.nan,
                            "rho_eik_rest": sp(h["rel_eik_band0.01_mean"], h["rest"]) if len(h) >= 5 else np.nan,
                            "rho_eik_offset": sp(h["rel_eik_band0.01_mean"], h.offset) if len(h) >= 5 else np.nan})
        t = pd.DataFrame(tab)
        p(t.round(2).to_string(index=False))
        # per method, pooled over settings, and per setting, pooled over methods
        p("\nmedian offset share per method (all settings) and per setting (all methods):")
        p("  " + "  ".join(f"{NAME[m]} {g[g.method == m].share.median():.2f}" for m in METHODS if (g.method == m).any()))
        p("  " + "  ".join(f"{SHORT[(b, s)]} {g[(g.bits == b) & (g.scheme == s)].share.median():.2f}"
                           for b, s in SETTINGS if ((g.bits == b) & (g.scheme == s)).any()))
        p(f"  all: median share {g.share.median():.2f}, msq share {g.msq_share.median():.2f}; "
          f"share > 0.5 in {(g.share > 0.5).mean() * 100:.0f}% of models")
        # 2026-11-25: exact split mean(d^2) = mean(d)^2 + var(d) (Theil's bias proportion; Robeson & Willmott 2023)
        p("  msq share mean(d)^2/mean(d^2) per method: " + "  ".join(
            f"{NAME[m]} {g[g.method == m].msq_share.median():.3f}" for m in METHODS if (g.method == m).any())
          + f"; all {g.msq_share.median():.3f}")
        if kind == "qat":
            shm = g.groupby(["method", "bits", "scheme", "shape"]).msq_share.median()
            p(f"  per shape (median over passing seeds): median msq share {shm.median():.3f} over {len(shm)} units")
        if kind == "qat":  # 2026-11-25: seeds of a shape combined by their median (qat_pop.shape_level convention)
            sh = g.groupby(["method", "bits", "scheme", "shape"]).share.median()
            p(f"  per shape (median over passing seeds): median share {sh.median():.3f} over {len(sh)} "
              f"shape and setting combinations")
        # within-cell Spearman of the Chamfer ratio with each part (cells of >= 6 PTQ / >= 5 QAT models)
        mn = 6 if kind == "ptq" else 5
        cells = []
        for m in METHODS:
            for b, s in SETTINGS:
                h = g[(g.method == m) & (g.bits == b) & (g.scheme == s)]
                h = h[np.isfinite(h.rel_cd_l1)]
                if len(h) >= mn:
                    cells.append({"method": m, "setting": SHORT[(b, s)], "n": len(h),
                                  "offset": sp(h.rel_cd_l1, h.offset), "rest": sp(h.rel_cd_l1, h["rest"]),
                                  "total": sp(h.rel_cd_l1, h.mean_abs),
                                  "dist": sp(h.rel_cd_l1, h["rel_dist_band0.01_mean"]),
                                  "eik": sp(h.rel_cd_l1, h["rel_eik_band0.01_mean"]),
                                  "eik_rest": sp(h["rel_eik_band0.01_mean"], h["rest"]),
                                  "eik_offset": sp(h["rel_eik_band0.01_mean"], h.offset)})
        c = pd.DataFrame(cells)
        if len(c):
            p(f"\nwithin-cell Spearman with the Chamfer ratio ({len(c)} cells with >= {mn} models, "
              f"{c.n.min()}..{c.n.max()} each): median over cells")
            p(f"  offset part {c.offset.median():.2f}, remainder {c['rest'].median():.2f}, mean|delta| "
              f"{c.total.median():.2f}, distance-error ratio {c.dist.median():.2f}, Eikonal ratio {c.eik.median():.2f}")
            p(f"  offset > remainder in {(c.offset > c['rest']).sum()} of {len(c)} cells")
            p(f"  Eikonal ratio vs remainder {c.eik_rest.median():.2f}, Eikonal ratio vs offset {c.eik_offset.median():.2f}")
            p(c.round(2).to_string(index=False))
        # pooled over settings, Eikonal vs parts (setting-driven, for reference only)
        p(f"  pooled over all {kind.upper()} models: rho(Chamfer, offset) {sp(g.rel_cd_l1, g.offset):.2f}, "
          f"rho(Chamfer, remainder) {sp(g.rel_cd_l1, g['rest']):.2f}, rho(Eikonal ratio, remainder) "
          f"{sp(g['rel_eik_band0.01_mean'], g['rest']):.2f}, rho(Eikonal ratio, offset) "
          f"{sp(g['rel_eik_band0.01_mean'], g.offset):.2f}")
        # displacement scale: offset relative to the Chamfer distance it causes
        p(f"  median |mean delta| / Chamfer L1 of the quantized model: {(g.offset / g.cd_l1).median():.2f}; "
          f"remainder / Chamfer L1: {(g['rest'] / g.cd_l1).median():.2f}")
        t.to_csv(ROOT / "results" / f"offset_split_{kind}.csv", index=False)
    q = r[(r.kind == "qat") & (r.fp_xfl <= CUTOFF)]
    if len(q):
        own = q.own_offset / (q.own_offset + q.own_rest)
        p(f"\nQAT against its own latent FP32 weights (rounding alone, without the fine-tuning drift): median "
          f"offset share {own.median():.2f}, median mean|delta| {q.own_mean_abs.median():.4f} vs "
          f"{q.mean_abs.median():.4f} against the source, over {len(q)} models")
    (ROOT / "results" / "offset_split.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "analyze"])
    ap.add_argument("--methods", nargs="+", default=list(MAIN_METHODS))
    ap.add_argument("--kinds", nargs="+", choices=["ptq", "qat"])
    ap.add_argument("--n-band", type=int, default=20000)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    evaluate(args) if args.cmd == "eval" else analyze(args)


if __name__ == "__main__":
    main()
