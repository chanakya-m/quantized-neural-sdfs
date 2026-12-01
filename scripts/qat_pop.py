"""The QAT population shared by every QAT figure, table and number of the paper (2026-11-23).

Since 2026-11-23 every QAT element uses all fine-tuned models of the default Eikonal weight: the main QAT runs
(tags qat8pc ... qat4pt and the ft4pc control) on the five standard and the five ShapeNet shapes, and the seed runs
(seed1_/seed2_ prefixes, configs/qat_seeds.yaml) on the five standard shapes and the sofa, all at 50k points.
The HotSpot Eikonal-weight runs (eik<w>_ prefixes) belong to the ablation only (scripts/qat_ablation_numbers.py).

Conventions (as before, now in one place):
  - each QAT model is scored at the setting it was fine-tuned for; a control (ft4pc) at every quantized setting
  - every ratio is to the full-precision model the fine-tuning started from (qat.source), never to the QAT run's
    own latent FP32 row
  - a model counts only if its source passes the failure cutoff (CUTOFF x floor) at full precision
  - seeds: a level (median) is the median over shapes of the per-shape median over the passing seeds, the
    convention of scripts/analyze_seeds.py for the PTQ seeds; correlations within one method and setting use one
    observation per shape, the per-shape median over the passing seeds (since 2026-11-25, scripts/within_cell.py)
"""
import numpy as np
import pandas as pd

from paper_figures import CUTOFF

TAG_RE = r"^(?:(?P<qw>eik[0-9.]+)_)?(?:seed(?P<qseed>[12])_)?(?P<qkind>qat|ft)(?P<qbits>[468])p(?P<qsch>[ct])$"
QAT_SETTINGS = [(8, "per_channel"), (6, "per_channel"), (4, "per_channel"),
                (8, "per_tensor"), (6, "per_tensor"), (4, "per_tensor")]


def tag_col(df):
    return "tag" if "tag" in df else "variant"


def parse(df):
    """Adds qw (ablation weight tag or ''), qseed (0, 1, 2), qkind ('qat'/'ft'), qbits, qscheme to the QAT and
    control rows; other rows get NaN."""
    t = df[tag_col(df)].fillna("")
    m = t.str.extract(TAG_RE)
    out = df.copy()
    out["qw"] = m["qw"].fillna("")
    out["qseed"] = pd.to_numeric(m["qseed"], errors="coerce").fillna(0).astype(int)
    out["qkind"] = m["qkind"]
    out["qbits"] = pd.to_numeric(m["qbits"], errors="coerce")
    out["qscheme"] = m["qsch"].map({"c": "per_channel", "t": "per_tensor"})
    return out


def sources(df):
    """Full-precision rows of every trained (non-fine-tuned) model, indexed by run, with xfl."""
    t = df[tag_col(df)].fillna("")
    is_ft = t.str.contains(r"(?:^|_)(?:qat|ft)[468]p[ct]$")
    fp = df[(df.bits >= 32) & ~is_ft].drop_duplicates("run", keep="last").set_index("run")
    if "xfl" not in fp:
        fp = fp.assign(xfl=fp.cd_l1 / fp.floor_cd_l1)
    return fp


def population(df, kind="qat", seeds=True, shapes=None, weights=("",), n_points=50000, ratios=(), diffs=(),
               ptq=False, src=None, cutoff=True):
    """Rows of the fine-tuned models.

    kind 'qat': each model at its own setting; 'ft': the controls at every quantized setting.
    seeds: include the seed-1 and seed-2 fine-tunes. shapes: restrict (None = every shape present).
    weights: ablation weight tags to keep ('' = default weight). Adds src_<m> (source FP32 value), rel_<m> = value /
    source FP32 for ratios and value - source FP32 for diffs, fp_xfl (source Chamfer / floor), and with ptq=True
    ptq_<m> and ptq_rel_<m> for the same source quantized post-training at the same setting.
    src: rows to take the source models from (default df). The extra metrics (results_extra.jsonl) exist for every
    fine-tuned model but not for the seed-1/seed-2 source models, so with a load_extra frame pass src=load(...) rows
    for the failure cutoff; ratios and diffs are then only formed where the source row has the metric.
    """
    d = parse(df)
    d = d[(d.qkind == kind) & d.qw.isin(weights) & (d.bits < 32)]
    if kind == "qat":
        d = d[(d.qbits == d.bits) & (d.qscheme == d.scheme)]
    else:
        d = d[d.scheme.isin(["per_channel", "per_tensor"])]
    if not seeds:
        d = d[d.qseed == 0]
    if shapes is not None:
        d = d[d["shape"].isin(shapes)]
    if n_points:
        d = d[d.n_points == n_points]
    fp = sources(df if src is None else src)
    d = d[d["qat.source"].isin(fp.index)].copy()
    d = d.drop_duplicates(["run", "bits", "scheme"], keep="last")
    d["fp_xfl"] = d["qat.source"].map(fp.xfl)
    if cutoff:  # cutoff=False keeps failing sources (fp_xfl tells), e.g. to count seeds per shape
        d = d[d.fp_xfl <= CUTOFF].copy()
    for m in list(ratios) + list(diffs):
        if m not in fp or m not in d:
            continue
        d[f"src_{m}"] = d["qat.source"].map(fp[m])
        d[f"rel_{m}"] = d[m] / d[f"src_{m}"] if m in ratios else d[m] - d[f"src_{m}"]
    if ptq:
        sd = df if src is None else src
        base = sd[sd.run.isin(set(d["qat.source"])) & (sd.bits < 32)]
        base = base.drop_duplicates(["run", "bits", "scheme"], keep="last").set_index(["run", "bits", "scheme"])
        key = pd.MultiIndex.from_arrays([d["qat.source"], d.bits, d.scheme])
        ok = key.isin(base.index)
        d = d[ok].copy()
        key = key[ok]
        for m in list(ratios) + list(diffs) + ["xfl"]:
            if m not in base:
                continue
            d[f"ptq_{m}"] = base[m].reindex(key).to_numpy()
            if m in ratios:
                d[f"ptq_rel_{m}"] = d[f"ptq_{m}"] / d[f"src_{m}"]
            elif m in diffs:
                d[f"ptq_rel_{m}"] = d[f"ptq_{m}"] - d[f"src_{m}"]
    return d


def shape_level(d, cols, by=("method", "bits", "scheme")):
    """Per-shape median over seeds, one row per (by..., shape)."""
    return d.groupby(list(by) + ["shape"], as_index=False)[list(cols)].median()


def level(d, col, by=("method", "bits", "scheme")):
    """Median over shapes of the per-shape median over seeds."""
    s = shape_level(d, [col], by)
    return s.groupby(list(by))[col].median()


def counts(d, by=("method", "bits", "scheme")):
    """(models, shapes) per group."""
    g = d.groupby(list(by))
    return pd.DataFrame({"models": g.size(), "shapes": g["shape"].nunique()})


def size_kib(df):
    """Analytic model size in KiB per (method, bits, scheme) from the evaluated rows (nsdfq.quantize: b bits per
    quantized weight, a 32-bit scale and b-bit zero point per group, 32 bits for every other parameter)."""
    d = df[df.size_bits.notna()]
    s = d.groupby(["method", "bits", "scheme"]).size_bits.agg(["min", "max"])
    assert (s["min"] == s["max"]).all(), "size differs within a method and setting"
    return (s["max"] / 8 / 1024).rename("kib")


def fmt_kib(k):
    return f"{k:,.0f}".replace(",", "{,}") if k >= 1000 else f"{k:.0f}"
