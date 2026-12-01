"""HotSpot Eikonal-weight ablation under QAT (2026-11-14): numbers for the paper text (sec:res-ablation).

    python scripts/qat_ablation_numbers.py

Fine-tuned models (tags eik<w>[_seed<s>]_qat<b>p<c>, ft4pc controls, and the default weight 3 from the main and seed
QAT runs) on the five standard shapes at 50k points, each at the setting it was fine-tuned for, whose source model
passes the failure cutoff. PTQ is the same source model quantized at the same setting. Prints, per setting and
weight, the number of models and the medians of the Chamfer ratio (to the source's full precision) and Chamfer over
the floor after PTQ and after QAT, and the near-surface Eikonal residual at full precision, after PTQ and after QAT.
Writes results/qat_ablation_numbers.txt.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import pandas as pd, numpy as np
from paper_figures import load, CUTOFF
R=[str(ROOT / p) for p in ["runs_1109/runs","runs_dupfix/runs","runs_1123/runs","runs_1111b/runs","runs_1113/runs","runs_b1/runs","runs_b2/runs","runs_b3/runs","runs_b4/runs","runs_b5/runs","runs_b6/runs","runs_b7/runs"]]
df=load(R)
STD=["armadillo","bunny","cow","dragon","teapot"]
h=df[(df.method=="hotspot")&(df.n_points==50000)&df["shape"].isin(STD)].copy()
h["variant"]=h["variant"].fillna("")
def weight(v):
    for t,val in [("eik0.3",0.3),("eik0",0.0),("eik10",10.0),("eik1",1.0),("eik30",30.0)]:
        if v==t or v.startswith(t+"_"): return val
    return 3.0 if (v in ("","seed1","seed2") or v.startswith(("qat","ft4pc","seed1_","seed2_"))) else np.nan
h["w"]=h.variant.map(weight)
fp=h[(h.bits>=32)&~h.is_qat&~h.is_ft_control].set_index("run")
ptq=h[(h.bits<32)&~h.is_qat&~h.is_ft_control].set_index(["run","bits","scheme"])
rows=[]
for kind,b,s in [("qat4pc",4,"per_channel"),("qat6pc",6,"per_channel"),("qat4pt",4,"per_tensor"),("qat8pc",8,"per_channel"),("ft4pc",4,"per_channel")]:
    g=h[h.variant.str.endswith(kind)&(h.bits==b)&(h.scheme==s)]
    g=g[g["qat.source"].isin(fp.index)]
    g=g[g["qat.source"].map(fp.fp_xfl)<=CUTOFF]
    for _,r in g.iterrows():
        k=(r["qat.source"],b,s)
        if k not in ptq.index: continue
        f=fp.loc[r["qat.source"]]; p=ptq.loc[k]
        rows.append(dict(kind=kind,w=r.w,shape=r["shape"],q_ratio=r.cd_l1/f.cd_l1,p_ratio=p.cd_l1/f.cd_l1,q_xfl=r.xfl,p_xfl=p.xfl,
                         q_eik=r["eik_band0.01_mean"],p_eik=p["eik_band0.01_mean"],f_eik=f["eik_band0.01_mean"],f_xfl=f.xfl))
d=pd.DataFrame(rows)
d["add_p_eik"] = d.p_eik - d.f_eik
d["add_q_eik"] = d.q_eik - d.f_eik
COLS = ["p_ratio", "q_ratio", "p_xfl", "q_xfl", "f_eik", "p_eik", "q_eik", "f_xfl", "add_p_eik", "add_q_eik"]
# 2026-11-25: every level is the median over shapes of the per-shape median over seeds (the shape is the unit)
sh = d.groupby(["kind", "w", "shape"])[COLS].median()
out = sh.groupby(["kind", "w"]).median().round(3)
out.insert(0, "n_models", d.groupby(["kind", "w"]).size())
out.insert(1, "n_shapes", sh.groupby(["kind", "w"]).size())
text = f"roots {R}\n" + out.to_string() + "\n"
print(text)
(ROOT / "results" / "qat_ablation_numbers.txt").write_text(text)

# paper/tables/ablation_qat.tex: 4 bits per channel, one row per weight (QAT models and their PTQ sources; control)
def g3(v):
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"
lines = []
for w in sorted(d[d.kind == "qat4pc"].w.unique()):
    r = out.loc[("qat4pc", w)]
    rc = out.loc[("ft4pc", w)] if ("ft4pc", w) in out.index else None
    lines.append(f"{w:g} & {int(r.n_models)} & {g3(r.f_xfl)} & {g3(r.p_xfl)} & {g3(r.q_xfl)} & "
                 f"{g3(r.p_ratio)} & {g3(rc.q_ratio) if rc is not None else '--'} & {g3(r.q_ratio)} & "
                 f"{r.f_eik:.3f} & {r.p_eik:.3f} & {r.q_eik:.3f}\\\\")
(ROOT / "paper" / "tables" / "ablation_qat.tex").write_text("\n".join(lines) + "\n")
