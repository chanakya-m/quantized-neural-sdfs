"""Numbers added after blind review 5 (2026-11-27). Additive within-cell check of the distance error (PTQ, Fig. 3
cells): Chamfer ratio against the additive change of the near-surface distance error, the additive Chamfer change
against it, and the shape-cluster bootstrap of the median difference to the additive Eikonal change.
    PYTHONPATH=. python scripts/review5_numbers.py   -> results/review5_numbers.txt
"""
import sys; sys.path.insert(0,'scripts'); _L=[]
import builtins; _p=builtins.print
def print(*a): _p(*a); _L.append(' '.join(map(str,a)))
from paper_round2 import load_extra
import within_cell as W
x=load_extra(W.DEFAULT_RUNS)
dp=W.ptq_rows(x)
for m in ["dist_band0.01_mean","eik_band0.01_mean"]:
    dp["add_"+m]=dp[m]-dp[m]/dp["rel_"+m]
dp["add_cd"]=dp["cd_l1"]-dp["cd_l1"]/dp["rel_cd_l1"]
for col in ["rel_dist_band0.01_mean","add_dist_band0.01_mean","add_eik_band0.01_mean"]:
    c=W.cell_table(dp,W.MIN_PTQ,ys=((col,"y"),)); print(col,"vs CD ratio: median",round(c.rho_y.median(),2),len(c))
# fully additive: add_cd vs add_dist
import scipy.stats as st, numpy as np
r=[]
for k,g in dp.groupby(["method","bits","scheme"]):
    if len(g)>=W.MIN_PTQ: r.append(st.spearmanr(g.add_cd,g["add_dist_band0.01_mean"])[0])
print("add CD vs add dist median",round(np.median(r),2),len(r))
a,b="add_dist_band0.01_mean","add_eik_band0.01_mean"
W.DIST,W.EIK=a,b
res=W.cluster_boot_diff(dp,W.MIN_PTQ,W.SETTINGS,n_boot=1000)
ca=W.cell_table(dp,W.MIN_PTQ,ys=((a,"a"),(b,"b")))
print("diff add dist - add eik", round((ca.rho_a-ca.rho_b).median(),2), res['diff'], (ca.rho_a>ca.rho_b).sum(), len(ca))
open("results/review5_numbers.txt", "w").write("\n".join(_L) + "\n")
