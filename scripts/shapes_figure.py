"""Figure of the ten test shapes (ground-truth meshes, normalized frame).

    python scripts/shapes_figure.py      # writes paper/figures/shapes.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import trimesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from qualitative import splat  # noqa: E402

SHAPES = [("armadillo", "Armadillo", (10, 210)), ("bunny", "Bunny", (10, 30)), ("cow", "Cow", (10, 30)),
          ("dragon", "Dragon", (10, 30)), ("teapot", "Teapot", (15, 30)), ("sn_phone", "Phone", (15, 40)),
          ("sn_sofa", "Sofa", (15, 40)), ("sn_table", "Pool table", (25, 40)), ("sn_display", "Monitor", (10, 40)),
          ("sn_lamp", "Street lamp", (10, 40))]

fig, axes = plt.subplots(2, 5, figsize=(6.5, 2.9))
for ax, (s, label, view) in zip(axes.flat, SHAPES):
    mesh = trimesh.load(ROOT / "data" / "processed" / s / "mesh.ply", process=False)
    ax.imshow(splat(mesh, view=view), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(label, fontsize=8)
fig.subplots_adjust(wspace=0.02, hspace=0.12, left=0.005, right=0.995, top=0.995, bottom=0.07)
fig.savefig(ROOT / "paper" / "figures" / "shapes.png", dpi=250)
print("wrote paper/figures/shapes.png")
