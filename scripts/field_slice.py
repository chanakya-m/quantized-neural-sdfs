"""Figure: a planar slice through the field, full precision vs quantized.

    python scripts/field_slice.py [--runs runs_1109/runs] [--shape armadillo_50000]

Rows: for each method, the field f (diverging colors, contours every 0.1, zero level in black, the
true surface dashed) and the Eikonal residual | ||grad f|| - 1 | (sequential, clipped at 1).
Columns: FP32, 8-bit per tensor, 4-bit per channel. Writes paper/figures/field_slice.pdf.
"""
import argparse
import copy
import sys
from pathlib import Path

import igl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from skimage.measure import find_contours  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.metrics import field_gradient  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from paper_figures import INK, INK2, NAME, style  # noqa: E402

METHODS = ["igr", "hotspot", "nsh"]
CONFIGS = [(32, "none", "FP32"), (8, "per_tensor", "8-bit per tensor"), (4, "per_channel", "4-bit per channel")]
RES = 360
LIM = 1.0
# Diverging: blue (inside, f < 0) - light neutral - orange (outside, f > 0); reference palette poles.
DIV = LinearSegmentedColormap.from_list("div", ["#174f94", "#2a78d6", "#f1f0ec", "#eb6834", "#a3410f"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7f7f5", "#9ec5f1", "#2a78d6", "#174f94", "#0b0b0b"])


def plane(z=0.0):
    ax = np.linspace(-LIM, LIM, RES)
    X, Y = np.meshgrid(ax, ax, indexing="xy")
    return np.stack([X, Y, np.full_like(X, z)], -1).reshape(-1, 3).astype(np.float32), X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_1109/runs")
    ap.add_argument("--shape", default="armadillo_50000")
    ap.add_argument("--z", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures" / "field_slice.pdf"))
    args = ap.parse_args()
    device = pick_device(args.device)
    style()
    pts, X, Y = plane(args.z)
    shape = get_shape(args.shape.split("_")[0], str(ROOT / "data" / "processed"))
    mesh = shape.mesh()
    sd, _, _, _ = igl.signed_distance(pts.astype(np.float64), np.asarray(mesh.vertices, np.float64),
                                      np.asarray(mesh.faces, np.int64),
                                      sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
    gt = sd.reshape(RES, RES)

    fig, axes = plt.subplots(2 * len(METHODS), len(CONFIGS), figsize=(6.5, 8.6))
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5)
    ext = (-LIM, LIM, -LIM, LIM)
    for i, m in enumerate(METHODS):
        _, base = load_run(ROOT / args.runs / m / args.shape, device)
        fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        sign = 1.0
        for j, (bits, scheme, title) in enumerate(CONFIGS):
            model = copy.deepcopy(base)
            if bits < 32:
                model.net.load_state_dict(quantize_state_dict(fp_sd, bits, scheme)[0])
            model.eval()
            f, g = field_gradient(model, torch.from_numpy(pts).to(device))
            f = f.numpy().reshape(RES, RES)
            if bits >= 32:  # orient so that outside is positive (HeatSDF-style sign flips)
                sign = 1.0 if np.median(f[[0, 0, -1, -1], [0, -1, 0, -1]]) >= 0 else -1.0
            f = sign * f
            r = np.abs(g.norm(dim=-1).numpy() - 1).reshape(RES, RES)
            af, ar = axes[2 * i, j], axes[2 * i + 1, j]
            imf = af.imshow(f, origin="lower", extent=ext, cmap=DIV, norm=norm, interpolation="bilinear")
            af.contour(X, Y, f, levels=np.arange(-1.0, 1.01, 0.1), colors=INK2, linewidths=0.3, alpha=0.6)
            af.contour(X, Y, f, levels=[0.0], colors=INK, linewidths=0.9)
            imr = ar.imshow(np.clip(r, 0, 1), origin="lower", extent=ext, cmap=SEQ, vmin=0, vmax=1,
                            interpolation="bilinear")
            for ax in (af, ar):
                for c in find_contours(gt, 0.0):
                    ax.plot(np.interp(c[:, 1], np.arange(RES), X[0]), np.interp(c[:, 0], np.arange(RES), Y[:, 0]),
                            color="#1baf7a", lw=0.7, ls=(0, (2, 1.5)))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlim(-0.95, 0.95)
                ax.set_ylim(-0.95, 0.95)
            if i == 0:
                af.set_title(title)
            if j == 0:
                af.set_ylabel(f"{NAME[m]}\nfield $f$")
                ar.set_ylabel(f"{NAME[m]}\n$|\\,\\|\\nabla f\\| - 1|$")
    fig.subplots_adjust(left=0.08, right=0.86, top=0.965, bottom=0.01, wspace=0.03, hspace=0.05)
    c1 = fig.add_axes([0.88, 0.55, 0.018, 0.38])
    fig.colorbar(imf, cax=c1, label="$f$ (inside $<0$)")
    c2 = fig.add_axes([0.88, 0.06, 0.018, 0.38])
    fig.colorbar(imr, cax=c2, label="Eikonal residual (clipped at 1)")
    fig.savefig(args.out, bbox_inches="tight", dpi=200)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
