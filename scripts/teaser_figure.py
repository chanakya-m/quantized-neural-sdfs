"""Teaser figure: one model at full precision, PTQ 4-bit per channel and QAT 4-bit per channel.

    python scripts/teaser_figure.py [--method hotspot] [--shape bunny_50000]

Top row: the marching-cubes mesh (256^3, as in evaluation) rendered with the point splatter of
scripts/qualitative.py. Bottom row: a planar slice of the field f (colors and contours as in
scripts/field_slice.py), its zero level in black and the true surface's zero level dashed green.

Models, exactly as in scripts/evaluate.py:
  full precision  <method>/<shape>             FP32 weights
  PTQ 4-bit       <method>/<shape>             weights quantized at 4-bit per channel (nsdfq/quantize.py)
  QAT 4-bit       <method>/<shape>_qat4pc      latent weights quantized at 4-bit per channel
The run folder is taken from the newest root in --roots that has it. Meshes and slices are cached
in results/teaser/<method>_<shape>/. Writes paper/figures/teaser.{pdf,png}.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import igl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from skimage.measure import find_contours  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from field_slice import DIV  # noqa: E402
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import extract_mesh  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from paper_figures import GRID, INK, INK2, style  # noqa: E402
from qualitative import splat  # noqa: E402

ROOTS = ["runs_1111b", "runs_1123", "runs_1109"]  # newest first (1116 replaces 1115, 2026-11-15)
PANELS = [("fp", "Full precision"), ("ptq", "PTQ 4-bit"), ("qat", "QAT 4-bit")]
RES = 400
LIM = 1.0
TRUE = "#1baf7a"


def find_run(rel):
    for r in ROOTS:
        p = ROOT / r / "runs" / rel
        if (p / "ckpt.pt").exists():
            return p
    raise FileNotFoundError(rel)


def cd_row(run, bits, scheme):
    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["bits"] == bits and r["scheme"] == scheme]
    return rows[-1] if rows else None


def plane(axis, offset):
    a = np.linspace(-LIM, LIM, RES)
    U, V = np.meshgrid(a, a, indexing="xy")
    W = np.full_like(U, offset)
    cols = {"z": (U, V, W), "x": (W, V, U), "y": (U, W, V)}[axis]  # slice axes: horizontal U, vertical V
    return np.stack(cols, -1).reshape(-1, 3).astype(np.float32), U, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="hotspot")
    ap.add_argument("--shape", default="bunny_50000")
    ap.add_argument("--axis", default="z", choices=["x", "y", "z"])
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--view", type=float, nargs=2, default=(10, 0), help="elevation, azimuth (degrees)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures" / "teaser"))
    args = ap.parse_args()
    device = pick_device(args.device)
    style()
    src = find_run(f"{args.method}/{args.shape}")
    qat = find_run(f"{args.method}/{args.shape}_qat4pc")
    print("source", src.relative_to(ROOT), "| qat", qat.relative_to(ROOT))
    cache = ROOT / "results" / "teaser" / f"{args.method}_{args.shape}"
    cache.mkdir(parents=True, exist_ok=True)

    pts, U, V = plane(args.axis, args.offset)
    shape = get_shape(args.shape.split("_")[0], str(ROOT / "data" / "processed"))
    gt_mesh = shape.mesh()
    sd, _, _, _ = igl.signed_distance(pts.astype(np.float64), np.asarray(gt_mesh.vertices, np.float64),
                                      np.asarray(gt_mesh.faces, np.int64),
                                      sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
    gt = sd.reshape(RES, RES)

    models = {}
    _, base = load_run(src, device)
    fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
    _, qbase = load_run(qat, device)
    latent = {k: v.detach().clone() for k, v in qbase.net.state_dict().items()}
    for key, (b, sdict) in {"fp": (base, None), "ptq": (base, fp_sd), "qat": (qbase, latent)}.items():
        m = copy.deepcopy(b)
        if sdict is not None:
            m.net.load_state_dict(quantize_state_dict(sdict, 4, "per_channel")[0])
        models[key] = m.eval()

    stats = {"fp": cd_row(src, 32, "none"), "ptq": cd_row(src, 4, "per_channel"), "qat": cd_row(qat, 4, "per_channel")}
    images, fields = {}, {}
    sign = 1.0
    for key, _ in PANELS:
        mpath = cache / f"{key}.ply"
        if not mpath.exists():
            mesh, _ = extract_mesh(models[key], device=device)
            (mesh if mesh is not None else trimesh.Trimesh()).export(mpath)
        mesh = trimesh.load(mpath, process=False)
        images[key] = splat(mesh, res=480, n=6_000_000, view=tuple(args.view), bound=1.0)
        with torch.no_grad():
            f = models[key](torch.from_numpy(pts).to(device)).reshape(-1).cpu().numpy().reshape(RES, RES)
        if key == "fp":  # outside positive
            sign = 1.0 if np.median(f[[0, 0, -1, -1], [0, -1, 0, -1]]) >= 0 else -1.0
        fields[key] = sign * f
        r = stats[key]
        print(f"{key}: cd_l1={r['cd_l1']:.5f} xfloor={r['cd_l1'] / r['floor_cd_l1']:.2f} "
              f"eik_band0.01={r['eik_band0.01_mean']:.3f} dist_band0.01={r['dist_band0.01_mean']:.2e}")

    fig = plt.figure(figsize=(6.5, 4.55))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.055], left=0.005, right=0.895, top=0.94, bottom=0.01,
                          wspace=0.03, hspace=0.04)
    norm = TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=0.5)
    ext = (-LIM, LIM, -LIM, LIM)
    for j, (key, title) in enumerate(PANELS):
        r = stats[key]
        am, af = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        am.imshow(images[key], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        am.set_title(title)
        am.text(0.03, 0.03, f"Chamfer {r['cd_l1'] / r['floor_cd_l1']:.1f} floors", transform=am.transAxes,
                fontsize=7, color=INK, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
        f = fields[key]
        imf = af.imshow(f, origin="lower", extent=ext, cmap=DIV, norm=norm, interpolation="bilinear")
        af.contour(U, V, f, levels=np.arange(-1.0, 1.01, 0.1), colors=INK2, linewidths=0.3, alpha=0.6)
        for c in find_contours(gt, 0.0):
            af.plot(np.interp(c[:, 1], np.arange(RES), U[0]), np.interp(c[:, 0], np.arange(RES), V[:, 0]),
                    color=TRUE, lw=1.1, ls=(0, (2.2, 1.6)))
        af.contour(U, V, f, levels=[0.0], colors=INK, linewidths=0.9)
        af.text(0.03, 0.03, f"Distance error {r['dist_band0.01_mean']:.3f}", transform=af.transAxes, fontsize=7,
                color=INK, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
        for ax in (am, af):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(GRID)
        af.set_xlim(-LIM, LIM)
        af.set_ylim(-LIM, LIM)
    cax = fig.add_subplot(gs[1, 3])
    cb = fig.colorbar(imf, cax=cax, ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    cb.set_label("$f$ (inside $<0$)", labelpad=2)
    cb.outline.set_edgecolor(GRID)
    out = Path(args.out)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=250)
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
