"""Qualitative figure: one shape, every method, full precision and several PTQ settings.

    python scripts/qualitative.py --runs runs_1109/runs --shape armadillo_50000

Meshes are extracted exactly as in evaluation (same quantizer, marching cubes at 256^3) and
cached in results/qual/<shape>/. Images use a small z-buffered point splatter (no OpenGL):
dense surface samples, nearest sample per pixel, Lambert shading against a headlight.
Writes paper/figures/qualitative.png.
"""
import argparse
import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from nsdfq import pick_device  # noqa: E402
from nsdfq.extract import extract_mesh  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from nsdfq.render import _rot  # noqa: E402

METHODS = ["igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf"]
NAME = {"igr": "IGR w/o normals", "steik": "StEik", "nsh": "NSH", "hotspot": "HotSpot", "neatsdf": "NeatSDF", "heatsdf": "HeatSDF"}
CONFIGS = [(32, "none", "FP32"), (8, "per_tensor", "8-bit per-tensor"), (6, "per_tensor", "6-bit per-tensor"),
           (6, "per_channel", "6-bit per-channel"), (4, "per_channel", "4-bit per-channel"),
           (4, "per_tensor", "4-bit per-tensor")]


def splat(mesh, res=360, n=1_500_000, view=(10, 210), bound=1.0):
    img = np.ones((res, res))
    if mesh is None or len(mesh.faces) == 0:
        return img
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=0)
    R = _rot(*view)
    p, q = pts @ R.T, mesh.face_normals[fidx] @ R.T
    shade = 0.25 + 0.75 * np.abs(q[:, 2])
    ij = np.floor((np.stack([-p[:, 1], p[:, 0]], 1) + bound) / (2 * bound) * res).astype(int)
    keep = (ij >= 0).all(1) & (ij < res).all(1)
    ij, z, shade = ij[keep], p[keep, 2], shade[keep]
    flat = ij[:, 0] * res + ij[:, 1]
    order = np.lexsort((-z, flat))  # per pixel, nearest (largest z) first
    flat, shade = flat[order], shade[order]
    first = np.r_[True, flat[1:] != flat[:-1]]
    img.flat[flat[first]] = shade[first]
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--shape", default="armadillo_50000")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    args = ap.parse_args()
    device = pick_device(args.device)
    cache = ROOT / "results" / "qual" / args.shape
    cache.mkdir(parents=True, exist_ok=True)
    images = {}
    for m in args.methods:
        ckpt, base = None, None
        for bits, scheme, label in CONFIGS:
            path = cache / f"{m}_{bits}_{scheme}.ply"
            if not path.exists():
                if base is None:
                    ckpt, base = load_run(args.runs / m / args.shape, device)
                    fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
                q_sd, _ = quantize_state_dict(fp_sd, bits, scheme if scheme != "none" else "per_tensor")
                model = copy.deepcopy(base)
                model.net.load_state_dict(q_sd)
                model.eval()
                mesh, _ = extract_mesh(model, device=device)
                (mesh if mesh is not None else trimesh.Trimesh()).export(path)
                print(m, label, "faces", 0 if mesh is None else len(mesh.faces), flush=True)
            mesh = trimesh.load(path, process=False)
            images[(m, label)] = splat(mesh if len(getattr(mesh, "faces", [])) else None)
    fig, axes = plt.subplots(len(args.methods), len(CONFIGS), figsize=(6.5, 6.6 * len(args.methods) / 6), squeeze=False)
    for i, m in enumerate(args.methods):
        for j, (_, _, label) in enumerate(CONFIGS):
            ax = axes[i, j]
            ax.imshow(images[(m, label)], cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#e4e3df")
            if i == 0:
                ax.set_title(label, fontsize=7)
        axes[i, 0].set_ylabel(NAME[m], fontsize=8)
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0.05, right=0.995, top=0.965, bottom=0.005)
    out = ROOT / "paper" / "figures" / "qualitative.png"
    fig.savefig(out, dpi=250)
    print("wrote", out)


if __name__ == "__main__":
    main()
