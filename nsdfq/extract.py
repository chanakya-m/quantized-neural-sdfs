"""One mesh extraction path for every method: marching cubes on a fixed grid.

A "field" is any callable mapping a (N, 3) tensor of canonical-frame points
to a (N,) tensor of signed distances.
"""
from __future__ import annotations

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

DEFAULT_RES = 256
DEFAULT_BOUND = 1.0  # grid covers [-1, 1]^3; surfaces live in [-0.9, 0.9]^3


def grid_points(res: int, bound: float, device="cpu") -> torch.Tensor:
    ax = torch.linspace(-bound, bound, res, device=device)
    x, y, z = torch.meshgrid(ax, ax, ax, indexing="ij")
    return torch.stack([x, y, z], dim=-1).reshape(-1, 3)


@torch.no_grad()
def eval_grid(field, res: int = DEFAULT_RES, bound: float = DEFAULT_BOUND,
              device="cpu", batch: int = 1 << 16) -> np.ndarray:
    pts = grid_points(res, bound, device)
    out = torch.empty(pts.shape[0], dtype=torch.float32)
    for i in range(0, pts.shape[0], batch):
        out[i:i + batch] = field(pts[i:i + batch]).reshape(-1).float().cpu()
    return out.reshape(res, res, res).numpy()


def mesh_from_volume(vol: np.ndarray, bound: float) -> trimesh.Trimesh | None:
    res = vol.shape[0]
    if not np.isfinite(vol).all() or vol.min() >= 0 or vol.max() <= 0:
        return None
    h = 2.0 * bound / (res - 1)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(h, h, h))
    verts = verts - bound
    # Grid axis order is (x, y, z) via indexing="ij", so vertices are already xyz.
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def extract_mesh(field, res: int = DEFAULT_RES, bound: float = DEFAULT_BOUND,
                 device="cpu", batch: int = 1 << 16):
    """Return (mesh or None, info). None means the field has no zero crossing."""
    vol = eval_grid(field, res, bound, device, batch)
    info = {
        "mc_res": res,
        "mc_bound": bound,
        "field_min": float(np.nanmin(vol)),
        "field_max": float(np.nanmax(vol)),
        "field_finite": bool(np.isfinite(vol).all()),
    }
    mesh = mesh_from_volume(vol, bound)
    info["has_surface"] = mesh is not None
    return mesh, info
