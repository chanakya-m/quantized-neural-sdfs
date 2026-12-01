"""One evaluator for every method.

Surface metrics compare a reconstructed mesh against the dense ground-truth
sample of the normalized source mesh. Distances are point-to-point between
dense samples, so they carry a small sampling floor; `sampling_floor`
measures it by comparing the GT mesh against itself.

Field metrics are computed on the network directly, with no meshing: the
Eikonal residual | ||grad f|| - 1 | (autograd), and the distance error
| |f(x)| - d(x) |, where d is the exact unsigned distance from x to the GT mesh
(libigl). Unsigned, because some meshes are not watertight, so inside/outside
is not defined for them; sign errors show up in the surface metrics instead.

Every distance is in the canonical frame (longest side of the shape = 1.8).
One-sided means are stored separately so any Chamfer convention can be
recomputed later.
"""
from __future__ import annotations

import igl
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

F_THRESHOLDS = (0.005, 0.01, 0.02)
N_RECON_SAMPLES = 1_000_000
EIK_N = 100_000
EIK_BAND_SIGMAS = (0.0, 0.01, 0.05)  # 0.0 = exactly on the GT surface
EIK_VOLUME_BOUND = 1.0
DIST_OVER_TOL = 0.005  # |f| counts as overestimating d when |f| - d exceeds this (canonical units)


def nn_tree(pts: np.ndarray) -> cKDTree:
    """Exact nearest-neighbour tree. The unbalanced (sliding-midpoint) build returns the same
    neighbours as scipy's default but is 10-30x faster for queries far from the points, which
    is what a badly quantized reconstruction produces."""
    return cKDTree(pts, balanced_tree=False, compact_nodes=False)


def _sample_mesh(mesh: trimesh.Trimesh, n: int, seed: int):
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return pts.astype(np.float64), mesh.face_normals[fidx].astype(np.float64)


def surface_metrics(recon: trimesh.Trimesh | None, gt_pts: np.ndarray, gt_nrm: np.ndarray,
                    n_recon: int = N_RECON_SAMPLES, thresholds=F_THRESHOLDS, seed: int = 0) -> dict:
    if recon is None or len(recon.faces) == 0:
        out = {"mesh_ok": False}
        for k in ("cd_l1", "cd_l2", "acc_l1", "comp_l1", "acc_l2", "comp_l2",
                  "hausdorff", "normal_consistency"):
            out[k] = float("nan")
        for t in thresholds:
            out[f"fscore@{t}"] = 0.0
        return out

    r_pts, r_nrm = _sample_mesh(recon, n_recon, seed)
    g_pts = gt_pts.astype(np.float64)
    g_nrm = gt_nrm.astype(np.float64)

    d_r2g, i_r2g = nn_tree(g_pts).query(r_pts, workers=-1)  # accuracy (recon -> gt)
    d_g2r, i_g2r = nn_tree(r_pts).query(g_pts, workers=-1)  # completeness (gt -> recon)

    nc_r = np.abs((r_nrm * g_nrm[i_r2g]).sum(-1)).mean()
    nc_g = np.abs((g_nrm * r_nrm[i_g2r]).sum(-1)).mean()

    out = {
        "mesh_ok": True,
        "acc_l1": float(d_r2g.mean()),
        "comp_l1": float(d_g2r.mean()),
        "acc_l2": float((d_r2g ** 2).mean()),
        "comp_l2": float((d_g2r ** 2).mean()),
        "hausdorff": float(max(d_r2g.max(), d_g2r.max())),
        "normal_consistency": float(0.5 * (nc_r + nc_g)),
        "n_components": int(len(recon.split(only_watertight=False))),
        "n_faces": int(len(recon.faces)),
    }
    # Convention: mean of the two one-sided means.
    out["cd_l1"] = 0.5 * (out["acc_l1"] + out["comp_l1"])
    out["cd_l2"] = 0.5 * (out["acc_l2"] + out["comp_l2"])
    for t in thresholds:
        p = (d_r2g < t).mean()
        r = (d_g2r < t).mean()
        out[f"fscore@{t}"] = float(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return out


def sampling_floor(gt_mesh: trimesh.Trimesh, gt_pts, gt_nrm, n_recon: int = N_RECON_SAMPLES) -> dict:
    """Metrics of the GT mesh against its own GT sample: the best any method can score."""
    return surface_metrics(gt_mesh, gt_pts, gt_nrm, n_recon=n_recon, seed=12345)


def field_gradient(field, x: torch.Tensor, batch: int = 1 << 15):
    """Return (values, gradients) of the field at x, computed in batches."""
    vals, grads = [], []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            f = field(xb).reshape(-1)
            (g,) = torch.autograd.grad(f.sum(), xb)
        vals.append(f.detach().float().cpu())
        grads.append(g.detach().float().cpu())
    return torch.cat(vals), torch.cat(grads)


def _residual_stats(gn: torch.Tensor, prefix: str) -> dict:
    r = (gn - 1.0).abs()
    finite = torch.isfinite(r)
    r = r[finite]
    if r.numel() == 0:
        return {f"{prefix}_mean": float("nan"), f"{prefix}_median": float("nan"),
                f"{prefix}_p90": float("nan"), f"{prefix}_nonfinite": 1.0}
    return {
        f"{prefix}_mean": float(r.mean()),
        f"{prefix}_median": float(r.median()),
        f"{prefix}_p90": float(torch.quantile(r[: min(r.numel(), 1 << 24)], 0.9)),
        f"{prefix}_gradnorm_mean": float(gn[finite].mean()),
        f"{prefix}_nonfinite": float(1.0 - finite.float().mean()),
    }


def mesh_distance(mesh: trimesh.Trimesh, x: np.ndarray) -> np.ndarray:
    """Exact unsigned distance from each point to the mesh surface."""
    V = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    F = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    sq, _, _ = igl.point_mesh_squared_distance(np.ascontiguousarray(x, dtype=np.float64), V, F)
    return np.sqrt(np.maximum(sq, 0.0))


def eval_points(gt_pts: np.ndarray, n: int = EIK_N, band_sigmas=EIK_BAND_SIGMAS,
                volume_bound: float = EIK_VOLUME_BOUND, seed: int = 0) -> dict:
    """The fixed point sets for field metrics. Seeded, so every model is scored on the same points.

    band{s}: GT surface samples plus isotropic Gaussian offsets of std s.
    volume:  uniform in [-volume_bound, volume_bound]^3.
    """
    g = torch.Generator().manual_seed(seed)
    gt = torch.from_numpy(np.asarray(gt_pts, dtype=np.float32))
    sets = {}
    for s in band_sigmas:
        idx = torch.randint(0, gt.shape[0], (n,), generator=g)
        sets[f"band{s}"] = gt[idx] + s * torch.randn(n, 3, generator=g)
    sets["volume"] = (torch.rand(n, 3, generator=g) * 2 - 1) * volume_bound
    return sets


def _distance_stats(f: torch.Tensor, d: torch.Tensor, prefix: str) -> dict:
    over = f.abs() - d
    err = over.abs()
    finite = torch.isfinite(err)
    if not finite.any():
        return {f"{prefix}_mean": float("nan"), f"{prefix}_median": float("nan"),
                f"{prefix}_p90": float("nan"), f"{prefix}_over_mean": float("nan"),
                f"{prefix}_over_frac": float("nan")}
    err, over = err[finite], over[finite]
    return {
        f"{prefix}_mean": float(err.mean()),
        f"{prefix}_median": float(err.median()),
        f"{prefix}_p90": float(torch.quantile(err[: min(err.numel(), 1 << 24)], 0.9)),
        f"{prefix}_over_mean": float(over.clamp(min=0).mean()),
        f"{prefix}_over_frac": float((over > DIST_OVER_TOL).float().mean()),
    }


def field_metrics(field, gt_pts: np.ndarray, gt_mesh: trimesh.Trimesh | None = None, device="cpu",
                  n: int = EIK_N, band_sigmas=EIK_BAND_SIGMAS, volume_bound: float = EIK_VOLUME_BOUND,
                  seed: int = 0) -> dict:
    """Eikonal residual (keys eik_<set>_*) and, given the GT mesh, distance error (dist_<set>_*)
    on each fixed point set: the bands around the surface and the whole volume.

    dist_*_over_mean / _over_frac measure overestimation (|f| > d), which is what makes sphere
    tracing step through a surface.
    """
    out = {}
    for name, x in eval_points(gt_pts, n, band_sigmas, volume_bound, seed).items():
        f, grad = field_gradient(field, x.to(device))
        out.update(_residual_stats(grad.norm(dim=-1), f"eik_{name}"))
        if gt_mesh is not None:
            d = torch.from_numpy(mesh_distance(gt_mesh, x.numpy())).float()
            out.update(_distance_stats(f, d, f"dist_{name}"))
    return out


eikonal_metrics = field_metrics  # older name
