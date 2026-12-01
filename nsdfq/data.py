"""One loader and one normalization convention for every method.

Canonical frame: the mesh's bounding-box center sits at the origin and its
longest side is 1.8, so every surface point lies in [-0.9, 0.9]^3. All
methods train, and are evaluated, in this frame. Adapters that want a
different internal frame convert inside their own forward pass.

The normalization comes from the mesh, never from a sampled point cloud, so
every point density of a shape shares exactly the same frame. Ground truth
is a dense sample of the same normalized mesh and does not depend on the
training density.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

HALF_EXTENT = 0.9
FRAME_TOL = 1e-5
DEFAULT_DENSITIES = (10_000, 50_000, 100_000)
DEFAULT_N_GT = 1_000_000


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path} did not load as a triangle mesh")
    return mesh


def normalize_mesh(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    """Return (normalized copy, center, scale) with v_canonical = (v - center) * scale."""
    lo, hi = mesh.bounds
    center = (lo + hi) / 2.0
    scale = 2.0 * HALF_EXTENT / float((hi - lo).max())
    out = mesh.copy()
    out.vertices = (out.vertices - center) * scale
    if out.is_watertight:
        out.fix_normals()  # consistent outward winding, so face normals are usable
    return out, center, scale


def check_frame(points: np.ndarray, what: str) -> None:
    """Fail loudly if points are not in the canonical frame (the Bunny-100k bug)."""
    m = np.abs(points).max()
    if m > HALF_EXTENT + FRAME_TOL:
        raise ValueError(f"{what}: max |coord| = {m:.6f} exceeds {HALF_EXTENT}; wrong frame")


def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform surface samples with the normal of the face each one came from."""
    pts, face_idx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    normals = mesh.face_normals[face_idx]
    return pts.astype(np.float32), normals.astype(np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_shape(
    name: str,
    mesh_path: str | Path,
    out_root: str | Path,
    densities=DEFAULT_DENSITIES,
    n_gt: int = DEFAULT_N_GT,
    seed: int = 0,
) -> Path:
    """Normalize a mesh and write its ground truth and training point clouds.

    Training clouds are nested prefixes of one random sample, so the 10k cloud
    is a subset of the 50k cloud, which is a subset of the 100k cloud. That
    removes sampling noise from density comparisons.
    """
    mesh_path = Path(mesh_path)
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)

    raw = load_mesh(mesh_path)
    mesh, center, scale = normalize_mesh(raw)
    check_frame(mesh.vertices, f"{name} normalized mesh")
    mesh.export(out / "mesh.ply")

    gt_pts, gt_nrm = sample_surface(mesh, n_gt, seed=seed)
    np.savez_compressed(out / "gt.npz", points=gt_pts, normals=gt_nrm)

    max_n = max(densities)
    pc_pts, pc_nrm = sample_surface(mesh, max_n, seed=seed + 1)
    for n in sorted(densities):
        np.savez_compressed(out / f"pc_{n}.npz", points=pc_pts[:n], normals=pc_nrm[:n])

    meta = {
        "name": name,
        "source": str(mesh_path),
        "source_sha256": _sha256(mesh_path),
        "center": center.tolist(),
        "scale": scale,
        "half_extent": HALF_EXTENT,
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "n_components": int(len(mesh.split(only_watertight=False))),
        "area": float(mesh.area),
        "n_gt": n_gt,
        "densities": sorted(int(d) for d in densities),
        "seed": seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


@dataclass
class Shape:
    name: str
    root: Path

    @property
    def meta(self) -> dict:
        return json.loads((self.root / "meta.json").read_text())

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.load(str(self.root / "mesh.ply"), force="mesh", process=False)

    def pointcloud(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The n-point training cloud. Clouds are nested prefixes, so any n up to the
        largest prepared density is served as a prefix of the next larger file."""
        avail = sorted(self.meta["densities"])
        src = next((d for d in avail if d >= n), None)
        if src is None:
            raise ValueError(f"{self.name}: {n} points requested, largest prepared is {avail[-1]}")
        d = np.load(self.root / f"pc_{src}.npz")
        pts, nrm = d["points"][:n], d["normals"][:n]
        check_frame(pts, f"{self.name} pc_{n}")
        return pts, nrm

    def ground_truth(self) -> tuple[np.ndarray, np.ndarray]:
        d = np.load(self.root / "gt.npz")
        pts, nrm = d["points"], d["normals"]
        check_frame(pts, f"{self.name} gt")
        return pts, nrm


def get_shape(name: str, root: str | Path = "data/processed") -> Shape:
    p = Path(root) / name
    if not (p / "meta.json").exists():
        raise FileNotFoundError(f"{p} not prepared; run scripts/prepare_data.py")
    return Shape(name, p)
