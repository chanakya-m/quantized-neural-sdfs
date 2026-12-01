"""Quick sanity renders without an OpenGL dependency.

Samples points on the mesh, shades them by face normal against a headlight,
and paints them back to front in a few orthographic views. It's crude, but
enough to spot a blob, a missing limb or a phantom surface.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

VIEWS = {"front": (0, 0), "side": (0, 90), "top": (89, 0), "3/4": (25, 40)}


def _rot(elev_deg, azim_deg):
    e, a = np.radians(elev_deg), np.radians(azim_deg)
    ra = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    re = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return re @ ra


def render_meshes(meshes: dict, path: str, n: int = 150_000, title: str = "", bound: float = 1.0):
    """meshes: {label: trimesh or None}. One row per mesh, one column per view."""
    rows = len(meshes)
    fig, axes = plt.subplots(rows, len(VIEWS), figsize=(3.2 * len(VIEWS), 3.2 * rows), squeeze=False)
    for r, (label, mesh) in enumerate(meshes.items()):
        if mesh is not None and len(mesh.faces):
            pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=0)
            nrm = mesh.face_normals[fidx]
        for c, (vname, (el, az)) in enumerate(VIEWS.items()):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlim(-bound, bound); ax.set_ylim(-bound, bound); ax.set_aspect("equal")
            if r == 0:
                ax.set_title(vname, fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
            if mesh is None or len(mesh.faces) == 0:
                ax.text(0, 0, "no surface", ha="center", va="center")
                continue
            R = _rot(el, az)
            p, q = pts @ R.T, nrm @ R.T
            shade = 0.15 + 0.85 * np.abs(q[:, 2])  # two-sided headlight
            order = np.argsort(p[:, 2])  # far to near
            ax.scatter(p[order, 0], p[order, 1], c=shade[order], cmap="gray", vmin=0, vmax=1,
                       s=0.3, linewidths=0, rasterized=True)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
