"""Measurement floor of the mesh-extraction path: the exact GT signed distance, sampled on the same
256^3 grid and meshed with the same marching cubes, scored with the same surface metrics.

    python scripts/mc_floor.py            # every shape in data/processed -> results/mc_floor.json

Complements floor.json (the sampling floor: GT mesh against its own sample), which ignores
the grid. Sign by fast winding number (works for the non-watertight teapot too).
"""
import json
import sys
import time
from pathlib import Path

import igl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import DEFAULT_BOUND, DEFAULT_RES, grid_points, mesh_from_volume  # noqa: E402
from nsdfq.metrics import surface_metrics  # noqa: E402


def mc_floor(name, res=DEFAULT_RES, bound=DEFAULT_BOUND):
    shape = get_shape(name, str(ROOT / "data" / "processed"))
    mesh = shape.mesh()
    gt_pts, gt_nrm = shape.ground_truth()
    V = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    F = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    P = grid_points(res, bound).numpy().astype(np.float64)
    s, _, _, _ = igl.signed_distance(P, V, F, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
    recon = mesh_from_volume(s.reshape(res, res, res).astype(np.float32), bound)
    out = surface_metrics(recon, gt_pts, gt_nrm)
    floor = json.loads((shape.root / "floor.json").read_text())
    return {"mc_cd_l1": out["cd_l1"], "mc_fscore@0.005": out["fscore@0.005"], "mc_fscore@0.01": out["fscore@0.01"],
            "mc_nc": out["normal_consistency"], "sampling_cd_l1": floor["cd_l1"],
            "mc_over_sampling": out["cd_l1"] / floor["cd_l1"], "res": res}


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.name for p in (ROOT / "data" / "processed").iterdir() if (p / "mesh.ply").exists())
    path = ROOT / "results" / "mc_floor.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for n in names:
        t = time.time()
        res[n] = mc_floor(n)
        print(n, {k: round(v, 5) if isinstance(v, float) else v for k, v in res[n].items()}, f"{time.time() - t:.0f}s", flush=True)
        path.write_text(json.dumps(res, indent=1))
