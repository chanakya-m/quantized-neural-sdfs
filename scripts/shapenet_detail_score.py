"""Detail score for each ShapeNet mesh: Chamfer L1 between the mesh and its marching-cubes
rebuild from a coarse signed-distance grid, both in our canonical frame (longest side 1.8)."""
import sys, time, json, numpy as np, trimesh, igl
from pathlib import Path
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
root = Path(sys.argv[1]); out = Path(sys.argv[2]); limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
RES = 32
files = sorted(root.glob("*/*.ply"))[:limit]
rows = []
for f in files:
    t = time.time()
    m = trimesh.load(f, process=False)
    v = m.vertices - (m.bounds[0] + m.bounds[1]) / 2
    v = v * (1.8 / m.extents.max())
    F = np.asarray(m.faces, np.int64)
    g = np.linspace(-1, 1, RES)
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    s = igl.signed_distance(P, v, F)[0].reshape(RES, RES, RES)
    mm = trimesh.Trimesh(v, F, process=False)
    try:
        vv, ff, _, _ = marching_cubes(s, 0.0, spacing=(2 / (RES - 1),) * 3)
        rec = trimesh.Trimesh(vv - 1, ff, process=False)
        a = rec.sample(50000, return_index=False) if len(ff) else np.zeros((1, 3))
    except Exception:
        a = np.zeros((1, 3))
    b = mm.sample(50000)
    cd = 0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean())
    comps = len(trimesh.graph.connected_components(mm.face_adjacency, nodes=np.arange(len(F))))
    vol = abs(mm.volume)
    rows.append(dict(cat=f.parent.name, id=f.stem, faces=len(F), detail=cd, components=comps,
                     euler=int(mm.euler_number), area=mm.area, volume=vol,
                     thin=mm.area / max(vol, 1e-9) ** (2 / 3), secs=time.time() - t))
    print(f"{f.parent.name}/{f.stem[:8]} faces {len(F):7d} detail {cd:.4f} comps {comps} {time.time()-t:.1f}s", flush=True)
json.dump(rows, open(out, "w"), indent=1)
