"""Visual results: rendered surfaces with normal errors, and field slices, for several shapes and all six methods.

    python scripts/visual_results.py                 # select models, compute (cached), verify, draw both figures
    python scripts/visual_results.py --select-only   # print the selection tables and stop
    python scripts/visual_results.py --part slices   # one figure only

Models are loaded and quantized exactly as in scripts/evaluate.py:
  full precision  <method>/<shape>_50000          FP32 weights (evaluate.load_run, evaluate.ckpt_path)
  PTQ 4-bit       <method>/<shape>_50000          weights quantized at 4-bit per channel (nsdfq.quantize)
  QAT 4-bit       <method>/<shape>_50000_qat4pc   latent weights quantized at the run's own bits and scheme
                                                  (ckpt["qat"], 4-bit per channel), as evaluate.py does. No bias
                                                  correction is applied, because evaluate.py applies none.
Checkpoints come from runs_1123/runs, which holds the checkpoints the stored result rows were computed from.

Selection (from the stored result rows, root stack runs_1109, _dupfix, _1123, _1111b, _1113, later wins):
  surfaces  the shapes on which all six methods pass at full precision at 50k points (Chamfer at most five times the
            sampling floor). These are armadillo, cow and sofa, the only three, which keeps the methods comparable
            on identical shapes. Their percentile ranks within each method are printed and logged.
  slices    per method, the passing 50k-point model with a QAT 4-bit per-channel run whose percentile ranks are
            closest to the method median in four quantities: the Chamfer ratio to full precision and the near-surface
            Eikonal residual, each after PTQ and after QAT at 4 bits per channel (sum of absolute distances of the
            percentile ranks from 0.5).

Figure 1 (visual_surfaces): per method and shape a 2x3 block. Top row: shaded surface of the marching-cubes mesh
(nsdfq.extract.extract_mesh at DEFAULT_RES = 256, as in evaluation) for FP32, PTQ and QAT. Bottom row: the FP32 normal
map and the per-pixel angle between the quantized and the FP32 surface normal. Rendering is an exact z-buffer
rasterizer (orthographic, fixed camera per shape, one key light), with smooth vertex normals.

Figure 2 (visual_slices): per method (its median model) the distance error | |f| - d | against the exact distance to
the true mesh, with contours of f every 0.1, and the Eikonal residual | ||grad f|| - 1 | on one plane, for FP32, PTQ
and QAT. One log colour scale per quantity across the figure.

Caches: results/visual_results/ (meshes, renders, slices, verification log). Writes paper/figures/visual_surfaces.{png,
pdf} and paper/figures/visual_slices.pdf.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402
from skimage.measure import find_contours  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import ckpt_path, load_run  # noqa: E402
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import DEFAULT_RES, extract_mesh  # noqa: E402
from nsdfq.metrics import N_RECON_SAMPLES, field_gradient, field_metrics, mesh_distance, surface_metrics  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from nsdfq.render import _rot  # noqa: E402
from paper_figures import CUTOFF, GRID, INK, INK2, METHODS, NAME, load, style  # noqa: E402

RESULT_ROOTS = ["runs_1109/runs", "runs_dupfix/runs", "runs_1123/runs", "runs_1111b/runs",
                "runs_1113/runs"]  # later roots win
CKPT_ROOT = ROOT / "runs_1123" / "runs"
CACHE = ROOT / "results" / "visual_results"
FIGS = ROOT / "paper" / "figures"
N = 50000
CONFIGS = [("fp", "Full precision"), ("ptq", "PTQ 4-bit"), ("qat", "QAT 4-bit")]
SHAPE_NAME = {"armadillo": "Armadillo", "bunny": "Bunny", "cow": "Cow", "dragon": "Dragon", "teapot": "Teapot",
              "sn_sofa": "Sofa", "sn_display": "Monitor", "sn_phone": "Phone", "sn_table": "Pool table",
              "sn_lamp": "Street lamp"}
# Camera (elevation, azimuth) per shape, as in scripts/shapes_figure.py.
VIEW = {"armadillo": (10, 210), "bunny": (10, 30), "cow": (10, 30), "dragon": (10, 30), "teapot": (15, 30),
        "sn_phone": (15, 40), "sn_sofa": (15, 40), "sn_table": (25, 40), "sn_display": (10, 40),
        "sn_lamp": (10, 40)}
# Slice plane per shape: (axis, offset). z = const is the front view of the canonical frame (y up).
PLANE = {"armadillo": ("z", 0.0), "bunny": ("z", 0.0), "cow": ("z", 0.0), "dragon": ("z", 0.0),
         "teapot": ("z", 0.0), "sn_sofa": ("z", 0.0), "sn_display": ("x", 0.0), "sn_phone": ("z", 0.0),
         "sn_table": ("x", 0.0), "sn_lamp": ("z", 0.0)}
IMG_RES = 480
SLICE_RES = 400
SLICE_LIM = 0.95
ERR_MAX = 30.0  # degrees, top of the normal-error colour scale
LIGHT = np.array([-0.45, 0.55, 1.0]) / np.linalg.norm([-0.45, 0.55, 1.0])
MISMATCH = np.array([0.80, 0.80, 0.80])  # pixels covered by only one of the two surfaces
ERR_CMAP = LinearSegmentedColormap.from_list("nerr", ["#2a2f6b", "#2a78d6", "#5fc0c0", "#f2d14b", "#eb6834", "#a3150f"])
DERR_CMAP = LinearSegmentedColormap.from_list("derr", ["#f7f7f5", "#c7dcf3", "#7fb0e8", "#2a78d6", "#174f94",
                                                       "#0b2242"])
EIK_CMAP = LinearSegmentedColormap.from_list("eik", ["#f7f7f5", "#fbe3c8", "#f4ad77", "#eb6834", "#a3410f",
                                                     "#3d1500"])
DERR_NORM = LogNorm(1e-3, 0.3)
EIK_NORM = LogNorm(1e-2, 1.0)
TRUE = "#1baf7a"


# ---------------------------------------------------------------- selection
def result_table():
    df = load([str(ROOT / r) for r in RESULT_ROOTS])
    d = df[df["n_points"] == N].copy()
    d["ttag"] = d["tag"].fillna("")
    src = d[(d.ttag == "") & (d.bits >= 32) & d.method.isin(METHODS)].set_index("run")
    ptq = d[(d.ttag == "") & (d.bits == 4) & (d.scheme == "per_channel")].set_index("run")
    q = d[(d.ttag == "qat4pc") & (d.bits == 4) & (d.scheme == "per_channel")].copy()
    qfp = d[(d.ttag == "qat4pc") & (d.bits >= 32)].copy()
    q.index = q.run.str.replace("_qat4pc", "", regex=False)
    qfp.index = qfp.run.str.replace("_qat4pc", "", regex=False)
    t = pd.DataFrame({"method": src.method, "shape": src["shape"], "fp_xfl": src.xfl,
                      "fp_cd": src.cd_l1, "fp_eik": src["eik_band0.01_mean"], "fp_dist": src["dist_band0.01_mean"],
                      "ptq_cd": ptq.cd_l1, "ptq_eik": ptq["eik_band0.01_mean"], "ptq_dist": ptq["dist_band0.01_mean"],
                      "qat_cd": q.cd_l1, "qat_eik": q["eik_band0.01_mean"], "qat_dist": q["dist_band0.01_mean"],
                      "qatfp_cd": qfp.cd_l1, "floor": src.floor_cd_l1})
    t = t[t["shape"].isin(SHAPE_NAME)]
    t["ptq_rel"] = t.ptq_cd / t.fp_cd
    t["qat_rel"] = t.qat_cd / t.fp_cd
    t["passing"] = t.fp_xfl <= CUTOFF
    p = t[t.passing & t.qat_cd.notna()].copy()
    for c in ("ptq_rel", "qat_rel", "ptq_eik", "qat_eik"):
        p[f"pct_{c}"] = p.groupby("method")[c].rank(pct=True, method="average")
        # percentile rank on [0, 1] with the median at 0.5: (rank - 0.5) / n
        n = p.groupby("method")[c].transform("count")
        p[f"pct_{c}"] = (p[f"pct_{c}"] * n - 0.5) / n
    p["score"] = sum((p[f"pct_{c}"] - 0.5).abs() for c in ("ptq_rel", "qat_rel", "ptq_eik", "qat_eik"))
    return t, p


def select(t, p):
    shapes = [s for s in SHAPE_NAME if (t[t["shape"] == s].groupby("method").passing.first().reindex(METHODS)
                                        .fillna(False).all())]
    slices = {m: p[p.method == m].sort_values("score").iloc[0]["shape"] for m in METHODS}
    return shapes, slices


# ---------------------------------------------------------------- models
def run_dir(method, shape, tag=""):
    return CKPT_ROOT / method / f"{shape}_{N}{'_' + tag if tag else ''}"


def build_models(method, shape, device):
    """{fp, ptq, qat} models, quantized as in scripts/evaluate.py."""
    src, qrun = run_dir(method, shape), run_dir(method, shape, "qat4pc")
    _, base = load_run(src, device)
    fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
    qckpt, qbase = load_run(qrun, device)
    assert qckpt.get("qat") and not qckpt["qat"].get("control"), qrun
    qbits, qscheme = qckpt["qat"]["bits"], qckpt["qat"]["scheme"]
    assert (qbits, qscheme) == (4, "per_channel"), (qbits, qscheme)
    latent = {k: v.detach().clone() for k, v in qbase.net.state_dict().items()}
    models = {"fp": base.eval()}
    m = copy.deepcopy(base)
    m.net.load_state_dict(quantize_state_dict(fp_sd, 4, "per_channel")[0])
    models["ptq"] = m.eval()
    m = copy.deepcopy(qbase)
    m.net.load_state_dict(quantize_state_dict(latent, qbits, qscheme)[0])
    models["qat"] = m.eval()
    return models, {"fp": src, "ptq": src, "qat": qrun}


def stored_row(run, bits, scheme):
    rows = [json.loads(x) for x in (run / "results.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["bits"] == bits and r["scheme"] == scheme]
    return rows[-1]


STORED = {"fp": (32, "none"), "ptq": (4, "per_channel"), "qat": (4, "per_channel")}


# ---------------------------------------------------------------- rendering
def rasterize(mesh, R, center, half, res=IMG_RES):
    """Orthographic z-buffer rasterization. Returns (mask, camera-space normal map facing the viewer)."""
    V = (np.asarray(mesh.vertices, np.float64) - center) @ R.T
    Nv = np.asarray(mesh.vertex_normals, np.float64) @ R.T
    F = np.asarray(mesh.faces, np.int64)
    px = (V[:, 0] + half) / (2 * half) * res
    py = (half - V[:, 1]) / (2 * half) * res
    P = torch.from_numpy(np.stack([px, py], 1))
    Z = torch.from_numpy(V[:, 2])
    Ft = torch.from_numpy(F)
    a, b, c = P[Ft[:, 0]], P[Ft[:, 1]], P[Ft[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    keep = area.abs() > 1e-12
    Ft, a, b, c, area = Ft[keep], a[keep], b[keep], c[keep], area[keep]
    tri = torch.stack([a, b, c], 1)
    lo = torch.ceil(tri.min(1).values - 0.5).long()
    hi = torch.floor(tri.max(1).values - 0.5).long()
    ok = (hi >= lo).all(1) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < res) & (lo[:, 1] < res)
    Ft, a, b, c, area, lo, hi = Ft[ok], a[ok], b[ok], c[ok], area[ok], lo[ok], hi[ok]
    K = int((hi - lo).max()) + 1 if len(lo) else 0
    zbuf = torch.full((res * res,), -np.inf, dtype=torch.float64)
    cand = []
    for dx in range(K):
        for dy in range(K):
            ix, iy = lo[:, 0] + dx, lo[:, 1] + dy
            sel = (ix <= hi[:, 0]) & (iy <= hi[:, 1]) & (ix >= 0) & (iy >= 0) & (ix < res) & (iy < res)
            if not sel.any():
                continue
            fi = torch.nonzero(sel).squeeze(1)
            qx, qy = ix[fi].double() + 0.5, iy[fi].double() + 0.5
            A, B, C = a[fi], b[fi], c[fi]
            w0 = ((B[:, 0] - qx) * (C[:, 1] - qy) - (B[:, 1] - qy) * (C[:, 0] - qx)) / area[fi]
            w1 = ((C[:, 0] - qx) * (A[:, 1] - qy) - (C[:, 1] - qy) * (A[:, 0] - qx)) / area[fi]
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue
            fi, w = fi[inside], torch.stack([w0, w1, w2], 1)[inside]
            pix = iy[fi] * res + ix[fi]
            f = Ft[fi]
            z = (w * Z[f]).sum(1)
            zbuf.scatter_reduce_(0, pix, z, reduce="amax")
            cand.append((pix, z, f, w))
    nmap = np.zeros((res * res, 3))
    mask = torch.isfinite(zbuf)
    Nt = torch.from_numpy(Nv)
    for pix, z, f, w in cand:
        win = z >= zbuf[pix]
        n = (w[win, :, None] * Nt[f[win]]).sum(1)
        nmap[pix[win].numpy()] = n.numpy()
    nmap = nmap.reshape(res, res, 3)
    nrm = np.linalg.norm(nmap, axis=-1, keepdims=True)
    nmap = np.where(nrm > 0, nmap / np.maximum(nrm, 1e-12), 0)
    nmap *= np.where(nmap[..., 2:3] < 0, -1.0, 1.0)  # face the viewer: outward on a closed surface seen from outside
    return mask.numpy().reshape(res, res), nmap


def shade(mask, nmap):
    s = 0.18 + 0.72 * np.clip(nmap @ LIGHT, 0, 1) + 0.10 * nmap[..., 2]
    img = np.ones(mask.shape + (3,))
    clay = np.array([0.93, 0.91, 0.87])
    img[mask] = np.clip(s[mask, None] * clay, 0, 1)
    return img


def normal_rgb(mask, nmap):
    img = np.ones(mask.shape + (3,))
    img[mask] = (nmap[mask] * np.array([1, 1, 1]) + 1) / 2
    return img


def angle_err(m0, n0, m1, n1):
    both = m0 & m1
    ang = np.full(m0.shape, np.nan)
    ang[both] = np.degrees(np.arccos(np.clip((n0[both] * n1[both]).sum(-1), -1, 1)))
    return ang, m0 ^ m1


def camera(shape, gt_mesh, margin=0.04):
    R = _rot(*VIEW[shape])
    p = np.asarray(gt_mesh.vertices) @ R.T
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    c2 = (lo + hi) / 2
    half = (hi - lo).max() / 2 * (1 + margin)
    center = np.linalg.solve(R, np.array([c2[0], c2[1], 0.0]))  # view-plane centre back in world coordinates
    return R, center, half


# ---------------------------------------------------------------- compute
def compute_surfaces(shapes, device, verify_log):
    out = {}
    for shape in shapes:
        gshape = get_shape(shape, str(ROOT / "data" / "processed"))
        gt_mesh = gshape.mesh()
        gt_pts, gt_nrm = gshape.ground_truth()
        R, center, half = camera(shape, gt_mesh)
        for method in METHODS:
            path = CACHE / f"render_{method}_{shape}.npz"
            if path.exists():
                out[(method, shape)] = dict(np.load(path))
                continue
            models, runs = None, None
            rec = {}
            for key, _ in CONFIGS:
                mpath = CACHE / f"mesh_{method}_{shape}_{key}.ply"
                if not mpath.exists():
                    if models is None:
                        models, runs = build_models(method, shape, device)
                    mesh, _ = extract_mesh(models[key], res=DEFAULT_RES, device=device)
                    (mesh if mesh is not None else trimesh.Trimesh()).export(mpath)
                mesh = trimesh.load(mpath, process=False)
                vkey = f"{method}/{shape}/{key}"
                if vkey not in verify_log:
                    if runs is None:
                        runs = {"fp": run_dir(method, shape), "ptq": run_dir(method, shape),
                                "qat": run_dir(method, shape, "qat4pc")}
                    st = stored_row(runs[key], *STORED[key])
                    surf = surface_metrics(mesh if len(mesh.faces) else None, gt_pts, gt_nrm, n_recon=N_RECON_SAMPLES)
                    verify_log[vkey] = {"cd_l1": surf["cd_l1"], "stored_cd_l1": st["cd_l1"],
                                        "nc": surf["normal_consistency"], "stored_nc": st["normal_consistency"]}
                    print(f"verify {vkey}: cd_l1 {surf['cd_l1']:.4e} (stored {st['cd_l1']:.4e}) "
                          f"nc {surf['normal_consistency']:.4f} (stored {st['normal_consistency']:.4f})", flush=True)
                    (CACHE / "verify.json").write_text(json.dumps(verify_log, indent=1))
                mask, nmap = rasterize(mesh, R, center, half)
                rec[f"{key}_mask"], rec[f"{key}_n"] = mask, nmap.astype(np.float32)
            np.savez_compressed(path, **rec)
            out[(method, shape)] = rec
            print("rendered", method, shape, flush=True)
    return out


IN_PLANE = {"z": (0, 1), "x": (2, 1), "y": (0, 2)}  # world axes of the slice's horizontal and vertical directions


def slice_window(gt_mesh, axis, margin=0.12):
    """Square window around the shape's extent in the slice plane, inside [-SLICE_LIM, SLICE_LIM]^2."""
    lo, hi = gt_mesh.bounds
    iu, iv = IN_PLANE[axis]
    c = np.array([(lo[iu] + hi[iu]) / 2, (lo[iv] + hi[iv]) / 2])
    half = min(max(hi[iu] - lo[iu], hi[iv] - lo[iv]) / 2 + margin, SLICE_LIM)
    c = np.clip(c, -SLICE_LIM + half, SLICE_LIM - half)
    return c, half


def plane_points(axis, offset, res=SLICE_RES, center=(0.0, 0.0), half=SLICE_LIM):
    U, V = np.meshgrid(np.linspace(center[0] - half, center[0] + half, res),
                       np.linspace(center[1] - half, center[1] + half, res), indexing="xy")
    W = np.full_like(U, offset)
    cols = {"z": (U, V, W), "x": (W, V, U), "y": (U, W, V)}[axis]
    return np.stack(cols, -1).reshape(-1, 3).astype(np.float32), U, V


def compute_slices(slices, device, verify_log):
    out = {}
    for method, shape in slices.items():
        path = CACHE / f"slice2_{method}_{shape}.npz"
        if path.exists():
            out[method] = dict(np.load(path))
            continue
        gshape = get_shape(shape, str(ROOT / "data" / "processed"))
        gt_mesh = gshape.mesh()
        axis, offset = PLANE[shape]
        center, half = slice_window(gt_mesh, axis)
        pts, U, V = plane_points(axis, offset, center=center, half=half)
        d = mesh_distance(gt_mesh, pts).reshape(SLICE_RES, SLICE_RES)
        import igl
        sd, _, _, _ = igl.signed_distance(pts.astype(np.float64), np.asarray(gt_mesh.vertices, np.float64),
                                          np.asarray(gt_mesh.faces, np.int64),
                                          sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)
        models, runs = build_models(method, shape, device)
        rec = {"d": d, "sd": sd.reshape(SLICE_RES, SLICE_RES), "U": U, "V": V, "center": center, "half": half}
        sign = 1.0
        gt_pts, _ = gshape.ground_truth()
        for key, _ in CONFIGS:
            f, g = field_gradient(models[key], torch.from_numpy(pts).to(device))
            f = f.numpy().reshape(SLICE_RES, SLICE_RES)
            if key == "fp":  # orient so that outside is positive, as in scripts/field_slice.py
                sign = 1.0 if np.median(f[[0, 0, -1, -1], [0, -1, 0, -1]]) >= 0 else -1.0
            rec[f"{key}_f"] = sign * f
            rec[f"{key}_eik"] = np.abs(g.norm(dim=-1).numpy() - 1).reshape(SLICE_RES, SLICE_RES)
            vkey = f"slice {method}/{shape}/{key}"
            if vkey not in verify_log:
                st = stored_row(runs[key], *STORED[key])
                fm = field_metrics(models[key], gt_pts, gt_mesh, device=device)
                verify_log[vkey] = {k: fm[k] for k in ("eik_band0.01_mean", "dist_band0.01_mean")}
                verify_log[vkey].update({"stored_" + k: st[k] for k in ("eik_band0.01_mean", "dist_band0.01_mean")})
                print(f"verify {vkey}: eik_band0.01 {fm['eik_band0.01_mean']:.4f} "
                      f"(stored {st['eik_band0.01_mean']:.4f}) dist_band0.01 {fm['dist_band0.01_mean']:.4e} "
                      f"(stored {st['dist_band0.01_mean']:.4e})", flush=True)
                (CACHE / "verify.json").write_text(json.dumps(verify_log, indent=1))
        np.savez_compressed(path, **rec)
        out[method] = rec
        print("sliced", method, shape, flush=True)
    return out


def extraction_floor(device, verify_log, method="steik", shape="armadillo"):
    """Median normal angle between two extractions of the same full-precision field, the second on a marching-cubes
    grid shifted by half a cell. This is the angle that extraction alone produces (logged in verify.json)."""
    if "extraction_floor" in verify_log:
        return verify_log["extraction_floor"]
    models, _ = build_models(method, shape, device)
    h = 1.0 / (DEFAULT_RES - 1)  # half a cell of the [-1, 1]^3 grid
    shift = torch.full((3,), h, device=device)

    class Shifted(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x + shift)

    gt_mesh = get_shape(shape, str(ROOT / "data" / "processed")).mesh()
    R, center, half = camera(shape, gt_mesh)
    m0 = trimesh.load(CACHE / f"mesh_{method}_{shape}_fp.ply", process=False)
    m1, _ = extract_mesh(Shifted(models["fp"]), res=DEFAULT_RES, device=device)
    m1.vertices = m1.vertices + h
    a0, n0 = rasterize(m0, R, center, half)
    a1, n1 = rasterize(m1, R, center, half)
    ang, _ = angle_err(a0, n0, a1, n1)
    verify_log["extraction_floor"] = {"model": f"{method}/{shape}", "median_deg": float(np.nanmedian(ang)),
                                      "mean_deg": float(np.nanmean(ang))}
    (CACHE / "verify.json").write_text(json.dumps(verify_log, indent=1))
    print("extraction floor", verify_log["extraction_floor"], flush=True)
    return verify_log["extraction_floor"]


# ---------------------------------------------------------------- figures
def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def note(ax, text):
    # below the panel, so the label never covers the mesh (2026-11-27, review 5)
    ax.text(0.5, -0.01, text, transform=ax.transAxes, fontsize=5.5, color=INK, ha="center", va="top",
            clip_on=False)


def fig_grid(shapes, renders, table, out, kind):
    """kind = "shaded": shaded surfaces with the Chamfer ratio to full precision.
    kind = "normals": the full-precision normal map and the per-pixel normal angle of PTQ and QAT to it."""
    nS, nM = len(shapes), len(METHODS)
    W = 6.5
    left, right, top = 0.22, 0.02, 0.40
    bottom = 0.50 if kind == "normals" else 0.13
    gapS, rowgap = 0.10, 0.12
    pw = (W - left - right - gapS * (nS - 1)) / (3 * nS)
    H = top + bottom + nM * pw + rowgap * (nM - 1)
    fig = plt.figure(figsize=(W, H))
    err_im = None
    for si, shape in enumerate(shapes):
        for mi, method in enumerate(METHODS):
            rec = renders[(method, shape)]
            row = table.loc[f"runs/{method}/{shape}_{N}"]
            y0 = H - top - (mi + 1) * pw - mi * rowgap
            for ci, (key, title) in enumerate(CONFIGS):
                x0 = left + si * (3 * pw + gapS) + ci * pw
                ax = fig.add_axes([x0 / W, y0 / H, pw / W, pw / H])
                clean(ax)
                m, n = rec[f"{key}_mask"], rec[f"{key}_n"]
                if kind == "shaded":
                    ax.imshow(shade(m, n), interpolation="lanczos")
                    if key != "fp":
                        note(ax, f"{row[f'{key}_rel']:.1f}$\\times$")
                elif key == "fp":
                    ax.imshow(normal_rgb(m, n), interpolation="lanczos")
                else:
                    ang, mis = angle_err(rec["fp_mask"], rec["fp_n"], m, n)
                    base = np.ones(m.shape + (3,))
                    base[mis] = MISMATCH
                    ax.imshow(base, interpolation="nearest")
                    err_im = ax.imshow(np.ma.masked_invalid(ang), cmap=ERR_CMAP, vmin=0, vmax=ERR_MAX,
                                       interpolation="nearest")
                    note(ax, f"{np.nanmedian(ang):.1f}°")
                if mi == 0:
                    label = title.replace(" 4-bit", "")
                    ax.set_title(label, fontsize=6.5, pad=2)
            if si == 0:
                fig.text((left - 0.04) / W, (y0 + pw / 2) / H, NAME[method], rotation=90, ha="right", va="center",
                         fontsize=6.5)
        xc = left + si * (3 * pw + gapS) + 1.5 * pw
        fig.text(xc / W, (H - 0.12) / H, SHAPE_NAME[shape], ha="center", va="center", fontsize=8)
    if kind == "normals":
        cax = fig.add_axes([(W / 2 - 1.5) / W, 0.27 / H, 2.6 / W, 0.07 / H])
        cb = fig.colorbar(err_im, cax=cax, orientation="horizontal", extend="max", ticks=[0, 5, 10, 15, 20, 25, 30])
        cb.set_label("angle to the full-precision normal (degrees)", fontsize=6.5, labelpad=1)
        cb.ax.tick_params(labelsize=6, length=2, pad=1)
        cb.outline.set_edgecolor(GRID)
        x = W / 2 + 1.28
        fig.patches.append(matplotlib.patches.Rectangle((x / W, 0.27 / H), 0.09 / W, 0.07 / H,
                                                        transform=fig.transFigure, fc=MISMATCH, ec="none"))
        fig.text((x + 0.13) / W, 0.305 / H, "one surface only", fontsize=6, va="center", ha="left", color=INK2)
    fig.savefig(out.with_suffix(".png"), dpi=600)
    fig.savefig(out.with_suffix(".pdf"), dpi=600)
    plt.close(fig)
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"), f"({W:.2f} x {H:.2f} in)")


def fig_slices(slices, data, table, out):
    nM = len(METHODS)
    W = 5.9  # narrower than the text width, so that the figure and its caption fit on one page
    left, right, top, bottom = 0.36, 0.02, 0.33, 0.40
    gap, rowgap = 0.12, 0.03
    pw = (W - left - right - gap) / 6
    H = top + bottom + nM * pw + (nM - 1) * rowgap
    fig = plt.figure(figsize=(W, H))
    for mi, method in enumerate(METHODS):
        rec = data[method]
        shape = slices[method]
        row = table.loc[f"runs/{method}/{shape}_{N}"]
        U, V = rec["U"], rec["V"]
        c, h = rec["center"], float(rec["half"])
        ext = (c[0] - h, c[0] + h, c[1] - h, c[1] + h)
        y0 = H - top - (mi + 1) * pw - mi * rowgap
        for gi, quantity in enumerate(("derr", "eik")):
            for ci, (key, title) in enumerate(CONFIGS):
                x0 = left + gi * (3 * pw + gap) + ci * pw
                ax = fig.add_axes([x0 / W, y0 / H, pw / W, pw / H])
                clean(ax)
                f = rec[f"{key}_f"]
                if quantity == "derr":
                    v = np.abs(np.abs(f) - rec["d"])
                    im_d = ax.imshow(np.clip(v, DERR_NORM.vmin, None), origin="lower", extent=ext, cmap=DERR_CMAP,
                                     norm=DERR_NORM, interpolation="bilinear")
                    ax.contour(U, V, f, levels=np.arange(-1.0, 1.001, 0.05), colors=INK2, linewidths=0.2,
                               alpha=0.65, negative_linestyles="solid")
                    note(ax, f"{row[f'{key}_dist']:.4f}")
                else:
                    v = rec[f"{key}_eik"]
                    im_e = ax.imshow(np.clip(v, EIK_NORM.vmin, None), origin="lower", extent=ext, cmap=EIK_CMAP,
                                     norm=EIK_NORM, interpolation="bilinear")
                    note(ax, f"{row[f'{key}_eik']:.3f}")
                for cc in find_contours(rec["sd"], 0.0):
                    ax.plot(np.interp(cc[:, 1], np.arange(SLICE_RES), U[0]),
                            np.interp(cc[:, 0], np.arange(SLICE_RES), V[:, 0]), color=TRUE, lw=0.8,
                            ls=(0, (2.2, 1.6)))
                ax.contour(U, V, f, levels=[0.0], colors=INK, linewidths=0.6)
                ax.set_xlim(ext[0], ext[1])
                ax.set_ylim(ext[2], ext[3])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(GRID)
                    sp.set_linewidth(0.6)
                if mi == 0:
                    ax.set_title(title.replace(" 4-bit", ""), fontsize=6.5, pad=2)
        fig.text((left - 0.04) / W, (y0 + pw / 2) / H, f"{NAME[method]}\n{SHAPE_NAME[shape]}", rotation=90,
                 ha="right", va="center", fontsize=6.5, linespacing=1.1)
    groups = (("Distance error $|\\,|f| - d\\,|$", im_d, [1e-3, 1e-2, 1e-1]),
              ("Eikonal residual $|\\,\\|\\nabla f\\| - 1|$", im_e, [1e-2, 1e-1, 1]))
    for gi, (label, im, ticks) in enumerate(groups):
        xg = left + gi * (3 * pw + gap)
        fig.text((xg + 1.5 * pw) / W, (H - 0.11) / H, label, ha="center", va="center", fontsize=7.5)
        cax = fig.add_axes([(xg + 0.35 * pw) / W, 0.20 / H, 2.3 * pw / W, 0.07 / H])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks, extend="both")
        cb.ax.tick_params(labelsize=6, length=2, pad=1)
        cb.outline.set_edgecolor(GRID)
    fig.savefig(out, dpi=400)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("wrote", out, f"({W:.2f} x {H:.2f} in)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "surfaces", "slices"])
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    style()
    pd.set_option("display.width", 220)
    t, p = result_table()
    shapes, slices = select(t, p)
    cols = ["fp_xfl", "ptq_rel", "qat_rel", "ptq_eik", "qat_eik", "pct_ptq_rel", "pct_qat_rel", "pct_ptq_eik",
            "pct_qat_eik", "score"]
    print("surface shapes:", shapes)
    print(p[p["shape"].isin(shapes)].sort_values(["shape", "method"])[["method", "shape"] + cols].round(3)
          .to_string())
    print("slice models:", slices)
    print(p[[(r.method, r["shape"]) in slices.items() for _, r in p.iterrows()]][["method", "shape"] + cols]
          .round(3).to_string())
    CACHE.mkdir(parents=True, exist_ok=True)
    sel = {"surface_shapes": shapes, "slice_models": slices}
    (CACHE / "selection.json").write_text(json.dumps(sel, indent=1))
    p.to_csv(CACHE / "selection_table.csv")
    if args.select_only:
        return
    device = pick_device(args.device)
    vpath = CACHE / "verify.json"
    verify_log = json.loads(vpath.read_text()) if vpath.exists() else {}
    if args.part in ("all", "surfaces"):
        renders = compute_surfaces(shapes, device, verify_log)
        extraction_floor(device, verify_log)
        fig_grid(shapes, renders, t, FIGS / "visual_surfaces", "shaded")
        fig_grid(shapes, renders, t, FIGS / "visual_normals", "normals")
    if args.part in ("all", "slices"):
        data = compute_slices(slices, device, verify_log)
        fig_slices(slices, data, t, FIGS / "visual_slices.pdf")


if __name__ == "__main__":
    main()
