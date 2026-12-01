"""Sphere-tracing test: does the field behave like a distance function along camera rays?

Sphere tracing steps along a ray by the field value, x <- x + f(x) d. It is exact for a true
SDF and conservative for any field that never overestimates the distance to its own zero set.
A field that overestimates can step through its own surface ("tunnelling").

For a fixed set of rays (cameras on a ring around the canonical frame), each field is traced
with plain sphere tracing: no relaxation, no backtracking, no secant refinement, so every
failure of the field shows. The result is compared with
  - the field's own first zero crossing along the ray, found by dense marching plus bisection
    (independent of the field's distance values: tests only whether the steps were safe), and
  - the ground-truth first hit of the ray with the GT mesh (libigl AABB ray casting).

Everything is in the canonical frame; rays are clipped to the marching-cubes box [-1, 1]^3.
"""
from __future__ import annotations

import math

import igl
import numpy as np
import torch

N_VIEWS = 4
RES = 96
RADIUS = 2.6
ELEVATION = 0.35  # radians above the equator
FOV_DEG = 45.0
BOX = 1.0
MAX_STEPS = 256
HIT_EPS = 1e-4
DEPTH_TOL = 0.01  # canonical units (shapes span 1.8; marching-cubes voxel 0.0078)
DENSE_K = 256
BISECT = 14


def camera_rays(n_views=N_VIEWS, res=RES, radius=RADIUS, elevation=ELEVATION, fov_deg=FOV_DEG):
    """Pinhole cameras evenly spaced in azimuth, looking at the origin. Returns (o, d), float64."""
    origins, dirs = [], []
    half = math.tan(math.radians(fov_deg) / 2)
    u = np.linspace(-half, half, res)
    uu, vv = np.meshgrid(u, -u, indexing="xy")
    for k in range(n_views):
        az = 2 * math.pi * k / n_views + 0.3
        c = radius * np.array([math.cos(elevation) * math.cos(az), math.sin(elevation),
                               math.cos(elevation) * math.sin(az)])
        fwd = -c / np.linalg.norm(c)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        d = fwd[None] + uu.reshape(-1, 1) * right[None] + vv.reshape(-1, 1) * up[None]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        origins.append(np.repeat(c[None], d.shape[0], 0))
        dirs.append(d)
    return np.concatenate(origins), np.concatenate(dirs)


def box_interval(o, d, b=BOX):
    """Entry and exit parameters of each ray with the box [-b, b]^3 (inf where it misses)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1, t2 = (-b - o) * inv, (b - o) * inv
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = tmax > np.maximum(tmin, 0)
    return np.where(hit, np.maximum(tmin, 0), np.inf), np.where(hit, tmax, np.inf), hit


def gt_first_hit(mesh, o, d):
    """Ray parameter of the first hit with the mesh, inf for none."""
    V = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    F = np.ascontiguousarray(mesh.faces, dtype=np.int64)
    tree = igl.AABB()
    tree.init(V, F)
    fid, t, _ = tree.intersect_ray_first(V, F, np.ascontiguousarray(o), np.ascontiguousarray(d))
    return np.where(fid >= 0, t, np.inf)


@torch.no_grad()
def _eval(field, x, device, batch=1 << 17):
    out = torch.empty(x.shape[0], dtype=torch.float32)
    for i in range(0, x.shape[0], batch):
        out[i:i + batch] = field(x[i:i + batch].to(device)).reshape(-1).float().cpu()
    return out


@torch.no_grad()
def sphere_trace(field, o, d, t0, t1, device, max_steps=MAX_STEPS, eps=HIT_EPS):
    """Plain sphere tracing. Returns (t_hit or inf, steps, converged)."""
    o, d = torch.from_numpy(o).float(), torch.from_numpy(d).float()
    t = torch.from_numpy(np.where(np.isfinite(t0), t0, 0)).float()
    tend = torch.from_numpy(np.where(np.isfinite(t1), t1, 0)).float()
    active = torch.from_numpy(np.isfinite(t0))
    t_hit = torch.full_like(t, float("inf"))
    steps = torch.zeros_like(t, dtype=torch.int32)
    for _ in range(max_steps):
        idx = active.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        f = _eval(field, o[idx] + t[idx, None] * d[idx], device)
        bad = ~torch.isfinite(f)
        hit = (f < eps) & ~bad
        t_hit[idx[hit]] = t[idx[hit]]
        steps[idx] += 1
        go = ~hit & ~bad
        t[idx[go]] += f[go]
        done = hit | bad | (t[idx] > tend[idx])
        active[idx[done]] = False
    converged = ~active
    return t_hit.numpy(), steps.numpy(), converged.numpy()


@torch.no_grad()
def first_crossing(field, o, d, t0, t1, device, k=DENSE_K, bisect=BISECT, chunk=4096):
    """First parameter where the field goes from positive to <= 0, by dense marching then bisection.
    t0 itself where the field is already <= 0 there; inf where there is no crossing."""
    n = o.shape[0]
    out = np.full(n, np.inf)
    rays = np.nonzero(np.isfinite(t0))[0]
    s = torch.linspace(0, 1, k)
    for i in range(0, rays.size, chunk):
        r = rays[i:i + chunk]
        oo, dd = torch.from_numpy(o[r]).float(), torch.from_numpy(d[r]).float()
        a, b = torch.from_numpy(t0[r]).float(), torch.from_numpy(t1[r]).float()
        ts = a[:, None] + (b - a)[:, None] * s[None]                       # (R, k)
        f = _eval(field, (oo[:, None] + ts[..., None] * dd[:, None]).reshape(-1, 3), device).reshape(len(r), k)
        neg = (f <= 0) & torch.isfinite(f)
        has = neg.any(1)
        j = torch.argmax(neg.int(), dim=1)                                 # first index with f <= 0
        res = torch.full((len(r),), float("inf"))
        at_start = has & (j == 0)
        res[at_start] = a[at_start]
        m = has & (j > 0)
        if m.any():
            lo = ts[m].gather(1, (j[m] - 1)[:, None]).squeeze(1)
            hi = ts[m].gather(1, j[m][:, None]).squeeze(1)
            om, dm = oo[m], dd[m]
            for _ in range(bisect):
                mid = 0.5 * (lo + hi)
                fm = _eval(field, om + mid[:, None] * dm, device)
                pos = fm > 0
                lo = torch.where(pos, mid, lo)
                hi = torch.where(pos, hi, mid)
            res[m] = hi
        out[r] = res.numpy()
    return out


def trace_metrics(field, o, d, t0, t1, t_gt, device, tol=DEPTH_TOL) -> dict:
    """st_*: sphere tracing against the field's own surface and against the GT surface."""
    in_box = np.isfinite(t0)
    t_st, steps, conv = sphere_trace(field, o, d, t0, t1, device)
    t_own = first_crossing(field, o, d, t0, t1, device)
    st_hit, own_hit, gt_hit = np.isfinite(t_st), np.isfinite(t_own), np.isfinite(t_gt)
    fin = lambda t: np.where(np.isfinite(t), t, 0.0)  # noqa: E731  (differences only used where both hit)

    def wrong(t_a, hit_a):
        both = hit_a & gt_hit
        return (hit_a != gt_hit) | (both & (np.abs(fin(t_a) - fin(t_gt)) > tol))

    own = own_hit & in_box
    # tunnelling: the field has a surface on this ray, but the tracer passed it or missed it.
    tunnel = own & (~st_hit | (fin(t_st) - fin(t_own) > tol))
    # stopped early: a hit well before the field's own crossing (or with no crossing at all).
    early = st_hit & in_box & (~own_hit | (fin(t_own) - fin(t_st) > tol))
    both = st_hit & gt_hit
    n = max(int(in_box.sum()), 1)
    return {
        "st_n_rays": int(in_box.sum()),
        "st_gt_hit_frac": float(gt_hit[in_box].mean()),
        "st_hit_frac": float(st_hit[in_box].mean()),
        "st_tunnel_frac": float(tunnel.sum() / max(int(own.sum()), 1)),
        "st_early_frac": float(early.sum() / n),
        "st_nonconv_frac": float((~conv & in_box).sum() / n),
        "st_steps_mean": float(steps[st_hit].mean()) if st_hit.any() else float("nan"),
        "st_wrong_frac": float(wrong(t_st, st_hit)[in_box].mean()),
        "own_wrong_frac": float(wrong(t_own, own_hit)[in_box].mean()),
        "st_depth_err_median": float(np.median(np.abs(t_st[both] - t_gt[both]))) if both.any() else float("nan"),
    }
