"""HeatSDF and NeatSDF (Weidemaier et al., Computer Graphics Forum 2026).

Ported from:
    HeatSDF  repos/HeatSDF   run_HeatSDF.py, configs/NeuralSDFs.yaml,
                             trainers/{HeatStep,SDFStep,helper}.py, models/siren_mlp.py
    NeatSDF  repos/Neat_SDF  run.py, train_NeatSDF.py, configs/NeuralSDFsfromPF3D.yaml,
                             trainers/{pfSDF_3D,helper,pf_loss_functionals}.py,
                             models/{QuadNet,resnet}.py
Both repos are MIT licensed.

Changes from upstream, none of which change the math:
- Device-agnostic (upstream hard-codes .cuda()).
- HeatSDF: upstream loads its sphere-init network from "configs/initialization
  network" (with a space) while the folder is "initialization_network", and
  writes logs under a hard-coded ~/HeatSDF. Both would crash. The init weights
  ship here as assets/heatsdf_sphere_init.pt.
- HeatSDF: the heat network's gradient direction is computed without
  create_graph. The loss never differentiates through it with respect to the
  trained network's parameters, so the result is identical.
- comp_weights is vectorized. Upstream loops in Python over every point; the
  result is the same.
- NeatSDF: dropped `assert torch.cuda.is_bf16_supported()` (bf16 is never
  used; autocast runs in float32) and torch.compile on the phase-field net.
  Dropped the intermediate mesh exports, which are only for visualization.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .base import CanonicalSDF, Method, Run, State, gradient, register, seed_everything

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# ----------------------------------------------------------------------------- shared helpers


def comp_weights(points: np.ndarray, epsilon: float, dim: int = 3) -> np.ndarray:
    """Locally adaptive density weights (trainers/helper.py::comp_weights), vectorized.

    Radius r starts at epsilon and doubles until every point's r-ball holds at
    least 12 points (itself included). Weight_j = 1 / (r^-dim * sum_i bump(|p_j - p_i| / r)),
    with bump(x) = exp(1 / (x^2 - 1)) for |x| < 1. Normalized to sum to 1.
    """
    tr = cKDTree(points)
    r = float(epsilon)
    while True:
        counts = tr.query_ball_point(points, r, return_length=True, workers=-1)
        if counts.min() >= 12:
            break
        r *= 2
    sdm = tr.sparse_distance_matrix(tr, r, output_type="coo_matrix")
    x = sdm.data / r
    keep = x < 1.0
    vals = np.exp(1.0 / (x[keep] ** 2 - 1.0))
    # The matrix includes each point's zero-distance self entry, as upstream's ball query does.
    s = np.bincount(sdm.row[keep], weights=vals, minlength=len(points))
    w = 1.0 / (s / r ** dim)
    return (w / w.sum()).astype(np.float32)


def eta(x, delta):
    """Smooth step: 1 for x <= -delta, 0 for x > delta, cubic in between."""
    s = x / delta
    v = 0.25 * (s + 2.0) * (s - 1.0) ** 2
    v = torch.where(x <= -delta, torch.ones_like(x), v)
    v = torch.where(x > delta, torch.zeros_like(x), v)
    return v.reshape(x.shape[0], 1)


class SineAct(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w

    def forward(self, x):
        return torch.sin(self.w * x)


def _sine_init(m, w0=30.0):
    if isinstance(m, nn.Linear):
        with torch.no_grad():
            n = m.weight.size(-1)
            m.weight.uniform_(-np.sqrt(6 / n) / w0, np.sqrt(6 / n) / w0)


def _first_layer_sine_init(m):
    if isinstance(m, nn.Linear):
        with torch.no_grad():
            m.weight.uniform_(-1 / m.weight.size(-1), 1 / m.weight.size(-1))


# ----------------------------------------------------------------------------- HeatSDF


class HeatSiren(nn.Module):
    """models/siren_mlp.py::Net (keys blocks.0 ... blocks.{n_blocks+1})."""

    def __init__(self, dim=3, hidden=256, n_blocks=4, out_dim=1):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(dim, hidden)] +
                                    [nn.Linear(hidden, hidden) for _ in range(n_blocks)] +
                                    [nn.Linear(hidden, out_dim)])
        self.act = SineAct(30.0)
        self.apply(_sine_init)
        self.blocks[0].apply(_first_layer_sine_init)

    def forward(self, x):
        for b in self.blocks[:-1]:
            x = self.act(b(x))
        return self.blocks[-1](x)


def heatsdf_normalization(points):
    """trainers/helper.py::load_pts: center on mean, scalar min/max to [-1, 1]."""
    cp = points.mean(axis=0)
    q = points - cp
    mn, mx = float(q.min()), float(q.max())
    offset = cp + (mn + mx) / 2.0
    return offset.astype(np.float32), 2.0 / (mx - mn)


def inside_outside_grid(points: torch.Tensor, grid_size=64, bound=1.2):
    """trainers/helper.py::inside_outside_SDF (3-D, dilate=True), device-agnostic."""
    device = points.device
    lo = torch.full((3,), -bound, device=device)
    step = (2 * bound) / (grid_size - 1)
    idx = torch.clamp(((points - lo) / step).long(), 0, grid_size - 1)
    grid = torch.zeros((grid_size,) * 3, dtype=torch.bool, device=device)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    dilate_count = max(1, int(np.ceil(0.1 / step)))
    kernel = torch.ones((1, 1, 3, 3, 3), device=device)
    kernel[0, 0, 1, 1, 1] = 0
    grid_copy = grid.clone()
    for i in range(dilate_count):
        g = grid[None, None].float()
        dil = F.conv3d(F.pad(g, (1, 1, 1, 1, 1, 1)), kernel) > 0
        grid = (dil | (g > 0))[0, 0]
        if i == 0:
            grid_copy = grid.clone()

    visited = torch.zeros_like(grid)
    outside = torch.zeros_like(grid)
    boundary = torch.zeros_like(grid)
    boundary[0], boundary[-1] = True, True
    boundary[:, 0], boundary[:, -1] = True, True
    boundary[:, :, 0], boundary[:, :, -1] = True, True
    nbrs = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], device=device)
    queue = ((~grid_copy) & boundary).nonzero()
    visited[tuple(queue.T)] = True
    outside[tuple(queue.T)] = True
    while queue.numel() > 0:
        nxt = []
        for off in nbrs:
            c = queue + off
            c = c[((c >= 0) & (c < grid_size)).all(dim=1)]
            sl = tuple(c.T)
            new = (~visited[sl]) & (~grid_copy[sl])
            visited[sl] = visited[sl] | new
            outside[sl] = outside[sl] | new
            nxt.append(c[new])
        queue = torch.cat(nxt, 0)
    outside = outside & ~grid_copy
    inside = ~grid_copy & ~outside

    def world(m):
        return m.nonzero().float() * step + lo + step / 2.0

    return world(inside), world(outside), world(grid)


def sample_boxes(mid, h, n):
    """trainers/helper.py::sample_points_from_box_midpoints."""
    i = torch.randint(0, mid.shape[0], (n,), device=mid.device)
    return mid[i] + (torch.rand(n, 3, device=mid.device) - 0.5) * h


@register
class HeatSDF(Method):
    name = "heatsdf"
    eikonal_role = "no Eikonal term: heat-flow step, then SDF fit to the heat gradient directions"

    def default_config(self):
        return {
            "hidden": 256, "n_blocks": 4,
            "domain_bound": 1.2, "bs": 5000, "epsilon": 0.001, "tau": 0.005, "delta": 0.005,
            "lamda": (100.0, 1.0, 1.0), "box_count": 64, "boundary_samples": 500,
            "lr": 1e-5, "grad_clip": 2.0, "plateau_patience": 2,
            "heat_epochs": 50, "heat_steps_per_epoch": 500,
            "sdf_epochs": 50, "sdf_steps_per_epoch": 1000,
            "seed": 100,
        }

    def smoke_overrides(self):
        return {"heat_epochs": 4, "heat_steps_per_epoch": 25, "sdf_epochs": 4, "sdf_steps_per_epoch": 25,
                "bs": 1000}

    def extend_last_stage(self, cfg, frac):
        # The SDF stage has constant loss weights; the heat stage is finished and not rerun.
        return {"sdf_epochs": cfg["sdf_epochs"] + math.ceil(frac * cfg["sdf_epochs"])}

    def build(self, cfg):
        return CanonicalSDF(HeatSiren(3, cfg["hidden"], cfg["n_blocks"]))

    # -- heat step: min  mean(u^2) + tau mean(|grad u|^2) - 2 sum_i w_i u(p_i) --
    @staticmethod
    def _domain_samples(cfg, n, device):
        b = cfg["domain_bound"]
        return (torch.rand(n, 3, device=device) * 2 * b - b).requires_grad_(True)

    def _heat_loss(self, net, cfg, pts, w, device, xyz=None):
        if xyz is None:
            xyz = self._domain_samples(cfg, cfg["bs"], device)
        u = net(xyz)
        g = gradient(u, xyz)
        prod = (w.view(-1, 1) * net(pts).view(-1, 1)).sum()
        return (u ** 2).mean() + cfg["tau"] * (g.norm(dim=-1) ** 2).mean() - 2 * prod

    def _sdf_loss(self, net, heat_net, cfg, pts, inner, outer, device, val=False,
                  xyz=None, inner_s=None, outer_s=None):
        b = cfg["domain_bound"]
        bs = cfg["bs"] * (10 if val else 1)
        nb = cfg["boundary_samples"] * (10 if val else 1)
        box_w = 2 * b / (cfg["box_count"] - 1)
        if xyz is None:
            xyz = self._domain_samples(cfg, bs, device)
        if inner_s is None:
            inner_s = sample_boxes(inner, box_w, nb)
            outer_s = sample_boxes(outer, box_w, nb)
        u = net(xyz)
        u_zero = net(pts)
        grad_u = gradient(u, xyz)
        with torch.enable_grad():
            xn = xyz.detach().requires_grad_(True)
            gn = gradient(heat_net(xn), xn, create_graph=False)
        n = gn / gn.norm(dim=-1, keepdim=True)
        weight = eta(u, cfg["delta"])
        align = (weight * ((grad_u - n).norm(dim=-1) ** 2).view(-1, 1)
                 + (1 - weight) * ((grad_u + n).norm(dim=-1) ** 2).view(-1, 1))
        bd = eta(net(inner_s), 0.0005).mean() + eta(-net(outer_s), 0.0005).mean()
        l0, l1, l2 = cfg["lamda"]
        surf = (u_zero ** 2).mean()
        loss = l0 * surf + l1 * align.mean() + l2 * bd
        return loss, surf, align.mean(), bd

    def train(self, points, normals, cfg, device, run: Run):
        seed_everything(cfg["seed"])
        offset, scale = heatsdf_normalization(points)
        pts_np = ((points - offset) * scale).astype(np.float32)
        pts = torch.from_numpy(pts_np).to(device)

        # ---------------- stage 1: heat ----------------
        heat_net = HeatSiren(3, cfg["hidden"], cfg["n_blocks"]).to(device)
        w = torch.from_numpy(comp_weights(pts_np, cfg["epsilon"])).to(device)
        opt = torch.optim.Adam(heat_net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=cfg["plateau_patience"])
        objs = dict(net=heat_net, opt=opt, sch=sch)
        E, S = cfg["heat_epochs"], cfg["heat_steps_per_epoch"]
        total = E * S
        done = run.resume("heat", **objs)
        for step in range(done + 1, total + 1):
            loss = self._heat_loss(heat_net, cfg, pts, w, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(heat_net.parameters(), max_norm=cfg["grad_clip"])
            opt.step()
            if run.is_log_step(step, total):
                run.log(step, total, stage="heat", loss=loss.item(), lr=opt.param_groups[0]["lr"])
            if step % S == 0:  # end of epoch: validation loss drives the plateau scheduler
                sch.step(self._heat_loss(heat_net, cfg, pts, w, device).item())
            run.maybe_save("heat", step, **objs)
        run.finish_stage("heat", total, **objs)
        heat_net.eval()
        for p in heat_net.parameters():
            p.requires_grad_(False)

        # ---------------- stage 2: SDF ----------------
        model = self.build(cfg).to(device)
        model.net.load_state_dict(torch.load(ASSETS / "heatsdf_sphere_init.pt", map_location=device))
        model.set_frame(offset, scale)
        net = model.net
        inner, outer, _ = inside_outside_grid(pts, cfg["box_count"], cfg["domain_bound"])
        if inner.shape[0] < 50 or outer.shape[0] == 0:
            # Upstream crashes here too (randint on an empty set). Fail with an explanation instead.
            raise ValueError(
                f"HeatSDF found {inner.shape[0]} interior grid cells: the {points.shape[0]}-point cloud is too "
                f"sparse for the {cfg['box_count']}^3 occupancy grid, so the outside flood fill leaks inside. "
                "Use a denser cloud (10k+ points works for all prepared shapes).")
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=cfg["plateau_patience"])
        objs = dict(model=model, opt=opt, sch=sch)
        E, S = cfg["sdf_epochs"], cfg["sdf_steps_per_epoch"]
        total = E * S
        done = run.resume("sdf", **objs)
        for step in range(done + 1, total + 1):
            if step == 1:  # upstream returns before any update at epoch 0, step 1
                continue
            loss, surf, align, bd = self._sdf_loss(net, heat_net, cfg, pts, inner, outer, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=cfg["grad_clip"])
            opt.step()
            if run.is_log_step(step, total):
                run.log(step, total, stage="sdf", loss=loss.item(), surface=surf.item(),
                        normal_alignment=align.item(), boundary=bd.item(), lr=opt.param_groups[0]["lr"])
            if step % S == 0:
                sch.step(self._sdf_loss(net, heat_net, cfg, pts, inner, outer, device, val=True)[0].item())
            run.maybe_save("sdf", step, **objs)
        run.finish_stage("sdf", total, **objs)
        return model


# ----------------------------------------------------------------------------- NeatSDF


class NeatQuadNet(nn.Module):
    """models/QuadNet.py::Net: SIREN (sine 25) plus a quadratic head x^T A(x) x."""

    def __init__(self, dim=3, hidden=256, n_blocks=8):
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList([nn.Linear(dim, hidden)] +
                                    [nn.Linear(hidden, hidden) for _ in range(n_blocks)] +
                                    [nn.Linear(hidden, 1)])
        self.act = SineAct(25.0)
        self.quad_head = nn.Sequential(nn.Linear(hidden, hidden), SineAct(15.0), nn.Linear(hidden, dim * dim))
        self.apply(_sine_init)
        self.blocks[0].apply(_first_layer_sine_init)
        self.quad_head.apply(_sine_init)

    def forward(self, x):
        h = x
        for b in self.blocks[:-1]:
            h = self.act(b(h))
        A = self.quad_head(h).view(*h.shape[:-1], self.dim, self.dim)
        quad = torch.einsum("...i,...ij,...j->...", x, A, x).unsqueeze(-1)
        return self.blocks[-1](h) + quad


class _ResBlock(nn.Module):
    def __init__(self, width, w0, alpha):
        super().__init__()
        self.act = SineAct(w0)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.alpha = alpha
        b = (6 / width) ** 0.5 / w0
        for fc in (self.fc1, self.fc2):
            nn.init.uniform_(fc.weight, -b, b)
            nn.init.zeros_(fc.bias)

    def forward(self, x):
        return x + self.alpha * self.fc2(self.act(self.fc1(self.act(x))))


class NeatPhaseField(nn.Module):
    """models/resnet.py::Net for 3-D: sine(5) residual net, sigmoid(x / 10) output."""

    def __init__(self, dim=3, hidden=128, n_blocks=6):
        super().__init__()
        self.input_layer = nn.Linear(dim, hidden)
        nn.init.uniform_(self.input_layer.weight, -1 / dim, 1 / dim)
        nn.init.zeros_(self.input_layer.bias)
        self.res_blocks = nn.Sequential(*[_ResBlock(hidden, 5.0, 0.5) for _ in range(n_blocks)])
        self.output_layer = nn.Linear(hidden, 1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.constant_(self.output_layer.bias, 1.0 + float(torch.empty(1).uniform_(-0.01, 0.01)))

    def forward(self, x):
        return torch.sigmoid(self.output_layer(self.res_blocks(self.input_layer(x))) / 10)


def initial_grid(bound_len=2.4, res=16, device="cpu"):
    """trainers/helper.py::create_initial_grid for a cube of side bound_len."""
    h = bound_len / res
    ax = torch.linspace(-bound_len / 2 + h / 2, bound_len / 2 - h / 2, res, device=device)
    xx, yy, zz = torch.meshgrid(ax, ax, ax, indexing="ij")
    return torch.stack([xx.ravel(), yy.ravel(), zz.ravel()], 1)


def adaptive_refinement_3d(mid, lvl, functions, thresholds, max_level=3, n_probe=15):
    """trainers/helper.py::adaptive_refinement_3D."""
    device = mid.device
    N = mid.shape[0]
    cur = lvl.view(-1)
    m0 = cur == 0
    if m0.sum() >= 2:
        p0 = mid[m0]
        diffs = (p0[:2] - p0[1:3]).abs()
        h_base = diffs[diffs > 1e-8].min().item()
    else:
        mn = cur.min().item()
        pm = mid[cur == mn]
        if pm.shape[0] >= 2:
            d = torch.cdist(pm[:100], pm[:100])
            h_base = d[d > 1e-8].min().item() * (2 ** mn)
        else:
            h_base = 1.0
    half = h_base / (2.0 ** (cur.float() + 1))
    rnd = (torch.rand(N, n_probe - 1, 3, device=device) - 0.5) * half[:, None, None]
    probes = torch.cat([mid[:, None], mid[:, None] + rnd], 1).reshape(-1, 3)
    refine = torch.zeros(N, dtype=torch.bool, device=device)
    with torch.no_grad():
        for f, t in zip(functions, thresholds):
            refine |= f(probes).view(N, n_probe).min(dim=1).values < t
    refine &= cur < max_level
    if refine.sum() == 0:
        return mid, lvl
    offs = torch.tensor([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)],
                        dtype=torch.float32, device=device)
    parents, plev = mid[refine], lvl[refine]
    scale = h_base / (2.0 ** (plev.view(-1) + 2))
    children = (parents[:, None] + offs[None] * scale.view(-1, 1, 1)).reshape(-1, 3)
    clev = (plev + 1).repeat(1, 8).reshape(-1, 1)
    return torch.cat([mid[~refine], children]), torch.cat([lvl[~refine], clev])


class _NeatSampler:
    """pfSDF_3D.Trainer.precompute_sampling_constants / sample_and_reweight_fast_cached."""

    def __init__(self, mid, lvl, bs, h, device):
        B = mid.shape[0]
        ppc = (bs + B - 1) // B
        total = ppc * B
        self.cell_idx = torch.arange(B, device=device).repeat_interleave(ppc)
        scales = h / torch.pow(2.0, lvl[self.cell_idx].float())
        vol = scales ** 3
        self.weights = (vol / vol.sum() * float(total)).view(-1)
        self.scales = scales
        self.mid = mid[self.cell_idx]
        self.ppc, self.group = ppc, total // ppc

    def sample(self, device):
        # Upstream repeats each random offset `group` times consecutively, so offsets are
        # shared across cells in a fixed pattern. Kept as is.
        rnd = (torch.rand(self.ppc, 3, device=device) - 0.5).repeat_interleave(self.group, dim=0)
        return self.mid + rnd * self.scales, self.weights


@register
class NeatSDF(Method):
    name = "neatsdf"
    REFINE_SDF = {2, 6, 7, 10, 15, 20, 25}  # epochs whose end triggers grid refinement
    REFINE_PF = {6, 7, 10, 15, 20, 25}      # ... that also use the phase field
    eikonal_role = "Eikonal penalty (weight 0.05-0.2 x vol / eps, eps = 1e-4) + medial-axis phase field + bending energy"

    def default_config(self):
        return {
            "hidden": 256, "n_blocks": 8, "pf_hidden": 128, "pf_blocks": 6,
            "eps": 1e-4, "bs": 20000, "surface_batch": 5000, "weight_eps": 0.001,
            "grid_len": 2.4, "init_grid_res": 16,
            "epochs": 30, "steps_per_epoch": 500,
            "lr_sdf": 5e-5, "lr_pf": 5e-4, "seed": 100,
        }

    def smoke_overrides(self):
        # Keep 30 epochs so every phase (pf frozen / joint / SDF finetune) and every grid refinement runs.
        return {"steps_per_epoch": 4, "bs": 2000, "surface_batch": 500}

    def extend_last_stage(self, cfg, frac):
        # From epoch 28 on every loss weight is constant, no grid refinement happens after
        # epoch 25 and the phase field is frozen from epoch 20, so extra epochs repeat the
        # final phase exactly.
        return {"epochs": cfg["epochs"] + math.ceil(frac * cfg["epochs"])}

    def build(self, cfg):
        return CanonicalSDF(NeatQuadNet(3, cfg["hidden"], cfg["n_blocks"]))

    def train(self, points, normals, cfg, device, run: Run):
        seed_everything(cfg["seed"])
        in_scale = 1.0 / 0.9  # canonical [-0.9, 0.9] -> the repo's expected [-1, 1]
        pts_np = (points * in_scale).astype(np.float32)
        pts_all = torch.from_numpy(pts_np).to(device)
        N = pts_all.shape[0]
        SB = cfg["surface_batch"]
        w_all = torch.from_numpy(comp_weights(pts_np, cfg["weight_eps"])).to(device) * (N / SB)

        model = self.build(cfg).to(device)
        model.set_frame((0.0, 0.0, 0.0), in_scale)
        sdf_net = model.net
        pf_net = NeatPhaseField(3, cfg["pf_hidden"], cfg["pf_blocks"]).to(device)
        opt_sdf = torch.optim.Adam(sdf_net.parameters(), lr=cfg["lr_sdf"], betas=(0.9, 0.98), eps=1e-6)
        opt_pf = torch.optim.Adam(pf_net.parameters(), lr=cfg["lr_pf"], betas=(0.9, 0.999))
        sch_sdf = torch.optim.lr_scheduler.StepLR(opt_sdf, step_size=20, gamma=0.1)
        sch_pf = torch.optim.lr_scheduler.StepLR(opt_pf, step_size=10, gamma=0.5)

        L, R = cfg["grid_len"], cfg["init_grid_res"]
        h = L / R
        mid0 = initial_grid(L, R, device)
        lvl0 = torch.zeros(mid0.shape[0], 1, device=device)
        st = State(mid=mid0, lvl=lvl0)
        objs = dict(model=model, pf=pf_net, opt_sdf=opt_sdf, opt_pf=opt_pf, sch_sdf=sch_sdf, sch_pf=sch_pf, st=st)
        E, S = cfg["epochs"], cfg["steps_per_epoch"]
        total = E * S
        done = run.resume("main", **objs)
        st.mid, st.lvl = st.mid.to(device), st.lvl.to(device)
        sampler = _NeatSampler(st.mid, st.lvl, cfg["bs"], h, device)

        M = max(1, (SB * S) // N)
        pad = SB * S - M * N
        eps = cfg["eps"]
        vol = L ** 3  # _rect_volume(grid_max_3d)
        start_epoch = done // S
        for epoch in range(start_epoch, E):
            train_pf = 5 <= epoch < 20
            for p in pf_net.parameters():  # upstream: frozen before epoch 5 and from epoch 20 on
                p.requires_grad_(train_pf)
            pf_net.train(train_pf)
            base = torch.arange(N, device=device).repeat(M)
            if pad > 0:
                base = torch.cat([base, torch.randint(0, N, (pad,), device=device)])
            order = base[torch.randperm(base.shape[0], device=device)]
            first = done - epoch * S if epoch == start_epoch else 0
            for b in range(first, S):
                step = epoch * S + b + 1
                ib = order[b * SB:(b + 1) * SB]
                terms = self._step(cfg, epoch, sdf_net, pf_net, sampler, pts_all[ib], w_all[ib],
                                   eps, vol, device, opt_sdf, opt_pf, train_pf)
                if b == S - 1:
                    # End of epoch, done before the checkpoint below so a resume never skips it:
                    # adaptive grid refinement (always from the initial grid), then schedulers.
                    if epoch in self.REFINE_SDF:
                        if epoch in self.REFINE_PF:
                            fns, th = [lambda x: sdf_net(x).abs(), pf_net], [0.1, 0.75]
                        else:
                            fns, th = [lambda x: sdf_net(x).abs()], [0.2]
                        st.mid, st.lvl = adaptive_refinement_3d(mid0, lvl0, fns, th)
                        sampler = _NeatSampler(st.mid, st.lvl, cfg["bs"], h, device)
                    if train_pf:
                        sch_pf.step()
                    sch_sdf.step()
                if run.is_log_step(step, total):
                    run.log(step, total, epoch=epoch, lr_sdf=opt_sdf.param_groups[0]["lr"],
                            **{k: v.item() for k, v in terms.items()})
                run.maybe_save("main", step, **objs)
        run.finish_stage("main", total, **objs)
        return model

    @classmethod
    def _step(cls, cfg, epoch, sdf_net, pf_net, sampler, pts, weights, eps, vol, device, opt_sdf, opt_pf,
              train_pf):
        x, w = sampler.sample(device)
        loss, terms = cls.loss(epoch, sdf_net, pf_net, x, w, pts, weights, eps, vol)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(sdf_net.parameters()), max_norm=75.0)
        opt_sdf.step()
        opt_sdf.zero_grad(set_to_none=True)
        if train_pf:
            torch.nn.utils.clip_grad_norm_(list(pf_net.parameters()), max_norm=1.0)
            opt_pf.step()
        opt_pf.zero_grad(set_to_none=True)
        return terms

    @staticmethod
    def loss(epoch, sdf_net, pf_net, x, w, pts, weights, eps, vol):
        """pfSDF_3D.Trainer.update's loss for one batch (domain samples x with cell weights w,
        surface points pts with density weights). Includes the final 0.01 scaling."""
        device = x.device
        improv_hess = epoch >= 20
        bending_f, pc_f, at_f, eik_f = 1.0, 1e6, 1 / 20, 0.05
        if epoch <= 10:
            mass_f, at_f = 250.0, 1 / 50
        elif epoch < 20:
            mass_f = 250.0
            eik_f = 0.05 + 0.015 * (epoch - 10)
            pc_f = 1e6 + 4.5e6 * (epoch - 10)
            bending_f = 1.0 + 0.15 * (epoch - 10)
            at_f = 1 / 30 + 5 * (1 / 30) * (epoch - 10) / 10
        else:
            mass_f = max(100, 250 - 20 * (epoch - 20))
            eik_f, pc_f, bending_f, at_f = 0.20, 5e7, 2.5, 1 / 5
        mass_f *= 2.0

        x = x.detach().requires_grad_(True)
        w = w.view(-1, 1).detach()
        weights = weights.detach()
        sdf = sdf_net(x)
        pts = pts.clone().requires_grad_(True)
        sdf_pts = sdf_net(pts)
        grad_sdf = gradient(sdf, x)
        gsq = grad_sdf.norm(dim=-1) ** 2
        hess_grad = 0.5 * gradient(gsq, x)
        n = x.shape[0]
        if epoch >= 5:
            phase = pf_net(x).unsqueeze(-1)
            grad_phase = torch.autograd.grad(phase, x, torch.ones_like(phase), create_graph=False,
                                             retain_graph=True)[0]
        else:
            phase = torch.full((n, 1), 0.5, device=device)
            grad_phase = torch.zeros((n, 1), device=device)

        def bending(pf, hg):
            return vol * ((pf ** 2).squeeze() * (hg ** 2).sum(dim=-1))

        if improv_hess:
            b1 = bending_f * bending(phase, hess_grad).view(-1, 1)
            pf_pts = pf_net(pts).unsqueeze(-1)
            gp = gradient(sdf_pts, pts)
            hgp = 0.5 * gradient(gp.norm(dim=-1) ** 2, pts)
            b2 = bending_f * bending(torch.ones_like(pf_pts), hgp)
            bending_term = (w * b1).mean() + torch.sum(weights.view(-1) * b2)
        else:
            bending_term = (w * (bending_f * bending(phase, hess_grad).view(-1, 1))).mean()

        eik = eik_f * vol * (1.0 / eps) * (grad_sdf.norm(dim=-1) - 1.0) ** 2
        eik_term = (w * eik.view(-1, 1)).mean()
        at = at_f * vol * (eps * (grad_phase ** 2).sum(dim=-1) + 0.25 / eps * ((phase - 1) ** 2).view(-1))
        at_term = (w * at.view(-1, 1)).mean()
        pc_term = pc_f * torch.sum(weights.view(-1) * sdf_pts.view(-1) ** 2)

        a = sdf.abs()
        a2, a3 = a * a, a * a * a
        if epoch <= 10:
            mass = (0.001 / eps) * mass_f * (torch.exp(-100 * a2) + 3 * torch.exp(-100 * a) + torch.exp(-10 * a3))
        elif epoch < 20:
            mass = (0.001 / eps) * mass_f * (0.75 * torch.exp(-100 * a2) + 0.75 * 3 * torch.exp(-100 * a)
                                             + torch.exp(-10 * a3))
        else:
            mass = 0.5 * (0.001 / eps) * mass_f * (0.5 * torch.exp(-100 * a2) + 0.5 * 3 * torch.exp(-100 * a)
                                                   + torch.exp(-10 * a3))
        mass = mass + 0.001 / eps * 250 * torch.exp(-15 * a2)
        mass_term = (w * mass.view(-1, 1)).mean()

        loss = 0.01 * (bending_term + eik_term + at_term + pc_term + mass_term)
        return loss, {"loss": loss.detach(), "bending": bending_term.detach(), "eikonal": eik_term.detach(),
                "phasefield": at_term.detach(), "pointcloud": pc_term.detach(), "mass": mass_term.detach()}
