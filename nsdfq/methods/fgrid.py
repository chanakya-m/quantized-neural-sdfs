"""Feature-grid SDF: a multiresolution hash grid with a small MLP decoder, in plain PyTorch.

The seventh model of the study. It tests a second axis: what happens to quantization robustness when
most of the shape lives in localized grid data instead of in the weights of a deep network. The grid
follows Instant-NGP (Mueller et al. 2022): L levels with resolutions growing geometrically from `base_res`
to `finest_res`, each a table of T feature vectors of size F, indexed directly where the level fits in T
entries and by spatial hashing otherwise, and trilinearly interpolated. The decoder is a small Softplus MLP
on the concatenated features plus the coordinates.

Training uses IGR's loss and sampling (manifold |f| on the points, Eikonal on local and global samples,
no normals), so the comparison with IGR changes where the capacity lives, not the loss. The decoder starts
from IGR's geometric initialization with zero weights on the feature inputs, so the initial field is
approximately the SDF of a sphere.

Parameters: the grid table is one tensor `grid.weight` of shape (L, T, F), so the shared quantizer treats
it like any weight matrix; per channel means one range per level. The decoder weights are
`decoder.lin{k}.weight`. `scripts/evaluate_extra.py` also quantizes grid and decoder separately.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .base import CanonicalSDF, Method, Run, gradient, register, seed_everything
from .igr import local_sigmas

PRIMES = (1, 2654435761, 805459861)
CORNERS = torch.tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.long)


class HashGrid(nn.Module):
    def __init__(self, levels=8, table_size=2 ** 16, features=2, base_res=16, finest_res=512, bound=1.1):
        super().__init__()
        self.levels, self.T, self.F, self.bound = levels, table_size, features, bound
        g = math.exp(math.log(finest_res / base_res) / max(levels - 1, 1))
        self.res = [int(math.floor(base_res * g ** l)) for l in range(levels)]
        self.weight = nn.Parameter(torch.empty(levels, table_size, features).uniform_(-1e-4, 1e-4))
        self.register_buffer("corners", CORNERS.clone(), persistent=False)
        self.active = levels  # coarse-to-fine training enables levels progressively; always all at the end

    supports_qat = True  # nsdfq/qat.py sets _qat_bits; the table is then fake-quantized in forward

    def qat_weight(self):
        if getattr(self, "_qat_bits", None) is None:
            return self.weight
        from ..qat import fake_quant_ste
        return fake_quant_ste(self.weight, self._qat_bits, self._qat_per_channel)

    @property
    def out_dim(self):
        return self.levels * self.F

    def forward(self, x):
        u = ((x + self.bound) / (2 * self.bound)).clamp(0.0, 1.0)
        feats = []
        table = self.qat_weight()
        for l, r in enumerate(self.res):
            pos = u * r
            p0 = torch.floor(pos).clamp(max=r - 1).long()
            w = pos - p0                                     # (N, 3), carries the gradient w.r.t. x
            c = p0[:, None, :] + self.corners[None]          # (N, 8, 3)
            if (r + 1) ** 3 <= self.T:
                idx = c[..., 0] + (r + 1) * (c[..., 1] + (r + 1) * c[..., 2])
            else:
                idx = (c[..., 0] * PRIMES[0]) ^ (c[..., 1] * PRIMES[1]) ^ (c[..., 2] * PRIMES[2])
                idx = idx % self.T
            f = table[l][idx]                                # (N, 8, F)
            cw = torch.where(self.corners[None].bool(), w[:, None, :], 1 - w[:, None, :]).prod(-1)  # (N, 8)
            v = (f * cw[..., None]).sum(1)
            feats.append(v if l < self.active else torch.zeros_like(v))
        return torch.cat(feats, -1)


class Decoder(nn.Module):
    """Softplus MLP; geometric init on the coordinate inputs, zero init on the feature inputs."""

    def __init__(self, n_feat, width=64, depth=2, beta=100.0, radius_init=0.5):
        super().__init__()
        dims = [n_feat + 3] + [width] * depth + [1]
        self.n_layers = len(dims) - 1
        for k in range(self.n_layers):
            lin = nn.Linear(dims[k], dims[k + 1])
            if k == self.n_layers - 1:
                nn.init.normal_(lin.weight, mean=np.sqrt(np.pi) / np.sqrt(dims[k]), std=1e-5)
                nn.init.constant_(lin.bias, -radius_init)
            else:
                nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(dims[k + 1]))
                nn.init.constant_(lin.bias, 0.0)
                if k == 0:
                    with torch.no_grad():
                        lin.weight[:, :n_feat] = 0.0
            setattr(self, f"lin{k}", lin)
        self.act = nn.Softplus(beta=beta)

    def forward(self, h):
        for k in range(self.n_layers):
            h = getattr(self, f"lin{k}")(h)
            if k < self.n_layers - 1:
                h = self.act(h)
        return h


class GridNet(nn.Module):
    def __init__(self, levels, table_size, features, base_res, finest_res, bound, width, depth, beta,
                 radius_init):
        super().__init__()
        self.grid = HashGrid(levels, table_size, features, base_res, finest_res, bound)
        self.decoder = Decoder(self.grid.out_dim, width, depth, beta, radius_init)

    def forward(self, x):
        return self.decoder(torch.cat([self.grid(x), x], -1))


@register
class FeatureGrid(Method):
    name = "fgrid"
    eikonal_role = "IGR loss (Eikonal on local + global samples) on a hash-grid + small-MLP field"

    def default_config(self):
        return {
            "levels": 8, "table_size": 2 ** 16, "features": 2, "base_res": 16, "finest_res": 512,
            "bound": 1.1, "width": 64, "depth": 2, "beta": 100.0, "radius_init": 0.5,
            "batch": 16384, "steps": 10_000, "lr_grid": 0.01, "lr_decoder": 0.001, "lr_final_factor": 0.1,
            "eikonal_lambda": 0.1, "offsurface_lambda": 0.1, "offsurface_alpha": 100.0, "level_warmup": 0.5, "knn": 50, "seed": 0,
            "snapshots": (),
        }

    def smoke_overrides(self):
        return {"steps": 60, "batch": 1024, "levels": 3, "table_size": 2 ** 12, "finest_res": 64}

    def extend_last_stage(self, cfg, frac):
        return {"steps": cfg["steps"] + math.ceil(frac * cfg["steps"])}

    def build(self, cfg):
        net = GridNet(cfg["levels"], cfg["table_size"], cfg["features"], cfg["base_res"], cfg["finest_res"],
                      cfg["bound"], cfg["width"], cfg["depth"], cfg["beta"], cfg["radius_init"])
        return CanonicalSDF(net)

    def train(self, points, normals, cfg, device, run: Run):
        seed_everything(cfg["seed"])
        model = self.build(cfg).to(device)
        pts = torch.from_numpy(points).to(device)
        sig = torch.from_numpy(local_sigmas(points, cfg["knn"])).to(device)
        n = pts.shape[0]
        B = min(cfg["batch"], n)
        opt = torch.optim.Adam([
            {"params": model.net.grid.parameters(), "lr": cfg["lr_grid"]},
            {"params": model.net.decoder.parameters(), "lr": cfg["lr_decoder"]},
        ], eps=1e-15)
        total = cfg["steps"]
        gamma = cfg["lr_final_factor"] ** (1.0 / max(total, 1))  # exponential decay to the final factor
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
        bnd = cfg["bound"]
        objs = dict(model=model, opt=opt, sched=sched)
        start = run.resume("main", **objs)
        snapshots = set(cfg["snapshots"])
        grid = model.net.grid
        L = grid.levels
        for step in range(start + 1, total + 1):
            if cfg["level_warmup"] > 0:  # level l switches on at l / L of the warm-up phase
                grid.active = min(L, 1 + int(L * step / (cfg["level_warmup"] * total)))
            idx = torch.randperm(n, device=device)[:B]
            mp = pts[idx].clone().requires_grad_(True)
            local = mp.detach() + torch.randn_like(mp) * sig[idx, None]
            glob = torch.rand(B // 8, 3, device=device) * (2 * bnd) - bnd
            nmp = torch.cat([local, glob], 0).requires_grad_(True)

            m_pred = model(mp)
            nm_pred = model(nmp)
            nm_grad = gradient(nm_pred, nmp)
            loss_m = m_pred.abs().mean()
            loss_e = ((nm_grad.norm(2, dim=-1) - 1) ** 2).mean()
            loss = loss_m + cfg["eikonal_lambda"] * loss_e
            if cfg["offsurface_lambda"] > 0:  # SIREN's penalty on zero values away from the data
                loss_o = torch.exp(-cfg["offsurface_alpha"] * nm_pred[B:].abs()).mean()
                loss = loss + cfg["offsurface_lambda"] * loss_o

            opt.zero_grad(set_to_none=True)
            loss.backward()
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            if run.is_log_step(step, total):
                run.log(step, total, loss=loss.item(), loss_manifold=loss_m.item(), loss_eikonal=loss_e.item(),
                        lr_grid=lr)
            if step in snapshots:
                run.snapshot(step, model)
            run.maybe_save("main", step, **objs)
        grid.active = L
        run.finish_stage("main", total, **objs)
        return model
