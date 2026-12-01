"""IGR (Gropp et al., ICML 2020), ported from the official code.

Reference: repos/IGR/code/{model/network.py, model/sample.py,
reconstruction/run.py, reconstruction/setup.conf}.

Matches the official surface-reconstruction setup: 8x512 Softplus(beta=100)
MLP, skip at layer 4 scaled by 1/sqrt(2), geometric init (sphere radius 1),
batch 16384, Eikonal lambda 0.1, local sigma = distance to the 50th nearest
neighbour of each input point, global sigma 1.8, Adam lr 0.005 halved every
2000 steps.

Differences from the official code:
- `steps` is 30k instead of the official 100k (decided 2026-10-23). The lr is
  halved every 2k steps, so after 30k it is 0.005 / 2^15 ~ 1.5e-7 and the
  weights barely move; the loss is flat from ~20k on. The schedule does not
  depend on the total, so a 30k run equals the first 30k steps of a 100k run.
- `use_normals` defaults to False. The other five methods take unoriented
  point clouds, so IGR without normals keeps the inputs identical. The
  official run uses normals when they are available. This is a choice to
  confirm, not a settled one.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from .base import CanonicalSDF, Method, Run, gradient, register, seed_everything


class ImplicitNet(nn.Module):
    def __init__(self, d_in=3, dims=(512,) * 8, skip_in=(4,), geometric_init=True,
                 radius_init=1.0, beta=100.0):
        super().__init__()
        dims = [d_in] + list(dims) + [1]
        self.num_layers = len(dims)
        self.skip_in = tuple(skip_in)
        for layer in range(self.num_layers - 1):
            out_dim = dims[layer + 1] - d_in if layer + 1 in self.skip_in else dims[layer + 1]
            lin = nn.Linear(dims[layer], out_dim)
            if geometric_init:
                if layer == self.num_layers - 2:
                    nn.init.normal_(lin.weight, mean=np.sqrt(np.pi) / np.sqrt(dims[layer]), std=1e-5)
                    nn.init.constant_(lin.bias, -radius_init)
                else:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight, 0.0, np.sqrt(2) / np.sqrt(out_dim))
            setattr(self, f"lin{layer}", lin)
        self.activation = nn.Softplus(beta=beta)

    def forward(self, inp):
        x = inp
        for layer in range(self.num_layers - 1):
            if layer in self.skip_in:
                x = torch.cat([x, inp], -1) / np.sqrt(2)
            x = getattr(self, f"lin{layer}")(x)
            if layer < self.num_layers - 2:
                x = self.activation(x)
        return x


def local_sigmas(points: np.ndarray, k: int = 50) -> np.ndarray:
    """Distance from each point to its k-th nearest neighbour (official IGR)."""
    d, _ = cKDTree(points).query(points, k + 1, workers=-1)
    return d[:, -1].astype(np.float32)


@register
class IGR(Method):
    name = "igr"
    eikonal_role = "pure Eikonal: (|grad f| - 1)^2 on all off-surface samples"

    def default_config(self):
        return {
            "width": 512, "depth": 8, "skip_layer": 4, "beta": 100.0, "radius_init": 1.0,
            "batch": 16384, "steps": 30_000, "lr": 0.005, "lr_interval": 2000, "lr_factor": 0.5,
            "eikonal_lambda": 0.1, "normals_lambda": 1.0, "use_normals": False,
            "global_sigma": 1.8, "knn": 50, "seed": 0,
            "snapshots": (),  # steps at which to save an evaluation-ready copy (run.snapshot)
        }

    def smoke_overrides(self):
        return {"steps": 100, "batch": 1024, "lr_interval": 40}

    def extend_last_stage(self, cfg, frac):
        return {"steps": cfg["steps"] + math.ceil(frac * cfg["steps"])}  # only the LR is scheduled

    def build(self, cfg):
        net = ImplicitNet(dims=(cfg["width"],) * cfg["depth"], skip_in=(cfg["skip_layer"],),
                          radius_init=cfg["radius_init"], beta=cfg["beta"])
        return CanonicalSDF(net)

    def train(self, points, normals, cfg, device, run: Run):
        seed_everything(cfg["seed"])
        model = self.build(cfg).to(device)
        pts = torch.from_numpy(points).to(device)
        nrm = torch.from_numpy(normals).to(device)
        sig = torch.from_numpy(local_sigmas(points, cfg["knn"])).to(device)
        n = pts.shape[0]
        B = min(cfg["batch"], n)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        sched = torch.optim.lr_scheduler.StepLR(opt, cfg["lr_interval"], cfg["lr_factor"])
        gs = cfg["global_sigma"]
        total = cfg["steps"]
        objs = dict(model=model, opt=opt, sched=sched)
        start = run.resume("main", **objs)
        snapshots = set(cfg["snapshots"])
        for step in range(start + 1, total + 1):
            idx = torch.randperm(n, device=device)[:B]  # without replacement, as in official
            mp = pts[idx].clone().requires_grad_(True)
            local = mp.detach() + torch.randn_like(mp) * sig[idx, None]
            glob = torch.rand(B // 8, 3, device=device) * (2 * gs) - gs
            nmp = torch.cat([local, glob], 0).requires_grad_(True)

            m_pred = model(mp)
            nm_pred = model(nmp)
            m_grad = gradient(m_pred, mp)
            nm_grad = gradient(nm_pred, nmp)

            loss_m = m_pred.abs().mean()
            loss_e = ((nm_grad.norm(2, dim=-1) - 1) ** 2).mean()
            loss = loss_m + cfg["eikonal_lambda"] * loss_e
            if cfg["use_normals"]:
                loss_n = (m_grad - nrm[idx]).abs().norm(2, dim=1).mean()
                loss = loss + cfg["normals_lambda"] * loss_n

            opt.zero_grad(set_to_none=True)
            loss.backward()
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            if run.is_log_step(step, total):
                extra = {"loss_normals": loss_n.item()} if cfg["use_normals"] else {}
                run.log(step, total, loss=loss.item(), loss_manifold=loss_m.item(),
                        loss_eikonal=loss_e.item(), lr=lr, **extra)
            if step in snapshots:  # before maybe_save, so a resume past this step implies it exists
                run.snapshot(step, model)
            run.maybe_save("main", step, **objs)
        run.finish_stage("main", total, **objs)
        return model
