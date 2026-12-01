"""HotSpot, StEik and Neural-Singular-Hessian: three methods from the DiGS code lineage.

They share network code (quadratic-neuron or plain SIREN MLPs with DiGS/MFGI
initialization), the per-point-cloud normalization (center on the mean,
divide by a scale), and the weight-schedule helper. Each keeps its own loss,
sampling and hyperparameters, ported from:

    HotSpot  repos/HotSpot      configs/hotspot_srb.toml, models/{Net,losses}.py,
                                dataset/{shape_base,shape_3d}.py, train/train.py
    StEik    repos/StEik        surface_reconstruction/scripts/run_surf_recon_exp.sh,
                                models/{Net,losses}.py, surface_reconstruction/*.py
    NSH      repos/Neural-Singular-Hessian
                                surface_reconstruction/run_sdf_recon.py,
                                models/{overfit_network,losses}.py, recon_dataset.py

All three repos are MIT licensed. Network and init code below is copied from
them with device handling made generic.

Quirks kept on purpose, because each method's weights were tuned with them:
- HotSpot divides its heat term by 1.5x the number of samples
  (`reshape(-1, 2)` on 3-D points in models/losses.py).
- HotSpot's "central Gaussian" uses covariance std**dim * I, i.e. std 0.354
  for nonmnfld_sample_std = 0.5.
- NSH's FCBlock computes the sphere-init output transform but returns the raw
  output; with init_type = "siren" the transform is unused anyway.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from .base import CanonicalSDF, Method, Run, State, gradient, register, seed_everything

# ----------------------------------------------------------------------------- networks


class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(30 * x)


class QuadraticLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin1 = nn.Linear(d_in, d_out)
        self.lin2 = nn.Linear(d_in, d_out)
        self.lin3 = nn.Linear(d_in, d_out)

    def forward(self, x):
        return self.lin1(x) * self.lin2(x) + self.lin3(x * x)


def _init_lin2_lin3(m):
    nn.init.normal_(m.lin2.weight, mean=0.0, std=1e-5)
    nn.init.ones_(m.lin2.bias)
    nn.init.normal_(m.lin3.weight, mean=0.0, std=1e-5)
    nn.init.zeros_(m.lin3.bias)


def _qua_geom_sine_init(m):
    if isinstance(m, QuadraticLayer):
        with torch.no_grad():
            n_out = m.lin1.weight.size(0)
            m.lin1.weight.uniform_(-np.sqrt(3 / n_out), np.sqrt(3 / n_out))
            m.lin1.bias.uniform_(-1 / (n_out * 1000), 1 / (n_out * 1000))
            m.lin1.weight.data /= 30
            m.lin1.bias.data /= 30
            _init_lin2_lin3(m)


def _qua_second_last_init(m):
    with torch.no_grad():
        n = m.lin1.weight.size(0)
        m.lin1.weight.data = 0.5 * np.pi * torch.eye(n) + 0.001 * torch.randn(n, n)
        m.lin1.bias.data = 0.5 * np.pi * torch.ones(n) + 0.001 * torch.randn(n)
        m.lin1.weight.data /= 30
        m.lin1.bias.data /= 30
        _init_lin2_lin3(m)


def _qua_last_init(m):
    with torch.no_grad():
        n_in = m.lin1.weight.size(-1)
        m.lin1.weight.data = -1 * torch.ones(1, n_in) + 0.00001 * torch.randn(n_in)
        m.lin1.bias.data = torch.zeros(1) + n_in
        _init_lin2_lin3(m)


PORTION_PER_PERIOD = np.array([0.25, 0.75])


def _qua_first_mfgi_init(m, periods):
    with torch.no_grad():
        n_in = m.lin1.weight.size(-1)
        n_out = m.lin1.weight.size(0)
        num_per_period = (PORTION_PER_PERIOD * n_out).astype(int)
        assert sum(num_per_period) == n_out
        ws = []
        for period, num in zip(periods, num_per_period):
            scale = 30 / period
            ws.append(torch.zeros(num, n_in).uniform_(-np.sqrt(3 / n_in) / scale, np.sqrt(3 / n_in) / scale))
        m.lin1.weight.data = torch.cat(ws, 0)
        _init_lin2_lin3(m)


def _qua_second_mfgi_init(m):
    with torch.no_grad():
        n = m.lin1.weight.size(-1)
        k = int(PORTION_PER_PERIOD[0] * n)
        W = torch.zeros(n, n).uniform_(-np.sqrt(3 / n), np.sqrt(3 / n) / 30) * 0.0005
        W[:k, :k] = torch.zeros(k, k).uniform_(-np.sqrt(3 / n) / 30, np.sqrt(3 / n) / 30)
        m.lin1.weight.data = W
        _init_lin2_lin3(m)


class QuaNet(nn.Module):
    """Quadratic-neuron MLP used by StEik and HotSpot (init_type 'mfgi', sine)."""

    def __init__(self, d_in=3, d_hidden=128, n_layers=5, sphere_init_params=(1.6, 0.1), n_repeat_period=30):
        super().__init__()
        dims = [d_in] + [d_hidden] * n_layers + [1]
        self.num_layers = len(dims)
        self.sphere_init_params = tuple(sphere_init_params)
        for i in range(self.num_layers - 1):
            setattr(self, f"qua{i}", QuadraticLayer(dims[i], dims[i + 1]))
        self.apply(_qua_geom_sine_init)
        _qua_first_mfgi_init(self.qua0, [1, n_repeat_period])
        _qua_second_mfgi_init(self.qua1)
        _qua_second_last_init(getattr(self, f"qua{self.num_layers - 3}"))
        _qua_last_init(getattr(self, f"qua{self.num_layers - 2}"))
        self.activation = Sine()

    def forward(self, x):
        for i in range(self.num_layers - 1):
            x = getattr(self, f"qua{i}")(x)
            if i < self.num_layers - 2:
                x = self.activation(x)
        radius, scaling = self.sphere_init_params
        x = torch.sign(x) * torch.sqrt(x.abs() + 1e-8)
        return (x - radius) * scaling


def _siren_sine_init(m):
    if isinstance(m, nn.Linear):
        with torch.no_grad():
            n_in = m.weight.size(-1)
            m.weight.uniform_(-np.sqrt(6 / n_in) / 30, np.sqrt(6 / n_in) / 30)


def _siren_first_init(m):
    if isinstance(m, nn.Linear):
        with torch.no_grad():
            m.weight.uniform_(-1 / m.weight.size(-1), 1 / m.weight.size(-1))


class SirenFC(nn.Module):
    """NSH's FCBlock with init_type 'siren': plain SIREN, linear output layer."""

    def __init__(self, d_in=3, d_hidden=256, n_hidden_layers=4):
        super().__init__()
        layers = [nn.Sequential(nn.Linear(d_in, d_hidden), Sine())]
        for _ in range(n_hidden_layers):
            layers.append(nn.Sequential(nn.Linear(d_hidden, d_hidden), Sine()))
        layers.append(nn.Sequential(nn.Linear(d_hidden, 1)))
        self.net = nn.Sequential(*layers)
        self.net.apply(_siren_sine_init)
        self.net[0].apply(_siren_first_init)

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------------- shared helpers


def schedule_value(params, it, n_it, kind="linear"):
    """DiGS-style piecewise schedule: (w_start, [frac, w]*, w_end) evaluated at it / n_it."""
    params = list(params)
    pts = list(zip([params[0], *params[1:-1][1::2], params[-1]], [0, *params[1:-1][::2], 1]))
    curr = it / n_it
    we, e = min([t for t in pts if t[1] >= curr], key=lambda t: t[1])
    w0, s = max([t for t in pts if t[1] <= curr], key=lambda t: t[1])
    if kind == "linear":
        if it < s * n_it:
            return w0
        if it < e * n_it:
            return w0 + (we - w0) * (curr - s) / (e - s)
        return we
    if kind == "quintic":
        if it < s * n_it:
            return w0
        if it < e * n_it:
            return w0 + (we - w0) * (1 - (1 - (curr - s) / (e - s)) ** 5)
        return we
    if kind == "step":
        return w0 if it < s * n_it else we
    raise ValueError(kind)


def mean_scale_normalization(points, method):
    """Return (center, scale) with x_method = (x - center) / scale, as in each repo's loader."""
    cp = points.mean(axis=0)
    p = points - cp
    scale = float(np.abs(p).max())
    if method == "mean":  # HotSpot pcd_scale_method = "mean"
        scale = max(float(np.percentile(np.linalg.norm(p, axis=-1), 70) / 0.45), scale)
    elif method != "default":
        raise ValueError(method)
    return cp.astype(np.float32), scale


def knn_sigma(points, k=50):
    d, _ = cKDTree(points).query(points, k + 1, workers=-1)
    return d[:, -1:].astype(np.float32)


def eikonal_abs(*grads):
    g = torch.cat([x for x in grads if x is not None], 0)
    return (g.norm(2, dim=-1) - 1).abs().mean()


def directional_div(points, grads):
    dot_grad = (grads * grads).sum(dim=-1, keepdim=True)
    hvp = 0.5 * torch.autograd.grad(dot_grad, points, torch.ones_like(dot_grad), create_graph=True)[0]
    return (grads * hvp).sum(dim=-1) / ((grads ** 2).sum(dim=-1) + 1e-5)


def hessian_det(points, grads):
    """det of the 3x3 Hessian from rows d(grad_i)/dx, written out explicitly (portable across devices)."""
    rows = [torch.autograd.grad(grads[:, i], points, torch.ones_like(grads[:, i]), create_graph=True)[0]
            for i in range(3)]
    # torch.stack(rows, -1) is H^T in the original code; det(H^T) = det(H).
    (a, b, c), (d, e, f), (g, h, i) = [r.unbind(-1) for r in rows]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


class _DigsMethod(Method):
    scale_method = "default"

    def extend_last_stage(self, cfg, frac):
        # Loss-weight schedules are functions of step / steps and are constant beyond 60%,
        # so lengthening the run only adds steps at the end-of-training weights.
        return {"steps": cfg["steps"] + math.ceil(frac * cfg["steps"])}

    def _setup(self, points, cfg, device):
        seed_everything(cfg["seed"])
        cp, scale = mean_scale_normalization(points, self.scale_method)
        pts_m = (points - cp) / scale
        model = self.build(cfg).to(device)
        model.set_frame(cp, 1.0 / scale)
        return model, pts_m

    def _manifold_batch(self, pts, n_points):
        idx = torch.randperm(pts.shape[0], device=pts.device)[:n_points]
        return idx


# ----------------------------------------------------------------------------- StEik


@register
class StEik(_DigsMethod):
    name = "steik"
    eikonal_role = "Eikonal (|.|, weight 50, on- and off-surface) + directional-divergence term decayed to 0 by 40%"

    def default_config(self):
        return {
            "width": 128, "layers": 5, "sphere_init_params": (1.6, 0.1),
            "n_points": 15000, "grid_range": 1.1, "steps": 10000, "lr": 1e-4, "grad_clip": 10.0,
            "w_sdf": 2e3, "w_inter": 1e2, "w_eikonal": 5e1, "w_div": 1e2,
            "div_decay_params": (1e2, 0.2, 1e2, 0.4, 0.0, 0.0), "seed": 3627473,
        }

    def smoke_overrides(self):
        return {"steps": 100, "n_points": 1000}

    def build(self, cfg):
        return CanonicalSDF(QuaNet(3, cfg["width"], cfg["layers"], cfg["sphere_init_params"]))

    @staticmethod
    def loss(net, mp, nmp, st, cfg):
        """Loss 'siren_wo_n_w_div' (StEik models/losses.py) for one batch."""
        m_pred, nm_pred = net(mp), net(nmp)
        m_grad, nm_grad = gradient(m_pred, mp), gradient(nm_pred, nmp)
        sdf = m_pred.abs().mean()
        inter = torch.exp(-1e2 * nm_pred.abs()).mean()
        eik = eikonal_abs(nm_grad, m_grad)
        loss = cfg["w_sdf"] * sdf + cfg["w_inter"] * inter + cfg["w_eikonal"] * eik
        div = torch.zeros((), device=mp.device)
        if st.w_div > 0:
            div = directional_div(nmp, nm_grad).abs().mean()
            loss = loss + st.w_div * div
        return loss, {"sdf": sdf, "inter": inter, "eikonal": eik, "div": div}

    def train(self, points, normals, cfg, device, run: Run):
        model, pts_m = self._setup(points, cfg, device)
        pts = torch.from_numpy(pts_m).to(device)
        net = model.net
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
        st = State(w_div=cfg["w_div"])
        objs = dict(model=model, opt=opt, st=st)
        total, gr = cfg["steps"], cfg["grid_range"]
        start = run.resume("main", **objs)
        for it in range(start, total):  # it is the repo's 0-based batch_idx
            idx = self._manifold_batch(pts, cfg["n_points"])
            mp = pts[idx].clone().requires_grad_(True)
            nmp = ((torch.rand(cfg["n_points"], 3, device=device) * 2 - 1) * gr).requires_grad_(True)
            loss, t = self.loss(net, mp, nmp, st, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            step = it + 1
            if run.is_log_step(step, total):
                run.log(step, total, loss=loss.item(), w_div=st.w_div, **{k: v.item() for k, v in t.items()})
            st.w_div = schedule_value(cfg["div_decay_params"], it, total, "linear")
            run.maybe_save("main", step, **objs)
        run.finish_stage("main", total, **objs)
        return model


# ----------------------------------------------------------------------------- HotSpot


@register
class HotSpot(_DigsMethod):
    name = "hotspot"
    eikonal_role = "heat (screened-Poisson) loss + Eikonal (|.|, weight 3 after step 0, on- and off-surface)"
    scale_method = "mean"

    def default_config(self):
        return {
            "width": 128, "layers": 5, "sphere_init_params": (1.6, 0.1), "n_repeat_period": 30,
            "n_points": 15000, "n_random_samples": 7500, "grid_range": 1.1, "gaussian_std": 0.5,
            "steps": 10001, "lr": 5e-5, "grad_clip": 10.0,
            # initial weights from loss_weights = [500, 0, 0, 1, 0, 0, 20]
            "w_manifold": 500.0, "w_eikonal_init": 1.0, "w_heat_init": 20.0, "heat_lambda_init": 4.0,
            "eikonal_decay_params": (3.0, 0.2, 3.0, 3.0), "heat_decay_params": (8.0, 0.6, 1.0, 1.0),
            "heat_lambda_decay_params": (15.0, 0.2, 15.0, 15.0),
            "importance_sampling": True, "seed": 3627473,
        }

    def smoke_overrides(self):
        return {"steps": 100, "n_points": 1000, "n_random_samples": 500}

    def build(self, cfg):
        return CanonicalSDF(QuaNet(3, cfg["width"], cfg["layers"], cfg["sphere_init_params"],
                                   cfg["n_repeat_period"]))

    @staticmethod
    def _nonmanifold(n, gr, std, device):
        """'uniform_central_gaussian' samples and their mixture-weighted pdfs (dataset/shape_base.py)."""
        uni = (torch.rand(n, 3, device=device) * 2 - 1) * gr
        pdf_uni = torch.full((n,), 1.0 / (8 * gr ** 3), device=device)
        var = std ** 3  # the repo's covariance is sampling_std**dim * I
        gau = torch.randn(n, 3, device=device) * math.sqrt(var)
        pdf_gau = (2 * math.pi * var) ** -1.5 * torch.exp(-(gau * gau).sum(-1) / (2 * var))
        pts = torch.cat([uni, gau], 0)
        pdf = torch.cat([pdf_uni, pdf_gau], 0) * 0.5  # _scale_nonmnfld_pdfs with equal counts
        return pts, pdf

    @staticmethod
    def loss(net, mp, nmp, pdf, st, cfg):
        """Loss 'igr_w_heat' (HotSpot models/losses.py) for one batch."""
        m_pred, nm_pred = net(mp), net(nmp)
        m_grad, nm_grad = gradient(m_pred, mp), gradient(nm_pred, nmp)
        manifold = m_pred.abs().mean()
        eik = eikonal_abs(nm_grad, m_grad)
        heat = torch.exp(-st.heat_lambda * nm_pred.abs()).reshape(-1)
        heat_term = 0.5 * heat ** 2 * (nm_grad.norm(2, dim=-1) ** 2 + 1)
        if cfg["importance_sampling"]:
            heat_term = heat_term / pdf
        heat_term = heat_term.sum() / (nmp.numel() / 2)  # repo quirk: reshape(-1, 2).shape[0]
        loss = cfg["w_manifold"] * manifold + st.w_eik * eik + st.w_heat * heat_term
        return loss, {"manifold": manifold, "eikonal": eik, "heat": heat_term}

    def train(self, points, normals, cfg, device, run: Run):
        model, pts_m = self._setup(points, cfg, device)
        pts = torch.from_numpy(pts_m).to(device)
        net = model.net
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
        st = State(w_eik=cfg["w_eikonal_init"], w_heat=cfg["w_heat_init"], heat_lambda=cfg["heat_lambda_init"])
        objs = dict(model=model, opt=opt, st=st)
        total = cfg["steps"]
        start = run.resume("main", **objs)
        for it in range(start, total):
            idx = self._manifold_batch(pts, cfg["n_points"])
            mp = pts[idx].clone().requires_grad_(True)
            nmp, pdf = self._nonmanifold(cfg["n_random_samples"], cfg["grid_range"], cfg["gaussian_std"], device)
            nmp.requires_grad_(True)
            loss, t = self.loss(net, mp, nmp, pdf, st, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            step = it + 1
            if run.is_log_step(step, total):
                run.log(step, total, loss=loss.item(), w_eik=st.w_eik, w_heat=st.w_heat,
                        heat_lambda=st.heat_lambda, **{k: v.item() for k, v in t.items()})
            # update_all_hyper_parameters: scheduled terms update only while their weight is non-zero
            if st.w_eik != 0:
                st.w_eik = schedule_value(cfg["eikonal_decay_params"], it, total)
            if st.w_heat != 0:
                st.w_heat = schedule_value(cfg["heat_decay_params"], it, total)
            st.heat_lambda = schedule_value(cfg["heat_lambda_decay_params"], it, total)
            run.maybe_save("main", step, **objs)
        run.finish_stage("main", total, **objs)
        return model


# ----------------------------------------------------------------------------- Neural-Singular-Hessian


@register
class NeuralSingularHessian(_DigsMethod):
    name = "nsh"
    eikonal_role = "Eikonal (|.|, weight 50) on surface points only + singular-Hessian term near the surface"

    def default_config(self):
        return {
            "width": 256, "hidden_layers": 4,
            "n_points": 15000, "grid_range": 1.1, "steps": 10000, "lr": 5e-5, "grad_clip": 10.0,
            "w_sdf": 7e3, "w_inter": 6e2, "w_eikonal": 5e1, "w_morse": 3.0,
            "morse_decay_params": (3.0, 0.2, 3.0, 0.4, 0.001, 0.0001), "knn": 50, "seed": 3627473,
        }

    def smoke_overrides(self):
        return {"steps": 100, "n_points": 1000}

    def extend_last_stage(self, cfg, frac):
        # The Hessian weight decays linearly until the last step; hold it at its final value.
        p = list(cfg["morse_decay_params"])
        p[-2] = p[-1]
        return {"steps": cfg["steps"] + math.ceil(frac * cfg["steps"]), "morse_decay_params": tuple(p)}

    def build(self, cfg):
        return CanonicalSDF(SirenFC(3, cfg["width"], cfg["hidden_layers"]))

    @staticmethod
    def loss(net, mp, nmp, near, st, cfg):
        """Loss 'siren_wo_n_w_morse' with --morse_near (NSH models/losses.py) for one batch.

        The repo also computes the gradient at nmp (only used by the unused 'div'
        branch) and the on-surface Hessian (only used with --bidirectional_morse,
        which the run script does not set). Neither affects the loss.
        """
        m_pred, nm_pred, near_pred = net(mp), net(nmp), net(near)
        m_grad = gradient(m_pred, mp)
        near_grad = gradient(near_pred, near)
        sdf = m_pred.abs().mean()
        inter = torch.exp(-1e2 * nm_pred.abs()).mean()
        eik = eikonal_abs(m_grad)
        morse = 0.5 * hessian_det(near, near_grad).abs().mean()
        loss = cfg["w_sdf"] * sdf + cfg["w_inter"] * inter + cfg["w_eikonal"] * eik + st.w_morse * morse
        return loss, {"sdf": sdf, "inter": inter, "eikonal": eik, "morse": morse}

    def train(self, points, normals, cfg, device, run: Run):
        model, pts_m = self._setup(points, cfg, device)
        pts = torch.from_numpy(pts_m).to(device)
        sig = torch.from_numpy(knn_sigma(pts_m, cfg["knn"])).to(device)
        net = model.net
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=0.0)
        st = State(w_morse=cfg["w_morse"])
        objs = dict(model=model, opt=opt, st=st)
        total, gr = cfg["steps"], cfg["grid_range"]
        start = run.resume("main", **objs)
        for it in range(start, total):
            idx = self._manifold_batch(pts, cfg["n_points"])
            n = idx.shape[0]
            mp = pts[idx].clone().requires_grad_(True)
            nmp = ((torch.rand(n, 3, device=device) * 2 - 1) * gr).requires_grad_(True)
            near = (pts[idx] + sig[idx] * torch.randn(n, 3, device=device)).requires_grad_(True)
            loss, t = self.loss(net, mp, nmp, near, st, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            step = it + 1
            if run.is_log_step(step, total):
                run.log(step, total, loss=loss.item(), w_morse=st.w_morse, **{k: v.item() for k, v in t.items()})
            st.w_morse = schedule_value(cfg["morse_decay_params"], it, total)
            run.maybe_save("main", step, **objs)
        run.finish_stage("main", total, **objs)
        return model
