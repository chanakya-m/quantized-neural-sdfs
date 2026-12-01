"""Port-fidelity tests: our ports must match the upstream repos exactly.

Each test loads the upstream module from repos/<name>/ (unmodified), gives it
the same weights and the same input samples as our port, and checks that
the loss value and the parameter gradients agree. Upstream code that
hard-codes CUDA is run on CPU by patching .cuda() and device="cuda" for the
duration of the call only; the math is untouched.

Skipped automatically if repos/ has not been cloned.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from nsdfq.methods import get_method
from nsdfq.methods.base import State
from nsdfq.methods.digs import QuaNet, SirenFC, schedule_value
from nsdfq.methods.weidemaier import (HeatSiren, NeatPhaseField, NeatQuadNet, comp_weights)

REPOS = Path(__file__).resolve().parents[1] / "repos"
pytestmark = pytest.mark.skipif(not REPOS.exists(), reason="upstream repos not cloned")
TOL = dict(rtol=1e-4, atol=1e-6)
_OPTIONAL = ["plyfile", "tensorboardX", "plotly", "plotly.graph_objs", "numba", "igl",
             "sklearn", "sklearn.neighbors", "torchinfo", "configargparse"]


def _importable(name: str) -> bool:
    """True if the module imports. Installed-but-broken counts as missing (e.g. a numba
    rejects our NumPy version); these optional modules only serve upstream helpers we don't test."""
    if importlib.util.find_spec(name) is None:
        return False
    before = set(sys.modules)
    try:
        importlib.import_module(name)
        return True
    except Exception:
        for k in set(sys.modules) - before:
            del sys.modules[k]
        return False


@contextmanager
def upstream(repo: str):
    """Make repos/<repo> importable as the top-level 'models', 'utils', 'trainers' packages."""
    root = str(REPOS / repo)
    tops = ("models", "utils", "trainers")
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in tops}
    for k in saved:
        del sys.modules[k]
    missing_tops = {n.split(".")[0] for n in _OPTIONAL
                    if n.split(".")[0] not in sys.modules and not _importable(n.split(".")[0])}
    stubs = [n for n in _OPTIONAL if n.split(".")[0] in missing_tops]
    for name in stubs:
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        mod.__getattr__ = lambda attr: mock.MagicMock()
        sys.modules[name] = mod
    sys.path.insert(0, root)
    try:
        yield
    finally:
        sys.path.remove(root)
        for k in [k for k in sys.modules if k.split(".")[0] in tops]:
            del sys.modules[k]
        sys.modules.update(saved)
        for name in stubs:
            sys.modules.pop(name, None)


def load_file(repo: str, rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPOS / repo / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def cuda_on_cpu():
    """Let upstream code that says .cuda() / device='cuda' run on CPU."""
    def strip(fn):
        def wrapped(*a, **k):
            if str(k.get("device", "")).startswith("cuda"):
                k["device"] = "cpu"
            return fn(*a, **k)
        return wrapped
    with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self), \
            mock.patch.object(torch.nn.Module, "cuda", lambda self, *a, **k: self), \
            mock.patch.object(torch.cuda, "is_bf16_supported", lambda: True), \
            mock.patch.object(torch, "full", strip(torch.full)), \
            mock.patch.object(torch, "zeros", strip(torch.zeros)), \
            mock.patch.object(torch, "ones", strip(torch.ones)):
        yield


class GradSaver:
    """Stands in for an optimizer: records the (clipped) grads at step(), changes nothing."""

    def __init__(self, params):
        self.params = list(params)
        self.saved = None

    def step(self):
        self.saved = [None if p.grad is None else p.grad.detach().clone() for p in self.params]

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


def grads(net):
    return [None if p.grad is None else p.grad.detach().clone() for p in net.parameters()]


def assert_grads_close(a, b, rel=1e-4):
    """Per-tensor: ||a - b|| <= rel * ||b||, and no element off by more than rel * max|b|.

    Elementwise relative tolerance is too strict for gradients that are sums of large,
    nearly cancelling terms (e.g. through a Hessian determinant), where float32 summation
    order alone moves single elements by ~1e-4 relative.
    """
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if x is None or y is None:
            assert x is None and y is None
            continue
        scale = y.abs().max().item() + 1e-12
        assert (x - y).norm().item() <= rel * (y.norm().item() + 1e-12), "gradient norm mismatch"
        assert (x - y).abs().max().item() <= rel * scale, "gradient element mismatch"


def cloud(n=800, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(n, 3, generator=g)
    return (0.6 * d / d.norm(dim=-1, keepdim=True)).float()  # points on a sphere


# ----------------------------------------------------------------------------- IGR


def test_igr_network_matches_upstream():
    net_mod = load_file("IGR", "code/model/network.py", "igr_network")
    torch.manual_seed(0)
    up = net_mod.ImplicitNet(d_in=3, dims=[512] * 8, skip_in=[4], geometric_init=True, radius_init=1, beta=100)
    m = get_method("igr")
    ours = m.build(m.default_config())
    ours.net.load_state_dict(up.state_dict())
    x = torch.randn(500, 3)
    torch.testing.assert_close(ours(x), up(x).squeeze(-1), **TOL)


# ----------------------------------------------------------------------------- DiGS family


def _digs_inputs(n=600, seed=1):
    g = torch.Generator().manual_seed(seed)
    mp = cloud(n, seed)
    nmp = (torch.rand(n, 3, generator=g) * 2 - 1) * 1.1
    near = mp + 0.02 * torch.randn(n, 3, generator=g)
    return mp, nmp, near


@pytest.mark.parametrize("w_div", [100.0, 37.5, 0.0])
def test_steik_loss_matches_upstream(w_div):
    with upstream("StEik"):
        from models import Net as UpNet
        from models.losses import Loss
        torch.manual_seed(0)
        up = UpNet.Network(latent_size=0, in_dim=3, decoder_hidden_dim=128, nl="sine", encoder_type="none",
                           decoder_n_hidden_layers=5, init_type="mfgi", neuron_type="quadratic",
                           sphere_init_params=[1.6, 0.1])
        crit = Loss(weights=[2e3, 1e2, 1e2, 5e1, w_div], loss_type="siren_wo_n_w_div", div_decay="linear",
                    div_type="dir_l1")
        mp, nmp, _ = _digs_inputs()
        a, b = mp[None].clone().requires_grad_(True), nmp[None].clone().requires_grad_(True)
        up_loss = crit(up(b, a), a, b, mnfld_n_gt=torch.zeros_like(a))[0]["loss"]
        up_loss.backward()
        up_grads = grads(up.decoder.fc_block)

    m = get_method("steik")
    cfg = m.default_config()
    ours = QuaNet(3, 128, 5, (1.6, 0.1))
    ours.load_state_dict(up.decoder.fc_block.state_dict())
    loss, _ = m.loss(ours, mp.clone().requires_grad_(True), nmp.clone().requires_grad_(True),
                     State(w_div=w_div), cfg)
    loss.backward()
    torch.testing.assert_close(loss.reshape(()), up_loss.reshape(()), **TOL)
    assert_grads_close(grads(ours), up_grads)


@pytest.mark.parametrize("w_eik,w_heat,lam", [(1.0, 20.0, 4.0), (3.0, 2.5, 15.0)])
def test_hotspot_loss_matches_upstream(w_eik, w_heat, lam):
    m = get_method("hotspot")
    cfg = m.default_config()
    with upstream("HotSpot"):
        from models import Net as UpNet
        from models.losses import Loss
        torch.manual_seed(0)
        up = UpNet.Network(latent_size=0, in_dim=3, decoder_hidden_dim=128, nl="sine", encoder_type="none",
                           decoder_n_hidden_layers=5, init_type="mfgi", neuron_type="quadratic",
                           sphere_init_params=[1.6, 0.1], n_repeat_period=30)
        crit = Loss(weights=[500, 0, 0, w_eik, 0, 0, w_heat], loss_type="igr_w_heat", importance_sampling=True)
        for name, idx in [("manifold", 0), ("area", 1), ("normal", 2), ("eikonal", 3), ("div", 4),
                          ("sal", 5), ("heat", 6)]:
            crit.register_loss_term(name=name, idx=idx, weight=crit.weights[idx])
        crit.register_variable(name="heat_lambda", value=lam)
        torch.manual_seed(5)
        mp, _, _ = _digs_inputs()
        nmp, pdf = m._nonmanifold(300, cfg["grid_range"], cfg["gaussian_std"], "cpu")
        a, b = mp[None].clone().requires_grad_(True), nmp[None].clone().requires_grad_(True)
        up_loss = crit(up(b, a), a, b, nonmnfld_pdfs=pdf[None, :, None])[0]["loss"]
        up_loss.backward()
        up_grads = grads(up.decoder.fc_block)

    ours = QuaNet(3, 128, 5, (1.6, 0.1), 30)
    ours.load_state_dict(up.decoder.fc_block.state_dict())
    loss, _ = m.loss(ours, mp.clone().requires_grad_(True), nmp.clone().requires_grad_(True), pdf,
                     State(w_eik=w_eik, w_heat=w_heat, heat_lambda=lam), cfg)
    loss.backward()
    torch.testing.assert_close(loss.reshape(()), up_loss.reshape(()), **TOL)
    assert_grads_close(grads(ours), up_grads)


def test_hotspot_sampling_pdf_matches_upstream_formula():
    """Our torch Gaussian pdf vs the repo's scipy multivariate_normal with cov = std**dim * I."""
    from scipy.stats import multivariate_normal
    m = get_method("hotspot")
    torch.manual_seed(0)
    pts, pdf = m._nonmanifold(1000, 1.1, 0.5, "cpu")
    g = pts[1000:].double().numpy()
    ref = multivariate_normal.pdf(g, mean=np.zeros(3), cov=np.eye(3) * 0.5 ** 3) * 0.5
    np.testing.assert_allclose(pdf[1000:].double().numpy(), ref, rtol=1e-4)
    np.testing.assert_allclose(pdf[:1000].numpy(), 0.5 / (8 * 1.1 ** 3), rtol=1e-6)


@pytest.mark.parametrize("w_morse", [3.0, 0.0005])
def test_nsh_loss_matches_upstream(w_morse):
    with upstream("Neural-Singular-Hessian"):
        net_mod = load_file("Neural-Singular-Hessian", "models/overfit_network.py", "nsh_net")
        loss_mod = load_file("Neural-Singular-Hessian", "models/losses.py", "nsh_losses")
        torch.manual_seed(0)
        up = net_mod.Network(in_dim=3, decoder_hidden_dim=256, nl="sine", decoder_n_hidden_layers=4,
                             init_type="siren", sphere_init_params=[1.6, 0.1])
        crit = loss_mod.MorseLoss(weights=[7e3, 6e2, 1e2, 5e1, 0, w_morse], loss_type="siren_wo_n_w_morse",
                                  div_decay="linear", div_type="l1", bidirectional_morse=False)
        mp, nmp, near = _digs_inputs()
        a, b, c = (t[None].clone().requires_grad_(True) for t in (mp, nmp, near))
        up_loss = crit(up(b, a, near_points=c), a, b, torch.zeros_like(a), near_points=c)[0]["loss"]
        up_loss.backward()
        up_grads = grads(up.decoder.fc_block)

    m = get_method("nsh")
    ours = SirenFC(3, 256, 4)
    ours.load_state_dict(up.decoder.fc_block.state_dict())
    loss, _ = m.loss(ours, *(t.clone().requires_grad_(True) for t in (mp, nmp, near)),
                     State(w_morse=w_morse), m.default_config())
    loss.backward()
    torch.testing.assert_close(loss.reshape(()), up_loss.reshape(()), **TOL)
    assert_grads_close(grads(ours), up_grads)


def test_schedules_match_upstream():
    """Our schedule_value vs StEik update_div_weight, NSH update_morse_weight and HotSpot's scheduler."""
    with upstream("StEik"):
        from models.losses import Loss as SLoss
        s = SLoss(weights=[0, 0, 0, 0, 1e2], loss_type="siren_wo_n_w_div", div_decay="linear")
        for it in range(0, 10000, 37):
            s.update_div_weight(it, 10000, [1e2, 0.2, 1e2, 0.4, 0.0, 0.0])
            assert s.weights[4] == pytest.approx(schedule_value((1e2, 0.2, 1e2, 0.4, 0.0, 0.0), it, 10000))
    with upstream("Neural-Singular-Hessian"):
        loss_mod = load_file("Neural-Singular-Hessian", "models/losses.py", "nsh_losses2")
        n = loss_mod.MorseLoss(weights=[0, 0, 0, 0, 0, 3], div_decay="linear")
        p = [3, 0.2, 3, 0.4, 0.001, 0.0001]
        for it in range(0, 10000, 37):
            n.update_morse_weight(it, 10000, p)
            assert n.weights[5] == pytest.approx(schedule_value(p, it, 10000))
    with upstream("HotSpot"):
        from models.losses import Loss as HLoss
        h = HLoss(weights=[500, 0, 0, 1, 0, 0, 20], loss_type="igr_w_heat")
        h.register_loss_term(name="eikonal", idx=3, weight=1, schedule_type="linear",
                             schedule_params=[3, 0.2, 3, 3])
        h.register_loss_term(name="heat", idx=6, weight=20, schedule_type="linear",
                             schedule_params=[8, 0.6, 1, 1])
        h.register_variable(name="heat_lambda", value=4.0, schedule_type="linear",
                            schedule_params=[15, 0.2, 15, 15])
        for it in range(0, 10001, 41):
            h.update_all_hyper_parameters(it, 10001)
            assert h.weights[3] == pytest.approx(schedule_value((3, 0.2, 3, 3), it, 10001))
            assert h.weights[6] == pytest.approx(schedule_value((8, 0.6, 1, 1), it, 10001))
            assert h.heat_lambda == pytest.approx(schedule_value((15, 0.2, 15, 15), it, 10001))


# ----------------------------------------------------------------------------- HeatSDF / NeatSDF


def test_comp_weights_matches_upstream_loop():
    with upstream("HeatSDF"):
        helper = load_file("HeatSDF", "trainers/helper.py", "heat_helper")
        pts = cloud(400).numpy().astype(np.float64)
        ref = helper.comp_weights(pts, 0.001, 3)
    np.testing.assert_allclose(comp_weights(pts, 0.001), ref, rtol=1e-5)


def _heat_cfg(m):
    cfg = m.default_config()
    cfg.update(bs=400, boundary_samples=50)
    ns = Namespace(input=Namespace(parameters=Namespace(
        bs=cfg["bs"], tau=cfg["tau"], domain_bound=cfg["domain_bound"], lamda=list(cfg["lamda"]),
        box_count=cfg["box_count"], sampling="primitive", delta=cfg["delta"])))
    return cfg, ns


def test_heatsdf_heat_step_matches_upstream():
    m = get_method("heatsdf")
    cfg, ns = _heat_cfg(m)
    pts = cloud(300)
    w = torch.from_numpy(comp_weights(pts.numpy(), 0.001))
    torch.manual_seed(1)
    u01 = torch.rand(cfg["bs"], 3)
    ours = HeatSiren()
    with upstream("HeatSDF"), cuda_on_cpu():
        from trainers import HeatStep
        T = HeatStep.Trainer.__new__(HeatStep.Trainer)
        up_net = load_file("HeatSDF", "models/siren_mlp.py", "heat_siren").Net(None, Namespace(
            dim=3, out_dim=1, hidden_size=256, n_blocks=4))
        T.net = up_net
        T.opt = GradSaver(up_net.parameters())
        with mock.patch.object(torch, "rand", lambda *a, **k: u01.clone().requires_grad_(True)):
            up_loss = T.update(ns, w, pts)["loss"]
    ours.load_state_dict(up_net.state_dict())
    b = cfg["domain_bound"]
    loss = m._heat_loss(ours, cfg, pts, w, "cpu", xyz=(u01 * 2 * b - b).requires_grad_(True))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ours.parameters(), max_norm=cfg["grad_clip"])
    assert loss.item() == pytest.approx(up_loss, rel=1e-4)
    assert_grads_close(grads(ours), T.opt.saved)


def test_heatsdf_sdf_step_matches_upstream():
    m = get_method("heatsdf")
    cfg, ns = _heat_cfg(m)
    pts = cloud(300)
    torch.manual_seed(2)
    u01 = torch.rand(cfg["bs"], 3)
    inner_s, outer_s = 0.3 * torch.rand(50, 3), 1.0 + 0.1 * torch.rand(50, 3)
    torch.manual_seed(3)
    heat_net = HeatSiren()
    with upstream("HeatSDF"), cuda_on_cpu():
        from trainers import SDFStep
        T = SDFStep.Trainer.__new__(SDFStep.Trainer)
        up_net = load_file("HeatSDF", "models/siren_mlp.py", "heat_siren2").Net(None, Namespace(
            dim=3, out_dim=1, hidden_size=256, n_blocks=4))
        T.net, T.opt = up_net, GradSaver(up_net.parameters())
        boxes = iter([inner_s, outer_s])
        with mock.patch.object(torch, "rand", lambda *a, **k: u01.clone().requires_grad_(True)), \
                mock.patch.object(SDFStep, "sample_points_from_box_midpoints", lambda *a, **k: next(boxes)):
            up_loss = T.update(ns, pts, heat_net, None, epoch=1, step=5, gt_inner=None, gt_outer=None,
                               kappa=None, box_points=None)["loss"]
    ours = HeatSiren()
    ours.load_state_dict(up_net.state_dict())
    b = cfg["domain_bound"]
    loss = m._sdf_loss(ours, heat_net, cfg, pts, None, None, "cpu",
                       xyz=(u01 * 2 * b - b).requires_grad_(True), inner_s=inner_s, outer_s=outer_s)[0]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ours.parameters(), max_norm=cfg["grad_clip"])
    assert loss.item() == pytest.approx(up_loss, rel=1e-4)
    assert_grads_close(grads(ours), T.opt.saved)


@pytest.mark.parametrize("epoch", [3, 12, 25])
def test_neatsdf_step_matches_upstream(epoch):
    m = get_method("neatsdf")
    cfg = m.default_config()
    eps, vol = cfg["eps"], cfg["grid_len"] ** 3
    torch.manual_seed(4)
    x = (torch.rand(700, 3) - 0.5) * 2.4
    w = torch.rand(700) * 2
    pts = cloud(200) / 0.9
    pw = torch.rand(200) / 200
    train_pf = 5 <= epoch < 20
    with upstream("Neat_SDF"), cuda_on_cpu():
        from trainers import pfSDF_3D
        qn = load_file("Neat_SDF", "models/QuadNet.py", "neat_quad")
        rn = load_file("Neat_SDF", "models/resnet.py", "neat_res")
        torch.manual_seed(0)
        up_sdf = qn.Net(None, Namespace(dim=3, out_dim=1, hidden_size=256, n_blocks=8))
        up_pf = rn.Net(None, Namespace(dim=3, out_dim=1, hidden_size=128, n_blocks=6))
        for p in up_pf.parameters():
            p.requires_grad_(train_pf)
        T = pfSDF_3D.Trainer.__new__(pfSDF_3D.Trainer)
        T.net_SDF, T.net_pf = up_sdf, up_pf
        T.opt_SDF, T.opt_pf = GradSaver(up_sdf.parameters()), GradSaver(up_pf.parameters())
        T._sdf_params, T._pf_params = list(up_sdf.parameters()), list(up_pf.parameters())
        T.train_sdf, T.train_pf, T.batchsize = True, train_pf, x.shape[0]
        T.sample_and_reweight_fast_cached = lambda **k: (x.clone(), w.clone())
        ns = Namespace(trainer=Namespace(training_params=Namespace(grid_max_3d=[2.4, 2.4, 2.4])),
                       input=Namespace(epsilon=eps))
        up_loss = T.update(ns, epoch, 7, pts.clone(), pw.clone())["loss"]

    sdf, pf = NeatQuadNet(), NeatPhaseField()
    sdf.load_state_dict(up_sdf.state_dict())
    pf.load_state_dict(up_pf.state_dict())
    for p in pf.parameters():
        p.requires_grad_(train_pf)
    loss, _ = m.loss(epoch, sdf, pf, x.clone(), w.clone(), pts.clone(), pw.clone(), eps, vol)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(sdf.parameters()), max_norm=75.0)
    assert loss.item() == pytest.approx(up_loss, rel=1e-4)
    assert_grads_close(grads(sdf), T.opt_SDF.saved)
    if train_pf:
        torch.nn.utils.clip_grad_norm_(list(pf.parameters()), max_norm=1.0)
        assert_grads_close(grads(pf), T.opt_pf.saved)
