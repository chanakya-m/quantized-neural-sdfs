"""Sanity tests against things with known answers. Run: python -m pytest tests -q"""
import numpy as np
import pytest
import torch
import trimesh

from nsdfq.data import HALF_EXTENT, check_frame, normalize_mesh, sample_surface
from nsdfq.extract import extract_mesh
from nsdfq.methods import get_method
from nsdfq.metrics import field_metrics as eikonal_metrics, surface_metrics
from nsdfq.quantize import fake_quant, quantize_state_dict

R = 0.6


def sphere_field(x):
    return x.norm(dim=-1) - R


@pytest.fixture(scope="module")
def sphere_gt():
    m = trimesh.creation.icosphere(subdivisions=6, radius=R)
    pts, nrm = sample_surface(m, 200_000, seed=0)
    return m, pts, nrm


def test_normalization_frame():
    m = trimesh.creation.box(extents=(4.0, 2.0, 1.0))
    m.apply_translation([10, -3, 7])
    n, c, s = normalize_mesh(m)
    assert np.allclose(n.bounds[1], -n.bounds[0])           # centered
    assert np.isclose(np.abs(n.vertices).max(), HALF_EXTENT)  # longest side = 1.8
    with pytest.raises(ValueError):
        check_frame(n.vertices + 0.2, "shifted")             # the Bunny-100k failure mode


def test_extraction_and_surface_metrics(sphere_gt):
    m, pts, nrm = sphere_gt
    mesh, info = extract_mesh(sphere_field, res=128)
    assert info["has_surface"]
    r = np.linalg.norm(mesh.vertices, axis=1)
    assert np.abs(r - R).max() < 2.0 / 127  # within one voxel
    s = surface_metrics(mesh, pts, nrm, n_recon=200_000)
    floor = surface_metrics(m, pts, nrm, n_recon=200_000, seed=1)  # point-sampling floor
    assert s["cd_l1"] < 1.1 * floor["cd_l1"]
    assert s["normal_consistency"] > 0.999 and s["fscore@0.01"] > 0.99
    # A shifted sphere must score clearly worse.
    s2 = surface_metrics(mesh.copy().apply_translation([0.05, 0, 0]), pts, nrm, n_recon=200_000)
    assert s2["cd_l1"] > 10 * s["cd_l1"]


def test_no_surface_is_reported():
    mesh, info = extract_mesh(lambda x: x.norm(dim=-1) + 1.0, res=32)
    assert mesh is None and not info["has_surface"]
    s = surface_metrics(mesh, np.zeros((10, 3), np.float32), np.zeros((10, 3), np.float32))
    assert s["mesh_ok"] is False and np.isnan(s["cd_l1"])


def test_eikonal_residual(sphere_gt):
    _, pts, _ = sphere_gt
    e = eikonal_metrics(sphere_field, pts, n=20_000)
    assert e["eik_band0.01_mean"] < 1e-5 and e["eik_volume_mean"] < 1e-4
    e2 = eikonal_metrics(lambda x: 2.0 * sphere_field(x), pts, n=20_000)  # |grad| = 2
    assert abs(e2["eik_volume_mean"] - 1.0) < 1e-4


def test_fake_quant_error_bound():
    torch.manual_seed(0)
    w = torch.randn(64, 32)
    for bits in (8, 6, 4):
        for pc in (False, True):
            w_hat, groups, scale = fake_quant(w, bits, pc)
            assert (w_hat - w).abs().max() <= scale.max() / 2 + 1e-7
            assert groups == (64 if pc else 1)
            n_levels = len(torch.unique(w_hat)) if not pc else len(torch.unique(w_hat[0]))
            assert n_levels <= 2 ** bits


def test_per_channel_not_worse_than_per_tensor():
    torch.manual_seed(0)
    w = torch.randn(64, 32) * torch.logspace(-2, 0, 64)[:, None]  # rows with very different ranges
    e_t = (fake_quant(w, 4, False)[0] - w).pow(2).mean()
    e_c = (fake_quant(w, 4, True)[0] - w).pow(2).mean()
    assert e_c < e_t


def test_state_dict_quantization_and_size():
    net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Softplus(), torch.nn.Linear(16, 1))
    sd = net.state_dict()
    q, rep = quantize_state_dict(sd, 8, "per_channel")
    # weights quantized, biases untouched
    assert torch.equal(q["0.bias"], sd["0.bias"]) and not torch.equal(q["0.weight"], sd["0.weight"])
    n_w = 3 * 16 + 16 * 1
    n_b = 16 + 1
    expected = n_w * 8 + (16 + 1) * (32 + 8) + n_b * 32
    assert rep["size_bits"] == expected and rep["size_bits_fp32"] == (n_w + n_b) * 32
    q32, rep32 = quantize_state_dict(sd, 32, "per_tensor")
    assert all(torch.equal(q32[k], sd[k]) for k in sd) and rep32["compression"] == 1.0


def test_igr_geometric_init_is_a_sphere():
    method = get_method("igr")
    model = method.build(method.default_config())
    d = torch.randn(2000, 3)
    d = d / d.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        # Geometric init only approximates |x| - 1, but the sign pattern must be right.
        assert (model(0.2 * d) < 0).all() and (model(1.8 * d) > 0).all()


def test_igr_short_training_runs():
    method = get_method("igr")
    cfg = method.config({"steps": 3, "batch": 256, "width": 64})
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    pts, nrm = sample_surface(m, 2000, seed=0)
    from nsdfq.methods import Run
    model = method.train(pts, nrm, cfg, torch.device("cpu"), Run(log_every=1))
    assert torch.isfinite(model(torch.zeros(4, 3))).all()


ACCEL = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)


@pytest.mark.skipif(ACCEL is None, reason="needs a GPU")
def test_quantization_identical_on_accelerator_and_cpu():
    # Regression: on MPS, .to("cpu", torch.float64) in one call returned garbage.
    torch.manual_seed(0)
    w = torch.randn(64, 32) * 0.3
    for pc in (False, True):
        a = fake_quant(w, 6, pc)[0]
        b = fake_quant(w.to(ACCEL), 6, pc)[0].cpu()
        assert torch.equal(a, b)
