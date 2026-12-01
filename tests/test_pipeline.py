"""Tests for the distance-error metric, QAT and checkpoint bookkeeping."""
import numpy as np
import pytest
import torch
import trimesh

from nsdfq.methods import Run, all_methods, get_method
from nsdfq.metrics import field_metrics, mesh_distance
from nsdfq.qat import enable_qat, fake_quant_ste
from nsdfq.quantize import fake_quant, quantize_state_dict

R = 0.6


@pytest.fixture(scope="module")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=6, radius=R)
    pts, _ = trimesh.sample.sample_surface(m, 100_000, seed=0)
    return m, pts.astype(np.float32)


def test_mesh_distance_exact(sphere):
    m, _ = sphere
    x = np.random.default_rng(0).uniform(-1, 1, (5000, 3))
    d = mesh_distance(m, x)
    assert np.abs(d - np.abs(np.linalg.norm(x, axis=1) - R)).max() < 1e-3  # icosphere vs sphere


def test_distance_error_metric(sphere):
    m, pts = sphere
    exact = field_metrics(lambda x: x.norm(dim=-1) - R, pts, m, n=20_000)
    for k in ("dist_band0.0_mean", "dist_band0.01_mean", "dist_volume_mean"):
        assert exact[k] < 1e-3, (k, exact[k])
    assert exact["dist_volume_over_frac"] == 0.0
    # A field that is 0.02 too large everywhere outside overestimates there.
    off = field_metrics(lambda x: x.norm(dim=-1) - R + 0.02, pts, m, n=20_000)
    assert abs(off["dist_band0.0_mean"] - 0.02) < 1e-3
    assert off["dist_volume_over_frac"] > 0.5
    # Twice the true distance: Eikonal residual 1 and large distance error.
    twice = field_metrics(lambda x: 2 * (x.norm(dim=-1) - R), pts, m, n=20_000)
    assert abs(twice["eik_volume_mean"] - 1.0) < 1e-4 and twice["dist_volume_mean"] > 0.1


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("per_channel", [False, True])
def test_qat_rounding_matches_ptq(bits, per_channel):
    w = torch.randn(64, 48) * 0.1 + 0.02
    ptq, _, scale = fake_quant(w, bits, per_channel)
    qat = fake_quant_ste(w, bits, per_channel).detach()
    diff = (ptq - qat).abs()
    # float32 vs float64 may round an exact tie differently: allow a rare one-step difference.
    assert (diff > 1e-6).float().mean() < 1e-3
    assert diff.max() <= scale.max().item() * 1.0001


def test_qat_straight_through_gradient():
    w = torch.randn(8, 5, requires_grad=True)
    x = torch.randn(3, 5)
    (x @ fake_quant_ste(w, 4, True).t()).sum().backward()
    assert torch.allclose(w.grad, x.sum(0).expand(8, 5))  # d/dw of sum(x w^T), rounding ignored


@pytest.mark.parametrize("name", all_methods())
def test_qat_forward_equals_ptq_model(name):
    m = get_method(name)
    cfg = m.config()
    torch.manual_seed(0)
    model = m.build(cfg)
    q_sd, _ = quantize_state_dict(model.net.state_dict(), 4, "per_channel")
    ptq = m.build(cfg)
    ptq.load_state_dict(model.state_dict())
    ptq.net.load_state_dict(q_sd)
    enable_qat(model.net, 4, "per_channel")  # also checks QAT and PTQ quantize the same tensors
    x = torch.rand(256, 3) * 1.6 - 0.8
    with torch.no_grad():
        a, b = model(x), ptq(x)
    assert torch.allclose(a, b, atol=1e-4 * (1 + b.abs().max().item())), (a - b).abs().max()


@pytest.mark.parametrize("name", all_methods())
def test_extend_last_stage(name):
    m = get_method(name)
    cfg = m.config(m.smoke_overrides())
    ext = m.extend_last_stage(cfg, 0.1)
    new = m.config({**cfg, **ext})  # keys exist and types match
    assert any(new[k] > cfg[k] for k in ext if isinstance(cfg[k], int))


def test_run_keeps_final_state(tmp_path):
    lin = torch.nn.Linear(2, 2)
    run = Run(tmp_path)
    run.finish_stage("main", 5, model=lin)
    run.cleanup()
    assert (tmp_path / "final_main.pt").exists() and not (tmp_path / "resume_main.pt").exists()


@pytest.mark.parametrize("kind", ["step", "plateau"])
def test_frozen_scheduler_keeps_lr_and_saves(kind, tmp_path):
    from nsdfq.qat import freeze_scheduler
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([p], lr=1.0)
    sch = (torch.optim.lr_scheduler.StepLR(opt, 2, 0.5) if kind == "step"
           else torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0))
    freeze_scheduler(sch)
    for i in range(10):
        sch.step() if kind == "step" else sch.step(float(i))  # loss rising: plateau would reduce
    assert opt.param_groups[0]["lr"] == 1.0
    torch.save(sch.state_dict(), tmp_path / "s.pt")  # must be picklable (checkpoints)


def test_nn_tree_matches_default_kdtree():
    """The fast evaluator tree must return exactly the neighbours of scipy's default tree,
    for queries on, near and far from a surface-like point set."""
    import numpy as np
    from scipy.spatial import cKDTree
    from nsdfq.metrics import nn_tree
    rng = np.random.default_rng(0)
    d = rng.standard_normal((50_000, 3))
    pts = 0.6 * d / np.linalg.norm(d, axis=1, keepdims=True)  # points on a sphere
    q = np.concatenate([pts[:2000] + 1e-3 * rng.standard_normal((2000, 3)),
                        rng.uniform(-1, 1, (2000, 3))])
    d0, i0 = cKDTree(pts).query(q)
    d1, i1 = nn_tree(pts).query(q)
    assert np.array_equal(d0, d1) and np.array_equal(i0, i1)


def test_sweep_parts_cover_every_job_once():
    import sys
    import yaml
    sys.path.insert(0, "scripts")
    import sweep
    for cfg in ["configs/main.yaml", "configs/ablation.yaml", "configs/qat.yaml", "configs/shapenet.yaml",
                "configs/igr_steps.yaml"]:
        jobs = sweep.load_jobs(yaml.safe_load(open(cfg)))
        for n in (1, 2, 6, 7):
            parts = sweep.split_parts(jobs, n)
            assert sorted(set(parts)) == list(range(min(n, len(jobs))))
            assert parts == sweep.split_parts(jobs, n)  # deterministic


def test_igr_snapshot_equals_shorter_run(tmp_path):
    """A snapshot at step k is the model a k-step run would give (configs/igr_steps.yaml relies on it)."""
    import subprocess
    import sys
    base = [sys.executable, "scripts/train.py", "--method", "igr", "--shape", "bunny", "--points", "10000",
            "--smoke", "--device", "cpu", "--runs", str(tmp_path), "--preview-res", "16"]
    subprocess.run(base + ["--set", "steps=12", "--set", "snapshots=[6]"], check=True, capture_output=True)
    subprocess.run(base + ["--set", "steps=6", "--tag", "short"], check=True, capture_output=True)
    snap = torch.load(tmp_path / "igr/bunny_10000_smoke_s6/ckpt.pt", weights_only=False)
    short = torch.load(tmp_path / "igr/bunny_10000_short/ckpt.pt", weights_only=False)
    assert snap["cfg"]["steps"] == 6 and snap["tag"] == "smoke_s6"
    for k in short["state_dict"]:
        assert torch.equal(snap["state_dict"][k], short["state_dict"][k]), k


def test_plan_skips_done_and_keeps_qat_with_source(tmp_path):
    import json
    import subprocess
    import sys
    import yaml
    sys.path.insert(0, "scripts")
    import sweep
    main = {"methods": ["hotspot", "steik", "igr"], "grids": [{"shapes": ["bunny", "cow"], "densities": [10000]}],
            "runs": "runs"}
    qat = {"methods": ["hotspot", "igr"], "grids": main["grids"], "runs": "runs",
           "variants": [{"tag": "qat4pc", "qat": {"bits": 4, "scheme": "per_channel"}}]}
    (tmp_path / "main.yaml").write_text(yaml.safe_dump(main))
    (tmp_path / "qat.yaml").write_text(yaml.safe_dump(qat))
    runs = tmp_path / "runs"
    (runs / "hotspot/bunny_10000").mkdir(parents=True)
    (runs / "hotspot/bunny_10000/eval_done.json").write_text("{}")
    (runs / "hotspot/bunny_10000/ckpt.pt").write_text("")
    out = tmp_path / "plan.json"
    subprocess.run([sys.executable, "scripts/plan.py", "--parts", "3", "--runs", str(runs), "--skip-methods", "igr",
                    "--out", str(out), str(tmp_path / "main.yaml"), str(tmp_path / "qat.yaml")],
                   check=True, capture_output=True)
    jobs = json.loads(out.read_text())["jobs"]
    assert "main:hotspot/bunny_10000" not in jobs                     # done
    assert not any("igr/" in k for k in jobs)                        # skipped method
    assert jobs["qat:hotspot/cow_10000_qat4pc"] == jobs["main:hotspot/cow_10000"]  # same part as source
    assert "qat:hotspot/bunny_10000_qat4pc" in jobs                  # source done: runnable anywhere
    cfg = yaml.safe_load((tmp_path / "main.yaml").read_text())
    keys = {sweep.plan_key(str(tmp_path / "main.yaml"), j, cfg) for j in sweep.load_jobs(cfg)}
    assert {k for k in jobs if k.startswith("main:")} <= keys


def test_train_refuses_folder_with_other_settings(tmp_path):
    """A run folder made with other settings is neither resumed nor reused (e.g. IGR 100k -> 30k steps)."""
    import subprocess
    import sys
    base = [sys.executable, "scripts/train.py", "--method", "igr", "--shape", "bunny", "--points", "10000",
            "--smoke", "--device", "cpu", "--runs", str(tmp_path), "--preview-res", "16"]
    subprocess.run(base + ["--set", "steps=6"], check=True, capture_output=True)
    r = subprocess.run(base + ["--set", "steps=8"], capture_output=True, text=True)
    assert r.returncode != 0 and "steps: 6 -> 8" in r.stderr
    r = subprocess.run(base + ["--set", "steps=6", "--set", "snapshots=[3]"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr                     # snapshots do not change training


def test_archive_stale_igr(tmp_path):
    import json
    import subprocess
    import sys
    steps = get_method("igr").default_config()["steps"]
    igr = tmp_path / "runs/igr"

    def make(name, cfg_steps, ckpt=False, resume_at=None, extra=None):
        d = igr / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"cfg": {"steps": cfg_steps, "snapshots": [20000]},
                                                   "qat": None, **(extra or {})}))
        if ckpt:
            (d / "ckpt.pt").write_text("")
        if resume_at is not None:
            torch.save({"step": resume_at}, d / "resume_main.pt")

    make("done_old", 100000, ckpt=True)
    make("past", 100000, resume_at=steps + 1)
    make("below", 100000, resume_at=10)
    make("snap_s30k", steps, ckpt=True, extra={"snapshot_of": "runs/igr/done_old"})
    make("current", steps, resume_at=5)
    for _ in range(2):  # idempotent
        subprocess.run([sys.executable, "scripts/migrate_runs.py", "--runs", str(tmp_path / "runs")],
                       check=True, capture_output=True)
    assert sorted(p.name for p in igr.iterdir() if p.is_dir()) == ["below", "current"]
    assert sorted(p.name for p in (tmp_path / "runs_archive/igr").iterdir()) == ["done_old", "past", "snap_s30k"]
    assert json.loads((igr / "below/config.json").read_text())["cfg"]["steps"] == steps


def test_plan_keep_never_moves_jobs(tmp_path):
    import json
    import subprocess
    import sys
    import yaml
    main = {"methods": ["hotspot", "steik", "igr"], "grids": [{"shapes": ["bunny", "cow"], "densities": [10000]}],
            "runs": "runs"}
    (tmp_path / "main.yaml").write_text(yaml.safe_dump(main))
    runs = tmp_path / "runs"
    runs.mkdir()
    cmd = [sys.executable, "scripts/plan.py", str(tmp_path / "main.yaml"), "--parts", "3", "--runs", str(runs)]
    subprocess.run(cmd + ["--skip-methods", "igr", "--out", str(tmp_path / "old.json")], check=True,
                   capture_output=True)
    subprocess.run(cmd + ["--keep", str(tmp_path / "old.json"), "--new-parts", "3", "--out", str(tmp_path / "new.json")],
                   check=True, capture_output=True)
    old = json.loads((tmp_path / "old.json").read_text())["jobs"]
    new = json.loads((tmp_path / "new.json").read_text())["jobs"]
    assert all(new[k] == p for k, p in old.items())
    assert {k for k in new if "igr/" in k} == {"main:igr/bunny_10000", "main:igr/cow_10000"}
    assert all(new[k] == 3 for k in new if k not in old)


def test_grid_overrides_apply_per_shape_without_renaming():
    import sys
    import yaml
    sys.path.insert(0, "scripts")
    import sweep
    jobs = sweep.load_jobs(yaml.safe_load(open("configs/shapenet.yaml")))
    heat = {j["shape"]: j for j in jobs if j["method"] == "heatsdf"}
    assert heat["sn_table"]["overrides"] == {"box_count": 128} and heat["sn_sofa"]["overrides"] == {}
    assert heat["sn_table"]["run_dir"].name == "sn_table_50000"
    assert all(j["overrides"] == {} for j in jobs if j["method"] != "heatsdf")


def test_migrate_heatsdf_grid(tmp_path):
    import json
    import subprocess
    import sys
    root = tmp_path / "runs/heatsdf"
    for name, files in {"sn_table_50000": ["resume_heat.pt", "resume_sdf.pt"], "sn_lamp_50000": ["ckpt.pt"],
                        "sn_sofa_50000": []}.items():
        (root / name).mkdir(parents=True)
        (root / name / "config.json").write_text(json.dumps({"cfg": {"box_count": 64}, "qat": None}))
        for f in files:
            (root / name / f).write_text("")
    for _ in range(2):
        subprocess.run([sys.executable, "scripts/migrate_runs.py", "--runs", str(tmp_path / "runs")],
                       check=True, capture_output=True)
    table = json.loads((root / "sn_table_50000/config.json").read_text())
    assert table["cfg"]["box_count"] == 128
    assert (root / "sn_table_50000/resume_heat.pt").exists() and not (root / "sn_table_50000/resume_sdf.pt").exists()
    assert not (root / "sn_lamp_50000").exists() and (tmp_path / "runs_archive/heatsdf/sn_lamp_50000").exists()
    assert json.loads((root / "sn_sofa_50000/config.json").read_text())["cfg"]["box_count"] == 64  # not thin


def test_qat_control_keeps_full_precision():
    """qat.control: same learning-rate handling as QAT, but the Linear layers are not fake-quantized."""
    from nsdfq.methods.base import CanonicalSDF
    from nsdfq.qat import prepare_objects

    for control, expect in [(True, False), (False, True)]:
        net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Softplus(), torch.nn.Linear(16, 1))
        model = CanonicalSDF.__new__(CanonicalSDF)
        torch.nn.Module.__init__(model)
        model.net = net
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        prepare_objects({"model": model, "opt": opt}, {"opt": [1e-2]}, 4, "per_channel", 0.1, control=control)
        assert bool(getattr(net, "_qat_enabled", False)) is expect
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
        x = torch.randn(5, 3)
        w_fp = [m.weight.detach().clone() for m in net if isinstance(m, torch.nn.Linear)]
        ref = net[2](torch.nn.functional.softplus(torch.nn.functional.linear(x, w_fp[0], net[0].bias)))
        assert torch.allclose(net(x), ref) is (not expect)


def test_range_modes():
    """Default rounding unchanged; MSE clipping never increases the error; a range without 0 removes
    the coherent shift of a one-signed tensor."""
    torch.manual_seed(0)
    w = torch.randn(32, 16) * 0.1
    assert torch.equal(fake_quant(w, 4, True)[0], fake_quant(w, 4, True, range_mode="minmax0")[0])
    for pc in (False, True):
        e0 = (fake_quant(w, 4, pc)[0] - w).pow(2).mean()
        assert (fake_quant(w, 4, pc, range_mode="mse")[0] - w).pow(2).mean() <= e0 + 1e-12
    out = -1.0 + 1e-3 * torch.randn(1, 128)
    shift0 = (fake_quant(out, 8, False)[0] - out).mean().abs()
    shift1 = (fake_quant(out, 8, False, range_mode="minmax")[0] - out).mean().abs()
    assert shift1 < 0.05 * shift0
