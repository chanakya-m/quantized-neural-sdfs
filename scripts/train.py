"""Train one method on one shape at one point density.

    python scripts/train.py --method igr --shape bunny --points 50000
    python scripts/train.py --method igr --shape bunny --points 1000 --smoke
    python scripts/train.py --method igr --shape bunny --points 50000 --set steps=20000 --tag short

QAT fine-tuning of a trained run (settings come from that run; see nsdfq/qat.py):
    python scripts/train.py --qat-from runs/hotspot/bunny_50000 --qat-bits 4 --qat-scheme per_channel

Writes runs/<method>/<shape>_<points>[_<tag>]/ with ckpt.pt, train_log.json,
mesh_fp32.ply and render_fp32.png. While training it keeps resume_*.pt
checkpoints (every --save-every seconds). Rerunning the same command after an
interruption continues from the last one. When training finishes they become
final_*.pt, the full end-of-training state that QAT starts from.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import extract_mesh  # noqa: E402
from nsdfq.methods import Run, get_method  # noqa: E402
from nsdfq.records import environment  # noqa: E402
from nsdfq.render import render_meshes  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def snapshot_suffix(step: int) -> str:
    return f"s{step // 1000}k" if step % 1000 == 0 else f"s{step}"


def project_relative(p: Path) -> str:
    """Path relative to the project root when inside it, so records stay valid on another machine."""
    p = Path(os.path.abspath(p))
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def parse_sets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


# Config keys that may differ between an existing run folder and the current settings.
IGNORED_KEYS = {"snapshots"}  # only adds evaluation copies; does not change training


def settings_changed(old: dict, cfg: dict, qat) -> list[str]:
    """Differences between a run folder's config.json and the settings about to be used.
    Keys missing on either side (added to a method later) are not compared."""
    norm = lambda x: json.loads(json.dumps(x))  # tuples vs lists, ints vs floats as stored
    a, b = norm(old.get("cfg", {})), norm(cfg)
    out = [f"{k}: {a[k]} -> {b[k]}" for k in sorted(a.keys() & b.keys() - IGNORED_KEYS) if a[k] != b[k]]
    qa, qb = norm(old.get("qat")), norm(qat)
    if (qa is None) != (qb is None):
        out.append(f"qat: {qa} -> {qb}")
    elif qa and qb:
        out += [f"qat.{k}: {qa[k]} -> {qb[k]}" for k in sorted(qa.keys() & qb.keys() - {"source"}) if qa[k] != qb[k]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method")
    ap.add_argument("--shape")
    ap.add_argument("--points", type=int)
    ap.add_argument("--set", action="append", help="config override key=value (YAML-parsed)")
    ap.add_argument("--smoke", action="store_true", help="tiny settings that exercise every code path")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-every", type=float, default=300.0, help="seconds between resume checkpoints")
    ap.add_argument("--preview-res", type=int, default=256)
    ap.add_argument("--force", action="store_true", help="retrain even if ckpt.pt exists")
    ap.add_argument("--qat-from", type=Path, help="trained run directory to fine-tune with QAT")
    ap.add_argument("--qat-bits", type=int)
    ap.add_argument("--qat-scheme", choices=["per_tensor", "per_channel"])
    ap.add_argument("--qat-steps-frac", type=float, default=0.1, help="QAT length / original last-stage length")
    ap.add_argument("--qat-lr-factor", type=float, default=0.1, help="QAT lr / method's initial lr")
    ap.add_argument("--qat-control", action="store_true",
                    help="same fine-tuning without the quantizer (full-precision control); evaluated at --qat-bits/--qat-scheme")
    args = ap.parse_args(argv)

    qat = None
    if args.qat_from:
        if args.set or args.smoke or args.method or args.shape or args.points:
            ap.error("with --qat-from, method, shape, points and config all come from the trained run")
        if not (args.qat_bits and args.qat_scheme):
            ap.error("--qat-from needs --qat-bits and --qat-scheme")
        src = json.loads((args.qat_from / "config.json").read_text())
        finals = sorted(args.qat_from.glob("final_*.pt"))
        if not (args.qat_from / "ckpt.pt").exists() or not finals:
            sys.exit(f"{args.qat_from} has not finished training (needs ckpt.pt and final_*.pt)")
        args.method, args.shape, args.points = src["method"], src["shape"], src["n_points"]
        method = get_method(args.method)
        cfg = method.config({**src["cfg"], **method.extend_last_stage(src["cfg"], args.qat_steps_frac)})
        short = {"per_channel": "pc", "per_tensor": "pt"}[args.qat_scheme]
        kind = "ft" if args.qat_control else "qat"
        tag = args.tag or "_".join(x for x in (src.get("tag", ""), f"{kind}{args.qat_bits}{short}") if x)
        qat = {"bits": args.qat_bits, "scheme": args.qat_scheme, "lr_factor": args.qat_lr_factor,
               "steps_frac": args.qat_steps_frac, "source": project_relative(args.qat_from)}
        if args.qat_control:
            qat["control"] = True
    else:
        if not (args.method and args.shape and args.points):
            ap.error("--method, --shape and --points are required")
        method = get_method(args.method)
        overrides = dict(method.smoke_overrides()) if args.smoke else {}
        overrides.update(parse_sets(args.set))
        cfg = method.config(overrides)
        tag = args.tag or ("smoke" if args.smoke else "")
    device = pick_device(args.device)
    shape = get_shape(args.shape, args.data)
    pts, nrm = shape.pointcloud(args.points)

    name = f"{args.shape}_{args.points}" + (f"_{tag}" if tag else "")
    out = Path(args.runs) / args.method / name
    if (out / "config.json").exists() and not args.force:
        diff = settings_changed(json.loads((out / "config.json").read_text()), cfg, qat)
        if diff:
            sys.exit(f"{out} was made with different settings ({'; '.join(diff)}). Its checkpoints do not match "
                     "the current settings, so it is neither resumed nor reused. Move the folder out of runs/ "
                     "(e.g. to runs_archive/) or rerun with --force to start over.")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ckpt.pt").exists() and not args.force:
        Run(out).cleanup()  # in case a crash came between saving ckpt.pt and the cleanup below
        print(f"{out}/ckpt.pt exists; skipping (use --force to retrain)")
        return out
    if qat:
        # Starting state. A stage file is copied only if missing, so a crashed QAT run
        # resumes from its own latest checkpoint rather than starting over.
        for f in finals:
            dst = out / f.name.replace("final_", "resume_", 1)
            if not dst.exists():
                tmp = out / (f.name + ".tmp")
                shutil.copyfile(f, tmp)
                tmp.replace(dst)
    (out / "config.json").write_text(json.dumps(
        {"method": args.method, "shape": args.shape, "n_points": args.points, "tag": tag, "cfg": cfg,
         "qat": qat}, indent=1))
    print(f"{args.method} on {name}, device={device}, out={out}\n{json.dumps(cfg)}"
          + (f"\nQAT {json.dumps(qat)}" if qat else ""), flush=True)

    run = Run(out, log_every=args.log_every, save_every_s=args.save_every, qat=qat)

    def write_snapshot(step, model):
        """<runs>/<method>/<shape>_<points>_<tag>_s<k>k: the model after `step` steps, as if trained
        for exactly that many (the LR schedule does not depend on the total)."""
        stag = "_".join(x for x in (tag, snapshot_suffix(step)) if x)
        d = out.parent / f"{args.shape}_{args.points}_{stag}"
        if (d / "ckpt.pt").exists():
            return
        d.mkdir(parents=True, exist_ok=True)
        scfg = {**cfg, "steps": step, "snapshots": ()}
        (d / "config.json").write_text(json.dumps(
            {"method": args.method, "shape": args.shape, "n_points": args.points, "tag": stag, "cfg": scfg,
             "qat": None, "snapshot_of": project_relative(out)}, indent=1))
        snap = {"method": args.method, "cfg": scfg, "shape": args.shape, "n_points": args.points, "tag": stag,
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "train_seconds": run.elapsed(), "device": str(device), "env": environment(), "qat": None,
                "snapshot_of": project_relative(out)}
        torch.save(snap, d / "ckpt.pt.tmp")
        (d / "ckpt.pt.tmp").replace(d / "ckpt.pt")
        print(f"snapshot at step {step} -> {d}", flush=True)

    run.snapshot_fn = write_snapshot
    model = method.train(pts, nrm, cfg, device, run)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    train_s = run.elapsed()

    ckpt = {
        "method": args.method, "cfg": cfg, "shape": args.shape, "n_points": args.points,
        "tag": tag, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "train_seconds": train_s, "device": str(device), "env": environment(), "qat": qat,
    }
    if qat:  # elapsed time carried over from the trained run, so subtract it
        src_ck = torch.load(args.qat_from / "ckpt.pt", map_location="cpu", weights_only=False)
        ckpt["qat_seconds"] = train_s - src_ck["train_seconds"]
    tmp = out / "ckpt.pt.tmp"
    torch.save(ckpt, tmp)
    tmp.replace(out / "ckpt.pt")  # atomic: ckpt.pt exists only when complete
    (out / "train_log.json").write_text(json.dumps(
        {"train_seconds": train_s, "device": str(device), "cfg": cfg, "log": run.rows,
         "env": ckpt["env"]}, indent=1))
    run.cleanup()

    model.eval()
    mesh, info = extract_mesh(model, res=args.preview_res, device=device)
    if mesh is not None:
        mesh.export(out / "mesh_fp32.ply")
    label = f"{args.method} qat int{qat['bits']} {qat['scheme']}" if qat else f"{args.method} fp32"
    render_meshes({"ground truth": shape.mesh(), label: mesh},
                  str(out / "render_fp32.png"),
                  title=f"{args.method} / {name} / {train_s / 60:.1f} min on {device}")
    print(f"done in {train_s / 60:.2f} min; surface={info['has_surface']} "
          f"field range [{info['field_min']:.3f}, {info['field_max']:.3f}]", flush=True)
    return out


if __name__ == "__main__":
    main()
