"""Quantize trained runs and evaluate every configuration with the shared evaluator.

    python scripts/evaluate.py runs/igr/bunny_50000
    python scripts/evaluate.py runs/*/* --bits 32 8 6 4 --schemes per_tensor per_channel

Appends one row per (run, bits, scheme) to <run>/results.jsonl (or --results) as soon as
each one is computed, and writes a comparison render to <run>/render_quant.png. Rows
already present are skipped, so an interrupted evaluation continues where it stopped.

A QAT run is evaluated at full precision (its latent weights) and at its own bits and
scheme only.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsdfq import pick_device  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.extract import DEFAULT_RES, extract_mesh  # noqa: E402
from nsdfq.methods import get_method  # noqa: E402
from nsdfq.metrics import N_RECON_SAMPLES, field_metrics, surface_metrics  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402
from nsdfq import records  # noqa: E402


# 2026-11-14: runs_1109 and runs_1111b were slimmed to their results and logs. Their checkpoints were
# byte-identical to the copies in runs_1115 (checked by MD5) and moved out, so a missing checkpoint there is
# read from the same run in runs_1115.
# 2026-11-15: runs_1123 (the next full download) replaces runs_1115. Its 772 checkpoints shared with
# 1115 are byte-identical (cmp), so the fallback now points there.
SLIMMED = {"runs_1109": "runs_1123", "runs_1111b": "runs_1123"}


def ckpt_path(run: Path) -> Path:
    p = Path(run) / "ckpt.pt"
    if p.exists():
        return p
    parts = list(Path(run).parts)
    for i, part in enumerate(parts):
        if part in SLIMMED:
            alt = Path(*parts[:i], SLIMMED[part], *parts[i + 1:]) / "ckpt.pt"
            if alt.exists():
                return alt
    return p


def load_run(run: Path, device):
    ckpt = torch.load(ckpt_path(run), map_location="cpu", weights_only=False)
    method = get_method(ckpt["method"])
    model = method.build(ckpt["cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return ckpt, model.to(device).eval()


def configs(bits_list, schemes):
    for b in bits_list:
        if b >= 32:
            yield 32, "none"
        else:
            for s in schemes:
                yield b, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--bits", type=int, nargs="+", default=[32, 8, 6, 4])
    ap.add_argument("--schemes", nargs="+", default=["per_tensor", "per_channel"])
    ap.add_argument("--mc-res", type=int, default=DEFAULT_RES)
    ap.add_argument("--n-recon", type=int, default=N_RECON_SAMPLES)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--results", type=Path, default=None,
                    help="one results file for all runs (default: <run>/results.jsonl)")
    ap.add_argument("--save-meshes", action="store_true")
    args = ap.parse_args()
    device = pick_device(args.device)
    root = Path(__file__).resolve().parents[1]

    for run in args.runs:
        run = Path(os.path.abspath(run))  # not resolve(): runs/ may be a symlink (e.g. to a network drive)
        run_key = str(run.relative_to(root)) if run.is_relative_to(root) else str(run)
        results = args.results or run / records.RUN_RESULTS
        done = {(r["run"], r["bits"], r["scheme"]) for r in records.read_rows(results)}
        ckpt, base = load_run(run, device)
        wanted = list(configs(args.bits, args.schemes))
        # A QAT model is evaluated at the setting it was fine-tuned for. The control (same fine-tuning
        # without the quantizer) is an ordinary FP32 model, so it gets the full PTQ grid and serves as
        # the control for QAT at any setting.
        if ckpt.get("qat") and not ckpt["qat"].get("control"):
            wanted = [(32, "none"), (ckpt["qat"]["bits"], ckpt["qat"]["scheme"])]
        todo = [c for c in wanted if (run_key, *c) not in done]
        if not todo:
            print(f"{run_key}: all requested configs already in {results}; skipping")
            (run / "eval_done.json").write_text(json.dumps({"results": str(results)}))
            continue
        shape = get_shape(ckpt["shape"], args.data)
        gt_pts, gt_nrm = shape.ground_truth()
        gt_mesh = shape.mesh()
        floor = json.loads((shape.root / "floor.json").read_text())
        fp_sd = {k: v.detach().clone() for k, v in base.net.state_dict().items()}
        renders = {"ground truth": gt_mesh}

        for bits, scheme in todo:
            t0 = time.time()
            q_sd, rep = quantize_state_dict(fp_sd, bits, scheme if scheme != "none" else "per_tensor")
            model = copy.deepcopy(base)
            model.net.load_state_dict(q_sd)
            model.eval()

            mesh, ext = extract_mesh(model, res=args.mc_res, device=device)
            surf = surface_metrics(mesh, gt_pts, gt_nrm, n_recon=args.n_recon)
            eik = field_metrics(model, gt_pts, gt_mesh, device=device)
            label = "fp32" if bits >= 32 else f"int{bits} {scheme}"
            renders[label] = mesh
            if args.save_meshes and mesh is not None:
                mesh.export(run / f"mesh_{label.replace(' ', '_')}.ply")

            row = {
                "method": ckpt["method"], "shape": ckpt["shape"], "n_points": ckpt["n_points"],
                "tag": ckpt.get("tag", ""), "run": run_key, "bits": bits, "scheme": scheme,
                "size_bits": rep["size_bits"], "size_bits_fp32": rep["size_bits_fp32"],
                "n_params": rep["n_params"], "n_quantized_params": rep["n_quantized_params"],
                "compression": rep["compression"],
                "quant_rel_rms_err_mean": (sum(t["rel_rms_err"] for t in rep["tensors"]) / len(rep["tensors"])
                                           if rep["tensors"] else 0.0),
                **ext, **surf, **eik,
                "floor_cd_l1": floor["cd_l1"], "floor_cd_l2": floor["cd_l2"],
                "train_seconds": ckpt["train_seconds"], "train_device": ckpt["device"],
                "cfg": ckpt["cfg"], "qat": ckpt.get("qat"), "qat_seconds": ckpt.get("qat_seconds"),
                "eval_seconds": round(time.time() - t0, 1),
                "eval_env": records.environment(),
            }
            records.append(row, results)
            print(f"{run_key} {label:18s} cd_l1={surf['cd_l1']:.3e} f@0.01={surf['fscore@0.01']:.3f} "
                  f"nc={surf['normal_consistency']:.4f} eik_band0.01={eik['eik_band0.01_mean']:.3f} "
                  f"dist_band0.01={eik['dist_band0.01_mean']:.2e} "
                  f"eik_vol={eik['eik_volume_mean']:.3f} size={rep['size_bits'] / 8e6:.3f}MB "
                  f"({row['eval_seconds']}s)", flush=True)

        from nsdfq.render import render_meshes
        render_meshes(renders, str(run / "render_quant.png"), title=run_key)
        (run / "eval_done.json").write_text(json.dumps({"results": str(results),
                                                        "configs": [list(c) for c in todo]}))


if __name__ == "__main__":
    main()
