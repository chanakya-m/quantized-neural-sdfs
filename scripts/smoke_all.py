"""Check that every method trains, quantizes and evaluates on this machine. Run this first on any new machine.

    python scripts/smoke_all.py                 # auto device (cuda > mps > cpu)
    python scripts/smoke_all.py --device cpu

For each method: ~100 training steps on the 10k-point Bunny (about 1k points per step) with every code path
exercised (all stages, schedules and phases), a check that the loss went down,
then quantization at 8/6/4 bits and the full evaluator at low resolution. It also
checks that a quantized forward pass matches between CPU and the accelerator.
Exits non-zero if anything fails. Takes a few minutes.
"""
import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nsdfq import pick_device  # noqa: E402
from nsdfq.methods import all_methods, get_method  # noqa: E402
from nsdfq.quantize import quantize_state_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shape", default="bunny")
    ap.add_argument("--points", type=int, default=10000)
    ap.add_argument("--methods", nargs="+", default=all_methods())
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    device = pick_device(args.device)
    runs = ROOT / f"runs_smoke_{device.type}"
    results = ROOT / f"results/smoke_{device.type}.jsonl"
    results.unlink(missing_ok=True)
    print(f"device={device}  torch={torch.__version__}  cuda={torch.cuda.is_available()}", flush=True)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(0), flush=True)

    status = {}
    if not args.skip_tests:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT)
        status["unit+parity tests"] = "ok" if r.returncode == 0 else "FAILED"

    for name in args.methods:
        try:
            out = runs / name / f"{args.shape}_{args.points}_smoke"
            cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--method", name, "--shape", args.shape,
                   "--points", str(args.points), "--smoke", "--device", str(device), "--runs", str(runs),
                   "--log-every", "10", "--preview-res", "96", "--force"]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("training failed:\n" + r.stdout[-1500:] + r.stderr[-3000:])
            log = json.loads((out / "train_log.json").read_text())["log"]
            last_stage = log[-1]["stage"]
            stage_rows = [x for x in log if x["stage"] == last_stage]
            first, last = stage_rows[0]["loss"], stage_rows[-1]["loss"]
            if not (last < first):
                raise RuntimeError(f"loss did not decrease: {first:.4g} -> {last:.4g}")

            r = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), str(out), "--mc-res", "64",
                                "--n-recon", "50000", "--device", str(device), "--results", str(results)],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("evaluation failed:\n" + r.stderr[-3000:])
            rows = [json.loads(x) for x in results.read_text().splitlines() if f'"method": "{name}"' in x]
            if len(rows) != 7 or not rows[0]["mesh_ok"]:
                raise RuntimeError(f"expected 7 evaluated configs with a valid fp32 mesh, got {len(rows)}")

            # Quantized forward pass must agree between CPU and the accelerator.
            if device.type != "cpu":
                ck = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False)
                m = get_method(name).build(ck["cfg"])
                m.load_state_dict(ck["state_dict"])
                q, _ = quantize_state_dict(m.net.state_dict(), 6, "per_channel")
                m.net.load_state_dict(q)
                x = torch.rand(2048, 3) * 1.8 - 0.9
                with torch.no_grad():
                    a = m.eval()(x)
                    b = m.to(device)(x.to(device)).cpu()
                err = (a - b).abs().max().item()
                if err > 1e-3 * (a.abs().max().item() + 1e-6):
                    raise RuntimeError(f"CPU vs {device} forward mismatch: {err:.3g}")
            status[name] = f"ok  (loss {first:.3g} -> {last:.3g})"
        except Exception as e:
            status[name] = "FAILED: " + str(e).strip().splitlines()[0][:200]
            traceback.print_exc()

    print("\n==== smoke summary ====")
    for k, v in status.items():
        print(f"{k:20s} {v}")
    ok = all(v.startswith("ok") for v in status.values())
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
