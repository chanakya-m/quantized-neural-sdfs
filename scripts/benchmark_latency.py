"""Inference latency of full-precision and 8-bit networks, with conversion cost separated from arithmetic.

    python scripts/benchmark_latency.py --runs runs_1109/runs --device cpu [--points 65536]

Fake quantization (the accuracy experiments) says nothing about speed. Here every nn.Linear of the real
network is replaced by a module that runs one of four paths, and each stage is timed separately:

  fp32         y = W x + b in float32 (the unmodified network).
  w8           weight-only: W stored as int8 with one scale per output row, dequantized to float32 on every
               call, then a float32 matmul. Saves memory, adds a conversion.
  w8a8         integer arithmetic. On CPU: PyTorch's optimized int8 engine (qnnpack on ARM, x86/fbgemm on
               Intel): x quantized to uint8 (quantize_per_tensor), quantized.linear (int8 GEMM, bias, requantize
               to uint8 with a calibrated output scale), dequantize. On CUDA: x quantized to int8, int8 x int8 ->
               int32 matmul (torch._int_mm, cuBLAS), int32 -> float32 + b. (torch._int_mm on CPU is an
               unoptimized reference kernel, so it is not used there.) The activation function then runs in
               float32 because no method's activation has an integer kernel.
  fp32_casts   the same conversions as w8a8 (values rounded to the int8 grid and back), but the matmul in
               float32. w8a8 - fp32_casts is the matmul difference; fp32_casts - fp32 is the conversion overhead.

The CUDA path uses symmetric int8 (zero point 0), which torch._int_mm requires, with K and N zero-padded to
multiples of 8; the CPU path uses per-tensor affine activations and per-channel symmetric weights. Stages: quant (activation quantization and padding), dequant_w (weight-only path), matmul,
dequant (int32 -> float and bias), and other (everything outside Linear layers: activations, skips, products).
Writes results/latency_<device>.json.
"""
import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402

METHODS = ["igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf"]
PATHS = ["fp32", "w8", "w8a8", "fp32_casts"]
STAGES = ["quant", "dequant_w", "matmul", "dequant"]


class Clock:
    """Accumulates wall time per stage; synchronizes the device so GPU kernels are attributed correctly."""

    def __init__(self, device):
        self.device = device
        self.t = defaultdict(float)
        self.on = False

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def stage(self, name):
        clock = self

        class _S:
            def __enter__(self):
                if clock.on:
                    clock.sync()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                if clock.on:
                    clock.sync()
                    clock.t[name] += time.perf_counter() - self.t0
        return _S()


def pad_to(n, m=8):
    return (n + m - 1) // m * m


class BenchLinear(nn.Module):
    def __init__(self, lin: nn.Linear, path: str, clock: Clock):
        super().__init__()
        self.path, self.clock = path, clock
        self.out_features = lin.out_features
        w = lin.weight.detach().float()
        self.bias = None if lin.bias is None else lin.bias.detach().float()
        if path == "fp32":
            self.w = w
            return
        k, n = w.shape[1], w.shape[0]
        self.cpu_engine = w.device.type == "cpu" and path in ("w8a8", "fp32_casts")
        if self.cpu_engine:
            s = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
            qw = torch.quantize_per_channel(w, s.double(), torch.zeros(n, dtype=torch.long), 0, torch.qint8)
            self.packed = torch.ops.quantized.linear_prepack(qw, self.bias)
            self.w_deq = qw.dequantize()
            self.calib = None  # (x_scale, x_zp, y_scale, y_zp), set on the first call
            return
        self.kp, self.np_ = pad_to(k), pad_to(n)
        s = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0  # per output row
        q = torch.clamp(torch.round(w / s[:, None]), -127, 127).to(torch.int8)
        self.s_w = s
        if path == "w8":
            self.q_w = q
        else:
            qp = torch.zeros(self.np_, self.kp, dtype=torch.int8, device=w.device)
            qp[:n, :k] = q
            self.q_wt = qp.t().contiguous()  # (K, N) for x @ W^T
            sp = torch.ones(self.np_, device=w.device)
            sp[:n] = s
            self.s_wp = sp
            self.w_deq_t = (self.q_wt.float() * sp[None, :]).contiguous()  # float copy for fp32_casts

    def forward(self, x):
        c = self.clock
        shp = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        if self.path == "fp32":
            with c.stage("matmul"):
                y = F.linear(x, self.w, self.bias)
            return y.reshape(*shp, -1)
        if self.path == "w8":
            with c.stage("dequant_w"):
                w = self.q_w.float() * self.s_w[:, None]
            with c.stage("matmul"):
                y = F.linear(x, w, self.bias)
            return y.reshape(*shp, -1)
        if self.cpu_engine:
            if self.calib is None:  # calibrate activation and output ranges once (static quantization)
                y = F.linear(x, self.w_deq, self.bias)
                qp = lambda t: (max(float(t.max() - t.min()), 1e-8) / 255.0,  # noqa: E731
                                int(round(-float(t.min()) / max(float(t.max() - t.min()), 1e-8) * 255.0)))
                self.calib = (*qp(torch.cat([x.reshape(-1), x.new_zeros(1)])),
                              *qp(torch.cat([y.reshape(-1), y.new_zeros(1)])))
            xs, xz, ys, yz = self.calib
            if self.path == "w8a8":
                with c.stage("quant"):
                    qx = torch.quantize_per_tensor(x, xs, xz, torch.quint8)
                with c.stage("matmul"):
                    qy = torch.ops.quantized.linear(qx, self.packed, ys, yz)
                with c.stage("dequant"):
                    y = qy.dequantize()
            else:
                with c.stage("quant"):
                    xq = torch.quantize_per_tensor(x, xs, xz, torch.quint8).dequantize()
                with c.stage("matmul"):
                    y = F.linear(xq, self.w_deq, self.bias)
                with c.stage("dequant"):
                    y = torch.quantize_per_tensor(y, ys, yz, torch.quint8).dequantize()
            return y.reshape(*shp, -1)
        with c.stage("quant"):
            sx = x.abs().amax().clamp(min=1e-12) / 127.0
            qx = torch.clamp(torch.round(x / sx), -127, 127)
            if self.kp != x.shape[1]:
                qx = F.pad(qx, (0, self.kp - x.shape[1]))
            qx = qx.to(torch.int8) if self.path == "w8a8" else qx * sx
        with c.stage("matmul"):
            acc = torch._int_mm(qx, self.q_wt) if self.path == "w8a8" else qx @ self.w_deq_t
        with c.stage("dequant"):
            y = acc[:, :self.out_features].float()
            y = y * (sx * self.s_wp[:self.out_features]) if self.path == "w8a8" else y
            if self.bias is not None:
                y = y + self.bias
        return y.reshape(*shp, -1)


def swap(module: nn.Module, path, clock):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, BenchLinear(child, path, clock))
        else:
            swap(child, path, clock)


def find_run(runs, method, shape):
    d = Path(runs) / method / shape
    if not (d / "config.json").exists():
        raise SystemExit(f"missing run {d}")
    return d


def bench(method, run, device, points, reps, warmup):
    import copy
    torch.manual_seed(0)
    x = (torch.rand(points, 3, device=device) * 2 - 1)
    out = {}
    ref = None
    for path in PATHS:
        _, model = load_run(run, device)
        model.eval()
        clock = Clock(device)
        net = copy.deepcopy(model.net)
        swap(net, path, clock)
        model.net = net
        try:
            with torch.no_grad():
                for _ in range(warmup):
                    y = model(x)
                totals, stages = [], defaultdict(list)
                for _ in range(reps):
                    clock.t.clear()
                    clock.sync()
                    clock.on = False
                    t0 = time.perf_counter()
                    y = model(x)
                    clock.sync()
                    totals.append(time.perf_counter() - t0)
                # second pass with stage clocks on (the synchronizations slow the run slightly)
                for _ in range(reps):
                    clock.t.clear()
                    clock.on = True
                    clock.sync()
                    t0 = time.perf_counter()
                    model(x)
                    clock.sync()
                    tot = time.perf_counter() - t0
                    clock.on = False
                    for s in STAGES:
                        stages[s].append(clock.t.get(s, 0.0))
                    stages["other"].append(tot - sum(clock.t.values()))
        except (RuntimeError, NotImplementedError) as e:
            out[path] = {"error": str(e).splitlines()[0][:200]}
            print(f"  {method} {path}: unavailable ({out[path]['error']})", flush=True)
            continue
        y = y.reshape(-1).float().cpu()
        if ref is None:
            ref = y
        med = lambda v: float(torch.tensor(v).median())  # noqa: E731
        out[path] = {"ms": 1000 * med(totals), "stages_ms": {s: 1000 * med(v) for s, v in stages.items()},
                     "max_abs_diff_vs_fp32": float((y - ref).abs().max())}
        st = " ".join(f"{s}={v:.2f}" for s, v in out[path]["stages_ms"].items())
        print(f"  {method:8s} {path:10s} {out[path]['ms']:8.2f} ms   [{st}]", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--shape", default="armadillo_50000")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--points", type=int, default=65536)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: torch default)")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cpu":
        eng = torch.backends.quantized.supported_engines
        for e in ("qnnpack" if platform.machine() in ("arm64", "aarch64") else "x86", "fbgemm", "qnnpack"):
            if e in eng:
                torch.backends.quantized.engine = e
                break
    res = {"device": args.device, "points": args.points, "shape": args.shape, "reps": args.reps,
           "threads": torch.get_num_threads(), "torch": torch.__version__, "platform": platform.platform(),
           "processor": platform.processor(), "quant_engine": torch.backends.quantized.engine,
           "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None, "methods": {}}
    for m in args.methods:
        res["methods"][m] = bench(m, find_run(args.runs, m, args.shape), device, args.points, args.reps,
                                  args.warmup)
    out = Path(args.out or ROOT / "results" / f"latency_{args.device}.json")
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
