"""One post-training quantization pass that accepts any state_dict.

Scheme: uniform affine (asymmetric) quantization with min/max calibration,
weights only. The representable range always includes 0, matching PyTorch's
observers. Quantized weights are dequantized back to float ("fake quant"), so
the model runs unchanged and only the weight values differ. That isolates the
effect of weight precision from any kernel or activation-quantization effect.

By default every floating tensor whose key ends in "weight" and that has two
or more dimensions (Linear/Conv weights) is quantized. Biases and 1-D
parameters stay FP32. Pass `predicate` to change this, e.g. to quantize a
feature grid separately from its decoder.

Model size is computed analytically and never read off disk:
    quantized tensor:   numel * bits + n_groups * (32-bit scale + bits-wide zero point)
    unquantized tensor: numel * 32

Range modes (`range_mode`), used for the second evaluation pass; the default is the benchmark's:
    "minmax0": [min(w, 0), max(w, 0)], integer zero point (PyTorch observers). Default.
    "minmax":  [min(w), max(w)], the range need not include 0; stored as a float offset
               (32-bit scale + 32-bit offset per group).
    "mse":     the zero-including range shrunk by a factor alpha in {1.00, 0.98, ..., 0.30},
               chosen per group to minimise the squared weight error (clipping calibration).
"""
from __future__ import annotations

from collections import OrderedDict

import torch

SCHEMES = ("per_tensor", "per_channel")
RANGE_MODES = ("minmax0", "minmax", "mse")
MSE_ALPHAS = tuple(round(1.0 - 0.02 * i, 2) for i in range(36))  # 1.00 .. 0.30
FP_BITS = 32


def default_predicate(key: str, t: torch.Tensor) -> bool:
    return t.is_floating_point() and t.ndim >= 2 and key.endswith("weight")


def _qdq(w64, lo, hi, qmax, integer_zero=True):
    """Uniform quantize-dequantize of w64 onto [lo, hi] (broadcast per group)."""
    scale = (hi - lo) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # all-zero group
    if integer_zero:
        zp = torch.round(-lo / scale).clamp(0, qmax)
        q = torch.clamp(torch.round(w64 / scale) + zp, 0, qmax)
        return (q - zp) * scale, scale
    q = torch.clamp(torch.round((w64 - lo) / scale), 0, qmax)
    return lo + q * scale, scale


def fake_quant(w: torch.Tensor, bits: int, per_channel: bool, axis: int = 0, range_mode: str = "minmax0"):
    """Quantize then dequantize w. Returns (w_hat, n_groups, scale)."""
    if bits < 2 or bits > 16:
        raise ValueError(f"bits={bits} out of range")
    if range_mode not in RANGE_MODES:
        raise ValueError(f"range_mode must be one of {RANGE_MODES}")
    # Always computed on CPU in float64, so results are identical on every device
    # (MPS has no float64). The output goes back to w's device and dtype.
    # Move to CPU *before* casting: on MPS, .to("cpu", torch.float64) in one call returns
    # garbage values (seen with torch 2.14.1).
    w64 = w.detach().cpu().to(torch.float64)
    qmax = 2 ** bits - 1
    with_zero = range_mode != "minmax"
    if per_channel:
        moved = w64.movedim(axis, 0).reshape(w64.shape[axis], -1)
        lo, hi = moved.min(dim=1).values, moved.max(dim=1).values
        shape = [1] * w64.ndim
        shape[axis] = -1
        lo, hi = lo.reshape(shape), hi.reshape(shape)
        n_groups = w64.shape[axis]
    else:
        lo, hi = w64.min(), w64.max()
        n_groups = 1
    if with_zero:
        lo, hi = lo.clamp(max=0.0), hi.clamp(min=0.0)
    if range_mode == "mse":
        dims = [d for d in range(w64.ndim) if d != axis] if per_channel else list(range(w64.ndim))
        best_err, best = None, None
        for a in MSE_ALPHAS:
            w_a, s_a = _qdq(w64, a * lo, a * hi, qmax)
            err = (w_a - w64).pow(2).mean(dim=dims, keepdim=per_channel)
            if best is None:
                best_err, best, scale = err, w_a, s_a
            else:
                better = err < best_err
                best = torch.where(better, w_a, best)
                scale = torch.where(better, s_a, scale)
                best_err = torch.minimum(err, best_err)
        w_hat = best
    else:
        w_hat, scale = _qdq(w64, lo, hi, qmax, integer_zero=with_zero)
    return w_hat.to(device=w.device, dtype=w.dtype), n_groups, scale


def quantize_state_dict(sd: dict, bits: int, scheme: str, predicate=default_predicate, axis: int = 0,
                        range_mode: str = "minmax0"):
    """Return (new_state_dict, report). bits >= 32 returns an unmodified copy."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    new = OrderedDict()
    tensors = []
    total_bits = 0
    fp_bits = 0
    for k, t in sd.items():
        if not torch.is_tensor(t) or not t.is_floating_point():
            new[k] = t
            continue
        numel = t.numel()
        fp_bits += numel * FP_BITS
        if bits < FP_BITS and predicate(k, t):
            w_hat, n_groups, _ = fake_quant(t, bits, scheme == "per_channel", axis, range_mode)
            t_cpu = t.detach().cpu().to(torch.float64)
            err = w_hat.detach().cpu().to(torch.float64) - t_cpu
            rng = (t_cpu.max() - t_cpu.min()).item()
            tensors.append({
                "key": k, "numel": numel, "bits": bits, "groups": n_groups,
                "max_abs_err": err.abs().max().item(),
                "rel_rms_err": (err.pow(2).mean().sqrt() / (t_cpu.pow(2).mean().sqrt() + 1e-30)).item(),
                "range": rng,
            })
            total_bits += numel * bits + n_groups * (FP_BITS + (FP_BITS if range_mode == "minmax" else bits))
            new[k] = w_hat
        else:
            total_bits += numel * FP_BITS
            new[k] = t.clone()
    q_params = sum(e["numel"] for e in tensors)
    report = {
        "bits": bits,
        "scheme": scheme if bits < FP_BITS else "none",
        "n_params": fp_bits // FP_BITS,
        "n_quantized_params": q_params,
        "size_bits": int(total_bits),
        "size_bits_fp32": int(fp_bits),
        "compression": fp_bits / total_bits,
        "tensors": tensors,
    }
    return new, report
