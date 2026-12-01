"""Quantization-aware training (QAT) by fine-tuning a trained model.

Protocol, the same for every method:
  - Start from the method's final training state (weights, optimizer, loss-weight schedules,
    sampler state, helper networks), saved by every run as final_<stage>.pt.
  - Every nn.Linear weight of the stored SDF network is fake-quantized in the forward pass
    with the same uniform affine scheme as the post-training quantizer (nsdfq/quantize.py).
    Gradients pass straight through the rounding (straight-through estimator).
    Helper networks (HeatSDF's heat net, NeatSDF's phase field) are not quantized: they are
    not part of the stored shape.
  - Continue the method's own loss for `steps_frac` of its original length (the last stage
    only), at a constant learning rate of `lr_factor` x the method's initial learning rate.
    Learning-rate schedulers are frozen. Loss-weight schedules are all constant over this
    range, so the loss is the method's end-of-training loss.

Only the forward function of each Linear is replaced, so parameter names, state dicts,
optimizers and checkpoints are unchanged. Evaluation applies the post-training quantizer at
the same bits and scheme, which reproduces the weights used during fine-tuning.
"""
from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantize import SCHEMES, default_predicate


def fake_quant_ste(w: torch.Tensor, bits: int, per_channel: bool) -> torch.Tensor:
    """Same rounding as quantize.fake_quant (min/max including 0, axis 0 per channel), on the
    weight's own device, with a straight-through gradient."""
    qmax = 2 ** bits - 1
    wd = w.detach()
    if per_channel:
        flat = wd.reshape(wd.shape[0], -1)
        lo = flat.min(dim=1).values.clamp(max=0.0)
        hi = flat.max(dim=1).values.clamp(min=0.0)
        shape = (-1,) + (1,) * (wd.ndim - 1)
        lo, hi = lo.reshape(shape), hi.reshape(shape)
    else:
        lo = wd.min().clamp(max=0.0)
        hi = wd.max().clamp(min=0.0)
    scale = (hi - lo) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zp = torch.round(-lo / scale).clamp(0, qmax)
    q = torch.clamp(torch.round(wd / scale) + zp, 0, qmax)
    w_hat = (q - zp) * scale
    return w + (w_hat - w).detach()


def _qat_linear_forward(self, x):
    return F.linear(x, fake_quant_ste(self.weight, self._qat_bits, self._qat_per_channel), self.bias)


def enable_qat(net: nn.Module, bits: int, scheme: str) -> int:
    """Fake-quantize every Linear weight of `net` in its forward pass. Returns how many layers.

    Checks that these are exactly the tensors the post-training quantizer would quantize, so
    QAT and evaluation can never disagree about what is quantized.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if getattr(net, "_qat_enabled", False):
        return 0
    linear_weights = set()
    n = 0
    for mod_name, m in net.named_modules():
        if isinstance(m, nn.Linear):
            m._qat_bits = int(bits)
            m._qat_per_channel = scheme == "per_channel"
            m.forward = types.MethodType(_qat_linear_forward, m)
            linear_weights.add(f"{mod_name}.weight" if mod_name else "weight")
            n += 1
        elif getattr(m, "supports_qat", False):  # e.g. the feature grid: reads its table via qat_weight()
            m._qat_bits = int(bits)
            m._qat_per_channel = scheme == "per_channel"
            linear_weights.add(f"{mod_name}.weight" if mod_name else "weight")
            n += 1
    ptq_weights = {k for k, t in net.state_dict().items() if default_predicate(k, t)}
    if ptq_weights != linear_weights:
        raise RuntimeError(f"QAT/PTQ tensor mismatch: only PTQ {sorted(ptq_weights - linear_weights)}, "
                           f"only QAT {sorted(linear_weights - ptq_weights)}")
    net._qat_enabled = True
    return n


def _is_scheduler(obj) -> bool:
    return isinstance(obj, (torch.optim.lr_scheduler.LRScheduler, torch.optim.lr_scheduler.ReduceLROnPlateau))


def freeze_scheduler(sch):
    """Keep the learning rate constant from now on. Done through the scheduler's own settings
    (not by replacing its methods) so it still saves and loads with checkpoints."""
    if isinstance(sch, torch.optim.lr_scheduler.StepLR):
        sch.step_size = 2 ** 62  # the lr only changes when the epoch count is a multiple of this
    elif isinstance(sch, torch.optim.lr_scheduler.ReduceLROnPlateau):
        sch.patience = float("inf")  # never sees enough bad epochs to reduce
    else:
        raise NotImplementedError(f"cannot freeze {type(sch).__name__}")


def prepare_objects(objs: dict, fresh_lrs: dict, bits: int, scheme: str, lr_factor: float,
                    control: bool = False):
    """Called by Run.resume in QAT mode, after the training state is loaded.

    fresh_lrs maps optimizer name -> learning rates of its param groups as constructed, i.e. the
    method's initial learning rates before any schedule.

    control=True: same learning rate and frozen schedulers, but no fake quantization. This is the
    full-precision fine-tuning control; the result is then quantized after training like any model.
    """
    from .methods.base import CanonicalSDF

    for name, obj in objs.items():
        if isinstance(obj, CanonicalSDF):
            if not control:
                enable_qat(obj.net, bits, scheme)
        elif isinstance(obj, torch.optim.Optimizer):
            for g, lr0 in zip(obj.param_groups, fresh_lrs[name]):
                g["lr"] = lr_factor * lr0
        elif _is_scheduler(obj):
            freeze_scheduler(obj)
