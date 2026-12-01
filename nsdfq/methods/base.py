"""Uniform interface every method adapter implements.

    method = get_method("igr")
    model = method.train(points, normals, cfg, device, run)   # -> CanonicalSDF
    sdf = model(xyz)                                          # (N, 3) -> (N,)

`CanonicalSDF` wraps the method's own network (`.net`). Its forward pass takes
canonical-frame points, maps them into whatever frame the method uses
internally, and rescales the output back to canonical distance units. That
keeps distances, gradients and the Eikonal residual comparable across
methods. Only `.net`'s parameters are quantized; the frame transform is a
buffer, not a weight.

`Run` gives every training loop the same logging, periodic checkpoints and
resume-after-interruption behaviour, so a preempted cloud machine loses at
most a few minutes of work.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class CanonicalSDF(nn.Module):
    def __init__(self, net: nn.Module, in_scale: float = 1.0, out_scale: float = 1.0,
                 in_offset=(0.0, 0.0, 0.0), sign: float = 1.0):
        """f_canonical(x) = sign * out_scale * net((x - in_offset) * in_scale).

        For an exact SDF in the method's frame, out_scale = 1 / in_scale keeps
        the result an exact SDF in the canonical frame.
        """
        super().__init__()
        self.net = net
        self.register_buffer("in_offset", torch.tensor(in_offset, dtype=torch.float32))
        self.register_buffer("in_scale", torch.tensor(float(in_scale)))
        self.register_buffer("out_scale", torch.tensor(float(sign * out_scale)))

    def set_frame(self, in_offset, in_scale, sign=1.0):
        self.in_offset.copy_(torch.as_tensor(in_offset, dtype=torch.float32))
        self.in_scale.fill_(float(in_scale))
        self.out_scale.fill_(float(sign) / float(in_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net((x - self.in_offset) * self.in_scale)
        return (y.reshape(x.shape[0], -1)[:, 0]) * self.out_scale


class State:
    """Holds plain values (loss weights, sampling grids, counters) so Run can checkpoint them."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def state_dict(self):
        return dict(self.__dict__)

    def load_state_dict(self, d):
        self.__dict__.update(d)


def _rng_state():
    s = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        s["mps"] = torch.mps.get_rng_state()
    return s


def _set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    if "mps" in s and torch.backends.mps.is_available():
        torch.mps.set_rng_state(s["mps"])


class Run:
    """Logging plus periodic checkpointing and resume for one training run.

    Training loops call, per stage:
        start = run.resume("main", model=model, opt=opt, ...)   # 0 on a fresh run
        for step in range(start + 1, total + 1):
            ...
            run.log(step, total, loss=...)                       # only on log steps
            run.maybe_save("main", step, model=model, opt=opt, ...)
        run.finish_stage("main", total, model=model, ...)

    When training ends, cleanup() renames each resume_<stage>.pt to final_<stage>.pt: the
    complete end-of-training state, which QAT fine-tuning starts from.

    QAT mode (qat={"bits", "scheme", "lr_factor"}): the run directory must already hold the
    starting state as resume_<stage>.pt files. resume() then switches the SDF network to
    fake-quantized weights, sets a constant learning rate and freezes LR schedulers (nsdfq/qat.py).
    With qat["control"] = True the weights stay in full precision (same steps and learning rate):
    the control that separates the effect of the quantizer from that of the extra training.
    """

    def __init__(self, out_dir: str | Path | None = None, log_every: int = 500,
                 save_every_s: float = 600.0, qat: dict | None = None):
        self.out_dir = Path(out_dir) if out_dir else None
        self.qat = qat
        self.log_every = log_every
        self.save_every_s = save_every_s
        self.rows: list[dict] = []
        self.t0 = time.time()
        self.elapsed_before = 0.0  # training seconds from before a resume
        self._last_save = time.time()
        self.snapshot_fn = None  # set by scripts/train.py: (step, model) -> writes a run dir

    # -- logging --
    def is_log_step(self, step: int, total: int) -> bool:
        return step % self.log_every == 0 or step == total or step == 1

    def log(self, step: int, total: int, stage: str = "", **terms):
        row = {"stage": stage, "step": step, "elapsed_s": round(self.elapsed(), 2)}
        row.update({k: float(v) for k, v in terms.items()})
        self.rows.append(row)
        parts = " ".join(f"{k}={v:.4g}" for k, v in row.items() if k not in ("stage", "step", "elapsed_s"))
        tag = f"{stage} " if stage else ""
        print(f"[{tag}{step:>7d}/{total}] {row['elapsed_s']:>8.1f}s  {parts}", flush=True)

    def elapsed(self) -> float:
        return self.elapsed_before + (time.time() - self.t0)

    # -- checkpointing --
    def _path(self, stage):
        return self.out_dir / f"resume_{stage}.pt" if self.out_dir else None

    def save(self, stage: str, step: int, done: bool = False, **objs):
        p = self._path(stage)
        if p is None:
            return
        blob = {
            "step": step, "done": done, "rng": _rng_state(), "rows": self.rows,
            "elapsed": self.elapsed(),
            "objs": {k: v.state_dict() for k, v in objs.items()},
        }
        tmp = p.with_suffix(".tmp")
        torch.save(blob, tmp)
        os.replace(tmp, p)  # atomic: a crash mid-write never corrupts the last good checkpoint
        self._last_save = time.time()

    def maybe_save(self, stage: str, step: int, **objs):
        if self.out_dir and time.time() - self._last_save >= self.save_every_s:
            self.save(stage, step, **objs)

    def snapshot(self, step: int, model):
        """Save an evaluation-ready copy of the model at this step (a method's `snapshots` config)."""
        if self.snapshot_fn is not None:
            self.snapshot_fn(step, model)

    def finish_stage(self, stage: str, step: int, **objs):
        self.save(stage, step, done=True, **objs)

    def resume(self, stage: str, **objs) -> int:
        """Load a stage checkpoint if one exists; return the step to continue from (0 if fresh)."""
        p = self._path(stage)
        if p is None or not p.exists():
            if self.qat:
                raise FileNotFoundError(f"QAT run has no starting state {p}; copy the trained run's "
                                        "final_*.pt files there as resume_*.pt (scripts/train.py --qat-from)")
            return 0
        blob = torch.load(p, map_location="cpu", weights_only=False)
        fresh_lrs = {k: [g["lr"] for g in v.param_groups] for k, v in objs.items()
                     if isinstance(v, torch.optim.Optimizer)}
        for k, v in objs.items():
            if k in blob["objs"]:
                v.load_state_dict(blob["objs"][k])
        if self.qat:
            from ..qat import prepare_objects
            prepare_objects(objs, fresh_lrs, self.qat["bits"], self.qat["scheme"], self.qat["lr_factor"],
                            control=self.qat.get("control", False))
        _set_rng_state(blob["rng"])
        self.rows = blob["rows"]
        self.elapsed_before = blob["elapsed"]
        self.t0 = time.time()
        print(f"resumed stage {stage!r} at step {blob['step']} (done={blob['done']})", flush=True)
        return blob["step"]

    def cleanup(self):
        """Keep the end-of-training state of each stage as final_<stage>.pt (QAT starts from it)."""
        if self.out_dir:
            for p in self.out_dir.glob("resume_*.pt"):
                os.replace(p, p.with_name(p.name.replace("resume_", "final_", 1)))


class Method:
    name: str = "base"
    eikonal_role: str = ""  # one-line description of how the loss uses the Eikonal term

    def default_config(self) -> dict:
        raise NotImplementedError

    def smoke_overrides(self) -> dict:
        """Tiny settings that still exercise every code path (every stage, schedule and branch)."""
        raise NotImplementedError

    def build(self, cfg: dict) -> CanonicalSDF:
        """An untrained model with the right architecture, used to load checkpoints."""
        raise NotImplementedError

    def train(self, points, normals, cfg: dict, device, run: Run) -> CanonicalSDF:
        raise NotImplementedError

    def extend_last_stage(self, cfg: dict, frac: float) -> dict:
        """Config overrides that lengthen the final training stage by `frac` (used for QAT).
        Loss-weight schedules must be constant over the added steps."""
        raise NotImplementedError

    def config(self, overrides: dict | None = None) -> dict:
        cfg = dict(self.default_config())
        for k, v in (overrides or {}).items():
            if k not in cfg:
                raise KeyError(f"{self.name}: unknown config key {k!r}")
            if isinstance(cfg[k], float) and isinstance(v, int) and not isinstance(v, bool):
                v = float(v)
            if isinstance(cfg[k], tuple) and isinstance(v, list):
                v = tuple(v)
            if cfg[k] is not None and type(v) is not type(cfg[k]):
                raise TypeError(f"{self.name}.{k}: expected {type(cfg[k]).__name__}, got {v!r}")
            cfg[k] = v
        return cfg


def gradient(y: torch.Tensor, x: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    (g,) = torch.autograd.grad(y, x, torch.ones_like(y), create_graph=create_graph)
    return g


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


_REGISTRY: dict[str, Method] = {}


def register(cls):
    _REGISTRY[cls.name] = cls()
    return cls


def get_method(name: str) -> Method:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; known: {sorted(_REGISTRY)}") from None


def all_methods() -> list[str]:
    return sorted(_REGISTRY)
