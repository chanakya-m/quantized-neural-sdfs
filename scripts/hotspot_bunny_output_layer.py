"""Check of the results.tex "Output layer" paragraph: HotSpot bunny (50k, default seed), last Linear layer.

    PYTHONPATH=. python scripts/hotspot_bunny_output_layer.py
Prints the output-weight range, the 8-bit step per scheme, how many weights round up/down, and the change of f
(f_q - f) on ground-truth surface samples, with all layers quantized and with only the output layer quantized.
Writes results/hotspot_bunny_output_layer.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load_run  # noqa: E402
from nsdfq.data import get_shape  # noqa: E402
from nsdfq.quantize import fake_quant, quantize_state_dict  # noqa: E402

RUN = ROOT / "runs_1123/runs/hotspot/bunny_50000"
L = []


def p(s=""):
    print(s); L.append(s)


def main():
    torch.manual_seed(0)
    ckpt, model = load_run(RUN, "cpu")
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}  # state_dict() returns live references
    out = [k for k, t in sd.items() if t.ndim >= 2 and k.endswith("weight") and t.shape[0] == 1]
    p(f"run {RUN.relative_to(ROOT)}  output layer (quadratic neuron) weights {out}")
    for k in out:
        w = sd[k].double()
        p(f"  {k}: n {w.numel()} min {w.min():.4f} max {w.max():.4f} mean {w.mean():.4f} std {w.std():.5f}"
          f"  bias {sd[k.replace('weight', 'bias')].item():.4f}")
    last = out[0]  # lin1: the term whose weights are all near -1
    w = sd[last].double()
    pts, _ = get_shape("bunny").ground_truth()
    x = torch.tensor(pts[:20000], dtype=torch.float32)
    with torch.no_grad():
        f0 = model(x).squeeze(-1).double()
    for bits in (8, 6, 4):
        for scheme in ("per_tensor", "per_channel"):
            wq, _, scale = fake_quant(sd[last], bits, scheme == "per_channel")
            d = (wq.double() - w)
            step = float(scale.reshape(-1)[0])
            res = {}
            outq = {k: fake_quant(sd[k], bits, scheme == "per_channel")[0] for k in out}
            for lab, q in [("all layers", quantize_state_dict(sd, bits, scheme)[0]),
                           ("output only", {**sd, **outq}), ("lin1 only", {**sd, last: wq})]:
                model.load_state_dict(q)
                with torch.no_grad():
                    df = model(x).squeeze(-1).double() - f0
                res[lab] = df
            model.load_state_dict(sd)
            p(f"  {bits} {scheme:11s} lin1 step {step:.5f}; lin1 weights rounded up {(d > 0).sum().item()}, down "
              f"{(d < 0).sum().item()}, sum of lin1 weight errors {d.sum():+.4f}")
            p("      f_q-f on surface samples: " + ";  ".join(
                f"{k} mean {v.mean():+.5f} std {v.std():.5f} offset share {v.mean()**2 / (v**2).mean():.2f}"
                for k, v in res.items()))
    (ROOT / "results" / "hotspot_bunny_output_layer.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
