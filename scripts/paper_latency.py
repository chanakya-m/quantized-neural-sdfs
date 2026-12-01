"""Latency table for the paper from scripts/benchmark_latency.py output.

    python scripts/paper_latency.py results/latency_cpu.json [runs/latency_cuda.json ...]

One block of rows per device. Writes paper/tables/latency.tex and prints the numbers quoted in the text.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["igr", "steik", "nsh", "hotspot", "neatsdf", "heatsdf"]
NAME = {"igr": "IGR w/o normals", "steik": "StEik", "nsh": "NSH", "hotspot": "HotSpot", "neatsdf": "NeatSDF",
        "heatsdf": "HeatSDF"}


def label(d):
    if d["device"] == "cuda":
        return f"GPU ({d.get('gpu') or 'CUDA'})"
    proc = "Apple M2" if d.get("processor") == "arm" else "x86"
    return f"CPU ({proc}, {d['threads']} threads, {d.get('quant_engine', '')})"


def rows(d):
    out = []
    for m in METHODS:
        r = d["methods"].get(m)
        if not r or "ms" not in r.get("fp32", {}):
            continue
        fp = r["fp32"]
        cells = [f"{fp['ms']:.0f}", f"{r['w8']['ms'] / fp['ms']:.2f}" if "ms" in r.get("w8", {}) else "--"]
        q = r.get("w8a8", {})
        c = r.get("fp32_casts", {})
        if "ms" in q:
            st, sf = q["stages_ms"], fp["stages_ms"]
            conv = st.get("quant", 0) + st.get("dequant", 0)
            cells += [f"{q['ms'] / fp['ms']:.2f}", f"{c['ms'] / fp['ms']:.2f}" if "ms" in c else "--",
                      f"{st['matmul'] / sf['matmul']:.2f}",
                      f"{100 * conv / q['ms']:.0f}\\%"]
        else:
            cells += ["--", "--", "--", "--"]
        cells.append(f"{100 * fp['stages_ms']['other'] / fp['ms']:.0f}\\%")
        out.append(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
    return out


def main():
    lines = []
    for i, f in enumerate(sys.argv[1:]):
        d = json.loads(Path(f).read_text())
        if i:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{label(d)}, {d['points']:,} points}}}}\\\\".replace(",", "{,}"))
        lines += rows(d)
    out = ROOT / "paper" / "tables" / "latency.tex"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
