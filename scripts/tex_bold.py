"""Bold the best value per column in generated LaTeX table rows.

Rows are lines with cells joined by " & " and ending in "\\\\". Lines without "&" (rules, group headers) are
kept as they are and \\midrule starts a new group, so the best value is chosen within each group. Values are
compared as displayed, which makes ties (equal printed values) all bold.

rules maps a column index to "min", "max" or "one" (closest to 1, for ratios to full precision).
only, if given, restricts the candidates to rows whose label cell (column label_col) is in it.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

NUM = re.compile(r"^\$?(-?[\d.]+)(?:\\times10\^\{(-?\d+)\})?\$?$")


def _value(cell: str):
    m = NUM.match(cell.strip().replace("{,}", "").replace("\\%", ""))
    if not m:
        return None
    v = float(m.group(1))
    return v * 10 ** int(m.group(2)) if m.group(2) else v


def _score(v, how):
    return {"min": v, "max": -v, "one": abs(math.log(v)) if v > 0 else math.inf}[how]


def bold_rows(text: str, rules: dict, only=None, label_col=1) -> str:
    text = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", text)  # idempotent: drop earlier bolding
    lines = text.rstrip("\n").split("\n")
    groups, cur = [], []
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("\\midrule"):
            groups.append(cur)
            cur = []
        elif "&" in ln:
            cur.append(i)
    groups.append(cur)
    cells = {i: lines[i].rstrip().removesuffix("\\\\").split(" & ") for g in groups for i in g}
    for g in groups:
        cand = [i for i in g if only is None or cells[i][label_col].strip() in only]
        for col, how in rules.items():
            vals = {i: _value(cells[i][col]) for i in cand if col < len(cells[i])}
            vals = {i: v for i, v in vals.items() if v is not None}
            if len(vals) < 2:
                continue
            best = min(_score(v, how) for v in vals.values())
            for i, v in vals.items():
                if _score(v, how) == best:
                    cells[i][col] = f"\\textbf{{{cells[i][col].strip()}}}"
    for i, c in cells.items():
        lines[i] = " & ".join(c) + "\\\\"
    return "\n".join(lines) + "\n"


# The overestimation columns (10, 11) stay plain: a low share can come from a field that underestimates.
FP32_RULES = {3: "min", 4: "max", 5: "max", 6: "min", 7: "min", 8: "min", 9: "min"}  # column 1 = size (KiB)
DEGRADATION_RULES = {c: "one" for c in range(1, 10)}
QAT_RULES = {3: "min", 4: "max", 5: "min", 6: "min"}  # column 2 = size (KiB), not bolded
QAT_ONLY = {"PTQ 4-bit", "QAT 4-bit"}


def bold_file(path, rules, **kw):
    p = Path(path)
    p.write_text(bold_rows(p.read_text(), rules, **kw))


if __name__ == "__main__":
    import sys
    tables = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/tables")
    bold_file(tables / "fp32.tex", FP32_RULES)
    bold_file(tables / "degradation.tex", DEGRADATION_RULES)
    bold_file(tables / "qat.tex", QAT_RULES, only=QAT_ONLY)
