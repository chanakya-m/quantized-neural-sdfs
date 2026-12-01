"""Summarise results/tracing_cap.jsonl (scripts/trace_cap_check.py) into results/tracing_checks.{txt,csv}.

    python scripts/tracing_checks_summary.py

Per method and setting: how tunnelling rays end (stepped past part of the surface and hit later, left the box,
or ran out of steps). A ray that never reaches the step cap ends the same way under any larger cap, so a cap
fraction of zero means a larger cap cannot change the tunnelling figure.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nsdfq.records import read_rows  # noqa: E402

rows = pd.DataFrame(read_rows(ROOT / "results" / "tracing_cap.jsonl"))
rows = rows.drop_duplicates(["run", "bits", "scheme", "cap"], keep="last")
cols = ["tunnel_frac", "overshoot_frac", "exited_frac", "cap_frac", "early_frac", "steps_p99_own"]
pct = rows.copy()
for c in cols[:-1]:
    pct[c] = 100 * pct[c]
pct.to_csv(ROOT / "results" / "tracing_checks.csv", index=False)
lines = ["Tunnelling split (% of rays with a crossing of the field), step cap 256; per model, then medians.", ""]
lines.append(pct[["method", "shape", "bits", "scheme", "cap"] + cols].round(2).to_string(index=False))
lines.append("")
g = pct.groupby(["method", "bits", "scheme"])[cols].median().round(2)
g["n"] = pct.groupby(["method", "bits", "scheme"]).size()
lines.append(g.to_string())
lines.append("")
lines.append(f"max cap fraction over all rows: {pct.cap_frac.max():.4f}%; max exited fraction: {pct.exited_frac.max():.3f}%")
(ROOT / "results" / "tracing_checks.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
