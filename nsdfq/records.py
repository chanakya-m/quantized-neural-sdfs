"""Results are one JSON object per line: one row per
method x shape x density x tag x bits x scheme.

Each run directory has its own results.jsonl, so parallel jobs never write to the
same file. `load_results()` gathers them into one DataFrame.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import pandas as pd
import torch

RESULTS = Path("results/results.jsonl")
RUN_RESULTS = "results.jsonl"  # file name inside each run directory


def environment() -> dict:
    return {
        "host": platform.node(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def append(row: dict, path: Path = RESULTS) -> None:
    """Append one row and flush it to disk, so a crash loses at most the row being written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_rows(path: Path) -> list[dict]:
    """All complete rows of a results file. A half-written last line (crash mid-write) is skipped."""
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def load_results(*sources) -> pd.DataFrame:
    """Rows from results files and/or directories (searched recursively for results.jsonl).
    Default: every run under runs/."""
    files = []
    for src in sources or ("runs",):
        src = Path(src)
        files += sorted(src.rglob(RUN_RESULTS)) if src.is_dir() else [src]
    rows = [r for f in files for r in read_rows(f)]
    # A configuration evaluated twice (e.g. an evaluation resumed after a crash) keeps its last row.
    last = {}
    for r in rows:
        last[(r.get("run"), r.get("bits"), r.get("scheme"))] = r
    rows = list(last.values())
    return pd.json_normalize(rows) if rows else pd.DataFrame()
