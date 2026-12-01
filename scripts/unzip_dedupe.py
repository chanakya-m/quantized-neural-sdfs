"""Unpack download zips into a fresh folder, hard-linking every file that is byte-identical to the same path
in an older local copy instead of writing it again (saves the space of everything that did not change).

    python scripts/unzip_dedupe.py <out_dir> <zip> [<zip> ...] --ref <dir> [--ref <dir> ...]
"""
import argparse, os, shutil, sys, zipfile
from pathlib import Path

def same(zf, info, path):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    with zf.open(info) as a, open(path, "rb") as b:
        while True:
            x = a.read(1 << 20); y = b.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path); ap.add_argument("zips", nargs="+", type=Path)
ap.add_argument("--ref", action="append", type=Path, default=[])
a = ap.parse_args()
linked = written = lb = wb = 0
for z in a.zips:
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                sys.exit(f"unsafe path in zip: {rel}")
            dst = a.out / rel
            if dst.exists():
                continue                      # one file is never split over two zips; keep the first copy
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = next((r / rel for r in a.ref if same(zf, info, r / rel)), None)
            if src is not None:
                os.link(src, dst); linked += 1; lb += info.file_size
            else:
                with zf.open(info) as s, open(dst, "wb") as d:
                    shutil.copyfileobj(s, d, 1 << 20)
                written += 1; wb += info.file_size
    print(f"{z.name}: linked {linked} ({lb/1e9:.2f} GB), written {written} ({wb/1e9:.2f} GB) so far", flush=True)
