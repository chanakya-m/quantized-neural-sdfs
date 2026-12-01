"""Bring run folders made under older settings in line with the current ones. Nothing is deleted:
whatever cannot be reused is moved to <runs>_archive/.

    python scripts/migrate_runs.py [--runs runs] [--dry-run]

1. IGR moved to 30k steps (2026-10-23). For every folder in <runs>/igr/:
  - a step snapshot (config.json has "snapshot_of", from the dropped 30k-vs-100k experiment) is moved to
    <runs>_archive/igr/;
  - a run whose config.json has a different step count than IGR's current default:
      * unfinished and not yet past the new step count: config.json is updated and training continues
        (the learning-rate schedule does not depend on the total, so nothing is lost);
      * otherwise (finished, or already past it): moved to <runs>_archive/igr/.
2. HeatSDF uses a 128^3 inside/outside grid on sn_phone, sn_table and sn_lamp (2026-10-26). The grid is
   used only in the SDF stage, so a run that has finished only the heat stage keeps it: config.json is
   updated (an SDF-stage checkpoint made with 64^3, if any, is archived). A finished 64^3 run is archived.
Safe to run any number of times and from several machines (run/common.sh runs it before every step).
"""
import argparse
import fcntl
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsdfq.methods import get_method  # noqa: E402


def resume_step(d: Path):
    p = d / "resume_main.pt"
    if not p.exists():
        return 0
    return torch.load(p, map_location="cpu", weights_only=False)["step"]


HEATSDF_GRID = {"sn_phone_50000": 128, "sn_table_50000": 128, "sn_lamp_50000": 128}


def archive(d: Path, archive_root: Path, dry: bool) -> str:
    dst = archive_root / d.parent.name / d.name
    k = 2
    while dst.exists():
        dst = archive_root / d.parent.name / f"{d.name}_{k}"
        k += 1
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
    return f"moved to {dst}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.runs.is_dir():
        return
    real = args.runs.resolve()  # runs/ may be a symlink (e.g. to a network drive)
    archive_root = real.parent / f"{real.name}_archive"
    steps = get_method("igr").default_config()["steps"]

    lock = open(real / ".migrate.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
    except OSError:
        pass  # filesystem without locks; every step below is idempotent
    migrate_heatsdf(args.runs / "heatsdf", archive_root, args.dry_run)
    igr = args.runs / "igr"
    for d in sorted(p for p in igr.iterdir() if p.is_dir()) if igr.is_dir() else []:
        try:
            c = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            continue
        if c.get("qat"):
            continue  # QAT runs carry the extended step count; their source run decides
        if c.get("snapshot_of"):
            print(f"[migrate] igr/{d.name}: step snapshot; {archive(d, archive_root, args.dry_run)}")
            continue
        old = c["cfg"].get("steps")
        if old == steps:
            continue
        done = (d / "ckpt.pt").exists()
        at = resume_step(d)
        if not done and at <= steps:
            if not args.dry_run:
                c["cfg"]["steps"] = steps
                c["cfg"]["snapshots"] = []
                tmp = d / "config.json.tmp"
                tmp.write_text(json.dumps(c, indent=1))
                tmp.replace(d / "config.json")
            print(f"[migrate] igr/{d.name}: at step {at} of {old}; continues to {steps}")
        else:
            what = "finished" if done else f"at step {at}"
            print(f"[migrate] igr/{d.name}: {old}-step run, {what}; {archive(d, archive_root, args.dry_run)}")



def migrate_heatsdf(root: Path, archive_root: Path, dry: bool):
    for name, box in HEATSDF_GRID.items():
        d = root / name
        try:
            c = json.loads((d / "config.json").read_text())
        except (OSError, ValueError):
            continue
        if c["cfg"].get("box_count") == box:
            continue
        if (d / "ckpt.pt").exists():
            print(f"[migrate] heatsdf/{name}: finished with a {c['cfg'].get('box_count')}^3 grid; "
                  f"{archive(d, archive_root, dry)}")
            continue
        sdf = d / "resume_sdf.pt"
        if sdf.exists() and not dry:
            dst = archive_root / "heatsdf" / f"{name}_resume_sdf_box{c['cfg'].get('box_count')}.pt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(sdf), str(dst))
        if not dry:
            c["cfg"]["box_count"] = box
            tmp = d / "config.json.tmp"
            tmp.write_text(json.dumps(c, indent=1))
            tmp.replace(d / "config.json")
        print(f"[migrate] heatsdf/{name}: grid {box}^3 from now on (heat stage kept)")


if __name__ == "__main__":
    main()
