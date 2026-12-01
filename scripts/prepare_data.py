"""Normalize source meshes and write GT samples and training point clouds.

    python scripts/prepare_data.py data/raw/stanford/*.obj
    python scripts/prepare_data.py --all          # every mesh under data/raw/

A shape that is already prepared from the same source file is skipped (use --force to redo).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsdfq.data import DEFAULT_DENSITIES, DEFAULT_N_GT, _sha256, get_shape, prepare_shape  # noqa: E402
from nsdfq.metrics import sampling_floor  # noqa: E402

MESH_SUFFIXES = {".obj", ".ply", ".stl", ".off"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="*")
    ap.add_argument("--all", action="store_true", help="every mesh file under data/raw/")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--densities", type=int, nargs="+", default=list(DEFAULT_DENSITIES))
    ap.add_argument("--n-gt", type=int, default=DEFAULT_N_GT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meshes = list(args.meshes)
    if args.all:
        meshes += sorted(str(p) for p in Path("data/raw").rglob("*") if p.suffix.lower() in MESH_SUFFIXES)
    if not meshes:
        ap.error("give mesh files or --all")
    for p in meshes:
        name = Path(p).stem
        meta = Path(args.out) / name / "meta.json"
        if meta.exists() and (Path(args.out) / name / "floor.json").exists() and not args.force:
            if json.loads(meta.read_text())["source_sha256"] == _sha256(Path(p)):
                print(f"{name:10s} already prepared; skipping")
                continue
            sys.exit(f"{name}: prepared from a different file than {p}; use --force to replace it")
        root = prepare_shape(name, p, args.out, args.densities, args.n_gt, args.seed)
        shape = get_shape(name, args.out)
        gt_pts, gt_nrm = shape.ground_truth()
        floor = sampling_floor(shape.mesh(), gt_pts, gt_nrm)
        (root / "floor.json").write_text(json.dumps(floor, indent=2))
        m = shape.meta
        print(f"{name:10s} faces={m['n_faces']:>7d} watertight={m['watertight']!s:5s} "
              f"components={m['n_components']} area={m['area']:.3f} "
              f"floor cd_l1={floor['cd_l1']:.2e} nc={floor['normal_consistency']:.4f}")


if __name__ == "__main__":
    main()
