"""Rebuild the diffuse and AIN World deltas from a legacy backup in Blender."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render_assets as renderer

RECOVERED = "world_on_minus_world_off_offline_denoised_v2"
SOURCE_DEFINITION = "world_on_minus_world_off"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    temporary = path.with_name(f".{path.name}.diffuse-repair.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)


def set_definition(row):
    row["ambient_diffuse_definition"] = RECOVERED
    row["passes"]["definition"]["ambient_diffuse_irradiance"] = "processed_diffuse_over_reference_albedo"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("backup", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--probe-output", type=Path)
    parser.add_argument("--scene", action="append")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root, backup = args.dataset.resolve(), args.backup.resolve()
    if root == backup or not backup.is_dir() or not root.is_dir():
        parser.error("dataset and backup must be distinct existing directories")
    if args.scene and args.probe_output is None:
        parser.error("--scene is only supported with --probe-output")
    target = args.probe_output.resolve() if args.probe_output else root
    if args.probe_output and (target == root or target.is_relative_to(root)
                              or target == backup or target.is_relative_to(backup)):
        parser.error("probe output must be separate from both inputs")
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".diffuse-repair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repair(root, backup, target, args)


def repair(root, backup, target, args):
    split_names = ("train.jsonl", "validation.jsonl", "test.jsonl")
    manifests = {
        name: [json.loads(line) for line in (root / "manifests" / name).read_text().splitlines() if line]
        for name in split_names
    }
    rows = [row for split in manifests.values() for row in split]
    if args.scene:
        rows = [row for row in rows if row["id"] in args.scene]
        if len(rows) != len(set(args.scene)):
            raise ValueError("One or more requested views are absent")
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct manifest view IDs")

    jobs = []
    for row in rows:
        path_d = Path(row["ambient_diffuse"])
        metadata_path = path_d.with_name("metadata.json")
        metadata = load_json(root / metadata_path)
        legacy_metadata = load_json(backup / metadata_path)
        if legacy_metadata["ambient_diffuse_definition"] != SOURCE_DEFINITION:
            raise ValueError(f"{row['id']}: backup does not contain original D")
        passes = metadata["passes"]
        if passes["definition"]["irradiance"] != "cycles_diffuse_direct_plus_indirect_recovered_v2":
            raise ValueError(f"{row['id']}: expected the previously repaired AIN")
        if (legacy_metadata["ambient_diffuse"] != str(path_d)
                or metadata["ambient_diffuse"] != str(path_d)
                or passes["irradiance"] != row["passes"]["irradiance"]):
            raise ValueError(f"{row['id']}: inconsistent pass paths")
        jobs.append((row, metadata, metadata_path, path_d))

    start = time.monotonic()
    for count, (row, metadata, metadata_path, path_d) in enumerate(jobs, 1):
        if metadata["ambient_diffuse_definition"] == RECOVERED and args.probe_output is None:
            set_definition(row)
            continue
        passes = metadata["passes"]
        ambient = renderer.read_linear_image(root / metadata["ambient"])
        diffuse = renderer.read_linear_image(backup / path_d)
        albedo = renderer.read_linear_image(root / passes["albedo"])
        normal = renderer.read_linear_image(root / passes["normal_camera"])
        valid = renderer.read_linear_image(root / passes["valid_mask"])[..., 0] > 0.5
        if any(image.shape != ambient.shape or not np.isfinite(image).all()
               for image in (ambient, diffuse, albedo, normal)):
            raise ValueError(f"{row['id']}: inconsistent or nonfinite passes")
        if (ambient < 0).any():
            raise ValueError(f"{row['id']}: negative ambient cannot bound D")
        with TemporaryDirectory(prefix="diffuse_repair_", dir=args.work_dir) as work:
            clean = renderer.denoise_diffuse_layers(
                {"diffuse": diffuse}, albedo, normal, work, args.threads,
            )["diffuse"]
        fixed = np.minimum(clean, ambient)
        if not np.isfinite(fixed).all() or (fixed < 0).any() or (fixed > ambient).any():
            raise ValueError(f"{row['id']}: invalid corrected D")
        eps = float(passes["definition"]["eps"])
        irradiance = renderer.irradiance_from_diffuse(fixed, albedo, valid, eps)
        for path, array in ((path_d, fixed), (Path(passes["irradiance"]["ambient_diffuse"]), irradiance)):
            output = target / path
            temporary = output.with_name(f".{output.stem}.diffuse-repair.exr")
            renderer.save_linear_image(temporary, array)
            os.replace(temporary, output)
        set_definition(row)
        set_definition(metadata)
        write_json(target / metadata_path, json.dumps(metadata, indent=2) + "\n")
        if count == 1 or count % 25 == 0 or count == len(jobs):
            print(f"DIFFUSE {count}/{len(jobs)} elapsed={time.monotonic()-start:.1f}s", flush=True)
    for name, split in manifests.items():
        selected = [row for row in split if row["ambient_diffuse_definition"] == RECOVERED]
        if args.probe_output is None and len(selected) != len(split):
            raise ValueError(f"{name}: unrepaired views remain")
        if selected:
            path = target / "manifests" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, "".join(json.dumps(row) + "\n" for row in selected))
    print("DIFFUSE migration complete, manifests published", flush=True)


if __name__ == "__main__":
    main()
