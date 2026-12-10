#!/usr/bin/env python3
"""Display ambient and all diffuse training targets in one unlabeled PNG row."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

# Allow execution from the project root or tools/ without installing the package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from visualize_ambient_training_sweep import read_linear_exr, training_display
from tokenlight_flux.config import load_config
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", type=Path, help="component folder or its ambient.exr")
    parser.add_argument("output", type=Path, help="output horizontal PNG contact sheet")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/train.yaml")
    parser.add_argument("--dark", type=Path, help="override matching dark.exr")
    parser.add_argument("--metadata", type=Path, help="override component metadata.json")
    return parser.parse_args()


def resolve_diffuse_path(value: str, folder: Path, dataset_root: Path) -> Path:
    # Prefer the supplied component, including copies moved from another machine.
    normalized = value.replace("\\", "/")
    local_path = folder / "diffuse" / normalized.rsplit("/", 1)[-1]
    if local_path.is_file():
        return local_path
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [dataset_root / path, folder / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot locate diffuse component: {value}; local candidate: {local_path}")


def main() -> None:
    args = parse_args()
    component = args.component.expanduser().resolve()
    ambient_path = component / "ambient.exr" if component.is_dir() else component
    folder = ambient_path.parent
    dark_path = args.dark.expanduser().resolve() if args.dark else folder / "dark.exr"
    metadata_path = args.metadata.expanduser().resolve() if args.metadata else folder / "metadata.json"
    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("output must end with .png")
    config = load_config(args.config)
    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    entries = metadata.get("diffuse", [])
    if len(entries) < 2:
        raise ValueError("global_diffuse training requires at least two metadata.diffuse entries")
    if any(not math.isfinite(float(entry["level"])) for entry in entries):
        raise ValueError("diffuse levels must be finite")
    entries = sorted(entries, key=lambda entry: float(entry["level"]))

    ambient = read_linear_exr(ambient_path)
    dark = read_linear_exr(dark_path)
    if ambient.shape != dark.shape:
        raise ValueError(f"ambient/dark shape mismatch: {ambient.shape} != {dark.shape}")
    sheet = Image.new("RGB", ((len(entries) + 1) * resolution, resolution))
    sheet.paste(training_display(ambient, resolution, exposure), (0, 0))
    layout = [{"kind": "ambient", "path": str(ambient_path)}]
    dataset_root = Path(config["paths"]["dataset_root"]).expanduser()
    for index, entry in enumerate(entries, start=1):
        path = resolve_diffuse_path(entry["path"], folder, dataset_root)
        diffuse = read_linear_exr(path)
        if diffuse.shape != ambient.shape:
            raise ValueError(f"diffuse/ambient shape mismatch: {path}: {diffuse.shape} != {ambient.shape}")
        # Same linear-space composition and display preprocessing as the dataset.
        target = ambient + diffuse - dark
        sheet.paste(training_display(target, resolution, exposure), (index * resolution, 0))
        layout.append({"kind": "diffuse", "level": float(entry["level"]),
                       "size": entry.get("size"), "path": str(path)})

    report = {"ambient": str(ambient_path), "dark": str(dark_path),
              "metadata": str(metadata_path), "output": str(output),
              "layout": layout, "formula": "ambient + diffuse - dark",
              "resolution": resolution, "exposure": exposure, "model_inference": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    output.with_suffix(".png.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
