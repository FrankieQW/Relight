#!/usr/bin/env python3
"""Generate an unlabeled fill-strength sweep from a TokenLight component or RGB PNG.

The supervised task is absolute, not relative: the source is always the original
ambient render and the token is a multiplier of the selected band's full fill
(1.0 = the rendered fill pass, 0.15 = 15% of it). This script sweeps that token.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from visualize_ambient_training_sweep import read_linear_exr, training_display
from tokenlight_flux.config import load_config
from tokenlight_flux.dataset import load_condition_image
from tokenlight_flux.infer import generate_tokenlight_image, load_tokenlight_runtime
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", type=Path, help="component folder, ambient.exr, or display-ready PNG")
    parser.add_argument("lora_directory", type=Path)
    parser.add_argument("output", type=Path, help="output PNG contact sheet")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/train.yaml")
    parser.add_argument(
        "--fill-index",
        type=int,
        help="diffuse/spread_* index (1..5); EXR input defaults to the highest available entry",
    )
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        help="fill multipliers to sweep (1.0 = full pass); default: five points across data.ranges.fill_strength",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    component = args.component.expanduser().resolve()
    ambient_path = component / "ambient.exr" if component.is_dir() else component
    folder = ambient_path.parent
    if not ambient_path.is_file():
        raise FileNotFoundError(ambient_path)
    if ambient_path.suffix.lower() not in {".exr", ".png"}:
        raise ValueError("input must be a component folder, ambient EXR, or PNG")
    is_png = ambient_path.suffix.lower() == ".png"
    config = load_config(args.config)

    entries = []
    if is_png:
        if args.fill_index is None:
            raise ValueError("PNG input requires --fill-index: the fill band cannot be read from a PNG")
        fill_index = int(args.fill_index)
    else:
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        entries = [
            (index, item)
            for index, item in enumerate(metadata.get("diffuse", []))
            if float(item.get("level", 0.0)) > 1e-6
        ]
        if not entries:
            raise ValueError("component must contain at least one non-empty diffuse metadata entry")
        if args.fill_index is None:
            fill_index = max(index for index, _ in entries)
        else:
            fill_index = int(args.fill_index)
            if fill_index not in {index for index, _ in entries}:
                raise ValueError(f"--fill-index {fill_index} is not a usable diffuse entry")

    low, high = (float(value) for value in config["data"]["ranges"]["fill_strength"])
    if args.strengths is None:
        strengths = [round(low + (high - low) * step / 4.0, 6) for step in range(5)]
    else:
        strengths = [float(value) for value in args.strengths]
    if any(not value >= 0.0 for value in strengths):
        raise ValueError("fill strengths must be non-negative")

    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])
    steps = args.steps if args.steps is not None else int(config["infer"]["steps"])
    guidance = args.guidance_scale if args.guidance_scale is not None else float(config["infer"]["guidance_scale"])
    seed = args.seed if args.seed is not None else int(config["infer"]["seed"])
    if steps < 1:
        raise ValueError("steps must be positive")
    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("output must end with .png")

    if is_png:
        condition = load_condition_image(ambient_path, resolution, exposure)
    else:
        ambient = read_linear_exr(ambient_path)
        condition = training_display(ambient, resolution, exposure)

    pipeline, schema, dtype, model_path, lora_path = load_tokenlight_runtime(
        config, args.lora_directory, cpu_offload=args.cpu_offload
    )
    images = [condition]
    for strength in strengths:
        print(f"fill: index={fill_index}, strength={strength:g}", flush=True)
        images.append(generate_tokenlight_image(
            pipeline, schema, dtype, condition,
            task="global_diffuse",
            control={"fill_strength": strength, "fill_index": fill_index},
            resolution=resolution, steps=steps, guidance_scale=guidance,
            seed=seed, cpu_offload=args.cpu_offload,
        ))
    sheet = Image.new("RGB", (sum(image.width for image in images), max(image.height for image in images)))
    offset = 0
    for image in images:
        sheet.paste(image.convert("RGB"), (offset, 0))
        offset += image.width
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    report = {"base_model": str(model_path), "lora": str(lora_path),
              "input": str(ambient_path), "input_format": "png" if is_png else "exr",
              "source_formula": "input PNG" if is_png else "ambient",
              "source_preprocessing": "display_rgb_crop_resize" if is_png else "linear_exposure_reinhard",
              "exposure_applied": not is_png, "fill_index": fill_index,
              "fill_strengths": strengths,
              "layout": ["source", *[f"fill_strength={value:g}" for value in strengths]],
              "output": str(output), "resolution": resolution,
              "image_sizes": [list(image.size) for image in images],
              "exposure": exposure, "steps": steps, "guidance_scale": guidance, "seed": seed}
    output.with_suffix(".png.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
