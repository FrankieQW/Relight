#!/usr/bin/env python3
"""Run an ambient-scale sweep from a linear EXR or display-ready PNG image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from PIL import Image

from tokenlight_flux.config import load_config
from tokenlight_flux.dataset import load_condition_image
from tokenlight_flux.infer import generate_tokenlight_image, load_tokenlight_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use a TokenLight FLUX LoRA checkpoint to control ambient illumination"
    )
    parser.add_argument("source", type=Path, help="input linear EXR or display-ready PNG path")
    parser.add_argument("lora_directory", type=Path, help="LoRA/best_checkpoint/final directory")
    parser.add_argument("output", type=Path, help="output image path, normally .png")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train.yaml",
        help="training configuration used by this checkpoint",
    )
    parser.add_argument("--steps", type=int, help="inference step override")
    parser.add_argument("--guidance-scale", type=float, help="guidance scale override")
    parser.add_argument("--seed", type=int, help="random seed override")
    parser.add_argument("--cpu-offload", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    lora_directory = args.lora_directory.expanduser().resolve()
    output = args.output.expanduser().resolve()
    config = args.config.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in {".exr", ".png"}:
        raise ValueError(f"source must be an EXR or PNG file: {source}")
    if not lora_directory.is_dir():
        raise NotADirectoryError(lora_directory)
    if not config.is_file():
        raise FileNotFoundError(config)

    loaded_config = load_config(config)
    resolution = int(loaded_config["data"]["resolution"])
    exposure = float(loaded_config["data"]["exposure"])
    steps = int(args.steps if args.steps is not None else loaded_config["infer"]["steps"])
    guidance = float(
        args.guidance_scale
        if args.guidance_scale is not None
        else loaded_config["infer"]["guidance_scale"]
    )
    seed = int(args.seed if args.seed is not None else loaded_config["infer"]["seed"])
    # The shared loader tone-maps linear EXR, but only crops/resizes PNG RGB.
    condition = load_condition_image(source, resolution, exposure)
    pipeline, schema, dtype, model_path, loaded_lora_path = load_tokenlight_runtime(
        loaded_config,
        lora_directory,
        cpu_offload=args.cpu_offload,
    )

    scales = [0.2,0.525,0.85,1.175,1.5]
    # scales = [0,0.375,0.75,1.125,1.5]
    images = [condition]
    for scale in scales:
        images.append(
            generate_tokenlight_image(
                pipeline,
                schema,
                dtype,
                condition,
                task="ambient_scale",
                control={"scale": scale},
                resolution=resolution,
                steps=steps,
                guidance_scale=guidance,
                seed=seed,
                cpu_offload=args.cpu_offload,
            )
        )

    widths, heights = zip(*((image.width, image.height) for image in images))
    sheet = Image.new("RGB", (sum(widths), max(heights)))
    x = 0
    for image in images:
        sheet.paste(image.convert("RGB"), (x, 0))
        x += image.width
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)

    metadata = {
        "base_model": str(model_path),
        "lora": str(loaded_lora_path),
        "source": str(source),
        "source_format": source.suffix.lower().lstrip("."),
        "source_preprocessing": (
            "linear_exposure_reinhard" if source.suffix.lower() == ".exr"
            else "display_rgb_crop_resize"
        ),
        "exposure_applied": source.suffix.lower() == ".exr",
        "output": str(output),
        "layout": ["original", *[f"ambient_scale={scale:g}" for scale in scales]],
        "scales": scales,
        "seed": seed,
        "steps": steps,
        "guidance_scale": guidance,
        "resolution": resolution,
        "exposure": exposure,
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
