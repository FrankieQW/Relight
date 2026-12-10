#!/usr/bin/env python3
"""Visualize the exact ambient-scale images constructed by the training dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image

from tokenlight_flux.config import load_config
from tokenlight_flux.dataset import center_crop


SCALES = (0.2,0.525,0.85,1.175,1.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a six-image ambient training-target sweep without model inference"
    )
    parser.add_argument("ambient_exr", type=Path, help="input component ambient.exr")
    parser.add_argument("output", type=Path, help="output horizontal PNG contact sheet")
    parser.add_argument(
        "--dark",
        type=Path,
        help="matching dark.exr; defaults to dark.exr beside ambient.exr",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "train.yaml",
        help="training config supplying resolution and exposure",
    )
    return parser.parse_args()


def read_linear_exr(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".exr":
        raise ValueError(f"expected an EXR image: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"OpenCV cannot read EXR image: {path}")
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError(f"EXR contains NaN or Inf: {path}")
    return image


def training_display(image: np.ndarray, resolution: int, exposure: float) -> Image.Image:
    # This exactly mirrors TokenLightKontextDataset._prepare_image up to its
    # final [-1, 1] conversion, then displays the corresponding [0, 1] image.
    prepared = center_crop(np.maximum(image * float(exposure), 0.0))
    prepared = prepared / (1.0 + prepared)
    if prepared.shape[:2] != (resolution, resolution):
        prepared = cv2.resize(
            prepared,
            (resolution, resolution),
            interpolation=cv2.INTER_AREA,
        )
    pixels = np.clip(prepared * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def main() -> None:
    args = parse_args()
    ambient_path = args.ambient_exr.expanduser().resolve()
    dark_path = (
        args.dark.expanduser().resolve()
        if args.dark is not None
        else ambient_path.with_name("dark.exr")
    )
    output = args.output.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    config = load_config(config_path)
    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])

    ambient = read_linear_exr(ambient_path)
    dark = read_linear_exr(dark_path)
    if ambient.shape != dark.shape:
        raise ValueError(
            f"ambient/dark shape mismatch: {ambient.shape} != {dark.shape}"
        )

    # Dataset formula: source=ambient, target=dark+(ambient-dark)*scale.
    images = [training_display(ambient, resolution, exposure)]
    for scale in SCALES:
        target = dark + (ambient - dark) * float(scale)
        images.append(training_display(target, resolution, exposure))

    sheet = Image.new("RGB", (sum(image.width for image in images), resolution))
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)

    metadata = {
        "ambient": str(ambient_path),
        "dark": str(dark_path),
        "output": str(output),
        "layout": ["ambient", *[f"scale={scale:g}" for scale in SCALES]],
        "scales": list(SCALES),
        "formula": "dark + (ambient - dark) * scale",
        "resolution": resolution,
        "exposure": exposure,
        "model_inference": False,
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
