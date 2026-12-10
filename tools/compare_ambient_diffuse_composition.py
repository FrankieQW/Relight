#!/usr/bin/env python3
"""Compare sequential ambient/diffuse inference against joint inference and the training target.

One labeled row is written, left to right:

    GT | ambient+diffuse | diffuse+ambient | both          (plus "input" with --include-source)

* ``GT``             analytic training target:
                     dark + (ambient - dark) * ambient_scale + fill
                     (``fill = max(diffuse - dark, 0) * fill_strength``)
* ``ambient+diffuse`` run ambient_scale, then run global_diffuse on that output
* ``diffuse+ambient`` run global_diffuse, then run ambient_scale on that output
* ``both``            one generation whose lighting vector marks the ambient and
                     global_diffuse fields known/valid at the same time

Every generation shares one seed, step count and guidance scale, so the only variable is
the composition order. Three caveats matter when reading the sheet:

* training packs exactly one task per sample, so ``both`` is out of distribution - it is
  an exploratory probe, not a supported mode;
* the ambient task was trained with a plain ambient render as its source, while both
  chains feed a generated (diffuse-lit) image back in, which is a mild distribution
  shift by itself - part of what this comparison measures;
* chained steps pass a tone-mapped PNG back in, so the second hop loses linear radiance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from visualize_diffuse_training_sweep import resolve_diffuse_path
from visualize_ambient_training_sweep import read_linear_exr, training_display
from tokenlight_flux.config import load_config
from tokenlight_flux.infer import (
    generate_tokenlight_image,
    generate_tokenlight_packed,
    load_tokenlight_runtime,
)
from tokenlight_flux.lighting import PackedLighting, TASK_IDS
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("component", type=Path, help="component folder or its ambient.exr")
    parser.add_argument("lora_directory", type=Path, help="LoRA/best_checkpoint/final directory")
    parser.add_argument("output", type=Path, help="output labeled PNG row")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train.yaml",
        help="training configuration used by this checkpoint",
    )
    parser.add_argument(
        "--ambient-scale",
        type=float,
        help="target ambient scale; default is the upper end of data.ranges.ambient_scale",
    )
    parser.add_argument(
        "--fill-strength",
        type=float,
        help="fill multiplier (1.0 = the full rendered pass); default is the top of "
        "data.ranges.fill_strength",
    )
    parser.add_argument(
        "--fill-index",
        type=int,
        help="diffuse/spread_* index to use; default is the highest rendered level",
    )
    parser.add_argument(
        "--both-task",
        choices=sorted(TASK_IDS),
        default="global_diffuse",
        help="task id used by the joint generation, which is out of distribution either way",
    )
    parser.add_argument(
        "--include-source",
        action="store_true",
        help="prepend the input image as a fifth column",
    )
    parser.add_argument("--steps", type=int, help="inference step override")
    parser.add_argument("--guidance-scale", type=float, help="guidance scale override")
    parser.add_argument("--seed", type=int, help="random seed override, shared by every generation")
    parser.add_argument("--cpu-offload", action="store_true")
    return parser.parse_args()


def resolve_fill_entry(entries: list[dict], requested: int | None) -> tuple[int, dict]:
    """Pick the diffuse pass the fill token refers to, skipping empty placeholders."""
    usable = [index for index, entry in enumerate(entries) if float(entry.get("level", 0.0)) > 1e-6]
    if not usable:
        raise ValueError("component has no usable diffuse metadata entry (level > 0)")
    if requested is None:
        index = max(usable, key=lambda item: float(entries[item]["level"]))
    else:
        index = int(requested)
        if index not in usable:
            raise ValueError(
                f"--fill-index {index} must be one of the rendered diffuse entries {usable}"
            )
    return index, entries[index]


def merge_packings(*packings: PackedLighting, task: str) -> PackedLighting:
    """Pack several tasks into one vector by taking every known field of each."""
    values = np.zeros_like(packings[0].values)
    known = np.zeros_like(packings[0].known)
    valid = np.zeros_like(packings[0].valid)
    for packed in packings:
        mask = packed.known > 0
        values[mask] = packed.values[mask]
        known[mask] = packed.known[mask]
        valid[mask] = packed.valid[mask]
    return PackedLighting(values, known, valid, TASK_IDS[task])


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    for path in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label_panel(image: Image.Image, text: str, font: ImageFont.ImageFont) -> Image.Image:
    """Draw the column label inside the top-left corner of the panel."""
    panel = image.convert("RGB").copy()
    draw = ImageDraw.Draw(panel, "RGBA")
    padding = max(3, int(round(float(getattr(font, "size", 12)) * 0.35)))
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width, height = right - left, bottom - top
    draw.rectangle((0, 0, width + 2 * padding, height + 2 * padding), fill=(0, 0, 0, 180))
    draw.text((padding - left, padding - top), text, font=font, fill=(255, 255, 255, 255))
    return panel


def compare_to_reference(image: Image.Image, reference: Image.Image) -> dict[str, float | None]:
    """Display-space MAE and PSNR against the ground truth, both in [0, 1]."""
    candidate = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    truth = np.asarray(reference.convert("RGB"), dtype=np.float32) / 255.0
    if candidate.shape != truth.shape:
        return {"mae": None, "psnr": None}
    mae = float(np.abs(candidate - truth).mean())
    mse = float(((candidate - truth) ** 2).mean())
    # None instead of infinity keeps the sidecar strict JSON for the GT column.
    psnr = None if mse <= 0.0 else float(10.0 * math.log10(1.0 / mse))
    return {"mae": mae, "psnr": psnr}


def main() -> None:
    args = parse_args()
    component = args.component.expanduser().resolve()
    ambient_path = component / "ambient.exr" if component.is_dir() else component
    if not ambient_path.is_file():
        raise FileNotFoundError(ambient_path)
    folder = ambient_path.parent
    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("output must end with .png")
    lora_directory = args.lora_directory.expanduser().resolve()
    if not lora_directory.is_dir():
        raise NotADirectoryError(lora_directory)

    config = load_config(args.config)
    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])
    ranges = config["data"]["ranges"]
    ambient_range = ranges.get("ambient_scale")
    if ambient_range is None:
        raise ValueError("config is missing data.ranges.ambient_scale")
    low_scale, high_scale = (float(value) for value in ambient_range)
    scale = high_scale if args.ambient_scale is None else float(args.ambient_scale)
    if not math.isfinite(scale) or not low_scale <= scale <= high_scale:
        raise ValueError(
            f"--ambient-scale must stay inside the trained range "
            f"[{low_scale:g}, {high_scale:g}]: {scale}"
        )

    fill_range = ranges.get("fill_strength")
    if fill_range is None:
        raise ValueError("config is missing data.ranges.fill_strength")
    low_fill, high_fill = (float(value) for value in fill_range)
    strength = high_fill if args.fill_strength is None else float(args.fill_strength)
    if not math.isfinite(strength) or strength < 0.0:
        raise ValueError(f"--fill-strength must be finite and non-negative: {strength}")

    metadata_path = folder / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    entries = metadata.get("diffuse", [])
    fill_index, fill_entry = resolve_fill_entry(entries, args.fill_index)

    ambient = read_linear_exr(ambient_path)
    dark = read_linear_exr(folder / "dark.exr")
    if ambient.shape != dark.shape:
        raise ValueError(f"ambient/dark shape mismatch: {ambient.shape} != {dark.shape}")
    dataset_root = Path(config["paths"]["dataset_root"]).expanduser()
    diffuse = read_linear_exr(resolve_diffuse_path(fill_entry["path"], folder, dataset_root))
    if diffuse.shape != ambient.shape:
        raise ValueError(
            f"diffuse/ambient shape mismatch: {diffuse.shape} != {ambient.shape}"
        )
    delta = np.maximum(diffuse - dark, 0.0)
    if float(delta.max()) <= 1e-8:
        raise ValueError(f"degenerate fill pass (no visible fill): {fill_entry['path']}")
    fill = delta * strength

    source_image = training_display(ambient, resolution, exposure)
    ground_truth = training_display(
        dark + (ambient - dark) * scale + fill, resolution, exposure
    )

    pipeline, schema, dtype, model_path, lora_path = load_tokenlight_runtime(
        config, lora_directory, cpu_offload=args.cpu_offload
    )
    steps = int(args.steps if args.steps is not None else config["infer"]["steps"])
    guidance = float(
        args.guidance_scale if args.guidance_scale is not None else config["infer"]["guidance_scale"]
    )
    seed = int(args.seed if args.seed is not None else config["infer"]["seed"])
    if steps < 1:
        raise ValueError("steps must be positive")

    ambient_control = {"scale": scale}
    diffuse_control = {"fill_strength": strength, "fill_index": fill_index}
    print(
        f"ambient_scale={scale:g}, fill index={fill_index} strength={strength:g}, "
        f"seed={seed}, steps={steps}, guidance={guidance:g}",
        flush=True,
    )

    def generate(condition: Image.Image, *, task: str | None = None,
                 control: dict[str, object] | None = None,
                 packed: PackedLighting | None = None) -> Image.Image:
        common = dict(
            resolution=resolution,
            steps=steps,
            guidance_scale=guidance,
            seed=seed,
            cpu_offload=args.cpu_offload,
        )
        if packed is not None:
            return generate_tokenlight_packed(pipeline, dtype, condition, packed, **common)
        return generate_tokenlight_image(
            pipeline, schema, dtype, condition, task=task, control=control, **common
        )

    print("ambient+diffuse: ambient_scale first, then global_diffuse", flush=True)
    ambient_first = generate(source_image, task="ambient_scale", control=ambient_control)
    ambient_then_diffuse = generate(
        ambient_first, task="global_diffuse", control=diffuse_control
    )

    print("diffuse+ambient: global_diffuse first, then ambient_scale", flush=True)
    diffuse_first = generate(source_image, task="global_diffuse", control=diffuse_control)
    diffuse_then_ambient = generate(diffuse_first, task="ambient_scale", control=ambient_control)

    print(f"both: one pass, ambient+global_diffuse packed, task id {args.both_task}", flush=True)
    joint_packed = merge_packings(
        schema.pack("ambient_scale", ambient_control),
        schema.pack("global_diffuse", diffuse_control),
        task=args.both_task,
    )
    joint = generate(source_image, packed=joint_packed)

    columns: list[tuple[str, Image.Image]] = []
    if args.include_source:
        columns.append(("input", source_image))
    columns.append(("GT", ground_truth))
    columns.append(("ambient+diffuse", ambient_then_diffuse))
    columns.append(("diffuse+ambient", diffuse_then_ambient))
    columns.append(("both", joint))

    font = load_font(max(14, resolution // 24))
    labeled = [(text, label_panel(image, text, font)) for text, image in columns]
    sheet = Image.new(
        "RGB",
        (sum(image.width for _, image in labeled), max(image.height for _, image in labeled)),
    )
    offset = 0
    for _, image in labeled:
        sheet.paste(image, (offset, 0))
        offset += image.width

    metrics = {text: compare_to_reference(image, ground_truth) for text, image in columns}
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)

    report = {
        "component": str(ambient_path),
        "base_model": str(model_path),
        "lora": str(lora_path),
        "output": str(output),
        "config": str(args.config.expanduser().resolve()),
        "resolution": resolution,
        "exposure": exposure,
        "seed": seed,
        "steps": steps,
        "guidance_scale": guidance,
        "ambient_scale": scale,
        "ambient_scale_range": [low_scale, high_scale],
        "fill_index": fill_index,
        "fill_strength": strength,
        "fill_strength_range": [low_fill, high_fill],
        "both_task": args.both_task,
        "both_fields": ["ambient", "global_diffuse"],
        "columns": [text for text, _ in columns],
        "formulas": {
            "source": "ambient",
            "fill": "max(diffuse - dark, 0) * fill_strength",
            "gt": "dark + (ambient - dark) * ambient_scale + fill",
        },
        "metrics_vs_gt_display_space": metrics,
        "notes": [
            "training packs one task per sample, so the 'both' column is out of distribution",
            "the ambient task's training source is a plain ambient render; both chains feed back a diffuse-lit image",
            "chained hops pass a tone-mapped PNG, so the second hop is not in linear radiance",
        ],
    }
    output.with_suffix(".png.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nwrote {output}")
    print(f"{'column':<18}{'MAE':>10}{'PSNR':>10}")
    for text, _ in columns:
        values = metrics[text]
        mae = "n/a" if values["mae"] is None else f"{values['mae']:.4f}"
        psnr = "n/a" if values["psnr"] is None else f"{values['psnr']:.2f}"
        print(f"{text:<18}{mae:>10}{psnr:>10}")


if __name__ == "__main__":
    main()
