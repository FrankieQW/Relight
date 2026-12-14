#!/usr/bin/env python3
"""Run selected TokenLight sweeps and save one labeled PNG per task."""

from __future__ import annotations

import argparse
from datetime import datetime
from itertools import product
import json
from math import dist, isfinite
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sweep_common import (
    PROJECT_ROOT,
    checkpoint_metadata,
    classify_input,
    load_scene,
    manual_light_entry,
    read_linear_exr,
    resolve_asset_path,
    target_condition,
)
from tokenlight_flux.config import load_config
from tokenlight_flux.dataset import load_condition_image, load_fixture_mask
from tokenlight_flux.infer import generate_tokenlight_batch, load_tokenlight_runtime
from tokenlight_flux.lighting import TASK_NAMES
from tokenlight_flux.radiometry import REC709_LUMINANCE, exr_luminance_weights, light_pass_gain


COLORS = (
    (1.0, 1.0, 1.0),
    (1.0, 0.6, 0.4),
    (0.4, 0.6, 1.0),
    (0.6, 1.0, 0.5),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="component folder or input image")
    parser.add_argument(
        "--tasks", default="0,1,2,3", metavar="IDS",
        help="comma-separated IDs: 0=ambient, 1=global_diffuse, 2=add_light, 3=in_scene_light (default: all)",
    )
    parser.add_argument("--lora", type=Path, help="defaults to the run's best_checkpoint")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train.yaml")
    parser.add_argument("--mask", type=Path, help="fixture mask override, required for in_scene_light on a standalone image")
    parser.add_argument("--fixture", type=int, default=0, help="fixture index in scene metadata")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1, help="maximum sweep images per batch")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    task_ids = {str(index): name for index, name in enumerate(TASK_NAMES)}
    selected_ids = dict.fromkeys(value.strip() for value in args.tasks.split(","))
    if selected_ids.keys() - task_ids.keys():
        parser.error("--tasks expects a comma-separated list of IDs 0, 1, 2, and 3")
    args.tasks = tuple(task_ids[value] for value in selected_ids)
    return args


def fixture_mask_path(fixture: dict | None, folder: Path, dataset_root: Path) -> Path:
    if not fixture or not fixture.get("mask"):
        raise ValueError(f"{folder} needs a fixture with a mask, or an explicit --mask")
    return resolve_asset_path(fixture["mask"], folder, dataset_root, subdir="in_scene_lights")


def light_sweep(asset_size: float, center_depth: float) -> list[tuple[str, dict]]:
    # Positions are in camera units here, with +x right, +y down, +z forward.
    # The trained control divides all three coordinates by the canonical size.
    offsets = [
        ("Center", (0.0, 0.0, 0.0)),
        ("Left", (-0.9, 0.0, 0.0)),
        ("Right", (0.9, 0.0, 0.0)),
        ("Up", (0.0, -0.6, 0.0)),
        ("Down", (0.0, 0.45, 0.0)),
        ("Front", (0.0, 0.0, -0.9)),
        ("Back", (0.0, 0.0, 0.9)),
    ]
    for (horizontal, x), (vertical, y), (depth, z) in product(
        (("L", -0.9), ("R", 0.9)),
        (("up", -0.6), ("down", 0.45)),
        (("front", -0.9), ("back", 0.9)),
    ):
        offsets.append((f"{horizontal} {vertical} {depth}", (x, y, z)))

    intensities = (1.0, 0.8, 1.2, 0.6, 1.4, 0.4, 1.6, 0.2, 2.0, 0.5, 1.8, 0.7, 1.3, 0.9, 1.1)
    variants = []
    for index, (offset, intensity) in enumerate(zip(offsets, intensities, strict=True)):
        direction, (x, y, z) = offset
        position = (x / asset_size, y / asset_size, (center_depth + z) / asset_size)
        rgb = COLORS[index % len(COLORS)]
        coordinates = ", ".join(f"{value:.2f}" for value in position)
        label = f"{direction}  ({coordinates})\n{rgb}  {intensity:.1f}"
        variants.append((label, {"lights": [manual_light_entry(position, rgb, intensity)]}))
    return variants


def build_sweeps(asset_size: float, center_depth: float) -> dict[str, list[tuple[str, dict]]]:
    fixture_colors = {5: COLORS[1], 10: COLORS[2], 15: COLORS[3]}
    fixtures = []
    for tenth in range(2, 21):
        rgb = fixture_colors.get(tenth, COLORS[0])
        red, green, blue = rgb
        intensity = tenth / 10
        control = {"r": red, "g": green, "b": blue, "intensity": intensity}
        fixtures.append((f"{intensity:.1f}  {rgb}", control))
    return {
        "ambient_scale": [(f"{n / 10:.1f}", {"scale": n / 10}) for n in range(2, 16)],
        "global_diffuse": [(f"{n / 10:.1f}", {"diffuse_scale": n / 10}) for n in range(16)],
        "add_light": light_sweep(asset_size, center_depth),
        "in_scene_light": fixtures,
    }


def read_reference_pass(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        image = np.load(path).astype(np.float32)
        if image.ndim == 3:
            image = image[..., :3]
    else:
        image = read_linear_exr(path)
    if image.shape != shape or not np.isfinite(image).all():
        raise ValueError(f"reference pass {path} must have finite RGB values with shape {shape}")
    return image


def build_references(
    sweeps: dict[str, list[tuple[str, dict]]], scene: dict, folder: Path,
    image_path: Path, config: dict, fixture: dict | None,
    *, fixture_edit_lit_source: bool = True,
) -> tuple[dict[str, list[Image.Image]], dict, Image.Image | None]:
    ambient_sweep = sweeps.get("ambient_scale")
    diffuse_sweep = sweeps.get("global_diffuse")
    fixture_sweep = sweeps.get("in_scene_light") if fixture is not None else None
    references, sources = {}, {}
    fixture_condition = None
    if not (ambient_sweep or diffuse_sweep or fixture_sweep):
        return references, sources, fixture_condition

    root = Path(config["paths"]["dataset_root"]).expanduser()
    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])
    ambient = read_linear_exr(image_path)

    def display(linear: np.ndarray) -> Image.Image:
        return target_condition(linear, resolution, exposure)

    if diffuse_sweep:
        diffuse_value = (scene.get("passes") or {}).get("ambient_diffuse") or scene.get("ambient_diffuse")
        if diffuse_value:
            diffuse_path = resolve_asset_path(diffuse_value, folder, root, subdir="passes")
        else:
            candidates = (
                directory / f"ambient_diffuse{suffix}"
                for directory in (folder / "passes", folder) for suffix in (".exr", ".npy")
            )
            diffuse_path = next((path for path in candidates if path.is_file()), None)
            if diffuse_path is None:
                raise FileNotFoundError(f"no ambient_diffuse EXR/NPY in {folder} or its passes directory")
        diffuse = read_reference_pass(diffuse_path, ambient.shape)
        references["global_diffuse"] = [
            display(ambient + (control["diffuse_scale"] - 1.0) * diffuse)
            for _, control in diffuse_sweep
        ]
        sources["ambient_diffuse"] = str(diffuse_path)

    if not (ambient_sweep or fixture_sweep):
        return references, sources, fixture_condition
    dark_path = resolve_asset_path(scene.get("dark") or "dark.exr", folder, root)
    dark = read_reference_pass(dark_path, ambient.shape)
    sources["dark"] = str(dark_path)
    if ambient_sweep:
        delta = ambient - dark
        references["ambient_scale"] = [
            display(dark + delta * control["scale"]) for _, control in ambient_sweep
        ]
    if fixture_sweep and fixture is not None:
        path = resolve_asset_path(fixture.get("path") or fixture["on"], folder, root, subdir="in_scene_lights")
        contribution = np.maximum(read_reference_pass(path, ambient.shape) - dark, 0.0)
        fallback = tuple(map(float, config["data"].get("light_luminance_weights", REC709_LUMINANCE)))
        weights = exr_luminance_weights(path, fallback)
        base = dark if fixture_edit_lit_source else ambient
        if fixture_edit_lit_source:
            fixture_condition = display(dark + contribution)
        fixture_references = []
        for _, control in fixture_sweep:
            rgb = np.array([control[key] for key in ("r", "g", "b")], dtype=np.float32)
            gain = light_pass_gain(contribution, rgb, weights, path)
            fixture_references.append(display(base + contribution * (rgb * (gain * control["intensity"]))))
        references["in_scene_light"] = fixture_references
        sources["fixture"] = str(path)
    return references, sources, fixture_condition


def build_overview(
    panels: list[tuple[Image.Image, str]], references: list[Image.Image | None] | None,
) -> Image.Image:
    columns = 5
    width, height = panels[0][0].size
    padding = 6
    show_gt = references is not None
    gutter = 76 if show_gt else 0
    caption_height = 46
    stride_x = width + padding
    gt_height = height + padding if show_gt else 0
    stride_y = height + caption_height + padding + gt_height
    rows = (len(panels) + columns - 1) // columns
    sheet = Image.new("RGB", (gutter + columns * stride_x + padding, rows * stride_y + padding), "#171717")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    gt_panels = references if references is not None else [None] * len(panels)
    for index, ((image, label), reference) in enumerate(zip(panels, gt_panels, strict=True)):
        row, col = divmod(index, columns)
        x = gutter + padding + col * stride_x
        gt_y = padding + row * stride_y
        y = gt_y + gt_height
        if show_gt:
            if col == 0:
                draw.text((padding, gt_y + height / 2), "GT", fill="white", font=font, anchor="lm")
                draw.text((padding, y + height / 2), "Inference", fill="white", font=font, anchor="lm")
            if reference is not None:
                sheet.paste(reference, (x, gt_y))
            elif index != 0:
                draw.text((x + width / 2, gt_y + height / 2), "GT unavailable",
                          fill="#aaaaaa", font=font, anchor="mm")
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        sheet.paste(image, (x, y))
        for line_index, line in enumerate(label.splitlines()):
            draw.text(
                (x + width / 2, y + height + 5 + 18 * line_index), line,
                fill="white", font=font, anchor="mt",
            )
    return sheet


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    image_path, folder = classify_input(args.sample)
    scene = {}
    use_fixture = "in_scene_light" in args.tasks
    if folder is not None:
        try:
            scene, _ = load_scene(folder, config)
        except FileNotFoundError:
            if use_fixture and args.mask is None:
                raise

    fixture = mask_path = None
    if use_fixture:
        fixtures = scene.get("in_scene_lights") or scene.get("fixtures") or []
        fixture = fixtures[args.fixture] if 0 <= args.fixture < len(fixtures) else None
        dataset_root = Path(config["paths"]["dataset_root"]).expanduser()
        if args.mask is not None:
            mask_path = args.mask.expanduser().resolve()
        elif folder is None:
            raise ValueError("in_scene_light on a standalone input image requires --mask")
        else:
            if fixtures and fixture is None:
                raise ValueError(f"--fixture must be within 0..{len(fixtures) - 1}")
            mask_path = fixture_mask_path(fixture, folder, dataset_root)

    # Default camera geometry matches the current corpus.
    asset_size, center_depth = 1.5, 3.5
    if "add_light" in args.tasks:
        asset_size = float((scene.get("canonical") or {}).get("asset_size", asset_size))
        camera = scene.get("camera") or {}
        if {"location", "target"} <= camera.keys():
            center_depth = dist(camera["location"], camera["target"])
        if not isfinite(asset_size) or asset_size <= 0:
            raise ValueError(f"invalid canonical.asset_size: {asset_size}")
        if not isfinite(center_depth) or center_depth <= 0.9:
            raise ValueError(f"camera target depth must exceed the 0.9 m front offset: {center_depth}")
    all_sweeps = build_sweeps(asset_size, center_depth)
    sweeps = {task: all_sweeps[task] for task in args.tasks}

    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])
    settings = {
        "resolution": resolution,
        "cpu_offload": args.cpu_offload,
    }
    for name in ("steps", "guidance_scale", "seed"):
        override = getattr(args, name)
        settings[name] = config["infer"][name] if override is None else override
    if settings["steps"] < 1:
        raise ValueError("steps must be positive")
    condition = load_condition_image(image_path, resolution, exposure)
    mask = load_fixture_mask(mask_path, resolution) if mask_path is not None else None
    lora = args.lora or (
        Path(config["paths"]["output_root"]) / config["train"]["run_name"] / "best_checkpoint"
    )
    fixture_edit_lit_source = bool(checkpoint_metadata(lora.expanduser()).get("fixture_edit_lit_source"))
    references, reference_sources = {}, {}
    fixture_condition = None
    if folder is not None and scene:
        if fixture and (not fixture.get("mask") or not (fixture.get("path") or fixture.get("on"))):
            fixture = None
        if mask is not None and args.mask is not None and fixture is not None:
            try:
                official_mask = fixture_mask_path(fixture, folder, dataset_root)
            except FileNotFoundError:
                fixture = None
            else:
                if not mask.equal(load_fixture_mask(official_mask, resolution)):
                    fixture = None
        references, reference_sources, fixture_condition = build_references(
            sweeps, scene, folder, image_path, config, fixture,
            fixture_edit_lit_source=fixture_edit_lit_source,
        )
    missing_gt = [task for task in sweeps if task != "add_light" and task not in references]
    if missing_gt:
        print(f"GT unavailable for: {', '.join(missing_gt)}", flush=True)
    pipeline, schema, dtype, model_path, lora_path = load_tokenlight_runtime(
        config, lora.expanduser().resolve(), cpu_offload=args.cpu_offload
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"infer_four_{stamp}"
    output = PROJECT_ROOT / "results" / "inference" / run_name
    log_dir = PROJECT_ROOT / "logs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "command": [sys.executable, *sys.argv],
        "config": str(args.config.expanduser().resolve()),
        "model": str(model_path), "lora": str(lora_path), "source": str(image_path),
        "fixture_mask": str(mask_path) if mask_path is not None else None,
        "output": str(output), "exposure": exposure,
        "canonical_asset_size": asset_size, "camera_target_depth": center_depth,
        "ground_truth_passes": reference_sources,
        "fixture_edit_lit_source": fixture_edit_lit_source,
        **settings,
        "batch_size": args.batch_size,
        "sweeps": {
            task: [{"label": label, "control": control} for label, control in variants]
            for task, variants in sweeps.items()
        },
    }
    (log_dir / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    batch_size = args.batch_size
    for task, variants in sweeps.items():
        is_fixture = task == "in_scene_light"
        task_condition = fixture_condition if is_fixture and fixture_condition is not None else condition
        panels = [(task_condition, "Input")]
        offset = 0
        while offset < len(variants):
            chunk = variants[offset:offset + batch_size]
            end = offset + len(chunk)
            print(f"{task} {offset + 1}-{end}/{len(variants)} batch={len(chunk)}", flush=True)
            try:
                images = generate_tokenlight_batch(
                    pipeline, dtype, task_condition,
                    [schema.pack(task, control) for _, control in chunk],
                    fixture_mask=mask if is_fixture else None, fixture_present=is_fixture,
                    **settings,
                )
            except torch.cuda.OutOfMemoryError:
                if len(chunk) == 1:
                    raise
                batch_size = len(chunk) // 2
            else:
                panels.extend((image, label) for image, (label, _) in zip(images, chunk, strict=True))
                offset = end
                if args.batch_size > 1 and torch.cuda.is_available():
                    peak = torch.cuda.max_memory_reserved() / (1024 ** 3)
                    print(f"{task} CUDA peak reserved {peak:.1f} GiB", flush=True)
                continue
            # Release the failed call's traceback before reclaiming CUDA memory.
            torch.cuda.empty_cache()
            print(f"{task} CUDA OOM, retrying with batch size {batch_size}", flush=True)
        destination = output / f"{task}.png"
        gt_panels = None
        if task != "add_light":
            gt_panels = [None, *references.get(task, [None] * len(variants))]
        build_overview(panels, gt_panels).save(destination)
        print(destination, flush=True)


if __name__ == "__main__":
    main()
