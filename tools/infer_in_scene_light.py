#!/usr/bin/env python3
"""Sweep in_scene_light for a rendered component or a standalone image.

Component mode reads the fixture mask from scene metadata. Checkpoint metadata
selects the source and reference composition. Standalone images use --mask.
Ground truth (--reference) uses the rendered fixture and dark passes.
"""

from __future__ import annotations

import os

# Must be set before OpenCV is imported for EXR support to be enabled.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sweep_common import (  # noqa: E402
    build_sheet,
    checkpoint_metadata,
    classify_input,
    default_colors,
    load_scene,
    neutral_color,
    parse_color,
    read_linear_exr,
    resolve_asset_path,
    source_from_path,
    sweep_values,
    target_condition,
    trained_range,
    warn_out_of_range,
    write_outputs,
)
from tokenlight_flux.config import load_config  # noqa: E402
from tokenlight_flux.dataset import load_fixture_mask  # noqa: E402
from tokenlight_flux.infer import generate_tokenlight_image, load_tokenlight_runtime  # noqa: E402
from tokenlight_flux.radiometry import REC709_LUMINANCE, exr_luminance_weights, light_pass_gain  # noqa: E402


MODE_CHOICES = ("intensity", "color")


def chroma(color) -> tuple[float, float, float]:
    """Normalise to chromaticity so the brightest channel is 1, as the dataset does."""
    values = [float(channel) for channel in color]
    peak = max(values)
    if peak <= 0.0:
        return (values[0], values[1], values[2])
    return (values[0] / peak, values[1] / peak, values[2] / peak)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "component",
        type=Path,
        help="component folder or ambient.exr (component mode), or any image (wild mode)",
    )
    parser.add_argument("lora_directory", type=Path)
    parser.add_argument("output", type=Path, help="output PNG contact sheet")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "train.yaml")
    parser.add_argument(
        "--mode",
        choices=MODE_CHOICES,
        default="intensity",
        help="intensity: sweep the fixture intensity; color: fixed fixture in several colors",
    )
    parser.add_argument("--fixture", type=int, default=0, help="index into in_scene_lights")
    parser.add_argument(
        "--mask",
        type=Path,
        help="fixture mask PNG; required for wild images and it overrides the metadata mask "
        "(implies --reference is unavailable)",
    )
    parser.add_argument(
        "--color",
        help="r,g,b used by intensity mode; default is the top of data.ranges.light_color",
    )
    parser.add_argument(
        "--colors",
        nargs="+",
        help="r,g,b list used by --mode color; default is neutral plus three range-endpoint colors",
    )
    parser.add_argument("--intensity", type=float, help="fixed fixture intensity")
    parser.add_argument("--values", type=float, nargs="+", help="explicit sweep values")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument(
        "--reference",
        action="store_true",
        help="add ground-truth rows (component mode without --mask only)",
    )
    return parser.parse_args()


def fixture_list(scene: dict) -> list[dict]:
    return scene.get("in_scene_lights") or scene.get("fixtures") or []


def fixture_asset(fixture: dict) -> object:
    return fixture.get("path") or fixture.get("on")


def build_variant_rows(
    args: argparse.Namespace,
    config: dict,
    color: tuple[float, float, float],
    intensity_range: tuple[float, float],
) -> list[tuple[str, list[dict]]]:
    """Rows of variants; every row has the same number of columns."""
    _, high_intensity = intensity_range

    if args.mode == "intensity":
        values = list(args.values) if args.values else sweep_values(config, "fixture_intensity", 5)
        row = [
            {
                "label": f"intensity={value:g}",
                "intensity": float(value),
                "color": color,
            }
            for value in values
        ]
        return [("intensity sweep", row)]

    intensity = float(args.intensity if args.intensity is not None else high_intensity)
    colors = (
        [chroma(parse_color(item)) for item in args.colors]
        if args.colors
        else [chroma(value) for value in default_colors(trained_range(config, "light_color"))]
    )
    row = [
        {
            "label": "color=" + ",".join(f"{channel:g}" for channel in value),
            "intensity": intensity,
            "color": value,
        }
        for value in colors
    ]
    return [(f"color sweep (intensity={intensity:g})", row)]


def variant_control(variant: dict) -> dict:
    return {
        "r": float(variant["color"][0]),
        "g": float(variant["color"][1]),
        "b": float(variant["color"][2]),
        "intensity": float(variant["intensity"]),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    resolution = int(config["data"]["resolution"])
    exposure = float(config["data"]["exposure"])
    dataset_root = Path(str(config["paths"]["dataset_root"])).expanduser()
    steps = int(args.steps if args.steps is not None else config["infer"]["steps"])
    guidance = float(
        args.guidance_scale
        if args.guidance_scale is not None
        else config["infer"]["guidance_scale"]
    )
    seed = int(args.seed if args.seed is not None else config["infer"]["seed"])
    if steps < 1:
        raise ValueError("steps must be positive")

    image_path, folder = classify_input(args.component)
    wild = folder is None
    mask_override = args.mask is not None
    if wild and not mask_override:
        raise ValueError(
            "wild image mode needs a fixture mask: pass --mask path/to/mask.png, or point the "
            "input at a TokenLight component folder / ambient.exr"
        )
    if args.reference and (wild or mask_override):
        raise ValueError(
            "--reference needs the rendered fixture and dark EXRs, so it is only available in "
            "component mode without --mask"
        )

    if folder is not None:
        scene, geometry_source = load_scene(folder, config)
    else:
        scene, geometry_source = {}, "wild image"

    fixture_path: Path | None = None
    fixture_index: int | None = None
    if mask_override:
        mask_path = Path(args.mask).expanduser().resolve()
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
    else:
        fixtures = fixture_list(scene)
        if not fixtures:
            raise ValueError(f"scene {folder.name!r} has no in_scene_lights to sweep")
        if not 0 <= args.fixture < len(fixtures):
            raise ValueError(f"--fixture must be within 0..{len(fixtures) - 1}")
        fixture_index = args.fixture
        fixture = fixtures[args.fixture]
        mask_value = fixture.get("mask")
        asset_value = fixture_asset(fixture)
        if not mask_value:
            raise ValueError(f"fixture {args.fixture} has no mask")
        if not asset_value:
            raise ValueError(f"fixture {args.fixture} has neither 'path' nor 'on'")
        mask_path = resolve_asset_path(mask_value, folder, dataset_root, subdir="in_scene_lights")
        fixture_path = resolve_asset_path(
            asset_value, folder, dataset_root, subdir="in_scene_lights"
        )

    intensity_range = trained_range(config, "fixture_intensity")
    color_range = trained_range(config, "light_color")
    color = chroma(parse_color(args.color) if args.color else neutral_color(color_range))
    variant_rows = build_variant_rows(args, config, color, intensity_range)
    outside_intensity = warn_out_of_range(
        "fixture_intensity",
        [variant["intensity"] for _, variants in variant_rows for variant in variants],
        intensity_range[0],
        intensity_range[1],
    )
    outside_color: list[list[float]] = []
    for value in sorted(
        {tuple(variant["color"]) for _, variants in variant_rows for variant in variants}
    ):
        if warn_out_of_range("light_color", value, color_range[0], color_range[1]):
            outside_color.append([float(channel) for channel in value])

    mask = load_fixture_mask(mask_path, resolution)
    condition, source_preprocessing = source_from_path(image_path, resolution, exposure)
    checkpoint = checkpoint_metadata(args.lora_directory.expanduser())
    edit_lit_source = bool(checkpoint.get("fixture_edit_lit_source"))
    if fixture_path is not None and (edit_lit_source or args.reference):
        dark_path = resolve_asset_path(scene.get("dark") or "dark.exr", folder, dataset_root)
        dark = read_linear_exr(dark_path)
        contribution = np.maximum(read_linear_exr(fixture_path) - dark, 0.0)
        if edit_lit_source:
            condition = target_condition(dark + contribution, resolution, exposure)
            source_preprocessing = "fixture_pass_plus_dark_exposure_reinhard"
        if args.reference:
            base = dark if edit_lit_source else read_linear_exr(image_path)
            fallback = tuple(map(float, config["data"].get("light_luminance_weights", REC709_LUMINANCE)))
            weights = exr_luminance_weights(fixture_path, fallback)

    pipeline, schema, dtype, model_path, lora_path = load_tokenlight_runtime(
        config, args.lora_directory, cpu_offload=args.cpu_offload
    )
    if getattr(pipeline.transformer, "fixture_mask_encoder", None) is None:
        raise RuntimeError(
            f"checkpoint {lora_path} has no fixture-mask encoder "
            "(lighting_config.json: fixture_mask_enabled=false), so it cannot run in_scene_light"
        )

    rows: list[list] = []
    row_labels: list[str] = []
    for row_label, variants in variant_rows:
        generated_row = [condition]
        for variant in variants:
            generated_row.append(
                generate_tokenlight_image(
                    pipeline,
                    schema,
                    dtype,
                    condition,
                    task="in_scene_light",
                    control=variant_control(variant),
                    resolution=resolution,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=seed,
                    cpu_offload=args.cpu_offload,
                    fixture_mask=mask,
                    fixture_present=True,
                )
            )
            print(
                f"in_scene_light {row_label} {variant['label']}: "
                f"intensity={variant['intensity']:g}",
                flush=True,
            )
        rows.append(generated_row)
        row_labels.append(f"generated | {row_label}")
        if args.reference:
            reference_row = [condition]
            for variant in variants:
                rgb = np.asarray(variant["color"], dtype=np.float32)
                gain = light_pass_gain(contribution, rgb, weights, fixture_path)
                target = base + contribution * (rgb * (gain * variant["intensity"]))
                reference_row.append(target_condition(target, resolution, exposure))
            rows.append(reference_row)
            row_labels.append(f"target (training formula) | {row_label}")

    sheet = build_sheet(rows)
    report = {
        "task": "in_scene_light",
        "mode": args.mode,
        "wild_image": wild,
        "base_model": str(model_path),
        "lora": str(lora_path),
        "checkpoint": checkpoint,
        "input": str(image_path),
        "component": str(folder) if folder is not None else None,
        "scene_id": scene.get("id"),
        "geometry_source": geometry_source,
        "fixture_index": fixture_index,
        "fixture_on": str(fixture_path) if fixture_path is not None else None,
        "fixture_mask": str(mask_path),
        "fixture_mask_source": "argument" if mask_override else "metadata",
        "fixture_mask_mean": float(mask.mean()),
        "fixture_mask_coverage": float((mask > 0.5).float().mean()),
        "source_formula": (
            "dark + max(fixture_on - dark, 0)" if edit_lit_source else "ambient"
        ) if fixture_path is not None else "provided image",
        "source_preprocessing": source_preprocessing,
        "target_formula": (
            ("dark" if edit_lit_source else "ambient")
            + " + max(fixture_on - dark, 0) * chroma * luminance_gain * intensity"
        ),
        "color_normalisation": "color / max(color)",
        "out_of_range": {
            "fixture_intensity": outside_intensity,
            "light_color": outside_color,
        },
        "resolution": resolution,
        "exposure": exposure,
        "steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
        "row_labels": row_labels,
        "columns": [variant["label"] for variant in variant_rows[0][1]],
        "variants": [
            {
                "row": row_label,
                "label": variant["label"],
                "color": [float(channel) for channel in variant["color"]],
                "intensity": variant["intensity"],
            }
            for row_label, variants in variant_rows
            for variant in variants
        ],
        "image_sizes": [list(image.size) for image in rows[0]],
    }
    write_outputs(args.output, sheet, report)


if __name__ == "__main__":
    main()
