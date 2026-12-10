#!/usr/bin/env python3
"""Sweep the add_light task: point lights added on top of a source image.

Component mode (a TokenLight component folder, or a file named ``ambient.exr``)
reads the light geometry from the manifests training used:

    source = ambient
    target = ambient + sum_i max(light_i - dark, 0) * color_i * intensity_i

Wild mode (any other image, e.g. a photo) has no lighting metadata, so the
geometry must be supplied with ``--geometry x,y,z`` (repeatable, up to
model.max_lights). Positions use the metadata convention
``x=right, y=camera-forward, z=up`` with an asset size of about 1.5, so the
trained positions sit roughly in x[-0.9, 1.3], y[-0.6, 1.1], z[0.2, 2.4].

Ground truth (``--reference``) needs the rendered light and dark EXRs, so it is
only available in component mode without ``--geometry``.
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
    manual_light_entry,
    neutral_color,
    parse_color,
    parse_geometry,
    parse_indices,
    point_light_entry,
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
from tokenlight_flux.infer import generate_tokenlight_image, load_tokenlight_runtime  # noqa: E402


MODE_CHOICES = ("intensity", "count", "index", "positions", "color")


def chroma(color) -> list[float]:
    """Normalise to chromaticity so the brightest channel is 1, as the dataset does."""
    values = [float(channel) for channel in color]
    peak = max(values)
    return [value / peak for value in values] if peak > 0.0 else values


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
        help="intensity: dose response of the active lights; count: 1..model.max_lights "
        "accumulated; index: every metadata light separately; positions: every --geometry "
        "separately; color: fixed lights in different colors",
    )
    parser.add_argument(
        "--geometry",
        action="append",
        metavar="X,Y,Z",
        help="camera-space light position (x=right, y=camera-forward, z=up); repeatable. "
        "Required for wild images; overrides the metadata lights in component mode",
    )
    parser.add_argument(
        "--lights",
        help="comma separated indices into the available lights/geometries "
        "(default: light 0, or the first model.max_lights in count mode)",
    )
    parser.add_argument(
        "--color",
        help="r,g,b used by intensity/count/index/positions modes; "
        "default is the top of data.ranges.light_color",
    )
    parser.add_argument(
        "--colors",
        nargs="+",
        help="r,g,b list used by --mode color; default is neutral plus three range-endpoint colors",
    )
    parser.add_argument("--intensity", type=float, help="fixed intensity for count/index/positions/color modes")
    parser.add_argument("--values", type=float, nargs="+", help="intensity values for --mode intensity")
    parser.add_argument("--position-key", help="metadata key holding the camera-space light position")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument(
        "--reference",
        action="store_true",
        help="add a ground-truth row (component mode without --geometry only)",
    )
    return parser.parse_args()


def build_light_specs(args: argparse.Namespace, lights_meta: list[dict]) -> list[dict]:
    """Describe every available light uniformly, whether manual or from metadata."""
    if args.geometry:
        specs = []
        for value in args.geometry:
            position = parse_geometry(value)
            specs.append(
                {
                    "kind": "manual",
                    "index": None,
                    "position": position,
                    "label": "geometry=" + ",".join(f"{item:g}" for item in position),
                }
            )
        return specs
    return [
        {
            "kind": "metadata",
            "index": index,
            "position": None,
            "label": f"light={index}",
        }
        for index in range(len(lights_meta))
    ]


def select_specs(args: argparse.Namespace, specs: list[dict], max_lights: int) -> list[dict]:
    if args.lights:
        return [specs[index] for index in parse_indices(args.lights, len(specs), max_lights)]
    if args.mode == "count":
        return specs[: min(max_lights, len(specs))]
    if args.mode in ("index", "positions"):
        return list(specs)
    return specs[:1]


def build_variants(
    args: argparse.Namespace,
    selected: list[dict],
    color: tuple[float, float, float],
    fixed_intensity: float,
    config: dict,
) -> list[dict]:
    """One dict per generated column."""
    variants: list[dict] = []
    if args.mode == "intensity":
        values = list(args.values) if args.values else sweep_values(config, "light_intensity", 5)
        for value in values:
            variants.append(
                {
                    "label": f"intensity={value:g}",
                    "selection": list(selected),
                    "color": color,
                    "intensity": float(value),
                }
            )
    elif args.mode == "count":
        for count in range(1, len(selected) + 1):
            variants.append(
                {
                    "label": f"lights={count}",
                    "selection": list(selected[:count]),
                    "color": color,
                    "intensity": fixed_intensity,
                }
            )
    elif args.mode in ("index", "positions"):
        for spec in selected:
            variants.append(
                {
                    "label": spec["label"],
                    "selection": [spec],
                    "color": color,
                    "intensity": fixed_intensity,
                }
            )
    else:
        colors = (
            [parse_color(item) for item in args.colors]
            if args.colors
            else default_colors(trained_range(config, "light_color"))
        )
        for value in colors:
            variants.append(
                {
                    "label": "color=" + ",".join(f"{channel:g}" for channel in value),
                    "selection": list(selected),
                    "color": value,
                    "intensity": fixed_intensity,
                }
            )
    return variants


def variant_control(
    lights_meta: list[dict], variant: dict, position_key: str | None
) -> tuple[dict, list[str]]:
    entries = []
    keys: list[str] = []
    color = chroma(variant["color"])
    for spec in variant["selection"]:
        if spec["kind"] == "manual":
            entries.append(
                manual_light_entry(spec["position"], color, variant["intensity"])
            )
            keys.append("geometry")
        else:
            entry, key = point_light_entry(
                lights_meta[spec["index"]], color, variant["intensity"], position_key
            )
            entries.append(entry)
            keys.append(key)
    return {"lights": entries}, keys


def variant_target(
    ambient: np.ndarray, contributions: dict[int, np.ndarray], variant: dict
) -> np.ndarray:
    """Ground truth exactly as TokenLightKontextDataset._compose builds it."""
    target = ambient.copy()
    color = np.asarray(chroma(variant["color"]), dtype=np.float32)
    for spec in variant["selection"]:
        target = target + contributions[spec["index"]] * color[None, None, :] * variant["intensity"]
    return target


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    image_path, folder = classify_input(args.component)
    wild = folder is None

    if wild and not args.geometry:
        raise ValueError(
            "wild image mode needs explicit light geometry: pass --geometry x,y,z "
            "(repeatable), or point the input at a TokenLight component folder / ambient.exr"
        )
    if args.reference and (wild or args.geometry):
        raise ValueError(
            "--reference needs the rendered light and dark EXRs, so it is only available in "
            "component mode without --geometry"
        )

    if folder is not None:
        scene, geometry_source = load_scene(folder, config)
    else:
        scene, geometry_source = {}, "wild image"
    lights_meta = scene.get("point_lights") or []
    if args.geometry:
        geometry_source = f"manual geometry ({geometry_source})"
    elif not lights_meta:
        raise ValueError(
            f"scene {folder.name!r} has no point_lights; pass --geometry for a manual sweep"
        )

    max_lights = int(config["model"]["max_lights"])
    if len(args.geometry or []) > max_lights:
        raise ValueError(f"--geometry accepts at most {max_lights} entries (model.max_lights)")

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

    low_intensity, high_intensity = trained_range(config, "light_intensity")
    fixed_intensity = float(
        args.intensity if args.intensity is not None else 0.5 * (low_intensity + high_intensity)
    )
    color_range = trained_range(config, "light_color")
    color = parse_color(args.color) if args.color else neutral_color(color_range)

    specs = build_light_specs(args, lights_meta)
    selected = select_specs(args, specs, max_lights)
    variants = build_variants(args, selected, color, fixed_intensity, config)
    outside_intensity = warn_out_of_range(
        "light_intensity",
        [variant["intensity"] for variant in variants],
        low_intensity,
        high_intensity,
    )
    outside_color: list[list[float]] = []
    for value in sorted({tuple(variant["color"]) for variant in variants}):
        if warn_out_of_range("light_color", value, color_range[0], color_range[1]):
            outside_color.append([float(channel) for channel in value])

    condition, source_preprocessing = source_from_path(image_path, resolution, exposure)

    pipeline, schema, dtype, model_path, lora_path = load_tokenlight_runtime(
        config, args.lora_directory, cpu_offload=args.cpu_offload
    )

    position_keys: set[str] = set()
    generated_row = [condition]
    for variant in variants:
        control, keys = variant_control(lights_meta, variant, args.position_key)
        position_keys.update(keys)
        generated_row.append(
            generate_tokenlight_image(
                pipeline,
                schema,
                dtype,
                condition,
                task="add_light",
                control=control,
                resolution=resolution,
                steps=steps,
                guidance_scale=guidance,
                seed=seed,
                cpu_offload=args.cpu_offload,
            )
        )
        print(
            f"add_light {variant['label']}: lights="
            f"{[spec['label'] for spec in variant['selection']]} "
            f"intensity={variant['intensity']:g} color={variant['color']}",
            flush=True,
        )

    rows = [generated_row]
    row_labels = ["generated"]
    if args.reference:
        ambient = read_linear_exr(image_path)
        dark_value = scene.get("dark")
        dark_path = (
            resolve_asset_path(dark_value, folder, dataset_root)
            if dark_value
            else folder / "dark.exr"
        )
        dark = read_linear_exr(dark_path)
        contributions: dict[int, np.ndarray] = {}
        for variant in variants:
            for spec in variant["selection"]:
                index = spec["index"]
                if index not in contributions:
                    component_path = resolve_asset_path(
                        lights_meta[index]["path"], folder, dataset_root, subdir="point_lights"
                    )
                    contributions[index] = np.maximum(read_linear_exr(component_path) - dark, 0.0)
        reference_row = [condition]
        for variant in variants:
            reference_row.append(
                target_condition(
                    variant_target(ambient, contributions, variant), resolution, exposure
                )
            )
        rows.append(reference_row)
        row_labels.append("target (training formula)")

    sheet = build_sheet(rows)
    report = {
        "task": "add_light",
        "mode": args.mode,
        "wild_image": wild,
        "base_model": str(model_path),
        "lora": str(lora_path),
        "checkpoint": checkpoint_metadata(lora_path),
        "input": str(image_path),
        "component": str(folder) if folder is not None else None,
        "scene_id": scene.get("id"),
        "geometry_source": geometry_source,
        "position_keys": sorted(position_keys),
        "geometries": [
            {"position": spec["position"]}
            for spec in specs
            if spec["kind"] == "manual"
        ],
        "source_formula": "ambient" if not wild else "wild image",
        "source_preprocessing": source_preprocessing,
        "target_formula": "ambient + sum(max(light - dark, 0) * chroma * intensity)",
        "color_normalisation": "color / max(color)",
        "out_of_range": {
            "light_intensity": outside_intensity,
            "light_color": outside_color,
        },
        "resolution": resolution,
        "exposure": exposure,
        "steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
        "columns": [variant["label"] for variant in variants],
        "row_labels": row_labels,
        "variants": [
            {
                "label": variant["label"],
                "lights": [spec["label"] for spec in variant["selection"]],
                "light_indices": [
                    spec["index"] for spec in variant["selection"] if spec["index"] is not None
                ]
                or None,
                "geometry": [
                    spec["position"] for spec in variant["selection"] if spec["position"] is not None
                ]
                or None,
                "color": [float(channel) for channel in chroma(variant["color"])],
                "intensity": variant["intensity"],
            }
            for variant in variants
        ],
        "image_sizes": [list(image.size) for image in generated_row],
    }
    write_outputs(args.output, sheet, report)


if __name__ == "__main__":
    main()
