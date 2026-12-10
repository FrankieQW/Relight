#!/usr/bin/env python3
"""Shared helpers for TokenLight inference sweeps.

`infer_add_light.py` and `infer_in_scene_light.py` both sweep one lighting
parameter of a single scene. They share:

* the source image, which is the ambient-only render built exactly like the
  training dataset builds it (both tasks use ``source = ambient``);
* the contact-sheet and reproducibility-JSON output format;
* scene lookup that prefers the manifests the training run actually read,
  because those carry the ``camera_position`` field the renderer metadata
  files may not have.
"""

from __future__ import annotations

import os

# Must be set before OpenCV is imported for EXR support to be enabled.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tokenlight_flux.dataset import load_condition_image  # noqa: E402
from visualize_ambient_training_sweep import read_linear_exr, training_display  # noqa: E402


SPLITS = ("train", "validation", "test")
POSITION_KEYS = ("camera_position", "position", "renderer_position")


def classify_input(component: Path) -> tuple[Path, Path | None]:
    """Split an input path into (image_path, component_folder).

    A directory, or a file literally named ``ambient.exr``, selects component
    mode. Any other image file is a *wild* image: it carries no lighting
    metadata, so the caller has to supply the geometry (``--geometry``) or the
    fixture mask (``--mask``) itself.
    """
    component = Path(component).expanduser().resolve()
    if component.is_dir():
        ambient_path = component / "ambient.exr"
        if not ambient_path.is_file():
            raise FileNotFoundError(ambient_path)
        return ambient_path, component
    if not component.is_file():
        raise FileNotFoundError(component)
    if component.name == "ambient.exr":
        return component, component.parent
    return component, None


def source_from_path(path: Path, resolution: int, exposure: float) -> tuple[Image.Image, str]:
    """Conditioning image for any EXR or display-ready image.

    The returned label mirrors what the other inference tools record, so the
    tone domain of the source stays visible in the report: EXR sources go
    through exposure + Reinhard, PNG sources are treated as display-ready.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".exr":
        return (
            training_display(read_linear_exr(path), resolution, exposure),
            "linear_exposure_reinhard",
        )
    return load_condition_image(path, resolution, exposure), "display_rgb_crop_resize"


def parse_geometry(value: str) -> list[float]:
    """Parse 'x,y,z' using the metadata camera-space axes."""
    parts = [item.strip() for item in str(value).split(",")]
    if len(parts) != 3:
        raise ValueError(f"geometry must be x,y,z: {value!r}")
    numbers = [float(item) for item in parts]
    if not bool(np.isfinite(numbers).all()):
        raise ValueError(f"geometry values must be finite: {value!r}")
    return numbers


def manual_light_entry(position, color, intensity: float) -> dict:
    """One add_light control entry for a user-supplied camera-space position."""
    return {
        "x": float(position[0]),
        "y": float(position[1]),
        "z": float(position[2]),
        "r": float(color[0]),
        "g": float(color[1]),
        "b": float(color[2]),
        "intensity": float(intensity),
    }


def resolve_asset_path(
    value: object, folder: Path, dataset_root: Path, subdir: str | None = None
) -> Path:
    """Locate a manifest asset, preferring copies next to the component folder."""
    normalized = str(value).replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1]
    local_candidates = [folder / basename]
    if subdir:
        local_candidates.insert(0, folder / subdir / basename)
    raw = Path(str(value)).expanduser()
    candidates = list(local_candidates)
    candidates.extend([raw] if raw.is_absolute() else [dataset_root / raw, folder / raw])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"cannot locate asset {value!r}; tried {[str(item) for item in candidates]}"
    )


def load_manifest_scenes(config: dict) -> dict[str, dict]:
    """Map scene id -> scene dict for every manifest that exists."""
    scenes: dict[str, dict] = {}
    for split in SPLITS:
        value = config["paths"].get(f"{split}_manifest")
        if not value:
            continue
        path = Path(str(value)).expanduser()
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                scene = json.loads(line)
                scene_id = scene.get("id")
                if scene_id is not None:
                    scenes.setdefault(str(scene_id), scene)
    return scenes


def load_scene(folder: Path, config: dict) -> tuple[dict, str]:
    """Return (scene, source). Prefer the manifests, fall back to metadata.json."""
    scene = load_manifest_scenes(config).get(folder.name)
    if scene is not None:
        return scene, "manifest"
    metadata_path = folder / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"scene {folder.name!r} is not in any manifest and {metadata_path} does not exist"
        )
    return json.loads(metadata_path.read_text(encoding="utf-8")), "metadata.json"


def light_position(component: dict, key: str | None = None) -> tuple[list[float], str]:
    """Camera-space position plus the metadata key it was read from."""
    for name in ((key,) if key else POSITION_KEYS):
        value = component.get(name)
        if value is not None and len(value) >= 3:
            return [float(item) for item in value[:3]], str(name)
    raise KeyError(
        "no usable position field; tried "
        f"{list((key,) if key else POSITION_KEYS)}"
    )


def point_light_entry(
    component: dict, color, intensity: float, position_key: str | None = None
) -> tuple[dict, str]:
    """Build one entry of the add_light control list (matches LightingSchema)."""
    position, key = light_position(component, position_key)
    entry = {
        "x": position[0],
        "y": position[1],
        "z": position[2],
        "r": float(color[0]),
        "g": float(color[1]),
        "b": float(color[2]),
        "intensity": float(intensity),
    }
    return entry, key


def parse_color(value: str) -> tuple[float, float, float]:
    parts = [item.strip() for item in str(value).split(",")]
    if len(parts) != 3:
        raise ValueError(f"color must be r,g,b: {value!r}")
    channels = tuple(float(item) for item in parts)
    if any(not 0.0 <= channel <= 1.0 for channel in channels):
        raise ValueError(f"color channels must be within [0, 1]: {value!r}")
    return channels  # type: ignore[return-value]


def parse_indices(value: str, available: int, limit: int | None = None) -> list[int]:
    indices: list[int] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        index = int(item)
        if not 0 <= index < available:
            raise ValueError(f"light index {index} is outside 0..{available - 1}")
        if index not in indices:
            indices.append(index)
    if not indices:
        raise ValueError("no usable light index")
    if limit is not None and len(indices) > limit:
        raise ValueError(f"at most {limit} lights can be active (model.max_lights)")
    return indices


def trained_range(config: dict, name: str) -> tuple[float, float]:
    values = config["data"]["ranges"][name]
    return float(values[0]), float(values[1])


def sweep_values(config: dict, name: str, count: int = 5) -> list[float]:
    """Evenly spaced values inside the range the checkpoint was trained on."""
    low, high = trained_range(config, name)
    if count < 2:
        return [low]
    step = (high - low) / (count - 1)
    return [round(low + step * index, 6) for index in range(count)]


def default_colors(color_range: tuple[float, float]) -> list[tuple[float, float, float]]:
    """Neutral plus three saturated colors, all inside the trained color range.

    The training dataset samples every channel independently from
    ``data.ranges.light_color``, so range endpoints are in-distribution and
    give the clearest visual signal.
    """
    low, high = color_range
    return [
        (high, high, high),
        (high, low, low),
        (low, high, low),
        (low, low, high),
    ]


def neutral_color(color_range: tuple[float, float]) -> tuple[float, float, float]:
    """Brightest neutral color the checkpoint was trained on."""
    high = float(color_range[1])
    return (high, high, high)


def warn_out_of_range(label: str, values, low: float, high: float) -> list[float]:
    """Report sweep values that leave the range the checkpoint was trained on."""
    outside = [float(value) for value in values if not low <= float(value) <= high]
    if outside:
        print(
            f"warning: {label} outside the trained range [{low:g}, {high:g}]: {outside}",
            flush=True,
        )
    return outside


def target_condition(linear: np.ndarray, resolution: int, exposure: float) -> Image.Image:
    """Display image of a linear target computed with the training formula."""
    return training_display(linear, resolution, exposure)


def checkpoint_metadata(lora_path: Path) -> dict:
    path = Path(lora_path) / "lighting_config.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_sheet(rows: list[list[Image.Image]]) -> Image.Image:
    """Stack rows of equal-height images left to right."""
    if not rows or any(not row for row in rows):
        raise ValueError("contact sheet needs at least one non-empty row")
    width = max(sum(image.width for image in row) for row in rows)
    heights = [max(image.height for image in row) for row in rows]
    sheet = Image.new("RGB", (width, sum(heights)))
    y = 0
    for row, height in zip(rows, heights):
        x = 0
        for image in row:
            converted = image.convert("RGB")
            sheet.paste(converted, (x, y))
            x += converted.width
        y += height
    return sheet


def write_outputs(output: Path, sheet: Image.Image, report: dict) -> None:
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("output must end with .png")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    payload = dict(report, output=str(output))
    output.with_suffix(".png.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False))
