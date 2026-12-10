#!/usr/bin/env python3
"""Compare two TokenLight checkpoints on the same random training samples.

For each sampled training item the script renders the ground truth exactly as the
dataset builds it, generates one image per checkpoint from the identical
conditioning (same source image, same lighting control, same seed), and reports
PSNR against that ground truth.

Outputs:

* a contact sheet PNG -- one row per sample, columns ``GT | model A | model B``;
* a ``.png.json`` report with the per-sample PSNR and the generation settings;
* the same PSNR table on stdout.

Only ``ambient.exr`` / ``dark.exr`` / ``point_lights`` / ``diffuse`` /
``in_scene_lights`` are needed. ``passes/`` (the AIN intrinsic targets) is a
training-time signal only, so intrinsic supervision is switched off for the
dataset here and the folder is never touched.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tokenlight_flux.config import load_config  # noqa: E402
from tokenlight_flux.dataset import TokenLightKontextDataset  # noqa: E402
from tokenlight_flux.infer import (  # noqa: E402
    generate_tokenlight_image,
    load_tokenlight_runtime,
)

GUTTER = 150
CELL_DEFAULT = 256
HEADER_HEIGHT = 34


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two TokenLight checkpoints on random training samples"
    )
    parser.add_argument("--model-a", type=Path, required=True, help="first checkpoint directory")
    parser.add_argument("--model-b", type=Path, required=True, help="second checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="output contact sheet, .png")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train.yaml",
        help="training configuration shared by both checkpoints",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="render_output_root override; manifests/train.jsonl is read from it",
    )
    parser.add_argument(
        "--manifest", type=Path, help="train manifest override (default: <dataset>/manifests/train.jsonl)"
    )
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument("--samples", type=int, default=20, help="how many random samples (default 20)")
    parser.add_argument("--seed", type=int, default=1234, help="sample-selection and diffusion seed")
    parser.add_argument("--name-a", help="display name for model A (default: directory name)")
    parser.add_argument("--name-b", help="display name for model B (default: directory name)")
    parser.add_argument("--cell-size", type=int, default=CELL_DEFAULT, help="thumbnail size in the sheet")
    parser.add_argument("--steps", type=int, help="inference step override")
    parser.add_argument("--guidance-scale", type=float, help="guidance scale override")
    parser.add_argument("--cpu-offload", action="store_true")
    return parser.parse_args()


def tensor_to_pil(values) -> Image.Image:
    """[-1, 1] CHW tensor -> RGB PIL, the inverse of the dataset's display path."""
    array = values.detach().float().cpu().numpy() if hasattr(values, "detach") else np.asarray(values)
    if array.ndim != 3:
        raise ValueError(f"expected a CHW tensor, got shape {array.shape}")
    pixels = np.clip((np.transpose(array, (1, 2, 0)) + 1.0) * 127.5 + 0.5, 0, 255)
    return Image.fromarray(pixels.astype(np.uint8), mode="RGB")


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    """PSNR in dB over 8-bit RGB, the usual peak of 255."""
    difference = reference.astype(np.float64) - candidate.astype(np.float64)
    mse = float(np.mean(difference * difference))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def load_font(size: int):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_sheet(
    rows: list[dict],
    column_names: list[str],
    cell_size: int,
) -> Image.Image:
    """One row per sample: label gutter, then GT / model A / model B."""
    font = load_font(max(11, cell_size // 18))
    label_font = load_font(max(10, cell_size // 20))
    columns = len(column_names)
    width = GUTTER + columns * cell_size
    height = HEADER_HEIGHT + len(rows) * cell_size
    sheet = Image.new("RGB", (width, height), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)

    for column, name in enumerate(column_names):
        draw.text(
            (GUTTER + column * cell_size + 6, 10),
            name,
            fill=(235, 235, 235),
            font=font,
        )

    for index, row in enumerate(rows):
        top = HEADER_HEIGHT + index * cell_size
        draw.text((6, top + 6), row["label"], fill=(210, 210, 210), font=label_font)
        draw.text(
            (6, top + 6 + (max(11, cell_size // 20) + 4)),
            f"task {row['task']}",
            fill=(150, 150, 150),
            font=label_font,
        )
        for column, key in enumerate(("gt", "a", "b")):
            image = row[key].convert("RGB")
            if image.size != (cell_size, cell_size):
                image = image.resize((cell_size, cell_size), Image.Resampling.LANCZOS)
            sheet.paste(image, (GUTTER + column * cell_size, top))
    return sheet


def disable_intrinsics(config: dict) -> dict:
    """AIN targets live in passes/, which inference never reads."""
    prepared = copy.deepcopy(config)
    prepared.setdefault("data", {}).setdefault("intrinsics", {})["enabled"] = False
    if isinstance(prepared.get("intrinsic"), dict):
        prepared["intrinsic"]["enabled"] = False
    return prepared


def apply_dataset_override(config: dict, args: argparse.Namespace) -> dict:
    if args.dataset is None and args.manifest is None:
        return config
    prepared = copy.deepcopy(config)
    if args.dataset is not None:
        root = args.dataset.expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        prepared["paths"]["dataset_root"] = str(root)
        manifest = root / "manifests" / f"{args.split}.jsonl"
        if args.manifest is None:
            prepared["paths"][f"{args.split}_manifest"] = str(manifest)
    if args.manifest is not None:
        manifest = args.manifest.expanduser().resolve()
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        prepared["paths"][f"{args.split}_manifest"] = str(manifest)
    return prepared


def generation_kwargs(config: dict, args: argparse.Namespace) -> dict:
    return {
        "steps": int(args.steps if args.steps is not None else config["infer"]["steps"]),
        "guidance_scale": float(
            args.guidance_scale
            if args.guidance_scale is not None
            else config["infer"]["guidance_scale"]
        ),
    }


def main() -> None:
    args = parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    if args.cell_size < 32:
        raise ValueError("--cell-size must be at least 32")
    if args.output.suffix.lower() != ".png":
        raise ValueError("--output must end with .png")

    for label, path in (("--model-a", args.model_a), ("--model-b", args.model_b)):
        resolved = path.expanduser().resolve()
        if not resolved.is_dir():
            raise NotADirectoryError(f"{label}: {resolved}")
    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    base_config = load_config(config_path)
    runtime_config = apply_dataset_override(base_config, args)
    resolution = int(runtime_config["data"]["resolution"])

    # ---------------------------------------------------------------- samples --
    # Sample from the dataset exactly as the training run saw it: same manifests,
    # same samples_per_scene, so the drawn items are real training items.
    dataset_config = disable_intrinsics(runtime_config)
    dataset = TokenLightKontextDataset(dataset_config, args.split)
    if len(dataset) < args.samples:
        raise ValueError(
            f"dataset has {len(dataset)} items, cannot draw {args.samples} samples"
        )

    selector = np.random.default_rng(int(args.seed))
    indices = sorted(int(value) for value in selector.choice(len(dataset), size=args.samples, replace=False))

    samples: list[dict] = []
    for index in indices:
        item = dataset[index]
        samples.append(
            {
                "index": index,
                "scene_id": item["scene_id"],
                "task": item["task_name"],
                "control": item["control"],
                "gt": tensor_to_pil(item["target_pixel_values"]),
                "condition": tensor_to_pil(item["condition_pixel_values"]),
                "fixture_mask": item["fixture_mask"],
                "fixture_present": bool(item["fixture_present"]),
            }
        )

    steps_config = generation_kwargs(runtime_config, args)
    name_a = args.name_a or args.model_a.expanduser().resolve().name
    name_b = args.name_b or args.model_b.expanduser().resolve().name

    # ------------------------------------------------------------- inference --
    predictions = {"a": [], "b": []}
    for key, model_path, name in (
        ("a", args.model_a, name_a),
        ("b", args.model_b, name_b),
    ):
        import torch

        print(f"loading {name}: {model_path}", flush=True)
        pipeline, schema, dtype, _model_path, _lora_path = load_tokenlight_runtime(
            runtime_config,
            model_path.expanduser().resolve(),
            cpu_offload=args.cpu_offload,
        )
        try:
            for position, sample in enumerate(samples):
                # Same seed for both checkpoints: the only variable is the weights.
                seed = int(args.seed) + sample["index"]
                image = generate_tokenlight_image(
                    pipeline,
                    schema,
                    dtype,
                    sample["condition"],
                    task=sample["task"],
                    control=sample["control"],
                    resolution=resolution,
                    steps=steps_config["steps"],
                    guidance_scale=steps_config["guidance_scale"],
                    seed=seed,
                    cpu_offload=args.cpu_offload,
                    fixture_mask=sample["fixture_mask"],
                    fixture_present=sample["fixture_present"],
                )
                predictions[key].append(image.convert("RGB"))
                print(f"  [{position + 1}/{len(samples)}] {name} idx={sample['index']}", flush=True)
        finally:
            del pipeline
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---------------------------------------------------------------- compare --
    rows: list[dict] = []
    scores = {"a": [], "b": []}
    for position, sample in enumerate(samples):
        reference = np.asarray(sample["gt"].convert("RGB"), dtype=np.uint8)
        row = {
            "label": f"#{sample['index']:04d}",
            "task": sample["task"],
            "scene_id": sample["scene_id"],
            "gt": sample["gt"],
            "a": predictions["a"][position],
            "b": predictions["b"][position],
        }
        for key in ("a", "b"):
            candidate = np.asarray(predictions[key][position], dtype=np.uint8)
            if candidate.shape != reference.shape:
                raise ValueError(
                    f"prediction shape {candidate.shape} differs from GT {reference.shape}"
                )
            value = psnr(reference, candidate)
            row[f"psnr_{key}"] = value
            scores[key].append(value)
        rows.append(row)

    summary = {}
    for key in ("a", "b"):
        values = scores[key]
        finite = [value for value in values if math.isfinite(value)]
        summary[key] = {
            "mean_psnr": float(np.mean(finite)) if finite else float("nan"),
            "min_psnr": float(np.min(finite)) if finite else float("nan"),
            "max_psnr": float(np.max(finite)) if finite else float("nan"),
            "wins": int(sum(1 for row in rows if row["psnr_a"] <= row["psnr_b"])) if key == "b" else None,
        }

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet = build_sheet(
        rows,
        column_names=["GT", name_a, name_b],
        cell_size=int(args.cell_size),
    )
    sheet.save(output)

    report = {
        "output": str(output),
        "config": str(config_path),
        "split": args.split,
        "dataset_root": runtime_config["paths"]["dataset_root"],
        "manifest": runtime_config["paths"][f"{args.split}_manifest"],
        "model_a": {"path": str(args.model_a.expanduser().resolve()), "name": name_a},
        "model_b": {"path": str(args.model_b.expanduser().resolve()), "name": name_b},
        "resolution": resolution,
        "steps": steps_config["steps"],
        "guidance_scale": steps_config["guidance_scale"],
        "seed": int(args.seed),
        "layout": ["GT", name_a, name_b],
        "psnr": {
            "metric": "PSNR over 8-bit RGB with peak 255, full resolution",
            name_a: {k: v for k, v in summary["a"].items() if k != "wins"},
            name_b: {k: v for k, v in summary["b"].items() if k != "wins"},
            "model_b_wins": summary["b"]["wins"],
            "model_a_wins": len(rows) - int(summary["b"]["wins"]),
        },
        "samples": [
            {
                "index": samples[position]["index"],
                "task": row["task"],
                "scene_id": row["scene_id"],
                "control": samples[position]["control"],
                f"psnr_{name_a}": row["psnr_a"],
                f"psnr_{name_b}": row["psnr_b"],
            }
            for position, row in enumerate(rows)
        ],
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    header = f"{'sample':<10}{'task':<16}{name_a:>14}{name_b:>14}"
    print()
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['label']:<10}{row['task']:<16}"
            f"{row['psnr_a']:>14.3f}{row['psnr_b']:>14.3f}"
        )
    print("-" * len(header))
    print(
        f"{'mean':<10}{'':<16}"
        f"{summary['a']['mean_psnr']:>14.3f}{summary['b']['mean_psnr']:>14.3f}"
    )
    print(
        f"{'min':<10}{'':<16}"
        f"{summary['a']['min_psnr']:>14.3f}{summary['b']['min_psnr']:>14.3f}"
    )
    print(f"\nwins: {name_a}={len(rows) - int(summary['b']['wins'])}  "
          f"{name_b}={summary['b']['wins']}")
    print(f"sheet: {output}")
    print(f"report: {output.with_suffix(output.suffix + '.json')}")


if __name__ == "__main__":
    main()
