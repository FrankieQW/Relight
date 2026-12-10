#!/usr/bin/env python3
"""Probe whether the model's lighting tokens linearly encode the parameter values.

For every field in the lighting schema this script fits a kernel-ridge probe on the
token states and reports R2 / MAE on scenes it never saw. Two feature modes:

* ``encoder`` - the tokens the LightingTokenEncoder emits, before the transformer.
  Cheap (no image forward). This is the baseline: it tests whether the input encoding
  is faithful, so it should score high by construction. If it does not, nothing
  downstream can work.
* ``context`` - the same tokens after the last transformer block, captured with a
  forward hook during a one-step generation. This is the interesting one: it asks
  whether the residual/attention stream keeps a decodable copy of the parameters
  after the model has actually used them.

A high ``context`` score means the parameters are linearly readable from the model's
own state, which is the cheapest evidence that the checkpoint internalised the
mapping without an explicit parameter head. It does not prove the model uses them
causally - follow up with token swap / token null inference tests.

Samples come from the training dataset, so the labels are exact and the distribution
matches what the checkpoint was trained on. The probe halves are scene-disjoint.

Run it without environment variables; the script adds the project src to sys.path.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
from PIL import Image

from tokenlight_flux.config import load_config
from tokenlight_flux.dataset import TokenLightKontextDataset
from tokenlight_flux.infer import generate_tokenlight_packed, load_tokenlight_runtime
from tokenlight_flux.lighting import TASK_NAMES, PackedLighting


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path, help="LoRA/best_checkpoint/final directory")
    parser.add_argument("output", type=Path, help="output JSON report")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train.yaml",
        help="training configuration used by this checkpoint",
    )
    parser.add_argument(
        "--split",
        default="validation",
        help="dataset split to sample from: train, validation or test (val is accepted as an alias)",
    )
    parser.add_argument("--limit", type=int, default=1600, help="number of samples to probe")
    parser.add_argument(
        "--features",
        choices=("both", "encoder", "context"),
        default="both",
        help="token states to probe; 'context' costs one one-step generation per sample",
    )
    parser.add_argument(
        "--test-fraction", type=float, default=0.3, help="fraction of scenes held out"
    )
    parser.add_argument("--steps", type=int, default=1, help="generation steps for context features")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--cpu-offload", action="store_true")
    return parser.parse_args()


def to_pil(image: torch.Tensor) -> Image.Image:
    array = ((image.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return Image.fromarray(array.permute(1, 2, 0).cpu().numpy())


def expected_context_length(pipeline, resolution: int, lighting_tokens: int) -> int:
    """Lighting tokens come first; the fixture grid follows whenever the encoder exists.

    The FixtureMaskEncoder is applied unconditionally when the checkpoint has one: it
    emits its whole grid even for absent fixtures and masks those tokens internally,
    so the context keeps 34 + fixture_grid tokens regardless of fixture_present.
    """
    encoder = getattr(pipeline.transformer, "fixture_mask_encoder", None)
    if encoder is None:
        return lighting_tokens
    grid = (int(resolution) // 16) // int(encoder.stride)
    return lighting_tokens + grid * grid


def encoder_features(pipeline, packed: PackedLighting) -> torch.Tensor:
    encoder = pipeline.transformer.lighting_encoder
    device = next(encoder.parameters()).device
    with torch.no_grad():
        tokens = encoder(
            torch.from_numpy(packed.values)[None].to(device),
            torch.from_numpy(packed.known)[None].to(device),
            torch.from_numpy(packed.valid)[None].to(device),
            torch.tensor([packed.task_id], dtype=torch.long, device=device),
        )
    return tokens[0].detach().float().cpu()


def _collect_3d(value, out: list[torch.Tensor], depth: int = 0) -> None:
    """Find every 3-D activation inside a block's inputs or outputs."""
    if depth > 3:
        return
    if torch.is_tensor(value):
        if value.ndim == 3:
            out.append(value)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _collect_3d(item, out, depth + 1)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_3d(item, out, depth + 1)
        return
    for name in ("encoder_hidden_states", "hidden_states"):
        attribute = getattr(value, name, None)
        if attribute is not None:
            _collect_3d(attribute, out, depth + 1)


def _pick_context(
    tensors: list[torch.Tensor], expected: int, minimum: int
) -> torch.Tensor | None:
    for tensor in tensors:
        if tensor.shape[1] == expected:
            return tensor
    # Fallback: the context is by far the shortest sequence in a block, so a length
    # in [minimum, 8 * minimum] cannot be the image sequence.
    plausible = [tensor for tensor in tensors if minimum <= tensor.shape[1] <= 8 * minimum]
    if plausible:
        return min(plausible, key=lambda tensor: tensor.shape[1])
    return None


def context_features(
    pipeline,
    dtype,
    packed: PackedLighting,
    condition: Image.Image,
    *,
    resolution: int,
    steps: int,
    seed: int,
    fixture_mask,
    fixture_present: bool,
    cpu_offload: bool,
    lighting_tokens: int,
) -> tuple[torch.Tensor, str]:
    """Lighting-token states after the last transformer block, from one generation.

    The context is read from the block output when that version returns it and from
    the block input otherwise (which is the previous block's output). Both give a
    post-transformer state; the returned string records which one was used.
    """
    blocks = pipeline.transformer.transformer.transformer_blocks
    expected = expected_context_length(pipeline, resolution, lighting_tokens)
    captured: dict[str, object] = {"source": None}
    observed: list[tuple[int, ...]] = []

    def hook(_module, args, kwargs, output):
        outputs: list[torch.Tensor] = []
        _collect_3d(output, outputs)
        found = _pick_context(outputs, expected, lighting_tokens)
        if found is not None:
            captured["context"] = found
            captured["source"] = "block output"
            return
        inputs: list[torch.Tensor] = []
        for item in args:
            _collect_3d(item, inputs)
        for item in kwargs.values():
            _collect_3d(item, inputs)
        found = _pick_context(inputs, expected, lighting_tokens)
        if found is not None:
            captured["context"] = found
            captured["source"] = "block input (previous block output)"
        if not observed:
            observed.extend(tuple(tensor.shape) for tensor in outputs + inputs)

    handle = blocks[-1].register_forward_hook(hook, with_kwargs=True)
    try:
        generate_tokenlight_packed(
            pipeline,
            dtype,
            condition,
            packed,
            resolution=resolution,
            steps=steps,
            guidance_scale=1.0,
            seed=seed,
            cpu_offload=cpu_offload,
            fixture_mask=fixture_mask,
            fixture_present=fixture_present,
        )
    finally:
        handle.remove()

    if "context" not in captured:
        raise RuntimeError(
            f"no 3-D activation had {expected} tokens on the last block; "
            f"observed shapes: {observed}"
        )
    tensor = captured["context"]
    return tensor.detach()[0, :lighting_tokens].float().cpu(), str(captured["source"])


def kernel_ridge_predict(X_train, y_train, X_test, lam: float):
    mean = X_train.mean(dim=0, keepdim=True)
    scale = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    train = (X_train - mean) / scale
    test = (X_test - mean) / scale
    kernel = train @ train.T
    eye = torch.eye(kernel.shape[0], dtype=kernel.dtype, device=kernel.device)
    alpha = torch.linalg.solve(kernel + lam * eye, y_train)
    return (test @ train.T) @ alpha


def loo_lambda(X_train, y_train) -> float:
    """Pick the ridge strength by leave-one-out error on the training half.

    Kernel ridge has a closed-form LOO error, which is far more reliable than the
    tiny inner split it replaces (that split picked such a large lambda that the
    predictions collapsed towards zero).
    """
    mean = X_train.mean(dim=0, keepdim=True)
    scale = X_train.std(dim=0, keepdim=True).clamp_min(1e-6)
    train = (X_train - mean) / scale
    kernel = train @ train.T
    trace = float(kernel.diagonal().mean())
    eye = torch.eye(kernel.shape[0], dtype=kernel.dtype)
    best_lambda, best_loss = trace * 1e-3, math.inf
    for factor in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lam = factor * trace
        try:
            inverse = torch.linalg.inv(kernel + lam * eye)
        except RuntimeError:
            continue
        alpha = inverse @ y_train
        diagonal = inverse.diagonal().reshape(-1, 1).clamp_min(1e-12)
        residual = alpha / diagonal
        loss = float((residual ** 2).mean())
        if loss < best_loss:
            best_lambda, best_loss = lam, loss
    return best_lambda


def r2_and_mae(y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[float | None, float]:
    residual = float(((y_true - y_pred) ** 2).sum())
    total = float(((y_true - y_true.mean()) ** 2).sum())
    mae = float((y_true - y_pred).abs().mean())
    return (None if total <= 1e-12 else 1.0 - residual / total), mae


def verdict(r2: float | None) -> str:
    if r2 is None:
        return "constant target"
    if r2 >= 0.7:
        return "strong"
    if r2 >= 0.3:
        return "partial"
    return "weak"


def probe_fields(
    feature_map, labels, known, scene_ids, test_scenes, fields, sigma: float, min_samples: int = 8
) -> dict:
    train_keys = [key for key in feature_map if scene_ids[key] not in test_scenes]
    test_keys = [key for key in feature_map if scene_ids[key] in test_scenes]
    results: dict[str, dict] = {}
    for index, field in enumerate(fields):
        train_x, train_y, test_x, test_y = [], [], [], []
        for key in train_keys:
            if float(known[key][index]) > 0:
                train_x.append(feature_map[key][index])
                train_y.append(labels[key][index])
        for key in test_keys:
            if float(known[key][index]) > 0:
                test_x.append(feature_map[key][index])
                test_y.append(labels[key][index])
        if len(train_x) < min_samples or len(test_x) < 3:
            results[field] = {"n_train": len(train_x), "n_test": len(test_x), "skipped": True}
            continue
        X_train = torch.stack(train_x)
        y_train = torch.stack(train_y).reshape(-1, 1)
        X_test = torch.stack(test_x)
        y_test = torch.stack(test_y).reshape(-1, 1)
        lam = loo_lambda(X_train, y_train)
        prediction = kernel_ridge_predict(X_train, y_train, X_test, lam)
        score, mae = r2_and_mae(y_test, prediction)
        values = torch.cat((y_train, y_test)).reshape(-1)
        span = float(values.max() - values.min())
        # Null control: identical protocol on uninformative features. A negative R2
        # near this number means the probe carries no signal at all.
        generator = torch.Generator().manual_seed(1234)
        control_prediction = kernel_ridge_predict(
            torch.randn(X_train.shape, generator=generator),
            y_train,
            torch.randn(X_test.shape, generator=generator),
            lam,
        )
        control_score, _ = r2_and_mae(y_test, control_prediction)
        # The Fourier features oscillate at roughly 1/(2*pi*sigma) in value units, so
        # a linear probe needs about 12*pi*sigma samples per unit of the value range.
        needed = int(math.ceil(12.0 * math.pi * sigma * max(span, 1e-6))) if sigma > 0 else 0
        results[field] = {
            "n_train": len(train_x),
            "n_test": len(test_x),
            "r2": score,
            "mae": mae,
            "mae_over_range": (mae / span) if span > 1e-9 else None,
            "control_random_r2": control_score,
            "samples_needed": needed,
            "undersampled": len(train_x) < needed,
            "verdict": verdict(score),
        }
    return results


def probe_tasks(feature_map, task_onehot, scene_ids, test_scenes) -> dict:
    train_keys = [key for key in feature_map if scene_ids[key] not in test_scenes]
    test_keys = [key for key in feature_map if scene_ids[key] in test_scenes]
    if len(train_keys) < 16 or len(test_keys) < 4:
        return {}
    X_train = torch.stack([feature_map[key].mean(dim=0) for key in train_keys])
    y_train = torch.stack([task_onehot[key] for key in train_keys]).reshape(-1, len(TASK_NAMES))
    X_test = torch.stack([feature_map[key].mean(dim=0) for key in test_keys])
    y_test = torch.stack([task_onehot[key] for key in test_keys]).reshape(-1, len(TASK_NAMES))
    prediction = kernel_ridge_predict(X_train, y_train, X_test, float(X_train.shape[1]) * 1e-3)
    accuracy = float((prediction.argmax(dim=1) == y_test.argmax(dim=1)).float().mean())
    return {"accuracy": accuracy, "n_test": len(test_keys)}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    resolution = int(config["data"]["resolution"])
    sigma = float(config.get("lighting", {}).get("fourier_sigma", 5.0))
    split = {"val": "validation"}.get(args.split, args.split)
    dataset = TokenLightKontextDataset(config, split, materialize=False)
    if len(dataset) == 0:
        raise ValueError(f"dataset split {split!r} is empty")
    fields = dataset.schema.names
    lighting_tokens = len(fields)

    generator = torch.Generator().manual_seed(int(args.seed))
    order = torch.randperm(len(dataset), generator=generator)[: int(args.limit)].tolist()

    pipeline, _schema, dtype, model_path, lora_path = load_tokenlight_runtime(
        config, args.checkpoint.expanduser().resolve(), cpu_offload=args.cpu_offload
    )

    feature_maps: dict[str, dict[str, torch.Tensor]] = {"encoder": {}, "context": {}}
    labels: dict[str, torch.Tensor] = {}
    known: dict[str, torch.Tensor] = {}
    scene_ids: dict[str, str] = {}
    task_onehot: dict[str, torch.Tensor] = {}
    context_sources: set[str] = set()

    print(f"collecting {len(order)} samples from split {split!r}", flush=True)
    for position, index in enumerate(order):
        sample = dataset[index]
        key = f"{index:06d}"
        values = sample["lighting_values"]
        sample_known = sample["lighting_known"]
        packed = PackedLighting(
            values.numpy(), sample_known.numpy(), sample["lighting_valid"].numpy(),
            int(sample["lighting_task_id"]),
        )
        labels[key] = values.clone()
        known[key] = sample_known.clone()
        scene_ids[key] = sample["scene_id"]
        onehot = torch.zeros(len(TASK_NAMES))
        onehot[int(sample["lighting_task_id"])] = 1.0
        task_onehot[key] = onehot

        if args.features in ("both", "encoder"):
            feature_maps["encoder"][key] = encoder_features(pipeline, packed)
        if args.features in ("both", "context"):
            fixture_present = bool(sample["fixture_present"])
            context_tensor, context_source = context_features(
                pipeline,
                dtype,
                packed,
                to_pil(sample["condition_pixel_values"]),
                resolution=resolution,
                steps=int(args.steps),
                seed=int(args.seed) + position,
                fixture_mask=sample["fixture_mask"] if fixture_present else None,
                fixture_present=fixture_present,
                cpu_offload=args.cpu_offload,
                lighting_tokens=lighting_tokens,
            )
            feature_maps["context"][key] = context_tensor
            context_sources.add(context_source)
        if (position + 1) % 20 == 0 or position + 1 == len(order):
            print(f"  {position + 1}/{len(order)}", flush=True)

    if context_sources:
        print(f"context features read from: {', '.join(sorted(context_sources))}", flush=True)

    scenes = sorted(set(scene_ids.values()))
    shuffled = torch.randperm(len(scenes), generator=generator).tolist()
    test_count = max(1, min(len(scenes) - 1, int(round(len(scenes) * float(args.test_fraction)))))
    test_scenes = {scenes[i] for i in shuffled[:test_count]}

    report: dict = {
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "base_model": str(model_path),
        "lora": str(lora_path),
        "config": str(args.config.expanduser().resolve()),
        "split": split,
        "samples": len(order),
        "scenes": len(scenes),
        "test_scenes": len(test_scenes),
        "resolution": resolution,
        "features": args.features,
        "context_source": sorted(context_sources),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "fields": list(fields),
        "modes": {},
        "notes": [
            "encoder features test faithfulness of the input encoding and should score high by construction",
            "context features are the lighting tokens after the last transformer block during one generation step",
            "a high R2 means the parameters are linearly readable, not that the model uses them causally",
            "probe halves are scene-disjoint, so R2 is not inflated by repeated scenes",
        ],
    }
    for mode_name, feature_map in feature_maps.items():
        if not feature_map:
            continue
        report["modes"][mode_name] = {
            "fields": probe_fields(
                feature_map, labels, known, scene_ids, test_scenes, fields, sigma
            ),
            "task_classification": probe_tasks(feature_map, task_onehot, scene_ids, test_scenes),
        }

    diagnosis = ""
    encoder_mode = report["modes"].get("encoder")
    if encoder_mode:
        ambient_entry = encoder_mode["fields"].get("ambient", {})
        ambient_r2 = ambient_entry.get("r2")
        if ambient_r2 is None or ambient_r2 < 0.9:
            diagnosis = (
                "INVALID PROBE: encoder features are a deterministic function of the values, "
                "so a working probe must reach R2 near 1 for every field there. The context "
                "numbers are inconclusive. Raise --limit: with fourier_sigma="
                f"{sigma:g} each continuous field needs about "
                f"{int(math.ceil(12 * math.pi * sigma))} samples per unit of its range."
            )
        else:
            diagnosis = "sanity check passed: encoder features decode their own values"
    report["diagnosis"] = diagnosis

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for mode_name, mode in report["modes"].items():
        print(f"\n[{mode_name}] token states  (* = fewer samples than the Fourier features need)")
        header = (
            f"{'field':<24}{'n_tr':>6}{'n_te':>6}{'R2':>8}{'null':>8}"
            f"{'MAE':>9}{'MAE/span':>10}  verdict"
        )
        print(header)
        for field in fields:
            entry = mode["fields"].get(field, {})
            if entry.get("skipped"):
                continue
            r2_text = "n/a" if entry["r2"] is None else f"{entry['r2']:.3f}"
            null_text = "n/a" if entry.get("control_random_r2") is None else f"{entry['control_random_r2']:.3f}"
            span_text = "n/a" if entry["mae_over_range"] is None else f"{entry['mae_over_range']:.3f}"
            star = "*" if entry.get("undersampled") else " "
            print(
                f"{field:<24}{entry['n_train']:>6}{entry['n_test']:>6}{r2_text:>8}"
                f"{null_text:>8}{entry['mae']:>9.4f}{span_text:>10}  {entry['verdict']}{star}"
            )
        task = mode["task_classification"]
        if task:
            print(f"task identity accuracy: {task['accuracy']:.3f} over {task['n_test']} test samples")

    if diagnosis:
        print(f"\n{diagnosis}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
