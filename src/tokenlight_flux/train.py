from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import REQUIRED_MODEL_ENTRIES, load_config, validate_model_snapshot
from .dataset import TokenLightKontextDataset, collate
from .intrinsics import IntrinsicDecoder, ain_timestep_weight, intrinsic_losses
from .lighting import (
    FixtureMaskEncoder,
    LightingConditionedTransformer,
    LightingSchema,
    LightingTokenEncoder,
    SCHEMA_VERSION,
    make_text_free_condition,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FLUX.1-Kontext-dev LoRA on TokenLight pairs")
    parser.add_argument("--config", required=True)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Temporary override, useful for a smoke run")
    parser.add_argument("--resume", help="Override paths.resume_checkpoint; use 'latest' or a checkpoint directory")
    return parser.parse_args()


def dtype_for(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[name]


def attention_bias_enabled(config: dict[str, Any]) -> bool:
    """Whether the lighting attention-logits bias is active for this run."""
    return bool(config["model"].get("lighting_attention_bias_enabled", True))


def intrinsic_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Resolved AIN supervision settings; defaults match config validation."""
    intrinsic = config.get("intrinsic") or {}
    data_intrinsics = (config.get("data") or {}).get("intrinsics") or {}
    latent_resolution = int(config["data"]["resolution"]) // 8
    return {
        "enabled": bool(intrinsic.get("enabled", False)),
        "data_enabled": bool(data_intrinsics.get("enabled", False)),
        "require": bool(data_intrinsics.get("require", False)),
        "weight": float(intrinsic.get("weight", 0.1)),
        "albedo_weight": float(intrinsic.get("albedo_weight", 1.0)),
        "normal_weight": float(intrinsic.get("normal_weight", 1.0)),
        "irradiance_weight": float(intrinsic.get("irradiance_weight", 1.0)),
        "head_resolution": int(intrinsic.get("head_resolution", latent_resolution)),
        "hidden_channels": int(intrinsic.get("hidden_channels", 256)),
        "sigma_weight_power": float(intrinsic.get("sigma_weight_power", 1.0)),
        "sigma_weight_tau": float(intrinsic.get("sigma_weight_tau", 1.0)),
        "sigma_max": float(intrinsic.get("sigma_max", 1.0)),
    }


def ain_loss_weights(settings: dict[str, Any]) -> dict[str, float]:
    """Per-term AIN weights (lambda) handed to :func:`intrinsic_losses`."""
    return {
        "albedo": float(settings["albedo_weight"]),
        "normal": float(settings["normal_weight"]),
        "irradiance": float(settings["irradiance_weight"]),
    }


def encode_vae(
    vae: torch.nn.Module,
    images: torch.Tensor,
    dtype: torch.dtype,
    encode_mode: str,
) -> torch.Tensor:
    device = next(vae.parameters()).device
    posterior = vae.encode(images.to(device=device, dtype=dtype)).latent_dist
    latents = posterior.mode() if encode_mode == "mode" else posterior.sample()
    shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    scale = float(getattr(vae.config, "scaling_factor", 1.0) or 1.0)
    return (latents - shift) * scale


def pack_latents(pipeline_class: type, latents: torch.Tensor) -> torch.Tensor:
    return pipeline_class._pack_latents(
        latents,
        batch_size=latents.shape[0],
        num_channels_latents=latents.shape[1],
        height=latents.shape[2],
        width=latents.shape[3],
    )


def unpack_latents(
    pipeline_class: type,
    latents: torch.Tensor,
    resolution: int,
    vae_scale_factor: int,
) -> torch.Tensor:
    """Undo FLUX 2x2 patch packing, e.g. packed ``[B, S, 64]`` -> ``[B, 16, 120, 120]``."""
    unpack = getattr(pipeline_class, "_unpack_latents", None)
    if unpack is None:
        raise RuntimeError(
            f"{pipeline_class.__name__} has no _unpack_latents; the AIN head needs an "
            "unpacked VAE latent"
        )
    return unpack(
        latents,
        height=int(resolution),
        width=int(resolution),
        vae_scale_factor=int(vae_scale_factor),
    )


def make_image_ids(
    pipeline_class: type,
    latents: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    condition: bool,
) -> torch.Tensor:
    ids = pipeline_class._prepare_latent_image_ids(
        latents.shape[0], latents.shape[2] // 2, latents.shape[3] // 2, device, dtype
    )
    if condition:
        ids = ids.clone()
        ids[..., 0] = 1
    return ids


def calculate_dynamic_shift(scheduler_config: Any, image_seq_len: int) -> float:
    """Calculate FLUX's resolution-dependent flow shift from scheduler metadata."""
    if image_seq_len < 1:
        raise ValueError(f"image_seq_len must be positive, got {image_seq_len}")
    required = (
        "base_image_seq_len",
        "max_image_seq_len",
        "base_shift",
        "max_shift",
    )
    missing = [name for name in required if getattr(scheduler_config, name, None) is None]
    if missing:
        raise ValueError(
            "dynamic-shifting scheduler config is incomplete; missing " + ", ".join(missing)
        )
    base_seq_len = int(scheduler_config.base_image_seq_len)
    max_seq_len = int(scheduler_config.max_image_seq_len)
    if max_seq_len <= base_seq_len:
        raise ValueError(
            "scheduler max_image_seq_len must exceed base_image_seq_len, got "
            f"{max_seq_len} <= {base_seq_len}"
        )
    base_shift = float(scheduler_config.base_shift)
    max_shift = float(scheduler_config.max_shift)
    slope = (max_shift - base_shift) / float(max_seq_len - base_seq_len)
    intercept = base_shift - slope * base_seq_len
    return float(image_seq_len * slope + intercept)


def configure_training_timesteps(
    scheduler: Any,
    num_train_timesteps: int,
    image_seq_len: int,
    device: torch.device,
) -> float | None:
    """Build the training sigma schedule, including FLUX dynamic shifting when enabled."""
    kwargs: dict[str, Any] = {}
    mu: float | None = None
    if bool(getattr(scheduler.config, "use_dynamic_shifting", False)):
        mu = calculate_dynamic_shift(scheduler.config, image_seq_len)
        kwargs["mu"] = mu
    scheduler.set_timesteps(num_train_timesteps, device=device, **kwargs)
    return mu


def resolve_resume(config: dict[str, Any], run_dir: Path) -> Path | None:
    value = config["paths"].get("resume_checkpoint")
    if not value:
        return None
    if str(value) != "latest":
        path = Path(value).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path
    checkpoints: list[tuple[int, Path]] = []
    for path in run_dir.glob("checkpoint-*"):
        try:
            checkpoints.append((int(path.name.rsplit("-", 1)[1]), path))
        except ValueError:
            continue
    return max(checkpoints, default=(0, None))[1]


def prune_checkpoints(run_dir: Path, limit: int) -> None:
    if limit < 1:
        return
    checkpoints: list[tuple[int, Path]] = []
    for path in run_dir.glob("checkpoint-*"):
        try:
            checkpoints.append((int(path.name.rsplit("-", 1)[1]), path))
        except ValueError:
            continue
    for _, path in sorted(checkpoints)[: max(0, len(checkpoints) - limit)]:
        shutil.rmtree(path)


def print_contract(config: dict[str, Any]) -> None:
    model_path = validate_model_snapshot(config["paths"]["pretrained_model"], require_exists=True)
    schema = LightingSchema(int(config["model"]["max_lights"]))
    intrinsic = intrinsic_settings(config)
    print(
        json.dumps(
            {
                "config": config["_config_path"],
                "pretrained_model": str(model_path),
                "required_model_entries": list(REQUIRED_MODEL_ENTRIES),
                "dataset_root": config["paths"]["dataset_root"],
                "resolution": int(config["data"]["resolution"]),
                "tasks": list(config["data"]["tasks"]),
                "lora_rank": int(config["lora"]["rank"]),
                "lora_targets": list(config["lora"]["target_modules"]),
                "lighting_token_count": len(schema.names),
                "lighting_schema": list(schema.names),
                "lighting_fourier_features": int(config["lighting"]["fourier_features"]),
                "fixture_mask_enabled": bool(config["model"]["fixture_mask_enabled"]),
                "fixture_mask_stride": int(config["model"]["fixture_mask_stride"]),
                "lighting_attention_mass": float(
                    config["model"].get("lighting_attention_mass", 0.05)
                ),
                "lighting_attention_bias_enabled": attention_bias_enabled(config),
                "data_intrinsics_enabled": intrinsic["data_enabled"],
                "data_intrinsics_require": intrinsic["require"],
                "intrinsic_enabled": intrinsic["enabled"],
                "intrinsic_weight": intrinsic["weight"],
                "intrinsic_head_resolution": intrinsic["head_resolution"],
                "intrinsic_hidden_channels": intrinsic["hidden_channels"],
                "intrinsic_weights": ain_loss_weights(intrinsic),
                "intrinsic_sigma_weight_power": intrinsic["sigma_weight_power"],
                "intrinsic_sigma_weight_tau": intrinsic["sigma_weight_tau"],
                "intrinsic_sigma_max": intrinsic["sigma_max"],
                "composed_output_root": config["paths"].get("composed_output_root"),
                "network_access": "disabled by local_files_only=True",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def inspect_data(config: dict[str, Any]) -> None:
    for split in ("train", "validation"):
        dataset = TokenLightKontextDataset(config, split)
        sample = dataset[0]
        intrinsic_summary: dict[str, Any] = {}
        for name in (
            "intrinsic_albedo",
            "intrinsic_normal",
            "intrinsic_irradiance",
            "intrinsic_mask",
        ):
            if name not in sample:
                continue
            values = sample[name].float()
            intrinsic_summary[name] = {
                "shape": list(values.shape),
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
            }
        if "intrinsic_normal" in sample and "intrinsic_mask" in sample:
            length = sample["intrinsic_normal"].float().pow(2).sum(dim=0).sqrt()
            valid = sample["intrinsic_mask"][0] > 0
            if bool(valid.any()):
                intrinsic_summary["normal_length_in_mask"] = [
                    float(length[valid].min()),
                    float(length[valid].max()),
                ]
        print(
            json.dumps(
                {
                    "split": split,
                    "length": len(dataset),
                    "condition_shape": list(sample["condition_pixel_values"].shape),
                    "target_shape": list(sample["target_pixel_values"].shape),
                    "condition_range": [
                        float(sample["condition_pixel_values"].min()),
                        float(sample["condition_pixel_values"].max()),
                    ],
                    "target_range": [
                        float(sample["target_pixel_values"].min()),
                        float(sample["target_pixel_values"].max()),
                    ],
                    "task": sample["task_name"],
                    "control": sample["control"],
                    "lighting_token_count": int(sample["lighting_values"].numel()),
                    "lighting_known_count": int(sample["lighting_known"].sum()),
                    "lighting_valid_count": int(sample["lighting_valid"].sum()),
                    "fixture_present": bool(sample["fixture_present"]),
                    "fixture_mask_pixels": float(sample["fixture_mask"].sum()),
                    "intrinsics_enabled": dataset.intrinsics_enabled,
                    "intrinsic_head_resolution": dataset.head_resolution,
                    "intrinsic": intrinsic_summary,
                    "scene_id": sample["scene_id"],
                    "sample_seed": sample["sample_seed"],
                },
                ensure_ascii=False,
            )
        )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError("--max-steps must be positive")
        config["train"]["max_steps"] = args.max_steps
    if args.resume is not None:
        config["paths"]["resume_checkpoint"] = args.resume
    if args.check_config:
        print_contract(config)
        return
    if args.check_data:
        inspect_data(config)
        return

    model_path = validate_model_snapshot(config["paths"]["pretrained_model"])

    from accelerate import Accelerator
    from accelerate.utils import (
        DistributedDataParallelKwargs,
        ProjectConfiguration,
        set_seed,
    )
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxKontextPipeline
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from tqdm.auto import tqdm

    train_config = config["train"]
    mixed_precision = str(train_config["mixed_precision"])
    output_root = Path(config["paths"]["output_root"]).expanduser()
    run_dir = output_root / str(train_config["run_name"])
    project_config = ProjectConfiguration(
        project_dir=str(run_dir),
        logging_dir=str(run_dir / "tensorboard"),
    )
    ddp_config = DistributedDataParallelKwargs(
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=int(train_config["gradient_accumulation_steps"]),
        mixed_precision=None if mixed_precision == "no" else mixed_precision,
        log_with="tensorboard",
        project_config=project_config,
        kwargs_handlers=[ddp_config],
    )
    set_seed(int(train_config["seed"]), device_specific=True)
    weight_dtype = dtype_for(mixed_precision)
    if accelerator.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config["_config_path"], run_dir / "config.yaml")
    accelerator.wait_for_everyone()

    pipeline = FluxKontextPipeline.from_pretrained(
        model_path, dtype=weight_dtype, local_files_only=True
    )
    transformer = pipeline.transformer
    vae = pipeline.vae
    for module in (transformer, vae):
        module.requires_grad_(False)
    if bool(train_config.get("gradient_checkpointing", True)):
        transformer.enable_gradient_checkpointing()

    lora_config = config["lora"]
    transformer.add_adapter(
        LoraConfig(
            r=int(lora_config["rank"]),
            lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]),
            init_lora_weights="gaussian",
            target_modules=list(lora_config["target_modules"]),
        )
    )
    schema = LightingSchema(int(config["model"]["max_lights"]))
    context_dim = int(transformer.config.joint_attention_dim)
    lighting_config = config["lighting"]
    lighting_encoder = LightingTokenEncoder(
        schema=schema,
        context_dim=context_dim,
        hidden_dim=int(lighting_config["hidden_dim"]),
        fourier_features=int(lighting_config["fourier_features"]),
        fourier_sigma=float(lighting_config["fourier_sigma"]),
        fourier_seed=int(lighting_config["fourier_seed"]),
    )
    fixture_mask_encoder = None
    if bool(config["model"]["fixture_mask_enabled"]):
        fixture_mask_encoder = FixtureMaskEncoder(
            context_dim=context_dim,
            hidden_dim=int(config["model"]["fixture_mask_hidden_dim"]),
            stride=int(config["model"]["fixture_mask_stride"]),
        )
    intrinsic_config = intrinsic_settings(config)
    intrinsic_enabled = bool(intrinsic_config["enabled"])
    vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    latent_resolution = int(config["data"]["resolution"]) // vae_scale_factor
    intrinsic_decoder = None
    if intrinsic_enabled:
        # The AIN head reads the unpacked VAE latent, so it needs the VAE latent
        # channel count (16), not transformer.config.in_channels (64, packed).
        intrinsic_decoder = IntrinsicDecoder(
            latent_channels=int(vae.config.latent_channels),
            latent_resolution=latent_resolution,
            out_resolution=int(intrinsic_config["head_resolution"]),
            hidden_channels=int(intrinsic_config["hidden_channels"]),
        )
    model = LightingConditionedTransformer(
        transformer,
        lighting_encoder,
        fixture_mask_encoder,
        intrinsic_decoder,
        ddp_trainable_only=True,
        lighting_attention_mass=float(config["model"].get("lighting_attention_mass", 0.05)),
        lighting_attention_bias_enabled=attention_bias_enabled(config),
    )
    # Text is not a model condition in this method. Drop the pretrained text
    # components after pipeline construction so they are neither encoded nor moved to GPU.
    pipeline.text_encoder = None
    pipeline.text_encoder_2 = None
    pipeline.tokenizer = None
    pipeline.tokenizer_2 = None
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA injection produced zero trainable parameters")
    if mixed_precision == "fp16":
        for parameter in trainable:
            parameter.data = parameter.data.float()
    lora_parameter_count = sum(
        parameter.numel() for parameter in transformer.parameters() if parameter.requires_grad
    )
    lighting_parameter_count = sum(parameter.numel() for parameter in lighting_encoder.parameters())
    fixture_mask_parameter_count = (
        sum(parameter.numel() for parameter in fixture_mask_encoder.parameters())
        if fixture_mask_encoder is not None
        else 0
    )
    intrinsic_parameter_count = (
        sum(parameter.numel() for parameter in intrinsic_decoder.parameters())
        if intrinsic_decoder is not None
        else 0
    )
    ddp_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    expected_ddp_parameter_count = (
        lora_parameter_count
        + lighting_parameter_count
        + fixture_mask_parameter_count
        + intrinsic_parameter_count
    )
    if ddp_parameter_count != expected_ddp_parameter_count:
        raise RuntimeError(
            "DDP parameter contract mismatch: "
            f"registered={ddp_parameter_count}, expected={expected_ddp_parameter_count}"
        )
    if any(not parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("a frozen FLUX parameter was unexpectedly registered for DDP")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(train_config["learning_rate"]),
        betas=(0.9, 0.999),
        weight_decay=float(train_config["weight_decay"]),
        eps=1.0e-8,
    )
    dataset = TokenLightKontextDataset(config, "train")
    validation_dataset = TokenLightKontextDataset(config, "validation")
    if intrinsic_enabled:
        expected_head = int(intrinsic_config["head_resolution"])
        for split_dataset in (dataset, validation_dataset):
            if split_dataset.head_resolution != expected_head:
                raise RuntimeError(
                    "dataset and model disagree on intrinsic.head_resolution: "
                    f"{split_dataset.split}={split_dataset.head_resolution}, "
                    f"config={expected_head}"
                )
    loader = DataLoader(
        dataset,
        batch_size=int(train_config["micro_batch_size"]),
        shuffle=True,
        num_workers=int(config["data"].get("num_workers", 0)),
        pin_memory=True,
        collate_fn=collate,
        drop_last=True,
        generator=torch.Generator().manual_seed(int(train_config["seed"])),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(train_config["micro_batch_size"]),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 0)),
        pin_memory=True,
        collate_fn=collate,
        drop_last=False,
    )

    def save_hook(models: list[torch.nn.Module], weights: list[dict[str, torch.Tensor]], path: str) -> None:
        if accelerator.is_main_process:
            from safetensors.torch import save_file

            unwrapped = accelerator.unwrap_model(models[0])
            state = get_peft_model_state_dict(unwrapped.transformer)
            FluxKontextPipeline.save_lora_weights(
                path, transformer_lora_layers=state, safe_serialization=True
            )
            lighting_state = {
                key: value.detach().cpu().contiguous()
                for key, value in unwrapped.lighting_encoder.state_dict().items()
            }
            save_file(lighting_state, str(Path(path) / "lighting_encoder.safetensors"))
            if unwrapped.fixture_mask_encoder is not None:
                fixture_state = {
                    key: value.detach().cpu().contiguous()
                    for key, value in unwrapped.fixture_mask_encoder.state_dict().items()
                }
                save_file(
                    fixture_state,
                    str(Path(path) / "fixture_mask_encoder.safetensors"),
                )
            if unwrapped.intrinsic_decoder is not None:
                intrinsic_state = {
                    key: value.detach().cpu().contiguous()
                    for key, value in unwrapped.intrinsic_decoder.state_dict().items()
                }
                save_file(
                    intrinsic_state,
                    str(Path(path) / "intrinsic_decoder.safetensors"),
                )
            (Path(path) / "lighting_config.json").write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "fixture_edit_lit_source": True,
                        "schema_names": list(schema.names),
                        "max_lights": schema.max_lights,
                        "context_dim": context_dim,
                        "hidden_dim": int(lighting_config["hidden_dim"]),
                        "fourier_features": int(lighting_config["fourier_features"]),
                        "fourier_sigma": float(lighting_config["fourier_sigma"]),
                        "fourier_seed": int(lighting_config["fourier_seed"]),
                        "fixture_mask_enabled": fixture_mask_encoder is not None,
                        "fixture_mask_stride": int(config["model"]["fixture_mask_stride"]),
                        "fixture_mask_hidden_dim": int(
                            config["model"]["fixture_mask_hidden_dim"]
                        ),
                        "lighting_attention_mass": float(
                            config["model"].get("lighting_attention_mass", 0.05)
                        ),
                        "lighting_attention_bias_enabled": attention_bias_enabled(config),
                        "intrinsic_enabled": intrinsic_decoder is not None,
                        "intrinsic_head_resolution": int(
                            intrinsic_config["head_resolution"]
                        ),
                        "intrinsic_hidden_channels": int(
                            intrinsic_config["hidden_channels"]
                        ),
                        "text_conditioning": False,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        while weights:
            weights.pop()

    def load_hook(models: list[torch.nn.Module], path: str) -> None:
        from safetensors.torch import load_file

        model = accelerator.unwrap_model(models.pop())
        state = FluxKontextPipeline.lora_state_dict(path, local_files_only=True)
        transformer_state = {
            key.removeprefix("transformer."): value
            for key, value in state.items()
            if key.startswith("transformer.")
        }
        incompatible = set_peft_model_state_dict(
            model.transformer,
            transformer_state,
            adapter_name="default",
        )
        if getattr(incompatible, "unexpected_keys", None):
            raise RuntimeError(f"unexpected LoRA keys while resuming: {incompatible.unexpected_keys}")
        lighting_path = Path(path) / "lighting_encoder.safetensors"
        metadata_path = Path(path) / "lighting_config.json"
        if not lighting_path.is_file():
            raise FileNotFoundError(f"checkpoint has no lighting encoder: {lighting_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"checkpoint has no lighting metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.pop("fixture_edit_lit_source", None)
        expected_metadata = {
            "schema_version": SCHEMA_VERSION,
            "schema_names": list(schema.names),
            "max_lights": schema.max_lights,
            "context_dim": context_dim,
            "hidden_dim": int(lighting_config["hidden_dim"]),
            "fourier_features": int(lighting_config["fourier_features"]),
            "fourier_sigma": float(lighting_config["fourier_sigma"]),
            "fourier_seed": int(lighting_config["fourier_seed"]),
            "fixture_mask_enabled": fixture_mask_encoder is not None,
            "fixture_mask_stride": int(config["model"]["fixture_mask_stride"]),
            "fixture_mask_hidden_dim": int(config["model"]["fixture_mask_hidden_dim"]),
            "lighting_attention_mass": float(config["model"].get("lighting_attention_mass", 0.05)),
            "lighting_attention_bias_enabled": attention_bias_enabled(config),
            "text_conditioning": False,
        }
        # Checkpoints written before the bias switch existed always trained with
        # the bias enabled, so a missing key means true.
        metadata = {"lighting_attention_bias_enabled": True, **metadata}
        # AIN keys are checked separately so that checkpoints written before the
        # intrinsic head existed stay resumable while the head is disabled.
        intrinsic_metadata = {
            name: metadata.pop(name)
            for name in (
                "intrinsic_enabled",
                "intrinsic_head_resolution",
                "intrinsic_hidden_channels",
            )
            if name in metadata
        }
        if metadata != expected_metadata:
            raise RuntimeError(
                f"lighting checkpoint metadata mismatch: expected={expected_metadata}, actual={metadata}"
            )
        checkpoint_has_intrinsic = bool(intrinsic_metadata.get("intrinsic_enabled", False))
        if checkpoint_has_intrinsic != (intrinsic_decoder is not None):
            raise RuntimeError(
                "intrinsic_decoder presence differs between checkpoint "
                f"({checkpoint_has_intrinsic}) and current config "
                f"({intrinsic_decoder is not None}); start a new run instead of resuming"
            )
        if intrinsic_decoder is not None:
            if int(intrinsic_metadata.get("intrinsic_head_resolution", -1)) != (
                intrinsic_decoder.out_resolution
            ):
                raise RuntimeError(
                    "intrinsic head resolution differs from checkpoint: "
                    f"checkpoint={intrinsic_metadata.get('intrinsic_head_resolution')}, "
                    f"config={intrinsic_decoder.out_resolution}"
                )
            if int(intrinsic_metadata.get("intrinsic_hidden_channels", -1)) != (
                intrinsic_decoder.hidden_channels
            ):
                raise RuntimeError(
                    "intrinsic hidden channels differ from checkpoint: "
                    f"checkpoint={intrinsic_metadata.get('intrinsic_hidden_channels')}, "
                    f"config={intrinsic_decoder.hidden_channels}"
                )
            intrinsic_path = Path(path) / "intrinsic_decoder.safetensors"
            if not intrinsic_path.is_file():
                raise FileNotFoundError(
                    f"checkpoint has no intrinsic decoder: {intrinsic_path}"
                )
            missing, unexpected = model.intrinsic_decoder.load_state_dict(
                load_file(str(intrinsic_path), device="cpu"), strict=True
            )
            if missing or unexpected:
                raise RuntimeError(
                    f"intrinsic decoder checkpoint mismatch: missing={missing}, "
                    f"unexpected={unexpected}"
                )
        missing, unexpected = model.lighting_encoder.load_state_dict(
            load_file(str(lighting_path), device="cpu"), strict=True
        )
        if missing or unexpected:
            raise RuntimeError(f"lighting checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        if model.fixture_mask_encoder is not None:
            fixture_path = Path(path) / "fixture_mask_encoder.safetensors"
            if not fixture_path.is_file():
                raise RuntimeError(
                    "checkpoint predates fixture-mask conditioning and cannot be resumed "
                    f"with model.fixture_mask_enabled=true: {fixture_path}"
                )
            missing, unexpected = model.fixture_mask_encoder.load_state_dict(
                load_file(str(fixture_path), device="cpu"), strict=True
            )
            if missing or unexpected:
                raise RuntimeError(
                    f"fixture-mask checkpoint mismatch: missing={missing}, unexpected={unexpected}"
                )

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)
    # The backbone is intentionally unregistered from the wrapper, so move it
    # explicitly. Its LoRA parameters share identity with the registered
    # ParameterList and move together with the backbone.
    transformer.to(accelerator.device)
    model, optimizer, loader, validation_loader = accelerator.prepare(
        model, optimizer, loader, validation_loader
    )
    # The AIN head is invoked directly (it consumes the predicted clean latent,
    # not the transformer forward), so it is resolved once from the DDP wrapper.
    unwrapped = accelerator.unwrap_model(model)
    if accelerator.is_main_process:
        print(
            json.dumps(
                {
                    "ddp_mode": "trainable_parameters_only",
                    "ddp_parameter_count": ddp_parameter_count,
                    "lora_parameter_count": lora_parameter_count,
                    "lighting_encoder_parameter_count": lighting_parameter_count,
                    "fixture_mask_encoder_parameter_count": fixture_mask_parameter_count,
                    "intrinsic_decoder_parameter_count": intrinsic_parameter_count,
                    "intrinsic_enabled": intrinsic_enabled,
                    "intrinsic_head_resolution": int(intrinsic_config["head_resolution"]),
                    "intrinsic_weight": float(intrinsic_config["weight"]),
                    "latent_resolution": latent_resolution,
                    "frozen_backbone_parameter_count": sum(
                        parameter.numel()
                        for parameter in transformer.parameters()
                        if not parameter.requires_grad
                    ),
                    # Composed samples are exported by the offline
                    # `python precompose.py` pass; training never writes them.
                    "composed_export": (
                        "precompose.py"
                        if config["paths"].get("composed_output_root")
                        else "disabled"
                    ),
                }
            ),
            flush=True,
        )

    # Preserve any per-module dtype choices made by Diffusers while moving the VAE.
    vae.to(accelerator.device).eval()
    pipeline.vae = vae

    scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipeline.scheduler.config)
    num_train_timesteps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    scheduler_image_seq_len: int | None = None
    scheduler_mu: float | None = None

    global_step = 0
    resume_path = resolve_resume(config, run_dir)
    if resume_path is not None:
        accelerator.load_state(str(resume_path))
        if resume_path.name.startswith("checkpoint-"):
            global_step = int(resume_path.name.rsplit("-", 1)[1])
        else:
            resume_metadata_path = resume_path / "best_validation.json"
            if not resume_metadata_path.is_file():
                raise RuntimeError(
                    "cannot recover global step from nonstandard checkpoint path: "
                    f"{resume_path}"
                )
            global_step = int(
                json.loads(resume_metadata_path.read_text(encoding="utf-8"))["step"]
            )

    max_steps = int(train_config["max_steps"])
    checkpoint_every = int(train_config["checkpointing_steps"])
    max_grad_norm = float(train_config["max_grad_norm"])
    guidance_scale = float(train_config.get("guidance_scale", 3.5))
    vae_encode_mode = str(train_config.get("vae_encode_mode", "mode"))
    accelerator.init_trackers(str(train_config["run_name"]))
    model.train()
    transformer.train()
    progress_bar = tqdm(
        total=max_steps,
        initial=global_step,
        disable=not accelerator.is_local_main_process,
        desc="train",
        dynamic_ncols=True,
        unit="step",
    )
    validation_every = int(train_config.get("validation_steps", 500))
    validation_batches = int(train_config.get("validation_batches", 8))
    validation_seed = int(train_config.get("validation_seed", 12345))
    validation_tasks = tuple(config["data"]["tasks"])
    validation_task_indices = {name: index for index, name in enumerate(validation_tasks)}
    best_checkpoint_dir = run_dir / "best_checkpoint"
    best_record_path = run_dir / "best_validation.json"
    best_validation_loss = float("inf")
    best_validation_step: int | None = None
    if best_record_path.is_file() and best_checkpoint_dir.is_dir():
        best_record = json.loads(best_record_path.read_text(encoding="utf-8"))
        best_validation_loss = float(best_record["validation_loss"])
        best_validation_step = int(best_record["step"])

    @torch.no_grad()
    def run_validation(step: int) -> dict[str, float]:
        """Evaluate fixed validation samples/noise without updating trainable weights."""
        nonlocal best_validation_loss, best_validation_step
        if scheduler_image_seq_len is None:
            raise RuntimeError("validation cannot run before the training sigma schedule is configured")
        model.eval()
        transformer.eval()
        generator = torch.Generator(device=accelerator.device).manual_seed(validation_seed)
        # total sum/count, one sum/count pair per task, then ablated-mask
        # sum/count, then one sum/count pair per AIN term.
        intrinsic_stats_offset = 4 + 2 * len(validation_tasks)
        stats = torch.zeros(
            intrinsic_stats_offset + 6,
            device=accelerator.device,
            dtype=torch.float64,
        )
        batches_seen = 0
        for validation_batch in validation_loader:
            if batches_seen >= validation_batches:
                break
            batches_seen += 1
            target_latents = encode_vae(
                vae,
                validation_batch["target_pixel_values"],
                weight_dtype,
                "mode",
            )
            condition_latents = encode_vae(
                vae,
                validation_batch["condition_pixel_values"],
                weight_dtype,
                "mode",
            )
            context_embeds, pooled_context, context_ids = make_text_free_condition(
                accelerator.unwrap_model(model).transformer,
                batch_size=validation_batch["target_pixel_values"].shape[0],
                device=accelerator.device,
                dtype=weight_dtype,
            )
            target_ids = make_image_ids(
                FluxKontextPipeline, target_latents, accelerator.device, weight_dtype, False
            )
            condition_ids = make_image_ids(
                FluxKontextPipeline, condition_latents, accelerator.device, weight_dtype, True
            )
            clean_target = pack_latents(FluxKontextPipeline, target_latents)
            condition = pack_latents(FluxKontextPipeline, condition_latents)
            if int(clean_target.shape[1]) != scheduler_image_seq_len:
                raise RuntimeError(
                    "validation image sequence length differs from training: "
                    f"validation={clean_target.shape[1]}, training={scheduler_image_seq_len}"
                )
            noise = torch.randn(
                clean_target.shape,
                generator=generator,
                device=clean_target.device,
                dtype=clean_target.dtype,
            )
            timestep_indices = torch.randint(
                0,
                num_train_timesteps,
                (clean_target.shape[0],),
                generator=generator,
                device=accelerator.device,
            )
            timesteps = scheduler.timesteps[timestep_indices].to(dtype=weight_dtype)
            sigmas = scheduler.sigmas[timestep_indices].to(
                device=accelerator.device, dtype=clean_target.dtype
            ).view(-1, *([1] * (clean_target.ndim - 1)))
            ain_weight = (
                ain_timestep_weight(sigmas, intrinsic_config)
                if intrinsic_enabled and "intrinsic_albedo" in validation_batch
                else None
            )
            noisy_target = (1.0 - sigmas) * clean_target + sigmas * noise
            hidden_states = torch.cat((noisy_target, condition), dim=1)
            image_ids = torch.cat((target_ids, condition_ids), dim=-2)
            raw_transformer = accelerator.unwrap_model(model).transformer
            guidance = None
            if bool(getattr(raw_transformer.config, "guidance_embeds", False)):
                guidance = torch.full(
                    (hidden_states.shape[0],),
                    guidance_scale,
                    device=accelerator.device,
                    dtype=weight_dtype,
                )
            autocast = (
                torch.autocast("cuda", dtype=weight_dtype)
                if accelerator.device.type == "cuda" and mixed_precision != "no"
                else nullcontext()
            )
            ain_terms: dict[str, float] | None = None
            with autocast:
                prediction = model(
                    hidden_states=hidden_states,
                    timestep=timesteps / 1000.0,
                    guidance=guidance,
                    pooled_projections=pooled_context,
                    encoder_hidden_states=context_embeds,
                    txt_ids=context_ids,
                    img_ids=image_ids,
                    lighting_values=validation_batch["lighting_values"],
                    lighting_known=validation_batch["lighting_known"],
                    lighting_valid=validation_batch["lighting_valid"],
                    lighting_task_ids=validation_batch["lighting_task_ids"],
                    fixture_mask=validation_batch["fixture_mask"],
                    fixture_present=validation_batch["fixture_present"],
                    return_dict=False,
                )[0]
                prediction = prediction[:, : clean_target.shape[1]]
                flow_target = noise - clean_target
                sample_losses = (prediction.float() - flow_target.float()).square().flatten(1).mean(1)

                if ain_weight is not None:
                    # Same clean-latent estimate as training; float32 first so the
                    # subtraction of two close bf16 values does not lose precision.
                    clean_prediction = (
                        noisy_target.float() - sigmas.float() * prediction.float()
                    ).to(weight_dtype)
                    clean_prediction = unpack_latents(
                        FluxKontextPipeline,
                        clean_prediction,
                        resolution=int(config["data"]["resolution"]),
                        vae_scale_factor=vae_scale_factor,
                    )
                    _, ain_terms = intrinsic_losses(
                        unwrapped.intrinsic_decoder(clean_prediction),
                        validation_batch,
                        sample_weight=ain_weight,
                        weights=ain_loss_weights(intrinsic_config),
                    )

                in_scene_indices = [
                    index
                    for index, name in enumerate(validation_batch["task_name"])
                    if str(name) == "in_scene_light"
                ]
                if in_scene_indices and fixture_mask_encoder is not None:
                    ablated_prediction = model(
                        hidden_states=hidden_states,
                        timestep=timesteps / 1000.0,
                        guidance=guidance,
                        pooled_projections=pooled_context,
                        encoder_hidden_states=context_embeds,
                        txt_ids=context_ids,
                        img_ids=image_ids,
                        lighting_values=validation_batch["lighting_values"],
                        lighting_known=validation_batch["lighting_known"],
                        lighting_valid=validation_batch["lighting_valid"],
                        lighting_task_ids=validation_batch["lighting_task_ids"],
                        fixture_mask=torch.zeros_like(validation_batch["fixture_mask"]),
                        fixture_present=torch.zeros_like(validation_batch["fixture_present"]),
                        return_dict=False,
                    )[0]
                    ablated_prediction = ablated_prediction[:, : clean_target.shape[1]]
                    ablated_losses = (
                        (ablated_prediction.float() - flow_target.float())
                        .square()
                        .flatten(1)
                        .mean(1)
                    )

            stats[0] += sample_losses.double().sum()
            stats[1] += sample_losses.numel()
            for sample_index, task_name in enumerate(validation_batch["task_name"]):
                task_index = validation_task_indices[str(task_name)]
                offset = 2 + 2 * task_index
                stats[offset] += sample_losses[sample_index].double()
                stats[offset + 1] += 1
            if in_scene_indices and fixture_mask_encoder is not None:
                ablation_offset = 2 + 2 * len(validation_tasks)
                selected = ablated_losses[in_scene_indices]
                stats[ablation_offset] += selected.double().sum()
                stats[ablation_offset + 1] += selected.numel()
            if ain_terms is not None:
                ain_mask = validation_batch["intrinsic_mask"].float()
                ain_mask = ain_mask * ain_weight.float().view(-1, 1, 1, 1)
                denominator = ain_mask.sum().double()
                terms = torch.tensor(
                    [ain_terms["albedo"], ain_terms["normal"], ain_terms["irradiance"]],
                    device=accelerator.device,
                    dtype=torch.float64,
                )
                # Weight each batch mean by its valid-pixel count so the ratio of
                # the sums below is the exact loss over every validation pixel.
                stats[intrinsic_stats_offset : intrinsic_stats_offset + 6 : 2] += (
                    terms * denominator
                )
                stats[intrinsic_stats_offset + 1 : intrinsic_stats_offset + 6 : 2] += denominator

        stats = accelerator.reduce(stats, reduction="sum")
        if stats[1].item() == 0:
            raise RuntimeError("validation loader produced no samples")
        metrics = {"validation/loss": float((stats[0] / stats[1]).item())}
        for task_index, task_name in enumerate(validation_tasks):
            offset = 2 + 2 * task_index
            if stats[offset + 1].item() > 0:
                metrics[f"validation/{task_name}_loss"] = float(
                    (stats[offset] / stats[offset + 1]).item()
                )
        ablation_offset = 2 + 2 * len(validation_tasks)
        if stats[ablation_offset + 1].item() > 0:
            ablated_loss = float(
                (stats[ablation_offset] / stats[ablation_offset + 1]).item()
            )
            in_scene_loss = metrics.get("validation/in_scene_light_loss")
            if in_scene_loss is not None:
                metrics["validation/in_scene_mask_ablated_loss"] = ablated_loss
                metrics["validation/in_scene_mask_ablation_gap"] = (
                    ablated_loss - in_scene_loss
                )
        # AIN metrics are reported separately and never mixed into validation/loss,
        # so best_checkpoint selection stays comparable with past runs.
        intrinsic_values: dict[str, float] = {}
        for term_index, name in enumerate(("albedo", "normal", "irradiance")):
            offset = intrinsic_stats_offset + 2 * term_index
            if stats[offset + 1].item() > 0:
                intrinsic_values[name] = float((stats[offset] / stats[offset + 1]).item())
        intrinsic_weights = ain_loss_weights(intrinsic_config)
        for name, value in intrinsic_values.items():
            metrics[f"validation/intrinsic_{name}"] = value
        if len(intrinsic_values) == 3:
            metrics["validation/intrinsic_total"] = sum(
                intrinsic_weights[name] * intrinsic_values[name] for name in intrinsic_values
            )
        accelerator.log(metrics, step=step)
        current_validation_loss = metrics["validation/loss"]
        is_best = current_validation_loss < best_validation_loss
        if is_best:
            best_validation_loss = current_validation_loss
            best_validation_step = step
        if accelerator.is_main_process:
            progress_bar.write(
                f"validation step={step} loss={metrics['validation/loss']:.6f} "
                f"samples={int(stats[1].item())} best={is_best}"
                + (
                    f" ain={metrics['validation/intrinsic_total']:.5f}"
                    if "validation/intrinsic_total" in metrics
                    else ""
                )
            )
        model.train()
        transformer.train()
        if is_best:
            accelerator.save_state(str(best_checkpoint_dir))
            if accelerator.is_main_process:
                best_record = {
                    "step": step,
                    "validation_loss": current_validation_loss,
                    "sample_count": int(stats[1].item()),
                    "metrics": metrics,
                    "checkpoint": str(best_checkpoint_dir),
                }
                serialized_record = json.dumps(best_record, indent=2) + "\n"
                best_record_path.write_text(serialized_record, encoding="utf-8")
                (best_checkpoint_dir / "best_validation.json").write_text(
                    serialized_record,
                    encoding="utf-8",
                )
            accelerator.wait_for_everyone()
        return metrics

    while global_step < max_steps:
        for batch in loader:
            grad_norm: torch.Tensor | float | None = None
            with accelerator.accumulate(model):
                with torch.no_grad():
                    target_latents = encode_vae(
                        vae, batch["target_pixel_values"], weight_dtype, vae_encode_mode
                    )
                    condition_latents = encode_vae(
                        vae, batch["condition_pixel_values"], weight_dtype, vae_encode_mode
                    )
                    context_embeds, pooled_context, context_ids = make_text_free_condition(
                        accelerator.unwrap_model(model).transformer,
                        batch_size=batch["target_pixel_values"].shape[0],
                        device=accelerator.device,
                        dtype=weight_dtype,
                    )

                target_ids = make_image_ids(
                    FluxKontextPipeline, target_latents, accelerator.device, weight_dtype, False
                )
                condition_ids = make_image_ids(
                    FluxKontextPipeline, condition_latents, accelerator.device, weight_dtype, True
                )
                clean_target = pack_latents(FluxKontextPipeline, target_latents)
                condition = pack_latents(FluxKontextPipeline, condition_latents)
                current_image_seq_len = int(clean_target.shape[1])
                if scheduler_image_seq_len != current_image_seq_len:
                    scheduler_mu = configure_training_timesteps(
                        scheduler,
                        num_train_timesteps=num_train_timesteps,
                        image_seq_len=current_image_seq_len,
                        device=accelerator.device,
                    )
                    scheduler_image_seq_len = current_image_seq_len
                    if accelerator.is_main_process:
                        print(
                            json.dumps(
                                {
                                    "scheduler": "FlowMatchEulerDiscreteScheduler",
                                    "resolution": int(config["data"]["resolution"]),
                                    "target_image_seq_len": scheduler_image_seq_len,
                                    "dynamic_shift_mu": scheduler_mu,
                                    "num_train_timesteps": num_train_timesteps,
                                }
                            ),
                            flush=True,
                        )
                noise = torch.randn_like(clean_target)
                timestep_indices = torch.randint(
                    0, num_train_timesteps, (clean_target.shape[0],), device=accelerator.device
                )
                timesteps = scheduler.timesteps[timestep_indices].to(dtype=weight_dtype)
                sigmas = scheduler.sigmas[timestep_indices].to(
                    device=accelerator.device, dtype=clean_target.dtype
                ).view(-1, *([1] * (clean_target.ndim - 1)))
                ain_weight = (
                    ain_timestep_weight(sigmas, intrinsic_config)
                    if intrinsic_enabled and "intrinsic_albedo" in batch
                    else None
                )
                noisy_target = (1.0 - sigmas) * clean_target + sigmas * noise
                hidden_states = torch.cat((noisy_target, condition), dim=1)
                image_ids = torch.cat((target_ids, condition_ids), dim=-2)

                raw_transformer = accelerator.unwrap_model(model).transformer
                guidance = None
                if bool(getattr(raw_transformer.config, "guidance_embeds", False)):
                    guidance = torch.full(
                        (hidden_states.shape[0],),
                        guidance_scale,
                        device=accelerator.device,
                        dtype=weight_dtype,
                    )
                autocast = (
                    torch.autocast("cuda", dtype=weight_dtype)
                    if accelerator.device.type == "cuda" and mixed_precision != "no"
                    else nullcontext()
                )
                with autocast:
                    prediction = model(
                        hidden_states=hidden_states,
                        timestep=timesteps / 1000.0,
                        guidance=guidance,
                        pooled_projections=pooled_context,
                        encoder_hidden_states=context_embeds,
                        txt_ids=context_ids,
                        img_ids=image_ids,
                        lighting_values=batch["lighting_values"],
                        lighting_known=batch["lighting_known"],
                        lighting_valid=batch["lighting_valid"],
                        lighting_task_ids=batch["lighting_task_ids"],
                        fixture_mask=batch["fixture_mask"],
                        fixture_present=batch["fixture_present"],
                        return_dict=False,
                    )[0]
                    prediction = prediction[:, : clean_target.shape[1]]
                    flow_target = noise - clean_target
                    flow_loss = torch.mean((prediction.float() - flow_target.float()) ** 2)

                    loss = flow_loss
                    ain_stats: dict[str, float] = {}
                    if ain_weight is not None:
                        # x0 = noisy - sigma * v_hat. Compute in float32 first:
                        # subtracting two close bf16 values loses too much.
                        clean_prediction = (
                            noisy_target.float() - sigmas.float() * prediction.float()
                        ).to(weight_dtype)
                        clean_prediction = unpack_latents(
                            FluxKontextPipeline,
                            clean_prediction,
                            resolution=int(config["data"]["resolution"]),
                            vae_scale_factor=vae_scale_factor,
                        )
                        decoded = unwrapped.intrinsic_decoder(clean_prediction)
                        ain_total, ain_stats = intrinsic_losses(
                            decoded,
                            batch,
                            sample_weight=ain_weight,
                            weights=ain_loss_weights(intrinsic_config),
                        )
                        loss = loss + float(intrinsic_config["weight"]) * ain_total

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(trainable, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                mean_loss = accelerator.gather(loss.detach().reshape(1)).mean().item()
                mean_flow_loss = accelerator.gather(flow_loss.detach().reshape(1)).mean().item()
                mean_timestep = accelerator.gather(
                    (timesteps.detach().float() / 1000.0).reshape(-1)
                ).mean().item()
                mean_sigma = accelerator.gather(sigmas.detach().float().reshape(-1)).mean().item()
                current_lr = float(optimizer.param_groups[0]["lr"])
                grad_norm_value = (
                    float(grad_norm.detach().float().item())
                    if isinstance(grad_norm, torch.Tensor)
                    else float(grad_norm or 0.0)
                )
                metrics = {
                    "train/loss": mean_loss,
                    # Logged separately so the intrinsic run stays directly
                    # comparable with the flow-only baseline.
                    "train/flow_loss": mean_flow_loss,
                    "train/learning_rate": current_lr,
                    "train/grad_norm": grad_norm_value,
                    "train/timestep_mean": mean_timestep,
                    "train/sigma_mean": mean_sigma,
                }
                if ain_stats:
                    ain_names = ("albedo", "normal", "irradiance", "total")
                    gathered = accelerator.gather(
                        torch.tensor(
                            [ain_stats[name] for name in ain_names],
                            device=accelerator.device,
                        )
                    ).reshape(-1, len(ain_names)).mean(dim=0)
                    for name, value in zip(ain_names, gathered.tolist()):
                        metrics[f"train/intrinsic_{name}"] = float(value)
                    weight_stats = accelerator.gather(
                        torch.tensor(
                            [
                                float(ain_weight.mean()),
                                float(
                                    (ain_weight * sigmas.detach().float().reshape(-1)).mean()
                                ),
                            ],
                            device=accelerator.device,
                        )
                    ).reshape(-1, 2).mean(dim=0)
                    metrics["train/ain_weight_mean"] = float(weight_stats[0])
                    metrics["train/ain_weight_effective_mean"] = float(weight_stats[1])
                if accelerator.device.type == "cuda":
                    metrics["system/max_memory_allocated_gib"] = (
                        torch.cuda.max_memory_allocated(accelerator.device) / (1024**3)
                    )
                    metrics["system/max_memory_reserved_gib"] = (
                        torch.cuda.max_memory_reserved(accelerator.device) / (1024**3)
                    )
                accelerator.log(metrics, step=global_step)
                progress_bar.update(1)
                progress_bar.set_postfix(
                    loss=f"{mean_loss:.4f}",
                    lr=f"{current_lr:.2e}",
                    grad=f"{grad_norm_value:.3f}",
                    task=batch["task_name"][0] if batch["task_name"] else "-",
                    mem=(
                        f"{metrics['system/max_memory_allocated_gib']:.1f}G"
                        if "system/max_memory_allocated_gib" in metrics
                        else "-"
                    ),
                )
                if global_step % validation_every == 0:
                    run_validation(global_step)
                if global_step % checkpoint_every == 0:
                    accelerator.save_state(str(run_dir / f"checkpoint-{global_step}"))
                    if accelerator.is_main_process:
                        prune_checkpoints(run_dir, int(train_config.get("checkpoints_total_limit", 0)))
                if global_step >= max_steps:
                    break

    progress_bar.close()
    accelerator.wait_for_everyone()
    final_dir = run_dir / "final"
    accelerator.save_state(str(final_dir))
    if accelerator.is_main_process:
        (final_dir / "training_summary.json").write_text(
            json.dumps(
                {
                    "global_step": global_step,
                    "base_model": str(model_path),
                    "trainable_parameters": sum(parameter.numel() for parameter in trainable),
                    "lora_parameters": lora_parameter_count,
                    "lighting_encoder_parameters": lighting_parameter_count,
                    "fixture_mask_encoder_parameters": fixture_mask_parameter_count,
                    "intrinsic_decoder_parameters": intrinsic_parameter_count,
                    "intrinsic_enabled": intrinsic_enabled,
                    "intrinsic_weight": float(intrinsic_config["weight"]),
                    "intrinsic_loss_weights": ain_loss_weights(intrinsic_config),
                    "intrinsic_head_resolution": int(intrinsic_config["head_resolution"]),
                    "intrinsic_hidden_channels": int(intrinsic_config["hidden_channels"]),
                    "intrinsic_sigma_weight_power": float(
                        intrinsic_config["sigma_weight_power"]
                    ),
                    "intrinsic_sigma_weight_tau": float(intrinsic_config["sigma_weight_tau"]),
                    "intrinsic_sigma_max": float(intrinsic_config["sigma_max"]),
                    "ddp_parameters": ddp_parameter_count,
                    "ddp_mode": "trainable_parameters_only",
                    "world_size": accelerator.num_processes,
                    "target_image_seq_len": scheduler_image_seq_len,
                    "dynamic_shift_mu": scheduler_mu,
                    "best_validation_loss": (
                        best_validation_loss if best_validation_step is not None else None
                    ),
                    "best_validation_step": best_validation_step,
                    "best_checkpoint": str(best_checkpoint_dir),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    accelerator.end_training()
