"""
Utilities for LoRA weight management in HeartMuLa.
"""
import json
from pathlib import Path
from typing import Dict, Any, Optional, Union

import torch
from torch import nn
from torchtune.modules.peft import (
    get_adapter_params,
    get_adapter_state_dict,
    get_merged_lora_ckpt,
    set_trainable_params,
)

from .lora_config import HeartMuLaLoRAConfig


def freeze_base_model(model: nn.Module) -> Dict[str, nn.Parameter]:
    """
    Freeze all base model parameters and return adapter parameters.

    This sets requires_grad=False for all non-LoRA parameters and
    requires_grad=True for LoRA parameters.

    Args:
        model: Model with LoRA adapters.

    Returns:
        Dictionary mapping parameter names to adapter parameters.
    """
    adapter_params = get_adapter_params(model)
    set_trainable_params(model, adapter_params)
    return adapter_params


def get_trainable_params_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get information about trainable parameters in the model.

    Args:
        model: Model with LoRA adapters.

    Returns:
        Dictionary with parameter counts and percentages.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_percent": 100.0 * trainable_params / total_params if total_params > 0 else 0,
    }


def save_lora_weights(
    model: nn.Module,
    output_path: Union[str, Path],
    lora_config: HeartMuLaLoRAConfig,
    save_merged: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save LoRA adapter weights separately from base model.

    Args:
        model: Model with LoRA adapters.
        output_path: Directory to save weights.
        lora_config: LoRA configuration used for training.
        save_merged: Also save merged weights (base + LoRA).
        metadata: Optional metadata to save with the weights.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract and save adapter weights only
    full_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    adapter_state_dict = get_adapter_state_dict(full_state_dict)

    torch.save(adapter_state_dict, output_path / "lora_adapter.pt")

    # Save LoRA config
    config_dict = lora_config.to_dict()
    if metadata:
        config_dict["metadata"] = metadata

    with open(output_path / "lora_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"Saved LoRA adapter weights to {output_path / 'lora_adapter.pt'}")
    print(f"Adapter size: {sum(v.numel() for v in adapter_state_dict.values()):,} parameters")

    # Optionally save merged weights
    if save_merged:
        # Handle different ranks for backbone vs decoder
        decoder_rank = lora_config.get_decoder_rank()
        decoder_alpha = lora_config.get_decoder_alpha()
        backbone_rank = lora_config.lora_rank
        backbone_alpha = lora_config.lora_alpha

        if decoder_rank != backbone_rank or decoder_alpha != backbone_alpha:
            # Merge backbone and decoder separately
            backbone_dict = {k: v for k, v in full_state_dict.items() if not k.startswith("decoder.")}
            decoder_dict = {k: v for k, v in full_state_dict.items() if k.startswith("decoder.")}

            merged_backbone = get_merged_lora_ckpt(
                backbone_dict.copy(),
                rank=backbone_rank,
                alpha=backbone_alpha,
            )
            merged_decoder = get_merged_lora_ckpt(
                decoder_dict.copy(),
                rank=decoder_rank,
                alpha=decoder_alpha,
            )
            merged_state_dict = {**merged_backbone, **merged_decoder}
        else:
            merged_state_dict = get_merged_lora_ckpt(
                full_state_dict.copy(),
                rank=backbone_rank,
                alpha=backbone_alpha,
            )

        torch.save(merged_state_dict, output_path / "merged_model.pt")
        print(f"Saved merged weights to {output_path / 'merged_model.pt'}")


def load_lora_weights(
    model: nn.Module,
    lora_path: Union[str, Path],
    strict: bool = False,
) -> nn.Module:
    """
    Load LoRA adapter weights into a model.

    Args:
        model: Model with LoRA architecture (adapters already created).
        lora_path: Path to directory containing lora_adapter.pt.
        strict: Whether to require all keys to match.

    Returns:
        Model with loaded adapter weights.
    """
    lora_path = Path(lora_path)
    adapter_path = lora_path / "lora_adapter.pt"

    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}")

    adapter_state_dict = torch.load(adapter_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(adapter_state_dict, strict=False)

    if strict and (missing or unexpected):
        raise ValueError(f"Missing keys: {missing}, Unexpected keys: {unexpected}")

    print(f"Loaded LoRA adapter from {adapter_path}")
    return model


def load_lora_config(lora_path: Union[str, Path]) -> HeartMuLaLoRAConfig:
    """
    Load LoRA configuration from a saved checkpoint.

    Args:
        lora_path: Path to directory containing lora_config.json.

    Returns:
        HeartMuLaLoRAConfig loaded from file.
    """
    lora_path = Path(lora_path)
    config_path = lora_path / "lora_config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"LoRA config not found at {config_path}")

    with open(config_path, "r") as f:
        config_dict = json.load(f)

    # Remove metadata if present
    config_dict.pop("metadata", None)

    return HeartMuLaLoRAConfig.from_dict(config_dict)


def merge_lora_weights(
    base_model_path: Union[str, Path],
    lora_path: Union[str, Path],
    output_path: Union[str, Path],
) -> None:
    """
    Merge LoRA weights into base model and save as standalone checkpoint.

    This is useful for deployment without LoRA overhead.

    Args:
        base_model_path: Path to base HeartMuLa checkpoint.
        lora_path: Path to LoRA adapter weights.
        output_path: Where to save merged model.
    """
    from safetensors.torch import load_file, save_file

    base_model_path = Path(base_model_path)
    lora_path = Path(lora_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load LoRA config
    lora_config = load_lora_config(lora_path)

    # Load base model state
    if (base_model_path / "model.safetensors").exists():
        base_state_dict = load_file(base_model_path / "model.safetensors")
    else:
        # Handle sharded checkpoints
        base_state_dict = {}
        for shard in sorted(base_model_path.glob("model*.safetensors")):
            base_state_dict.update(load_file(shard))

    # Load LoRA state
    lora_state_dict = torch.load(lora_path / "lora_adapter.pt", map_location="cpu")

    # Merge - handle different ranks for backbone vs decoder
    full_state_dict = {**base_state_dict, **lora_state_dict}

    decoder_rank = lora_config.get_decoder_rank()
    decoder_alpha = lora_config.get_decoder_alpha()
    backbone_rank = lora_config.lora_rank
    backbone_alpha = lora_config.lora_alpha

    if decoder_rank != backbone_rank or decoder_alpha != backbone_alpha:
        # Merge backbone and decoder separately
        backbone_dict = {k: v for k, v in full_state_dict.items() if not k.startswith("decoder.")}
        decoder_dict = {k: v for k, v in full_state_dict.items() if k.startswith("decoder.")}

        merged_backbone = get_merged_lora_ckpt(
            backbone_dict,
            rank=backbone_rank,
            alpha=backbone_alpha,
        )
        merged_decoder = get_merged_lora_ckpt(
            decoder_dict,
            rank=decoder_rank,
            alpha=decoder_alpha,
        )
        merged_state_dict = {**merged_backbone, **merged_decoder}
    else:
        merged_state_dict = get_merged_lora_ckpt(
            full_state_dict,
            rank=backbone_rank,
            alpha=backbone_alpha,
        )

    # Save as safetensors
    save_file(merged_state_dict, output_path / "model.safetensors")

    # Copy config
    import shutil
    if (base_model_path / "config.json").exists():
        shutil.copy(base_model_path / "config.json", output_path / "config.json")

    print(f"Merged model saved to {output_path}")


def estimate_lora_memory(
    lora_config: HeartMuLaLoRAConfig,
    batch_size: int = 1,
    sequence_length: int = 4096,
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, float]:
    """
    Estimate memory requirements for LoRA fine-tuning.

    Args:
        lora_config: LoRA configuration.
        batch_size: Training batch size.
        sequence_length: Maximum sequence length.
        dtype: Model dtype.

    Returns:
        Dictionary with memory estimates in GB.
    """
    bytes_per_param = 2 if dtype in (torch.bfloat16, torch.float16) else 4

    # Estimate LoRA parameters
    param_info = lora_config.estimate_trainable_params()
    lora_params = param_info["total_params"]

    # Base model (3B params)
    base_model_params = 3_000_000_000
    base_model_gb = base_model_params * bytes_per_param / 1e9

    # LoRA parameters
    lora_params_gb = lora_params * bytes_per_param / 1e9

    # Optimizer states (AdamW: 2x for momentum, 2x for variance)
    # Only for trainable params
    optimizer_gb = lora_params * 4 * 4 / 1e9  # FP32 optimizer states

    # Gradients (only for trainable params)
    gradients_gb = lora_params * bytes_per_param / 1e9

    # Activations (rough estimate)
    embed_dim = 3072
    num_layers = 28
    activations_per_layer = batch_size * sequence_length * embed_dim * 2  # Forward + backward
    activations_gb = num_layers * activations_per_layer * bytes_per_param / 1e9

    return {
        "base_model_gb": base_model_gb,
        "lora_params_gb": lora_params_gb,
        "optimizer_states_gb": optimizer_gb,
        "gradients_gb": gradients_gb,
        "activations_gb": activations_gb,
        "total_estimate_gb": base_model_gb + lora_params_gb + optimizer_gb + gradients_gb + activations_gb,
        "lora_trainable_params": lora_params,
    }


def print_trainable_parameters(model: nn.Module) -> None:
    """
    Print a summary of trainable parameters in the model.

    Args:
        model: Model to analyze.
    """
    info = get_trainable_params_info(model)

    print("=" * 50)
    print("Trainable Parameters Summary")
    print("=" * 50)
    print(f"Total parameters:     {info['total_params']:>15,}")
    print(f"Trainable parameters: {info['trainable_params']:>15,}")
    print(f"Frozen parameters:    {info['frozen_params']:>15,}")
    print(f"Trainable %:          {info['trainable_percent']:>14.2f}%")
    print("=" * 50)
