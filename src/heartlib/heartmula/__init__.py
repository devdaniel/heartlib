"""
HeartMuLa - Music Generation Language Model

This module provides the HeartMuLa model for music generation,
including LoRA support for parameter-efficient fine-tuning.
"""

from .configuration_heartmula import HeartMuLaConfig
from .modeling_heartmula import HeartMuLa
from .lora_config import HeartMuLaLoRAConfig
from .lora_heartmula import HeartMuLaLoRA
from .lora_utils import (
    freeze_base_model,
    save_lora_weights,
    load_lora_weights,
    load_lora_config,
    merge_lora_weights,
    print_trainable_parameters,
    estimate_lora_memory,
)

__all__ = [
    # Core model
    "HeartMuLaConfig",
    "HeartMuLa",
    # LoRA support
    "HeartMuLaLoRAConfig",
    "HeartMuLaLoRA",
    # LoRA utilities
    "freeze_base_model",
    "save_lora_weights",
    "load_lora_weights",
    "load_lora_config",
    "merge_lora_weights",
    "print_trainable_parameters",
    "estimate_lora_memory",
]
