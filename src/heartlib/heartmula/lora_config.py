"""
LoRA configuration for HeartMuLa fine-tuning.
"""
from dataclasses import dataclass, field
from typing import List, Literal, Optional

# Valid attention module names for LoRA
LORA_ATTN_MODULES = Literal["q_proj", "k_proj", "v_proj", "output_proj"]


@dataclass
class HeartMuLaLoRAConfig:
    """
    Configuration for LoRA (Low-Rank Adaptation) fine-tuning of HeartMuLa.

    Args:
        lora_rank: Rank of the low-rank matrices. Higher = more capacity, more memory.
        lora_alpha: Scaling factor for LoRA. Common practice is alpha = 2 * rank.
        lora_dropout: Dropout probability for LoRA layers.
        backbone_lora_attn_modules: Which attention projections to apply LoRA to in backbone.
            Options: "q_proj", "k_proj", "v_proj", "output_proj"
        backbone_apply_lora_to_mlp: Whether to apply LoRA to MLP layers in backbone.
        decoder_lora_attn_modules: Which attention projections to apply LoRA to in decoder.
        decoder_apply_lora_to_mlp: Whether to apply LoRA to MLP layers in decoder.
        apply_lora_to_output_head: Whether to apply LoRA to codebook0_head.
        quantize_base: Whether to quantize base model weights (QLoRA).
        use_dora: Whether to use DoRA (Weight-Decomposed Low-Rank Adaptation).
    """
    # LoRA hyperparameters
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0

    # Backbone LoRA targets
    backbone_lora_attn_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    backbone_apply_lora_to_mlp: bool = False

    # Decoder LoRA targets (often left frozen since it's smaller)
    decoder_lora_attn_modules: List[str] = field(
        default_factory=lambda: []
    )
    decoder_apply_lora_to_mlp: bool = False

    # HeartMuLa-specific layers
    apply_lora_to_output_head: bool = False

    # Quantization (QLoRA)
    quantize_base: bool = False

    # DoRA variant
    use_dora: bool = False

    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        return {
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "backbone_lora_attn_modules": self.backbone_lora_attn_modules,
            "backbone_apply_lora_to_mlp": self.backbone_apply_lora_to_mlp,
            "decoder_lora_attn_modules": self.decoder_lora_attn_modules,
            "decoder_apply_lora_to_mlp": self.decoder_apply_lora_to_mlp,
            "apply_lora_to_output_head": self.apply_lora_to_output_head,
            "quantize_base": self.quantize_base,
            "use_dora": self.use_dora,
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> "HeartMuLaLoRAConfig":
        """Create config from dictionary."""
        return cls(**config_dict)

    def estimate_trainable_params(
        self,
        backbone_embed_dim: int = 3072,
        backbone_num_layers: int = 28,
        decoder_embed_dim: int = 3072,
        decoder_num_layers: int = 3,
        intermediate_dim: int = 8192,
    ) -> dict:
        """
        Estimate the number of trainable LoRA parameters.

        Returns:
            dict with 'total_params', 'backbone_params', 'decoder_params'
        """
        rank = self.lora_rank

        # Backbone attention params per layer
        backbone_attn_params = 0
        for module in self.backbone_lora_attn_modules:
            if module in ["q_proj", "output_proj"]:
                # embed_dim -> embed_dim
                backbone_attn_params += 2 * backbone_embed_dim * rank
            elif module in ["k_proj", "v_proj"]:
                # embed_dim -> embed_dim // num_heads * num_kv_heads (GQA)
                # Approximate as embed_dim / 3 for Llama
                backbone_attn_params += 2 * backbone_embed_dim * rank

        # Backbone MLP params per layer
        backbone_mlp_params = 0
        if self.backbone_apply_lora_to_mlp:
            # gate: embed_dim -> intermediate_dim
            # up: embed_dim -> intermediate_dim
            # down: intermediate_dim -> embed_dim
            backbone_mlp_params = 2 * rank * (2 * backbone_embed_dim + 2 * intermediate_dim + backbone_embed_dim + intermediate_dim)

        backbone_total = backbone_num_layers * (backbone_attn_params + backbone_mlp_params)

        # Decoder params (similar calculation)
        decoder_attn_params = 0
        for module in self.decoder_lora_attn_modules:
            decoder_attn_params += 2 * decoder_embed_dim * rank

        decoder_mlp_params = 0
        if self.decoder_apply_lora_to_mlp:
            decoder_mlp_params = 2 * rank * (2 * decoder_embed_dim + 2 * intermediate_dim + decoder_embed_dim + intermediate_dim)

        decoder_total = decoder_num_layers * (decoder_attn_params + decoder_mlp_params)

        return {
            "backbone_params": backbone_total,
            "decoder_params": decoder_total,
            "total_params": backbone_total + decoder_total,
        }
