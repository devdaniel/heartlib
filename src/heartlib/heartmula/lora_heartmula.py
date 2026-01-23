"""
LoRA-enabled HeartMuLa model builders using torchtune's LoRA utilities.
"""
from functools import partial
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torchtune.models.llama3_2._component_builders import (
    lora_llama3_2,
    llama3_mlp,
)
from torchtune.modules.peft import DoRALinear, LoRALinear

from .configuration_heartmula import HeartMuLaConfig
from .lora_config import HeartMuLaLoRAConfig
from .modeling_heartmula import (
    HeartMuLa,
    _create_causal_mask,
    _index_causal_mask,
    sample_topk,
)


def lora_llama3_2_3B(
    lora_attn_modules: List[str],
    apply_lora_to_mlp: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    use_dora: bool = False,
    quantize_base: bool = False,
):
    """
    Create a LoRA-enabled Llama 3.2 3B backbone.

    Args:
        lora_attn_modules: List of attention modules to apply LoRA to.
            Options: ["q_proj", "k_proj", "v_proj", "output_proj"]
        apply_lora_to_mlp: Whether to apply LoRA to MLP layers.
        lora_rank: Rank of LoRA matrices.
        lora_alpha: Scaling factor for LoRA.
        lora_dropout: Dropout for LoRA layers.
        use_dora: Whether to use DoRA variant.
        quantize_base: Whether to quantize base weights (QLoRA).

    Returns:
        TransformerDecoder with LoRA applied.
    """
    return lora_llama3_2(
        lora_attn_modules=lora_attn_modules,
        apply_lora_to_mlp=apply_lora_to_mlp,
        apply_lora_to_output=False,
        vocab_size=128_256,
        num_layers=28,
        num_heads=24,
        num_kv_heads=8,
        embed_dim=3072,
        max_seq_len=8192,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_dora=use_dora,
        quantize_base=quantize_base,
    )


def lora_llama3_2_300M(
    lora_attn_modules: List[str],
    apply_lora_to_mlp: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    use_dora: bool = False,
    quantize_base: bool = False,
):
    """
    Create a LoRA-enabled Llama 3.2 300M decoder.

    Args:
        lora_attn_modules: List of attention modules to apply LoRA to.
        apply_lora_to_mlp: Whether to apply LoRA to MLP layers.
        lora_rank: Rank of LoRA matrices.
        lora_alpha: Scaling factor for LoRA.
        lora_dropout: Dropout for LoRA layers.
        use_dora: Whether to use DoRA variant.
        quantize_base: Whether to quantize base weights (QLoRA).

    Returns:
        TransformerDecoder with LoRA applied.
    """
    return lora_llama3_2(
        lora_attn_modules=lora_attn_modules,
        apply_lora_to_mlp=apply_lora_to_mlp,
        apply_lora_to_output=False,
        vocab_size=128_256,
        num_layers=3,
        num_heads=8,
        num_kv_heads=4,
        embed_dim=3072,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_dora=use_dora,
        quantize_base=quantize_base,
    )


def lora_llama3_2_7B(
    lora_attn_modules: List[str],
    apply_lora_to_mlp: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    use_dora: bool = False,
    quantize_base: bool = False,
):
    """
    Create a LoRA-enabled Llama 3.2 7B backbone.
    """
    return lora_llama3_2(
        lora_attn_modules=lora_attn_modules,
        apply_lora_to_mlp=apply_lora_to_mlp,
        apply_lora_to_output=False,
        vocab_size=128_256,
        num_layers=32,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=4096,
        max_seq_len=8192,
        intermediate_dim=14336,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_dora=use_dora,
        quantize_base=quantize_base,
    )


def lora_llama3_2_400M(
    lora_attn_modules: List[str],
    apply_lora_to_mlp: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    use_dora: bool = False,
    quantize_base: bool = False,
):
    """
    Create a LoRA-enabled Llama 3.2 400M decoder.
    """
    return lora_llama3_2(
        lora_attn_modules=lora_attn_modules,
        apply_lora_to_mlp=apply_lora_to_mlp,
        apply_lora_to_output=False,
        vocab_size=128_256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=4,
        embed_dim=3072,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_dora=use_dora,
        quantize_base=quantize_base,
    )


# Mapping of flavor names to LoRA builder functions
LORA_FLAVORS = {
    "llama-3B": lora_llama3_2_3B,
    "llama-300M": lora_llama3_2_300M,
    "llama-7B": lora_llama3_2_7B,
    "llama-400M": lora_llama3_2_400M,
}


def _prepare_lora_transformer(model) -> Tuple[nn.Module, int]:
    """
    Prepare a LoRA transformer by replacing tok_embeddings and output with Identity.

    Args:
        model: TransformerDecoder with LoRA applied.

    Returns:
        Tuple of (modified model, embedding dimension).
    """
    embed_dim = model.tok_embeddings.embedding_dim
    model.tok_embeddings = nn.Identity()
    model.output = nn.Identity()
    return model, embed_dim


class HeartMuLaLoRA(nn.Module):
    """
    HeartMuLa model with LoRA adapters for parameter-efficient fine-tuning.

    This class mirrors the structure of HeartMuLa but uses LoRA-enabled
    transformer layers from torchtune.
    """

    def __init__(
        self,
        config: HeartMuLaConfig,
        lora_config: HeartMuLaLoRAConfig,
    ):
        """
        Initialize HeartMuLa with LoRA adapters.

        Args:
            config: HeartMuLa model configuration.
            lora_config: LoRA configuration specifying which layers to adapt.
        """
        super().__init__()
        self.config = config
        self.lora_config = lora_config

        # Build backbone with LoRA if configured
        if lora_config.backbone_lora_attn_modules:
            backbone_builder = LORA_FLAVORS.get(config.backbone_flavor)
            if backbone_builder is None:
                raise ValueError(f"Unknown backbone flavor: {config.backbone_flavor}")
            self.backbone, backbone_dim = _prepare_lora_transformer(
                backbone_builder(
                    lora_attn_modules=lora_config.backbone_lora_attn_modules,
                    apply_lora_to_mlp=lora_config.backbone_apply_lora_to_mlp,
                    lora_rank=lora_config.lora_rank,
                    lora_alpha=lora_config.lora_alpha,
                    lora_dropout=lora_config.lora_dropout,
                    use_dora=lora_config.use_dora,
                    quantize_base=lora_config.quantize_base,
                )
            )
        else:
            # No LoRA on backbone - use standard model
            from .modeling_heartmula import FLAVORS, _prepare_transformer
            self.backbone, backbone_dim = _prepare_transformer(
                FLAVORS[config.backbone_flavor]()
            )

        # Build decoder with LoRA if configured (uses separate rank/alpha if specified)
        if lora_config.decoder_lora_attn_modules:
            decoder_builder = LORA_FLAVORS.get(config.decoder_flavor)
            if decoder_builder is None:
                raise ValueError(f"Unknown decoder flavor: {config.decoder_flavor}")
            self.decoder, decoder_dim = _prepare_lora_transformer(
                decoder_builder(
                    lora_attn_modules=lora_config.decoder_lora_attn_modules,
                    apply_lora_to_mlp=lora_config.decoder_apply_lora_to_mlp,
                    lora_rank=lora_config.get_decoder_rank(),
                    lora_alpha=lora_config.get_decoder_alpha(),
                    lora_dropout=lora_config.lora_dropout,
                    use_dora=lora_config.use_dora,
                    quantize_base=lora_config.quantize_base,
                )
            )
        else:
            # No LoRA on decoder - use standard model
            from .modeling_heartmula import FLAVORS, _prepare_transformer
            self.decoder, decoder_dim = _prepare_transformer(
                FLAVORS[config.decoder_flavor]()
            )

        # Embedding layers (frozen during LoRA training)
        self.text_embeddings = nn.Embedding(config.text_vocab_size, backbone_dim)
        self.audio_embeddings = nn.Embedding(
            config.audio_vocab_size * config.audio_num_codebooks, backbone_dim
        )
        self.unconditional_text_embedding = nn.Embedding(1, backbone_dim)

        # Projection layers
        self.projection = nn.Linear(backbone_dim, decoder_dim, bias=False)

        # Output head - optionally with LoRA
        if lora_config.apply_lora_to_output_head:
            adapter_cls = DoRALinear if lora_config.use_dora else LoRALinear
            self.codebook0_head = adapter_cls(
                backbone_dim,
                config.audio_vocab_size,
                rank=lora_config.lora_rank,
                alpha=lora_config.lora_alpha,
                dropout=lora_config.lora_dropout,
                use_bias=False,
                quantize_base=lora_config.quantize_base,
            )
        else:
            self.codebook0_head = nn.Linear(
                backbone_dim, config.audio_vocab_size, bias=False
            )

        # Audio head for remaining codebooks (7 linear projections: decoder_dim -> audio_vocab_size)
        if lora_config.apply_lora_to_audio_head:
            adapter_cls = DoRALinear if lora_config.use_dora else LoRALinear
            audio_head_rank = lora_config.get_audio_head_rank()
            audio_head_alpha = lora_config.get_audio_head_alpha()
            # Don't quantize audio_head: vocab_size=8197 is not NF4-block-aligned
            self.audio_head_layers = nn.ModuleList([
                adapter_cls(
                    decoder_dim,
                    config.audio_vocab_size,
                    rank=audio_head_rank,
                    alpha=audio_head_alpha,
                    dropout=lora_config.lora_dropout,
                    use_bias=False,
                    quantize_base=False,
                )
                for _ in range(config.audio_num_codebooks - 1)
            ])
        else:
            self.audio_head = nn.Parameter(
                torch.empty(
                    config.audio_num_codebooks - 1, decoder_dim, config.audio_vocab_size
                )
            )

        # MUQ linear layer for style embeddings
        self.muq_linear = nn.Linear(config.muq_dim, backbone_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for non-LoRA layers."""
        if hasattr(self, 'audio_head'):
            nn.init.normal_(self.audio_head, mean=0.0, std=0.02)

    def setup_caches(self, max_batch_size: int):
        """Setup KV caches for inference."""
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device

        try:
            self.reset_caches()
        except RuntimeError:
            pass

        with device:
            self.backbone.setup_caches(max_batch_size, dtype)
            self.decoder.setup_caches(
                max_batch_size,
                dtype,
                decoder_max_seq_len=self.config.audio_num_codebooks,
            )

        self.register_buffer(
            "backbone_causal_mask",
            _create_causal_mask(self.backbone.max_seq_len, device),
        )
        self.register_buffer(
            "decoder_causal_mask",
            _create_causal_mask(self.config.audio_num_codebooks, device),
        )

    def reset_caches(self):
        """Reset KV caches."""
        self.backbone.reset_caches()
        self.decoder.reset_caches()

    def generate_frame(
        self,
        tokens: torch.Tensor,
        tokens_mask: torch.Tensor,
        input_pos: torch.Tensor,
        temperature: float,
        topk: int,
        cfg_scale: float,
        continuous_segments: torch.Tensor = None,
        starts=None,
    ) -> torch.Tensor:
        """
        Generate a single frame of audio tokens.

        This method is identical to HeartMuLa.generate_frame.
        """
        b, s, _ = tokens.size()

        assert self.backbone.caches_are_enabled(), "backbone caches are not enabled"
        curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, input_pos)

        uncond_mask = None
        if cfg_scale > 1.0 and b > 1:
            actual_B = b // 2
            uncond_mask = torch.cat(
                [
                    torch.zeros(actual_B, dtype=torch.bool, device=tokens.device),
                    torch.ones(actual_B, dtype=torch.bool, device=tokens.device),
                ]
            )

        embeds = self._embed_tokens(tokens, uncond_mask=uncond_mask)
        masked_embeds = embeds * tokens_mask.unsqueeze(-1)
        h = masked_embeds.sum(dim=2, dtype=embeds.dtype)

        if continuous_segments is not None:
            continuous_segments = self.muq_linear(continuous_segments)
            if uncond_mask is not None:
                uncond_embed = self.unconditional_text_embedding(
                    torch.zeros(1, device=tokens.device, dtype=torch.long)
                )
                mask_expanded = uncond_mask.view(b, 1).expand_as(continuous_segments)
                continuous_segments = torch.where(
                    mask_expanded, uncond_embed, continuous_segments
                )
            batch_indices = torch.arange(h.shape[0], device=h.device)
            h[batch_indices, starts] = continuous_segments

        h = self.backbone(h, input_pos=input_pos, mask=curr_backbone_mask)
        last_h = h[:, -1, :]
        c0_logits = self.codebook0_head(last_h)

        if cfg_scale > 1.0 and b > 1 and (b % 2 == 0):
            actual_B = b // 2
            cond_logits = c0_logits[:actual_B, :]
            uncond_logits = c0_logits[actual_B:, :]
            guided_logits = uncond_logits + (cond_logits - uncond_logits) * cfg_scale
            c0_sample = sample_topk(guided_logits, topk, temperature)
            c0_sample = c0_sample.repeat(2, 1)
        else:
            c0_sample = sample_topk(c0_logits, topk, temperature)

        c0_embed = self._embed_audio(0, c0_sample)

        self.decoder.reset_caches()
        curr_h = torch.cat([last_h.unsqueeze(1), c0_embed], dim=1)
        curr_sample = c0_sample.clone()
        curr_pos = (
            torch.arange(0, curr_h.size(1), device=curr_h.device)
            .unsqueeze(0)
            .repeat(curr_h.size(0), 1)
        )
        curr_h = curr_h.to(embeds.dtype)

        for i in range(1, self.config.audio_num_codebooks):
            curr_decoder_mask = _index_causal_mask(self.decoder_causal_mask, curr_pos)
            decoder_h = self.decoder(
                self.projection(curr_h), input_pos=curr_pos, mask=curr_decoder_mask
            )
            ci_logits = self.compute_audio_logits(i - 1, decoder_h[:, -1, :])

            if cfg_scale > 1.0 and b > 1 and (b % 2 == 0):
                actual_B = b // 2
                cond_ci = ci_logits[:actual_B, :]
                uncond_ci = ci_logits[actual_B:, :]
                guided_ci = uncond_ci + (cond_ci - uncond_ci) * cfg_scale
                ci_sample = sample_topk(guided_ci, topk, temperature)
                ci_sample = ci_sample.repeat(2, 1)
            else:
                ci_sample = sample_topk(ci_logits, topk, temperature)

            ci_embed = self._embed_audio(i, ci_sample)
            curr_h = ci_embed
            curr_sample = torch.cat([curr_sample, ci_sample], dim=1)
            curr_pos = curr_pos[:, -1:] + 1

        return curr_sample

    def compute_audio_logits(self, codebook_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        """Compute audio logits for a codebook (1-7), using LoRA layers or nn.Parameter."""
        if hasattr(self, 'audio_head_layers'):
            return self.audio_head_layers[codebook_idx](hidden)
        else:
            return torch.mm(hidden, self.audio_head[codebook_idx])

    def _embed_audio(self, codebook: int, tokens: torch.Tensor) -> torch.Tensor:
        """Embed audio tokens for a specific codebook."""
        return self.audio_embeddings(tokens + codebook * self.config.audio_vocab_size)

    def _embed_tokens(
        self, tokens: torch.Tensor, uncond_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Embed text and audio tokens."""
        B, S, _ = tokens.size()
        text_embeds = self.text_embeddings(tokens[:, :, -1])

        if uncond_mask is not None:
            uncond_text_embed = self.unconditional_text_embedding(
                torch.zeros(1, device=tokens.device, dtype=torch.long)
            )
            mask_expanded = uncond_mask.view(B, 1, 1).expand_as(text_embeds)
            text_embeds = torch.where(
                mask_expanded,
                uncond_text_embed,
                text_embeds,
            )

        text_embeds = text_embeds.unsqueeze(-2)

        audio_tokens = tokens[:, :, :-1] + (
            self.config.audio_vocab_size
            * torch.arange(self.config.audio_num_codebooks, device=tokens.device)
        )
        audio_embeds = self.audio_embeddings(audio_tokens.view(-1)).reshape(
            tokens.size(0), tokens.size(1), self.config.audio_num_codebooks, -1
        )
        return torch.cat([audio_embeds, text_embeds], dim=-2)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_path: str,
        lora_config: HeartMuLaLoRAConfig,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ) -> "HeartMuLaLoRA":
        """
        Load a HeartMuLa model and add LoRA adapters.

        Args:
            pretrained_path: Path to pretrained HeartMuLa checkpoint.
            lora_config: LoRA configuration.
            device: Target device.
            dtype: Target dtype.

        Returns:
            HeartMuLaLoRA model with base weights loaded.
        """
        from pathlib import Path
        from safetensors.torch import load_file

        # Load config
        config = HeartMuLaConfig.from_pretrained(pretrained_path)

        # Create LoRA model
        model = cls(config, lora_config)

        # Load base weights
        checkpoint_path = Path(pretrained_path)
        if (checkpoint_path / "model.safetensors").exists():
            state_dict = load_file(checkpoint_path / "model.safetensors")
        else:
            # Handle sharded checkpoints
            state_dict = {}
            for shard in sorted(checkpoint_path.glob("model*.safetensors")):
                state_dict.update(load_file(shard))

        # Remap audio_head weights if using LoRA audio_head layers
        if lora_config.apply_lora_to_audio_head and "audio_head" in state_dict:
            audio_head_param = state_dict.pop("audio_head")  # [7, 3072, 8197]
            num_codebooks = audio_head_param.shape[0]
            for i in range(num_codebooks):
                # nn.Linear stores weight as [out_features, in_features]
                # Original audio_head[i] is [in_dim, out_dim], used as mm(h, audio_head[i])
                # So weight = audio_head[i].T to get [out_dim, in_dim]
                state_dict[f"audio_head_layers.{i}.weight"] = audio_head_param[i].T

        # Load with strict=False to allow LoRA parameters to be missing
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        # Verify only LoRA params are missing (expected)
        lora_missing = [k for k in missing if "lora" not in k and "magnitude" not in k]
        if lora_missing:
            print(f"Warning: Missing non-LoRA keys: {lora_missing}")

        if device is not None:
            model = model.to(device=device)
        if dtype is not None:
            model = model.to(dtype=dtype)

        return model
