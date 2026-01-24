"""
LoRA fine-tuning script for HeartMuLa.

This script provides the infrastructure for LoRA fine-tuning of HeartMuLa.

Usage:
    python train_lora.py \
        --model_path ./ckpt/HeartMuLa-oss-3B \
        --data_dir ./data/train \
        --output_dir ./outputs/lora

    # With pre-tokenized data (faster):
    python scripts/preprocess_data.py \
        --input_dir ./data/train \
        --output_dir ./data/train_tokenized \
        --checkpoint_dir ./ckpt
    python train_lora.py \
        --model_path ./ckpt/HeartMuLa-oss-3B \
        --data_dir ./data/train_tokenized \
        --output_dir ./outputs/lora \
        --use_pretokenized
"""
import argparse
import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import math
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from heartlib.heartmula.lora_config import HeartMuLaLoRAConfig
from heartlib.heartmula.lora_heartmula import HeartMuLaLoRA
from heartlib.heartmula.lora_utils import (
    freeze_base_model,
    save_lora_weights,
    load_lora_weights,
    load_lora_config,
    print_trainable_parameters,
    estimate_lora_memory,
)
from heartlib.data import (
    HeartMuLaDataset,
    collate_fn,
    AUDIO_VOCAB_SIZE,
)
from heartlib.data.dataset import PreTokenizedDataset


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for HeartMuLa")

    # Model arguments
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to pretrained HeartMuLa checkpoint")
    parser.add_argument("--output_dir", type=str, default="./outputs/lora",
                        help="Directory to save LoRA weights")

    # Data arguments
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing training data")
    parser.add_argument("--use_pretokenized", action="store_true",
                        help="Use pre-tokenized .pt files (faster)")
    parser.add_argument("--max_audio_frames", type=int, default=750,
                        help="Maximum audio frames (~1 min at 12.5 Hz)")
    parser.add_argument("--max_text_len", type=int, default=1024,
                        help="Maximum text token length")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers (0 for main process)")

    # LoRA arguments
    parser.add_argument("--lora_rank", type=int, default=64,
                        help="Rank of LoRA matrices")
    parser.add_argument("--lora_alpha", type=float, default=128.0,
                        help="Scaling factor for LoRA")
    parser.add_argument("--lora_dropout", type=float, default=0.0,
                        help="Dropout for LoRA layers")
    parser.add_argument("--lora_target_modules", type=str, nargs="+",
                        default=["q_proj", "v_proj"],
                        help="Attention modules to apply LoRA to")
    parser.add_argument("--lora_mlp", action="store_true",
                        help="Apply LoRA to backbone MLP layers")
    parser.add_argument("--decoder_lora_attn_modules", type=str, nargs="*",
                        default=[],
                        help="Decoder attention modules to apply LoRA to (e.g., q_proj v_proj)")
    parser.add_argument("--decoder_lora_mlp", action="store_true",
                        help="Apply LoRA to decoder MLP layers")
    parser.add_argument("--decoder_lora_rank", type=int, default=None,
                        help="Rank of decoder LoRA matrices (defaults to --lora_rank if not set)")
    parser.add_argument("--decoder_lora_alpha", type=float, default=None,
                        help="Scaling factor for decoder LoRA (defaults to --lora_alpha if not set)")
    parser.add_argument("--apply_lora_to_output_head", action="store_true",
                        help="Apply LoRA to codebook0_head output layer")
    parser.add_argument("--apply_lora_to_audio_head", action="store_true",
                        help="Apply LoRA to audio_head layers (codebooks 1-7 output projections)")
    parser.add_argument("--audio_head_lora_rank", type=int, default=None,
                        help="Rank for audio_head LoRA (defaults to decoder rank)")
    parser.add_argument("--audio_head_lora_alpha", type=float, default=None,
                        help="Alpha for audio_head LoRA (defaults to decoder alpha)")
    parser.add_argument("--finetune_decoder", action="store_true",
                        help="Fully fine-tune decoder, projection, and audio_head (no LoRA on decoder)")
    parser.add_argument("--quantize_base", action="store_true",
                        help="Quantize base model (QLoRA)")
    parser.add_argument("--use_dora", action="store_true",
                        help="Use DoRA variant")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Training batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay")
    parser.add_argument("--warmup_steps", type=int, default=100,
                        help="Number of warmup steps")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Maximum gradient norm for clipping")
    parser.add_argument("--codebook_loss_weights", type=float, nargs=8, default=None,
                        help="Per-codebook loss weights (8 values for c0-c7). Default: equal weights.")
    parser.add_argument("--decoder_chunk_size", type=int, default=32,
                        help="Process decoder in chunks to reduce VRAM (default: 32). Set to 0 for no chunking.")

    # Hardware arguments
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to train on")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float32", "float16", "bfloat16"],
                        help="Data type for training")

    # Misc arguments
    parser.add_argument("--save_every", type=int, default=1,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--save_merged", action="store_true",
                        help="Also save merged weights")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print configuration and exit without training")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to checkpoint directory to resume training from")

    return parser.parse_args()


def get_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map[dtype_str]


def save_training_state(
    checkpoint_dir: Path,
    optimizer,
    scheduler,
    epoch: int,
    best_loss: float,
    device: str,
):
    """Save training state for resume capability."""
    state = {
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_loss": best_loss,
        "torch_rng_state": torch.get_rng_state(),
    }
    if device == "cuda" and torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state()

    torch.save(state, checkpoint_dir / "training_state.pt")


def load_training_state(
    checkpoint_dir: Path,
    optimizer,
    scheduler,
    device: str,
) -> Dict[str, Any]:
    """Load training state for resuming training."""
    state_path = checkpoint_dir / "training_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Training state not found at {state_path}")

    state = torch.load(state_path, map_location="cpu", weights_only=False)

    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])

    # Restore RNG states
    torch.set_rng_state(state["torch_rng_state"])
    if device == "cuda" and "cuda_rng_state" in state:
        torch.cuda.set_rng_state(state["cuda_rng_state"])

    return {
        "epoch": state["epoch"],
        "best_loss": state["best_loss"],
    }


def save_decoder_weights(model, checkpoint_dir: Path):
    """Save decoder, projection, and audio_head weights for --finetune_decoder."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    decoder_state = {}
    for name, param in model.named_parameters():
        if name.startswith("decoder.") or name.startswith("projection.") or name == "audio_head":
            decoder_state[name] = param.detach().cpu()
    torch.save(decoder_state, checkpoint_dir / "decoder_weights.pt")
    print(f"Saved decoder weights: {sum(v.numel() for v in decoder_state.values()):,} parameters")


def load_decoder_weights(model, checkpoint_dir: Path):
    """Load decoder, projection, and audio_head weights for --finetune_decoder."""
    weights_path = checkpoint_dir / "decoder_weights.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Decoder weights not found at {weights_path}")
    decoder_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(decoder_state, strict=False)
    print(f"Loaded decoder weights from {weights_path}")


def setup_model(args) -> HeartMuLaLoRA:
    """Load model and configure LoRA."""
    print(f"Loading model from {args.model_path}...")

    # Create LoRA config
    lora_config = HeartMuLaLoRAConfig(
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        backbone_lora_attn_modules=args.lora_target_modules,
        backbone_apply_lora_to_mlp=args.lora_mlp,
        decoder_lora_attn_modules=args.decoder_lora_attn_modules,
        decoder_apply_lora_to_mlp=args.decoder_lora_mlp,
        decoder_lora_rank=args.decoder_lora_rank,
        decoder_lora_alpha=args.decoder_lora_alpha,
        apply_lora_to_output_head=args.apply_lora_to_output_head,
        apply_lora_to_audio_head=args.apply_lora_to_audio_head,
        audio_head_lora_rank=args.audio_head_lora_rank,
        audio_head_lora_alpha=args.audio_head_lora_alpha,
        quantize_base=args.quantize_base,
        use_dora=args.use_dora,
    )

    # Print memory estimates
    print("\nMemory Estimates:")
    memory_info = estimate_lora_memory(lora_config, batch_size=args.batch_size)
    for key, value in memory_info.items():
        if "gb" in key.lower():
            print(f"  {key}: {value:.2f} GB")
        else:
            print(f"  {key}: {value:,}")

    # Load model with LoRA
    dtype = get_dtype(args.dtype)
    model = HeartMuLaLoRA.from_pretrained(
        args.model_path,
        lora_config=lora_config,
        device=torch.device(args.device),
        dtype=dtype,
    )

    # Freeze base model, enable LoRA training
    freeze_base_model(model)

    # If --finetune_decoder, unfreeze decoder + projection + audio_head
    if args.finetune_decoder:
        decoder_unfrozen = 0
        for name, param in model.named_parameters():
            if name.startswith("decoder.") or name.startswith("projection.") or name == "audio_head":
                param.requires_grad = True
                decoder_unfrozen += param.numel()
        print(f"\n[Fine-tune decoder] Unfroze {decoder_unfrozen:,} decoder/projection/audio_head parameters")

    print_trainable_parameters(model)

    # Print LoRA configuration
    print("\n=== LoRA Configuration ===")
    print(f"Backbone: rank={lora_config.lora_rank}, alpha={lora_config.lora_alpha}")
    if args.finetune_decoder:
        print("Decoder:  fully trainable (no LoRA)")
        print("Projection: fully trainable")
        print("Audio head: fully trainable")
    else:
        if lora_config.decoder_lora_attn_modules:
            print(f"Decoder:  rank={lora_config.get_decoder_rank()}, alpha={lora_config.get_decoder_alpha()}")
        else:
            print("Decoder:  frozen (no LoRA)")
        if lora_config.apply_lora_to_audio_head:
            print(f"Audio head: rank={lora_config.get_audio_head_rank()}, alpha={lora_config.get_audio_head_alpha()}")
        else:
            print("Audio head: frozen (no LoRA)")

    # Verify LoRA adapters are applied
    print("\n=== LoRA Adapter Verification ===")
    backbone_params = []
    decoder_params = []
    audio_head_params = []
    other_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if "lora" in name.lower() or "magnitude" in name.lower():
                if "backbone" in name:
                    backbone_params.append((name, param.shape))
                elif "audio_head_layers" in name:
                    audio_head_params.append((name, param.shape))
                elif "decoder" in name:
                    decoder_params.append((name, param.shape))
                else:
                    other_params.append((name, param.shape))

    total_lora = len(backbone_params) + len(decoder_params) + len(audio_head_params) + len(other_params)
    if total_lora > 0:
        print(f"Found {total_lora} LoRA parameter tensors:")
        if backbone_params:
            print(f"\n  Backbone ({len(backbone_params)} tensors):")
            for name, shape in backbone_params[:3]:
                print(f"    {name}: {list(shape)}")
            if len(backbone_params) > 3:
                print(f"    ... ({len(backbone_params) - 3} more)")
        if decoder_params:
            print(f"\n  Decoder ({len(decoder_params)} tensors):")
            for name, shape in decoder_params[:3]:
                print(f"    {name}: {list(shape)}")
            if len(decoder_params) > 3:
                print(f"    ... ({len(decoder_params) - 3} more)")
        if audio_head_params:
            print(f"\n  Audio Head ({len(audio_head_params)} tensors):")
            for name, shape in audio_head_params[:3]:
                print(f"    {name}: {list(shape)}")
            if len(audio_head_params) > 3:
                print(f"    ... ({len(audio_head_params) - 3} more)")
        if other_params:
            print(f"\n  Other ({len(other_params)} tensors):")
            for name, shape in other_params[:3]:
                print(f"    {name}: {list(shape)}")
    else:
        print("  WARNING: No LoRA parameters found! Check lora_target_modules.")

    return model, lora_config


def setup_optimizer(model, args, steps_per_epoch: int):
    """Setup optimizer and scheduler with warmup + cosine decay."""
    # Only optimize trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Calculate total steps
    total_steps = args.epochs * steps_per_epoch // args.gradient_accumulation_steps
    warmup_steps = args.warmup_steps

    def lr_lambda(current_step):
        # Warmup phase: linear ramp from 0 to 1
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine decay phase: decay to 10% of peak
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = LambdaLR(optimizer, lr_lambda)

    return optimizer, scheduler


def compute_loss(
    model: HeartMuLaLoRA,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    codebook_weights: Optional[torch.Tensor] = None,
    decoder_chunk_size: int = 32,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute cross-entropy loss for ALL codebook predictions (0-7).

    This trains both backbone (codebook 0) and decoder (codebooks 1-7).
    Uses teacher forcing: ground truth tokens for previous codebooks.

    Args:
        model: HeartMuLaLoRA model
        input_ids: Input tokens [B, seq_len, 9] (8 codebooks + 1 text)
        labels: Target tokens [B, seq_len, 9]
        attention_mask: Attention mask [B, seq_len, 9]
        codebook_weights: Optional [8] tensor for per-codebook loss weights
        decoder_chunk_size: Process decoder in chunks to reduce VRAM (0 = no chunking)

    Returns:
        Tuple of (total_loss, loss_dict with per-codebook losses)
    """
    B, seq_len, _ = input_ids.shape
    device = input_ids.device
    dtype = next(model.parameters()).dtype

    # Default: equal weights for all codebooks
    if codebook_weights is None:
        codebook_weights = torch.ones(8, device=device)

    # === Step 1: Backbone forward pass ===
    embeds = model._embed_tokens(input_ids, uncond_mask=None)
    masked_embeds = embeds * attention_mask.unsqueeze(-1).to(dtype)
    h = masked_embeds.sum(dim=2)  # [B, seq_len, 3072]

    backbone_out = model.backbone(h)  # [B, seq_len, backbone_dim]

    # === Step 2: Codebook 0 loss (backbone prediction) ===
    c0_logits = model.codebook0_head(backbone_out)  # [B, seq_len, vocab]
    c0_labels = labels[:, :, 0]  # [B, seq_len]

    c0_loss = F.cross_entropy(
        c0_logits.view(-1, AUDIO_VOCAB_SIZE),
        c0_labels.view(-1),
        ignore_index=-100,
    )

    # === Step 3: Decoder loss for codebooks 1-7 ===
    # Build decoder input sequence at each position:
    # [backbone_h, c0_embed, c1_embed, ..., c6_embed] = 8 tokens
    # Decoder output at position i predicts codebook i (for i=1..7)

    # Get embeddings for codebooks 0-6 (teacher forcing)
    decoder_inputs = [backbone_out.unsqueeze(2)]  # [B, seq_len, 1, dim]
    for cb in range(7):  # codebooks 0-6 as inputs
        cb_tokens = input_ids[:, :, cb]  # Ground truth tokens [B, seq_len]
        cb_embed = model._embed_audio(cb, cb_tokens)  # [B, seq_len, dim]
        decoder_inputs.append(cb_embed.unsqueeze(2))

    # Concatenate: [B, seq_len, 8, dim]
    decoder_in = torch.cat(decoder_inputs, dim=2)

    # Flatten batch and sequence for parallel processing
    # Treat each (batch, position) as independent decoder sequence
    decoder_in_flat = decoder_in.view(B * seq_len, 8, -1)  # [B*seq_len, 8, dim]

    # Project to decoder dimension
    projected = model.projection(decoder_in_flat)  # [B*seq_len, 8, decoder_dim]

    # Flatten labels for chunked access
    labels_flat = labels.view(B * seq_len, -1)  # [B*seq_len, 9]

    # Causal mask: position i can attend to positions 0..i
    # torchtune internally does mask[:, None, :, :], so pass 3D [batch, seq, seq]
    decoder_mask = torch.tril(
        torch.ones(1, 8, 8, dtype=torch.bool, device=device)
    )

    total_positions = B * seq_len

    # Use chunking if enabled (decoder_chunk_size > 0)
    if decoder_chunk_size > 0 and total_positions > decoder_chunk_size:
        # Process decoder in chunks to reduce VRAM
        chunk_losses = [[] for _ in range(7)]  # One list per codebook 1-7

        for start_idx in range(0, total_positions, decoder_chunk_size):
            end_idx = min(start_idx + decoder_chunk_size, total_positions)
            chunk_projected = projected[start_idx:end_idx]  # [chunk, 8, dim]

            # Run decoder on chunk
            decoder_out = model.decoder(chunk_projected, mask=decoder_mask)

            # Compute losses for codebooks 1-7 on this chunk
            for i in range(1, 8):
                hi = decoder_out[:, i, :]  # [chunk, decoder_dim]
                logits_i = model.compute_audio_logits(i - 1, hi)  # [chunk, vocab]
                labels_chunk = labels_flat[start_idx:end_idx, i]  # [chunk]

                # Only compute loss if chunk has valid labels (not all -100)
                valid_mask = labels_chunk != -100
                if valid_mask.any():
                    loss_i = F.cross_entropy(logits_i, labels_chunk, ignore_index=-100)
                    if not torch.isnan(loss_i):
                        chunk_losses[i - 1].append(loss_i)

        # Average losses across chunks for each codebook (filter out empty lists)
        decoder_losses = []
        for losses in chunk_losses:
            if losses:
                decoder_losses.append(torch.stack(losses).mean())
            else:
                # Fallback: no valid chunks for this codebook, use zero loss
                decoder_losses.append(torch.tensor(0.0, device=device, requires_grad=True))
    else:
        # No chunking - process all at once (original behavior)
        decoder_out = model.decoder(projected, mask=decoder_mask)  # [B*seq_len, 8, decoder_dim]

        decoder_losses = []
        for i in range(1, 8):
            hi = decoder_out[:, i, :]  # [B*seq_len, decoder_dim]
            logits_i = model.compute_audio_logits(i - 1, hi)  # [B*seq_len, vocab]
            labels_i = labels_flat[:, i]  # [B*seq_len]
            loss_i = F.cross_entropy(logits_i, labels_i, ignore_index=-100)
            decoder_losses.append(loss_i)

    # === Step 4: Combine losses with weights ===
    all_losses = [c0_loss] + decoder_losses

    # Filter out nan losses and compute weighted sum
    valid_losses = []
    valid_weights = []
    for w, loss in zip(codebook_weights, all_losses):
        if not torch.isnan(loss):
            valid_losses.append(loss)
            valid_weights.append(w)

    if valid_losses:
        weighted_sum = sum(w * loss for w, loss in zip(valid_weights, valid_losses))
        total_loss = weighted_sum / sum(valid_weights)
    else:
        # All losses are nan - shouldn't happen, but handle gracefully
        total_loss = c0_loss  # At least use c0_loss

    # Build loss dict for logging (use 0.0 for nan values)
    def safe_item(t):
        v = t.item()
        return v if not (v != v) else 0.0  # nan != nan is True

    loss_dict = {
        "c0": safe_item(c0_loss),
        **{f"c{i}": safe_item(decoder_losses[i - 1]) for i in range(1, 8)},
        "total": safe_item(total_loss),
    }

    return total_loss, loss_dict


def train_step(
    model,
    batch,
    device,
    dtype=None,
    use_amp=False,
    codebook_weights=None,
    decoder_chunk_size: int = 32,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Execute a single training step."""
    # Move batch to device
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # Use automatic mixed precision if enabled
    if use_amp and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=dtype):
            loss, loss_dict = compute_loss(
                model, input_ids, labels, attention_mask, codebook_weights,
                decoder_chunk_size=decoder_chunk_size,
            )
    else:
        attention_mask = attention_mask.to(dtype=dtype)
        loss, loss_dict = compute_loss(
            model, input_ids, labels, attention_mask, codebook_weights,
            decoder_chunk_size=decoder_chunk_size,
        )

    return loss, loss_dict


def train_epoch(model, dataloader, optimizer, scheduler, args, epoch: int, codebook_weights=None, decoder_chunk_size: int = 32):
    """Train for one epoch."""
    model.train()
    device = torch.device(args.device)
    dtype = get_dtype(args.dtype)
    use_amp = args.dtype in ["float16", "bfloat16"] and device.type == "cuda"

    total_loss = 0.0
    total_c0 = 0.0
    total_decoder = 0.0
    num_steps = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
    optimizer.zero_grad()

    for step, batch in enumerate(pbar):
        loss, loss_dict = train_step(
            model, batch, device, dtype, use_amp=use_amp,
            codebook_weights=codebook_weights, decoder_chunk_size=decoder_chunk_size,
        )
        loss = loss / args.gradient_accumulation_steps
        loss.backward()

        if (step + 1) % args.gradient_accumulation_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item() * args.gradient_accumulation_steps
            total_c0 += loss_dict['c0']
            decoder_avg = sum(loss_dict[f"c{i}"] for i in range(1, 8)) / 7
            total_decoder += decoder_avg
            num_steps += 1

            # Display backbone (c0) and average decoder (c1-7) losses
            postfix = {
                "loss": f"{loss_dict['total']:.4f}",
                "c0": f"{loss_dict['c0']:.3f}",
                "c1-7": f"{decoder_avg:.3f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            }
            if device.type == "cuda":
                postfix["mem"] = f"{torch.cuda.memory_allocated() / 1e9:.1f}G"
            pbar.set_postfix(postfix)

    # Return dict with all average losses
    avg_steps = max(num_steps, 1)
    return {
        "total": total_loss / avg_steps,
        "c0": total_c0 / avg_steps,
        "c1-7": total_decoder / avg_steps,
    }


def main():
    args = parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print("HeartMuLa LoRA Fine-tuning")
    print("=" * 60)

    # Check CUDA availability
    if args.device == "cuda":
        if not torch.cuda.is_available():
            print("WARNING: CUDA requested but not available! Falling back to CPU.")
            args.device = "cpu"
        else:
            print(f"\nGPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Handle --finetune_decoder: fully fine-tune decoder instead of LoRA
    if args.finetune_decoder:
        print("\n[Fine-tune decoder] Decoder, projection, and audio_head will be fully trainable (no LoRA)")
        args.decoder_lora_attn_modules = []
        args.decoder_lora_mlp = False
        args.apply_lora_to_audio_head = False

    # Auto-enable decoder LoRA (required for multi-codebook training, skip if fully fine-tuning)
    if not args.finetune_decoder and not args.decoder_lora_attn_modules:
        print("\n[Auto-config] Enabling decoder LoRA with same modules as backbone")
        args.decoder_lora_attn_modules = args.lora_target_modules.copy()

    # Validate LoRA config compatibility if resuming
    if args.resume_from:
        resume_path = Path(args.resume_from)
        # Handle if user passed a file instead of directory
        if resume_path.is_file():
            resume_path = resume_path.parent
        print(f"\nValidating checkpoint compatibility: {resume_path}")
        saved_config = load_lora_config(resume_path)

        # These parameters affect weight shapes and CANNOT be changed
        errors = []
        if saved_config.lora_rank != args.lora_rank:
            errors.append(f"  lora_rank: checkpoint={saved_config.lora_rank}, args={args.lora_rank}")
        if set(saved_config.backbone_lora_attn_modules) != set(args.lora_target_modules):
            errors.append(f"  lora_target_modules: checkpoint={saved_config.backbone_lora_attn_modules}, args={args.lora_target_modules}")
        if saved_config.backbone_apply_lora_to_mlp != args.lora_mlp:
            errors.append(f"  lora_mlp: checkpoint={saved_config.backbone_apply_lora_to_mlp}, args={args.lora_mlp}")
        if set(saved_config.decoder_lora_attn_modules) != set(args.decoder_lora_attn_modules):
            errors.append(f"  decoder_lora_attn_modules: checkpoint={saved_config.decoder_lora_attn_modules}, args={args.decoder_lora_attn_modules}")
        if saved_config.decoder_apply_lora_to_mlp != args.decoder_lora_mlp:
            errors.append(f"  decoder_lora_mlp: checkpoint={saved_config.decoder_apply_lora_to_mlp}, args={args.decoder_lora_mlp}")
        # Check decoder rank/alpha (only if decoder LoRA is enabled)
        if saved_config.decoder_lora_attn_modules:
            saved_decoder_rank = saved_config.get_decoder_rank()
            args_decoder_rank = args.decoder_lora_rank if args.decoder_lora_rank is not None else args.lora_rank
            if saved_decoder_rank != args_decoder_rank:
                errors.append(f"  decoder_lora_rank: checkpoint={saved_decoder_rank}, args={args_decoder_rank}")
        if saved_config.apply_lora_to_output_head != args.apply_lora_to_output_head:
            errors.append(f"  apply_lora_to_output_head: checkpoint={saved_config.apply_lora_to_output_head}, args={args.apply_lora_to_output_head}")
        if saved_config.apply_lora_to_audio_head != args.apply_lora_to_audio_head:
            errors.append(f"  apply_lora_to_audio_head: checkpoint={saved_config.apply_lora_to_audio_head}, args={args.apply_lora_to_audio_head}")
        if saved_config.apply_lora_to_audio_head:
            saved_ah_rank = saved_config.get_audio_head_rank()
            args_ah_rank = args.audio_head_lora_rank if args.audio_head_lora_rank is not None else (args.decoder_lora_rank if args.decoder_lora_rank is not None else args.lora_rank)
            if saved_ah_rank != args_ah_rank:
                errors.append(f"  audio_head_lora_rank: checkpoint={saved_ah_rank}, args={args_ah_rank}")

        if errors:
            print("\nERROR: Cannot resume - incompatible LoRA architecture parameters:")
            for e in errors:
                print(e)
            print("\nThese parameters affect weight shapes and must match the checkpoint.")
            print("Use the same values as the original training run, or start fresh.")
            return

        # These parameters CAN be changed (just print info)
        if saved_config.lora_alpha != args.lora_alpha:
            print(f"  Note: lora_alpha changed from {saved_config.lora_alpha} to {args.lora_alpha}")
        if saved_config.lora_dropout != args.lora_dropout:
            print(f"  Note: lora_dropout changed from {saved_config.lora_dropout} to {args.lora_dropout}")
        print("  Checkpoint compatible!")

    print(f"\nConfiguration:")
    print(f"  Model path: {args.model_path}")
    print(f"  Data dir: {args.data_dir}")
    print(f"  Output dir: {args.output_dir}")
    print(f"  Backbone LoRA rank: {args.lora_rank}")
    print(f"  Backbone LoRA alpha: {args.lora_alpha}")
    print(f"  Backbone target modules: {args.lora_target_modules}")
    print(f"  Backbone MLP LoRA: {args.lora_mlp}")
    print(f"  Decoder target modules: {args.decoder_lora_attn_modules if args.decoder_lora_attn_modules else 'None (frozen)'}")
    if args.decoder_lora_attn_modules:
        decoder_rank = args.decoder_lora_rank if args.decoder_lora_rank is not None else args.lora_rank
        decoder_alpha = args.decoder_lora_alpha if args.decoder_lora_alpha is not None else args.lora_alpha
        print(f"  Decoder LoRA rank: {decoder_rank}")
        print(f"  Decoder LoRA alpha: {decoder_alpha}")
    print(f"  Decoder MLP LoRA: {args.decoder_lora_mlp}")
    print(f"  Fine-tune decoder: {args.finetune_decoder}")
    print(f"  Output head LoRA: {args.apply_lora_to_output_head}")
    print(f"  Audio head LoRA: {args.apply_lora_to_audio_head}")
    if args.apply_lora_to_audio_head:
        ah_rank = args.audio_head_lora_rank if args.audio_head_lora_rank is not None else (args.decoder_lora_rank if args.decoder_lora_rank is not None else args.lora_rank)
        ah_alpha = args.audio_head_lora_alpha if args.audio_head_lora_alpha is not None else (args.decoder_lora_alpha if args.decoder_lora_alpha is not None else args.lora_alpha)
        print(f"  Audio head LoRA rank: {ah_rank}")
        print(f"  Audio head LoRA alpha: {ah_alpha}")
    print(f"  Quantize base: {args.quantize_base}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Gradient accumulation: {args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Max audio frames: {args.max_audio_frames}")
    print(f"  Use pretokenized: {args.use_pretokenized}")
    print()

    # Setup model
    model, lora_config = setup_model(args)

    # Verify model is on correct device
    if args.device == "cuda":
        param_device = next(model.parameters()).device
        print(f"\nModel loaded on: {param_device}")
        print(f"GPU memory used: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    if args.dry_run:
        print("\nDry run complete. Exiting without training.")
        return

    # Setup dataset
    if args.use_pretokenized:
        print("\nLoading pre-tokenized dataset...")
        dataset = PreTokenizedDataset(
            data_dir=args.data_dir,
            max_audio_frames=args.max_audio_frames,
            max_text_len=args.max_text_len,
        )
    else:
        print("\nLoading dataset with on-the-fly tokenization...")

        # Load codec for audio tokenization
        from heartlib.heartcodec.modeling_heartcodec import HeartCodec
        from tokenizers import Tokenizer

        # Find codec path (relative to model path)
        model_parent = Path(args.model_path).parent
        codec_path = model_parent / "HeartCodec-oss"
        if not codec_path.exists():
            codec_path = model_parent.parent / "HeartCodec-oss"

        print(f"Loading HeartCodec from {codec_path}...")
        codec = HeartCodec.from_pretrained(str(codec_path))
        codec.eval()
        codec.to(args.device)

        # Find tokenizer
        tokenizer_path = model_parent / "tokenizer.json"
        if not tokenizer_path.exists():
            tokenizer_path = model_parent.parent / "tokenizer.json"

        print(f"Loading tokenizer from {tokenizer_path}...")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        dataset = HeartMuLaDataset(
            data_dir=args.data_dir,
            codec=codec,
            tokenizer=tokenizer,
            max_audio_frames=args.max_audio_frames,
            max_text_len=args.max_text_len,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if args.device == "cuda" else False,
    )

    print(f"Dataset size: {len(dataset)} samples")
    print(f"Steps per epoch: {len(dataloader)}")

    # Setup optimizer
    optimizer, scheduler = setup_optimizer(model, args, len(dataloader))

    # Resume from checkpoint if specified
    start_epoch = 0
    best_loss = float("inf")

    if args.resume_from:
        resume_path = Path(args.resume_from)
        # Handle if user passed a file instead of directory
        if resume_path.is_file():
            resume_path = resume_path.parent
        print(f"\nResuming from checkpoint: {resume_path}")

        # Load LoRA weights
        load_lora_weights(model, resume_path)
        print("  LoRA weights loaded")

        # Load decoder weights if fine-tuning decoder
        if args.finetune_decoder and (resume_path / "decoder_weights.pt").exists():
            load_decoder_weights(model, resume_path)
            print("  Decoder weights loaded")

        # Load training state
        resumed_state = load_training_state(
            resume_path,
            optimizer,
            scheduler,
            args.device,
        )
        start_epoch = resumed_state["epoch"]
        best_loss = resumed_state["best_loss"]
        print(f"  Resuming from epoch {start_epoch + 1}")
        print(f"  Best loss so far: {best_loss:.4f}")

    # Training loop
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare codebook weights if specified
    codebook_weights = None
    if args.codebook_loss_weights:
        codebook_weights = torch.tensor(
            args.codebook_loss_weights, device=args.device
        )
        print(f"\nUsing custom codebook weights: {args.codebook_loss_weights}")

    for epoch in range(start_epoch, args.epochs):
        epoch_losses = train_epoch(
            model, dataloader, optimizer, scheduler, args, epoch,
            codebook_weights=codebook_weights, decoder_chunk_size=args.decoder_chunk_size,
        )
        avg_loss = epoch_losses["total"]
        print(f"\nEpoch {epoch + 1}/{args.epochs} - Loss: {avg_loss:.4f} | c0: {epoch_losses['c0']:.4f} | c1-7: {epoch_losses['c1-7']:.4f}")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            checkpoint_dir = output_dir / f"checkpoint-epoch{epoch + 1}"
            save_lora_weights(
                model,
                checkpoint_dir,
                lora_config,
                save_merged=args.save_merged,
                metadata={
                    "epoch": epoch + 1,
                    "loss": avg_loss,
                    "args": vars(args),
                },
            )
            if args.finetune_decoder:
                save_decoder_weights(model, checkpoint_dir)
            # Save training state for resume capability
            save_training_state(
                checkpoint_dir,
                optimizer,
                scheduler,
                epoch + 1,
                best_loss,
                args.device,
            )

            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                save_lora_weights(
                    model,
                    output_dir / "best",
                    lora_config,
                    save_merged=args.save_merged,
                )
                if args.finetune_decoder:
                    save_decoder_weights(model, output_dir / "best")
                # Also save training state for best model
                save_training_state(
                    output_dir / "best",
                    optimizer,
                    scheduler,
                    epoch + 1,
                    best_loss,
                    args.device,
                )
                print(f"  New best model saved!")

    print("\nTraining complete!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()
