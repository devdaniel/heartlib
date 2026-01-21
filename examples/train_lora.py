"""
LoRA fine-tuning script for HeartMuLa.

This script provides the infrastructure for LoRA fine-tuning of HeartMuLa.

Usage:
    python train_lora.py \
        --model_path ./ckpt/HeartMuLa-oss-3B \
        --data_dir ./data/train \
        --output_dir ./outputs/lora

    # With pre-tokenized data (faster):
    python train_lora.py \
        --model_path ./ckpt/HeartMuLa-oss-3B \
        --data_dir ./data/train_tokenized \
        --output_dir ./outputs/lora \
        --use_pretokenized
"""
import argparse
import os
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from heartlib.heartmula.lora_config import HeartMuLaLoRAConfig
from heartlib.heartmula.lora_heartmula import HeartMuLaLoRA
from heartlib.heartmula.lora_utils import (
    freeze_base_model,
    save_lora_weights,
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
                        help="Apply LoRA to MLP layers")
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

    return parser.parse_args()


def get_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map[dtype_str]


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
    print_trainable_parameters(model)

    return model, lora_config


def setup_optimizer(model, args, steps_per_epoch: int):
    """Setup optimizer and scheduler."""
    # Only optimize trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = AdamW(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Calculate total steps
    total_steps = args.epochs * steps_per_epoch // args.gradient_accumulation_steps

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
        eta_min=args.learning_rate * 0.1,
    )

    return optimizer, scheduler


def compute_backbone_loss(
    model: HeartMuLaLoRA,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Compute cross-entropy loss for codebook-0 predictions.

    This is a simplified loss that trains the backbone to predict
    the first codebook token, which is the primary generation target.

    Args:
        model: HeartMuLaLoRA model
        input_ids: Input tokens [B, seq_len, 9]
        labels: Target tokens [B, seq_len, 9]
        attention_mask: Attention mask [B, seq_len, 9]

    Returns:
        Loss tensor
    """
    B, seq_len, _ = input_ids.shape

    # Embed all tokens
    # input_ids has shape [B, seq_len, 9]
    embeds = model._embed_tokens(input_ids, uncond_mask=None)
    # embeds shape: [B, seq_len, 9, 3072]

    # Apply attention mask and sum across codebook dimension
    # Cast mask to same dtype as embeddings for consistency
    masked_embeds = embeds * attention_mask.unsqueeze(-1).to(embeds.dtype)
    h = masked_embeds.sum(dim=2)  # [B, seq_len, 3072]

    # Run backbone transformer
    backbone_out = model.backbone(h)  # [B, seq_len, 3072]

    # Predict codebook 0 at each position
    logits = model.codebook0_head(backbone_out)  # [B, seq_len, 8197]

    # Get labels for codebook 0 only
    c0_labels = labels[:, :, 0]  # [B, seq_len]

    # Reshape for cross-entropy
    logits_flat = logits.view(-1, AUDIO_VOCAB_SIZE)  # [B*seq_len, 8197]
    labels_flat = c0_labels.view(-1)  # [B*seq_len]

    # Compute loss (ignoring -100 labels)
    loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-100)

    return loss


def train_step(model, batch, device, dtype=None, use_amp=False) -> torch.Tensor:
    """Execute a single training step."""
    # Move batch to device
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # Use automatic mixed precision if enabled
    if use_amp and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=dtype):
            loss = compute_backbone_loss(model, input_ids, labels, attention_mask)
    else:
        # Manually convert attention_mask dtype
        attention_mask = attention_mask.to(dtype=dtype)
        loss = compute_backbone_loss(model, input_ids, labels, attention_mask)

    return loss


def train_epoch(model, dataloader, optimizer, scheduler, args, epoch: int):
    """Train for one epoch."""
    model.train()
    device = torch.device(args.device)
    dtype = get_dtype(args.dtype)
    use_amp = args.dtype in ["float16", "bfloat16"] and device.type == "cuda"

    total_loss = 0.0
    num_steps = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
    optimizer.zero_grad()

    for step, batch in enumerate(pbar):
        loss = train_step(model, batch, device, dtype, use_amp=use_amp)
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
            num_steps += 1

            postfix = {
                "loss": f"{loss.item() * args.gradient_accumulation_steps:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            }
            if device.type == "cuda":
                postfix["gpu_mem"] = f"{torch.cuda.memory_allocated() / 1e9:.1f}GB"
            pbar.set_postfix(postfix)

    return total_loss / max(num_steps, 1)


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

    print(f"\nConfiguration:")
    print(f"  Model path: {args.model_path}")
    print(f"  Data dir: {args.data_dir}")
    print(f"  Output dir: {args.output_dir}")
    print(f"  LoRA rank: {args.lora_rank}")
    print(f"  LoRA alpha: {args.lora_alpha}")
    print(f"  Target modules: {args.lora_target_modules}")
    print(f"  Apply to MLP: {args.lora_mlp}")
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

    # Training loop
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")

    for epoch in range(args.epochs):
        avg_loss = train_epoch(model, dataloader, optimizer, scheduler, args, epoch)
        print(f"\nEpoch {epoch + 1}/{args.epochs} - Average Loss: {avg_loss:.4f}")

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

            # Save best model
            if avg_loss < best_loss:
                best_loss = avg_loss
                save_lora_weights(
                    model,
                    output_dir / "best",
                    lora_config,
                    save_merged=args.save_merged,
                )
                print(f"  New best model saved!")

    print("\nTraining complete!")
    print(f"Best loss: {best_loss:.4f}")
    print(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()
