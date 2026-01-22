"""
Music generation with LoRA-finetuned HeartMuLa.

This script demonstrates how to use a LoRA-finetuned model for music generation.

Usage:
    python run_music_generation_lora.py \
        --model_path ./ckpt \
        --lora_path ./outputs/lora/best \
        --lyrics ./assets/lyrics.txt \
        --tags ./assets/tags.txt \
        --save_path ./assets/output_lora.mp3
"""
from heartlib import HeartMuLaGenPipeline
import argparse
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Music generation with LoRA-finetuned HeartMuLa")

    # Model arguments
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to base model checkpoint")
    parser.add_argument("--lora_path", type=str, required=True,
                        help="Path to LoRA adapter weights")
    parser.add_argument("--version", type=str, default="3B",
                        help="Model version (3B or 7B)")
    parser.add_argument("--merge_lora", action="store_true", default=True,
                        help="Merge LoRA weights for faster inference")
    parser.add_argument("--no_merge_lora", dest="merge_lora", action="store_false",
                        help="Keep LoRA separate (allows disabling)")
    parser.add_argument("--lora_strength", type=float, default=1.0,
                        help="LoRA effect strength (0.0=none, 1.0=full, >1.0=amplified)")

    # Input arguments
    parser.add_argument("--lyrics", type=str, default="./assets/lyrics.txt",
                        help="Path to lyrics file or lyrics string")
    parser.add_argument("--tags", type=str, default="./assets/tags.txt",
                        help="Path to tags file or tags string")
    parser.add_argument("--ref_audio", type=str, default=None,
                        help="Path to reference audio for style conditioning")
    parser.add_argument("--style_strength", type=float, default=1.0,
                        help="Style influence strength (0.0-1.0+)")

    # Output arguments
    parser.add_argument("--save_path", type=str, default="./assets/output_lora.mp3",
                        help="Path to save generated audio")

    # Generation arguments
    parser.add_argument("--max_audio_length_ms", type=int, default=240_000,
                        help="Maximum audio length in milliseconds")
    parser.add_argument("--topk", type=int, default=50,
                        help="Top-k sampling parameter")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (static value, or use with --temp_end for dynamic)")
    parser.add_argument("--temp_start", type=float, default=None,
                        help="Starting temperature for dynamic scheduling (overrides --temperature)")
    parser.add_argument("--temp_end", type=float, default=None,
                        help="Ending temperature for dynamic scheduling")
    parser.add_argument("--temp_schedule", type=str, default="linear",
                        choices=["linear", "cosine"],
                        help="Temperature interpolation schedule")
    parser.add_argument("--cfg_scale", type=float, default=1.5,
                        help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")

    # Hardware arguments
    parser.add_argument("--offload_before_decode", action="store_true",
                        help="Offload model to CPU before audio decoding")

    # Compilation arguments
    parser.add_argument("--compile", action="store_true",
                        help="Enable torch.compile for faster inference")
    parser.add_argument("--compile_backend", type=str, default=None,
                        help="torch.compile backend (default: auto-detect, 'inductor' if triton available)")
    parser.add_argument("--compile_mode", type=str, default="default",
                        choices=["default", "reduce-overhead", "max-autotune"],
                        help="torch.compile mode")

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("HeartMuLa Music Generation with LoRA")
    print("=" * 60)
    print(f"Base model: {args.model_path}")
    print(f"LoRA adapter: {args.lora_path}")
    print(f"Merge LoRA: {args.merge_lora}")
    print(f"LoRA strength: {args.lora_strength}")
    print()

    # Load pipeline with LoRA
    print("Loading model with LoRA adapter...")
    pipe = HeartMuLaGenPipeline.from_pretrained_with_lora(
        args.model_path,
        args.lora_path,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        version=args.version,
        merge_lora=args.merge_lora,
        lora_strength=args.lora_strength,
        offload_before_decode=args.offload_before_decode,
        compile_model=args.compile,
        compile_backend=args.compile_backend,
        compile_mode=args.compile_mode,
    )
    print("Model loaded successfully!")

    # Build temperature specification
    if args.temp_start is not None or args.temp_end is not None:
        # Dynamic temperature mode
        temp_start = args.temp_start if args.temp_start is not None else args.temperature
        temp_end = args.temp_end if args.temp_end is not None else args.temperature
        temperature = {
            "start": temp_start,
            "end": temp_end,
            "schedule": args.temp_schedule,
        }
        print(f"Using dynamic temperature: {temp_start} -> {temp_end} ({args.temp_schedule})")
    else:
        # Static temperature mode (backwards compatible)
        temperature = args.temperature

    # Generate music
    print("\nGenerating music...")
    with torch.no_grad():
        result = pipe(
            {
                "lyrics": args.lyrics,
                "tags": args.tags,
                "ref_audio": args.ref_audio,
                "style_strength": args.style_strength,
            },
            max_audio_length_ms=args.max_audio_length_ms,
            save_path=args.save_path,
            topk=args.topk,
            temperature=temperature,
            cfg_scale=args.cfg_scale,
            seed=args.seed,
        )

    print(f"\nGenerated music saved to: {args.save_path}")
    print(f"Seed used: {result['seed']}")


if __name__ == "__main__":
    main()
