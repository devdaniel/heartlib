from heartlib import HeartMuLaGenPipeline
import argparse
import torch
from transformers import BitsAndBytesConfig


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--version", type=str, default="3B")
    parser.add_argument("--lyrics", type=str, default="./assets/lyrics.txt")
    parser.add_argument("--tags", type=str, default="./assets/tags.txt")
    parser.add_argument("--save_path", type=str, default="./assets/output.mp3")

    parser.add_argument("--max_audio_length_ms", type=int, default=240_000)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (static value, or use with --temp_end for dynamic)")
    parser.add_argument("--temp_start", type=float, default=None,
                        help="Starting temperature for dynamic scheduling (overrides --temperature)")
    parser.add_argument("--temp_end", type=float, default=None,
                        help="Ending temperature for dynamic scheduling")
    parser.add_argument("--temp_schedule", type=str, default="linear",
                        choices=["linear", "cosine"],
                        help="Temperature interpolation schedule")
    parser.add_argument("--cfg_scale", type=float, default=1.5)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--cpu_offload", action="store_true", help="Enable CPU offloading for large models")
    parser.add_argument("--max_gpu_memory", type=str, default="20GiB", help="Max GPU memory to use (e.g., '20GiB')")
    parser.add_argument("--offload_before_decode", action="store_true", help="Offload model to CPU before audio decoding to save VRAM")
    parser.add_argument("--ref_audio", type=str, default=None, help="Path to reference audio file for style conditioning")
    parser.add_argument("--style_strength", type=float, default=1.0, help="Style influence strength (0.0-1.0+, default: 1.0)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (default: random)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile for faster inference")
    parser.add_argument("--compile_backend", type=str, default=None, help="torch.compile backend (default: auto-detect, 'inductor' if triton available)")
    parser.add_argument("--compile_mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune"], help="torch.compile mode")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    bnb_config = None
    if args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(load_in_4bit=True)
    elif args.load_in_8bit:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    device = "auto" if args.cpu_offload else torch.device("cuda")
    max_memory = {0: args.max_gpu_memory, "cpu": "64GiB"} if args.cpu_offload else None

    pipe = HeartMuLaGenPipeline.from_pretrained(
        args.model_path,
        device=device,
        dtype=torch.bfloat16,
        version=args.version,
        bnb_config=bnb_config,
        max_memory=max_memory,
        offload_before_decode=args.offload_before_decode,
        compile_model=args.compile,
        compile_backend=args.compile_backend,
        compile_mode=args.compile_mode,
    )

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
    print(f"Generated music saved to {args.save_path}")
    print(f"Seed used: {result['seed']}")
