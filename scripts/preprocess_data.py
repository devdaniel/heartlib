"""
Preprocess training data for HeartMuLa LoRA fine-tuning.

This script converts audio files to codec tokens and saves them
for faster training. Pre-tokenizing is recommended for large datasets
or when training multiple times.

Usage:
    python preprocess_data.py \
        --input_dir ./data/raw \
        --output_dir ./data/tokenized \
        --checkpoint_dir ./ckpt

Directory structure expected:
    input_dir/
    ├── song_001.wav
    ├── song_001_lyrics.txt
    ├── song_001_tags.txt
    └── ...

Output structure:
    output_dir/
    ├── song_001.pt           # Contains all preprocessed tensors
    └── ...
"""
import argparse
import gc
from pathlib import Path
from typing import List
import sys

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from heartlib.data.preprocessing import (
    tokenize_audio,
    tokenize_text,
    create_training_sequence,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess training data for HeartMuLa LoRA"
    )

    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing raw training data")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save preprocessed data")
    parser.add_argument("--checkpoint_dir", type=str, required=True,
                        help="Directory containing HeartCodec and tokenizer")

    parser.add_argument("--max_audio_frames", type=int, default=3000,
                        help="Maximum audio frames to keep (~4 min)")
    parser.add_argument("--max_text_len", type=int, default=1024,
                        help="Maximum text token length")

    parser.add_argument("--audio_extensions", type=str, nargs="+",
                        default=[".wav", ".mp3", ".flac"],
                        help="Audio file extensions to process")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for codec (cuda or cpu)")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "float32"],
                        help="Data type for codec inference (float16 uses less VRAM)")

    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel workers (experimental)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing preprocessed files")

    return parser.parse_args()


def find_samples(input_dir: Path, audio_extensions: List[str]) -> List[dict]:
    """Find all valid training samples in the input directory."""
    samples = []

    for ext in audio_extensions:
        for audio_file in input_dir.glob(f"*{ext}"):
            stem = audio_file.stem
            lyrics_file = input_dir / f"{stem}_lyrics.txt"
            tags_file = input_dir / f"{stem}_tags.txt"

            if lyrics_file.exists() and tags_file.exists():
                samples.append({
                    "audio": audio_file,
                    "lyrics": lyrics_file,
                    "tags": tags_file,
                    "name": stem,
                })

    return samples


def preprocess_sample(
    sample: dict,
    codec,
    tokenizer,
    max_audio_frames: int,
    max_text_len: int,
) -> dict:
    """Preprocess a single sample."""
    # Load text
    with open(sample["tags"], "r", encoding="utf-8") as f:
        tags = f.read().strip()
    with open(sample["lyrics"], "r", encoding="utf-8") as f:
        lyrics = f.read().strip()

    # Tokenize text
    text_tokens = tokenize_text(tags, lyrics, tokenizer)
    if len(text_tokens) > max_text_len:
        text_tokens = text_tokens[:max_text_len]

    # Tokenize audio
    audio_codes = tokenize_audio(sample["audio"], codec)
    if audio_codes.shape[1] > max_audio_frames:
        audio_codes = audio_codes[:, :max_audio_frames]

    # Create training sequence
    result = create_training_sequence(text_tokens, audio_codes)
    result["name"] = sample["name"]

    return result


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find samples
    print(f"Scanning {input_dir} for training samples...")
    samples = find_samples(input_dir, args.audio_extensions)
    print(f"Found {len(samples)} samples")

    if len(samples) == 0:
        print("No samples found. Expected files: <name>.wav, <name>_lyrics.txt, <name>_tags.txt")
        return

    # Load codec
    print(f"\nLoading HeartCodec from {checkpoint_dir}...")
    from heartlib.heartcodec.modeling_heartcodec import HeartCodec

    codec_path = checkpoint_dir / "HeartCodec-oss"
    if not codec_path.exists():
        raise FileNotFoundError(f"HeartCodec not found at {codec_path}")

    # Parse dtype
    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    codec = HeartCodec.from_pretrained(str(codec_path))
    codec.eval()
    codec.to(device=args.device, dtype=dtype)
    print(f"HeartCodec loaded (dtype={args.dtype})")

    # Load tokenizer
    tokenizer_path = checkpoint_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print("Tokenizer loaded")

    # Process samples
    print(f"\nPreprocessing {len(samples)} samples...")
    successful = 0
    failed = 0

    for idx, sample in enumerate(tqdm(samples, desc="Processing")):
        output_path = output_dir / f"{sample['name']}.pt"

        # Skip if already exists and not overwriting
        if output_path.exists() and not args.overwrite:
            successful += 1
            continue

        try:
            result = preprocess_sample(
                sample,
                codec,
                tokenizer,
                args.max_audio_frames,
                args.max_text_len,
            )

            # Save preprocessed data
            torch.save({
                "input_ids": result["input_ids"],
                "labels": result["labels"],
                "attention_mask": result["attention_mask"],
                "text_len": result["text_len"],
            }, output_path)

            successful += 1

        except Exception as e:
            print(f"\nError processing {sample['name']}: {e}")
            failed += 1

        # Memory cleanup after every sample to prevent VRAM accumulation
        codec.clear_caches()
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nPreprocessing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Output directory: {output_dir}")

    # Print statistics
    if successful > 0:
        print("\nDataset statistics:")
        sample_file = next(output_dir.glob("*.pt"))
        sample_data = torch.load(sample_file, weights_only=True)
        print(f"  Sample sequence length: {sample_data['input_ids'].shape[0]}")
        print(f"  Text length: {sample_data['text_len']}")
        print(f"  Audio frames: {sample_data['input_ids'].shape[0] - sample_data['text_len']}")


if __name__ == "__main__":
    main()
