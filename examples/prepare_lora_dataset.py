"""
Prepare a dataset for LoRA fine-tuning from a directory of mp3 files.

This script processes mp3 files by:
1. Copying them to the output directory with standardized naming
2. Creating tag files with a user-specified label
3. Running vocal separation using demucs
4. Transcribing the vocals using HeartTranscriptorPipeline
5. Saving the transcribed lyrics

Usage:
    python prepare_lora_dataset.py \
        --source_dir ./data/train_source \
        --tag elvis \
        --output_dir ./data/train \
        --transcriptor_model_path ./ckpt

Output structure:
    output_dir/
    ├── song_001.mp3           # Copied audio file
    ├── song_001_tags.txt      # Contains lowercased tag
    ├── song_001_lyrics.txt    # Transcribed lyrics
    └── ...
"""
import argparse
import gc
import shutil
import tempfile
from pathlib import Path

import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.audio import AudioFile, save_audio

from heartlib import HeartTranscriptorPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare a dataset for LoRA fine-tuning from mp3 files"
    )
    parser.add_argument(
        "--source_dir",
        type=str,
        required=True,
        help="Directory containing mp3 files to process",
    )
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="Tag label to apply to all files (will be lowercased)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the prepared dataset",
    )
    parser.add_argument(
        "--transcriptor_model_path",
        type=str,
        default="./ckpt",
        help="Path to HeartTranscriptor model (default: ./ckpt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda, cpu). Auto-detected if not specified.",
    )
    parser.add_argument(
        "--demucs_model",
        type=str,
        default="htdemucs",
        help="Demucs model for vocal separation (default: htdemucs)",
    )
    return parser.parse_args()


def load_demucs_model(model_name: str, device: str):
    """Load and prepare demucs model for vocal separation."""
    print(f"Loading demucs model: {model_name}")
    model = get_model(model_name)
    model.to(device)
    model.eval()
    return model


def load_transcriptor(model_path: str, device: str):
    """Load HeartTranscriptorPipeline for lyrics transcription."""
    print(f"Loading HeartTranscriptor from: {model_path}")
    pipe = HeartTranscriptorPipeline.from_pretrained(
        model_path,
        device=torch.device(device),
        dtype=torch.float16,
    )
    return pipe


def separate_vocals(audio_path: Path, demucs_model, device: str, output_path: Path):
    """Separate vocals from audio file using demucs."""
    print(f"  Loading audio: {audio_path.name}")
    wav = AudioFile(audio_path).read(
        streams=0,
        samplerate=demucs_model.samplerate,
        channels=demucs_model.audio_channels,
    )
    wav = wav.to(device)

    print(f"  Separating vocals (this may take a few minutes)...")
    with torch.no_grad():
        sources = apply_model(demucs_model, wav[None], device=device, progress=True)[0]

    # Find vocals index
    vocals_idx = demucs_model.sources.index("vocals")
    print(f"  Saving vocals...")
    save_audio(sources[vocals_idx].cpu(), str(output_path), demucs_model.samplerate)

    return output_path


def transcribe_audio(audio_path: Path, transcriptor) -> str:
    """Transcribe audio file using HeartTranscriptorPipeline."""
    with torch.no_grad():
        result = transcriptor(
            str(audio_path),
            max_new_tokens=256,
            num_beams=2,
            task="transcribe",
            condition_on_prev_tokens=False,
            compression_ratio_threshold=1.8,
            temperature=(0.0, 0.1, 0.2, 0.4),
            logprob_threshold=-1.0,
            no_speech_threshold=0.4,
        )
    # Pipeline returns {"text": "..."} dict
    return result["text"]


def main():
    args = parse_args()

    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    tag = args.tag.lower()

    # Validate source directory
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect device
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Find all mp3 files
    mp3_files = sorted(source_dir.glob("*.mp3"))
    if not mp3_files:
        print(f"No mp3 files found in {source_dir}")
        return

    print(f"Found {len(mp3_files)} mp3 file(s)")

    # Load demucs model first
    demucs_model = load_demucs_model(args.demucs_model, device)

    # Track processing state
    processed_items = []  # List of (song_num, mp3_path, vocals_path)
    separation_failed = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Phase 1: Copy files, create tags, and separate vocals
        print("\nPhase 1: Vocal separation")
        for idx, mp3_path in enumerate(mp3_files):
            print(f"\n[{idx + 1}/{len(mp3_files)}] Processing: {mp3_path.name}")
            song_num = f"{idx + 1:03d}"
            output_mp3 = output_dir / f"song_{song_num}.mp3"
            output_tags = output_dir / f"song_{song_num}_tags.txt"
            vocals_path = temp_path / f"vocals_{song_num}.wav"

            try:
                # Copy mp3 file
                shutil.copy2(mp3_path, output_mp3)

                # Create tags file
                with open(output_tags, "w", encoding="utf-8") as f:
                    f.write(tag)

                # Separate vocals
                separate_vocals(mp3_path, demucs_model, device, vocals_path)

                processed_items.append((song_num, mp3_path, vocals_path))

            except Exception as e:
                print(f"\nError separating {mp3_path.name}: {e}")
                separation_failed.append(mp3_path.name)
                # Clean up partial outputs
                for f in [output_mp3, output_tags]:
                    if f.exists():
                        f.unlink()

        # Free demucs model memory before loading transcriptor
        del demucs_model
        torch.cuda.empty_cache() if device == "cuda" else None

        if not processed_items:
            print("No files were successfully processed for transcription.")
            return

        # Phase 2: Transcription (sequential for better performance)
        print(f"\nPhase 2: Transcribing {len(processed_items)} file(s)")
        transcriptor = load_transcriptor(args.transcriptor_model_path, device)
        print("Transcriptor model loaded. Starting transcription loop...")

        successful = 0
        transcription_failed = []

        for idx, (song_num, mp3_path, vocals_path) in enumerate(processed_items):
            print(f"\n[{idx + 1}/{len(processed_items)}] Transcribing: {mp3_path.name}")
            output_lyrics = output_dir / f"song_{song_num}_lyrics.txt"
            try:
                with torch.no_grad():
                    result = transcriptor(
                        str(vocals_path),
                        max_new_tokens=256,
                        num_beams=2,
                        task="transcribe",
                        condition_on_prev_tokens=False,
                        compression_ratio_threshold=1.8,
                        temperature=(0.0, 0.1, 0.2, 0.4),
                        logprob_threshold=-1.0,
                        no_speech_threshold=0.4,
                    )
                lyrics = result["text"]
                with open(output_lyrics, "w", encoding="utf-8") as f:
                    f.write(lyrics)
                successful += 1
                print(f"  Done.")
            except Exception as e:
                print(f"  Error: {e}")
                transcription_failed.append(mp3_path.name)
            finally:
                # Clear VRAM between files to prevent accumulation
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

    print(f"\nProcessing complete!")
    print(f"  Successful: {successful}")
    print(f"  Separation failed: {len(separation_failed)}")
    print(f"  Transcription failed: {len(transcription_failed)}")
    print(f"  Output directory: {output_dir}")

    if successful > 0:
        print(f"\nDataset ready for training with:")
        print(f"  python examples/train_lora.py \\")
        print(f"      --model_path ./ckpt/HeartMuLa-oss-3B \\")
        print(f"      --data_dir {output_dir} \\")
        print(f"      --output_dir ./outputs/lora")


if __name__ == "__main__":
    main()
