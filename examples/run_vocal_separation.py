import argparse
from pathlib import Path

import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.audio import AudioFile, save_audio


def parse_args():
    parser = argparse.ArgumentParser(
        description="Separate vocals from music using demucs"
    )
    parser.add_argument(
        "--music_path",
        type=str,
        default="./assets/output.mp3",
        help="Path to input music file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./assets/separated",
        help="Directory to save separated tracks",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="htdemucs",
        help="Demucs model to use (htdemucs, htdemucs_ft, mdx_extra)",
    )
    parser.add_argument(
        "--vocals_only",
        action="store_true",
        help="Only save the vocals track (skip other stems)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda, cpu). Auto-detected if not specified.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    music_path = Path(args.music_path)
    if not music_path.exists():
        raise FileNotFoundError(f"Music file not found: {music_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading demucs model: {args.model}")
    model = get_model(args.model)
    model.to(device)
    model.eval()

    print(f"Loading audio: {music_path}")
    wav = AudioFile(music_path).read(streams=0, samplerate=model.samplerate, channels=model.audio_channels)
    wav = wav.to(device)

    print("Separating...")
    with torch.no_grad():
        sources = apply_model(model, wav[None], device=device, progress=True)[0]

    # sources shape: (num_sources, channels, samples)
    # model.sources contains source names like ['drums', 'bass', 'other', 'vocals']
    track_name = music_path.stem
    stems = ["vocals"] if args.vocals_only else model.sources

    for i, stem in enumerate(model.sources):
        if stem not in stems:
            continue
        output_path = output_dir / f"{track_name}_{stem}.wav"
        save_audio(sources[i].cpu(), str(output_path), model.samplerate)
        print(f"Saved: {output_path}")

    vocals_path = output_dir / f"{track_name}_vocals.wav"
    print(f"\nVocals saved to: {vocals_path}")
    print(f"Use with transcription: python examples/run_lyrics_transcription.py --music_path {vocals_path}")


if __name__ == "__main__":
    main()
