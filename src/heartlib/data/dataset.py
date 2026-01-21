"""
PyTorch Dataset for HeartMuLa LoRA training.
"""
from pathlib import Path
from typing import List, Optional, Union

import torch
from torch.utils.data import Dataset

from .preprocessing import (
    tokenize_audio,
    tokenize_text,
    create_training_sequence,
    PARALLEL_NUMBER,
)


class HeartMuLaDataset(Dataset):
    """
    Dataset for HeartMuLa LoRA fine-tuning.

    Expects a directory structure like:
        data_dir/
        ├── song_001.wav
        ├── song_001_lyrics.txt
        ├── song_001_tags.txt
        ├── song_002.wav
        ├── song_002_lyrics.txt
        ├── song_002_tags.txt
        └── ...

    Or with pre-tokenized audio:
        data_dir/
        ├── song_001.pt          # Pre-tokenized audio codes
        ├── song_001_lyrics.txt
        ├── song_001_tags.txt
        └── ...
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        codec=None,
        tokenizer=None,
        max_audio_frames: int = 1500,  # ~2 minutes at 12.5 Hz
        max_text_len: int = 1024,
        use_pretokenized: bool = False,
        audio_extensions: List[str] = None,
    ):
        """
        Initialize the dataset.

        Args:
            data_dir: Directory containing training data
            codec: HeartCodec model (required if use_pretokenized=False)
            tokenizer: Tokenizer instance (required for text processing)
            max_audio_frames: Maximum number of audio frames to use
            max_text_len: Maximum number of text tokens
            use_pretokenized: If True, load .pt files instead of .wav files
            audio_extensions: List of audio file extensions to look for
        """
        self.data_dir = Path(data_dir)
        self.codec = codec
        self.tokenizer = tokenizer
        self.max_audio_frames = max_audio_frames
        self.max_text_len = max_text_len
        self.use_pretokenized = use_pretokenized

        if audio_extensions is None:
            audio_extensions = [".wav", ".mp3", ".flac", ".ogg"]

        # Find all samples
        self.samples = []

        if use_pretokenized:
            # Look for .pt files (pre-tokenized audio)
            for pt_file in self.data_dir.glob("*.pt"):
                stem = pt_file.stem
                lyrics_file = self.data_dir / f"{stem}_lyrics.txt"
                tags_file = self.data_dir / f"{stem}_tags.txt"

                if lyrics_file.exists() and tags_file.exists():
                    self.samples.append({
                        "audio": pt_file,
                        "lyrics": lyrics_file,
                        "tags": tags_file,
                        "pretokenized": True,
                    })
        else:
            # Look for audio files
            for ext in audio_extensions:
                for audio_file in self.data_dir.glob(f"*{ext}"):
                    stem = audio_file.stem
                    lyrics_file = self.data_dir / f"{stem}_lyrics.txt"
                    tags_file = self.data_dir / f"{stem}_tags.txt"

                    if lyrics_file.exists() and tags_file.exists():
                        self.samples.append({
                            "audio": audio_file,
                            "lyrics": lyrics_file,
                            "tags": tags_file,
                            "pretokenized": False,
                        })

        if len(self.samples) == 0:
            raise ValueError(
                f"No valid samples found in {data_dir}. "
                "Expected files: <name>.wav, <name>_lyrics.txt, <name>_tags.txt"
            )

        print(f"HeartMuLaDataset: Found {len(self.samples)} training samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # Load text
        with open(sample["tags"], "r", encoding="utf-8") as f:
            tags = f.read().strip()
        with open(sample["lyrics"], "r", encoding="utf-8") as f:
            lyrics = f.read().strip()

        # Tokenize text
        text_tokens = tokenize_text(tags, lyrics, self.tokenizer)
        if len(text_tokens) > self.max_text_len:
            text_tokens = text_tokens[:self.max_text_len]

        # Get audio codes
        if sample["pretokenized"]:
            # Load pre-tokenized audio codes
            audio_codes = torch.load(sample["audio"], weights_only=True)
        else:
            # Tokenize audio on-the-fly
            if self.codec is None:
                raise ValueError(
                    "codec must be provided for on-the-fly audio tokenization"
                )
            audio_codes = tokenize_audio(sample["audio"], self.codec)

        # Truncate if needed
        if audio_codes.shape[1] > self.max_audio_frames:
            audio_codes = audio_codes[:, :self.max_audio_frames]

        # Create training sequence
        return create_training_sequence(text_tokens, audio_codes)


def collate_fn(batch: List[dict]) -> dict:
    """
    Collate function for variable-length sequences.

    Pads all sequences in the batch to the same length.

    Args:
        batch: List of dictionaries from HeartMuLaDataset.__getitem__

    Returns:
        Dictionary with batched tensors:
        - input_ids: [batch_size, max_len, 9]
        - labels: [batch_size, max_len, 9]
        - attention_mask: [batch_size, max_len, 9]
        - text_lens: List[int] - text prompt lengths for each sample
    """
    # Find max sequence length in batch
    max_len = max(item["input_ids"].shape[0] for item in batch)
    batch_size = len(batch)

    # Initialize padded tensors
    input_ids = torch.zeros(batch_size, max_len, PARALLEL_NUMBER, dtype=torch.long)
    labels = torch.full(
        (batch_size, max_len, PARALLEL_NUMBER), -100, dtype=torch.long
    )
    attention_mask = torch.zeros(
        batch_size, max_len, PARALLEL_NUMBER, dtype=torch.bool
    )
    text_lens = []

    # Fill in each sample
    for i, item in enumerate(batch):
        seq_len = item["input_ids"].shape[0]
        input_ids[i, :seq_len] = item["input_ids"]
        labels[i, :seq_len] = item["labels"]
        attention_mask[i, :seq_len] = item["attention_mask"]
        text_lens.append(item["text_len"])

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "text_lens": text_lens,
    }


class PreTokenizedDataset(Dataset):
    """
    Optimized dataset that loads pre-tokenized samples.

    Use this with the preprocess_data.py script for faster training.
    Each sample is a single .pt file containing all preprocessed tensors.
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        max_audio_frames: int = 1500,
        max_text_len: int = 1024,
    ):
        """
        Initialize the dataset.

        Args:
            data_dir: Directory containing .pt files from preprocessing
            max_audio_frames: Maximum audio frames to use
            max_text_len: Maximum text length to use
        """
        self.data_dir = Path(data_dir)
        self.max_audio_frames = max_audio_frames
        self.max_text_len = max_text_len

        # Find all preprocessed files
        self.samples = sorted(self.data_dir.glob("*.pt"))

        if len(self.samples) == 0:
            raise ValueError(
                f"No .pt files found in {data_dir}. "
                "Run preprocess_data.py first."
            )

        print(f"PreTokenizedDataset: Found {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = torch.load(self.samples[idx], weights_only=True)

        # Truncate if needed
        seq_len = sample["input_ids"].shape[0]
        text_len = sample["text_len"]
        audio_frames = seq_len - text_len

        if audio_frames > self.max_audio_frames:
            # Truncate audio portion
            new_len = text_len + self.max_audio_frames
            sample["input_ids"] = sample["input_ids"][:new_len]
            sample["labels"] = sample["labels"][:new_len]
            sample["attention_mask"] = sample["attention_mask"][:new_len]

        return sample
