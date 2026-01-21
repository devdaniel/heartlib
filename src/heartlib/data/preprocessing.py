"""
Data preprocessing utilities for HeartMuLa LoRA training.

This module provides functions to tokenize audio and text data
into the format expected by HeartMuLa for training.
"""
from pathlib import Path
from typing import Union

import torch
import torchaudio

# Constants
TEXT_VOCAB_SIZE = 128_256
AUDIO_VOCAB_SIZE = 8_197
NUM_CODEBOOKS = 8
PARALLEL_NUMBER = 9  # 8 audio codebooks + 1 text

TEXT_BOS_ID = 128_000
TEXT_EOS_ID = 128_001
AUDIO_EOS_ID = 8_193
EMPTY_ID = 0

SAMPLE_RATE = 48_000
FRAME_RATE = 12.5  # Hz (80ms per frame)


def tokenize_audio(
    audio_path: Union[str, Path],
    codec,
    device: torch.device = None,
    dtype: torch.dtype = None,
) -> torch.Tensor:
    """
    Convert audio file to HeartCodec tokens.

    Args:
        audio_path: Path to audio file (WAV, MP3, etc.)
        codec: HeartCodec model instance
        device: Device to run codec on (defaults to codec's device)
        dtype: Data type for inference (e.g., torch.float16 for reduced VRAM)

    Returns:
        Audio codes tensor of shape [8, num_frames]
    """
    audio_path = Path(audio_path)

    # Load audio
    waveform, sr = torchaudio.load(str(audio_path))

    # Resample to 48kHz if needed
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Add batch dimension: [1, 1, samples]
    waveform = waveform.unsqueeze(0)

    # Move to device and convert dtype
    if device is None:
        device = next(codec.parameters()).device
    if dtype is None:
        dtype = next(codec.parameters()).dtype
    waveform = waveform.to(device=device, dtype=dtype)

    # Tokenize (codec.tokenize already uses @torch.inference_mode)
    audio_codes = codec.tokenize(waveform)
    # Shape: [1, 8, num_frames]

    # Move result to CPU and clean up
    result = audio_codes.squeeze(0).cpu()
    del waveform, audio_codes

    return result  # [8, num_frames]


def tokenize_text(
    tags: str,
    lyrics: str,
    tokenizer,
) -> torch.Tensor:
    """
    Tokenize tags and lyrics into text token sequence.

    Args:
        tags: Genre/mood tags (e.g., "pop, energetic, upbeat")
        lyrics: Song lyrics text
        tokenizer: HuggingFace tokenizer instance

    Returns:
        Text token tensor of shape [text_len]
    """
    # Format tags with special markers
    tags = tags.lower().strip()
    if not tags.startswith("<tag>"):
        tags = f"<tag>{tags}"
    if not tags.endswith("</tag>"):
        tags = f"{tags}</tag>"

    # Tokenize tags
    tags_ids = tokenizer.encode(tags).ids

    # Add BOS if not present
    if tags_ids[0] != TEXT_BOS_ID:
        tags_ids = [TEXT_BOS_ID] + tags_ids
    # Add EOS if not present
    if tags_ids[-1] != TEXT_EOS_ID:
        tags_ids = tags_ids + [TEXT_EOS_ID]

    # Tokenize lyrics
    lyrics = lyrics.lower().strip()
    lyrics_ids = tokenizer.encode(lyrics).ids

    # Add BOS/EOS to lyrics
    if lyrics_ids[0] != TEXT_BOS_ID:
        lyrics_ids = [TEXT_BOS_ID] + lyrics_ids
    if lyrics_ids[-1] != TEXT_EOS_ID:
        lyrics_ids = lyrics_ids + [TEXT_EOS_ID]

    # Combine: tags + [placeholder for MUQ embedding] + lyrics
    # The placeholder position is where style embedding gets injected during generation
    text_ids = tags_ids + [EMPTY_ID] + lyrics_ids

    return torch.tensor(text_ids, dtype=torch.long)


def create_training_sequence(
    text_tokens: torch.Tensor,
    audio_codes: torch.Tensor,
) -> dict:
    """
    Create a training sequence combining text prompt and audio.

    This creates input_ids and labels for teacher-forcing training,
    where the model learns to predict the next audio token given
    the text prompt and previous audio tokens.

    Args:
        text_tokens: Text token tensor of shape [text_len]
        audio_codes: Audio code tensor of shape [8, num_frames]

    Returns:
        Dictionary with:
        - input_ids: [seq_len, 9] - combined text and audio tokens
        - labels: [seq_len, 9] - target tokens (-100 for ignored positions)
        - attention_mask: [seq_len, 9] - marks active token positions
        - text_len: int - length of text prompt (where audio starts)
    """
    text_len = len(text_tokens)
    num_frames = audio_codes.shape[1]
    seq_len = text_len + num_frames

    # Initialize tensors
    # input_ids: [seq_len, 9] where columns 0-7 are audio, column 8 is text
    input_ids = torch.zeros(seq_len, PARALLEL_NUMBER, dtype=torch.long)

    # labels: -100 means ignore in loss computation
    labels = torch.full((seq_len, PARALLEL_NUMBER), -100, dtype=torch.long)

    # Fill text prompt (only in text column, which is column -1 or 8)
    input_ids[:text_len, -1] = text_tokens
    # Don't compute loss on text prompt positions

    # Fill audio frames (columns 0-7)
    for frame_idx in range(num_frames):
        row_idx = text_len + frame_idx

        for codebook_idx in range(NUM_CODEBOOKS):
            token = audio_codes[codebook_idx, frame_idx].item()
            input_ids[row_idx, codebook_idx] = token

            # Labels: predict the next frame (teacher forcing)
            # Current frame's input -> next frame's token as target
            if frame_idx < num_frames - 1:
                next_token = audio_codes[codebook_idx, frame_idx + 1].item()
                labels[row_idx, codebook_idx] = next_token
            else:
                # Last frame: predict EOS
                labels[row_idx, codebook_idx] = AUDIO_EOS_ID

    # Create attention mask
    # True = this position has valid tokens to attend to
    mask = torch.ones(seq_len, PARALLEL_NUMBER, dtype=torch.bool)
    mask[:text_len, :NUM_CODEBOOKS] = False  # No audio in text prompt region
    mask[text_len:, -1] = False  # No text in audio region

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": mask,
        "text_len": text_len,
    }


def preprocess_sample(
    audio_path: Union[str, Path],
    tags_path: Union[str, Path],
    lyrics_path: Union[str, Path],
    codec,
    tokenizer,
    max_audio_frames: int = None,
    max_text_len: int = None,
) -> dict:
    """
    Preprocess a single training sample.

    Args:
        audio_path: Path to audio file
        tags_path: Path to tags text file
        lyrics_path: Path to lyrics text file
        codec: HeartCodec model instance
        tokenizer: Tokenizer instance
        max_audio_frames: Maximum number of audio frames (truncate if longer)
        max_text_len: Maximum text token length (truncate if longer)

    Returns:
        Dictionary with training tensors
    """
    # Load text files
    with open(tags_path, "r", encoding="utf-8") as f:
        tags = f.read().strip()
    with open(lyrics_path, "r", encoding="utf-8") as f:
        lyrics = f.read().strip()

    # Tokenize text
    text_tokens = tokenize_text(tags, lyrics, tokenizer)
    if max_text_len is not None and len(text_tokens) > max_text_len:
        text_tokens = text_tokens[:max_text_len]

    # Tokenize audio
    audio_codes = tokenize_audio(audio_path, codec)
    if max_audio_frames is not None and audio_codes.shape[1] > max_audio_frames:
        audio_codes = audio_codes[:, :max_audio_frames]

    # Create training sequence
    return create_training_sequence(text_tokens, audio_codes)
