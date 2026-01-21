"""
Data quality check script for LoRA training data.

Run this before training to identify potential issues with your tokenized data.

Usage:
    python scripts/check_data_quality.py --data_dir ./data/train_tokenized
"""
import argparse
from pathlib import Path
import torch


def check_data_quality(data_dir: str, verbose: bool = False):
    """Check tokenized training data for quality issues."""
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"ERROR: Directory not found: {data_path}")
        return

    pt_files = list(data_path.glob("*.pt"))
    if not pt_files:
        print(f"ERROR: No .pt files found in {data_path}")
        return

    print(f"Found {len(pt_files)} tokenized samples")
    print("=" * 60)

    issues = []
    stats = {
        "total_samples": len(pt_files),
        "seq_lengths": [],
        "text_lengths": [],
        "audio_lengths": [],
        "token_diversities": [],
    }

    for pt_file in sorted(pt_files):
        try:
            data = torch.load(pt_file, weights_only=True)
        except Exception as e:
            issues.append(f"{pt_file.name}: Failed to load - {e}")
            continue

        # Validate required keys
        required_keys = ["input_ids", "labels", "attention_mask", "text_len"]
        missing_keys = [k for k in required_keys if k not in data]
        if missing_keys:
            issues.append(f"{pt_file.name}: Missing keys {missing_keys}")
            continue

        input_ids = data["input_ids"]
        text_len = data["text_len"]

        # Extract stats
        seq_len = input_ids.shape[0]
        audio_len = seq_len - text_len

        stats["seq_lengths"].append(seq_len)
        stats["text_lengths"].append(text_len)
        stats["audio_lengths"].append(audio_len)

        # Check 1: Very short sequences
        if seq_len < 100:
            issues.append(f"{pt_file.name}: Very short sequence ({seq_len} frames)")

        # Check 2: Text proportion too high
        if seq_len > 0:
            text_ratio = text_len / seq_len
            if text_ratio > 0.5:
                issues.append(f"{pt_file.name}: Text dominates ({text_ratio:.1%} of sequence)")

        # Check 3: Very short audio
        if audio_len < 50:
            issues.append(f"{pt_file.name}: Very short audio ({audio_len} frames = {audio_len * 0.08:.1f}s)")

        # Check 4: Audio token diversity (codebook 0)
        if audio_len > 0:
            audio_tokens = input_ids[text_len:, 0]  # Codebook 0
            unique_tokens = len(audio_tokens.unique())
            diversity = unique_tokens / len(audio_tokens)
            stats["token_diversities"].append(diversity)

            if diversity < 0.1:
                issues.append(f"{pt_file.name}: Low token diversity ({diversity:.1%} unique)")

        # Check 5: Shape consistency
        if input_ids.shape[1] != 9:
            issues.append(f"{pt_file.name}: Wrong shape {input_ids.shape}, expected [seq, 9]")

        if verbose:
            print(f"{pt_file.name}: seq={seq_len}, text={text_len}, audio={audio_len}")

    # Print summary stats
    print("\nDataset Statistics:")
    print("-" * 40)

    if stats["seq_lengths"]:
        print(f"  Sequence length: min={min(stats['seq_lengths'])}, max={max(stats['seq_lengths'])}, avg={sum(stats['seq_lengths'])/len(stats['seq_lengths']):.0f}")
    if stats["text_lengths"]:
        print(f"  Text length: min={min(stats['text_lengths'])}, max={max(stats['text_lengths'])}, avg={sum(stats['text_lengths'])/len(stats['text_lengths']):.0f}")
    if stats["audio_lengths"]:
        avg_audio = sum(stats['audio_lengths']) / len(stats['audio_lengths'])
        print(f"  Audio length: min={min(stats['audio_lengths'])}, max={max(stats['audio_lengths'])}, avg={avg_audio:.0f}")
        print(f"  Audio duration: min={min(stats['audio_lengths'])*0.08:.1f}s, max={max(stats['audio_lengths'])*0.08:.1f}s, avg={avg_audio*0.08:.1f}s")
    if stats["token_diversities"]:
        print(f"  Token diversity: min={min(stats['token_diversities']):.1%}, max={max(stats['token_diversities']):.1%}, avg={sum(stats['token_diversities'])/len(stats['token_diversities']):.1%}")

    # Print issues
    print(f"\nFound {len(issues)} potential issues:")
    print("-" * 40)

    if issues:
        for issue in issues[:30]:
            print(f"  - {issue}")
        if len(issues) > 30:
            print(f"  ... and {len(issues) - 30} more")
    else:
        print("  No issues found!")

    print()
    return len(issues) == 0


def main():
    parser = argparse.ArgumentParser(description="Check tokenized data quality")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing tokenized .pt files")
    parser.add_argument("--verbose", action="store_true",
                        help="Print details for each file")

    args = parser.parse_args()

    success = check_data_quality(args.data_dir, args.verbose)
    exit(0 if success else 1)


if __name__ == "__main__":
    main()
