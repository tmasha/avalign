from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .core import (
    AAC_MP3_BITRATE_PRESETS,
    AlignmentError,
    OffsetEstimate,
    align_audio_to_video,
    analyze,
    default_output_path,
    validate_export_settings,
)


def _describe(estimate: OffsetEstimate) -> list[str]:
    offset = estimate.offset_seconds
    if abs(offset) < 0.0005:
        action = "already in sync; no shift needed"
    elif offset > 0:
        action = f"replacement starts {offset:.4f}s late in the video; adding {offset:.4f}s of silence at its start"
    else:
        action = f"replacement starts {-offset:.4f}s early; trimming {-offset:.4f}s from its start"
    lines = [f"Offset {offset:+.4f}s ({action})", f"Match confidence {estimate.confidence:.3f}"]
    if not estimate.refined:
        lines.append("Note: fine alignment was not possible; offset is accurate to about 25 ms only.")
    if estimate.drift_seconds is not None:
        lines.append(f"Drift from start to end of the video: {estimate.drift_seconds * 1000:+.1f} ms")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="avalign",
        description=(
            "Replace a video's soundtrack with a separate recording of the same "
            "audio, automatically lined up against the video's existing audio. "
            "Only silence at the start of the recording is added or trimmed."
        ),
    )
    parser.add_argument("video", type=Path, help="video whose existing audio is the sync reference")
    parser.add_argument("audio", type=Path, help="replacement audio recording")
    parser.add_argument("-o", "--output", type=Path, help="output video (default: <video>_aligned<extension>)")
    parser.add_argument(
        "-n", "--dry-run", action="store_true", help="only report the offset and drift; don't write anything"
    )
    parser.add_argument(
        "--save-aligned-audio", type=Path, metavar="WAV", help="also save the shifted replacement audio as a WAV file"
    )
    parser.add_argument(
        "--audio-codec",
        default="aac",
        choices=("aac", "mp3", "flac", "wav"),
        help="output audio codec (default: aac; flac/wav need .mkv or .mov)",
    )
    parser.add_argument(
        "--audio-quality",
        default="256k",
        help=f"bitrate for aac/mp3 (e.g. {', '.join(AAC_MP3_BITRATE_PRESETS)}) or bit depth for flac/wav "
        "(16-bit, 24-bit, 32-bit). Default: 256k",
    )
    parser.add_argument(
        "--audio-sample-rate",
        default="Original",
        help="output sample rate in Hz, or 'Original' to keep the recording's own rate (default)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    audio_quality = args.audio_quality
    if args.audio_codec in {"flac", "wav"} and audio_quality == "256k":
        audio_quality = "24-bit"
    if args.audio_codec in {"flac", "wav"} and audio_quality.isdigit():
        audio_quality = f"{audio_quality}-bit"
    sample_rate = "Original" if args.audio_sample_rate.lower() == "original" else args.audio_sample_rate

    output_path = args.output or default_output_path(args.video)
    try:
        if not args.dry_run:
            validate_export_settings(
                output_path, audio_codec=args.audio_codec, audio_quality=audio_quality, audio_sample_rate=sample_rate
            )
        print("Analyzing audio...", file=sys.stderr, flush=True)
        estimate = analyze(args.video, args.audio)
        for line in _describe(estimate):
            print(line)
        if args.dry_run:
            return 0

        print("Writing video...", file=sys.stderr, flush=True)
        result = align_audio_to_video(
            args.video,
            args.audio,
            output_path,
            audio_codec=args.audio_codec,
            audio_quality=audio_quality,
            audio_sample_rate=sample_rate,
            estimate=estimate,
            save_aligned_audio=args.save_aligned_audio,
        )
    except (AlignmentError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Created {result.output_path}")
    if args.save_aligned_audio:
        print(f"Saved shifted audio to {args.save_aligned_audio}")
    if result.drift_warning:
        print(f"Warning: {result.drift_warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
