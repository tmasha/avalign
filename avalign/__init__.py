"""avalign: replace a video's audio with a separate recording, automatically synced."""

from .core import (
    AlignmentError,
    AlignmentResult,
    MatchNotFoundError,
    OffsetEstimate,
    align_audio_to_video,
    analyze,
    default_output_path,
    estimate_offset,
)

__version__ = "0.2.0"

__all__ = [
    "AlignmentError",
    "AlignmentResult",
    "MatchNotFoundError",
    "OffsetEstimate",
    "align_audio_to_video",
    "analyze",
    "default_output_path",
    "estimate_offset",
    "__version__",
]
