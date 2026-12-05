#!/usr/bin/env python3
"""avalign (audio video align) - replace a video's audio with a separate recording,
synced automatically.

Give it a video and a better recording of the same sound (lav mic, field
recorder, mixed track). avalign compares the recording with the video's own
audio, trims or pads silence at the start of the recording so the two line up
to within a millisecond, and swaps it in. Volume, EQ and mastering are never
touched, and the video stream is copied as-is unless asked otherwise.

    python avalign.py                          open the window
    python avalign.py VIDEO AUDIO [options]    run on the command line
    python avalign.py --help                   command-line options
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import imageio_ffmpeg
import numpy as np

__version__ = "0.3.0"


# ---- errors and export presets ---------------------------------------------

class AlignmentError(RuntimeError):
    pass


class MatchNotFoundError(AlignmentError):
    pass


def _scale_filter(width: int, height: int) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )


VIDEO_RESOLUTION_PRESETS: dict[str, str] = {
    "Original": "original",
    "1280x720": _scale_filter(1280, 720),
    "1920x1080": _scale_filter(1920, 1080),
    "2560x1440": _scale_filter(2560, 1440),
    "3840x2160": _scale_filter(3840, 2160),
}

VIDEO_BITRATE_PRESETS: tuple[str, ...] = ("Original", "2M", "5M", "8M", "12M")
VIDEO_FPS_PRESETS: tuple[str, ...] = ("Original", "24", "30", "60")
AAC_MP3_BITRATE_PRESETS: tuple[str, ...] = ("128k", "256k", "320k")
AUDIO_SAMPLE_RATE_PRESETS: tuple[str, ...] = ("Original", "44100", "48000", "96000")
PCM_BIT_DEPTH_PRESETS: tuple[str, ...] = ("16-bit", "24-bit", "32-bit")
FLAC_BIT_DEPTH_PRESETS: tuple[str, ...] = ("16-bit", "24-bit")
MP3_SAMPLE_RATE_PRESETS: tuple[str, ...] = ("Original", "44100", "48000")

SUPPORTED_CONTAINER_CODECS: dict[str, tuple[str, ...]] = {
    ".mp4": ("aac", "mp3"),
    ".m4v": ("aac", "mp3"),
    ".mov": ("aac", "mp3", "flac", "wav"),
    ".mkv": ("aac", "mp3", "flac", "wav"),
}


@dataclass(frozen=True)
class AlignmentResult:
    output_path: Path
    offset_seconds: float
    confidence: float
    refined: bool = False
    drift_seconds: float | None = None

    @property
    def drift_warning(self) -> str | None:
        if self.drift_seconds is None or abs(self.drift_seconds) <= DRIFT_WARNING_SECONDS:
            return None
        return (
            f"Near the end of the video the audio is {self.drift_seconds * 1000:+.0f} ms out of sync "
            "compared with the start. The two recordings ran at slightly different speeds, "
            "which shifting the start cannot fully fix."
        )


def validate_output_audio_codec(output_path: str | Path, audio_codec: str) -> None:
    container = Path(output_path).suffix.lower()
    if container not in SUPPORTED_CONTAINER_CODECS:
        raise AlignmentError(
            "Choose an .mp4, .m4v, .mov, or .mkv output file so the selected codec can be exported safely."
        )
    allowed_codecs = SUPPORTED_CONTAINER_CODECS[container]
    if audio_codec.lower() not in allowed_codecs:
        readable_codecs = ", ".join(codec.upper() for codec in allowed_codecs)
        raise AlignmentError(
            f"{container.upper()} export does not support {audio_codec.upper()} in this app. "
            f"Use one of: {readable_codecs}."
        )


# ---- ffmpeg helpers --------------------------------------------------------


def _run_ffmpeg(arguments: list[str]) -> None:
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    completed = subprocess.run(
        [ffmpeg_path, *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "ffmpeg failed").strip()
        raise AlignmentError(message)


def extract_audio_to_wav(source_path: str | Path, destination_path: str | Path, sample_rate: int) -> None:
    _run_ffmpeg(
        [
            "-y",
            "-i",
            str(source_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-sample_fmt",
            "s16",
            "-c:a",
            "pcm_s16le",
            str(destination_path),
        ]
    )


def read_wav_mono(path: str | Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wav_file:
        channel_count = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        frame_count = wav_file.getnframes()
        if sample_width != 2:
            raise AlignmentError("Expected 16-bit PCM audio after extraction.")
        frames = wav_file.readframes(frame_count)

    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    if channel_count > 1:
        samples = samples.reshape(-1, channel_count).mean(axis=1)
    samples /= 32768.0
    return sample_rate, samples


# ---- alignment: coarse envelope search -------------------------------------


def build_envelope(samples: np.ndarray, sample_rate: int, envelope_hz: int) -> np.ndarray:
    window_size = max(1, sample_rate // envelope_hz)
    pad = (-len(samples)) % window_size
    if pad:
        samples = np.pad(samples, (0, pad))
    reshaped = samples.reshape(-1, window_size)
    envelope = np.sqrt(np.mean(np.square(reshaped, dtype=np.float64), axis=1))
    return envelope.astype(np.float64, copy=False)


def normalize(series: np.ndarray) -> np.ndarray:
    series = series.astype(np.float64, copy=False)
    series = series - float(series.mean())
    deviation = float(series.std())
    if deviation < 1e-12:
        raise AlignmentError("Audio is too quiet or too uniform to align.")
    return series / deviation


def correlate(longer: np.ndarray, shorter: np.ndarray) -> tuple[int, float]:
    fft_length = 1 << (len(longer) + len(shorter) - 1).bit_length()
    spectrum = np.fft.rfft(longer, fft_length) * np.fft.rfft(shorter[::-1], fft_length)
    correlation = np.fft.irfft(spectrum, fft_length)[: len(longer) + len(shorter) - 1]
    best_index = int(np.argmax(correlation))
    best_lag = best_index - (len(shorter) - 1)
    confidence = float(correlation[best_index] / max(len(shorter), 1))
    return best_lag, confidence


# ---- alignment: fine waveform measurement ----------------------------------


# Refinement: the envelope search above only resolves the offset to one
# envelope frame (25 ms at 40 Hz). That is enough to find *where* the audio
# lines up, but 10-15 ms of residual error is audible on speech and obvious on
# music, so the estimate is refined on the waveform itself.
#
# The waveform offset is measured on many short segments spread across the
# overlapping audio, and a robust straight line is fitted through those
# measurements. The line's value where the audio starts is the shift applied;
# its slope is clock drift between the two recorders (reported, not fixed).
# Using many segments means a few bad ones (silence, echoes, a door slam on
# only one mic) are simply outvoted.
REFINE_SEGMENT_SECONDS = 8.0
REFINE_SEARCH_SECONDS = 0.5
REFINE_MAX_SEGMENTS = 40
REFINE_MIN_PEAK_RATIO = 1.15
# With only one or two segments there is no consensus to outvote a chance
# peak, so each measurement must stand out more on its own.
REFINE_MIN_PEAK_RATIO_FEW_SEGMENTS = 1.3
REFINE_INLIER_TOLERANCE = 0.003
DRIFT_WARNING_SECONDS = 0.040
UNREFINED_CONFIDENCE_THRESHOLD = 0.6


def gcc_phat(reference: np.ndarray, candidate: np.ndarray, max_lag: int) -> tuple[float, float]:
    """Return (lag, peak_ratio) such that candidate[t + lag] ~= reference[t].

    GCC-PHAT whitens the cross-spectrum so every frequency contributes equally.
    The resulting peak is sharp and largely insensitive to volume, EQ, and mic
    differences between the two recordings. The lag has sub-sample precision
    (parabolic interpolation). peak_ratio compares the best peak with the best
    peak elsewhere in the search window; values near 1 mean no clear match.
    """
    reference = reference.astype(np.float64) - float(np.mean(reference))
    candidate = candidate.astype(np.float64) - float(np.mean(candidate))
    if not np.any(reference) or not np.any(candidate):
        return 0.0, 0.0

    fft_length = 1 << (len(reference) + len(candidate) - 1).bit_length()
    cross = np.fft.rfft(candidate, fft_length) * np.conj(np.fft.rfft(reference, fft_length))
    cross /= np.abs(cross) + 1e-12
    correlation = np.fft.irfft(cross, fft_length)

    max_lag = max(1, min(max_lag, fft_length // 2 - 1))
    # Lags 0..max_lag sit at the start of the circular result and negative lags
    # wrap around to the end.
    window = np.concatenate((correlation[-max_lag:], correlation[: max_lag + 1]))
    magnitude = np.abs(window)
    best = int(np.argmax(magnitude))
    peak = float(magnitude[best])

    guard = max(1, len(window) // 200)
    masked = magnitude.copy()
    masked[max(0, best - guard) : best + guard + 1] = 0.0
    runner_up = float(masked.max())
    peak_ratio = peak / runner_up if runner_up > 0 else float("inf")

    fraction = 0.0
    if 0 < best < len(window) - 1:
        left, centre, right = magnitude[best - 1], magnitude[best], magnitude[best + 1]
        denominator = left - 2.0 * centre + right
        if denominator != 0:
            fraction = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))

    return best - max_lag + fraction, peak_ratio


def refine_offset(
    video_samples: np.ndarray,
    audio_samples: np.ndarray,
    sample_rate: int,
    offset_seconds: float,
    segment_start: float,
    segment_seconds: float = REFINE_SEGMENT_SECONDS,
    search_seconds: float = REFINE_SEARCH_SECONDS,
) -> tuple[float, float] | None:
    """Measure the exact offset of one segment of the video's audio.

    Offsets use this module's convention: positive means the replacement audio
    must be delayed, i.e. replacement time t plays at video time t + offset.
    `offset_seconds` is the approximate offset; the true one must lie within
    +/- `search_seconds` of it. Returns (offset_seconds, peak_ratio), or None
    if the segment does not fit inside both tracks.
    """
    video_start = int(round(segment_start * sample_rate))
    video_end = min(len(video_samples), video_start + int(round(segment_seconds * sample_rate)))
    margin = int(round(search_seconds * sample_rate))
    audio_start = video_start - int(round(offset_seconds * sample_rate)) - margin
    audio_end = audio_start + (video_end - video_start) + 2 * margin
    if video_start < 0 or audio_start < 0 or audio_end > len(audio_samples):
        return None
    if video_end - video_start < sample_rate:  # under a second: not reliable
        return None

    reference = video_samples[video_start:video_end]
    candidate = audio_samples[audio_start:audio_end]
    lag, peak_ratio = gcc_phat(reference, candidate, max_lag=2 * margin)
    # candidate[t + lag] ~= reference[t]; with zero error lag == margin.
    correction = (lag - margin) / sample_rate
    return offset_seconds - correction, peak_ratio


def _overlap_seconds(video_seconds: float, audio_seconds: float, offset_seconds: float) -> tuple[float, float]:
    """Video-time span where both tracks have audio after shifting."""
    start = max(0.0, offset_seconds)
    end = min(video_seconds, audio_seconds + offset_seconds)
    return start, end


def fit_offset_line(
    times: np.ndarray, offsets: np.ndarray, tolerance: float = REFINE_INLIER_TOLERANCE
) -> tuple[float, float, np.ndarray] | None:
    """Robustly fit offset = intercept + slope * time.

    Theil-Sen (median of pairwise slopes) tolerates a large share of bad
    measurements; the final line is a least-squares fit of the inliers.
    Returns (intercept, slope, inlier_mask) or None without a consensus.
    """
    count = len(times)
    if count == 0:
        return None
    if count == 1:
        return float(offsets[0]), 0.0, np.ones(1, dtype=bool)

    first, second = np.triu_indices(count, k=1)
    time_gaps = times[second] - times[first]
    usable = time_gaps > 0
    slope = float(np.median((offsets[second] - offsets[first])[usable] / time_gaps[usable])) if usable.any() else 0.0
    intercept = float(np.median(offsets - slope * times))

    inliers = np.abs(offsets - (intercept + slope * times)) <= tolerance
    needed = 2 if count <= 3 else max(3, int(np.ceil(0.4 * count)))
    if inliers.sum() < needed:
        return None
    if inliers.sum() >= 3 and np.ptp(times[inliers]) > 0:
        slope, intercept = (float(value) for value in np.polyfit(times[inliers], offsets[inliers], 1))
    else:
        intercept = float(np.median(offsets[inliers] - slope * times[inliers]))
    return intercept, slope, inliers


@dataclass(frozen=True)
class OffsetEstimate:
    offset_seconds: float
    confidence: float
    refined: bool
    drift_seconds: float | None


def resample_by_factor(samples: np.ndarray, factor: float) -> np.ndarray:
    """Band-limited time warp: result[n] ~= samples[n * factor].

    Used only on the analysis copy of the replacement audio to cancel clock
    drift before the fine measurement; the exported audio is never resampled.
    """
    new_length = max(1, int(round(len(samples) / factor)))
    spectrum = np.fft.rfft(samples)
    resized = np.zeros(new_length // 2 + 1, dtype=spectrum.dtype)
    keep = min(len(spectrum), len(resized))
    resized[:keep] = spectrum[:keep]
    return np.fft.irfft(resized, new_length) * (new_length / len(samples))


def _local_envelope_offset(
    video_env: np.ndarray,
    audio_env: np.ndarray,
    envelope_hz: int,
    approximate_offset: float,
    start: float,
    length: float,
    search: float = 1.0,
) -> float | None:
    """Envelope-resolution offset of one stretch of video, with sub-frame interpolation."""
    first = int(start * envelope_hz)
    last = min(len(video_env), first + int(length * envelope_hz))
    reach = int(search * envelope_hz)
    centre = int(round(approximate_offset * envelope_hz))
    if first < 0 or last - first < 2 * envelope_hz:
        return None
    reference = video_env[first:last]
    scores = np.full(2 * reach + 1, -np.inf)
    for index, shift in enumerate(range(centre - reach, centre + reach + 1)):
        audio_first = first - shift
        if audio_first < 0 or audio_first + len(reference) > len(audio_env):
            continue
        candidate = audio_env[audio_first : audio_first + len(reference)]
        scores[index] = float(np.dot(reference - reference.mean(), candidate - candidate.mean()))
    best = int(np.argmax(scores))
    if not np.isfinite(scores[best]):
        return None
    fraction = 0.0
    if 0 < best < len(scores) - 1 and np.isfinite(scores[best - 1]) and np.isfinite(scores[best + 1]):
        left, centre_score, right = scores[best - 1], scores[best], scores[best + 1]
        denominator = left - 2.0 * centre_score + right
        if denominator != 0:
            fraction = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
    return (centre - reach + best + fraction) / envelope_hz


def _measure_segments(
    video_samples: np.ndarray,
    audio_samples: np.ndarray,
    sample_rate: int,
    approximate_offset: float,
    overlap_start: float,
    overlap_end: float,
) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Fine-measure segments across the overlap and fit a line through them.

    Returns (intercept, slope, inlier_times, inlier_offsets) or None.
    """
    edge = REFINE_SEARCH_SECONDS + 0.05
    first_start = overlap_start + edge
    last_start = overlap_end - edge - REFINE_SEGMENT_SECONDS
    if last_start < first_start:
        # Short overlap: one segment covering what there is.
        segment_seconds = overlap_end - overlap_start - 2 * edge
        starts = np.array([first_start]) if segment_seconds >= 1.0 else np.array([])
    else:
        segment_seconds = REFINE_SEGMENT_SECONDS
        count = int(min(REFINE_MAX_SEGMENTS, (last_start - first_start) // REFINE_SEGMENT_SECONDS + 1))
        starts = np.linspace(first_start, last_start, max(count, 1))

    min_peak_ratio = REFINE_MIN_PEAK_RATIO if len(starts) > 2 else REFINE_MIN_PEAK_RATIO_FEW_SEGMENTS
    times: list[float] = []
    offsets: list[float] = []
    for start in starts:
        measured = refine_offset(
            video_samples, audio_samples, sample_rate, approximate_offset, float(start), segment_seconds
        )
        if measured is not None and measured[1] >= min_peak_ratio:
            times.append(float(start) + segment_seconds / 2)
            offsets.append(measured[0])

    time_array, offset_array = np.array(times), np.array(offsets)
    fit = fit_offset_line(time_array, offset_array)
    if fit is None:
        return None
    intercept, slope, inliers = fit
    return intercept, slope, time_array[inliers], offset_array[inliers]


def estimate_offset(
    video_samples: np.ndarray,
    audio_samples: np.ndarray,
    sample_rate: int,
    envelope_hz: int = 40,
) -> OffsetEstimate:
    """Estimate how far to shift the replacement audio to match the video.

    1. Coarse: cross-correlate loudness envelopes over the whole files. This
       is robust and searches every possible offset, but is quantised to one
       envelope frame.
    2. Fine: GCC-PHAT on the waveform of short segments across the overlap,
       and a robust line through the results. Its value where the replacement
       audio starts is the offset; its slope gives the drift.
    3. If that fails or finds noticeable drift, the drift is estimated (from
       step 2 or from the envelopes), cancelled by time-warping the analysis
       copy of the replacement audio, and step 2 is repeated. Clock drift
       smears the waveform comparison, so this matters most for long takes
       recorded on separate devices in reverberant rooms.
    """
    video_env = normalize(build_envelope(video_samples, sample_rate, envelope_hz))
    audio_env = normalize(build_envelope(audio_samples, sample_rate, envelope_hz))
    if len(video_env) == 0 or len(audio_env) == 0:
        raise AlignmentError("One of the selected files does not contain usable audio.")

    if len(video_env) >= len(audio_env):
        best_lag, confidence = correlate(video_env, audio_env)
        coarse = best_lag / envelope_hz
    else:
        best_lag, confidence = correlate(audio_env, video_env)
        coarse = -best_lag / envelope_hz

    video_seconds = len(video_samples) / sample_rate
    audio_seconds = len(audio_samples) / sample_rate
    overlap_start, overlap_end = _overlap_seconds(video_seconds, audio_seconds, coarse)
    overlap = overlap_end - overlap_start

    def result(offset: float, refined: bool, drift: float | None) -> OffsetEstimate:
        return OffsetEstimate(offset_seconds=offset, confidence=confidence, refined=refined, drift_seconds=drift)

    def spans_enough(times: np.ndarray) -> bool:
        # Drift is only meaningful with several agreeing segments spread apart.
        return len(times) >= 3 and np.ptp(times) >= 2 * REFINE_SEGMENT_SECONDS

    def drift_from(times: np.ndarray, slope: float) -> float | None:
        return slope * overlap if spans_enough(times) else None

    # Pass 1: straight fine measurement around the coarse estimate.
    first_pass = _measure_segments(video_samples, audio_samples, sample_rate, coarse, overlap_start, overlap_end)
    if first_pass is not None:
        intercept, slope, times, _ = first_pass
        smear = abs(slope) * REFINE_SEGMENT_SECONDS
        if smear < 0.0005 or drift_from(times, slope) is None:
            return result(intercept + slope * overlap_start, True, drift_from(times, slope))

    # Estimate the drift rate: from pass 1 if it worked, else from envelopes
    # of the first and last stretch of the overlap.
    window = min(60.0, overlap / 3)
    start_offset = _local_envelope_offset(video_env, audio_env, envelope_hz, coarse, overlap_start, window)
    if first_pass is not None:
        intercept, slope, _, _ = first_pass
        start_offset = intercept + slope * overlap_start
    elif start_offset is not None and window >= 2 * REFINE_SEGMENT_SECONDS:
        end_offset = _local_envelope_offset(
            video_env, audio_env, envelope_hz, coarse, overlap_end - window, window
        )
        slope = 0.0 if end_offset is None else (end_offset - start_offset) / (overlap - window)
    else:
        return result(coarse if start_offset is None else start_offset, False, None)

    # Pass 2: warp the replacement audio onto the video's clock and remeasure.
    # Replacement time tau maps to video time t = tau / rate + c, rate = 1 - slope.
    rate = 1.0 - slope
    start_tau = overlap_start - start_offset
    warped_offset = overlap_start - start_tau / rate
    warped = resample_by_factor(audio_samples, rate)
    warped_end = min(video_seconds, len(warped) / sample_rate + warped_offset)
    second_pass = _measure_segments(
        video_samples, warped, sample_rate, warped_offset, max(0.0, warped_offset), warped_end
    )
    if second_pass is None:
        if first_pass is not None:
            intercept, slope, times, _ = first_pass
            return result(intercept + slope * overlap_start, True, drift_from(times, slope))
        return result(start_offset, False, slope * overlap if slope else None)

    w_intercept, w_slope, w_times, _ = second_pass

    def original_offset(t: float) -> float:
        # Offset that aligns video time t, converted back from the warped clock.
        return t - rate * (t - (w_intercept + w_slope * t))

    offset = original_offset(overlap_start)
    drift = original_offset(overlap_end) - offset if spans_enough(w_times) else None
    return result(offset, True, drift)


# ---- export settings -------------------------------------------------------


def _parse_custom_resolution(custom_value: str) -> str:
    value = custom_value.strip().lower().replace(" ", "")
    if "x" not in value:
        raise AlignmentError("Custom resolution must look like 1920x1080.")
    width_text, height_text = value.split("x", 1)
    if not width_text.isdigit() or not height_text.isdigit():
        raise AlignmentError("Custom resolution must contain whole-number width and height values.")
    width = int(width_text)
    height = int(height_text)
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise AlignmentError("Custom resolution dimensions must be positive even numbers.")
    return _scale_filter(width, height)


def _parse_custom_integer(custom_value: str, label: str) -> int:
    value = custom_value.strip()
    if not value.isdigit() or int(value) <= 0:
        raise AlignmentError(f"Custom {label} must be a positive whole number.")
    return int(value)


def _parse_custom_bitrate(custom_value: str) -> str:
    value = custom_value.strip()
    match = re.fullmatch(r"([0-9]+)([kKmM]?)", value)
    if match is None or int(match.group(1)) <= 0:
        raise AlignmentError("Custom bitrate must be a positive number such as 192k or 8M.")
    unit = match.group(2).upper() or "K"
    return f"{match.group(1)}{unit}"


def _build_video_encoding_args(
    resolution_choice: str,
    resolution_custom: str,
    bitrate_choice: str,
    bitrate_custom: str,
    fps_choice: str,
    fps_custom: str,
) -> list[str]:
    arguments: list[str] = []

    resolution_filter: str | None = None
    if resolution_choice != "Original":
        resolution_filter = (
            _parse_custom_resolution(resolution_custom)
            if resolution_choice == "Custom"
            else VIDEO_RESOLUTION_PRESETS.get(resolution_choice)
        )
        if resolution_filter is None:
            raise AlignmentError(f"Unsupported video resolution: {resolution_choice}")

    target_bitrate: str | None = None
    if bitrate_choice != "Original":
        target_bitrate = (
            _parse_custom_bitrate(bitrate_custom)
            if bitrate_choice == "Custom"
            else _parse_custom_bitrate(bitrate_choice)
        )

    target_fps: str | None = None
    if fps_choice != "Original":
        target_fps = (
            str(_parse_custom_integer(fps_custom, "frame rate"))
            if fps_choice == "Custom"
            else str(_parse_custom_integer(fps_choice, "frame rate"))
        )

    if resolution_filter or target_bitrate or target_fps:
        if resolution_filter:
            arguments.extend(["-vf", resolution_filter])
        if target_fps:
            arguments.extend(["-r", target_fps])
        arguments.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if target_bitrate:
            arguments.extend(["-b:v", target_bitrate])
    else:
        arguments.extend(["-c:v", "copy"])

    return arguments


def _build_audio_encoding_args(
    codec_choice: str,
    quality_choice: str,
    quality_custom: str,
    sample_rate_choice: str,
    sample_rate_custom: str,
) -> list[str]:
    arguments: list[str] = []

    # "Original" keeps the replacement audio's own sample rate (no resampling).
    if sample_rate_choice != "Original":
        sample_rate = (
            _parse_custom_integer(sample_rate_custom, "sample rate")
            if sample_rate_choice == "Custom"
            else _parse_custom_integer(sample_rate_choice, "sample rate")
        )
        if codec_choice.lower() == "mp3" and sample_rate > 48000:
            raise AlignmentError("MP3 sample rate cannot exceed 48000 Hz.")
        arguments.extend(["-ar", str(sample_rate)])

    codec_name = codec_choice.lower()
    if codec_name in {"aac", "mp3"}:
        bitrate = _parse_custom_bitrate(quality_custom) if quality_choice == "Custom" else _parse_custom_bitrate(quality_choice)
        if codec_name == "aac":
            arguments.extend(["-c:a", "aac", "-b:a", bitrate])
        else:
            arguments.extend(["-c:a", "libmp3lame", "-b:a", bitrate])
        return arguments

    if codec_name == "flac":
        bit_depth = quality_custom.strip() if quality_choice == "Custom" else quality_choice
        depth_value = bit_depth.replace("-bit", "").strip()
        if depth_value not in {"16", "24"}:
            raise AlignmentError("FLAC bit depth must be 16 or 24 bit.")
        sample_fmt = {"16": "s16", "24": "s32"}[depth_value]
        arguments.extend(["-c:a", "flac", "-sample_fmt", sample_fmt])
        return arguments

    if codec_name == "wav":
        bit_depth = quality_custom.strip() if quality_choice == "Custom" else quality_choice
        depth_value = bit_depth.replace("-bit", "").strip()
        if depth_value not in {"16", "24", "32"}:
            raise AlignmentError("WAV bit depth must be 16, 24, or 32 bit.")
        sample_fmt = {"16": "pcm_s16le", "24": "pcm_s24le", "32": "pcm_s32le"}[depth_value]
        arguments.extend(["-c:a", sample_fmt])
        return arguments

    raise AlignmentError(f"Unsupported audio codec: {codec_choice}")


def _build_audio_offset_filter(offset_seconds: float) -> str:
    if offset_seconds > 0:
        # Fractional milliseconds keep the delay sample-accurate.
        delay_ms = offset_seconds * 1000
        return f"adelay=delays={delay_ms:.3f}:all=1"
    if offset_seconds < 0:
        trim_seconds = abs(offset_seconds)
        return f"atrim=start={trim_seconds:.6f},asetpts=PTS-STARTPTS"
    return "anull"


def _build_mux_command(
    video_path: Path,
    aligned_audio_path: Path,
    output_path: Path,
    video_duration: float,
    video_resolution: str,
    video_resolution_custom: str,
    video_bitrate: str,
    video_bitrate_custom: str,
    video_fps: str,
    video_fps_custom: str,
    audio_codec: str,
    audio_quality: str,
    audio_quality_custom: str,
    audio_sample_rate: str,
    audio_sample_rate_custom: str,
) -> list[str]:
    arguments = [
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(aligned_audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "0",
        "-map_chapters",
        "0",
    ]
    arguments.extend(
        _build_video_encoding_args(
            video_resolution,
            video_resolution_custom,
            video_bitrate,
            video_bitrate_custom,
            video_fps,
            video_fps_custom,
        )
    )
    arguments.extend(
        _build_audio_encoding_args(
            audio_codec,
            audio_quality,
            audio_quality_custom,
            audio_sample_rate,
            audio_sample_rate_custom,
        )
    )
    padding_duration = video_duration + 1
    arguments.extend(
        [
            "-af",
            f"apad=whole_dur={padding_duration:.3f}",
            "-shortest",
            str(output_path),
        ]
    )
    return arguments


def _probe_video_duration(video_path: Path) -> float:
    completed = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(video_path),
            "-t",
            "0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
        completed.stderr,
    )
    if completed.returncode != 0 or match is None:
        raise AlignmentError(f"Could not determine the video duration: {video_path}")

    hours, minutes, seconds = match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if duration <= 0:
        raise AlignmentError(f"The video has an invalid duration: {video_path}")
    return duration


def _validate_paths(video_path: Path, audio_path: Path, output_path: Path) -> None:
    if not video_path.is_file():
        raise AlignmentError(f"Video file not found: {video_path}")
    if not audio_path.is_file():
        raise AlignmentError(f"Audio file not found: {audio_path}")

    output_resolved = output_path.resolve()
    for source_path, label in ((video_path, "video"), (audio_path, "audio")):
        if os.path.normcase(str(output_resolved)) == os.path.normcase(str(source_path.resolve())):
            raise AlignmentError(f"The output file cannot overwrite the selected {label} file.")
        if output_path.exists() and os.path.samefile(output_path, source_path):
            raise AlignmentError(f"The output file cannot overwrite the selected {label} file.")

    if not output_path.parent.is_dir():
        raise AlignmentError(f"Output directory does not exist: {output_path.parent}")


def _create_aligned_audio(audio_path: Path, aligned_audio_path: Path, offset_seconds: float) -> None:
    _run_ffmpeg(
        [
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-af",
            _build_audio_offset_filter(offset_seconds),
            "-c:a",
            "pcm_f32le",
            str(aligned_audio_path),
        ]
    )


# ---- the whole job ---------------------------------------------------------


def validate_export_settings(
    output_path: str | Path,
    *,
    audio_codec: str = "aac",
    audio_quality: str = "256k",
    audio_quality_custom: str = "",
    audio_sample_rate: str = "Original",
    audio_sample_rate_custom: str = "",
    video_resolution: str = "Original",
    video_resolution_custom: str = "",
    video_bitrate: str = "Original",
    video_bitrate_custom: str = "",
    video_fps: str = "Original",
    video_fps_custom: str = "",
) -> None:
    """Raise AlignmentError for export settings that cannot work, before any slow work starts."""
    validate_output_audio_codec(output_path, audio_codec)
    _build_audio_encoding_args(audio_codec, audio_quality, audio_quality_custom, audio_sample_rate, audio_sample_rate_custom)
    _build_video_encoding_args(
        video_resolution, video_resolution_custom, video_bitrate, video_bitrate_custom, video_fps, video_fps_custom
    )


def analyze(
    video_path: str | Path,
    audio_path: str | Path,
    *,
    sample_rate: int = 8000,
    envelope_hz: int = 40,
    confidence_threshold: float = 0.28,
) -> OffsetEstimate:
    """Work out how to shift `audio_path` so it lines up with the video's audio.

    Raises MatchNotFoundError if the replacement does not match the video's
    soundtrack closely enough to align with confidence.
    """
    video_path = Path(video_path)
    audio_path = Path(audio_path)
    if not video_path.is_file():
        raise AlignmentError(f"Video file not found: {video_path}")
    if not audio_path.is_file():
        raise AlignmentError(f"Audio file not found: {audio_path}")
    if sample_rate <= 0 or envelope_hz <= 0 or sample_rate % envelope_hz != 0:
        raise AlignmentError(
            "Alignment sample rate and envelope rate must be positive, with the sample rate divisible by the envelope rate."
        )
    if not 0 <= confidence_threshold <= 1:
        raise AlignmentError("Confidence threshold must be between 0 and 1.")

    with tempfile.TemporaryDirectory(prefix="avalign-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        video_wav = temp_dir_path / "video.wav"
        audio_wav = temp_dir_path / "audio.wav"

        try:
            extract_audio_to_wav(video_path, video_wav, sample_rate)
        except AlignmentError as error:
            if "does not contain any stream" in str(error) or "matches no streams" in str(error):
                raise AlignmentError(
                    "The video has no audio track, so there is nothing to align the replacement against."
                ) from error
            raise
        extract_audio_to_wav(audio_path, audio_wav, sample_rate)

        video_rate, video_samples = read_wav_mono(video_wav)
        audio_rate, audio_samples = read_wav_mono(audio_wav)

    if video_rate != audio_rate:
        raise AlignmentError("The extracted audio tracks do not share a sample rate.")
    if len(video_samples) == 0 or len(audio_samples) == 0:
        raise AlignmentError("One of the selected files does not contain usable audio.")

    estimate = estimate_offset(video_samples, audio_samples, video_rate, envelope_hz)

    # The envelope correlation alone can score unrelated short clips above
    # the threshold by chance. Unrelated audio never produces a consistent
    # waveform match, so without one a much stronger envelope match is needed.
    unrefined_threshold = max(confidence_threshold, UNREFINED_CONFIDENCE_THRESHOLD)
    if estimate.confidence < confidence_threshold or (
        not estimate.refined and estimate.confidence < unrefined_threshold
    ):
        raise MatchNotFoundError("This audio does not appear to match the selected video's soundtrack.")
    return estimate


def align_audio_to_video(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    *,
    audio_codec: str = "aac",
    audio_quality: str = "256k",
    audio_quality_custom: str = "",
    audio_sample_rate: str = "Original",
    audio_sample_rate_custom: str = "",
    video_resolution: str = "Original",
    video_resolution_custom: str = "",
    video_bitrate: str = "Original",
    video_bitrate_custom: str = "",
    video_fps: str = "Original",
    video_fps_custom: str = "",
    sample_rate: int = 8000,
    envelope_hz: int = 40,
    confidence_threshold: float = 0.28,
    estimate: OffsetEstimate | None = None,
    save_aligned_audio: str | Path | None = None,
) -> AlignmentResult:
    """Replace the video's audio with `audio_path`, shifted to line up.

    Pass `estimate` (from analyze()) to skip the analysis. Pass
    `save_aligned_audio` to keep a copy of the shifted audio as a WAV file.
    """
    video_path = Path(video_path)
    audio_path = Path(audio_path)
    output_path = Path(output_path)
    _validate_paths(video_path, audio_path, output_path)
    validate_export_settings(
        output_path,
        audio_codec=audio_codec,
        audio_quality=audio_quality,
        audio_quality_custom=audio_quality_custom,
        audio_sample_rate=audio_sample_rate,
        audio_sample_rate_custom=audio_sample_rate_custom,
        video_resolution=video_resolution,
        video_resolution_custom=video_resolution_custom,
        video_bitrate=video_bitrate,
        video_bitrate_custom=video_bitrate_custom,
        video_fps=video_fps,
        video_fps_custom=video_fps_custom,
    )
    video_duration = _probe_video_duration(video_path)
    if estimate is None:
        estimate = analyze(
            video_path,
            audio_path,
            sample_rate=sample_rate,
            envelope_hz=envelope_hz,
            confidence_threshold=confidence_threshold,
        )
    offset_seconds = estimate.offset_seconds
    confidence = estimate.confidence

    with tempfile.TemporaryDirectory(prefix="avalign-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        aligned_audio_path = temp_dir_path / "aligned.wav"
        _create_aligned_audio(audio_path, aligned_audio_path, offset_seconds)
        if save_aligned_audio is not None:
            shutil.copyfile(aligned_audio_path, save_aligned_audio)

        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.stem}.",
            suffix=f".tmp{output_path.suffix}",
            dir=output_path.parent,
            delete=False,
        ) as temporary_output:
            temporary_output_path = Path(temporary_output.name)

        try:
            mux_arguments = _build_mux_command(
                video_path,
                aligned_audio_path,
                temporary_output_path,
                video_duration,
                video_resolution,
                video_resolution_custom,
                video_bitrate,
                video_bitrate_custom,
                video_fps,
                video_fps_custom,
                audio_codec,
                audio_quality,
                audio_quality_custom,
                audio_sample_rate,
                audio_sample_rate_custom,
            )
            _run_ffmpeg(mux_arguments)
            # NamedTemporaryFile creates files readable only by their owner;
            # give the export normal permissions before moving it into place.
            _apply_default_permissions(temporary_output_path)
            temporary_output_path.replace(output_path)
        finally:
            temporary_output_path.unlink(missing_ok=True)

    return AlignmentResult(
        output_path=output_path,
        offset_seconds=offset_seconds,
        confidence=confidence,
        refined=estimate.refined,
        drift_seconds=estimate.drift_seconds,
    )


def _apply_default_permissions(path: Path) -> None:
    if os.name != "posix":
        return
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(path, 0o666 & ~umask)


def default_output_path(video_path: str | Path) -> Path:
    video_path = Path(video_path)
    return video_path.with_name(f"{video_path.stem}_aligned{video_path.suffix}")


# ---- command line ----------------------------------------------------------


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


def run_cli(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="avalign.py",
        epilog="Run with no arguments to open the window instead.",
        description=(
            "avalign (audio video align): replace a video's soundtrack with a separate recording of the same "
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
    args = parser.parse_args(list(argv))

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


# ---- desktop window --------------------------------------------------------
# tkinter is imported when the window opens, so the command line also works on
# Python builds that ship without it (common on Linux).

tk = ttk = filedialog = messagebox = None


def _import_tkinter() -> None:
    global tk, ttk, filedialog, messagebox
    import tkinter
    from tkinter import filedialog as _filedialog, messagebox as _messagebox, ttk as _ttk

    tk, ttk, filedialog, messagebox = tkinter, _ttk, _filedialog, _messagebox


class AvalignApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("avalign")

        self.message_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.processing = False

        self.video_path = tk.StringVar()
        self.audio_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.audio_codec = tk.StringVar(value="aac")
        self.audio_quality = tk.StringVar(value="256k")
        self.audio_quality_custom = tk.StringVar()
        self.audio_sample_rate = tk.StringVar(value="Original")
        self.audio_sample_rate_custom = tk.StringVar()
        self.video_resolution = tk.StringVar(value="Original")
        self.video_resolution_custom = tk.StringVar()
        self.video_bitrate = tk.StringVar(value="Original")
        self.video_bitrate_custom = tk.StringVar()
        self.video_fps = tk.StringVar(value="Original")
        self.video_fps_custom = tk.StringVar()
        self.audio_quality_combo: ttk.Combobox | None = None
        self.audio_sample_rate_combo: ttk.Combobox | None = None

        self._configure_style()
        self._build_ui()
        # Size the window to its content so no row is cut off, whatever fonts
        # the system substitutes.
        self.root.update_idletasks()
        width = max(980, self.root.winfo_reqwidth())
        height = self.root.winfo_reqheight()
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(900, height)
        self.root.after(100, self._drain_queue)

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Root.TFrame", background="#1a1a1a")
        style.configure("Card.TFrame", background="#242424")
        style.configure("Title.TLabel", background="#1a1a1a", foreground="#f5f5f5", font=("Segoe UI Semibold", 22))
        style.configure("Subtitle.TLabel", background="#1a1a1a", foreground="#b4b4b4", font=("Segoe UI", 10))
        style.configure("Section.TLabel", background="#242424", foreground="#f5f5f5", font=("Segoe UI Semibold", 10))
        style.configure("Body.TLabel", background="#242424", foreground="#d0d0d0", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(14, 8))
        style.configure("Accent.TButton", background="#d4a017", foreground="#111111")
        style.map("Accent.TButton", background=[("active", "#e2b93b")])
        style.configure("TEntry", padding=(8, 8))
        style.map("TEntry", fieldbackground=[("disabled", "#3a3a3a")], foreground=[("disabled", "#8a8a8a")])
        style.configure("TCombobox", padding=(6, 4))
        style.configure("TSpinbox", padding=(8, 6))

        self.root.configure(background="#1a1a1a")

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=24, style="Root.TFrame")
        outer.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)

        header = ttk.Frame(outer, style="Root.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 18))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="avalign", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="Align a separate audio file to the selected video, then export with the encoding settings you choose.",
            style="Subtitle.TLabel",
            wraplength=760,
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))

        card = ttk.Frame(outer, padding=18, style="Card.TFrame")
        card.grid(row=1, column=0, sticky="nsew")
        card.columnconfigure(1, weight=1)
        card.columnconfigure(2, weight=0)

        self._add_file_row(card, 0, "Video file", self.video_path, self._choose_video)
        self._add_file_row(card, 1, "Audio file", self.audio_path, self._choose_audio)
        self._add_file_row(card, 2, "Output file", self.output_path, self._choose_output)

        audio_card = ttk.Frame(outer, padding=18, style="Card.TFrame")
        audio_card.grid(row=2, column=0, sticky="ew", pady=(18, 0))
        audio_card.columnconfigure(1, weight=1)
        audio_card.columnconfigure(3, weight=1)
        audio_card.columnconfigure(5, weight=1)
        ttk.Label(audio_card, text="Audio Settings", style="Section.TLabel").grid(row=0, column=0, sticky="w", columnspan=6)
        self._add_combobox_row(audio_card, 1, "Codec", self.audio_codec, ("aac", "mp3", "flac", "wav"), self._update_audio_quality_presets)
        self.audio_quality_combo = self._add_dual_field_row(audio_card, 2, "Quality", self.audio_quality, self.audio_quality_custom)
        self.audio_sample_rate_combo = self._add_dual_field_row(
            audio_card,
            3,
            "Sample rate",
            self.audio_sample_rate,
            self.audio_sample_rate_custom,
        )

        video_card = ttk.Frame(outer, padding=18, style="Card.TFrame")
        video_card.grid(row=3, column=0, sticky="ew", pady=(18, 0))
        video_card.columnconfigure(1, weight=1)
        video_card.columnconfigure(3, weight=1)
        video_card.columnconfigure(5, weight=1)
        ttk.Label(video_card, text="Video Settings", style="Section.TLabel").grid(row=0, column=0, sticky="w", columnspan=6)
        self._add_combobox_row(video_card, 1, "Resolution", self.video_resolution, tuple(VIDEO_RESOLUTION_PRESETS.keys()), None)
        self._add_dual_field_row(video_card, 2, "Bitrate", self.video_bitrate, self.video_bitrate_custom)
        self._add_dual_field_row(video_card, 3, "FPS", self.video_fps, self.video_fps_custom)

        actions = ttk.Frame(outer, style="Root.TFrame")
        actions.grid(row=4, column=0, sticky="ew", pady=(18, 0))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=0)

        self.status_label = ttk.Label(actions, text="Choose both files to begin. Audio will be aligned to the selected video.", style="Subtitle.TLabel")
        self.status_label.grid(row=0, column=0, sticky="w")

        self.process_button = ttk.Button(actions, text="Align Audio To Video", style="Accent.TButton", command=self._process)
        self.process_button.grid(row=0, column=1, sticky="e")

    def _add_file_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        command: Callable[[], None],
    ) -> None:
        ttk.Label(parent, text=label, style="Section.TLabel").grid(row=row, column=0, sticky="w", pady=(0, 8))
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", padx=(12, 12), pady=(0, 8))
        ttk.Button(parent, text="Browse", command=command).grid(row=row, column=2, sticky="e", pady=(0, 8))

    def _add_combobox_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        values: tuple[str, ...],
        callback: Callable[[], None] | None,
    ) -> None:
        ttk.Label(parent, text=label, style="Body.TLabel").grid(row=row, column=0, sticky="w", pady=(0, 8))
        control = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=18)
        control.grid(row=row, column=1, sticky="ew", padx=(12, 12), pady=(0, 8))
        if callback is not None:
            control.bind(
                "<<ComboboxSelected>>",
                lambda event: callback() if event.widget is control else None,
            )

    def _add_dual_field_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        choice_variable: tk.StringVar,
        custom_variable: tk.StringVar,
    ) -> ttk.Combobox:
        ttk.Label(parent, text=label, style="Body.TLabel").grid(row=row, column=0, sticky="w", pady=(0, 8))
        values = self._values_for_field(label)
        control = ttk.Combobox(parent, textvariable=choice_variable, values=values, state="readonly", width=18)
        control.grid(row=row, column=1, sticky="ew", padx=(12, 12), pady=(0, 8))
        custom_entry = ttk.Entry(parent, textvariable=custom_variable)
        custom_entry.grid(row=row, column=2, sticky="ew", pady=(0, 8))

        # The custom value is only used when "Custom" is selected.
        def sync_custom_state(*_: object) -> None:
            custom_entry.configure(state="normal" if choice_variable.get() == "Custom" else "disabled")

        choice_variable.trace_add("write", sync_custom_state)
        sync_custom_state()
        parent.columnconfigure(2, weight=1)
        return control

    def _values_for_field(self, label: str) -> tuple[str, ...]:
        if label == "Quality":
            if self.audio_codec.get() in {"aac", "mp3"}:
                return AAC_MP3_BITRATE_PRESETS + ("Custom",)
            bit_depths = FLAC_BIT_DEPTH_PRESETS if self.audio_codec.get() == "flac" else PCM_BIT_DEPTH_PRESETS
            return bit_depths + ("Custom",)
        if label == "Sample rate":
            sample_rates = (
                MP3_SAMPLE_RATE_PRESETS
                if self.audio_codec.get() == "mp3"
                else AUDIO_SAMPLE_RATE_PRESETS
            )
            return sample_rates + ("Custom",)
        if label == "Bitrate":
            return VIDEO_BITRATE_PRESETS + ("Custom",)
        if label == "FPS":
            return VIDEO_FPS_PRESETS + ("Custom",)
        return ("Custom",)

    def _update_audio_quality_presets(self) -> None:
        current_codec = self.audio_codec.get()
        if current_codec in {"aac", "mp3"}:
            values = AAC_MP3_BITRATE_PRESETS + ("Custom",)
            default_value = AAC_MP3_BITRATE_PRESETS[1]
        else:
            bit_depths = FLAC_BIT_DEPTH_PRESETS if current_codec == "flac" else PCM_BIT_DEPTH_PRESETS
            values = bit_depths + ("Custom",)
            default_value = PCM_BIT_DEPTH_PRESETS[1]
        if self.audio_quality_combo is not None:
            self.audio_quality_combo.configure(values=values)
        if self.audio_quality.get() not in values:
            self.audio_quality.set(default_value)
        sample_rates = (
            MP3_SAMPLE_RATE_PRESETS
            if current_codec == "mp3"
            else AUDIO_SAMPLE_RATE_PRESETS
        )
        sample_rate_values = sample_rates + ("Custom",)
        if self.audio_sample_rate_combo is not None:
            self.audio_sample_rate_combo.configure(values=sample_rate_values)
        if self.audio_sample_rate.get() not in sample_rate_values:
            self.audio_sample_rate.set("Original")

    def _choose_video(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.mkv *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if chosen:
            self.video_path.set(chosen)
            if not self.output_path.get():
                self.output_path.set(str(default_output_path(chosen)))

    def _choose_audio(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Choose an audio file",
            filetypes=[
                ("Audio files", "*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.opus"),
                ("All files", "*.*"),
            ],
        )
        if chosen:
            self.audio_path.set(chosen)

    def _choose_output(self) -> None:
        starting = self.output_path.get() or (str(default_output_path(self.video_path.get())) if self.video_path.get() else "aligned_output.mp4")
        chosen = filedialog.asksaveasfilename(
            title="Choose an output file",
            initialfile=Path(starting).name,
            defaultextension=Path(starting).suffix or ".mp4",
            filetypes=[
                ("Video files", "*.mp4 *.mov *.mkv *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if chosen:
            self.output_path.set(chosen)

    def _set_busy(self, busy: bool) -> None:
        self.processing = busy
        state = "disabled" if busy else "normal"
        self.process_button.configure(state=state)

    def _process(self) -> None:
        if self.processing:
            return

        video = self.video_path.get().strip()
        audio = self.audio_path.get().strip()
        output = self.output_path.get().strip()
        if not video or not audio:
            messagebox.showerror("Missing files", "Choose both a video file and an audio file.")
            return
        if not output:
            output = str(default_output_path(video))
            self.output_path.set(output)

        try:
            validate_output_audio_codec(output, self.audio_codec.get())
        except AlignmentError as error:
            messagebox.showerror("Unsupported export combination", str(error))
            return

        self._set_busy(True)
        self.status_label.configure(text="Working. Extracting audio from the video, estimating the offset, and rendering the export...")

        settings = {
            "audio_codec": self.audio_codec.get(),
            "audio_quality": self.audio_quality.get(),
            "audio_quality_custom": self.audio_quality_custom.get(),
            "audio_sample_rate": self.audio_sample_rate.get(),
            "audio_sample_rate_custom": self.audio_sample_rate_custom.get(),
            "video_resolution": self.video_resolution.get(),
            "video_resolution_custom": self.video_resolution_custom.get(),
            "video_bitrate": self.video_bitrate.get(),
            "video_bitrate_custom": self.video_bitrate_custom.get(),
            "video_fps": self.video_fps.get(),
            "video_fps_custom": self.video_fps_custom.get(),
        }
        worker = threading.Thread(
            target=self._run_alignment,
            args=(video, audio, output, settings),
            daemon=True,
        )
        worker.start()

    def _run_alignment(self, video: str, audio: str, output: str, settings: dict[str, str]) -> None:
        try:
            result = align_audio_to_video(video, audio, output, **settings)
        except MatchNotFoundError as error:
            self.message_queue.put(("error", str(error)))
        except AlignmentError as error:
            self.message_queue.put(("error", str(error)))
        except Exception as error:  # noqa: BLE001
            self.message_queue.put(("error", f"Unexpected failure: {error}"))
        else:
            message = (
                f"Completed. Offset: {result.offset_seconds:+.4f}s, "
                f"confidence: {result.confidence:.3f}, saved to {result.output_path}"
            )
            if result.drift_warning:
                message += f"\n\nWarning: {result.drift_warning}"
            self.message_queue.put(("success", message))

    def _drain_queue(self) -> None:
        try:
            while True:
                level, text = self.message_queue.get_nowait()
                if level == "success":
                    self.status_label.configure(text="Done. The aligned video is ready.")
                    self._set_busy(False)
                    messagebox.showinfo("Finished", text)
                else:
                    self.status_label.configure(text="Alignment failed.")
                    self._set_busy(False)
                    messagebox.showerror("Could not align audio", text)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._drain_queue)

    def run(self) -> None:
        self.root.mainloop()


def run_gui() -> int:
    try:
        _import_tkinter()
    except ImportError:
        print(
            "Error: this Python has no tkinter, so the window can't open. Install it "
            "(e.g. 'sudo apt install python3-tk') or use the command line: "
            "python avalign.py VIDEO AUDIO",
            file=sys.stderr,
        )
        return 1
    AvalignApp().run()
    return 0


# ---- entry point -----------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """No arguments opens the window; anything else is the command line."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        return run_gui()
    return run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
