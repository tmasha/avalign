from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import imageio_ffmpeg
import numpy as np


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
AUDIO_SAMPLE_RATE_PRESETS: tuple[str, ...] = ("44100", "48000", "96000")
PCM_BIT_DEPTH_PRESETS: tuple[str, ...] = ("16-bit", "24-bit", "32-bit")
FLAC_BIT_DEPTH_PRESETS: tuple[str, ...] = ("16-bit", "24-bit")
MP3_SAMPLE_RATE_PRESETS: tuple[str, ...] = ("44100", "48000")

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
        delay_ms = int(round(offset_seconds * 1000))
        return f"adelay={delay_ms}:all=1"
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


def align_audio_to_video(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    *,
    audio_codec: str = "aac",
    audio_quality: str = "256k",
    audio_quality_custom: str = "",
    audio_sample_rate: str = "48000",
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
) -> AlignmentResult:
    video_path = Path(video_path)
    audio_path = Path(audio_path)
    output_path = Path(output_path)
    _validate_paths(video_path, audio_path, output_path)
    validate_output_audio_codec(output_path, audio_codec)
    if sample_rate <= 0 or envelope_hz <= 0 or sample_rate % envelope_hz != 0:
        raise AlignmentError(
            "Alignment sample rate and envelope rate must be positive, with the sample rate divisible by the envelope rate."
        )
    if not 0 <= confidence_threshold <= 1:
        raise AlignmentError("Confidence threshold must be between 0 and 1.")
    video_duration = _probe_video_duration(video_path)

    with tempfile.TemporaryDirectory(prefix="video-audio-fixer-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        video_wav = temp_dir_path / "video.wav"
        audio_wav = temp_dir_path / "audio.wav"

        extract_audio_to_wav(video_path, video_wav, sample_rate)
        extract_audio_to_wav(audio_path, audio_wav, sample_rate)

        video_rate, video_samples = read_wav_mono(video_wav)
        audio_rate, audio_samples = read_wav_mono(audio_wav)
        if video_rate != audio_rate:
            raise AlignmentError("The extracted audio tracks do not share a sample rate.")
        if len(video_samples) == 0 or len(audio_samples) == 0:
            raise AlignmentError("One of the selected files does not contain usable audio.")

        video_env = normalize(build_envelope(video_samples, video_rate, envelope_hz))
        audio_env = normalize(build_envelope(audio_samples, audio_rate, envelope_hz))

        if len(video_env) == 0 or len(audio_env) == 0:
            raise AlignmentError("One of the selected files does not contain usable audio.")

        if len(video_env) >= len(audio_env):
            best_lag, confidence = correlate(video_env, audio_env)
            offset_seconds = best_lag / envelope_hz
        else:
            best_lag, confidence = correlate(audio_env, video_env)
            offset_seconds = -best_lag / envelope_hz

        if confidence < confidence_threshold:
            raise MatchNotFoundError(
                "This audio does not appear to match the selected video's soundtrack."
            )

        aligned_audio_path = temp_dir_path / "aligned.wav"
        _create_aligned_audio(audio_path, aligned_audio_path, offset_seconds)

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
            temporary_output_path.replace(output_path)
        finally:
            temporary_output_path.unlink(missing_ok=True)

    return AlignmentResult(
        output_path=output_path,
        offset_seconds=offset_seconds,
        confidence=confidence,
    )


def default_output_path(video_path: str | Path) -> Path:
    video_path = Path(video_path)
    return video_path.with_name(f"{video_path.stem}_aligned{video_path.suffix}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="video-audio-syncer",
        description=(
            "Replace a video's soundtrack with a matching audio recording, "
            "automatically aligned against the video's existing audio."
        ),
    )
    parser.add_argument("video", type=Path, help="video containing the reference soundtrack")
    parser.add_argument("audio", type=Path, help="replacement audio recording")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output video path (default: <video>_aligned<extension>)",
    )
    args = parser.parse_args(argv)
    output_path = args.output or default_output_path(args.video)

    try:
        result = align_audio_to_video(args.video, args.audio, output_path)
    except (AlignmentError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(
        f"Created {result.output_path} "
        f"(audio offset {result.offset_seconds:+.3f}s, confidence {result.confidence:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
