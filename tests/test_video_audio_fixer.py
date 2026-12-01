from __future__ import annotations

import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from video_audio_fixer import (
    AlignmentError,
    _build_audio_encoding_args,
    _build_audio_offset_filter,
    _build_video_encoding_args,
    _parse_custom_resolution,
    align_audio_to_video,
)


class AudioOffsetFilterTests(unittest.TestCase):
    def test_positive_offset_adds_leading_silence(self) -> None:
        self.assertEqual(_build_audio_offset_filter(1.25), "adelay=1250:all=1")

    def test_negative_offset_trims_audio_and_resets_timestamps(self) -> None:
        self.assertEqual(
            _build_audio_offset_filter(-0.5),
            "atrim=start=0.500000,asetpts=PTS-STARTPTS",
        )

    def test_zero_offset_leaves_audio_unchanged(self) -> None:
        self.assertEqual(_build_audio_offset_filter(0), "anull")

    def test_original_video_encoding_is_stream_copy(self) -> None:
        self.assertEqual(
            _build_video_encoding_args("Original", "", "Original", "", "Original", ""),
            ["-c:v", "copy"],
        )

    def test_custom_resolution_preserves_aspect_ratio(self) -> None:
        self.assertEqual(
            _parse_custom_resolution("1280x720"),
            "scale=1280:720:force_original_aspect_ratio=decrease,"
            "pad=1280:720:(ow-iw)/2:(oh-ih)/2",
        )

    def test_unsupported_mp3_sample_rate_is_rejected(self) -> None:
        with self.assertRaisesRegex(AlignmentError, "MP3 sample rate"):
            _build_audio_encoding_args("mp3", "256k", "", "96000", "")

    def test_flac_does_not_advertise_32_bit_output(self) -> None:
        with self.assertRaisesRegex(AlignmentError, "FLAC bit depth"):
            _build_audio_encoding_args("flac", "32-bit", "", "48000", "")


class AlignmentIntegrationTests(unittest.TestCase):
    sample_rate = 8000
    video_duration = 4
    expected_offset = 0.5

    def test_aligns_audio_and_preserves_full_video_stream(self) -> None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory(prefix="video-audio-syncer-test-") as temp_dir:
            root = Path(temp_dir)
            reference_audio = root / "reference.wav"
            replacement_audio = root / "replacement.wav"
            video = root / "reference.mp4"
            output = root / "aligned.mp4"

            samples = self._make_reference_audio()
            self._write_wav(reference_audio, samples)
            start = round(self.expected_offset * self.sample_rate)
            end = round(2.5 * self.sample_rate)
            self._write_wav(replacement_audio, samples[start:end])
            self._make_video(ffmpeg, reference_audio, video)

            result = align_audio_to_video(video, replacement_audio, output)

            self.assertAlmostEqual(result.offset_seconds, self.expected_offset, delta=0.075)
            self.assertTrue(output.is_file())
            self.assertEqual(
                self._video_frame_hashes(ffmpeg, video),
                self._video_frame_hashes(ffmpeg, output),
            )
            self.assertEqual(len(self._video_frame_hashes(ffmpeg, output)), 40)

    def test_trims_leading_audio_when_it_precedes_the_video_reference(self) -> None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory(prefix="video-audio-syncer-test-") as temp_dir:
            root = Path(temp_dir)
            reference_audio = root / "reference.wav"
            replacement_audio = root / "replacement.wav"
            video = root / "reference.mp4"
            output = root / "aligned.mp4"

            samples = self._make_reference_audio()
            generator = np.random.default_rng(8642)
            prefix = generator.uniform(-0.8, 0.8, round(self.expected_offset * self.sample_rate))
            self._write_wav(reference_audio, samples)
            self._write_wav(replacement_audio, np.concatenate((prefix, samples)))
            self._make_video(ffmpeg, reference_audio, video)

            result = align_audio_to_video(video, replacement_audio, output)

            self.assertAlmostEqual(result.offset_seconds, -self.expected_offset, delta=0.075)
            self.assertEqual(
                self._video_frame_hashes(ffmpeg, video),
                self._video_frame_hashes(ffmpeg, output),
            )

    def _make_reference_audio(self) -> np.ndarray:
        generator = np.random.default_rng(1357)
        frames_per_envelope = self.sample_rate // 40
        envelope = generator.uniform(0.1, 0.8, self.video_duration * 40)
        noise = generator.normal(0, 0.35, self.video_duration * self.sample_rate)
        samples = np.repeat(envelope, frames_per_envelope) * noise
        return np.clip(samples, -0.95, 0.95)

    def _write_wav(self, path: Path, samples: np.ndarray) -> None:
        pcm_samples = np.asarray(samples * 32767, dtype="<i2")
        with wave.open(str(path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(pcm_samples.tobytes())

    def _make_video(self, ffmpeg: str, reference_audio: Path, video: Path) -> None:
        completed = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x64:rate=10",
                "-i",
                str(reference_audio),
                "-t",
                str(self.video_duration),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def _video_frame_hashes(self, ffmpeg: str, video: Path) -> list[str]:
        completed = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-f",
                "framemd5",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return [
            line.rsplit(",", 1)[-1].strip()
            for line in completed.stdout.splitlines()
            if line and not line.startswith("#")
        ]


if __name__ == "__main__":
    unittest.main()
