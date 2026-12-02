from __future__ import annotations

import contextlib
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

# avalign.py lives in the repository root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import avalign  # noqa: E402
from avalign import (  # noqa: E402
    AlignmentError,
    AlignmentResult,
    MatchNotFoundError,
    estimate_offset,
    fit_offset_line,
    gcc_phat,
    resample_by_factor,
    _build_audio_encoding_args,
    _build_audio_offset_filter,
    _build_video_encoding_args,
    _parse_custom_resolution,
    align_audio_to_video,
)


class AudioOffsetFilterTests(unittest.TestCase):
    def test_positive_offset_adds_leading_silence(self) -> None:
        self.assertEqual(_build_audio_offset_filter(1.25), "adelay=delays=1250.000:all=1")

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
        with tempfile.TemporaryDirectory(prefix="avalign-test-") as temp_dir:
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

            self.assertAlmostEqual(result.offset_seconds, self.expected_offset, delta=0.002)
            self.assertTrue(output.is_file())
            self.assertEqual(
                self._video_frame_hashes(ffmpeg, video),
                self._video_frame_hashes(ffmpeg, output),
            )
            self.assertEqual(len(self._video_frame_hashes(ffmpeg, output)), 40)

    def test_trims_leading_audio_when_it_precedes_the_video_reference(self) -> None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory(prefix="avalign-test-") as temp_dir:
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

            self.assertAlmostEqual(result.offset_seconds, -self.expected_offset, delta=0.002)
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


def _speech_like(seconds: float, sample_rate: int, seed: int) -> np.ndarray:
    """Bursts of noise and tones separated by gaps, roughly like speech."""
    generator = np.random.default_rng(seed)
    samples = np.zeros(int(seconds * sample_rate))
    position = 0
    while position < len(samples):
        length = int(generator.uniform(0.05, 0.4) * sample_rate)
        gap = int(generator.uniform(0.02, 0.3) * sample_rate)
        burst = generator.standard_normal(length)
        burst += 3 * np.sin(2 * np.pi * generator.uniform(120, 2000) * np.arange(length) / sample_rate)
        burst *= np.hanning(length)
        end = min(len(samples), position + length)
        samples[position:end] += burst[: end - position] * generator.uniform(0.2, 1.0)
        position += length + gap
    return samples / np.abs(samples).max()


def _room(samples: np.ndarray, sample_rate: int, seed: int, direct: float = 0.6) -> np.ndarray:
    """Distant mic in a live room: more reverberant than direct sound, as from a camera mic."""
    generator = np.random.default_rng(seed)
    length = int(0.6 * sample_rate)
    impulse = generator.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length)
    impulse /= np.sqrt(np.sum(impulse**2))
    impulse[0] += direct
    return np.convolve(samples, impulse)[: len(samples)]


class OffsetEstimationTests(unittest.TestCase):
    rate = 8000

    def setUp(self) -> None:
        self.master = _speech_like(140, self.rate, seed=11)
        self.video = self.master[self.rate * 10 : self.rate * 130]

    def _replacement(self, lead_in: float) -> np.ndarray:
        start = int(round((10 - lead_in) * self.rate))
        return self.master[start:]

    def test_gcc_phat_finds_sub_sample_lag(self) -> None:
        signal = _speech_like(4, self.rate, seed=3)
        shifted = resample_by_factor(np.concatenate((np.zeros(40), signal)), 1.0)
        lag, ratio = gcc_phat(signal, shifted, max_lag=200)
        self.assertAlmostEqual(lag, 40, delta=0.1)
        self.assertGreater(ratio, 3)

    def test_line_fit_ignores_outliers(self) -> None:
        times = np.arange(10, dtype=float)
        offsets = 0.5 + 0.001 * times
        offsets[[2, 7]] = [3.0, -1.0]
        intercept, slope, inliers = fit_offset_line(times, offsets)
        self.assertAlmostEqual(intercept, 0.5, places=6)
        self.assertAlmostEqual(slope, 0.001, places=6)
        self.assertEqual(int(inliers.sum()), 8)

    def test_offset_is_not_quantised_to_envelope_frames(self) -> None:
        for lead_in in (1.7631, 0.0124, 0.0):
            with self.subTest(lead_in=lead_in):
                estimate = estimate_offset(self.video, self._replacement(lead_in) * 0.4, self.rate)
                self.assertTrue(estimate.refined)
                self.assertAlmostEqual(estimate.offset_seconds, -lead_in, delta=0.0005)

    def test_replacement_starting_after_the_video(self) -> None:
        late = self.master[self.rate * 12 :]
        estimate = estimate_offset(self.video, late, self.rate)
        self.assertAlmostEqual(estimate.offset_seconds, 2.0, delta=0.0005)

    def test_reverberant_noisy_recording(self) -> None:
        generator = np.random.default_rng(5)
        replacement = _room(self._replacement(2.5), self.rate, seed=4)
        replacement += 0.05 * np.abs(replacement).max() * generator.standard_normal(len(replacement))
        estimate = estimate_offset(self.video, replacement, self.rate)
        self.assertAlmostEqual(estimate.offset_seconds, -2.5, delta=0.001)

    def test_clock_drift_is_measured_and_start_stays_exact(self) -> None:
        # Replacement recorder's clock runs 300 ppm fast relative to the camera.
        for label, replacement in (
            ("clean", self._replacement(2.5)),
            ("reverberant", _room(self._replacement(2.5), self.rate, seed=4)),
        ):
            with self.subTest(label):
                drifting = resample_by_factor(replacement, 1 - 300e-6)
                estimate = estimate_offset(self.video, drifting, self.rate)
                self.assertTrue(estimate.refined)
                self.assertAlmostEqual(estimate.offset_seconds, -2.5, delta=0.001)
                self.assertIsNotNone(estimate.drift_seconds)
                # 300 ppm over 120 s of video is 36 ms.
                self.assertAlmostEqual(estimate.drift_seconds, -0.036, delta=0.004)

    def test_drift_warning_threshold(self) -> None:
        def result(drift: float | None) -> AlignmentResult:
            return AlignmentResult(output_path=Path("x.mp4"), offset_seconds=0, confidence=1, drift_seconds=drift)

        self.assertIsNone(result(None).drift_warning)
        self.assertIsNone(result(0.02).drift_warning)
        self.assertIn("+60 ms", result(0.06).drift_warning)


class UnrelatedAudioTests(unittest.TestCase):
    def test_unrelated_audio_is_rejected(self) -> None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        helper = AlignmentIntegrationTests()
        with tempfile.TemporaryDirectory(prefix="avalign-test-") as temp_dir:
            root = Path(temp_dir)
            reference_audio = root / "reference.wav"
            other_audio = root / "other.wav"
            video = root / "reference.mp4"
            output = root / "aligned.mp4"
            helper._write_wav(reference_audio, _speech_like(4, helper.sample_rate, seed=1) * 0.5)
            helper._write_wav(other_audio, _speech_like(4, helper.sample_rate, seed=2) * 0.5)
            helper._make_video(ffmpeg, reference_audio, video)
            with self.assertRaises(MatchNotFoundError):
                align_audio_to_video(video, other_audio, output)
            self.assertFalse(output.exists())


class CommandLineTests(unittest.TestCase):
    rate = 8000

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="avalign-cli-test-")
        self.root = Path(self._temp.name)
        helper = AlignmentIntegrationTests()
        samples = _speech_like(8, self.rate, seed=21) * 0.5
        helper._write_wav(self.root / "reference.wav", samples[: self.rate * 4])
        # Replacement starts 0.3 s before the video's audio.
        lead = np.concatenate((_speech_like(0.3, self.rate, seed=22) * 0.5, samples))
        helper._write_wav(self.root / "take one.wav", lead)
        helper._make_video(imageio_ffmpeg.get_ffmpeg_exe(), self.root / "reference.wav", self.root / "my video.mp4")
        self.video = str(self.root / "my video.mp4")
        self.audio = str(self.root / "take one.wav")

    def tearDown(self) -> None:
        self._temp.cleanup()

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = avalign.run_cli(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_dry_run_reports_offset_and_writes_nothing(self) -> None:
        before = set(os.listdir(self.root))
        code, out, _ = self.run_cli(self.video, self.audio, "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("Offset -0.300", out)
        self.assertIn("trimming", out)
        self.assertEqual(before, set(os.listdir(self.root)))

    def test_export_with_saved_audio(self) -> None:
        shifted = self.root / "shifted.wav"
        code, out, err = self.run_cli(self.video, self.audio, "--save-aligned-audio", str(shifted))
        self.assertEqual(code, 0, err)
        output = self.root / "my video_aligned.mp4"
        self.assertTrue(output.is_file())
        # 8.3 s recording minus 0.3 s trimmed.
        self.assertAlmostEqual(avalign._probe_video_duration(shifted), 8.0, delta=0.01)
        if os.name == "posix":
            umask = os.umask(0)
            os.umask(umask)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o666 & ~umask)

    def test_bad_container_is_rejected_before_analysis(self) -> None:
        code, out, err = self.run_cli(self.video, self.audio, "-o", str(self.root / "x.mp4"), "--audio-codec", "flac")
        self.assertEqual(code, 1)
        self.assertIn("does not support FLAC", err)
        self.assertNotIn("Offset", out)

    def test_no_arguments_opens_the_window(self) -> None:
        calls = []
        original = avalign.run_gui
        avalign.run_gui = lambda: calls.append("gui") or 0
        try:
            self.assertEqual(avalign.main([]), 0)
        finally:
            avalign.run_gui = original
        self.assertEqual(calls, ["gui"])

    def test_missing_file(self) -> None:
        code, _, err = self.run_cli(self.video, str(self.root / "nope.wav"), "--dry-run")
        self.assertEqual(code, 1)
        self.assertIn("not found", err)


if __name__ == "__main__":
    unittest.main()
