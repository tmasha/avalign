from __future__ import annotations

import contextlib
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from avalign.cli import main
from avalign.core import _probe_video_duration
from tests.test_avalign import AlignmentIntegrationTests, _speech_like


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
            code = main(list(args))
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
        self.assertAlmostEqual(_probe_video_duration(shifted), 8.0, delta=0.01)
        if os.name == "posix":
            umask = os.umask(0)
            os.umask(umask)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o666 & ~umask)

    def test_bad_container_is_rejected_before_analysis(self) -> None:
        code, out, err = self.run_cli(self.video, self.audio, "-o", str(self.root / "x.mp4"), "--audio-codec", "flac")
        self.assertEqual(code, 1)
        self.assertIn("does not support FLAC", err)
        self.assertNotIn("Offset", out)

    def test_missing_file(self) -> None:
        code, _, err = self.run_cli(self.video, str(self.root / "nope.wav"), "--dry-run")
        self.assertEqual(code, 1)
        self.assertIn("not found", err)


if __name__ == "__main__":
    unittest.main()
