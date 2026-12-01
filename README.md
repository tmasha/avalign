# avalign

Replace a video's audio with a separate, better recording of the same sound, such as a lav mic, a field recorder, or a mixed track, and have it lined up automatically.

avalign compares the replacement recording with the audio already in the video. It works out exactly how much silence to trim from, or add to, the start of the recording, then swaps it in. The recording's volume, EQ, and mastering are never touched. The video stream is copied as-is unless you ask for it to be re-encoded.

```
video.mp4  (camera audio)  ──┐
                             ├─► find offset ─► shift recording ─► mux ─► video_aligned.mp4
take.wav   (good recording) ─┘    (to <1 ms)    (trim / pad start)        (video untouched)
```

## Install

Python 3.10 or later is required.

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

macOS / Linux:

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
```

`imageio-ffmpeg` provides an FFmpeg binary, so FFmpeg does not need to be installed separately.

## Desktop app

```powershell
.\.venv\Scripts\avalign-gui.exe
```

(`.venv/bin/avalign-gui` on macOS/Linux.) Pick the video, the replacement audio and where to save the result, then press **Align Audio To Video**. Audio and video export settings are optional. The defaults keep the original video stream and the recording's own sample rate, and encode the audio as 256k AAC.

## Command line

With the virtual environment activated (or call `.venv\Scripts\avalign.exe` / `.venv/bin/avalign` directly):

```powershell
avalign "C:\path\to\video.mp4" "C:\path\to\take.wav"
```

This writes `video_aligned.mp4` next to the video. Useful options:

| Option | What it does |
| --- | --- |
| `-o out.mkv` | Choose the output path and container (`.mp4`, `.m4v`, `.mov`, `.mkv`). |
| `-n`, `--dry-run` | Only report the offset and drift. Nothing is written. |
| `--save-aligned-audio shifted.wav` | Also keep the shifted recording as a WAV file. |
| `--audio-codec aac\|mp3\|flac\|wav` | Output audio codec. FLAC/WAV need `.mkv` or `.mov`. |
| `--audio-quality 320k` | Bitrate for AAC/MP3, or bit depth for FLAC/WAV (`16-bit`, `24-bit`). |
| `--audio-sample-rate 48000` | Resample the output. Default `Original` keeps the recording's rate. |

Example output:

```
Offset -1.5679s (replacement starts 1.5679s early; trimming 1.5679s from its start)
Match confidence 0.996
Drift from start to end of the video: +0.0 ms
Created video_aligned.mp4
```

`python -m avalign ...` works too.

## How the alignment works

1. **Coarse search.** Both soundtracks are decoded to mono at 8 kHz, reduced to loudness envelopes (40 per second), and cross-correlated over their full length. This finds where the recording lines up even if it started minutes earlier or later. It also gives the *match confidence*: unrelated audio is rejected instead of being "aligned" to garbage.
2. **Fine measurement.** Around that rough position, short segments spread across the whole overlap are compared on the actual waveform using GCC-PHAT. This phase-based correlation ignores differences in volume, EQ, and mic character, and resolves the offset to a fraction of a millisecond.
3. **Robust fit.** A straight line is fitted through the segment measurements (Theil–Sen, then least squares on the inliers). Segments that disagree, such as a cough on only one mic, silence, or echoes, are outvoted. The line's value where the recording starts is the shift that gets applied.
4. **Drift check.** The slope of that line is clock drift. Two devices never record at exactly the same speed, so a long take can be in sync at the start and drift tens of milliseconds by the end. avalign only shifts the start, as designed, and **warns** when drift exceeds 40 ms. When drift is large enough to blur step 2, it is cancelled on an internal analysis copy and the measurement is repeated; the exported audio is never resampled.
5. **Export.** The recording is trimmed or padded at the start (sample-accurate) into a temporary WAV, then muxed with the video. Extra audio past the end of the video is cut, and missing audio at the end is filled with silence.

### Accuracy

Measured on synthetic recordings (the test suite and the benchmark the tests are based on):

| Condition | Offset error |
| --- | --- |
| Clean, any offset (no snapping to a grid) | < 0.1 ms |
| Distant mic in a reverberant room | < 0.1 ms |
| Background noise as loud as the speech | < 0.1 ms |
| 400 ppm clock drift over 5 minutes (120 ms total) | < 1 ms at the start, drift reported |
| Reverb + 200 ppm drift | < 1 ms at the start, drift reported |

A 30-minute take analyzes in about 6 seconds and needs roughly 800 MB of RAM.

### Limitations

- The video must have its own audio track, and the replacement must contain the same sound (they're compared, not guessed).
- Drift is reported, not corrected. Fixing it would mean resampling (time-stretching) the recording.
- Very repetitive material (a loop or metronome with no variation) can align to the wrong repetition. Check the result.

## Tests

```bash
python -m unittest discover -s tests -t . -v
```

## License

GPL-3.0. See [LICENSE](LICENSE).
