# avalign

**avalign** = **a**udio **v**ideo **align**.

Replace a video's audio with a better recording of the same sound, such as a lav mic, a field recorder, or a mixed track, lined up automatically.
avalign compares the recording with the video's own audio and trims or pads silence at the start of the recording, so the two line up to within a millisecond.
Then it swaps the recording in. Volume, EQ, and mastering are never touched, and the video stream is copied as-is.

![screenshot](docs/screenshot.png)

- Finds the offset anywhere in the files, even if the recorder started minutes earlier or later.
- Works across different mics, rooms, and background noise. Unrelated audio is rejected instead of being "aligned" to garbage.
- Warns when the two devices' clocks drift apart over a long take. Only the start is shifted, so drift is reported, not fixed.
- Bundles its own FFmpeg (via `imageio-ffmpeg`), so nothing else needs installing.

## Run

```bash
pip install -r requirements.txt
```

Open the window:

```bash
python avalign.py
```

Or use the command line:

```bash
python avalign.py video.mp4 take.wav
```

This writes `video_aligned.mp4` next to the video and prints the offset:

```
Offset -1.5679s (replacement starts 1.5679s early; trimming 1.5679s from its start)
Match confidence 0.996
Drift from start to end of the video: +0.0 ms
Created video_aligned.mp4
```

| Option | Action |
|--------|--------|
| `-o out.mkv` | Output path and container (`.mp4`, `.m4v`, `.mov`, `.mkv`) |
| `-n`, `--dry-run` | Only report the offset and drift; write nothing |
| `--save-aligned-audio shifted.wav` | Also keep the shifted recording as a WAV |
| `--audio-codec aac\|mp3\|flac\|wav` | Output audio codec (FLAC/WAV need `.mkv` or `.mov`) |
| `--audio-quality 320k` | Bitrate for AAC/MP3, or bit depth for FLAC/WAV (`24-bit`) |
| `--audio-sample-rate 48000` | Resample the output (default `Original` keeps the recording's rate) |

The window also offers video re-encoding (resolution, bitrate, FPS). By default the video is copied untouched.

## How it works

1. Both soundtracks are decoded to 8 kHz mono and their loudness envelopes are cross-correlated over the full length. This finds roughly where the recording lines up and how confident the match is.
2. Around that spot, short segments across the whole overlap are compared on the actual waveform using GCC-PHAT. It ignores level, EQ, and mic differences, and is precise to well under a millisecond.
3. A robust straight line through those measurements gives the shift at the start (outlier segments are outvoted). Its slope is clock drift, which is cancelled on an internal analysis copy when it would otherwise blur the measurement.
4. The recording is trimmed or padded at the start, sample-accurate, then muxed with the video. Audio past the end of the video is cut, and missing audio at the end becomes silence.

On synthetic tests (clean, reverberant room, noise as loud as the speech, 400 ppm clock drift), the start lands within 1 ms. A 30-minute take analyzes in about 6 seconds.

The video must have its own audio track to compare against. Very repetitive material, such as a loop with no variation, can lock onto the wrong repetition, so check the result. The whole analysis is done in memory: roughly 800 MB for 30 minutes.

On Linux, the window needs tkinter (`sudo apt install python3-tk`); the command line works without it.

## Tests

```bash
python -m unittest discover tests
```
