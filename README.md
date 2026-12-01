# Video Audio Syncer

Replace a video's existing soundtrack with a separate recording and automatically line it up against the original audio.

Automatic alignment depends on the replacement recording containing the same audible material as the video's original soundtrack. The app extracts temporary analysis audio, estimates the offset, writes a temporary aligned audio file (trimming its start or adding silence), then muxes it with the video. If the two tracks do not match closely enough, the export is rejected. This cannot determine a sync offset for unrelated audio or a video without an original audio track.

By default, the video stream is copied without re-encoding, preserving its codec, dimensions, and frame rate. The output keeps the full video duration; silence is added to the replacement audio at the end if needed. Optional video encoding controls will re-encode the video.

## Install

Python 3.10 or later is required.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

`imageio-ffmpeg` supplies the FFmpeg binary, so FFmpeg does not need to be installed separately or added to `PATH`.

## Use the desktop app

```powershell
.\.venv\Scripts\python.exe app.py
```

Choose the video, replacement audio, and output path, then select **Align Audio To Video**. Audio is aligned from the waveforms; there is no manual offset control. The default output is `<video>_aligned` using the input video's extension.

## Use the command line

After installation, run:

```powershell
.\.venv\Scripts\video-audio-syncer.exe "C:\path\to\video.mp4" "C:\path\to\replacement.wav"
```

The default output is saved beside the video as `video_aligned.mp4`. Set a different destination with `-o`:

```powershell
.\.venv\Scripts\video-audio-syncer.exe "C:\path\to\video.mp4" "C:\path\to\replacement.wav" -o "C:\path\to\result.mkv"
```

On Linux/macOS, activate the virtual environment and use `video-audio-syncer` directly. The command accepts paths with spaces when they are quoted. Supported output containers are MP4, M4V, MOV, and MKV; audio codecs are validated against the selected container.

## Tests

Run the unit and FFmpeg integration tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
