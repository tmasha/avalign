from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

from .core import (
    AAC_MP3_BITRATE_PRESETS,
    AUDIO_SAMPLE_RATE_PRESETS,
    AlignmentError,
    FLAC_BIT_DEPTH_PRESETS,
    MatchNotFoundError,
    MP3_SAMPLE_RATE_PRESETS,
    PCM_BIT_DEPTH_PRESETS,
    VIDEO_BITRATE_PRESETS,
    VIDEO_FPS_PRESETS,
    VIDEO_RESOLUTION_PRESETS,
    align_audio_to_video,
    default_output_path,
    validate_output_audio_codec,
)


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


def main() -> None:
    app = AvalignApp()
    app.run()


if __name__ == "__main__":
    main()
