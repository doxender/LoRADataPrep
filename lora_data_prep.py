"""
lora_data_prep.py - Tkinter GUI wrapper around extract_clips.py.

Forms + browse buttons + scrollable log streaming subprocess stdout.

See README.md / CONTEXT.md for full documentation.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import (
    BOTH, DISABLED, END, LEFT, NORMAL, RIGHT, Tk, X, Y, StringVar,
    filedialog, messagebox,
)
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText


SCRIPT_DIR = Path(__file__).parent.resolve()
EXTRACT_SCRIPT = SCRIPT_DIR / "extract_clips.py"


class App:
    def __init__(self, root: Tk) -> None:
        self.root = root
        root.title("LoRA Data Prep")
        root.geometry("780x720")

        self.vars = {
            "source": StringVar(),
            "output": StringVar(),
            "subject": StringVar(),
            "references": StringVar(),
            "clip_duration": StringVar(value="3.0"),
            "min_scene": StringVar(value="2.0"),
            "max_clips": StringVar(value="30"),
            "min_sharpness": StringVar(value="50.0"),
            "min_face_size": StringVar(value="80"),
            "match_threshold": StringVar(value="0.4"),
            "fps_target": StringVar(value="24"),
        }

        self._proc: subprocess.Popen | None = None
        self._build_ui()

    # ---- UI construction ---- #

    def _build_ui(self) -> None:
        pad = {"padx": 6, "pady": 3}

        top = ttk.Frame(self.root)
        top.pack(fill=X, **pad)

        # Path rows
        self._path_row(top, 0, "Source folder",     "source",     self._browse_source)
        self._path_row(top, 1, "Output folder",     "output",     self._browse_output)
        self._path_row(top, 2, "Reference folder",  "references", self._browse_references,
                       hint="(optional, enables identity match)")

        # Subject row
        ttk.Label(top, text="Subject name").grid(row=3, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(top, textvariable=self.vars["subject"], width=40).grid(
            row=3, column=1, sticky="w", padx=4, pady=4
        )
        ttk.Label(top, text="e.g. ginger_lynn  (used as filename prefix + caption)").grid(
            row=3, column=2, sticky="w", padx=4
        )

        # Separator
        ttk.Separator(self.root, orient="horizontal").pack(fill=X, padx=6, pady=8)

        # Settings block
        settings = ttk.LabelFrame(self.root, text="Extraction settings")
        settings.pack(fill=X, padx=6, pady=4)

        rows = [
            ("Clip duration (s)",      "clip_duration",   "3.0"),
            ("Min scene (s)",          "min_scene",       "2.0"),
            ("Max clips per video",    "max_clips",       "30"),
            ("Min sharpness",          "min_sharpness",   "50.0"),
            ("Min face size (px)",     "min_face_size",   "80"),
            ("Face match threshold",   "match_threshold", "0.4"),
            ("Output FPS",             "fps_target",      "24"),
        ]
        for i, (label, key, default) in enumerate(rows):
            r, c = divmod(i, 2)
            ttk.Label(settings, text=label).grid(row=r, column=c * 2, sticky="w",
                                                  padx=6, pady=3)
            ttk.Entry(settings, textvariable=self.vars[key], width=10).grid(
                row=r, column=c * 2 + 1, sticky="w", padx=6, pady=3
            )

        # Buttons
        btn_row = ttk.Frame(self.root)
        btn_row.pack(fill=X, padx=6, pady=8)
        self.start_btn = ttk.Button(btn_row, text="Start Extraction",
                                     command=self._on_start)
        self.start_btn.pack(side=LEFT, padx=4)
        self.open_btn = ttk.Button(btn_row, text="Open Output Folder",
                                    command=self._open_output)
        self.open_btn.pack(side=LEFT, padx=4)

        # Log
        log_frame = ttk.LabelFrame(self.root, text="Log")
        log_frame.pack(fill=BOTH, expand=True, padx=6, pady=6)
        self.log = ScrolledText(log_frame, wrap="word", height=20,
                                 font=("Consolas", 9))
        self.log.pack(fill=BOTH, expand=True, padx=4, pady=4)
        self.log.configure(state=DISABLED)

    def _path_row(self, parent, row: int, label: str, key: str,
                   browse_cmd, hint: str = "") -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.vars[key], width=60).grid(
            row=row, column=1, sticky="we", padx=4, pady=4
        )
        ttk.Button(parent, text="Browse...", command=browse_cmd).grid(
            row=row, column=2, sticky="w", padx=4, pady=4
        )
        if hint:
            ttk.Label(parent, text=hint, foreground="gray").grid(
                row=row, column=3, sticky="w", padx=4
            )

    # ---- Browse handlers ---- #

    def _browse_source(self) -> None:
        d = filedialog.askdirectory(title="Source video folder")
        if d:
            self.vars["source"].set(d)

    def _browse_output(self) -> None:
        d = filedialog.askdirectory(title="Output folder")
        if d:
            self.vars["output"].set(d)

    def _browse_references(self) -> None:
        d = filedialog.askdirectory(title="Reference image folder (optional)")
        if d:
            self.vars["references"].set(d)

    def _open_output(self) -> None:
        out = self.vars["output"].get().strip()
        if not out:
            messagebox.showwarning("LoRA Data Prep", "No output folder set yet.")
            return
        p = Path(out)
        if not p.exists():
            try:
                p.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                messagebox.showerror("LoRA Data Prep", f"Could not create folder:\n{e}")
                return
        if sys.platform.startswith("win"):
            os.startfile(str(p))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])

    # ---- Log helpers ---- #

    def _log_write(self, msg: str) -> None:
        self.log.configure(state=NORMAL)
        self.log.insert(END, msg)
        self.log.see(END)
        self.log.configure(state=DISABLED)

    def _log_clear(self) -> None:
        self.log.configure(state=NORMAL)
        self.log.delete("1.0", END)
        self.log.configure(state=DISABLED)

    # ---- Start / subprocess ---- #

    def _validate(self) -> bool:
        for key in ("source", "output", "subject"):
            if not self.vars[key].get().strip():
                messagebox.showerror("LoRA Data Prep",
                                     f"Required: {key.replace('_', ' ')}")
                return False
        src = Path(self.vars["source"].get())
        if not src.exists():
            messagebox.showerror("LoRA Data Prep",
                                  f"Source folder not found:\n{src}")
            return False
        refs = self.vars["references"].get().strip()
        if refs and not Path(refs).exists():
            messagebox.showerror("LoRA Data Prep",
                                  f"Reference folder not found:\n{refs}")
            return False
        # numeric sanity
        try:
            float(self.vars["clip_duration"].get())
            float(self.vars["min_scene"].get())
            int(self.vars["max_clips"].get())
            float(self.vars["min_sharpness"].get())
            int(self.vars["min_face_size"].get())
            float(self.vars["match_threshold"].get())
            int(self.vars["fps_target"].get())
        except ValueError as e:
            messagebox.showerror("LoRA Data Prep",
                                  f"Numeric field invalid: {e}")
            return False
        return True

    def _build_cmd(self) -> list[str]:
        cmd = [
            sys.executable, "-u", str(EXTRACT_SCRIPT),
            "--source", self.vars["source"].get(),
            "--output", self.vars["output"].get(),
            "--subject", self.vars["subject"].get(),
            "--clip-duration", self.vars["clip_duration"].get(),
            "--min-scene", self.vars["min_scene"].get(),
            "--max-clips", self.vars["max_clips"].get(),
            "--min-sharpness", self.vars["min_sharpness"].get(),
            "--min-face-size", self.vars["min_face_size"].get(),
            "--match-threshold", self.vars["match_threshold"].get(),
            "--fps-target", self.vars["fps_target"].get(),
        ]
        refs = self.vars["references"].get().strip()
        if refs:
            cmd.extend(["--references", refs])
        return cmd

    def _on_start(self) -> None:
        if not self._validate():
            return
        if not EXTRACT_SCRIPT.exists():
            messagebox.showerror("LoRA Data Prep",
                                  f"extract_clips.py not found at:\n{EXTRACT_SCRIPT}")
            return
        self._log_clear()
        cmd = self._build_cmd()
        self._log_write(f"$ {' '.join(cmd)}\n\n")
        self.start_btn.configure(state=DISABLED, text="Running...")
        t = threading.Thread(target=self._run_subprocess, args=(cmd,), daemon=True)
        t.start()

    def _run_subprocess(self, cmd: list[str]) -> None:
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                cwd=str(SCRIPT_DIR),
            )
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                # marshal back to main thread
                self.root.after(0, self._log_write, line)
            self._proc.wait()
            rc = self._proc.returncode
            self.root.after(0, self._log_write, f"\n[exit code {rc}]\n")
        except Exception as e:
            self.root.after(0, self._log_write, f"\n[error] {e}\n")
        finally:
            self._proc = None
            self.root.after(0, self._reenable_start)

    def _reenable_start(self) -> None:
        self.start_btn.configure(state=NORMAL, text="Start Extraction")


def main() -> int:
    root = Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
