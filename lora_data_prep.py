"""
lora_data_prep.py - Tkinter GUI wrapper around extract_clips.py.

Two-button workflow:
  STEP 1  Cluster source faces by person + MaxMin-diversify within each
          cluster. Output: <working>/faces/person_NN/face_NNN.png.
          User deletes non-target person subfolders in File Explorer.
  STEP 2  Detect SOLO target spans across source videos. Reads
          <working>/faces/ recursively (per-person subfolder layout
          supported natively). Output: <working>/extracted/tier1/ (and
          relaxed: tier2/).

Both buttons stream the subprocess stdout into a shared log area.

Session state (all form fields) persists to .last_settings.json next
to this script — restored on next launch.

See README.md / CONTEXT.md for full documentation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import (
    BOTH, BooleanVar, DISABLED, END, LEFT, NORMAL, StringVar, Tk, X,
    filedialog, messagebox,
)
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText


SCRIPT_DIR = Path(__file__).parent.resolve()
EXTRACT_SCRIPT = SCRIPT_DIR / "extract_clips.py"
SETTINGS_FILE = SCRIPT_DIR / ".last_settings.json"

# Single source of truth for version (shared with extract_clips.py)
# — module-level import via the same directory.
import sys as _sys
_sys.path.insert(0, str(SCRIPT_DIR))
from _version import __version__   # noqa: E402


class App:
    def __init__(self, root: Tk) -> None:
        self.root = root
        root.title(f"LoRA Data Prep v{__version__}")
        root.geometry("880x820")

        self.vars = {
            # shared
            "source": StringVar(),
            "working": StringVar(),
            "subject": StringVar(),
            # step 1 (faces) — v0.0.5 MaxMin diversification
            "per_person_count": StringVar(value="50"),
            "min_diversity": StringVar(value=""),   # blank → auto = 1/per_person_count
            "max_total": StringVar(value="1000"),
            "person_eps": StringVar(value="0.55"),
            "sample_rate": StringVar(value="2.0"),
            "min_face_size_p1": StringVar(value="80"),
            "cluster": BooleanVar(value=True),
            # step 2 (spans)
            "mode": StringVar(value="strict"),
            "sample_fps": StringVar(value="4.0"),
            "min_span_sec": StringVar(value="2.0"),
            "max_gap_sec": StringVar(value="0.5"),
            "match_threshold": StringVar(value="0.4"),
            "min_face_size_p2": StringVar(value="80"),
            "max_other_person_area": StringVar(value="0.15"),
            "fps_target": StringVar(value="24"),
            "crop_to_target": BooleanVar(value=False),
            "crop_margin": StringVar(value="20.0"),
            "crop_min_dim": StringVar(value="256"),
            "reject_overlap": BooleanVar(value=False),
        }

        self._proc: subprocess.Popen | None = None
        self._build_ui()
        self._load_settings()

        # Persist on close even if user never hits a Run button
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---- Settings persistence (.last_settings.json) ---- #

    def _load_settings(self) -> None:
        """Restore all form fields from .last_settings.json if present."""
        if not SETTINGS_FILE.exists():
            return
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[settings] load failed (using defaults): {e}")
            return
        for key, value in data.items():
            if key not in self.vars:
                continue
            try:
                self.vars[key].set(value)
            except Exception as e:
                print(f"[settings] could not set {key}={value!r}: {e}")

    def _save_settings(self) -> None:
        """Serialize all form fields to .last_settings.json."""
        try:
            data = {key: var.get() for key, var in self.vars.items()}
            SETTINGS_FILE.write_text(
                json.dumps(data, indent=2), encoding="utf-8"
            )
        except Exception as e:
            print(f"[settings] save failed: {e}")

    def _on_close(self) -> None:
        # If a subprocess is running, confirm before killing the tree.
        # Capture the handle into a local so a thread-side _proc=None
        # doesn't race the check.
        proc = self._proc
        if proc is not None and proc.poll() is None:
            confirm = messagebox.askyesno(
                "LoRA Data Prep",
                "A job is currently running.\n\n"
                "Close the window and terminate the running process?",
                default=messagebox.NO,
            )
            if not confirm:
                return  # user cancelled — keep window open, job keeps running
            self._kill_subprocess(proc)
        self._save_settings()
        self.root.destroy()

    def _kill_subprocess(self, proc: subprocess.Popen) -> None:
        """Terminate a running subprocess AND its descendants.

        Closing the Tk window does NOT auto-kill child processes on Windows,
        so without this the extract_clips.py worker (holding insightface +
        opencv + ~1 GB of face-embedding cache in RAM) outlives its parent
        GUI and becomes an orphan eating RAM and CPU until it finishes
        naturally. This walks the process tree and forces termination.

        On Windows uses `taskkill /T /F` — /T walks the tree, /F forces.
        On POSIX uses Popen.terminate() with a short wait then Popen.kill().
        """
        try:
            if sys.platform.startswith("win"):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    check=False,
                    capture_output=True,
                    timeout=5,
                )
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception as e:
            # Last-ditch — try Popen.kill() and swallow errors so the
            # window-close path is never blocked.
            try:
                proc.kill()
            except Exception:
                pass
            print(f"[shutdown] subprocess kill warning: {e}", file=sys.stderr)

    # ---- UI construction ---- #

    def _build_ui(self) -> None:
        pad = {"padx": 6, "pady": 3}

        top = ttk.Frame(self.root)
        top.pack(fill=X, **pad)
        self._path_row(top, 0, "Source folder",   "source",  self._browse_source,
                       hint="folder of long source videos")
        self._path_row(top, 1, "Working folder",  "working", self._browse_working,
                       hint="will contain faces/ and extracted/{tier1,tier2}/")

        ttk.Label(top, text="Subject name").grid(row=2, column=0, sticky="w",
                                                  padx=4, pady=4)
        ttk.Entry(top, textvariable=self.vars["subject"], width=40).grid(
            row=2, column=1, sticky="w", padx=4, pady=4
        )
        ttk.Label(top, text="e.g. ginger_lynn", foreground="gray").grid(
            row=2, column=2, sticky="w", padx=4
        )

        ttk.Separator(self.root, orient="horizontal").pack(fill=X, padx=6, pady=8)

        # ---- STEP 1 ---- #
        step1 = ttk.LabelFrame(self.root,
                                text="STEP 1 — Cluster faces by person + MaxMin-diversify")
        step1.pack(fill=X, padx=6, pady=4)

        # row 0: per-person count + min diversity
        ttk.Label(step1, text="Per-person count").grid(row=0, column=0, sticky="w",
                                                        padx=6, pady=3)
        ttk.Entry(step1, textvariable=self.vars["per_person_count"], width=10).grid(
            row=0, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step1, text="Min diversity (cos)").grid(row=0, column=2, sticky="w",
                                                            padx=6, pady=3)
        ttk.Entry(step1, textvariable=self.vars["min_diversity"], width=10).grid(
            row=0, column=3, sticky="w", padx=6, pady=3
        )
        ttk.Label(step1, text="(blank = auto 1/N)",
                  foreground="gray").grid(row=0, column=4, sticky="w", padx=4)

        # row 1: max total + person eps
        ttk.Label(step1, text="Max total").grid(row=1, column=0, sticky="w",
                                                  padx=6, pady=3)
        ttk.Entry(step1, textvariable=self.vars["max_total"], width=10).grid(
            row=1, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step1, text="Person eps (DBSCAN)").grid(row=1, column=2, sticky="w",
                                                            padx=6, pady=3)
        ttk.Entry(step1, textvariable=self.vars["person_eps"], width=10).grid(
            row=1, column=3, sticky="w", padx=6, pady=3
        )

        # row 2: sample rate + min face size
        ttk.Label(step1, text="Sample rate (Hz)").grid(row=2, column=0, sticky="w",
                                                        padx=6, pady=3)
        ttk.Entry(step1, textvariable=self.vars["sample_rate"], width=10).grid(
            row=2, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step1, text="Min face size (px)").grid(row=2, column=2, sticky="w",
                                                          padx=6, pady=3)
        ttk.Entry(step1, textvariable=self.vars["min_face_size_p1"], width=10).grid(
            row=2, column=3, sticky="w", padx=6, pady=3
        )

        # row 3: cluster checkbox
        ttk.Checkbutton(step1, text="Cluster by person (DBSCAN) — uncheck for flat single-bucket MaxMin",
                         variable=self.vars["cluster"]).grid(
            row=3, column=0, columnspan=5, sticky="w", padx=6, pady=3
        )

        # row 4: buttons
        s1_btns = ttk.Frame(step1)
        s1_btns.grid(row=4, column=0, columnspan=5, sticky="w", padx=4, pady=6)
        self.btn_step1 = ttk.Button(s1_btns, text="Extract Face Crops",
                                     command=self._on_step1)
        self.btn_step1.pack(side=LEFT, padx=4)
        self.btn_open_faces = ttk.Button(s1_btns, text="Open Faces Folder",
                                          command=self._open_faces)
        self.btn_open_faces.pack(side=LEFT, padx=4)
        ttk.Label(s1_btns, text="(after extraction, delete non-target person_NN/ "
                                "subfolders before STEP 2)",
                  foreground="gray").pack(side=LEFT, padx=10)

        # ---- STEP 2 ---- #
        step2 = ttk.LabelFrame(self.root, text="STEP 2 — Extract SOLO target spans")
        step2.pack(fill=X, padx=6, pady=4)

        # row 0: mode radio
        ttk.Label(step2, text="Mode").grid(row=0, column=0, sticky="w", padx=6, pady=3)
        mode_frame = ttk.Frame(step2)
        mode_frame.grid(row=0, column=1, columnspan=3, sticky="w", padx=4, pady=3)
        ttk.Radiobutton(mode_frame, text="Strict (solo target only) → tier1",
                         variable=self.vars["mode"], value="strict").pack(side=LEFT, padx=4)
        ttk.Radiobutton(mode_frame, text="Relaxed (allow minor co-star) → tier1 + tier2",
                         variable=self.vars["mode"], value="relaxed").pack(side=LEFT, padx=4)

        # row 1: sample fps + min span + max gap
        ttk.Label(step2, text="Sample fps").grid(row=1, column=0, sticky="w",
                                                  padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["sample_fps"], width=10).grid(
            row=1, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step2, text="Min span (s)").grid(row=1, column=2, sticky="w",
                                                    padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["min_span_sec"], width=10).grid(
            row=1, column=3, sticky="w", padx=6, pady=3
        )

        # row 2: max gap + match threshold
        ttk.Label(step2, text="Max gap (s)").grid(row=2, column=0, sticky="w",
                                                   padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["max_gap_sec"], width=10).grid(
            row=2, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step2, text="Match threshold").grid(row=2, column=2, sticky="w",
                                                       padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["match_threshold"], width=10).grid(
            row=2, column=3, sticky="w", padx=6, pady=3
        )

        # row 3: min face size + max other-person area
        ttk.Label(step2, text="Min face size (px)").grid(row=3, column=0, sticky="w",
                                                          padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["min_face_size_p2"], width=10).grid(
            row=3, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step2, text="Max co-star area (relaxed)").grid(row=3, column=2, sticky="w",
                                                                  padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["max_other_person_area"], width=10).grid(
            row=3, column=3, sticky="w", padx=6, pady=3
        )

        # row 4: output fps + crop margin
        ttk.Label(step2, text="Output FPS").grid(row=4, column=0, sticky="w",
                                                  padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["fps_target"], width=10).grid(
            row=4, column=1, sticky="w", padx=6, pady=3
        )
        ttk.Label(step2, text="Crop margin (%)").grid(row=4, column=2, sticky="w",
                                                       padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["crop_margin"], width=10).grid(
            row=4, column=3, sticky="w", padx=6, pady=3
        )

        # row 5: crop min dim
        ttk.Label(step2, text="Crop min dim (px)").grid(row=5, column=0, sticky="w",
                                                         padx=6, pady=3)
        ttk.Entry(step2, textvariable=self.vars["crop_min_dim"], width=10).grid(
            row=5, column=1, sticky="w", padx=6, pady=3
        )

        # row 6: crop / overlap checkboxes
        ttk.Checkbutton(step2, text="Crop to target (drop co-stars in different region)",
                         variable=self.vars["crop_to_target"]).grid(
            row=6, column=0, columnspan=2, sticky="w", padx=6, pady=3
        )
        ttk.Checkbutton(step2, text="Reject overlap (drop frames where bodies touch)",
                         variable=self.vars["reject_overlap"]).grid(
            row=6, column=2, columnspan=2, sticky="w", padx=6, pady=3
        )

        # row 7: buttons
        s2_btns = ttk.Frame(step2)
        s2_btns.grid(row=7, column=0, columnspan=4, sticky="w", padx=4, pady=6)
        self.btn_step2 = ttk.Button(s2_btns, text="Extract Spans",
                                     command=self._on_step2)
        self.btn_step2.pack(side=LEFT, padx=4)
        self.btn_open_output = ttk.Button(s2_btns, text="Open Output Folder",
                                           command=self._open_output)
        self.btn_open_output.pack(side=LEFT, padx=4)

        # ---- LOG ---- #
        log_frame = ttk.LabelFrame(self.root, text="Log")
        log_frame.pack(fill=BOTH, expand=True, padx=6, pady=6)
        self.log = ScrolledText(log_frame, wrap="word", height=20,
                                 font=("Consolas", 9))
        self.log.pack(fill=BOTH, expand=True, padx=4, pady=4)
        self.log.configure(state=DISABLED)

    def _path_row(self, parent, row: int, label: str, key: str,
                   browse_cmd, hint: str = "") -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                            padx=4, pady=4)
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

    def _browse_working(self) -> None:
        d = filedialog.askdirectory(title="Working folder (will hold faces/ + extracted/)")
        if d:
            self.vars["working"].set(d)

    def _faces_dir(self) -> Path:
        return Path(self.vars["working"].get()) / "faces"

    def _output_dir(self) -> Path:
        return Path(self.vars["working"].get()) / "extracted"

    def _open_faces(self) -> None:
        self._open_or_create(self._faces_dir(), "faces")

    def _open_output(self) -> None:
        self._open_or_create(self._output_dir(), "extracted output")

    def _open_or_create(self, p: Path, label: str) -> None:
        wf = self.vars["working"].get().strip()
        if not wf:
            messagebox.showwarning("LoRA Data Prep",
                                    "Set a Working folder first.")
            return
        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            messagebox.showerror("LoRA Data Prep",
                                  f"Could not create {label} folder:\n{e}")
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

    # ---- Validation ---- #

    def _validate_common(self) -> bool:
        for key in ("source", "working", "subject"):
            if not self.vars[key].get().strip():
                messagebox.showerror("LoRA Data Prep",
                                      f"Required: {key.replace('_', ' ')}")
                return False
        src = Path(self.vars["source"].get())
        if not src.exists():
            messagebox.showerror("LoRA Data Prep",
                                  f"Source folder not found:\n{src}")
            return False
        return True

    # ---- STEP 1 launch ---- #

    def _on_step1(self) -> None:
        if not self._validate_common():
            return
        try:
            int(self.vars["per_person_count"].get())
            int(self.vars["max_total"].get())
            float(self.vars["person_eps"].get())
            float(self.vars["sample_rate"].get())
            int(self.vars["min_face_size_p1"].get())
            md = self.vars["min_diversity"].get().strip()
            if md:
                float(md)   # validate
        except ValueError as e:
            messagebox.showerror("LoRA Data Prep",
                                  f"Numeric field invalid: {e}")
            return
        if not EXTRACT_SCRIPT.exists():
            messagebox.showerror("LoRA Data Prep",
                                  f"extract_clips.py not found at:\n{EXTRACT_SCRIPT}")
            return

        faces_dir = self._faces_dir()
        faces_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-u", str(EXTRACT_SCRIPT), "faces",
            "--source", self.vars["source"].get(),
            "--output", str(faces_dir),
            "--per-person-count", self.vars["per_person_count"].get(),
            "--max-total", self.vars["max_total"].get(),
            "--person-eps", self.vars["person_eps"].get(),
            "--sample-rate", self.vars["sample_rate"].get(),
            "--min-face-size", self.vars["min_face_size_p1"].get(),
        ]
        md = self.vars["min_diversity"].get().strip()
        if md:
            cmd.extend(["--min-diversity", md])
        if not self.vars["cluster"].get():
            cmd.append("--no-cluster")

        self._save_settings()
        self._launch_subprocess(cmd, self.btn_step1, "Extract Face Crops")

    # ---- STEP 2 launch ---- #

    def _on_step2(self) -> None:
        if not self._validate_common():
            return
        try:
            float(self.vars["sample_fps"].get())
            float(self.vars["min_span_sec"].get())
            float(self.vars["max_gap_sec"].get())
            float(self.vars["match_threshold"].get())
            int(self.vars["min_face_size_p2"].get())
            float(self.vars["max_other_person_area"].get())
            int(self.vars["fps_target"].get())
            float(self.vars["crop_margin"].get())
            int(self.vars["crop_min_dim"].get())
        except ValueError as e:
            messagebox.showerror("LoRA Data Prep",
                                  f"Numeric field invalid: {e}")
            return
        if not EXTRACT_SCRIPT.exists():
            messagebox.showerror("LoRA Data Prep",
                                  f"extract_clips.py not found at:\n{EXTRACT_SCRIPT}")
            return

        faces_dir = self._faces_dir()
        # v0.0.5 emits per-person subfolders (faces_dir/person_NN/face_*.png);
        # legacy v0.0.4 emitted flat (faces_dir/face_*.png). rglob handles both.
        if not faces_dir.exists() or not any(faces_dir.rglob("*.png")):
            messagebox.showerror(
                "LoRA Data Prep",
                f"No face crops found (recursively) in:\n{faces_dir}\n\n"
                "Run STEP 1 first, then cull non-target person_NN/ subfolders."
            )
            return

        output_dir = self._output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-u", str(EXTRACT_SCRIPT), "spans",
            "--source", self.vars["source"].get(),
            "--output", str(output_dir),
            "--references", str(faces_dir),
            "--subject", self.vars["subject"].get(),
            "--mode", self.vars["mode"].get(),
            "--sample-fps", self.vars["sample_fps"].get(),
            "--min-span-sec", self.vars["min_span_sec"].get(),
            "--max-gap-sec", self.vars["max_gap_sec"].get(),
            "--match-threshold", self.vars["match_threshold"].get(),
            "--min-face-size", self.vars["min_face_size_p2"].get(),
            "--max-other-person-area", self.vars["max_other_person_area"].get(),
            "--crop-margin", self.vars["crop_margin"].get(),
            "--crop-min-dim", self.vars["crop_min_dim"].get(),
            "--fps-target", self.vars["fps_target"].get(),
        ]
        if self.vars["crop_to_target"].get():
            cmd.append("--crop-to-target")
        if self.vars["reject_overlap"].get():
            cmd.append("--reject-overlap")

        self._save_settings()
        self._launch_subprocess(cmd, self.btn_step2, "Extract Spans")

    # ---- Subprocess plumbing ---- #

    def _launch_subprocess(self, cmd: list[str], btn: ttk.Button,
                            btn_text: str) -> None:
        self._log_clear()
        self._log_write(f"$ {' '.join(cmd)}\n\n")
        btn.configure(state=DISABLED, text="Running...")
        self.btn_step1.configure(state=DISABLED)
        self.btn_step2.configure(state=DISABLED)
        t = threading.Thread(target=self._run_subprocess,
                              args=(cmd, btn, btn_text), daemon=True)
        t.start()

    def _run_subprocess(self, cmd: list[str], btn: ttk.Button,
                         btn_text: str) -> None:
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
                self.root.after(0, self._log_write, line)
            self._proc.wait()
            rc = self._proc.returncode
            self.root.after(0, self._log_write, f"\n[exit code {rc}]\n")
        except Exception as e:
            self.root.after(0, self._log_write, f"\n[error] {e}\n")
        finally:
            self._proc = None
            self.root.after(0, self._reenable_buttons, btn, btn_text)

    def _reenable_buttons(self, btn: ttk.Button, btn_text: str) -> None:
        btn.configure(state=NORMAL, text=btn_text)
        self.btn_step1.configure(state=NORMAL)
        self.btn_step2.configure(state=NORMAL)


def main() -> int:
    root = Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
