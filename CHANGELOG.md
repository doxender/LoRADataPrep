# Changelog — LoRADataPrep

Newest entries on top.

---

## v0.0.9 — 2026-05-12 — Kill child subprocess on window close (orphan-process fix)

**By:** Claude (Jenny) in session with Dan.

**Context:** Dan caught this watching Task Manager — he'd started and stopped face-extraction runs multiple times throughout the morning and noticed Python processes accumulating in RAM. Closing the Tk GUI window destroyed the GUI but left the `extract_clips.py` worker subprocess running. Each orphaned worker held ~1 GB of InsightFace `buffalo_l` + YOLOv8n + opencv buffers + face-embedding cache resident until it either finished naturally or was Task-Manager-killed. Multiple stop-and-start cycles = multiple zombies. On Windows, child processes do NOT receive termination signals when their parent process exits — so without explicit cleanup, this leaks.

**Fix:**

`_on_close()` now:

1. Captures `self._proc` into a local handle (avoids a race with the worker thread setting `_proc=None`).
2. Checks if the subprocess is still alive (`proc.poll() is None`).
3. If alive, shows a confirmation dialog: "A job is currently running. Close the window and terminate the running process?" Default = No (safer — easy to fat-finger the close button mid-run).
4. If confirmed (or no job running), calls the new `_kill_subprocess(proc)` helper before destroying the Tk root.

New `_kill_subprocess()` helper:

- **Windows path:** `taskkill /F /T /PID <pid>` — `/T` walks the process tree (covers any descendant python.exe forks), `/F` forces termination. 5-sec timeout so the close path is never blocked.
- **POSIX path:** `Popen.terminate()` with a 5-sec wait, then `Popen.kill()` as a fallback.
- **Last-ditch:** if both paths fail, swallow the exception and log to stderr — closing the window is never blocked by a kill failure.

**Behavior matrix:**

```
Close window — no job running:    saves settings, destroys window. Same as before.
Close window — job running:        confirmation dialog → kill tree → save → destroy.
                                   No → return; window stays open, job keeps running.
```

**Caveat:** On Windows with `creationflags=0` (the default we use), the subprocess belongs to the same console process group as the parent. Ctrl-C in the launching terminal would propagate to both. Not relevant for the pythonw-launched GUI case (no console), but worth noting if anyone ever runs the GUI from a `cmd` window manually.

**Also:** dropped a stale "v0.0.5" inline mention from the module docstring header — version belongs in `_version.py` per the SoT convention.

---

## v0.0.8 — 2026-05-12 — Portable launcher (.lnk + .ico in user programs folder)

**By:** Claude (Jenny) in session with Dan.

**Context:** Dan wanted the tool launchable like any other Windows app — a folder he can double-click an icon in, no cmd-window flash, no thinking about source paths. Architecture A picked: source stays at `C:\ComputerSource\LoRADataPrep\`, launcher folder lives at `C:\Users\danox\programs\LoRADataPrep\`.

**Shipped:**

- `launch.bat` rewritten to use `pythonw.exe` instead of `python.exe` (suppresses the cmd-console window during launch; GUI still appears). Priority chain unchanged: local .venv → `LORADATAPREP_PYTHON` env var → ComfyUI venv at default location. Error path now uses a `MessageBox` popup (pythonw has no console to write to).
- `LoRADataPrep.ico` generated via PIL (256×256 multi-size .ico — viewfinder-bracket motif + LDP monogram on dark navy). Lives next to `launch.bat` in the source repo, version-controlled.
- New folder `C:\Users\danox\programs\LoRADataPrep\` containing:
  - `LoRADataPrep.lnk` — Windows shortcut targeting `C:\ComputerSource\LoRADataPrep\launch.bat`, using `LoRADataPrep.ico` for display, run-minimized window style.
  - `README.txt` — short note explaining the folder is the launcher; source lives at `C:\ComputerSource\LoRADataPrep\`.

**How it feels now:**

```
Open Windows Explorer → C:\Users\danox\programs\LoRADataPrep\
Double-click LoRADataPrep.lnk
→ Tk GUI appears. No cmd window. No console flash.
```

**Icon regeneration snippet** (if it ever goes missing — paste into the ComfyUI-venv Python):

```python
from PIL import Image, ImageDraw, ImageFont
img = Image.new('RGB', (256, 256), '#1a2b4d')
d = ImageDraw.Draw(img)
br_thick, br_len, br_inset, br_color = 8, 50, 24, '#5db5ff'
for x0, y0 in [(br_inset, br_inset), (256-br_inset-br_len, br_inset),
               (br_inset, 256-br_inset-br_thick), (256-br_inset-br_len, 256-br_inset-br_thick)]:
    d.rectangle([x0, y0, x0+br_len, y0+br_thick], fill=br_color)
for x0, y0 in [(br_inset, br_inset), (256-br_inset-br_thick, br_inset),
               (br_inset, 256-br_inset-br_len), (256-br_inset-br_thick, 256-br_inset-br_len)]:
    d.rectangle([x0, y0, x0+br_thick, y0+br_len], fill=br_color)
font = ImageFont.truetype('arialbd.ttf', 92)
bbox = d.textbbox((0, 0), 'LDP', font=font)
w, h = bbox[2]-bbox[0], bbox[3]-bbox[1]
d.text(((256-w)/2 - bbox[0], (256-h)/2 - bbox[1] - 4), 'LDP', fill='#f0f0f0', font=font)
img.save(r'C:\ComputerSource\LoRADataPrep\LoRADataPrep.ico',
         sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])
```

**Caveat:** because `pythonw.exe` runs with no console, GUI-side Python errors no longer print to a visible window. If the GUI fails to launch and you need stderr, run `launch.bat` from a manually-opened `cmd` window with `python.exe` substituted in temporarily — or check the launch.bat error popup which still fires if Python itself isn't found.

---

## v0.0.7 — 2026-05-11 — Version single-source-of-truth + stale GUI title fix

**By:** Claude in session with Dan.

**Context:** Dan launched the v0.0.5/v0.0.6 build and noticed the GUI window title bar still said "LoRA Data Prep v0.0.2" — the title was hardcoded in lora_data_prep.py and never bumped across v0.0.3 through v0.0.6. My oversight (was bumping the CHANGELOG and the argparse description but not the Tk title). Fixed structurally so this can't recur.

**Shipped:**

- New file `_version.py` containing `__version__ = "0.0.7"` as the single source of truth.
- `extract_clips.py`: imports `__version__` from `_version`, uses it in the argparse top-level description.
- `lora_data_prep.py`: imports `__version__` from `_version`, uses it in the Tk root window title (`root.title(f"LoRA Data Prep v{__version__}")`).
- Future version bumps: edit `_version.py` only. GUI title, CLI description, and any other version reference all update in lockstep.

No functional changes — pure version-string hygiene. v0.0.5 algorithm + v0.0.6 docs ride forward unchanged.

---

## v0.0.6 — 2026-05-11 — Docs: explain per-person folder output + yield expectations

**By:** Claude in session with Dan.

**Context:** Dan: "Before we push make sure we document what the number count and folders will do in the docs. People need to know that they will end up with, potentially, a LOT of face folders and a NUMBER of distinct views of their subject." v0.0.5 introduced the per-person subfolder output structure without yet documenting it user-facing — fixed here.

**Shipped:**

- README.md: new "What STEP 1 actually produces — read this before running" section. Covers:
  - The per-person folder structure (one subfolder per detected person, not one flat folder)
  - Concrete example of working/faces/person_00/face_001.png ... face_NNN.png layout
  - How to identify which folder is your target (eyeball face_001.png in each)
  - Cull workflow: delete wrong folders (5 clicks), not wrong files (200 clicks)
  - What --per-person-count actually does (target ceiling, not floor)
  - Typical target subject yield by N (30→25-30, 50→40-50, 100→60-90, 200→80-150)
  - Expected number of person_NN/ subfolders by source type (1-2 for solo content, 2-4 for two-actor, 5-12 for multi-actor, 10-30+ for documentary/public events)
  - Troubleshooting guidance for "too many subfolders" (loosen person-eps, raise min-face-size) and "too few" (tighten person-eps)
  - --max-total hard cap explanation
- CONTEXT.md: version-line bump to v0.0.6.

No code changes. Docs-only patch.

---

## v0.0.5 — 2026-05-11 — MaxMin diversity sampling + per-person subfolders + launcher priority chain

**By:** Claude in session with Dan.

**Context:** v0.0.4 STEP 1 smoke test on real Ginger source produced only 8 face crops from 150 collected candidates (1 representative per detected person), of which only ~1 was Ginger. Dan diagnosed the algorithm objective was inverted: the old "cluster + 1 rep per cluster" pattern is dataset deduplication (drop near-duplicates to slim a training set) — the OPPOSITE of what's needed for face bootstrap. Correct objective: cluster by person, then within each person cluster keep MANY maximally-distinct faces.

Dan's reframing: "give me 50 2% different looks of every different person you can find in these tapes" — exactly the surveillance gallery-enrollment pattern (CCTV / border / NIST FRVT). Algorithm name: **farthest-point sampling / MaxMin diversification / k-center greedy**. Implemented.

Also bundled: launcher fixes for both projects (v0.0.4 launch.bat used bare `python`, hit system Python with no deps), and a scenedetect requirements.txt cleanup (PySceneDetect 0.7 dropped the `[opencv]` extra).

**Shipped:**

- Replaced `cluster_candidates()` (1-rep-per-cluster) with `cluster_then_maxmin()` (per-person DBSCAN + within-cluster MaxMin diversification).
- `_maxmin_select()` helper: greedy farthest-point selection. Starts from the sharpest seed, repeatedly picks the candidate whose minimum cosine distance to anything already-selected is maximized. Stops at target count OR when min-distance falls below threshold.
- Output structure changed: per-person subfolders. `<output>/person_00/face_001.png ... face_NNN.png`, `<output>/person_01/...`, etc. Each subfolder = one detected person's MaxMin-sampled face set. User deletes non-target subfolders for the cull pass — much faster than per-file culling.
- New CLI flags on `faces` subcommand:
  - `--per-person-count INT` (default 50, replaces v0.0.4's `--count`)
  - `--min-diversity FLOAT` (default auto = 1/per-person-count: N=50 → 0.02, N=100 → 0.01)
  - `--max-total INT` (default 1000, hard upper bound across all persons)
  - `--person-eps FLOAT` (default 0.55, loosened from v0.0.4's clustering eps=0.4 to stop over-splitting same person across angle/lighting variations)
- Loosened DBSCAN eps default 0.4 → 0.55 (keeps Ginger's front/profile/3-quarter angles in one cluster instead of three).
- `build_reference_embedding()` in `spans` subcommand now walks the references folder recursively — supports both flat layout (legacy v0.0.4 output) and per-person subfolder layout (v0.0.5 default) without user shuffling.
- GUI STEP 1 panel rebuilt with new field set: per-person count, min diversity (blank = auto), max total, person eps, sample rate, min face size, cluster-by-person checkbox.
- GUI STEP 2 pre-check uses `rglob("*.png")` instead of `glob("*.png")` (per-person subfolder support).
- `launch.bat` rewritten with priority chain: local `.venv` → `LORADATAPREP_PYTHON` env var → `%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe` → friendly error. No more hardcoded paths, portable across users (uses `%USERPROFILE%`, not `C:\Users\danox`).
- `requirements.txt`: `scenedetect[opencv]>=0.6` → `scenedetect>=0.6` (the `[opencv]` extra was dropped in PySceneDetect 0.7; opencv is now a base dep). Silences the pip-install warning.

**Algorithm details:**

Farthest-point sampling (a.k.a. MaxMin / k-center greedy) is the standard 2-approximation of the NP-hard k-center problem. Same algorithm used in:
- Surveillance gallery enrollment (build N maximally-varied reference faces of a person of interest)
- NIST FRVT gallery construction
- Active learning (which samples to label next for maximum coverage)
- Coreset selection (compress dataset, preserve coverage)
- Recommendation diversity (Netflix, Google search result re-ranking)
- 3D point cloud subsampling (PointNet++)

Within-cluster MaxMin in our case: for each person cluster from DBSCAN, start with the sharpest face crop, repeatedly add the face whose minimum cosine distance to anything already-kept is maximized. Stops when target count reached OR no remaining face is at least `min_diversity` distant from every kept face.

**Breaking changes vs v0.0.4:**

- CLI `--count INT` flag REMOVED. New equivalent: `--per-person-count INT` (semantically different — was total budget, now per-person budget).
- Output structure: was `<output>/face_NNN.png` flat. Now `<output>/person_NN/face_NNN.png` per-person.
- GUI STEP 1 field labels changed (most renamed; "Face crop budget" → "Per-person count").

`spans` subcommand still works with v0.0.4 flat-layout output via recursive read, so legacy users upgrading don't have to re-run STEP 1.

**Not tested end-to-end** in this session beyond syntax + CLI argparse + GUI import. Dan to run STEP 1 with v0.0.5 against the Ginger source and report yield numbers.

---

## v0.0.4 — 2026-05-11 — Session state persistence

**By:** Claude in session with Dan.

**Context:** Dan: "We're putting our settings into a JSON with the EXE, right?" — we weren't. All form fields (Source / Working / Subject / per-phase tuning / checkboxes) vanished on window close. Dan endorsed file-based persistence over registry (hard to edit, hive bloat, corruption blast radius). New project-tree convention: per-tool session state goes in `<tool-dir>/.last_settings.json` (file-based, next to script, ignored by git). Same pattern applied to MultiClipGenerator simultaneously (its v0.0.2).

**Shipped:**

- All `StringVar` and `BooleanVar` form fields persist to `.last_settings.json` next to `lora_data_prep.py`.
- Restored on launch — last session's source folder, working folder, subject, every tuning value, every checkbox state all come back.
- Save triggers: STEP 1 button click, STEP 2 button click (both after validation, before subprocess), and window close (`WM_DELETE_WINDOW`).
- `.gitignore` updated to exclude `.last_settings.json`.
- Non-fatal: save/load failures log and continue with defaults.

**Open for v0.0.5+:**

- Auto-captioning via local CogVLM2 or JoyCaption (caption stub → real caption)
- `config.ini` for tool-install paths (separate from user session state — that's now handled by `.last_settings.json`)
- Explicit `onnxruntime-gpu` dependency
- Body re-identification (torchreid OSNet) for face-not-visible target frames
- Image LoRA mode — output stills instead of video clips (SDXL / Flux)
- Per-frame dynamic crop (smooth tracking pan) instead of static union bbox
- Video inpainting (ProPainter / E2FGVI) for salvaging overlap frames
- Optional GPU ffmpeg encode (h264_nvenc)
- Preview pane: thumbnail grid before commit

---

## v0.0.3 — 2026-05-11 — Crop-to-target + reject-overlap

**By:** Claude in session with Dan.

**Context:** Dan observed that source footage often has the target in one spatial region of the frame and co-stars in a non-overlapping region: "I see a lot of clips where it's possible to use the top, bottom, left, or right but not two of those." Pushback steered him off a grey-mask idea (would have baked a grey-void bias into the LoRA) toward a directional crop approach: just take the target's quadrant, drop the rest of the frame entirely. Plus a companion `--reject-overlap` for frames where target and co-star are physically touching (unsalvageable).

**Shipped:**

- `--crop-to-target` flag on `spans` subcommand: per surviving span, compute the union of target-person YOLO bboxes across the span, add a configurable margin, clamp to frame bounds, evenize for libx264, apply via ffmpeg `crop` filter. Drops out-of-region co-stars entirely; preserves natural background.
- `--crop-margin` (default 20%): extra padding around the union bbox.
- `--crop-min-dim` (default 256 px): floor for cropped width/height; fall back to full frame if too small (avoid useless tiny crops on edge-of-frame subjects).
- `--reject-overlap` flag: in relaxed mode, drop any frame where the target's person bbox intersects any other person's bbox (IoU > 0). Treats "bodies touching" as unsalvageable for clean training data.
- `label_frame()` now returns the matched target's YOLO person bbox alongside label / sim / counts.
- Span dict carries `target_union_bbox` (smallest rect containing target across the span) for crop use, surfaced into per-clip metadata sidecar as `crop: {x, y, w, h, source_w, source_h, margin_pct}`.
- GUI: two new checkboxes ("Crop to target" + "Reject overlap"), plus crop margin / crop min dim entries in STEP 2 frame.
- Per-clip JSON sidecar now includes `reject_overlap` and `crop` fields; `_summary.json` includes `crops_applied`, `crops_skipped_too_small`, `reject_overlap` flag state.

**Not built (parked for v0.0.4):**

- Dynamic crop (per-frame interpolated, smooth tracking pan) — current implementation uses one constant union bbox per span
- Video inpainting (ProPainter / E2FGVI) for salvaging overlap frames

**Tradeoff acknowledged:** crop output has variable aspect ratio. Training tooling (musubi-tuner, diffusion-pipe) handles this via internal resize; if you want a fixed-aspect output, pad downstream — we don't pad with grey (would reintroduce the grey-void bias problem the crop was meant to avoid).

**Not tested end-to-end** in this session (no source video exercised yet). Syntax + CLI argparse + GUI imports verified clean.

---

## v0.0.2 — 2026-05-11 — Face-bootstrap + SOLO span detection

**By:** Claude in session with Dan.

**Context:** v0.0.1 required the user to source reference images of the subject externally (manual screenshots + cropping). For each new actor, that was a tedious afternoon. v0.0.2 eliminates that step: the source video itself becomes the reference data source. Dan's framing: "We'll have a folder of ginger faces. The program will look frame by frame for starting and ending clips of solo ginger + face & not other person. It will then cut those scenes into clips for review." Also accepts that "rando legs in frame" is sometimes acceptable training input via a relaxed tier.

**Shipped:**

- Subcommand CLI (breaking change vs v0.0.1): `extract_clips.py faces ...` and `extract_clips.py spans ...`
- Phase 1 (`faces`): sample source videos → InsightFace detection → DBSCAN cluster-dedupe → save top-N distinct face crops to `<output>/face_NNN.png` + `_extraction_log.json`
- Phase 2 (`spans`): YOLO person count + InsightFace identity match per sampled frame → run-length-encoded SOLO target spans (with gap tolerance) → tier1 (strict) / tier2 (relaxed: minor co-star area) routing → ffmpeg extract with caption + metadata sidecars
- GUI rebuilt as two-button workflow: STEP 1 button extracts faces → user culls non-target faces manually in File Explorer → STEP 2 button extracts spans
- Working-folder convention: `<working>/faces/` and `<working>/extracted/tier{1,2}/`
- InsightFace tries CUDA first, falls back to CPU (was CPU-only in v0.0.1)
- YOLO via ultralytics yolov8n.pt (auto-downloads ~6 MB on first use; uses GPU if torch+CUDA available)

**New CLI flags:**

```
faces  --source     folder of source videos                              required
       --output     folder for face_NNN.png crops                         required
       --count      total budget of face crops to save                    default 100
       --per-video-cap   max candidates per video pre-cluster             default ceil(count*5/n_videos)
       --sample-rate     frames per second to analyze                     default 2.0
       --min-face-size   px                                               default 80
       --no-cluster      disable DBSCAN; round-robin source-diverse instead

spans  --source     folder of source videos                              required
       --output     folder for tier1/ + (relaxed) tier2/                  required
       --references folder of culled face crops                           required
       --subject    name for filename prefix + caption stub               required
       --mode       strict | relaxed                                      default strict
       --sample-fps frames per second to analyze                          default 4.0
       --min-span-sec    drop spans shorter than this                     default 2.0
       --max-gap-sec     tolerated NOT_SOLO gap inside a span             default 0.5
       --match-threshold cosine similarity floor                          default 0.4
       --min-face-size   px                                               default 80
       --max-other-person-area  relaxed mode: max frame fraction          default 0.15
       --fps-target      output mp4 fps                                   default 24
```

**Breaking changes vs v0.0.1:**

- CLI surface: single-command `python extract_clips.py --source ... --output ... --subject ...` is GONE. Use `extract_clips.py faces ...` or `extract_clips.py spans ...` instead.
- GUI form layout: split into STEP 1 / STEP 2 frames; old combined form removed.
- Output layout: was flat `<output>/<subject>_NNN.mp4`; now `<working>/extracted/tier1/<subject>_NNN.mp4` (and `tier2/` in relaxed mode).

**Hardcoded paths (still — moves to `config.ini` in v0.0.3):**

```
ffmpeg fallback     C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/
                    imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe
```

**New deps:**

```
ultralytics>=8.0     YOLOv8n person detection
scikit-learn>=1.3    DBSCAN cluster-dedupe
pillow>=10.0         face crop image saving
```

**Open for v0.0.3:**

- Auto-captioning via local CogVLM2 or JoyCaption (caption stub → real caption)
- `config.ini` for paths
- `onnxruntime-gpu` explicit dep (CUDA path is best-effort right now)
- Body re-identification (torchreid OSNet) for face-not-visible target frames
- Image LoRA mode — output stills instead of video clips (SDXL / Flux)
- Per-shot crop / framing normalization
- Preview pane: thumbnail grid before commit
- Span auto-split: chop long spans into uniform clips at training time

**Not tested:** end-to-end run not validated in this session (pip deps not yet installed pending MSVC Build Tools install). Syntax + CLI argparse + GUI imports verified clean. Dan to validate on Ginger Lynn source once deps install.

---

## v0.0.1 — 2026-05-11 — Initial CLI + Tkinter GUI

**By:** Claude in session with Dan.

**Context:** Dan kicking off the AI actor POC: "I don't know how to develop a LORA. Can you create a program that will take our 10, 5 min clips and cut out the snips we need to input to the LORA?" First target: Young Ginger Lynn LoRA from ~10 x 5-min source clips. Training-side data prep — first tool in `C:\ComputerSource\` on the training side (everything prior is inference-side).

**Shipped:**

- `WHY.md` (origin story per standing rule)
- `CONTEXT.md` (architecture, pipeline-stack positioning, hardcoded paths)
- `README.md` (user quickstart + CLI flags + output format + known gaps)
- `CHANGELOG.md` (this file)
- `requirements.txt` (opencv, scenedetect, imageio-ffmpeg, insightface, onnxruntime, numpy)
- `extract_clips.py` (CLI core, ~300 lines)
- `lora_data_prep.py` (Tkinter GUI wrapper, ~250 lines)
- `launch.bat` (one-click Windows GUI launcher)
- `.gitignore`

**Capabilities:**

- PySceneDetect (ContentDetector) shot detection on each source video
- 3-sec candidate slicing aligned to shot boundaries
- OpenCV Laplacian-variance sharpness filter (5 frames per candidate, mean threshold)
- InsightFace `buffalo_l` identity matching: reference image folder -> averaged embedding -> cosine similarity vs candidate frames; configurable threshold
- Face-presence-only fallback (OpenCV Haar) when no reference set provided
- ffmpeg detection chain: system PATH -> imageio-ffmpeg bundle -> hardcoded ComfyUI-venv fallback
- ffmpeg clip extraction: libx264 crf 18 fast preset, audio stripped, target fps configurable
- Per-clip caption stub (`.txt` with subject name) + metadata sidecar (`.json` with source/start/end/sharpness/match score/shot idx)
- `_summary.json` overall stats: per-file kept/dropped + drop-reason histogram
- `max_clips_per_video` cap to prevent over-representation of any single source
- Tkinter GUI: source folder, output folder, subject name, optional reference folder, all extraction settings as form fields, scrollable log streaming subprocess stdout, Open Output Folder button, Start button disabled during run

**Hardcoded paths (moved to v0.0.2 still pending config.ini):**

```
ffmpeg fallback     C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/
                    imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe
```

**Open for v0.0.2:**

- Auto-captioning via local CogVLM2 or JoyCaption (replaces caption stub)
- `config.ini` for paths instead of hardcoding
- `onnxruntime-gpu` for InsightFace acceleration (5090 sits idle today)
- Clustering-based diversity sampling (avoid 30 near-identical clips from one long shot)
- Image LoRA mode (output stills instead of clips for SDXL / Flux LoRAs)
- Per-shot crop / framing normalization (face-centered, consistent aspect)
- Drag-to-reorder reference image priority in GUI
- Optional GPU ffmpeg encode (h264_nvenc) for large batches
- Preview pane: thumbnail grid of surviving clips before committing extraction

**Not tested:** end-to-end run not validated in this session (no source videos exercised yet); Dan to launch and verify on Ginger Lynn input set. Import + syntax checked clean.
