# Changelog — LoRADataPrep

Newest entries on top.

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
