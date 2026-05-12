# LoRADataPrep — CONTEXT

**Version:** v0.0.6 (per-person MaxMin diversity sampling + per-person subfolders + launcher priority chain + docs)
**Status:** Active. Training-side data prep for the AI Actor POC.
**Language:** Python 3.10+ (3.14 OK with MSVC Build Tools for insightface compile)
**Audience:** Dan (and any future operator) preparing input data for Wan 2.2 video LoRA training.

## What it is

A two-surface tool (CLI + Tkinter GUI) that turns a folder of long source videos into a folder of short, on-subject training-ready snippets for Wan 2.2 video LoRA training (musubi-tuner / diffusion-pipe input format).

The v0.0.2 design eliminates the "where do I get reference images of the subject?" friction from v0.0.1 — the source video bootstraps its own reference set via a manual-cull interstitial.

1. **`extract_clips.py`** — CLI core with two subcommands: `faces` (Phase 1) and `spans` (Phase 2).
2. **`lora_data_prep.py`** — Tkinter wrapper with two-button workflow. Forms + browse buttons + scrollable log streaming subprocess stdout.

## Where it fits in the AI Actor pipeline

```
[source video catalog]                  ~10 x 5-min clips per actor
       |
       v
[LoRADataPrep]                          THIS TOOL
       |  (phase 1) InsightFace + DBSCAN → face_NNN.png reference candidates
       |  user manually culls non-target faces in File Explorer
       |  (phase 2) YOLO + InsightFace → SOLO target spans → tier1/tier2
       |
       v
[training-ready snippets]               <subject>_NNN.mp4 + .txt + .json
       |
       v
[musubi-tuner / diffusion-pipe]         LoRA training run
       |
       v
[Wan 2.2 LoRA weights]                  .safetensors
       |
       v
[ComfyUI / NarrativeStitcher / MultiClipGenerator]    inference-side rendering
```

LoRADataPrep is the training-side bridge. Upstream: raw video catalog. Downstream: musubi-tuner / diffusion-pipe.

## Architecture

```
[Tkinter GUI]                  lora_data_prep.py
    |
    | STEP 1 button: subprocess.Popen("extract_clips.py faces ...")
    | STEP 2 button: subprocess.Popen("extract_clips.py spans ...")
    | each streams stdout into shared log textarea
    v
[CLI core]                     extract_clips.py
    |
    | PHASE 1 (faces subcommand):
    |   For each source video, sample frames at --sample-rate Hz:
    |     InsightFace.get(frame) → faces[]
    |     For each face: extract embedding + crop with 30% margin
    |   Per-video cap on candidates (oversample 5× the final budget)
    |   DBSCAN(eps=0.4, min_samples=1, metric=cosine) cluster embeddings
    |   Pick sharpest representative per cluster
    |   Save top --count crops as face_NNN.png + _extraction_log.json
    |
    | [USER manually culls non-target faces in File Explorer]
    |
    | PHASE 2 (spans subcommand):
    |   Read all *.png in --references → averaged + normalized embedding
    |   Load YOLOv8n (auto-download yolov8n.pt, ~6 MB)
    |   For each source video, sample frames at --sample-fps Hz:
    |     YOLO(frame, classes=[0]) → person boxes
    |     InsightFace.get(frame) → faces; max cosine_sim to reference
    |     Label per frame: SOLO_STRICT | SOLO_RELAXED | NOT_SOLO
    |       SOLO_STRICT  : exactly 1 person box AND face match
    |       SOLO_RELAXED : multi-person AND face match AND other-person area < threshold
    |     Run-length encode SOLO frames into spans (gap tolerance --max-gap-sec)
    |     Drop spans shorter than --min-span-sec
    |   Tier-route: tier1 (all strict) → output/tier1/, tier2 (any relaxed) → output/tier2/
    |   ffmpeg extract per span (libx264 crf 18 fast, audio stripped)
    |   Write <subject>_NNN.mp4 + .txt + .json per span; _summary.json overall
    v
[output folder]                drop-in ready for musubi-tuner / diffusion-pipe
```

The GUI knows nothing about InsightFace, YOLO, DBSCAN, or ffmpeg. It only knows: forms in → call the CLI → stream stdout into a log.

## Repo layout

```
LoRADataPrep/
   .git/
   .gitignore
   WHY.md                  origin story (per standing rule)
   CONTEXT.md              this file
   README.md               user-facing intro + launcher instructions + CLI usage
   CHANGELOG.md            version history
   requirements.txt        pip dependencies
   extract_clips.py        CLI core with `faces` and `spans` subcommands
   lora_data_prep.py       Tkinter GUI wrapper, two-button workflow
   launch.bat              one-click GUI launcher (Windows)
```

## Dependencies

```
Python              3.10+   (3.14 works; insightface needs MSVC Build Tools to compile)
opencv-python       >=4.5   frame sampling + Laplacian sharpness + crop ops
scenedetect         >=0.6   (legacy from v0.0.1; not used in v0.0.2 pipeline but kept for back-compat)
imageio-ffmpeg      >=0.4   bundled ffmpeg binary (fallback for clip extraction)
insightface         >=0.7   identity-match face embeddings (buffalo_l model, ~280 MB)
onnxruntime         >=1.15  InsightFace runtime (tries CUDA, falls back to CPU)
numpy               >=1.20  array ops for sharpness + embedding math
ultralytics         >=8.0   YOLOv8 person detection (yolov8n.pt auto-downloads, ~6 MB)
scikit-learn        >=1.3   DBSCAN cluster-dedupe for face bootstrap phase
pillow              >=10.0  image saving (used implicitly by ultralytics)
tkinter             stdlib  GUI
```

## Hardware

- RTX 5090 Laptop 24GB:
  - InsightFace tries `CUDAExecutionProvider` first → CPU fallback if onnxruntime-gpu isn't installed
  - YOLO runs on CUDA automatically via torch (ultralytics autodetects device)
  - ffmpeg defaults to CPU x264 (libx264 crf 18); GPU encode (h264_nvenc) is a v0.0.3 option
- OpenCV remains CPU.
- Per-frame analysis throughput estimate (RTX 5090):
  - YOLOv8n: ~5 ms/frame
  - InsightFace buffalo_l (CUDA): ~20 ms/frame; (CPU): ~100 ms/frame
  - Combined: ~25 ms/frame on GPU; ~100 ms/frame on CPU
- For a 5-min source video at `--sample-fps 4`, ~1200 frames sampled = ~30 sec on GPU, ~2 min on CPU per source.

## Local-only constraint

Per AI Actor project standing rule (`C:\ComputerSource\Claude\Context\memory\project_ai_actor_local_only.md`). No cloud-side anything at runtime. Network touches only:

1. First-run download of InsightFace `buffalo_l` weights from HuggingFace (~280 MB)
2. First-run download of `yolov8n.pt` from Ultralytics (~6 MB)

Both cached locally thereafter. Pip installs of open-source packages are fine.

## ffmpeg detection order

1. `shutil.which("ffmpeg")` — system PATH
2. `imageio_ffmpeg.get_ffmpeg_exe()` — bundled with the pip package
3. Hardcoded fallback: `C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe`
4. Raise clear error.

## InsightFace identity matching

- Model: `buffalo_l` (one-time HuggingFace pull, ~280 MB, then local-only).
- Providers: tries `CUDAExecutionProvider` first; falls back to `CPUExecutionProvider`.
- Phase 1: per detected face, extract embedding + crop with 30% bbox margin; embed → DBSCAN clusters by cosine distance (eps=0.4 ≈ InsightFace "same person" boundary).
- Phase 2: averaged + L2-normalized reference embedding from culled face folder; per frame, max cosine similarity across detected faces; keep frame if max ≥ `--match-threshold`.

## YOLO person detection

- Model: `yolov8n.pt` (Ultralytics, ~6 MB on first download).
- Class filter: COCO class 0 (person) only.
- Device: torch picks GPU automatically if CUDA available.
- Output per frame: list of bounding boxes `[x1, y1, x2, y2]` for each detected person.

## SOLO span detection (Phase 2 core)

For each sampled frame:

```
person_count = len(yolo_boxes)
best_face_sim = max(cosine(face.emb, reference) for face in insight_faces) or 0
face_matched  = best_face_sim >= match_threshold

if not face_matched:
    label = NOT_SOLO
elif person_count == 1:
    label = SOLO_STRICT
elif mode == "relaxed":
    target_person_idx = argmax(IoU(matched_face.bbox, person_boxes))
    other_person_area_frac = sum(area(other_person_box)) / frame_area
    if other_person_area_frac < max_other_person_area:
        label = SOLO_RELAXED
    else:
        label = NOT_SOLO
else:
    label = NOT_SOLO
```

Run-length encode SOLO_STRICT / SOLO_RELAXED frames into spans. Gap tolerance: up to `max_gap_sec` contiguous NOT_SOLO frames inside a span are absorbed (don't break it). Drop spans shorter than `min_span_sec`. A span is **tier1** if all its frames are SOLO_STRICT, **tier2** if any frame is SOLO_RELAXED.

## Output format

For `--subject ginger_lynn`, strict mode, 47 surviving spans:

```
working/extracted/
   tier1/
      ginger_lynn_001.mp4         variable-length span
      ginger_lynn_001.txt         caption stub: "ginger_lynn"
      ginger_lynn_001.json        metadata: tier, source, start_sec, end_sec,
                                            labels (SOLO_STRICT count per span),
                                            sim_max, sim_mean, mode, sample_fps,
                                            match_threshold, max_other_person_area
      ginger_lynn_002.mp4
      ...
      ginger_lynn_047.mp4
   _summary.json                  overall: videos, mode, frame counts, span counts,
                                  tier1/tier2 totals, per-video breakdown
```

For relaxed mode, additionally:

```
   tier2/
      ginger_lynn_NNN.mp4         spans where some frames had minor co-star presence
      ginger_lynn_NNN.txt
      ginger_lynn_NNN.json
```

## Key paths (hardcoded for v0.0.2)

```
ffmpeg fallback     C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/
                    imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe
```

Moves to `config.ini` in v0.0.3.

## Update rules (per standing rules)

- Every code change → version bump + CHANGELOG entry, same commit.
- README updated if user-facing behavior changes.
- WHY.md only changes if purpose shifts (rare).
- HISTORY.md (Claude's cross-session log) gets an append for material work.

## v0.0.3 additions on top of v0.0.2

- **`--crop-to-target`** (spans subcommand): per surviving span, compute the union of target-person YOLO bboxes across all SOLO frames of the span. Add `--crop-margin` (default 20%), clamp to source frame bounds, evenize for libx264. Apply via ffmpeg `crop=W:H:X:Y` filter. Output: variable-aspect crops focused on the target; co-stars in spatially-separated regions are dropped from the frame entirely. Natural background preserved (in contrast to grey-masking, which would bake a void-background bias into the LoRA).
- **`--crop-min-dim`** (default 256 px): if cropped W or H would fall below this, the crop is skipped for that span (full frame used instead). Avoids tiny useless crops on edge-of-frame subjects.
- **`--reject-overlap`** (spans subcommand): in relaxed mode, drop any frame where the target's YOLO person bbox intersects another person's bbox (IoU > 0). "Bodies touching" frames are unsalvageable for clean training; this turns them into NOT_SOLO. Strict mode is unaffected (person_count == 1 by definition).
- `label_frame()` returns the matched target's bbox (5th return value).
- `run_length_encode_spans()` carries `target_bboxes` per span; computes `target_union_bbox` at finalize.
- `extract_clip()` accepts optional `crop_xywh` tuple to inject ffmpeg crop filter.
- Per-clip JSON sidecar gains `reject_overlap` and `crop` fields; `_summary.json` gains `crops_applied` / `crops_skipped_too_small` counters.
- GUI: STEP 2 frame gains "Crop to target" and "Reject overlap" checkboxes plus crop margin / crop min dim entries.

## Open items for v0.0.4+

- [ ] Auto-captioning via local CogVLM2 or JoyCaption (caption stub → real caption)
- [ ] `config.ini` for paths instead of hardcoding
- [ ] Explicit `onnxruntime-gpu` dependency
- [ ] Body re-identification (torchreid OSNet) for face-not-visible target frames
- [ ] Image LoRA mode — output stills instead of video clips (SDXL / Flux)
- [ ] Per-frame dynamic crop (smooth tracking pan) instead of static union bbox per span
- [ ] Video inpainting (ProPainter / E2FGVI) for salvaging overlap frames
- [ ] Drag-to-reorder reference image priority
- [ ] Optional GPU ffmpeg encode (h264_nvenc) for large batches
- [ ] Preview pane: thumbnail grid before commit
- [ ] Span auto-split for uniform-length training clips (optional)
- [ ] Parallel/batched per-frame model inference (~2-4× throughput)

## Integration with the studio tool stack

```
LoRADataPrep                  (THIS) training-side data prep. Output feeds:
musubi-tuner / diffusion-pipe (external) does the LoRA training. Output:
                              .safetensors weights. Those feed:
ComfyUI                       renders with the new LoRA. Driven by:
NarrativeStitcher             generates workflows with LoRA wired in.
MultiClipGenerator            lazy-path GUI over NarrativeStitcher.
ComfyUIAuto                   (future) headless ComfyUI driver.
```

LoRADataPrep is the *only* training-side tool in `C:\ComputerSource\` today. Everything else is inference-side.
