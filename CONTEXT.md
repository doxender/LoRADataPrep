# LoRADataPrep — CONTEXT

**Version:** v0.0.1 (initial CLI + Tkinter GUI)
**Status:** Active. Training-side data prep for the AI Actor POC.
**Language:** Python 3.10+
**Audience:** Dan (and any future operator) preparing input data for Wan 2.2 video LoRA training.

## What it is

A two-surface tool (CLI + Tkinter GUI) that turns a folder of long source videos into a folder of short, sharp, on-subject training-ready snippets for Wan 2.2 video LoRA training (musubi-tuner / diffusion-pipe input format).

1. **`extract_clips.py`** — CLI core, runs the pipeline.
2. **`lora_data_prep.py`** — Tkinter wrapper around the CLI. Forms + browse buttons + scrollable log.

## Where it fits in the AI Actor pipeline

```
[source video catalog]                  ~10 x 5-min clips per actor
       |
       v
[LoRADataPrep]                          THIS TOOL
       |  PySceneDetect -> sharpness -> identity match -> ffmpeg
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
    | subprocess.Popen(...) streaming stdout into log
    v
[CLI core]                     extract_clips.py
    |
    | For each source video:
    |   PySceneDetect (ContentDetector) -> shot boundaries
    |   For each shot:
    |     slice into 3-sec candidates
    |     for each candidate:
    |       OpenCV -> 5-frame sharpness mean (Laplacian variance)
    |       InsightFace (buffalo_l) -> embedding match vs reference set
    |       ffmpeg -> cut clip (libx264 crf 18 fast, audio stripped)
    |       write <subject>_NNN.mp4 + .txt + .json
    v
[output folder]                drop-in ready for musubi-tuner / diffusion-pipe
```

The GUI knows nothing about PySceneDetect, OpenCV, InsightFace, or ffmpeg. It only knows: forms in -> call the CLI -> stream stdout into a log.

## Repo layout

```
LoRADataPrep/
   .git/
   .gitignore
   WHY.md                  origin story (per standing rule)
   CONTEXT.md              this file
   README.md               user-facing intro + launcher instructions + CLI usage
   CHANGELOG.md            version history
   requirements.txt        pip dependencies (opencv, scenedetect, insightface, etc.)
   extract_clips.py        CLI core (~300 lines)
   lora_data_prep.py       Tkinter GUI wrapper (~250 lines)
   launch.bat              one-click GUI launcher (Windows)
```

## Dependencies

```
Python              3.10+
opencv-python       >=4.5   Laplacian variance (sharpness) + frame sampling + Haar fallback
scenedetect         >=0.6   shot boundary detection (ContentDetector)
imageio-ffmpeg      >=0.4   bundled ffmpeg binary (fallback for clip extraction)
insightface         >=0.7   identity-match face embeddings (buffalo_l model, ~280MB)
onnxruntime         >=1.15  InsightFace runtime (CPU by default; swap to onnxruntime-gpu in v0.0.2)
numpy               >=1.20  array ops for sharpness + embedding math
tkinter             stdlib  GUI
```

## Hardware

- RTX 5090 Laptop 24GB present but unused in v0.0.1 (CPU is fine for this workload).
- InsightFace `buffalo_l` runs CPU via `onnxruntime` — fast enough on Ultra 9 275HX (~5 frames per candidate, ~100ms each).
- OpenCV is CPU.
- ffmpeg defaults to CPU x264 (libx264 crf 18). GPU encode (h264_nvenc) is an option for v0.0.2 if extraction becomes the bottleneck — it won't be at v0.0.1 scale.

## Local-only constraint

Per AI Actor project standing rule. No cloud-side anything at runtime. The one network touch is the first-run download of InsightFace `buffalo_l` weights from HuggingFace (~280MB, cached locally thereafter). Pip installs of open-source packages are fine.

## ffmpeg detection order

1. `shutil.which("ffmpeg")` — system PATH
2. `imageio_ffmpeg.get_ffmpeg_exe()` — bundled with the pip package
3. Hardcoded fallback: `C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe`
4. Raise clear error.

## InsightFace identity matching

- Model: `buffalo_l` (one-time HuggingFace pull, ~280MB, then local-only).
- Reference image folder: user supplies 5-20 stills of the subject at varied angles.
- On startup: load all reference images, detect largest face per image, average embeddings -> single reference vector.
- Per candidate: sample 5 frames, detect faces, cosine-similarity each detected face vs. the reference vector, keep clip if `max(sim) >= match_threshold` (default 0.4).
- Fallback if no reference folder: face-presence-only via OpenCV Haar; require >=2 of 5 frames have any face.

## Output format

For `--subject ginger_lynn` and 47 surviving clips across all source videos:

```
output/
   ginger_lynn_001.mp4         3-sec clip, libx264 crf 18 fast, no audio, 24 fps
   ginger_lynn_001.txt         caption stub: "ginger_lynn"
   ginger_lynn_001.json        metadata: source video, start_sec, end_sec, sharpness_mean,
                                         face_match_score, shot_idx
   ginger_lynn_002.mp4
   ...
   ginger_lynn_047.mp4
   _summary.json               overall stats: source files, clips kept/dropped per file,
                                              drop reasons, totals
```

## Key paths (hardcoded for v0.0.1)

```
ffmpeg fallback     C:/Users/danox/Documents/ComfyUI/.venv/Lib/site-packages/
                    imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe
```

Moves to `config.ini` in v0.0.2.

## Update rules (per standing rules)

- Every code change -> version bump + CHANGELOG entry, same commit.
- README updated if user-facing behavior changes.
- WHY.md only changes if purpose shifts (rare).
- HISTORY.md (Claude's cross-session log) gets an append for material work.

## Open items for v0.0.2+

- [ ] Auto-captioning via local CogVLM2 or JoyCaption (caption stub -> real caption)
- [ ] `config.ini` for paths instead of hardcoding
- [ ] `onnxruntime-gpu` for InsightFace acceleration (5090 sits idle today)
- [ ] Clustering-based diversity sampling (avoid 30 near-identical clips from one shot)
- [ ] Image LoRA mode — output stills instead of clips (for SDXL / Flux LoRAs)
- [ ] Per-shot crop / framing normalization (faces centered, consistent aspect)
- [ ] Drag-to-reorder reference image priority
- [ ] Optional GPU ffmpeg encode (h264_nvenc) for large batches
- [ ] Preview pane: thumbnail grid of surviving clips before committing extraction

## Integration with the studio tool stack

```
LoRADataPrep                 (THIS) training-side data prep. Output feeds:
musubi-tuner / diffusion-pipe   (external) does the LoRA training. Output:
                                .safetensors weights. Those feed:
ComfyUI                         renders with the new LoRA. Driven by:
NarrativeStitcher               generates workflows with LoRA wired in.
MultiClipGenerator              lazy-path GUI over NarrativeStitcher.
ComfyUIAuto                     (future) headless ComfyUI driver.
```

LoRADataPrep is the *only* training-side tool in `C:\ComputerSource\` today. Everything else is inference-side.
